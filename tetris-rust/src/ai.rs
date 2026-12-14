//! KI-Teil: moegliche Platzierungen, Brettmerkmale, Belohnung und Entscheidung.
//!
//! Die KI bewertet nicht einzelne Tastendruecke, sondern ganze Platzierungen
//! (Rotation + Spalte). Fuer jede moegliche Platzierung wird das Brett danach
//! ("Afterstate") in Merkmale uebersetzt, und ein Netz schaetzt dessen Wert.

use crate::adapter::Adapter;
use crate::game::{Board, Kind, Piece, H, W};
use crate::nn::Mlp;
use rand::Rng;

pub const NF: usize = 8;
pub const GAMMA: f32 = 0.95;

pub type Features = [f32; NF];

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub holes: u32,
    pub bumpiness: u32,
    pub agg_height: u32,
    pub max_height: u32,
    pub wells: u32,
    pub row_trans: u32,
    pub col_trans: u32,
}

pub fn stats(board: &Board) -> Stats {
    let mut heights = [0u32; W];
    let mut s = Stats::default();
    for x in 0..W {
        let mut seen = false;
        for y in 0..H {
            let f = board.cells[y][x] != 0;
            if f && !seen {
                seen = true;
                heights[x] = (H - y) as u32;
            } else if !f && seen {
                s.holes += 1;
            }
        }
        // Spaltenwechsel leer/voll, Boden zaehlt als voll
        let mut prev = true;
        for y in (0..H).rev() {
            let f = board.cells[y][x] != 0;
            if f != prev {
                s.col_trans += 1;
            }
            prev = f;
        }
    }
    for y in 0..H {
        let mut prev = true; // Wand
        let mut any = false;
        for x in 0..W {
            let f = board.cells[y][x] != 0;
            any |= f;
            if f != prev {
                s.row_trans += 1;
            }
            prev = f;
        }
        if !prev {
            s.row_trans += 1;
        }
        if !any {
            s.row_trans -= 2.min(s.row_trans); // leere Reihen nicht bestrafen
        }
    }
    for x in 0..W {
        s.agg_height += heights[x];
        s.max_height = s.max_height.max(heights[x]);
        if x + 1 < W {
            s.bumpiness += heights[x].abs_diff(heights[x + 1]);
        }
        let left = if x == 0 { u32::MAX } else { heights[x - 1] };
        let right = if x + 1 == W { u32::MAX } else { heights[x + 1] };
        let m = left.min(right);
        if m > heights[x] && m != u32::MAX {
            s.wells += m - heights[x];
        }
    }
    s
}

pub fn features(st: &Stats, lines: u32) -> Features {
    [
        lines as f32 / 4.0,
        st.holes as f32 / 20.0,
        st.bumpiness as f32 / 40.0,
        st.agg_height as f32 / 100.0,
        st.max_height as f32 / 20.0,
        st.wells as f32 / 20.0,
        st.row_trans as f32 / 60.0,
        st.col_trans as f32 / 60.0,
    ]
}

#[derive(Clone)]
pub struct Placement {
    pub rot: u8,
    pub x: i32,
    pub lines: u32,
    pub stats: Stats,
    pub feats: Features,
    pub game_over: bool,
    /// Brett nach der Platzierung (fuer die Vorausschau auf den naechsten Stein).
    pub board: Board,
}

/// Alle Platzierungen des Steins: jede Rotation an jeder Spalte, dann senkrecht fallen lassen.
pub fn placements(board: &Board, kind: Kind) -> Vec<Placement> {
    let rots: &[u8] = match kind {
        Kind::O => &[0],
        _ => &[0, 1, 2, 3],
    };
    let mut out = Vec::with_capacity(40);
    let mut seen: Vec<Board> = Vec::with_capacity(40);
    for &rot in rots {
        for x in -3..W as i32 {
            let p = Piece { rot, x, ..Piece::spawn(kind) };
            if !board.fits(&p) {
                continue;
            }
            let landed = board.drop_position(&p);
            let mut b = board.clone();
            b.lock(&landed);
            let lines = b.clear_lines();
            if seen.contains(&b) {
                continue; // gleiche Endstellung ueber eine andere Rotation
            }
            let st = stats(&b);
            out.push(Placement {
                rot,
                x,
                lines,
                stats: st,
                feats: features(&st, lines),
                game_over: b.topped_out(),
                board: b.clone(),
            });
            seen.push(b);
        }
    }
    out
}

/// Einstellbare Belohnungs-Regeln. Das Fenster kann sie live mit Reglern aendern,
/// das Hintergrund-Training liest sie bei jedem Stein. (f32 als Bits in Atomics, damit Threads sie teilen.)
pub mod reward_cfg {
    use std::sync::atomic::{AtomicU32, Ordering};

    pub const DEFAULT_LINE_BONUS: f32 = 10.0;
    pub const DEFAULT_HOLE_PENALTY: f32 = 2.0;
    pub const DEFAULT_GAME_OVER: f32 = 25.0;

    static LINE_BONUS: AtomicU32 = AtomicU32::new(0x4120_0000); // 10.0
    static HOLE_PENALTY: AtomicU32 = AtomicU32::new(0x4000_0000); // 2.0
    static GAME_OVER: AtomicU32 = AtomicU32::new(0x41c8_0000); // 25.0

    fn get(a: &AtomicU32) -> f32 {
        f32::from_bits(a.load(Ordering::Relaxed))
    }
    fn set(a: &AtomicU32, v: f32) {
        a.store(v.to_bits(), Ordering::Relaxed)
    }
    /// Punkte pro Reihe, mal Reihen hoch 2.
    pub fn line_bonus() -> f32 {
        get(&LINE_BONUS)
    }
    /// Abzug pro neuem Loch.
    pub fn hole_penalty() -> f32 {
        get(&HOLE_PENALTY)
    }
    /// Abzug bei Game Over (positiv gespeichert).
    pub fn game_over() -> f32 {
        get(&GAME_OVER)
    }
    pub fn set_all(line: f32, hole: f32, game_over: f32) {
        set(&LINE_BONUS, line);
        set(&HOLE_PENALTY, hole);
        set(&GAME_OVER, game_over);
    }

}

/// Belohnung bei Game Over (negativ), gemaess den aktuellen Reglern.
pub fn game_over_penalty() -> f32 {
    -reward_cfg::game_over()
}

/// Belohnung fuer eine Platzierung: Ueberleben, geloeschte Reihen, neue Loecher, Game Over.
pub fn reward(p: &Placement, holes_before: u32) -> f32 {
    let mut r = 1.0 + reward_cfg::line_bonus() * (p.lines * p.lines) as f32;
    r -= reward_cfg::hole_penalty() * (p.stats.holes as f32 - holes_before as f32);
    if p.game_over {
        r += game_over_penalty();
    }
    r
}

pub enum Policy {
    /// Gelerntes Netz: Wert des Bretts nach der Platzierung.
    Net(Mlp),
    /// Fester Handwert als Ersatz, solange noch kein Modell trainiert wurde.
    Heuristic,
}

impl Policy {
    pub fn name(&self) -> &'static str {
        match self {
            Policy::Net(_) => "Netz (lernt laufend)",
            Policy::Heuristic => "Heuristik (kein Modell)",
        }
    }

    pub fn score(&self, p: &Placement, holes_before: u32) -> f32 {
        match self {
            Policy::Net(net) => q_value(net, p, holes_before),
            Policy::Heuristic => {
                let s = &p.stats;
                -0.51 * s.agg_height as f32 + 0.76 * p.lines as f32 - 0.36 * s.holes as f32
                    - 0.18 * s.bumpiness as f32
                    - if p.game_over { 1000.0 } else { 0.0 }
            }
        }
    }

    pub fn best(&self, board: &Board, kind: Kind) -> Option<Placement> {
        let holes = stats(board).holes;
        placements(board, kind)
            .into_iter()
            .map(|p| (self.score(&p, holes), p))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, p)| p)
    }
}

/// Wert einer Platzierung = sofortige Belohnung + abgezinster Wert des Bretts danach.
pub fn q_value(net: &Mlp, p: &Placement, holes_before: u32) -> f32 {
    let future = if p.game_over { 0.0 } else { GAMMA * net.predict(&p.feats) };
    reward(p, holes_before) + future
}

/// Welches Netz den Wert eines Bretts schaetzt.
#[derive(Clone, Copy)]
pub enum Model<'a> {
    /// Nur das Basisnetz: kennt den naechsten Stein nicht.
    Base(&'a Mlp),
    /// Eingefrorene Basis + Vorschau-Adapter: bekommt den naechsten Stein als Zusatz-Eingabe.
    Adapted(&'a Adapter),
}

impl Model<'_> {
    /// Wert des Bretts nach einer Platzierung, wenn als naechstes `up` kommt.
    pub fn value(&self, f: &Features, up: Option<Kind>) -> f32 {
        match self {
            Model::Base(n) => n.predict(f),
            Model::Adapted(a) => a.predict(f, up),
        }
    }

    pub fn q(&self, p: &Placement, holes_before: u32, up: Option<Kind>) -> f32 {
        let future = if p.game_over { 0.0 } else { GAMMA * self.value(&p.feats, up) };
        reward(p, holes_before) + future
    }
}

/// Wie die KI eine Platzierung bewertet.
#[derive(Clone, Copy)]
pub struct Brain<'a> {
    pub model: Model<'a>,
    /// Vorausschau: fuer jede Platzierung auch alle Platzierungen des naechsten Steins durchprobieren.
    pub lookahead: bool,
}

impl Brain<'_> {
    /// `preview` = die naechsten Steine (Vorschau), vorne der direkt folgende.
    pub fn score(&self, p: &Placement, holes_before: u32, preview: &[Kind]) -> f32 {
        let n1 = preview.first().copied();
        let Some(next) = n1.filter(|_| self.lookahead && !p.game_over) else {
            return self.model.q(p, holes_before, n1);
        };
        let n2 = preview.get(1).copied();
        let h1 = p.stats.holes;
        let best2 = placements(&p.board, next)
            .iter()
            .map(|p2| self.model.q(p2, h1, n2))
            .fold(f32::NEG_INFINITY, f32::max);
        // Passt der naechste Stein nirgends mehr hin, ist das Spiel danach vorbei.
        let best2 = if best2.is_finite() { best2 } else { game_over_penalty() };
        reward(p, holes_before) + GAMMA * best2
    }

    /// Alle Platzierungen mit ihrer Bewertung.
    pub fn scored(&self, board: &Board, kind: Kind, preview: &[Kind]) -> Vec<(f32, Placement)> {
        let holes = stats(board).holes;
        placements(board, kind).into_iter().map(|p| (self.score(&p, holes, preview), p)).collect()
    }

    pub fn best(&self, board: &Board, kind: Kind, preview: &[Kind]) -> Option<Placement> {
        self.scored(board, kind, preview).into_iter().max_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, p)| p)
    }
}

/// Epsilon-greedy: mit Wahrscheinlichkeit eps zufaellig, sonst die beste Platzierung.
pub fn choose(brain: &Brain, ps: &[Placement], holes_before: u32, preview: &[Kind], eps: f32, rng: &mut impl Rng) -> usize {
    if rng.gen::<f32>() < eps {
        return rng.gen_range(0..ps.len());
    }
    let mut best = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, p) in ps.iter().enumerate() {
        let v = brain.score(p, holes_before, preview);
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

pub fn load_model(path: &str) -> Option<Mlp> {
    let s = std::fs::read_to_string(path).ok()?;
    let m: Mlp = serde_json::from_str(&s).ok()?;
    (m.sizes.first() == Some(&NF)).then_some(m)
}

pub fn save_model(net: &Mlp, path: &str) -> std::io::Result<()> {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, serde_json::to_string(net).unwrap())?;
    std::fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_board_has_placements_for_all_kinds() {
        let b = Board::default();
        for k in Kind::ALL {
            let ps = placements(&b, k);
            assert!(!ps.is_empty());
            assert!(ps.iter().all(|p| !p.game_over));
            // Ausser S und Z (die auf leerem Boden immer einen Ueberhang erzeugen) gibt es eine Lage ohne Loch
            assert!(
                matches!(k, Kind::S | Kind::Z) || ps.iter().any(|p| p.stats.holes == 0),
                "{k:?}: {:?}",
                ps.iter().map(|p| (p.rot, p.x, p.stats.holes)).collect::<Vec<_>>()
            );
        }
        assert_eq!(placements(&b, Kind::O).len(), 9);
        assert_eq!(placements(&b, Kind::I).len(), 17); // 7 waagerecht + 10 senkrecht
    }

    #[test]
    fn stepwise_execution_matches_direct_placement() {
        use crate::game::Game;
        // Feste Heuristik, damit der Test nicht vom (laufend weitertrainierten) model.json abhaengt
        let pol = Policy::Heuristic;
        let mut g = Game::new(7);
        let mut mismatches = 0;
        for _ in 0..400 {
            if g.game_over {
                break;
            }
            let t = pol.best(&g.board, g.current.kind).unwrap();
            let mut direct = Game::new(0);
            direct.board = g.board.clone();
            direct.current = g.current;
            let expect = {
                let p = Piece { rot: t.rot, x: t.x, ..Piece::spawn(g.current.kind) };
                direct.board.drop_position(&p)
            };
            for _ in 0..20 {
                let ok = if g.current.rot != t.rot {
                    g.rotate(1)
                } else if g.current.x < t.x {
                    g.move_horiz(1)
                } else if g.current.x > t.x {
                    g.move_horiz(-1)
                } else {
                    break;
                };
                assert!(ok);
            }
            let landed = g.board.drop_position(&g.current);
            if landed.blocks().iter().copied().collect::<std::collections::BTreeSet<_>>()
                != expect.blocks().iter().copied().collect::<std::collections::BTreeSet<_>>()
            {
                mismatches += 1;
            }
            g.hard_drop();
        }
        println!("lines {} pieces {} over {}", g.lines, g.pieces, g.game_over);
        assert_eq!(mismatches, 0);
    }

    #[test]
    fn holes_are_counted() {
        let mut b = Board::default();
        b.cells[H - 2][0] = 1;
        assert_eq!(stats(&b).holes, 1);
    }

    #[test]
    fn heuristic_takes_the_tetris() {
        let mut b = Board::default();
        for y in H - 4..H {
            for x in 0..W - 1 {
                b.cells[y][x] = 1;
            }
        }
        let p = Policy::Heuristic.best(&b, Kind::I).unwrap();
        assert_eq!(p.lines, 4);
    }
}
