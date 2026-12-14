//! Lern-Labor: interaktive Regler und Anzeigen im Fenster, mit denen man das Lernen der KI
//! selbst beeinflussen und beobachten kann. Alles hier ist nur Bedienung und Anzeige;
//! die eigentlichen Regeln stehen in ai.rs (Belohnung) und train.rs (Training).

use crate::ai::{self, reward_cfg, Placement, Policy};
use crate::game::{Board, Game, Kind, Piece, HIDDEN};
use crate::train::{self, Background};
use macroquad::prelude::*;

pub const LAB_X: f32 = 930.0;
const LAB_W: f32 = 300.0;
const CELL: f32 = 30.0;
const BX: f32 = 30.0;
const BY: f32 = 30.0;

/// Stand vor dem Stein, den du gerade spielst (fuer KI-Tipp und Bewertung deines Zugs).
struct Snapshot {
    pieces: u32,
    kind: Kind,
    board: Board,
    holes_before: u32,
    best: Option<Placement>,
}

/// Wie die KI deinen letzten Zug findet.
struct Judge {
    rank: usize,
    of: usize,
    mine: f32,
    best: f32,
    lines: u32,
    new_holes: i32,
}

pub struct Lab {
    line: f32,
    hole: f32,
    game_over: f32,
    eps_auto: bool,
    eps: f32,
    confirm_until: f64,
    pub tip: bool,
    snap: Option<Snapshot>,
    judge: Option<Judge>,
    judged: u32,
    rank_sum: usize,
    drag: Option<usize>,
}

fn dim() -> Color {
    Color::from_rgba(150, 150, 170, 255)
}
fn head() -> Color {
    Color::from_rgba(255, 220, 120, 255)
}
fn accent() -> Color {
    Color::from_rgba(120, 200, 255, 255)
}
fn panel() -> Color {
    Color::from_rgba(32, 32, 48, 255)
}

fn inside(x: f32, y: f32, w: f32, h: f32) -> bool {
    let (mx, my) = mouse_position();
    mx >= x && mx <= x + w && my >= y && my <= y + h
}

fn button(text: &str, x: f32, y: f32, w: f32, highlight: bool) -> bool {
    let h = 24.0;
    let hover = inside(x, y, w, h);
    let bg = if highlight {
        Color::from_rgba(60, 110, 160, 255)
    } else if hover {
        Color::from_rgba(56, 56, 80, 255)
    } else {
        panel()
    };
    draw_rectangle(x, y, w, h, bg);
    draw_rectangle_lines(x, y, w, h, 1.0, Color::from_rgba(90, 90, 120, 255));
    draw_text(text, x + 8.0, y + 17.0, 15.0, WHITE);
    hover && is_mouse_button_pressed(MouseButton::Left)
}

impl Lab {
    pub fn new() -> Lab {
        Lab {
            line: reward_cfg::DEFAULT_LINE_BONUS,
            hole: reward_cfg::DEFAULT_HOLE_PENALTY,
            game_over: reward_cfg::DEFAULT_GAME_OVER,
            eps_auto: true,
            eps: 0.05,
            confirm_until: 0.0,
            tip: false,
            snap: None,
            judge: None,
            judged: 0,
            rank_sum: 0,
            drag: None,
        }
    }

    /// Schieberegler; gibt den (evtl. geaenderten) Wert zurueck.
    #[allow(clippy::too_many_arguments)]
    fn slider(&mut self, id: usize, label: &str, val: f32, min: f32, max: f32, step: f32, x: f32, y: f32) -> f32 {
        draw_text(label, x, y, 15.0, WHITE);
        let (bx, by, bw, bh) = (x + 4.0, y + 8.0, LAB_W - 14.0, 8.0);
        let frac = ((val - min) / (max - min)).clamp(0.0, 1.0);
        draw_rectangle(bx, by, bw, bh, panel());
        draw_rectangle(bx, by, bw * frac, bh, accent());
        draw_circle(bx + bw * frac, by + bh / 2.0, 7.0, WHITE);
        if is_mouse_button_pressed(MouseButton::Left) && inside(bx - 8.0, by - 4.0, bw + 16.0, bh + 12.0) {
            self.drag = Some(id);
        }
        if !is_mouse_button_down(MouseButton::Left) && self.drag == Some(id) {
            self.drag = None;
        }
        if self.drag == Some(id) {
            let f = ((mouse_position().0 - bx) / bw).clamp(0.0, 1.0);
            return ((min + f * (max - min)) / step).round() * step;
        }
        val
    }

    /// Nach jedem Bild aufrufen: merkt sich den Stand vor deinem Stein und bewertet deinen Zug.
    pub fn track_player(&mut self, game: &Game, policy: &Policy, ai_on: bool) {
        if ai_on {
            self.snap = None;
            return;
        }
        // Dein Stein ist gerade gelandet: wie haette die KI ihn bewertet?
        if let Some(s) = &self.snap {
            if game.pieces == s.pieces + 1 {
                let lines = game.last_clear;
                let st = ai::stats(&game.board);
                let mine_p = Placement {
                    rot: 0,
                    x: 0,
                    lines,
                    stats: st,
                    feats: ai::features(&st, lines),
                    game_over: game.board.topped_out(),
                    board: game.board.clone(),
                };
                let mine = policy.score(&mine_p, s.holes_before);
                let scores: Vec<f32> =
                    ai::placements(&s.board, s.kind).iter().map(|p| policy.score(p, s.holes_before)).collect();
                let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max).max(mine);
                let rank = scores.iter().filter(|&&v| v > mine + 1e-3).count() + 1;
                self.judge = Some(Judge {
                    rank,
                    of: scores.len().max(rank),
                    mine,
                    best,
                    lines,
                    new_holes: st.holes as i32 - s.holes_before as i32,
                });
                self.judged += 1;
                self.rank_sum += rank;
                self.snap = None;
            }
        }
        if game.game_over {
            return;
        }
        let fresh = match &self.snap {
            Some(s) => s.pieces != game.pieces || s.kind != game.current.kind,
            None => true,
        };
        if fresh {
            self.snap = Some(Snapshot {
                pieces: game.pieces,
                kind: game.current.kind,
                board: game.board.clone(),
                holes_before: ai::stats(&game.board).holes,
                best: policy.best(&game.board, game.current.kind),
            });
        }
    }

    /// Umriss dort, wo die KI deinen Stein hinlegen wuerde.
    pub fn draw_tip(&self, ai_on: bool) {
        if !self.tip || ai_on {
            return;
        }
        let Some(Snapshot { best: Some(p), board, kind, .. }) = &self.snap else { return };
        let start = Piece { rot: p.rot, x: p.x, ..Piece::spawn(*kind) };
        let landed = board.drop_position(&start);
        for (x, y) in landed.blocks() {
            if y >= HIDDEN as i32 {
                let (px, py) = (BX + x as f32 * CELL, BY + (y - HIDDEN as i32) as f32 * CELL);
                draw_rectangle_lines(px + 2.0, py + 2.0, CELL - 4.0, CELL - 4.0, 3.0, Color::new(1.0, 1.0, 1.0, 0.85));
            }
        }
    }

    /// Das ganze Labor zeichnen und die Regler auswerten.
    pub fn ui(&mut self, game: &Game, bg: &Background, ai_on: bool) {
        let x = LAB_X;
        let mut y = BY + 14.0;
        draw_text("LERN-LABOR", x, y, 22.0, head());
        y += 16.0;
        draw_text("mit der Maus bedienen", x, y, 14.0, dim());

        // 1. Zustand: was die KI sieht
        y += 26.0;
        draw_text("1. Was die KI gerade sieht", x, y, 17.0, head());
        y += 4.0;
        let st = ai::stats(&game.board);
        let f = ai::features(&st, 0);
        let rows = [
            ("Loecher", st.holes, f[1]),
            ("Unebenheit", st.bumpiness, f[2]),
            ("Gesamthoehe", st.agg_height, f[3]),
            ("hoechste Saeule", st.max_height, f[4]),
            ("Brunnen", st.wells, f[5]),
            ("Reihenwechsel", st.row_trans, f[6]),
            ("Spaltenwechsel", st.col_trans, f[7]),
        ];
        for (name, raw, norm) in rows {
            y += 18.0;
            draw_text(name, x, y, 14.0, dim());
            draw_text(&raw.to_string(), x + 118.0, y, 14.0, WHITE);
            let (bx, bw) = (x + 150.0, 140.0);
            draw_rectangle(bx, y - 10.0, bw, 10.0, panel());
            draw_rectangle(bx, y - 10.0, bw * norm.clamp(0.0, 1.0), 10.0, Color::from_rgba(240, 160, 90, 255));
        }
        y += 17.0;
        draw_text("Balken = die Zahl, die ins Netz geht (0 bis 1)", x, y, 13.0, dim());

        // 2. Neugier
        y += 26.0;
        draw_text("2. Neugier (zufaellig ausprobieren)", x, y, 17.0, head());
        y += 10.0;
        if button("Automatisch", x, y, 120.0, self.eps_auto) {
            self.eps_auto = true;
        }
        if button("Selbst einstellen", x + 128.0, y, 150.0, !self.eps_auto) {
            if self.eps_auto {
                self.eps = bg.status().eps; // dort weitermachen, wo die Automatik gerade steht
            }
            self.eps_auto = false;
        }
        y += 48.0;
        if self.eps_auto {
            let st = bg.status();
            draw_text(&format!("automatisch: {:.1} %, sinkt mit der Zeit", st.eps * 100.0), x, y, 15.0, dim());
            y += 22.0;
        } else {
            // Feine Skala: Reglerweg hoch 3, damit der Bereich weniger Prozent fast den halben Regler bekommt.
            const EPS_MAX: f32 = 0.5;
            let pos = (self.eps / EPS_MAX).clamp(0.0, 1.0).cbrt();
            let new_pos = self.slider(3, &format!("Zufallszuege: {:.1} %", self.eps * 100.0), pos, 0.0, 1.0, 0.0005, x, y);
            if (new_pos - pos).abs() > 1e-6 {
                self.eps = ((EPS_MAX * new_pos.powi(3)) * 1000.0).round() / 1000.0;
            }
            if button("-0,1", x + 190.0, y - 22.0, 50.0, false) {
                self.eps = ((self.eps - 0.001).max(0.0) * 1000.0).round() / 1000.0;
            }
            if button("+0,1", x + 246.0, y - 22.0, 50.0, false) {
                self.eps = ((self.eps + 0.001).min(EPS_MAX) * 1000.0).round() / 1000.0;
            }
            y += 30.0;
            // Beschriftung unter dem Regler, damit die ungleichmaessige Skala sichtbar ist
            for (p, t) in [(0.0f32, "0"), (0.01, "1%"), (0.05, "5%"), (0.2, "20%"), (0.5, "50%")] {
                let mx = x + 4.0 + (LAB_W - 14.0) * (p / EPS_MAX).cbrt();
                draw_line(mx, y - 13.0, mx, y - 9.0, 2.0, dim());
                draw_text(t, (mx - 8.0).min(x + LAB_W - 26.0).max(x), y + 2.0, 13.0, dim());
            }
        }
        train::set_eps_override(if self.eps_auto { None } else { Some(self.eps) });

        // 3. Belohnung
        y += 26.0;
        draw_text("3. Belohnung einstellen", x, y, 17.0, head());
        y += 20.0;
        self.line = self.slider(0, &format!("Bonus pro Reihe: {:.0} x Reihen^2", self.line), self.line, 0.0, 40.0, 1.0, x, y);
        y += 32.0;
        self.hole = self.slider(1, &format!("Strafe pro neuem Loch: -{:.1}", self.hole), self.hole, 0.0, 10.0, 0.5, x, y);
        y += 32.0;
        self.game_over =
            self.slider(2, &format!("Strafe bei Game Over: -{:.0}", self.game_over), self.game_over, 0.0, 100.0, 5.0, x, y);
        reward_cfg::set_all(self.line, self.hole, self.game_over);
        y += 30.0;
        draw_text("Regler wirken sofort aufs Training im Hintergrund", x, y, 13.0, dim());

        // Knoepfe
        y += 10.0;
        if button("Standardwerte", x, y, 120.0, false) {
            self.line = reward_cfg::DEFAULT_LINE_BONUS;
            self.hole = reward_cfg::DEFAULT_HOLE_PENALTY;
            self.game_over = reward_cfg::DEFAULT_GAME_OVER;
            self.eps_auto = true;
        }
        let now = get_time();
        let confirming = now < self.confirm_until;
        let label = if confirming { "Wirklich? Nochmal klicken" } else { "Von null lernen" };
        if button(label, x + 128.0, y, 172.0, confirming) {
            if confirming {
                bg.reset();
                self.confirm_until = 0.0;
            } else {
                self.confirm_until = now + 3.0;
            }
        }
        y += 38.0;
        draw_text("altes Modell wird in model_vorher.json gesichert", x, y, 13.0, dim());

        // 4. Du gegen die KI
        y += 26.0;
        draw_text("4. Du gegen die KI", x, y, 17.0, head());
        y += 12.0;
        let tip_label = if self.tip { "KI-Tipp: an (H)" } else { "KI-Tipp: aus (H)" };
        if button(tip_label, x, y, 150.0, self.tip) {
            self.tip = !self.tip;
        }
        y += 44.0;
        if ai_on {
            draw_text("K aus, dann bewertet die KI deine Zuege", x, y, 15.0, dim());
            return;
        }
        match &self.judge {
            Some(j) => {
                let (verdict, c) = match j.rank {
                    1 => ("Top! Genau wie die KI.", Color::from_rgba(120, 230, 140, 255)),
                    2..=3 => ("Gut, fast wie die KI.", Color::from_rgba(200, 230, 120, 255)),
                    4..=8 => ("Geht so.", Color::from_rgba(240, 200, 100, 255)),
                    _ => ("Die KI haette anders gelegt.", Color::from_rgba(240, 120, 100, 255)),
                };
                draw_text(&format!("Dein Zug: Platz {} von {}", j.rank, j.of), x, y, 16.0, WHITE);
                y += 19.0;
                draw_text(verdict, x, y, 16.0, c);
                y += 19.0;
                draw_text(&format!("Bewertung {:.1}, beste {:.1}", j.mine, j.best), x, y, 14.0, dim());
                y += 17.0;
                draw_text(&format!("Reihen {}  neue Loecher {:+}", j.lines, j.new_holes), x, y, 14.0, dim());
                y += 17.0;
                draw_text(
                    &format!("Schnitt deiner Plaetze: {:.1} ({} Zuege)", self.rank_sum as f32 / self.judged as f32, self.judged),
                    x,
                    y,
                    14.0,
                    dim(),
                );
            }
            None => {
                draw_text("Leg einen Stein, dann sagt dir die KI,", x, y, 15.0, dim());
                draw_text("wie sie deinen Zug findet.", x, y + 18.0, 15.0, dim());
            }
        }
    }
}
