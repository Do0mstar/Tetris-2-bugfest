//! Reine Spiellogik ohne Grafik. Wird vom Fenster und vom KI-Training gleichermassen benutzt,
//! damit die KI exakt nach denselben Regeln lernt, nach denen auch gespielt wird.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::VecDeque;

pub const W: usize = 10;
/// 20 sichtbare Reihen plus 2 unsichtbare Reihen oben, in denen neue Steine erscheinen.
pub const H: usize = 22;
pub const HIDDEN: usize = 2;

const LOCK_DELAY: f32 = 0.5;
const MAX_LOCK_RESETS: u32 = 15;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    I,
    O,
    T,
    S,
    Z,
    J,
    L,
}

impl Kind {
    pub const ALL: [Kind; 7] = [Kind::I, Kind::O, Kind::T, Kind::S, Kind::Z, Kind::J, Kind::L];

    /// Farbnummer im Spielfeld (0 = leer).
    pub fn id(self) -> u8 {
        self as u8 + 1
    }

    /// Zellen in Grundstellung (Rotation 0), y zeigt nach unten.
    fn base(self) -> [(i32, i32); 4] {
        match self {
            Kind::I => [(0, 1), (1, 1), (2, 1), (3, 1)],
            Kind::O => [(1, 0), (2, 0), (1, 1), (2, 1)],
            Kind::T => [(1, 0), (0, 1), (1, 1), (2, 1)],
            Kind::S => [(1, 0), (2, 0), (0, 1), (1, 1)],
            Kind::Z => [(0, 0), (1, 0), (1, 1), (2, 1)],
            Kind::J => [(0, 0), (0, 1), (1, 1), (2, 1)],
            Kind::L => [(2, 0), (0, 1), (1, 1), (2, 1)],
        }
    }

    fn box_size(self) -> i32 {
        match self {
            Kind::I | Kind::O => 4,
            _ => 3,
        }
    }

    /// Zellen fuer eine Rotation (0..4, im Uhrzeigersinn) relativ zur Box.
    pub fn cells(self, rot: u8) -> [(i32, i32); 4] {
        let mut c = self.base();
        if self == Kind::O {
            return c;
        }
        let n = self.box_size();
        for _ in 0..(rot % 4) {
            for p in c.iter_mut() {
                *p = (n - 1 - p.1, p.0);
            }
        }
        c
    }
}

/// SRS-Wandkicks (Standard-Tabelle, y nach oben). Index = Ausgangsrotation.
const KICKS_JLSTZ_CW: [[(i32, i32); 5]; 4] = [
    [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)], // 0 -> R
    [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],     // R -> 2
    [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],    // 2 -> L
    [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],  // L -> 0
];
const KICKS_JLSTZ_CCW: [[(i32, i32); 5]; 4] = [
    [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],    // 0 -> L
    [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],     // R -> 0
    [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)], // 2 -> R
    [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],  // L -> 2
];
const KICKS_I_CW: [[(i32, i32); 5]; 4] = [
    [(0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)],  // 0 -> R
    [(0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)],  // R -> 2
    [(0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)],  // 2 -> L
    [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)],  // L -> 0
];
const KICKS_I_CCW: [[(i32, i32); 5]; 4] = [
    [(0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)],  // 0 -> L
    [(0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)],  // R -> 0
    [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)],  // 2 -> R
    [(0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)],  // L -> 2
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Piece {
    pub kind: Kind,
    pub rot: u8,
    pub x: i32,
    pub y: i32,
}

impl Piece {
    pub fn spawn(kind: Kind) -> Piece {
        Piece { kind, rot: 0, x: 3, y: 0 }
    }

    pub fn blocks(&self) -> [(i32, i32); 4] {
        let mut c = self.kind.cells(self.rot);
        for p in c.iter_mut() {
            p.0 += self.x;
            p.1 += self.y;
        }
        c
    }

    pub fn moved(&self, dx: i32, dy: i32) -> Piece {
        Piece { x: self.x + dx, y: self.y + dy, ..*self }
    }

    pub fn with_rot(&self, rot: u8) -> Piece {
        Piece { rot: rot % 4, ..*self }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Board {
    pub cells: [[u8; W]; H],
}

impl Default for Board {
    fn default() -> Self {
        Board { cells: [[0; W]; H] }
    }
}

impl Board {
    pub fn filled(&self, x: i32, y: i32) -> bool {
        if x < 0 || x >= W as i32 || y >= H as i32 {
            return true; // Waende und Boden
        }
        if y < 0 {
            return false;
        }
        self.cells[y as usize][x as usize] != 0
    }

    /// Kollisionspruefung: passt der Stein an diese Stelle?
    pub fn fits(&self, p: &Piece) -> bool {
        p.blocks().iter().all(|&(x, y)| !self.filled(x, y))
    }

    /// Stein so weit wie moeglich fallen lassen.
    pub fn drop_position(&self, p: &Piece) -> Piece {
        let mut q = *p;
        while self.fits(&q.moved(0, 1)) {
            q = q.moved(0, 1);
        }
        q
    }

    pub fn lock(&mut self, p: &Piece) {
        for (x, y) in p.blocks() {
            if x >= 0 && (x as usize) < W && y >= 0 && (y as usize) < H {
                self.cells[y as usize][x as usize] = p.kind.id();
            }
        }
    }

    /// Volle Reihen entfernen, gibt die Anzahl zurueck.
    pub fn clear_lines(&mut self) -> u32 {
        let mut new = [[0u8; W]; H];
        let mut dst = H;
        let mut cleared = 0;
        for y in (0..H).rev() {
            if self.cells[y].iter().all(|&c| c != 0) {
                cleared += 1;
            } else {
                dst -= 1;
                new[dst] = self.cells[y];
            }
        }
        self.cells = new;
        cleared
    }

    /// Ragt etwas in die unsichtbaren Reihen? Dann ist das Spiel verloren.
    pub fn topped_out(&self) -> bool {
        self.cells[..HIDDEN].iter().any(|r| r.iter().any(|&c| c != 0))
    }
}

/// 7-Bag-Zufallsgenerator: jede Form kommt in jedem Block von 7 genau einmal.
struct Bag {
    rng: StdRng,
    queue: VecDeque<Kind>,
}

impl Bag {
    fn new(seed: u64) -> Bag {
        Bag { rng: StdRng::seed_from_u64(seed), queue: VecDeque::new() }
    }
    fn next(&mut self) -> Kind {
        if self.queue.is_empty() {
            let mut b = Kind::ALL;
            b.shuffle(&mut self.rng);
            self.queue.extend(b);
        }
        self.queue.pop_front().unwrap()
    }
}

pub const PREVIEW: usize = 3;

pub struct Game {
    pub board: Board,
    pub current: Piece,
    pub next: VecDeque<Kind>,
    pub hold: Option<Kind>,
    pub hold_used: bool,
    bag: Bag,
    pub score: u64,
    pub lines: u32,
    pub level: u32,
    pub pieces: u32,
    pub game_over: bool,
    pub last_clear: u32,
    gravity_timer: f32,
    lock_timer: f32,
    lock_resets: u32,
}

impl Game {
    pub fn new(seed: u64) -> Game {
        let mut bag = Bag::new(seed);
        let first = bag.next();
        let next = (0..PREVIEW).map(|_| bag.next()).collect();
        let mut g = Game {
            board: Board::default(),
            current: Piece::spawn(first),
            next,
            hold: None,
            hold_used: false,
            bag,
            score: 0,
            lines: 0,
            level: 1,
            pieces: 0,
            game_over: false,
            last_clear: 0,
            gravity_timer: 0.0,
            lock_timer: 0.0,
            lock_resets: 0,
        };
        g.enter_piece(first);
        g
    }

    /// Sekunden pro Reihe (Tetris-Guideline-Formel).
    pub fn gravity_interval(&self) -> f32 {
        let l = (self.level.min(20) - 1) as f32;
        (0.8 - l * 0.007).powf(l)
    }

    fn enter_piece(&mut self, kind: Kind) {
        self.current = Piece::spawn(kind);
        self.gravity_timer = 0.0;
        self.lock_timer = 0.0;
        self.lock_resets = 0;
        if !self.board.fits(&self.current) {
            self.game_over = true;
        } else if self.board.fits(&self.current.moved(0, 1)) {
            // Wie im Original sofort eine Reihe tiefer, damit der Stein sichtbar wird.
            self.current = self.current.moved(0, 1);
        }
    }

    fn spawn_next(&mut self) {
        let kind = self.next.pop_front().unwrap();
        self.next.push_back(self.bag.next());
        self.enter_piece(kind);
    }

    fn grounded(&self) -> bool {
        !self.board.fits(&self.current.moved(0, 1))
    }

    fn after_successful_move(&mut self) {
        if self.grounded() && self.lock_resets < MAX_LOCK_RESETS {
            self.lock_timer = 0.0;
            self.lock_resets += 1;
        }
    }

    pub fn move_horiz(&mut self, dx: i32) -> bool {
        if self.game_over {
            return false;
        }
        let p = self.current.moved(dx, 0);
        if self.board.fits(&p) {
            self.current = p;
            self.after_successful_move();
            true
        } else {
            false
        }
    }

    /// Drehen mit SRS-Wandkicks. dir = 1 im Uhrzeigersinn, -1 dagegen.
    pub fn rotate(&mut self, dir: i32) -> bool {
        if self.game_over || self.current.kind == Kind::O {
            return false;
        }
        let from = self.current.rot as usize;
        let to = ((from as i32 + dir).rem_euclid(4)) as u8;
        let table = match (self.current.kind, dir > 0) {
            (Kind::I, true) => &KICKS_I_CW[from],
            (Kind::I, false) => &KICKS_I_CCW[from],
            (_, true) => &KICKS_JLSTZ_CW[from],
            (_, false) => &KICKS_JLSTZ_CCW[from],
        };
        let rotated = self.current.with_rot(to);
        for &(kx, ky) in table.iter() {
            let cand = rotated.moved(kx, -ky); // Tabelle hat y nach oben
            if self.board.fits(&cand) {
                self.current = cand;
                self.after_successful_move();
                return true;
            }
        }
        false
    }

    pub fn soft_drop(&mut self) -> bool {
        if self.game_over {
            return false;
        }
        let p = self.current.moved(0, 1);
        if self.board.fits(&p) {
            self.current = p;
            self.score += 1;
            self.gravity_timer = 0.0;
            true
        } else {
            false
        }
    }

    /// Fallen lassen und sofort ablegen. Gibt die geloeschten Reihen zurueck.
    pub fn hard_drop(&mut self) -> u32 {
        if self.game_over {
            return 0;
        }
        let target = self.board.drop_position(&self.current);
        self.score += 2 * (target.y - self.current.y) as u64;
        self.current = target;
        self.lock_current()
    }

    pub fn hold(&mut self) {
        if self.game_over || self.hold_used {
            return;
        }
        let cur = self.current.kind;
        match self.hold.replace(cur) {
            Some(k) => self.enter_piece(k),
            None => self.spawn_next(),
        }
        self.hold_used = true;
    }

    fn lock_current(&mut self) -> u32 {
        self.board.lock(&self.current);
        let cleared = self.board.clear_lines();
        self.pieces += 1;
        self.last_clear = cleared;
        self.lines += cleared;
        self.score += [0, 100, 300, 500, 800][cleared as usize] * self.level as u64;
        self.level = 1 + self.lines / 10;
        self.hold_used = false;
        if self.board.topped_out() {
            self.game_over = true;
        } else {
            self.spawn_next();
        }
        cleared
    }

    /// Zeit weiterlaufen lassen: Schwerkraft und Lock-Verzoegerung.
    pub fn tick(&mut self, dt: f32) {
        if self.game_over {
            return;
        }
        if self.grounded() {
            self.lock_timer += dt;
            if self.lock_timer >= LOCK_DELAY {
                self.lock_current();
            }
            return;
        }
        self.lock_timer = 0.0;
        self.gravity_timer += dt;
        let interval = self.gravity_interval();
        while self.gravity_timer >= interval && !self.grounded() {
            self.gravity_timer -= interval;
            self.current = self.current.moved(0, 1);
        }
    }

    /// Fuer die KI: aktuellen Stein direkt in Rotation/Spalte setzen und fallen lassen.
    pub fn place(&mut self, rot: u8, x: i32) -> Option<u32> {
        let p = Piece { rot, x, ..Piece::spawn(self.current.kind) };
        if self.game_over || !self.board.fits(&p) {
            return None;
        }
        self.current = p;
        Some(self.hard_drop())
    }

    pub fn ghost(&self) -> Piece {
        self.board.drop_position(&self.current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_four_times_is_identity() {
        for k in Kind::ALL {
            let mut c4 = k.cells(4);
            let mut c0 = k.cells(0);
            c4.sort();
            c0.sort();
            assert_eq!(c0, c4);
        }
    }

    #[test]
    fn t_rotation_matches_srs() {
        let mut c = Kind::T.cells(1);
        c.sort();
        let mut e = [(1, 0), (1, 1), (2, 1), (1, 2)];
        e.sort();
        assert_eq!(c, e);
    }

    #[test]
    fn walls_and_floor_collide() {
        let b = Board::default();
        assert!(!b.fits(&Piece { kind: Kind::I, rot: 0, x: -1, y: 5 }));
        assert!(!b.fits(&Piece { kind: Kind::I, rot: 0, x: 7, y: 5 }));
        assert!(b.fits(&Piece { kind: Kind::I, rot: 0, x: 6, y: 5 }));
        assert!(!b.fits(&Piece { kind: Kind::O, rot: 0, x: 3, y: H as i32 - 1 }));
    }

    #[test]
    fn line_clear_shifts_down() {
        let mut b = Board::default();
        b.cells[H - 1] = [1; W];
        b.cells[H - 2][0] = 2;
        assert_eq!(b.clear_lines(), 1);
        assert_eq!(b.cells[H - 1][0], 2);
        assert!(b.cells[H - 2].iter().all(|&c| c == 0));
    }

    #[test]
    fn wall_kick_lets_i_rotate_at_wall() {
        let mut g = Game::new(1);
        g.current = Piece { kind: Kind::I, rot: 1, x: -2, y: 5 }; // senkrecht an der linken Wand
        assert!(g.board.fits(&g.current));
        assert!(g.rotate(1));
        assert!(g.board.fits(&g.current));
    }

    #[test]
    fn hard_drop_clears_tetris() {
        let mut g = Game::new(3);
        for y in H - 4..H {
            for x in 1..W {
                g.board.cells[y][x] = 1;
            }
        }
        g.current = Piece { kind: Kind::I, rot: 1, x: -2, y: 2 };
        assert_eq!(g.hard_drop(), 4);
        assert_eq!(g.lines, 4);
        assert_eq!(g.score, 800 + 2 * (H as u64 - 4 - 2));
    }

    #[test]
    fn bag_contains_all_seven() {
        let mut bag = Bag::new(42);
        let mut seen: Vec<Kind> = (0..7).map(|_| bag.next()).collect();
        seen.sort_by_key(|k| k.id());
        assert_eq!(seen, Kind::ALL.to_vec());
    }
}
