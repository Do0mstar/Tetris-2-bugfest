//! Fenster, Zeichnen und Tastatur (macroquad). Enthaelt keine Spielregeln.

use crate::adapter::{self, Adapter};
use crate::ai::{self, Brain, Model, Placement, Policy};
use crate::lab::Lab;
use crate::train::Background;
use crate::game::{Game, Kind, Piece, HIDDEN, H, W};
use macroquad::prelude::*;

const CELL: f32 = 30.0;
const BX: f32 = 30.0;
const BY: f32 = 30.0;
const PX: f32 = BX + CELL * W as f32 + 30.0;
/// Linke Kante der Lern-Anzeige.
const LX: f32 = 600.0;
const MODEL_PATH: &str = "model.json";
const ADAPTER_PATH: &str = "model_adapter.json";

const DAS: f32 = 0.16;
const ARR: f32 = 0.045;
const SOFT_DROP_RATE: f32 = 0.03;

/// Wartezeit zwischen KI-Aktionen; 0 = Turbo (ganze Steine sofort).
const AI_SPEEDS: [f32; 5] = [0.25, 0.1, 0.04, 0.012, 0.0];

pub fn window_conf() -> Conf {
    Conf {
        window_title: "Tetris (Rust)".to_owned(),
        window_width: 1250,
        window_height: 790,
        window_resizable: false,
        ..Default::default()
    }
}

fn kind_color(id: u8) -> Color {
    match id {
        1 => Color::from_rgba(0, 220, 230, 255),   // I
        2 => Color::from_rgba(240, 210, 0, 255),   // O
        3 => Color::from_rgba(170, 60, 220, 255),  // T
        4 => Color::from_rgba(60, 210, 80, 255),   // S
        5 => Color::from_rgba(230, 50, 60, 255),   // Z
        6 => Color::from_rgba(40, 90, 230, 255),   // J
        7 => Color::from_rgba(240, 140, 20, 255),  // L
        _ => GRAY,
    }
}

fn draw_cell(x: f32, y: f32, color: Color, size: f32) {
    draw_rectangle(x + 1.0, y + 1.0, size - 2.0, size - 2.0, color);
    let light = Color::new(1.0, 1.0, 1.0, 0.25);
    draw_rectangle(x + 1.0, y + 1.0, size - 2.0, 3.0, light);
}

fn draw_piece_at(p: &Piece, color: Color) {
    for (x, y) in p.blocks() {
        if y >= HIDDEN as i32 {
            draw_cell(BX + x as f32 * CELL, BY + (y - HIDDEN as i32) as f32 * CELL, color, CELL);
        }
    }
}

fn draw_mini(kind: Kind, x: f32, y: f32, size: f32) {
    for (cx, cy) in kind.cells(0) {
        draw_cell(x + cx as f32 * size, y + cy as f32 * size, kind_color(kind.id()), size);
    }
}

struct Input {
    das_dir: i32,
    das_timer: f32,
    arr_timer: f32,
    soft_timer: f32,
}

/// Was die KI bei ihrem letzten Stein abgewogen hat (fuer die Lern-Anzeige).
struct Decision {
    options: usize,
    value: f32,
    worst: f32,
    reward: f32,
    lines: u32,
    new_holes: i32,
    holes: u32,
    height: u32,
    bumpiness: u32,
}

struct AiState {
    last: Option<Decision>,
    on: bool,
    speed: usize,
    timer: f32,
    plan: Option<(u32, Placement)>,
    policy: Policy,
    /// V: fuer jede Platzierung auch den naechsten Stein (Vorschau) durchprobieren.
    lookahead: bool,
    /// Vorschau-Adapter aus model_adapter.json (falls vorhanden) und ob er benutzt wird (A).
    adapter: Option<Adapter>,
    adapter_on: bool,
    bg: Background,
    games: u32,
    best_lines: u32,
    restart_timer: f32,
}


pub async fn run() {
    let mut game = Game::new(macroquad::miniquad::date::now() as u64);
    let mut input = Input { das_dir: 0, das_timer: 0.0, arr_timer: 0.0, soft_timer: 0.0 };
    let mut ai = AiState {
        on: false,
        speed: 2,
        timer: 0.0,
        plan: None,
        policy: Policy::Heuristic,
        lookahead: true,
        adapter: adapter::load(ADAPTER_PATH),
        adapter_on: false,
        bg: Background::start(MODEL_PATH),
        games: 0,
        last: None,
        best_lines: 0,
        restart_timer: 0.0,
    };
    let mut paused = false;
    let mut lab = Lab::new();
    prevent_quit(); // Fenster-X: erst Modell speichern, dann beenden

    loop {
        let dt = get_frame_time().min(0.1);

        // --- Globale Tasten ---
        if is_key_pressed(KeyCode::Escape) || is_quit_requested() {
            ai.bg.stop(); // speichert das Modell
            break;
        }
        // Neuestes Netz aus dem Hintergrund-Training uebernehmen
        if let Some(net) = ai.bg.take_net() {
            ai.policy = Policy::Net(net); // gilt ab dem naechsten Stein
        }
        if is_key_pressed(KeyCode::R) {
            game = Game::new(macroquad::miniquad::date::now() as u64);
            ai.plan = None;
        }
        if is_key_pressed(KeyCode::P) {
            paused = !paused;
        }
        if is_key_pressed(KeyCode::K) {
            ai.on = !ai.on;
            ai.plan = None;
        }
        if is_key_pressed(KeyCode::H) {
            lab.tip = !lab.tip;
        }
        if is_key_pressed(KeyCode::T) {
            ai.bg.set_paused(!ai.bg.paused());
        }
        if is_key_pressed(KeyCode::V) {
            ai.lookahead = !ai.lookahead;
            ai.plan = None;
        }
        if is_key_pressed(KeyCode::A) {
            if ai.adapter.is_none() {
                ai.adapter = adapter::load(ADAPTER_PATH); // vielleicht inzwischen trainiert
            }
            ai.adapter_on = !ai.adapter_on && ai.adapter.is_some();
            ai.plan = None;
        }
        if is_key_pressed(KeyCode::Equal) || is_key_pressed(KeyCode::KpAdd) || is_key_pressed(KeyCode::RightBracket) {
            ai.speed = (ai.speed + 1).min(AI_SPEEDS.len() - 1);
        }
        if is_key_pressed(KeyCode::Minus) || is_key_pressed(KeyCode::KpSubtract) || is_key_pressed(KeyCode::Slash) {
            ai.speed = ai.speed.saturating_sub(1);
        }

        if !paused && !game.game_over {
            if ai.on {
                ai_update(&mut game, &mut ai, dt);
            } else {
                player_update(&mut game, &mut input, dt);
                game.tick(dt);
            }
        }

        if game.game_over && ai.on {
            ai.restart_timer += dt;
            if ai.restart_timer > 1.5 {
                ai.games += 1;
                ai.best_lines = ai.best_lines.max(game.lines);
                game = Game::new(macroquad::miniquad::date::now() as u64 ^ ai.games as u64);
                ai.plan = None;
                ai.restart_timer = 0.0;
            }
        }

        lab.track_player(&game, &ai.policy, ai.on);

        draw(&game, &ai, paused);
        lab.draw_tip(ai.on);
        lab.ui(&game, &ai.bg, ai.on);
        next_frame().await;
    }
}

fn player_update(game: &mut Game, input: &mut Input, dt: f32) {
    // Seitwaerts mit Auto-Wiederholung (DAS/ARR)
    let left = is_key_down(KeyCode::Left);
    let right = is_key_down(KeyCode::Right);
    let dir = if is_key_pressed(KeyCode::Left) {
        -1
    } else if is_key_pressed(KeyCode::Right) {
        1
    } else if left && !right {
        -1
    } else if right && !left {
        1
    } else {
        0
    };
    if dir != input.das_dir {
        input.das_dir = dir;
        input.das_timer = 0.0;
        input.arr_timer = 0.0;
        if dir != 0 {
            game.move_horiz(dir);
        }
    } else if dir != 0 {
        input.das_timer += dt;
        if input.das_timer >= DAS {
            input.arr_timer += dt;
            while input.arr_timer >= ARR {
                input.arr_timer -= ARR;
                if !game.move_horiz(dir) {
                    break;
                }
            }
        }
    }

    if is_key_pressed(KeyCode::Up) || is_key_pressed(KeyCode::X) {
        game.rotate(1);
    }
    // Z und Y, weil sie auf deutscher und englischer Tastatur vertauscht sind
    if is_key_pressed(KeyCode::Z) || is_key_pressed(KeyCode::Y) || is_key_pressed(KeyCode::LeftControl) {
        game.rotate(-1);
    }
    if is_key_pressed(KeyCode::C) || is_key_pressed(KeyCode::LeftShift) {
        game.hold();
    }
    if is_key_pressed(KeyCode::Space) {
        game.hard_drop();
        input.soft_timer = 0.0;
        return;
    }
    if is_key_down(KeyCode::Down) {
        input.soft_timer += dt;
        if is_key_pressed(KeyCode::Down) {
            game.soft_drop();
            input.soft_timer = 0.0;
        }
        while input.soft_timer >= SOFT_DROP_RATE {
            input.soft_timer -= SOFT_DROP_RATE;
            game.soft_drop();
        }
    } else {
        input.soft_timer = 0.0;
    }
}

fn ai_update(game: &mut Game, ai: &mut AiState, dt: f32) {
    let interval = AI_SPEEDS[ai.speed];
    if interval == 0.0 {
        // Turbo: mehrere ganze Steine pro Bild (mit Vorausschau weniger, sie rechnet ~30x mehr)
        for _ in 0..if ai.lookahead { 6 } else { 20 } {
            if game.game_over {
                break;
            }
            match decide(ai, game) {
                Some(p) => {
                    game.place(p.rot, p.x);
                }
                None => break,
            }
        }
        ai.plan = None;
        return;
    }

    let need_plan = match &ai.plan {
        Some((n, _)) => *n != game.pieces,
        None => true,
    };
    if need_plan {
        match decide(ai, game) {
            Some(p) => ai.plan = Some((game.pieces, p)),
            None => {
                game.hard_drop();
                return;
            }
        }
    }

    ai.timer += dt;
    while ai.timer >= interval && !game.game_over {
        ai.timer -= interval;
        let target = ai.plan.as_ref().unwrap().1.clone();
        // Sichtbar Schritt fuer Schritt: erst drehen, dann schieben, dann fallen lassen.
        let ok = if game.current.rot != target.rot {
            game.rotate(1)
        } else if game.current.x < target.x {
            game.move_horiz(1)
        } else if game.current.x > target.x {
            game.move_horiz(-1)
        } else {
            game.hard_drop();
            ai.timer = 0.0;
            break;
        };
        if !ok {
            // Weg blockiert: direkt an die Zielposition setzen
            game.place(target.rot, target.x).or_else(|| Some(game.hard_drop()));
            ai.timer = 0.0;
            break;
        }
    }
}

/// Alle Platzierungen bewerten, die beste waehlen und festhalten, warum.
fn decide(ai: &mut AiState, game: &Game) -> Option<Placement> {
    let holes_before = ai::stats(&game.board).holes;
    let preview: Vec<Kind> = game.next.iter().copied().collect();
    let model = match (&ai.adapter, ai.adapter_on, &ai.policy) {
        (Some(ad), true, _) => Some(Model::Adapted(ad)),
        (_, _, Policy::Net(net)) => Some(Model::Base(net)),
        _ => None,
    };
    let scored: Vec<(f32, Placement)> = match model {
        Some(model) => Brain { model, lookahead: ai.lookahead }.scored(&game.board, game.current.kind, &preview),
        None => ai::placements(&game.board, game.current.kind)
            .into_iter()
            .map(|p| (ai.policy.score(&p, holes_before), p))
            .collect(),
    };
    let options = scored.len();
    let worst = scored.iter().map(|s| s.0).fold(f32::INFINITY, f32::min);
    let (value, best) = scored.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))?;
    ai.last = Some(Decision {
        options,
        value,
        worst,
        reward: ai::reward(&best, holes_before),
        lines: best.lines,
        new_holes: best.stats.holes as i32 - holes_before as i32,
        holes: best.stats.holes,
        height: best.stats.max_height,
        bumpiness: best.stats.bumpiness,
    });
    Some(best)
}

fn draw_learning(ai: &AiState) {
    let dim = Color::from_rgba(150, 150, 170, 255);
    let head = Color::from_rgba(255, 220, 120, 255);
    let st = ai.bg.status();
    let mut y = BY + 14.0;
    draw_text("SO LERNT DIE KI", LX, y, 22.0, head);

    // 1. Lernkurve
    y += 30.0;
    draw_text("1. Lernkurve: Reihen pro Trainingsspiel", LX, y, 16.0, WHITE);
    let (cx, cy, cw, ch) = (LX, y + 8.0, 290.0, 110.0);
    draw_rectangle(cx, cy, cw, ch, Color::from_rgba(28, 28, 42, 255));
    if !st.history.is_empty() {
        let max = (*st.history.iter().max().unwrap()).max(1) as f32;
        let bw = cw / 150.0;
        for (i, &l) in st.history.iter().enumerate() {
            let h = (l as f32 / max) * (ch - 4.0);
            draw_rectangle(cx + i as f32 * bw, cy + ch - h, bw.max(1.0), h, Color::from_rgba(120, 230, 140, 255));
        }
        draw_text(&format!("max {}", max as u32), cx + 4.0, cy + 14.0, 14.0, dim);
    } else {
        draw_text("sammelt noch Erfahrung ...", cx + 8.0, cy + 60.0, 16.0, dim);
    }
    y = cy + ch + 18.0;
    draw_text(&format!("Trainingsspiele: {}  Schnitt: {:.0}", st.episode, st.avg_lines), LX, y, 15.0, dim);
    y += 17.0;
    draw_text(&format!("Lernschritte: {}  Erinnerungen: {}", st.train_steps, st.replay_len), LX, y, 15.0, dim);
    y += 17.0;
    draw_text(&format!("Ausprobieren (Zufall): {:.1} %", st.eps * 100.0), LX, y, 15.0, dim);

    // 2. Letzte Entscheidung
    y += 32.0;
    draw_text("2. Letzter Stein im Fenster", LX, y, 16.0, WHITE);
    y += 20.0;
    match &ai.last {
        Some(d) => {
            let lines = [
                format!("{} Moeglichkeiten bewertet", d.options),
                format!("beste Bewertung {:.1}, schlechteste {:.1}", d.value, d.worst),
                format!("Brett danach: Loecher {}, Hoehe {}", d.holes, d.height),
                format!("              Unebenheit {}", d.bumpiness),
            ];
            for l in lines {
                draw_text(&l, LX, y, 15.0, dim);
                y += 17.0;
            }
            // 3. Belohnung
            y += 15.0;
            draw_text("3. Belohnung fuer diesen Zug", LX, y, 16.0, WHITE);
            y += 20.0;
            let parts = [
                ("+1 ueberlebt".to_string(), true),
                (
                    format!("+{:.0} fuer {} Reihe(n)", ai::reward_cfg::line_bonus() * (d.lines * d.lines) as f32, d.lines),
                    d.lines > 0,
                ),
                (
                    format!("{:+.1} fuer neue Loecher", -ai::reward_cfg::hole_penalty() * d.new_holes as f32),
                    d.new_holes != 0,
                ),
            ];
            for (t, active) in parts {
                draw_text(&t, LX, y, 15.0, if active { WHITE } else { dim });
                y += 17.0;
            }
            draw_text(&format!("= {:+.0}", d.reward), LX, y, 18.0, head);
        }
        None => {
            draw_text("K druecken, dann spielt die KI", LX, y, 15.0, dim);
        }
    }
}

fn draw(game: &Game, ai: &AiState, paused: bool) {
    clear_background(Color::from_rgba(18, 18, 28, 255));
    draw_learning(ai);

    // Spielfeld
    draw_rectangle(BX, BY, CELL * W as f32, CELL * (H - HIDDEN) as f32, Color::from_rgba(28, 28, 42, 255));
    for x in 0..=W {
        let fx = BX + x as f32 * CELL;
        draw_line(fx, BY, fx, BY + CELL * (H - HIDDEN) as f32, 1.0, Color::from_rgba(40, 40, 58, 255));
    }
    for y in 0..=(H - HIDDEN) {
        let fy = BY + y as f32 * CELL;
        draw_line(BX, fy, BX + CELL * W as f32, fy, 1.0, Color::from_rgba(40, 40, 58, 255));
    }
    for y in HIDDEN..H {
        for x in 0..W {
            let c = game.board.cells[y][x];
            if c != 0 {
                draw_cell(BX + x as f32 * CELL, BY + (y - HIDDEN) as f32 * CELL, kind_color(c), CELL);
            }
        }
    }
    if !game.game_over {
        let mut ghost = kind_color(game.current.kind.id());
        ghost.a = 0.22;
        draw_piece_at(&game.ghost(), ghost);
        draw_piece_at(&game.current, kind_color(game.current.kind.id()));
    }
    draw_rectangle_lines(BX - 2.0, BY - 2.0, CELL * W as f32 + 4.0, CELL * (H - HIDDEN) as f32 + 4.0, 2.0, LIGHTGRAY);

    // Seitenleiste
    let white = WHITE;
    let dim = Color::from_rgba(150, 150, 170, 255);
    draw_text("NAECHSTE", PX, BY + 14.0, 22.0, dim);
    for (i, k) in game.next.iter().enumerate() {
        draw_mini(*k, PX + 10.0, BY + 28.0 + i as f32 * 55.0, 20.0);
    }
    draw_text("HALTEN (C)", PX, BY + 210.0, 22.0, dim);
    if let Some(h) = game.hold {
        draw_mini(h, PX + 10.0, BY + 224.0, 20.0);
    }

    let mut y = BY + 310.0;
    for (label, val) in [
        ("Punkte", game.score.to_string()),
        ("Reihen", game.lines.to_string()),
        ("Level", game.level.to_string()),
        ("Steine", game.pieces.to_string()),
    ] {
        draw_text(label, PX, y, 20.0, dim);
        draw_text(&val, PX + 80.0, y, 24.0, white);
        y += 28.0;
    }

    y += 10.0;
    let mode = if ai.on { "KI spielt" } else { "Du spielst" };
    draw_text(mode, PX, y, 26.0, if ai.on { Color::from_rgba(120, 220, 255, 255) } else { white });
    y += 22.0;
    draw_text(&format!("KI: {}", ai.policy.name()), PX, y, 16.0, dim);
    let on_off = |b: bool| if b { "an" } else { "aus" };
    let green = Color::from_rgba(120, 230, 140, 255);
    y += 20.0;
    draw_text(
        &format!("Vorausschau (V): {}", on_off(ai.lookahead)),
        PX,
        y,
        16.0,
        if ai.lookahead { green } else { dim },
    );
    y += 18.0;
    let ad_text = match &ai.adapter {
        None => "Adapter (A): keine Datei".to_string(),
        Some(_) if ai.adapter_on => "Adapter (A): an".to_string(),
        Some(_) => "Adapter (A): aus".to_string(),
    };
    draw_text(&ad_text, PX, y, 16.0, if ai.adapter_on { green } else { dim });
    if ai.on {
        y += 20.0;
        let speed = if AI_SPEEDS[ai.speed] == 0.0 { "Turbo".to_string() } else { format!("{}/5", ai.speed + 1) };
        draw_text(&format!("Tempo {speed}  (+/-)"), PX, y, 16.0, dim);
        y += 20.0;
        draw_text(&format!("Spiele {}  Rekord {}", ai.games, ai.best_lines.max(game.lines)), PX, y, 16.0, dim);
    }

    // Hintergrund-Training
    let st = ai.bg.status();
    y += 30.0;
    let (t, c) = if ai.bg.paused() {
        ("Training pausiert (T)", Color::from_rgba(240, 180, 80, 255))
    } else {
        ("Training laeuft (T)", Color::from_rgba(120, 230, 140, 255))
    };
    draw_text(t, PX, y, 18.0, c);
    y += 20.0;
    draw_text(&format!("Spiel {}  Explor. {:.3}", st.episode, st.eps), PX, y, 16.0, dim);
    y += 18.0;
    draw_text(&format!("Schnitt {:.0} Reihen  Rek. {}", st.avg_lines, st.best_lines), PX, y, 16.0, dim);
    y += 18.0;
    let saved = match st.last_save {
        Some(t) => format!("gespeichert vor {}s", t.elapsed().as_secs()),
        None if st.fresh => "neues Modell".to_string(),
        None => "model.json geladen".to_string(),
    };
    draw_text(&saved, PX, y, 16.0, dim);

    let help = [
        "<- -> schieben",
        "Hoch/X drehen",
        "Y/Z gegen Uhrzeiger",
        "Runter weich fallen",
        "Leertaste fallen",
        "K KI an/aus  T Training",
        "V Vorausschau  A Adapter",
        "H KI-Tipp (Labor rechts)",
        "P Pause  R Neustart",
    ];
    let mut hy = y + 30.0;
    for line in help {
        draw_text(line, PX, hy, 16.0, dim);
        hy += 18.0;
    }

    if paused || game.game_over {
        draw_rectangle(BX, BY + 250.0, CELL * W as f32, 90.0, Color::new(0.0, 0.0, 0.0, 0.75));
        let (t1, t2) = if game.game_over { ("GAME OVER", "R = Neustart") } else { ("PAUSE", "P = weiter") };
        draw_text(t1, BX + 70.0, BY + 290.0, 40.0, WHITE);
        draw_text(t2, BX + 90.0, BY + 322.0, 22.0, LIGHTGRAY);
    }
}
