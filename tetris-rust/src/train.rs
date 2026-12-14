//! Training: Deep-Q-Learning auf dem Brett nach der Platzierung, mit Erfahrungsspeicher (Replay),
//! Ziel-Netz und abnehmender Exploration.
//!
//! `Trainer` ist der eigentliche Lerner. Er laeuft entweder per `train`-Befehl ohne Fenster
//! oder als `Background`-Thread dauerhaft neben dem Fenster.

use crate::adapter::{self, Adapter, VecAdam};
use crate::ai::{self, Brain, Features, Model, GAMMA, NF};
use crate::game::{Game, Kind};
use crate::nn::{Adam, Mlp};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub struct Options {
    pub episodes: usize,
    pub out: String,
    pub resume: bool,
    pub max_pieces: u32,
}

const REPLAY_CAP: usize = 30_000;
const REPLAY_MIN: usize = 2_000;
const BATCH: usize = 128;
const TARGET_SYNC: usize = 500;
const EPS_END: f32 = 0.001;
/// Wie viele Spiele einer Episode-Statistik gemittelt werden.
const WINDOW: usize = 50;

struct Transition {
    s: Features,
    /// Stein, der nach Brett s als naechstes kam (nur der Adapter nutzt das).
    up: Option<Kind>,
    r: f32,
    s2: Features,
    up2: Option<Kind>,
    done: bool,
}

/// Lernt nur den Vorschau-Adapter; das Basisnetz darin bleibt eingefroren.
struct AdapterLearner {
    ad: Adapter,
    target: Adapter,
    opt: VecAdam,
}

pub struct Trainer {
    /// Basisnetz. Im Adapter-Modus nur eine Kopie, die nicht trainiert wird.
    pub net: Mlp,
    adapter: Option<AdapterLearner>,
    target: Mlp,
    adam: Adam,
    replay: Vec<Transition>,
    replay_pos: usize,
    rng: StdRng,
    pub episode: usize,
    pub train_steps: usize,
    pub last_loss: f32,
    /// Exploration faellt linear von eps_start auf EPS_END ueber explore_episodes.
    eps_start: f32,
    explore_episodes: usize,
    pub recent_lines: Vec<u32>,
    pub recent_pieces: Vec<u32>,
    pub best_lines: u32,
    /// Reihen jedes Trainingsspiels (die letzten HISTORY), fuer die Lernkurve im Fenster.
    pub history: Vec<u32>,
}

const HISTORY: usize = 150;

impl Trainer {
    /// Mit vorhandenem Netz weitermachen (wenig Exploration) oder neu anfangen.
    pub fn new(existing: Option<Mlp>, fresh_explore_episodes: usize) -> Trainer {
        let mut rng = StdRng::from_entropy();
        let (net, eps_start, explore) = match existing {
            Some(m) => (m, 0.05, 50),
            None => (Mlp::new(&[NF, 32, 32, 1], &mut rng), 1.0, fresh_explore_episodes.max(1)),
        };
        Trainer {
            adapter: None,
            target: net.clone(),
            adam: Adam::new(&net, 1e-3),
            net,
            replay: Vec::new(),
            replay_pos: 0,
            rng,
            episode: 0,
            train_steps: 0,
            last_loss: 0.0,
            eps_start,
            explore_episodes: explore,
            recent_lines: Vec::new(),
            recent_pieces: Vec::new(),
            best_lines: 0,
            history: Vec::new(),
        }
    }

    /// Nur den Adapter trainieren; seine eingefrorene Basis bleibt unveraendert.
    pub fn for_adapter(ad: Adapter) -> Trainer {
        let mut tr = Trainer::new(Some(ad.base.clone()), 1);
        tr.adapter = Some(AdapterLearner { target: ad.clone(), opt: VecAdam::new(&ad, 1e-3), ad });
        tr
    }

    pub fn adapter(&self) -> Option<&Adapter> {
        self.adapter.as_ref().map(|a| &a.ad)
    }

    pub fn eps(&self) -> f32 {
        if let Some(e) = eps_override() {
            return e;
        }
        let frac = (self.episode as f32 / self.explore_episodes as f32).min(1.0);
        self.eps_start + (EPS_END - self.eps_start) * frac
    }

    pub fn avg_lines(&self) -> f32 {
        if self.recent_lines.is_empty() {
            return 0.0;
        }
        self.recent_lines.iter().sum::<u32>() as f32 / self.recent_lines.len() as f32
    }

    pub fn avg_pieces(&self) -> f32 {
        if self.recent_pieces.is_empty() {
            return 0.0;
        }
        self.recent_pieces.iter().sum::<u32>() as f32 / self.recent_pieces.len() as f32
    }

    fn push(&mut self, t: Transition) {
        if self.replay.len() < REPLAY_CAP {
            self.replay.push(t);
        } else {
            self.replay[self.replay_pos] = t;
            self.replay_pos = (self.replay_pos + 1) % REPLAY_CAP;
        }
    }

    fn learn(&mut self) {
        if self.replay.len() < REPLAY_MIN {
            return;
        }
        self.train_steps += 1;
        let sync = self.train_steps % TARGET_SYNC == 0;
        if let Some(al) = &mut self.adapter {
            let target = &al.target;
            let batch: Vec<(Vec<f32>, Option<Kind>, f32)> = self
                .replay
                .choose_multiple(&mut self.rng, BATCH)
                .map(|t| {
                    let y = if t.done { t.r } else { t.r + GAMMA * target.predict(&t.s2, t.up2) };
                    (t.s.to_vec(), t.up, y)
                })
                .collect();
            self.last_loss = al.ad.train_batch(&batch, &mut al.opt);
            if sync {
                al.target = al.ad.clone();
            }
            return;
        }
        let target = &self.target;
        let batch: Vec<(Vec<f32>, f32)> = self
            .replay
            .choose_multiple(&mut self.rng, BATCH)
            .map(|t| {
                let y = if t.done { t.r } else { t.r + GAMMA * target.predict(&t.s2) };
                (t.s.to_vec(), y)
            })
            .collect();
        self.last_loss = self.net.train_batch(&batch, &mut self.adam);
        if sync {
            self.target = self.net.clone();
        }
    }

    /// Ein ganzes Spiel spielen und dabei lernen. `keep_going` wird nach jedem Stein gefragt;
    /// gibt es false zurueck, bricht die Episode ab (ohne sie zu zaehlen).
    pub fn run_episode(&mut self, max_pieces: u32, keep_going: &mut dyn FnMut(&Trainer) -> bool) -> bool {
        let eps = self.eps();
        let mut game = Game::new(self.rng.gen());
        // Voriges Brett und der Stein, der danach kam
        let mut prev: Option<(Features, Option<Kind>)> = None;
        let end = |s, up| Transition { s, up, r: ai::game_over_penalty(), s2: [0.0; NF], up2: None, done: true };

        while !game.game_over && game.pieces < max_pieces {
            let ps = ai::placements(&game.board, game.current.kind);
            if ps.is_empty() {
                if let Some((s, up)) = prev {
                    self.push(end(s, up));
                }
                break;
            }
            let preview: Vec<Kind> = game.next.iter().copied().collect();
            let up = preview.first().copied();
            let holes = ai::stats(&game.board).holes;
            let model = match &self.adapter {
                Some(al) => Model::Adapted(&al.ad),
                None => Model::Base(&self.net),
            };
            let brain = Brain { model, lookahead: false };
            let i = ai::choose(&brain, &ps, holes, &preview, eps, &mut self.rng);
            let p = &ps[i];
            let r = ai::reward(p, holes);
            // Wert des vorigen Bretts = diese Belohnung + Wert des neuen Bretts
            if let Some((s, sup)) = prev {
                self.push(Transition { s, up: sup, r, s2: p.feats, up2: up, done: p.game_over });
            }
            game.place(p.rot, p.x);
            if game.game_over && !p.game_over {
                // Naechster Stein passte nicht mehr hinein
                self.push(end(p.feats, up));
            }
            prev = Some((p.feats, up));
            self.learn();
            if !keep_going(self) {
                return false;
            }
        }

        self.episode += 1;
        self.best_lines = self.best_lines.max(game.lines);
        self.recent_lines.push(game.lines);
        self.recent_pieces.push(game.pieces);
        self.history.push(game.lines);
        if self.history.len() > HISTORY {
            self.history.remove(0);
        }
        if self.recent_lines.len() > WINDOW {
            self.recent_lines.remove(0);
            self.recent_pieces.remove(0);
        }
        true
    }
}

/// `train`-Befehl: feste Anzahl Episoden ohne Fenster.
pub fn run(opt: Options) {
    let existing = if opt.resume { ai::load_model(&opt.out) } else { None };
    if existing.is_some() {
        println!("Setze Training mit {} fort.", opt.out);
    }
    let mut tr = Trainer::new(existing, opt.episodes * 3 / 4);
    let mut best_avg = 0.0f32;
    let started = Instant::now();

    println!(
        "Training: {} Episoden, Modell -> {} (Strg+C bricht ab, Zwischenstaende werden gespeichert)",
        opt.episodes, opt.out
    );

    for ep in 0..opt.episodes {
        tr.run_episode(opt.max_pieces, &mut |_| true);

        if (ep + 1) % 25 == 0 || ep + 1 == opt.episodes {
            let avg_l = tr.avg_lines();
            println!(
                "Episode {:>5}/{}  eps {:.3}  Reihen avg {:>7.1} max {:>6}  Steine avg {:>7.1}  Loss {:>8.3}  {:>5.0}s",
                ep + 1,
                opt.episodes,
                tr.eps(),
                avg_l,
                tr.recent_lines.iter().max().unwrap(),
                tr.avg_pieces(),
                tr.last_loss,
                started.elapsed().as_secs_f32()
            );
            if let Err(e) = ai::save_model(&tr.net, &opt.out) {
                eprintln!("Konnte Modell nicht speichern: {e}");
            }
            if avg_l > best_avg && tr.eps() < 0.1 {
                best_avg = avg_l;
                let _ = ai::save_model(&tr.net, &opt.out.replace(".json", "_best.json"));
            }
        }
    }
    println!("Fertig. Modell gespeichert in {}", opt.out);
}

pub struct AdapterOptions {
    pub episodes: usize,
    /// Basismodell, wird nur gelesen.
    pub base: String,
    pub out: String,
    pub resume: bool,
    pub max_pieces: u32,
    pub rank: usize,
}

/// `train-adapter`-Befehl: Basismodell einfrieren und nur den Vorschau-Adapter lernen.
pub fn run_adapter(opt: AdapterOptions) {
    let ad = match (opt.resume, adapter::load(&opt.out)) {
        (true, Some(ad)) => {
            println!("Setze Adapter-Training mit {} fort (Basis darin eingefroren).", opt.out);
            ad
        }
        _ => {
            let Some(base) = ai::load_model(&opt.base) else {
                eprintln!("Kein Basismodell unter {}.", opt.base);
                return;
            };
            let ad = Adapter::new(base, opt.rank, &mut StdRng::from_entropy());
            println!(
                "Neuer Adapter (Rang {}, {} Zahlen) auf eingefrorener Kopie von {}.",
                opt.rank,
                ad.param_count(),
                opt.base
            );
            ad
        }
    };
    let mut tr = Trainer::for_adapter(ad);
    let started = Instant::now();
    let best_path = opt.out.replace(".json", "_best.json");
    let mut best_avg = 0.0f32;
    for ep in 0..opt.episodes {
        tr.run_episode(opt.max_pieces, &mut |_| true);
        if (ep + 1) % 25 == 0 || ep + 1 == opt.episodes {
            let avg_l = tr.avg_lines();
            println!(
                "Episode {:>5}/{}  Reihen avg {:>7.1}  Steine avg {:>7.1}  Loss {:>8.3}  {:>5.0}s",
                ep + 1,
                opt.episodes,
                avg_l,
                tr.avg_pieces(),
                tr.last_loss,
                started.elapsed().as_secs_f32()
            );
            let ad = tr.adapter().unwrap();
            if let Err(e) = adapter::save(ad, &opt.out) {
                eprintln!("Konnte Adapter nicht speichern: {e}");
            }
            if avg_l > best_avg {
                best_avg = avg_l;
                let _ = adapter::save(ad, &best_path);
            }
        }
    }
    println!("Fertig. Adapter gespeichert in {} (Basismodell unveraendert).", opt.out);
}

/// Ein Spiel mit fester Startzahl spielen, gibt Reihen und "Limit erreicht" zurueck.
pub fn play(brain: &Brain, seed: u64, max_pieces: u32) -> (u32, bool) {
    let mut game = Game::new(seed);
    while !game.game_over && game.pieces < max_pieces {
        let preview: Vec<Kind> = game.next.iter().copied().collect();
        match brain.best(&game.board, game.current.kind, &preview) {
            Some(p) => {
                game.place(p.rot, p.x);
            }
            None => break,
        }
    }
    (game.lines, !game.game_over)
}

/// `compare`-Befehl: alle Varianten auf denselben Spielen (gleiche Steinfolgen) vergleichen.
pub fn compare(models: &[String], adapters: &[String], games: usize, max_pieces: u32) {
    let nets: Vec<(String, Mlp)> =
        models.iter().filter_map(|m| ai::load_model(m).map(|n| (m.clone(), n))).collect();
    let ads: Vec<(String, Adapter)> =
        adapters.iter().filter_map(|a| adapter::load(a).map(|n| (a.clone(), n))).collect();
    let mut configs: Vec<(String, Brain)> = Vec::new();
    for (name, net) in &nets {
        for la in [false, true] {
            let label = format!("{name}{}", if la { " + Vorausschau" } else { "" });
            configs.push((label, Brain { model: Model::Base(net), lookahead: la }));
        }
    }
    for (name, ad) in &ads {
        configs.push((format!("{name}: nur eingefrorene Basis"), Brain { model: Model::Base(&ad.base), lookahead: false }));
        for la in [false, true] {
            let label = format!("{name}: Basis + Adapter{}", if la { " + Vorausschau" } else { "" });
            configs.push((label, Brain { model: Model::Adapted(ad), lookahead: la }));
        }
    }
    println!("{games} Spiele je Variante, hoechstens {max_pieces} Steine, gleiche Steinfolgen fuer alle.\n");
    for (label, brain) in &configs {
        let t = Instant::now();
        let res: Vec<(u32, bool)> = std::thread::scope(|sc| {
            let hs: Vec<_> =
                (0..games).map(|g| sc.spawn(move || play(brain, 10_000 + g as u64, max_pieces))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let capped = res.iter().filter(|r| r.1).count();
        let mut lines: Vec<u32> = res.iter().map(|r| r.0).collect();
        lines.sort();
        let avg = lines.iter().sum::<u32>() as f32 / games as f32;
        println!(
            "{label:<55} Schnitt {avg:>7.1}  Median {:>5}  schlechtestes {:>5}  ({capped} bis zum Limit)  {:.0}s",
            lines[games / 2],
            lines[0],
            t.elapsed().as_secs_f32()
        );
    }
}

/// Was das Fenster ueber das laufende Hintergrund-Training anzeigt.
#[derive(Clone, Default)]
pub struct Status {
    pub episode: usize,
    pub train_steps: usize,
    pub eps: f32,
    pub avg_lines: f32,
    pub best_lines: u32,
    pub fresh: bool,
    pub history: Vec<u32>,
    pub replay_len: usize,
    pub last_save: Option<Instant>,
}

/// Vom Fenster fest eingestellte Exploration (Neugier-Regler); u32::MAX = automatisch.
static EPS_OVERRIDE: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn eps_override() -> Option<f32> {
    let b = EPS_OVERRIDE.load(Ordering::Relaxed);
    (b != u32::MAX).then(|| f32::from_bits(b))
}

pub fn set_eps_override(e: Option<f32>) {
    EPS_OVERRIDE.store(e.map_or(u32::MAX, f32::to_bits), Ordering::Relaxed);
}

/// Hierhin wird das bisherige Modell gesichert, bevor "Von null lernen" neu anfaengt.
pub const BACKUP_PATH: &str = "model_vorher.json";

struct Shared {
    /// Fenster wuenscht: Netz wegwerfen und von null lernen.
    reset: AtomicBool,
    /// Neuestes Netz fuer die KI im Fenster; wird vom Fenster abgeholt (take).
    net: Mutex<Option<Mlp>>,
    status: Mutex<Status>,
    paused: AtomicBool,
    stop: AtomicBool,
}

/// Dauerhaftes Training in einem eigenen Thread, solange das Fenster offen ist.
pub struct Background {
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
}

const PUBLISH_EVERY: Duration = Duration::from_millis(500);
const SAVE_EVERY: Duration = Duration::from_secs(20);
/// Sehr lange Spiele abbrechen, damit regelmaessig neue Spiele (und neue Erfahrungen) entstehen.
const BG_MAX_PIECES: u32 = 5_000;

impl Background {
    pub fn start(path: &str) -> Background {
        let existing = ai::load_model(path);
        let fresh = existing.is_none();
        let shared = Arc::new(Shared {
            net: Mutex::new(existing.clone()),
            status: Mutex::new(Status { fresh, ..Default::default() }),
            paused: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            reset: AtomicBool::new(false),
        });
        let sh = shared.clone();
        let path = path.to_string();
        let handle = std::thread::spawn(move || {
            let mut tr = Trainer::new(existing, 300);
            let mut last_publish = Instant::now() - PUBLISH_EVERY;
            let mut last_save = Instant::now();
            let mut dirty = false;
            while !sh.stop.load(Ordering::Relaxed) {
                if sh.reset.swap(false, Ordering::Relaxed) {
                    // Altes Modell sichern, dann mit zufaelligem Netz neu anfangen
                    let _ = ai::save_model(&tr.net, BACKUP_PATH);
                    tr = Trainer::new(None, 300);
                    *sh.net.lock().unwrap() = Some(tr.net.clone());
                    *sh.status.lock().unwrap() = Status { fresh: true, ..Default::default() };
                    let _ = ai::save_model(&tr.net, &path);
                    last_save = Instant::now();
                    dirty = false;
                }
                if sh.paused.load(Ordering::Relaxed) {
                    if dirty {
                        let _ = ai::save_model(&tr.net, &path);
                        sh.status.lock().unwrap().last_save = Some(Instant::now());
                        dirty = false;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                }
                tr.run_episode(BG_MAX_PIECES, &mut |t: &Trainer| {
                    dirty = true;
                    if last_publish.elapsed() >= PUBLISH_EVERY {
                        last_publish = Instant::now();
                        *sh.net.lock().unwrap() = Some(t.net.clone());
                        let mut st = sh.status.lock().unwrap();
                        st.episode = t.episode;
                        st.train_steps = t.train_steps;
                        st.eps = t.eps();
                        st.avg_lines = t.avg_lines();
                        st.best_lines = t.best_lines;
                        st.history = t.history.clone();
                        st.replay_len = t.replay.len();
                    }
                    if last_save.elapsed() >= SAVE_EVERY {
                        last_save = Instant::now();
                        if ai::save_model(&t.net, &path).is_ok() {
                            sh.status.lock().unwrap().last_save = Some(last_save);
                        }
                    }
                    !sh.stop.load(Ordering::Relaxed)
                        && !sh.paused.load(Ordering::Relaxed)
                        && !sh.reset.load(Ordering::Relaxed)
                });
            }
            if dirty {
                let _ = ai::save_model(&tr.net, &path);
            }
        });
        Background { shared, handle: Some(handle) }
    }

    /// Neues Netz, falls seit dem letzten Aufruf eines veroeffentlicht wurde.
    pub fn take_net(&self) -> Option<Mlp> {
        self.shared.net.lock().unwrap().take()
    }

    pub fn status(&self) -> Status {
        self.shared.status.lock().unwrap().clone()
    }

    pub fn paused(&self) -> bool {
        self.shared.paused.load(Ordering::Relaxed)
    }

    pub fn set_paused(&self, p: bool) {
        self.shared.paused.store(p, Ordering::Relaxed);
    }

    /// Netz verwerfen und von null lernen (das alte landet in model_vorher.json).
    pub fn reset(&self) {
        self.shared.reset.store(true, Ordering::Relaxed);
    }

    /// Training beenden und Modell speichern.
    pub fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.stop();
    }
}

/// KI ohne Fenster spielen lassen und Ergebnis ausgeben.
pub fn evaluate(path: &str, games: usize, max_pieces: u32) {
    let policy = match ai::load_model(path) {
        Some(m) => ai::Policy::Net(m),
        None => {
            println!("Kein Modell unter {path}, nutze Heuristik.");
            ai::Policy::Heuristic
        }
    };
    let mut rng = StdRng::from_entropy();
    for g in 0..games {
        let mut game = Game::new(rng.gen());
        while !game.game_over && game.pieces < max_pieces {
            match policy.best(&game.board, game.current.kind) {
                Some(p) => {
                    game.place(p.rot, p.x);
                }
                None => break,
            }
        }
        println!("Spiel {}: {} Reihen, {} Steine, {} Punkte", g + 1, game.lines, game.pieces, game.score);
    }
}

#[cfg(test)]
mod probe {
    use super::*;
    #[test]
    #[ignore]
    fn snapshot_quality_while_resuming() {
        let mut tr = Trainer::new(ai::load_model("model.json"), 300);
        let mut snaps = Vec::new();
        let mut next = 0usize;
        while snaps.len() < 12 {
            tr.run_episode(5000, &mut |t: &Trainer| {
                if t.train_steps >= next && t.train_steps > 0 {
                    snaps.push(t.net.clone());
                    next = t.train_steps + 1500;
                }
                snaps.len() < 12
            });
        }
        for (i, n) in snaps.iter().enumerate() {
            let pol = ai::Policy::Net(n.clone());
            let mut tot = 0;
            for s in 0..2 {
                let mut g = Game::new(100 + s);
                while !g.game_over && g.pieces < 1000 {
                    let p = pol.best(&g.board, g.current.kind).unwrap();
                    g.place(p.rot, p.x);
                }
                tot += g.lines;
            }
            println!("snap {i}: {} Reihen (2 Spiele, max 1000 Steine)", tot);
        }
    }
}
