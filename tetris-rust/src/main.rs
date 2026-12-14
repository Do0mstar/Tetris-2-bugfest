mod adapter;
mod ai;
mod game;
mod lab;
mod nn;
mod train;
mod ui;

const USAGE: &str = "\
Tetris in Rust mit lernender KI

  cargo run --release                     Spiel im Fenster starten (K = KI an/aus)
  cargo run --release -- train [N]        KI N Episoden trainieren (Standard 400), speichert model.json
        --resume                          vorhandenes model.json weitertrainieren
        --out DATEI                       anderen Dateinamen benutzen
        --max-pieces N                    Episode nach N Steinen beenden (Standard 5000)
  cargo run --release -- eval [N]         KI N Spiele ohne Fenster spielen lassen (Standard 5)
  cargo run --release -- train-adapter [N]  Vorschau-Adapter N Episoden trainieren (Standard 300),
        --base DATEI                      Basismodell, wird nur gelesen (Standard model.json)
        --out DATEI                       Adapter-Datei (Standard model_adapter.json)
        --resume                          vorhandenen Adapter weitertrainieren
  cargo run --release -- compare [N]      Varianten mit/ohne Vorschau und Adapter vergleichen (Standard 40 Spiele)
        --models A.json,B.json  --adapters X.json  --max-pieces N (Standard 3000)
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let count = |default: usize| args.get(1).and_then(|s| s.parse().ok()).unwrap_or(default);
    let max_pieces = flag("--max-pieces").and_then(|s| s.parse().ok()).unwrap_or(5_000);
    let out = flag("--out").unwrap_or_else(|| "model.json".to_string());

    match args.first().map(String::as_str) {
        Some("train") => train::run(train::Options {
            episodes: count(400),
            out,
            resume: args.iter().any(|a| a == "--resume"),
            max_pieces,
        }),
        Some("eval") => train::evaluate(&out, count(5), max_pieces),
        Some("train-adapter") => train::run_adapter(train::AdapterOptions {
            episodes: count(300),
            base: flag("--base").unwrap_or_else(|| "model.json".to_string()),
            out: flag("--out").unwrap_or_else(|| "model_adapter.json".to_string()),
            resume: args.iter().any(|a| a == "--resume"),
            max_pieces,
            rank: flag("--rank").and_then(|s| s.parse().ok()).unwrap_or(4),
        }),
        Some("compare") => {
            let list = |name: &str, default: &str| -> Vec<String> {
                flag(name).unwrap_or_else(|| default.to_string()).split(',').map(str::to_string).collect()
            };
            train::compare(
                &list("--models", "model.json"),
                &list("--adapters", "model_adapter.json"),
                count(40),
                flag("--max-pieces").and_then(|s| s.parse().ok()).unwrap_or(3_000),
            )
        }
        Some("help" | "--help" | "-h") => print!("{USAGE}"),
        _ => macroquad::Window::from_config(ui::window_conf(), ui::run()),
    }
}
