# Tetris in Rust mit lernender KI

Neubau der Python-Version (Ordner `Tetris 2/` in diesem Repository) in Rust. Spiel und KI benutzen dieselbe Spiellogik.

![Screenshot](screenshot.png)

## Starten

Voraussetzung: Rust ueber [rustup](https://rustup.rs). Dann im Repository:

```powershell
cd tetris-rust
cargo run --release
```

Tests: `cargo test --release`

Tasten: Pfeil links/rechts schieben, Hoch oder X drehen, Y/Z gegen den Uhrzeiger, Runter weich fallen,
Leertaste fallen lassen, C oder Shift halten, P Pause, R Neustart, Esc beenden.
K schaltet die KI an und aus, +/- aendert ihr Tempo (5/5 = Turbo), T pausiert das Training,
V schaltet die Vorausschau auf den naechsten Stein, A den Vorschau-Adapter (siehe unten).

Solange das Fenster offen ist, trainiert die KI im Hintergrund ununterbrochen weiter. Die sichtbare KI uebernimmt
alle halbe Sekunde das neueste Netz. `model.json` wird alle 20 Sekunden und beim Schliessen gespeichert und beim
naechsten Start geladen. Rechts im Fenster zeigt die Lern-Anzeige Lernkurve, letzte Entscheidung und Belohnung.

## Lern-Labor (rechts im Fenster, mit der Maus)

- **Was die KI gerade sieht:** die Brettmerkmale live als Balken.
- **Neugier:** Exploration automatisch oder selbst eingestellt (0 bis 50 %, feine Skala im Bereich weniger Prozent, +/- 0,1 %).
- **Belohnung einstellen:** Regler fuer Reihen-Bonus, Loch-Strafe und Game-Over-Strafe, wirken sofort aufs Training.
- **Von null lernen:** zweimal klicken; das alte Netz wird in `model_vorher.json` gesichert.
- **Du gegen die KI:** H zeigt den KI-Tipp als Umriss, nach jedem Stein zeigt sie, auf welchem Platz dein Zug bei ihr landet.

Die Regler werden nicht gespeichert, beim Start gelten die Standardwerte.

## Vorschau: Vorausschau (V) und Adapter (A)

Bisher hat die KI nur den aktuellen Stein angeschaut. Jetzt gibt es zwei Wege, den naechsten Stein zu nutzen:

- **V = Vorausschau** (Standard: an). Fuer jede Platzierung des aktuellen Steins probiert die KI auch alle
  Platzierungen des naechsten Steins durch und nimmt die Kombination mit dem besten Ergebnis. Kein Training noetig,
  das bestehende Netz wird einfach zweimal hintereinander gefragt.
- **A = Vorschau-Adapter** aus `model_adapter.json`. Ein kleiner Zusatz (LoRA-artig, 632 Zahlen) an jeder Schicht
  des eingefrorenen Basisnetzes, der als Zusatz-Eingabe bekommt, welcher Stein als naechstes kommt. Er startet mit
  Nullen (verhaelt sich also erst genau wie die Basis) und wird separat trainiert; die Basisgewichte aendern sich nie.
  Die Adapter-Datei enthaelt eine Kopie des Basisstands, auf dem sie trainiert wurde, weil das Fenster `model.json`
  laufend weitertrainiert. Mit A an spielt die KI also mit diesem eingefrorenen Stand + Adapter.

```powershell
cargo run --release -- train-adapter 300                 # Adapter auf eingefrorener Kopie von model.json trainieren
cargo run --release -- train-adapter 300 --base model_alt.json
cargo run --release -- compare 40                        # alle Varianten auf denselben 40 Spielen vergleichen
cargo run --release -- compare 20 --models model.json,model_cont.json --max-pieces 20000
```

## KI ohne Fenster trainieren

```powershell
cargo run --release -- train          # 400 Episoden, speichert model.json (+ model_best.json)
cargo run --release -- train 800 --resume
cargo run --release -- eval 5         # KI ohne Fenster 5 Spiele spielen lassen
```

Ohne `model.json` beginnt das Fenster mit einem neuen, zufaelligen Netz und lernt von null.

## Aufbau

- `src/game.rs` Spielregeln: SRS-Rotation mit Wandkicks, Kollision als eigene Funktion, 7-Bag, Lock-Delay, Punkte.
- `src/ai.rs` alle moeglichen Platzierungen eines Steins, Brettmerkmale (Loecher, Hoehe, Unebenheit, Brunnen, Uebergaenge),
  Belohnung (+1 pro Stein, +10 x Reihen^2, -2 pro neuem Loch, -25 bei Game Over).
- `src/adapter.rs` zuschaltbarer Vorschau-Adapter (Low-Rank-Zusatz, nur er wird trainiert).
- `src/nn.rs` kleines neuronales Netz (8-32-32-1) mit Adam, ohne externe ML-Bibliothek.
- `src/train.rs` Deep-Q-Learning auf dem Brett nach der Platzierung: Replay-Speicher (30 000), Ziel-Netz,
  Epsilon-greedy-Exploration von 1.0 auf 0.001.
- `src/ui.rs` Fenster mit macroquad.
- `src/lab.rs` Lern-Labor: Regler, Merkmals-Balken, KI-Tipp und Bewertung deiner Zuege.
- `build.rs` + `link/libimm32.a`: noetig fuer die GNU-Toolchain ohne Visual-Studio-Build-Tools.
- `model*.json`: trainierte Netze (`model.json` = Hauptmodell, `model_adapter*.json` = Vorschau-Adapter,
  `model_alt.json`/`model_cont*.json` = Vergleichsstaende).
