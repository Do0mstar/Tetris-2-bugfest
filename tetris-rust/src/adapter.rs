//! Zuschaltbarer Vorschau-Adapter (LoRA-artig) fuer das eingefrorene Basisnetz.
//!
//! Idee: Das Basisnetz schaetzt den Wert eines Bretts, ohne zu wissen, welcher Stein als
//! naechstes kommt. Der Adapter haengt an jede Schicht einen kleinen Zusatz `B * (A * e)` an,
//! wobei `e` die Eingabe der Schicht plus "welcher Stein kommt als naechstes" (7 Schalter) ist.
//! `B` startet mit lauter Nullen, deshalb verhaelt sich Basis + Adapter am Anfang exakt wie die
//! Basis. Beim Training werden nur `A` und `B` veraendert, die Basisgewichte nie.
//!
//! Die Adapter-Datei enthaelt eine Kopie des Basisstands, auf dem trainiert wurde: Das Fenster
//! trainiert model.json ja laufend weiter, und der Adapter passt nur zu "seinem" Basisstand.

use crate::game::Kind;
use crate::nn::Mlp;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Anzahl Steinarten = Laenge der "naechster Stein"-Schalter.
pub const NK: usize = 7;

#[derive(Clone, Serialize, Deserialize)]
pub struct Adapter {
    /// Eingefrorener Basisstand (wird nie trainiert).
    pub base: Mlp,
    pub rank: usize,
    /// a[l][k * m + i], m = n_in + NK
    pub a: Vec<Vec<f32>>,
    /// b[l][o * rank + k]
    pub b: Vec<Vec<f32>>,
    /// Wie viele Lernschritte der Adapter schon hinter sich hat.
    pub steps: usize,
}

pub fn one_hot(up: Option<Kind>) -> [f32; NK] {
    let mut v = [0.0; NK];
    if let Some(k) = up {
        v[k.id() as usize - 1] = 1.0;
    }
    v
}

struct Pass {
    acts: Vec<Vec<f32>>,
    exts: Vec<Vec<f32>>,
    us: Vec<Vec<f32>>,
}

impl Adapter {
    pub fn new(base: Mlp, rank: usize, rng: &mut impl Rng) -> Adapter {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for l in 0..base.sizes.len() - 1 {
            let m = base.sizes[l] + NK;
            let scale = (1.0 / m as f32).sqrt();
            a.push((0..rank * m).map(|_| rng.gen_range(-1.0..1.0) * scale).collect());
            b.push(vec![0.0; base.sizes[l + 1] * rank]); // Null: Adapter tut anfangs nichts
        }
        Adapter { base, rank, a, b, steps: 0 }
    }

    /// Anzahl trainierbarer Zahlen im Adapter.
    pub fn param_count(&self) -> usize {
        self.a.iter().chain(&self.b).map(Vec::len).sum()
    }

    fn forward(&self, x: &[f32], up: Option<Kind>) -> Pass {
        let oh = one_hot(up);
        let base = &self.base;
        let layers = base.sizes.len() - 1;
        let r = self.rank;
        let mut acts = vec![x.to_vec()];
        let mut exts = Vec::with_capacity(layers);
        let mut us = Vec::with_capacity(layers);
        for l in 0..layers {
            let (n_in, n_out) = (base.sizes[l], base.sizes[l + 1]);
            let m = n_in + NK;
            let inp = &acts[l];
            let mut ext = inp.clone();
            ext.extend_from_slice(&oh);
            let u: Vec<f32> =
                (0..r).map(|k| self.a[l][k * m..(k + 1) * m].iter().zip(&ext).map(|(w, e)| w * e).sum()).collect();
            let mut out = base.b[l].clone();
            for o in 0..n_out {
                let row = &base.w[l][o * n_in..(o + 1) * n_in];
                out[o] += row.iter().zip(inp).map(|(w, v)| w * v).sum::<f32>();
                out[o] += self.b[l][o * r..(o + 1) * r].iter().zip(&u).map(|(w, v)| w * v).sum::<f32>();
            }
            if l + 1 < layers {
                for v in out.iter_mut() {
                    *v = v.max(0.0);
                }
            }
            exts.push(ext);
            us.push(u);
            acts.push(out);
        }
        Pass { acts, exts, us }
    }

    pub fn predict(&self, x: &[f32], up: Option<Kind>) -> f32 {
        self.forward(x, up).acts.last().unwrap()[0]
    }

    /// Ein Lernschritt nur fuer A und B. Batch: (Merkmale, naechster Stein, Zielwert).
    pub fn train_batch(&mut self, batch: &[(Vec<f32>, Option<Kind>, f32)], opt: &mut VecAdam) -> f32 {
        let layers = self.base.sizes.len() - 1;
        let r = self.rank;
        let mut ga: Vec<Vec<f32>> = self.a.iter().map(|v| vec![0.0; v.len()]).collect();
        let mut gb: Vec<Vec<f32>> = self.b.iter().map(|v| vec![0.0; v.len()]).collect();
        let n = batch.len() as f32;
        let mut loss = 0.0;
        for (x, up, target) in batch {
            let pass = self.forward(x, *up);
            let err = pass.acts.last().unwrap()[0] - target;
            loss += err * err;
            let mut delta = vec![2.0 * err / n];
            for l in (0..layers).rev() {
                let n_in = self.base.sizes[l];
                let m = n_in + NK;
                let (ext, u) = (&pass.exts[l], &pass.us[l]);
                let mut bu = vec![0.0; r];
                let mut prev = vec![0.0; n_in];
                for (o, &d) in delta.iter().enumerate() {
                    for k in 0..r {
                        gb[l][o * r + k] += d * u[k];
                        bu[k] += d * self.b[l][o * r + k];
                    }
                    if l > 0 {
                        let row = &self.base.w[l][o * n_in..(o + 1) * n_in];
                        for i in 0..n_in {
                            prev[i] += d * row[i];
                        }
                    }
                }
                for k in 0..r {
                    let row = &self.a[l][k * m..(k + 1) * m];
                    for i in 0..m {
                        ga[l][k * m + i] += bu[k] * ext[i];
                    }
                    if l > 0 {
                        for i in 0..n_in {
                            prev[i] += bu[k] * row[i];
                        }
                    }
                }
                if l > 0 {
                    for i in 0..n_in {
                        if pass.acts[l][i] <= 0.0 {
                            prev[i] = 0.0;
                        }
                    }
                }
                delta = prev;
            }
        }
        opt.step(&mut self.a, &ga, 0);
        opt.step(&mut self.b, &gb, 1);
        self.steps += 1;
        loss / n
    }
}

/// Adam fuer beliebige Listen von Parametervektoren (hier: A und B des Adapters).
pub struct VecAdam {
    m: Vec<Vec<Vec<f32>>>,
    v: Vec<Vec<Vec<f32>>>,
    t: [i32; 2],
    pub lr: f32,
}

impl VecAdam {
    pub fn new(ad: &Adapter, lr: f32) -> VecAdam {
        let z = |p: &Vec<Vec<f32>>| p.iter().map(|x| vec![0.0; x.len()]).collect::<Vec<_>>();
        VecAdam { m: vec![z(&ad.a), z(&ad.b)], v: vec![z(&ad.a), z(&ad.b)], t: [0, 0], lr }
    }

    fn step(&mut self, params: &mut [Vec<f32>], grads: &[Vec<f32>], slot: usize) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        self.t[slot] += 1;
        let c1 = 1.0 - B1.powi(self.t[slot]);
        let c2 = 1.0 - B2.powi(self.t[slot]);
        for l in 0..params.len() {
            for i in 0..params[l].len() {
                let g = grads[l][i];
                let m = &mut self.m[slot][l][i];
                let v = &mut self.v[slot][l][i];
                *m = B1 * *m + (1.0 - B1) * g;
                *v = B2 * *v + (1.0 - B2) * g * g;
                params[l][i] -= self.lr * (*m / c1) / ((*v / c2).sqrt() + 1e-8);
            }
        }
    }
}

pub fn load(path: &str) -> Option<Adapter> {
    let s = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&s).ok()
}

pub fn save(ad: &Adapter, path: &str) -> std::io::Result<()> {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, serde_json::to_string(ad).unwrap())?;
    std::fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn fresh_adapter_equals_base() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let base = Mlp::new(&[8, 32, 32, 1], &mut rng);
        let ad = Adapter::new(base.clone(), 4, &mut rng);
        let x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        for k in Kind::ALL {
            assert!((ad.predict(&x, Some(k)) - base.predict(&x)).abs() < 1e-6);
        }
    }

    #[test]
    fn adapter_learns_piece_dependence_and_base_stays_frozen() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        let base = Mlp::new(&[8, 16, 16, 1], &mut rng);
        let frozen = base.clone();
        let mut ad = Adapter::new(base, 4, &mut rng);
        let mut opt = VecAdam::new(&ad, 0.01);
        // Ziel: Basiswert + 1 fuer I, -1 fuer alle anderen
        let data: Vec<(Vec<f32>, Option<Kind>, f32)> = (0..128)
            .map(|i| {
                let x: Vec<f32> = (0..8).map(|_| rng.gen_range(0.0..1.0)).collect();
                let k = Kind::ALL[i % 7];
                let t = frozen.predict(&x) + if k == Kind::I { 1.0 } else { -1.0 };
                (x, Some(k), t)
            })
            .collect();
        let mut loss = 0.0;
        for _ in 0..1500 {
            loss = ad.train_batch(&data, &mut opt);
        }
        assert!(loss < 0.05, "loss {loss}");
        assert_eq!(ad.base.w, frozen.w);
        assert_eq!(ad.base.b, frozen.b);
    }
}
