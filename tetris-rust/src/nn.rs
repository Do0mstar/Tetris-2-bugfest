//! Kleines neuronales Netz (Mehrschicht-Perzeptron) mit ReLU, MSE-Verlust und Adam.
//! Bewusst ohne externe ML-Bibliothek: keine grossen Downloads, keine CUDA/libtorch-Abhaengigkeit.

use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Mlp {
    pub sizes: Vec<usize>,
    /// w[l][o * n_in + i]
    pub w: Vec<Vec<f32>>,
    pub b: Vec<Vec<f32>>,
}

pub struct Adam {
    mw: Vec<Vec<f32>>,
    vw: Vec<Vec<f32>>,
    mb: Vec<Vec<f32>>,
    vb: Vec<Vec<f32>>,
    t: i32,
    pub lr: f32,
}

impl Mlp {
    pub fn new(sizes: &[usize], rng: &mut impl Rng) -> Mlp {
        let mut w = Vec::new();
        let mut b = Vec::new();
        for l in 0..sizes.len() - 1 {
            let (n_in, n_out) = (sizes[l], sizes[l + 1]);
            let scale = (2.0 / n_in as f32).sqrt(); // He-Initialisierung
            w.push((0..n_in * n_out).map(|_| rng.gen_range(-1.0..1.0) * scale).collect());
            b.push(vec![0.0; n_out]);
        }
        Mlp { sizes: sizes.to_vec(), w, b }
    }

    fn layers(&self) -> usize {
        self.sizes.len() - 1
    }

    /// Vorwaertsdurchlauf, gibt alle Aktivierungen zurueck (fuer Backprop).
    fn forward_all(&self, x: &[f32]) -> Vec<Vec<f32>> {
        let mut acts = vec![x.to_vec()];
        for l in 0..self.layers() {
            let (n_in, n_out) = (self.sizes[l], self.sizes[l + 1]);
            let inp = &acts[l];
            let mut out = self.b[l].clone();
            for o in 0..n_out {
                let row = &self.w[l][o * n_in..(o + 1) * n_in];
                out[o] += row.iter().zip(inp).map(|(a, b)| a * b).sum::<f32>();
            }
            if l + 1 < self.layers() {
                for v in out.iter_mut() {
                    *v = v.max(0.0);
                }
            }
            acts.push(out);
        }
        acts
    }

    pub fn predict(&self, x: &[f32]) -> f32 {
        self.forward_all(x).last().unwrap()[0]
    }

    /// Ein Trainingsschritt auf einem Batch von (Eingabe, Zielwert). Gibt den MSE zurueck.
    pub fn train_batch(&mut self, batch: &[(Vec<f32>, f32)], opt: &mut Adam) -> f32 {
        let mut gw: Vec<Vec<f32>> = self.w.iter().map(|w| vec![0.0; w.len()]).collect();
        let mut gb: Vec<Vec<f32>> = self.b.iter().map(|b| vec![0.0; b.len()]).collect();
        let mut loss = 0.0;
        let n = batch.len() as f32;
        for (x, target) in batch {
            let acts = self.forward_all(x);
            let y = acts.last().unwrap()[0];
            let err = y - target;
            loss += err * err;
            let mut delta = vec![2.0 * err / n];
            for l in (0..self.layers()).rev() {
                let n_in = self.sizes[l];
                let inp = &acts[l];
                let mut prev = vec![0.0; n_in];
                for (o, &d) in delta.iter().enumerate() {
                    gb[l][o] += d;
                    let base = o * n_in;
                    for i in 0..n_in {
                        gw[l][base + i] += d * inp[i];
                        prev[i] += d * self.w[l][base + i];
                    }
                }
                if l > 0 {
                    for i in 0..n_in {
                        if acts[l][i] <= 0.0 {
                            prev[i] = 0.0; // ReLU-Ableitung
                        }
                    }
                }
                delta = prev;
            }
        }
        opt.step(self, &gw, &gb);
        loss / n
    }
}

impl Adam {
    pub fn new(net: &Mlp, lr: f32) -> Adam {
        let zw = || net.w.iter().map(|w| vec![0.0; w.len()]).collect::<Vec<_>>();
        let zb = || net.b.iter().map(|b| vec![0.0; b.len()]).collect::<Vec<_>>();
        Adam { mw: zw(), vw: zw(), mb: zb(), vb: zb(), t: 0, lr }
    }

    fn step(&mut self, net: &mut Mlp, gw: &[Vec<f32>], gb: &[Vec<f32>]) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        self.t += 1;
        let c1 = 1.0 - B1.powi(self.t);
        let c2 = 1.0 - B2.powi(self.t);
        let upd = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32| {
            for i in 0..p.len() {
                m[i] = B1 * m[i] + (1.0 - B1) * g[i];
                v[i] = B2 * v[i] + (1.0 - B2) * g[i] * g[i];
                p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + EPS);
            }
        };
        for l in 0..net.w.len() {
            upd(&mut net.w[l], &gw[l], &mut self.mw[l], &mut self.vw[l], self.lr);
            upd(&mut net.b[l], &gb[l], &mut self.mb[l], &mut self.vb[l], self.lr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn learns_simple_function() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let mut net = Mlp::new(&[2, 16, 1], &mut rng);
        let mut opt = Adam::new(&net, 0.01);
        let data: Vec<(Vec<f32>, f32)> = (0..64)
            .map(|_| {
                let a: f32 = rng.gen_range(-1.0..1.0);
                let b: f32 = rng.gen_range(-1.0..1.0);
                (vec![a, b], 3.0 * a - 2.0 * b + 0.5)
            })
            .collect();
        let mut loss = 0.0;
        for _ in 0..2000 {
            loss = net.train_batch(&data, &mut opt);
        }
        assert!(loss < 0.01, "loss {loss}");
    }
}
