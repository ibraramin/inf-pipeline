//! Sampling: temperature, top-k, top-p with a seeded RNG.
//!
//! Derived from tiny-infer (MIT, Copyright (c) 2026 Ibrar Amin), extended with
//! min-p and a deterministic garbage-free RNG.

/// xorshift64* — tiny, deterministic, adequate for sampling.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        // 24 mantissa bits are enough and keep the value strictly below 1.
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Decoding controls.
#[derive(Debug, Clone)]
pub struct SamplerParams {
    /// 0 or negative = greedy.
    pub temperature: f32,
    /// 0 = disabled.
    pub top_k: usize,
    /// 1.0 = disabled.
    pub top_p: f32,
    /// 0.0 = disabled; otherwise drop tokens below `min_p * max_prob`.
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.9,
            min_p: 0.0,
            seed: 0x1F2E_3D4C_5B6A_7988,
        }
    }
}

impl SamplerParams {
    /// Greedy decoding: deterministic argmax.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }
}

/// Pick the next token id from `logits`.
pub fn sample(logits: &[f32], params: &SamplerParams, rng: &mut Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if params.temperature <= 0.0 {
        return argmax(logits) as u32;
    }

    let mut ranked: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, l)| (*l / params.temperature, i as u32))
        .collect();

    // Stable order: probability descending, id ascending on ties.
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let max_logit = ranked[0].0;
    ranked.retain(|(l, _)| l.is_finite());
    if ranked.is_empty() {
        return argmax(logits) as u32;
    }

    let mut probs: Vec<(f32, u32)> = ranked
        .iter()
        .map(|(l, id)| ((l - max_logit).exp(), *id))
        .collect();
    let total: f32 = probs.iter().map(|(p, _)| *p).sum();
    for p in probs.iter_mut() {
        p.0 /= total;
    }

    let mut keep = probs.len();
    if params.top_k > 0 && params.top_k < keep {
        keep = params.top_k;
    }
    if params.min_p > 0.0 {
        let floor = params.min_p * probs[0].0;
        let cut = probs
            .iter()
            .position(|(p, _)| *p < floor)
            .unwrap_or(probs.len());
        keep = keep.min(cut.max(1));
    }
    if params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cut = 0usize;
        for (p, _) in probs.iter().take(keep) {
            cum += *p;
            cut += 1;
            if cum >= params.top_p {
                break;
            }
        }
        keep = keep.min(cut.max(1));
    }
    probs.truncate(keep);
    let total: f32 = probs.iter().map(|(p, _)| *p).sum();
    if total <= 0.0 {
        return probs[0].1;
    }

    let r = rng.next_f32() * total;
    let mut acc = 0.0f32;
    for (p, id) in &probs {
        acc += *p;
        if r < acc {
            return *id;
        }
    }
    probs[probs.len() - 1].1
}

/// Index of the largest logit (lowest index on ties).
pub fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (i, v) in logits.iter().enumerate() {
        if *v > best_value {
            best_value = *v;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_argmax() {
        let mut rng = Rng::new(7);
        let mut params = SamplerParams::greedy();
        params.temperature = 0.0;
        assert_eq!(sample(&[0.0, 5.0, 1.0], &params, &mut rng), 1);
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let logits = [1.0, 2.0, 3.0, 4.0];
        let a = sample(&logits, &SamplerParams::default(), &mut Rng::new(42));
        let b = sample(&logits, &SamplerParams::default(), &mut Rng::new(42));
        assert_eq!(a, b);
    }

    #[test]
    fn small_top_p_excludes_the_tail() {
        // softmax([0, -0.5, -2]) ~= [0.574, 0.348, 0.078]; top_p 0.5 keeps token 0.
        let params = SamplerParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            min_p: 0.0,
            seed: 0,
        };
        for seed in 0..256u64 {
            let mut rng = Rng::new(seed);
            assert_eq!(sample(&[0.0, -0.5, -2.0], &params, &mut rng), 0);
        }
    }

    #[test]
    fn rng_is_deterministic_and_bounded() {
        let mut a = Rng::new(123);
        let mut b = Rng::new(123);
        assert_eq!(a.next_u64(), b.next_u64());
        let mut rng = Rng::new(5);
        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn argmax_is_lowest_index_on_ties() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0]), 1);
        assert_eq!(argmax(&[]), 0);
    }
}
