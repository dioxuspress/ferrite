use serde::Serialize;

use crate::error::{FerriteError, FerriteResult};

#[derive(Debug, Clone, Serialize)]
pub struct SpeculativeAuditReport {
  pub greedy_tokens_12: Vec<usize>,
  pub greedy_accepted_per_round: Vec<usize>,
  pub greedy_exact_token_mismatches: usize,
  pub monte_carlo_trials: usize,
  pub empirical_tvd_vs_target: f64,
}

/// Deterministic `SplitMix64` PRNG for reproducible Monte Carlo rejection-sampling audits.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
  state: u64,
}

impl SplitMix64 {
  pub fn new(seed: u64) -> Self {
    Self { state: seed }
  }

  pub fn next_u64(&mut self) -> u64 {
    self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = self.state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
  }

  pub fn next_f64_unit(&mut self) -> f64 {
    ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
  }
}

/// Deterministic argmax over a non-empty `f32` logit slice (returns `0` on empty slice).
pub fn argmax_slice(xs: &[f32]) -> usize {
  let mut best_i = 0;
  let mut best_v = f32::NEG_INFINITY;
  for (i, &v) in xs.iter().enumerate() {
    if v > best_v {
      best_v = v;
      best_i = i;
    }
  }
  best_i
}

fn sample_categorical(probs: &[f64], rng: &mut SplitMix64) -> usize {
  let u = rng.next_f64_unit();
  let mut cdf = 0.0_f64;
  let mut last_nonzero = 0;
  for (i, &p) in probs.iter().enumerate() {
    if p > 0.0 {
      last_nonzero = i;
      cdf += p;
      if u <= cdf {
        return i;
      }
    }
  }
  last_nonzero
}

/// Single-step lossless modified rejection sampling: accept draft token with probability
/// `min(1, p(x) / q(x))`, otherwise resample from normalized residual `(p - q)_+`.
pub fn lossless_rejection_sample_one(
  target_probs: &[f64],
  draft_probs: &[f64],
  residual_norm: &[f64],
  rng: &mut SplitMix64,
) -> usize {
  let cand = sample_categorical(draft_probs, rng);
  let p = target_probs[cand];
  let q = draft_probs[cand].max(1e-15);
  if rng.next_f64_unit() <= (p / q).min(1.0) {
    cand
  } else {
    sample_categorical(residual_norm, rng)
  }
}

/// Runs `trials` Monte Carlo draws and returns the empirical Total Variation Distance vs `target_f32`.
pub fn run_lossless_speculative_tvd_check(
  target_f32: &[f32],
  draft_f32: &[f32],
  trials: usize,
) -> FerriteResult<f64> {
  if target_f32.len() != draft_f32.len() || target_f32.is_empty() || trials == 0 {
    return Err(FerriteError::Dimension(
      "speculative probability vector mismatch or zero trials".to_string(),
    ));
  }
  let v = target_f32.len();
  let p_sum: f64 = target_f32.iter().map(|&x| f64::from(x)).sum();
  let q_sum: f64 = draft_f32.iter().map(|&x| f64::from(x)).sum();
  if p_sum <= 0.0 || q_sum <= 0.0 {
    return Err(FerriteError::Format("probability sum must be strictly positive".to_string()));
  }
  let p: Vec<f64> = target_f32.iter().map(|&x| f64::from(x) / p_sum).collect();
  let q: Vec<f64> = draft_f32.iter().map(|&x| f64::from(x) / q_sum).collect();

  let mut res_raw = vec![0.0_f64; v];
  let mut res_sum = 0.0_f64;
  for i in 0..v {
    let diff = (p[i] - q[i]).max(0.0);
    res_raw[i] = diff;
    res_sum += diff;
  }
  let res_norm: Vec<f64> =
    if res_sum > 1e-15 { res_raw.iter().map(|&x| x / res_sum).collect() } else { p.clone() };

  let mut rng = SplitMix64::new(0xFE44_17E0_2026_0804);
  let mut counts = vec![0_usize; v];
  for _ in 0..trials {
    let tok = lossless_rejection_sample_one(&p, &q, &res_norm, &mut rng);
    counts[tok] += 1;
  }

  let mut l1 = 0.0_f64;
  for i in 0..v {
    let emp = (counts[i] as f64) / (trials as f64);
    l1 += (emp - p[i]).abs();
  }
  Ok(0.5 * l1)
}
