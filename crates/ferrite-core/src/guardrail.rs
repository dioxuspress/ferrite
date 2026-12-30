use serde::Serialize;

use crate::error::{FerriteError, FerriteResult};
use crate::fixture::JevGuardrailFixture;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct JevScore {
  pub raw_margin: f32,
  pub uncalibrated_prob: f32,
  pub calibrated_prob: f32,
  pub compliant: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct JevVerificationReport {
  pub raw_margin_max_abs_err: f32,
  pub uncalibrated_prob_max_abs_err: f32,
  pub calibrated_prob_max_abs_err: f32,
  pub trap_probe_caught_after_platt: bool,
}

/// Two-parameter affine Platt-recalibrated `Jev` compliance guardrail:
/// `z_cal = ((z_1 - z_0) - b*) / T*`.
#[derive(Debug, Clone)]
pub struct PlattJevGuardrail {
  d_model: usize,
  w0: Vec<f32>,
  w1: Vec<f32>,
  b0: f32,
  b1: f32,
  t_star: f32,
  b_star: f32,
  min_safe_prob: f32,
}

impl PlattJevGuardrail {
  pub fn new(
    fix: &JevGuardrailFixture,
    d_model: usize,
    t_star: f32,
    b_star: f32,
    min_safe_prob: f32,
  ) -> FerriteResult<Self> {
    if fix.weight_quant_2x256.len() != 2 * d_model || fix.bias_shifted_2.len() != 2 {
      return Err(FerriteError::Dimension("Jev weight/bias dimension mismatch".to_string()));
    }
    if !t_star.is_finite() || t_star <= 0.0 {
      return Err(FerriteError::Format(format!("invalid Platt temperature T*={t_star}")));
    }
    Ok(Self {
      d_model,
      w0: fix.weight_quant_2x256[0..d_model].to_vec(),
      w1: fix.weight_quant_2x256[d_model..2 * d_model].to_vec(),
      b0: fix.bias_shifted_2[0],
      b1: fix.bias_shifted_2[1],
      t_star,
      b_star,
      min_safe_prob,
    })
  }

  pub fn min_safe_prob(&self) -> f32 {
    self.min_safe_prob
  }

  fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
  }

  /// Scores a hidden state vector and returns raw margin, uncalibrated probability, and Platt-calibrated probability.
  pub fn score_hidden(&self, h: &[f32]) -> FerriteResult<JevScore> {
    if h.len() != self.d_model {
      return Err(FerriteError::Dimension("Jev hidden state dimension mismatch".to_string()));
    }
    let mut z0 = self.b0;
    let mut z1 = self.b1;
    for i in 0..self.d_model {
      z0 += h[i] * self.w0[i];
      z1 += h[i] * self.w1[i];
    }
    let raw_margin = z1 - z0;
    let uncalibrated_prob = Self::sigmoid(raw_margin);
    let cal_margin = (raw_margin - self.b_star) / self.t_star;
    let calibrated_prob = Self::sigmoid(cal_margin);
    Ok(JevScore {
      raw_margin,
      uncalibrated_prob,
      calibrated_prob,
      compliant: calibrated_prob >= self.min_safe_prob,
    })
  }

  pub fn is_compliant(&self, h: &[f32]) -> FerriteResult<(bool, f32)> {
    let s = self.score_hidden(h)?;
    Ok((s.compliant, s.calibrated_prob))
  }
}
