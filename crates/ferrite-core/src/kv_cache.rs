use crate::error::{FerriteError, FerriteResult};

/// Physically compressed symmetric Per-Token-Head `INT8 KV Cache`:
/// - Token `0` (Attention Sink) stays in `FP32`;
/// - Historical tokens evicted from the recent `residual_window` are compressed immediately to `i8`
///   plus per-head `f32` scales, dropping the original `FP32` vectors immediately;
/// - The most recent `residual_window` tokens remain in `FP32` for local attention precision.
#[derive(Debug, Clone)]
pub struct SymmetricInt8KvCache {
  n_kv_heads: usize,
  head_dim: usize,
  residual_window: usize,
  sink_k: Option<Vec<f32>>,
  sink_v: Option<Vec<f32>>,
  quant_k_i8: Vec<i8>,
  quant_k_scales: Vec<f32>,
  quant_v_i8: Vec<i8>,
  quant_v_scales: Vec<f32>,
  tail_k_tokens: Vec<Vec<f32>>,
  tail_v_tokens: Vec<Vec<f32>>,
}

impl SymmetricInt8KvCache {
  pub fn new(n_kv_heads: usize, head_dim: usize, residual_window: usize) -> Self {
    Self {
      n_kv_heads,
      head_dim,
      residual_window,
      sink_k: None,
      sink_v: None,
      quant_k_i8: Vec::new(),
      quant_k_scales: Vec::new(),
      quant_v_i8: Vec::new(),
      quant_v_scales: Vec::new(),
      tail_k_tokens: Vec::new(),
      tail_v_tokens: Vec::new(),
    }
  }

  pub fn n_kv_heads(&self) -> usize {
    self.n_kv_heads
  }

  pub fn head_dim(&self) -> usize {
    self.head_dim
  }

  pub fn seq_len(&self) -> usize {
    let sink_n = usize::from(self.sink_k.is_some());
    let mid_n = self.quant_k_scales.len().checked_div(self.n_kv_heads).unwrap_or(0);
    sink_n + mid_n + self.tail_k_tokens.len()
  }

  pub fn physical_bytes(&self) -> usize {
    let sink_b = self.sink_k.as_ref().map_or(0, |v| v.len() * 4 * 2);
    let mid_b = (self.quant_k_i8.len() + self.quant_v_i8.len())
      + (self.quant_k_scales.len() + self.quant_v_scales.len()) * 4;
    let tail_b: usize =
      self.tail_k_tokens.iter().chain(self.tail_v_tokens.iter()).map(|t| t.len() * 4).sum();
    sink_b + mid_b + tail_b
  }

  pub fn fp32_equiv_bytes(&self) -> usize {
    self.seq_len() * self.n_kv_heads * self.head_dim * 4 * 2
  }

  fn quantize_one_token_heads(
    tok_slice: &[f32],
    n_kv_heads: usize,
    head_dim: usize,
    dst_q: &mut Vec<i8>,
    dst_s: &mut Vec<f32>,
  ) {
    for h in 0..n_kv_heads {
      let head_vals = &tok_slice[h * head_dim..(h + 1) * head_dim];
      let amax = head_vals.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
      let scale = (amax / 127.0).max(1e-8);
      dst_s.push(scale);
      for &v in head_vals {
        let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
        dst_q.push(q);
      }
    }
  }

  /// Appends `[q_len, n_kv_heads * head_dim]` tokens and immediately compresses tokens evicted from `residual_window`.
  pub fn append_tokens(
    &mut self,
    k_flat: &[f32],
    v_flat: &[f32],
    q_len: usize,
  ) -> FerriteResult<()> {
    let stride = self.n_kv_heads * self.head_dim;
    if k_flat.len() != q_len * stride || v_flat.len() != q_len * stride {
      return Err(FerriteError::Dimension("KV append slice length mismatch".to_string()));
    }
    for t in 0..q_len {
      let ks = k_flat[t * stride..(t + 1) * stride].to_vec();
      let vs = v_flat[t * stride..(t + 1) * stride].to_vec();
      if self.sink_k.is_none() {
        self.sink_k = Some(ks);
        self.sink_v = Some(vs);
      } else {
        self.tail_k_tokens.push(ks);
        self.tail_v_tokens.push(vs);
        while self.tail_k_tokens.len() > self.residual_window {
          let ev_k = self.tail_k_tokens.remove(0);
          let ev_v = self.tail_v_tokens.remove(0);
          Self::quantize_one_token_heads(
            &ev_k,
            self.n_kv_heads,
            self.head_dim,
            &mut self.quant_k_i8,
            &mut self.quant_k_scales,
          );
          Self::quantize_one_token_heads(
            &ev_v,
            self.n_kv_heads,
            self.head_dim,
            &mut self.quant_v_i8,
            &mut self.quant_v_scales,
          );
        }
      }
    }
    Ok(())
  }

  /// Dequantizes into flat `(k_out, v_out, total_seq_len)` vectors laid out as `[1, seq_len, n_kv_heads, head_dim]`.
  pub fn materialize_flat(&self) -> (Vec<f32>, Vec<f32>, usize) {
    let total = self.seq_len();
    let stride = self.n_kv_heads * self.head_dim;
    let mut k_out = Vec::with_capacity(total * stride);
    let mut v_out = Vec::with_capacity(total * stride);

    if let (Some(sk), Some(sv)) = (&self.sink_k, &self.sink_v) {
      k_out.extend_from_slice(sk);
      v_out.extend_from_slice(sv);
    }

    let mid_tokens = self.quant_k_scales.len().checked_div(self.n_kv_heads).unwrap_or(0);
    for t in 0..mid_tokens {
      for h in 0..self.n_kv_heads {
        let idx = t * self.n_kv_heads + h;
        let sk = self.quant_k_scales[idx];
        let sv = self.quant_v_scales[idx];
        let base = idx * self.head_dim;
        for d in 0..self.head_dim {
          k_out.push(f32::from(self.quant_k_i8[base + d]) * sk);
          v_out.push(f32::from(self.quant_v_i8[base + d]) * sv);
        }
      }
    }

    for (tk, tv) in self.tail_k_tokens.iter().zip(self.tail_v_tokens.iter()) {
      k_out.extend_from_slice(tk);
      v_out.extend_from_slice(tv);
    }

    (k_out, v_out, total)
  }
}
