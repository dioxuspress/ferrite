use crate::error::{FerriteError, FerriteResult};

/// In-place orthonormal Fast Walsh-Hadamard Transform (`O(d log d)`) across power-of-two rows.
pub fn fwht_normalized_rows(rows: &mut [f32], cols: usize) -> FerriteResult<()> {
  if cols == 0 || (cols & (cols - 1)) != 0 {
    return Err(FerriteError::Dimension(format!("FWHT requires power-of-two width, got {cols}")));
  }
  if !rows.len().is_multiple_of(cols) {
    return Err(FerriteError::Dimension("FWHT input slice not divisible by width".to_string()));
  }
  let inv_sqrt = 1.0_f32 / (cols as f32).sqrt();
  for row in rows.chunks_exact_mut(cols) {
    let mut step = 1;
    while step < cols {
      let stride = step * 2;
      let mut base = 0;
      while base < cols {
        for j in 0..step {
          let a = row[base + j];
          let b = row[base + j + step];
          row[base + j] = a + b;
          row[base + j + step] = a - b;
        }
        base += stride;
      }
      step = stride;
    }
    for val in row.iter_mut() {
      *val *= inv_sqrt;
    }
  }
  Ok(())
}

/// Applies per-token symmetric INT4 fake quantization (`[-7, 7]`) matching `f32::round` half-away-from-zero.
pub fn quantize_rows_symmetric_int4(rows: &mut [f32], cols: usize) -> FerriteResult<()> {
  if cols == 0 || !rows.len().is_multiple_of(cols) {
    return Err(FerriteError::Dimension("INT4 quantization slice not divisible by width".into()));
  }
  for row in rows.chunks_exact_mut(cols) {
    let amax = row.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    let sx = (amax / 7.0).max(1e-8);
    for v in row.iter_mut() {
      let q = (*v / sx).round().clamp(-7.0, 7.0);
      *v = q * sx;
    }
  }
  Ok(())
}

/// Signal-to-quantization-noise ratio in decibels (`10 * log10(signal_power / noise_power)`).
pub fn sqnr_db(reference: &[f32], approx: &[f32]) -> FerriteResult<f64> {
  if reference.len() != approx.len() || reference.is_empty() {
    return Err(FerriteError::Dimension("SQNR requires non-empty equal-length slices".to_string()));
  }
  let mut sig = 0.0_f64;
  let mut err = 0.0_f64;
  for (&r, &a) in reference.iter().zip(approx.iter()) {
    let rf = f64::from(r);
    let diff = rf - f64::from(a);
    sig += rf * rf;
    err += diff * diff;
  }
  if err <= 1e-30 {
    return Ok(f64::INFINITY);
  }
  Ok(10.0 * (sig / err).log10())
}
