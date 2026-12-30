//! Isolated `Burn 0.22.1` (`Flex` pure-Rust SIMD backend) packed `INT4` + online Walsh-Hadamard linear layer.
//! Loads AWQ `[0, 2, 4, 6, 1, 3, 5, 7]` `u32`-packed `.safetensors` directly into Burn `[k_in, n_out]`
//! right-multiply layout (zero transpose) and verifies both `W4A16` and `QuaRot W4A4` modes to `< 1e-5`.

use std::time::Instant;

use burn::tensor::{Device as BurnDevice, Tensor as BurnTensor, TensorData};
use ferrite_core::{
  FerriteError, FerriteFixture, FerriteResult, assert_below, fwht_normalized_rows, max_abs_diff,
  pack_int4_to_safetensors_bytes, quantize_rows_symmetric_int4, read_f32_view, read_u32_view,
  unpack_awq_int4_kn,
};
use safetensors::tensor::SafeTensors;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct BurnInt4VerificationReport {
  pub safetensors_total_bytes: usize,
  pub safetensors_header_bytes: usize,
  pub unpacked_weight_shape: [usize; 2],
  pub fwht_w4_f32act_max_abs_err: f32,
  pub fwht_w4a4_max_abs_err: f32,
  pub burn_flex_latency_us: f64,
}

/// `Burn 0.22.1` AWQ-packed `INT4` linear layer with online `O(d log d)` Walsh-Hadamard rotation.
pub struct BurnPackedInt4HadamardLinear {
  device: BurnDevice,
  k_in: usize,
  n_out: usize,
  group_size: usize,
  packed_u32: Vec<u32>,
  scales: Vec<f32>,
  zeros: Vec<f32>,
}

impl BurnPackedInt4HadamardLinear {
  pub fn from_safetensors_bytes(
    st_bytes: &[u8],
    k_in: usize,
    n_out: usize,
    group_size: usize,
  ) -> FerriteResult<Self> {
    if group_size == 0 || !k_in.is_multiple_of(group_size) || !n_out.is_multiple_of(8) {
      return Err(FerriteError::Dimension("invalid PackedInt4 dimensions".to_string()));
    }
    let st = SafeTensors::deserialize(st_bytes)?;
    let packed_u32 = read_u32_view(&st, "burn_packed_u32")?;
    let scales = read_f32_view(&st, "burn_scales")?;
    let zeros = read_f32_view(&st, "burn_zeros")?;

    if packed_u32.len() != k_in * (n_out / 8) {
      return Err(FerriteError::Dimension("packed_u32 element count mismatch".to_string()));
    }
    let n_groups = k_in / group_size;
    if scales.len() != n_groups * n_out || zeros.len() != n_groups * n_out {
      return Err(FerriteError::Dimension("scales/zeros element count mismatch".to_string()));
    }

    Ok(Self { device: BurnDevice::flex(), k_in, n_out, group_size, packed_u32, scales, zeros })
  }

  /// Unpacks AWQ words into `[k_in, n_out]` matching Burn's native right-multiply convention.
  pub fn dequantize_to_burn_kn(&self) -> FerriteResult<BurnTensor<2>> {
    let w_kn = unpack_awq_int4_kn(
      &self.packed_u32,
      &self.scales,
      &self.zeros,
      self.k_in,
      self.n_out,
      self.group_size,
    )?;
    Ok(BurnTensor::<2>::from_data(TensorData::new(w_kn, [self.k_in, self.n_out]), &self.device))
  }

  /// Runs online normalized `FWHT`, optional per-token symmetric `INT4` activation quantization (`W4A4`),
  /// and `Burn 0.22.1 Flex` matrix multiplication.
  pub fn forward_online_fwht(
    &self,
    x_batch: &[f32],
    batch_rows: usize,
    quantize_act_int4: bool,
  ) -> FerriteResult<Vec<f32>> {
    if x_batch.len() != batch_rows * self.k_in {
      return Err(FerriteError::Dimension("x_batch shape mismatch".to_string()));
    }
    let mut x_rot = x_batch.to_vec();
    fwht_normalized_rows(&mut x_rot, self.k_in)?;

    if quantize_act_int4 {
      quantize_rows_symmetric_int4(&mut x_rot, self.k_in)?;
    }

    let x_t =
      BurnTensor::<2>::from_data(TensorData::new(x_rot, [batch_rows, self.k_in]), &self.device);
    let w_kn = self.dequantize_to_burn_kn()?;
    let y_t = x_t.matmul(w_kn);
    y_t
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|err| FerriteError::Runtime(format!("Burn TensorData try_to_vec error: {err:?}")))
  }
}

/// Builds the `.safetensors` image from the fixture and asserts both `W4A16` and `QuaRot W4A4` `< 1e-5`.
pub fn verify_burn_int4_golden(
  fix: &FerriteFixture,
  bench_iters: u32,
) -> FerriteResult<(BurnPackedInt4HadamardLinear, BurnInt4VerificationReport)> {
  let cfg = &fix.config;
  let bf = &fix.burn_int4_hadamard;
  let (st_bytes, st_hdr_bytes) = pack_int4_to_safetensors_bytes(bf)?;
  let layer = BurnPackedInt4HadamardLinear::from_safetensors_bytes(
    &st_bytes,
    cfg.d_model,
    cfg.awq_out_features,
    cfg.awq_group_size,
  )?;
  let batch_rows = bf
    .x_outlier_shape
    .first()
    .copied()
    .ok_or_else(|| FerriteError::Dimension("empty x_outlier_shape".to_string()))?;

  let burn_f32act = layer.forward_online_fwht(&bf.x_outlier, batch_rows, false)?;
  let burn_w4a4 = layer.forward_online_fwht(&bf.x_outlier, batch_rows, true)?;
  let burn_f32_err = max_abs_diff(&burn_f32act, &bf.golden_fwht_w4_f32act)?;
  let burn_w4a4_err = max_abs_diff(&burn_w4a4, &bf.golden_fwht_w4a4)?;

  assert_below("burn_fwht_w4_f32act", burn_f32_err, 1.0e-5)?;
  assert_below("burn_fwht_w4a4", burn_w4a4_err, 1.0e-5)?;

  let iters = bench_iters.max(1);
  let t0 = Instant::now();
  for _ in 0..iters {
    let _ = layer.forward_online_fwht(&bf.x_outlier, batch_rows, true)?;
  }
  let burn_us = t0.elapsed().as_secs_f64() * 1.0e6 / f64::from(iters);

  let report = BurnInt4VerificationReport {
    safetensors_total_bytes: st_bytes.len(),
    safetensors_header_bytes: st_hdr_bytes,
    unpacked_weight_shape: [cfg.d_model, cfg.awq_out_features],
    fwht_w4_f32act_max_abs_err: burn_f32_err,
    fwht_w4a4_max_abs_err: burn_w4a4_err,
    burn_flex_latency_us: (burn_us * 100.0).round() / 100.0,
  };
  Ok((layer, report))
}

#[cfg(test)]
mod tests {
  use super::*;
  use ferrite_core::{default_fixture_path, load_fixture_with_sha256};

  #[test]
  fn burn_packed_int4_fwht_w4a16_and_w4a4_match_l4_golden() -> FerriteResult<()> {
    let (fix, _) = load_fixture_with_sha256(&default_fixture_path())?;
    let (layer, report) = verify_burn_int4_golden(&fix, 5)?;
    assert_eq!(report.unpacked_weight_shape, [fix.config.d_model, fix.config.awq_out_features]);
    assert!(report.fwht_w4_f32act_max_abs_err < 1.0e-5);
    assert!(report.fwht_w4a4_max_abs_err < 1.0e-5);

    // Negative gate: mismatched batch size must fail closed.
    assert!(layer.forward_online_fwht(&[0.0_f32; 16], 1, true).is_err());
    Ok(())
  }

  #[test]
  fn burn_packed_int4_rejects_bad_dimensions_and_corrupted_safetensors() -> FerriteResult<()> {
    let (fix, _) = load_fixture_with_sha256(&default_fixture_path())?;
    let (st_bytes, _) = pack_int4_to_safetensors_bytes(&fix.burn_int4_hadamard)?;
    // Invalid n_out (not divisible by 8) and invalid group size (0) must be rejected.
    assert!(BurnPackedInt4HadamardLinear::from_safetensors_bytes(&st_bytes, 256, 127, 64).is_err());
    assert!(BurnPackedInt4HadamardLinear::from_safetensors_bytes(&st_bytes, 256, 128, 0).is_err());
    // Corrupted SafeTensors bytes must be rejected.
    assert!(
      BurnPackedInt4HadamardLinear::from_safetensors_bytes(b"corrupted", 256, 128, 64).is_err()
    );
    Ok(())
  }
}
