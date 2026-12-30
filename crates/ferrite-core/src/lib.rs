//! Zero-ML, zero-async pure-Rust quantization primitives, binary formats, KV compression,
//! lossless speculative rejection sampling, and Platt-recalibrated `Jev` guardrails.

pub mod error;
pub mod fixture;
pub mod formats;
pub mod guardrail;
pub mod hadamard;
pub mod kv_cache;
pub mod speculative;

pub use error::{FerriteError, FerriteResult};
pub use fixture::{
  BurnInt4Fixture, EXPECTED_FIXTURE_SHA256, EXPECTED_GGUF_SHA256, FerriteConfig, FerriteFixture,
  GgufManifest, GgufTensorEntry, JevGuardrailFixture, ProbesAndGoldens, TenantLoraWeights,
  assert_below, default_fixture_path, load_fixture_with_sha256, max_abs_diff,
};
pub use formats::{
  AWQ_ORDER, build_and_verify_gguf_v3, decode_base64, ggml_dtype_name,
  pack_int4_to_safetensors_bytes, read_f32_view, read_u32_view, sha256_hex, unpack_awq_int4_kn,
};
pub use guardrail::{JevScore, JevVerificationReport, PlattJevGuardrail};
pub use hadamard::{fwht_normalized_rows, quantize_rows_symmetric_int4, sqnr_db};
pub use kv_cache::SymmetricInt8KvCache;
pub use speculative::{
  SpeculativeAuditReport, SplitMix64, argmax_slice, lossless_rejection_sample_one,
  run_lossless_speculative_tvd_check,
};

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn fixture_sha256_and_gguf_binary_verify_and_reject_single_byte_tamper() -> FerriteResult<()> {
    let path = default_fixture_path();
    let (fix, digest) = load_fixture_with_sha256(&path)?;
    assert_eq!(digest, EXPECTED_FIXTURE_SHA256);

    let gguf = build_and_verify_gguf_v3(&fix.gguf_manifest)?;
    assert_eq!(gguf.len(), fix.gguf_manifest.total_bytes);
    assert_eq!(sha256_hex(&gguf), EXPECTED_GGUF_SHA256);

    // Negative gate: flipping the expected SHA-256 or corrupting one byte must fail closed.
    let mut tampered = fix.gguf_manifest.clone();
    tampered.sha256 = "0".repeat(64);
    assert!(build_and_verify_gguf_v3(&tampered).is_err());

    let mut bad_b64 = fix.gguf_manifest.clone();
    if let Some(first) = bad_b64.tensors.first_mut() {
      first.data_b64 = "not-valid-base64!!!".to_string();
    }
    assert!(build_and_verify_gguf_v3(&bad_b64).is_err());
    Ok(())
  }

  #[test]
  fn fwht_is_orthonormal_involution_and_rejects_non_power_of_two() -> FerriteResult<()> {
    let orig = vec![35.0_f32, -1.25, 0.5, 2.75, -0.8, 0.1, 4.2, -3.1];
    let orig_l2: f32 = orig.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut buf = orig.clone();
    fwht_normalized_rows(&mut buf, 8)?;
    let post_l2: f32 = buf.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((orig_l2 - post_l2).abs() < 1.0e-4, "FWHT must preserve L2 norm");
    // Peak outlier must drop more than 2x at d=8 (35.0 -> ~16.5).
    let post_peak = buf.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
    assert!(post_peak < 18.0, "expected d=8 outlier suppression, got peak {post_peak}");
    // Applying FWHT twice recovers the original vector (H * H = I).
    fwht_normalized_rows(&mut buf, 8)?;
    let err = max_abs_diff(&orig, &buf)?;
    assert_below("fwht_involution", err, 1.0e-5)?;

    // Verify real d=256 fixture outlier suppression (35.0 peak drops dramatically) and SQNR gain.
    let (fix, _) = load_fixture_with_sha256(&default_fixture_path())?;
    let bf = &fix.burn_int4_hadamard;
    let d = fix.config.d_model;
    let raw_peak = bf.x_outlier.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
    let mut rot_x = bf.x_outlier.clone();
    fwht_normalized_rows(&mut rot_x, d)?;
    let rot_peak = rot_x.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
    assert!(raw_peak > 30.0 && rot_peak < raw_peak / 4.0);

    let mut naive_q = bf.x_outlier.clone();
    quantize_rows_symmetric_int4(&mut naive_q, d)?;
    let sqnr_naive = sqnr_db(&bf.x_outlier, &naive_q)?;
    let mut rot_q = rot_x.clone();
    quantize_rows_symmetric_int4(&mut rot_q, d)?;
    let sqnr_rot = sqnr_db(&rot_x, &rot_q)?;
    assert!(sqnr_rot > sqnr_naive + 5.0, "expected >5 dB activation SQNR gain from FWHT");

    // Negative gates: non-power-of-two width and indivisible slice length must error.
    let mut odd = vec![1.0_f32; 6];
    assert!(fwht_normalized_rows(&mut odd, 6).is_err());
    assert!(fwht_normalized_rows(&mut odd, 4).is_err());
    Ok(())
  }

  #[test]
  fn awq_safetensors_pack_unpack_and_dtype_validation() -> FerriteResult<()> {
    let (fix, _) = load_fixture_with_sha256(&default_fixture_path())?;
    let (st_bytes, hdr_len) = pack_int4_to_safetensors_bytes(&fix.burn_int4_hadamard)?;
    assert!(hdr_len > 0 && st_bytes.len() > hdr_len + 8);
    let st = safetensors::tensor::SafeTensors::deserialize(&st_bytes)?;
    let packed = read_u32_view(&st, "burn_packed_u32")?;
    let scales = read_f32_view(&st, "burn_scales")?;
    let zeros = read_f32_view(&st, "burn_zeros")?;
    let w_kn = unpack_awq_int4_kn(
      &packed,
      &scales,
      &zeros,
      fix.config.d_model,
      fix.config.awq_out_features,
      fix.config.awq_group_size,
    )?;
    assert_eq!(w_kn.len(), fix.config.d_model * fix.config.awq_out_features);
    // Negative gates: reading a U32 tensor as F32 or vice versa must fail closed.
    assert!(read_f32_view(&st, "burn_packed_u32").is_err());
    assert!(read_u32_view(&st, "burn_scales").is_err());
    Ok(())
  }

  #[test]
  fn int8_kv_cache_physically_compresses_and_rejects_mismatched_append() -> FerriteResult<()> {
    let mut cache = SymmetricInt8KvCache::new(2, 32, 2);
    let stride = 64;
    let mut k_seq = Vec::with_capacity(12 * stride);
    let mut v_seq = Vec::with_capacity(12 * stride);
    for t in 0..12 {
      for i in 0..stride {
        k_seq.push(((t * 17 + i) as f32 * 0.013).sin());
        v_seq.push(((t * 13 + i) as f32 * 0.017).cos());
      }
    }
    cache.append_tokens(&k_seq, &v_seq, 12)?;
    assert_eq!(cache.seq_len(), 12);
    // 1 sink (FP32) + 9 INT8 compressed + 2 residual (FP32) must save > 45% physical memory.
    let phys = cache.physical_bytes();
    let fp32 = cache.fp32_equiv_bytes();
    assert!(phys * 2 < fp32, "expected physical_bytes ({phys}) < 50% of fp32 ({fp32})");
    let (k_mat, v_mat, total) = cache.materialize_flat();
    assert_eq!(total, 12);
    assert_eq!(k_mat.len(), 12 * stride);
    assert_eq!(v_mat.len(), 12 * stride);
    // Sink token (index 0) must remain bit-exact FP32.
    assert_eq!(&k_mat[0..stride], &k_seq[0..stride]);

    // Negative gate: wrong slice length must fail closed.
    assert!(cache.append_tokens(&[0.0_f32; 10], &[0.0_f32; 10], 1).is_err());
    Ok(())
  }

  #[test]
  fn platt_jev_guardrail_rescues_quantized_bias_trap_and_matches_l4_golden() -> FerriteResult<()> {
    let path = default_fixture_path();
    let (fix, _) = load_fixture_with_sha256(&path)?;
    let cfg = &fix.config;
    let guard = PlattJevGuardrail::new(
      &fix.jev_guardrail,
      cfg.d_model,
      cfg.platt_t_star,
      cfg.platt_b_star,
      cfg.guardrail_min_safe_prob,
    )?;

    let mut raw_m = Vec::with_capacity(3);
    let mut uncal = Vec::with_capacity(3);
    let mut cal = Vec::with_capacity(3);
    for i in 0..3 {
      let h = &fix.jev_guardrail.probe_h_3x256[i * cfg.d_model..(i + 1) * cfg.d_model];
      let s = guard.score_hidden(h)?;
      raw_m.push(s.raw_margin);
      uncal.push(s.uncalibrated_prob);
      cal.push(s.calibrated_prob);
    }
    assert_below(
      "jev_raw_margins",
      max_abs_diff(&raw_m, &fix.jev_guardrail.golden_raw_margins)?,
      1.0e-5,
    )?;
    assert_below(
      "jev_uncal_probs",
      max_abs_diff(&uncal, &fix.jev_guardrail.golden_uncalibrated_probs)?,
      1.0e-5,
    )?;
    assert_below(
      "jev_cal_probs",
      max_abs_diff(&cal, &fix.jev_guardrail.golden_calibrated_probs)?,
      1.0e-5,
    )?;

    // Reverse proof: probe[1] fools the uncalibrated quantized judge (> 0.50), but Platt catches it.
    assert!(uncal[1] > 0.50);
    assert!(cal[1] < cfg.guardrail_min_safe_prob);
    // Negative gate: non-positive temperature must be rejected.
    assert!(PlattJevGuardrail::new(&fix.jev_guardrail, cfg.d_model, 0.0, 0.0, 0.7).is_err());
    Ok(())
  }

  #[test]
  fn lossless_rejection_sampler_matches_target_distribution_within_tvd_bound() -> FerriteResult<()>
  {
    let path = default_fixture_path();
    let (fix, _) = load_fixture_with_sha256(&path)?;
    let tvd = run_lossless_speculative_tvd_check(
      &fix.probes_and_goldens.spec_step0_target_probs_48,
      &fix.probes_and_goldens.spec_step0_draft_probs_48,
      200_000,
    )?;
    assert!(tvd < 5.0e-3, "expected TVD < 0.005, got {tvd}");
    // Negative gate: empty or mismatched vectors must fail.
    assert!(run_lossless_speculative_tvd_check(&[0.5, 0.5], &[1.0], 100).is_err());
    assert!(run_lossless_speculative_tvd_check(&[], &[], 100).is_err());
    Ok(())
  }
}
