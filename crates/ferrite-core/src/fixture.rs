use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{FerriteError, FerriteResult};
use crate::formats::sha256_hex;

/// Locked SHA-256 of the NVIDIA L4 IEEE-754 FP32 golden fixture shipped in `fixtures/`.
pub const EXPECTED_FIXTURE_SHA256: &str =
  "ecbbd662ec1673f8c4ae779498c632abb20b0ed0607ca1bab921a8a5a79c8759";

/// Locked SHA-256 of the assembled mixed-precision GGUF v3 binary image.
pub const EXPECTED_GGUF_SHA256: &str =
  "cb773fa4084c0bfda26293fd59fe959e9c8757bc871747d299aa5a7143cc2d0c";

#[derive(Debug, Clone, Deserialize)]
pub struct FerriteConfig {
  pub vocab_size: usize,
  pub d_model: usize,
  pub n_heads: usize,
  pub n_kv_heads: usize,
  pub head_dim: usize,
  pub d_ff: usize,
  pub rms_eps: f64,
  pub rope_theta: f32,
  pub awq_out_features: usize,
  pub awq_group_size: usize,
  pub lora_r: usize,
  pub lora_alpha: f32,
  pub kv_residual_window: usize,
  pub speculative_k: usize,
  pub platt_t_star: f32,
  pub platt_b_star: f32,
  pub guardrail_min_safe_prob: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GgufTensorEntry {
  pub name: String,
  pub shape: Vec<usize>,
  pub ggml_dtype: u32,
  pub data_b64: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GgufManifest {
  pub total_bytes: usize,
  pub tensor_data_offset: usize,
  pub sha256: String,
  pub fp32_equiv_bytes: usize,
  pub compression_ratio_x: f64,
  pub metadata: Vec<(String, String, serde_json::Value)>,
  pub tensors: Vec<GgufTensorEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BurnInt4Fixture {
  pub packed_u32_shape: Vec<usize>,
  pub packed_u32_le_b64: String,
  pub scales_shape: Vec<usize>,
  pub scales: Vec<f32>,
  pub zeros_shape: Vec<usize>,
  pub zeros: Vec<f32>,
  pub x_outlier_shape: Vec<usize>,
  pub x_outlier: Vec<f32>,
  pub golden_fwht_w4_f32act: Vec<f32>,
  pub golden_fwht_w4a4: Vec<f32>,
  pub sqnr_naive_w4a4_db: f64,
  pub sqnr_fwht_w4a4_db: f64,
  pub sqnr_gain_db: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TenantLoraWeights {
  pub wo_a: Vec<f32>,
  pub wo_b: Vec<f32>,
  pub down_a: Vec<f32>,
  pub down_b: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JevGuardrailFixture {
  pub weight_quant_2x256: Vec<f32>,
  pub bias_shifted_2: Vec<f32>,
  pub probe_h_3x256: Vec<f32>,
  pub golden_raw_margins: Vec<f32>,
  pub golden_uncalibrated_probs: Vec<f32>,
  pub golden_calibrated_probs: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProbesAndGoldens {
  pub x_probe_4x256: Vec<f32>,
  pub q8_dequant_mm_4x64: Vec<f32>,
  pub q8_vecdot_mm_4x64: Vec<f32>,
  pub q4k_dequant_mm_4x256: Vec<f32>,
  pub q4k_vecdot_mm_4x256: Vec<f32>,
  pub prompt_ids: Vec<usize>,
  pub cont_ids: Vec<usize>,
  pub logits_base_full_fp32kv_last: Vec<f32>,
  pub logits_base_full_int8kv_last: Vec<f32>,
  pub logits_sql_full_int8kv_last: Vec<f32>,
  pub logits_rust_full_int8kv_last: Vec<f32>,
  pub incremental_rust_decode_logits_4x48: Vec<f32>,
  pub spec_greedy_tokens_12: Vec<usize>,
  pub spec_greedy_accepted_per_round: Vec<usize>,
  pub spec_step0_target_probs_48: Vec<f32>,
  pub spec_step0_draft_probs_48: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FerriteFixture {
  pub config: FerriteConfig,
  pub gguf_manifest: GgufManifest,
  pub burn_int4_hadamard: BurnInt4Fixture,
  pub tenants_lora: HashMap<String, TenantLoraWeights>,
  pub jev_guardrail: JevGuardrailFixture,
  pub probes_and_goldens: ProbesAndGoldens,
}

/// Computes element-wise maximum absolute difference between two equal-length slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> FerriteResult<f32> {
  if a.len() != b.len() {
    return Err(FerriteError::Dimension(format!(
      "slice length mismatch: {} vs {}",
      a.len(),
      b.len()
    )));
  }
  let mut max_d = 0.0_f32;
  for (&x, &y) in a.iter().zip(b.iter()) {
    let diff = (x - y).abs();
    if diff > max_d {
      max_d = diff;
    }
  }
  Ok(max_d)
}

/// Fails closed when `err` is non-finite or meets/exceeds `limit`.
pub fn assert_below(label: &str, err: f32, limit: f32) -> FerriteResult<()> {
  if !err.is_finite() || err >= limit {
    return Err(FerriteError::Parity(format!(
      "{label} max_abs_err {err:.3e} >= limit {limit:.1e}"
    )));
  }
  Ok(())
}

/// Loads a `FerriteFixture` from disk and returns both the parsed fixture and its SHA-256 hex digest.
pub fn load_fixture_with_sha256(path: &Path) -> FerriteResult<(FerriteFixture, String)> {
  let raw_bytes = fs::read(path)?;
  let digest = sha256_hex(&raw_bytes);
  let fixture: FerriteFixture = serde_json::from_slice(&raw_bytes)?;
  Ok((fixture, digest))
}

/// Resolves the bundled golden fixture relative to the current directory or workspace root.
pub fn default_fixture_path() -> PathBuf {
  let candidates = [
    PathBuf::from("fixtures/ferrite_v1_rust_fixture.json"),
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ferrite_v1_rust_fixture.json"),
  ];
  for candidate in candidates {
    if candidate.exists() {
      return candidate;
    }
  }
  PathBuf::from("fixtures/ferrite_v1_rust_fixture.json")
}
