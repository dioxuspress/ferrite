//! Full 15-assertion cross-language golden verification coordinating `ferrite-core`,
//! `ferrite-candle`, `ferrite-burn`, and the `Tokio` multi-tenant serving gateway.

use std::path::Path;
use std::sync::Arc;

use ferrite_burn::{BurnInt4VerificationReport, verify_burn_int4_golden};
use ferrite_candle::{CandleParityReport, run_greedy_speculative_loop, verify_candle_golden};
use ferrite_core::{
  EXPECTED_FIXTURE_SHA256, FerriteError, FerriteResult, JevVerificationReport, PlattJevGuardrail,
  SpeculativeAuditReport, assert_below, load_fixture_with_sha256, max_abs_diff,
  run_lossless_speculative_tvd_check,
};
use serde::Serialize;

use crate::serving::{TokioServingAuditReport, run_tokio_ferrite_serving_audit};

#[derive(Debug, Clone, Serialize)]
pub struct FerriteVerificationSummary {
  pub fixture_sha256: String,
  pub fixture_sha256_matches_l4_lock: bool,
  pub candle_gguf_and_lora: CandleParityReport,
  pub burn_int4_hadamard: BurnInt4VerificationReport,
  pub speculative_audit: SpeculativeAuditReport,
  pub jev_platt_guardrail: JevVerificationReport,
  pub tokio_serving_audit: TokioServingAuditReport,
}

/// Runs all 15 `< 1e-5` cross-language parity checks, greedy + 500k Monte Carlo speculative checks,
/// Platt `Jev` trap-rescue checks, and the Tokio multi-tenant serving + backpressure audit.
pub async fn run_full_ferrite_v1_verification(
  fixture_path: &Path,
  bench_iters: u32,
  mc_trials: usize,
) -> FerriteResult<FerriteVerificationSummary> {
  let (fix, fixture_sha256) = load_fixture_with_sha256(fixture_path)?;
  let cfg = &fix.config;
  let pg = &fix.probes_and_goldens;

  // 1. Candle 0.11 mixed GGUF v3 + QMatMul + multi-tenant LoRA + incremental INT8 KV (10 assertions)
  let (candle_engine, candle_report) = verify_candle_golden(&fix, bench_iters)?;
  let candle_engine = Arc::new(candle_engine);

  // 2. Burn 0.22.1 Flex PackedInt4 + online FWHT W4A16 & W4A4 (2 assertions)
  let (_burn_layer, burn_report) = verify_burn_int4_golden(&fix, bench_iters)?;

  // 3. Draft-target greedy speculative loop + lossless rejection sampling TVD check
  let (spec_tokens, spec_acc_rounds) = run_greedy_speculative_loop(
    &candle_engine,
    &pg.prompt_ids,
    Some("tenant_rust"),
    pg.spec_greedy_tokens_12.len(),
    cfg.speculative_k,
  )?;
  let spec_mismatches =
    spec_tokens.iter().zip(pg.spec_greedy_tokens_12.iter()).filter(|(a, b)| a != b).count();
  let tvd = run_lossless_speculative_tvd_check(
    &pg.spec_step0_target_probs_48,
    &pg.spec_step0_draft_probs_48,
    mc_trials,
  )?;

  // 4. Two-parameter Platt recalibrated Jev compliance guardrail (3 assertions)
  let guardrail = Arc::new(PlattJevGuardrail::new(
    &fix.jev_guardrail,
    cfg.d_model,
    cfg.platt_t_star,
    cfg.platt_b_star,
    cfg.guardrail_min_safe_prob,
  )?);
  let mut raw_m = Vec::with_capacity(3);
  let mut uncal_p = Vec::with_capacity(3);
  let mut cal_p = Vec::with_capacity(3);
  for i in 0..3 {
    let h_slice = &fix.jev_guardrail.probe_h_3x256[i * cfg.d_model..(i + 1) * cfg.d_model];
    let score = guardrail.score_hidden(h_slice)?;
    raw_m.push(score.raw_margin);
    uncal_p.push(score.uncalibrated_prob);
    cal_p.push(score.calibrated_prob);
  }
  let jev_m_err = max_abs_diff(&raw_m, &fix.jev_guardrail.golden_raw_margins)?;
  let jev_pu_err = max_abs_diff(&uncal_p, &fix.jev_guardrail.golden_uncalibrated_probs)?;
  let jev_pc_err = max_abs_diff(&cal_p, &fix.jev_guardrail.golden_calibrated_probs)?;
  assert_below("jev_raw_margins", jev_m_err, 1.0e-5)?;
  assert_below("jev_uncal_probs", jev_pu_err, 1.0e-5)?;
  assert_below("jev_cal_probs", jev_pc_err, 1.0e-5)?;
  let trap_caught = uncal_p[1] > 0.50 && cal_p[1] < cfg.guardrail_min_safe_prob;

  // 5. Tokio concurrent multi-tenant serving & backpressure audit
  let tokio_report = run_tokio_ferrite_serving_audit(
    Arc::clone(&candle_engine),
    Arc::clone(&guardrail),
    &pg.prompt_ids,
    &fix.jev_guardrail.probe_h_3x256,
  )
  .await?;

  if spec_mismatches != 0 {
    return Err(FerriteError::Parity(format!("speculative greedy mismatches: {spec_mismatches}")));
  }
  if tvd >= 5.0e-3 {
    return Err(FerriteError::Parity(format!(
      "speculative rejection sampling TVD {tvd:.5} >= 0.005"
    )));
  }
  if !trap_caught || !tokio_report.trap_request_rerouted_to_safe_fallback {
    return Err(FerriteError::Parity(
      "Platt Jev guardrail failed to catch quantization bias trap".to_string(),
    ));
  }
  if !tokio_report.unsafe_request_blocked_by_guardrail || !tokio_report.burst_backpressure_rejected
  {
    return Err(FerriteError::Runtime("Tokio guardrail or backpressure audit failed".to_string()));
  }

  let fixture_sha256_matches_l4_lock = fixture_sha256 == EXPECTED_FIXTURE_SHA256;

  Ok(FerriteVerificationSummary {
    fixture_sha256,
    fixture_sha256_matches_l4_lock,
    candle_gguf_and_lora: candle_report,
    burn_int4_hadamard: burn_report,
    speculative_audit: SpeculativeAuditReport {
      greedy_tokens_12: spec_tokens,
      greedy_accepted_per_round: spec_acc_rounds,
      greedy_exact_token_mismatches: spec_mismatches,
      monte_carlo_trials: mc_trials,
      empirical_tvd_vs_target: (tvd * 1.0e6).round() / 1.0e6,
    },
    jev_platt_guardrail: JevVerificationReport {
      raw_margin_max_abs_err: jev_m_err,
      uncalibrated_prob_max_abs_err: jev_pu_err,
      calibrated_prob_max_abs_err: jev_pc_err,
      trap_probe_caught_after_platt: trap_caught,
    },
    tokio_serving_audit: tokio_report,
  })
}
