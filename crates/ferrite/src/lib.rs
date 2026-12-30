pub mod bench;
pub mod serving;
pub mod verify;

pub use bench::{KernelTiming, OfflineBenchReport, run_offline_benchmark_suite};
pub use serving::{
  FerriteServingGateway, InferRequest, ServingOutcome, TokioServingAuditReport,
  run_tokio_ferrite_serving_audit,
};
pub use verify::{FerriteVerificationSummary, run_full_ferrite_v1_verification};

#[cfg(test)]
mod tests {
  use super::*;
  use ferrite_core::{FerriteResult, default_fixture_path};

  #[tokio::test]
  async fn full_ferrite_v1_cross_language_parity_and_tokio_serving_pass() -> FerriteResult<()> {
    let summary = run_full_ferrite_v1_verification(&default_fixture_path(), 10, 500_000).await?;
    assert!(summary.fixture_sha256_matches_l4_lock);
    assert!(summary.candle_gguf_and_lora.gguf_sha256_verified);
    assert!(summary.candle_gguf_and_lora.q4k_vecdot_qmatmul_max_abs_err < 1.0e-5);
    assert!(summary.candle_gguf_and_lora.q8_vecdot_qmatmul_max_abs_err < 1.0e-5);
    assert!(summary.candle_gguf_and_lora.q8_dequant_mm_max_abs_err < 1.0e-5);
    assert!(summary.candle_gguf_and_lora.q4k_dequant_mm_max_abs_err < 1.0e-5);
    assert!(summary.candle_gguf_and_lora.rust_lora_int8kv_logits_max_abs_err < 1.0e-5);
    assert!(summary.candle_gguf_and_lora.incremental_int8kv_4step_max_abs_err < 1.0e-5);
    assert!(summary.burn_int4_hadamard.fwht_w4_f32act_max_abs_err < 1.0e-5);
    assert!(summary.burn_int4_hadamard.fwht_w4a4_max_abs_err < 1.0e-5);
    assert_eq!(summary.speculative_audit.greedy_exact_token_mismatches, 0);
    assert!(summary.speculative_audit.empirical_tvd_vs_target < 5.0e-3);
    assert!(summary.jev_platt_guardrail.trap_probe_caught_after_platt);
    assert!(summary.tokio_serving_audit.cross_tenant_outputs_distinct);
    assert!(summary.tokio_serving_audit.trap_request_rerouted_to_safe_fallback);
    assert!(summary.tokio_serving_audit.unsafe_request_blocked_by_guardrail);
    assert!(summary.tokio_serving_audit.burst_backpressure_rejected);
    assert!(
      summary.tokio_serving_audit.rust_kv_cache_physical_bytes
        < summary.tokio_serving_audit.rust_kv_fp32_equiv_bytes / 2
    );
    Ok(())
  }

  #[tokio::test]
  async fn offline_benchmark_verify_only_passes_all_gates() -> FerriteResult<()> {
    let report = run_offline_benchmark_suite(&default_fixture_path(), Some(2), true).await?;
    assert!(report.all_gates_passed);
    assert!(report.verify_only);
    assert!(report.burn_flex_fwht_w4a4_batch6.mean_us > 0.0);
    assert!(report.candle_prefill_8tok_int8kv_lora.mean_us > 0.0);
    Ok(())
  }
}
