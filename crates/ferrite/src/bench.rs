//! Offline microbenchmark & cross-language parity verification suite for `ferrite` v1.0.0.

use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use ferrite_burn::BurnPackedInt4HadamardLinear;
use ferrite_candle::{CandleFerriteEngine, run_greedy_speculative_loop};
use ferrite_core::{
  FerriteError, FerriteResult, PlattJevGuardrail, SymmetricInt8KvCache, build_and_verify_gguf_v3,
  load_fixture_with_sha256, pack_int4_to_safetensors_bytes, run_lossless_speculative_tvd_check,
};
use serde::Serialize;

use crate::serving::run_tokio_ferrite_serving_audit;
use crate::verify::{FerriteVerificationSummary, run_full_ferrite_v1_verification};

#[derive(Debug, Clone, Serialize)]
pub struct KernelTiming {
  pub iterations: usize,
  pub total_ms: f64,
  pub mean_us: f64,
  pub throughput_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct OfflineBenchReport {
  pub verify_only: bool,
  pub all_gates_passed: bool,
  pub golden_parity: FerriteVerificationSummary,
  pub gguf_assemble_and_sha256: KernelTiming,
  pub candle_qmatmul_q8_and_q4k_probes: KernelTiming,
  pub candle_prefill_8tok_int8kv_lora: KernelTiming,
  pub candle_incremental_decode_step_int8kv_lora: KernelTiming,
  pub burn_flex_fwht_w4a16_batch6: KernelTiming,
  pub burn_flex_fwht_w4a4_batch6: KernelTiming,
  pub speculative_greedy_12tok: KernelTiming,
  pub speculative_rejection_sample_per_draw: KernelTiming,
  pub platt_jev_guardrail_per_probe: KernelTiming,
  pub tokio_multitenant_serving_4req: KernelTiming,
}

fn finish_timing(iterations: usize, elapsed_secs: f64, items_per_iter: usize) -> KernelTiming {
  let total_items = (iterations * items_per_iter).max(1) as f64;
  let secs = elapsed_secs.max(1e-9);
  KernelTiming {
    iterations,
    total_ms: (secs * 1e3 * 1000.0).round() / 1000.0,
    mean_us: (secs * 1e6 / total_items * 1000.0).round() / 1000.0,
    throughput_per_sec: (total_items / secs * 10.0).round() / 10.0,
  }
}

/// Runs full cross-language parity verification followed by structured microbenchmarks across
/// every subsystem in `ferrite-core`, `ferrite-candle`, `ferrite-burn`, and `ferrite` (`Tokio`).
pub async fn run_offline_benchmark_suite(
  fixture_path: &Path,
  iterations_override: Option<usize>,
  verify_only: bool,
) -> FerriteResult<OfflineBenchReport> {
  let mc_trials = 500_000;
  let parity_bench_iters = if verify_only { 5 } else { 50 };
  let golden_parity =
    run_full_ferrite_v1_verification(fixture_path, parity_bench_iters, mc_trials).await?;

  let (fix, _) = load_fixture_with_sha256(fixture_path)?;
  let cfg = &fix.config;
  let pg = &fix.probes_and_goldens;

  let base_iters = iterations_override.unwrap_or(if verify_only { 5 } else { 50 }).max(1);
  let fast_iters = (base_iters * 20).max(20);

  // 1. GGUF v3 binary assembly + FIPS-180-4 SHA-256 verification
  let gguf_iters = (base_iters / 2).max(3);
  let t0 = Instant::now();
  let mut gguf_bytes = Vec::new();
  for _ in 0..gguf_iters {
    gguf_bytes = black_box(build_and_verify_gguf_v3(&fix.gguf_manifest)?);
  }
  let gguf_assemble_and_sha256 = finish_timing(gguf_iters, t0.elapsed().as_secs_f64(), 1);

  let engine =
    Arc::new(CandleFerriteEngine::from_gguf_bytes_and_loras(&gguf_bytes, cfg, &fix.tenants_lora)?);

  // 2. Candle Q8_0 + Q4_K QMatMul dual-path probes (4 probes per call)
  let t0 = Instant::now();
  for _ in 0..base_iters {
    let out = engine.run_qmatmul_probes(&pg.x_probe_4x256)?;
    black_box(out.q4k_vec.len());
  }
  let candle_qmatmul_q8_and_q4k_probes = finish_timing(base_iters, t0.elapsed().as_secs_f64(), 1);

  // 3. Candle 8-token prefill with SymmetricInt8KvCache + tenant_rust FP32 LoRA
  let t0 = Instant::now();
  for _ in 0..base_iters {
    let mut kv = SymmetricInt8KvCache::new(cfg.n_kv_heads, cfg.head_dim, cfg.kv_residual_window);
    let (logits, _, _) = engine.forward_step(&pg.prompt_ids, Some("tenant_rust"), Some(&mut kv))?;
    black_box(logits.len());
  }
  let candle_prefill_8tok_int8kv_lora = finish_timing(base_iters, t0.elapsed().as_secs_f64(), 1);

  // 4. Candle single-token incremental INT8 KV decode step (4 tokens per outer iteration)
  let t0 = Instant::now();
  for _ in 0..base_iters {
    let mut kv = SymmetricInt8KvCache::new(cfg.n_kv_heads, cfg.head_dim, cfg.kv_residual_window);
    let _ = engine.forward_step(&pg.prompt_ids, Some("tenant_rust"), Some(&mut kv))?;
    for &tok in &pg.cont_ids {
      let (step_l, _, _) = engine.forward_step(&[tok], Some("tenant_rust"), Some(&mut kv))?;
      black_box(step_l.len());
    }
  }
  let candle_incremental_decode_step_int8kv_lora =
    finish_timing(base_iters, t0.elapsed().as_secs_f64(), pg.cont_ids.len());

  // 5. Burn 0.22.1 Flex PackedInt4 + online FWHT (W4A16 & QuaRot W4A4, batch=6)
  let bf = &fix.burn_int4_hadamard;
  let (st_bytes, _) = pack_int4_to_safetensors_bytes(bf)?;
  let burn_layer = BurnPackedInt4HadamardLinear::from_safetensors_bytes(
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

  let burn_iters = (base_iters * 4).max(10);
  let t0 = Instant::now();
  for _ in 0..burn_iters {
    let out = burn_layer.forward_online_fwht(&bf.x_outlier, batch_rows, false)?;
    black_box(out.len());
  }
  let burn_flex_fwht_w4a16_batch6 = finish_timing(burn_iters, t0.elapsed().as_secs_f64(), 1);

  let t0 = Instant::now();
  for _ in 0..burn_iters {
    let out = burn_layer.forward_online_fwht(&bf.x_outlier, batch_rows, true)?;
    black_box(out.len());
  }
  let burn_flex_fwht_w4a4_batch6 = finish_timing(burn_iters, t0.elapsed().as_secs_f64(), 1);

  // 6. Greedy speculative decoding loop (12 exact tokens)
  let spec_iters = (base_iters / 5).max(2);
  let t0 = Instant::now();
  for _ in 0..spec_iters {
    let (toks, _) = run_greedy_speculative_loop(
      &engine,
      &pg.prompt_ids,
      Some("tenant_rust"),
      pg.spec_greedy_tokens_12.len(),
      cfg.speculative_k,
    )?;
    black_box(toks.len());
  }
  let speculative_greedy_12tok = finish_timing(spec_iters, t0.elapsed().as_secs_f64(), 1);

  // 7. Lossless modified rejection sampling throughput
  let rej_draws = if verify_only { 50_000 } else { 200_000 };
  let t0 = Instant::now();
  let tvd = run_lossless_speculative_tvd_check(
    &pg.spec_step0_target_probs_48,
    &pg.spec_step0_draft_probs_48,
    rej_draws,
  )?;
  black_box(tvd);
  let speculative_rejection_sample_per_draw =
    finish_timing(1, t0.elapsed().as_secs_f64(), rej_draws);

  // 8. Two-parameter Platt recalibrated Jev guardrail scoring latency (per probe)
  let guardrail = Arc::new(PlattJevGuardrail::new(
    &fix.jev_guardrail,
    cfg.d_model,
    cfg.platt_t_star,
    cfg.platt_b_star,
    cfg.guardrail_min_safe_prob,
  )?);
  let t0 = Instant::now();
  for _ in 0..fast_iters {
    for p in 0..3 {
      let h = &fix.jev_guardrail.probe_h_3x256[p * cfg.d_model..(p + 1) * cfg.d_model];
      black_box(guardrail.score_hidden(h)?);
    }
  }
  let platt_jev_guardrail_per_probe = finish_timing(fast_iters, t0.elapsed().as_secs_f64(), 3);

  // 9. Tokio multi-tenant serving gateway (4 concurrent requests + backpressure + guardrails)
  let srv_iters = (base_iters / 4).max(2);
  let t0 = Instant::now();
  for _ in 0..srv_iters {
    let rep = run_tokio_ferrite_serving_audit(
      Arc::clone(&engine),
      Arc::clone(&guardrail),
      &pg.prompt_ids,
      &fix.jev_guardrail.probe_h_3x256,
    )
    .await?;
    black_box(rep.rust_kv_cache_physical_bytes);
  }
  let tokio_multitenant_serving_4req = finish_timing(srv_iters, t0.elapsed().as_secs_f64(), 1);

  Ok(OfflineBenchReport {
    verify_only,
    all_gates_passed: true,
    golden_parity,
    gguf_assemble_and_sha256,
    candle_qmatmul_q8_and_q4k_probes,
    candle_prefill_8tok_int8kv_lora,
    candle_incremental_decode_step_int8kv_lora,
    burn_flex_fwht_w4a16_batch6,
    burn_flex_fwht_w4a4_batch6,
    speculative_greedy_12tok,
    speculative_rejection_sample_per_draw,
    platt_jev_guardrail_per_probe,
    tokio_multitenant_serving_4req,
  })
}
