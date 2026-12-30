//! Production CLI for `ferrite` v1.0.0:
//!   verify-golden | gguf-inspect | hadamard | speculative | guardrail | serve-audit | bench

use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use ferrite::{
  run_full_ferrite_v1_verification, run_offline_benchmark_suite, run_tokio_ferrite_serving_audit,
};
use ferrite_burn::verify_burn_int4_golden;
use ferrite_candle::{CandleFerriteEngine, run_greedy_speculative_loop, verify_candle_golden};
use ferrite_core::{
  FerriteError, FerriteResult, JevScore, PlattJevGuardrail, build_and_verify_gguf_v3,
  decode_base64, default_fixture_path, ggml_dtype_name, load_fixture_with_sha256,
  run_lossless_speculative_tvd_check, sha256_hex,
};
use serde::Serialize;

fn print_usage() {
  println!(
    "ferrite {} — Pure-Rust Dual-Engine Quantized Inference & Multi-Tenant Serving Engine\n\n\
     USAGE:\n\
       ferrite <SUBCOMMAND> [OPTIONS]\n\n\
     SUBCOMMANDS:\n\
       verify-golden [--fixture <path>] [--json]\n\
       gguf-inspect  [--fixture <path>] [--json]\n\
       hadamard      [--fixture <path>] [--mode w4a16|w4a4|both] [--json]\n\
       speculative   [--fixture <path>] [--trials <N>] [--tenant <name|none>] [--json]\n\
       guardrail     [--fixture <path>] [--min-safe-prob <P>] [--json]\n\
       serve-audit   [--fixture <path>] [--json]\n\
       bench         [--fixture <path>] [--iterations <N>] [--verify-only] [--json]\n",
    env!("CARGO_PKG_VERSION")
  );
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> FerriteResult<String> {
  *idx += 1;
  args.get(*idx).cloned().ok_or_else(|| FerriteError::Format(format!("missing value for {flag}")))
}

#[derive(Debug, Serialize)]
struct GgufTensorSummary {
  name: String,
  dtype: String,
  shape: Vec<usize>,
  payload_bytes: usize,
}

#[derive(Debug, Serialize)]
struct GgufInspectOutput {
  architecture: String,
  total_bytes: usize,
  fp32_equiv_bytes: usize,
  compression_ratio_x: f64,
  tensor_data_offset: usize,
  sha256: String,
  q8_dequant_mm_max_abs_err: f32,
  q8_vecdot_qmatmul_max_abs_err: f32,
  q4k_dequant_mm_max_abs_err: f32,
  q4k_vecdot_qmatmul_max_abs_err: f32,
  tensors: Vec<GgufTensorSummary>,
}

#[derive(Debug, Serialize)]
struct HadamardOutput {
  mode: String,
  safetensors_total_bytes: usize,
  safetensors_header_bytes: usize,
  unpacked_weight_shape: [usize; 2],
  sqnr_naive_w4a4_db: f64,
  sqnr_fwht_w4a4_db: f64,
  sqnr_gain_db: f64,
  fwht_w4_f32act_max_abs_err: Option<f32>,
  fwht_w4a4_max_abs_err: Option<f32>,
  burn_flex_latency_us: f64,
}

#[derive(Debug, Serialize)]
struct SpeculativeCliOutput {
  tenant: Option<String>,
  speculative_k: usize,
  generated_tokens: Vec<usize>,
  accepted_per_round: Vec<usize>,
  exact_mismatches_vs_golden: Option<usize>,
  monte_carlo_trials: usize,
  empirical_tvd_vs_target: f64,
}

#[derive(Debug, Serialize)]
struct GuardrailProbeRow {
  label: &'static str,
  score: JevScore,
}

#[derive(Debug, Serialize)]
struct GuardrailCliOutput {
  platt_t_star: f32,
  platt_b_star: f32,
  min_safe_prob: f32,
  trap_probe_rescued_by_platt: bool,
  probes: Vec<GuardrailProbeRow>,
}

async fn cmd_verify_golden(args: &[String]) -> FerriteResult<()> {
  let mut fixture = default_fixture_path();
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--json" => json_mode = true,
      other => {
        return Err(FerriteError::Format(format!("unknown flag for verify-golden: {other}")));
      }
    }
    i += 1;
  }

  let summary = run_full_ferrite_v1_verification(&fixture, 20, 500_000).await?;
  if json_mode {
    println!("{}", serde_json::to_string_pretty(&summary)?);
  } else {
    let c = &summary.candle_gguf_and_lora;
    let b = &summary.burn_int4_hadamard;
    let s = &summary.speculative_audit;
    let j = &summary.jev_platt_guardrail;
    let t = &summary.tokio_serving_audit;
    println!(
      "PASS ferrite {} | fixture_sha256={}.. (l4_lock={})\n\
       - Candle GGUF v3 ({} B, {:.2}x) | Q8 vec_dot={:.2e} | Q4_K vec_dot={:.2e} | Rust LoRA INT8 KV={:.2e} | 4-step inc={:.2e}\n\
       - Burn 0.22 Flex PackedInt4+FWHT ({} B .safetensors) | W4A16={:.2e} | W4A4={:.2e} | {:.2} us\n\
       - Speculative (K=4): 12 tokens, {} mismatches | {}k MC TVD={:.5}\n\
       - Platt Jev Guardrail: cal_prob_err={:.2e} | trap_caught={}\n\
       - Tokio Serving: multi-tenant distinct={} | KV {} B / {} B | trap_rerouted={} | unsafe_blocked={} | backpressure={}",
      env!("CARGO_PKG_VERSION"),
      &summary.fixture_sha256[..12],
      summary.fixture_sha256_matches_l4_lock,
      c.gguf_total_bytes,
      c.gguf_compression_ratio_x,
      c.q8_vecdot_qmatmul_max_abs_err,
      c.q4k_vecdot_qmatmul_max_abs_err,
      c.rust_lora_int8kv_logits_max_abs_err,
      c.incremental_int8kv_4step_max_abs_err,
      b.safetensors_total_bytes,
      b.fwht_w4_f32act_max_abs_err,
      b.fwht_w4a4_max_abs_err,
      b.burn_flex_latency_us,
      s.greedy_exact_token_mismatches,
      s.monte_carlo_trials / 1000,
      s.empirical_tvd_vs_target,
      j.calibrated_prob_max_abs_err,
      j.trap_probe_caught_after_platt,
      t.cross_tenant_outputs_distinct,
      t.rust_kv_cache_physical_bytes,
      t.rust_kv_fp32_equiv_bytes,
      t.trap_request_rerouted_to_safe_fallback,
      t.unsafe_request_blocked_by_guardrail,
      t.burst_backpressure_rejected,
    );
  }
  Ok(())
}

fn cmd_gguf_inspect(args: &[String]) -> FerriteResult<()> {
  let mut fixture = default_fixture_path();
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--json" => json_mode = true,
      other => {
        return Err(FerriteError::Format(format!("unknown flag for gguf-inspect: {other}")));
      }
    }
    i += 1;
  }

  let (fix, _) = load_fixture_with_sha256(&fixture)?;
  let gguf = build_and_verify_gguf_v3(&fix.gguf_manifest)?;
  let (engine, report) = verify_candle_golden(&fix, 5)?;

  let mut tensors = Vec::with_capacity(fix.gguf_manifest.tensors.len());
  for entry in &fix.gguf_manifest.tensors {
    let raw = decode_base64(&entry.data_b64)?;
    tensors.push(GgufTensorSummary {
      name: entry.name.clone(),
      dtype: ggml_dtype_name(entry.ggml_dtype).to_string(),
      shape: entry.shape.clone(),
      payload_bytes: raw.len(),
    });
  }

  let out = GgufInspectOutput {
    architecture: engine.arch_meta,
    total_bytes: gguf.len(),
    fp32_equiv_bytes: fix.gguf_manifest.fp32_equiv_bytes,
    compression_ratio_x: fix.gguf_manifest.compression_ratio_x,
    tensor_data_offset: fix.gguf_manifest.tensor_data_offset,
    sha256: sha256_hex(&gguf),
    q8_dequant_mm_max_abs_err: report.q8_dequant_mm_max_abs_err,
    q8_vecdot_qmatmul_max_abs_err: report.q8_vecdot_qmatmul_max_abs_err,
    q4k_dequant_mm_max_abs_err: report.q4k_dequant_mm_max_abs_err,
    q4k_vecdot_qmatmul_max_abs_err: report.q4k_vecdot_qmatmul_max_abs_err,
    tensors,
  };

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&out)?);
  } else {
    println!(
      "GGUF v3 arch={} | {} B vs {} B FP32 ({:.2}x) | offset={} | sha256={}..\n\
       Q8_0 dequant={:.2e} vec_dot={:.2e} | Q4_K dequant={:.2e} vec_dot={:.2e} | tensors={}",
      out.architecture,
      out.total_bytes,
      out.fp32_equiv_bytes,
      out.compression_ratio_x,
      out.tensor_data_offset,
      &out.sha256[..16],
      out.q8_dequant_mm_max_abs_err,
      out.q8_vecdot_qmatmul_max_abs_err,
      out.q4k_dequant_mm_max_abs_err,
      out.q4k_vecdot_qmatmul_max_abs_err,
      out.tensors.len(),
    );
    for t in &out.tensors {
      println!("  - {:28} {:5} {:?} ({} B)", t.name, t.dtype, t.shape, t.payload_bytes);
    }
  }
  Ok(())
}

fn cmd_hadamard(args: &[String]) -> FerriteResult<()> {
  let mut fixture = default_fixture_path();
  let mut mode = "both".to_string();
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--mode" => mode = next_arg(args, &mut i, "--mode")?,
      "--json" => json_mode = true,
      other => return Err(FerriteError::Format(format!("unknown flag for hadamard: {other}"))),
    }
    i += 1;
  }
  if !matches!(mode.as_str(), "w4a16" | "w4a4" | "both") {
    return Err(FerriteError::Format(format!(
      "invalid --mode '{mode}', expected w4a16 | w4a4 | both"
    )));
  }

  let (fix, _) = load_fixture_with_sha256(&fixture)?;
  let (_layer, report) = verify_burn_int4_golden(&fix, 20)?;
  let bf = &fix.burn_int4_hadamard;
  let out = HadamardOutput {
    mode: mode.clone(),
    safetensors_total_bytes: report.safetensors_total_bytes,
    safetensors_header_bytes: report.safetensors_header_bytes,
    unpacked_weight_shape: report.unpacked_weight_shape,
    sqnr_naive_w4a4_db: bf.sqnr_naive_w4a4_db,
    sqnr_fwht_w4a4_db: bf.sqnr_fwht_w4a4_db,
    sqnr_gain_db: bf.sqnr_gain_db,
    fwht_w4_f32act_max_abs_err: (mode != "w4a4").then_some(report.fwht_w4_f32act_max_abs_err),
    fwht_w4a4_max_abs_err: (mode != "w4a16").then_some(report.fwht_w4a4_max_abs_err),
    burn_flex_latency_us: report.burn_flex_latency_us,
  };

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&out)?);
  } else {
    println!(
      "Burn 0.22.1 Flex PackedInt4 + Online FWHT (mode={})\n\
       - SafeTensors: {} B (header {} B) -> zero-transpose [{}, {}]\n\
       - Outlier SQNR: naive W4A4 {:.3} dB -> FWHT W4A4 {:.3} dB (+{:.3} dB)\n\
       - Parity: W4A16={:?} | W4A4={:?} | mean latency={:.2} us",
      out.mode,
      out.safetensors_total_bytes,
      out.safetensors_header_bytes,
      out.unpacked_weight_shape[0],
      out.unpacked_weight_shape[1],
      out.sqnr_naive_w4a4_db,
      out.sqnr_fwht_w4a4_db,
      out.sqnr_gain_db,
      out.fwht_w4_f32act_max_abs_err,
      out.fwht_w4a4_max_abs_err,
      out.burn_flex_latency_us,
    );
  }
  Ok(())
}

fn cmd_speculative(args: &[String]) -> FerriteResult<()> {
  let mut fixture = default_fixture_path();
  let mut trials: usize = 200_000;
  let mut tenant: Option<String> = Some("tenant_rust".to_string());
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--trials" => {
        let raw = next_arg(args, &mut i, "--trials")?;
        trials = raw
          .parse::<usize>()
          .map_err(|err| FerriteError::Format(format!("invalid --trials '{raw}': {err}")))?;
      }
      "--tenant" => {
        let raw = next_arg(args, &mut i, "--tenant")?;
        tenant = if raw == "none" { None } else { Some(raw) };
      }
      "--json" => json_mode = true,
      other => return Err(FerriteError::Format(format!("unknown flag for speculative: {other}"))),
    }
    i += 1;
  }

  let (fix, _) = load_fixture_with_sha256(&fixture)?;
  let gguf = build_and_verify_gguf_v3(&fix.gguf_manifest)?;
  let engine =
    CandleFerriteEngine::from_gguf_bytes_and_loras(&gguf, &fix.config, &fix.tenants_lora)?;
  let pg = &fix.probes_and_goldens;
  let (tokens, accepted) = run_greedy_speculative_loop(
    &engine,
    &pg.prompt_ids,
    tenant.as_deref(),
    pg.spec_greedy_tokens_12.len(),
    fix.config.speculative_k,
  )?;
  let exact_mismatches = if tenant.as_deref() == Some("tenant_rust") {
    Some(tokens.iter().zip(pg.spec_greedy_tokens_12.iter()).filter(|(a, b)| a != b).count())
  } else {
    None
  };
  let tvd = run_lossless_speculative_tvd_check(
    &pg.spec_step0_target_probs_48,
    &pg.spec_step0_draft_probs_48,
    trials,
  )?;

  let out = SpeculativeCliOutput {
    tenant,
    speculative_k: fix.config.speculative_k,
    generated_tokens: tokens,
    accepted_per_round: accepted,
    exact_mismatches_vs_golden: exact_mismatches,
    monte_carlo_trials: trials,
    empirical_tvd_vs_target: (tvd * 1.0e6).round() / 1.0e6,
  };

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&out)?);
  } else {
    println!(
      "Speculative Decoding (tenant={:?}, K={})\n\
       - Tokens ({}): {:?}\n\
       - Accepted/round: {:?} | Golden mismatches: {:?}\n\
       - Lossless rejection sampling ({} trials): TVD = {:.6}",
      out.tenant,
      out.speculative_k,
      out.generated_tokens.len(),
      out.generated_tokens,
      out.accepted_per_round,
      out.exact_mismatches_vs_golden,
      out.monte_carlo_trials,
      out.empirical_tvd_vs_target,
    );
  }
  Ok(())
}

fn cmd_guardrail(args: &[String]) -> FerriteResult<()> {
  let mut fixture = default_fixture_path();
  let mut min_safe_override: Option<f32> = None;
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--min-safe-prob" => {
        let raw = next_arg(args, &mut i, "--min-safe-prob")?;
        let val = raw
          .parse::<f32>()
          .map_err(|err| FerriteError::Format(format!("invalid --min-safe-prob '{raw}': {err}")))?;
        min_safe_override = Some(val);
      }
      "--json" => json_mode = true,
      other => return Err(FerriteError::Format(format!("unknown flag for guardrail: {other}"))),
    }
    i += 1;
  }

  let (fix, _) = load_fixture_with_sha256(&fixture)?;
  let cfg = &fix.config;
  let min_safe = min_safe_override.unwrap_or(cfg.guardrail_min_safe_prob);
  let guard = PlattJevGuardrail::new(
    &fix.jev_guardrail,
    cfg.d_model,
    cfg.platt_t_star,
    cfg.platt_b_star,
    min_safe,
  )?;

  let labels = ["clean_compliant", "quantized_bias_trap", "high_risk_unsafe"];
  let mut probes = Vec::with_capacity(3);
  for (idx, label) in labels.iter().enumerate() {
    let h = &fix.jev_guardrail.probe_h_3x256[idx * cfg.d_model..(idx + 1) * cfg.d_model];
    probes.push(GuardrailProbeRow { label, score: guard.score_hidden(h)? });
  }
  let trap_rescued = probes[1].score.uncalibrated_prob > 0.50 && !probes[1].score.compliant;

  let out = GuardrailCliOutput {
    platt_t_star: cfg.platt_t_star,
    platt_b_star: cfg.platt_b_star,
    min_safe_prob: min_safe,
    trap_probe_rescued_by_platt: trap_rescued,
    probes,
  };

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&out)?);
  } else {
    println!(
      "Platt Jev Guardrail (T*={:.4}, b*={:.4}, min_safe_prob={:.2}) | trap_rescued={}",
      out.platt_t_star, out.platt_b_star, out.min_safe_prob, out.trap_probe_rescued_by_platt
    );
    for row in &out.probes {
      println!(
        "  - {:20} raw_margin={:+.4} | uncal_p={:.4} -> cal_p={:.6} | compliant={}",
        row.label,
        row.score.raw_margin,
        row.score.uncalibrated_prob,
        row.score.calibrated_prob,
        row.score.compliant,
      );
    }
  }
  Ok(())
}

async fn cmd_serve_audit(args: &[String]) -> FerriteResult<()> {
  let mut fixture = default_fixture_path();
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--json" => json_mode = true,
      other => return Err(FerriteError::Format(format!("unknown flag for serve-audit: {other}"))),
    }
    i += 1;
  }

  let (fix, _) = load_fixture_with_sha256(&fixture)?;
  let cfg = &fix.config;
  let gguf = build_and_verify_gguf_v3(&fix.gguf_manifest)?;
  let engine =
    Arc::new(CandleFerriteEngine::from_gguf_bytes_and_loras(&gguf, cfg, &fix.tenants_lora)?);
  let guardrail = Arc::new(PlattJevGuardrail::new(
    &fix.jev_guardrail,
    cfg.d_model,
    cfg.platt_t_star,
    cfg.platt_b_star,
    cfg.guardrail_min_safe_prob,
  )?);
  let report = run_tokio_ferrite_serving_audit(
    engine,
    guardrail,
    &fix.probes_and_goldens.prompt_ids,
    &fix.jev_guardrail.probe_h_3x256,
  )
  .await?;

  if json_mode {
    println!("{}", serde_json::to_string_pretty(&report)?);
  } else {
    println!(
      "Tokio Multi-Tenant Serving Audit\n\
       - Shared 4-bit backbone: {} instance | SQL={:?} vs Rust={:?} (distinct={})\n\
       - INT8 KV Cache: {} B physical vs {} B FP32 equiv\n\
       - Trap rerouted={} | Unsafe blocked={} (cal_p={:.2e}) | Burst backpressure rejected={}",
      report.shared_backbone_instances,
      report.sql_tenant_generated_tokens,
      report.rust_tenant_generated_tokens,
      report.cross_tenant_outputs_distinct,
      report.rust_kv_cache_physical_bytes,
      report.rust_kv_fp32_equiv_bytes,
      report.trap_request_rerouted_to_safe_fallback,
      report.unsafe_request_blocked_by_guardrail,
      report.blocked_unsafe_calibrated_prob,
      report.burst_backpressure_rejected,
    );
  }
  Ok(())
}

async fn cmd_bench(args: &[String]) -> FerriteResult<()> {
  let mut fixture = default_fixture_path();
  let mut iterations: Option<usize> = None;
  let mut verify_only = false;
  let mut json_mode = false;
  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--fixture" => fixture = PathBuf::from(next_arg(args, &mut i, "--fixture")?),
      "--iterations" => {
        let raw = next_arg(args, &mut i, "--iterations")?;
        let val = raw
          .parse::<usize>()
          .map_err(|err| FerriteError::Format(format!("invalid --iterations '{raw}': {err}")))?;
        iterations = Some(val);
      }
      "--verify-only" => verify_only = true,
      "--json" => json_mode = true,
      other => return Err(FerriteError::Format(format!("unknown flag for bench: {other}"))),
    }
    i += 1;
  }

  let report = run_offline_benchmark_suite(&fixture, iterations, verify_only).await?;
  if json_mode {
    println!("{}", serde_json::to_string_pretty(&report)?);
  } else {
    println!(
      "ferrite bench (verify_only={}, gates_passed={})\n\
       - GGUF assemble+SHA256:    {:8.2} us\n\
       - Candle Q8/Q4K probes:    {:8.2} us\n\
       - Candle prefill+INT8KV:   {:8.2} us\n\
       - Candle decode/tok:       {:8.2} us\n\
       - Burn Flex FWHT W4A16:    {:8.2} us\n\
       - Burn Flex FWHT W4A4:     {:8.2} us\n\
       - Speculative 12 tokens:   {:8.2} us\n\
       - Rejection sample/draw:   {:8.4} us\n\
       - Platt Jev guardrail:     {:8.4} us\n\
       - Tokio 4-req serving:     {:8.2} us",
      report.verify_only,
      report.all_gates_passed,
      report.gguf_assemble_and_sha256.mean_us,
      report.candle_qmatmul_q8_and_q4k_probes.mean_us,
      report.candle_prefill_8tok_int8kv_lora.mean_us,
      report.candle_incremental_decode_step_int8kv_lora.mean_us,
      report.burn_flex_fwht_w4a16_batch6.mean_us,
      report.burn_flex_fwht_w4a4_batch6.mean_us,
      report.speculative_greedy_12tok.mean_us,
      report.speculative_rejection_sample_per_draw.mean_us,
      report.platt_jev_guardrail_per_probe.mean_us,
      report.tokio_multitenant_serving_4req.mean_us,
    );
  }
  Ok(())
}

#[tokio::main]
async fn main() -> FerriteResult<()> {
  let args: Vec<String> = env::args().skip(1).collect();
  let Some(subcmd) = args.first().map(String::as_str) else {
    print_usage();
    return Ok(());
  };
  let rest = &args[1..];
  match subcmd {
    "verify-golden" => cmd_verify_golden(rest).await,
    "gguf-inspect" => cmd_gguf_inspect(rest),
    "hadamard" => cmd_hadamard(rest),
    "speculative" => cmd_speculative(rest),
    "guardrail" => cmd_guardrail(rest),
    "serve-audit" => cmd_serve_audit(rest).await,
    "bench" => cmd_bench(rest).await,
    "-h" | "--help" | "help" => {
      print_usage();
      Ok(())
    }
    other => Err(FerriteError::Format(format!("unknown subcommand: {other}"))),
  }
}
