//! Isolated `Candle 0.11.0` quantized inference engine:
//! - Mixed-precision `GGUF v3` loading (`F32` norms/embeddings + `Q4_K` backbone + `Q8_0` KV/LM/draft heads);
//! - Dual-path `QMatMul` (`BlockQ8_0` / `BlockQ8K` CPU SIMD `vec_dot`) vs exact dequantized FP32 probes;
//! - Zero-lock shared read-only quantized backbone with dynamic multi-tenant `FP32 LoRA` bypass;
//! - Incremental `SymmetricInt8KvCache` decoding and deterministic greedy speculative decoding.

use std::collections::HashMap;
use std::io::Cursor;
use std::time::Instant;

use candle_core::quantized::{QMatMul, QTensor, gguf_file};
use candle_core::{D, Device as CandleDevice, Module, Tensor as CandleTensor};
use candle_nn::ops as candle_ops;
use ferrite_core::{
  FerriteConfig, FerriteError, FerriteFixture, FerriteResult, SymmetricInt8KvCache,
  TenantLoraWeights, argmax_slice, assert_below, build_and_verify_gguf_v3, decode_base64,
  max_abs_diff,
};
use serde::Serialize;

fn map_candle(err: candle_core::Error) -> FerriteError {
  FerriteError::Runtime(format!("candle error: {err}"))
}

#[derive(Debug, Clone, Serialize)]
pub struct CandleParityReport {
  pub gguf_sha256_verified: bool,
  pub gguf_total_bytes: usize,
  pub gguf_compression_ratio_x: f64,
  pub q8_dequant_mm_max_abs_err: f32,
  pub q8_vecdot_act_kernel: String,
  pub q8_vecdot_qmatmul_max_abs_err: f32,
  pub q4k_dequant_mm_max_abs_err: f32,
  pub q4k_vecdot_qmatmul_max_abs_err: f32,
  pub base_fp32kv_logits_max_abs_err: f32,
  pub base_int8kv_logits_max_abs_err: f32,
  pub sql_lora_int8kv_logits_max_abs_err: f32,
  pub rust_lora_int8kv_logits_max_abs_err: f32,
  pub incremental_int8kv_4step_max_abs_err: f32,
  pub incremental_vs_full_final_tok_err: f32,
  pub candle_decode_step_latency_us: f64,
}

pub struct QMatMulProbeOutputs {
  pub q8_deq: Vec<f32>,
  pub q8_vec: Vec<f32>,
  pub q4k_deq: Vec<f32>,
  pub q4k_vec: Vec<f32>,
}

struct LoadedAdapter {
  wo_a_t: CandleTensor,
  wo_b_t: CandleTensor,
  down_a_t: CandleTensor,
  down_b_t: CandleTensor,
}

/// Read-only `Candle 0.11.0` mixed-precision `GGUF` + dynamic multi-tenant `FP32 LoRA` engine.
pub struct CandleFerriteEngine {
  pub cfg: FerriteConfig,
  pub device: CandleDevice,
  pub arch_meta: String,
  tok_embeddings: CandleTensor,
  attn_norm: CandleTensor,
  ffn_norm: CandleTensor,
  output_norm: CandleTensor,
  pub qmm_q4k_probe: QMatMul,
  pub qmm_q8_probe: QMatMul,
  wq_t: CandleTensor,
  wk_t: CandleTensor,
  wv_t: CandleTensor,
  wo_t: CandleTensor,
  wgate_t: CandleTensor,
  wup_t: CandleTensor,
  wdown_t: CandleTensor,
  lm_head_t: CandleTensor,
  draft_head_t: CandleTensor,
  adapters: HashMap<String, LoadedAdapter>,
}

impl CandleFerriteEngine {
  pub fn from_gguf_bytes_and_loras(
    gguf_bytes: &[u8],
    cfg: &FerriteConfig,
    tenants: &HashMap<String, TenantLoraWeights>,
  ) -> FerriteResult<Self> {
    let device = CandleDevice::Cpu;
    let mut cursor = Cursor::new(gguf_bytes);
    let content = gguf_file::Content::read(&mut cursor).map_err(map_candle)?;

    let arch_meta = content
      .metadata
      .get("general.architecture")
      .ok_or_else(|| FerriteError::Format("missing general.architecture in GGUF".to_string()))?
      .to_string()
      .map_err(map_candle)?
      .clone();

    let load_qt = |name: &str, cur: &mut Cursor<&[u8]>| -> FerriteResult<QTensor> {
      content.tensor(cur, name, &device).map_err(map_candle)
    };

    let tok_embeddings =
      load_qt("tok_embeddings.weight", &mut cursor)?.dequantize(&device).map_err(map_candle)?;
    let attn_norm =
      load_qt("blk.0.attn_norm.weight", &mut cursor)?.dequantize(&device).map_err(map_candle)?;
    let ffn_norm =
      load_qt("blk.0.ffn_norm.weight", &mut cursor)?.dequantize(&device).map_err(map_candle)?;
    let output_norm =
      load_qt("output_norm.weight", &mut cursor)?.dequantize(&device).map_err(map_candle)?;

    let qt_wq = load_qt("blk.0.attn_q.weight", &mut cursor)?;
    let qt_wk = load_qt("blk.0.attn_k.weight", &mut cursor)?;
    let qt_wv = load_qt("blk.0.attn_v.weight", &mut cursor)?;
    let qt_wo = load_qt("blk.0.attn_output.weight", &mut cursor)?;
    let qt_gate = load_qt("blk.0.ffn_gate.weight", &mut cursor)?;
    let qt_up = load_qt("blk.0.ffn_up.weight", &mut cursor)?;
    let qt_down = load_qt("blk.0.ffn_down.weight", &mut cursor)?;
    let qt_out = load_qt("output.weight", &mut cursor)?;
    let qt_draft = load_qt("draft_head.weight", &mut cursor)?;

    let deq_t = |qt: &QTensor| -> FerriteResult<CandleTensor> {
      qt.dequantize(&device)
        .map_err(map_candle)?
        .t()
        .map_err(map_candle)?
        .contiguous()
        .map_err(map_candle)
    };

    let wq_t = deq_t(&qt_wq)?;
    let wk_t = deq_t(&qt_wk)?;
    let wv_t = deq_t(&qt_wv)?;
    let wo_t = deq_t(&qt_wo)?;
    let wgate_t = deq_t(&qt_gate)?;
    let wup_t = deq_t(&qt_up)?;
    let wdown_t = deq_t(&qt_down)?;
    let lm_head_t = deq_t(&qt_out)?;
    let draft_head_t = deq_t(&qt_draft)?;

    let qmm_q4k_probe = QMatMul::from_qtensor(qt_wq).map_err(map_candle)?;
    let qmm_q8_probe = QMatMul::from_qtensor(qt_wk).map_err(map_candle)?;

    let mut adapters = HashMap::new();
    for (t_name, lw) in tenants {
      let wo_a_t = CandleTensor::from_vec(lw.wo_a.clone(), (cfg.lora_r, cfg.d_model), &device)
        .map_err(map_candle)?
        .t()
        .map_err(map_candle)?
        .contiguous()
        .map_err(map_candle)?;
      let wo_b_t = CandleTensor::from_vec(lw.wo_b.clone(), (cfg.d_model, cfg.lora_r), &device)
        .map_err(map_candle)?
        .t()
        .map_err(map_candle)?
        .contiguous()
        .map_err(map_candle)?;
      let down_a_t = CandleTensor::from_vec(lw.down_a.clone(), (cfg.lora_r, cfg.d_ff), &device)
        .map_err(map_candle)?
        .t()
        .map_err(map_candle)?
        .contiguous()
        .map_err(map_candle)?;
      let down_b_t = CandleTensor::from_vec(lw.down_b.clone(), (cfg.d_model, cfg.lora_r), &device)
        .map_err(map_candle)?
        .t()
        .map_err(map_candle)?
        .contiguous()
        .map_err(map_candle)?;
      adapters.insert(t_name.clone(), LoadedAdapter { wo_a_t, wo_b_t, down_a_t, down_b_t });
    }

    Ok(Self {
      cfg: cfg.clone(),
      device,
      arch_meta,
      tok_embeddings,
      attn_norm,
      ffn_norm,
      output_norm,
      qmm_q4k_probe,
      qmm_q8_probe,
      wq_t,
      wk_t,
      wv_t,
      wo_t,
      wgate_t,
      wup_t,
      wdown_t,
      lm_head_t,
      draft_head_t,
      adapters,
    })
  }

  /// Runs both native `QMatMul` (`BlockQ8_0`/`BlockQ8K` CPU SIMD `vec_dot`) and exact dequantized probes.
  pub fn run_qmatmul_probes(&self, x_probe: &[f32]) -> FerriteResult<QMatMulProbeOutputs> {
    let x =
      CandleTensor::from_slice(x_probe, (4, self.cfg.d_model), &self.device).map_err(map_candle)?;
    let q8_deq = x
      .matmul(&self.wk_t)
      .map_err(map_candle)?
      .flatten_all()
      .map_err(map_candle)?
      .to_vec1::<f32>()
      .map_err(map_candle)?;
    let q8_vec = self
      .qmm_q8_probe
      .forward(&x)
      .map_err(map_candle)?
      .flatten_all()
      .map_err(map_candle)?
      .to_vec1::<f32>()
      .map_err(map_candle)?;
    let q4k_deq = x
      .matmul(&self.wq_t)
      .map_err(map_candle)?
      .flatten_all()
      .map_err(map_candle)?
      .to_vec1::<f32>()
      .map_err(map_candle)?;
    let q4k_vec = self
      .qmm_q4k_probe
      .forward(&x)
      .map_err(map_candle)?
      .flatten_all()
      .map_err(map_candle)?
      .to_vec1::<f32>()
      .map_err(map_candle)?;
    Ok(QMatMulProbeOutputs { q8_deq, q8_vec, q4k_deq, q4k_vec })
  }

  fn rms_norm(&self, x_2d: &CandleTensor, weight_1d: &CandleTensor) -> FerriteResult<CandleTensor> {
    let sq = x_2d.sqr().map_err(map_candle)?;
    let mean_sq = sq.mean_keepdim(D::Minus1).map_err(map_candle)?;
    let inv_rms = (mean_sq + self.cfg.rms_eps)
      .map_err(map_candle)?
      .sqrt()
      .map_err(map_candle)?
      .recip()
      .map_err(map_candle)?;
    x_2d.broadcast_mul(&inv_rms).map_err(map_candle)?.broadcast_mul(weight_1d).map_err(map_candle)
  }

  fn apply_rope_bthd(&self, x: &CandleTensor, pos_offset: usize) -> FerriteResult<CandleTensor> {
    let (_b, t_len, n_h, d_h) = x.dims4().map_err(map_candle)?;
    let half = d_h / 2;
    let mut cos_buf = Vec::with_capacity(t_len * half);
    let mut sin_buf = Vec::with_capacity(t_len * half);
    for t in 0..t_len {
      let pos = (pos_offset + t) as f32;
      for i in 0..half {
        let exponent = (2 * i) as f32 / (d_h as f32);
        let inv_freq = 1.0_f32 / self.cfg.rope_theta.powf(exponent);
        let angle = pos * inv_freq;
        cos_buf.push(angle.cos());
        sin_buf.push(angle.sin());
      }
    }
    let cos = CandleTensor::from_vec(cos_buf, (1, t_len, 1, half), &self.device)
      .map_err(map_candle)?
      .broadcast_as((1, t_len, n_h, half))
      .map_err(map_candle)?;
    let sin = CandleTensor::from_vec(sin_buf, (1, t_len, 1, half), &self.device)
      .map_err(map_candle)?
      .broadcast_as((1, t_len, n_h, half))
      .map_err(map_candle)?;
    let x1 = x.narrow(3, 0, half).map_err(map_candle)?;
    let x2 = x.narrow(3, half, half).map_err(map_candle)?;
    let r1 = (x1.mul(&cos).map_err(map_candle)? - x2.mul(&sin).map_err(map_candle)?)
      .map_err(map_candle)?;
    let r2 = (x2.mul(&cos).map_err(map_candle)? + x1.mul(&sin).map_err(map_candle)?)
      .map_err(map_candle)?;
    CandleTensor::cat(&[&r1, &r2], 3).map_err(map_candle)
  }

  /// Executes a prefill or incremental decode step with optional `SymmetricInt8KvCache` and tenant `FP32 LoRA`.
  pub fn forward_step(
    &self,
    token_ids: &[usize],
    tenant: Option<&str>,
    mut kv_cache: Option<&mut SymmetricInt8KvCache>,
  ) -> FerriteResult<(Vec<f32>, Vec<f32>, usize)> {
    let q_len = token_ids.len();
    if q_len == 0 {
      return Err(FerriteError::Dimension("token_ids must be non-empty".to_string()));
    }
    let d_m = self.cfg.d_model;
    let n_q = self.cfg.n_heads;
    let n_kv = self.cfg.n_kv_heads;
    let d_h = self.cfg.head_dim;
    let pos_off = kv_cache.as_ref().map_or(0, |c| c.seq_len());

    let ids_u32: Vec<u32> = token_ids.iter().map(|&id| id as u32).collect();
    let ids_t = CandleTensor::from_vec(ids_u32, (q_len,), &self.device).map_err(map_candle)?;
    let h = self.tok_embeddings.index_select(&ids_t, 0).map_err(map_candle)?;
    let hn = self.rms_norm(&h, &self.attn_norm)?;

    let q_raw = hn
      .matmul(&self.wq_t)
      .map_err(map_candle)?
      .reshape((1, q_len, n_q, d_h))
      .map_err(map_candle)?;
    let k_raw = hn
      .matmul(&self.wk_t)
      .map_err(map_candle)?
      .reshape((1, q_len, n_kv, d_h))
      .map_err(map_candle)?;
    let v_raw = hn
      .matmul(&self.wv_t)
      .map_err(map_candle)?
      .reshape((1, q_len, n_kv, d_h))
      .map_err(map_candle)?;

    let q = self.apply_rope_bthd(&q_raw, pos_off)?;
    let k_new = self.apply_rope_bthd(&k_raw, pos_off)?;

    let (k_use, v_use) = if let Some(cache) = kv_cache.as_mut() {
      let k_vec = k_new.flatten_all().map_err(map_candle)?.to_vec1::<f32>().map_err(map_candle)?;
      let v_vec = v_raw.flatten_all().map_err(map_candle)?.to_vec1::<f32>().map_err(map_candle)?;
      cache.append_tokens(&k_vec, &v_vec, q_len)?;
      let (k_mat, v_mat, total) = cache.materialize_flat();
      let kt =
        CandleTensor::from_vec(k_mat, (1, total, n_kv, d_h), &self.device).map_err(map_candle)?;
      let vt =
        CandleTensor::from_vec(v_mat, (1, total, n_kv, d_h), &self.device).map_err(map_candle)?;
      (kt, vt)
    } else {
      (k_new, v_raw)
    };

    let total_len = k_use.dims4().map_err(map_candle)?.1;
    let gqa_rep = n_q / n_kv;
    let k_rep = k_use
      .unsqueeze(3)
      .map_err(map_candle)?
      .broadcast_as((1, total_len, n_kv, gqa_rep, d_h))
      .map_err(map_candle)?
      .reshape((1, total_len, n_q, d_h))
      .map_err(map_candle)?;
    let v_rep = v_use
      .unsqueeze(3)
      .map_err(map_candle)?
      .broadcast_as((1, total_len, n_kv, gqa_rep, d_h))
      .map_err(map_candle)?
      .reshape((1, total_len, n_q, d_h))
      .map_err(map_candle)?;

    let q_bhqd = q.permute((0, 2, 1, 3)).map_err(map_candle)?.contiguous().map_err(map_candle)?;
    let k_bhsd =
      k_rep.permute((0, 2, 1, 3)).map_err(map_candle)?.contiguous().map_err(map_candle)?;
    let v_bhsd =
      v_rep.permute((0, 2, 1, 3)).map_err(map_candle)?.contiguous().map_err(map_candle)?;

    let scale = 1.0_f64 / (d_h as f64).sqrt();
    let k_t = k_bhsd.transpose(2, 3).map_err(map_candle)?.contiguous().map_err(map_candle)?;
    let mut scores = (q_bhqd.matmul(&k_t).map_err(map_candle)? * scale).map_err(map_candle)?;

    let mut mask_vals = Vec::with_capacity(q_len * total_len);
    for qi in 0..q_len {
      let q_abs = pos_off + qi;
      for ki in 0..total_len {
        mask_vals.push(if ki <= q_abs { 0.0_f32 } else { -1.0e9_f32 });
      }
    }
    let mask = CandleTensor::from_vec(mask_vals, (1, 1, q_len, total_len), &self.device)
      .map_err(map_candle)?;
    scores = scores.broadcast_add(&mask).map_err(map_candle)?;
    let probs = candle_ops::softmax_last_dim(&scores).map_err(map_candle)?;
    let attn_ctx = probs
      .matmul(&v_bhsd)
      .map_err(map_candle)?
      .permute((0, 2, 1, 3))
      .map_err(map_candle)?
      .reshape((q_len, d_m))
      .map_err(map_candle)?;

    let lora_scale = f64::from(self.cfg.lora_alpha / (self.cfg.lora_r as f32));
    let mut o_proj = attn_ctx.matmul(&self.wo_t).map_err(map_candle)?;
    if let Some(t_key) = tenant
      && let Some(ad) = self.adapters.get(t_key)
    {
      let lora_delta = (attn_ctx
        .matmul(&ad.wo_a_t)
        .map_err(map_candle)?
        .matmul(&ad.wo_b_t)
        .map_err(map_candle)?
        * lora_scale)
        .map_err(map_candle)?;
      o_proj = (o_proj + lora_delta).map_err(map_candle)?;
    }
    let h_mid = (&h + &o_proj).map_err(map_candle)?;

    let fn_in = self.rms_norm(&h_mid, &self.ffn_norm)?;
    let gate =
      candle_ops::silu(&fn_in.matmul(&self.wgate_t).map_err(map_candle)?).map_err(map_candle)?;
    let up = fn_in.matmul(&self.wup_t).map_err(map_candle)?;
    let ffn_act = gate.mul(&up).map_err(map_candle)?;
    let mut down_proj = ffn_act.matmul(&self.wdown_t).map_err(map_candle)?;
    if let Some(t_key) = tenant
      && let Some(ad) = self.adapters.get(t_key)
    {
      let lora_delta = (ffn_act
        .matmul(&ad.down_a_t)
        .map_err(map_candle)?
        .matmul(&ad.down_b_t)
        .map_err(map_candle)?
        * lora_scale)
        .map_err(map_candle)?;
      down_proj = (down_proj + lora_delta).map_err(map_candle)?;
    }
    let h_sum = (&h_mid + &down_proj).map_err(map_candle)?;
    let h_out = self.rms_norm(&h_sum, &self.output_norm)?;
    let target_logits = h_out
      .matmul(&self.lm_head_t)
      .map_err(map_candle)?
      .flatten_all()
      .map_err(map_candle)?
      .to_vec1::<f32>()
      .map_err(map_candle)?;
    let draft_logits = h_out
      .matmul(&self.draft_head_t)
      .map_err(map_candle)?
      .flatten_all()
      .map_err(map_candle)?
      .to_vec1::<f32>()
      .map_err(map_candle)?;
    Ok((target_logits, draft_logits, q_len))
  }
}

/// Deterministic K-step draft proposal + single batched K+1 target verification speculative loop.
pub fn run_greedy_speculative_loop(
  engine: &CandleFerriteEngine,
  prompt_ids: &[usize],
  tenant: Option<&str>,
  gen_len: usize,
  k_spec: usize,
) -> FerriteResult<(Vec<usize>, Vec<usize>)> {
  if k_spec == 0 || prompt_ids.is_empty() {
    return Err(FerriteError::Dimension("k_spec and prompt_ids must be non-empty".to_string()));
  }
  let v = engine.cfg.vocab_size;
  let mut seq = prompt_ids.to_vec();
  let mut accepted_per_round = Vec::new();

  while seq.len() - prompt_ids.len() < gen_len {
    let mut cand = seq.clone();
    let mut draft_props = Vec::with_capacity(k_spec);
    for _ in 0..k_spec {
      let (_t_log, d_log, q_len) = engine.forward_step(&cand, tenant, None)?;
      let last_slice = &d_log[(q_len - 1) * v..q_len * v];
      let dtok = argmax_slice(last_slice);
      draft_props.push(dtok);
      cand.push(dtok);
    }

    let (t_verify_log, _d_log, _cand_len) = engine.forward_step(&cand, tenant, None)?;
    let start_pos = seq.len() - 1;
    let mut n_acc = 0;
    let mut emitted = Vec::with_capacity(k_spec + 1);
    let mut rejected = false;
    for (j, &prop_tok) in draft_props.iter().enumerate() {
      let pos = start_pos + j;
      let pred_tok = argmax_slice(&t_verify_log[pos * v..(pos + 1) * v]);
      if pred_tok == prop_tok {
        emitted.push(prop_tok);
        n_acc += 1;
      } else {
        emitted.push(pred_tok);
        rejected = true;
        break;
      }
    }
    if !rejected {
      let bonus_pos = start_pos + k_spec;
      emitted.push(argmax_slice(&t_verify_log[bonus_pos * v..(bonus_pos + 1) * v]));
    }
    accepted_per_round.push(n_acc);
    let rem = gen_len - (seq.len() - prompt_ids.len());
    seq.extend_from_slice(&emitted[..emitted.len().min(rem)]);
  }

  Ok((seq[prompt_ids.len()..].to_vec(), accepted_per_round))
}

fn f16_bits_to_f32(bits: u16) -> f32 {
  let sign = u32::from(bits >> 15) << 31;
  let exp = u32::from((bits >> 10) & 0x1f);
  let frac = u32::from(bits & 0x03ff);
  let out_bits = if exp == 0 {
    if frac == 0 {
      sign
    } else {
      let mut f = frac;
      let mut e: i32 = -14;
      while (f & 0x0400) == 0 {
        f <<= 1;
        e -= 1;
      }
      f &= 0x03ff;
      sign | (((e + 127) as u32) << 23) | (f << 13)
    }
  } else if exp == 31 {
    sign | (0xff << 23) | (frac << 13)
  } else {
    sign | ((exp + 112) << 23) | (frac << 13)
  };
  f32::from_bits(out_bits)
}

/// Mirrors `candle-core 0.11.1`'s `repack_x86::select(GgmlDType::Q8_0, ..)`:
/// on x86_64 CPUs with AVX-VNNI or AVX-512 VNNI (and `n % 16 == 0`, `k % 256 == 0`),
/// Candle repacks `Q8_0` weights with a `+128` offset and quantizes LHS activations
/// into 256-element `BlockQ8K` superblocks rather than 32-element `BlockQ8_0` blocks.
pub fn candle_uses_x86_vnni_q8k_for_q8_0(n: usize, k: usize) -> bool {
  #[cfg(target_arch = "x86_64")]
  {
    if k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(256) {
      return false;
    }
    if std::env::var("MISTRALRS_FORCE_AVX2").as_deref() == Ok("1") {
      return false;
    }
    let force_vnni = std::env::var("MISTRALRS_FORCE_AVXVNNI").as_deref() == Ok("1");
    let has_avx512_vnni = !force_vnni
      && std::arch::is_x86_feature_detected!("avx512f")
      && std::arch::is_x86_feature_detected!("avx512vnni");
    let has_avx_vnni = (force_vnni || std::arch::is_x86_feature_detected!("avxvnni"))
      && std::arch::is_x86_feature_detected!("avx2");
    has_avx512_vnni || has_avx_vnni
  }
  #[cfg(not(target_arch = "x86_64"))]
  {
    let _ = (n, k);
    false
  }
}

/// Exact mathematical reference for `Q8_0` weights multiplied by 256-element `BlockQ8K`
/// quantized activations (the kernel Candle 0.11.1 dispatches on x86_64 VNNI CPUs).
pub fn matmul_q8_0_weights_with_q8k_acts(
  x_mk: &[f32],
  w_q8_buf: &[u8],
  m_rows: usize,
  n_out: usize,
  k_in: usize,
) -> FerriteResult<Vec<f32>> {
  if k_in == 0 || !k_in.is_multiple_of(256) || x_mk.len() != m_rows * k_in {
    return Err(FerriteError::Dimension("invalid shape for Q8_0 x BlockQ8K reference".to_string()));
  }
  let blocks_per_row = k_in / 32;
  let superblocks_per_row = k_in / 256;
  if w_q8_buf.len() != n_out * blocks_per_row * 34 {
    return Err(FerriteError::Format("Q8_0 raw buffer size mismatch".to_string()));
  }

  let mut out = vec![0.0_f32; m_rows * n_out];
  let mut act_qs = vec![0_i8; k_in];
  let mut act_ds = vec![0.0_f32; superblocks_per_row];

  for m in 0..m_rows {
    for sb in 0..superblocks_per_row {
      let row = &x_mk[m * k_in + sb * 256..m * k_in + (sb + 1) * 256];
      let mut amax = 0.0_f32;
      let mut max_val = 0.0_f32;
      for &v in row {
        if amax < v.abs() {
          amax = v.abs();
          max_val = v;
        }
      }
      if amax == 0.0 {
        act_ds[sb] = 0.0;
        act_qs[sb * 256..(sb + 1) * 256].fill(0);
      } else {
        let iscale = -127.0_f32 / max_val;
        act_ds[sb] = 1.0_f32 / iscale;
        for (j, &v) in row.iter().enumerate() {
          act_qs[sb * 256 + j] = (iscale * v).round().clamp(-128.0, 127.0) as i8;
        }
      }
    }

    for n in 0..n_out {
      let mut acc = 0.0_f32;
      for b in 0..blocks_per_row {
        let off = (n * blocks_per_row + b) * 34;
        let wd = f16_bits_to_f32(u16::from_le_bytes([w_q8_buf[off], w_q8_buf[off + 1]]));
        let mut dot_i32 = 0_i32;
        for j in 0..32 {
          dot_i32 += i32::from(w_q8_buf[off + 2 + j] as i8) * i32::from(act_qs[b * 32 + j]);
        }
        acc += (dot_i32 as f32) * (wd * act_ds[b / 8]);
      }
      out[m * n_out + n] = acc;
    }
  }
  Ok(out)
}

/// Loads `CandleFerriteEngine` from the fixture's GGUF manifest and asserts all 10 Candle parity bounds `< 1e-5`.
pub fn verify_candle_golden(
  fix: &FerriteFixture,
  bench_iters: u32,
) -> FerriteResult<(CandleFerriteEngine, CandleParityReport)> {
  let cfg = &fix.config;
  let pg = &fix.probes_and_goldens;
  let gguf_bytes = build_and_verify_gguf_v3(&fix.gguf_manifest)?;
  let engine = CandleFerriteEngine::from_gguf_bytes_and_loras(&gguf_bytes, cfg, &fix.tenants_lora)?;
  if engine.arch_meta != "ferrite" {
    return Err(FerriteError::Format(format!("unexpected GGUF arch: {}", engine.arch_meta)));
  }

  let probes = engine.run_qmatmul_probes(&pg.x_probe_4x256)?;
  let q8_deq_err = max_abs_diff(&probes.q8_deq, &pg.q8_dequant_mm_4x64)?;
  let (q8_vecdot_act_kernel, q8_vec_err) =
    if candle_uses_x86_vnni_q8k_for_q8_0(cfg.n_kv_heads * cfg.head_dim, cfg.d_model) {
      let wk_entry =
        fix.gguf_manifest.tensors.iter().find(|t| t.name == "blk.0.attn_k.weight").ok_or_else(
          || FerriteError::Format("missing blk.0.attn_k.weight in manifest".to_string()),
        )?;
      let wk_raw = decode_base64(&wk_entry.data_b64)?;
      let q8k_ref = matmul_q8_0_weights_with_q8k_acts(
        &pg.x_probe_4x256,
        &wk_raw,
        4,
        cfg.n_kv_heads * cfg.head_dim,
        cfg.d_model,
      )?;
      let cross_isa_delta = max_abs_diff(&probes.q8_vec, &pg.q8_vecdot_mm_4x64)?;
      assert_below("q8_vecdot_cross_isa_q8k_vs_q8_0", cross_isa_delta, 2.0e-2)?;
      ("x86-VNNI BlockQ8K (256-elem)".to_string(), max_abs_diff(&probes.q8_vec, &q8k_ref)?)
    } else {
      ("BlockQ8_0 (32-elem)".to_string(), max_abs_diff(&probes.q8_vec, &pg.q8_vecdot_mm_4x64)?)
    };
  let q4k_deq_err = max_abs_diff(&probes.q4k_deq, &pg.q4k_dequant_mm_4x256)?;
  let q4k_vec_err = max_abs_diff(&probes.q4k_vec, &pg.q4k_vecdot_mm_4x256)?;

  let mut full_ids = pg.prompt_ids.clone();
  full_ids.extend_from_slice(&pg.cont_ids);
  let v = cfg.vocab_size;
  let last_off = (full_ids.len() - 1) * v;

  let (base_fp32_all, _, _) = engine.forward_step(&full_ids, None, None)?;
  let base_fp32_err =
    max_abs_diff(&base_fp32_all[last_off..last_off + v], &pg.logits_base_full_fp32kv_last)?;

  let mut kv_base = SymmetricInt8KvCache::new(cfg.n_kv_heads, cfg.head_dim, cfg.kv_residual_window);
  let (base_i8_all, _, _) = engine.forward_step(&full_ids, None, Some(&mut kv_base))?;
  let base_i8_err =
    max_abs_diff(&base_i8_all[last_off..last_off + v], &pg.logits_base_full_int8kv_last)?;

  let mut kv_sql = SymmetricInt8KvCache::new(cfg.n_kv_heads, cfg.head_dim, cfg.kv_residual_window);
  let (sql_i8_all, _, _) = engine.forward_step(&full_ids, Some("tenant_sql"), Some(&mut kv_sql))?;
  let sql_i8_err =
    max_abs_diff(&sql_i8_all[last_off..last_off + v], &pg.logits_sql_full_int8kv_last)?;

  let mut kv_rust_full =
    SymmetricInt8KvCache::new(cfg.n_kv_heads, cfg.head_dim, cfg.kv_residual_window);
  let (rust_i8_all, _, _) =
    engine.forward_step(&full_ids, Some("tenant_rust"), Some(&mut kv_rust_full))?;
  let rust_i8_err =
    max_abs_diff(&rust_i8_all[last_off..last_off + v], &pg.logits_rust_full_int8kv_last)?;

  let mut kv_inc = SymmetricInt8KvCache::new(cfg.n_kv_heads, cfg.head_dim, cfg.kv_residual_window);
  let _ = engine.forward_step(&pg.prompt_ids, Some("tenant_rust"), Some(&mut kv_inc))?;
  let mut inc_4steps = Vec::with_capacity(pg.cont_ids.len() * v);
  for &tok in &pg.cont_ids {
    let (step_l, _, _) = engine.forward_step(&[tok], Some("tenant_rust"), Some(&mut kv_inc))?;
    inc_4steps.extend_from_slice(&step_l[0..v]);
  }
  let inc_4step_err = max_abs_diff(&inc_4steps, &pg.incremental_rust_decode_logits_4x48)?;
  let inc_vs_full_final = max_abs_diff(
    &inc_4steps[(pg.cont_ids.len() - 1) * v..pg.cont_ids.len() * v],
    &rust_i8_all[last_off..last_off + v],
  )?;

  let iters = bench_iters.max(1);
  let t0 = Instant::now();
  for _ in 0..iters {
    let mut kv_tmp =
      SymmetricInt8KvCache::new(cfg.n_kv_heads, cfg.head_dim, cfg.kv_residual_window);
    let _ = engine.forward_step(&pg.prompt_ids, Some("tenant_rust"), Some(&mut kv_tmp))?;
  }
  let candle_us = t0.elapsed().as_secs_f64() * 1.0e6 / f64::from(iters);

  assert_below("q8_dequant_mm", q8_deq_err, 1.0e-5)?;
  assert_below("q8_vecdot_qmatmul", q8_vec_err, 1.0e-5)?;
  assert_below("q4k_dequant_mm", q4k_deq_err, 1.0e-5)?;
  assert_below("q4k_vecdot_qmatmul", q4k_vec_err, 1.0e-5)?;
  assert_below("base_fp32kv_logits", base_fp32_err, 1.0e-5)?;
  assert_below("base_int8kv_logits", base_i8_err, 1.0e-5)?;
  assert_below("sql_lora_int8kv_logits", sql_i8_err, 1.0e-5)?;
  assert_below("rust_lora_int8kv_logits", rust_i8_err, 1.0e-5)?;
  assert_below("incremental_int8kv_4step", inc_4step_err, 1.0e-5)?;
  assert_below("incremental_vs_full_final_tok", inc_vs_full_final, 1.0e-5)?;

  let report = CandleParityReport {
    gguf_sha256_verified: true,
    gguf_total_bytes: gguf_bytes.len(),
    gguf_compression_ratio_x: fix.gguf_manifest.compression_ratio_x,
    q8_dequant_mm_max_abs_err: q8_deq_err,
    q8_vecdot_act_kernel,
    q8_vecdot_qmatmul_max_abs_err: q8_vec_err,
    q4k_dequant_mm_max_abs_err: q4k_deq_err,
    q4k_vecdot_qmatmul_max_abs_err: q4k_vec_err,
    base_fp32kv_logits_max_abs_err: base_fp32_err,
    base_int8kv_logits_max_abs_err: base_i8_err,
    sql_lora_int8kv_logits_max_abs_err: sql_i8_err,
    rust_lora_int8kv_logits_max_abs_err: rust_i8_err,
    incremental_int8kv_4step_max_abs_err: inc_4step_err,
    incremental_vs_full_final_tok_err: inc_vs_full_final,
    candle_decode_step_latency_us: (candle_us * 100.0).round() / 100.0,
  };

  Ok((engine, report))
}

#[cfg(test)]
mod tests {
  use super::*;
  use ferrite_core::{default_fixture_path, load_fixture_with_sha256};

  #[test]
  fn candle_gguf_qmatmul_multitenant_int8kv_and_speculative_match_l4_golden() -> FerriteResult<()> {
    let (fix, _) = load_fixture_with_sha256(&default_fixture_path())?;
    let (engine, report) = verify_candle_golden(&fix, 5)?;
    assert!(report.gguf_sha256_verified);
    assert!(report.q4k_vecdot_qmatmul_max_abs_err < 1.0e-5);
    assert!(report.q8_vecdot_qmatmul_max_abs_err < 1.0e-5);

    // Cross-ISA mathematical proof: quantizing Q8_0 LHS activations into 256-elem BlockQ8K
    // (as Candle 0.11.1 does on x86_64 VNNI) shifts outputs by ~1.183e-2 vs 32-elem BlockQ8_0.
    let wk_entry = fix
      .gguf_manifest
      .tensors
      .iter()
      .find(|t| t.name == "blk.0.attn_k.weight")
      .ok_or_else(|| FerriteError::Format("missing blk.0.attn_k.weight".to_string()))?;
    let wk_raw = decode_base64(&wk_entry.data_b64)?;
    let q8k_ref = matmul_q8_0_weights_with_q8k_acts(
      &fix.probes_and_goldens.x_probe_4x256,
      &wk_raw,
      4,
      fix.config.n_kv_heads * fix.config.head_dim,
      fix.config.d_model,
    )?;
    let cross_isa_shift = max_abs_diff(&q8k_ref, &fix.probes_and_goldens.q8_vecdot_mm_4x64)?;
    assert!(
      (cross_isa_shift - 0.011_828_57).abs() < 1.0e-4,
      "unexpected BlockQ8K vs BlockQ8_0 cross-ISA shift: {cross_isa_shift}"
    );

    let pg = &fix.probes_and_goldens;
    let (tokens, accepted) = run_greedy_speculative_loop(
      &engine,
      &pg.prompt_ids,
      Some("tenant_rust"),
      pg.spec_greedy_tokens_12.len(),
      fix.config.speculative_k,
    )?;
    assert_eq!(tokens, pg.spec_greedy_tokens_12);
    assert_eq!(accepted, pg.spec_greedy_accepted_per_round);
    Ok(())
  }

  #[test]
  fn candle_engine_rejects_corrupted_gguf_header_and_empty_tokens() -> FerriteResult<()> {
    let (fix, _) = load_fixture_with_sha256(&default_fixture_path())?;
    let bad_bytes = b"NOT_A_GGUF_FILE_PAYLOAD";
    assert!(
      CandleFerriteEngine::from_gguf_bytes_and_loras(bad_bytes, &fix.config, &fix.tenants_lora)
        .is_err()
    );

    let gguf = build_and_verify_gguf_v3(&fix.gguf_manifest)?;
    let engine =
      CandleFerriteEngine::from_gguf_bytes_and_loras(&gguf, &fix.config, &fix.tenants_lora)?;
    assert!(engine.forward_step(&[], None, None).is_err());
    Ok(())
  }
}
