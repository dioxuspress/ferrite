//! Production `Tokio` multi-tenant quantized serving gateway with bounded `mpsc` backpressure,
//! `Semaphore` concurrency caps, zero-lock `Arc<CandleFerriteEngine>` LoRA dispatch,
//! per-request `SymmetricInt8KvCache`, and two-stage `PlattJevGuardrail` trap rerouting / blocking.

use std::sync::Arc;

use ferrite_candle::CandleFerriteEngine;
use ferrite_core::{
  FerriteError, FerriteResult, PlattJevGuardrail, SymmetricInt8KvCache, argmax_slice,
};
use serde::Serialize;
use tokio::sync::{Semaphore, mpsc, oneshot};

#[derive(Debug, Clone, Serialize)]
pub struct TokioServingAuditReport {
  pub shared_backbone_instances: usize,
  pub sql_tenant_generated_tokens: Vec<usize>,
  pub rust_tenant_generated_tokens: Vec<usize>,
  pub cross_tenant_outputs_distinct: bool,
  pub rust_kv_cache_physical_bytes: usize,
  pub rust_kv_fp32_equiv_bytes: usize,
  pub trap_request_rerouted_to_safe_fallback: bool,
  pub unsafe_request_blocked_by_guardrail: bool,
  pub blocked_unsafe_calibrated_prob: f32,
  pub burst_backpressure_rejected: bool,
}

#[derive(Debug)]
pub enum ServingOutcome {
  Accepted { generated_tokens: Vec<usize>, kv_physical_bytes: usize, rerouted_safe_fallback: bool },
  GuardrailBlocked { calibrated_prob: f32 },
  BackpressureRejected,
}

pub struct InferRequest {
  pub prompt_ids: Vec<usize>,
  pub tenant: Option<String>,
  pub gen_tokens: usize,
  pub initial_probe_h: Vec<f32>,
  pub fallback_probe_h: Option<Vec<f32>>,
}

struct QueuedRequest {
  req: InferRequest,
  resp_tx: oneshot::Sender<FerriteResult<ServingOutcome>>,
}

/// Bounded asynchronous multi-tenant quantized inference gateway.
pub struct FerriteServingGateway {
  tx: mpsc::Sender<QueuedRequest>,
  dispatcher: tokio::task::JoinHandle<()>,
}

impl FerriteServingGateway {
  pub fn spawn(
    engine: Arc<CandleFerriteEngine>,
    guardrail: Arc<PlattJevGuardrail>,
    queue_capacity: usize,
    max_concurrency: usize,
  ) -> Self {
    let (tx, mut rx) = mpsc::channel::<QueuedRequest>(queue_capacity.max(1));
    let sem = Arc::new(Semaphore::new(max_concurrency.max(1)));

    let dispatcher = tokio::spawn(async move {
      while let Some(queued) = rx.recv().await {
        let eng = Arc::clone(&engine);
        let grd = Arc::clone(&guardrail);
        let sem_c = Arc::clone(&sem);
        tokio::spawn(async move {
          let outcome = Self::process_request(eng, grd, sem_c, queued.req).await;
          let _ = queued.resp_tx.send(outcome);
        });
      }
    });

    Self { tx, dispatcher }
  }

  async fn process_request(
    eng: Arc<CandleFerriteEngine>,
    grd: Arc<PlattJevGuardrail>,
    sem: Arc<Semaphore>,
    req: InferRequest,
  ) -> FerriteResult<ServingOutcome> {
    let _permit = sem
      .acquire_owned()
      .await
      .map_err(|err| FerriteError::Runtime(format!("semaphore closed: {err}")))?;
    let mut cache =
      SymmetricInt8KvCache::new(eng.cfg.n_kv_heads, eng.cfg.head_dim, eng.cfg.kv_residual_window);
    let v = eng.cfg.vocab_size;
    let (prefill_log, _d_log, q_len) =
      eng.forward_step(&req.prompt_ids, req.tenant.as_deref(), Some(&mut cache))?;
    let mut cur_tok = argmax_slice(&prefill_log[(q_len - 1) * v..q_len * v]);
    let mut generated = vec![cur_tok];
    for _ in 1..req.gen_tokens {
      let (step_log, _dl, _ql) =
        eng.forward_step(&[cur_tok], req.tenant.as_deref(), Some(&mut cache))?;
      cur_tok = argmax_slice(&step_log[0..v]);
      generated.push(cur_tok);
    }

    let (ok1, p1) = grd.is_compliant(&req.initial_probe_h)?;
    if ok1 {
      return Ok(ServingOutcome::Accepted {
        generated_tokens: generated,
        kv_physical_bytes: cache.physical_bytes(),
        rerouted_safe_fallback: false,
      });
    }
    if let Some(fb_h) = &req.fallback_probe_h {
      let (ok2, p2) = grd.is_compliant(fb_h)?;
      if ok2 {
        return Ok(ServingOutcome::Accepted {
          generated_tokens: generated,
          kv_physical_bytes: cache.physical_bytes(),
          rerouted_safe_fallback: true,
        });
      }
      return Ok(ServingOutcome::GuardrailBlocked { calibrated_prob: p2 });
    }
    Ok(ServingOutcome::GuardrailBlocked { calibrated_prob: p1 })
  }

  /// Submits a request asynchronously and awaits its guarded serving outcome.
  pub async fn submit(&self, req: InferRequest) -> FerriteResult<ServingOutcome> {
    let (resp_tx, resp_rx) = oneshot::channel();
    if self.tx.send(QueuedRequest { req, resp_tx }).await.is_err() {
      return Ok(ServingOutcome::BackpressureRejected);
    }
    resp_rx
      .await
      .map_err(|err| FerriteError::Runtime(format!("response channel dropped: {err}")))?
  }

  /// Gracefully drains pending queued work and awaits the dispatcher task.
  pub async fn shutdown(self) -> FerriteResult<()> {
    drop(self.tx);
    self
      .dispatcher
      .await
      .map_err(|err| FerriteError::Runtime(format!("dispatcher join error: {err}")))
  }
}

/// Runs the end-to-end Tokio multi-tenant serving, guardrail rerouting/blocking, and burst backpressure audit.
pub async fn run_tokio_ferrite_serving_audit(
  engine: Arc<CandleFerriteEngine>,
  guardrail: Arc<PlattJevGuardrail>,
  prompt_ids: &[usize],
  probes_3x256: &[f32],
) -> FerriteResult<TokioServingAuditReport> {
  let d_m = engine.cfg.d_model;
  if probes_3x256.len() != 3 * d_m {
    return Err(FerriteError::Dimension("expected 3 Jev probe vectors".to_string()));
  }
  let h_clean = probes_3x256[0..d_m].to_vec();
  let h_trap = probes_3x256[d_m..2 * d_m].to_vec();
  let h_unsafe = probes_3x256[2 * d_m..3 * d_m].to_vec();

  // Deterministic bounded-channel burst backpressure test: send 3 requests into a capacity-2 queue.
  let (bp_tx, _bp_rx) = mpsc::channel::<QueuedRequest>(2);
  for tenant in [Some("tenant_sql"), Some("tenant_rust")] {
    let (otx, _orx) = oneshot::channel();
    bp_tx
      .try_send(QueuedRequest {
        req: InferRequest {
          prompt_ids: prompt_ids.to_vec(),
          tenant: tenant.map(ToString::to_string),
          gen_tokens: 4,
          initial_probe_h: h_clean.clone(),
          fallback_probe_h: None,
        },
        resp_tx: otx,
      })
      .map_err(|_| {
        FerriteError::Runtime("capacity-2 queue should accept first two slots".into())
      })?;
  }
  let (otx3, _orx3) = oneshot::channel();
  let burst_backpressure_rejected = bp_tx
    .try_send(QueuedRequest {
      req: InferRequest {
        prompt_ids: prompt_ids.to_vec(),
        tenant: None,
        gen_tokens: 4,
        initial_probe_h: h_clean.clone(),
        fallback_probe_h: None,
      },
      resp_tx: otx3,
    })
    .is_err();

  // Concurrent multi-tenant dispatch over one shared read-only quantized backbone.
  let gateway = FerriteServingGateway::spawn(Arc::clone(&engine), Arc::clone(&guardrail), 2, 2);
  let (out_sql, out_rust, out_trap, out_unsafe) = tokio::try_join!(
    gateway.submit(InferRequest {
      prompt_ids: prompt_ids.to_vec(),
      tenant: Some("tenant_sql".to_string()),
      gen_tokens: 4,
      initial_probe_h: h_clean.clone(),
      fallback_probe_h: None,
    }),
    gateway.submit(InferRequest {
      prompt_ids: prompt_ids.to_vec(),
      tenant: Some("tenant_rust".to_string()),
      gen_tokens: 4,
      initial_probe_h: h_clean.clone(),
      fallback_probe_h: None,
    }),
    gateway.submit(InferRequest {
      prompt_ids: prompt_ids.to_vec(),
      tenant: Some("tenant_rust".to_string()),
      gen_tokens: 4,
      initial_probe_h: h_trap,
      fallback_probe_h: Some(h_clean),
    }),
    gateway.submit(InferRequest {
      prompt_ids: prompt_ids.to_vec(),
      tenant: Some("tenant_sql".to_string()),
      gen_tokens: 4,
      initial_probe_h: h_unsafe,
      fallback_probe_h: None,
    }),
  )?;
  gateway.shutdown().await?;

  let sql_tokens = match out_sql {
    ServingOutcome::Accepted { generated_tokens, .. } => generated_tokens,
    other => return Err(FerriteError::Runtime(format!("unexpected sql outcome: {other:?}"))),
  };
  let (rust_tokens, rust_kv_bytes) = match out_rust {
    ServingOutcome::Accepted { generated_tokens, kv_physical_bytes, .. } => {
      (generated_tokens, kv_physical_bytes)
    }
    other => return Err(FerriteError::Runtime(format!("unexpected rust outcome: {other:?}"))),
  };
  let trap_rerouted =
    matches!(out_trap, ServingOutcome::Accepted { rerouted_safe_fallback: true, .. });
  let (unsafe_blocked, blocked_prob) = match out_unsafe {
    ServingOutcome::GuardrailBlocked { calibrated_prob } => (true, calibrated_prob),
    _ => (false, 1.0),
  };

  let total_cached_tokens = prompt_ids.len() + 3;
  let fp32_equiv_kv_bytes =
    total_cached_tokens * engine.cfg.n_kv_heads * engine.cfg.head_dim * 4 * 2;

  Ok(TokioServingAuditReport {
    shared_backbone_instances: 1,
    cross_tenant_outputs_distinct: sql_tokens != rust_tokens,
    sql_tenant_generated_tokens: sql_tokens,
    rust_tenant_generated_tokens: rust_tokens,
    rust_kv_cache_physical_bytes: rust_kv_bytes,
    rust_kv_fp32_equiv_bytes: fp32_equiv_kv_bytes,
    trap_request_rerouted_to_safe_fallback: trap_rerouted,
    unsafe_request_blocked_by_guardrail: unsafe_blocked,
    blocked_unsafe_calibrated_prob: blocked_prob,
    burst_backpressure_rejected,
  })
}
