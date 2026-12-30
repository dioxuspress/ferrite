#!/usr/bin/env python3
"""Zero-dependency offline benchmark & verification runner for `ferrite` v1.0.0.

Builds `ferrite` in debug or release profile, runs all 15 NVIDIA L4 PyTorch cross-language
parity assertions and subsystem microbenchmarks (GGUF v3 assembly/SHA-256, Candle Q8_0/Q4_K
QMatMul, multi-tenant LoRA + SymmetricInt8KvCache, Burn 0.22.1 Flex PackedInt4 + online FWHT,
lossless speculative decoding, Platt-recalibrated Jev guardrail, and Tokio bounded serving),
records stripped binary size, and optionally writes `benchmarks/offline_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "benchmarks" / "offline_metrics.json"


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
  return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def get_rustc_version() -> str:
  res = run_cmd(["rustc", "--version"], ROOT)
  return res.stdout.strip() if res.returncode == 0 else "unknown"


def resolve_binary_path(profile: str) -> Path:
  meta = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], ROOT)
  if meta.returncode != 0:
    raise RuntimeError(f"cargo metadata failed: {meta.stderr}")
  target_dir = Path(json.loads(meta.stdout)["target_directory"])
  subdir = "release" if profile == "release" else "debug"
  exe = "ferrite.exe" if os.name == "nt" else "ferrite"
  return target_dir / subdir / exe


def main() -> int:
  parser = argparse.ArgumentParser(description="Run ferrite offline benchmark & parity suite.")
  parser.add_argument(
    "--profile",
    choices=("debug", "release"),
    default="release",
    help="Cargo build profile (default: release).",
  )
  parser.add_argument(
    "--verify-only",
    action="store_true",
    help="Run fast CI verification without updating benchmarks/offline_metrics.json.",
  )
  parser.add_argument("--iterations", type=int, default=None)
  parser.add_argument(
    "--output",
    type=Path,
    default=LEDGER_PATH,
    help="Ledger JSON output path (ignored when --verify-only is set).",
  )
  args = parser.parse_args()

  build_cmd = ["cargo", "build", "-p", "ferrite", "--bin", "ferrite"]
  if args.profile == "release":
    build_cmd.append("--release")

  t_build = time.monotonic()
  build_res = run_cmd(build_cmd, ROOT)
  build_secs = time.monotonic() - t_build
  if build_res.returncode != 0:
    sys.stderr.write(build_res.stdout)
    sys.stderr.write(build_res.stderr)
    return build_res.returncode

  bin_path = resolve_binary_path(args.profile)
  binary_bytes = bin_path.stat().st_size

  bench_cmd = [str(bin_path), "bench", "--json"]
  if args.verify_only:
    bench_cmd.append("--verify-only")
  if args.iterations is not None:
    bench_cmd.extend(["--iterations", str(args.iterations)])

  t_run = time.monotonic()
  bench_res = run_cmd(bench_cmd, ROOT)
  run_secs = time.monotonic() - t_run
  if bench_res.returncode != 0:
    sys.stderr.write(bench_res.stdout)
    sys.stderr.write(bench_res.stderr)
    return bench_res.returncode

  metrics = json.loads(bench_res.stdout)
  gp = metrics["golden_parity"]
  candle = gp["candle_gguf_and_lora"]
  burn = gp["burn_int4_hadamard"]
  spec = gp["speculative_audit"]
  jev = gp["jev_platt_guardrail"]
  tokio_srv = gp["tokio_serving_audit"]

  assert metrics["all_gates_passed"] is True, "Benchmark gate failed"
  assert gp["fixture_sha256_matches_l4_lock"] is True, "Fixture SHA-256 lock mismatch"
  assert candle["gguf_sha256_verified"] is True
  assert candle["q4k_vecdot_qmatmul_max_abs_err"] == 0.0
  assert candle["q8_vecdot_qmatmul_max_abs_err"] < 1e-5
  assert candle["rust_lora_int8kv_logits_max_abs_err"] < 1e-5
  assert candle["incremental_int8kv_4step_max_abs_err"] < 1e-5
  assert burn["fwht_w4_f32act_max_abs_err"] < 1e-5
  assert burn["fwht_w4a4_max_abs_err"] < 1e-5
  assert spec["greedy_exact_token_mismatches"] == 0
  assert spec["empirical_tvd_vs_target"] < 5e-3
  assert jev["calibrated_prob_max_abs_err"] < 1e-7
  assert jev["trap_probe_caught_after_platt"] is True
  assert tokio_srv["cross_tenant_outputs_distinct"] is True
  assert tokio_srv["trap_request_rerouted_to_safe_fallback"] is True
  assert tokio_srv["unsafe_request_blocked_by_guardrail"] is True
  assert tokio_srv["burst_backpressure_rejected"] is True

  envelope = {
    "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "profile": args.profile,
    "rustc": get_rustc_version(),
    "platform": f"{platform.system()} {platform.machine()}",
    "cpu_count": os.cpu_count() or 1,
    "binary_bytes": binary_bytes,
    "binary_mib": round(binary_bytes / (1024.0 * 1024.0), 2),
    "build_elapsed_s": round(build_secs, 2),
    "suite_wall_s": round(run_secs, 2),
    "metrics": metrics,
  }

  print(
    f"[ferrite-bench:{args.profile}] PASS in {run_secs:.2f}s | "
    f"bin={envelope['binary_mib']} MiB | "
    f"GGUF={metrics['gguf_assemble_and_sha256']['mean_us']:.2f}us | "
    f"CandlePrefill={metrics['candle_prefill_8tok_int8kv_lora']['mean_us']:.2f}us | "
    f"CandleDecodeTok={metrics['candle_incremental_decode_step_int8kv_lora']['mean_us']:.2f}us | "
    f"BurnFWHT_W4A4={metrics['burn_flex_fwht_w4a4_batch6']['mean_us']:.2f}us | "
    f"PlattJev={metrics['platt_jev_guardrail_per_probe']['mean_us']:.3f}us | "
    f"Tokio4Req={metrics['tokio_multitenant_serving_4req']['mean_us']:.2f}us"
  )

  if not args.verify_only:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
      json.dumps(envelope, indent=2, ensure_ascii=False) + "\n",
      encoding="utf-8",
    )
    print(f"Wrote ledger to {args.output}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
