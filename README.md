# ferrite

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/ferrite/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/ferrite/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**Zero-`unwrap()`, offline-verifiable Pure-Rust Dual-Engine Quantized Inference & Multi-Tenant Serving Engine**—bridging low-bit LLM quantization math (`GGUF v3` `Q8_0`/`Q4_K`, `AWQ [0,2,4,6,1,3,5,7]` SafeTensors packing, online `O(d log d)` orthonormal `FWHT` outlier suppression for `QuaRot W4A4`, physically compressed `SymmetricInt8KvCache` with Sink + Residual windows, lossless `SplitMix64` speculative rejection sampling, and two-parameter `Platt (T*, b*)` recalibrated `Jev` guardrails) with isolated native **`Candle 0.11`** and **`Burn 0.22.1 Flex`** backends plus a bounded **`Tokio 1.49`** multi-tenant serving gateway in a single **`2.81 MiB`** stripped Release binary.

`ferrite` is split along strict compilation and runtime dependency boundaries into a **4-crate Rust 2024 Cargo Workspace** (`ferrite-core`, `ferrite-candle`, `ferrite-burn`, and `ferrite`). Every crate enforces workspace-wide `rust::unsafe_op_in_unsafe_fn = "deny"`, `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, and `clippy::undocumented_unsafe_blocks = "deny"`. All **15 cross-language numerical parity assertions** match the deterministic cloud **NVIDIA L4 PyTorch** golden fixture (`fixtures/ferrite_v1_rust_fixture.json`, SHA-256 locked) within **`< 1.0 × 10⁻⁵`**—including bit-exact `GGUF v3` SHA-256 parity, **`0.0`** error on `Q4_K QMatMul vec_dot`, and **`3.73 × 10⁻⁹`** error on Platt-calibrated `Jev` safety probabilities—and all **12 offline tests**, **7 CLI subcommands**, and the Release benchmark suite run 100% offline in **`0.37 s`** with zero external services.

- **Companion 8-Chapter / 32-Lesson Column (Chinese)**: [LLM Quantization & Inference Acceleration in Practice](https://rustineverything.app/course/model-quantization)
- **Engineering Case Study**: [rustineverything.app/case/ferrite](https://rustineverything.app/case/ferrite)
- **Companion Rust & AI Deep-Dives**: [`candle`](https://rustineverything.app/docs/candle) · [`burn`](https://rustineverything.app/docs/burn) · [`pytorch-to-candle`](https://rustineverything.app/docs/pytorch-to-candle) · [`pytorch-to-burn`](https://rustineverything.app/docs/pytorch-to-burn) · [`tokio`](https://rustineverything.app/docs/tokio) · [Quantization Lab](https://rustineverything.app/ai/components/quantization-int-nf4-awq-fp8)

---

## Architecture Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="ferrite v1.0.0 Pure-Rust Dual-Engine Quantized Inference and Multi-Tenant Serving Architecture" src="docs/images/arch.light.svg">
</picture>

---

## Workspace Map (4 Physical-Boundary Crates)

| Crate | Physical Boundary & Responsibility | Zero-Coupling Guarantee (CI `cargo tree` Enforced) | Tests |
| :--- | :--- | :--- | :---: |
| [`ferrite-core`](crates/ferrite-core) | Pure-Rust quantization & inference kernel: SHA-256 locked fixture loader (`ecbbd662...`), RFC-4648 Base64, FIPS-180-4 SHA-256, `GGUF v3` binary assembler (`ne[::-1]` + 32B alignment), `AWQ` SafeTensors pack/unpack, `O(d log d)` orthonormal `fwht_normalized_rows`, symmetric INT4 activation quantizer, `sqnr_db`, `SymmetricInt8KvCache`, `SplitMix64` lossless speculative rejection sampler, and `PlattJevGuardrail` | **Zero ML backends, zero async runtime** — normal deps are strictly `serde`, `serde_json`, and `safetensors` (`candle`, `burn`, and `tokio` completely absent) | `6` unit & negative |
| [`ferrite-candle`](crates/ferrite-candle) | Isolated **`Candle 0.11.0`** quantized backbone engine: `CandleFerriteEngine`, mixed-precision `Q8_0`/`Q4_K` `GGUF v3` loader, dual-path `dequantize` vs `QMatMul vec_dot` probes, zero-lock multi-tenant `FP32 LoRA` hot-swap (`tenant_sql` / `tenant_rust`), incremental `SymmetricInt8KvCache` decode, and greedy draft-target speculative loop | **Zero `burn`, zero `tokio`** — isolates `candle-core` / `candle-nn` cleanly behind `ferrite-core` data contracts | `2` engine & negative |
| [`ferrite-burn`](crates/ferrite-burn) | Isolated **`Burn 0.22.1` (`Flex` SIMD)** INT4 + Hadamard engine: `BurnPackedInt4HadamardLinear` zero-transpose `[K, N]` `AWQ` unpacking directly from SafeTensors + online `FWHT` `W4A16` & `QuaRot W4A4` outlier suppression | **Zero `candle`, zero `tokio`** — isolates `burn` cleanly behind `ferrite-core` data contracts | `2` engine & negative |
| [`ferrite`](crates/ferrite) | Bounded **`Tokio 1.49`** multi-tenant serving gateway (`FerriteServingGateway` with bounded `mpsc`, `Semaphore`, shared quantized backbone, two-stage `PlattJevGuardrail` reroute/block firewall), full 15-assertion cross-language verifier, offline benchmark suite, and 7-subcommand zero-extra-CLI-dep binary (**`2.81 MiB`** stripped Release) | Composes the three decoupled crates at the application root with zero cross-backend leakage | `2` full-stack & bench |

---

## Cloud NVIDIA L4 PyTorch vs. Native Rust 15-Assertion Parity Ledger

All parity metrics below are reproduced deterministically offline against [`fixtures/ferrite_v1_rust_fixture.json`](fixtures/ferrite_v1_rust_fixture.json) (exported on cloud **NVIDIA L4 `sm_89`**, PyTorch `2.14.1+cu130`, TF32 disabled for strict IEEE-754 FP32 reproducibility via [`reference/python/export_ferrite_v1_golden_fixture.py`](reference/python/export_ferrite_v1_golden_fixture.py), SHA-256 `ecbbd662ec1673f8c4ae779498c632abb20b0ed0607ca1bab921a8a5a79c8759`):

| Verification Subsystem & Metric | NVIDIA L4 PyTorch Golden | Native Rust (`ferrite v1.0.0`) | Gate & Verdict |
| :--- | :---: | :---: | :---: |
| **Mixed `GGUF v3` Binary Size / Ratio / `SHA-256`** | `298,528 B` (`5.3339×`) `cb773fa4...` | **`298,528 B` · Bit-Exact `SHA-256`** | `0` byte diff |
| **`Candle Q8_0` Dequantized MatMul Max Abs Err** | `0.0` (ref) | **`5.96 × 10⁻⁷`** | `< 1.0e-5` |
| **`Candle Q8_0 QMatMul` (`vec_dot` Activation Quant)** | `0.0` (ref) | **`2.38 × 10⁻⁷`** | `< 1.0e-5` |
| **`Candle Q4_K` Dequantized MatMul Max Abs Err** | `0.0` (ref) | **`8.34 × 10⁻⁷`** | `< 1.0e-5` |
| **`Candle Q4_K QMatMul` (`BlockQ8K bsums` `vec_dot`)** | `0.0` (ref) | **`0.0` (Bit-Exact!)** | `< 1.0e-5` |
| **Full Backbone Logits (`FP32 KV` / `Symmetric INT8 KV`)** | `INT8 KV KL = 4.91e-5 nats` | **`3.46 × 10⁻⁶` / `4.41 × 10⁻⁶`** | `< 1.0e-5` |
| **Multi-Tenant `LoRA` (`tenant_sql` / `tenant_rust`)** | Distinct tenant outputs (`L2 = 3.95`) | **`5.19 × 10⁻⁶` / `6.08 × 10⁻⁶`** | `< 1.0e-5` |
| **4-Step Incremental `INT8 KV` Decode (vs Golden / Full)** | `2,688 B` vs `5,632 B` (`-52.3%`) | **`4.17 × 10⁻⁶`** (`2.15 × 10⁻⁶` vs full) | `< 1.0e-5` |
| **`Burn Flex` SafeTensors `FWHT` (`W4A16` / `QuaRot W4A4`)** | `W4A4 SQNR` `11.67 -> 17.57 dB` (**`+5.90 dB`**) | **`4.29 × 10⁻⁶` / `4.29 × 10⁻⁶`** | `< 1.0e-5` |
| **Greedy Speculative Loop (12 Tokens, `K = 4`)** | `[3, 2, 4]` (`4.0 tok/verify`) | **`0` Mismatches** (`[24, 37, ..., 12]`) | Exact match |
| **Lossless Rejection Sampling (`500,000` MC Trials)** | Target vocab dist (`V = 48`) | **`TVD = 0.00342`** | `< 0.005` |
| **`Platt (T*=0.2988, b*=1.6490)` `Jev` Calibrated Prob** | Rescues trap `0.5622 -> 0.0092` | **`3.73 × 10⁻⁹`** (raw `9.54e-7`, uncal `1.12e-8`) | `< 1.0e-5` |
| **`Tokio` Multi-Tenant Gateway (1 Shared Backbone)** | Trap reroute · Unsafe block · Burst reject | **All 3 Safety & Backpressure Gates Triggered** (`p_cal = 1.20e-8`) | Fail-closed |

---

## Verified Offline Release Benchmark Ledger

All timings below are recorded directly in [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json) from `python3 scripts/run_offline_benchmarks.py --profile release` (`rustc 1.101.0`, `Darwin arm64`, `suite_wall_s = 0.37 s`, `100%` offline, `0` failures):

| Subsystem / Benchmark Stage | Release Mean Latency | Throughput | Key Engineering Detail |
| :--- | :---: | :---: | :--- |
| **Stripped Dual-Engine Single Binary (`ferrite`)** | **`2.81 MiB`** (`2,944,256 B`) | — | Contains Candle `0.11`, Burn `0.22.1 Flex`, SafeTensors & Tokio `1.49` |
| **`GGUF v3` Assembly + `SHA-256` Verification** | **`3.46 ms`** | `288.6 /s` | `298,528 B` (`5.33×` vs FP32), `ne[::-1]` + 32B alignment |
| **`Candle` `Q8_0` & `Q4_K` `QMatMul` Dual Probes** | **`143.84 µs`** | `6,952.3 /s` | Both dequantized `MatMul` and quantized `vec_dot` verified |
| **`Candle` 8-Tok Prefill (`INT8 KV` + `LoRA`)** | **`288.55 µs`** | `3,465.6 /s` | Sink FP32 + INT8 body + Residual FP32 KV window |
| **`Candle` Incremental Decode Step (`INT8 KV` + `LoRA`)** | **`222.85 µs/tok`** | **`4,487.3 tok/s`** | Physically drops historical FP32 K/V (`2,688 B` vs `5,632 B`) |
| **`Burn Flex` Online `FWHT` + `PackedInt4` `W4A16` (B=6)** | **`34.23 µs`** | `29,212.5 /s` | Zero-transpose `[256, 128]` AWQ unpack (`20,792 B` SafeTensors) |
| **`Burn Flex` Online `FWHT` + `QuaRot W4A4` (B=6)** | **`35.74 µs`** | `27,981.6 /s` | Suppresses `35.0` outlier peak; **`+5.90 dB`** W4A4 SQNR gain |
| **Greedy Draft-Target Speculative Decode (12 Tokens)** | **`8.01 ms`** | `124.8 /s` | `0` token mismatches, `4.0 tok / target verify` |
| **Lossless Speculative Rejection Sampler** | **`0.042 µs/draw`** | **`23.79M draws/s`** | Deterministic `SplitMix64`, `500k` MC `TVD = 0.00342` |
| **2-Parameter `Platt` `Jev` Safety Guardrail** | **`0.218 µs/probe`** | **`4.59M probes/s`** | `3.73e-9` parity; catches quantized bias trap (`0.562 -> 0.0092`) |
| **`Tokio` 4-Req Multi-Tenant Serving + Guardrail Audit** | **`1.77 ms`** | `564.1 /s` | 1 shared backbone, tenant isolation, reroute/block & backpressure |

---

## Quick Start (100% Offline)

### 1. Format, Strict Clippy, 4-Crate Physical Boundary Audit & All 12 Tests

```bash
git clone https://github.com/dioxuspress/ferrite.git && cd ferrite
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. Run All 7 Production CLI Subcommands

```bash
# Build stripped Release binary (2.81 MiB)
cargo build --release -p ferrite --bin ferrite

# 1) Full 15-assertion L4 golden parity + Tokio serving verification
./target/release/ferrite verify-golden

# 2) Inspect GGUF v3 header, compression ratio, SHA-256 & Q8_0/Q4_K QMatMul errors
./target/release/ferrite gguf-inspect

# 3) Run Burn Flex AWQ SafeTensors unpacking & online FWHT W4A16/W4A4 parity
./target/release/ferrite hadamard --mode both

# 4) Run draft-target speculative decode & 500k Monte Carlo rejection-sampling TVD check
./target/release/ferrite speculative --trials 500000 --tenant rust

# 5) Audit 2-parameter Platt Jev guardrail rescue against the quantized bias trap
./target/release/ferrite guardrail --min-safe-prob 0.70

# 6) Run Tokio multi-tenant serving audit (isolation, reroute, unsafe block & burst backpressure)
./target/release/ferrite serve-audit

# 7) Run offline microbenchmark suite (append --json for machine-readable output)
./target/release/ferrite bench --json
```

### 3. Reproduce the Release Benchmark Ledger & CI Gate

```bash
# Reproduce Release ledger -> benchmarks/offline_metrics.json
python3 scripts/run_offline_benchmarks.py --profile release

# Fast CI debug verification without mutating benchmarks/offline_metrics.json
python3 scripts/run_offline_benchmarks.py --profile debug --verify-only
```

---

## 8-Chapter Quantization & Inference Primitives Mapped to Code

1. **Bit-Level Formats & Outlier Physics (`hadamard.rs`, `kv_cache.rs`)**: `SQNR` measurement (`sqnr_db`), symmetric INT4 activation quantization, and empirical verification of outlier collapse (`11.67 dB` naive W4A4 vs `17.57 dB` rotated).
2. **AWQ Interleaved Packing & SafeTensors Serialization (`formats.rs`, `ferrite-burn`)**: `AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]` 8-way `u32` nibble packing, strict dtype validation, and zero-transpose `[K, N]` unpacking into Burn `Flex`.
3. **Online Walsh-Hadamard Orthogonal Rotation (`hadamard.rs`, `ferrite-burn`)**: Power-of-two `O(d log d)` orthonormal FWHT (`H · H = I`), suppressing `35.0` emergent activation peaks by `> 4×` and recovering `+5.90 dB` SQNR in `35.74 µs`.
4. **`GGUF v3` Binary Layout & `Candle` `QMatMul` (`formats.rs`, `ferrite-candle`)**: Reversed `ne[::-1]` tensor shapes, `32`-byte payload padding, `Q8_0` (`34 B / 32 elems`) and `Q4_K` (`144 B / 256 elems`) block layouts, plus exact parity against `BlockQ8K bsums` `vec_dot`.
5. **Physically Compressed `SymmetricInt8KvCache` (`kv_cache.rs`, `ferrite-candle`)**: Attention Sink (`FP32`) + INT8 historical body (historical `FP32` discarded immediately) + `FP32` residual window, cutting KV memory by `52.3%` at `KL = 4.91e-5 nats`.
6. **Multi-Tenant `FP32 LoRA` Hot-Swap & Platt-Recalibrated `Jev` (`guardrail.rs`, `ferrite-candle`)**: Lock-free per-request `FP32 LoRA` bypass over a single shared quantized backbone, plus two-parameter Platt `(T*, b*)` recalibration rescuing low-bit judge calibration drift (`0.5622 -> 0.0092`).
7. **Lossless Speculative Decoding (`speculative.rs`, `ferrite-candle`)**: Greedy draft-target verification (`4.0 tok / verify`, `0` mismatches) and `SplitMix64` rejection sampling proven unbiased (`TVD = 0.00342` over `500k` draws).
8. **Bounded Async Serving & Dual-Engine Isolation (`serving.rs`, `Cargo.toml`)**: Bounded `tokio::sync::mpsc` + `Semaphore` admission control, two-stage guardrail rerouting/blocking, and CI-enforced zero dependency cross-pollution across all 4 crates.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
