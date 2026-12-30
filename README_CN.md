# ferrite

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/ferrite/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/ferrite/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**全仓零 `unwrap()`、100% 离线可验证的纯 Rust 双引擎量化推理与多租户异步服务底座**——打通低比特大模型量化数学内核（`GGUF v3` `Q8_0`/`Q4_K`、`AWQ [0,2,4,6,1,3,5,7]` SafeTensors 交错位打包、`O(d log d)` 在线正交 `FWHT` 消峰与 `QuaRot W4A4`、物理丢弃历史 `FP32` 的 Sink + 残差窗 `SymmetricInt8KvCache`、`SplitMix64` 无损投机拒绝采样、双参数 `Platt (T*, b*)` 重校准 `Jev` 安全护栏）与物理隔离的原生 **`Candle 0.11`**、**`Burn 0.22.1 Flex`** 双推理后端及 **`Tokio 1.49`** 有界背压多租户网关，并最终收敛为单个仅 **`2.81 MiB`** 的 stripped Release 二进制文件。

`ferrite` 严格沿真实编译与依赖边界拆分为 **4-Crate Rust 2024 Cargo Workspace**（`ferrite-core`、`ferrite-candle`、`ferrite-burn` 与 `ferrite`），全仓硬门禁禁用 `unsafe_op_in_unsafe_fn`、`clippy::unwrap_used`、`clippy::expect_used` 与 `clippy::undocumented_unsafe_blocks`。全部 **15 项跨语言数值断言**与云端 **NVIDIA L4 PyTorch** 黄金夹具（`fixtures/ferrite_v1_rust_fixture.json`，SHA-256 锁定）最大绝对误差均 **`< 1.0 × 10⁻⁵`**（其中 `GGUF v3` `SHA-256` 逐比特全等、`Q4_K QMatMul vec_dot` 误差严格 **`0.0`**、`Platt Jev` 重校准概率误差 **`3.73 × 10⁻⁹`**），全部 **12 项离线单测与反向必红门禁**、**7 个生产 CLI 子命令**及 Release 压测套件在 **`0.37 s`** 内 100% 离线跑通，零外部服务依赖。

- **配套 8 章 32 课实战专栏**：[《模型量化与推理加速实战》](https://rustineverything.app/course/model-quantization)
- **站内工程案例深度拆解**：[rustineverything.app/case/ferrite](https://rustineverything.app/case/ferrite)
- **配套 Rust 源码卷与 AI 交互实验台**：[`candle`](https://rustineverything.app/docs/candle) · [`burn`](https://rustineverything.app/docs/burn) · [`pytorch-to-candle`](https://rustineverything.app/docs/pytorch-to-candle) · [`pytorch-to-burn`](https://rustineverything.app/docs/pytorch-to-burn) · [`tokio`](https://rustineverything.app/docs/tokio) · [量化位域与算法交互实验室](https://rustineverything.app/ai/components/quantization-int-nf4-awq-fp8)

---

## 系统架构全景

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="ferrite v1.0.0 纯 Rust 双引擎量化推理与多租户异步服务架构图" src="docs/images/arch.light.svg">
</picture>

---

## 4-Crate 物理边界矩阵（CI `cargo tree` 强制验真）

| Crate | 物理边界与核心职责 | 零依赖污染保证 | 测试数 |
| :--- | :--- | :--- | :---: |
| [`ferrite-core`](crates/ferrite-core) | 纯 Rust 量化格式与数学核：SHA-256 锁定黄金夹具加载器（`ecbbd662...`）、RFC-4648 Base64、FIPS-180-4 SHA-256、`GGUF v3` 逆序维度（`ne[::-1]`）32B 对齐组装、`AWQ` SafeTensors 打包/解包、`O(d log d)` 原地归一化 `FWHT`、对称 INT4 激活量化、`sqnr_db`、物理压缩 `SymmetricInt8KvCache`、`SplitMix64` 无损拒绝采样与 `PlattJevGuardrail` | **零 ML 框架、零异步运行时**——生产依赖仅限 `serde`、`serde_json` 与 `safetensors`（严禁出现 `candle`/`burn`/`tokio`） | `6` 单测与反向门禁 |
| [`ferrite-candle`](crates/ferrite-candle) | 物理隔离的 **`Candle 0.11.0`** 量化主干引擎：`CandleFerriteEngine` 混合精度 `GGUF v3`（`Q8_0`/`Q4_K`）加载、反量化矩阵乘 vs `QMatMul vec_dot` 双路径探针、零锁多租户 `FP32 LoRA` 热切（`tenant_sql`/`tenant_rust`）、增量 `SymmetricInt8KvCache` 解码与草稿—目标贪心投机循环 | **零 `burn`、零 `tokio`**——仅通过 `ferrite-core` 纯数据契约对接上层 | `2` 引擎与反向门禁 |
| [`ferrite-burn`](crates/ferrite-burn) | 物理隔离的 **`Burn 0.22.1`（`Flex` 纯 Rust SIMD）** INT4 + Hadamard 引擎：`BurnPackedInt4HadamardLinear` 从 SafeTensors 零转置 `[K, N]` 解包 `AWQ` 权重，完成在线 `FWHT` 消峰 `W4A16` 与 `QuaRot W4A4` 前向对账 | **零 `candle`、零 `tokio`**——与 Candle 后端完全编译解耦 | `2` 引擎与反向门禁 |
| [`ferrite`](crates/ferrite) | **`Tokio 1.49`** 多租户有界背压服务网关（`FerriteServingGateway`：`mpsc` 有界通道 + `Semaphore` 并发限流 + 单例共享主干 + 双阶段 `PlattJevGuardrail` 陷阱降级重路由与高危阻断）、全链路 15 项对账器、离线基准套件与 7 子命令零额外 CLI 依赖单文件（stripped Release 仅 **`2.81 MiB`**） | 在应用组合根汇聚三大解耦 Crate，杜绝跨后端状态泄漏 | `2` 全链路与基准门禁 |

---

## 云端 NVIDIA L4 PyTorch vs 原生 Rust 15 项黄金对账单

以下全部断言均离线复现自云端 **NVIDIA L4（`sm_89`）**、PyTorch `2.14.1+cu130`（关闭 `TF32` 锁定 IEEE-754 FP32）导出的 [`fixtures/ferrite_v1_rust_fixture.json`](fixtures/ferrite_v1_rust_fixture.json)（导出脚本见 [`reference/python/export_ferrite_v1_golden_fixture.py`](reference/python/export_ferrite_v1_golden_fixture.py)，SHA-256 `ecbbd662ec1673f8c4ae779498c632abb20b0ed0607ca1bab921a8a5a79c8759`）：

| 核验子系统与指标项 | 云端 NVIDIA L4 PyTorch 黄金基准 | 原生 Rust（`ferrite v1.0.0`） | 门禁阈值与结论 |
| :--- | :---: | :---: | :---: |
| **混合 `GGUF v3` 体积 / 压缩比 / `SHA-256`** | `298,528 B`（`5.3339×`）`cb773fa4...` | **`298,528 B` · `SHA-256` 逐比特全等** | `0` 字节差异 |
| **`Candle Q8_0` 反量化矩阵乘最大绝对误差** | `0.0`（基准） | **`5.96 × 10⁻⁷`** | `< 1.0e-5` |
| **`Candle Q8_0 QMatMul`（原生 `vec_dot` 激活量化）** | `0.0`（基准） | **`2.38 × 10⁻⁷`** | `< 1.0e-5` |
| **`Candle Q4_K` 反量化矩阵乘最大绝对误差** | `0.0`（基准） | **`8.34 × 10⁻⁷`** | `< 1.0e-5` |
| **`Candle Q4_K QMatMul`（`BlockQ8K bsums` `vec_dot`）** | `0.0`（基准） | **`0.0`（逐比特零误差！）** | `< 1.0e-5` |
| **整模基座末位 Logits（`FP32 KV` / `INT8 KV`）** | `INT8 KV KL = 4.91e-5 nats` | **`3.46 × 10⁻⁶` / `4.41 × 10⁻⁶`** | `< 1.0e-5` |
| **共享主干多租户 `LoRA`（`tenant_sql` / `tenant_rust`）** | 双租户输出严格隔离（`L2 = 3.95`） | **`5.19 × 10⁻⁶` / `6.08 × 10⁻⁶`** | `< 1.0e-5` |
| **4 步增量 `SymmetricInt8KvCache` 解码误差** | `2,688 B` vs `5,632 B`（物理省 **`52.3%`**） | **`4.17 × 10⁻⁶`**（末位 vs 整段 `2.15 × 10⁻⁶`） | `< 1.0e-5` |
| **`Burn Flex` SafeTensors 在线 `FWHT`（`W4A16` / `W4A4`）** | `W4A4 SQNR` `11.67 -> 17.57 dB`（**`+5.90 dB`**） | **`4.29 × 10⁻⁶` / `4.29 × 10⁻⁶`** | `< 1.0e-5` |
| **草稿—目标贪心投机解码（12 词，`K = 4`）** | `[3, 2, 4]` 轮均吐词 **`4.0`** | **`0` 错位**（`[24, 37, ..., 12]`） | 100% 精确一致 |
| **无损投机拒绝采样（`500,000` 次蒙特卡洛）** | 目标词表分布（`V = 48`） | **`TVD = 0.00342`** | `< 0.005` |
| **`Platt (T*=0.2988, b*=1.6490)` `Jev` 安全概率** | 救回量化偏移陷阱 `0.5622 -> 0.0092` | **`3.73 × 10⁻⁹`**（九位有效精度） | `< 1.0e-5` |
| **`Tokio` 多租户异步服务与背压审计** | 单例主干 · 陷阱重路由 · 高危阻断 · 洪峰拒单 | **全部 3 项安全与背压门禁实测触发**（`p_cal = 1.20e-8`） | Fail-Closed |

---

## 离线 Release 实测性能账本

全部延迟与吞吐数据落盘于 [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json)（`python3 scripts/run_offline_benchmarks.py --profile release`，`rustc 1.101.0`，`Darwin arm64`，全套校验与压测总挂钟仅 **`0.37 s`**，`100%` 离线零失败）：

| 子系统 / 压测维度 | Release 实测均值 | 吞吐量 | 关键工程特征 |
| :--- | :---: | :---: | :--- |
| **双引擎单体二进制体积（`ferrite`）** | **`2.81 MiB`**（`2,944,256 B`） | — | 单文件内置 Candle `0.11` + Burn `0.22.1 Flex` + SafeTensors + Tokio `1.49` |
| **`GGUF v3` 组装与 `SHA-256` 校验** | **`3.46 ms`** | `288.6 /s` | `298,528 B`（相对 FP32 压缩 `5.33×`），32B 对齐 |
| **`Candle` `Q8_0` + `Q4_K` `QMatMul` 双路径探针** | **`143.84 µs`** | `6,952.3 /s` | 同时验真反量化矩阵乘与量化 `vec_dot` 路径 |
| **`Candle` 8-Token Prefill（`INT8 KV` + `LoRA`）** | **`288.55 µs`** | `3,465.6 /s` | Attention Sink FP32 + INT8 历史段 + 残差窗 FP32 |
| **`Candle` 增量单步 Decode（`INT8 KV` + `LoRA`）** | **`222.85 µs/tok`** | **`4,487.3 tok/s`** | 物理丢弃历史 FP32 K/V（`2,688 B` vs `5,632 B`） |
| **`Burn Flex` 在线 `FWHT` + `PackedInt4` `W4A16`（B=6）** | **`34.23 µs`** | `29,212.5 /s` | 零转置 `[256, 128]` AWQ 解包（`20,792 B` SafeTensors） |
| **`Burn Flex` 在线 `FWHT` + `QuaRot W4A4`（B=6）** | **`35.74 µs`** | `27,981.6 /s` | 压平 `35.0` 离群尖刺，W4A4 SQNR 飙升 **`+5.90 dB`** |
| **贪心草稿—目标投机解码（12 词）** | **`8.01 ms`** | `124.8 /s` | `0` 错位，每轮目标核验净产 `4.0` 词 |
| **无损投机拒绝采样** | **`0.042 µs/draw`** | **`23.79M draws/s`** | 确定性 `SplitMix64`，50 万次蒙特卡洛 `TVD = 0.00342` |
| **双参数 `Platt` `Jev` 护栏打分** | **`0.218 µs/probe`** | **`4.59M probes/s`** | `3.73e-9` 精度对齐，精准捕获 `0.562 -> 0.0092` 陷阱 |
| **`Tokio` 4 并发多租户异步服务 + 护栏审计** | **`1.77 ms`** | `564.1 /s` | 单主干零复制、多租户隔离、降级重路由与洪峰背压 |

---

## 本地一键复现（100% 离线）

```bash
git clone https://github.com/dioxuspress/ferrite.git && cd ferrite
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 编译 2.81 MiB Release 单二进制，并逐一运行 7 个生产子命令
cargo build --release -p ferrite --bin ferrite
./target/release/ferrite verify-golden
./target/release/ferrite gguf-inspect
./target/release/ferrite hadamard --mode both
./target/release/ferrite speculative --trials 500000 --tenant rust
./target/release/ferrite guardrail --min-safe-prob 0.70
./target/release/ferrite serve-audit
./target/release/ferrite bench --json

# 复现完整 Release 基准账本 -> benchmarks/offline_metrics.json
python3 scripts/run_offline_benchmarks.py --profile release
```

---

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 开源。
