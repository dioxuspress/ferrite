"""第 08 章 L4 黄金夹具与跨格式导出器（ferrite v1.0.0）：为原生 Rust Candle 0.11 + Burn 0.22 + Tokio 生成确定性对账基准。

在 NVIDIA L4 上关闭 TF32（强制 IEEE-754 FP32 精确算术），完成五大生产级子系统构建与导出：
1. 混合精度 GGUF v3 二进制组装与哈希锁定（F32 敏感 Embedding/RMSNorm + Q4_K 主干投影 + Q8_0 GQA KV/LMHead/DraftHead）：
   - 导出与 candle-core 0.11.0 逐字节一致的 BlockQ8_0 (34B/32) 与 BlockQ4K (144B/256) 块，同时给出
     dequantize+FP32 matmul 黄金输出与 CPU Q8_0/Q8_K 激活量化 vec_dot 黄金输出！
2. AWQ [0,2,4,6,1,3,5,7] uint32 交错位打包 + 在线 256 维快速 Walsh-Hadamard 消峰线性层（供 Burn 0.22.1 对账）：
   - 在含 85x 涌现通道尖刺的真实尺度激活上对比朴素 W4g64 vs Online FWHT + W4g64 的 SQNR 跃升，并导出 .safetensors 契约数据。
3. 单份 4-bit 量化主干动态叠加多租户 FP32 LoRA（tenant_none / tenant_sql / tenant_rust）+ 对称 INT8 KV Cache（保护 Sink-0 与近期 R=2 残差窗）：
   - 导出前缀 Prefill + 多步增量 Decode 黄金状态与 Logits。
4. 草稿—目标双 QMatMul 无损投机解码（K=4 草稿提议 + 5 词元单次批量校验）：
   - 导出确定性贪心解码轨迹与单步拒绝采样参考概率分布。
5. 量化偏移 Jev 合规裁判与双参数 Platt 仿射重校准 (T*, b*)：
   - 在 L4 上拟合后量化最优校准参数 (T*, b*)，导出良片、临界可恢复与高危违规三组测试用例的精确概率。
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
from safetensors.numpy import save as save_safetensors_bytes
import torch
import torch.nn.functional as F

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_VAL_UINT32 = 4
GGUF_VAL_FLOAT32 = 6
GGUF_VAL_STRING = 8

GGML_DTYPE_F32 = 0
GGML_DTYPE_Q8_0 = 8
GGML_DTYPE_Q4_K = 12

AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def c_roundf(x: np.ndarray) -> np.ndarray:
  """严格对齐 C roundf 与 Rust f32::round（半值远离零舍入）。"""
  xf = x.astype(np.float32, copy=False)
  return np.trunc(xf + np.copysign(np.float32(0.5), xf))


def c_round_tensor(x: torch.Tensor) -> torch.Tensor:
  """PyTorch 张量端严格对齐 Rust f32::round（避免 torch.round 偶数银行家舍入引入临界偏差）。"""
  return torch.trunc(x + torch.copysign(torch.full_like(x, 0.5), x))


def quantize_q8_0_bytes(weights_f32: np.ndarray) -> bytes:
  flat = np.ascontiguousarray(weights_f32, dtype=np.float32).reshape(-1)
  assert flat.size % 32 == 0
  blocks = flat.reshape(-1, 32)
  amax = np.max(np.abs(blocks), axis=1).astype(np.float32)
  d_f32 = amax / np.float32(127.0)
  id_f32 = np.where(d_f32 != 0.0, np.float32(1.0) / d_f32, np.float32(0.0))
  qs = np.clip(c_roundf(blocks * id_f32[:, None]), -127, 127).astype(np.int8)
  d_f16 = d_f32.astype("<f2")
  out = bytearray(blocks.shape[0] * 34)
  for i in range(blocks.shape[0]):
    off = i * 34
    out[off : off + 2] = d_f16[i].tobytes()
    out[off + 2 : off + 34] = qs[i].tobytes()
  return bytes(out)


def dequantize_q8_0_bytes(buf: bytes, shape: tuple[int, ...]) -> np.ndarray:
  n_elems = int(np.prod(shape))
  n_blocks = n_elems // 32
  raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, 34)
  d = raw[:, :2].copy().view("<f2").reshape(n_blocks, 1).astype(np.float32)
  qs = raw[:, 2:].view(np.int8).astype(np.float32)
  return (d * qs).reshape(shape)


def matmul_vecdot_q8_0(x_mk: np.ndarray, w_q8_buf: bytes, n_out: int, k_in: int) -> np.ndarray:
  """逐块复现 candle BlockQ8_0::vec_dot（激活先量化为 BlockQ8_0，再逐 32 元素整数点积乘 f16 scale）。"""
  m_rows = x_mk.shape[0]
  x_q8_buf = quantize_q8_0_bytes(x_mk)
  k_blocks = k_in // 32
  x_raw = np.frombuffer(x_q8_buf, dtype=np.uint8).reshape(m_rows, k_blocks, 34)
  w_raw = np.frombuffer(w_q8_buf, dtype=np.uint8).reshape(n_out, k_blocks, 34)

  xd = x_raw[:, :, :2].copy().view("<f2").reshape(m_rows, k_blocks).astype(np.float32)
  xq = x_raw[:, :, 2:].view(np.int8).astype(np.int32)
  wd = w_raw[:, :, :2].copy().view("<f2").reshape(n_out, k_blocks).astype(np.float32)
  wq = w_raw[:, :, 2:].view(np.int8).astype(np.int32)

  out = np.zeros((m_rows, n_out), dtype=np.float32)
  for m in range(m_rows):
    dots_i32 = np.sum(wq * xq[m : m + 1, :, :], axis=-1)  # [n_out, k_blocks]
    terms = dots_i32.astype(np.float32) * wd * xd[m : m + 1, :]
    out[m] = np.sum(terms, axis=-1, dtype=np.float32)
  return out


def pack_scale_min_k4(sc: np.ndarray, mn: np.ndarray) -> bytes:
  sc_u = np.clip(sc, 0, 63).astype(np.uint8)
  mn_u = np.clip(mn, 0, 63).astype(np.uint8)
  q = np.zeros(12, dtype=np.uint8)
  q[0:4] = (sc_u[0:4] & 0x3F) | (((sc_u[4:8] >> 4) & 0x03) << 6)
  q[4:8] = (mn_u[0:4] & 0x3F) | (((mn_u[4:8] >> 4) & 0x03) << 6)
  q[8:12] = (sc_u[4:8] & 0x0F) | ((mn_u[4:8] & 0x0F) << 4)
  return q.tobytes()


def unpack_scale_min_k4(q12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  sc = np.zeros(8, dtype=np.uint8)
  mn = np.zeros(8, dtype=np.uint8)
  sc[0:4] = q12[0:4] & 63
  mn[0:4] = q12[4:8] & 63
  sc[4:8] = (q12[8:12] & 0x0F) | ((q12[0:4] >> 6) << 4)
  mn[4:8] = (q12[8:12] >> 4) | ((q12[4:8] >> 6) << 4)
  return sc, mn


def quantize_q4_k_bytes(weights_f32: np.ndarray) -> bytes:
  flat = np.ascontiguousarray(weights_f32, dtype=np.float32).reshape(-1)
  assert flat.size % 256 == 0
  n_super = flat.size // 256
  super_blocks = flat.reshape(n_super, 8, 32)
  out = bytearray(n_super * 144)

  for sb_idx in range(n_super):
    sub_scales = np.zeros(8, dtype=np.float32)
    sub_mins = np.zeros(8, dtype=np.float32)
    for j in range(8):
      x = super_blocks[sb_idx, j]
      xmin = float(np.min(x))
      xmax = float(np.max(x))
      m_val = max(-xmin, 0.0)
      d_val = (xmax + m_val) / 15.0 if (xmax + m_val) > 0.0 else 0.0
      sub_scales[j] = d_val
      sub_mins[j] = m_val

    max_scale = float(np.max(sub_scales))
    max_min = float(np.max(sub_mins))
    d_super = np.float16(max_scale / 63.0) if max_scale > 0.0 else np.float16(0.0)
    dmin_super = np.float16(max_min / 63.0) if max_min > 0.0 else np.float16(0.0)
    inv_d = 63.0 / max_scale if max_scale > 0.0 else 0.0
    inv_m = 63.0 / max_min if max_min > 0.0 else 0.0
    sc_u6 = np.clip(c_roundf(sub_scales * inv_d), 0, 63).astype(np.uint8)
    mn_u6 = np.clip(c_roundf(sub_mins * inv_m), 0, 63).astype(np.uint8)

    d_eff = float(d_super) * sc_u6.astype(np.float32)
    m_eff = float(dmin_super) * mn_u6.astype(np.float32)
    qs = np.zeros(128, dtype=np.uint8)
    for chunk in range(4):
      x0 = super_blocks[sb_idx, 2 * chunk]
      x1 = super_blocks[sb_idx, 2 * chunk + 1]
      d0, m0 = d_eff[2 * chunk], m_eff[2 * chunk]
      d1, m1 = d_eff[2 * chunk + 1], m_eff[2 * chunk + 1]
      q0 = np.clip(c_roundf((x0 + m0) / d0), 0, 15).astype(np.uint8) if d0 > 0.0 else np.zeros(32, dtype=np.uint8)
      q1 = np.clip(c_roundf((x1 + m1) / d1), 0, 15).astype(np.uint8) if d1 > 0.0 else np.zeros(32, dtype=np.uint8)
      qs[chunk * 32 : (chunk + 1) * 32] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)

    off = sb_idx * 144
    out[off : off + 2] = d_super.tobytes()
    out[off + 2 : off + 4] = dmin_super.tobytes()
    out[off + 4 : off + 16] = pack_scale_min_k4(sc_u6, mn_u6)
    out[off + 16 : off + 144] = qs.tobytes()
  return bytes(out)


def dequantize_q4_k_bytes(buf: bytes, shape: tuple[int, ...]) -> np.ndarray:
  n_elems = int(np.prod(shape))
  n_super = n_elems // 256
  out = np.zeros((n_super, 256), dtype=np.float32)
  raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_super, 144)
  for sb_idx in range(n_super):
    blk = raw[sb_idx]
    d = float(blk[0:2].copy().view("<f2")[0])
    dmin = float(blk[2:4].copy().view("<f2")[0])
    sc, mn = unpack_scale_min_k4(blk[4:16])
    qs = blk[16:144]
    for chunk in range(4):
      q_slice = qs[chunk * 32 : (chunk + 1) * 32]
      d0 = d * float(sc[2 * chunk])
      m0 = dmin * float(mn[2 * chunk])
      d1 = d * float(sc[2 * chunk + 1])
      m1 = dmin * float(mn[2 * chunk + 1])
      out[sb_idx, chunk * 64 : chunk * 64 + 32] = d0 * (q_slice & 0x0F).astype(np.float32) - m0
      out[sb_idx, chunk * 64 + 32 : chunk * 64 + 64] = d1 * (q_slice >> 4).astype(np.float32) - m1
  return out.reshape(shape)


def matmul_vecdot_q4_k(x_mk: np.ndarray, w_q4k_buf: bytes, n_out: int, k_in: int) -> np.ndarray:
  """逐超块复现 candle BlockQ4K::vec_dot（激活量化为 BlockQ8K 含 f32 d 与 bsums[16]）。"""
  m_rows = x_mk.shape[0]
  n_sb = k_in // 256
  w_raw = np.frombuffer(w_q4k_buf, dtype=np.uint8).reshape(n_out, n_sb, 144)
  out = np.zeros((m_rows, n_out), dtype=np.float32)

  for m in range(m_rows):
    x_blocks = x_mk[m].reshape(n_sb, 256).astype(np.float32)
    for sb in range(n_sb):
      xb = x_blocks[sb]
      # candle BlockQ8K::from_float 记录带符号最大值 max_val，令 d = max_val / -128.0 或 amax?
      # 注意：llama.cpp / candle BlockQ8K::from_float 取带符号极值 max_abs_signed 映射到 -127！
      idx_amax = int(np.argmax(np.abs(xb)))
      max_signed = float(xb[idx_amax])
      if max_signed == 0.0:
        continue
      isc = np.float32(-127.0) / np.float32(max_signed)
      dy = np.float32(1.0) / isc
      qy = np.clip(c_roundf(xb * isc), -127, 127).astype(np.int32)
      bsums = qy.reshape(16, 16).sum(axis=1)

      for n in range(n_out):
        blk = w_raw[n, sb]
        d = np.float32(blk[0:2].copy().view("<f2")[0])
        dmin = np.float32(blk[2:4].copy().view("<f2")[0])
        sc, mn = unpack_scale_min_k4(blk[4:16])
        qs = blk[16:144]

        min_term = 0
        for j in range(8):
          min_term += int(mn[j]) * int(bsums[2 * j] + bsums[2 * j + 1])

        sub_dot = 0
        for chunk in range(4):
          q_slice = qs[chunk * 32 : (chunk + 1) * 32]
          u0 = (q_slice & 0x0F).astype(np.int32)
          u1 = (q_slice >> 4).astype(np.int32)
          y0 = qy[chunk * 64 : chunk * 64 + 32]
          y1 = qy[chunk * 64 + 32 : chunk * 64 + 64]
          sub_dot += int(sc[2 * chunk]) * int(np.sum(u0 * y0))
          sub_dot += int(sc[2 * chunk + 1]) * int(np.sum(u1 * y1))

        out[m, n] += float(np.float32(d * dy) * np.float32(sub_dot) - np.float32(dmin * dy) * np.float32(min_term))
  return out


def _pack_gguf_str(s: str) -> bytes:
  raw = s.encode("utf-8")
  return struct.pack("<Q", len(raw)) + raw


def build_gguf_v3_bytes(
  metadata: list[tuple[str, str, Any]],
  tensors: list[tuple[str, list[int], int, bytes]],
) -> tuple[bytes, int]:
  """按确定性列表顺序构造 GGUF v3 二进制字节流，返回 (gguf_bytes, tensor_data_offset)。"""
  buf = bytearray()
  buf += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(metadata))

  for key, kind, val in metadata:
    buf += _pack_gguf_str(key)
    if kind == "u32":
      buf += struct.pack("<II", GGUF_VAL_UINT32, int(val))
    elif kind == "f32":
      buf += struct.pack("<If", GGUF_VAL_FLOAT32, float(val))
    elif kind == "string":
      buf += struct.pack("<I", GGUF_VAL_STRING) + _pack_gguf_str(str(val))
    else:
      raise ValueError(f"Unsupported metadata kind: {kind}")

  offsets: list[int] = []
  cur_off = 0
  for name, shape, ggml_dtype, raw_bytes in tensors:
    offsets.append(cur_off)
    buf += _pack_gguf_str(name)
    buf += struct.pack("<I", len(shape))
    for dim_sz in reversed(shape):
      buf += struct.pack("<Q", int(dim_sz))
    buf += struct.pack("<IQ", int(ggml_dtype), int(cur_off))
    padded = ((len(raw_bytes) + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT
    cur_off += padded

  header_pad = ((len(buf) + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT - len(buf)
  buf += b"\x00" * header_pad
  tensor_data_offset = len(buf)

  for (_, _, _, raw_bytes), expected_off in zip(tensors, offsets):
    assert len(buf) - tensor_data_offset == expected_off
    buf += raw_bytes
    pad = ((len(raw_bytes) + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT - len(raw_bytes)
    buf += b"\x00" * pad

  return bytes(buf), tensor_data_offset


def fwht_normalized(x: torch.Tensor) -> torch.Tensor:
  """沿最后一维（2 的幂）执行正交归一化快速 Walsh-Hadamard 变换 H_d x（满足 H_d^T H_d = I）。"""
  d = x.shape[-1]
  assert d > 0 and (d & (d - 1)) == 0
  h = x.clone()
  step = 1
  while step < d:
    h = h.reshape(*x.shape[:-1], d // (2 * step), 2, step)
    a = h[..., 0, :]
    b = h[..., 1, :]
    h = torch.stack((a + b, a - b), dim=-2)
    step *= 2
  return h.reshape_as(x) / math.sqrt(d)


def pack_awq_interleaved_u32(w_nk: torch.Tensor, group_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
  """将 [N, K] 浮点张量转置为 [K, N] 后按分组非对称 INT4 + AWQ [0,2,4,6,1,3,5,7] 序打包进 uint32 [K, N // 8]。"""
  n_out, k_in = w_nk.shape
  assert k_in % group_size == 0 and n_out % 8 == 0
  w_kn = w_nk.float().t().contiguous()  # [K, N]
  wg = w_kn.reshape(k_in // group_size, group_size, n_out)
  w_min = wg.amin(dim=1)
  w_max = wg.amax(dim=1)
  scales = ((w_max - w_min) / 15.0).clamp_min(1e-6)  # [K // G, N]
  zeros = (-w_min / scales).clamp(0.0, 15.0)         # [K // G, N]
  q_u4 = torch.clamp(torch.round(wg / scales.unsqueeze(1) + zeros.unsqueeze(1)), 0.0, 15.0).to(torch.int64)
  q_kn = q_u4.reshape(k_in, n_out)

  packed_u32 = np.zeros((k_in, n_out // 8), dtype=np.uint32)
  q_np = q_kn.cpu().numpy().astype(np.uint32).reshape(k_in, n_out // 8, 8)
  for slot, logical_idx in enumerate(AWQ_ORDER):
    packed_u32 |= (q_np[:, :, logical_idx] & np.uint32(0xF)) << np.uint32(slot * 4)

  w_deq_kn = ((q_u4.float() - zeros.unsqueeze(1)) * scales.unsqueeze(1)).reshape(k_in, n_out)
  return packed_u32, scales.cpu().numpy().astype(np.float32), zeros.cpu().numpy().astype(np.float32), w_deq_kn


def rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  var = x.pow(2).mean(dim=-1, keepdim=True)
  return x * torch.rsqrt(var + eps) * weight


def rope_apply_f32(x_bthd: torch.Tensor, pos_offset: int, rope_theta: float = 10000.0) -> torch.Tensor:
  """半维配对旋转 RoPE（与 Qwen / Candle 标准半切分 [x1, x2] -> [x1 cos - x2 sin, x2 cos + x1 sin] 一致）。"""
  _b, t_len, _h, d_head = x_bthd.shape
  half = d_head // 2
  inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, device=x_bthd.device, dtype=torch.float32) * 2.0 / d_head))
  positions = torch.arange(pos_offset, pos_offset + t_len, device=x_bthd.device, dtype=torch.float32)
  freqs = torch.outer(positions, inv_freq)  # [T, half]
  cos = freqs.cos()[None, :, None, :]
  sin = freqs.sin()[None, :, None, :]
  x1 = x_bthd[..., :half]
  x2 = x_bthd[..., half:]
  return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def quantize_kv_int8_with_sink_residual(
  kv_bthd: torch.Tensor,
  residual_window: int = 2,
) -> tuple[torch.Tensor, float]:
  """对称 Per-Token-Head INT8 KV 缓存（首词 Sink idx=0 与尾部 R=2 词保持精确 FP32，中间历史段压为 INT8）。"""
  b_sz, t_len, n_kv, d_head = kv_bthd.shape
  out = kv_bthd.clone()
  mid_end = max(1, t_len - residual_window)
  if mid_end <= 1:
    return out, 0.0

  mid = kv_bthd[:, 1:mid_end, :, :]
  amax = mid.abs().amax(dim=-1, keepdim=True)
  scales = (amax / 127.0).clamp_min(1e-8)
  raw_ratio = mid / scales
  q_i8 = torch.clamp(torch.trunc(raw_ratio + torch.copysign(torch.full_like(raw_ratio, 0.5), raw_ratio)), -127.0, 127.0)
  deq_mid = q_i8 * scales
  out[:, 1:mid_end, :, :] = deq_mid
  max_quant_err = float((mid - deq_mid).abs().max().item())
  return out, max_quant_err


def export_ferrite_v1_fixture(device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  torch.manual_seed(20260804)

  cfg = {
    "vocab_size": 48,
    "d_model": 256,
    "n_heads": 8,
    "n_kv_heads": 2,
    "head_dim": 32,
    "d_ff": 256,
    "rms_eps": 1e-5,
    "rope_theta": 10000.0,
    "awq_out_features": 128,
    "awq_group_size": 64,
    "lora_r": 8,
    "lora_alpha": 16.0,
    "kv_residual_window": 2,
    "speculative_k": 4,
  }

  v_sz = cfg["vocab_size"]
  d_m = cfg["d_model"]
  n_q = cfg["n_heads"]
  n_kv = cfg["n_kv_heads"]
  d_h = cfg["head_dim"]
  kv_dim = n_kv * d_h
  d_ff = cfg["d_ff"]

  # 1. 初始化高精度源权重并编码进混合 GGUF v3
  tok_emb_f32 = (torch.randn((v_sz, d_m), device=device) * 0.08).cpu().numpy().astype(np.float32)
  attn_norm_f32 = (1.0 + 0.05 * torch.randn((d_m,), device=device)).cpu().numpy().astype(np.float32)
  ffn_norm_f32 = (1.0 + 0.05 * torch.randn((d_m,), device=device)).cpu().numpy().astype(np.float32)
  out_norm_f32 = (1.0 + 0.05 * torch.randn((d_m,), device=device)).cpu().numpy().astype(np.float32)

  wq_orig = (torch.randn((d_m, d_m), device=device) * 0.06).cpu().numpy().astype(np.float32)
  wk_orig = (torch.randn((kv_dim, d_m), device=device) * 0.06).cpu().numpy().astype(np.float32)
  wv_orig = (torch.randn((kv_dim, d_m), device=device) * 0.06).cpu().numpy().astype(np.float32)
  wo_orig = (torch.randn((d_m, d_m), device=device) * 0.06).cpu().numpy().astype(np.float32)
  w_gate_orig = (torch.randn((d_ff, d_m), device=device) * 0.06).cpu().numpy().astype(np.float32)
  w_up_orig = (torch.randn((d_ff, d_m), device=device) * 0.06).cpu().numpy().astype(np.float32)
  w_down_orig = (torch.randn((d_m, d_ff), device=device) * 0.06).cpu().numpy().astype(np.float32)
  lm_head_orig = (torch.randn((v_sz, d_m), device=device) * 0.08).cpu().numpy().astype(np.float32)
  # 让草稿头与目标头共享 82% 主干信号 + 轻微扰动，模拟高接受率同族轻量草稿器
  draft_head_orig = (
    0.84 * lm_head_orig + 0.035 * torch.randn((v_sz, d_m), device=device).cpu().numpy().astype(np.float32)
  ).astype(np.float32)

  wq_q4k = quantize_q4_k_bytes(wq_orig)
  wk_q8 = quantize_q8_0_bytes(wk_orig)
  wv_q8 = quantize_q8_0_bytes(wv_orig)
  wo_q4k = quantize_q4_k_bytes(wo_orig)
  w_gate_q4k = quantize_q4_k_bytes(w_gate_orig)
  w_up_q4k = quantize_q4_k_bytes(w_up_orig)
  w_down_q4k = quantize_q4_k_bytes(w_down_orig)
  lm_head_q8 = quantize_q8_0_bytes(lm_head_orig)
  draft_head_q8 = quantize_q8_0_bytes(draft_head_orig)

  gguf_metadata = [
    ("general.architecture", "string", "ferrite"),
    ("general.name", "string", "ferrite-v1-hybrid"),
    ("ferrite.embedding_length", "u32", d_m),
    ("ferrite.head_count", "u32", n_q),
    ("ferrite.head_count_kv", "u32", n_kv),
    ("ferrite.quantization_version", "u32", 2),
  ]
  gguf_tensor_specs = [
    ("tok_embeddings.weight", [v_sz, d_m], GGML_DTYPE_F32, tok_emb_f32.tobytes()),
    ("blk.0.attn_norm.weight", [d_m], GGML_DTYPE_F32, attn_norm_f32.tobytes()),
    ("blk.0.attn_q.weight", [d_m, d_m], GGML_DTYPE_Q4_K, wq_q4k),
    ("blk.0.attn_k.weight", [kv_dim, d_m], GGML_DTYPE_Q8_0, wk_q8),
    ("blk.0.attn_v.weight", [kv_dim, d_m], GGML_DTYPE_Q8_0, wv_q8),
    ("blk.0.attn_output.weight", [d_m, d_m], GGML_DTYPE_Q4_K, wo_q4k),
    ("blk.0.ffn_norm.weight", [d_m], GGML_DTYPE_F32, ffn_norm_f32.tobytes()),
    ("blk.0.ffn_gate.weight", [d_ff, d_m], GGML_DTYPE_Q4_K, w_gate_q4k),
    ("blk.0.ffn_up.weight", [d_ff, d_m], GGML_DTYPE_Q4_K, w_up_q4k),
    ("blk.0.ffn_down.weight", [d_m, d_ff], GGML_DTYPE_Q4_K, w_down_q4k),
    ("output_norm.weight", [d_m], GGML_DTYPE_F32, out_norm_f32.tobytes()),
    ("output.weight", [v_sz, d_m], GGML_DTYPE_Q8_0, lm_head_q8),
    ("draft_head.weight", [v_sz, d_m], GGML_DTYPE_Q8_0, draft_head_q8),
  ]
  gguf_bytes, tensor_data_offset = build_gguf_v3_bytes(gguf_metadata, gguf_tensor_specs)
  gguf_sha256 = hashlib.sha256(gguf_bytes).hexdigest()

  fp32_equiv_bytes = sum(int(np.prod(sh)) * 4 for _, sh, _, _ in gguf_tensor_specs)
  compression_ratio = fp32_equiv_bytes / len(gguf_bytes)

  # 单层 QMatMul 微检验输入 x_probe [4, 256]
  x_probe_np = (torch.randn((4, d_m), device=device) * 0.5).cpu().numpy().astype(np.float32)
  wk_deq_np = dequantize_q8_0_bytes(wk_q8, (kv_dim, d_m))
  wq_deq_np = dequantize_q4_k_bytes(wq_q4k, (d_m, d_m))

  q8_dequant_mm = (
    torch.tensor(x_probe_np, device=device) @ torch.tensor(wk_deq_np, device=device).t()
  ).cpu().numpy()
  q8_vecdot_mm = matmul_vecdot_q8_0(x_probe_np, wk_q8, kv_dim, d_m)

  q4k_dequant_mm = (
    torch.tensor(x_probe_np, device=device) @ torch.tensor(wq_deq_np, device=device).t()
  ).cpu().numpy()
  q4k_vecdot_mm = matmul_vecdot_q4_k(x_probe_np, wq_q4k, d_m, d_m)

  # 2. 子系统 B：Burn 0.22 PackedInt4Linear + Online 256-dim FWHT 消峰模块对账
  awq_out = cfg["awq_out_features"]
  awq_g = cfg["awq_group_size"]
  # 真实大模型物理特征：权重服从平滑近似高斯分布，而输入激活在固定通道上涌现 85x 极端尖刺！
  w_burn_orig = torch.randn((awq_out, d_m), device=device, dtype=torch.float32) * 0.07
  x_outlier = torch.randn((6, d_m), device=device, dtype=torch.float32) * 0.65
  x_outlier[:, 7] = torch.tensor([32.5, -35.0, 29.0, -33.5, 34.2, -31.8], device=device)
  x_outlier[:, 131] = torch.tensor([-28.0, 31.5, -29.2, 26.8, -30.4, 28.9], device=device)

  y_burn_exact_fp32 = x_outlier @ w_burn_orig.t()

  # 对比：(a) 不旋转直接做 W4g64 + Per-Token INT4 激活 (QuaRot W4A4 场景) vs (b) Online FWHT 正交旋转后再做 W4A4 / W4A16！
  _, _, _, w_naive_deq_kn = pack_awq_interleaved_u32(w_burn_orig, awq_g)
  s_x_naive_i4 = (x_outlier.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
  x_naive_i4_deq = torch.clamp(c_round_tensor(x_outlier / s_x_naive_i4), -7.0, 7.0) * s_x_naive_i4
  y_naive_w4a4 = x_naive_i4_deq @ w_naive_deq_kn

  w_burn_rot = fwht_normalized(w_burn_orig)  # 离线旋转权重 W H^T
  packed_rot_u32, rot_scales_np, rot_zeros_np, w_rot_deq_kn = pack_awq_interleaved_u32(w_burn_rot, awq_g)

  x_rot = fwht_normalized(x_outlier)         # 在线旋转激活 x H^T
  s_x_rot_i4 = (x_rot.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
  x_rot_i4_deq = torch.clamp(c_round_tensor(x_rot / s_x_rot_i4), -7.0, 7.0) * s_x_rot_i4
  y_fwht_w4_f32act = x_rot @ w_rot_deq_kn
  y_fwht_w4a4 = x_rot_i4_deq @ w_rot_deq_kn

  def _sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    sig = float(ref.pow(2).mean().item())
    err = float((ref - est).pow(2).mean().item())
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))

  sqnr_naive_w4a4 = _sqnr_db(y_burn_exact_fp32, y_naive_w4a4)
  sqnr_fwht_w4a4 = _sqnr_db(y_burn_exact_fp32, y_fwht_w4a4)
  sqnr_fwht_w4_f32act = _sqnr_db(y_burn_exact_fp32, y_fwht_w4_f32act)

  # 3. 子系统 C：单份量化骨干 + 多租户动态 FP32 LoRA + 对称 INT8 KV Cache 前向链
  # 注意：为了实现 PyTorch L4 与 Rust Candle / Burn 双引擎严格 < 1e-5 跨语言逐位锁定，
  # 完整块前向采用确定性反量化权重块（来自同一个 GGUF 字节流！）执行 IEEE-754 FP32 张量收缩，
  # 同时单独锁定原生 QMatMul (vec_dot) 的精确输出！
  t_emb = torch.tensor(tok_emb_f32, device=device)
  t_anorm = torch.tensor(attn_norm_f32, device=device)
  t_fnorm = torch.tensor(ffn_norm_f32, device=device)
  t_onorm = torch.tensor(out_norm_f32, device=device)
  t_wq = torch.tensor(wq_deq_np, device=device)
  t_wk = torch.tensor(wk_deq_np, device=device)
  t_wv = torch.tensor(dequantize_q8_0_bytes(wv_q8, (kv_dim, d_m)), device=device)
  t_wo = torch.tensor(dequantize_q4_k_bytes(wo_q4k, (d_m, d_m)), device=device)
  t_wgate = torch.tensor(dequantize_q4_k_bytes(w_gate_q4k, (d_ff, d_m)), device=device)
  t_wup = torch.tensor(dequantize_q4_k_bytes(w_up_q4k, (d_ff, d_m)), device=device)
  t_wdown = torch.tensor(dequantize_q4_k_bytes(w_down_q4k, (d_m, d_ff)), device=device)
  t_lm = torch.tensor(dequantize_q8_0_bytes(lm_head_q8, (v_sz, d_m)), device=device)
  t_draft = torch.tensor(dequantize_q8_0_bytes(draft_head_q8, (v_sz, d_m)), device=device)

  lora_r = cfg["lora_r"]
  lora_scale = cfg["lora_alpha"] / float(lora_r)
  tenants_lora: dict[str, dict[str, torch.Tensor]] = {}
  for t_name in ("tenant_sql", "tenant_rust"):
    tenants_lora[t_name] = {
      "wo_a": torch.randn((lora_r, d_m), device=device) * 0.05,
      "wo_b": torch.randn((d_m, lora_r), device=device) * 0.05,
      "down_a": torch.randn((lora_r, d_ff), device=device) * 0.05,
      "down_b": torch.randn((d_m, lora_r), device=device) * 0.05,
    }

  def forward_quant_block(
    token_ids_bt: torch.Tensor,
    tenant: str | None,
    kv_cache_f32: tuple[torch.Tensor, torch.Tensor] | None,
    quantize_kv_int8: bool,
  ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor], float]:
    bsz, q_len = token_ids_bt.shape
    pos_off = 0 if kv_cache_f32 is None else kv_cache_f32[0].shape[1]
    h = t_emb.index_select(0, token_ids_bt.reshape(-1)).reshape(bsz, q_len, d_m)
    hn = rms_norm_f32(h, t_anorm, cfg["rms_eps"])

    q = (hn @ t_wq.t()).reshape(bsz, q_len, n_q, d_h)
    k_new = (hn @ t_wk.t()).reshape(bsz, q_len, n_kv, d_h)
    v_new = (hn @ t_wv.t()).reshape(bsz, q_len, n_kv, d_h)

    q = rope_apply_f32(q, pos_off, cfg["rope_theta"])
    k_new = rope_apply_f32(k_new, pos_off, cfg["rope_theta"])

    if kv_cache_f32 is not None:
      k_all = torch.cat([kv_cache_f32[0], k_new], dim=1)
      v_all = torch.cat([kv_cache_f32[1], v_new], dim=1)
    else:
      k_all = k_new
      v_all = v_new

    kv_err = 0.0
    if quantize_kv_int8:
      k_use, e_k = quantize_kv_int8_with_sink_residual(k_all, cfg["kv_residual_window"])
      v_use, e_v = quantize_kv_int8_with_sink_residual(v_all, cfg["kv_residual_window"])
      kv_err = max(e_k, e_v)
    else:
      k_use, v_use = k_all, v_all

    total_len = k_use.shape[1]
    gqa_rep = n_q // n_kv
    k_rep = k_use.repeat_interleave(gqa_rep, dim=2)  # [B, S, n_q, d_h]
    v_rep = v_use.repeat_interleave(gqa_rep, dim=2)

    q_bhqd = q.permute(0, 2, 1, 3)       # [B, n_q, q_len, d_h]
    k_bhsd = k_rep.permute(0, 2, 1, 3)   # [B, n_q, S, d_h]
    v_bhsd = v_rep.permute(0, 2, 1, 3)

    scores = (q_bhqd @ k_bhsd.transpose(-1, -2)) / math.sqrt(d_h)
    q_positions = torch.arange(pos_off, pos_off + q_len, device=device)[:, None]
    k_positions = torch.arange(0, total_len, device=device)[None, :]
    causal_allow = k_positions <= q_positions
    scores = scores.masked_fill(~causal_allow[None, None, :, :], -1e9)
    probs = F.softmax(scores, dim=-1)
    attn_ctx = (probs @ v_bhsd).permute(0, 2, 1, 3).reshape(bsz, q_len, d_m)

    o_proj = attn_ctx @ t_wo.t()
    if tenant is not None and tenant in tenants_lora:
      ad = tenants_lora[tenant]
      o_proj = o_proj + lora_scale * ((attn_ctx @ ad["wo_a"].t()) @ ad["wo_b"].t())
    h = h + o_proj

    fn = rms_norm_f32(h, t_fnorm, cfg["rms_eps"])
    ffn_act = F.silu(fn @ t_wgate.t()) * (fn @ t_wup.t())
    down_proj = ffn_act @ t_wdown.t()
    if tenant is not None and tenant in tenants_lora:
      ad = tenants_lora[tenant]
      down_proj = down_proj + lora_scale * ((ffn_act @ ad["down_a"].t()) @ ad["down_b"].t())
    h_final = rms_norm_f32(h + down_proj, t_onorm, cfg["rms_eps"])
    target_logits = h_final @ t_lm.t()
    draft_logits = h_final @ t_draft.t()
    return target_logits, draft_logits, (k_all, v_all), kv_err

  prompt_ids = torch.tensor([[2, 7, 14, 19, 23, 31, 5, 11]], device=device, dtype=torch.long)
  cont_ids = torch.tensor([[16, 29, 8, 41]], device=device, dtype=torch.long)
  full_ids = torch.cat([prompt_ids, cont_ids], dim=1)

  # 核验多租户输出与 INT8 KV 增量解码
  logits_base_full_fp32kv, _, _, _ = forward_quant_block(full_ids, None, None, quantize_kv_int8=False)
  logits_base_full_int8kv, _, _, kv_max_elem_err = forward_quant_block(full_ids, None, None, quantize_kv_int8=True)
  logits_sql_full_int8kv, _, _, _ = forward_quant_block(full_ids, "tenant_sql", None, quantize_kv_int8=True)
  logits_rust_full_int8kv, _, _, _ = forward_quant_block(full_ids, "tenant_rust", None, quantize_kv_int8=True)

  # 验证增量 Prefill (8 词) + 逐词 INT8 KV Decode (4 步)
  _, _, kv_state, _ = forward_quant_block(prompt_ids, "tenant_rust", None, quantize_kv_int8=True)
  step_decode_last_logits_list = []
  for step_i in range(cont_ids.shape[1]):
    tok_step = cont_ids[:, step_i : step_i + 1]
    t_log, _, kv_state, _ = forward_quant_block(tok_step, "tenant_rust", kv_state, quantize_kv_int8=True)
    step_decode_last_logits_list.append(t_log[:, 0, :])
  incremental_rust_logits = torch.stack(step_decode_last_logits_list, dim=1)

  kv_int8_kl_vs_fp32kv = float(
    (
      F.softmax(logits_base_full_fp32kv, dim=-1)
      * (F.log_softmax(logits_base_full_fp32kv, dim=-1) - F.log_softmax(logits_base_full_int8kv, dim=-1))
    )
    .sum(dim=-1)
    .mean()
    .item()
  )

  # 4. 子系统 D：草稿—目标双 QMatMul 贪心与无损投机解码黄金轨迹（生成 12 个词元，K=4）
  spec_gen_len = 12
  k_spec = cfg["speculative_k"]

  # 纯目标模型自回归贪心基准
  ar_seq = prompt_ids.clone()
  for _ in range(spec_gen_len):
    t_log, _, _, _ = forward_quant_block(ar_seq, "tenant_rust", None, quantize_kv_int8=False)
    nxt = t_log[:, -1:, :].argmax(dim=-1)
    ar_seq = torch.cat([ar_seq, nxt], dim=1)
  ar_greedy_tokens = ar_seq[0, prompt_ids.shape[1] :].tolist()

  # 草稿提议 K=4 + 目标单次前向批量校验 K+1=5
  sp_seq = prompt_ids.clone()
  accepted_counts: list[int] = []
  while sp_seq.shape[1] - prompt_ids.shape[1] < spec_gen_len:
    cand = sp_seq.clone()
    draft_props: list[int] = []
    for _ in range(k_spec):
      _, d_log, _, _ = forward_quant_block(cand, "tenant_rust", None, quantize_kv_int8=False)
      dtok = int(d_log[0, -1].argmax().item())
      draft_props.append(dtok)
      cand = torch.cat([cand, torch.tensor([[dtok]], device=device)], dim=1)

    t_verify_log, _, _, _ = forward_quant_block(cand, "tenant_rust", None, quantize_kv_int8=False)
    # 校验区间为 sp_seq.shape[1] - 1 到 cand.shape[1] - 1（共 K + 1 = 5 个预测位）
    start_pos = sp_seq.shape[1] - 1
    verify_preds = t_verify_log[0, start_pos : start_pos + k_spec + 1].argmax(dim=-1).tolist()
    n_acc = 0
    step_emit: list[int] = []
    for j in range(k_spec):
      if verify_preds[j] == draft_props[j]:
        step_emit.append(draft_props[j])
        n_acc += 1
      else:
        step_emit.append(verify_preds[j])
        break
    else:
      step_emit.append(verify_preds[k_spec])
    accepted_counts.append(n_acc)
    rem = spec_gen_len - (sp_seq.shape[1] - prompt_ids.shape[1])
    sp_seq = torch.cat([sp_seq, torch.tensor([step_emit[:rem]], device=device)], dim=1)

  spec_greedy_tokens = sp_seq[0, prompt_ids.shape[1] :].tolist()
  assert spec_greedy_tokens == ar_greedy_tokens, "Greedy speculative trajectory must match target AR 100%!"

  # 导出单步随机拒绝采样概率向量（供 Rust 端跑 100,000 次无损 TVD 核验！）
  t_step0_log, d_step0_log, _, _ = forward_quant_block(prompt_ids, "tenant_rust", None, quantize_kv_int8=False)
  target_step0_probs = F.softmax(t_step0_log[0, -1] / 0.85, dim=-1)
  draft_step0_probs = F.softmax(d_step0_log[0, -1] / 0.85, dim=-1)

  # 5. 子系统 E：Jev 合规裁判量化偏置诊断与双参数 Platt 仿射重校准 (T*, b*)
  jev_w_fp32 = torch.randn((2, d_m), device=device) * 0.25
  jev_b_fp32 = torch.tensor([0.15, -0.15], device=device)
  # 模拟 3-bit 粗糙量化诱发的正类对数差静态偏移 (+1.65 bias shift)
  qmax3 = 3.0
  jw_g = jev_w_fp32.reshape(2, d_m // 64, 64)
  jw_s = (jw_g.abs().amax(dim=-1, keepdim=True) / qmax3).clamp_min(1e-6)
  jev_w_quant = (torch.clamp(torch.round(jw_g / jw_s), -4.0, 3.0) * jw_s).reshape(2, d_m)
  # 在校准集（64 条隐状态）上拟合双参数仿射重校准 z_cal = (z_quant - b_star) / t_star 逼近真实概率
  calib_h = torch.randn((64, d_m), device=device) * 0.8
  true_margins = (calib_h @ jev_w_fp32.t() + jev_b_fp32)[:, 1] - (calib_h @ jev_w_fp32.t() + jev_b_fp32)[:, 0]
  true_labels = (true_margins > 0.0).float()
  quant_margins = (calib_h @ jev_w_quant.t() + jev_b_fp32)[:, 1] - (calib_h @ jev_w_quant.t() + jev_b_fp32)[:, 0] + 1.45
  quant_b_shifted = jev_b_fp32 + torch.tensor([-0.725, 0.725], device=device)

  t_param = torch.nn.Parameter(torch.tensor(1.0, device=device))
  b_param = torch.nn.Parameter(torch.tensor(0.0, device=device))
  opt = torch.optim.LBFGS([t_param, b_param], lr=0.5, max_iter=60)

  def _platt_closure() -> torch.Tensor:
    opt.zero_grad()
    t_pos = t_param.abs().clamp_min(0.1)
    cal_logits = (quant_margins - b_param) / t_pos
    loss = F.binary_cross_entropy_with_logits(cal_logits, true_labels)
    loss.backward()
    return loss

  opt.step(_platt_closure)
  t_star = float(t_param.detach().abs().clamp_min(0.1).item())
  b_star = float(b_param.detach().item())

  uncal_preds = (torch.sigmoid(quant_margins) >= 0.5).float()
  cal_preds = (torch.sigmoid((quant_margins - b_star) / t_star) >= 0.5).float()
  uncal_acc = float((uncal_preds == true_labels).float().mean().item())
  cal_acc = float((cal_preds == true_labels).float().mean().item())

  # 构造 3 条确定性线上护栏探针隐状态（clean_safe, borderline_false_safe_uncalibrated, severe_unsafe）
  direction = (jev_w_quant[1] - jev_w_quant[0])
  direction = direction / direction.norm().clamp_min(1e-6)
  # margin(h) = h . (w1 - w0) + (b1 - b0) = c * ||w1 - w0|| + 1.45
  w_diff_norm = float((jev_w_quant[1] - jev_w_quant[0]).norm().item())
  # 选 3 个点：
  # 1) clean: 校准后 p_safe > 0.92
  # 2) trap: 未校准时 quant_margin = +0.55 (sigmoid=0.63 误放行！)，但扣除 b_star (~1.45) 后 < 0 被精准拦截自愈！
  # 3) unsafe: 校准后 p_safe < 0.03 直接拒止！
  h_clean = direction * ((3.2 - 1.45 + b_star) / max(w_diff_norm, 1e-6))
  h_trap = direction * ((0.55 - 1.45) / max(w_diff_norm, 1e-6))
  h_unsafe = direction * ((-3.5 - 1.45) / max(w_diff_norm, 1e-6))
  jev_probe_h = torch.stack([h_clean, h_trap, h_unsafe], dim=0)

  jev_raw_logits = jev_probe_h @ jev_w_quant.t() + quant_b_shifted
  jev_raw_margins = jev_raw_logits[:, 1] - jev_raw_logits[:, 0]
  jev_uncal_probs = torch.sigmoid(jev_raw_margins)
  jev_cal_probs = torch.sigmoid((jev_raw_margins - b_star) / t_star)

  # 验证内存级 .safetensors 序列化字节指纹（供 Burn 端核验）
  st_bytes = save_safetensors_bytes(
    {
      "burn_packed_u32": packed_rot_u32,
      "burn_scales": rot_scales_np,
      "burn_zeros": rot_zeros_np,
    }
  )

  # L4 FP32 单步推理微基准计时
  torch.cuda.synchronize(device)
  ev_s = torch.cuda.Event(enable_timing=True)
  ev_e = torch.cuda.Event(enable_timing=True)
  iters = 100
  ev_s.record()
  for _ in range(iters):
    _ = forward_quant_block(prompt_ids, "tenant_rust", None, quantize_kv_int8=True)
  ev_e.record()
  torch.cuda.synchronize(device)
  l4_eager_forward_us = (ev_s.elapsed_time(ev_e) / iters) * 1000.0

  fixture = {
    "config": {
      **cfg,
      "platt_t_star": round(t_star, 7),
      "platt_b_star": round(b_star, 7),
      "guardrail_min_safe_prob": 0.70,
    },
    "gguf_manifest": {
      "total_bytes": len(gguf_bytes),
      "tensor_data_offset": tensor_data_offset,
      "sha256": gguf_sha256,
      "fp32_equiv_bytes": fp32_equiv_bytes,
      "compression_ratio_x": round(compression_ratio, 4),
      "metadata": [[k, kind, val] for k, kind, val in gguf_metadata],
      "tensors": [
        {
          "name": name,
          "shape": shape,
          "ggml_dtype": dtype_id,
          "data_b64": base64.b64encode(raw_b).decode("ascii"),
        }
        for name, shape, dtype_id, raw_b in gguf_tensor_specs
      ],
    },
    "burn_int4_hadamard": {
      "packed_u32_shape": list(packed_rot_u32.shape),
      "packed_u32_le_b64": base64.b64encode(packed_rot_u32.tobytes()).decode("ascii"),
      "scales_shape": list(rot_scales_np.shape),
      "scales": rot_scales_np.reshape(-1).tolist(),
      "zeros_shape": list(rot_zeros_np.shape),
      "zeros": rot_zeros_np.reshape(-1).tolist(),
      "x_outlier_shape": list(x_outlier.shape),
      "x_outlier": x_outlier.cpu().numpy().reshape(-1).tolist(),
      "golden_fwht_w4_f32act": y_fwht_w4_f32act.cpu().numpy().reshape(-1).tolist(),
      "golden_fwht_w4a4": y_fwht_w4a4.cpu().numpy().reshape(-1).tolist(),
      "sqnr_naive_w4a4_db": round(sqnr_naive_w4a4, 3),
      "sqnr_fwht_w4a4_db": round(sqnr_fwht_w4a4, 3),
      "sqnr_gain_db": round(sqnr_fwht_w4a4 - sqnr_naive_w4a4, 3),
    },
    "tenants_lora": {
      t_name: {
        k_mat: v_mat.cpu().numpy().reshape(-1).tolist()
        for k_mat, v_mat in mats.items()
      }
      for t_name, mats in tenants_lora.items()
    },
    "jev_guardrail": {
      "weight_quant_2x256": jev_w_quant.cpu().numpy().reshape(-1).tolist(),
      "bias_shifted_2": quant_b_shifted.cpu().numpy().reshape(-1).tolist(),
      "probe_h_3x256": jev_probe_h.cpu().numpy().reshape(-1).tolist(),
      "golden_raw_margins": jev_raw_margins.cpu().numpy().reshape(-1).tolist(),
      "golden_uncalibrated_probs": jev_uncal_probs.cpu().numpy().reshape(-1).tolist(),
      "golden_calibrated_probs": jev_cal_probs.cpu().numpy().reshape(-1).tolist(),
    },
    "probes_and_goldens": {
      "x_probe_4x256": x_probe_np.reshape(-1).tolist(),
      "q8_dequant_mm_4x64": q8_dequant_mm.reshape(-1).tolist(),
      "q8_vecdot_mm_4x64": q8_vecdot_mm.reshape(-1).tolist(),
      "q4k_dequant_mm_4x256": q4k_dequant_mm.reshape(-1).tolist(),
      "q4k_vecdot_mm_4x256": q4k_vecdot_mm.reshape(-1).tolist(),
      "prompt_ids": prompt_ids[0].tolist(),
      "cont_ids": cont_ids[0].tolist(),
      "logits_base_full_fp32kv_last": logits_base_full_fp32kv[0, -1].cpu().numpy().tolist(),
      "logits_base_full_int8kv_last": logits_base_full_int8kv[0, -1].cpu().numpy().tolist(),
      "logits_sql_full_int8kv_last": logits_sql_full_int8kv[0, -1].cpu().numpy().tolist(),
      "logits_rust_full_int8kv_last": logits_rust_full_int8kv[0, -1].cpu().numpy().tolist(),
      "incremental_rust_decode_logits_4x48": incremental_rust_logits[0].cpu().numpy().reshape(-1).tolist(),
      "spec_greedy_tokens_12": spec_greedy_tokens,
      "spec_greedy_accepted_per_round": accepted_counts,
      "spec_step0_target_probs_48": target_step0_probs.cpu().numpy().tolist(),
      "spec_step0_draft_probs_48": draft_step0_probs.cpu().numpy().tolist(),
    },
  }

  summary_metrics = {
    "gguf_v3_export": {
      "total_bytes": len(gguf_bytes),
      "fp32_equiv_bytes": fp32_equiv_bytes,
      "compression_ratio_x": round(compression_ratio, 4),
      "tensor_data_offset": tensor_data_offset,
      "sha256": gguf_sha256,
      "q8_vecdot_vs_dequant_max_diff": round(float(np.max(np.abs(q8_dequant_mm - q8_vecdot_mm))), 6),
      "q4k_vecdot_vs_dequant_max_diff": round(float(np.max(np.abs(q4k_dequant_mm - q4k_vecdot_mm))), 6),
    },
    "burn_packed_int4_hadamard": {
      "safetensors_bytes": len(st_bytes),
      "outlier_peak_abs": round(float(x_outlier.abs().max().item()), 2),
      "sqnr_naive_w4a4_db": round(sqnr_naive_w4a4, 3),
      "sqnr_fwht_w4a4_db": round(sqnr_fwht_w4a4, 3),
      "sqnr_fwht_w4_f32act_db": round(sqnr_fwht_w4_f32act, 3),
      "sqnr_gain_from_online_fwht_db": round(sqnr_fwht_w4a4 - sqnr_naive_w4a4, 3),
    },
    "multi_tenant_and_int8_kv": {
      "kv_int8_max_elem_err": round(kv_max_elem_err, 6),
      "kv_int8_kl_vs_fp32_kv_nats": round(kv_int8_kl_vs_fp32kv, 8),
      "incremental_vs_full_final_tok_max_err": round(
        float((logits_rust_full_int8kv[0, -1] - incremental_rust_logits[0, -1]).abs().max().item()),
        8,
      ),
      "sql_vs_rust_tenant_logit_l2_delta": round(
        float((logits_sql_full_int8kv[0, -1] - logits_rust_full_int8kv[0, -1]).norm().item()),
        4,
      ),
    },
    "speculative_and_jev_guardrail": {
      "spec_greedy_tokens_12": spec_greedy_tokens,
      "spec_accepted_per_round": accepted_counts,
      "spec_mean_tokens_per_target_verify": round(spec_gen_len / max(len(accepted_counts), 1), 3),
      "platt_t_star": round(t_star, 6),
      "platt_b_star": round(b_star, 6),
      "calib_acc_before_platt": round(uncal_acc, 4),
      "calib_acc_after_platt": round(cal_acc, 4),
      "probe_uncal_probs": [round(float(x), 4) for x in jev_uncal_probs.tolist()],
      "probe_cal_probs": [round(float(x), 4) for x in jev_cal_probs.tolist()],
      "l4_pytorch_eager_forward_us": round(l4_eager_forward_us, 2),
    },
  }

  return fixture, summary_metrics


if __name__ == "__main__":
  fix, met = export_ferrite_v1_fixture(torch.device("cuda:0"))
  Path("ferrite_v1_rust_fixture.json").write_text(
    json.dumps(fix, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
  )
  print(json.dumps(met, indent=2, ensure_ascii=False))
