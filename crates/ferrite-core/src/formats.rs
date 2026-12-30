use std::collections::HashMap;
use std::fmt::Write as _;

use safetensors::tensor::{Dtype as SafeDtype, SafeTensors, TensorView};

use crate::error::{FerriteError, FerriteResult};
use crate::fixture::{BurnInt4Fixture, GgufManifest};

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 3;
const GGUF_ALIGNMENT: usize = 32;

const GGUF_VAL_UINT32: u32 = 4;
const GGUF_VAL_FLOAT32: u32 = 6;
const GGUF_VAL_STRING: u32 = 8;

/// Interleaved AWQ 4-bit nibble order inside each `u32` word.
pub const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

/// Zero-dependency RFC-4648 standard Base64 decoder.
pub fn decode_base64(input: &str) -> FerriteResult<Vec<u8>> {
  let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
  let (quads, rem) = clean.as_chunks::<4>();
  if !rem.is_empty() {
    return Err(FerriteError::Format(format!("invalid base64 length {}", clean.len())));
  }

  let val_of = |c: u8| -> FerriteResult<u8> {
    match c {
      b'A'..=b'Z' => Ok(c - b'A'),
      b'a'..=b'z' => Ok(c - b'a' + 26),
      b'0'..=b'9' => Ok(c - b'0' + 52),
      b'+' => Ok(62),
      b'/' => Ok(63),
      _ => Err(FerriteError::Format(format!("invalid base64 byte 0x{c:02x}"))),
    }
  };

  let mut out = Vec::with_capacity(quads.len() * 3);
  for chunk in quads {
    let a = val_of(chunk[0])?;
    let b = val_of(chunk[1])?;
    out.push((a << 2) | (b >> 4));
    if chunk[2] != b'=' {
      let c = val_of(chunk[2])?;
      out.push((b << 4) | (c >> 2));
      if chunk[3] != b'=' {
        let d = val_of(chunk[3])?;
        out.push((c << 6) | d);
      }
    }
  }
  Ok(out)
}

/// Zero-dependency FIPS-180-4 SHA-256 hex digest.
pub fn sha256_hex(data: &[u8]) -> String {
  const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ];
  let mut h: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ];

  let bit_len = (data.len() as u64) * 8;
  let mut msg = data.to_vec();
  msg.push(0x80);
  while (msg.len() % 64) != 56 {
    msg.push(0x00);
  }
  msg.extend_from_slice(&bit_len.to_be_bytes());

  for chunk in msg.as_chunks::<64>().0 {
    let mut w = [0_u32; 64];
    for (i, word_bytes) in chunk.as_chunks::<4>().0.iter().enumerate() {
      w[i] = u32::from_be_bytes(*word_bytes);
    }
    for i in 16..64 {
      let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
      let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
    for i in 0..64 {
      let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
      let ch = (e & f) ^ ((!e) & g);
      let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
      let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
      let maj = (a & b) ^ (a & c) ^ (b & c);
      let temp2 = s0.wrapping_add(maj);

      hh = g;
      g = f;
      f = e;
      e = d.wrapping_add(temp1);
      d = c;
      c = b;
      b = a;
      a = temp1.wrapping_add(temp2);
    }
    for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
      *dst = dst.wrapping_add(add);
    }
  }

  let mut hex = String::with_capacity(64);
  for word in h {
    let _ = write!(hex, "{word:08x}");
  }
  hex
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
  let raw = s.as_bytes();
  buf.extend_from_slice(&(raw.len() as u64).to_le_bytes());
  buf.extend_from_slice(raw);
}

/// Human-readable GGML dtype label for inspection outputs.
pub fn ggml_dtype_name(code: u32) -> &'static str {
  match code {
    0 => "F32",
    1 => "F16",
    8 => "Q8_0",
    12 => "Q4_K",
    _ => "UNKNOWN",
  }
}

/// Assembles a GGUF v3 binary image with reversed `ne[::-1]` dimensions, 32-byte alignment,
/// and strict SHA-256 bit-exact integrity verification.
pub fn build_and_verify_gguf_v3(manifest: &GgufManifest) -> FerriteResult<Vec<u8>> {
  let mut buf = Vec::with_capacity(manifest.total_bytes);
  buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
  buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
  buf.extend_from_slice(&(manifest.tensors.len() as u64).to_le_bytes());
  buf.extend_from_slice(&(manifest.metadata.len() as u64).to_le_bytes());

  for (key, kind, val) in &manifest.metadata {
    push_gguf_str(&mut buf, key);
    match kind.as_str() {
      "u32" => {
        let v = val
          .as_u64()
          .ok_or_else(|| FerriteError::Format("metadata u32 expected integer".to_string()))?
          as u32;
        buf.extend_from_slice(&GGUF_VAL_UINT32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
      }
      "f32" => {
        let v = val
          .as_f64()
          .ok_or_else(|| FerriteError::Format("metadata f32 expected float".to_string()))?
          as f32;
        buf.extend_from_slice(&GGUF_VAL_FLOAT32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
      }
      "string" => {
        let s = val
          .as_str()
          .ok_or_else(|| FerriteError::Format("metadata string expected str".to_string()))?;
        buf.extend_from_slice(&GGUF_VAL_STRING.to_le_bytes());
        push_gguf_str(&mut buf, s);
      }
      other => {
        return Err(FerriteError::Format(format!("unsupported gguf metadata kind: {other}")));
      }
    }
  }

  let mut decoded_blobs = Vec::with_capacity(manifest.tensors.len());
  let mut cur_off: usize = 0;
  for entry in &manifest.tensors {
    let raw = decode_base64(&entry.data_b64)?;
    push_gguf_str(&mut buf, &entry.name);
    buf.extend_from_slice(&(entry.shape.len() as u32).to_le_bytes());
    // GGUF v3 specifies ne[0] as the innermost contiguous dimension, so PyTorch shapes are reversed.
    for &dim_sz in entry.shape.iter().rev() {
      buf.extend_from_slice(&(dim_sz as u64).to_le_bytes());
    }
    buf.extend_from_slice(&entry.ggml_dtype.to_le_bytes());
    buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
    let padded = raw.len().div_ceil(GGUF_ALIGNMENT) * GGUF_ALIGNMENT;
    cur_off += padded;
    decoded_blobs.push(raw);
  }

  let header_padded = buf.len().div_ceil(GGUF_ALIGNMENT) * GGUF_ALIGNMENT;
  buf.resize(header_padded, 0);
  if buf.len() != manifest.tensor_data_offset {
    return Err(FerriteError::Format(format!(
      "GGUF tensor_data_offset mismatch: got {}, expected {}",
      buf.len(),
      manifest.tensor_data_offset
    )));
  }

  for raw in decoded_blobs {
    let rem_pad = raw.len().div_ceil(GGUF_ALIGNMENT) * GGUF_ALIGNMENT - raw.len();
    buf.extend_from_slice(&raw);
    buf.extend(std::iter::repeat_n(0_u8, rem_pad));
  }

  if buf.len() != manifest.total_bytes {
    return Err(FerriteError::Format(format!(
      "GGUF total_bytes mismatch: got {}, expected {}",
      buf.len(),
      manifest.total_bytes
    )));
  }
  let digest = sha256_hex(&buf);
  if digest != manifest.sha256 {
    return Err(FerriteError::Format(format!(
      "GGUF SHA-256 mismatch: got {digest}, expected {}",
      manifest.sha256
    )));
  }
  Ok(buf)
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
  let mut buf = Vec::with_capacity(vals.len() * 4);
  for &v in vals {
    buf.extend_from_slice(&v.to_le_bytes());
  }
  buf
}

/// Serializes AWQ `u32` packed weights and group `scales / zeros` into an in-memory `.safetensors` image.
pub fn pack_int4_to_safetensors_bytes(fix: &BurnInt4Fixture) -> FerriteResult<(Vec<u8>, usize)> {
  let raw_u32_bytes = decode_base64(&fix.packed_u32_le_b64)?;
  let expected_u32_bytes = fix.packed_u32_shape.iter().copied().product::<usize>() * 4;
  if raw_u32_bytes.len() != expected_u32_bytes {
    return Err(FerriteError::Dimension(format!(
      "packed_u32 byte length mismatch: got {}, expected {}",
      raw_u32_bytes.len(),
      expected_u32_bytes
    )));
  }
  let raw_scales = f32_slice_to_le_bytes(&fix.scales);
  let raw_zeros = f32_slice_to_le_bytes(&fix.zeros);

  let views = vec![
    (
      "burn_packed_u32",
      TensorView::new(SafeDtype::U32, fix.packed_u32_shape.clone(), &raw_u32_bytes)?,
    ),
    ("burn_scales", TensorView::new(SafeDtype::F32, fix.scales_shape.clone(), &raw_scales)?),
    ("burn_zeros", TensorView::new(SafeDtype::F32, fix.zeros_shape.clone(), &raw_zeros)?),
  ];

  let mut meta = HashMap::new();
  meta.insert("format".to_string(), "awq-interleaved-u32".to_string());
  meta.insert("engine".to_string(), "ferrite-v1-burn-0.22".to_string());
  let serialized = safetensors::tensor::serialize(views, Some(meta))?;

  let hdr_slice = serialized
    .get(0..8)
    .ok_or_else(|| FerriteError::Format("safetensors buffer shorter than 8-byte header".into()))?;
  let mut len_arr = [0_u8; 8];
  len_arr.copy_from_slice(hdr_slice);
  let header_bytes = u64::from_le_bytes(len_arr) as usize;
  Ok((serialized, header_bytes))
}

/// Reads a `SafeDtype::U32` tensor view into a `Vec<u32>` using compile-time 4-byte chunking.
pub fn read_u32_view(st: &SafeTensors<'_>, name: &str) -> FerriteResult<Vec<u32>> {
  let tv = st.tensor(name)?;
  if tv.dtype() != SafeDtype::U32 {
    return Err(FerriteError::Format(format!("tensor {name} expected U32, got {:?}", tv.dtype())));
  }
  let data = tv.data();
  let (chunks, rem) = data.as_chunks::<4>();
  if !rem.is_empty() {
    return Err(FerriteError::Format(format!("tensor {name} unaligned U32 byte len")));
  }
  let mut out = Vec::with_capacity(chunks.len());
  for chunk in chunks {
    out.push(u32::from_le_bytes(*chunk));
  }
  Ok(out)
}

/// Reads a `SafeDtype::F32` tensor view into a `Vec<f32>` using compile-time 4-byte chunking.
pub fn read_f32_view(st: &SafeTensors<'_>, name: &str) -> FerriteResult<Vec<f32>> {
  let tv = st.tensor(name)?;
  if tv.dtype() != SafeDtype::F32 {
    return Err(FerriteError::Format(format!("tensor {name} expected F32, got {:?}", tv.dtype())));
  }
  let data = tv.data();
  let (chunks, rem) = data.as_chunks::<4>();
  if !rem.is_empty() {
    return Err(FerriteError::Format(format!("tensor {name} unaligned F32 byte len")));
  }
  let mut out = Vec::with_capacity(chunks.len());
  for chunk in chunks {
    out.push(f32::from_le_bytes(*chunk));
  }
  Ok(out)
}

/// Unpacks AWQ `[0, 2, 4, 6, 1, 3, 5, 7]` `u32` words directly into `[k_in, n_out]` layout
/// (zero-transpose match for right-multiply engines such as Burn `nn::Linear`).
pub fn unpack_awq_int4_kn(
  packed_u32: &[u32],
  scales: &[f32],
  zeros: &[f32],
  k_in: usize,
  n_out: usize,
  group_size: usize,
) -> FerriteResult<Vec<f32>> {
  if group_size == 0 || !k_in.is_multiple_of(group_size) || !n_out.is_multiple_of(8) {
    return Err(FerriteError::Dimension(format!(
      "invalid PackedInt4 dimensions: k_in={k_in}, n_out={n_out}, group_size={group_size}"
    )));
  }
  let pack_cols = n_out / 8;
  if packed_u32.len() != k_in * pack_cols {
    return Err(FerriteError::Dimension("packed_u32 element count mismatch".to_string()));
  }
  let n_groups = k_in / group_size;
  if scales.len() != n_groups * n_out || zeros.len() != n_groups * n_out {
    return Err(FerriteError::Dimension("scales/zeros element count mismatch".to_string()));
  }

  let mut w_kn = vec![0.0_f32; k_in * n_out];
  for k in 0..k_in {
    let g = k / group_size;
    let scale_row = &scales[g * n_out..(g + 1) * n_out];
    let zero_row = &zeros[g * n_out..(g + 1) * n_out];
    for pc in 0..pack_cols {
      let word = packed_u32[k * pack_cols + pc];
      for (slot, &logical_sub) in AWQ_ORDER.iter().enumerate() {
        let q_u4 = ((word >> (slot * 4)) & 0xF) as f32;
        let col = pc * 8 + logical_sub;
        w_kn[k * n_out + col] = (q_u4 - zero_row[col]) * scale_row[col];
      }
    }
  }
  Ok(w_kn)
}
