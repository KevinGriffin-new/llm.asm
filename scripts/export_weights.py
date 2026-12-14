#!/usr/bin/env python3
"""
Export a Qwen3 dense model (Qwen3-0.6B, -1.7B, -4B with tied embeddings;
Qwen3-8B with an untied lm_head; BF16, F16 or F32 safetensors +
tokenizer.json) into a compact, 64-byte aligned, directly mmap-able .asmbin
file for asm-llm.

Input: --model-dir with config.json, tokenizer.json and either one
model.safetensors or shards model-0000N-of-0000M.safetensors (the
model.safetensors.index.json next to them is used when present). Tensors are
read and quantized a block of rows at a time, so peak RAM stays well under
1 GB even for Qwen3-4B. Models the format cannot hold (other architectures;
shapes outside the engines' limits) are refused with an error and exit
status 2. The output is written to a temporary file next to --out and renamed
over it only after the whole export succeeded, so a failed export leaves an
existing --out file as it was.

Weight format: Per-row split Q8_0 (block size = 32, symmetric int8 in [-127, 127]):
  Each row of K elements (K multiple of 32) is stored as:
    - v2 (--scale-dtype fp16, default): [K int8 weights][K/32 * 2B fp16 scales]
      row stride K + K/16: Qwen3-0.6B {1024, 2048, 3072} -> {1088, 2176, 3264} B,
      Qwen3-4B {2560, 4096, 9728} -> {2720, 4352, 10336} B.
    - v1 (--scale-dtype fp32):          [K int8 weights][K/32 * 4B fp32 scales]
      row stride K + K/8: Qwen3-0.6B -> {1152, 2304, 3456} B.
  Rows follow each other without padding, so a row starts on a 64-byte
  boundary only when its stride is a multiple of 64 (true for 0.6B and 1.7B,
  not for Qwen3-4B v2: 2720 and 10336 are multiples of 32 only). The kernels
  use unaligned loads for weights. Each matrix starts 64-byte aligned.

Q4_0 (--quant q4_0, .asmbin v4, FP16 scales only): 32-weight blocks, 4-bit codes
c in [0, 15], w = (c - 8) * d. Each row of K elements (K multiple of 64) is
[K/2 packed bytes][K/32 * 2B fp16 scales] (stride 9*K/16). The packed bytes
come in 64-weight groups of 32 bytes: byte j of group g holds weight 64g+j in
its low nibble and weight 64g+32+j in its high nibble. Offset 112 is reserved
for HDR_OFF_LM_HEAD (uint64, 0 = tied). The per-projection Q4 mask is a u32 at
offset 120 (bit i: q,k,v,o,gate,up,down); bytes 124..127 are reserved.
FLAG_Q4_LAYERS (8) / FLAG_Q4_EMBED (16) / FLAG_Q4K (32) / FLAG_Q4K_HEAD (128:
--head-quant q4_k, a separate Q4_K [vocab, dim] LM head at off_lm_head, after the
final norm; set together with FLAG_TIED_EMB for tied models, whose Q8_0
embedding stays the input lookup). v3 is reserved for
Qwen3.5 hybrid and is not written. Norms stay FP32. Tensors still stream a
block of rows at a time, including when an importance matrix is used.

Header (128 bytes): u32 dimensions, u64 section offsets, layer stride and file
size, so files larger than 4 GiB (Qwen3-4B: ~4.28 GB) need no format change.
Offset 112 holds the u64 offset of the untied lm_head (Q8_0 [vocab, dim],
written after the final norm), or 0 when the LM head is tied to
embed_tokens (FLAG_TIED_EMB). Offset 120 is reserved (Q4, .asmbin v4).

Qwen3.5 (hybrid Gated DeltaNet + gated full attention, e.g. Qwen3.5-2B) is
detected from config.json and written as v3 (needs the kernel built with
MODEL_ARCH=qwen35). With --quant q4_0 (and optionally --q8-keep) its W_proj
(qkv), W_out (o), W_gateup and W_down slots are written Q4_0, still as v3:
flags2 FLAG2_EXT_QUANT (4) plus the per-slot weight types in the descriptor.

Usage:
  Qwen3-0.6B  -> v2 (FP16 scales, default) or v1 (--scale-dtype fp32); the original uniform-layer layout.
  Qwen3.5-2B, Qwen3.8-27B -> v3, auto-detected from config.json (needs the kernel built with MODEL_ARCH=qwen35).
  python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin
  python3 scripts/export_weights.py --model-dir models/qwen3.5-2b-bf16 --out models/qwen35-2b-q8_0-v3.asmbin

Format v3 (Qwen3.5 only, see scripts/ASMBIN_V3.md): 256-byte header + per-layer descriptor table (layer type +
16 absolute u64 tensor offsets per layer, see scripts/ASMBIN_V3.md). The kernel finds every layer tensor
through the table; layers no longer need a uniform stride. v1/v2: 128-byte header, uniform layer stride.

v3 is written for "qwen35" (Qwen3.5 hybrid: Gated DeltaNet + gated full attention, e.g. 2B). Full byte-level spec:
scripts/ASMBIN_V3.md. Every tensor start is 64-byte aligned. Descriptor slot table
(slot i = u64 absolute file offset at DESC_OFFS + 8*i; unused slots are 0):

  slot | all types         | type 0 FULL_ATTN                          | type 1 LINEAR_ATTN (DeltaNet, qwen35 only)
  -----+-------------------+-------------------------------------------+-------------------------------------------
   0   | in_norm  f32[dim] |                                           |
   1   | post_norm f32[dim]|                                           |
   2   | W_proj Q8         | rows [q | k | v] (qwen3: 4096 rows);       | rows [qkv(6144) | z(2048)] = 8192 rows
       |                   | qwen35: [q 2048 | k 512 | v 512 | gate 2048] |   (q|k|v each head-major [16][128])
       |                   | = 5120 rows (gate de-interleaved from HF)  |
   3   | W_out Q8          | o_proj [dim, n_heads*head_dim]            | out_proj [2048, 2048]
   4   | W_gateup Q8       | rows [gate_proj | up_proj] (2*hidden rows), identical for every type
   5   | W_down Q8         | down_proj [dim, hidden]
   6   |                   | q_norm f32[head_dim] (qwen35: 1+w baked)  | conv_w f32 TAP-MAJOR [4][6144] (tap 3 = current token)
   7   |                   | k_norm f32[head_dim] (qwen35: 1+w baked)  | negExpA f32[16] = -exp(A_log)
   8   |                   |                                           | dt_bias f32[16]
   9   |                   |                                           | gnorm_w f32[128] (plain w, NOT 1+w)
   10  |                   |                                           | W_b f32 [16][2048] row-major (beta input, NOT quantized)
   11  |                   |                                           | W_a f32 [16][2048] row-major (decay input, NOT quantized)
  12-15 reserved (0)
  Layer types: 0 = full attention (Qwen3 plain, or Qwen3.5 output-gate + partial rotary, selected by flags2/rot_dim),
               1 = Gated DeltaNet. Header field layer_type_mask, bit l, = 1 -> layer l is type 1.
  Tokenizer ids needed by the asm are stored in header fields at 176.. (zero = legacy Qwen3 constants).
"""

import argparse
from contextlib import closing
import glob
import json
import os
import struct
import sys
import time
import numpy as np

from atomic_output import atomic_output

MAGIC = b"ASML"
Q4_SEARCH_T = (-8.0, -8.5, -8.25, -7.75, -7.5, -7.25, -7.0, 7.0, 7.25, 7.5, 6.75)
Q4_SEARCH_T_WIDE = tuple(-8.0 + 0.1 * k for k in range(-9, 10)) + (7.0, 7.25, 7.5, 6.75)
VERSION_V1 = 1
VERSION_V2 = 2
VERSION_V3 = 3
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG2_ATTN_OUT_GATE = 1
FLAG2_NORMS_1PW_BAKED = 2
FLAG2_EXT_QUANT = 4  # v3: the descriptor's u32 after the type holds the weight type of slots 2..5
LAYER_TYPE_FULL_ATTN = 0
LAYER_TYPE_LINEAR_ATTN = 1
FLAG_Q4_LAYERS = 8
FLAG_Q4_EMBED = 16
FLAG_Q4K = 32  # Q4 layer projections use Q4_K; embedding Q4 is always Q4_0
FLAG_Q4K_HEAD = 128  # off_lm_head holds a separate Q4_K LM head (embedding stays Q8_0)
VERSION_V4 = 4
HEADER_SIZE = 128
HEADER_SIZE_V3 = 256
DESC_STRIDE = 136  # u32 type, u32 qtypes (2 bits at bit 2*slot: 0 Q8_0, 1 Q4_0), 16 x u64 absolute file offsets
N_DESC_SLOTS = 16
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288 slots for 151,387 merges (load factor ~0.289)
HT_MASK = HT_SIZE - 1
# Bound linear probing even below capacity. Stock Qwen3 needs at most 13 probes.
MAX_MERGE_PROBES = 128
FIB_MULT = 0x9E3779B97F4A7C15


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Checkpoint:
    """Tensors of a Hugging Face checkpoint: one model.safetensors, or shards
    (model-0000N-of-0000M.safetensors, listed by model.safetensors.index.json
    when it exists). Every tensor is located through its shard's own header;
    nothing is loaded until it is read, and reads go row range by row range."""

    def __init__(self, model_dir: str):
        single = os.path.join(model_dir, "model.safetensors")
        index = os.path.join(model_dir, "model.safetensors.index.json")
        weight_map = None
        if os.path.isfile(single):
            files = [single]
        elif os.path.isfile(index):
            try:
                with open(index, "r") as f:
                    weight_map = json.load(f)["weight_map"]
            except (ValueError, KeyError, TypeError):
                raise ExportError(f"{index}: not a JSON object with a weight_map")
            if not isinstance(weight_map, dict):
                raise ExportError(f"{index}: weight_map is not an object")
            for name, shard in weight_map.items():
                if not is_plain_file_name(shard):
                    raise ExportError(f"{index}: {name} is listed in {shard!r}, which is not a plain file name "
                                      f"in the checkpoint directory")
            files = [os.path.join(model_dir, n) for n in sorted(set(weight_map.values()))]
        else:
            files = sorted(glob.glob(os.path.join(model_dir, "model-*-of-*.safetensors")))
        if not files:
            raise ExportError(f"{model_dir}: no model.safetensors, model.safetensors.index.json "
                              f"or model-*-of-*.safetensors")
        self.files = files
        self.tensors = {}  # name -> (path, dtype, shape, absolute start, absolute end)
        for path in files:
            if not os.path.isfile(path):
                raise ExportError(f"missing shard {path}")
            size = os.path.getsize(path)
            with open(path, "rb") as f:
                raw = f.read(8)
                hdr_len = struct.unpack("<Q", raw)[0] if len(raw) == 8 else size
                if hdr_len > size - 8:
                    raise ExportError(f"{path}: safetensors header runs past the end of the file")
                try:
                    hdr = json.loads(f.read(hdr_len))
                except ValueError:
                    hdr = None
            if not isinstance(hdr, dict):
                raise ExportError(f"{path}: safetensors header is not a JSON object")
            base = 8 + hdr_len
            data_size = size - base
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                if name in self.tensors:
                    raise ExportError(f"tensor {name} is in both {self.tensors[name][0]} and {path}")
                try:
                    dtype, shape, (start, end) = meta["dtype"], tuple(meta["shape"]), meta["data_offsets"]
                except (KeyError, TypeError, ValueError):
                    raise ExportError(f"{path}: tensor {name} has no dtype, shape and data_offsets [start, end]")
                if not all(type(v) is int and v >= 0 for v in shape + (start, end)):
                    raise ExportError(f"{path}: tensor {name} has a shape or data offset that is not a "
                                      f"non-negative integer")
                if start > end:
                    raise ExportError(f"{path}: tensor {name} starts at {start}, after its end {end}")
                if end > data_size:
                    raise ExportError(f"{path}: tensor {name} runs past the end of the file (truncated shard?)")
                self.tensors[name] = (path, dtype, shape, base + start, base + end)
        if weight_map is not None:
            for name, shard in weight_map.items():
                t = self.tensors.get(name)
                if t is None or os.path.basename(t[0]) != shard:
                    raise ExportError(f"{index}: {name} is listed in {shard} but not found there")
        self._fh = {}

    def __contains__(self, name):
        return name in self.tensors

    def shape(self, name):
        return self._get(name)[2]

    def _get(self, name):
        t = self.tensors.get(name)
        if t is None:
            raise ExportError(f"tensor {name} not found in the checkpoint")
        return t

    def _file(self, path):
        f = self._fh.get(path)
        if f is None:
            f = self._fh[path] = open(path, "rb")
        return f

    def read_rows_f32(self, name: str, r0: int, r1: int) -> np.ndarray:
        """Rows [r0, r1) of a tensor (axis 0) as float32; 1-D tensors: elements."""
        path, dtype, shape, start, end = self._get(name)
        if dtype not in ("BF16", "F32", "F16"):
            raise ExportError(f"Unsupported dtype {dtype} for tensor {name}")
        esize = 4 if dtype == "F32" else 2
        row = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
        if (end - start) != row * shape[0] * esize:
            raise ExportError(f"tensor {name}: data size does not match shape {shape} {dtype}")
        f = self._file(path)
        f.seek(start + r0 * row * esize)
        raw = f.read((r1 - r0) * row * esize)
        out_shape = (r1 - r0,) + tuple(shape[1:])
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return f32.reshape(out_shape)
        elif dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(out_shape).copy()
        else:
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(out_shape)

    def read_f32(self, name: str) -> np.ndarray:
        return self.read_rows_f32(name, 0, self.shape(name)[0])

    def close(self):
        for f in self._fh.values():
            f.close()
        self._fh = {}


class ExportError(Exception):
    pass


def is_plain_file_name(name) -> bool:
    """True for a file name without any directory part: no separators (of
    either OS), not empty, not "." or ".."."""
    return (isinstance(name, str) and name not in ("", ".", "..")
            and not any(ch in name for ch in ("/", "\\", "\0"))
            and name == os.path.basename(name))


def quantize_matrix_q8_0_row_split(w: np.ndarray, scale_dtype: str = "fp16") -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 bytes."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)  # [M, nb]
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
        scale_bytes_per_block = 2
    elif scale_dtype == "fp32":
        inv_scale = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
        scale_bytes_per_block = 4
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")
    q_flat = q.reshape(M, K)  # [M, K] int8
    # Pack each row contiguously: [K int8][nb*scale_bytes_per_block scale bytes]
    row_packed = np.concatenate([q_flat.view(np.uint8), s_bytes], axis=1)
    assert row_packed.shape == (M, K + nb * scale_bytes_per_block)
    return row_packed.tobytes()


Q4_SEARCH_T = (-8.0, -8.5, -8.25, -7.75, -7.5, -7.25, -7.0, 7.0, 7.25, 7.5, 6.75)
Q4_SEARCH_T_WIDE = tuple(-8.0 + 0.1 * k for k in range(-9, 10)) + (7.0, 7.25, 7.5, 6.75)


def _quantize_q4_0_rows(w: np.ndarray, search: str, imp=None) -> bytes:
    M, K = w.shape
    nb = K // 32
    x = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    idx = np.argmax(np.abs(x), axis=2)[:, :, None]
    m = np.take_along_axis(x, idx, axis=2)  # signed max-abs value per block [M, nb, 1]
    safe_m = np.where(m == 0.0, np.float32(1.0), m)
    if imp is not None:
        # llama.cpp-style importance weights: imatrix[j] * sqrt(sigma2 + x^2)
        sigma2 = np.mean(x * x, axis=(1, 2), keepdims=True)
        wts = imp.reshape(1, nb, 32).astype(np.float32) * np.sqrt(sigma2 + x * x)
        ts = Q4_SEARCH_T_WIDE
    else:
        wts = None
        ts = (-8.0,) if search == "none" else Q4_SEARCH_T
    best_d = None
    best_score = None
    for t in ts:
        q = np.clip(np.rint(x * (np.float32(t) / safe_m)), -8, 7)
        wq = q if wts is None else wts * q
        sxq = np.sum(x * wq, axis=2)
        sqq = np.sum(q * wq, axis=2)
        if search == "none" and wts is None:
            d = (m[:, :, 0] / np.float32(t)).astype(np.float32)
            score = np.zeros_like(d)
        else:
            d = np.where(sqq > 0, sxq / np.where(sqq > 0, sqq, 1.0), 0.0).astype(np.float32)
            score = np.where(sqq > 0, sxq * sxq / np.where(sqq > 0, sqq, 1.0), 0.0)
        if best_d is None:
            best_d, best_score = d, score
        else:
            better = score > best_score
            best_d = np.where(better, d, best_d)
            best_score = np.where(better, score, best_score)
    d16 = np.where(m[:, :, 0] == 0.0, 0.0, best_d).astype(np.float16)
    d_eff = d16.astype(np.float32)
    inv = np.where(d_eff != 0.0, np.float32(1.0) / np.where(d_eff == 0.0, 1.0, d_eff), 0.0).astype(np.float32)
    q = np.clip(np.rint(x * inv[:, :, None]), -8, 7).astype(np.int16)
    c = (q + 8).astype(np.uint8).reshape(M, K // 64, 2, 32)
    packed = (c[:, :, 0, :] | (c[:, :, 1, :] << 4)).astype(np.uint8).reshape(M, K // 2)
    s_bytes = d16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    return np.concatenate([packed, s_bytes], axis=1).tobytes()

def quantize_matrix_q4_0_row_split(w: np.ndarray, search: str = "rmse", imp=None) -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q4_0 bytes (see module doc).
    imp: optional [K] importance (mean x^2 of the input channel, from make_imatrix.py)."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 64 == 0, f"K={K} must be a multiple of 64 for Q4_0"
    if imp is not None:
        assert imp.shape == (K,), f"imatrix shape {imp.shape} != ({K},)"
        imp = np.maximum(imp.astype(np.float32), np.float32(1e-10))
    rows = max(1, CHUNK_ELEMS // K)
    out = b"".join(_quantize_q4_0_rows(w[r : r + rows], search, imp) for r in range(0, M, rows))
    assert len(out) == M * (K // 2 + K // 16)
    return out

def dequantize_q4_0_rows(buf: bytes, M: int, K: int) -> np.ndarray:
    """Reference decoder for Q4_0 row-split bytes -> [M, K] float32."""
    a = np.frombuffer(buf, dtype=np.uint8).reshape(M, K // 2 + K // 16)
    packed = a[:, : K // 2].reshape(M, K // 64, 32)
    d = a[:, K // 2 :].copy().view("<f2").astype(np.float32).reshape(M, K // 32)
    lo = (packed & 0x0F).astype(np.int8) - 8
    hi = (packed >> 4).astype(np.int8) - 8
    q = np.stack([lo, hi], axis=2).reshape(M, K // 32, 32).astype(np.float32)
    return (q * d[:, :, None]).reshape(M, K)

def tokenizer_ids(tok_json_path: str, tok_cfg_path: str) -> dict:
    """Special/chat token ids for the v3 header (qwen35 only) + argmax limit (= number of real token ids)."""
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    vocab = tj["model"]["vocab"]
    added = {a["content"]: a["id"] for a in tj.get("added_tokens", [])}
    ids = {k: added[v] for k, v in (("endoftext", "<|endoftext|>"), ("im_start", "<|im_start|>"),
                                    ("im_end", "<|im_end|>"), ("think_start", "<think>"), ("think_end", "</think>"))}
    ids.update(user=vocab["user"], assistant=vocab["assistant"], nl=vocab["\u010a"], nl2=vocab["\u010a\u010a"])
    top = max(max(vocab.values()), max(added.values()))
    if os.path.exists(tok_cfg_path):  # tokenizer_config.json declares 7 more special ids (audio/tts) past tokenizer.json
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            top = max([top] + [int(k) for k in json.load(f).get("added_tokens_decoder", {})])
    ids["argmax_limit"] = top + 1
    return ids


def build_tokenizer_blob(tok_json_path: str, vocab_size: int, tok_cfg_path: str = "") -> bytes:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if tid < vocab_size:
            tok_raw[tid] = bytes(u2b[ch] for ch in piece)
    for at in added_tokens:
        tid = at["id"]
        if tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")
    if tok_cfg_path and os.path.exists(tok_cfg_path):  # extra specials only in tokenizer_config.json (never overrides)
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            for k, v in json.load(f).get("added_tokens_decoder", {}).items():
                if int(k) < vocab_size and not tok_raw[int(k)]:
                    tok_raw[int(k)] = v["content"].encode("utf-8")

    return pack_tokenizer_blob(vocab, merges, tok_raw)


def pack_tokenizer_blob(vocab, merges, tok_raw) -> bytes:
    """Pack byte-alphabet vocabulary, ranked merges, and decoded pieces for .asmbin."""
    if len(merges) >= HT_SIZE:
        raise ExportError(f"tokenizer has {len(merges)} merges; table must have an empty slot")

    # 1. byte_to_tok[256]
    b2u = bytes_to_unicode()
    try:
        byte_to_tok = np.array([vocab[b2u[b]] for b in range(256)], dtype="<u4")
    except KeyError as e:
        raise ExportError(f"tokenizer is missing byte symbol {e.args[0]!r}") from e

    # 2. Raw decoded UTF-8 byte strings in token ID order
    vocab_size = len(tok_raw)
    tok_offsets = np.zeros(vocab_size + 1, dtype="<u4")
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # 3. Pre-built Fibonacci-hashed open-addressing merge table
    # Entry layout (16 bytes): <Q key, <I merged_id, <I rank (0xFFFFFFFF = empty)
    ht_keys = np.zeros(HT_SIZE, dtype=np.uint64)
    ht_merged = np.zeros(HT_SIZE, dtype=np.uint32)
    ht_rank = np.full(HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)

    max_probe = 0
    total_probes = 0
    for rank, m in enumerate(merges):
        pair = m.split(" ") if isinstance(m, str) else m
        if len(pair) != 2 or not all(pair):
            raise ExportError(f"tokenizer merge {rank}: expected two nonempty pieces")
        a, b = pair
        try:
            ia, ib, ic = vocab[a], vocab[b], vocab[a + b]
        except KeyError as e:
            raise ExportError(f"tokenizer merge {rank}: unknown piece {e.args[0]!r}") from e
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            if ht_keys[slot] == key:
                raise ExportError(f"tokenizer merge {rank}: duplicate pair {m!r}")
            if probes == MAX_MERGE_PROBES:
                raise ExportError(f"tokenizer merge {rank}: merge table probe limit ({MAX_MERGE_PROBES}) exceeded")
            slot = (slot + 1) & HT_MASK
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        if probes > max_probe:
            max_probe = probes

    print(
        f"Tokenizer: {len(merges)} merges in {HT_SIZE} slots "
        f"(load={len(merges)/HT_SIZE:.3f}, avg_probe={total_probes/max(1, len(merges)):.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B"
    )

    # Pack structured array for merge table
    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(HT_SIZE, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    # Lay out sub-sections inside tokenizer blob (all 64-byte aligned relative to blob start)
    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


# Engine limits
MAX_K = 16384            # Q8_MAX_K: longest matrix row (dim, hidden_dim, n_heads*head_dim)
MAX_K_V3 = 32768         # the qwen35 kernel's limit (MODEL_MAX_K with -DQWEN35), .asmbin v3 only
MAX_LAYERS = 255
TOK_THINK_END = 151668   # highest special token id the engines hardcode
CHUNK_ELEMS = 1 << 23    # elements quantized per step (bounds peak RAM)
Q4K_CHUNK_ELEMS = 1 << 18  # the Q4_K scale search holds several arrays per weight


def read_config(model_dir: str) -> dict:
    """config.json -> the fields the .asmbin header needs. Refuses models the
    format or the engines cannot represent instead of writing a wrong file."""
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    name = os.path.basename(os.path.normpath(model_dir))

    def refuse(why):
        raise ExportError(f"{name}: {why}")

    arch = cfg.get("architectures") or ["Qwen3ForCausalLM"]
    if cfg.get("model_type", "qwen3") != "qwen3" or "Qwen3ForCausalLM" not in arch:
        refuse(f"not a Qwen3 dense text model (model_type={cfg.get('model_type')!r}, "
               f"architectures={arch}); only Qwen3ForCausalLM is supported")
    if cfg.get("hidden_act", "silu") != "silu":
        refuse(f"hidden_act {cfg.get('hidden_act')!r} is not silu")
    if cfg.get("attention_bias", False):
        refuse("attention_bias is true; the engines have no attention biases")
    if cfg.get("rope_scaling"):
        refuse(f"rope_scaling {cfg.get('rope_scaling')!r} is set; the engines implement plain RoPE only")
    if cfg.get("use_sliding_window", False):
        refuse("use_sliding_window is true; the engines implement full attention only")

    c = dict(
        dim=int(cfg["hidden_size"]),
        hidden_dim=int(cfg["intermediate_size"]),
        n_layers=int(cfg["num_hidden_layers"]),
        n_heads=int(cfg["num_attention_heads"]),
        n_kv_heads=int(cfg["num_key_value_heads"]),
        vocab_size=int(cfg["vocab_size"]),
        rms_norm_eps=float(cfg["rms_norm_eps"]),
        rope_theta=float(cfg["rope_theta"]),
        tied=bool(cfg.get("tie_word_embeddings", True)),
    )
    if c["n_heads"] <= 0:
        refuse(f"num_attention_heads is {c['n_heads']}")
    head_dim = cfg.get("head_dim")
    c["head_dim"] = int(c["dim"] // c["n_heads"] if head_dim is None else head_dim)
    if min(c["dim"], c["hidden_dim"], c["n_layers"], c["n_heads"], c["n_kv_heads"], c["head_dim"]) <= 0:
        refuse("a dimension in config.json is zero")
    if c["dim"] % 32 or c["hidden_dim"] % 32 or c["head_dim"] % 32:
        refuse("hidden_size, intermediate_size and head_dim must be multiples of 32 (Q8_0 blocks)")
    if c["n_heads"] % c["n_kv_heads"]:
        refuse("num_attention_heads must be a multiple of num_key_value_heads")
    if max(c["dim"], c["hidden_dim"], c["n_heads"] * c["head_dim"]) > MAX_K:
        refuse(f"a matrix row is longer than {MAX_K} values, the engines' limit")
    if c["n_layers"] > MAX_LAYERS:
        refuse(f"more than {MAX_LAYERS} layers")
    if c["vocab_size"] <= TOK_THINK_END:
        refuse(f"vocab_size {c['vocab_size']} does not hold the Qwen3 special tokens (up to id {TOK_THINK_END})")
    return c


def qwen3_projection_shapes(c: dict):
    """Return the seven Qwen3 dense projection tensors in on-disk/kernel order.

    Each entry is (checkpoint suffix, expected [rows, columns], Q4 mask bit,
    imatrix group). Keeping this geometry in one function lets compact tests
    cover large models such as Qwen3-8B without fabricating multi-gigabyte
    safetensors checkpoints.
    """
    dim, hidden_dim = c["dim"], c["hidden_dim"]
    q_dim = c["n_heads"] * c["head_dim"]
    kv_dim = c["n_kv_heads"] * c["head_dim"]
    return (
        ("self_attn.q_proj.weight", (q_dim, dim), 0, "qkv"),
        ("self_attn.k_proj.weight", (kv_dim, dim), 1, "qkv"),
        ("self_attn.v_proj.weight", (kv_dim, dim), 2, "qkv"),
        ("self_attn.o_proj.weight", (dim, q_dim), 3, "o"),
        ("mlp.gate_proj.weight", (hidden_dim, dim), 4, "gate_up"),
        ("mlp.up_proj.weight", (hidden_dim, dim), 5, "gate_up"),
        ("mlp.down_proj.weight", (dim, hidden_dim), 6, "down"),
    )


def write_q8_matrix(out, ck: Checkpoint, name: str, expected_shape, scale_dtype: str, tied_check=None):
    """Quantize a [M, K] tensor to per-row split Q8_0 and write it, a block of
    rows at a time. Rows are independent, so the bytes equal quantizing the
    whole matrix at once. tied_check: name of a tensor that must be equal."""
    shape = ck.shape(name)
    if shape != tuple(expected_shape):
        raise ExportError(f"{name}: got {shape}, expected {tuple(expected_shape)}")
    M, K = shape
    step = max(1, CHUNK_ELEMS // K)
    max_diff = 0.0
    for r0 in range(0, M, step):
        r1 = min(M, r0 + step)
        w = ck.read_rows_f32(name, r0, r1)
        if tied_check is not None:
            max_diff = max(max_diff, float(np.max(np.abs(w - ck.read_rows_f32(tied_check, r0, r1)))))
        out.write(quantize_matrix_q8_0_row_split(w, scale_dtype=scale_dtype))
        del w
    return max_diff


def _qkx_search(x, wts, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20):
    """Vectorized llama.cpp make_qkx2_quants: per 32-block (scale>=0, minv>=0) for
    w ~= scale*q - minv, q in [0, nmax], minimizing the weighted squared error."""
    xmin = np.minimum(np.min(x, axis=-1, keepdims=True), 0.0)
    xmax = np.max(x, axis=-1, keepdims=True)
    rng = np.where(xmax - xmin > 0, xmax - xmin, 1.0)
    centered = x - xmin
    wx = wts * x
    sw = np.sum(wts, axis=-1, keepdims=True)
    sx = np.sum(wx, axis=-1, keepdims=True)
    best_s = (rng / nmax)
    best_m = xmin
    q = np.clip(np.rint(centered * (nmax / rng)), 0, nmax)
    best_err = np.sum(wts * (best_s * q + best_m - x) ** 2, axis=-1, keepdims=True)
    for k in range(nstep + 1):
        iscale = (rmin + rdelta * k + nmax) / rng
        l = np.clip(np.rint(iscale * centered), 0, nmax)
        wl = wts * l
        sl = np.sum(wl, axis=-1, keepdims=True)
        sl2 = np.sum(wl * l, axis=-1, keepdims=True)
        sxl = np.sum(wx * l, axis=-1, keepdims=True)
        D = sw * sl2 - sl * sl
        ok = D > 0
        Ds = np.where(ok, D, 1.0)
        s = (sw * sxl - sx * sl) / Ds
        m = (sl2 * sx - sl * sxl) / Ds
        pos = m > 0
        s = np.where(pos, sxl / np.where(sl2 > 0, sl2, 1.0), s)
        m = np.where(pos, 0.0, m)
        err = np.sum(wts * (s * l + m - x) ** 2, axis=-1, keepdims=True)
        better = ok & (err < best_err)
        best_s = np.where(better, s, best_s)
        best_m = np.where(better, m, best_m)
        best_err = np.where(better, err, best_err)
    return np.maximum(best_s[..., 0], 0.0), np.maximum(-best_m[..., 0], 0.0)

def _quantize_q4k_rows(w: np.ndarray, imp=None) -> bytes:
    M, K = w.shape
    nsb = K // 256
    x = w.reshape(M, nsb, 8, 32).astype(np.float32, copy=False)
    if imp is not None:
        sigma2 = np.mean(x * x, axis=(1, 2, 3), keepdims=True)
        wts = imp.reshape(1, nsb, 8, 32).astype(np.float32) * np.sqrt(sigma2 + x * x)
    else:
        av = np.sqrt(np.mean(x * x, axis=-1, keepdims=True))
        wts = av + np.abs(x)
    sc, mn = _qkx_search(x, wts)                       # [M, nsb, 8]
    d = (np.max(sc, axis=-1) / 63.0).astype(np.float16)    # [M, nsb]
    dm = (np.max(mn, axis=-1) / 63.0).astype(np.float16)
    df, dmf = d.astype(np.float32)[..., None], dm.astype(np.float32)[..., None]
    scq = np.clip(np.rint(sc / np.where(df > 0, df, 1.0)), 0, 63).astype(np.uint32)
    mnq = np.clip(np.rint(mn / np.where(dmf > 0, dmf, 1.0)), 0, 63).astype(np.uint32)
    s_eff = (df * scq)[..., None]                      # [M, nsb, 8, 1]
    m_eff = (dmf * mnq)[..., None]
    q = np.clip(np.rint((x + m_eff) / np.where(s_eff > 0, s_eff, 1.0)), 0, 15)
    q = np.where(s_eff > 0, q, 0).astype(np.uint8).reshape(M, K // 64, 2, 32)
    packed = (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).astype(np.uint8).reshape(M, K // 2)
    hdr = np.zeros((M, nsb, 16), dtype=np.uint8)
    hdr[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 2:4] = dm.astype("<f2").view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 4:12] = ((scq & 15) | ((mnq & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hi = np.sum(((scq >> 4) & 3) << sh, axis=-1) + np.sum(((mnq >> 4) & 3) << (sh + 16), axis=-1)
    hdr[:, :, 12:16] = hi.astype("<u4").view(np.uint8).reshape(M, nsb, 4)
    return np.concatenate([packed, hdr.reshape(M, nsb * 16)], axis=1).tobytes()

def quantize_matrix_q4k_row_split(w: np.ndarray, imp=None) -> bytes:
    """Quantize [M, K] float32 into per-row split Q4_K (asm layout, see above)."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 256 == 0, f"K={K} must be a multiple of 256 for Q4_K"
    if imp is not None:
        assert imp.shape == (K,), f"imatrix shape {imp.shape} != ({K},)"
        imp = np.maximum(imp.astype(np.float32), np.float32(1e-10))
    rows = max(1, Q4K_CHUNK_ELEMS // K)
    out = b"".join(_quantize_q4k_rows(w[r : r + rows], imp) for r in range(0, M, rows))
    assert len(out) == M * (K // 2 + K // 16)
    return out

def dequantize_q4k_rows(buf: bytes, M: int, K: int) -> np.ndarray:
    """Reference decoder for Q4_K (asm layout) row-split bytes -> [M, K] float32."""
    nsb = K // 256
    a = np.frombuffer(buf, dtype=np.uint8).reshape(M, K // 2 + K // 16)
    packed = a[:, : K // 2].reshape(M, K // 64, 32)
    lo = packed & 0x0F
    hi = packed >> 4
    q = np.stack([lo, hi], axis=2).reshape(M, nsb, 8, 32).astype(np.float32)
    h = a[:, K // 2 :].reshape(M, nsb, 16)
    d = h[:, :, 0:2].copy().view("<f2").astype(np.float32)          # [M, nsb, 1]
    dm = h[:, :, 2:4].copy().view("<f2").astype(np.float32)
    b = h[:, :, 4:12].astype(np.uint32)
    hb = h[:, :, 12:16].copy().view("<u4").astype(np.uint32)        # [M, nsb, 1]
    sh = np.arange(8, dtype=np.uint32) * 2
    sc = (b & 15) | (((hb >> sh) & 3) << 4)
    mn = (b >> 4) | (((hb >> (sh + 16)) & 3) << 4)
    s_eff = (d * sc)[..., None]
    m_eff = (dm * mn)[..., None]
    return (q * s_eff - m_eff).reshape(M, K)

def q4_row_stride(k: int) -> int:
    """Q4_0 / Q4_K row bytes: packed nibbles + fp16 scales. K must be a multiple of 64."""
    return (k >> 1) + (k >> 4)


def write_q4_0_matrix(out, ck, name: str, expected_shape, search: str = "rmse", imp=None, tied_check=None):
    """Quantize a [M, K] tensor to per-row split Q4_0 and write it, a block of
    rows at a time. imp is an optional [K] importance vector (not a [M, K]
    matrix), so it does not change peak activation RAM."""
    shape = ck.shape(name)
    if shape != tuple(expected_shape):
        raise ExportError(f"{name}: got {shape}, expected {tuple(expected_shape)}")
    M, K = shape
    if K % 64:
        raise ExportError(f"{name}: K={K} is not a multiple of 64 (Q4_0 block pair)")
    if imp is not None and getattr(imp, "shape", None) != (K,):
        raise ExportError(f"{name}: imatrix shape {getattr(imp, 'shape', None)} != ({K},)")
    step = max(1, CHUNK_ELEMS // K)
    max_diff = 0.0
    for r0 in range(0, M, step):
        r1 = min(M, r0 + step)
        w = ck.read_rows_f32(name, r0, r1)
        if tied_check is not None:
            max_diff = max(max_diff, float(np.max(np.abs(w - ck.read_rows_f32(tied_check, r0, r1)))))
        out.write(quantize_matrix_q4_0_row_split(w, search=search, imp=imp))
        del w
    return max_diff



def write_q4k_matrix(out, ck, name: str, expected_shape, imp=None, tied_check=None):
    """Quantize a [M, K] tensor to per-row split Q4_K and write it, a block of
    rows at a time. imp is an optional [K] importance vector."""
    shape = ck.shape(name)
    if shape != tuple(expected_shape):
        raise ExportError(f"{name}: got {shape}, expected {tuple(expected_shape)}")
    M, K = shape
    if K % 256:
        raise ExportError(f"{name}: K={K} is not a multiple of 256 (Q4_K super-block)")
    if imp is not None and getattr(imp, "shape", None) != (K,):
        raise ExportError(f"{name}: imatrix shape {getattr(imp, 'shape', None)} != ({K},)")
    step = max(1, Q4K_CHUNK_ELEMS // K)
    max_diff = 0.0
    for r0 in range(0, M, step):
        r1 = min(M, r0 + step)
        w = ck.read_rows_f32(name, r0, r1)
        if tied_check is not None:
            max_diff = max(max_diff, float(np.max(np.abs(w - ck.read_rows_f32(tied_check, r0, r1)))))
        out.write(quantize_matrix_q4k_row_split(w, imp=imp))
        del w
    return max_diff



def write_f32_vector(out, ck: Checkpoint, name: str, n: int):
    v = ck.read_f32(name)
    if v.shape != (n,):
        raise ExportError(f"{name}: got {v.shape}, expected ({n},)")
    out.write(v.astype("<f4").tobytes())


def asmbin_size(c: dict, tok_blob_len: int, scale_dtype: str = "fp16",
                q4_mask: int = 0, q4_embed: bool = False, q4k_head: bool = False) -> int:
    """Exact size of the .asmbin export_model writes for config c."""
    sh = 4 if scale_dtype == "fp16" else 3
    def rs(k, is_q4=False):
        return q4_row_stride(k) if is_q4 else k + (k >> sh)
    dim, hid, hd = c["dim"], c["hidden_dim"], c["head_dim"]
    qd, kvd = c["n_heads"] * hd, c["n_kv_heads"] * hd
    pos = align64(HEADER_SIZE) + tok_blob_len
    pos = align64(pos) + c["vocab_size"] * rs(dim, q4_embed)
    layer = 4 * (2 * dim + 2 * hd)
    proj = ((qd, dim, 0), (kvd, dim, 1), (kvd, dim, 2), (dim, qd, 3),
            (hid, dim, 4), (hid, dim, 5), (dim, hid, 6))
    for m_, k, bit in proj:
        layer = align64(layer) + m_ * rs(k, bool(q4_mask >> bit & 1))
    pos = align64(pos) + c["n_layers"] * align64(layer)
    pos = align64(align64(pos) + 4 * dim)
    if q4k_head:
        pos = align64(pos + c["vocab_size"] * q4_row_stride(dim))   # separate Q4_K lm_head
    elif not c["tied"]:
        pos = align64(pos + c["vocab_size"] * rs(dim))   # untied lm_head
    return pos


def export_model(model_dir: str, out_path: str, max_seq_len: int = 4096, scale_dtype: str = "fp16",
                 quant: str = "q8_0", embed_quant: str = "q8_0", q4_search: str = "rmse",
                 q8_keep=(), imatrix=None, head_quant: str = "q8_0"):
    t0 = time.time()
    use_fp16 = scale_dtype == "fp16"
    version = VERSION_V2 if use_fp16 else VERSION_V1
    c = read_config(model_dir)
    dim, hidden_dim, n_layers = c["dim"], c["hidden_dim"], c["n_layers"]
    n_heads, n_kv_heads, head_dim = c["n_heads"], c["n_kv_heads"], c["head_dim"]
    vocab_size = c["vocab_size"]
    tie_emb = c["tied"]
    q4_layers = quant in ("q4_0", "q4_k")
    q4_embed = embed_quant == "q4_0"
    if q4_embed and not tie_emb:
        raise ExportError("Q4 embedding / LM head is only valid when embeddings are tied; "
                          "an untied lm_head is always written Q8_0")
    q4k_head = head_quant == "q4_k"
    if q4k_head:
        if not use_fp16:
            raise ExportError("--head-quant q4_k requires --scale-dtype fp16")
        if q4_embed:
            raise ExportError("--head-quant q4_k needs a Q8_0 embedding (--embed-quant q8_0)")
        if dim % 256:
            raise ExportError(f"--head-quant q4_k requires dim % 256 == 0 (dim={dim})")

    # per-projection Q4_0 mask (bit i = proj i in q,k,v,o,gate,up,down order)
    groups = {"qkv": 0x07, "o": 0x08, "gate_up": 0x30, "down": 0x40}
    q4_mask = 0x7F if q4_layers else 0
    for g in q8_keep:
        if g not in groups:
            raise ExportError(f"unknown --q8-keep group {g!r} (use qkv,o,gate_up,down)")
        q4_mask &= ~groups[g]
    q4_layers = q4_mask != 0
    q4k = q4_layers and quant == "q4_k"
    if (q4_layers or q4_embed) and not use_fp16:
        raise ExportError("Q4 requires --scale-dtype fp16")
    if q4_layers or q4_embed or q4k_head:
        version = VERSION_V4
        need = 256 if q4k else 64
        # only the K of actual Q4 tensors must meet the block size
        q4_ks = []
        if q4_mask & 0x07:
            q4_ks.append(dim)                 # q,k,v
        if q4_mask & 0x08:
            q4_ks.append(n_heads * head_dim)  # o
        if q4_mask & 0x30:
            q4_ks.append(dim)                 # gate,up
        if q4_mask & 0x40:
            q4_ks.append(hidden_dim)          # down
        bad = [k for k in q4_ks if k % need]
        if bad:
            raise ExportError(f"Q4 requires K to be a multiple of {need}; got {bad}")
        # Embeddings always use Q4_0, independently of the projection format.
        if q4_embed and dim % 64:
            raise ExportError(f"Q4_0 embedding requires K to be a multiple of 64; got {dim}")

    ck = Checkpoint(model_dir)
    if not tie_emb:
        # Validate before the output file exists, so a refusal leaves nothing behind
        if "lm_head.weight" not in ck:
            raise ExportError("tie_word_embeddings is false but the checkpoint has no lm_head.weight")
        if ck.shape("lm_head.weight") != (vocab_size, dim):
            raise ExportError(f"lm_head.weight: got {ck.shape('lm_head.weight')}, "
                              f"expected (vocab_size={vocab_size}, hidden_size={dim})")
    tok_path = os.path.join(model_dir, "tokenizer.json")
    print(f"Checkpoint: {len(ck.files)} file(s), {len(ck.tensors)} tensors; dim={dim} hidden={hidden_dim} "
          f"layers={n_layers} heads={n_heads}/{n_kv_heads} head_dim={head_dim} vocab={vocab_size}")

    im = None
    if imatrix:
        im = np.load(imatrix)
        print(f"Using imatrix {imatrix} ({int(im['ntokens'])} calibration tokens)")
        if f"{n_layers - 1}.down" not in im.files:
            raise ExportError("imatrix does not match this model")

    def imp_for(key):
        return None if im is None or key is None else im[key]

    def write_proj(out, name, expected_shape, is_q4, imp_key=None):
        if is_q4:
            if q4k:
                return write_q4k_matrix(out, ck, name, expected_shape, imp=imp_for(imp_key))
            return write_q4_0_matrix(out, ck, name, expected_shape, search=q4_search,
                                     imp=imp_for(imp_key))
        return write_q8_matrix(out, ck, name, expected_shape, scale_dtype)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    tok_blob = build_tokenizer_blob(tok_path, vocab_size)
    expect = asmbin_size(c, len(tok_blob), scale_dtype, q4_mask=q4_mask, q4_embed=q4_embed, q4k_head=q4k_head)
    print(f"Expected output size: {expect:,} bytes ({expect / (1024**3):.2f} GiB)")

    with atomic_output(out_path) as out:
        # Reserve header
        out.write(b"\x00" * HEADER_SIZE)

        # 1. Tokenizer section
        off_tokenizer = pad64(out)
        out.write(tok_blob)
        del tok_blob

        # 2. Embeddings (also the LM head when tied)
        off_embed = pad64(out)
        lm_head = "lm_head.weight" if tie_emb and "lm_head.weight" in ck else None
        print(f"Quantizing embed_tokens ({vocab_size}, {dim}) -> {embed_quant.upper()} "
              f"(scale_dtype={scale_dtype}, v{version})...")
        if q4_embed:
            max_diff = write_q4_0_matrix(out, ck, "model.embed_tokens.weight", (vocab_size, dim),
                                         search=q4_search, tied_check=lm_head)
        else:
            max_diff = write_q8_matrix(out, ck, "model.embed_tokens.weight", (vocab_size, dim),
                                       scale_dtype, tied_check=lm_head)
        if lm_head:
            if max_diff != 0.0:
                raise ExportError(f"tie_word_embeddings=True but lm_head.weight differs from embed_tokens "
                                  f"(max diff {max_diff})")
            print("Verified embed_tokens == lm_head exact (max_diff=0.0)")

        # 3. Transformer layers (fixed 64-byte aligned stride)
        off_layers = pad64(out)
        layer_stride = 0
        # imatrix keys are grouped: qkv (shared by q/k/v), o, gate_up (gate/up), down
        proj_bits = qwen3_projection_shapes(c)
        for l in range(n_layers):
            layer_start = pad64(out)
            prefix = f"model.layers.{l}"

            write_f32_vector(out, ck, f"{prefix}.input_layernorm.weight", dim)
            write_f32_vector(out, ck, f"{prefix}.self_attn.q_norm.weight", head_dim)
            write_f32_vector(out, ck, f"{prefix}.self_attn.k_norm.weight", head_dim)
            write_f32_vector(out, ck, f"{prefix}.post_attention_layernorm.weight", dim)

            for i, (suffix, expected_shape, bit, grp) in enumerate(proj_bits):
                before = out.tell()
                pad64(out)
                # q|k|v and gate|up are fused matmuls: no padding allowed between the pair
                if i in (1, 2, 5) and out.tell() != before:
                    raise ExportError(f"{prefix}.{suffix}: padding would break the fused matmul")
                write_proj(out, f"{prefix}.{suffix}", expected_shape, bool(q4_mask >> bit & 1), f"{l}.{grp}")

            layer_end = pad64(out)
            this_stride = layer_end - layer_start
            if l == 0:
                layer_stride = this_stride
            else:
                assert this_stride == layer_stride, f"Layer {l} stride {this_stride} != {layer_stride}"

            if (l + 1) % 7 == 0 or l == n_layers - 1:
                print(f"  Exported layer {l + 1}/{n_layers} (stride={layer_stride:,} B)")

        # 4. Final RMSNorm
        off_final_norm = pad64(out)
        write_f32_vector(out, ck, "model.norm.weight", dim)

        # 5. Untied LM head (Qwen3-8B): Q8_0 [vocab, dim], same row layout as
        #    the embedding. Tied models keep off_lm_head = 0, so their header
        #    bytes are unchanged.
        off_lm_head = 0
        if q4k_head:
            # 5'. Separate Q4_K LM head (HDR_FLAG_Q4K_HEAD): the embedding stays Q8_0
            #     for the input lookup. Importance: the imatrix "lm_head" channels
            #     (mean square of the final-normed hidden state) when present,
            #     else the final RMSNorm weight squared (what the kernel's
            #     run-time rebuild, lmhead_select, uses).
            off_lm_head = pad64(out)
            if im is not None and "lm_head" in im.files:
                imp, src_imp = im["lm_head"], "imatrix lm_head"
            else:
                g = ck.read_f32("model.norm.weight").astype(np.float32)
                imp, src_imp = g * g, "final-norm weight^2"
            head = "model.embed_tokens.weight" if tie_emb else "lm_head.weight"
            print(f"Quantizing LM head {head} ({vocab_size}, {dim}) -> Q4_K (importance: {src_imp})...")
            write_q4k_matrix(out, ck, head, (vocab_size, dim), imp=imp)
        elif not tie_emb:
            off_lm_head = pad64(out)
            print(f"Quantizing untied lm_head ({vocab_size}, {dim}) -> Q8_0 (scale_dtype={scale_dtype})...")
            write_q8_matrix(out, ck, "lm_head.weight", (vocab_size, dim), scale_dtype)
        file_size = pad64(out)
        assert file_size == expect, f"wrote {file_size} bytes, expected {expect}"

        flags = (FLAG_TIED_EMB if tie_emb else 0) | FLAG_QK_NORM | (FLAG_FP16_SCALES if use_fp16 else 0)
        if q4_layers:
            flags |= FLAG_Q4_LAYERS
        if q4_embed:
            flags |= FLAG_Q4_EMBED
        if q4k:
            flags |= FLAG_Q4K
        if q4k_head:
            flags |= FLAG_Q4K_HEAD
        eos_1 = 151645  # <|im_end|>
        eos_2 = 151643  # <|endoftext|>
        # Q8 v1/v2 still write zeros at 112..127 (HDR_OFF_LM_HEAD=0, mask=0).
        # v4 writes the Q4 mask at offset 120; 112 stays 0 (tied embeddings).
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQQI4s",
            MAGIC,
            version,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            c["rms_norm_eps"],
            c["rope_theta"],
            eos_1,
            eos_2,
            HT_MASK,
            flags,
            off_tokenizer,
            off_embed,
            off_layers,
            layer_stride,
            off_final_norm,
            file_size,
            off_lm_head,    # 112: untied Q8_0 lm_head or the Q4_K head (0 = tied)
            q4_mask,        # HDR_Q4_MASK at 120 (0 for v1/v2)
            b"\x00" * 4,    # bytes 124..127 reserved
        )
        assert len(header) == HEADER_SIZE
        out.seek(0)
        out.write(header)
    ck.close()

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    layer_quant = quant if q4_layers else "q8_0"
    print(f"  Format       : .asmbin v{version} (layers={layer_quant.upper()} mask=0x{q4_mask:02x}, "
          f"embed={embed_quant.upper()}, head={head_quant.upper()}, scale_dtype={scale_dtype}, flags=0x{flags:x})")
    print(f"  Total size   : {file_size:,} bytes ({file_size / (1024**2):.2f} MiB)")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    print(f"  off_embed    : {off_embed:,}")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_final_nrm: {off_final_norm:,}")
    print(f"  off_lm_head  : {off_lm_head:,}" + ("" if off_lm_head else " (tied: logits use embed_tokens)"))
    print(f"  Elapsed      : {dt:.2f} s")


def is_qwen35(cfg: dict) -> bool:
    tcfg = cfg.get("text_config", cfg)
    layer_types = tcfg.get("layer_types") or []
    return "linear_attention" in layer_types or tcfg.get("model_type", "").startswith("qwen3_5")


def export_model_v3(model_dir: str, out_path: str, max_seq_len: int = 4096, scale_dtype: str = "fp16",
                    quant: str = "q8_0", q8_keep=(), q4_search: str = "rmse"):
    t0 = time.time()
    use_fp16 = scale_dtype == "fp16"
    version = VERSION_V3
    # Q4_0 slots (flags2 FLAG2_EXT_QUANT): descriptor slot of each projection group
    slot_of = {"qkv": 2, "o": 3, "gate_up": 4, "down": 5}
    q4_slots = set(slot_of.values()) if quant == "q4_0" else set()
    for g in q8_keep:
        if g not in slot_of:
            raise ExportError(f"unknown --q8-keep group {g!r} (use qkv,o,gate_up,down)")
        q4_slots.discard(slot_of[g])
    if q4_slots and not use_fp16:
        raise ExportError("Q4_0 requires --scale-dtype fp16")
    qtypes = sum(1 << 2 * slot for slot in q4_slots)
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    tcfg = cfg.get("text_config", cfg)
    layer_types = tcfg.get("layer_types") or ["full_attention"] * int(tcfg["num_hidden_layers"])
    is35 = is_qwen35(cfg)
    assert is35, "the v3 writer is for Qwen3.5 (Qwen3 exports as v1/v2)"
    pre = "model.language_model." if is35 else "model."
    print(f"Architecture: {'qwen35 (hybrid DeltaNet + gated attention)' if is35 else 'qwen3 (dense full attention)'}")

    dim = int(tcfg["hidden_size"])
    hidden_dim = int(tcfg["intermediate_size"])
    n_layers = int(tcfg["num_hidden_layers"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv_heads = int(tcfg["num_key_value_heads"])
    head_dim = int(tcfg["head_dim"])
    vocab_size = int(tcfg["vocab_size"])
    rms_norm_eps = float(tcfg["rms_norm_eps"])
    rp = tcfg.get("rope_parameters", {})
    rope_theta = float(rp["rope_theta"] if "rope_theta" in rp else tcfg["rope_theta"])
    rot_dim = int(head_dim * float(rp.get("partial_rotary_factor", 1.0)))
    tie_emb = bool(cfg.get("tie_word_embeddings", tcfg.get("tie_word_embeddings", True)))
    n_lk, n_lv = int(tcfg.get("linear_num_key_heads", 0)), int(tcfg.get("linear_num_value_heads", 0))
    lk_dim, lv_dim = int(tcfg.get("linear_key_head_dim", 0)), int(tcfg.get("linear_value_head_dim", 0))
    conv_k = int(tcfg.get("linear_conv_kernel_dim", 0))
    gate = bool(tcfg.get("attn_output_gate", False)) and is35
    one_pw = 1.0 if is35 else 0.0  # Qwen3.5 RMSNorm is x*(1+w): bake +1.0 (all but the DeltaNet gated norm)
    if is35:
        assert n_lv % n_lk == 0 and lk_dim == lv_dim, "Hv must be a multiple of Hk"
    mask = sum(1 << l for l, t in enumerate(layer_types) if t == "linear_attention")
    assert n_layers <= 64
    if q4_slots and any(k % 64 for k in (dim, hidden_dim, n_heads * head_dim)):
        raise ExportError("Q4_0 requires dim, intermediate_size and n_heads * head_dim to be multiples of 64")

    ck = Checkpoint(model_dir)
    tok_path = os.path.join(model_dir, "tokenizer.json")
    tok_cfg = os.path.join(model_dir, "tokenizer_config.json")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tok_blob = build_tokenizer_blob(tok_path, vocab_size, tok_cfg)
    tids = tokenizer_ids(tok_path, tok_cfg) if is35 else None

    with closing(ck), atomic_output(out_path) as out:
        def T(name, r0=0, r1=None):
            return ck.read_rows_f32(pre + name, r0, ck.shape(pre + name)[0] if r1 is None else r1)

        def put_f32(arr, shape):
            arr = np.asarray(arr, dtype=np.float32)
            assert arr.shape == shape, f"got {arr.shape}, expected {shape}"
            off = pad64(out)
            out.write(arr.astype("<f4").tobytes())
            return off

        def put_q8(mats, K, slot=None):
            """Stream tensor row ranges back to back, without padding between matrices."""
            off = pad64(out)
            assert K % 32 == 0 and K <= MAX_K_V3, K
            step = max(1, CHUNK_ELEMS // K)
            for name, ranges in mats:
                assert ck.shape(name)[1] == K, ck.shape(name)
                for start, end in ranges:
                    for r in range(start, end, step):
                        m = ck.read_rows_f32(name, r, min(r + step, end))
                        if slot in q4_slots:
                            out.write(quantize_matrix_q4_0_row_split(m, search=q4_search))
                        else:
                            out.write(quantize_matrix_q8_0_row_split(m, scale_dtype=scale_dtype))
                        del m
            return off

        def q8_tensor(name, shape, ranges=None):
            name = pre + name
            actual = ck.shape(name)
            assert actual == shape, f"{name}: got {actual}, expected {shape}"
            return name, ranges if ranges is not None else [(0, shape[0])]

        # Reserve header
        out.write(b"\x00" * HEADER_SIZE_V3)

        # 0. Reserve the per-layer descriptor table (filled in once all offsets are known)
        off_layer_table = pad64(out)
        out.write(b"\x00" * (DESC_STRIDE * n_layers))

        # 1. Tokenizer section
        off_tokenizer = pad64(out)
        out.write(tok_blob)

        # 2. Embeddings (tied with lm_head), streamed in row chunks
        off_embed = pad64(out)
        ename = pre + "embed_tokens.weight"
        tied_check = "lm_head.weight" if tie_emb and "lm_head.weight" in ck else None
        if tied_check is not None and ck.shape(tied_check) != (vocab_size, dim):
            raise ExportError(f"{tied_check}: got {ck.shape(tied_check)}, expected {(vocab_size, dim)}")
        if tied_check is not None:
            step = max(1, CHUNK_ELEMS // dim)
            max_diff = 0.0
            for r in range(0, vocab_size, step):
                end = min(r + step, vocab_size)
                diff = np.max(np.abs(ck.read_rows_f32(ename, r, end) - ck.read_rows_f32(tied_check, r, end)))
                max_diff = float(np.maximum(max_diff, diff))
            assert max_diff == 0.0, f"tie_word_embeddings=True but diff={max_diff}"
            print("Verified embed_tokens == lm_head exact (max_diff=0.0)")
        print(f"Quantizing embed_tokens ({vocab_size}, {dim}) -> Q8_0 (scale_dtype={scale_dtype}, v{version})...")
        write_q8_matrix(out, ck, ename, (vocab_size, dim), scale_dtype)
        off_lm_head = 0
        if not tie_emb:  # untied (e.g. Qwen3.8-27B): Q8_0 [vocab, dim] at header offset 112
            off_lm_head = pad64(out)
            print(f"Quantizing untied lm_head ({vocab_size}, {dim}) -> Q8_0 (scale_dtype={scale_dtype})...")
            write_q8_matrix(out, ck, "lm_head.weight", (vocab_size, dim), scale_dtype)

        # 3. Transformer layers: each tensor 64-byte aligned, located only through the descriptor table
        off_layers = pad64(out)
        descs = []
        for l in range(n_layers):
            lin = layer_types[l] == "linear_attention"
            p = f"layers.{l}."
            s = [0] * N_DESC_SLOTS
            # file order: small fp32 tensors first (Qwen3 order: in_norm, q_norm, k_norm, post_norm), then Q8 matrices
            s[0] = put_f32(T(p + "input_layernorm.weight") + one_pw, (dim,))
            if not lin:
                a = p + "self_attn."
                s[6] = put_f32(T(a + "q_norm.weight") + one_pw, (head_dim,))
                s[7] = put_f32(T(a + "k_norm.weight") + one_pw, (head_dim,))
                ltype = LAYER_TYPE_FULL_ATTN
            else:
                a = p + "linear_attn."
                C = 2 * n_lk * lk_dim + n_lv * lv_dim  # 6144 conv channels (q|k|v)
                zdim = n_lv * lv_dim
                cw = T(a + "conv1d.weight")
                assert cw.shape == (C, 1, conv_k)
                s[6] = put_f32(np.ascontiguousarray(cw[:, 0, :].T), (conv_k, C))  # tap-major [4][C]
                s[7] = put_f32((-np.exp(T(a + "A_log").astype(np.float64))).astype(np.float32), (n_lv,))
                s[8] = put_f32(T(a + "dt_bias"), (n_lv,))
                s[9] = put_f32(T(a + "norm.weight"), (lv_dim,))  # plain weight (gated RMSNorm), no +1
                s[10] = put_f32(T(a + "in_proj_b.weight"), (n_lv, dim))
                s[11] = put_f32(T(a + "in_proj_a.weight"), (n_lv, dim))
                ltype = LAYER_TYPE_LINEAR_ATTN
            s[1] = put_f32(T(p + "post_attention_layernorm.weight") + one_pw, (dim,))
            if not lin:
                q_shape = (n_heads * head_dim * (2 if gate else 1), dim)
                q = q8_tensor(a + "q_proj.weight", q_shape)
                if gate:  # HF per-head interleave [q_h(256) | gate_h(256)] -> [all q rows | all gate rows]
                    q = q8_tensor(a + "q_proj.weight", q_shape,
                                  [(h * 2 * head_dim, (h * 2 + 1) * head_dim) for h in range(n_heads)])
                    g = q8_tensor(a + "q_proj.weight", q_shape,
                                  [((h * 2 + 1) * head_dim, (h * 2 + 2) * head_dim) for h in range(n_heads)])
                k = q8_tensor(a + "k_proj.weight", (n_kv_heads * head_dim, dim))
                v = q8_tensor(a + "v_proj.weight", (n_kv_heads * head_dim, dim))
                s[2] = put_q8([q, k, v] + ([g] if gate else []), dim, 2)
                s[3] = put_q8([q8_tensor(a + "o_proj.weight", (dim, n_heads * head_dim))], n_heads * head_dim, 3)
            else:
                s[2] = put_q8([q8_tensor(a + "in_proj_qkv.weight", (C, dim)),
                               q8_tensor(a + "in_proj_z.weight", (zdim, dim))], dim, 2)
                s[3] = put_q8([q8_tensor(a + "out_proj.weight", (dim, zdim))], zdim, 3)
            s[4] = put_q8([q8_tensor(p + "mlp.gate_proj.weight", (hidden_dim, dim)),
                           q8_tensor(p + "mlp.up_proj.weight", (hidden_dim, dim))], dim, 4)
            s[5] = put_q8([q8_tensor(p + "mlp.down_proj.weight", (dim, hidden_dim))], hidden_dim, 5)
            pad64(out)
            descs.append(struct.pack("<II16Q", ltype, qtypes, *s))
            assert len(descs[-1]) == DESC_STRIDE
            if (l + 1) % 7 == 0 or l == n_layers - 1:
                print(f"  Exported layer {l + 1}/{n_layers}", flush=True)

        # Qwen3 layers are uniform: report the stride (informational only); hybrid layers are not
        offs_l = [struct.unpack_from("<Q", d, 8)[0] for d in descs]
        strides = {b - a for a, b in zip(offs_l, offs_l[1:])}
        layer_stride = strides.pop() if len(strides) == 1 and not is35 else 0

        # 4. Final RMSNorm
        off_final_norm = pad64(out)
        final_norm = T("norm.weight") + one_pw
        assert final_norm.shape == (dim,)
        out.write(final_norm.astype("<f4").tobytes())
        file_size = pad64(out)

        out.seek(off_layer_table)
        out.write(b"".join(descs))

        # Write 128-byte header
        flags = (FLAG_TIED_EMB if tie_emb else 0) | FLAG_QK_NORM | (FLAG_FP16_SCALES if use_fp16 else 0)
        eos_1, eos_2 = (tids["im_end"], tids["endoftext"]) if is35 else (151645, 151643)  # <|im_end|>, <|endoftext|>
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQQ8s",
            MAGIC,
            version,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rms_norm_eps,
            rope_theta,
            eos_1,
            eos_2,
            HT_MASK,
            flags,
            off_tokenizer,
            off_embed,
            off_layers,
            layer_stride,
            off_final_norm,
            file_size,
            off_lm_head,
            b"\x00" * 8,
        )
        assert len(header) == 128
        # v3 extension (offsets 128..): layer table, type map, linear-attn dims, rotary, flags2
        header += struct.pack(
            "<QQIIIIIIII",
            off_layer_table,
            mask,  # layer_type_mask: bit l = 1 -> layer l is not type 0 (DeltaNet)
            n_lk, n_lv, lk_dim, lv_dim,
            conv_k,
            rot_dim,  # Qwen3: head_dim (full rotary); Qwen3.5: 64
            (FLAG2_ATTN_OUT_GATE if gate else 0) | (FLAG2_NORMS_1PW_BAKED if is35 else 0)
            | (FLAG2_EXT_QUANT if qtypes else 0),
            0,
        )
        assert len(header) == 176  # 172..175 pad (the trailing 0 u32)
        if is35:  # tokenizer ids (header fields 176..215); all-zero for qwen3 = use the built-in Qwen3 ids
            header += struct.pack("<10I", tids["endoftext"], tids["im_start"], tids["im_end"], tids["think_start"],
                                  tids["think_end"], tids["user"], tids["assistant"], tids["nl"], tids["nl2"],
                                  tids["argmax_limit"])
        header += b"\x00" * (HEADER_SIZE_V3 - len(header))
        assert len(header) == HEADER_SIZE_V3
        out.seek(0)
        out.write(header)
    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    print(f"  Format       : .asmbin v{version} (scale_dtype={scale_dtype}, flags=0x{flags:x}, "
          f"Q4_0 slots={sorted(q4_slots) or 'none'})")
    print(f"  Total size   : {file_size:,} bytes ({file_size / (1024**2):.2f} MiB)")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    print(f"  off_embed    : {off_embed:,}")
    print(f"  off_layertbl : {off_layer_table:,} ({n_layers} x {DESC_STRIDE} B)")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_final_nrm: {off_final_norm:,}")
    print(f"  Elapsed      : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser(
        description="Export a Qwen3 dense model (Qwen3-0.6B, 1.7B, 4B tied; Qwen3-8B untied; .asmbin v1/v2/v4) or "
                    "Qwen3.5-2B (.asmbin v3) from Hugging Face safetensors (one file or shards) to .asmbin Q8_0, Q4_0 or Q4_K")
    ap.add_argument("--model-dir", default="models/qwen3-0.6b-bf16",
                    help="Directory with config.json, tokenizer.json and model.safetensors or "
                         "model-0000N-of-0000M.safetensors shards (model.safetensors.index.json optional)")
    ap.add_argument("--out", default="models/qwen3-0.6b-q8_0.asmbin", help="Output .asmbin path")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--scale-dtype", choices=["fp16", "fp32"], default="fp16",
                    help="Per-block Q8_0 scale dtype (fp16 -> v2 compact, fp32 -> v1 legacy)")
    ap.add_argument("--quant", choices=["q8_0", "q4_0", "q4_k"], default="q8_0",
                    help="Weight type of the per-layer projections (q4_0 / q4_k -> .asmbin v4; Qwen3.5: q4_0 slots in v3)")
    ap.add_argument("--embed-quant", choices=["q8_0", "q4_0"], default="q8_0",
                    help="Weight type of the tied embedding / LM head")
    ap.add_argument("--head-quant", choices=["q8_0", "q4_k"], default="q8_0",
                    help="LM head: q8_0 = the tied embedding (or the untied Q8_0 lm_head), "
                         "q4_k = a separate Q4_K head after the final norm (HDR_FLAG_Q4K_HEAD, .asmbin v4); "
                         "the embedding lookup stays Q8_0. Importance from --imatrix (key lm_head) "
                         "or the final-norm weight squared")
    ap.add_argument("--q8-keep", default="",
                    help="with --quant q4_0: comma list of projection groups kept Q8_0 (qkv,o,gate_up,down)")
    ap.add_argument("--q4-search", choices=["rmse", "none"], default="rmse",
                    help="Q4_0 block scale search (rmse = default, none = llama.cpp max/-8)")
    ap.add_argument("--imatrix", help="importance matrix .npz from scripts/make_imatrix.py "
                    "(weights the Q4 scale search; applied per streamed row-block)")
    args = ap.parse_args()
    try:
        with open(os.path.join(args.model_dir, "config.json"), "r") as f:
            cfg = json.load(f)
        if is_qwen35(cfg):  # Qwen3.5 is v3; --quant q4_0 writes Q4_0 slots (flags2 FLAG2_EXT_QUANT)
            if args.quant == "q4_k" or args.embed_quant != "q8_0" or args.imatrix or args.head_quant != "q8_0":
                raise ExportError("Qwen3.5 (.asmbin v3) supports --quant q8_0 or q4_0 with a Q8_0 embedding "
                                  "and no --imatrix")
            export_model_v3(args.model_dir, args.out, args.max_seq_len, scale_dtype=args.scale_dtype,
                            quant=args.quant, q8_keep=[g for g in args.q8_keep.split(",") if g],
                            q4_search=args.q4_search)
        else:
            export_model(args.model_dir, args.out, args.max_seq_len, scale_dtype=args.scale_dtype,
                         quant=args.quant, embed_quant=args.embed_quant, q4_search=args.q4_search,
                         q8_keep=[g for g in args.q8_keep.split(",") if g], imatrix=args.imatrix,
                         head_quant=args.head_quant)
    except ExportError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
