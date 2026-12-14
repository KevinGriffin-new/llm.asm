#!/usr/bin/env python3
"""Check the run-time Q8_0 -> Q4_K LM-head rebuild (shared/requant_q4k.inc) against
the Python reference (export_weights._quantize_q4k_rows on the dequantized Q8_0 head,
importance = final-norm weight squared, as lmhead_select passes it).

  scripts/check_lmhead_requant.py --model models/qwen3-0.6b-q8_0.asmbin [--rows 8192]

Runs build/asm-llm --lm-head q4k --dump-lm-head, then compares the bytes
(super-block headers, codes) and the reconstruction error of both. NumPy sums
pairwise and the asm sums in order, so a few scale choices may differ at
near-ties; the check fails if more than --max-diff of the super-blocks differ
or the asm error is worse than the reference by more than 0.5%.
"""
import argparse, os, struct, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--bin", default="build/asm-llm")
ap.add_argument("--rows", type=int, default=8192)
ap.add_argument("--max-diff", type=float, default=0.02)
a = ap.parse_args()

mm = np.memmap(a.model, dtype=np.uint8, mode="r")
h = bytes(mm[:128])
dim, = struct.unpack_from("<I", h, 8)
vocab, = struct.unpack_from("<I", h, 32)
flags, = struct.unpack_from("<I", h, 60)
off_embed, = struct.unpack_from("<Q", h, 72)
off_norm, = struct.unpack_from("<Q", h, 96)
off_lmh, = struct.unpack_from("<Q", h, 112)
src = off_embed if off_lmh == 0 else off_lmh
K = dim
q8s = K + K // 16
q4s = K // 2 + K // 16
with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
    path = f.name
try:
    r = subprocess.run([a.bin, "-m", a.model, "--raw", "-p", "a", "-n", "1", "-t", str(os.cpu_count()),
                        "--lm-head", "q4k", "--dump-lm-head", path], capture_output=True, text=True)
    if r.returncode:
        sys.exit("asm-llm failed: " + r.stderr)
    got = np.fromfile(path, dtype=np.uint8)
finally:
    os.unlink(path)
assert got.size == vocab * q4s, (got.size, vocab * q4s)
R = min(a.rows, vocab)
sel = np.r_[0:R // 2, vocab - R // 2:vocab]                   # first and last rows
b = np.asarray(mm[src:src + vocab * q8s]).reshape(vocab, q8s)[sel]
d8 = b[:, K:].copy().view("<f2").astype(np.float32)
x = (b[:, :K].view(np.int8).astype(np.float32).reshape(len(sel), K // 32, 32) * d8[:, :, None]).reshape(len(sel), K)
g = np.frombuffer(bytes(mm[off_norm:off_norm + 4 * K]), dtype="<f4")
ref = np.frombuffer(ew.quantize_matrix_q4k_row_split(x, imp=g * g), np.uint8).reshape(len(sel), q4s)
asm = got.reshape(vocab, q4s)[sel]
nsb = K // 256
hdr_r = ref[:, K // 2:].reshape(-1, nsb, 16)
hdr_a = asm[:, K // 2:].reshape(-1, nsb, 16)
sb_diff = np.any(hdr_r != hdr_a, axis=-1).mean()
code_diff = (ref[:, :K // 2] != asm[:, :K // 2]).mean()
er = ew.dequantize_q4k_rows(ref.tobytes(), len(sel), K) - x
ea = ew.dequantize_q4k_rows(asm.tobytes(), len(sel), K) - x
wr = (g * g)[None, :]
err_r = float(np.sum(wr * er * er)); err_a = float(np.sum(wr * ea * ea))
print(f"{a.model}: dim {K}, vocab {vocab}, {len(sel)} rows checked")
print(f"  super-block headers differing: {100 * sb_diff:.3f}%   code bytes differing: {100 * code_diff:.3f}%")
print(f"  weighted squared error  ref {err_r:.6g}  asm {err_a:.6g}  (asm/ref {err_a / err_r:.5f})")
ok = sb_diff <= a.max_diff and err_a <= err_r * 1.005
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
