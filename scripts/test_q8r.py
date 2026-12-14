#!/usr/bin/env python3
"""Batched Q8_0, Q4_0 and Q4_K matmul vs the 1-token kernel, byte for byte (build/test_q8r).

Q4_0 covers a 64-weight tail and partial four-token tiles. Q4_K (rows from
export_weights.py) covers 1 .. 32 tokens and K up to 16384. Q8_0 covers
15, 16 and 17 rows x 15, 16 and 17 tokens, both scale formats: the tile
edges of q8r_vnni_range (16 rows x 16 tokens). On a CPU with AVX-512 VNNI the
batched call runs that kernel, elsewhere the AVX2 one; either way every
token's output must equal matmul_q8_0_range's bytes, and nothing may be
written past the n tokens. --need-vnni fails on a CPU without VNNI.
"""
import argparse
from itertools import chain, product
import os
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew  # noqa: E402

SENTINEL = 0x7FC00001


def has_vnni():
    try:
        flags = open("/proc/cpuinfo").read().split()
    except OSError:
        return False
    return all(f in flags for f in ("avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni"))


def make_rows(rng, M, K, fmt):
    if fmt == 3:  # Q4_K, asm layout: real rows from the exporter
        w = (rng.standard_normal((M, K)) * 0.02).astype(np.float32)
        w[:, rng.integers(0, K, 3)] *= 10
        return ew.quantize_matrix_q4k_row_split(w)
    q = rng.integers(-128, 128, size=(M, K), dtype=np.int16).astype(np.int8)
    if fmt == 2:  # two unsigned nibbles per packed byte, fp16 scales
        q = q[:, :K // 2]
    nb = K // 32
    s = (np.abs(rng.standard_normal((M, nb))) * 0.02 + 1e-4).astype(np.float32)
    s[rng.random((M, nb)) < 0.1] *= -1
    sb = s.astype(np.float16) if fmt else s
    return b"".join(q[r].tobytes() + sb[r].tobytes() for r in range(M))


def run_case(binp, rng, M, K, n, fmt):
    x = rng.standard_normal((n, K)).astype(np.float32)
    x[:, rng.integers(0, K, 4)] *= 20
    inp = struct.pack("<4Q", M, K, n, fmt) + x.tobytes() + make_rows(rng, M, K, fmt)
    out = subprocess.run([binp], input=inp, capture_output=True, check=True).stdout
    nb = (n + 16) * M
    assert len(out) == 4 * (nb + n * M), f"short output: {len(out)} bytes"
    batch = np.frombuffer(out[:4 * nb], dtype=np.uint32)
    one = np.frombuffer(out[4 * nb:], dtype=np.uint32)
    errs = []
    bad = np.nonzero(batch[:n * M] != one)[0]
    if bad.size:
        errs.append(f"{bad.size} outputs differ from the 1-token kernel (first: token {bad[0] // M}, row {bad[0] % M})")
    if np.any(batch[n * M:] != SENTINEL):
        errs.append("wrote past the last token")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/test_q8r")
    ap.add_argument("--need-vnni", action="store_true")
    a = ap.parse_args()
    vnni = has_vnni()
    print(f"batched kernel: {'AVX-512 VNNI (q8r_vnni_range)' if vnni else 'AVX2 (no AVX-512 VNNI on this CPU)'}")
    if a.need_vnni and not vnni:
        print("FAIL: --need-vnni and this CPU has no AVX-512 VNNI")
        return 1
    rng = np.random.default_rng(16)
    fails = cases = 0
    q8 = product((1, 0), (128, 384), (15, 16, 17), (15, 16, 17))
    q4 = product((2,), (64, 128, 192, 1024, 16384), (17,), (1, 2, 3, 4, 5, 31, 32))
    q4k = product((3,), (256, 512, 3072, 16384), (15, 17), (1, 2, 5, 16, 17, 32))
    for fmt, K, M, n in chain(q8, q4, q4k):
        cases += 1
        errs = run_case(a.bin, rng, M, K, n, fmt)
        if errs:
            fails += 1
            print(f"FAIL M={M} K={K} n={n} fmt={fmt}: " + "; ".join(errs))
    print(f"{cases - fails}/{cases} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
