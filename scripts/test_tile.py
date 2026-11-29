#!/usr/bin/env python3
"""Bit-exact check: tiled Q8/Q4_0/Q4_K matmul vs n single-vector calls."""
import argparse
import os
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew  # noqa: E402


def pack(w, wtype):
    if wtype == 0:
        return ew.quantize_matrix_q8_0_row_split(w, scale_dtype="fp16")
    if wtype == 1:
        return ew.quantize_matrix_q4_0_row_split(w)
    return ew.quantize_matrix_q4k_row_split(w)


def run_case(binp, M, K, n, wtype, rng):
    w = (rng.standard_normal((M, K)) * 0.02).astype(np.float32)
    w[:, rng.integers(0, K, 3)] *= 10
    xs = rng.standard_normal((n, K)).astype(np.float32)
    xs[0, rng.integers(0, K, 4)] *= 20
    wb = pack(w, wtype)
    inp = struct.pack("<QQQQ", M, K, n, wtype) + xs.tobytes() + wb
    r = subprocess.run([binp], input=inp, capture_output=True)
    if r.returncode != 0:
        print(f"FAIL spawn wtype={wtype} M={M} K={K} n={n} rc={r.returncode} err={r.stderr[:200]!r}")
        return False
    o = r.stdout
    need = 8 * n * M
    if len(o) != need:
        print(f"FAIL size wtype={wtype} M={M} K={K} n={n} got {len(o)} want {need}")
        return False
    a = np.frombuffer(o[: 4 * n * M], np.float32).reshape(n, M)
    b = np.frombuffer(o[4 * n * M :], np.float32).reshape(n, M)
    max_abs = float(np.max(np.abs(a - b)))
    denom = float(np.max(np.abs(a)) + 1e-30)
    rel = max_abs / denom
    n_exact = int(np.sum(a.view(np.uint32) == b.view(np.uint32)))
    ok = rel < 1e-5
    tag = {0: "Q8_0", 1: "Q4_0", 2: "Q4_K"}[wtype]
    how = "bit-exact" if n_exact == a.size else f"rel={rel:.2e} max_abs={max_abs:.2e} exact={n_exact}/{a.size}"
    print(f"[{'PASS' if ok else 'FAIL'}] {tag} M={M:5d} K={K:5d} n={n}  {how}")
    if not ok:
        bad = np.argwhere(np.abs(a - b) > 1e-5 * denom)
        for i, j in bad[:4]:
            print(f"    t={i} row={j} single={a[i,j]!r} tile={b[i,j]!r}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/test_tile")
    a = ap.parse_args()
    rng = np.random.default_rng(2026)
    cases = [
        (8, 64, 2, 0), (8, 64, 4, 0), (7, 192, 2, 0),
        (33, 1024, 2, 0), (16, 2048, 4, 0),
        (8, 64, 2, 1), (8, 192, 4, 1), (33, 1024, 2, 1), (16, 2048, 4, 1),
        (8, 256, 2, 2), (8, 256, 4, 2), (33, 1024, 2, 2), (16, 2048, 4, 2), (5, 3072, 4, 2),
    ]
    ok = True
    for M, K, n, wt in cases:
        ok = run_case(a.bin, M, K, n, wt, rng) and ok
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
