#!/usr/bin/env python3
"""Unit-test Q8 per-vector KV kernels (quantize, mixed f32xi8 dot, saxpy) against NumPy."""
import argparse
import struct
import subprocess
import sys
import numpy as np

N = 128


def quant_ref(x):
    amax = np.max(np.abs(x)).astype(np.float32)
    scale = np.float32(amax / np.float32(127.0))
    if amax == 0:
        return np.zeros(x.shape, dtype=np.int8), np.float32(0)
    inv = np.float32(127.0) / amax
    q = np.clip(np.rint(x * inv), -127, 127).astype(np.int8)
    return q, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/test_kv8")
    args = ap.parse_args()
    rng = np.random.default_rng(20261129)

    cases = {
        "normal": (
            rng.normal(0, 1.5, N).astype(np.float32),
            rng.normal(0, 1.0, N).astype(np.float32),
            rng.normal(0, 2.0, N).astype(np.float32),
            np.float32(0.37),
            rng.normal(0, 0.5, N).astype(np.float32),
        ),
        "zero": (
            np.zeros(N, dtype=np.float32),
            rng.normal(0, 1.0, N).astype(np.float32),
            np.zeros(N, dtype=np.float32),
            np.float32(1.0),
            rng.normal(0, 0.25, N).astype(np.float32),
        ),
        "peak": (
            np.array([0.0] * (N - 1) + [8.5], dtype=np.float32),
            rng.normal(0, 1.0, N).astype(np.float32),
            rng.uniform(-4, 4, N).astype(np.float32),
            np.float32(-1.25),
            np.zeros(N, dtype=np.float32),
        ),
    }

    failures = 0
    for name, (x, q, v, alpha, y0) in cases.items():
        payload = np.concatenate([x, q, v, np.array([alpha], dtype=np.float32), y0]).tobytes()
        r = subprocess.run([args.bin], input=payload, capture_output=True)
        if r.returncode != 0:
            print(f"FAIL {name}: binary exited {r.returncode}", file=sys.stderr)
            if r.stderr:
                sys.stderr.buffer.write(r.stderr)
            return 1
        out = r.stdout
        # layout: 128 i8, f32, 128 f32, f32, f32, 128 i8, f32, 128 f32
        o = 0
        qx = np.frombuffer(out[o:o + N], dtype=np.int8).copy(); o += N
        sx = struct.unpack_from("<f", out, o)[0]; o += 4
        dx = np.frombuffer(out[o:o + N * 4], dtype=np.float32).copy(); o += N * 4
        dot_u = struct.unpack_from("<f", out, o)[0]; o += 4
        dot_s = struct.unpack_from("<f", out, o)[0]; o += 4
        qv = np.frombuffer(out[o:o + N], dtype=np.int8).copy(); o += N
        sv = struct.unpack_from("<f", out, o)[0]; o += 4
        y = np.frombuffer(out[o:o + N * 4], dtype=np.float32).copy(); o += N * 4
        if o != len(out):
            print(f"FAIL {name}: output size {len(out)} != parsed {o}")
            failures += 1
            continue

        qx_r, sx_r = quant_ref(x)
        qv_r, sv_r = quant_ref(v)
        ok = True

        def check(cond, msg):
            nonlocal ok
            if not cond:
                print(f"  FAIL {name}: {msg}")
                ok = False

        check(np.array_equal(qx, qx_r), f"qx mismatch (n_diff={(qx != qx_r).sum()})")
        check(np.isclose(sx, sx_r, rtol=0, atol=0), f"scale_x {sx} != {sx_r}")
        dx_r = qx_r.astype(np.float32) * sx_r
        check(np.allclose(dx, dx_r, rtol=0, atol=0), f"dequant maxerr={np.max(np.abs(dx-dx_r))}")
        dot_u_r = np.dot(q.astype(np.float64), qx_r.astype(np.float64))
        check(abs(dot_u - dot_u_r) < 1e-3, f"dot_unscaled {dot_u} vs {dot_u_r}")
        dot_s_r = dot_u_r * sx_r
        check(abs(dot_s - dot_s_r) < 1e-3, f"dot_scaled {dot_s} vs {dot_s_r}")
        check(np.array_equal(qv, qv_r), f"qv mismatch (n_diff={(qv != qv_r).sum()})")
        check(np.isclose(sv, sv_r, rtol=0, atol=0), f"scale_v {sv} != {sv_r}")
        y_r = y0 + np.float32(alpha * sv_r) * qv_r.astype(np.float32)
        err = np.max(np.abs(y - y_r))
        check(err < 1e-5, f"saxpy maxerr={err}")

        # reconstruction quality of x
        rel = np.linalg.norm(dx_r - x) / max(np.linalg.norm(x), 1e-8)
        print(f"[test] {name}: PASS={ok}  recon_rel={rel:.5f}  scale_x={sx_r:.6g}")
        if not ok:
            failures += 1

    print("[test] RESULT:", "FAIL" if failures else "OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
