#!/usr/bin/env python3
"""Quality checks for the Q8 per-head KV cache.

1. Attention-reference: compare fp32 vs Q8-KV attention on random (and peaked)
   Q/K/V heads of length T, head_dim=128. Reports RMSE, cosine, and KL of the
   attention weights, plus a simulated next-token top-1 match rate over many
   random trials (argmax of a random linear readout of the attention output).

2. End-to-end (optional): run two Linux inference binaries (KV8=0 and KV8=1)
   with --dump-logits / --print-tokens on the same prompt and report logit
   RMSE, KL, top-1 agreement and generated-token agreement.
"""
import argparse
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np


def quant_vec(x):
    amax = np.max(np.abs(x)).astype(np.float32)
    if amax == 0:
        return np.zeros_like(x, dtype=np.int8), np.float32(0)
    scale = np.float32(amax / np.float32(127.0))
    q = np.clip(np.rint(x * (np.float32(127.0) / amax)), -127, 127).astype(np.int8)
    return q, scale


def attn_fp32(q, k, v, scale):
    # q: (H, D), k/v: (T, Hkv, D) or we pass already-selected kv head: k,v (T, D)
    scores = (q @ k.T) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores).astype(np.float64)
    p = p / np.sum(p, axis=-1, keepdims=True)
    out = p @ v.astype(np.float64)
    return out, p


def attn_q8(q, k, v, scale):
    T, D = k.shape
    kq = np.empty((T, D), dtype=np.int8)
    ks = np.empty((T,), dtype=np.float32)
    vq = np.empty((T, D), dtype=np.int8)
    vs = np.empty((T,), dtype=np.float32)
    for t in range(T):
        kq[t], ks[t] = quant_vec(k[t])
        vq[t], vs[t] = quant_vec(v[t])
    # score_t = scale * k_scale_t * dot(q, k_i8_t)
    dots = q.astype(np.float64) @ kq.T.astype(np.float64)
    scores = (dots * ks.astype(np.float64)) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores)
    p = p / np.sum(p, axis=-1, keepdims=True)
    # out = sum p_t * v_scale_t * v_i8_t
    out = (p * vs.astype(np.float64)) @ vq.astype(np.float64)
    return out, p


def kl_div(p, q):
    p = np.clip(p, 1e-12, 1)
    q = np.clip(q, 1e-12, 1)
    return float(np.sum(p * (np.log(p) - np.log(q))))


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x.astype(np.float64))
    return e / np.sum(e)


def attention_suite(rng, head_dim=128, lengths=(8, 64, 256, 1024)):
    att_scale = 1.0 / math.sqrt(head_dim)
    rows = []
    top1 = []
    for T in lengths:
        rmses, cosines, kls = [], [], []
        for _ in range(8):
            q = rng.normal(0, 1, head_dim).astype(np.float32)
            k = rng.normal(0, 1, (T, head_dim)).astype(np.float32)
            v = rng.normal(0, 1, (T, head_dim)).astype(np.float32)
            o0, p0 = attn_fp32(q, k, v, att_scale)
            o1, p1 = attn_q8(q, k, v, att_scale)
            err = o1 - o0
            rmses.append(np.sqrt(np.mean(err ** 2)))
            cosines.append(float(np.dot(o0, o1) / (np.linalg.norm(o0) * np.linalg.norm(o1) + 1e-12)))
            kls.append(kl_div(p0, p1))
            # random linear readout as a stand-in for a vocab projection
            w = rng.normal(0, 1, (64, head_dim)).astype(np.float32)
            top1.append(int(np.argmax(w @ o0) == np.argmax(w @ o1)))
        rows.append((T, float(np.mean(rmses)), float(np.mean(cosines)), float(np.mean(kls))))
    return rows, float(np.mean(top1))


def parse_gen_tokens(text):
    m = re.search(r"GEN_TOKENS:([0-9,]+)", text)
    if not m:
        return []
    return [int(x) for x in m.group(1).split(",") if x]


def e2e(bin_fp32, bin_q8, model, prompt, n_tok, threads, ctx):
    def run(binary, dump_path):
        cmd = [
            binary, "-m", model, "-p", prompt, "-n", str(n_tok),
            "-t", str(threads), "-c", str(ctx),
            "--print-tokens", "--dump-logits", dump_path,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr or r.stdout)
            raise SystemExit(f"{binary} failed with {r.returncode}")
        # token ids go to stderr; stats may be on stdout
        out = (r.stdout or "") + (r.stderr or "")
        logits = np.fromfile(dump_path, dtype=np.float32)
        return out, logits

    with tempfile.TemporaryDirectory() as td:
        a_out, a_log = run(bin_fp32, os.path.join(td, "fp32.bin"))
        b_out, b_log = run(bin_q8, os.path.join(td, "q8.bin"))
    if a_log.size != b_log.size:
        raise SystemExit(f"logit size mismatch {a_log.size} vs {b_log.size}")
    # RMSE / KL / top-1 on the prefill logits
    rmse = float(np.sqrt(np.mean((a_log - b_log) ** 2)))
    pa, pb = softmax(a_log), softmax(b_log)
    kl = kl_div(pa, pb)
    top1 = int(np.argmax(a_log) == np.argmax(b_log))
    toks_a, toks_b = parse_gen_tokens(a_out), parse_gen_tokens(b_out)
    n = min(len(toks_a), len(toks_b))
    match = sum(int(toks_a[i] == toks_b[i]) for i in range(n))
    return {
        "logit_rmse": rmse,
        "logit_kl": kl,
        "top1": top1,
        "gen_a": toks_a,
        "gen_b": toks_b,
        "gen_match": match,
        "gen_n": n,
        "stdout_a": a_out,
        "stdout_b": b_out,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-fp32", help="Linux inference built with KV8=0")
    ap.add_argument("--bin-q8", help="Linux inference built with KV8=1")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--prompt", default="Hello, who are you?")
    ap.add_argument("-n", type=int, default=16)
    ap.add_argument("-t", type=int, default=4)
    ap.add_argument("-c", type=int, default=4096)
    ap.add_argument("--out", help="write a text summary here")
    args = ap.parse_args()

    rng = np.random.default_rng(20261129)
    rows, top1 = attention_suite(rng)
    lines = []
    def pr(s=""):
        print(s)
        lines.append(s)

    pr("Q8 per-head KV cache quality")
    pr("============================")
    pr("Quantization: one fp32 scale per (head, position), int8 codes in [-127, 127].")
    pr("")
    pr("Attention reference (random Q,K,V, 8 trials per length, head_dim=128):")
    pr(f"{'T':>6}  {'RMSE':>10}  {'cosine':>8}  {'KL(p||q8)':>10}")
    for T, rmse, cos, kl in rows:
        pr(f"{T:6d}  {rmse:10.5f}  {cos:8.5f}  {kl:10.6f}")
    pr(f"Random 64-way readout top-1 match rate: {top1*100:.1f}%")
    pr("")

    e2e_ok = True
    if args.bin_fp32 and args.bin_q8:
        if not os.path.isfile(args.model):
            raise SystemExit(f"missing model: {args.model}")
        pr(f"End-to-end: {args.bin_fp32} (fp32 KV) vs {args.bin_q8} (Q8 KV)")
        pr(f"  model={args.model}  prompt={args.prompt!r}  n={args.n}")
        r = e2e(args.bin_fp32, args.bin_q8, args.model, args.prompt, args.n, args.t, args.c)
        pr(f"  prefill logits: RMSE={r['logit_rmse']:.5f}  KL={r['logit_kl']:.6f}  top-1={'match' if r['top1'] else 'DIFF'}")
        pr(f"  GEN_TOKENS fp32: {r['gen_a']}")
        pr(f"  GEN_TOKENS  q8 : {r['gen_b']}")
        pr(f"  generated-token match: {r['gen_match']}/{r['gen_n']}")
        # Quality bar: first-token top-1 should match; RMSE should be small
        if not r["top1"]:
            e2e_ok = False
            pr("  FAIL: prefill top-1 token differs")
        if r["logit_rmse"] > 0.5:
            e2e_ok = False
            pr(f"  FAIL: logit RMSE {r['logit_rmse']:.5f} > 0.5")
        if r["gen_n"] and r["gen_match"] < r["gen_n"]:
            pr("  note: later tokens may diverge; first-token agreement is the tight check")
        pr("")
    else:
        pr("End-to-end Linux comparison skipped (pass --bin-fp32 and --bin-q8).")
        pr("")

    pr("RESULT: " + ("OK" if e2e_ok else "FAIL"))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
    return 0 if e2e_ok else 1


if __name__ == "__main__":
    sys.exit(main())
