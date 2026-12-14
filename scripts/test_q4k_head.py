#!/usr/bin/env python3
"""
test_q4k_head.py -- the optional Q4_K LM head (HDR_FLAG_Q4K_HEAD, --lm-head q4k) on a
fabricated checkpoint (scripts/make_synth_hf.py --shape q256), no real weights needed:

  1. --head-quant q4_k writes flag 128, version 4 and a Q4_K [vocab, dim] head at
     off_lm_head after the final norm; scripts/add_q4k_head.py with the same
     checkpoint writes the same file
  2. the Q8_0 path is unchanged: --lm-head q8 gives the same logits as no option, on
     the plain export and (head = the Q8_0 embedding) on the file with a Q4_K head
  3. the file's Q4_K head is the default head of that file, and --dump-lm-head writes
     exactly the bytes stored at off_lm_head
  4. --lm-head q4k on the plain Q8_0 export rebuilds a head in RAM: the dumped bytes
     equal the head that add_q4k_head.py makes from the same Q8_0 rows (no
     --model-dir), except for a few ties in the scale search (the summation order
     differs between NumPy and the assembly), and most positions rank the same
     top token as with the exporter's head (made from the BF16 weights)
  5. refused with exit 2: --lm-head with another value, a Q4_K head flag together
     with the Q4_0 embedding flag, the flag with a zero or misaligned off_lm_head

Usage: test_q4k_head.py --work DIR --engine build/asm-llm
"""

import argparse
import os
import shutil
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPORT = os.path.join(HERE, "export_weights.py")
ADD = os.path.join(HERE, "add_q4k_head.py")
MAKE = os.path.join(HERE, "make_synth_hf.py")

fails = []


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{(': ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


def py(*args):
    r = run([sys.executable, *args])
    if r.returncode:
        sys.exit(f"{args[0]} failed: {r.stderr.decode()[-400:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--engine", required=True)
    a = ap.parse_args()
    w = a.work
    if os.path.exists(w):
        shutil.rmtree(w)
    os.makedirs(w)
    hf = os.path.join(w, "hf")
    py(MAKE, "--out", hf, "--shape", "q256")
    q8 = os.path.join(w, "q8.asmbin")
    hq = os.path.join(w, "q4khead.asmbin")
    ad = os.path.join(w, "added.asmbin")
    py(EXPORT, "--model-dir", hf, "--out", q8)
    py(EXPORT, "--model-dir", hf, "--out", hq, "--head-quant", "q4_k")
    py(ADD, "--in", q8, "--out", ad, "--model-dir", hf)
    ad8 = os.path.join(w, "added-from-q8.asmbin")
    py(ADD, "--in", q8, "--out", ad8)

    with open(hq, "rb") as f:
        hdr = f.read(128)
    ver, = struct.unpack_from("<I", hdr, 4)
    dim, = struct.unpack_from("<I", hdr, 8)
    vocab, = struct.unpack_from("<I", hdr, 32)
    flags, = struct.unpack_from("<I", hdr, 60)
    file_size, off_head = struct.unpack_from("<QQ", hdr, 104)
    row = dim // 2 + dim // 16
    check("export --head-quant q4_k: version 4, flag 128, head offset 64-byte aligned",
          ver == 4 and flags & 128 and off_head % 64 == 0 and off_head > 128, f"v{ver} flags={flags} off={off_head}")
    check("export --head-quant q4_k: the head ends the file", off_head + vocab * row <= file_size < off_head + vocab * row + 64,
          f"{off_head + vocab * row} vs {file_size}")
    with open(hq, "rb") as f:
        f.seek(off_head)
        head_file = f.read(vocab * row)
    check("add_q4k_head.py --model-dir writes the exporter's file", open(hq, "rb").read() == open(ad, "rb").read())

    def eng(model, *extra, logits=None, head=None):
        cmd = [a.engine, "-m", model, "--raw", "-p", "Hello there", "-n", "8", "-t", "2", "--print-tokens", *extra]
        if logits:
            cmd += ["--dump-all-logits", logits]
        if head:
            cmd += ["--dump-lm-head", head]
        return run(cmd)

    def logits(p):
        return np.fromfile(p, dtype=np.float32).reshape(-1, vocab)

    L = {k: os.path.join(w, f"{k}.f32") for k in ("q8", "q8h", "hq", "hqh", "rb")}
    H = {k: os.path.join(w, f"{k}.head") for k in ("hq", "rb")}
    r_q8 = eng(q8, logits=L["q8"])
    r_q8h = eng(q8, "--lm-head", "q8", logits=L["q8h"])
    check("engine loads the plain export", r_q8.returncode == 0, r_q8.stderr.decode()[-200:])
    check("Q8_0 path: --lm-head q8 is the default (same logits and text)",
          r_q8h.returncode == 0 and open(L["q8"], "rb").read() == open(L["q8h"], "rb").read()
          and r_q8.stdout == r_q8h.stdout)
    r_hq = eng(hq, logits=L["hq"], head=H["hq"])
    check("a file with a Q4_K head loads and runs it by default", r_hq.returncode == 0 and b"lm-head" not in r_hq.stderr,
          r_hq.stderr.decode()[-200:])
    check("--dump-lm-head writes the file's head bytes", open(H["hq"], "rb").read() == head_file)
    r_hqh = eng(hq, "--lm-head", "q8", logits=L["hqh"])
    check("file with a Q4_K head, --lm-head q8: the tied Q8_0 embedding is the head again (logits equal the plain export)",
          r_hqh.returncode == 0 and open(L["q8"], "rb").read() == open(L["hqh"], "rb").read())
    r_rb = eng(q8, "--lm-head", "q4k", logits=L["rb"], head=H["rb"])
    check("--lm-head q4k on the plain export rebuilds a head", r_rb.returncode == 0 and b"lm-head: Q4_K" in r_rb.stderr,
          r_rb.stderr.decode()[-200:])
    rb = np.frombuffer(open(H["rb"], "rb").read(), np.uint8)
    with open(ad8, "rb") as f:
        f.seek(off_head)
        fl = np.frombuffer(f.read(vocab * row), np.uint8)
    diff = float(np.mean(rb != fl)) if rb.size == fl.size else 1.0
    check("rebuilt head vs add_q4k_head.py from the same Q8_0 rows: at most 1% of the bytes differ (scale-search ties)",
          diff <= 0.01, f"{diff:.5f}")
    lq, lh, lr = logits(L["q8"]), logits(L["hq"]), logits(L["rb"])
    agree = float(np.mean(np.argmax(lr, 1) == np.argmax(lh, 1)))
    check("rebuilt head and file head: same top token at most positions", agree >= 0.8, f"{agree:.2f}")
    print(f"info: rebuilt vs add_q4k_head.py head bytes differing {diff:.5f}; top-1 agreement rebuilt vs exporter head {agree:.3f}")
    check("a Q4_K head changes the logits (the head is used)", not np.array_equal(lq, lh))

    with open(hq, "rb") as f:
        good = bytearray(f.read())

    def variant(name, flags_set=0, off=None):
        bad = bytearray(good)
        struct.pack_into("<I", bad, 60, flags | flags_set)
        if off is not None:
            struct.pack_into("<Q", bad, 112, off)
        p = os.path.join(w, f"bad-{name}.asmbin")
        with open(p, "wb") as f:
            f.write(bad)
        return eng(p)

    for name, kw in (("q4-embed", dict(flags_set=16)), ("q1", dict(flags_set=64)), ("off0", dict(off=0)), ("misaligned", dict(off=off_head + 8))):
        rr = variant(name, **kw)
        check(f"engine refuses a Q4_K head header with {name} (exit 2)", rr.returncode == 2 and rr.stderr.startswith(b"error:"),
              f"rc={rr.returncode} {rr.stderr[-200:]}")
    rr = eng(q8, "--lm-head", "q5")
    check("--lm-head with an unknown value exits 2", rr.returncode == 2 and b"--lm-head" in rr.stderr, f"rc={rr.returncode}")

    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
