#!/usr/bin/env python3
"""Compare speculative-decoding output to greedy decoding, and print accept rates.

Runs the bare-metal OS twice on the same prompt (spec=0, then spec=1) and
checks that GEN_TOKENS are identical. Default is a self-draft (one model
loaded twice, so acceptance should be 100%). Pass --draft for a real
0.6B-draft / 1.7B-target pair.

Examples:
  python3 scripts/test_spec.py --accel kvm --model models/qwen3-0.6b-q4_k.asmbin
  python3 scripts/test_spec.py --accel kvm --ram 4G \\
      --model models/qwen3-1.7b-q4_k.asmbin --draft models/qwen3-0.6b-q4_k.asmbin
"""
from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_qemu_boot as tqb

GEN_RE = re.compile(rb"GEN_TOKENS:([0-9,]+)")
SPEC_RE = re.compile(
    rb"\[asm-llm-os\] spec\s*:\s*accepted (\d+)/(\d+) draft toks \(([0-9.]+)% accept, k=(\d+)\)"
)
DECODE_RE = tqb.DECODE_RE
PREFILL_RE = tqb.PREFILL_RE


def run_one(a, spec: int, log_path: str | None):
    a.spec = spec
    a.spec_off = not spec
    a.print_tokens = True
    a.mode = "gen"
    cmd = tqb.build_cmd(a)
    print("CMD:", " ".join(cmd), flush=True)
    timeout = a.timeout or (180 if a.accel == "kvm" else 3600)
    goal = re.compile(rb"\[asm-llm-os\] boot\s*:")
    buf, seen, rc, elapsed = tqb.run_qemu(cmd, goal, timeout)
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "wb") as f:
            f.write(buf)
    toks = None
    m = GEN_RE.search(buf)
    if m:
        toks = tuple(int(x) for x in m.group(1).split(b",") if x)
    reply = ""
    pm = re.search(
        rb"Prompt: " + re.escape(a.prompt.encode()) + rb"[ \t]*\r?\n(.*?)\r?\n\[asm-llm-os\] prefill",
        buf, re.S,
    )
    if pm:
        reply = pm.group(1).decode("utf-8", "replace").strip()
    prefill = PREFILL_RE.search(buf)
    decode = DECODE_RE.search(buf)
    specm = SPEC_RE.search(buf)
    return {
        "seen": seen,
        "buf": buf,
        "toks": toks,
        "reply": reply,
        "prefill": prefill,
        "decode": decode,
        "spec": specm,
        "elapsed": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", default="build/asm-llm-os.elf")
    ap.add_argument("--model", default="models/qwen3-0.6b-q4_k.asmbin")
    ap.add_argument("--draft", help="draft .asmbin (default: self-draft via spec=1)")
    ap.add_argument("--accel", choices=["kvm", "tcg"], default="kvm")
    ap.add_argument("--ram", default="2G")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=0)
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--spec-k", type=int, default=4)
    ap.add_argument("--log-dir", default="build/ci-logs")
    ap.add_argument("--iso", default=None)
    a = ap.parse_args()
    a.iso = None
    a.disk = None
    a.uefi = False
    a.mode = "gen"

    if a.accel == "kvm" and not os.access("/dev/kvm", os.R_OK | os.W_OK):
        print("error: --accel kvm but /dev/kvm is not accessible", file=sys.stderr)
        return 2
    for path in [a.kernel, a.model] + ([a.draft] if a.draft else []):
        if not os.path.isfile(path):
            print(f"error: missing file: {path}", file=sys.stderr)
            return 2

    os.makedirs(a.log_dir, exist_ok=True)
    failures = []

    def check(cond, msg):
        print(f"[test] {'PASS' if cond else 'FAIL'}: {msg}")
        if not cond:
            failures.append(msg)

    print("=== greedy baseline (spec=0) ===", flush=True)
    base = run_one(a, 0, os.path.join(a.log_dir, "spec-greedy.log"))
    check(base["seen"], "greedy run reached end of generation")
    check(base["toks"] is not None and len(base["toks"]) >= 1, "greedy GEN_TOKENS present")
    if base["decode"]:
        print(f"[test] greedy decode: {base['decode'].group(1).decode()} tok, "
              f"{base['decode'].group(3).decode()} tok/s")
    print(f"[test] greedy reply: {base['reply']!r}")

    print("=== speculative (spec=1, k=%d) ===" % a.spec_k, flush=True)
    spec = run_one(a, 1, os.path.join(a.log_dir, "spec-on.log"))
    check(spec["seen"], "spec run reached end of generation")
    check(spec["toks"] is not None and len(spec["toks"]) >= 1, "spec GEN_TOKENS present")
    if spec["decode"]:
        print(f"[test] spec decode: {spec['decode'].group(1).decode()} tok, "
              f"{spec['decode'].group(3).decode()} tok/s")
    print(f"[test] spec reply: {spec['reply']!r}")

    if base["toks"] is not None and spec["toks"] is not None:
        check(base["toks"] == spec["toks"],
              f"GEN_TOKENS identical ({len(base['toks'])} tokens)")
        if base["toks"] != spec["toks"]:
            print(f"[test] greedy: {base['toks']}")
            print(f"[test] spec  : {spec['toks']}")
    check(base["reply"] == spec["reply"] and bool(base["reply"]),
          "generated text identical to greedy")

    if spec["spec"]:
        acc, prop, pct, k = spec["spec"].groups()
        print(f"[test] acceptance: {acc.decode()}/{prop.decode()} "
              f"({pct.decode()}%), k={k.decode()}")
        if not a.draft:
            # self-draft must accept every proposed token
            check(acc == prop and int(prop) > 0,
                  "self-draft acceptance is 100%")
        else:
            check(int(prop) > 0, "draft proposed at least one token")
    else:
        # self-draft or two-module must print a spec line
        check(False, "spec stats line present")

    if failures:
        print(f"[test] {len(failures)} failure(s)")
        return 1
    print("[test] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
