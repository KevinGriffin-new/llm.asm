#!/usr/bin/env python3
"""Regression: tiled prefill stays on after /spec on then /spec off.

Speed is not meaningful under TCG. The kernel prints
  tile=<target>+<draft> fwd=<n>
on the prefill and /stats lines. transformer_prefill_n (n>=2) increments
tile; transformer_forward during the prefill window increments fwd
(the n=1 remainder of a tile, and any leftover token-by-token draft prefill).

After /spec off, draft tile must be 0 and fwd must be only the remainder
(not a second full prompt). After /spec on (self-draft), both target and
draft must use the tiled path.

  python3 scripts/test_spec_tile.py --kernel build/asm-llm-os.elf \\
      --model models/qwen3-0.6b-q8_0.asmbin --accel tcg
"""
from __future__ import annotations

import argparse
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_qemu_boot as tqb

TILE_RE = re.compile(
    rb"tile=(\d+)\+(\d+) fwd=(\d+)"
)
PREFILL_RE = re.compile(
    rb"\[asm-llm-os\] prefill:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s\)"
    rb" tile=(\d+)\+(\d+) fwd=(\d+)"
)
PROMPT = re.compile(rb"asm-llm> ")


def send_wait(p, buf, line, timeout):
    start = len(buf)
    tqb.write_line(p, line)
    buf, seen = tqb.wait_for(p, buf, PROMPT, timeout, start=start)
    return buf, seen, buf[start:]


def parse_tile(chunk):
    m = PREFILL_RE.search(chunk) or TILE_RE.search(chunk)
    if not m:
        return None
    if m.re is PREFILL_RE:
        n, _ms, _tps, tile, draft, fwd = m.groups()
        return {
            "n": int(n),
            "tile": int(tile),
            "draft": int(draft),
            "fwd": int(fwd),
        }
    tile, draft, fwd = m.groups()
    return {"n": None, "tile": int(tile), "draft": int(draft), "fwd": int(fwd)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", default="build/asm-llm-os.elf")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--accel", choices=["kvm", "tcg"], default="kvm")
    ap.add_argument("--ram", default="2G")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=0)
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--log", default="build/ci-logs/spec-tile.log")
    a = ap.parse_args()
    a.mode = "banner"
    a.iso = None
    a.disk = None
    a.uefi = False
    a.draft = None
    a.spec = None
    a.spec_off = False
    a.spec_k = 0
    a.ovmf_code = os.environ.get("OVMF_CODE", "/usr/share/OVMF/OVMF_CODE_4M.fd")
    a.ovmf_vars = os.environ.get("OVMF_VARS", "/usr/share/OVMF/OVMF_VARS_4M.fd")

    if a.accel == "kvm" and not os.access("/dev/kvm", os.R_OK | os.W_OK):
        print("error: --accel kvm but /dev/kvm is not accessible", file=sys.stderr)
        return 2
    if not os.path.isfile(a.kernel) or not os.path.isfile(a.model):
        print("error: missing kernel or model", file=sys.stderr)
        return 2

    timeout = a.timeout or (180 if a.accel == "kvm" else 1800)
    cmd = tqb.build_cmd(a)
    print("CMD:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=0)
    buf = b""
    failures = []

    def check(cond, msg):
        print(f"[test] {'PASS' if cond else 'FAIL'}: {msg}", flush=True)
        if not cond:
            failures.append(msg)

    buf, seen = tqb.wait_for(p, buf, PROMPT, min(120, timeout))
    check(seen, "reached prompt")
    if not seen:
        Path(a.log).write_bytes(buf)
        return 1

    state = {"buf": buf}

    def do(line, tmo=30):
        state["buf"], seen, chunk = send_wait(p, state["buf"], line, tmo)
        return seen, chunk

    seen, chunk = do("/max 1")
    check(seen, "/max 1 returned to prompt")

    def one_gen(label, expect_draft_tiled):
        seen, chunk = do("/new", 30)
        check(seen, f"{label}: /new")
        seen, chunk = do(a.prompt, timeout)
        check(seen, f"{label}: prompt returned to the prompt")
        info = parse_tile(chunk)
        check(info is not None, f"{label}: prefill tile= line present")
        if info is None:
            print(f"[test] chunk tail: {chunk[-400]!r}", flush=True)
            return None
        n, tile, draft, fwd = info["n"], info["tile"], info["draft"], info["fwd"]
        print(f"[test] {label}: n={n} tile={tile}+{draft} fwd={fwd}", flush=True)
        if n is not None:
            check(n >= 2, f"{label}: prompt has at least 2 tokens (got {n})")
            # Almost all tokens should be tiled (remainder is n % PREFILL_TILE, at most 1 if we only
            # emit n=1 leftovers; 13 = 4+4+4+1 -> tile=12, fwd=1).
            check(tile >= n - 3, f"{label}: target used the tiled path ({tile} of {n})")
            check(fwd <= 3 + (0 if not expect_draft_tiled else 3),
                  f"{label}: fwd={fwd} is only the n=1 remainder, not a full token-by-token prefill")
            if expect_draft_tiled:
                check(draft >= n - 3, f"{label}: draft used the tiled path ({draft} of {n})")
                check(abs(draft - tile) <= 1, f"{label}: draft tile count matches target ({draft} vs {tile})")
            else:
                check(draft == 0, f"{label}: draft prefill did not run (draft tile={draft})")
        return info

    # Baseline: spec off, no self-draft yet
    seen, chunk = do("/spec off")
    check(seen and b"[spec] off" in chunk, "/spec off acknowledged")
    base = one_gen("baseline spec off", expect_draft_tiled=False)

    seen, chunk = do("/spec on")
    check(seen and b"[spec] on" in chunk, "/spec on (self-draft) acknowledged")
    on = one_gen("spec on self-draft", expect_draft_tiled=True)

    seen, chunk = do("/spec off")
    check(seen and b"[spec] off" in chunk, "/spec off after on acknowledged")
    off = one_gen("after spec on then off", expect_draft_tiled=False)

    if base and off:
        check(off["draft"] == 0, "after on→off, draft tile is still 0 (no hidden draft prefill)")
        if base["n"] and off["n"]:
            check(abs(off["tile"] - base["tile"]) <= 1,
                  "after on→off, target tile count matches the baseline")

    tqb.write_line(p, "/halt")
    drain = time.time() + 8
    while time.time() < drain and p.poll() is None:
        r, _, _ = select.select([p.stdout], [], [], 0.3)
        if r:
            d = os.read(p.stdout.fileno(), 65536)
            if not d:
                break
            state["buf"] += d
    if p.poll() is None:
        p.kill()
    try:
        p.wait(timeout=5)
    except Exception:
        pass
    Path(os.path.dirname(a.log) or ".").mkdir(parents=True, exist_ok=True)
    Path(a.log).write_bytes(state["buf"])
    if failures:
        print(f"[test] {len(failures)} failure(s)")
        return 1
    print("[test] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
