#!/usr/bin/env python3
"""
Back-to-back QEMU/KVM speed comparison of several .asmbin models on the SAME
machine (CI runners differ, so tok/s is only comparable within one job).

Each round boots every model once (order alternates per round) with
scripts/test_qemu_boot.py gen and parses the kernel's own prefill/decode
stats. Prints a table of medians (and writes it to $GITHUB_STEP_SUMMARY).

usage: scripts/ci_bench.py --models a.asmbin b.asmbin [--rounds 3] [--max-tokens 64]
"""
import argparse
import os
import re
import statistics
import subprocess
import sys

PREFILL_RE = re.compile(r"\[asm-llm-os\] prefill:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s\)")
DECODE_RE = re.compile(r"\[asm-llm-os\] decode\s*:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s, cores=(\d+)\)")
BANNER_RE = re.compile(r"Model\s*:\s*(Qwen3-[0-9.]+B \S+) \((\d+) MiB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--kernel", default="build/asm-llm-os.elf")
    ap.add_argument("--accel", default="kvm")
    ap.add_argument("--ram", default="2G")
    ap.add_argument("--smp", type=int, default=os.cpu_count())
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--prompt", default="Write a long story about a lighthouse keeper and a storm.")
    ap.add_argument("--log-dir", default="build/ci-logs")
    a = ap.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)

    res = {m: {"pf": [], "dc": [], "name": "?", "mib": "?", "cores": "?"} for m in a.models}
    for r in range(a.rounds):
        order = a.models if r % 2 == 0 else list(reversed(a.models))
        for m in order:
            log = os.path.join(a.log_dir, f"bench-{os.path.basename(m)}-r{r}.log")
            cmd = [sys.executable, "scripts/test_qemu_boot.py", "gen", "--accel", a.accel, "--kernel", a.kernel,
                   "--model", m, "--ram", a.ram, "--smp", str(a.smp), "--max-tokens", str(a.max_tokens),
                   "--prompt", a.prompt, "--log", log]
            p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            out = p.stdout
            pf, dc, bn = PREFILL_RE.search(out), DECODE_RE.search(out), BANNER_RE.search(out)
            if not (pf and dc):
                print(out[-3000:])
                sys.exit(f"bench run failed for {m} (round {r})")
            res[m]["pf"].append(float(pf.group(3)))
            res[m]["dc"].append(float(dc.group(3)))
            res[m]["cores"] = dc.group(4)
            if bn:
                res[m]["name"], res[m]["mib"] = bn.group(1), bn.group(2)
            print(f"round {r} {os.path.basename(m)}: prefill {pf.group(3)} tok/s ({pf.group(1)} tok), "
                  f"decode {dc.group(3)} tok/s ({dc.group(1)} tok, cores={dc.group(4)})", flush=True)

    base = a.models[0]
    lines = ["| model | banner | size | prefill tok/s | decode tok/s | decode vs first |",
             "|---|---|---:|---:|---:|---:|"]
    bdc = statistics.median(res[base]["dc"])
    for m in a.models:
        pf, dc = statistics.median(res[m]["pf"]), statistics.median(res[m]["dc"])
        lines.append(f"| {os.path.basename(m)} | {res[m]['name']} | {res[m]['mib']} MiB | {pf:.2f} | {dc:.2f} | "
                     f"{dc / bdc:.2f}x |")
    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    table = (f"### QEMU/KVM bench: {a.rounds} rounds, {a.max_tokens} decode tokens, {a.smp} cores, medians\n"
             f"Host CPU: {cpu}\n\n" + "\n".join(lines) + "\n")
    print("\n" + table)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
