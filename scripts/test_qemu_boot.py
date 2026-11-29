#!/usr/bin/env python3
"""
QEMU boot smoke test for the asm-llm bare-metal OS (Phase 2), driven over serial.

  banner : boot, wait for the first `asm-llm> ` prompt, check the banner.
  gen    : boot with a batch prompt (prompt=... shutdown=1), check the banner,
           the generated text and the prefill/decode stats lines.
  repl   : boot to the prompt, exercise the new sampling / QoL commands over
           serial (no long generation), then /halt.

Boots -kernel/-initrd (default), a GRUB ISO (--iso), or a partitioned
stick image (--disk; add --uefi to boot it through OVMF). Uses KVM when
available (--accel kvm, -cpu host) or TCG (--accel tcg, -cpu max; very slow).

Examples:
  scripts/test_qemu_boot.py gen --model models/qwen3-0.6b-q8_0.asmbin \
      --expect-model Qwen3-0.6B --accel kvm --expect-text assist
  scripts/test_qemu_boot.py banner --iso build/asm-llm-os.iso --accel kvm
  scripts/test_qemu_boot.py banner --disk build/asm-llm-os-stick.img --accel tcg \
      --expect-model Qwen3-0.6B --expect-quant Q8_0
  scripts/test_qemu_boot.py banner --disk build/asm-llm-os-stick.img --uefi --accel tcg

Exit status 0 = all assertions passed, 1 = assertion failed, 2 = usage/setup.
"""
import argparse
import os
import re
import select
import subprocess
import sys
import time

BANNER_RE = re.compile(
    rb"Model\s*:\s*(Qwen3-[0-9.]+B) (Q(?:8_0|4_0|4_K)(?:-all|-mix)?) \((\d+) MiB @ (0x[0-9a-fA-F]+), (\d+)L, ctx=(\d+)\)"
)
CPU_RE = re.compile(rb"CPU\s*:\s*([^\r\n]*)")
SMP_RE = re.compile(rb"SMP\s*:\s*(\d+)/(\d+)\s+x86-64 cores online")
PREFILL_RE = re.compile(rb"\[asm-llm-os\] prefill:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s\)")
DECODE_RE = re.compile(
    rb"\[asm-llm-os\] decode\s*:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s, cores=(\d+)\)"
)


def build_cmd(a):
    cpu = "host" if a.accel == "kvm" else "max"
    accel = ["-enable-kvm"] if a.accel == "kvm" else ["-accel", "tcg,thread=multi"]
    cmd = ["qemu-system-x86_64", *accel, "-cpu", cpu, "-m", a.ram, "-smp", str(a.smp)]
    if a.iso:
        cmd += ["-cdrom", a.iso, "-boot", "d"]
    elif a.disk:
        if a.uefi:
            cmd += [
                "-drive", f"if=pflash,format=raw,readonly=on,file={a._ovmf_code}",
                "-drive", f"if=pflash,format=raw,file={a._ovmf_vars}",
                "-net", "none",
            ]
        cmd += ["-drive", f"file={a.disk},format=raw", "-boot", "order=c"]
    else:
        initrd = a.model
        draft = getattr(a, "draft", None)
        if draft:
            initrd = f"{a.model},{draft}"
        cmd += ["-kernel", a.kernel, "-initrd", initrd]
        if a.mode == "gen":
            extra = ""
            if getattr(a, "spec", None) is not None:
                extra += f" spec={1 if a.spec else 0}"
            if getattr(a, "spec_k", None):
                extra += f" spec_k={a.spec_k}"
            if getattr(a, "print_tokens", False):
                extra += " print_tokens=1"
            cmd += ["-append", f'prompt="{a.prompt}" max_tokens={a.max_tokens} think=0 shutdown=1{extra}']
    cmd += [
        "-display", "none", "-no-reboot",
        "-chardev", "stdio,id=s0,mux=on,signal=off",
        "-serial", "chardev:s0", "-mon", "chardev=s0",
        "-device", "isa-debug-exit,iobase=0x501,iosize=0x02",
    ]
    return cmd


def run_qemu(cmd, goal, timeout):
    """Run QEMU, return (output bytes, goal_seen, exit code, elapsed)."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=0)
    buf, seen = b"", False
    end = t0 + timeout
    while time.time() < end:
        r, _, _ = select.select([p.stdout], [], [], 0.5)
        if r:
            d = os.read(p.stdout.fileno(), 65536)
            if not d:
                break
            sys.stdout.buffer.write(d)
            sys.stdout.buffer.flush()
            buf += d
            if goal.search(buf):
                seen = True
                break
        elif p.poll() is not None:
            break
    if seen:  # drain briefly: gen mode prints the stats lines just before poweroff
        drain_end = time.time() + 3
        while time.time() < drain_end:
            r, _, _ = select.select([p.stdout], [], [], 0.2)
            if r:
                d = os.read(p.stdout.fileno(), 65536)
                if not d:
                    break
                sys.stdout.buffer.write(d)
                buf += d
            elif p.poll() is not None:
                break
    if p.poll() is None:
        p.kill()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    return buf, seen, p.returncode, time.time() - t0


def write_line(proc, line):
    data = (line + "\r").encode()
    proc.stdin.write(data)
    proc.stdin.flush()


def wait_for(proc, buf, pattern, timeout, start=0):
    """Read until pattern matches buf[start:] or timeout. Returns (buf, seen)."""
    end = time.time() + timeout
    if pattern.search(buf[start:]):
        return buf, True
    while time.time() < end:
        r, _, _ = select.select([proc.stdout], [], [], 0.5)
        if r:
            d = os.read(proc.stdout.fileno(), 65536)
            if not d:
                break
            sys.stdout.buffer.write(d)
            sys.stdout.buffer.flush()
            buf += d
            if pattern.search(buf[start:]):
                return buf, True
        elif proc.poll() is not None:
            break
    return buf, False


def run_repl(cmd, timeout):
    """Boot to the prompt, run QoL command checks, /halt. Return (buf, failures, elapsed)."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=0)
    buf = b""
    failures = []
    prompt = re.compile(rb"asm-llm> ")

    def fail(msg):
        print(f"[test] FAIL: {msg}")
        failures.append(msg)

    def ok(msg):
        print(f"[test] PASS: {msg}")

    buf, seen = wait_for(p, buf, prompt, timeout)
    if not seen:
        fail("reached prompt")
        if p.poll() is None:
            p.kill()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        return buf, failures, time.time() - t0
    ok("reached prompt")

    # Each step: send a line, wait for the next prompt (or shutdown)
    steps = [
        ("/help", [b"/temp", b"/greedy", b"/top_p", b"/top_k", b"/seed",
                   b"/system", b"/stats", b"/ctx", b"/max", b"/clear", b"/reload"],
         "help lists the new commands"),
        ("/temp", [b"[samp] temp=", b"(greedy)"], "/temp with no args shows greedy default"),
        ("/temp 0.80", [b"[samp] temp=0.80"], "/temp 0.80 is acknowledged"),
        ("/greedy", [b"greedy"], "/greedy turns temperature off"),
        ("/top_p 0.90", [b"top_p=0.90"], "/top_p 0.90 is acknowledged"),
        ("/top_k 40", [b"top_k=40"], "/top_k 40 is acknowledged"),
        ("/seed 7", [b"seed=7"], "/seed 7 is acknowledged"),
        ("/max 32", [b"max=32"], "/max 32 is acknowledged"),
        ("/system You are concise.", [b"[system] set"], "/system sets a prompt"),
        ("/system", [b"[system] You are concise."], "/system with no args prints it"),
        ("/ctx", [b"[ctx] ", b"kv=q8"], "/ctx shows usage and Q8 KV"),
        ("/stats", [b"[stats]", b"[ctx]"], "/stats prints a status block"),
        ("/clear", [b"type /clear again"], "/clear asks for confirmation"),
        ("/stats", [b"clear cancelled"], "a non-/clear command cancels the pending clear"),
        ("/clear", [b"type /clear again"], "/clear asks again"),
        ("/clear", [b"history cleared"], "second /clear resets the conversation"),
        ("/nope", [b"unknown command"], "unknown /command is rejected"),
    ]
    # After the first prompt we already have buf ending at prompt. For each
    # command we look at NEW output until the next prompt.
    for line, needles, desc in steps:
        start = len(buf)
        write_line(p, line)
        buf, seen = wait_for(p, buf, prompt, min(60, timeout), start=start)
        chunk = buf[start:]
        if not seen:
            fail(f"{desc} (no prompt after {line!r})")
            break
        missing = [n for n in needles if n not in chunk]
        if missing:
            fail(f"{desc} (missing {missing!r} in {chunk!r})")
        else:
            ok(desc)

    write_line(p, "/halt")
    # drain until exit or a few seconds
    drain_end = time.time() + 15
    while time.time() < drain_end and p.poll() is None:
        r, _, _ = select.select([p.stdout], [], [], 0.3)
        if r:
            d = os.read(p.stdout.fileno(), 65536)
            if not d:
                break
            sys.stdout.buffer.write(d)
            buf += d
    if p.poll() is None:
        p.kill()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    return buf, failures, time.time() - t0



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["banner", "gen", "repl"])
    ap.add_argument("--kernel", default="build/asm-llm-os.elf")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--iso", help="boot this GRUB ISO instead of -kernel/-initrd (banner mode only)")
    ap.add_argument("--disk", help="boot this partitioned stick image (banner mode only)")
    ap.add_argument("--uefi", action="store_true",
                    help="boot --disk through OVMF (UEFI) instead of SeaBIOS")
    ap.add_argument("--ovmf-code", default=os.environ.get("OVMF_CODE", "/usr/share/OVMF/OVMF_CODE_4M.fd"),
                    help="OVMF code firmware for --uefi")
    ap.add_argument("--ovmf-vars", default=os.environ.get("OVMF_VARS", "/usr/share/OVMF/OVMF_VARS_4M.fd"),
                    help="OVMF vars template for --uefi (copied to a temp file)")
    ap.add_argument("--accel", choices=["kvm", "tcg"], default="kvm")
    ap.add_argument("--ram", default="2G")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=0, help="seconds (default: 120 kvm / 3600 tcg)")
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--expect-model", help="e.g. Qwen3-0.6B (exact banner model name)")
    ap.add_argument("--expect-quant", help="e.g. Q8_0 or Q4_0 (exact banner weight type)")
    ap.add_argument("--expect-text", help="substring the generated reply must contain")
    ap.add_argument("--sane-reply", action="store_true",
                    help="reply must contain >= 2 words and no control / U+FFFD chars (for lossy quants)")
    ap.add_argument("--min-decode-toks", type=float, default=0.0, help="fail if decode tok/s is lower")
    ap.add_argument("--log", help="write raw serial output here")
    ap.add_argument("--draft", help="second Multiboot module (draft model). If omitted with --spec, the kernel self-drafts")
    ap.add_argument("--spec", action="store_true", help="enable speculative decoding (spec=1)")
    ap.add_argument("--spec-off", action="store_true", help="force spec=0")
    ap.add_argument("--spec-k", type=int, default=0, help="draft tokens per cycle (spec_k=N)")
    ap.add_argument("--print-tokens", action="store_true", help="ask the kernel for GEN_TOKENS")
    a = ap.parse_args()
    if a.spec and a.spec_off:
        ap.error("use only one of --spec / --spec-off")
    a.spec = 1 if a.spec else (0 if a.spec_off else None)

    if a.iso and a.disk:
        ap.error("use only one of --iso and --disk")
    if a.uefi and not a.disk:
        ap.error("--uefi requires --disk")
    if (a.iso or a.disk) and a.mode == "gen":
        ap.error("--iso/--disk support banner mode only (the image cmdline is fixed at build time)")
    if a.iso:
        needed = [a.iso]
    elif a.disk:
        needed = [a.disk]
    else:
        needed = [a.kernel, a.model]
        if getattr(a, "draft", None):
            needed.append(a.draft)
    for path in needed:
        if not os.path.isfile(path):
            print(f"error: missing file: {path}", file=sys.stderr)
            return 2
    a._ovmf_code = a._ovmf_vars = None
    if a.uefi:
        for label, path in (("OVMF code", a.ovmf_code), ("OVMF vars", a.ovmf_vars)):
            if not os.path.isfile(path):
                print(f"error: --uefi needs {label} at {path}", file=sys.stderr)
                return 2
        import shutil, tempfile
        vf = tempfile.NamedTemporaryFile(prefix="ovmf-vars-", suffix=".fd", delete=False)
        vf.close()
        shutil.copyfile(a.ovmf_vars, vf.name)
        a._ovmf_code = a.ovmf_code
        a._ovmf_vars = vf.name
    if a.accel == "kvm" and not os.access("/dev/kvm", os.R_OK | os.W_OK):
        print("error: --accel kvm but /dev/kvm is not accessible", file=sys.stderr)
        return 2
    timeout = a.timeout or (120 if a.accel == "kvm" else 3600)

    cmd = build_cmd(a)
    print("CMD:", " ".join(cmd), flush=True)
    if a.mode == "repl":
        buf, failures, elapsed = run_repl(cmd, timeout)
        rc = 0
        if a.log:
            with open(a.log, "wb") as f:
                f.write(buf)
        def check(cond, msg):
            print(f"[test] {'PASS' if cond else 'FAIL'}: {msg}")
            if not cond:
                failures.append(msg)
        m = BANNER_RE.search(buf)
        check(m is not None, "banner has `Model : Qwen3-<N>B <Q8_0|Q4_0|Q4_K>[-mix|-all] (<MiB> MiB @ <addr>, <L>L, ctx=<N>)`")
        if m:
            name, quant, mib, _, layers, ctx = m.groups()
            print(f"[test] banner: model={name.decode()} quant={quant.decode()} size={mib.decode()} MiB layers={layers.decode()} ctx={ctx.decode()}")
            if a.expect_quant:
                check(quant.decode() == a.expect_quant,
                      f"banner weight type is {a.expect_quant} (got {quant.decode()})")
            if a.expect_model:
                check(name.decode() == a.expect_model,
                      f"banner model is {a.expect_model} (got {name.decode()})")
            check(ctx.decode() == "4096", f"default ctx is 4096 (got {ctx.decode()})")
        check(b"Q8 KV" in buf or b"FP32 KV" in buf, "banner has a Cache line")
        print(f"[test] elapsed={elapsed:.1f}s qemu_exit={rc}")
        print("[test] RESULT:", "FAIL" if failures else "OK")
        return 1 if failures else 0

    goal = re.compile(rb"asm-llm> " if a.mode == "banner" else rb"\[asm-llm-os\] boot\s*:")
    buf, seen, rc, elapsed = run_qemu(cmd, goal, timeout)
    if a.log:
        with open(a.log, "wb") as f:
            f.write(buf)

    failures = []

    def check(cond, msg):
        print(f"[test] {'PASS' if cond else 'FAIL'}: {msg}")
        if not cond:
            failures.append(msg)

    check(seen, f"reached {'prompt' if a.mode == 'banner' else 'end of generation'} within {timeout}s")
    m = BANNER_RE.search(buf)
    check(m is not None, "banner has `Model : Qwen3-<N>B <Q8_0|Q4_0|Q4_K>[-mix|-all] (<MiB> MiB @ <addr>, <L>L, ctx=<N>)`")
    if m:
        name, quant, mib, _, layers, ctx = m.groups()
        print(f"[test] banner: model={name.decode()} quant={quant.decode()} size={mib.decode()} MiB layers={layers.decode()} ctx={ctx.decode()}")
        if a.expect_quant:
            check(quant.decode() == a.expect_quant,
                  f"banner weight type is {a.expect_quant} (got {quant.decode()})")
        if a.expect_model:
            check(name.decode() == a.expect_model,
                  f"banner model is {a.expect_model} (got {name.decode()})")
    c = CPU_RE.search(buf)
    check(c is not None, "banner has a CPU line")
    if c:
        print(f"[test] cpu: {c.group(1).decode(errors='replace').strip()}")
        check(b"AVX2" in c.group(1), "CPU line reports AVX2")
    s = SMP_RE.search(buf)
    check(s is not None and s.group(1) == s.group(2) and int(s.group(1)) == a.smp,
          f"all {a.smp} cores online")

    if a.mode == "gen":
        pm = re.search(rb"Prompt: " + re.escape(a.prompt.encode()) + rb"[ \t]*\r?\n(.*?)\r?\n\[asm-llm-os\] prefill",
                       buf, re.S)
        reply = pm.group(1).decode("utf-8", "replace").strip() if pm else ""
        print(f"[test] reply: {reply!r}")
        check(bool(reply), "model produced a non-empty reply")
        if a.expect_text:
            check(a.expect_text.lower() in reply.lower(), f"reply contains {a.expect_text!r}")
        if a.sane_reply:
            words = re.findall(r"[A-Za-z]{2,}", reply)
            bad = sum(1 for ch in reply if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\t\n\r"))
            check(len(words) >= 2 and bad == 0,
                  f"reply looks sane (>= 2 words, no control/replacement chars; got {len(words)} words, {bad} bad)")
        pf, dc = PREFILL_RE.search(buf), DECODE_RE.search(buf)
        check(pf is not None, "prefill stats line present")
        check(dc is not None, "decode stats line present")
        if pf:
            print(f"[test] prefill: {pf.group(1).decode()} tok, {pf.group(3).decode()} tok/s")
        if dc:
            n, tps = int(dc.group(1)), float(dc.group(3))
            print(f"[test] decode : {n} tok, {tps} tok/s, cores={dc.group(4).decode()}")
            check(n == a.max_tokens, f"decoded exactly max_tokens={a.max_tokens} tokens (got {n})")
            if a.min_decode_toks:
                check(tps >= a.min_decode_toks, f"decode >= {a.min_decode_toks} tok/s (got {tps})")

    print(f"[test] elapsed={elapsed:.1f}s qemu_exit={rc}")
    print("[test] RESULT:", "FAIL" if failures else "OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
