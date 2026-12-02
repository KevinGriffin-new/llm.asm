#!/usr/bin/env python3
"""
QEMU boot smoke test for the asm-llm bare-metal OS (Phase 2), driven over serial.

  banner   : boot, wait for the first `asm-llm> ` prompt, check the banner.
  gen      : boot with a batch prompt (prompt=... shutdown=1), check the banner,
             the generated text and the prefill/decode stats lines.
  single   : check that the one-session help omits session commands.
  sessions : check independent KV histories (requires CHAT_SESSIONS >= 2 build).
  samp     : check the sampling / system prompt / QoL commands (no generation).

Boots either -kernel/-initrd (default) or a GRUB ISO (--iso). Uses KVM when
available (--accel kvm, -cpu host) or TCG (--accel tcg, -cpu max; very slow).

Examples:
  scripts/test_qemu_boot.py gen --model models/qwen3-0.6b-q8_0.asmbin \
      --expect-model Qwen3-0.6B --accel kvm --expect-text assist
  scripts/test_qemu_boot.py banner --iso build/asm-llm-os.iso --accel kvm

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
    else:
        cmd += ["-kernel", a.kernel, "-initrd", a.model]
        if a.mode == "gen":
            cmd += ["-append", f'prompt="{a.prompt}" max_tokens={a.max_tokens} think=0 shutdown=1']
        elif a.mode in ("single", "sessions"):
            cmd += ["-append", f"max_tokens={a.max_tokens} print_tokens=1"]
    if a.mode in ("single", "sessions"):
        cmd += [
            "-display", "none", "-no-reboot", "-monitor", "none", "-serial", "stdio",
            "-device", "isa-debug-exit,iobase=0x501,iosize=0x02",
        ]
    else:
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


GEN_TOKENS_RE = re.compile(rb"GEN_TOKENS:([0-9,]*)")

# Session 1 history, a different session-2 prompt that would overwrite the low
# KV positions if the sessions shared one cache, then a follow-up in session 1.
SESSION_A = "My favourite colour is green. Reply with one word."
SESSION_X = "Write a short poem about the ocean and the moon at night."
SESSION_B = "What is my favourite colour?"


def run_repl(cmd, timeout, lines):
    """Boot the REPL, send each line, and return (serial log, per-line output, rc)."""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=0)
    buf = bytearray()

    def wait_for(needle, start, deadline):
        while needle not in buf[start:]:
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError(
                    f"timed out waiting for {needle!r}; serial tail={bytes(buf[-2000:])!r}"
                )
            ready, _, _ = select.select([p.stdout], [], [], min(left, 0.5))
            if ready:
                data = os.read(p.stdout.fileno(), 65536)
                if not data:
                    raise RuntimeError(
                        f"QEMU exited early ({p.poll()}); serial tail={bytes(buf[-2000:])!r}"
                    )
                buf.extend(data)

    try:
        wait_for(b"asm-llm> ", 0, time.time() + timeout)
        outputs = []
        for line in lines:
            start = len(buf)
            p.stdin.write(line.encode() + b"\n")
            p.stdin.flush()
            wait_for(b"asm-llm> ", start, time.time() + timeout)
            outputs.append(bytes(buf[start:]))
        p.stdin.write(b"/quit\n")
        p.stdin.flush()
        p.wait(timeout=20)
        return bytes(buf), outputs, p.returncode
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def gen_tokens(output, label):
    m = GEN_TOKENS_RE.search(output)
    if m is None:
        raise AssertionError(f"{label}: no GEN_TOKENS line in {output!r}")
    return m.group(1).decode()


def run_session_test(cmd, timeout, single=False):
    """Check single-session commands, or prove multi-session KV isolation.

    Isolation check (greedy decoding, so output is deterministic):
      reference boot: A, B
      session boot  : A, /new, X, /use 1, B, /use 2, /more
    B must produce the same tokens in both boots. If the sessions shared one
    KV cache, X would overwrite session 1's history and B would differ.
    X is cut at max_tokens; after B runs in session 1, /more in session 2 must
    still continue X (the open, cut reply is per-session state).
    """
    t0 = time.time()
    if single:
        buf, (help_output, new_output), rc = run_repl(cmd, timeout, ["/help", "/new"])
        expected = b"Interactive Bare-Metal Chat (/status, /tokens, /more, /clear, /new, /think, /nothink, /bench, /clock, /turbo, /halt, /reboot, /help)"
        if expected not in help_output:
            raise AssertionError(f"single-session help mismatch: {help_output!r}")
        if any(name in help_output for name in (b"/sessions", b"/use")):
            raise AssertionError(f"single-session help exposes session commands: {help_output!r}")
        if b"[chat] history cleared" not in new_output:
            raise AssertionError(f"single-session /new did not clear history: {new_output!r}")
        return buf, time.time() - t0, rc

    ref_buf, ref_out, _ = run_repl(cmd, timeout, [SESSION_A, SESSION_B])
    buf, out, rc = run_repl(cmd, timeout, [SESSION_A, "/new", SESSION_X, "/use 1", SESSION_B,
                                           "/use 2", "/more", "/sessions"])
    first, new_output, second, use_output, third, use2_output, more_output, sessions = out

    if b"created and switched to #2" not in new_output:
        raise AssertionError(f"/new failed: {new_output!r}")
    if b"switched to #1" not in use_output:
        raise AssertionError(f"/use 1 failed: {use_output!r}")
    if b"switched to #2" not in use2_output:
        raise AssertionError(f"/use 2 failed: {use2_output!r}")
    if b"type /more to continue" not in second:
        raise AssertionError(f"session 2 prompt was not cut at max_tokens: {second!r}")
    if b"nothing to continue" in more_output:
        raise AssertionError(f"/more lost session 2's cut reply after a switch: {more_output!r}")
    gen_tokens(more_output, "session 2 /more")
    if b"#2 (current)" not in sessions or b"#1" not in sessions:
        raise AssertionError(f"session listing did not report both sessions: {sessions!r}")
    if b"[kv] pool=" not in sessions:
        raise AssertionError(f"session listing did not report the KV pool: {sessions!r}")

    ref_a, ref_b = gen_tokens(ref_out[0], "reference A"), gen_tokens(ref_out[1], "reference B")
    got_a, got_b = gen_tokens(first, "session A"), gen_tokens(third, "session B")
    if got_a != ref_a:
        raise AssertionError(f"session 1 first turn differs from reference: {got_a} != {ref_a}")
    if got_b != ref_b:
        raise AssertionError(
            f"session 1 history was disturbed by session 2: {got_b} != {ref_b}"
        )
    return ref_buf + buf, time.time() - t0, rc


SAMP_STEPS = [
    ("/help", [b"/temp", b"/greedy", b"/top_p", b"/top_k", b"/seed", b"/max",
               b"/system", b"/stats", b"/ctx"], "help lists the sampling commands"),
    ("/temp", [b"[samp] temp=0.00 (greedy)"], "/temp with no argument shows the greedy default"),
    ("/temp 0.80", [b"[samp] temp=0.80"], "/temp 0.80 is acknowledged"),
    ("/greedy", [b"temp=0.00 (greedy)"], "/greedy turns temperature off"),
    ("/top_p 0.90", [b"top_p=0.90"], "/top_p 0.90 is acknowledged"),
    ("/top_k 40", [b"top_k=40"], "/top_k 40 is acknowledged"),
    ("/seed 7", [b"seed=7"], "/seed 7 is acknowledged"),
    ("/max 32", [b"max=32"], "/max 32 is acknowledged"),
    ("/system You are concise.", [b"[system] set"], "/system sets a prompt"),
    ("/system", [b"[system] You are concise."], "/system with no argument prints it"),
    ("/ctx", [b"[ctx] 0/", b" tokens"], "/ctx shows context usage"),
    ("/stats", [b"[ctx] ", b"[samp] ", b"[system] ", b"[stats] no replies yet"], "/stats prints a status block"),
    ("/clear", [b"type /clear again"], "/clear asks for confirmation"),
    ("/stats", [b"clear cancelled"], "another command cancels the pending /clear"),
    ("/clear", [b"type /clear again"], "/clear asks again"),
    ("/clear", [b"history cleared"], "a second /clear resets the conversation"),
    ("/nope", [b"unknown command"], "an unknown /command is reported, not sent to the model"),
]


def run_samp_test(cmd, timeout):
    t0 = time.time()
    buf, outputs, rc = run_repl(cmd, timeout, [line for line, _, _ in SAMP_STEPS])
    for (line, needles, desc), out in zip(SAMP_STEPS, outputs):
        missing = [n for n in needles if n not in out]
        if missing:
            raise AssertionError(f"{desc}: missing {missing!r} after {line!r} in {out!r}")
        print(f"[test] PASS: {desc}")
    return buf, time.time() - t0, rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["banner", "gen", "single", "sessions", "samp"])
    ap.add_argument("--kernel", default="build/asm-llm-os.elf")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--iso", help="boot this GRUB ISO instead of -kernel/-initrd (banner mode only)")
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
    a = ap.parse_args()

    if a.iso and a.mode != "banner":
        ap.error("--iso supports banner mode only (the ISO's cmdline is fixed at build time)")
    for path in ([a.iso] if a.iso else [a.kernel, a.model]):
        if not os.path.isfile(path):
            print(f"error: missing file: {path}", file=sys.stderr)
            return 2
    if a.accel == "kvm" and not os.access("/dev/kvm", os.R_OK | os.W_OK):
        print("error: --accel kvm but /dev/kvm is not accessible", file=sys.stderr)
        return 2
    timeout = a.timeout or (120 if a.accel == "kvm" else 3600)

    cmd = build_cmd(a)
    print("CMD:", " ".join(cmd), flush=True)
    if a.mode == "samp":
        buf, elapsed, rc = run_samp_test(cmd, timeout)
        if a.log:
            with open(a.log, "wb") as f:
                f.write(buf)
        print(f"[test] elapsed={elapsed:.1f}s qemu_exit={rc}")
        print("[test] RESULT: OK")
        return 0
    if a.mode in ("single", "sessions"):
        buf, elapsed, rc = run_session_test(cmd, timeout, single=a.mode == "single")
        if a.log:
            with open(a.log, "wb") as f:
                f.write(buf)
        if a.mode == "single":
            print("[test] PASS: one-session build omits session commands; /new clears")
        else:
            print("[test] PASS: session 1 output after /new + /use 1 matches a no-switch reference; /more is per-session")
        print(f"[test] elapsed={elapsed:.1f}s qemu_exit={rc}")
        print("[test] RESULT: OK")
        return 0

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
    check(m is not None, "banner has `Model : Qwen3-<N>B <Q8_0|Q4_0> (<MiB> MiB @ <addr>, <L>L, ctx=<N>)`")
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
