#!/usr/bin/env python3
"""
QEMU boot smoke test for the asm-llm bare-metal OS (Phase 2), driven over serial.

  banner   : boot, wait for the first `asm-llm> ` prompt, check the banner.
  gen      : boot with a batch prompt (prompt=... shutdown=1), check the banner,
             the generated text and the prefill/decode stats lines.
  hist     : check Up/Down line history and escape sequences over serial.
  single   : check that the one-session help omits session commands.
  sessions : check independent KV histories (requires CHAT_SESSIONS >= 2 build).
  samp     : check the sampling, /system and /stats commands (no generation).

Boots either -kernel/-initrd (default) or a GRUB ISO (--iso). Uses KVM when
available (--accel kvm, -cpu host), TCG (--accel tcg, -cpu max; very slow),
or Windows Hypervisor Platform (--accel whpx, -cpu max -accel whpx,kernel-irqchip=off).

Examples:
  scripts/test_qemu_boot.py gen --model models/qwen3-0.6b-q8_0.asmbin \
      --expect-model Qwen3-0.6B --accel kvm --expect-text assist
  scripts/test_qemu_boot.py banner --iso build/asm-llm-os.iso --accel kvm

Exit status 0 = all assertions passed, 1 = assertion failed, 2 = usage/setup.
"""
import argparse
import os
import re
import subprocess
import sys
import threading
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
    if a.accel == "kvm":
        cpu, accel = "host", ["-enable-kvm"]
    elif a.accel == "whpx":
        cpu, accel = "max", ["-accel", "whpx,kernel-irqchip=off"]
    else:
        cpu, accel = "max", ["-accel", "tcg,thread=multi"]
    cmd = ["qemu-system-x86_64", *accel, "-cpu", a.cpu or cpu, "-m", a.ram, "-smp", str(a.smp)]
    if a.iso:
        cmd += ["-cdrom", a.iso, "-boot", "d"]
    else:
        cmd += ["-kernel", a.kernel, "-initrd", a.model]
        if a.mode == "gen":
            raw = " raw=1" if a.raw else ""
            cmd += ["-append", f'prompt="{a.prompt}" max_tokens={a.max_tokens} think=0 shutdown=1{raw}']
        elif a.mode in ("single", "sessions", "hist"):
            cmd += ["-append", f"max_tokens={a.max_tokens} print_tokens=1"]
    if a.mode in ("single", "sessions", "hist"):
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


class PipeReader:
    """Collect a subprocess pipe on a background thread.

    select() only accepts sockets on Windows, so the QEMU serial output is read
    by a thread instead; the same code then runs on Linux and Windows.
    """

    def __init__(self, pipe, echo=False):
        self.buf = bytearray()
        self.eof = False
        self._cond = threading.Condition()
        self._fd = pipe.fileno()
        self._echo = echo
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            try:
                data = os.read(self._fd, 65536)
            except OSError:
                data = b""
            if self._echo and data:
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            with self._cond:
                if data:
                    self.buf.extend(data)
                else:
                    self.eof = True
                self._cond.notify_all()
            if not data:
                return

    def wait(self, pred, deadline):
        """Wait until pred(buf) is true; False on EOF or at the deadline."""
        with self._cond:
            while not pred(self.buf):
                left = deadline - time.time()
                if self.eof or left <= 0:
                    return False
                self._cond.wait(min(left, 0.5))
            return True

    def size(self):
        with self._cond:
            return len(self.buf)

    def data(self, start=0):
        with self._cond:
            return bytes(self.buf[start:])

    def join(self, timeout=5):
        self._thread.join(timeout)


def run_qemu(cmd, goal, timeout):
    """Run QEMU, return (output bytes, goal_seen, exit code, elapsed)."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=0)
    reader = PipeReader(p.stdout, echo=True)
    seen = reader.wait(lambda b: goal.search(b) is not None, t0 + timeout)
    if seen:  # drain briefly: gen mode prints the stats lines just before poweroff
        reader.wait(lambda b: False, time.time() + 3)
    if p.poll() is None:
        p.kill()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    reader.join()
    return reader.data(), seen, p.returncode, time.time() - t0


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
    reader = PipeReader(p.stdout)

    def wait_for(needle, start, deadline):
        if reader.wait(lambda b: needle in b[start:], deadline):
            return
        tail = reader.data()[-2000:]
        if reader.eof:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise RuntimeError(f"QEMU exited early ({p.poll()}); serial tail={tail!r}")
        raise TimeoutError(f"timed out waiting for {needle!r}; serial tail={tail!r}")

    def send(data):
        # QEMU's stdio chardev on Windows drops bytes that arrive faster than the
        # guest UART takes them, so type the line one byte at a time there.
        if sys.platform != "win32":
            p.stdin.write(data)
            p.stdin.flush()
            return
        for i in range(len(data)):
            p.stdin.write(data[i:i + 1])
            p.stdin.flush()
            time.sleep(0.005)

    try:
        wait_for(b"asm-llm> ", 0, time.time() + timeout)
        outputs = []
        for line in lines:
            start = reader.size()
            # A (text, terminator) pair sends the line with a chosen terminator,
            # e.g. a bare CR; a plain string ends in LF.
            text, term = line if isinstance(line, tuple) else (line, "\n")
            send(text.encode() + term.encode())
            wait_for(b"asm-llm> ", start, time.time() + timeout)
            outputs.append(reader.data(start))
        send(b"/quit\n")
        p.wait(timeout=20)
        reader.join()
        return reader.data(), outputs, p.returncode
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


UP, DOWN = "\x1b[A", "\x1b[B"
CYR = "\u0416\u0436" * 4          # eight two-byte letters: 16 bytes, 8 cells
BS_SEQ = b"\x08 \x08"             # what the console echoes to erase one cell
TOKENS_RE = re.compile(rb"Prompt tokens: (\d+)")


def run_hist_test(cmd, timeout):
    """Up/Down history over serial (ANSI arrows), without generating.

    Every line is a /tokens command, so each output carries a token count that
    says which text actually ran.
    """
    t0 = time.time()
    lines = [
        "/tokens x, y, z",                   # 0: history = ["x, y, z"]
        "/tokens a",                         # 1: reference count for "a"
        "/tokens x, y, z",                   # 2: reference count for "x, y, z"
        "/tokens a" + UP + DOWN,             # 3: Down past the newest entry restores the draft
        UP,                                  # 4: newest entry ("/tokens a" from 3)
        UP + UP,                             # 5: one older ("/tokens x, y, z")
        UP + UP + DOWN,                      # 6: "a", then "x, y, z" (from 5) again
        "/tokens a\x1b[1;5C",                # 7: CSI with parameters is consumed whole
        "/tok\x1bens a",                     # 8: ESC + a plain byte: the byte is typed
        "\x1bOA",                            # 9: SS3 Up (application cursor mode)
        "/tokens " + CYR,                    # 10: reference count for the multi-byte line
        UP + DOWN + "/tokens a",             # 11: erasing a recalled multi-byte line
        "/tokens " + CYR + UP,               # 12: recall over a typed multi-byte line
        ("/tokens x, y, z", "\r"),           # 13: submitted with a bare CR
        (UP, "\n"),                          # 14: Up, then an LF-only Enter submits it
        ("/tokens a", "\r"),                 # 15: bare CR again
        (UP + "\x1bOB" + UP, "\n"),         # 16: same through ESC O A/B, then LF
    ]
    buf, outs, rc = run_repl(cmd, timeout, lines)

    def count(i):
        m = TOKENS_RE.search(outs[i])
        if not m:
            raise AssertionError(f"line {i} {lines[i]!r} did not run /tokens: {outs[i]!r}")
        return int(m.group(1))

    n_a, n_long = count(1), count(2)
    n_cyr = count(10)
    if n_cyr in (n_a, n_long):
        raise AssertionError(f"the multi-byte line gives the same count ({n_cyr}) as another; the test cannot tell them apart")
    if n_a == n_long:
        raise AssertionError(f"'a' and 'x, y, z' give the same count ({n_a}); the test cannot tell them apart")
    checks = [
        (3, n_a, "Up then Down restores the line being typed (not stale bytes after it)"),
        (4, n_a, "Up recalls the newest line"),
        (5, n_long, "Up twice recalls the line before it"),
        (6, n_long, "Down moves back to the newer line"),
        (7, n_a, "an escape sequence with parameters adds nothing to the line"),
        (8, n_a, "a byte after a lone ESC is typed, not swallowed"),
        (9, n_a, "ESC O A is Up too"),
        (11, n_a, "Up then Down over a multi-byte line, then typing, runs the typed line"),
        (12, n_a, "Up over a typed multi-byte line recalls the newest line"),
        (14, n_long, "Up after a bare-CR submit, then an LF Enter, runs the recalled line"),
        (16, n_a, "ESC [ A / ESC O B after a bare-CR submit, then an LF Enter, runs the recalled line"),
    ]
    for i, want, desc in checks:
        got = count(i)
        if got != want:
            raise AssertionError(f"{desc}: {lines[i]!r} gave {got} tokens, expected {want}; output {outs[i]!r}")
        print(f"[test] PASS: {desc}")
    # Recall erases one cell per displayed character, not one per UTF-8 byte:
    # 8 cells of "/tokens " + 8 Cyrillic letters (24 bytes) is 16 erases, not 24.
    for i, want in ((11, 16), (12, 16)):
        got = outs[i].count(BS_SEQ)
        if got != want:
            raise AssertionError(f"line {i}: {got} cell erases for a multi-byte line, expected {want} "
                                 f"(one per displayed character, not per byte): {outs[i]!r}")
    print("[test] PASS: recall erases one cell per displayed character, not per UTF-8 byte")
    if b"/tokens a," in outs[3]:
        raise AssertionError(f"stale byte after the draft: {outs[3]!r}")
    if b"1;5" in outs[7] or b"5C" in outs[7]:
        raise AssertionError(f"escape parameters leaked into the line: {outs[7]!r}")
    return buf, time.time() - t0, rc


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
    ("/temp 99", [b"[samp] temp=2.00"], "/temp is capped at 2"),
    ("/temp 0.0000001", [b"temp=0.00 (greedy)"], "/temp below 0.01 means greedy"),
    ("/temp 1" + "0" * 40, [b"[samp] temp=2.00"], "/temp that overflows f32 is capped at 2"),
    ("/temp -1", [b"temp=0.00 (greedy)"], "/temp -1 means greedy"),
    ("/top_p 5", [b"top_p=1.00"], "/top_p is capped at 1"),
    ("/top_p 0", [b"top_p=0.01"], "/top_p is at least 0.01"),
    ("/temp 0.80", [b"[samp] temp=0.80"], "/temp 0.80 is acknowledged again"),
    ("/greedy", [b"temp=0.00 (greedy)"], "/greedy turns temperature off"),
    ("/top_p 0.90", [b"top_p=0.90"], "/top_p 0.90 is acknowledged"),
    ("/top_k 40", [b"top_k=40"], "/top_k 40 is acknowledged"),
    ("/seed 7", [b"seed=7"], "/seed 7 is acknowledged"),
    ("/max 32", [b"max=32"], "/max 32 is acknowledged"),
    ("/system You are concise.", [b"[system] set"], "/system sets a prompt"),
    ("/system", [b"[system] You are concise."], "/system with no argument prints it"),
    ("/ctx", [b"[ctx] 0/", b" tokens"], "/ctx shows context usage"),
    ("/stats", [b"[ctx] ", b"[samp] ", b"[system] ", b"[stats] no replies yet"], "/stats prints a status block"),
    ("/clear", [b"history cleared"], "/clear still resets the conversation at once"),
    ("/system clear", [b"[system] cleared"], "/system clear wipes the prompt"),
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
    ap.add_argument("mode", choices=["banner", "gen", "single", "sessions", "samp", "hist"])
    ap.add_argument("--kernel", default="build/asm-llm-os.elf")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--iso", help="boot this GRUB ISO instead of -kernel/-initrd (banner mode only)")
    ap.add_argument("--accel", choices=["kvm", "tcg", "whpx"], default="kvm")
    ap.add_argument("--cpu", help="QEMU CPU model (default: host for KVM, max otherwise)")
    ap.add_argument("--ram", default="2G")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=0, help="seconds (default: 120 kvm/whpx / 3600 tcg)")
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--raw", action="store_true", help="run the gen prompt without a chat template")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--expect-model", help="e.g. Qwen3-0.6B (exact banner model name)")
    ap.add_argument("--expect-quant", help="e.g. Q8_0 or Q4_0-all (exact banner weight type)")
    ap.add_argument("--expect-isa", choices=["AVX2", "AVX1", "SSE2"], default="AVX2",
                    help="instruction set shown on the CPU banner")
    ap.add_argument("--expect-text", help="substring the generated reply must contain")
    ap.add_argument("--sane-reply", action="store_true",
                    help="reply must contain >= 2 words and no control / U+FFFD chars (for lossy quants)")
    ap.add_argument("--min-decode-toks", type=float, default=0.0, help="fail if decode tok/s is lower")
    ap.add_argument("--log", help="write raw serial output here")
    a = ap.parse_args()

    if a.iso and a.mode != "banner":
        ap.error("--iso supports banner mode only (the ISO's cmdline is fixed at build time)")
    if a.accel == "whpx" and sys.platform not in ("win32", "cygwin", "msys"):
        print(f"error: --accel whpx is only available on Windows (this host is {sys.platform!r})",
              file=sys.stderr)
        return 2
    for path in ([a.iso] if a.iso else [a.kernel, a.model]):
        if not os.path.isfile(path):
            print(f"error: missing file: {path}", file=sys.stderr)
            return 2
    if a.accel == "kvm" and not os.access("/dev/kvm", os.R_OK | os.W_OK):
        print("error: --accel kvm but /dev/kvm is not accessible", file=sys.stderr)
        return 2
    timeout = a.timeout or (3600 if a.accel == "tcg" else 120)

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
        cpu = CPU_RE.search(buf)
        isa = "AVX2+FMA" if a.expect_isa == "AVX2" else a.expect_isa
        if not cpu or f"({isa},".encode() not in cpu.group(1):
            print(f"[test] FAIL: CPU line does not report {a.expect_isa}")
            return 1
        if a.mode == "single":
            print("[test] PASS: one-session build omits session commands; /new clears")
        else:
            print("[test] PASS: session 1 output after /new + /use 1 matches a no-switch reference; /more is per-session")
        print(f"[test] elapsed={elapsed:.1f}s qemu_exit={rc}")
        print("[test] RESULT: OK")
        return 0

    if a.mode == "hist":
        buf, elapsed, rc = run_hist_test(cmd, timeout)
        if a.log:
            with open(a.log, "wb") as f:
                f.write(buf)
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
        isa = "AVX2+FMA" if a.expect_isa == "AVX2" else a.expect_isa
        check(f"({isa},".encode() in c.group(1), f"CPU line reports {a.expect_isa}")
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
