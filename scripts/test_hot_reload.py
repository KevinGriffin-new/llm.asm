#!/usr/bin/env python3
"""
QEMU test for the serial hot-reload loader (/reload), driven over a TCP serial.

Boots kernel A with the model, runs a prompt, then:
  1. sends kernel B with a wrong whole-image CRC   -> HR:FAIL, A keeps running
  2. sends kernel B, corrupting block 1 once       -> HR:NAK 1, resend, B boots (#1)
  3. sends kernel C                                -> C boots (#2)
After every step a prompt must still generate the same text, and the model
address in the banner must not change (the model is never reloaded).

  scripts/test_hot_reload.py --kernel-a build/asm-llm-os.elf \
      --kernel-b build-hr2/asm-llm-os.elf --build-b hr-test2 \
      --kernel-c build-hr3/asm-llm-os.elf --build-c hr-test3 --accel kvm

Exit 0 = pass, 1 = assertion failed, 2 = setup error.
"""
import argparse
import os
import re
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from send_kernel import Link, hot_reload  # noqa: E402

MODEL_RE = re.compile(rb"Model\s*:\s*(Qwen3-[0-9.]+B) Q(?:8_0|4_0|4_K)(?:-all|-mix)? \((\d+) MiB @ (0x[0-9a-fA-F]+)")
DECODE_RE = re.compile(rb"\[asm-llm-os\] decode\s*:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel-a", default="build/asm-llm-os.elf")
    ap.add_argument("--kernel-b", required=True)
    ap.add_argument("--build-b", required=True, help="BUILD_ID expected in kernel B's banner")
    ap.add_argument("--kernel-c", required=True)
    ap.add_argument("--build-c", required=True)
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--accel", choices=["kvm", "tcg"], default="kvm")
    ap.add_argument("--ram", default="2G")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--expect-text", default="assist")
    ap.add_argument("--iso", help="boot this GRUB ISO (kernel A + model inside) instead of -kernel/-initrd")
    ap.add_argument("--ovmf", help="OVMF_CODE.fd: boot the ISO with UEFI firmware instead of SeaBIOS")
    ap.add_argument("--gen", choices=["all", "last", "none"], default="all",
                    help="which steps run a generation check (TCG is slow: 'last' or 'none')")
    ap.add_argument("--reboot-at-end", action="store_true", help="finish with /reboot (QEMU -no-reboot exits)")
    ap.add_argument("--log", help="write the raw serial transcript here")
    a = ap.parse_args()
    for f in ((a.iso,) if a.iso else (a.kernel_a, a.model)) + (a.kernel_b, a.kernel_c):
        if not os.path.isfile(f):
            print(f"error: missing {f}", file=sys.stderr)
            return 2
    tcg = a.accel == "tcg"
    t_boot = 3600 if tcg else 120
    t_gen = 3600 if tcg else 120

    port = free_port()
    cmd = ["qemu-system-x86_64"] + (["-accel", "tcg,thread=multi", "-cpu", "max"] if tcg
                                    else ["-enable-kvm", "-cpu", "host"])
    cmd += ["-m", a.ram, "-smp", str(a.smp)]
    if a.iso:  # the ISO's GRUB cmdline is fixed at build time (mkiso.sh CMDLINE)
        if a.ovmf:
            cmd += ["-drive", f"if=pflash,format=raw,readonly=on,file={a.ovmf}"]
        cmd += ["-cdrom", a.iso, "-boot", "d"]
    else:
        cmd += ["-kernel", a.kernel_a, "-initrd", a.model, "-append", f"max_tokens={a.max_tokens} think=0"]
    cmd += ["-display", "none", "-no-reboot", "-monitor", "none",
            "-serial", f"tcp:127.0.0.1:{port},server=on,wait=on",
            "-device", "isa-debug-exit,iobase=0x501,iosize=0x02"]
    print("[test] " + " ".join(cmd), flush=True)
    t_start = time.time()
    q = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    link = None
    for _ in range(300):  # up to ~60 s: a loaded host (or TCG) can be slow to open the socket
        try:
            link = Link(f"socket://127.0.0.1:{port}", 115200)
            break
        except Exception:  # noqa: BLE001
            if q.poll() is not None:
                break
            time.sleep(0.2)
    if link is None:
        print("error: cannot connect to QEMU serial", file=sys.stderr)
        if q.poll() is not None:
            print(q.stderr.read().decode(errors="replace"), file=sys.stderr)
        q.kill()
        return 2

    failures = []
    results = {}

    def check(cond, what):
        print(f"\n[test] {'PASS' if cond else 'FAIL'}: {what}", flush=True)
        if not cond:
            failures.append(what)
        return cond

    def prompt(label, last=False):
        if a.gen == "none" or (a.gen == "last" and not last):
            link.drain(0.2)
            link.send(b"/nothink\r")
            ok = link.expect(rb"\[mode\] think=0", 60) is not None
            link.expect(rb"asm-llm> ", 30)
            check(ok, f"{label}: console answers /nothink")
            return b""
        link.drain(0.2)
        link.send(a.prompt.encode() + b"\r")
        start = link.pos
        m = link.expect(DECODE_RE, t_gen)
        out = link.buf[start:link.pos]
        link.expect(rb"asm-llm> ", 30)
        ok = m is not None and a.expect_text.encode() in out
        check(ok, f"{label}: prompt {a.prompt!r} generates text containing {a.expect_text!r}"
              + (f" (decode {m.group(3).decode()} tok/s)" if m else ""))
        return out

    try:
        m = link.expect(MODEL_RE, t_boot)
        if not check(m is not None, "kernel A boots and prints the model banner"):
            raise RuntimeError
        model_addr = m.group(3)
        link.expect(rb"asm-llm> ", t_boot)
        results["cold_boot_s"] = time.time() - t_start
        print(f"\n[test] cold boot (QEMU start -> prompt): {results['cold_boot_s']:.2f} s "
              f"(model @ {model_addr.decode()})", flush=True)
        prompt("kernel A")

        # 1. Corrupted image: must be rejected, old kernel keeps working
        r = hot_reload(link, a.kernel_b, corrupt_image=True, boot_timeout=t_boot)
        check(not r["ok"] and "crc" in r["reason"], f"corrupted image rejected ({r['reason']})")
        link.send(b"\r")
        check(link.expect(rb"asm-llm> ", 30) is not None, "old kernel still answers after the rejected image")
        prompt("kernel A after rejected reload")

        # 2. Kernel B, block 1 corrupted once -> NAK + resend, then boots as #1
        r = hot_reload(link, a.kernel_b, corrupt_block=1, boot_timeout=t_boot)
        results["reload1"] = r
        check(r["ok"], "hot reload #1 (kernel B) completes")
        check(r["resends"] >= 1, f"corrupted block was NAKed and resent ({r['resends']} resend(s))")
        check(r.get("build") == a.build_b, f"kernel B banner shows Build : {a.build_b} (got {r.get('build')})")
        check(r.get("gen") == 1, f"banner reports hot-reload #1 (got {r.get('gen')})")
        mb = MODEL_RE.search(r.get("banner", b""))
        check(mb is not None and mb.group(3) == model_addr,
              f"model address unchanged ({mb.group(3).decode() if mb else None} == {model_addr.decode()})")
        prompt("kernel B")

        # 3. Kernel C -> #2
        r = hot_reload(link, a.kernel_c, boot_timeout=t_boot)
        results["reload2"] = r
        check(r["ok"], "hot reload #2 (kernel C) completes")
        check(r.get("build") == a.build_c, f"kernel C banner shows Build : {a.build_c} (got {r.get('build')})")
        check(r.get("gen") == 2, f"banner reports hot-reload #2 (got {r.get('gen')})")
        mb = MODEL_RE.search(r.get("banner", b""))
        check(mb is not None and mb.group(3) == model_addr, "model address unchanged after the second reload")
        prompt("kernel C", last=True)
        if a.reboot_at_end:
            link.drain(0.2)
            link.send(b"/reboot\r")
            seen = link.expect(rb"Rebooting", 30) is not None
            try:
                rc = q.wait(timeout=60)
            except subprocess.TimeoutExpired:
                rc = None
            # -no-reboot: a reset makes QEMU exit with status 0 (a poweroff via
            # isa-debug-exit would exit non-zero); the serial echo can be lost
            # when QEMU exits, so the exit status is what counts.
            check(rc == 0, f"/reboot still resets the machine after two hot reloads "
                  f"(QEMU exited rc={rc}, 'Rebooting' seen={seen})")
    except RuntimeError:
        pass
    finally:
        if a.log:
            with open(a.log, "wb") as f:
                f.write(link.buf)
        q.kill()
        q.wait()

    print("\n[test] summary:")
    if "cold_boot_s" in results:
        print(f"  cold boot to prompt      : {results['cold_boot_s']:.2f} s")
    for k in ("reload1", "reload2"):
        r = results.get(k)
        if r and r.get("ok"):
            print(f"  {k}: transfer {r['bytes']} B in {r['xfer_s']:.2f} s, resends={r['resends']}, "
                  f"prompt {r['ready_s']:.2f} s after HR:DONE, kernel handoff->ready {r['handoff_ms']} ms")
    print(f"  result: {'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
