#!/usr/bin/env python3
"""
Hot-reload a new asm-llm OS kernel over the serial console (COM1, 115200 8N1).

The running kernel must have /reload (02-baremetal-os/hotreload.asm). This
script waits for the `asm-llm> ` prompt, types `/reload`, streams the kernel
image in CRC-checked 4 KiB blocks (resending any block the kernel NAKs), and
then prints the new kernel's boot banner. The model stays in RAM, so there is
no USB re-flash and no model reload.

  pip install pyserial
  scripts/send_kernel.py --port /dev/cu.usbserial-XXXX build/asm-llm-os.elf
  scripts/send_kernel.py --port socket://127.0.0.1:4555 build/asm-llm-os.elf   # QEMU -serial tcp:...

The image is built from the ELF's PT_LOAD segments (ELF32 as made by `make os`,
or the ELF64 in build/os/). The 1 MiB reload-slack segment (PF_R only, no file
bytes) is excluded from core_end, so a new kernel may grow by up to 1 MiB over
the kernel that was booted from USB.

Exit status: 0 = new kernel booted to its prompt, 1 = rejected/failed (the old
kernel keeps running), 2 = usage/setup error.

Testing switches (QEMU harness): --corrupt-block N flips a byte in block N the
first time it is sent (expect HR:NAK N, then a good resend); --corrupt-image
sends a wrong whole-image CRC (expect HR:FAIL, old kernel keeps running).
"""
import argparse
import re
import struct
import sys
import time
import zlib

HR_MAGIC = 0x314B5248  # b"HRK1"
HR_VERSION = 1
BLOCK = 4096
MB1_MAGIC = 0x1BADB002
PT_LOAD = 1
PF_W, PF_R = 2, 4


def load_elf(path):
    """Return (load_addr, entry, image_bytes, core_end, slack_bytes)."""
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF":
        raise SystemExit(f"error: {path} is not an ELF file")
    cls = data[4]
    if cls == 1:
        e_entry, e_phoff = struct.unpack_from("<II", data, 24)
        e_phentsize, e_phnum = struct.unpack_from("<HH", data, 42)
        fmt, names = "<IIIIIIII", ("type", "off", "vaddr", "paddr", "filesz", "memsz", "flags", "align")
    elif cls == 2:
        e_entry, e_phoff = struct.unpack_from("<QQ", data, 24)
        e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
        fmt, names = "<IIQQQQQQ", ("type", "flags", "off", "vaddr", "paddr", "filesz", "memsz", "align")
    else:
        raise SystemExit("error: unknown ELF class")
    segs = []
    for i in range(e_phnum):
        ph = dict(zip(names, struct.unpack_from(fmt, data, e_phoff + i * e_phentsize)))
        if ph["type"] == PT_LOAD and ph["memsz"] > 0:
            segs.append(ph)
    if not segs:
        raise SystemExit("error: no PT_LOAD segments")
    slack = [s for s in segs if s["filesz"] == 0 and s["flags"] == PF_R]
    core = [s for s in segs if s not in slack]
    load = min(s["paddr"] for s in core)
    file_end = max(s["paddr"] + s["filesz"] for s in core)
    core_end = max(s["paddr"] + s["memsz"] for s in core)
    img = bytearray(file_end - load)
    for s in core:
        if s["filesz"]:
            o = s["paddr"] - load
            img[o:o + s["filesz"]] = data[s["off"]:s["off"] + s["filesz"]]
    # Sanity: Multiboot 1 header within the first 8 KiB
    ok = False
    for o in range(0, min(len(img), 8192) - 11, 4):
        m, f, c = struct.unpack_from("<III", img, o)
        if m == MB1_MAGIC and (m + f + c) & 0xFFFFFFFF == 0:
            ok = True
            break
    if not ok:
        raise SystemExit("error: no Multiboot 1 header in the first 8 KiB of the image")
    if not (load <= e_entry < file_end):
        raise SystemExit(f"error: entry 0x{e_entry:x} is outside the image")
    return load, e_entry, bytes(img), core_end, sum(s["memsz"] for s in slack)


class Link:
    def __init__(self, port, baud, echo=True):
        import serial  # pyserial
        self.ser = serial.serial_for_url(port, baudrate=baud, bytesize=8, parity="N", stopbits=1,
                                         timeout=0.05, xonxoff=False, rtscts=False, dsrdtr=False)
        self.buf = b""
        self.pos = 0  # search start
        self.closed = False
        self.echo = echo

    def _pump(self):
        if self.closed:
            time.sleep(0.05)
            return b""
        try:
            d = self.ser.read(4096)
        except Exception:  # noqa: BLE001  (e.g. QEMU's TCP serial went away on reset)
            self.closed = True
            return b""
        if d:
            if self.echo:
                sys.stdout.buffer.write(d)
                sys.stdout.buffer.flush()
            self.buf += d
        return d

    def drain(self, quiet=0.3):
        end = time.time() + quiet
        while time.time() < end:
            if self._pump():
                end = time.time() + quiet
        self.pos = len(self.buf)

    def expect(self, regex, timeout):
        rx = re.compile(regex)
        end = time.time() + timeout
        while True:
            m = rx.search(self.buf, self.pos)
            if m:
                self.pos = m.end()
                return m
            if time.time() >= end:
                return None
            self._pump()

    def send(self, b):
        self.ser.write(b)
        self.ser.flush()


def hot_reload(link, kernel, prompt_timeout=15.0, boot_timeout=120.0, prompt_check=True,
               corrupt_block=-1, corrupt_image=False, log=print):
    """Run one /reload over an open Link. Returns a result dict (ok, reason, ...)."""
    load, entry, img, core_end, slack = load_elf(kernel)
    crc = zlib.crc32(img) & 0xFFFFFFFF
    hdr = struct.pack("<IIIIIII", HR_MAGIC, HR_VERSION, load, entry, len(img), core_end,
                      crc ^ 0xDEADBEEF if corrupt_image else crc)
    hdr += struct.pack("<I", zlib.crc32(hdr) & 0xFFFFFFFF)
    nblk = (len(img) + BLOCK - 1) // BLOCK
    res = {"ok": False, "reason": "", "bytes": len(img), "blocks": nblk, "resends": 0}

    def fail(reason):
        res["reason"] = reason
        log(f"\n[send] FAILED: {reason}")
        return res

    link.drain(0.3)
    if prompt_check:
        link.send(b"\r")
        if not link.expect(rb"asm-llm> ", prompt_timeout):
            return fail("no asm-llm> prompt (generation still running? retry, or --no-prompt-check)")
        link.drain(0.2)
    link.send(b"/reload\r")
    if not link.expect(rb"HR:READY", 10):
        return fail("kernel did not answer /reload with HR:READY (kernel without /reload?)")
    link.expect(rb"\n", 2)

    t0 = time.time()
    link.send(hdr)
    m = link.expect(rb"HR:(ACK|NAK)([^\n]*)\n", 10)
    if not m or m.group(1) != b"ACK":
        return fail("header rejected: " + (m.group(0).decode(errors="replace").strip() if m else "timeout"))

    seq, corrupted = 0, False
    while seq < nblk:
        chunk = img[seq * BLOCK:(seq + 1) * BLOCK]
        payload = chunk
        if seq == corrupt_block and not corrupted:
            payload = bytes([chunk[0] ^ 0xFF]) + chunk[1:]
            corrupted = True
        frame = struct.pack("<II", seq, len(chunk)) + payload + struct.pack("<I", zlib.crc32(chunk) & 0xFFFFFFFF)
        link.send(frame)
        m = link.expect(rb"HR:(OK|NAK|FAIL) ?([^\n]*)\n", 8)
        if m and m.group(1) == b"OK" and m.group(2).strip() == str(seq).encode():
            seq += 1
            continue
        if m and (m.group(1) == b"FAIL" or not m.group(2).strip().isdigit()):
            return fail(m.group(0).decode(errors="replace").strip())
        res["resends"] += 1
        log(f"\n[send] block {seq}: {'NAK' if m else 'no answer'}, resending ({res['resends']})")
        if res["resends"] > 16:
            return fail("too many resends")
        if not m:
            link.drain(0.3)
    m = link.expect(rb"HR:(DONE|FAIL)([^\n]*)\n", 30)
    res["xfer_s"] = time.time() - t0
    if not m or m.group(1) != b"DONE":
        return fail(m.group(0).decode(errors="replace").strip() if m
                    else "timeout waiting for HR:DONE (old kernel should keep running)")
    t_done = time.time()
    ban_from = link.pos
    m_ban = link.expect(rb"Model\s*:\s*([^\n]*)\n", boot_timeout)
    m_prompt = link.expect(rb"asm-llm> ", boot_timeout) if m_ban else None
    res["ready_s"] = time.time() - t_done
    if not m_prompt:
        return fail(f"no banner/prompt from the new kernel within {boot_timeout:.0f} s")
    tail = link.buf[ban_from:link.pos]
    m_rel = re.search(rb"\[reload\] hot-reload #(\d+): handoff->ready (\d+) ms", tail)
    m_build = re.search(rb"Build\s*:\s*([^\n]*)\n", tail)
    res.update(ok=True, model=m_ban.group(1).decode(errors="replace").strip(),
               build=m_build.group(1).decode(errors="replace").strip() if m_build else None,
               gen=int(m_rel.group(1)) if m_rel else None,
               handoff_ms=int(m_rel.group(2)) if m_rel else None, banner=tail)
    log(f"\n[send] transferred {len(img)} B in {res['xfer_s']:.2f} s "
        f"({len(img) / res['xfer_s'] / 1024:.1f} KiB/s, {res['resends']} resend(s)); "
        f"new prompt {res['ready_s']:.2f} s after HR:DONE")
    log(f"[send] new kernel: Model : {res['model']}"
        + (f" | Build : {res['build']}" if res["build"] else "")
        + (f" | hot-reload #{res['gen']} ready {res['handoff_ms']} ms after handoff" if res["gen"] else ""))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernel", help="kernel ELF (build/asm-llm-os.elf)")
    ap.add_argument("--port", required=True, help="serial device or pyserial URL (socket://host:port)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--prompt-timeout", type=float, default=15.0,
                    help="seconds to wait for the asm-llm> prompt before /reload")
    ap.add_argument("--no-prompt-check", action="store_true", help="type /reload without waiting for a prompt")
    ap.add_argument("--boot-timeout", type=float, default=120.0, help="seconds to wait for the new prompt")
    ap.add_argument("--quiet", action="store_true", help="do not echo serial output")
    ap.add_argument("--dry-run", action="store_true", help="only parse the ELF and print the header")
    ap.add_argument("--corrupt-block", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--corrupt-image", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    load, entry, img, core_end, slack = load_elf(a.kernel)
    print(f"[send] {a.kernel}: load=0x{load:08x} entry=0x{entry:08x} image={len(img)} B "
          f"({(len(img) + BLOCK - 1) // BLOCK} blocks) core_end=0x{core_end:08x} slack={slack // 1024} KiB "
          f"crc=0x{zlib.crc32(img) & 0xFFFFFFFF:08x}", file=sys.stderr)
    if a.dry_run:
        return 0
    try:
        link = Link(a.port, a.baud, echo=not a.quiet)
    except Exception as e:  # noqa: BLE001
        print(f"error: cannot open {a.port}: {e}", file=sys.stderr)
        return 2
    res = hot_reload(link, a.kernel, a.prompt_timeout, a.boot_timeout, not a.no_prompt_check,
                     a.corrupt_block, a.corrupt_image, log=lambda m: print(m, file=sys.stderr))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
