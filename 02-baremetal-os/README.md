# Phase 2: Bare-Metal Bootable Qwen3-0.6B OS in 50 KB of Pure Assembly

A standalone bootable x86-64 operating system that runs **Qwen/Qwen3-0.6B** directly on hardware or KVM with **no Linux, no Windows, no C, no Rust, and no libc**.

For the ARMv8-A baseline on QEMU `virt`, see [ARM64 bare-metal inference](arm64/README.md).

- **51,480 bytes** stripped static Multiboot 1 kernel (`FAST_Q8=1`, default: `.text` = 40,307 B, `.rodata` = 6,832 B, `.bss` = 3.1 MiB `NOBITS`, zero dynamic dependencies), or **44,232 bytes** (`FAST_Q8=0`, legacy Q8_0xFP32). This includes the xHCI USB keyboard driver (`shared/usb/`: the controller core `xhci.asm` plus the HID class driver `usb2ps2.asm`, about 6 KB; its DMA buffers are most of the extra `.bss`).
- **74-94 ms cold boot** to interactive `asm-llm>` multi-turn chat with persistent KV-cache across turns, all SMP cores online, and the `.asmbin` v2 (`614 MiB` FP16 scales), v1 (`649 MiB` FP32 scales), or v4 Q4_0 / Q4_K model bound zero-copy from physical RAM on 2 MiB huge pages. The banner prints `Q8_0`, `Q4_0`, or `Q4_K` (and `-mix` / `-all` when some tensors stay Q8 or the embedding is Q4).
- **100% token-exact and byte-for-byte parity** with [Phase 1](../01-qwen3-inference/) across `1..32` vCPUs.
- **134.9 tok/s** decode on QEMU KVM (AMD EPYC 7642, 16 vCPUs; **23.7 tok/s** at 1 vCPU, **118.1 tok/s** at 8 vCPUs, **136.6 tok/s** peak) and **55.4 tok/s** live on a **0 GB disk Proxmox VE VM** (Intel Xeon E5-2670 v3, 12 cores).

![Bare-Metal Qwen3-0.6B OS VGA Console](../assets/baremetal-vga.png)

*Running live on a diskless (`0 GB` storage) Proxmox VE VM booted from the hybrid BIOS+UEFI ISO (Intel Xeon E5-2670 v3, 12 cores, 2 GiB RAM):*

![Running on Real Proxmox VE VM (0 GB Disk, Intel Xeon KVM)](../assets/proxmox-vm250-vga.png)

---

## Prerequisites

- x86-64 CPU with **AVX2 + FMA + F16C**, or AVX + SSE4.1 only with `make os AVX1=1` (Sandy / Ivy Bridge; see [Phase 1: AVX1 build](../01-qwen3-inference/README.md#avx1-build-for-sandy-bridge--ivy-bridge-avx11)).
- Core build & QEMU KVM:
  ```bash
  sudo apt install nasm binutils qemu-system-x86
  ```
- Optional, for building a bootable BIOS+UEFI hybrid ISO (`make os-iso`):
  ```bash
  sudo apt install grub-pc-bin grub-efi-amd64-bin grub-common mtools xorriso
  ```
- An exported `models/qwen3-0.6b-q8_0.asmbin` file (`--scale-dtype fp16` v2 recommended, or legacy v1 `--scale-dtype fp32`; see [Phase 1 setup](../01-qwen3-inference/README.md#1-download-qwenqwen3-06b)).

---

## Build

From the repository root (`FAST_Q8=1` is enabled by default; pass `FAST_Q8=0` for legacy FP32-activation mode):

```bash
make os FAST_Q8=1
make os-check
```

The session limit defaults to one. This single-session build compiles out the
session manager, slot storage, and session commands. Set
`CHAT_SESSIONS=2` through `CHAT_SESSIONS=4` at build time to enable switching,
for example, `make os-run CHAT_SESSIONS=2`. Each session gets about 2 MiB of
private scratch space; KV-cache memory comes from a shared paged pool (see
below), so sessions only use memory for the tokens they actually hold.

Expected output (`FAST_Q8=1`):

```text
-rwxr-xr-x 1 user user 32572 build/asm-llm-os.elf
build/asm-llm-os.elf: ELF 32-bit LSB executable, Intel 80386, version 1 (SYSV), statically linked, stripped
There is no dynamic section in this file.
```

*(The kernel is linked as 64-bit ELF and wrapped into ELF32 via `objcopy -O elf32-i386` for standard Multiboot 1 loaders like QEMU `-kernel` and GRUB2; `boot.asm` transitions immediately into 64-bit Long Mode.)*

---

## Running & Deploying

The native loader built by `scripts/mkuefi.sh` can also boot Qwen3
`.asmbin` v4 Q4_0 or Q4_K models with a kernel built for that quantization.
Qwen3.5 v3 and Phase 1 packed Q1_0 models are not supported by this loader.

### Option A: Instant QEMU KVM Boot (~85 ms)

Boot directly in the terminal over COM1 serial (`-nographic`):

```bash
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 \
  -kernel build/asm-llm-os.elf \
  -initrd models/qwen3-0.6b-q8_0.asmbin \
  -nographic
```

Or use the Makefile shortcut:

```bash
make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16
```

Run a one-shot batch prompt with clean ACPI shutdown:

```bash
make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16 \
  CMDLINE='prompt="Explain how a CPU cache works in 3 concise sentences." max_tokens=64 think=0 shutdown=1'
```

Open a live **80x25 VGA GUI window** with PS/2 keyboard input:

```bash
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 \
  -kernel build/asm-llm-os.elf \
  -initrd models/qwen3-0.6b-q8_0.asmbin \
  -vga std -serial stdio
```

### Option B: Bootable Hybrid BIOS+UEFI ISO

Packages the 50 KB kernel, GRUB2 Multiboot 1 config, and the 649 MiB `.asmbin` model into a single self-contained `~661 MiB` bootable ISO (`build/asm-llm-os.iso`):

```bash
make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin
```

Boot the ISO in QEMU KVM (SeaBIOS or UEFI OVMF):

```bash
# Legacy BIOS (SeaBIOS)
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 \
  -cdrom build/asm-llm-os.iso -nographic

# UEFI (OVMF)
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 \
  -bios /usr/share/ovmf/OVMF.fd \
  -cdrom build/asm-llm-os.iso -nographic
```

UEFI has no VGA text mode. On a UEFI boot GRUB hands the kernel the firmware's GOP framebuffer (`gfxpayload=keep`), and `fbcon.asm` draws the same 80x25 colour console on it: 8x16 cells from the public-domain font8x8 glyphs, scaled 2x on screens of at least 1280x800, centred. 24 and 32 bpp direct-RGB modes below 4 GiB are supported. Other modes, or no framebuffer, fall back to the serial console. BIOS boots are unchanged and keep real VGA text mode. To see the screen under OVMF, drop `-nographic` and add `-serial stdio`. On a UEFI board the firmware's USB-to-PS/2 emulation is usually off, so the kernel drives a USB keyboard on an xHCI controller itself (`shared/usb/usb2ps2.asm` on top of `shared/usb/xhci.asm`: boot-protocol keyboards, no hubs, devices present at boot) and feeds the same scancode path as the i8042. A PS/2 keyboard and COM1 serial work as before; a board with no COM1 is handled.

### Option C: Deploying on Proxmox VE (0 GB Disk VM)

Because the entire OS and model live inside the ISO and run out of RAM, the VM needs **zero hard disks**.

1. Upload `build/asm-llm-os.iso` to your Proxmox node's ISO storage (`local` -> **ISO Images** -> **Upload**, or `scp` into `/var/lib/vz/template/iso/asm-llm-os.iso`).
2. Create and start a diskless VM on the Proxmox host (pick an unused `<vmid>`, e.g. `250`):

```bash
qm create 250 \
  --name asm-llm-os \
  --machine pc \
  --bios seabios \
  --cpu host \
  --cores 12 \
  --memory 2048 \
  --balloon 0 \
  --vga std \
  --serial0 socket \
  --ide2 local:iso/asm-llm-os.iso,media=cdrom \
  --boot order=ide2

qm start 250
```

3. Interact either through the Proxmox web UI (**noVNC Console**, VGA + PS/2 keyboard) or over the virtual serial port:

```bash
qm terminal 250
```

*(Note: `--cpu host` is required so the VM exposes AVX2 + FMA, and `--balloon 0` ensures 2 GiB of contiguous guest RAM for the 649 MiB model plus the KV-cache pool, which grows on demand.)*

---

## Interactive Multi-Turn Chat & Kernel Cmdline

### Interactive Console (`asm-llm>`)

By default, the bare-metal console runs in **multi-turn chat mode with persistent KV-cache**: each new user turn prefills only the new Qwen3 chat tokens starting at `g_chat_pos` without recomputing earlier turns, closes every assistant turn in the KV-cache with `<|im_end|>\n`, and displays live context usage (`ctx=X/2048`) in the decode stats line. When the KV-cache approaches `max_seq` (`pos + n_prompt + 64 >= max_seq`), it prints `[chat] context full, resetting KV-cache` and resets cleanly. If booted with `prompt="..."` and `shutdown=0`, the initial batch turn stays in the first session's KV-cache so you can continue that conversation in the REPL.

When built with `CHAT_SESSIONS > 1`, the console supports up to that many switchable chat sessions. Each session has a private block table and inference workspace; all sessions point to the same zero-copy model weights. Inference is serialized on the single console. This is session separation, not user authentication or simultaneous network access.

**Paged KV-cache.** The KV-cache is split into blocks of 32 token positions (about 7 MiB each for Qwen3-0.6B). Each session maps logical blocks to physical blocks through its own block table, and all sessions draw from one shared pool. Blocks are mapped on demand as a conversation grows, returned to the pool by `/clear`, `/bench`, a context-full reset, or a `ctx_shift` that drops old turns, and zeroed before another session reuses them. `ctx=N` therefore sets the maximum length of a conversation, not memory reserved up front. If the pool runs out, generation stops with `[kv] out of KV-cache memory` and the session keeps its history; `/clear` a session to free its blocks. `/sessions` shows each session's position and mapped blocks, plus the pool size and free count.

Both PS/2 keyboard (VGA) and COM1 serial (`115200 8N1`) are polled simultaneously. Type any message and press Enter, or use a built-in command. Up/Down recall the last 8 lines (PS/2 or USB keyboard arrows, and the ANSI arrow keys of a serial terminal); Down past the newest line brings back the one being typed:

`/sessions` and `/use N` are included only in builds with `CHAT_SESSIONS`
greater than one. In single-session builds `/new` is an alias for `/clear`.

| Command | Action |
|---|---|
| `/clear`, `/reset` | Clear the current session's conversation history and return its KV blocks to the pool |
| `/more` | Continue a reply that was cut at `max_tokens` (the cut leaves the assistant turn open; any other input closes it first). Prints a hint when a reply is cut; "nothing to continue" otherwise |
| `/think` | Enable Qwen3 `<think>...</think>` reasoning mode |
| `/nothink` | Disable reasoning mode (direct answers, default) |
| `/tokens <text>` | Count the proposed prompt with the loaded tokenizer and current raw/think settings. Includes chat-template tokens in chat mode, before context-length clipping. Preserves history and pending `/more` continuation. |
| `/net`, `/net ip=a.b.c.d gw=a.b.c.d`, `/net ip=dhcp`, `/net start`, `/net stop` | `NET=1` builds only: a bare `/net` shows the usage and the network state (started or stopped, address, gateway, and once up the card and its link); options change this machine's address (fixed, or `ip=dhcp`) or the gateway (ignored with DHCP); nothing is saved across a reboot, the boot options of the same names are only the defaults. `/net start` brings the card and the stack up and says what is wrong if it cannot; `/net stop` stops using it. Changing an address stops the network until `/net start` applies it (the card is not reset). `start` and `stop` can share a line with options |
| `/status` | Print one versioned JSON readiness record with the active core count and live chat context usage |
| `/bench` | Reset KV-cache and run built-in latency/throughput benchmark prompt (ignores `/system`) |
| `/tlog`, `/tlog dump`, `/tlog wrap`, `/tlog nowrap`, `/tlog clear` | `TLOG=1` builds only. A bare `/tlog` shows the usage and the state; any other unrecognised `/tlog ...` line shows the usage. Token log of the current session: how many tokens it holds (of its capacity), how many were recorded and how many were not, and whether it overwrites when full; or print the kept token ids, oldest first, as one comma separated line; or switch overwriting on or off (all sessions); or `/tlog clear`, which shows what the log holds and asks for `/tlog clear yes`, which empties the current session's log (its counts and full-ring notices start again; other sessions, and a copy on the `/tlog send` host, are not touched). See `tlog=` |
| `/tlog host=a.b.c.d port=N` | `TLOG=1 NET=1` builds only: where `/tlog send` and `/tlog load` go (no default host, port 5555; they refuse until a host is set); either or both; a bare `/tlog` shows the receiver after the token log's own numbers. Changing it never affects the network state |
| `/tlog send` | `TLOG=1 NET=1` builds only: send the current session's token log over UDP to `tools/tokhost.py` (see Network below) |
| `/tlog load` | `TLOG=1 NET=1` builds only: fetch that dump back from `tools/tokhost.py` and append its tokens to the current session's token log (the KV cache is not rebuilt) |
| `/temp [F]`, `/greedy` | Sampling temperature (`0` = greedy, the default; below `0.01` is greedy, above `2` is `2`). `/greedy` is `/temp 0`. No argument prints the sampling settings. |
| `/top_p [F]`, `/top_k [N]` | Nucleus and top-k sampling (`top_p` is kept in `0.01..1`; `top_k=0`, the default, disables top-k). Top-k finds its cut-off with 24 bisection passes over the whole vocabulary for every sampled token, so decode is slower with it on |
| `/seed [N]`, `/max [N]` | RNG seed (default 42) and max new tokens per reply. Every reply reseeds the RNG from `/seed`, so the same seed and prompt give the same reply, and two replies in a row do not continue one random sequence. |
| `/system [text\|clear]` | System prompt, added when a conversation starts (empty history, e.g. after `/clear`). A context-full reset puts it back; a `ctx_shift` that drops old turns drops the system turn with the first one. Qwen3 builds only. |
| `/stats`, `/ctx` | Context usage, sampling settings, system prompt, and the last reply's prefill/decode speed (`/ctx`: context usage only) |
| `/clock` | Print TSC MHz vs effective frequency from APERF/MPERF (`0` / `n/a` when APERF does not increment, e.g. QEMU TCG) |
| `/turbo on`, `/turbo off` | Apply or park the performance policy (EIST/HWP or `PERF_CTL`). Turbo is on at boot. Bare `/turbo` prints the current clock. |
| `/new` | Multi-session builds: allocate a fresh isolated session and switch to it. Single-session builds: same as `/clear` |
| `/sessions` | List active sessions with their position and KV blocks, plus pool usage (multi-session builds only) |
| `/use N` | Switch to active session `N` (multi-session builds only) |
| `/head [q8|q4k]` | Show or switch the LM head (Qwen3 builds, AVX2). `q4k` uses a Q4_K head: the model file's if it has one (`HDR_FLAG_Q4K_HEAD`), otherwise one rebuilt in RAM from the Q8_0 head on all cores the first time (about 175 MB for Qwen3-1.7B, kept for later switches). `q8` goes back. The default is the file's head (Q8_0 unless the file carries a Q4_K one); a reboot returns to it. The embedding lookup stays Q8_0. |
| `/halt` or `/quit` | Trigger clean ACPI S5 poweroff |
| `/reboot` | Hard reset: `0xCF9 <- 0x02, 0x06, 0x0E` first, then 8042 pulse if present (skipped if port `0x64` reads `0xFF` or stays full), then triple fault. Serial markers: `rst:cf9`, `rst:kbc`, `rst:tf`. |
| `Ctrl-R` or serial BREAK | Same hard reset, works at any time over COM1, including mid-prefill/mid-generation (polled once per token) |
| `/help` | Show available console commands |

### Tab completion

Press **Tab** at the `asm-llm>` prompt to complete a built-in
slash command. Completion works with keyboard and COM1 serial
input, on BIOS VGA and UEFI framebuffer consoles.

| Input | Result |
|---|---|
| `/statu` + Tab | `/status` |
| `/gre` + Tab | `/greedy` |
| `/st` + Tab | `/stat` |
| `/stat` + Tab | Lists `/stats` and `/status` |
| `/top` + Tab | `/top_` |
| `/top_` + Tab | Lists `/top_k` and `/top_p` |
| `/cl` + Tab | Lists `/clear` and `/clock` |
| `/` + Tab | Lists all compiled commands |
| `/xyz` + Tab | No change |
| `Hello` + Tab | No change |

If several commands match, Tab extends the input to their longest
common prefix. When no further extension is possible, Tab lists
the matches and redisplays the prompt and current input.

An exact command with no other matches is left unchanged.
Completion neither inserts a trailing space nor executes commands.
Arguments must be entered manually, for example `/use 2` or
`/turbo off`. Ordinary chat messages are not completed.

The command list follows the build configuration:

- `/sessions` and `/use` require `CHAT_SESSIONS > 1`.
- `/net` requires `NET=1`.
- `/tlog` requires `TLOG=1`.
- `/system` is available in Qwen3 builds, not Qwen3.5.

Completion uses the existing input buffer without dynamic
allocation or additional history entries. Backspace and Up/Down
history navigation continue to work after completion.

### Multiboot Kernel Cmdline Options

Pass via QEMU `-append "..."`, `make os-run CMDLINE='...'`, or `make os-iso CMDLINE='...'`:

| Option | Default | Description |
|---|---:|---|
| `prompt="..."` | *(none)* | Run a batch prompt immediately after boot (preserved in KV-cache if `shutdown=0`) |
| `max_tokens=N` | `128` | Maximum tokens to generate per prompt |
| `ctx=N` | `2048` | KV-cache context length |
| `threads=N` | `0` | Limit active SMP cores (`0` = all online cores) |
| `think=0\|1` | `0` | Enable or disable Qwen3 reasoning mode |
| `raw=0\|1` | `0` | Skip Qwen3 chat template |
| `ctx_shift=0..90` | `0` | `0`: when the context is full the whole chat is reset (unchanged). `P > 0`: drop only the oldest whole turns and keep the newest ones that fit in P% of the context (the first 4 tokens always stay). The `/system` turn is part of the oldest turn, so it is dropped too. The KV-cache is moved in place, not recomputed, so it is instant; the kept turns are approximate. `raw=1` and the qwen35 kernel (its DeltaNet state cannot be rolled back) still reset |
| `single_turn=0\|1` | `0` | Disable multi-turn KV-cache retention (`0` = multi-turn chat by default) |
| `temp=F` | `0.0` | Sampling temperature (`0.0` = greedy; below `0.01` is greedy, above `2` is `2`) |
| `topp=F` | `0.95` | Top-p threshold (kept in `0.01..1`) |
| `seed=N` | `42` | PRNG seed |
| `ip=a.b.c.d\|dhcp` `gw=a.b.c.d` | none | `NET=1` builds only. The defaults for `/net`: this machine's address (mask 255.255.255.0) or `dhcp`, and the gateway. Nothing starts at boot; `/net start` does |
| `tlog_host=a.b.c.d` `tlog_port=N` | none, `5555` | `TLOG=1 NET=1` builds only. Where `/tlog send` and `/tlog load` go: `tools/tokhost.py` listens there |
| `print_tokens=0\|1` | `0` | Print `PROMPT_TOKENS:` and `GEN_TOKENS:` markers |
| `shutdown=0\|1` | `0` | Power off via ACPI after batch prompt completes |
| `selftest=0\|1` | `0` | UEFI boots: also run the RAM read/write and heap allocation tests above 4 GiB (skips the loaded model) |
| `tlog=KiB` | `1024` | `TLOG=1` builds only. Size of the token log, per chat session (with `MAX_CHAT_SESSIONS=4` the heap holds 4 of them): a buffer that records every prompt token that is prefilled and every token generated, 4 bytes each (1 MiB = 262,144 tokens), allocated from the heap before the model. `/clear` and context resets leave it alone, so it keeps the whole history while the KV-cache holds only the context. When less than one more turn fits (`ctx` + 2 x `max_tokens`, at most half the log) a notice is printed once, so there is still room to `/tlog dump` before anything is lost. When it is full it stops recording (the rest is counted as not recorded and a notice is printed once) unless overwriting is on. `0` turns it off. Every session has its own log and records only its own tokens |
| `tlog_wrap=0\|1` | `0` | `TLOG=1` builds only. `1`: a full token log overwrites its oldest tokens instead of stopping (`/tlog wrap` and `/tlog nowrap` change this while running) |
| `taps=0\|1` | `0` | qwen35 kernel only: print one `TAP` line (f64 sum, sum of abs, sum of squares, first 8 values) per layer and position, for comparison with a reference via `scripts/diff_taps.py` |
| `logits=0\|1` | `0` | qwen35 kernel only: print the top-5 logits (`LG id:f32bits`) of every sampled token |
| `batch=N` | `32` | Prefill chunk size (`0`/`1` = token by token); batched prefill is bit-identical |

---

## Token log (`TLOG=1`)

`make os TLOG=1` (output `build/asm-llm-os-tlog.elf`, its own object directory) keeps a log of every token the kernel prefills and generates, one ring per chat session, with `/tlog` to look at it. It is off by default; without it the kernel has none of its code or hooks. The log is in RAM: it survives `/clear` and context resets, not a reboot. It holds the prompt tokens as prefilled and the reply tokens as printed: the end-of-reply token and the `<|im_end|>` and newline that close a turn in the KV-cache are not recorded. A `/bench` run's prompt and reply go into the current session's log too. Size: `TLOG=1` adds 2,600 bytes to the kernel (65,824 against 63,224 at the time of writing; about 2.4 KB of it is `.text` and `.rodata`); the rings themselves come from the heap at boot (`tlog=KiB`).

## Network (`NET=1`)

`make os NET=1` (output `build/asm-llm-os-net.elf`, its own object directory) adds polled network drivers from `shared/net/` and the `/net` command. It is off by default; without it the kernel has none of its code or hooks, and the default kernel is unchanged (68,920 bytes). With `NET=1` the kernel file is 77,768 bytes (the stack, DHCP, one driver, and the card DMA rings and buffers in `.bss`). Nothing starts at boot, so boot is not slower: `/net start` brings the card and the stack up.

Supported PCI cards: virtio-net (legacy and modern, QEMU). The first card found is used; other cards and chip revisions are refused with a message. The address is fixed or from DHCP. Fixed: boot with `ip=192.168.1.200 gw=192.168.1.1`, or type `/net ip=192.168.1.200 gw=192.168.1.1` and then `/net start`. DHCP: boot with `ip=dhcp` or type `/net ip=dhcp`; address, mask and gateway then come from the server. The lease is renewed when something next uses the network, not in the background, and 02 does not answer ARP or ping while it is busy with something else.

**Intel I217 / I218 / I219** (the onboard Ethernet port of most Intel desktops and laptops since 2013) is driven by `shared/net/drivers/i219.asm` and was checked on an I219-LM (8086:15bb); its driver is described in [shared/net/README.md](../shared/net/README.md). `make os NET=1 NIC_LOG=1` writes the driver's start-up steps to COM1. While the network is started, the prompt keeps answering ARP and ping.

**Trusted LAN only:** nothing is authenticated or encrypted, so anyone on the network can read a token log in transit. The receiver is never guessed (there is no default host): set `tlog_host=` or `/tlog host=`, and start `tools/tokhost.py --bind <this machine's LAN address> --allow <the 02 machine>` (without `--bind` it listens on 127.0.0.1 only). A broadcast address such as `host=255.255.255.255` sends the log to every machine on the LAN that answers, so use the receiver's own address.

**Token log over the network** (`TLOG=1 NET=1`). `/tlog send` sends the current session's token log to a host over UDP, so the history survives a reboot or a power-off; `/tlog load` after the next boot reads it back into the token log. It only restores the log, not the model's context. A dump is at most 16 MiB of token ids plus the header (`tlog=16384` or less per session): `send` refuses a larger log, `load` takes up to that. Both use one 16 MiB buffer that is taken the first time either is used and kept, so repeated saves do not use up memory. The network is started by `/net start`, not by `/tlog`: `/tlog send` and `/tlog load` only use it, so a card or address problem is reported by `/net start` and never mixed into a token-log transfer. On the receiver run `tools/tokhost.py --dir DIR --bind ADDR --allow BOARD` (ADDR is the receiver's LAN address, BOARD the 02 machine's); the blob arrives as `DIR/544c0000.tok` (`544c000N` for session N): a 16-byte header (`TLG1`, session, tokens kept, tokens recorded) followed by the kept tokens as little-endian u32 ids, oldest first. Chunks are 1 KiB, each acknowledged and retried, so a lossy link only slows it down; with no answer the command says so and reports the link state. To read a stored log as text: `tools/tlog2txt.py MODEL.asmbin DIR/544c0000.tok` (use the model the log was recorded with; it takes the tokenizer from the `.asmbin`, and on a terminal shows control bytes as `\xNN`). Size: `TLOG=1 NET=1` is 86,308 bytes.

## Architecture Overview

Phase 2 compiles the exact same `shared/math.asm`, `shared/matmul.asm`, `shared/tokenizer.asm`, and `shared/transformer.asm` with `-DBARE_METAL -DFAST_Q8=$(FAST_Q8)` and pairs them with 4,167 lines of bare-metal OS code:

- **Boot & Long Mode (`boot.asm`, `linker.ld`):** verifies Multiboot 1 magic (`0x2BADB002`), zeroes `.bss`, builds 4-level 2 MiB huge-page identity tables covering `0..4 GiB` (with `0xFE000000..0xFFFFFFFF` marked Strong Uncacheable for Local APIC MMIO), enters 64-bit Long Mode, installs a 32-entry exception IDT, verifies `XSAVE + AVX + AVX2 + FMA + F16C` via CPUID, and initializes `CR0`/`CR4`/`XCR0=7`/`MXCSR`.
- **Zero-Copy Weights & Physical Arena (`runtime.asm`):** binds the `.asmbin` (v2 FP16 scales or v1 FP32 scales) Multiboot module directly at its physical address (validating `"ASML"` magic) and carves the scratch arena and paged KV-cache blocks (allocated on demand) from the largest usable Multiboot memory-map region, zeroing them with AVX2.
- **Bare-Metal SMP (`smp.asm`):** parses ACPI RSDP -> RSDT/XSDT -> MADT (`"APIC"`) with a Local APIC broadcast fallback, installs a position-independent 16->32->64-bit trampoline at `0x8000`, wakes all AP cores via Local APIC `INIT-SIPI-SIPI`, enables AVX2/FMA/MXCSR identically on every core, and dispatches both `matmul_q8_0` and `gqa_attn_range` (`FAST_Q8=1`) with a lock-free cache-line-isolated spin-barrier.
- **Hardware Drivers (`drivers.asm`):**
  - **COM1 Serial (`0x3F8`, 115200 8N1):** raw UTF-8 TX and RX.
  - **UEFI framebuffer console (`fbcon.asm`):** on UEFI boots, the 80x25 cells are kept in a shadow buffer and painted onto the GOP framebuffer passed by GRUB (Multiboot 1 video flag, 24/32 bpp). Only changed cells are repainted. The framebuffer font supports Latin-1 (U+00A0–U+00FF), the euro sign (U+20AC), OE ligatures (U+0152/U+0153), and capital Y with diaeresis (U+0178).
  - **80x25 Color VGA (`0xB8000`):** colored boot banner, hardware scrolling, batched CRTC cursor updates, and UTF-8 decoding with Latin-1-to-CP437 mapping and Cyrillic-to-ASCII transliteration while streaming raw UTF-8 to COM1.
  - **PS/2 Keyboard (`0x60`/`0x64`):** scancode set 1 to ASCII (Shift, Backspace, Enter).
  - **PIT Channel 2 + RDTSC:** 20 ms hardware PIT calibration for accurate nanosecond boot/prefill/decode profiling.
  - **ACPI Poweroff:** QEMU/Bochs ACPI S5 ports (`0x604`, `0xB004`, `0x4004`) plus `isa-debug-exit` fallback.

---

## Qwen3.5-2B

Qwen3.5-2B is a hybrid model: 18 Gated DeltaNet layers (linear attention with a recurrent state and a short causal convolution) and 6 full-attention layers with an output gate and partial RoPE, tied embeddings, 248k vocabulary. It runs on a second kernel that is selected at build time, like `FAST_Q8`: `make os-qwen35` (equivalent to `make os MODEL_ARCH=qwen35`) assembles the shared sources with `-DQWEN35=1` and writes `build/asm-llm-os-qwen35.elf` (52,376 bytes with `FAST_Q8=1`, 48,840 with `FAST_Q8=0`). The default build is unchanged: it produces the same kernel as `main`, byte for byte, and reads `.asmbin` v1/v2. The qwen35 kernel reads only `.asmbin` v3 (layout in [scripts/ASMBIN_V3.md](../scripts/ASMBIN_V3.md)) and rejects other versions. At load it checks the v3 header, the layer descriptor table and every tensor extent against the module size, and stops with an `error: ...` line if the file is damaged or has a shape it cannot run.

```bash
# Export (Qwen3.5 is detected from config.json and written as v3, about 2.0 GB)
python3 scripts/export_weights.py --model-dir models/qwen3.5-2b-bf16 --out models/qwen35-2b-q8_0-v3.asmbin

make os-qwen35
qemu-system-x86_64 -enable-kvm -cpu host -m 4G -smp 8 \
  -kernel build/asm-llm-os-qwen35.elf \
  -initrd models/qwen35-2b-q8_0-v3.asmbin \
  -nographic

# Makefile shortcuts (RAM defaults to 4G with MODEL_ARCH=qwen35)
make os-run MODEL_ARCH=qwen35 SMP=8 CMDLINE='prompt="Say hi in 5 words." print_tokens=1 shutdown=1'
make os-iso MODEL_ARCH=qwen35 MODEL=models/qwen35-2b-q8_0-v3.asmbin
make os-iso-dual     # one ISO, GRUB menu: MODEL on the default kernel, MODEL2 on the qwen35 kernel
python3 scripts/verify_qwen35.py --smp 1,4,8,16
```

The module is about 2 GB, so the guest needs `-m 4G`. The chat template is the same as for Qwen3 (`think=0` appends `<think>\n\n</think>\n\n` to the assistant turn, `think=1` appends `<think>\n`); there is no system prompt.

Checks:
- `scripts/verify_qwen35.py` boots the kernel on a fixed prompt and compares the prompt token ids and the generated ids with the Hugging Face float32 reference stored in `scripts/qwen35/golden_2b.json`. `scripts/qwen35/ref_numpy.py` is a small numpy implementation of the same model used to cross-check the layer math. Prompt `Say hi in 5 words.` gives the 19 reference prompt ids and `Hello there!` (ids 9419, 1017, 0) at 1, 4, 8 and 16 vCPUs.
- `scripts/test_model_check_v3.py` boots damaged copies of the v3 file (truncated, descriptor table or a tensor past the end, unknown flag bits, unknown layer type, ...) and expects each one to stop with its own error line.
- Greedy tokens are identical across vCPU counts on the prompts tried.
- Against the Hugging Face float32 reference, three longer prompts (Italian, code with indentation, a 150-token paragraph; 32 generated tokens each) follow the reference until one position each (tokens 21, 31 and 5), where the reference's two best candidates were 0.004, 0.076 and 0.033 logit apart; the text stays coherent. On the code prompt the logit difference to the reference is about 0.085 rms, the same size as for an independent numpy int8 emulation of this kernel (0.079), so the flips look like W8A8 rounding noise. This was analysed in depth on that one prompt only.

Measured on QEMU KVM (AMD Ryzen AI 9 HX 370 host): decode about 30 to 34 tok/s at 8 vCPUs (32 to 64 generated tokens) and about 19 tok/s at 1 vCPU; prefill about 37 tok/s (it runs token by token).

Limits:
- The tokenizer has no regex pre-tokenizer, so text is merged as one BPE stream. On 83 test prompts (21 run through the kernel, the rest through a replica of its merge algorithm) 29% tokenized differently from the Hugging Face tokenizer; the differences were whitespace runs, indentation and word-boundary re-segmentation, and prose prompts matched. Code and indented text are the likely trouble spots.
- Needs 4 GiB of guest RAM.
- Prefill is not batched.
- Tested at positions up to about 190. Sampling with `temp` > 0 was not tested for this model.
- `FAST_Q8=1` (the default) is the configuration that was tested most. `FAST_Q8=0` passes `scripts/verify_qwen35.py` at 1 and 8 vCPUs.

---

## Verification & Benchmarks

### Automated Verification Suite

```bash
python3 scripts/verify_os.py --model models/qwen3-0.6b-q8_0.asmbin --run-dir runs/os-verify
```

All 5 parity prompts (English technical, English concise, Russian UTF-8, arithmetic word problem, `--think` mode) match Phase 1 (`build/asm-llm`) **100% exact** in prompt tokens, generated tokens, and raw UTF-8 bytes.

### KVM SMP Scaling (`FAST_Q8=1`, `.asmbin` v2 FP16 Scales, AMD EPYC 7642, 34 prompt tok, 64 gen tok, greedy)

| vCPUs (KVM) | SMP Online | Boot Ready (ms) | Boot -> 1st Tok (ms) | Prefill (ms) | Prefill (`tok/s`) | Decode (ms) | Decode (`tok/s`) | Parity vs Phase 1 |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 1/1 | 73.47 | 1161.48 | 1071.98 | 31.72 | 2685.04 | **23.46** *(peak 23.67)* | **Exact (64/64)** |
| 4 | 4/4 | 84.10 | 425.11 | 324.82 | 104.67 | 805.95 | **78.17** *(peak 78.89)* | **Exact (64/64)** |
| 8 | 8/8 | 84.54 | 316.71 | 215.93 | 157.46 | 529.53 | **118.97** | **Exact (64/64)** |
| **16** | **16/16** | **84.88** | **312.87** | **211.89** | **160.46** | **466.88** | **134.94** *(peak 136.63)* | **Exact (64/64)** |
| 24 | 24/24 | 94.27 | 288.75 | 178.32 | **190.67** | 473.44 | **133.07** | **Exact (64/64)** |
| 32 | 32/32 | 89.84 | 313.82 | 203.53 | 167.05 | 475.72 | **132.43** *(peak 133.75)* | **Exact (64/64)** |

*(Because `boot.asm` identity-maps guest RAM with 2 MiB huge pages, the bare-metal kernel avoids 4 KiB page-table walks across the 614 MiB model and outperforms both Linux `mmap()` Phase 1 and `llama.cpp` CPU `Q8_0` at every thread count.)*

### Live Proxmox VE VM (Intel Xeon E5-2670 v3, 12 Cores, 2 GiB RAM, 0 GB Disk, BIOS GRUB ISO)

| Prompt | Prompt Tokens | Generated Tokens | Prefill | Decode |
|---|---:|---:|---:|---:|
| CPU cache explanation (3 sentences) | 25 | 52 | 286.20 ms (**87.35 tok/s**) | 920.15 ms (**55.43 tok/s**) |
| Alice & Bob apples word problem | 39 | 96 | 446.86 ms (**87.28 tok/s**) | 1770.49 ms (**53.66 tok/s**) |

### Optional KVM console idle

Use `make os KVM_IDLE=1` or `make os-qwen35 KVM_IDLE=1` to build a separate
`-idle.elf`. The default kernel keeps polling. The idle build checks for the
KVM CPUID signature and xAPIC MMIO mode before enabling the sleep path.
On a supported guest, the boot CPU checks the keyboard and COM1 roughly
every 4 ms using a one-shot local APIC timer. Input can take an extra poll
interval plus host scheduling time. Worker CPUs halt until the line ends.
A broadcast interrupt wakes them, with a 200 ms timer as a fallback.
Inference continues to use the existing spin barrier.

To compare the Qwen3.5 kernels on Linux, boot each separately with the
same model and a private COM1 socket. For example, after exporting the
v3 weights, run the following from the repository root.

```sh
make os-qwen35
make os-qwen35 KVM_IDLE=1
tmp=$(mktemp -d)
kernel=asm-llm-os-qwen35-idle
qemu-system-x86_64 -enable-kvm -cpu host -m 4G -smp 8 \
  -kernel "build/$kernel.elf" -initrd models/qwen35-2b-q8_0-v3.asmbin \
  -append 'max_tokens=64 single_turn=1 think=0 temp=0 print_tokens=1 ctx=2048' \
  -display none -monitor none -nic none \
  -serial "unix:$tmp/serial,server=on,wait=off" &
pid=$!
# Allow the guest to reach an empty prompt.
sleep 5
python3 scripts/bench_console_idle.py "$pid" "$tmp/serial" > "$tmp/$kernel.log"
kill "$pid"
cat "$tmp/$kernel.log"
```

Repeat with `kernel=asm-llm-os-qwen35`. The probe samples whole-process CPU
over 10 seconds (100% = one host logical CPU), measures first echo and full
reply times over 100 `/status` requests, then runs one short and three longer
generations. Compare the four `GEN_TOKENS:` lines across both successful runs.

### Query an idle guest from the host

Start the kernel with a dedicated COM1 socket on the loopback interface. QEMU
waits for the first client before booting. This example uses software emulation.

```sh
make os
qemu-system-x86_64 -accel tcg -cpu max -m 2G -smp 2 \
  -kernel build/asm-llm-os.elf -initrd models/qwen3-0.6b-q8_0.asmbin \
  -display none -monitor none -nic none \
  -serial tcp:127.0.0.1:4444,server=on,wait=on
```

In a second terminal, run `python3 scripts/os_status.py --wait-boot` for the
first connection. Run `python3 scripts/os_status.py` for subsequent checks.
Use `--timeout 60` for a slow boot. A successful probe writes one JSON object
to stdout and exits 0. Connection, timeout, and protocol failures exit 1.

The command runs on the same input loop as chat. Give the probe exclusive use
of an idle console with an empty input line. During generation the guest polls
for reboot keys and can discard serial input. A timeout therefore cannot
distinguish a busy guest from an unresponsive one. The loopback socket exposes
the full guest console to local clients.

The guest prefixes the JSON line with `LLM_STATUS `. Version 1 reports
`ready` after model initialization, `cores` from SMP initialization,
`context_used` from the live chat position, and `context_capacity` from the
active model context. The probe strips the prefix. To run the integration
test with synthetic weights, use `python3 scripts/test_os_status.py`.

### Unicode console verification

The VGA console maps supported Latin-1 characters to CP437.
The UEFI GOP framebuffer supports the full Latin-1 range
U+00A0–U+00FF and four additional Unicode glyphs:
U+20AC, U+0152, U+0153 and U+0178.

Unsupported characters fall back to `?`.
Existing Cyrillic transliteration and common Unicode punctuation
mappings are preserved. COM1 serial output remains raw UTF-8.

From the repository root, with QEMU/KVM, OVMF and Pillow installed:

```bash
MODEL=models/qwen3-0.6b-q8_0.asmbin

make os FAST_Q8=1
make os-iso FAST_Q8=1 MODEL="$MODEL"

python3 scripts/verify_console_unicode.py \
    --model "$MODEL" \
    --mode both
```

The test checks VGA text memory directly and compares UEFI
framebuffer screenshots against the documented font bitmaps,
including scaled pixel blocks. It also checks raw UTF-8 serial echo.

Use `--mode vga` or `--mode uefi` to test either console separately.
The UEFI test uses the model embedded in the ISO.
Use `--ovmf` to specify a different firmware path if needed.

Expected result: `44/44 cases passed`.

### Tab completion verification

From the repository root:

~~~bash
MODEL=models/qwen3-0.6b-q8_0.asmbin
make os FAST_Q8=1

python3 scripts/verify_completion.py --model "$MODEL"
~~~

Expected result: `RESULT: 35 checks passed`.

To test BIOS VGA with serial and PS/2 input:

~~~bash
python3 scripts/verify_completion.py --model "$MODEL" \
    --vga-colors

python3 scripts/verify_completion.py --model "$MODEL" \
    --input ps2 --vga-colors
~~~

To test the UEFI GOP framebuffer:

~~~bash
make os-iso FAST_Q8=1 MODEL="$MODEL"

python3 scripts/verify_completion.py --model "$MODEL" \
    --boot uefi --fb-colors

python3 scripts/verify_completion.py --model "$MODEL" \
    --boot uefi --input ps2 --fb-colors
~~~

Each graphical run expects 44 checks: 35 functional checks
and 9 graphical checks.

The suite covers unique and ambiguous prefixes, exact and unknown
commands, conditional commands, ordinary chat input, arguments,
backspace, history, draft restoration and the full 1023-byte
input buffer.

Graphical checks verify proposal placement, prompt colour,
restored input and continued typing.

The suite uses Python's standard library and QEMU/KVM.
UEFI tests require OVMF (default: `/usr/share/ovmf/OVMF.fd`).
Pillow is not required.

For non-default builds, select the matching binary with
`--kernel` or `--iso` and specify the corresponding
`--sessions`, `--net`, `--tlog` or `--qwen35` options.
These options describe the build under test.

PS/2 tests take longer because QMP injects individual keystrokes.
Use `--help` for all options and `--log` to select the raw
serial transcript output file.
