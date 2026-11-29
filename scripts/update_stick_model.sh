#!/usr/bin/env bash
# ============================================================================
# scripts/update_stick_model.sh — Update models/kernel on an existing stick image
#
# Copies files into the FAT32 partition of a disk image built by
# scripts/make_stick_image.sh, without rebuilding the kernel or the image
# layout. Use this to swap a model after the first flash (on a real stick,
# you can also mount the ASMLLMOS volume and copy the file yourself).
#
# Usage:
#   scripts/update_stick_model.sh IMAGE --list
#   scripts/update_stick_model.sh IMAGE --add models/qwen3-0.6b-q4_k.asmbin
#   scripts/update_stick_model.sh IMAGE --add models/foo.asmbin:"Custom title"
#   scripts/update_stick_model.sh IMAGE --default qwen3-0.6b-q4_k.asmbin
#   scripts/update_stick_model.sh IMAGE --remove qwen3-0.6b-q8_0.asmbin
#   scripts/update_stick_model.sh IMAGE --kernel build/asm-llm-os.elf
#   scripts/update_stick_model.sh IMAGE --timeout 8
#
# Does not write to a physical disk; IMAGE must be a regular file.
# ============================================================================
set -euo pipefail

PATH="/usr/sbin:/sbin:/usr/bin:/bin:${PATH:-}"

die() { echo "error: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing tool: $1"; }

usage() { sed -n '3,22p' "$0" | sed 's/^# \?//'; exit 2; }

label_from_name() {
    local base="${1##*/}"
    base="${base%.*}"
    python3 - "$base" <<'PY'
import re, sys
s = sys.argv[1]
m = re.fullmatch(r"(?i)qwen3-([0-9.]+)b[-_](q8_0|q4_0|q4_k)(.*)", s)
if m:
    q = m.group(2).upper()
    extra = m.group(3).replace("_", "-").replace("-", " ").strip()
    label = f"Qwen3-{m.group(1)}B {q}"
    if extra:
        label += f" ({extra.strip()})"
    print(label)
else:
    print(s)
PY
}

IMAGE=""
LIST=0
TIMEOUT=""
DEFAULT_SPEC=""
KERNEL=""
ADD_PATHS=()
ADD_LABELS=()
REMOVE=()
CMDLINE_SET=0
CMDLINE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage ;;
        --list) LIST=1; shift ;;
        --add)
            spec="${2:?}"; shift 2
            path="${spec%%:*}"
            if [[ -f "$spec" ]]; then
                path="$spec"; rest=""
            elif [[ -f "$path" && "$spec" == *:* ]]; then
                rest="${spec#*:}"
            else
                die "model not found: $spec"
            fi
            ADD_PATHS+=("$path")
            if [[ -n "${rest:-}" ]]; then
                ADD_LABELS+=("$rest")
            else
                ADD_LABELS+=("$(label_from_name "$path")")
            fi
            ;;
        --remove) REMOVE+=("${2:?}"); shift 2 ;;
        --default) DEFAULT_SPEC="${2:?}"; shift 2 ;;
        --kernel) KERNEL="${2:?}"; shift 2 ;;
        --timeout) TIMEOUT="${2:?}"; shift 2 ;;
        --cmdline) CMDLINE_SET=1; CMDLINE="${2:-}"; shift 2 ;;
        --) shift; break ;;
        -*) die "unknown argument: $1 (try --help)" ;;
        *)
            if [[ -z "$IMAGE" ]]; then
                IMAGE="$1"; shift
            else
                die "unexpected argument: $1"
            fi
            ;;
    esac
done

[[ -n "$IMAGE" ]] || die "required: IMAGE (try --help)"
[[ -f "$IMAGE" ]] || die "image not found: $IMAGE"
[[ -f "$IMAGE" && ! -b "$IMAGE" ]] || die "refusing to operate on a block device: $IMAGE"
need mcopy
need mmd
need python3

WORK="$(mktemp -d "${TMPDIR:-/tmp}/asm-llm-stick-upd.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

# Confirm this looks like our MBR+FAT32 stick (bootable 0x0C partition at LBA 2048)
python3 - "$IMAGE" <<'PY' || die "not an asm-llm MBR stick image (expected a bootable FAT32 partition)"
import struct, sys
path = sys.argv[1]
with open(path, "rb") as f:
    mbr = f.read(512)
if len(mbr) != 512 or mbr[510:512] != b"\x55\xAA":
    raise SystemExit(1)
bootable, ptype, start, size = mbr[446], mbr[450], struct.unpack_from("<I", mbr, 446+8)[0], struct.unpack_from("<I", mbr, 446+12)[0]
# Accept our layout (type 0x0C, start 2048) and close variants (0x0B, other starts)
if ptype not in (0x0B, 0x0C, 0xEF) or size < 1000:
    raise SystemExit(1)
print(f"[stick] partition 1: type=0x{ptype:02x} start_lba={start} sectors={size}")
PY

MTOOLSRC="$WORK/mtoolsrc"
cat > "$MTOOLSRC" <<EOF
mtools_skip_check=1
mtools_fat_compatibility=1
drive s: file="$(cd "$(dirname "$IMAGE")" && pwd)/$(basename "$IMAGE")" partition=1
EOF
export MTOOLSRC

# Make sure the expected directories exist
mmd -D s s:/boot >/dev/null 2>&1 || true
mmd -D s s:/boot/grub >/dev/null 2>&1 || true
mmd -D s s:/models >/dev/null 2>&1 || true

extract() {
    local src="$1" dst="$2"
    mcopy -o "$src" "$dst" 2>/dev/null || true
}

# Load existing models.tab and grub.cfg if present
TAB="$WORK/models.tab"
CFG="$WORK/grub.cfg"
extract s:/boot/grub/models.tab "$TAB"
extract s:/boot/grub/grub.cfg "$CFG"
[[ -f "$TAB" ]] || : > "$TAB"
[[ -f "$CFG" ]] || die "image has no /boot/grub/grub.cfg (not a stick image from make_stick_image.sh?)"

# Apply file changes first
if [[ -n "$KERNEL" ]]; then
    [[ -f "$KERNEL" ]] || die "kernel not found: $KERNEL"
    echo "[stick] updating /boot/asm-llm-os.elf ($(stat -c%s "$KERNEL") bytes)"
    mcopy -o "$KERNEL" s:/boot/asm-llm-os.elf
fi

for i in "${!ADD_PATHS[@]}"; do
    base="$(basename "${ADD_PATHS[$i]}")"
    echo "[stick] adding /models/${base} ($(stat -c%s "${ADD_PATHS[$i]}") bytes)  [${ADD_LABELS[$i]}]"
    mcopy -o "${ADD_PATHS[$i]}" "s:/models/${base}"
    # upsert tab
    python3 - "$TAB" "$base" "${ADD_LABELS[$i]}" <<'PY'
import sys
path, name, label = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
for line in open(path, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line.strip():
        continue
    fn = line.split("\t", 1)[0]
    if fn != name:
        rows.append(line)
rows.append(f"{name}\t{label}")
open(path, "w", encoding="utf-8").write("\n".join(rows) + ("\n" if rows else ""))
PY
done

for spec in "${REMOVE[@]}"; do
    base="${spec##*/}"
    echo "[stick] removing /models/${base}"
    mdel "s:/models/${base}" 2>/dev/null || die "model not on image: $base"
    python3 - "$TAB" "$base" <<'PY'
import sys
path, name = sys.argv[1], sys.argv[2]
rows = []
for line in open(path, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line.strip():
        continue
    if line.split("\t", 1)[0] != name:
        rows.append(line)
open(path, "w", encoding="utf-8").write("\n".join(rows) + ("\n" if rows else ""))
PY
done

# Read current timeout/default/cmdline from grub.cfg, then rewrite menu
python3 - "$CFG" "$TAB" "${TIMEOUT:-}" "${DEFAULT_SPEC:-}" "$CMDLINE_SET" "$CMDLINE" <<'PY'
import re, sys
cfg_path, tab_path, timeout, default_spec, cmdline_set, cmdline = sys.argv[1:7]

text = open(cfg_path, encoding="utf-8").read()

def grab(pattern, default=""):
    m = re.search(pattern, text)
    return m.group(1) if m else default

cur_timeout = grab(r'(?m)^set timeout=([0-9]+)', "8")
cur_default = grab(r'(?m)^set default="?([^"\n]+)"?', "0")
# existing cmdline on the first multiboot line, if any
cm = re.search(r'(?m)^\s*multiboot /boot/asm-llm-os.elf(?: (.*))?$', text)
cur_cmdline = (cm.group(1) or "").strip() if cm else ""
if timeout:
    cur_timeout = timeout
if cmdline_set == "1":
    cur_cmdline = cmdline

models = []
for line in open(tab_path, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line.strip():
        continue
    if "\t" in line:
        fn, lab = line.split("\t", 1)
    else:
        fn, lab = line, line
    models.append((fn, lab))

if not models:
    raise SystemExit("error: no models left on the stick (add one with --add)")

def match_default(spec):
    if not spec:
        return None
    if re.fullmatch(r"[0-9]+", spec):
        i = int(spec)
        if i < 0 or i >= len(models):
            raise SystemExit(f"error: --default index out of range: {spec}")
        return models[i][1]
    for fn, lab in models:
        if spec in (fn, lab, fn.rsplit(".", 1)[0]):
            return lab
    raise SystemExit(f"error: --default did not match a model: {spec}")

new_default = match_default(default_spec)
if new_default is None:
    # keep current default if the title still exists, else first model
    titles = [lab for _, lab in models]
    new_default = cur_default if cur_default in titles else titles[0]

mb = f"    multiboot /boot/asm-llm-os.elf {cur_cmdline}".rstrip()
entries = []
for fn, lab in models:
    entries.append(
        f'menuentry "{lab}" {{\n{mb}\n    module /models/{fn}\n    boot\n}}\n'
    )

body = f"""# Generated by scripts/make_stick_image.sh / update_stick_model.sh.
# The kernel is a Multiboot module-loader only: to swap a model, copy a
# new .asmbin into /models and, if needed, change 'default'.
serial --unit=0 --speed=115200 --word=8 --parity=no --stop=1
terminal_input console serial
terminal_output console serial
set timeout={cur_timeout}
set default="{new_default}"

### BEGIN MODELS
{"".join(entries)}### END MODELS
"""
open(cfg_path, "w", encoding="utf-8").write(body)
print(f"[stick] default={new_default!r}  timeout={cur_timeout}  models={len(models)}")
PY

mcopy -o "$CFG" s:/boot/grub/grub.cfg
mcopy -o "$TAB" s:/boot/grub/models.tab

if [[ "$LIST" -eq 1 || ${#ADD_PATHS[@]} -gt 0 || ${#REMOVE[@]} -gt 0 || -n "$DEFAULT_SPEC" || -n "$KERNEL" ]]; then
    echo "[stick] /models:"
    mdir s:/models || true
    echo "[stick] grub.cfg default/timeout:"
    mtype s:/boot/grub/grub.cfg | sed -n '1,20p'
fi
