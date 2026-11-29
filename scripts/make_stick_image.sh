#!/usr/bin/env bash
# ============================================================================
# scripts/make_stick_image.sh — Bootable USB disk image for asm-llm OS
#
# Builds an MBR disk image with BIOS+UEFI GRUB and a single FAT32 partition:
#   /boot/asm-llm-os.elf          kernel (unchanged Multiboot 1 entry)
#   /boot/grub/grub.cfg           menu: one entry per model
#   /boot/grub/models.tab         filename <-> menu title
#   /EFI/BOOT/BOOTX64.EFI         UEFI GRUB
#   /models/*.asmbin              models; swap one by copying a file
#
# The kernel is not modified. GRUB already loads a Multiboot module from the
# filesystem, so a new model is `update_stick_model.sh --add file` (or a
# copy onto the mounted volume) rather than a 1 GB ISO rebuild.
#
# The existing ISO path (scripts/mkiso.sh, `make os-iso`) is unchanged.
#
# Usage:
#   scripts/make_stick_image.sh -o build/asm-llm-os-stick.img \
#       --kernel build/asm-llm-os.elf \
#       --model models/qwen3-0.6b-q8_0.asmbin \
#       --model models/qwen3-0.6b-q4_k.asmbin \
#       --default qwen3-0.6b-q8_0.asmbin \
#       --timeout 8
#
# Options:
#   -o, --output PATH     output disk image (required)
#   --kernel PATH         Multiboot kernel ELF (default: build/asm-llm-os.elf)
#   --model PATH[:label]  add a model (repeatable; label optional)
#   --default NAME|N      default menu entry (filename, title, or 0-based index)
#   --timeout SEC         GRUB menu timeout (default: 8; 0 boots immediately)
#   --spare BYTES         free space on the FAT32 volume (default: 512M)
#   --label NAME          FAT volume label (default: ASMLLMOS, max 11 chars)
#   --cmdline STR         extra Multiboot cmdline passed to every entry
# ============================================================================
set -euo pipefail

PATH="/usr/sbin:/sbin:/usr/bin:/bin:${PATH:-}"

die() { echo "error: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing tool: $1"; }

usage() { sed -n '3,34p' "$0" | sed 's/^# \?//'; exit 2; }

parse_size() {
    # 512M / 2G / 1048576 / 512MB -> bytes
    local s="${1^^}"
    s="${s%B}"
    case "$s" in
        *K) echo $(( ${s%K} * 1024 )) ;;
        *M) echo $(( ${s%M} * 1024 * 1024 )) ;;
        *G) echo $(( ${s%G} * 1024 * 1024 * 1024 )) ;;
        *)  [[ "$s" =~ ^[0-9]+$ ]] || die "bad size: $1"; echo "$s" ;;
    esac
}

# qwen3-1.7b-q4_k.asmbin -> "Qwen3-1.7B Q4_K"
label_from_name() {
    local base="${1##*/}"
    base="${base%.*}"
    local lab
    lab="$(python3 - "$base" <<'PY'
import re, sys
s = sys.argv[1]
m = re.fullmatch(r"(?i)qwen3-([0-9.]+)b[-_](q8_0|q4_0|q4_k)(.*)", s)
if m:
    q = m.group(2).upper().replace("K", "K")
    extra = m.group(3).replace("_", "-").replace("-", " ").strip()
    label = f"Qwen3-{m.group(1)}B {q}"
    if extra:
        label += f" ({extra.strip()})"
    print(label)
else:
    print(s)
PY
)"
    echo "$lab"
}

OUT=""
KERNEL="build/asm-llm-os.elf"
TIMEOUT=8
SPARE="$(parse_size 512M)"
LABEL="ASMLLMOS"
CMDLINE=""
DEFAULT_SPEC=""
# model_paths and model_labels are parallel arrays
MODEL_PATHS=()
MODEL_LABELS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage ;;
        -o|--output) OUT="${2:?}"; shift 2 ;;
        --kernel) KERNEL="${2:?}"; shift 2 ;;
        --model)
            spec="${2:?}"; shift 2
            path="${spec%%:*}"
            if [[ "$spec" == *:* && "$spec" != "$path" ]]; then
                rest="${spec#*:}"
                # allow Windows-ish paths? we only split on the last colon if the
                # left side doesn't exist as a file but the whole spec does.
                if [[ -f "$spec" ]]; then
                    path="$spec"; rest=""
                elif [[ -f "$path" ]]; then
                    :
                else
                    # path:label where path may contain colons — prefer existing file
                    die "model not found: $path (from --model $spec)"
                fi
            else
                rest=""
            fi
            [[ -f "$path" ]] || die "model not found: $path"
            MODEL_PATHS+=("$path")
            if [[ -n "$rest" ]]; then
                MODEL_LABELS+=("$rest")
            else
                MODEL_LABELS+=("$(label_from_name "$path")")
            fi
            ;;
        --default) DEFAULT_SPEC="${2:?}"; shift 2 ;;
        --timeout) TIMEOUT="${2:?}"; shift 2 ;;
        --spare) SPARE="$(parse_size "${2:?}")"; shift 2 ;;
        --label) LABEL="${2:?}"; shift 2 ;;
        --cmdline) CMDLINE="${2:-}"; shift 2 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

[[ -n "$OUT" ]] || die "required: --output PATH"
[[ -f "$KERNEL" ]] || die "kernel not found: $KERNEL"
[[ ${#MODEL_PATHS[@]} -gt 0 ]] || die "required: at least one --model"
[[ ${#LABEL} -le 11 ]] || die "FAT volume label must be <= 11 characters"
[[ "$TIMEOUT" =~ ^[0-9]+$ ]] || die "timeout must be an integer"

need python3
need grub-mkimage
need mcopy
need mmd
need mkfs.vfat

BOOT_IMG="${GRUB_PC_DIR:-/usr/lib/grub/i386-pc}/boot.img"
[[ -f "$BOOT_IMG" ]] || die "GRUB BIOS boot.img not found at $BOOT_IMG (install grub-pc-bin)"
[[ -d /usr/lib/grub/x86_64-efi ]] || die "GRUB UEFI modules not found (install grub-efi-amd64-bin)"

PART_START=2048          # 1 MiB gap for MBR + GRUB core.img
BPS=512
GAP_BYTES=$((PART_START * BPS))

# Image size: 1 MiB gap + FAT32 volume large enough for kernel, EFI, models, spare
files_total=0
files_total=$((files_total + $(stat -c%s "$KERNEL")))
for p in "${MODEL_PATHS[@]}"; do
    files_total=$((files_total + $(stat -c%s "$p")))
done
# EFI GRUB + cfg + FAT metadata overhead
overhead=$((32 * 1024 * 1024))
vol_bytes=$((files_total + SPARE + overhead))
# FAT32 needs >= 65525 clusters. With 4 KiB clusters that is ~256 MiB, plus FAT/reserved (~288 MiB);
# smaller volumes can make firmware (OVMF) refuse to mount the ESP.
min_vol=$((288 * 1024 * 1024))
[[ $vol_bytes -lt $min_vol ]] && vol_bytes=$min_vol
vol_bytes=$(( (vol_bytes + 1024*1024 - 1) / (1024*1024) * (1024*1024) ))
img_bytes=$((GAP_BYTES + vol_bytes))
vol_sectors=$((vol_bytes / BPS))
img_sectors=$((img_bytes / BPS))

OUT_DIR="$(dirname "$OUT")"
mkdir -p "$OUT_DIR"
OUT="$(cd "$OUT_DIR" && pwd)/$(basename "$OUT")"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/asm-llm-stick.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

echo "[stick] kernel : $KERNEL ($(stat -c%s "$KERNEL") bytes)"
for i in "${!MODEL_PATHS[@]}"; do
    echo "[stick] model  : ${MODEL_PATHS[$i]}  ->  /models/$(basename "${MODEL_PATHS[$i]}")  (${MODEL_LABELS[$i]})"
done
echo "[stick] image  : $OUT  ($((img_bytes / 1024 / 1024)) MiB; $((SPARE / 1024 / 1024)) MiB spare)"

# --- GRUB early config: find the FAT volume by kernel path, then load grub.cfg
cat > "$WORK/embed.cfg" <<'EOF'
search --no-floppy --file --set=root /boot/asm-llm-os.elf
set prefix=($root)/boot/grub
configfile $prefix/grub.cfg
EOF

echo "[stick] building BIOS GRUB core.img..."
grub-mkimage -O i386-pc -c "$WORK/embed.cfg" -p /boot/grub -o "$WORK/core.img" \
    biosdisk part_msdos fat normal configfile multiboot serial terminal \
    search search_fs_file echo ls
core_size=$(stat -c%s "$WORK/core.img")
core_sectors=$(( (core_size + BPS - 1) / BPS ))
# first sector is diskboot; the rest must fit in the 1 MiB gap after MBR
[[ $((1 + core_sectors)) -lt $PART_START ]] || \
    die "GRUB core.img is ${core_size} bytes and would overlap the FAT partition"

echo "[stick] building UEFI GRUB BOOTX64.EFI..."
grub-mkimage -O x86_64-efi -c "$WORK/embed.cfg" -p /boot/grub -o "$WORK/BOOTX64.EFI" \
    part_msdos part_gpt fat normal configfile multiboot serial terminal terminfo \
    search search_fs_file echo ls all_video efi_gop efi_uga video

# --- Resolve default menu entry
DEFAULT_VALUE=0
if [[ -n "$DEFAULT_SPEC" ]]; then
    found=""
    if [[ "$DEFAULT_SPEC" =~ ^[0-9]+$ ]]; then
        [[ "$DEFAULT_SPEC" -lt ${#MODEL_PATHS[@]} ]] || die "--default index out of range: $DEFAULT_SPEC"
        DEFAULT_VALUE="${MODEL_LABELS[$DEFAULT_SPEC]}"
        found=1
    else
        for i in "${!MODEL_PATHS[@]}"; do
            base="$(basename "${MODEL_PATHS[$i]}")"
            if [[ "$DEFAULT_SPEC" == "$base" || "$DEFAULT_SPEC" == "${MODEL_LABELS[$i]}" || \
                  "$DEFAULT_SPEC" == "${MODEL_PATHS[$i]}" ]]; then
                DEFAULT_VALUE="${MODEL_LABELS[$i]}"
                found=1
                break
            fi
        done
    fi
    [[ -n "$found" ]] || die "--default did not match a model: $DEFAULT_SPEC"
else
    DEFAULT_VALUE="${MODEL_LABELS[0]}"
fi

# --- grub.cfg + models.tab
{
    echo "# Generated by scripts/make_stick_image.sh. The kernel is a Multiboot"
    echo "# module-loader only: to swap a model, copy a new .asmbin into /models"
    echo "# (or run scripts/update_stick_model.sh) and, if needed, change 'default'."
    echo "serial --unit=0 --speed=115200 --word=8 --parity=no --stop=1"
    echo "terminal_input console serial"
    echo "terminal_output console serial"
    echo "set timeout=${TIMEOUT}"
    echo "set default=\"${DEFAULT_VALUE}\""
    echo
    echo "### BEGIN MODELS"
    for i in "${!MODEL_PATHS[@]}"; do
        base="$(basename "${MODEL_PATHS[$i]}")"
        lab="${MODEL_LABELS[$i]}"
        echo "menuentry \"${lab}\" {"
        if [[ -n "$CMDLINE" ]]; then
            echo "    multiboot /boot/asm-llm-os.elf ${CMDLINE}"
        else
            echo "    multiboot /boot/asm-llm-os.elf"
        fi
        echo "    module /models/${base}"
        echo "    boot"
        echo "}"
        echo
    done
    echo "### END MODELS"
} > "$WORK/grub.cfg"

{
    for i in "${!MODEL_PATHS[@]}"; do
        printf '%s\t%s\n' "$(basename "${MODEL_PATHS[$i]}")" "${MODEL_LABELS[$i]}"
    done
} > "$WORK/models.tab"

# --- Disk image: sparse file + MBR + GRUB core.img in the 1 MiB gap
rm -f "$OUT"
truncate -s "$img_bytes" "$OUT"

python3 - "$OUT" "$BOOT_IMG" "$WORK/core.img" "$PART_START" "$vol_sectors" <<'PY'
import struct, sys

img_path, boot_path, core_path, part_start, vol_sectors = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
BPS = 512
part_start = int(part_start)
vol_sectors = int(vol_sectors)

boot = open(boot_path, "rb").read()
if len(boot) != 512 or boot[510:512] != b"\x55\xAA":
    raise SystemExit("boot.img is not a 512-byte GRUB boot sector")
core = bytearray(open(core_path, "rb").read())
if len(core) < 512:
    raise SystemExit("core.img is too small")

# Pad core.img to a whole number of sectors
if len(core) % BPS:
    core.extend(b"\x00" * (BPS - (len(core) % BPS)))
core_sectors = len(core) // BPS
# diskboot blocklist: last 12 bytes of the first sector (offsets 0x1F4..0x1FF)
#   u64 start LBA of the rest of core.img, u16 length in sectors, u16 load segment
# Default start is already 2 (core at LBA 1, remainder at LBA 2). Patch length.
start, length, seg = struct.unpack_from("<QHH", core, 0x1F4)
# Keep the built-in load segment (0x0820) and place core at LBA 1.
struct.pack_into("<QHH", core, 0x1F4, 2, core_sectors - 1, seg if seg else 0x0820)

def lba_to_chs(lba):
    hpc, spt = 255, 63
    c = lba // (hpc * spt)
    rem = lba % (hpc * spt)
    h = rem // spt
    s = rem % spt + 1
    if c > 1023:
        c, h, s = 1023, 254, 63
    return bytes((h, ((c >> 8) << 6) | (s & 0x3F), c & 0xFF))

# Partition entry: bootable FAT32 LBA (0x0C)
start_chs = lba_to_chs(part_start)
end_chs = lba_to_chs(part_start + vol_sectors - 1)
part = struct.pack("<B3sB3sII", 0x80, start_chs, 0x0C, end_chs, part_start, vol_sectors)

# MBR: GRUB boot.img code (440 bytes) + disk signature + 4 partition slots + 55AA.
# boot.img already has GRUB_BOOT_MACHINE_KERNEL_SECTOR (0x5C) = 1.
mbr = bytearray(boot[:440])
mbr += struct.pack("<I", 0x4D4C5341)  # disk signature 'ASLM'
mbr += b"\x00\x00"
mbr += part + b"\x00" * 48
mbr += b"\x55\xAA"
if len(mbr) != 512:
    raise SystemExit(f"internal error: MBR is {len(mbr)} bytes")

with open(img_path, "r+b") as f:
    f.write(mbr)
    f.write(core)
    # sanity: must not reach the partition
    if f.tell() > part_start * BPS:
        raise SystemExit("core.img overlaps the FAT partition")

print(f"[stick] MBR + GRUB core.img at LBA 1 ({core_sectors} sectors, {len(core)} bytes)")
PY

echo "[stick] formatting FAT32 at LBA ${PART_START}..."
# -I: the target is a whole-disk file; --offset starts the FS at the partition
mkfs.vfat -F 32 -n "$LABEL" -S 512 -s 8 -h "$PART_START" --offset="$PART_START" -I "$OUT"

# mtools: address partition 1 of the image as drive s:
MTOOLSRC="$WORK/mtoolsrc"
cat > "$MTOOLSRC" <<EOF
mtools_skip_check=1
mtools_fat_compatibility=1
drive s: file="$OUT" partition=1
EOF
export MTOOLSRC

echo "[stick] copying boot files..."
mmd s:/boot
mmd s:/boot/grub
mmd s:/models
mmd s:/EFI
mmd s:/EFI/BOOT
mcopy -o "$KERNEL"          s:/boot/asm-llm-os.elf
mcopy -o "$WORK/grub.cfg"   s:/boot/grub/grub.cfg
mcopy -o "$WORK/models.tab" s:/boot/grub/models.tab
mcopy -o "$WORK/BOOTX64.EFI" s:/EFI/BOOT/BOOTX64.EFI

for i in "${!MODEL_PATHS[@]}"; do
    base="$(basename "${MODEL_PATHS[$i]}")"
    echo "[stick] copying ${base} ($(stat -c%s "${MODEL_PATHS[$i]}") bytes)..."
    mcopy -o "${MODEL_PATHS[$i]}" "s:/models/${base}"
done

echo "[stick] volume listing:"
mdir s:/
mdir s:/boot
mdir s:/boot/grub
mdir s:/models
mdir s:/EFI/BOOT

# Record a small sidecar with sha256 + layout for humans and update_stick_model.sh
{
    echo "format=asm-llm-stick-v1"
    echo "part_start_lba=${PART_START}"
    echo "volume_label=${LABEL}"
    echo "default=${DEFAULT_VALUE}"
    echo "timeout=${TIMEOUT}"
    echo "kernel=$(basename "$KERNEL")"
    for i in "${!MODEL_PATHS[@]}"; do
        echo "model=$(basename "${MODEL_PATHS[$i]}")	${MODEL_LABELS[$i]}"
    done
} > "${OUT}.meta"

echo "[stick] wrote $OUT"
ls -lh "$OUT"
