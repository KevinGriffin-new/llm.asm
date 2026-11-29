#!/usr/bin/env bash
# ============================================================================
# scripts/ci_fetch_model.sh — fetch an official Qwen3 checkpoint from Hugging
# Face (pinned revision, SHA-256 verified) and convert it to a Q8_0 .asmbin
# with this repo's own exporter (scripts/export_weights.py).
#
# usage: scripts/ci_fetch_model.sh 0.6b|1.7b [q8_0|q4_0|q4_k ...]   (default: q8_0)
# Q4 models use the committed importance matrix scripts/imatrix/qwen3-<size>.npz.
#
# The exporter consumes BF16 safetensors + tokenizer.json + config.json (not
# GGUF), so the official Qwen/Qwen3-* repos are used. Output:
#   models/qwen3-<size>-<quant>.asmbin for every requested quant, e.g.
#   models/qwen3-0.6b-q8_0.asmbin, models/qwen3-0.6b-q4_0.asmbin
# Optional: set HF_TOKEN to avoid anonymous rate limits.
# Bumping a revision/hash below also changes the CI cache key.
# ============================================================================
set -euo pipefail

SIZE="${1:?usage: ci_fetch_model.sh 0.6b|1.7b [q8_0|q4_0 ...]}"
shift
QUANTS=("$@")
[[ ${#QUANTS[@]} -eq 0 ]] && QUANTS=(q8_0)
cd "$(dirname "$0")/.."

TOKENIZER_SHA=aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4

case "$SIZE" in
  0.6b)
    REPO=Qwen/Qwen3-0.6B
    REV=c1899de289a04d12100db370d81485cdf75e47ca
    CONFIG_SHA=660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd
    SHARDS=(
      "model.safetensors f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
    )
    ;;
  1.7b)
    REPO=Qwen/Qwen3-1.7B
    REV=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
    CONFIG_SHA=1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197
    SHARDS=(
      "model-00001-of-00002.safetensors 169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"
      "model-00002-of-00002.safetensors 912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"
    )
    ;;
  *) echo "unknown size: $SIZE (want 0.6b or 1.7b)" >&2; exit 2 ;;
esac

DIR="models/qwen3-${SIZE}-bf16"
mkdir -p "$DIR"

fetch() {  # fetch <file> <sha256>
    local file="$1" sha="$2" dest="$DIR/$1"
    local url="https://huggingface.co/${REPO}/resolve/${REV}/${file}"
    local auth=()
    [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer ${HF_TOKEN}")
    if [[ -f "$dest" ]] && echo "${sha}  ${dest}" | sha256sum -c --quiet - 2>/dev/null; then
        echo "[fetch] ${file}: already present, hash ok"
        return
    fi
    echo "[fetch] ${url}"
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 "${auth[@]}" -o "$dest" "$url"
    echo "${sha}  ${dest}" | sha256sum -c -
}

fetch config.json "$CONFIG_SHA"
fetch tokenizer.json "$TOKENIZER_SHA"
for s in "${SHARDS[@]}"; do
    read -r file sha <<<"$s"
    fetch "$file" "$sha"
done

if [[ ${#SHARDS[@]} -gt 1 ]]; then
    files=()
    for s in "${SHARDS[@]}"; do files+=("$DIR/${s%% *}"); done
    python3 scripts/merge_safetensors.py "$DIR/model.safetensors.merged" "${files[@]}"
    rm -f "${files[@]}"
    mv "$DIR/model.safetensors.merged" "$DIR/model.safetensors"
fi

for q in "${QUANTS[@]}"; do
    OUT="models/qwen3-${SIZE}-${q}.asmbin"
    case "$q" in
      q8_0) python3 scripts/export_weights.py --model-dir "$DIR" --out "$OUT" --scale-dtype fp16 ;;
      q4_0|q4_k) python3 scripts/export_weights.py --model-dir "$DIR" --out "$OUT" --scale-dtype fp16 \
                   --quant "$q" --imatrix "scripts/imatrix/qwen3-${SIZE}.npz" ;;
      *) echo "unknown quant: $q (want q8_0, q4_0 or q4_k)" >&2; exit 2 ;;
    esac
    ls -l "$OUT"
    sha256sum "$OUT"
done
rm -rf "$DIR"   # free runner disk; the .asmbin files are all the tests need
