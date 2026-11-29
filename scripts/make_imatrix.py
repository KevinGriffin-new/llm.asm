#!/usr/bin/env python3
"""
Build an importance matrix (llama.cpp "imatrix" idea) for Q4_0 export:
mean x^2 of every input channel of every projection group, collected by the
NumPy BF16 reference forward pass (scripts/eval_quant.py) over a calibration
set (scripts/calib: chat turns in the Qwen3 template + plain documents).
export_weights.py --imatrix weights each block's scale search by it, so the
channels that carry large activations are quantized more accurately. The file
format stays plain Q4_0; only the choice of scales changes.

usage: scripts/make_imatrix.py --bf16-dir models/qwen3-0.6b-bf16 \
         --tok-model models/qwen3-0.6b-q8_0.asmbin --out scripts/imatrix/qwen3-0.6b.npz
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_quant import Bf16Ref, tokenize  # noqa: E402

IM_START, IM_END, USER, ASSISTANT, NL, NL2, THINK, THINK_END = 151644, 151645, 872, 77091, 198, 271, 151667, 151668


def calib_sequences(binp, tok_model, calib_dir):
    seqs = []
    chats = json.load(open(os.path.join(calib_dir, "chat.json"), encoding="utf-8"))
    for c in chats:  # <|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n
        u = tokenize(binp, tok_model, c["user"])
        a = tokenize(binp, tok_model, c["assistant"])
        seqs.append([IM_START, USER, NL] + u + [IM_END, NL, IM_START, ASSISTANT, NL, THINK, NL2, THINK_END, NL2]
                    + a + [IM_END, NL])
    for name in sorted(os.listdir(calib_dir)):
        if name.endswith(".txt"):
            text = open(os.path.join(calib_dir, name), encoding="utf-8").read()
            for para in [p for p in text.split("\n\n") if p.strip()]:
                seqs.append(tokenize(binp, tok_model, para))
    return seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--tok-model", required=True, help="any .asmbin (used only for its tokenizer)")
    ap.add_argument("--calib-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib"))
    ap.add_argument("--bin", default="build/asm-llm")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    np.seterr(over="ignore")
    seqs = calib_sequences(a.bin, a.tok_model, a.calib_dir)
    ref = Bf16Ref(a.bf16_dir)
    ref.stats = {}
    ntok = 0
    for i, s in enumerate(seqs):
        ref.logits(s)
        ntok += len(s)
        print(f"  seq {i + 1}/{len(seqs)}: {len(s)} tokens", flush=True)
    out = {k: (v / ntok).astype(np.float32) for k, v in ref.stats.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, ntokens=np.int64(ntok), **out)
    print(f"imatrix: {len(out)} tensors from {ntok} tokens ({len(seqs)} sequences) -> {a.out}")


if __name__ == "__main__":
    main()
