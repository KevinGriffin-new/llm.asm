#!/usr/bin/env python3
"""Append a separate Q4_K LM head to an existing Qwen3 .asmbin (v2 or v4, tied or
untied), without touching any other byte of the model: the layers, embedding and
tokenizer stay bit-identical, the header gets FLAG_Q4K_HEAD, version 4,
off_lm_head and the new file size. The same layout export_weights.py
--head-quant q4_k writes.

Head weights come from the BF16 checkpoint (--model-dir, best) or, without it,
from the file's own Q8_0 head (dequantized; what the kernel's run-time
rebuild does). Importance: --imatrix key "lm_head" if given and present, else
the final-norm weight squared.

  scripts/add_q4k_head.py --in model.asmbin --out model-q4khead.asmbin \
      [--model-dir models/qwen3-1.7b-bf16] [--imatrix FILE.npz]
"""
import argparse, os, shutil, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew
from atomic_output import atomic_output

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model-dir")
ap.add_argument("--imatrix")
a = ap.parse_args()

mm = np.memmap(a.inp, dtype=np.uint8, mode="r")
hdr = bytearray(mm[:ew.HEADER_SIZE])
ver, dim = struct.unpack_from("<II", hdr, 4)
vocab, = struct.unpack_from("<I", hdr, 32)
flags, = struct.unpack_from("<I", hdr, 60)
off_embed, = struct.unpack_from("<Q", hdr, 72)
off_norm, = struct.unpack_from("<Q", hdr, 96)
fsize, = struct.unpack_from("<Q", hdr, 104)
off_lmh, = struct.unpack_from("<Q", hdr, 112)
if ver not in (2, 4) or not flags & ew.FLAG_FP16_SCALES:
    sys.exit("error: need a v2/v4 .asmbin with fp16 scales")
if flags & (ew.FLAG_Q4K_HEAD | ew.FLAG_Q4_EMBED | 64):
    sys.exit("error: the model already has a Q4 head / Q4 embedding / Q1 weights")
if dim % 256:
    sys.exit(f"error: dim {dim} is not a multiple of 256")
tied = bool(flags & ew.FLAG_TIED_EMB)
src_off = off_embed if tied else off_lmh
if fsize != os.path.getsize(a.inp):
    sys.exit("error: header file_size does not match the file")

g = np.frombuffer(bytes(mm[off_norm:off_norm + 4 * dim]), dtype="<f4").astype(np.float32)
imp, src_imp = g * g, "final-norm weight^2"
if a.imatrix:
    im = np.load(a.imatrix)
    if "lm_head" in im.files:
        imp, src_imp = im["lm_head"].astype(np.float32), "imatrix lm_head"
ck = ew.Checkpoint(a.model_dir) if a.model_dir else None
name = "model.embed_tokens.weight" if tied else "lm_head.weight"
q8s = dim + dim // 16
print(f"{a.inp}: v{ver} dim {dim} vocab {vocab} {'tied' if tied else 'untied'}; head from "
      f"{'BF16 ' + name if ck else 'the Q8_0 head in the file'}, importance {src_imp}")

base = (fsize + 63) & ~63          # the head starts 64-byte aligned at the old end
step = max(1, ew.Q4K_CHUNK_ELEMS // dim)
with atomic_output(a.out) as out:
    with open(a.inp, "rb") as f:
        shutil.copyfileobj(f, out, 1 << 24)
    out.write(b"\0" * (base - fsize))
    for r0 in range(0, vocab, step):
        r1 = min(vocab, r0 + step)
        if ck:
            w = ck.read_rows_f32(name, r0, r1)
        else:
            b = np.asarray(mm[src_off + r0 * q8s:src_off + r1 * q8s]).reshape(r1 - r0, q8s)
            d = b[:, dim:].copy().view("<f2").astype(np.float32)
            w = (b[:, :dim].view(np.int8).astype(np.float32).reshape(r1 - r0, dim // 32, 32)
                 * d[:, :, None]).reshape(r1 - r0, dim)
        out.write(ew.quantize_matrix_q4k_row_split(w, imp=imp))
    end = out.tell()
    new_size = (end + 63) & ~63
    out.write(b"\0" * (new_size - end))
    struct.pack_into("<I", hdr, 4, 4)
    struct.pack_into("<I", hdr, 60, flags | ew.FLAG_Q4K_HEAD)
    struct.pack_into("<Q", hdr, 104, new_size)
    struct.pack_into("<Q", hdr, 112, base)
    out.seek(0)
    out.write(bytes(hdr))
print(f"wrote {a.out}: {new_size:,} bytes (+{new_size - fsize:,}), off_lm_head {base:,}, flags 0x{flags | ew.FLAG_Q4K_HEAD:x}")
