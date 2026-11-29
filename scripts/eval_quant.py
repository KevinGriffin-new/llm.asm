#!/usr/bin/env python3
"""
Quantization quality check for .asmbin models (Q8_0 vs Q4_0 ...).

For each text file the Linux engine (build/asm-llm, the same shared/ kernels
the bare-metal OS runs) is run once per model with --raw --tokens and
--dump-all-logits, so every model sees identical token IDs. A NumPy FP32
forward pass straight from the BF16 safetensors (no quantization at all) is
the reference. Reported per model, over all next-token predictions:
  ppl          perplexity of the text
  KL(ref||m)   mean KL divergence from the BF16 reference distribution (nats)
  top1(ref)    how often the model's argmax equals the reference argmax
  and, for every model after the first, KL / top-1 against the first model.

usage: scripts/eval_quant.py --bf16-dir models/qwen3-0.6b-bf16 \
         --models models/qwen3-0.6b-q8_0.asmbin models/qwen3-0.6b-q4_0.asmbin \
         --texts scripts/eval_texts/*.txt
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew  # noqa: E402


# ---------------------------------------------------------------- reference
def _fq_q8(w, name=None):
    M, K = w.shape
    b = np.frombuffer(ew.quantize_matrix_q8_0_row_split(w), np.uint8).reshape(M, K + K // 16)
    d = b[:, K:].copy().view("<f2").astype(np.float32)
    return (b[:, :K].view(np.int8).astype(np.float32).reshape(M, K // 32, 32) * d[:, :, None]).reshape(M, K)


def _fq_q4(w, name=None):
    M, K = w.shape
    return ew.dequantize_q4_0_rows(ew.quantize_matrix_q4_0_row_split(w), M, K)


_GRP = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
        "gate_proj": "gate_up", "up_proj": "gate_up", "down_proj": "down"}


def make_fq(kind, imatrix=None):
    """Quantize-dequantize function for --ref-fake-quant, optionally imatrix-weighted
    exactly like export_weights.py --imatrix."""
    if kind is None:
        return None
    if kind == "q8_0":
        return _fq_q8
    im = np.load(imatrix) if imatrix else None

    def f(w, name):
        M, K = w.shape
        imp = None
        if im is not None:
            m = re.search(r"layers\.(\d+)\.\w+\.(\w+)$", name)
            imp = im[f"{m.group(1)}.{_GRP[m.group(2)]}"]
        if kind == "q4_0":
            return ew.dequantize_q4_0_rows(ew.quantize_matrix_q4_0_row_split(w, imp=imp), M, K)
        return ew.dequantize_q4k_rows(ew.quantize_matrix_q4k_row_split(w, imp=imp), M, K)
    return f


class Bf16Ref:
    """FP32 forward pass from BF16 weights. fake_quant='q4_0' / 'q8_0' replaces the 7
    projections by their quantize-dequantize image (embedding then Q8_0), so the
    asm engine can be checked against exactly the weights it runs."""

    def __init__(self, model_dir, fake_quant=None, imatrix=None):
        self.fq = make_fq(fake_quant, imatrix)
        self.stats = None  # dict -> accumulate sum(x^2) per input channel of every projection group
        with open(os.path.join(model_dir, "config.json")) as f:
            self.cfg = json.load(f)
        self.path = os.path.join(model_dir, "model.safetensors")
        self.hdr, self.off = ew.load_safetensors_header(self.path)
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def _acc(self, key, x):
        if self.stats is not None:
            x = x.astype(np.float64)
            self.stats[key] = self.stats.get(key, 0.0) + np.sum(x * x, axis=0)

    def t(self, name):
        meta = self.hdr[name]
        s, e = meta["data_offsets"]
        assert meta["dtype"] == "BF16"
        u16 = np.frombuffer(self.mm[self.off + s : self.off + e], dtype=np.uint16)
        return u16.reshape(meta["shape"])

    @staticmethod
    def f32(u16):
        return (u16.astype(np.uint32) << 16).view(np.float32)

    def logits(self, tokens):
        c = self.cfg
        D, H, KV, hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        eps, theta = c["rms_norm_eps"], c["rope_theta"]
        N = len(tokens)
        emb = self.t("model.embed_tokens.weight")
        h = self.f32(emb[np.asarray(tokens)])  # [N, D]
        if self.fq:
            h = _fq_q8(h)

        def rms(x, w):
            return (x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps)).astype(np.float32) * w

        inv = (1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        ang = np.arange(N, dtype=np.float64)[:, None] * inv[None, :]
        cos, sin = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]

        def rope(x):  # [N, nh, hd]
            x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
            return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

        mask = np.triu(np.full((N, N), -np.inf, dtype=np.float32), 1)
        for l in range(c["num_hidden_layers"]):
            p = f"model.layers.{l}"
            def W(n, p=p):
                w = self.f32(self.t(f"{p}.{n}.weight"))
                return self.fq(w, f"{p}.{n}") if (self.fq and w.ndim == 2) else w
            xn = rms(h, W("input_layernorm"))
            self._acc(f"{l}.qkv", xn)
            q = (xn @ W("self_attn.q_proj").T).reshape(N, H, hd)
            k = (xn @ W("self_attn.k_proj").T).reshape(N, KV, hd)
            v = (xn @ W("self_attn.v_proj").T).reshape(N, KV, hd)
            q = rope(rms(q, W("self_attn.q_norm")))
            k = rope(rms(k, W("self_attn.k_norm")))
            att = np.empty((N, H, hd), dtype=np.float32)
            g = H // KV
            for hh in range(H):
                s = (q[:, hh, :] @ k[:, hh // g, :].T) / np.float32(np.sqrt(hd)) + mask
                s = np.exp(s - s.max(axis=1, keepdims=True))
                s /= s.sum(axis=1, keepdims=True)
                att[:, hh, :] = s @ v[:, hh // g, :]
            self._acc(f"{l}.o", att.reshape(N, H * hd))
            h = h + att.reshape(N, H * hd) @ W("self_attn.o_proj").T
            xn = rms(h, W("post_attention_layernorm"))
            self._acc(f"{l}.gate_up", xn)
            gt = xn @ W("mlp.gate_proj").T
            up = xn @ W("mlp.up_proj").T
            act = (gt / (1.0 + np.exp(-gt))) * up
            self._acc(f"{l}.down", act)
            h = h + act @ W("mlp.down_proj").T
        h = rms(h, self.f32(self.t("model.norm.weight")))
        V = emb.shape[0]
        out = np.empty((N, V), dtype=np.float32)
        for r in range(0, V, 16384):
            e = self.f32(emb[r : r + 16384])
            out[:, r : r + 16384] = h @ (_fq_q8(e) if self.fq else e).T
        return out


# ---------------------------------------------------------------- asm engine
def tokenize(binp, model, text):
    r = subprocess.run([binp, "-m", model, "--raw", "-p", text, "-n", "1", "-t", "1", "--print-tokens"],
                       capture_output=True, check=True)
    m = re.search(rb"PROMPT_TOKENS:([0-9,]+)", r.stdout + r.stderr)
    return [int(x) for x in m.group(1).split(b",")]


def asm_logits(binp, model, tokens, threads, vocab):
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as f:
        path = f.name
    try:
        subprocess.run([binp, "-m", model, "--raw", "--tokens", ",".join(map(str, tokens)), "-n", "1",
                        "-t", str(threads), "-c", str(max(256, len(tokens) + 8)), "--dump-all-logits", path],
                       capture_output=True, check=True)
        a = np.fromfile(path, dtype=np.float32)
    finally:
        os.unlink(path)
    return a.reshape(len(tokens), vocab)


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--bin", default="build/asm-llm")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--json", help="write results here")
    ap.add_argument("--ref-fake-quant", choices=["q4_0", "q4_k", "q8_0"],
                    help="reference uses quantize-dequantized projections (kernel exactness check)")
    ap.add_argument("--ref-imatrix", help="imatrix .npz used for --ref-fake-quant (as export --imatrix)")
    a = ap.parse_args()

    np.seterr(over="ignore")
    ref = Bf16Ref(a.bf16_dir, a.ref_fake_quant, a.ref_imatrix)
    vocab = ref.cfg["vocab_size"]
    names = ["bf16-ref"] + [os.path.basename(m) for m in a.models]
    tot = {n: {"nll": 0.0, "kl_ref": 0.0, "top1_ref": 0, "kl_first": 0.0, "top1_first": 0} for n in names}
    npred = 0
    per_text = []
    for tf in a.texts:
        text = open(tf, encoding="utf-8").read()
        toks = tokenize(a.bin, a.models[0], text)
        tgt = np.asarray(toks[1:])
        lps = {"bf16-ref": log_softmax(ref.logits(toks))[:-1]}
        for m in a.models:
            lps[os.path.basename(m)] = log_softmax(asm_logits(a.bin, m, toks, a.threads, vocab))[:-1]
        n = len(tgt)
        npred += n
        lr = lps["bf16-ref"]
        pr = np.exp(lr)
        first = lps[names[1]]
        pf = np.exp(first)
        row = {"text": os.path.basename(tf), "tokens": len(toks)}
        for nm in names:
            lp = lps[nm]
            nll = -lp[np.arange(n), tgt].sum()
            kl = (pr * (lr - lp)).sum()
            t1 = int((lp.argmax(1) == lr.argmax(1)).sum())
            klf = (pf * (first - lp)).sum()
            t1f = int((lp.argmax(1) == first.argmax(1)).sum())
            for k, v in (("nll", nll), ("kl_ref", kl), ("top1_ref", t1), ("kl_first", klf), ("top1_first", t1f)):
                tot[nm][k] += v
            row[nm] = {"ppl": float(np.exp(nll / n)), "kl_ref": float(kl / n), "top1_ref": t1 / n}
        per_text.append(row)
        print(f"{row['text']}: {len(toks)} tokens  " + "  ".join(f"{nm}: ppl {row[nm]['ppl']:.3f}" for nm in names), flush=True)

    print(f"\nAll texts: {npred} next-token predictions")
    print(f"{'model':36s} {'ppl':>8s} {'KL(ref||m)':>11s} {'top1=ref':>9s} {'KL(' + names[1][:10] + '||m)':>22s} {'top1=' + names[1][:10]:>16s}")
    summary = {}
    for nm in names:
        t = tot[nm]
        s = {"ppl": float(np.exp(t["nll"] / npred)), "kl_ref": t["kl_ref"] / npred, "top1_ref": t["top1_ref"] / npred,
             "kl_first": t["kl_first"] / npred, "top1_first": t["top1_first"] / npred}
        summary[nm] = s
        print(f"{nm:36s} {s['ppl']:8.3f} {s['kl_ref']:11.5f} {100 * s['top1_ref']:8.2f}% {s['kl_first']:22.5f} {100 * s['top1_first']:15.2f}%")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"summary": summary, "per_text": per_text, "predictions": npred}, f, indent=1)


if __name__ == "__main__":
    main()
