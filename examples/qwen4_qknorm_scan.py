"""Weight-only q/k-norm scan of the full-attention layers of a hybrid Qwen checkpoint, by HTTP range reads.

Written for Qwen4-35B-A3B (the default) and also run on Qwen3.8-27B. Both put full attention in every fourth layer
and share the q/k-norm and partial-RoPE layout below.

Fetches only the `self_attn.q_norm.weight` and `self_attn.k_norm.weight` tensors of the full-attention layers
(10 of 40 in Qwen4-35B-A3B, 16 of 64 in Qwen3.8-27B), at a pinned Hub revision, by reading each shard's safetensors
header and then the tensor's byte range. No other weight is downloaded. Every fetched tensor is SHA-256 hashed in
the output.

What it measures (see docs/qwen4.md for the derivation and its status, and docs/qwen3.8.md):
  - The q/k RMSNorm applies the gain `1 + w` in float32 (`Qwen4MoeTextRMSNorm`, `Qwen3_5RMSNorm`), over the full
    head (256). Any other `model_type` is refused.
  - RoPE rotates only the first 64 dims (partial_rotary_factor 0.25), in rotate_half pairs (j, j + 32), j < 32.
    Rotary planes are classified with the Qwen3 criterion of `qknorm_gauge_iff`: "circle" iff both the q gains and
    the k gains are pair-symmetric in absolute value, else "sign". The partial-rotary extension of that theorem is
    not yet proved.
  - The remaining 192 dims are position-free. There the derived gauge is the orthogonal group of each set of
    coordinates sharing the same |g_q · g_k| (not proved in Lean). Generic products give ±1 per coordinate.

    python examples/qwen4_qknorm_scan.py --out results/qwen4-35b-a3b-qknorm-scan.json
    python examples/qwen4_qknorm_scan.py --repo Qwen/Qwen3.8-27B \\
        --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --out results/qwen3.8-27b-qknorm-scan.json
"""
import argparse
import hashlib
import json
import struct
import urllib.request
from collections import Counter

import numpy as np

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"   # reset in main() from --repo / --revision
PREFIX = "model.language_model.layers"
# model_type -> the Transformers norm class whose gain rule (float32 `1 + w`) this scan applies
GAIN_RULES = {"qwen4_moe": "Qwen4MoeTextRMSNorm", "qwen3_5": "Qwen3_5RMSNorm"}


def get(path, start=None, end=None):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "weight-relations-scan"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def header(shard, cache):
    if shard not in cache:
        n = struct.unpack("<Q", get(shard, 0, 7))[0]
        cache[shard] = (8 + n, json.loads(get(shard, 8, 8 + n - 1)))
    return cache[shard]


def tensor(name, weight_map, cache):
    shard = weight_map[name]
    base, h = header(shard, cache)
    meta = h[name]
    if meta["dtype"] != "BF16":
        raise SystemExit(f"{name}: dtype {meta['dtype']}, expected BF16")
    a, b = meta["data_offsets"]
    raw = get(shard, base + a, base + b - 1)
    if len(raw) != b - a:
        raise SystemExit(f"{name}: short read")
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32).reshape(meta["shape"]), hashlib.sha256(raw).hexdigest(), shard


def classify(gq, gk, rot):
    """gq, gk: float32 effective gains (1 + w). Rotary planes (j, j + rot/2) and position-free coordinates."""
    h = rot // 2
    planes = []
    for j in range(h):
        sq = abs(gq[j]) == abs(gq[j + h])
        sk = abs(gk[j]) == abs(gk[j + h])
        rel = lambda x, y: abs(abs(x) - abs(y)) / max(abs(x), abs(y))
        planes.append({"plane": j, "q_pair": [float(gq[j]), float(gq[j + h])], "k_pair": [float(gk[j]), float(gk[j + h])],
                       "class": "circle" if (sq and sk) else "sign",
                       "max_rel_gap": float(max(rel(gq[j], gq[j + h]), rel(gk[j], gk[j + h])))})
    prod = np.abs(gq[rot:].astype(np.float64) * gk[rot:].astype(np.float64))   # exact for float32 inputs
    mult = Counter(prod.tolist())
    groups = sorted((m for m in mult.values() if m > 1), reverse=True)
    return planes, {"coordinates": int(prod.size), "distinct_products": len(mult),
                    "repeated_groups": groups, "continuous_dimension": int(sum(m * (m - 1) // 2 for m in groups)),
                    "min_abs_product": float(prod.min()), "max_abs_product": float(prod.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REVISION, help="a full commit sha, so the scan is pinned")
    a = ap.parse_args()
    global BASE
    BASE = f"https://huggingface.co/{a.repo}/resolve/{a.revision}/"
    cfg = json.loads(get("config.json"))
    if cfg.get("model_type") not in GAIN_RULES:
        raise SystemExit(f"model_type {cfg.get('model_type')!r}: gain rule not checked; known: {sorted(GAIN_RULES)}")
    tc = cfg["text_config"]
    hd = tc["head_dim"]
    rot = int(hd * tc["rope_parameters"]["partial_rotary_factor"])
    full = [i for i, t in enumerate(tc["layer_types"]) if t == "full_attention"]
    weight_map = json.loads(get("model.safetensors.index.json"))["weight_map"]
    cache, layers, hashes = {}, [], {}
    for i in full:
        gains = {}
        for side in ("q", "k"):
            name = f"{PREFIX}.{i}.self_attn.{side}_norm.weight"
            w, digest, shard = tensor(name, weight_map, cache)
            if w.shape != (hd,):
                raise SystemExit(f"{name}: shape {w.shape}")
            hashes[name] = {"sha256_bf16_bytes": digest, "shard": shard}
            gains[side] = (np.float32(1.0) + w).astype(np.float32)          # GAIN_RULES: x * (1 + w)
        planes, nope = classify(gains["q"], gains["k"], rot)
        cnt = Counter(p["class"] for p in planes)
        gaps = [p["max_rel_gap"] for p in planes]
        layers.append({"layer": i, "rotary_planes": len(planes), "circle": cnt["circle"], "sign": cnt["sign"],
                       "within_1pct": sum(g <= 0.01 for g in gaps), "within_5pct": sum(g <= 0.05 for g in gaps),
                       "circle_planes": [p["plane"] for p in planes if p["class"] == "circle"],
                       "position_free": nope, "planes": planes})
    out = {"repo": a.repo, "revision": a.revision, "head_dim": hd, "rotary_dim": rot,
           "rope_theta": tc["rope_parameters"]["rope_theta"], "full_attention_layers": full,
           "num_attention_heads": tc["num_attention_heads"], "num_key_value_heads": tc["num_key_value_heads"],
           "gain_rule": f"float32 1 + w ({GAIN_RULES[cfg['model_type']]})", "tensors": hashes,
           "summary": {"rotary_planes": sum(l["rotary_planes"] for l in layers),
                       "circle": sum(l["circle"] for l in layers), "sign": sum(l["sign"] for l in layers),
                       "within_1pct": sum(l["within_1pct"] for l in layers),
                       "within_5pct": sum(l["within_5pct"] for l in layers),
                       "position_free_continuous_dimension": sum(l["position_free"]["continuous_dimension"]
                                                                 for l in layers)},
           "status": {"rotary_criterion": "Qwen3 criterion (qknorm_gauge_iff); partial-rotary extension not proved",
                      "position_free_criterion": "derived (docs/qwen4.md), not proved in Lean"},
           "layers": layers}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out["summary"]))
    for l in layers:
        print(l["layer"], "circle", l["circle"], "sign", l["sign"], "<=1%", l["within_1pct"],
              "position-free continuous dim", l["position_free"]["continuous_dimension"],
              "distinct products", l["position_free"]["distinct_products"])


if __name__ == "__main__":
    main()
