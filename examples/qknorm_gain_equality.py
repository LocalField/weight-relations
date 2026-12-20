"""Exact q/k-norm gain equalities in the full-attention layers of a hybrid Qwen checkpoint, by HTTP range reads.

Companion to `qwen4_qknorm_scan.py`, whose fetch helpers it reuses (same pinned revision, same tensors, nothing else
downloaded). Per full-attention layer it records:
  - how many coordinates have bit-identical stored q_norm and k_norm weights, split into the rotary block (first
    `rotary_dim` dims) and the position-free block;
  - for the position-free block: the range of each weight, how many bf16 values lie in that range, how many distinct
    weights occur, and how many distinct |g_q * g_k| (gain = 1 + w). These decide the position-free score gauge
    (docs/qwen4.md, docs/qwen3.8.md).

    python examples/qknorm_gain_equality.py --out results/qwen4-35b-a3b-qknorm-gain-equality.json
    python examples/qknorm_gain_equality.py --repo Qwen/Qwen3.8-27B \\
        --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --out results/qwen3.8-27b-qknorm-gain-equality.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_qknorm_scan as scan  # noqa: E402

BF16 = np.unique((np.arange(65536, dtype=np.uint32) << 16).view(np.float32))
BF16 = BF16[np.isfinite(BF16)]


def block_stats(w):
    lo, hi = float(w.min()), float(w.max())
    return {"min": lo, "max": hi, "bf16_values_in_range": int(((BF16 >= lo) & (BF16 <= hi)).sum()),
            "distinct": int(np.unique(w).size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=scan.REPO)
    ap.add_argument("--revision", default=scan.REVISION, help="a full commit sha, so the scan is pinned")
    a = ap.parse_args()
    scan.BASE = f"https://huggingface.co/{a.repo}/resolve/{a.revision}/"
    cfg = json.loads(scan.get("config.json"))
    if cfg.get("model_type") not in scan.GAIN_RULES:
        raise SystemExit(f"model_type {cfg.get('model_type')!r}: gain rule not checked")
    tc = cfg["text_config"]
    hd = tc["head_dim"]
    rot = int(hd * tc["rope_parameters"]["partial_rotary_factor"])
    full = [i for i, t in enumerate(tc["layer_types"]) if t == "full_attention"]
    weight_map = json.loads(scan.get("model.safetensors.index.json"))["weight_map"]
    cache, layers = {}, []
    for i in full:
        q, k = (scan.tensor(f"{scan.PREFIX}.{i}.self_attn.{s}_norm.weight", weight_map, cache)[0] for s in "qk")
        prod = np.abs((np.float32(1) + q[rot:]).astype(np.float64) * (np.float32(1) + k[rot:]).astype(np.float64))
        layers.append({"layer": i,
                       "q_eq_k_rotary": int((q[:rot] == k[:rot]).sum()),
                       "q_eq_k_position_free": int((q[rot:] == k[rot:]).sum()),
                       "position_free_q": block_stats(q[rot:]), "position_free_k": block_stats(k[rot:]),
                       "position_free_distinct_products": int(np.unique(prod).size)})
    out = {"repo": a.repo, "revision": a.revision, "head_dim": hd, "rotary_dim": rot, "full_attention_layers": full,
           "summary": {"q_eq_k_rotary": sum(l["q_eq_k_rotary"] for l in layers), "rotary_coordinates": rot * len(full),
                       "q_eq_k_position_free": sum(l["q_eq_k_position_free"] for l in layers),
                       "position_free_coordinates": (hd - rot) * len(full)},
           "layers": layers}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out["summary"]))
    for l in layers:
        print(l["layer"], "q==k rotary", l["q_eq_k_rotary"], "position-free", l["q_eq_k_position_free"],
              "| distinct q", l["position_free_q"]["distinct"], "of", l["position_free_q"]["bf16_values_in_range"],
              "bf16 in range | distinct products", l["position_free_distinct_products"])


if __name__ == "__main__":
    main()
