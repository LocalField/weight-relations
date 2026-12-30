"""W0 seal for prereg/binder-move-capacity.md: weight-only head capacities, no forward pass.

Run from the repository root:
    PYTHONPATH=src python examples/binder_move_capacity_seal.py
Writes results/binder-move-capacity-seal.json (committed) and the 100-control
capacity arrays to outputs/binder-move-capacity/ (ignored; sha256 in the seal).
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

from weight_relations.binder_capacity import (
    CONTROL_SEED, EXPECTED_IDS, check_token_facts, contrast_matrix, control_pairs, control_pool,
    free_capacities, head_capacities, predicted_heads, rank_heads, registered_contrasts, residual_directions)
from weight_relations.checkpoints import SafetensorsCheckpoint

ROOT = Path(__file__).resolve().parents[1]
HUB = Path.home() / ".cache/huggingface/hub"
MODELS = {
    "goedel-formalizer-v2-8b": dict(checkpoint=ROOT / "checkpoints/goedel-formalizer-v2-8b",
                                    hub="models--Goedel-LM--Goedel-Formalizer-V2-8B",
                                    revision="fe2d362d899601abe79d7d5e95eaa7fe9883a0cb"),
    "stepfun-formalizer-7b": dict(checkpoint=ROOT / "checkpoints/stepfun-formalizer-7b",
                                  hub="models--stepfun-ai--StepFun-Formalizer-7B",
                                  revision="fb0dc612761fecd64ebbc489c2a3417e9ea01968"),
}
SOURCES = ["src/weight_relations/binder_capacity.py", "examples/binder_move_capacity_seal.py",
           "prereg/binder-move-capacity.md", "src/weight_relations/spectral.py",
           "src/weight_relations/checkpoints.py"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def vocab_rows(ckpt: SafetensorsCheckpoint, name: str, ids: list[int]) -> np.ndarray:
    import torch
    with safe_open(str(ckpt.files[name]), framework="pt", device="cpu") as f:
        sl = f.get_slice(name)
        return np.stack([sl[i:i + 1].to(torch.float64).numpy()[0] for i in ids])


def model_capacities(ckpt: SafetensorsCheckpoint, ids, coeffs):
    cfg = ckpt.config
    L, H, KV, HD, D = (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads,
                       cfg.head_dim, cfg.hidden_size)
    unembed = vocab_rows(ckpt, "lm_head.weight", ids)
    final_gain = ckpt.tensor("model.norm.weight").astype(np.float64)
    if unembed.shape != (len(ids), D) or final_gain.shape != (D,):
        raise ValueError("unembedding/final norm shapes differ from config")
    r = residual_directions(unembed, final_gain, coeffs)
    caps = np.empty((coeffs.shape[0], L, H))
    free = np.empty((L, H))
    for layer in range(L):
        p = f"model.layers.{layer}."
        o = ckpt.tensor(p + "self_attn.o_proj.weight")
        v = ckpt.tensor(p + "self_attn.v_proj.weight")
        gain = ckpt.tensor(p + "input_layernorm.weight")
        if o.shape != (D, H * HD) or v.shape != (KV * HD, D) or gain.shape != (D,):
            raise ValueError(f"layer {layer}: o/v/norm shapes differ from config")
        v_folded = v.astype(np.float64) * gain.astype(np.float64)[None, :]
        caps[:, layer, :] = head_capacities(r, o, v_folded, H, KV, HD)
        free[layer] = free_capacities(final_gain, o, v_folded, H, KV, HD)
        print(f"  layer {layer + 1}/{L}", flush=True)
    if not (np.all(np.isfinite(caps)) and np.all(np.isfinite(free)) and caps.min() > 0 and free.min() > 0):
        raise ValueError("non-finite or zero capacity")
    return caps, free


def heads_json(values: np.ndarray):
    return {"values": [[float(x) for x in row] for row in values],
            "ranking": [list(t) for t in rank_heads(values)],
            "predicted": [list(t) for t in predicted_heads(values)]}


def main():
    t0 = time.time()
    tok_paths = {}
    for m, spec in MODELS.items():
        snap = HUB / spec["hub"] / "snapshots" / spec["revision"]
        if not snap.is_dir():
            raise SystemExit(f"registered snapshot missing: {snap}")
        tok_paths[m] = snap / "tokenizer.json"
    toks = [Tokenizer.from_file(str(p)) for p in tok_paths.values()]
    facts = check_token_facts(toks)
    pool = control_pool(toks)
    pairs = control_pairs(pool)
    ids, contrasts = registered_contrasts(facts, pairs)
    coeffs = contrast_matrix(ids, contrasts)
    print(f"token facts ok; C = {len(facts.completions)}; control pool {len(pool)}; {len(pairs)} pairs", flush=True)

    out_dir = ROOT / "outputs/binder-move-capacity"
    out_dir.mkdir(parents=True, exist_ok=True)
    seal = {
        "registration": "prereg/binder-move-capacity.md",
        "stage": "W0 (weights only; no forward pass, no sentence input)",
        "token_facts": {"expected_ids": EXPECTED_IDS, "completions_C": list(facts.completions),
                        "prefix_symbols": facts.prefix_symbols, "single_symbols": facts.single_symbols},
        "directions": {"d1": "e_54700 - e_11995 at s1", "d2": "e_225 - mean_{t in C} e_t at s2"},
        "controls": {"seed": CONTROL_SEED, "pool_size": len(pool), "pairs": [list(p) for p in pairs]},
        "models": {},
    }
    for m, spec in MODELS.items():
        print(f"== {m}", flush=True)
        ckpt = SafetensorsCheckpoint(spec["checkpoint"])
        cfg = ckpt.config
        caps, free = model_capacities(ckpt, ids, coeffs)
        control_path = out_dir / f"{m}-control-capacities.npy"
        np.save(control_path, caps[2:])
        print("  hashing checkpoint", flush=True)
        seal["models"][m] = {
            "revision": spec["revision"],
            "architecture": cfg.architecture,
            "layers": cfg.num_hidden_layers, "query_heads": cfg.num_attention_heads,
            "kv_heads": cfg.num_key_value_heads, "head_dim": cfg.head_dim, "hidden": cfg.hidden_size,
            "checkpoint_sha256": ckpt.checkpoint_sha256(),
            "config_sha256": cfg.config_sha256,
            "tokenizer_sha256": sha256_file(tok_paths[m]),
            "d1": heads_json(caps[0]),
            "d2": heads_json(caps[1]),
            "direction_free": heads_json(free),
            "control_capacities_file": str(control_path.relative_to(ROOT)),
            "control_capacities_sha256": sha256_file(control_path),
            "control_capacities_shape": list(caps[2:].shape),
        }
    seal["sources_sha256"] = {s: sha256_file(ROOT / s) for s in SOURCES}
    seal["environment"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                           "platform": platform.platform(), "seconds": round(time.time() - t0, 1)}
    path = ROOT / "results/binder-move-capacity-seal.json"
    text = json.dumps(seal, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"seal {path.relative_to(ROOT)} sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
