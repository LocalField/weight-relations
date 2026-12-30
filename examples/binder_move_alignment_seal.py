"""W0b seal for prereg/binder-move-capacity.md §6: scale-free alignments, no forward pass.

Run from the repository root:
    PYTHONPATH=src python examples/binder_move_alignment_seal.py
Recomputes every capacity and stops if it differs from the W0 seal by more than
1e-12 (relative). Writes results/binder-move-alignment-seal.json (committed) and
the 100-control alignment arrays to outputs/binder-move-capacity/ (ignored).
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
    alignments, check_token_facts, contrast_matrix, control_pairs, control_pool, head_capacities,
    operator_norms, predicted_heads, rank_heads, registered_contrasts, residual_directions)
from weight_relations.checkpoints import SafetensorsCheckpoint

ROOT = Path(__file__).resolve().parents[1]
HUB = Path.home() / ".cache/huggingface/hub"
W0_SEAL = ROOT / "results/binder-move-capacity-seal.json"
HUB_NAMES = {"goedel-formalizer-v2-8b": "models--Goedel-LM--Goedel-Formalizer-V2-8B",
             "stepfun-formalizer-7b": "models--stepfun-ai--StepFun-Formalizer-7B"}
SOURCES = ["src/weight_relations/binder_capacity.py", "examples/binder_move_alignment_seal.py",
           "examples/binder_move_capacity_seal.py", "prereg/binder-move-capacity.md",
           "results/binder-move-capacity-seal.json", "src/weight_relations/spectral.py",
           "src/weight_relations/checkpoints.py"]
TOL = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def vocab_rows(ckpt, name, ids):
    import torch
    with safe_open(str(ckpt.files[name]), framework="pt", device="cpu") as f:
        sl = f.get_slice(name)
        return np.stack([sl[i:i + 1].to(torch.float64).numpy()[0] for i in ids])


def heads_json(values: np.ndarray):
    return {"values": [[float(x) for x in row] for row in values],
            "ranking": [list(t) for t in rank_heads(values)],
            "predicted": [list(t) for t in predicted_heads(values)]}


def max_rel(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def main():
    t0 = time.time()
    w0 = json.loads(W0_SEAL.read_text(encoding="utf-8"))
    tok_paths = {m: HUB / HUB_NAMES[m] / "snapshots" / d["revision"] / "tokenizer.json"
                 for m, d in w0["models"].items()}
    toks = [Tokenizer.from_file(str(p)) for p in tok_paths.values()]
    facts = check_token_facts(toks)
    pairs = control_pairs(control_pool(toks))
    if [list(p) for p in pairs] != w0["controls"]["pairs"] or list(facts.completions) != w0["token_facts"]["completions_C"]:
        raise SystemExit("control pairs or completion set differ from the W0 seal")
    ids, contrasts = registered_contrasts(facts, pairs)
    coeffs = contrast_matrix(ids, contrasts)
    out_dir = ROOT / "outputs/binder-move-capacity"
    seal = {"registration": "prereg/binder-move-capacity.md §6 (addendum W0b)",
            "stage": "W0b (weights only; no forward pass, no sentence input)",
            "alpha": "c_h(d) / (||gamma_f * W_U^T d|| * ||W_O,h W_V,g diag(gamma_layer)||_2)",
            "w0_seal_sha256": sha256_file(W0_SEAL), "models": {}}
    for m, d in w0["models"].items():
        print(f"== {m}", flush=True)
        ckpt = SafetensorsCheckpoint(ROOT / "checkpoints" / m)
        cfg = ckpt.config
        if cfg.config_sha256 != d["config_sha256"]:
            raise SystemExit(f"{m}: config differs from the W0 seal")
        L, H, KV, HD = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        r = residual_directions(vocab_rows(ckpt, "lm_head.weight", ids),
                                ckpt.tensor("model.norm.weight"), coeffs)
        r_norms = np.linalg.norm(r, axis=1)
        caps = np.empty((coeffs.shape[0], L, H))
        op = np.empty((L, H))
        for layer in range(L):
            p = f"model.layers.{layer}."
            o = ckpt.tensor(p + "self_attn.o_proj.weight")
            v = ckpt.tensor(p + "self_attn.v_proj.weight").astype(np.float64)
            v = v * ckpt.tensor(p + "input_layernorm.weight").astype(np.float64)[None, :]
            caps[:, layer, :] = head_capacities(r, o, v, H, KV, HD)
            op[layer] = operator_norms(o, v, H, KV, HD)
            print(f"  layer {layer + 1}/{L}", flush=True)
        w0_controls = np.load(ROOT / d["control_capacities_file"])
        drift = max(max_rel(caps[0], d["d1"]["values"]), max_rel(caps[1], d["d2"]["values"]),
                    max_rel(caps[2:], w0_controls))
        if drift > TOL:
            raise SystemExit(f"{m}: recomputed capacities differ from the W0 seal by {drift:.3e}")
        alpha = alignments(caps.reshape(caps.shape[0], -1), r_norms, op.ravel()).reshape(caps.shape)
        if not np.all(np.isfinite(alpha)) or alpha.min() < 0 or alpha.max() > 1 + 1e-9:
            raise SystemExit(f"{m}: alignment outside [0, 1]")
        control_path = out_dir / f"{m}-control-alignments.npy"
        np.save(control_path, alpha[2:])
        seal["models"][m] = {
            "checkpoint_sha256_w0": d["checkpoint_sha256"],
            "config_sha256": cfg.config_sha256,
            "w0_capacity_max_relative_drift": drift,
            "reader_norms": {"d1": float(r_norms[0]), "d2": float(r_norms[1])},
            "operator_norm": heads_json(op),
            "alpha_d1": heads_json(alpha[0]),
            "alpha_d2": heads_json(alpha[1]),
            "control_alignments_file": str(control_path.relative_to(ROOT)),
            "control_alignments_sha256": sha256_file(control_path),
            "control_alignments_shape": list(alpha[2:].shape),
        }
    seal["sources_sha256"] = {s: sha256_file(ROOT / s) for s in SOURCES}
    seal["environment"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                           "platform": platform.platform(), "seconds": round(time.time() - t0, 1)}
    path = ROOT / "results/binder-move-alignment-seal.json"
    text = json.dumps(seal, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"seal {path.relative_to(ROOT)} sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
