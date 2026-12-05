"""Generate a tiny synthetic checkpoint and analyze it with no downloads.

Run: PYTHONPATH=src python examples/make_demo.py
"""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from weight_relations.pipeline import ingest, materialize_rows
from weight_relations.bridge import export_evidence


def main():
    root = Path("outputs/demo")
    checkpoint = root / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)
    cfg = {"model_type": "qwen2", "hidden_size": 8,
           "num_attention_heads": 4, "num_key_value_heads": 2,
           "num_hidden_layers": 1, "intermediate_size": 6,
           "rope_theta": 10000.0}
    (checkpoint / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(19)
    base = "model.layers.0."
    names_shapes = {
        "self_attn.q_proj.weight": (8, 8),
        "self_attn.k_proj.weight": (4, 8),
        "self_attn.v_proj.weight": (4, 8),
        "self_attn.o_proj.weight": (8, 8),
        "mlp.gate_proj.weight": (6, 8),
        "mlp.up_proj.weight": (6, 8),
        "mlp.down_proj.weight": (8, 6),
    }
    weights = {base + key: rng.standard_normal(shape).astype("float32")
               for key, shape in names_shapes.items()}
    weights[base + "input_layernorm.weight"] = np.array(
        [0.25, -0.5, 1.0, 1.5, 0.75, 0.0, 2.0, 0.4], dtype="float32")
    weights[base + "post_attention_layernorm.weight"] = np.array(
        [1.25, 0.5, -0.75, 0.25, 1.0, 1.75, 0.8, 0.0], dtype="float32")
    save_file(weights, str(checkpoint / "model.safetensors"))
    db = root / "observations.sqlite"
    print(ingest(checkpoint, db, "synthetic-8d", 1))
    print("unfolded:", ingest(checkpoint, db, "synthetic-8d", 1,
                               normalization="unfolded"))
    print("raw rows:", materialize_rows(checkpoint, db, "synthetic-8d", base + "self_attn.q_proj.weight", 2))
    print("evidence:", export_evidence(db, root / "evidence.jsonl", "synthetic-8d"))


if __name__ == "__main__":
    main()
