"""Check the activation harness on a real checkpoint: the decomposition errors in float32 and in 8-bit.

    PYTHONPATH=src python examples/activation_harness_check.py MODEL_DIR NAME [--quant none|8bit] [--compute fp32|fp16|bf16]

Writes outputs/activation-harness/check-NAME-QUANT-COMPUTE.json (ignored) and prints it. In 8-bit, ``heads``
measures how far Σ_h o_h (exact in the dequantized 8-bit weights) is from the output of the model's own int8
o_proj, which also quantizes its input activations. That gap is a stated limit of W1, not a harness error.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from weight_relations import activations as act

TEXT = ("theorem add_comm_example (n m : ℕ) : ∀ k : ℕ, k + n + m = k + m + n := by\n"
        "  intro k\n  omega")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("name")
    ap.add_argument("--quant", default="none", choices=("none", "8bit"))
    ap.add_argument("--compute", default="fp32", choices=act.DTYPES)
    a = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = act.load(a.model, quant=a.quant, compute=a.compute)
    ids = tok(TEXT, add_special_tokens=False)["input_ids"]
    positions = sorted({0, len(ids) // 2, len(ids) - 2, len(ids) - 1})
    errs = act.decomposition_check(model, ids, positions)
    res = act.run(model, ids, positions)
    report = {
        "model": a.model, "name": a.name, "quant": a.quant, "compute": a.compute,
        "text_sha256": hashlib.sha256(TEXT.encode()).hexdigest(), "tokens": len(ids), "positions": positions,
        "relative_errors": errs,
        "max_abs_head_write": float(res["o"].abs().max()), "rho": [float(x) for x in res["rho"]],
        "layers": model.config.num_hidden_layers, "heads": model.config.num_attention_heads,
        "kv_heads": model.config.num_key_value_heads, "hidden": model.config.hidden_size,
        "torch": torch.__version__, "cuda_peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        "seconds": round(time.time() - t0, 1),
    }
    out = Path("outputs/activation-harness")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"check-{a.name}-{a.quant}-{a.compute}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
