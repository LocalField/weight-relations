"""Run the frozen bias-only prediction on actual pretrained Qwen2 attention.

See prereg/previous-token-bias.md. This explicitly loads a local pretrained
model; it neither downloads nor converts its weights to scalar SQL rows.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ranks(values):
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        result[order[start:stop]] = (start + stop - 1) / 2
        start = stop
    return result


def correlation(left, right):
    left, right = ranks(np.asarray(left)), ranks(np.asarray(right))
    left, right = left - left.mean(), right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator else None


def margins(a, s, frequencies):
    offsets = np.arange(-32, 0)
    curves = a @ np.cos(frequencies[:, None] * offsets) + s @ np.sin(frequencies[:, None] * offsets)
    return curves, curves[:, -1] - curves[:, :-1].max(axis=1)


def plane_controls(a, s, frequencies, *, seed=20261113, repetitions=100):
    rng = np.random.default_rng(seed)
    controls = []
    for _ in range(repetitions):
        shuffled_a, shuffled_s = np.empty_like(a), np.empty_like(s)
        for h in range(len(a)):
            permutation = rng.permutation(a.shape[1])
            shuffled_a[h], shuffled_s[h] = a[h, permutation], s[h, permutation]
        controls.append(margins(shuffled_a, shuffled_s, frequencies)[1].tolist())
    return controls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="checkpoints/previous-token-qwen25-05b")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Dependency imports are delayed so the registered choices remain inspectable
    # without loading Torch or touching a checkpoint.
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2 import modeling_qwen2

    torch.set_num_threads(2)
    source = Path(args.model_dir)
    provenance = json.loads((source / "source-revision.json").read_text())
    if provenance["repo_id"] != "Qwen/Qwen2.5-0.5B":
        raise ValueError("checkpoint differs from registered model")
    for name, record in provenance["files"].items():
        if sha(source / name) != record["sha256"]:
            raise ValueError(f"checkpoint file changed: {name}")
    root = Path("outputs/previous-token")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    corpus = Path("prereg/previous-token-texts.json")
    passages = json.loads(corpus.read_text())
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        source, local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager").eval()
    cfg = model.config
    rope = getattr(cfg, "rope_parameters", None)
    theta = (rope or {}).get("rope_theta", getattr(cfg, "rope_theta", None))
    if (cfg.model_type != "qwen2" or cfg.use_sliding_window
            or (rope and rope.get("rope_type", "default") != "default") or theta is None):
        raise ValueError("model violates registered Qwen2/plain RoPE scope")
    heads, kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    if dim % 2 or heads % kv_heads:
        raise ValueError("unsupported head layout")
    half = dim // 2
    frequencies = float(theta) ** (-2 * np.arange(half) / dim)
    coefficients_a, coefficients_s, identifiers, bias_hashes = [], [], [], {}
    for layer_index, layer in enumerate(model.model.layers):
        q = layer.self_attn.q_proj.bias
        k = layer.self_attn.k_proj.bias
        qb = np.zeros((heads, dim)) if q is None else q.detach().numpy().astype(np.float64).reshape(heads, dim)
        kb = np.zeros((kv_heads, dim)) if k is None else k.detach().numpy().astype(np.float64).reshape(kv_heads, dim)
        for label, value in (("q", q), ("k", k)):
            bias_hashes[f"{layer_index}.{label}"] = None if value is None else hashlib.sha256(
                value.detach().numpy().tobytes()).hexdigest()
        for head in range(heads):
            qh, kh = qb[head], kb[head // (heads // kv_heads)]
            coefficients_a.append(qh[:half]*kh[:half] + qh[half:]*kh[half:])
            coefficients_s.append(-qh[:half]*kh[half:] + qh[half:]*kh[:half])
            identifiers.append([layer_index, head])
    a, s = np.asarray(coefficients_a), np.asarray(coefficients_s)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(s))):
        raise ValueError("nonfinite pretrained bias coefficients")
    curves, score = margins(a, s, frequencies)
    order = np.argsort(-score, kind="stable")
    count = math.ceil(.1 * len(score))
    controls = plane_controls(a, s, frequencies)
    token_ids, exclusions = [], []
    for index, text in enumerate(passages):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < 128:
            exclusions.append({"passage": index, "tokens": len(ids), "reason": "fewer than 128 tokens"})
        else:
            token_ids.append({"passage": index, "ids": ids[:128]})
    if not token_ids:
        raise ValueError("no registered passages are eligible")
    seal = {
        "model": provenance, "torch_version": torch.__version__,
        "transformers_version": transformers.__version__, "device": "cpu", "dtype": "float32",
        "modeling_qwen2_sha256": sha(modeling_qwen2.__file__),
        "experiment_sha256": sha(__file__), "control_seed": 20261113,
        "bias_extraction_dtype": "float32 values of original pretrained bias tensors",
        "corpus_sha256": sha(corpus), "prereg_sha256": sha("prereg/previous-token-bias.md"),
        "bias_sha256": bias_hashes, "identifiers": identifiers,
        "frequencies": frequencies.tolist(), "cosine_coefficients": a.tolist(),
        "sine_coefficients": s.tolist(), "offsets": list(range(-32, 0)),
        "position_bias": curves.tolist(), "margins": score.tolist(),
        "ranking": order.tolist(), "predicted_heads": [identifiers[i] for i in order[:count]],
        "control_margins": controls, "token_ids": token_ids, "exclusions": exclusions,
    }
    seal_path = run / "prediction-seal.json"
    seal_path.write_text(json.dumps(seal, indent=2, allow_nan=False) + "\n")
    seal_hash = sha(seal_path)
    print(json.dumps({"prediction_seal": str(seal_path), "sha256": seal_hash,
                      "heads": len(score), "eligible_passages": len(token_ids)}), flush=True)
    # The seal exists and is hashed before the first corpus forward pass.
    observations = []
    for passage in token_ids:
        masses = {}
        handles = []
        for index, layer in enumerate(model.model.layers):
            def hook(_module, _inputs, output, index=index):
                probabilities = output[1]
                if probabilities is None or list(probabilities.shape) != [1, heads, 128, 128]:
                    raise ValueError("actual eager attention did not return the registered shape")
                query = torch.arange(32, 128)
                masses[index] = probabilities[0, :, query, query-1].double().mean(dim=-1).tolist()
            handles.append(layer.self_attn.register_forward_hook(hook))
        try:
            with torch.no_grad():
                model.model(input_ids=torch.tensor([passage["ids"]]),
                            attention_mask=torch.ones((1, 128), dtype=torch.long), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if len(masses) != cfg.num_hidden_layers:
            raise ValueError("missing hooked layer observations")
        values = [mass for layer in range(cfg.num_hidden_layers) for mass in masses[layer]]
        observations.append({"passage": passage["passage"], "previous_token_mass": values})
        print(json.dumps({"completed_passage": passage["passage"]}), flush=True)
    if sha(seal_path) != seal_hash:
        raise ValueError("prediction seal changed during inference")
    measured = np.mean([item["previous_token_mass"] for item in observations], axis=0)
    observed = correlation(score, measured)
    control_correlations = [correlation(np.asarray(c), measured) for c in controls]
    valid = [c for c in control_correlations if c is not None]
    top = float(measured[order[:count]].mean())
    rest = float(measured[order[count:]].mean())
    summary = {
        "spearman": observed, "predicted_head_count": count,
        "heads_with_nonnegative_margin": int(np.sum(score >= 0)),
        "top_decile_previous_token_mass": top, "remaining_previous_token_mass": rest,
        "top_minus_remaining": top-rest,
        "control_correlations": control_correlations,
        "control_median": float(np.median(valid)) if valid else None,
        "control_range": [min(valid), max(valid)] if valid else None,
        "control_fraction_at_least_observed": (
            sum(value >= observed for value in valid)/len(valid)
            if observed is not None and valid else None),
        "undefined_correlation_reason": None if observed is not None else "constant predictor or observed vector",
        "per_layer": [{"layer": i, "spearman": correlation(score[i*heads:(i+1)*heads],
                          measured[i*heads:(i+1)*heads])} for i in range(cfg.num_hidden_layers)],
    }
    result = {"prediction_seal_sha256": seal_hash, "summary": summary,
              "head_previous_token_mass": measured.tolist(), "passage_observations": observations,
              "scope": "one model, eight original passages; descriptive, not causal",
              "formal_status": "not_submitted_to_lean"}
    (run / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"artifacts": str(run), **summary}, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
