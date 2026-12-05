"""Execute one tiny Qwen2-style decoder block in SQL and check every stage.

Run: PYTHONPATH=src python examples/sql_decoder_demo.py
The fixture is synthetic and local; no models are downloaded.
"""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors.numpy import save_file

from weight_relations.decoder import run_decoder_block
from weight_relations.roundtrip import export_checkpoint, import_checkpoint


SEED = 20261115
RTOL, ATOL = 1e-10, 1e-12
PREFIX = "model.layers.0."


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _file_hashes(directory):
    return {str(path.relative_to(directory)): _sha(path.read_bytes())
            for path in sorted(directory.rglob("*")) if path.is_file()}


def _make_checkpoint(directory):
    rng = np.random.default_rng(SEED)
    hidden, middle, heads, kv_heads, head_dim = 16, 12, 4, 2, 4
    config = {"model_type": "qwen2", "hidden_size": hidden,
              "intermediate_size": middle, "num_attention_heads": heads,
              "num_key_value_heads": kv_heads, "num_hidden_layers": 1,
              "head_dim": head_dim, "rms_norm_eps": 1e-6,
              "rope_theta": 10000., "hidden_act": "silu"}
    arrays = {
        PREFIX + "input_layernorm.weight": rng.uniform(-1.2, 1.2, hidden),
        PREFIX + "post_attention_layernorm.weight": rng.uniform(-1.2, 1.2, hidden),
    }
    for name, shape in (("q", (heads * head_dim, hidden)), ("k", (kv_heads * head_dim, hidden)),
                         ("v", (kv_heads * head_dim, hidden)), ("o", (hidden, heads * head_dim))):
        dtype = np.float32 if name in ("q", "v") else np.float64
        arrays[PREFIX + f"self_attn.{name}_proj.weight"] = rng.normal(0, .15, shape).astype(dtype)
        arrays[PREFIX + f"self_attn.{name}_proj.bias"] = rng.normal(0, .05, shape[0]).astype(dtype)
    for name, shape in (("gate", (middle, hidden)), ("up", (middle, hidden)),
                         ("down", (hidden, middle))):
        arrays[PREFIX + f"mlp.{name}_proj.weight"] = rng.normal(0, .15, shape)
    inputs = rng.normal(0, .4, (4, hidden))
    inputs[0] = 0.
    directory.mkdir()
    save_file(arrays, str(directory / "model.safetensors"), metadata={"demo": "sql_qwen2_block", "seed": str(SEED)})
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return arrays, inputs, config


def _reference(arrays, inputs, config, positions):
    """Independent float64 equations using original fixture arrays only."""
    arrays = {name: value.astype(np.float64) for name, value in arrays.items()}
    tokens = len(inputs)
    heads, groups = config["num_attention_heads"], config["num_key_value_heads"]
    dim, epsilon = config["head_dim"], config["rms_norm_eps"]
    stages = {}
    denominator = np.sqrt(np.mean(inputs * inputs, axis=-1, keepdims=True) + epsilon)
    stages["input_rms_denominator"] = denominator
    norm = inputs / denominator * arrays[PREFIX + "input_layernorm.weight"]
    stages["input_norm"] = norm
    for name in ("q", "k", "v"):
        stages[name] = (norm @ arrays[PREFIX + f"self_attn.{name}_proj.weight"].T
                        + arrays[PREFIX + f"self_attn.{name}_proj.bias"])
    frequencies = config["rope_theta"] ** (-2 * np.arange(dim // 2) / dim)
    angles = np.asarray(positions)[:, None] * frequencies[None, :]
    cosine = np.concatenate([np.cos(angles)] * 2, axis=-1)[:, None, :]
    sine = np.concatenate([np.sin(angles)] * 2, axis=-1)[:, None, :]
    for name, count in (("q", heads), ("k", groups)):
        projected = stages[name].reshape(tokens, count, dim)
        turn = np.concatenate([-projected[..., dim // 2:], projected[..., :dim // 2]], axis=-1)
        stages[name + "_rot"] = (projected * cosine + turn * sine).reshape(tokens, -1)
    q = stages["q_rot"].reshape(tokens, heads, dim).transpose(1, 0, 2)
    k = np.repeat(stages["k_rot"].reshape(tokens, groups, dim), heads // groups, axis=1).transpose(1, 0, 2)
    v = np.repeat(stages["v"].reshape(tokens, groups, dim), heads // groups, axis=1).transpose(1, 0, 2)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(dim)
    stages["scores"] = scores
    masked = np.where(np.triu(np.ones((tokens, tokens), dtype=bool), 1), -np.inf, scores)
    exponentials = np.exp(masked - masked.max(axis=-1, keepdims=True))
    probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)
    stages["probabilities"] = probabilities
    head_outputs = (probabilities @ v).transpose(1, 0, 2)
    stages["head_outputs"] = head_outputs
    concat = head_outputs.reshape(tokens, -1)
    stages["concat"] = concat
    attention_output = (concat @ arrays[PREFIX + "self_attn.o_proj.weight"].T
                        + arrays[PREFIX + "self_attn.o_proj.bias"])
    stages["attention_output"] = attention_output
    residual = inputs + attention_output
    stages["post_attention"] = residual
    denominator2 = np.sqrt(np.mean(residual * residual, axis=-1, keepdims=True) + epsilon)
    stages["post_attention_rms_denominator"] = denominator2
    norm2 = residual / denominator2 * arrays[PREFIX + "post_attention_layernorm.weight"]
    stages["post_attention_norm"] = norm2
    gate = norm2 @ arrays[PREFIX + "mlp.gate_proj.weight"].T
    up = norm2 @ arrays[PREFIX + "mlp.up_proj.weight"].T
    stages["gate"], stages["up"] = gate, up
    swiglu = gate / (1 + np.exp(-gate)) * up
    stages["swiglu"] = swiglu
    down = swiglu @ arrays[PREFIX + "mlp.down_proj.weight"].T
    stages["down"] = down
    stages["output"] = residual + down
    return stages


def _compare(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    errors = np.abs(actual - expected)
    away = np.abs(expected) > ATOL
    return {"passed": True, "max_absolute_error": float(errors.max()),
            "max_relative_error_away_from_zero": float((errors[away] / np.abs(expected[away])).max()) if away.any() else 0.,
            "relative_error_reference_cutoff": ATOL}


def main():
    root = Path("outputs/sql-decoder-demo")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    source = run / "source"
    arrays, inputs, config = _make_checkpoint(source)
    original_files = _file_hashes(source)
    original_tensors = {name: _sha(value.astype(value.dtype.newbyteorder("<"), copy=False).tobytes())
                        for name, value in arrays.items()}
    config_hash = _sha((source / "config.json").read_bytes())
    database = run / "checkpoint.sqlite"
    imported = import_checkpoint(source, database, "tiny-sql-block", batch_size=11)
    source.rename(run / "source-after-import")
    before = database.read_bytes()
    positions = [2, 4, 9, 15]
    result = run_decoder_block(database, "tiny-sql-block", inputs, position_ids=positions)
    expected = _reference(arrays, inputs, config, positions)
    assert result["stages"].keys() == expected.keys()
    comparisons = {stage: _compare(result["stages"][stage], reference)
                   for stage, reference in expected.items()}
    assert result["tensor_sha256"] == original_tensors
    assert result["config_sha256"] == config_hash
    assert result["manifest_sha256"] == imported["manifest_sha256"]
    assert database.read_bytes() == before
    restored = export_checkpoint(database, "tiny-sql-block", run / "restored", batch_size=11)
    assert restored["manifest_sha256"] == imported["manifest_sha256"]
    assert _file_hashes(run / "restored") == original_files
    assert database.read_bytes() == before
    (run / "execution.sql").write_text(result["sql"], encoding="utf-8")
    (run / "intermediates.json").write_text(json.dumps({
        "row_columns": result["row_columns"], "rows": result["rows"]}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    report = {**result, "fixture": {"seed": SEED, "config": config,
                                    "source_path_unavailable": not source.exists(),
                                    "original_file_sha256": original_files,
                                    "original_tensor_sha256": original_tensors},
              "comparison": {"rtol": RTOL, "atol": ATOL, "stages": comparisons},
              "roundtrip": {"bit_exact": True, "files_verified": len(original_files),
                            "database_unchanged": True, "database_sha256": _sha(before)}}
    (run / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"artifacts": str(run), "dimensions": result["dimensions"],
                      "stages_checked": len(comparisons),
                      "maximum_stage_absolute_error": max(v["max_absolute_error"] for v in comparisons.values()),
                      "bit_exact_roundtrip": True, "database_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
