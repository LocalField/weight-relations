"""Compare tiny SQL GQA attention, with and without plain RoPE, to NumPy.

Run: PYTHONPATH=src python examples/sql_attention_demo.py
Each run creates a fresh outputs/sql-attention-demo/run-* directory.
"""
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from safetensors.numpy import save_file

from weight_relations.attention import run_attention
from weight_relations.roundtrip import export_checkpoint, import_checkpoint


SEED, QH, KVH, HD, HIDDEN = 20261114, 4, 2, 4, 5
RTOL, ATOL = 1e-10, 1e-12
PREFIX = "model.layers.0.self_attn."
BIASES = {f"{part}_bias": PREFIX + f"{part}_proj.bias" for part in ("q", "k", "v", "o")}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_hashes(directory):
    return {str(path.relative_to(directory)): _sha(path.read_bytes())
            for path in sorted(directory.rglob("*")) if path.is_file()}


def _make_checkpoint(directory):
    rng = np.random.default_rng(SEED)
    weights = {}
    for part, out, width in (("q", QH * HD, HIDDEN), ("k", KVH * HD, HIDDEN),
                             ("v", KVH * HD, HIDDEN), ("o", HIDDEN, QH * HD)):
        dtype = np.float32 if part in ("q", "v") else np.float64
        weights[PREFIX + f"{part}_proj.weight"] = rng.normal(0, .2, (out, width)).astype(dtype)
        weights[PREFIX + f"{part}_proj.bias"] = rng.normal(0, .1, out).astype(dtype)
    inputs = rng.normal(0, .5, (4, HIDDEN))
    directory.mkdir()
    save_file(weights, str(directory / "model.safetensors"), metadata={"demo": "sql_attention", "seed": str(SEED)})
    (directory / "config.json").write_text(json.dumps({
        "model_type": "tiny_attention_demo", "hidden_size": HIDDEN,
        "num_attention_heads": QH, "num_key_value_heads": KVH,
        "head_dim": HD, "rope_theta": 10000.0,
    }, indent=2) + "\n", encoding="utf-8")
    return weights, inputs


def _reference(weights, inputs, *, rope_theta=None, position_ids=None):
    """Oracle from original arrays, independent of SQL and archive decoding."""
    stages = {}
    for part in ("q", "k", "v"):
        stages[part] = (inputs @ weights[PREFIX + f"{part}_proj.weight"].astype(np.float64).T
                        + weights[PREFIX + f"{part}_proj.bias"].astype(np.float64))
    q = stages["q"].reshape(len(inputs), QH, HD)
    k = stages["k"].reshape(len(inputs), KVH, HD)
    v = stages["v"].reshape(len(inputs), KVH, HD)
    if rope_theta is not None:
        frequency = rope_theta ** (-2 * np.arange(HD // 2) / HD)
        angle = np.asarray(position_ids)[:, None] * frequency[None, :]
        cosine = np.concatenate([np.cos(angle)] * 2, axis=1)[:, None, :]
        sine = np.concatenate([np.sin(angle)] * 2, axis=1)[:, None, :]
        def rotate(value):
            half_turn = np.concatenate([-value[..., HD // 2:], value[..., :HD // 2]], axis=-1)
            return value * cosine + half_turn * sine
        q, k = rotate(q), rotate(k)
        stages.update(q_rot=q.reshape(len(inputs), -1), k_rot=k.reshape(len(inputs), -1))
    repeated_k = np.repeat(k, QH // KVH, axis=1)
    repeated_v = np.repeat(v, QH // KVH, axis=1)
    scores = np.einsum("thd,shd->hts", q, repeated_k) / math.sqrt(HD)
    allowed = np.tril(np.ones((len(inputs), len(inputs)), dtype=bool))
    logits = np.where(allowed[None, ...], scores, -np.inf)
    exponentials = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)
    heads = np.einsum("hts,shd->thd", probabilities, repeated_v)
    concat = heads.reshape(len(inputs), QH * HD)
    output = (concat @ weights[PREFIX + "o_proj.weight"].astype(np.float64).T
              + weights[PREFIX + "o_proj.bias"].astype(np.float64))
    stages.update(scores=scores, probabilities=probabilities, head_outputs=heads,
                  concat=concat, output=output)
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
    root = Path("outputs/sql-attention-demo")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    source = run / "source"
    weights, inputs = _make_checkpoint(source)
    original_files = _file_hashes(source)
    original_tensors = {name: _sha(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
                        for name, array in weights.items()}
    database = run / "checkpoint.sqlite"
    imported = import_checkpoint(source, database, "tiny-sql-attention", batch_size=7)
    source.rename(run / "source-after-import")
    before = database.read_bytes()
    modes = {}
    for label, kwargs in (("without_rope", {}),
                          ("with_rope", {"rope_theta": 10000., "position_ids": [3, 4, 8, 11]})):
        result = run_attention(database, "tiny-sql-attention", inputs,
                               query_heads=QH, kv_heads=KVH, head_dim=HD, **BIASES, **kwargs)
        reference = _reference(weights, inputs, **kwargs)
        comparison = {name: _compare(result["stages"][name], value) for name, value in reference.items()}
        assert result["manifest_sha256"] == imported["manifest_sha256"]
        assert result["tensor_sha256"] == original_tensors
        assert database.read_bytes() == before
        (run / f"{label}.sql").write_text(result["sql"], encoding="utf-8")
        (run / f"{label}-rows.json").write_text(json.dumps({
            "row_columns": result.get("row_columns"), "rows": result["rows"]}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        modes[label] = {**result, "comparison": {"rtol": RTOL, "atol": ATOL, "stages": comparison}}
    restored = export_checkpoint(database, "tiny-sql-attention", run / "restored", batch_size=7)
    assert restored["manifest_sha256"] == imported["manifest_sha256"]
    assert _file_hashes(run / "restored") == original_files
    assert database.read_bytes() == before
    report = {"fixture": {"seed": SEED, "inputs": inputs.tolist(),
                           "query_heads": QH, "kv_heads": KVH, "head_dim": HD,
                           "source_path_unavailable": not source.exists(),
                           "original_file_sha256": original_files,
                           "original_tensor_sha256": original_tensors},
              "modes": modes,
              "roundtrip": {"bit_exact": True, "files_verified": len(original_files),
                            "database_unchanged": True, "database_sha256": _sha(before),
                            "manifest_sha256": imported["manifest_sha256"]}}
    (run / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"artifacts": str(run),
                      "maximum_stage_absolute_errors": {
                          label: max(v["max_absolute_error"] for v in data["comparison"]["stages"].values())
                          for label, data in modes.items()},
                      "bit_exact_roundtrip": True, "database_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
