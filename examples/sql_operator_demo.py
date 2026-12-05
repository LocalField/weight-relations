"""Inspect tiny SQL operator views and compare independent dense references.

Run: PYTHONPATH=src python examples/sql_operator_demo.py
Each invocation preserves fresh artifacts in outputs/sql-operator-demo/run-*.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors.numpy import save_file

from weight_relations.operator_views import run_operator_views
from weight_relations.roundtrip import import_checkpoint
from weight_relations.spectral import summarize


SEED = 20261113
RTOL, ATOL = 1e-10, 1e-12
QUERY_HEADS, KV_HEADS, HEAD_DIM, HIDDEN = 2, 1, 4, 8
THETA = 10000.0
PREFIX = "model.layers.0.self_attn."
GAMMA = "model.layers.0.input_layernorm.weight"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _make_checkpoint(directory):
    rng = np.random.default_rng(SEED)
    arrays = {
        PREFIX + "q_proj.weight": rng.normal(scale=.4, size=(QUERY_HEADS * HEAD_DIM, HIDDEN)),
        PREFIX + "k_proj.weight": rng.normal(scale=.4, size=(KV_HEADS * HEAD_DIM, HIDDEN)),
        PREFIX + "v_proj.weight": rng.normal(scale=.4, size=(KV_HEADS * HEAD_DIM, HIDDEN)),
        PREFIX + "o_proj.weight": rng.normal(scale=.4, size=(HIDDEN, QUERY_HEADS * HEAD_DIM)),
        GAMMA: np.array([1.2, -.5, 0., 2., .75, -1., .25, 1.5]),
    }
    directory.mkdir()
    save_file(arrays, str(directory / "model.safetensors"),
              metadata={"demo": "sql_operator_views_v1", "seed": str(SEED)})
    config = {"model_type": "qwen2", "hidden_size": HIDDEN,
              "num_attention_heads": QUERY_HEADS, "num_key_value_heads": KV_HEADS,
              "num_hidden_layers": 1, "rope_theta": THETA}
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return arrays


def _factors(arrays, normalization):
    gamma = arrays[GAMMA] if normalization == "folded" else np.ones(HIDDEN)
    return tuple(arrays[PREFIX + projection + ".weight"] * gamma
                 for projection in ("q_proj", "k_proj", "v_proj")) + (
        arrays[PREFIX + "o_proj.weight"],)


def _reference(arrays, normalization):
    q, k, v, o = _factors(arrays, normalization)
    generator = np.array([[0., -1.], [1., 0.]])
    qk, ov, cosine, sine = [], [], [], []
    for head in range(QUERY_HEADS):
        kv_head = head // (QUERY_HEADS // KV_HEADS)
        q_slice = q[head * HEAD_DIM:(head + 1) * HEAD_DIM]
        k_slice = k[kv_head * HEAD_DIM:(kv_head + 1) * HEAD_DIM]
        v_slice = v[kv_head * HEAD_DIM:(kv_head + 1) * HEAD_DIM]
        o_slice = o[:, head * HEAD_DIM:(head + 1) * HEAD_DIM]
        qk.append(q_slice.T @ k_slice)
        ov.append(o_slice @ v_slice)
        cos_head, sin_head = [], []
        for plane in range(HEAD_DIM // 2):
            pair = [plane, plane + HEAD_DIM // 2]
            cos_head.append(q_slice[pair].T @ k_slice[pair])
            sin_head.append(q_slice[pair].T @ generator @ k_slice[pair])
        cosine.append(cos_head)
        sine.append(sin_head)
    return {"qk": np.asarray(qk), "ov": np.asarray(ov),
            "cosine": np.asarray(cosine), "sine": np.asarray(sine)}


def _compare(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    absolute = np.abs(actual - expected)
    away = np.abs(expected) > ATOL
    relative = absolute[away] / np.abs(expected[away])
    return {"passed": True, "max_absolute_error": float(np.max(absolute)),
            "max_relative_error_away_from_zero": float(np.max(relative)) if relative.size else 0.,
            "relative_error_reference_cutoff": ATOL}


def _spectral_checks(stages, arrays, normalization):
    q, k, v, o = _factors(arrays, normalization)
    generator = np.array([[0., -1.], [1., 0.]])
    checks = []
    for head in range(QUERY_HEADS):
        kv_head = head // (QUERY_HEADS // KV_HEADS)
        qs = q[head * HEAD_DIM:(head + 1) * HEAD_DIM]
        ks = k[kv_head * HEAD_DIM:(kv_head + 1) * HEAD_DIM]
        vs = v[kv_head * HEAD_DIM:(kv_head + 1) * HEAD_DIM]
        os = o[:, head * HEAD_DIM:(head + 1) * HEAD_DIM]
        products = [("qk", None, qs.T, ks), ("ov", None, os, vs)]
        for plane in range(HEAD_DIM // 2):
            pair = [plane, plane + HEAD_DIM // 2]
            products.extend([("cosine", plane, qs[pair].T, ks[pair]),
                             ("sine", plane, qs[pair].T, generator @ ks[pair])])
        for operator, plane, left, right in products:
            matrix = stages[operator][head] if plane is None else stages[operator][head][plane]
            dense_values = np.linalg.svd(matrix, compute_uv=False)
            summary = summarize(left, right)
            thin_values = np.asarray(summary.singular_values)
            padded = np.pad(thin_values, (0, len(dense_values) - len(thin_values)))
            comparison = _compare(dense_values, padded)
            checks.append({"operator": operator, "query_head": head, "plane": plane,
                           "comparison": comparison, "thin_factor_summary": asdict(summary)})
    return checks


def _reconstruction_checks(stages, arrays, normalization):
    q, k, _, _ = _factors(arrays, normalization)
    frequencies = THETA ** (-2.0 * np.arange(HEAD_DIM // 2) / HEAD_DIM)
    cosine, sine = np.asarray(stages["cosine"]), np.asarray(stages["sine"])
    checks = []
    for delta in (0, -7, 3, 40):
        rotation = np.zeros((HEAD_DIM, HEAD_DIM))
        for plane, frequency in enumerate(frequencies):
            angle = delta * frequency
            pair = [plane, plane + HEAD_DIM // 2]
            rotation[np.ix_(pair, pair)] = [[np.cos(angle), -np.sin(angle)],
                                          [np.sin(angle), np.cos(angle)]]
        for head in range(QUERY_HEADS):
            kv_head = head // (QUERY_HEADS // KV_HEADS)
            qs = q[head * HEAD_DIM:(head + 1) * HEAD_DIM]
            ks = k[kv_head * HEAD_DIM:(kv_head + 1) * HEAD_DIM]
            reconstructed = np.sum(np.cos(delta * frequencies)[:, None, None] * cosine[head]
                                   + np.sin(delta * frequencies)[:, None, None] * sine[head], axis=0)
            checks.append({"relative_position": delta, "query_head": head,
                           "comparison": _compare(reconstructed, qs.T @ rotation @ ks)})
    return checks


def main():
    root = Path("outputs/sql-operator-demo")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    source = run / "source"
    arrays = _make_checkpoint(source)
    original_files = {path.name: _sha(path.read_bytes()) for path in source.iterdir()}
    original_tensors = {name: _sha(value.astype(value.dtype.newbyteorder("<"), copy=False).tobytes())
                        for name, value in arrays.items()}
    database = run / "checkpoint.sqlite"
    imported = import_checkpoint(source, database, "tiny-sql-operators", batch_size=7)
    source.rename(run / "source-after-import")
    before = database.read_bytes()
    modes, compact = {}, {}
    for normalization in ("folded", "unfolded"):
        result = run_operator_views(database, "tiny-sql-operators", query_heads=QUERY_HEADS,
                                    kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                                    normalization=normalization, rope_theta=THETA)
        expected = _reference(arrays, normalization)
        entries = {name: _compare(result["stages"][name], matrix)
                   for name, matrix in expected.items()}
        expected_hashes = {name: digest for name, digest in original_tensors.items()
                           if normalization == "folded" or name != GAMMA}
        assert result["tensor_sha256"] == expected_hashes
        assert result["manifest_sha256"] == imported["manifest_sha256"]
        spectral = _spectral_checks(result["stages"], arrays, normalization)
        reconstruction = _reconstruction_checks(result["stages"], arrays, normalization)
        assert database.read_bytes() == before, "Operator views modified the archive"
        modes[normalization] = {**result, "entry_comparisons": entries,
                                "spectral_checks": spectral, "reconstruction_checks": reconstruction}
        (run / (normalization + ".sql")).write_text(result["sql"], encoding="utf-8")
        compact[normalization] = {
            "maximum_entry_absolute_error": max(check["max_absolute_error"] for check in entries.values()),
            "maximum_spectral_absolute_error": max(check["comparison"]["max_absolute_error"]
                                                   for check in spectral),
            "maximum_reconstruction_absolute_error": max(check["comparison"]["max_absolute_error"]
                                                         for check in reconstruction),
            "spectral_products_checked": len(spectral),
            "positional_kernels_checked": len(reconstruction),
        }
    # The individual mode scripts can be replayed independently on a fresh
    # connection after registering the scalar math functions named in each.
    (run / "queries.sql").write_text("\n\n".join(
        "-- " + normalization + " operator views\n" + result["sql"]
        for normalization, result in modes.items()), encoding="utf-8")
    report = {
        "fixture": {"seed": SEED, "query_heads": QUERY_HEADS, "kv_heads": KV_HEADS,
                    "head_dim": HEAD_DIM, "hidden_size": HIDDEN,
                    "source_path_unavailable": not source.exists(),
                    "original_file_sha256": original_files,
                    "original_tensor_sha256": original_tensors},
        "comparison_tolerance": {"rtol": RTOL, "atol": ATOL},
        "database_unchanged": database.read_bytes() == before,
        "database_sha256": _sha(before), "modes": modes,
    }
    (run / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"artifacts": str(run), "comparisons": compact,
                      "database_unchanged": report["database_unchanged"],
                      "manifest_sha256": imported["manifest_sha256"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
