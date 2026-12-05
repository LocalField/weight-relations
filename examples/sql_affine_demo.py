"""Tie augmented SQL sectors to SQL execution and a real tiny Qwen2 layer.

Run: PYTHONPATH=src python examples/sql_affine_demo.py
Needs the optional oracle dependencies. No checkpoint download is performed.
"""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from weight_relations.decoder import run_decoder_block
from weight_relations.operator_views import run_operator_views
from weight_relations.qwen_oracle import ATOL, RTOL, SEED, capture_layer, make_tiny_qwen
from weight_relations.roundtrip import export_checkpoint, import_checkpoint


def _hashes(path):
    return {str(file.relative_to(path)): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in path.rglob("*") if file.is_file()}


def _scores(result, coordinates, positions):
    cosine = np.asarray(result["stages"]["cosine"])
    sine = np.asarray(result["stages"]["sine"])
    frequencies = np.asarray(result["frequencies"])
    result_scores = np.empty((len(cosine), len(coordinates), len(coordinates)))
    for head in range(len(cosine)):
        for query, left in enumerate(coordinates):
            for key, right in enumerate(coordinates):
                delta = positions[key] - positions[query]
                operator = np.sum(np.cos(delta*frequencies)[:, None, None]*cosine[head]
                                  + np.sin(delta*frequencies)[:, None, None]*sine[head], axis=0)
                result_scores[head, query, key] = left @ operator @ right / np.sqrt(4)
    return result_scores


def _compare(actual, expected, rtol, atol):
    actual, expected = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    error = np.abs(actual-expected)
    away = np.abs(expected) > atol
    return {"passed": True, "rtol": rtol, "atol": atol,
            "max_absolute_error": float(error.max()),
            "max_relative_error_away_from_zero": float((error[away]/np.abs(expected[away])).max()) if away.any() else 0.}


def main():
    root = Path("outputs/sql-affine-demo")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    source = run / "source"
    model, inputs, positions = make_tiny_qwen(source)
    reference = capture_layer(model, inputs, positions)
    original_files = _hashes(source)
    database = run / "checkpoint.sqlite"
    imported = import_checkpoint(source, database, "tiny-real-affine")
    source.rename(run / "source-after-import")
    before = database.read_bytes()
    executed = run_decoder_block(database, "tiny-real-affine", reference["inputs"], position_ids=positions)
    values = np.asarray(reference["inputs"])
    z = values / np.asarray(executed["stages"]["input_rms_denominator"])
    gamma = model.model.layers[0].input_layernorm.weight.detach().cpu().numpy().astype(np.float64)
    offsets = list(range(-8, 1))
    modes, summaries = {}, {}
    for normalization in ("folded", "unfolded"):
        result = run_operator_views(database, "tiny-real-affine", query_heads=4, kv_heads=2,
                                    head_dim=4, normalization=normalization,
                                    bias_mode="augmented", offsets=offsets)
        coordinates = np.column_stack([z if normalization == "folded" else z*gamma,
                                       np.ones(len(z))])
        scores = _scores(result, coordinates, positions)
        sql_check = _compare(scores, executed["stages"]["scores"], 1e-10, 1e-12)
        native_check = _compare(scores, reference["stages"]["scores"], RTOL, ATOL)
        probabilities = np.asarray(executed["stages"]["probabilities"])
        ov = np.asarray(result["stages"]["ov"])
        attention_output = sum(probabilities[head] @ (coordinates @ ov[head].T) for head in range(4))
        attention_output += result["stages"]["output_bias"]
        ov_check = _compare(attention_output, executed["stages"]["attention_output"], 1e-10, 1e-12)
        no_bias = run_operator_views(database, "tiny-real-affine", query_heads=4, kv_heads=2,
                                     head_dim=4, normalization=normalization)
        omitted_scores = _scores(no_bias, coordinates[:, :-1], positions)
        omitted_error = float(np.max(np.abs(omitted_scores-np.asarray(reference["stages"]["scores"]))))
        if np.allclose(omitted_scores, reference["stages"]["scores"], rtol=RTOL, atol=ATOL):
            raise AssertionError("omitting q/k biases escaped the native score oracle")
        assert database.read_bytes() == before
        checks = {"sql_scaled_scores": sql_check, "native_scaled_scores": native_check,
                  "sql_attention_output": ov_check,
                  "omit_bias_negative_control": {"rejected": True, "max_absolute_error": omitted_error}}
        modes[normalization] = {**result, "coordinates": coordinates.tolist(), "comparison": checks}
        summaries[normalization] = checks
        (run / (normalization + ".sql")).write_text(result["sql"])
    restored = export_checkpoint(database, "tiny-real-affine", run / "restored")
    assert _hashes(run / "restored") == original_files
    assert restored["manifest_sha256"] == imported["manifest_sha256"]
    assert database.read_bytes() == before
    report = {"fixture_seed": SEED, "reference": reference, "sql_execution": executed,
              "modes": modes, "checkpoint": imported,
              "source_path_unavailable": not source.exists(), "database_unchanged": True,
              "database_sha256": hashlib.sha256(before).hexdigest(),
              "original_file_sha256": original_files, "bit_exact_roundtrip": True,
              "position_bias_interpretation": "additive unscaled content-independent score term; content terms and softmax may dominate"}
    (run / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"artifacts": str(run), "comparisons": summaries,
                      "database_unchanged": True, "bit_exact_roundtrip": True}, indent=2))


if __name__ == "__main__":
    main()
