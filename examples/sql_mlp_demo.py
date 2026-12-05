"""Execute a tiny imported MLP in SQLite and compare every stage with NumPy.

Run: PYTHONPATH=src python examples/sql_mlp_demo.py
Each invocation keeps its artifacts in a fresh outputs/sql-mlp-demo/run-*.
"""
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors.numpy import save_file

from weight_relations.execution import run_mlp
from weight_relations.roundtrip import export_checkpoint, import_checkpoint


SEED = 20261113
RTOL = 1e-10
ATOL = 1e-12


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _file_hashes(directory):
    return {str(path.relative_to(directory)): _sha(path.read_bytes())
            for path in sorted(directory.rglob("*")) if path.is_file()}


def _make_checkpoint(directory):
    """Keep the original arrays as the oracle, separate from SQL decoding."""
    rng = np.random.default_rng(SEED)
    arrays = {
        "mlp.fc1.weight": rng.normal(0, 0.5, size=(5, 3)).astype(np.float32),
        "mlp.fc1.bias": np.array([-0.25, 0.125, 0.25, 0.5, -0.5], dtype=np.float32),
        "mlp.fc2.weight": rng.normal(0, 0.5, size=(2, 5)).astype(np.float64),
        "mlp.fc2.bias": np.array([0.125, -0.375], dtype=np.float64),
    }
    inputs = np.vstack([np.zeros((1, 3)), rng.normal(0, 0.5, size=(3, 3))])
    directory.mkdir()
    save_file(arrays, str(directory / "model.safetensors"),
              metadata={"demo": "sql_mlp_v1", "seed": str(SEED)})
    (directory / "config.json").write_text(json.dumps({
        "model_type": "tiny_mlp_demo", "input_size": 3,
        "hidden_size": 5, "output_size": 2, "activation": "relu",
    }, indent=2) + "\n", encoding="utf-8")
    return arrays, inputs


def _reference(arrays, inputs):
    """Independent dense float64 oracle from the original fixture arrays."""
    linear1 = inputs @ arrays["mlp.fc1.weight"].astype(np.float64).T
    linear1 = linear1 + arrays["mlp.fc1.bias"].astype(np.float64)
    relu = np.maximum(linear1, 0.0)
    linear2 = relu @ arrays["mlp.fc2.weight"].astype(np.float64).T
    linear2 = linear2 + arrays["mlp.fc2.bias"].astype(np.float64)
    return {"linear1": linear1, "relu": relu, "linear2": linear2}


def _compare(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    absolute = np.abs(actual - expected)
    away_from_zero = np.abs(expected) > ATOL
    relative = absolute[away_from_zero] / np.abs(expected[away_from_zero])
    return {
        "passed": True,
        "max_absolute_error": float(np.max(absolute)),
        "max_relative_error_away_from_zero": float(np.max(relative)) if relative.size else 0.0,
        "relative_error_reference_cutoff": ATOL,
    }


def main():
    root = Path("outputs/sql-mlp-demo")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    source = run / "source"
    arrays, inputs = _make_checkpoint(source)
    expected_files = _file_hashes(source)
    expected_tensors = {name: _sha(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
                        for name, array in arrays.items()}
    expected_stages = _reference(arrays, inputs)

    database = run / "checkpoint.sqlite"
    imported = import_checkpoint(source, database, "tiny-sql-mlp", batch_size=3)
    # Neither execution nor restoration receives the new source location.
    source.rename(run / "source-after-import")
    before = database.read_bytes()
    result = run_mlp(database, "tiny-sql-mlp", inputs,
                     bias1="mlp.fc1.bias", bias2="mlp.fc2.bias")
    assert database.read_bytes() == before, "SQL execution modified the archive"
    assert result["manifest_sha256"] == imported["manifest_sha256"]
    assert result["tensor_sha256"] == expected_tensors
    comparisons = {stage: _compare(result["stages"][stage], expected)
                   for stage, expected in expected_stages.items()}

    restored_dir = run / "restored"
    restored = export_checkpoint(database, "tiny-sql-mlp", restored_dir, batch_size=3)
    assert database.read_bytes() == before, "Restoration modified the archive"
    assert restored["manifest_sha256"] == imported["manifest_sha256"]
    assert _file_hashes(restored_dir) == expected_files, "Restored checkpoint bytes changed"

    (run / "execution.sql").write_text(result["sql"], encoding="utf-8")
    with (run / "intermediates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "sample_index", "feature_index", "value"])
        for stage, rows in result["rows"].items():
            for row in rows:
                writer.writerow([stage, *row])

    report = {
        **result,
        "fixture": {"seed": SEED, "source_path_unavailable": not source.exists(),
                    "original_file_sha256": expected_files,
                    "original_tensor_sha256": expected_tensors},
        "comparison": {"rtol": RTOL, "atol": ATOL, "stages": comparisons},
        "roundtrip": {"bit_exact": True, "files_verified": len(expected_files),
                      "database_unchanged": database.read_bytes() == before,
                      "database_sha256": _sha(before),
                      "manifest_sha256": restored["manifest_sha256"]},
    }
    (run / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    print(json.dumps({"artifacts": str(run), "dimensions": result["dimensions"],
                      "comparisons": comparisons, "bit_exact_roundtrip": True,
                      "database_unchanged": True,
                      "manifest_sha256": result["manifest_sha256"]},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
