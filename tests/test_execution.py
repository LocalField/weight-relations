"""SQL MLP acceptance checks against the original tiny checkpoint arrays."""
import hashlib
import json
import sqlite3

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_relations import execution
from weight_relations.execution import run_mlp
from weight_relations.roundtrip import export_checkpoint, import_checkpoint


W1 = "mlp.fc1.weight"
W2 = "mlp.fc2.weight"
B1 = "mlp.fc1.bias"
B2 = "mlp.fc2.bias"
INPUTS = [[1.0, -2.0, 0.5], [0.0, 0.0, 0.0], [-1.0, 2.0, -0.5]]


def _weights(dtype="float64"):
    return {
        W1: np.array([[1, 0, -1], [-1, 2, .5], [0, 0, 0], [.5, -.5, 2]], dtype=dtype),
        W2: np.array([[1, -2, .5, .25], [-.5, .25, 1, 2]], dtype=dtype),
        B1: np.array([0, 1, 0, -.5], dtype=dtype),
        B2: np.array([.5, -.25], dtype=dtype),
    }


def _archive(tmp_path, weights=None, model_id="toy"):
    weights = _weights() if weights is None else weights
    source = tmp_path / "checkpoint"
    source.mkdir()
    save_file(weights, str(source / "model.safetensors"))
    (source / "config.json").write_text(json.dumps({"model_type": "tiny_mlp"}))
    database = tmp_path / "checkpoint.sqlite"
    imported = import_checkpoint(source, database, model_id)
    return source, database, imported, weights


def _reference(weights, inputs, bias1=None, bias2=None):
    # The oracle reads the original fixture arrays and never the SQL result.
    inputs = np.asarray(inputs, dtype=np.float64)
    linear1 = inputs @ weights[W1].astype(np.float64).T
    if bias1:
        linear1 += weights[bias1].astype(np.float64)
    relu = np.maximum(linear1, 0.0)
    linear2 = relu @ weights[W2].astype(np.float64).T
    if bias2:
        linear2 += weights[bias2].astype(np.float64)
    return {"linear1": linear1, "relu": relu, "linear2": linear2}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("bias1,bias2", [(None, None), (B1, None), (None, B2), (B1, B2)])
@pytest.mark.parametrize("batch", [1, 3])
def test_sql_stages_match_independent_numpy_for_nonsquare_mlp(tmp_path, dtype, bias1, bias2, batch):
    _, database, imported, weights = _archive(tmp_path, _weights(dtype))
    inputs = INPUTS[:batch]
    result = run_mlp(database, "toy", inputs, bias1=bias1, bias2=bias2)
    expected = _reference(weights, inputs, bias1, bias2)

    assert result["dimensions"] == {"batch": batch, "input": 3, "hidden": 4, "output": 2}
    assert result["manifest_sha256"] == imported["manifest_sha256"]
    assert result["arithmetic"] == "float64"
    assert result["sqlite_version"] == sqlite3.sqlite_version
    assert result["query_version"]
    assert result["inputs"] == inputs
    assert result["sql"]
    used = [W1, W2] + [name for name in (bias1, bias2) if name]
    assert result["tensor_sha256"] == {
        name: hashlib.sha256(weights[name].tobytes()).hexdigest() for name in used
    }
    for stage, reference in expected.items():
        np.testing.assert_allclose(result["stages"][stage], reference, rtol=1e-10, atol=1e-12)
        rows = result["rows"][stage]
        coordinates = [(sample, feature) for sample in range(batch) for feature in range(reference.shape[1])]
        assert [tuple(row[:2]) for row in rows] == coordinates
        np.testing.assert_allclose([row[2] for row in rows], reference.ravel(), rtol=1e-10, atol=1e-12)
    assert result["output"] == result["stages"]["linear2"]
    assert np.any(expected["linear1"] < 0)
    assert np.any(expected["linear1"] == 0)
    assert np.any(expected["linear1"] > 0)


def test_execution_needs_only_sql_and_preserves_bit_exact_archive(tmp_path):
    source, database, _, weights = _archive(tmp_path)
    files = {path.name: path.read_bytes() for path in source.iterdir()}
    source.rename(tmp_path / "source-unavailable")
    before = database.read_bytes()

    result = run_mlp(database, "toy", INPUTS, bias1=B1, bias2=B2)
    np.testing.assert_allclose(result["output"], _reference(weights, INPUTS, B1, B2)["linear2"],
                               rtol=1e-10, atol=1e-12)
    assert database.read_bytes() == before
    restored = tmp_path / "restored"
    export_checkpoint(database, "toy", restored)
    assert {path.name: path.read_bytes() for path in restored.iterdir()} == files
    assert database.read_bytes() == before


def test_seeded_dense_float64_fixture_matches_all_numpy_stages(tmp_path):
    rng = np.random.default_rng(20261113)
    weights = {
        W1: rng.normal(scale=.2, size=(5, 7)),
        W2: rng.normal(scale=.2, size=(3, 5)),
        B1: rng.normal(scale=.1, size=5),
        B2: rng.normal(scale=.1, size=3),
    }
    inputs = rng.normal(size=(4, 7)).tolist()
    _, database, _, _ = _archive(tmp_path, weights)
    result = run_mlp(database, "toy", inputs, bias1=B1, bias2=B2)
    for stage, reference in _reference(weights, inputs, B1, B2).items():
        np.testing.assert_allclose(result["stages"][stage], reference, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("inputs", [
    [], [[]], [1.0, 2.0, 3.0], [[1.0, 2.0]], [[1.0, 2.0, 3.0], [1.0]],
    [[1.0, float("nan"), 3.0]], [[1.0, float("inf"), 3.0]],
    [[1.0, -float("inf"), 3.0]], [[1.0, "2", 3.0]],
    [[1.0, None, 3.0]], [[1.0, 2j, 3.0]], [[1.0, True, 3.0]],
])
def test_invalid_inputs_are_rejected_before_aggregation(tmp_path, inputs):
    _, database, _, _ = _archive(tmp_path)
    with pytest.raises(ValueError):
        run_mlp(database, "toy", inputs)


@pytest.mark.parametrize("replacement", [
    np.ones(12, dtype="float64"),
    np.ones((4, 3, 1), dtype="float64"),
    np.ones((4, 0), dtype="float64"),
    np.ones((4, 3), dtype="int32"),
    np.ones((4, 3), dtype="float16"),
    np.full((4, 3), np.inf, dtype="float64"),
    np.full((4, 3), np.nan, dtype="float64"),
])
def test_unsupported_weight_shape_dtype_or_values_are_rejected(tmp_path, replacement):
    weights = _weights()
    weights[W1] = replacement
    _, database, _, _ = _archive(tmp_path, weights)
    with pytest.raises(ValueError):
        run_mlp(database, "toy", INPUTS)


@pytest.mark.parametrize("tensor,replacement,kwargs", [
    (W2, np.ones((2, 5), dtype="float64"), {}),
    (B1, np.ones(3, dtype="float64"), {"bias1": B1}),
    (B1, np.ones((4, 1), dtype="float64"), {"bias1": B1}),
    (B2, np.ones(3, dtype="float64"), {"bias2": B2}),
])
def test_incompatible_layer_and_bias_shapes_are_rejected(tmp_path, tensor, replacement, kwargs):
    weights = _weights()
    weights[tensor] = replacement
    _, database, _, _ = _archive(tmp_path, weights)
    with pytest.raises(ValueError):
        run_mlp(database, "toy", INPUTS, **kwargs)


@pytest.mark.parametrize("mutation", [
    "DELETE FROM checkpoint_weights WHERE tensor_name='mlp.fc1.weight' AND element_index=1",
    "INSERT INTO checkpoint_weights VALUES ('toy','mlp.fc1.weight',12,X'0000000000000000',0.0)",
    "UPDATE checkpoint_weights SET element_index=-1 WHERE tensor_name='mlp.fc1.weight' AND element_index=0",
    "UPDATE checkpoint_weights SET value=NULL WHERE tensor_name='mlp.fc1.weight' AND element_index=0",
    "UPDATE checkpoint_weights SET value=99 WHERE tensor_name='mlp.fc1.weight' AND element_index=0",
    "UPDATE checkpoint_weights SET value_bits=X'0000' WHERE tensor_name='mlp.fc1.weight' AND element_index=0",
    "UPDATE checkpoint_weights SET value_bits=X'0000000000000040',value=2 WHERE tensor_name='mlp.fc1.weight' AND element_index=0",
    "UPDATE checkpoint_tensors SET sha256='incorrect' WHERE tensor_name='mlp.fc1.weight'",
    "UPDATE checkpoint_tensors SET shape_json='[4,4]' WHERE tensor_name='mlp.fc1.weight'",
])
def test_incomplete_or_inconsistent_sql_weights_fail_explicitly(tmp_path, mutation):
    _, database, _, _ = _archive(tmp_path)
    with sqlite3.connect(database) as con:
        con.execute(mutation)
    with pytest.raises(ValueError):
        run_mlp(database, "toy", INPUTS)


def test_finite_bits_with_nonfinite_numeric_cache_are_rejected(tmp_path):
    _, database, _, _ = _archive(tmp_path)
    with sqlite3.connect(database) as con:
        con.execute("UPDATE checkpoint_weights SET value=? WHERE tensor_name=? AND element_index=0",
                    (float("inf"), W1))
    with pytest.raises(ValueError):
        run_mlp(database, "toy", INPUTS)


@pytest.mark.parametrize("kwargs", [{"weight1": "missing"}, {"weight2": "missing"}, {"bias1": "missing"}])
def test_missing_named_tensors_are_rejected(tmp_path, kwargs):
    _, database, _, _ = _archive(tmp_path)
    with pytest.raises(ValueError):
        run_mlp(database, "toy", INPUTS, **kwargs)


def test_unknown_archive_id_does_not_select_another_model(tmp_path):
    _, database, _, _ = _archive(tmp_path)
    with pytest.raises(ValueError):
        run_mlp(database, "missing", INPUTS)


@pytest.mark.parametrize("stage", ["linear1", "linear2"])
def test_finite_values_overflowing_an_intermediate_or_output_are_rejected(tmp_path, stage):
    weights = {
        W1: np.array([[1e308 if stage == "linear1" else 2.0]], dtype="float64"),
        W2: np.array([[1e308 if stage == "linear2" else 1.0]], dtype="float64"),
    }
    _, database, _, _ = _archive(tmp_path, weights)
    with pytest.raises(ValueError):
        run_mlp(database, "toy", [[2.0]])


def test_checkpoint_id_and_tensor_names_are_bound_sql_values(tmp_path):
    model_id = "toy'; DROP TABLE checkpoint_weights;--"
    first = "fc1';--"
    second = "fc2\"quoted"
    weights = _weights()
    weights[first] = weights.pop(W1)
    weights[second] = weights.pop(W2)
    _, database, _, _ = _archive(tmp_path, weights, model_id)
    result = run_mlp(database, model_id, INPUTS, weight1=first, weight2=second)
    expected = _reference({W1: weights[first], W2: weights[second]}, INPUTS)
    np.testing.assert_allclose(result["output"], expected["linear2"], rtol=1e-10, atol=1e-12)
    with sqlite3.connect(database) as con:
        assert con.execute("SELECT count(*) FROM checkpoint_weights").fetchone()[0] == 26


def test_emitted_sql_replays_all_stages_on_read_only_archive(tmp_path):
    # Exercise the exported SQL directly, including quoted names and nonbinary
    # input literals, without the execution API preparing any working tables.
    model_id = "model';--?\nquoted"
    _, database, _, weights = _archive(tmp_path, model_id=model_id)
    inputs = [[0.1, -0.3, 0.7], [-0.8, 0.2, 1.1]]
    result = run_mlp(database, model_id, inputs, bias1=B1, bias2=B2)
    before = database.read_bytes()
    replayed = {}
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as con:
        statement = ""
        for line in result["sql"].splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                cursor = con.execute(statement)
                if cursor.description and cursor.description[0][0] == "stage":
                    rows = cursor.fetchall()
                    replayed[rows[0][0]] = [list(row[1:]) for row in rows]
                statement = ""
        assert not statement.strip()
    assert database.read_bytes() == before
    assert replayed == result["rows"]
    expected = _reference(weights, inputs, B1, B2)
    for stage, rows in replayed.items():
        np.testing.assert_allclose([row[2] for row in rows], expected[stage].ravel(),
                                   rtol=1e-10, atol=1e-12)


def test_concurrent_writer_cannot_replace_validated_values_mid_execution(tmp_path, monkeypatch):
    _, database, _, weights = _archive(tmp_path)
    real_connect = sqlite3.connect
    writer = real_connect(database)
    writer.execute("PRAGMA journal_mode=WAL").fetchone()
    changed = False

    def connect(*args, **kwargs):
        con = real_connect(*args, **kwargs)

        def authorize(action, _first, _second, _database, _trigger):
            nonlocal changed
            # A concurrent WAL writer commits when working tables begin to be
            # prepared. Forward execution must still use its validated snapshot.
            if action == sqlite3.SQLITE_CREATE_TEMP_TABLE and not changed:
                writer.execute("""UPDATE checkpoint_weights SET value=99
                    WHERE model_id='toy' AND tensor_name=? AND element_index=0""", (W1,))
                writer.commit()
                changed = True
            return sqlite3.SQLITE_OK

        con.set_authorizer(authorize)
        return con

    monkeypatch.setattr(execution.sqlite3, "connect", connect)
    try:
        result = run_mlp(database, "toy", INPUTS)
        assert changed
        np.testing.assert_allclose(result["output"], _reference(weights, INPUTS)["linear2"],
                                   rtol=1e-10, atol=1e-12)
        # A later call observes the committed edit and rejects its stale cache.
        with pytest.raises(ValueError, match="canonical bits"):
            run_mlp(database, "toy", INPUTS)
    finally:
        writer.close()
