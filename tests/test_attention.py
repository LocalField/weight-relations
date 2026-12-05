"""Independent tiny-fixture acceptance for SQL GQA attention and plain RoPE."""
import json
import math
import sqlite3

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_relations.attention import run_attention
from weight_relations.roundtrip import export_checkpoint, import_checkpoint
from weight_relations.sql_runtime import register_math


PREFIX = "model.layers.0.self_attn."
QH, KVH, HD, HIDDEN = 4, 2, 4, 5
BASE = {"query_heads": QH, "kv_heads": KVH, "head_dim": HD}
BIASES = {f"{part}_bias": PREFIX + f"{part}_proj.bias" for part in ("q", "k", "v", "o")}


def _fixture(dtype="float64", tokens=3):
    rng = np.random.default_rng(20261114)
    weights = {}
    for part, out, width in (("q", QH * HD, HIDDEN), ("k", KVH * HD, HIDDEN),
                             ("v", KVH * HD, HIDDEN), ("o", HIDDEN, QH * HD)):
        weights[PREFIX + f"{part}_proj.weight"] = rng.normal(0, .2, (out, width)).astype(dtype)
        weights[PREFIX + f"{part}_proj.bias"] = rng.normal(0, .1, out).astype(dtype)
    return weights, rng.normal(0, .5, (tokens, HIDDEN))


def _archive(tmp_path, weights, model_id="attention"):
    source = tmp_path / "source"
    source.mkdir()
    save_file(weights, str(source / "model.safetensors"))
    (source / "config.json").write_text(json.dumps({
        "model_type": "tiny_attention_demo", "hidden_size": HIDDEN,
        "num_attention_heads": QH, "num_key_value_heads": KVH,
        "head_dim": HD, "rope_theta": 10000,
    }))
    database = tmp_path / "archive.sqlite"
    report = import_checkpoint(source, database, model_id)
    return source, database, report


def _reference(weights, inputs, *, causal=True, position_ids=None, rope_theta=None, **biases):
    # Original fixture arrays are the oracle: no SQL outputs/decoders are read.
    x = np.asarray(inputs, dtype=np.float64)
    stages = {}
    for part in ("q", "k", "v"):
        projected = x @ weights[PREFIX + f"{part}_proj.weight"].astype(np.float64).T
        if biases.get(f"{part}_bias") is not None:
            projected += weights[biases[f"{part}_bias"]].astype(np.float64)
        stages[part] = projected
    q = stages["q"].reshape(len(x), QH, HD)
    k = stages["k"].reshape(len(x), KVH, HD)
    v = stages["v"].reshape(len(x), KVH, HD)
    if rope_theta is not None:
        positions = np.arange(len(x)) if position_ids is None else np.asarray(position_ids)
        frequency = float(rope_theta) ** (-2 * np.arange(HD // 2) / HD)
        angles = positions[:, None] * frequency[None, :]
        cosine = np.concatenate([np.cos(angles), np.cos(angles)], axis=1)[:, None, :]
        sine = np.concatenate([np.sin(angles), np.sin(angles)], axis=1)[:, None, :]
        def rotate(a):
            swapped = np.concatenate([-a[..., HD // 2:], a[..., :HD // 2]], axis=-1)
            return a * cosine + swapped * sine
        q, k = rotate(q), rotate(k)
        stages["q_rot"], stages["k_rot"] = q.reshape(len(x), -1), k.reshape(len(x), -1)
    keys = np.repeat(k, QH // KVH, axis=1)
    values = np.repeat(v, QH // KVH, axis=1)
    scores = np.einsum("thd,shd->hts", q, keys) / math.sqrt(HD)
    logits = scores.copy()
    if causal:
        logits[:, np.triu_indices(len(x), k=1)[0], np.triu_indices(len(x), k=1)[1]] = -np.inf
    exponentials = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probabilities = exponentials / np.sum(exponentials, axis=-1, keepdims=True)
    heads = np.einsum("hts,shd->thd", probabilities, values)
    concat = heads.reshape(len(x), QH * HD)
    output = concat @ weights[PREFIX + "o_proj.weight"].astype(np.float64).T
    if biases.get("o_bias") is not None:
        output += weights[biases["o_bias"]].astype(np.float64)
    stages.update(scores=scores, probabilities=probabilities,
                  head_outputs=heads, concat=concat, output=output)
    return stages


def _assert_stages(result, expected):
    for name, matrix in expected.items():
        np.testing.assert_allclose(result["stages"][name], matrix, rtol=1e-10, atol=1e-12,
                                   err_msg=f"SQL stage {name}")
    np.testing.assert_allclose(result["output"], expected["output"], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("biases", [{}, BIASES, {"q_bias": BIASES["q_bias"], "v_bias": BIASES["v_bias"]}])
def test_grouped_query_attention_matches_numpy_at_every_stage(tmp_path, dtype, biases):
    weights, inputs = _fixture(dtype)
    _, database, report = _archive(tmp_path, weights)
    result = run_attention(database, "attention", inputs, **BASE, **biases)
    _assert_stages(result, _reference(weights, inputs, **biases))
    assert result["manifest_sha256"] == report["manifest_sha256"]
    assert result["arithmetic"] == "float64"
    assert result["query_version"]
    assert result["sql"]
    probabilities = np.asarray(result["stages"]["probabilities"])
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, rtol=1e-10, atol=1e-12)
    assert np.all(probabilities[:, np.triu_indices(len(inputs), 1)[0],
                                np.triu_indices(len(inputs), 1)[1]] == 0)


@pytest.mark.parametrize("tokens,causal", [(1, True), (3, False)])
def test_single_token_and_unmasked_attention(tmp_path, tokens, causal):
    weights, inputs = _fixture(tokens=tokens)
    _, database, _ = _archive(tmp_path, weights)
    result = run_attention(database, "attention", inputs, causal=causal, **BASE, **BIASES)
    _assert_stages(result, _reference(weights, inputs, causal=causal, **BIASES))


def test_causal_outputs_do_not_depend_on_future_input(tmp_path):
    weights, inputs = _fixture(tokens=4)
    _, database, _ = _archive(tmp_path, weights)
    original = run_attention(database, "attention", inputs, **BASE, **BIASES)
    changed = inputs.copy()
    changed[-1] += np.array([2, -3, 4, -5, 6])
    after = run_attention(database, "attention", changed, **BASE, **BIASES)
    np.testing.assert_allclose(np.asarray(original["output"])[:-1], np.asarray(after["output"])[:-1],
                               rtol=1e-10, atol=1e-12)
    assert not np.allclose(original["output"][-1], after["output"][-1])


def test_large_finite_scores_use_stable_softmax(tmp_path):
    weights, _ = _fixture()
    for name in weights:
        weights[name].fill(1)
    inputs = np.array([[1000] * HIDDEN, [-1000] * HIDDEN, [500] * HIDDEN], dtype=np.float64)
    _, database, _ = _archive(tmp_path, weights)
    result = run_attention(database, "attention", inputs, **BASE)
    _assert_stages(result, _reference(weights, inputs))
    assert np.isfinite(result["stages"]["probabilities"]).all()


@pytest.mark.parametrize("positions", [None, [7, 10, 12], [17, 17, 17]])
def test_plain_rope_matches_numpy_rotation_scores_and_outputs(tmp_path, positions):
    weights, inputs = _fixture()
    _, database, _ = _archive(tmp_path, weights)
    kwargs = {"rope_theta": 10000.0, "position_ids": positions}
    result = run_attention(database, "attention", inputs, **BASE, **BIASES, **kwargs)
    _assert_stages(result, _reference(weights, inputs, **BIASES, **kwargs))


def test_bias_free_rope_scores_match_cosine_sine_sector_reconstruction(tmp_path):
    weights, inputs = _fixture()
    _, database, _ = _archive(tmp_path, weights)
    positions, theta = [2, 9, 21], 10000.0
    result = run_attention(database, "attention", inputs, **BASE,
                           position_ids=positions, rope_theta=theta)
    expected_scores = np.empty((QH, len(inputs), len(inputs)))
    generator = np.array([[0., -1.], [1., 0.]])
    for head in range(QH):
        q = weights[PREFIX + "q_proj.weight"][head * HD:(head + 1) * HD]
        group = head // (QH // KVH)
        k = weights[PREFIX + "k_proj.weight"][group * HD:(group + 1) * HD]
        for i, query_position in enumerate(positions):
            for j, key_position in enumerate(positions):
                kernel = np.zeros((HIDDEN, HIDDEN))
                for plane in range(HD // 2):
                    rows = [plane, plane + HD // 2]
                    cosine = q[rows].T @ k[rows]
                    sine = q[rows].T @ generator @ k[rows]
                    angle = (key_position - query_position) * theta ** (-2 * plane / HD)
                    kernel += np.cos(angle) * cosine + np.sin(angle) * sine
                expected_scores[head, i, j] = inputs[i] @ kernel @ inputs[j] / math.sqrt(HD)
    np.testing.assert_allclose(result["stages"]["scores"], expected_scores, rtol=1e-10, atol=1e-12)


def test_attention_uses_only_sql_archive_and_preserves_exact_restoration(tmp_path):
    weights, inputs = _fixture()
    source, database, _ = _archive(tmp_path, weights)
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    source.rename(tmp_path / "source-hidden")
    before = database.read_bytes()
    result = run_attention(database, "attention", inputs, **BASE, **BIASES, rope_theta=10000)
    _assert_stages(result, _reference(weights, inputs, **BIASES, rope_theta=10000))
    export_checkpoint(database, "attention", tmp_path / "restored")
    assert {p.name: p.read_bytes() for p in (tmp_path / "restored").iterdir()} == original
    assert database.read_bytes() == before


@pytest.mark.parametrize("override", [
    {"query_heads": 0}, {"kv_heads": 0}, {"head_dim": 0},
    {"query_heads": 3}, {"query_heads": True}, {"head_dim": 4.0},
    {"q_bias": "missing"}, {"causal": "yes"},
    {"rope_theta": 1}, {"rope_theta": float("nan")},
    {"rope_theta": 10000, "rope_scaling": {"rope_type": "linear", "factor": 2}},
    {"rope_theta": 10000, "position_ids": [0, 1]},
    {"rope_theta": 10000, "position_ids": [0, -1, 2]},
    {"rope_theta": 10000, "position_ids": [0, .5, 2]},
])
def test_invalid_attention_configuration_fails_explicitly(tmp_path, override):
    weights, inputs = _fixture()
    _, database, _ = _archive(tmp_path, weights)
    kwargs = {**BASE, **override}
    with pytest.raises(ValueError):
        run_attention(database, "attention", inputs, **kwargs)


@pytest.mark.parametrize("mutation", [
    "DELETE FROM checkpoint_weights WHERE tensor_name LIKE '%q_proj.weight' AND element_index=2",
    "UPDATE checkpoint_weights SET value=99 WHERE tensor_name LIKE '%k_proj.weight' AND element_index=0",
    "UPDATE checkpoint_weights SET value=NULL WHERE tensor_name LIKE '%v_proj.weight' AND element_index=0",
])
def test_attention_rejects_incomplete_or_stale_numeric_weights(tmp_path, mutation):
    weights, inputs = _fixture()
    _, database, _ = _archive(tmp_path, weights)
    with sqlite3.connect(database) as con:
        con.execute(mutation)
    with pytest.raises(ValueError):
        run_attention(database, "attention", inputs, **BASE)


@pytest.mark.parametrize("scale", [1e200, 1e308])
def test_nonfinite_projection_or_score_is_rejected_before_masking(tmp_path, scale):
    weights, _ = _fixture()
    weights[PREFIX + "q_proj.weight"].fill(scale)
    weights[PREFIX + "k_proj.weight"].fill(scale)
    _, database, _ = _archive(tmp_path, weights)
    with pytest.raises(ValueError):
        run_attention(database, "attention", [[2.] * HIDDEN] * 2, **BASE)


def test_incompatible_attention_projection_shape_is_rejected(tmp_path):
    weights, inputs = _fixture()
    weights[PREFIX + "v_proj.weight"] = np.ones((KVH * HD + 1, HIDDEN))
    _, database, _ = _archive(tmp_path, weights)
    with pytest.raises(ValueError):
        run_attention(database, "attention", inputs, **BASE)


@pytest.mark.parametrize("rope_theta", [None, 10000.0])
def test_exported_attention_sql_replays_on_fresh_read_only_connection(tmp_path, rope_theta):
    weights, inputs = _fixture()
    _, database, _ = _archive(tmp_path, weights)
    result = run_attention(database, "attention", inputs, **BASE, **BIASES, rope_theta=rope_theta)
    before = database.read_bytes()
    replayed = {}
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as con:
        register_math(con)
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
    assert replayed == result["rows"]
    assert database.read_bytes() == before


@pytest.mark.parametrize("inputs", [[], [[1, 2]], [[0, 0, np.nan, 0, 0]], [[0, 0, True, 0, 0]]])
def test_invalid_attention_inputs_are_rejected(tmp_path, inputs):
    weights, _ = _fixture()
    _, database, _ = _archive(tmp_path, weights)
    with pytest.raises(ValueError):
        run_attention(database, "attention", inputs, **BASE)


def test_unknown_archive_id_is_rejected(tmp_path):
    weights, inputs = _fixture()
    _, database, _ = _archive(tmp_path, weights)
    with pytest.raises(ValueError):
        run_attention(database, "missing", inputs, **BASE)
