"""Affine sectors connect archived weights, execution and a native Qwen2 layer."""
import json
import sqlite3

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_relations.decoder import run_decoder_block
from weight_relations.operator_views import run_operator_views
from weight_relations.roundtrip import import_checkpoint
from weight_relations.sql_runtime import register_math


P = "model.layers.0."
A = P + "self_attn."
H, QH, KVH, D = 8, 2, 1, 4
OFFSETS = [0, -1, -7, 3]


def _arrays():
    rng = np.random.default_rng(20261116)
    arrays = {P + "input_layernorm.weight": np.array([1.2, -.5, 0, 2, .25, .8, -.3, 1]),
              P + "post_attention_layernorm.weight": rng.normal(size=H)}
    for part, shape in (("q", (QH*D, H)), ("k", (KVH*D, H)),
                        ("v", (KVH*D, H)), ("o", (H, QH*D))):
        arrays[A + part + "_proj.weight"] = rng.normal(scale=.3, size=shape)
        arrays[A + part + "_proj.bias"] = rng.normal(scale=.2, size=shape[0])
    for part, shape in (("gate", (6, H)), ("up", (6, H)), ("down", (H, 6))):
        arrays[P + "mlp." + part + "_proj.weight"] = rng.normal(scale=.2, size=shape)
    return arrays


def _archive(tmp_path, arrays=None, name="affine"):
    arrays = _arrays() if arrays is None else arrays
    source = tmp_path / (name + "-source")
    source.mkdir()
    save_file(arrays, str(source / "model.safetensors"))
    config = {"model_type": "qwen2", "hidden_size": H, "intermediate_size": 6,
              "num_attention_heads": QH, "num_key_value_heads": KVH,
              "num_hidden_layers": 1, "rms_norm_eps": 1e-4, "rope_theta": 10000.0}
    (source / "config.json").write_text(json.dumps(config))
    database = tmp_path / (name + ".sqlite")
    import_checkpoint(source, database, name)
    return database, arrays, source


def _run(database, model_id="affine", **kwargs):
    options = dict(query_heads=QH, kv_heads=KVH, head_dim=D,
                   bias_mode="augmented", offsets=OFFSETS)
    options.update(kwargs)
    return run_operator_views(database, model_id, **options)


def _factors(arrays, normalization):
    gamma = arrays[P + "input_layernorm.weight"] if normalization == "folded" else np.ones(H)
    factors = []
    for part in ("q", "k", "v"):
        matrix = arrays[A + part + "_proj.weight"] * gamma
        bias = arrays.get(A + part + "_proj.bias", np.zeros(len(matrix)))
        factors.append(np.column_stack([matrix, bias]))
    return (*factors, arrays[A + "o_proj.weight"])


def _rotation(delta, dimension=D, theta=10000.):
    result = np.zeros((dimension, dimension))
    for plane in range(dimension // 2):
        angle = delta * theta ** (-2 * plane / dimension)
        pair = [plane, plane + dimension // 2]
        result[np.ix_(pair, pair)] = [[np.cos(angle), -np.sin(angle)],
                                     [np.sin(angle), np.cos(angle)]]
    return result


def _scores(operators, coordinates, positions):
    cosine = np.asarray(operators["stages"]["cosine"])
    sine = np.asarray(operators["stages"]["sine"])
    frequency = np.asarray(operators["frequencies"])
    scores = np.empty((len(cosine), len(coordinates), len(coordinates)))
    for head in range(len(cosine)):
        for m, left in enumerate(coordinates):
            for n, right in enumerate(coordinates):
                delta = positions[n] - positions[m]
                kernel = np.sum(np.cos(delta*frequency)[:, None, None] * cosine[head]
                                + np.sin(delta*frequency)[:, None, None] * sine[head], axis=0)
                scores[head, m, n] = left @ kernel @ right / np.sqrt(operators["dimensions"]["head_dim"])
    return scores


@pytest.mark.parametrize("normalization", ["folded", "unfolded"])
def test_augmented_entries_and_bias_only_offsets_match_direct_products(tmp_path, normalization):
    db, arrays, _ = _archive(tmp_path)
    result = _run(db, normalization=normalization)
    q, k, v, o = _factors(arrays, normalization)
    generator = np.array([[0., -1.], [1., 0.]])
    for head in range(QH):
        qs, ks, vs = q[head*D:(head+1)*D], k[:D], v[:D]
        np.testing.assert_allclose(result["stages"]["qk"][head], qs.T @ ks, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(result["stages"]["ov"][head], o[:, head*D:(head+1)*D] @ vs,
                                   rtol=1e-10, atol=1e-12)
        for plane in range(D//2):
            pair = [plane, plane+D//2]
            for component, middle in (("cosine", np.eye(2)), ("sine", generator)):
                expected = qs[pair].T @ middle @ ks[pair]
                np.testing.assert_allclose(result["stages"][component][head][plane], expected,
                                           rtol=1e-10, atol=1e-12)
                assert result["stages"]["bias_" + component][head][plane] == pytest.approx(expected[-1, -1])
        for index, delta in enumerate(OFFSETS):
            expected = qs[:, -1] @ _rotation(delta) @ ks[:, -1]
            assert result["stages"]["position_bias"][head][index] == pytest.approx(expected)
    np.testing.assert_array_equal(result["stages"]["output_bias"], arrays[A + "o_proj.bias"])
    assert result["scopes"]["qk"] == "weight_only_affine_rope_delta0"
    assert result["constant_coordinate"] == H
    assert result["dimensions"]["operator_input"] == H + 1


@pytest.mark.parametrize("normalization", ["folded", "unfolded"])
def test_augmented_operators_reproduce_executed_scores_and_attention_output(tmp_path, normalization):
    db, arrays, source = _archive(tmp_path)
    source.rename(tmp_path / "source-unavailable")
    before = db.read_bytes()
    x = np.random.default_rng(12).normal(scale=.3, size=(4, H))
    positions = [0, 1, 4, 8]
    executed = run_decoder_block(db, "affine", x, position_ids=positions)
    result = _run(db, normalization=normalization)
    z = x / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + 1e-4)
    if normalization == "unfolded":
        z *= arrays[P + "input_layernorm.weight"]
    augmented = np.column_stack([z, np.ones(len(z))])
    np.testing.assert_allclose(_scores(result, augmented, positions), executed["stages"]["scores"],
                               rtol=1e-10, atol=1e-12)
    # OV maps each probability-weighted augmented residual to its output
    # contribution. The global O bias is added once after head summation.
    probabilities = np.asarray(executed["stages"]["probabilities"])
    output = np.zeros((len(x), H))
    for head in range(QH):
        values = augmented @ np.asarray(result["stages"]["ov"])[head].T
        output += probabilities[head] @ values
    output += result["stages"]["output_bias"]
    np.testing.assert_allclose(output, executed["stages"]["attention_output"], rtol=1e-10, atol=1e-12)
    omitted = _run(db, normalization=normalization, bias_mode="none", offsets=None)
    assert np.max(np.abs(_scores(omitted, z, positions) - executed["stages"]["scores"])) > 1e-3
    assert db.read_bytes() == before


def _transformed(arrays, transform):
    changed = {name: value.copy() for name, value in arrays.items()}
    inverse = np.linalg.inv(transform)
    for head in range(QH):
        rows = slice(head*D, (head+1)*D)
        changed[A+"q_proj.weight"][rows] = transform @ arrays[A+"q_proj.weight"][rows]
        changed[A+"q_proj.bias"][rows] = transform @ arrays[A+"q_proj.bias"][rows]
        changed[A+"o_proj.weight"][:, rows] = arrays[A+"o_proj.weight"][:, rows] @ inverse
    changed[A+"k_proj.weight"] = inverse.T @ arrays[A+"k_proj.weight"]
    changed[A+"k_proj.bias"] = inverse.T @ arrays[A+"k_proj.bias"]
    changed[A+"v_proj.weight"] = transform @ arrays[A+"v_proj.weight"]
    changed[A+"v_proj.bias"] = transform @ arrays[A+"v_proj.bias"]
    return changed


def test_affine_gauge_transforms_biases_and_distinguishes_delta_zero_from_one(tmp_path):
    db, arrays, _ = _archive(tmp_path)
    original = _run(db)["stages"]
    commutant = np.zeros((D, D))
    for plane, (a, b) in enumerate(((1.3, .2), (.7, -.3))):
        pair = [plane, plane+D//2]
        commutant[np.ix_(pair, pair)] = [[a, -b], [b, a]]
    generic = np.eye(D)
    generic[0, 1] = .8
    for name, transform in (("commutant", commutant), ("generic", generic)):
        changed_db, _, _ = _archive(tmp_path, _transformed(arrays, transform), name)
        changed = _run(changed_db, name)["stages"]
        for key in ("qk", "ov", "output_bias"):
            np.testing.assert_allclose(changed[key], original[key], rtol=1e-10, atol=1e-12)
        if name == "commutant":
            for key in ("cosine", "sine", "bias_cosine", "bias_sine", "position_bias"):
                np.testing.assert_allclose(changed[key], original[key], rtol=1e-10, atol=1e-12)
        else:
            def kernel(stages):
                frequency = np.array([1., .01])
                return np.sum(np.cos(frequency)[:, None, None]*np.asarray(stages["cosine"])[0]
                              + np.sin(frequency)[:, None, None]*np.asarray(stages["sine"])[0], axis=0)
            assert np.max(np.abs(kernel(changed) - kernel(original))) > 1e-3


def test_missing_biases_are_zero_and_default_retains_old_shapes(tmp_path):
    arrays = {name: value for name, value in _arrays().items() if not name.endswith(".bias")}
    db, _, _ = _archive(tmp_path, arrays)
    augmented = _run(db)
    original = _run(db, bias_mode="none", offsets=None)
    for component in ("qk", "cosine", "sine"):
        matrix = np.asarray(augmented["stages"][component])
        np.testing.assert_allclose(matrix[..., :H, :H], original["stages"][component], rtol=0, atol=0)
        np.testing.assert_array_equal(matrix[..., H, :], 0)
        np.testing.assert_array_equal(matrix[..., :, H], 0)
    np.testing.assert_array_equal(augmented["stages"]["position_bias"], 0)
    np.testing.assert_array_equal(augmented["stages"]["output_bias"], 0)
    assert all(value is None for value in augmented["bias_tensors"].values())
    assert set(original["stages"]) == {"qk", "ov", "cosine", "sine"}


@pytest.mark.parametrize("offsets", [[], "-1", [True], [1.5], [2**53], [np.int64(-(2**63))]])
def test_invalid_offset_contract_fails(tmp_path, offsets):
    db, _, _ = _archive(tmp_path)
    with pytest.raises(ValueError):
        _run(db, offsets=offsets)


def test_augmented_bias_cache_and_shape_are_validated(tmp_path):
    arrays = _arrays()
    arrays[A+"q_proj.bias"] = np.ones(QH*D+1)
    db, _, _ = _archive(tmp_path, arrays)
    with pytest.raises(ValueError, match="tensor shape"):
        _run(db)
    db, _, _ = _archive(tmp_path, name="stale")
    with sqlite3.connect(db) as connection:
        connection.execute("UPDATE checkpoint_weights SET value=NULL WHERE tensor_name=? AND element_index=0",
                           (A+"k_proj.bias",))
    with pytest.raises(ValueError, match="NULL"):
        _run(db, "stale")


def test_affine_script_replays_all_returned_rows(tmp_path):
    db, _, _ = _archive(tmp_path)
    result = _run(db)
    replayed, statement = {}, ""
    with sqlite3.connect(db.as_uri()+"?mode=ro", uri=True) as connection:
        register_math(connection)
        for line in result["sql"].splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                cursor = connection.execute(statement)
                if cursor.description and cursor.description[0][0] == "stage":
                    values = cursor.fetchall()
                    replayed[values[0][0]] = [list(row[1:]) for row in values]
                statement = ""
    assert replayed == result["rows"]


def test_affine_sectors_match_observed_native_qwen2_scores(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from weight_relations.qwen_oracle import ATOL, RTOL, capture_layer, make_tiny_qwen

    model, inputs, positions = make_tiny_qwen(tmp_path / "real-source")
    observed = capture_layer(model, inputs, positions)
    db = tmp_path / "real.sqlite"
    import_checkpoint(tmp_path / "real-source", db, "real")
    result = run_operator_views(db, "real", query_heads=4, kv_heads=2, head_dim=4,
                                bias_mode="augmented", offsets=[-1, 0, 1])
    # Denominators are observations of native torch.rsqrt arguments, not a
    # rewritten normalization oracle. Gamma is already in the folded factors.
    x = np.asarray(observed["inputs"])
    z = x / np.asarray(observed["stages"]["input_rms_denominator"])
    augmented = np.column_stack([z, np.ones(len(z))])
    reconstructed = _scores(result, augmented, positions)
    np.testing.assert_allclose(reconstructed, observed["stages"]["scores"], rtol=RTOL, atol=ATOL)
