"""A complete SQL block checked against independent original fixture arrays."""
import hashlib
import json
import sqlite3

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_relations.decoder import run_decoder_block
from weight_relations.roundtrip import import_checkpoint
from weight_relations.sql_runtime import register_math


P = "model.layers.0."


def fixture(tmp_path, changes=None, biases=True):
    rng = np.random.default_rng(1311)
    config = {"model_type": "qwen2", "hidden_size": 4, "intermediate_size": 6,
              "num_attention_heads": 2, "num_key_value_heads": 1,
              "num_hidden_layers": 1, "rms_norm_eps": 1e-6,
              "rope_theta": 10000.0, "hidden_act": "silu"}
    config.update(changes or {})
    arrays = {
        P+"input_layernorm.weight": np.array([.4, -.7, 1.1, .5]),
        P+"post_attention_layernorm.weight": np.array([1.2, .6, -.3, .8]),
    }
    for name, shape in (("q", (4, 4)), ("k", (2, 4)), ("v", (2, 4)), ("o", (4, 4))):
        arrays[P+f"self_attn.{name}_proj.weight"] = rng.normal(scale=.2, size=shape)
        if biases:
            arrays[P+f"self_attn.{name}_proj.bias"] = rng.normal(scale=.1, size=shape[0])
    for name, shape in (("gate", (6, 4)), ("up", (6, 4)), ("down", (4, 6))):
        arrays[P+f"mlp.{name}_proj.weight"] = rng.normal(scale=.2, size=shape)
    source = tmp_path / "source"
    source.mkdir()
    save_file(arrays, str(source / "model.safetensors"))
    config_bytes = json.dumps(config).encode()
    (source / "config.json").write_bytes(config_bytes)
    db = tmp_path / "block.sqlite"
    import_checkpoint(source, db, "block")
    inputs = rng.normal(scale=.5, size=(3, 4))
    inputs[0] = 0
    return source, db, arrays, inputs, config, config_bytes


def reference(arrays, inputs, config, positions):
    stages = {}
    den1 = np.sqrt(np.mean(inputs**2, axis=-1, keepdims=True) + config["rms_norm_eps"])
    stages["input_rms_denominator"] = den1
    x = inputs / den1 * arrays[P+"input_layernorm.weight"]
    stages["input_norm"] = x
    for name in ("q", "k", "v"):
        value = x @ arrays[P+f"self_attn.{name}_proj.weight"].T
        if P+f"self_attn.{name}_proj.bias" in arrays:
            value += arrays[P+f"self_attn.{name}_proj.bias"]
        stages[name] = value
    angles = np.asarray(positions)[:, None] * config["rope_theta"] ** (-np.arange(1) * 2 / 2)
    for name, heads in (("q", 2), ("k", 1)):
        value = stages[name].reshape(3, heads, 2)
        rotated = np.concatenate((value[:, :, :1]*np.cos(angles[:, None, :])
                                  - value[:, :, 1:]*np.sin(angles[:, None, :]),
                                  value[:, :, 1:]*np.cos(angles[:, None, :])
                                  + value[:, :, :1]*np.sin(angles[:, None, :])), axis=-1)
        stages[name+"_rot"] = rotated.reshape(3, -1)
    q = stages["q_rot"].reshape(3, 2, 2).transpose(1, 0, 2)
    k = np.repeat(stages["k_rot"].reshape(3, 1, 2).transpose(1, 0, 2), 2, axis=0)
    v = np.repeat(stages["v"].reshape(3, 1, 2).transpose(1, 0, 2), 2, axis=0)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(2)
    stages["scores"] = scores
    masked = np.where(np.triu(np.ones((3, 3), dtype=bool), 1), -np.inf, scores)
    exp = np.exp(masked - masked.max(axis=-1, keepdims=True))
    probabilities = exp / exp.sum(axis=-1, keepdims=True)
    stages["probabilities"] = probabilities
    heads = (probabilities @ v).transpose(1, 0, 2)
    stages["head_outputs"] = heads
    stages["concat"] = heads.reshape(3, 4)
    attention = stages["concat"] @ arrays[P+"self_attn.o_proj.weight"].T
    if P+"self_attn.o_proj.bias" in arrays:
        attention += arrays[P+"self_attn.o_proj.bias"]
    stages["attention_output"] = attention
    residual = inputs + attention
    stages["post_attention"] = residual
    den2 = np.sqrt(np.mean(residual**2, axis=-1, keepdims=True) + config["rms_norm_eps"])
    stages["post_attention_rms_denominator"] = den2
    norm2 = residual / den2 * arrays[P+"post_attention_layernorm.weight"]
    stages["post_attention_norm"] = norm2
    gate = norm2 @ arrays[P+"mlp.gate_proj.weight"].T
    up = norm2 @ arrays[P+"mlp.up_proj.weight"].T
    stages["gate"], stages["up"] = gate, up
    stages["swiglu"] = gate / (1 + np.exp(-gate)) * up
    stages["down"] = stages["swiglu"] @ arrays[P+"mlp.down_proj.weight"].T
    stages["output"] = residual + stages["down"]
    return stages


@pytest.mark.parametrize("biases", [True, False])
def test_all_decoder_stages_match_numpy_from_archived_sql_only(tmp_path, biases):
    source, db, arrays, inputs, config, config_bytes = fixture(tmp_path, biases=biases)
    source.rename(tmp_path / "hidden-source")
    before = db.read_bytes()
    positions = [0, 2, 7]
    result = run_decoder_block(db, "block", inputs, position_ids=positions)
    expected = reference(arrays, inputs, config, positions)
    assert result["stages"].keys() == expected.keys()
    for stage, values in expected.items():
        np.testing.assert_allclose(result["stages"][stage], values, rtol=1e-10, atol=1e-12)
    assert result["config_sha256"] == hashlib.sha256(config_bytes).hexdigest()
    assert result["output"] == result["stages"]["output"]
    assert db.read_bytes() == before


def test_decoder_is_causal_and_defaults_positions(tmp_path):
    _, db, _, inputs, _, _ = fixture(tmp_path)
    first = run_decoder_block(db, "block", inputs)
    inputs[-1] += 10
    second = run_decoder_block(db, "block", inputs)
    np.testing.assert_allclose(first["output"][:2], second["output"][:2], rtol=0, atol=0)
    assert first["position_ids"] == [0, 1, 2]


def test_complete_decoder_script_replays_all_stage_rows(tmp_path):
    _, db, _, inputs, _, _ = fixture(tmp_path)
    result = run_decoder_block(db, "block", inputs)
    replayed = {}
    before = db.read_bytes()
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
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
    assert db.read_bytes() == before


@pytest.mark.parametrize("changes", [
    {"model_type": "qwen3"}, {"hidden_act": "gelu"}, {"rope_scaling": {"type": "dynamic"}},
    {"use_sliding_window": True}, {"rms_norm_eps": 0}, {"rms_norm_eps": float("nan")},
    {"num_attention_heads": 3}, {"num_key_value_heads": 3}, {"intermediate_size": False},
    {"layer_types": 1}, {"head_dim": True}, {"rms_norm_eps": 10**1000}, {"rope_theta": 10**1000},
])
def test_unsupported_decoder_configs_fail(tmp_path, changes):
    _, db, _, inputs, _, _ = fixture(tmp_path, changes)
    with pytest.raises(ValueError):
        run_decoder_block(db, "block", inputs)


def test_config_integrity_is_checked(tmp_path):
    _, db, _, inputs, _, _ = fixture(tmp_path)
    with sqlite3.connect(db) as con:
        con.execute("UPDATE checkpoint_assets SET sha256='bad' WHERE file_name='config.json'")
    with pytest.raises(ValueError, match="config.json hash"):
        run_decoder_block(db, "block", inputs)


def test_decoder_input_width_and_norm_cache_are_checked(tmp_path):
    _, db, _, inputs, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="input width"):
        run_decoder_block(db, "block", inputs[:, :-1])
    with sqlite3.connect(db) as con:
        con.execute("""UPDATE checkpoint_weights SET value=99
            WHERE tensor_name=? AND element_index=0""", (P+"input_layernorm.weight",))
    with pytest.raises(ValueError, match="canonical bits"):
        run_decoder_block(db, "block", inputs)


@pytest.mark.parametrize("layer", [-1, True, 1])
def test_invalid_decoder_layer_fails(tmp_path, layer):
    _, db, _, inputs, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError):
        run_decoder_block(db, "block", inputs, layer=layer)


def test_nonfinite_norm_intermediate_fails(tmp_path):
    _, db, _, inputs, _, _ = fixture(tmp_path)
    inputs[0] = 1e308
    with pytest.raises(ValueError):
        run_decoder_block(db, "block", inputs)
