"""Dense reference and coordinate-change checks for persisted measurements."""
import json
import sqlite3

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from weight_relations.checkpoints import SafetensorsCheckpoint
from weight_relations.pipeline import ingest, materialize_rows
from test_pipeline import mock_checkpoint


@pytest.mark.parametrize("normalization", ["folded", "unfolded"])
def test_persisted_operators_match_dense_normalized_reference(tmp_path, normalization):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    db = tmp_path / "measurements.sqlite"
    counts = ingest(cp, db, "toy", max_layers=1, normalization=normalization)
    assert counts["rope_sectors"] == 8
    model = SafetensorsCheckpoint(cp)
    base = "model.layers.0."
    weights = {name: model.tensor(base + "self_attn." + name + "_proj.weight").astype(float)
               for name in ("q", "k", "v", "o")}
    gamma = model.tensor(base + "input_layernorm.weight").astype(float) if normalization == "folded" else np.ones(8)
    with sqlite3.connect(db) as con:
        records = con.execute("SELECT kind,query_head,kv_head,singular_values_json,normalization,relative_position,structural_rank_bound FROM circuits").fetchall()
        for kind, head, kv, sv, norm, delta, bound in records:
            assert norm == normalization
            q = weights["q"][head*2:(head+1)*2] * gamma
            k = weights["k"][kv*2:(kv+1)*2] * gamma
            v = weights["v"][kv*2:(kv+1)*2] * gamma
            o = weights["o"][:, head*2:(head+1)*2]
            dense = q.T @ k if kind == "qk" else o @ v
            expected = np.linalg.svd(dense, compute_uv=False)[:2]
            np.testing.assert_allclose(json.loads(sv), expected, rtol=1e-12, atol=1e-12)
            assert delta == (0 if kind == "qk" else None)
            assert bound == 2
        for head, kv, component, frequency, sv in con.execute("SELECT query_head,kv_head,component,frequency,singular_values_json FROM rope_sectors"):
            q = weights["q"][head*2:(head+1)*2] * gamma
            k = weights["k"][kv*2:(kv+1)*2] * gamma
            j = np.array([[0., -1.], [1., 0.]])
            dense = q.T @ (k if component == "cosine" else j @ k)
            np.testing.assert_allclose(json.loads(sv), np.linalg.svd(dense, compute_uv=False)[:2], rtol=1e-12, atol=1e-12)
            assert frequency == 1.
        mlp_gamma = model.tensor(base + "post_attention_layernorm.weight").astype(float) if normalization == "folded" else np.ones(8)
        gate = model.tensor(base + "mlp.gate_proj.weight").astype(float) * mlp_gamma
        measured = con.execute("SELECT gate_in_norm FROM neurons ORDER BY neuron").fetchall()
        np.testing.assert_allclose(np.array(measured).ravel(), np.linalg.norm(gate, axis=1), rtol=1e-12)


def test_folded_spectra_preserved_by_consistent_orthogonal_residual_change(tmp_path):
    cp = mock_checkpoint(tmp_path / "original")
    original = load_file(str(cp / "model.safetensors"))
    rng = np.random.default_rng(91)
    u, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    # Nonzero, anisotropic learned scales let both checkpoints use the same
    # explicit diagonal norm parameters after transforming the reading weights.
    attn_gamma = np.array([.3, -.4, .7, 1., 2., -.8, .5, 3.], dtype="float32")
    mlp_gamma = np.array([1., .5, -.2, 2., -.6, .9, 3., .1], dtype="float32")
    transformed = {}
    for layer in range(2):
        base = f"model.layers.{layer}."
        original[base + "input_layernorm.weight"] = attn_gamma
        original[base + "post_attention_layernorm.weight"] = mlp_gamma
    for name, value in original.items():
        if any(f"self_attn.{p}_proj.weight" in name for p in ("q", "k", "v")):
            transformed[name] = ((value.astype(float) * attn_gamma) @ u.T / attn_gamma).astype("float32")
        elif any(f"mlp.{p}_proj.weight" in name for p in ("gate", "up")):
            transformed[name] = ((value.astype(float) * mlp_gamma) @ u.T / mlp_gamma).astype("float32")
        elif "self_attn.o_proj.weight" in name or "mlp.down_proj.weight" in name:
            transformed[name] = (u @ value).astype("float32")
        else:
            transformed[name] = value.copy()
    save_file(original, str(cp / "model.safetensors"))
    rotated = tmp_path / "rotated"
    rotated.mkdir()
    (rotated / "config.json").write_bytes((cp / "config.json").read_bytes())
    save_file(transformed, str(rotated / "model.safetensors"))
    db = tmp_path / "orthogonal.sqlite"
    for model_id, checkpoint in (("original", cp), ("rotated", rotated)):
        for norm in ("folded", "unfolded"):
            ingest(checkpoint, db, model_id, normalization=norm)
    with sqlite3.connect(db) as con:
        def spectra(model_id, normalization, table):
            order = "layer,kind,query_head" if table == "circuits" else "layer,query_head,plane_index,component"
            return np.array([json.loads(row[0]) for row in con.execute(
                f"SELECT singular_values_json FROM {table} WHERE model_id=? AND normalization=? ORDER BY {order}",
                (model_id, normalization))])
        for table in ("circuits", "rope_sectors"):
            np.testing.assert_allclose(spectra("original", "folded", table), spectra("rotated", "folded", table), rtol=2e-6, atol=2e-6)
            assert not np.allclose(spectra("original", "unfolded", table), spectra("rotated", "unfolded", table), rtol=1e-3, atol=1e-3)
        assert con.execute("SELECT count(*) FROM circuits").fetchone()[0] == 64
        assert con.execute("SELECT count(*) FROM operator_pairs").fetchone()[0] == 64


def test_missing_or_invalid_norm_requires_explicit_unfolded_mode(tmp_path):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    path = str(cp / "model.safetensors")
    weights = load_file(path)
    del weights["model.layers.0.input_layernorm.weight"]
    save_file(weights, path)
    with pytest.raises(ValueError, match="folded normalization requires.*unfolded"):
        ingest(cp, tmp_path / "folded.sqlite", "toy")
    assert ingest(cp, tmp_path / "unfolded.sqlite", "toy", normalization="unfolded")["circuits"] == 16


def test_reingestion_does_not_drop_fingerprint_or_other_normalization(tmp_path):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    db = tmp_path / "provenance.sqlite"
    ingest(cp, db, "toy", max_layers=1)
    with sqlite3.connect(db) as con:
        fingerprint = con.execute("SELECT checkpoint_sha256 FROM models").fetchone()[0]
    ingest(cp, db, "toy", max_layers=1, normalization="unfolded", hash_shards=False)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT checkpoint_sha256 FROM models").fetchone()[0] == fingerprint
        assert con.execute("SELECT normalization,count(*) FROM circuits GROUP BY normalization ORDER BY normalization").fetchall() == [("folded", 8), ("unfolded", 8)]
    weights = load_file(str(cp / "model.safetensors"))
    weights["model.layers.0.self_attn.q_proj.weight"][0, 0] += 1
    save_file(weights, str(cp / "model.safetensors"))
    with pytest.raises(ValueError, match="different checkpoint"):
        ingest(cp, db, "toy", max_layers=1, hash_shards=False)


@pytest.mark.parametrize("hash_shards", [False, True])
def test_cannot_promote_or_append_to_unhashed_measurements(tmp_path, hash_shards):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    db = tmp_path / "unhashed.sqlite"
    ingest(cp, db, "toy", max_layers=1, normalization="unfolded", hash_shards=False)
    with pytest.raises(ValueError, match="unhashed measurements.*new model_id"):
        ingest(cp, db, "toy", max_layers=1, normalization="folded", hash_shards=hash_shards)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT checkpoint_sha256 FROM models").fetchone()[0] is None
        assert con.execute("SELECT DISTINCT normalization FROM circuits").fetchall() == [("unfolded",)]


def test_failed_layer_does_not_leave_partial_measurements(tmp_path):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    path = str(cp / "model.safetensors")
    weights = load_file(path)
    del weights["model.layers.0.post_attention_layernorm.weight"]
    save_file(weights, path)
    db = tmp_path / "failure.sqlite"
    with pytest.raises(ValueError, match="post_attention_layernorm"):
        ingest(cp, db, "toy")
    with sqlite3.connect(db) as con:
        for table in ("circuits", "operator_pairs", "rope_sectors", "neurons"):
            assert con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_unhashed_catalog_can_be_replaced_but_cannot_receive_raw_rows(tmp_path):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    path = str(cp / "model.safetensors")
    weights = load_file(path)
    weights["obsolete.weight"] = np.ones((1, 1), dtype="float32")
    save_file(weights, path)
    db = tmp_path / "catalog.sqlite"
    ingest(cp, db, "toy", max_layers=0, hash_shards=False)
    with pytest.raises(ValueError, match="raw rows require a hashed checkpoint"):
        materialize_rows(cp, db, "toy", "model.layers.0.self_attn.q_proj.weight")
    del weights["obsolete.weight"]
    save_file(weights, path)
    ingest(cp, db, "toy", max_layers=1)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(*) FROM tensors WHERE name='obsolete.weight'").fetchone()[0] == 0
        assert con.execute("SELECT checkpoint_sha256 FROM models").fetchone()[0] is not None
