import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_relations.bridge import export_evidence
from weight_relations.pipeline import ingest


def _checkpoint(path):
    path.mkdir()
    config = {"model_type": "qwen2", "hidden_size": 8,
              "num_attention_heads": 4, "num_key_value_heads": 2,
              "num_hidden_layers": 1, "intermediate_size": 6,
              "rope_theta": 10000.0}
    (path / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(23)
    prefix = "model.layers.0."
    shapes = {"self_attn.q_proj.weight": (8, 8),
              "self_attn.k_proj.weight": (4, 8),
              "self_attn.v_proj.weight": (4, 8),
              "self_attn.o_proj.weight": (8, 8)}
    tensors = {prefix + name: rng.normal(size=shape).astype("float32")
               for name, shape in shapes.items()}
    tensors[prefix + "input_layernorm.weight"] = np.array(
        [0.25, -0.5, 1., 1.5, 0.75, 0., 2., 0.125], dtype="float32")
    tensors[prefix + "post_attention_layernorm.weight"] = np.array(
        [1., 0.75, 0.25, -0.5, 2., 0., 1.5, 0.125], dtype="float32")
    save_file(tensors, str(path / "model.safetensors"))
    return tensors


@pytest.fixture
def exported_modes(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    tensors = _checkpoint(checkpoint)
    db = tmp_path / "evidence.sqlite"
    for normalization in ("folded", "unfolded"):
        ingest(checkpoint, db, "toy", include_neurons=False,
               normalization=normalization)
    before = db.read_bytes()
    output = tmp_path / "evidence.jsonl"
    assert export_evidence(db, output, "toy") == 16
    assert db.read_bytes() == before
    records = [json.loads(line) for line in output.read_text().splitlines()]
    return db, records, tensors


def test_evidence_keeps_normalizations_and_sector_sources_separate(exported_modes):
    _, records, tensors = exported_modes
    expected_keys = {(kind, head, norm) for kind in ("qk", "ov")
                     for head in range(4) for norm in ("folded", "unfolded")}
    assert {(r["subject"]["circuit"], r["subject"]["query_head"], r["normalization"])
            for r in records} == expected_keys
    assert len(records) == len(expected_keys)
    prefix = "model.layers.0."
    gamma_name = prefix + "input_layernorm.weight"
    for record in records:
        kind = record["subject"]["circuit"]
        head = record["subject"]["query_head"]
        kv = head // 2
        folded = record["normalization"] == "folded"
        gamma = tensors[gamma_name].astype("float64") if folded else np.ones(8)
        q = tensors[prefix + "self_attn.q_proj.weight"][2*head:2*(head+1)].astype("float64") * gamma
        k = tensors[prefix + "self_attn.k_proj.weight"][2*kv:2*(kv+1)].astype("float64") * gamma
        v = tensors[prefix + "self_attn.v_proj.weight"][2*kv:2*(kv+1)].astype("float64") * gamma
        o = tensors[prefix + "self_attn.o_proj.weight"][:, 2*head:2*(head+1)].astype("float64")
        operator = q.T @ k if kind == "qk" else o @ v
        values = np.linalg.svd(operator, compute_uv=False)[:2]
        measurement = record["measurement"]
        np.testing.assert_allclose(measurement["singular_values"], values, rtol=1e-12, atol=1e-12)
        assert measurement["structural_rank_bound"] == 2
        assert measurement["rank_tolerance"] == pytest.approx(8 * np.finfo(np.float64).eps * values[0])
        assert measurement["stable_rank"] == pytest.approx(np.sum(values**2) / values[0]**2)
        assert record["subject"]["kv_head"] == kv
        assert record["normalization_tensor"] == (gamma_name if folded else None)
        assert ("diag(gamma)" in record["operator"]) == folded
        for field in ("normalization", "normalization_tensor", "relative_position", "ir_version"):
            assert record["operator_ir"][field] == record[field]
        assert record["ir_version"] == "operator_ir_v2"
        assert record["verification_status"] == "numerical_only"
        assert record["formal_status"] == "not_submitted_to_lean"
        if kind == "qk":
            assert record["scope"] == "weight_only_rope_delta0"
            assert record["relative_position"] == 0
            assert record["gauge_contract"] == "rope_qk_commutant_v2"
            assert len(record["rope_sectors"]) == 1
            sector = record["rope_sectors"][0]
            assert sector["plane_index"] == 0
            assert sector["frequency"] == 1.0
            for component, middle in (("cosine", np.eye(2)),
                                      ("sine", np.array([[0., -1.], [1., 0.]]))):
                expected = np.linalg.svd(q.T @ middle @ k, compute_uv=False)[:2]
                np.testing.assert_allclose(sector[component]["singular_values"], expected, rtol=1e-12, atol=1e-12)
        else:
            assert record["scope"] == "weight_only_ov"
            assert record["relative_position"] is None
            assert record["gauge_contract"] == "paired_head_factorization_product_v2"


def _validate_schema(records):
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = Path(__file__).resolve().parents[1] / "schema" / "evidence.schema.json"
    schema = json.loads(schema_path.read_text())
    validator = jsonschema.Draft202012Validator(schema)
    validator.check_schema(schema)
    for record in records:
        validator.validate(record)


def test_current_evidence_matches_schema(exported_modes):
    _validate_schema(exported_modes[1])


def test_unmigrated_v01_export_preserves_database_and_historical_contract(tmp_path):
    db = tmp_path / "legacy?#.sqlite"
    gauge = "Q_h -> A Q_h; K_g -> A^(-T) K_g; A invertible"
    with sqlite3.connect(db) as con:
        con.executescript("""
            CREATE TABLE models (model_id TEXT PRIMARY KEY, architecture TEXT,
              hidden_size INTEGER, head_dim INTEGER, config_sha256 TEXT,
              checkpoint_sha256 TEXT);
            CREATE TABLE circuits (model_id TEXT, layer INTEGER, kind TEXT,
              query_head INTEGER, kv_head INTEGER, rank INTEGER,
              rank_tolerance REAL, spectral_norm REAL, frobenius_norm REAL,
              nuclear_norm REAL, stable_rank REAL, effective_rank REAL,
              singular_values_json TEXT, scope TEXT, verification_status TEXT);
            CREATE TABLE operator_pairs (model_id TEXT, layer INTEGER, kind TEXT,
              query_head INTEGER, kv_head INTEGER, left_tensor TEXT, left_slice TEXT,
              right_tensor TEXT, right_slice TEXT, product TEXT, middle_dim INTEGER,
              gauge_rule TEXT, assumptions_json TEXT, ir_version TEXT);
        """)
        con.execute("INSERT INTO models VALUES (?,?,?,?,?,?)",
                    ("old", "qwen2", 8, 2, "0"*64, "1"*64))
        con.execute("INSERT INTO circuits VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("old", 0, "qk", 0, 0, 2, 1e-14, 3., np.sqrt(10.),
                     4., 10./9., 1.75, "[3.0,1.0]", "weight_only_local_product", "numerical_only"))
        con.execute("INSERT INTO operator_pairs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("old", 0, "qk", 0, 0, "q.weight", "rows[0:2].T",
                     "k.weight", "rows[0:2]", "left @ right", 2, gauge,
                     json.dumps(["RoPE, bias and softmax excluded"]), "operator_ir_v1"))
    before = db.read_bytes()
    output = tmp_path / "old.jsonl"
    assert export_evidence(db, output, "old") == 1
    assert db.read_bytes() == before
    record = json.loads(output.read_text())
    assert record["normalization"] == "unfolded"
    assert record["normalization_tensor"] is None
    assert record["scope"] == "weight_only_local_product"
    assert record["gauge_contract"] == "paired_head_factorization_product_v1"
    assert record["operator_ir"]["paired_factorization_rule"] == gauge
    assert record["ir_version"] == "operator_ir_v1"
    assert record["rope_sectors"] == []
    assert record["measurement"]["structural_rank_bound"] == 2
    assert record["measurement"]["rank"] == 2
    assert record["measurement"]["rank_tolerance"] == 1e-14
    with sqlite3.connect(db) as con:
        assert "normalization" not in {row[1] for row in con.execute("PRAGMA table_info(circuits)")}
    _validate_schema([record])


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_evidence_output_cannot_overwrite_source_database(exported_modes, tmp_path, alias):
    db = exported_modes[0]
    output = db
    if alias != "same":
        output = tmp_path / "alias.sqlite"
        if alias == "symlink":
            output.symlink_to(db)
        else:
            os.link(db, output)
    before = db.read_bytes()
    with pytest.raises(ValueError, match="must differ from the source database"):
        export_evidence(db, output, "toy")
    assert db.read_bytes() == before
