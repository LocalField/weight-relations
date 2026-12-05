import json
from pathlib import Path
import sqlite3
import numpy as np
import pytest
from safetensors.numpy import save_file
from weight_relations.pipeline import ingest, materialize_rows
from weight_relations.bridge import export_evidence
from weight_relations.checkpoints import SafetensorsCheckpoint


def mock_checkpoint(path: Path):
    path.mkdir()
    cfg = {"model_type": "qwen2", "hidden_size": 8,
           "num_attention_heads": 4, "num_key_value_heads": 2,
           "num_hidden_layers": 2, "intermediate_size": 5}
    (path / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(4)
    weights = {}
    for l in range(2):
        prefix = f"model.layers.{l}."
        weights[prefix + "input_layernorm.weight"] = np.array([0., -0.25, 0.5, 1., 2., -1.5, 0.1, 3.], dtype="float32")
        weights[prefix + "post_attention_layernorm.weight"] = np.array([0.1, 0., -0.5, 1., 2., 0.7, -1., 3.], dtype="float32")
        for proj, shape in {"q_proj": (8, 8), "k_proj": (4, 8),
                            "v_proj": (4, 8), "o_proj": (8, 8)}.items():
            weights[prefix + f"self_attn.{proj}.weight"] = rng.normal(size=shape).astype("float32")
        for proj, shape in {"gate_proj": (5, 8), "up_proj": (5, 8),
                            "down_proj": (8, 5)}.items():
            weights[prefix + f"mlp.{proj}.weight"] = rng.normal(size=shape).astype("float32")
    save_file(weights, str(path / "model.safetensors"))
    return path


def test_ingest_full_pipeline_and_export(tmp_path):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    db = tmp_path / "test.sqlite"
    counts = ingest(cp, db, "toy-qwen", max_layers=2)
    assert counts == {"layers": 2, "circuits": 16, "neurons": 10, "tensors": 18, "rope_sectors": 16}
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT kind, count(*) FROM circuits GROUP BY kind ORDER BY kind").fetchall()
        assert rows == [("ov", 8), ("qk", 8)]
        assert con.execute("SELECT count(*) FROM neurons").fetchone()[0] == 10
        assert con.execute("SELECT count(*) FROM operator_pairs").fetchone()[0] == 16
        assert con.execute("SELECT min(rank), max(rank) FROM circuits").fetchone() == (2, 2)
    outfile = tmp_path / "out.jsonl"
    assert export_evidence(db, outfile, "toy-qwen") == 16
    records = [json.loads(line) for line in outfile.read_text().splitlines()]
    assert all(r["formal_status"] == "not_submitted_to_lean" for r in records)
    assert {r["scope"] for r in records} == {"weight_only_rope_delta0", "weight_only_ov"}
    assert all(r["normalization"] == "folded" for r in records)
    assert all("paired_factorization_rule" in r["operator_ir"] for r in records)


def test_checkpoint_index_sharded(tmp_path):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    checkpoint = SafetensorsCheckpoint(cp)
    tensor = "model.layers.0.self_attn.q_proj.weight"
    assert checkpoint.tensor(tensor).shape == (8, 8)
    assert any(r[0] == tensor and r[2] == "F32" for r in checkpoint.describe())
    # Exercise index-based discovery without requiring a real sharded model.
    mapping = {name: "model.safetensors" for name in checkpoint.files}
    (cp / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    assert SafetensorsCheckpoint(cp).tensor(tensor).shape == (8, 8)


def test_queryable_raw_weight_rows(tmp_path):
    cp = mock_checkpoint(tmp_path / "checkpoint")
    db = tmp_path / "t.sqlite"
    ingest(cp, db, "toy", max_layers=0)
    name = "model.layers.0.self_attn.q_proj.weight"
    assert materialize_rows(cp, db, "toy", name, max_rows=3) == 3
    with sqlite3.connect(db) as con:
        result = con.execute("SELECT json_extract(values_json, '$[0]') FROM weight_rows WHERE row_index=0").fetchone()[0]
        first = SafetensorsCheckpoint(cp).tensor(name)[0, 0]
        assert result == float(first)


def test_duckdb_backend_when_available(tmp_path):
    pytest.importorskip("duckdb")
    cp = mock_checkpoint(tmp_path / "checkpoint")
    db = tmp_path / "toy.duckdb"
    result = ingest(cp, db, "toy", max_layers=1)
    assert result["circuits"] == 8
    assert materialize_rows(cp, db, "toy", "model.layers.0.self_attn.q_proj.weight", 2) == 2
    from weight_relations.storage import connect_database, export_parquet
    con = connect_database(db)
    try:
        assert con.execute("SELECT count(*) FROM operator_pairs").fetchone()[0] == 8
        export_parquet(con, tmp_path / "parquet")
    finally:
        con.close()
    assert (tmp_path / "parquet" / "circuits.parquet").is_file()
