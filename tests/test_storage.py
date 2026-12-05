"""Migration compatibility against a literal v0.1 database, independent of v0.2 DDL."""
import sqlite3

import pytest

from weight_relations.storage import connect_database, fetch_one, upsert


# Original v0.1 DDL, copied from the repository at 52460c5. Keeping it literal
# prevents changes to the current schema from silently weakening this fixture.
LEGACY_DDL = """
CREATE TABLE IF NOT EXISTS models (
 model_id VARCHAR PRIMARY KEY, architecture VARCHAR NOT NULL,
 hidden_size INTEGER, query_heads INTEGER, kv_heads INTEGER, head_dim INTEGER,
 layers INTEGER, config_sha256 VARCHAR NOT NULL, checkpoint_sha256 VARCHAR,
 schema_version VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS tensors (
 model_id VARCHAR, name VARCHAR, shard VARCHAR, dtype VARCHAR, shape_json VARCHAR,
 n_elements BIGINT, PRIMARY KEY(model_id, name)
);
CREATE TABLE IF NOT EXISTS operator_pairs (
 model_id VARCHAR, layer INTEGER, kind VARCHAR, query_head INTEGER,
 kv_head INTEGER, left_tensor VARCHAR, left_slice VARCHAR,
 right_tensor VARCHAR, right_slice VARCHAR, product VARCHAR,
 middle_dim INTEGER, gauge_rule VARCHAR, assumptions_json VARCHAR,
 ir_version VARCHAR,
 PRIMARY KEY(model_id, layer, kind, query_head)
);
CREATE TABLE IF NOT EXISTS circuits (
 model_id VARCHAR, layer INTEGER, kind VARCHAR, query_head INTEGER,
 kv_head INTEGER, rank INTEGER, rank_tolerance DOUBLE,
 spectral_norm DOUBLE, frobenius_norm DOUBLE, nuclear_norm DOUBLE,
 stable_rank DOUBLE, effective_rank DOUBLE, singular_values_json VARCHAR,
 scope VARCHAR NOT NULL, verification_status VARCHAR NOT NULL,
 PRIMARY KEY(model_id, layer, kind, query_head)
);
CREATE TABLE IF NOT EXISTS weight_rows (
 model_id VARCHAR, tensor_name VARCHAR, row_index INTEGER, values_json VARCHAR,
 scope VARCHAR NOT NULL, PRIMARY KEY(model_id, tensor_name, row_index)
);
CREATE TABLE IF NOT EXISTS neurons (
 model_id VARCHAR, layer INTEGER, neuron INTEGER,
 gate_in_norm DOUBLE, up_in_norm DOUBLE, down_out_norm DOUBLE,
 gate_up_cosine DOUBLE, scope VARCHAR NOT NULL,
 PRIMARY KEY(model_id, layer, neuron)
);
"""

LEGACY_ROWS = {
    "models": [("legacy", "qwen2", 8, 4, 2, 4, 1, "config-hash", "checkpoint-hash", "0.1")],
    "tensors": [("legacy", "q.weight", "shard.safetensors", "BF16", "[16, 8]", 128)],
    "operator_pairs": [
        ("legacy", 0, "qk", 0, 0, "q.weight", "[0:4,:].T", "k.weight", "[0:4,:]",
         "Q^T K", 4, "legacy GL(r) QK rule", '["biases ignored", "pre-RoPE"]', "0.1"),
        ("legacy", 0, "ov", 0, 0, "o.weight", "[:,0:4]", "v.weight", "[0:4,:]",
         "O V", 4, "legacy GL(r) OV rule", '["weight only"]', "0.1"),
    ],
    "circuits": [
        ("legacy", 0, "qk", 0, 0, 1, 1.25e-12, 3.25, 4.5, 5.75, 1.125, 1.625,
         "[3.25, 1.5, 0.0, 0.0]", "weight_only_local_product", "numerical_evidence_only"),
        ("legacy", 0, "ov", 0, 0, 2, 2.5e-12, 6.5, 7.25, 8.75, 2.125, 2.625,
         "[6.5, 2.25, 0.0, 0.0]", "legacy_ov_scope", "legacy_verification_status"),
    ],
    "weight_rows": [
        ("legacy", "q.weight", 0, "[-0.0, 0.5, -2.25, 1.1754943508222875e-38]", "raw_weight_row"),
        ("legacy", "q.weight", 1, "[1.0, -1.0, 3.5, 4.75]", "raw_weight_row"),
    ],
    "neurons": [
        ("legacy", 0, 0, 0.0, 1.25, 2.5, -0.75, "basis_dependent_neuron_features"),
        ("legacy", 0, 1, 3.75, 4.5, 5.125, 0.625, "legacy_neuron_scope"),
    ],
}


def _open_direct(path):
    if path.suffix == ".duckdb":
        duckdb = pytest.importorskip("duckdb")
        return duckdb.connect(str(path))
    return sqlite3.connect(path)


def _columns(db, table):
    return tuple(column[0] for column in db.execute(f"SELECT * FROM {table} LIMIT 0").description)


def _rows(db, table, columns):
    selected = ", ".join(columns)
    return sorted(db.execute(f"SELECT {selected} FROM {table}").fetchall(), key=repr)


def _table_names(db):
    if isinstance(db, sqlite3.Connection):
        query = "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    else:
        query = "SELECT table_name FROM information_schema.tables WHERE table_schema='main' ORDER BY table_name"
    return [row[0] for row in db.execute(query).fetchall()]


def _snapshot(db):
    return {table: (_columns(db, table), _rows(db, table, _columns(db, table)))
            for table in _table_names(db)}


@pytest.fixture(params=[".sqlite", ".duckdb"], ids=["sqlite", "duckdb"])
def legacy_database(tmp_path, request):
    path = tmp_path / ("legacy" + request.param)
    db = _open_direct(path)
    try:
        db.execute("BEGIN TRANSACTION")
        for statement in LEGACY_DDL.split(";"):
            if statement.strip():
                db.execute(statement)
        for table, rows in LEGACY_ROWS.items():
            placeholders = ", ".join("?" for _ in rows[0])
            db.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
        db.execute("COMMIT")
        before = _snapshot(db)
    finally:
        db.close()
    return path, before


def _assert_original_values(db, before):
    for table, (columns, rows) in before.items():
        assert _rows(db, table, columns) == rows, table


def test_v01_migration_preserves_values_and_scopes_and_is_idempotent(legacy_database):
    path, before = legacy_database
    db = connect_database(path)
    try:
        _assert_original_values(db, before)
        for table in ("operator_pairs", "circuits", "neurons"):
            assert db.execute(f"SELECT DISTINCT normalization FROM {table}").fetchall() == [("unfolded",)]
        assert db.execute("SELECT kind, normalization_tensor, relative_position FROM operator_pairs ORDER BY kind").fetchall() == [
            ("ov", None, None), ("qk", None, 0),
        ]
        assert db.execute("SELECT kind, rank, structural_rank_bound, relative_position FROM circuits ORDER BY kind").fetchall() == [
            ("ov", 2, 4, None), ("qk", 1, 4, 0),
        ]
        assert db.execute("SELECT count(*) FROM rope_sectors").fetchone() == (0,)
        after = _snapshot(db)
    finally:
        db.close()
    db = connect_database(path)
    try:
        assert _snapshot(db) == after
        _assert_original_values(db, before)
    finally:
        db.close()


def test_folded_rows_coexist_with_migrated_unfolded_measurements(legacy_database):
    path, before = legacy_database
    if path.suffix == ".duckdb":
        pytest.importorskip("pandas")
    db = connect_database(path)
    try:
        for table, selector in [
            ("operator_pairs", "kind='qk'"),
            ("circuits", "kind='qk'"),
            ("neurons", "neuron=0"),
        ]:
            columns = _columns(db, table)
            original = fetch_one(db, f"SELECT * FROM {table} WHERE {selector}")
            folded = dict(zip(columns, original))
            folded["normalization"] = "folded"
            if table == "operator_pairs":
                folded["normalization_tensor"] = "model.layers.0.input_layernorm.weight"
                folded["gauge_rule"] = "RoPE commutant, common per KV group"
                folded["ir_version"] = "0.2"
            elif table == "circuits":
                folded["effective_rank"] = 1.875
                folded["scope"] = "folded_weight_only_local_product"
            else:
                folded["gate_in_norm"] = 1.5
                folded["scope"] = "folded_basis_dependent_neuron_features"
            upsert(db, table, columns, [tuple(folded[column] for column in columns)])
            assert db.execute(f"SELECT normalization FROM {table} WHERE {selector} ORDER BY normalization").fetchall() == [
                ("folded",), ("unfolded",),
            ]
            old_columns = before[table][0]
            old_rows = db.execute(f"SELECT {', '.join(old_columns)} FROM {table} WHERE normalization='unfolded'").fetchall()
            assert sorted(old_rows, key=repr) == before[table][1]
        # The raw row table has no normalization dimension and remains literal.
        raw_columns, raw_rows = before["weight_rows"]
        assert _rows(db, "weight_rows", raw_columns) == raw_rows
        db.commit()
    finally:
        db.close()
    db = connect_database(path)
    try:
        assert db.execute("SELECT count(*) FROM circuits WHERE kind='qk'").fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM operator_pairs WHERE kind='qk'").fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM neurons WHERE neuron=0").fetchone() == (2,)
    finally:
        db.close()


def test_failed_migration_rolls_back_prior_table_rebuilds(legacy_database):
    path, _ = legacy_database
    db = _open_direct(path)
    try:
        # operator_pairs rebuilds first; fail during the following circuits
        # rebuild to exercise rollback of earlier data and schema mutations.
        db.execute("CREATE TABLE circuits_v02 (marker VARCHAR)")
        db.execute("INSERT INTO circuits_v02 VALUES ('preexisting table')")
        db.commit()
        before_failure = _snapshot(db)
    finally:
        db.close()
    with pytest.raises(Exception, match="circuits_v02"):
        connect_database(path)
    db = _open_direct(path)
    try:
        assert _snapshot(db) == before_failure
        assert "normalization" not in _columns(db, "operator_pairs")
        assert "rope_sectors" not in _table_names(db)
        db.execute("DROP TABLE circuits_v02")
        db.commit()
    finally:
        db.close()
    # A clean retry can migrate the untouched legacy data successfully.
    db = connect_database(path)
    try:
        assert db.execute("SELECT DISTINCT normalization FROM circuits").fetchall() == [("unfolded",)]
    finally:
        db.close()
