"""Portable scalar checkpoints and derived measurements.

v0.1 measurements migrate explicitly as unfolded. Their historical scopes
and operator contracts are preserved, rather than retroactively strengthened.
"""
from pathlib import Path
import sqlite3

TABLES = {
    "checkpoint_models": """model_id VARCHAR PRIMARY KEY,
 format_version VARCHAR NOT NULL, manifest_sha256 VARCHAR NOT NULL""",
    "checkpoint_files": """model_id VARCHAR, file_name VARCHAR,
 header_bytes BLOB NOT NULL, nbytes BIGINT NOT NULL, sha256 VARCHAR NOT NULL,
 PRIMARY KEY(model_id, file_name)""",
    "checkpoint_tensors": """model_id VARCHAR, tensor_name VARCHAR,
 file_name VARCHAR NOT NULL, dtype VARCHAR NOT NULL, shape_json VARCHAR NOT NULL,
 n_elements BIGINT NOT NULL, itemsize INTEGER NOT NULL, data_offset BIGINT NOT NULL,
 nbytes BIGINT NOT NULL, sha256 VARCHAR NOT NULL,
 PRIMARY KEY(model_id, tensor_name)""",
    "checkpoint_weights": """model_id VARCHAR, tensor_name VARCHAR,
 element_index BIGINT, value_bits BLOB NOT NULL, value DOUBLE,
 PRIMARY KEY(model_id, tensor_name, element_index)""",
    "checkpoint_assets": """model_id VARCHAR, file_name VARCHAR,
 contents BLOB NOT NULL, sha256 VARCHAR NOT NULL,
 PRIMARY KEY(model_id, file_name)""",
    "models": """model_id VARCHAR PRIMARY KEY, architecture VARCHAR NOT NULL,
 hidden_size INTEGER, query_heads INTEGER, kv_heads INTEGER, head_dim INTEGER,
 layers INTEGER, config_sha256 VARCHAR NOT NULL, checkpoint_sha256 VARCHAR,
 schema_version VARCHAR NOT NULL""",
    "tensors": """model_id VARCHAR, name VARCHAR, shard VARCHAR, dtype VARCHAR,
 shape_json VARCHAR, n_elements BIGINT, PRIMARY KEY(model_id, name)""",
    "operator_pairs": """model_id VARCHAR, layer INTEGER, kind VARCHAR,
 query_head INTEGER, kv_head INTEGER, left_tensor VARCHAR, left_slice VARCHAR,
 right_tensor VARCHAR, right_slice VARCHAR, product VARCHAR, middle_dim INTEGER,
 gauge_rule VARCHAR, assumptions_json VARCHAR, ir_version VARCHAR,
 normalization VARCHAR NOT NULL, normalization_tensor VARCHAR,
 relative_position INTEGER,
 PRIMARY KEY(model_id, layer, kind, query_head, normalization)""",
    "circuits": """model_id VARCHAR, layer INTEGER, kind VARCHAR,
 query_head INTEGER, kv_head INTEGER, rank INTEGER, rank_tolerance DOUBLE,
 spectral_norm DOUBLE, frobenius_norm DOUBLE, nuclear_norm DOUBLE,
 stable_rank DOUBLE, effective_rank DOUBLE, singular_values_json VARCHAR,
 scope VARCHAR NOT NULL, verification_status VARCHAR NOT NULL,
 normalization VARCHAR NOT NULL, structural_rank_bound INTEGER,
 relative_position INTEGER,
 PRIMARY KEY(model_id, layer, kind, query_head, normalization)""",
    "weight_rows": """model_id VARCHAR, tensor_name VARCHAR, row_index INTEGER,
 values_json VARCHAR, scope VARCHAR NOT NULL,
 PRIMARY KEY(model_id, tensor_name, row_index)""",
    "neurons": """model_id VARCHAR, layer INTEGER, neuron INTEGER,
 gate_in_norm DOUBLE, up_in_norm DOUBLE, down_out_norm DOUBLE,
 gate_up_cosine DOUBLE, scope VARCHAR NOT NULL, normalization VARCHAR NOT NULL,
 PRIMARY KEY(model_id, layer, neuron, normalization)""",
    "rope_sectors": """model_id VARCHAR, layer INTEGER, query_head INTEGER,
 kv_head INTEGER, normalization VARCHAR NOT NULL, plane_index INTEGER,
 component VARCHAR, frequency DOUBLE, rank INTEGER, rank_tolerance DOUBLE,
 structural_rank_bound INTEGER, spectral_norm DOUBLE, frobenius_norm DOUBLE,
 nuclear_norm DOUBLE, stable_rank DOUBLE, effective_rank DOUBLE,
 singular_values_json VARCHAR, scope VARCHAR NOT NULL,
 verification_status VARCHAR NOT NULL,
 PRIMARY KEY(model_id, layer, query_head, normalization, plane_index, component)""",
    "qk_norm_planes": """model_id VARCHAR, layer INTEGER, plane_index INTEGER,
 frequency DOUBLE, q_gain_first DOUBLE, q_gain_second DOUBLE,
 k_gain_first DOUBLE, k_gain_second DOUBLE, q_relative_gap DOUBLE,
 k_relative_gap DOUBLE, q_pair_symmetric INTEGER, k_pair_symmetric INTEGER,
 gauge VARCHAR NOT NULL, formal_reference VARCHAR, scope VARCHAR NOT NULL,
 verification_status VARCHAR NOT NULL,
 PRIMARY KEY(model_id, layer, plane_index)""",
}

DDL = ";\n".join(f"CREATE TABLE IF NOT EXISTS {name} ({fields})"
                  for name, fields in TABLES.items()) + ";"


def _columns(db, table):
    return [item[0] for item in db.execute(f"SELECT * FROM {table} LIMIT 0").description]


def _initialize(db):
    db.execute("BEGIN TRANSACTION")
    try:
        for table, fields in TABLES.items():
            db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({fields})")
        for table in ("operator_pairs", "circuits", "neurons"):
            columns = _columns(db, table)
            if "normalization" in columns:
                continue
            # Only v0.1 has no normalization column. Rebuild to extend the PK.
            replacement = f"{table}_v02"
            db.execute(f"CREATE TABLE {replacement} ({TABLES[table]})")
            extras = {"normalization": "'unfolded'"}
            if table == "circuits":
                extras["structural_rank_bound"] = (
                    "(SELECT head_dim FROM models WHERE models.model_id=circuits.model_id)")
                extras["relative_position"] = "CASE WHEN kind='qk' THEN 0 ELSE NULL END"
            elif table == "operator_pairs":
                extras["normalization_tensor"] = "NULL"
                extras["relative_position"] = "CASE WHEN kind='qk' THEN 0 ELSE NULL END"
            dest = ", ".join(columns + list(extras))
            source = ", ".join(columns + list(extras.values()))
            db.execute(f"INSERT INTO {replacement} ({dest}) SELECT {source} FROM {table}")
            db.execute(f"DROP TABLE {table}")
            db.execute(f"ALTER TABLE {replacement} RENAME TO {table}")
        db.execute("COMMIT")
    except Exception:
        db.execute("ROLLBACK")
        raise


def fetch_one(db, sql: str, params=()):
    """The first row of a query, or None, reading the whole result.

    DuckDB 2 keeps a partly read result open on its connection and refuses any other statement until the result is
    drained, so a bare ``execute(...).fetchone()`` followed by more work fails there. SQLite is unaffected.
    """
    rows = db.execute(sql, params).fetchall()
    return rows[0] if rows else None


def connect_database(path: str | Path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".duckdb":
        try:
            import duckdb  # type: ignore
        except ImportError as exc:
            raise RuntimeError("DuckDB backend requires pip install -e '.[duckdb]'") from exc
        db = duckdb.connect(str(p))
    elif p.suffix in {".sqlite", ".db"}:
        db = sqlite3.connect(p)
    else:
        raise ValueError("database filename must end in .sqlite, .db, or .duckdb")
    try:
        _initialize(db)
    except Exception:
        db.close()
        raise
    return db


def upsert(db, table: str, columns: tuple[str, ...], rows):
    if table not in TABLES or not all(c.isidentifier() for c in columns):
        raise ValueError("invalid table or field")
    cols = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)
    sql = f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({placeholders})"
    if db.__class__.__module__.startswith(('_duckdb', 'duckdb')):
        import pandas as pd  # installed with the duckdb extra
        frame = pd.DataFrame.from_records(list(rows), columns=columns)
        if frame.empty:
            return
        db.register("_wr_batch", frame)
        try:
            db.execute(f"INSERT OR REPLACE INTO {table} ({cols}) SELECT {cols} FROM _wr_batch")
        finally:
            db.unregister("_wr_batch")
    else:
        db.executemany(sql, rows)


def export_parquet(db, directory: str | Path):
    """DuckDB connection only; one parquet file per table."""
    if not db.__class__.__module__.startswith(("_duckdb", "duckdb")):
        raise ValueError("Parquet export requires .duckdb backend")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        dest = str(out / f"{table}.parquet").replace("'", "''")
        db.execute(f"COPY {table} TO '{dest}' (FORMAT PARQUET)")
