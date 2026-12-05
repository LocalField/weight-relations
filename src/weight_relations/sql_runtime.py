"""Shared read-only archive validation and scalar math for tiny SQL references."""
import math
from pathlib import Path
import sqlite3

from .execution import _inputs, _name, _script_statement, _tensor
from .roundtrip import FORMAT_VERSION


SQL_FUNCTIONS = ("wr_exp", "wr_sqrt", "wr_sin", "wr_cos", "wr_pow")


def register_math(connection):
    """Install only scalar math, including on a fresh SQL replay connection.

    These functions never perform a matrix operation or reduction. Nonfinite
    arguments/results fail rather than allowing SQL to conceal an overflow.
    """
    def checked(function):
        def call(*values):
            if any(value is None or not math.isfinite(value) for value in values):
                raise ValueError("nonfinite scalar math argument")
            result = function(*values)
            if not math.isfinite(result):
                raise ValueError("nonfinite scalar math result")
            return result
        return call

    for name, arity, function in (("wr_exp", 1, math.exp), ("wr_sqrt", 1, math.sqrt),
                                  ("wr_sin", 1, math.sin), ("wr_cos", 1, math.cos),
                                  ("wr_pow", 2, math.pow)):
        connection.create_function(name, arity, checked(function), deterministic=True)


class Session:
    """One archive snapshot, consumed-tensor checks and temporary SQL work."""

    def __init__(self, db_path, model_id):
        self.path = Path(db_path).resolve()
        _name(model_id, "model_id")
        if self.path.suffix not in (".sqlite", ".db"):
            raise ValueError("SQL execution requires a SQLite .sqlite or .db archive")
        self.model_id = model_id
        self.db = None
        self.tensors = {}
        self.headers = {}
        self.script = ["-- Register scalar math with weight_relations.sql_runtime.register_math(connection).",
                       "-- Replay assumes consumed-tensor preflight validation has succeeded.",
                       "PRAGMA temp_store=MEMORY;", "BEGIN;"]

    def __enter__(self):
        try:
            self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
            register_math(self.db)
            self.db.execute("PRAGMA temp_store=MEMORY")
            self.db.execute("BEGIN")
            model = self.db.execute("""SELECT format_version,manifest_sha256
                FROM main.checkpoint_models WHERE model_id=?""", (self.model_id,)).fetchone()
            if model is None:
                raise ValueError(f"unknown checkpoint model_id: {self.model_id}")
            if (model[0] != FORMAT_VERSION or not isinstance(model[1], str)
                    or len(model[1]) != 64 or any(c not in "0123456789abcdef" for c in model[1])):
                raise ValueError("unsupported or malformed checkpoint manifest")
            self.manifest = model[1]
            return self
        except Exception as exc:
            if self.db is not None:
                self.db.close()
            if isinstance(exc, sqlite3.Error):
                raise ValueError(f"invalid SQLite checkpoint: {exc}") from exc
            raise

    def __exit__(self, kind, value, traceback):
        self.db.close()
        if kind is not None and issubclass(kind, sqlite3.Error):
            raise ValueError(f"invalid SQLite execution or nonfinite scalar math: {value}") from value
        return False

    def tensor(self, name):
        _name(name, "tensor name")
        if name not in self.tensors:
            self.tensors[name] = _tensor(self.db, self.model_id, name, self.headers)
        return self.tensors[name]

    def execute(self, sql, parameters=()):
        cursor = self.db.execute(sql, parameters)
        self.script.append(_script_statement(sql, parameters))
        return cursor

    def inputs(self, table, values):
        if not table.isidentifier():
            raise ValueError("invalid internal input table name")
        values = _inputs(values)
        self.execute(f"""CREATE TEMP TABLE {table} (
            token_index INTEGER,feature_index INTEGER,value REAL NOT NULL,
            PRIMARY KEY(token_index,feature_index))""")
        for token, row in enumerate(values):
            for feature, value in enumerate(row):
                self.execute(f"INSERT INTO {table} VALUES (?,?,?)", (token, feature, value))
        return values

    def result(self, query_version, inputs, stages, rows, **metadata):
        return {
            "query_version": query_version, "model_id": self.model_id,
            "manifest_sha256": self.manifest,
            "tensor_sha256": {name: info[1] for name, info in self.tensors.items()},
            "validation_scope": "consumed_tensors", "arithmetic": "float64",
            "formal_status": "not_submitted_to_lean",
            "sqlite_version": sqlite3.sqlite_version, "sql_functions": list(SQL_FUNCTIONS),
            "inputs": inputs, "stages": stages, "rows": rows,
            "sql": "\n\n".join(self.script + ["ROLLBACK;"]) + "\n",
            **metadata,
        }
