"""A tiny, inspectable SQLite two-layer MLP over archived scalar weights.

Python validates the archive and binds inputs. SQL performs all forward-pass
arithmetic. This reference uses finite F32/F64 weights promoted to float64;
it does not emulate a checkpoint's mixed-precision inference runtime.
"""
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import sqlite3
import struct

from .roundtrip import FORMAT_VERSION
from .tensor_bits import parse_header


QUERY_VERSION = "sql_mlp_v1"

_SETUP = (
    """CREATE TEMP TABLE mlp_context (model_id TEXT NOT NULL)""",
    """CREATE TEMP TABLE mlp_layout (
        role TEXT PRIMARY KEY, tensor_name TEXT NOT NULL, columns INTEGER NOT NULL)""",
    """CREATE TEMP TABLE mlp_inputs (
        sample_index INTEGER, feature_index INTEGER, value REAL NOT NULL,
        PRIMARY KEY (sample_index, feature_index))""",
    """CREATE TEMP VIEW mlp_weights AS
        SELECT layout.role,
               CAST(w.element_index / layout.columns AS INTEGER) AS output_index,
               w.element_index % layout.columns AS input_index, w.value
        FROM main.checkpoint_weights AS w
        JOIN mlp_context AS context ON context.model_id = w.model_id
        JOIN mlp_layout AS layout ON layout.tensor_name = w.tensor_name""",
)

_LINEAR1 = """CREATE TEMP TABLE mlp_linear1 AS
    SELECT x.sample_index, w.output_index AS feature_index,
           SUM(x.value * w.value) + COALESCE(b.value, 0.0) AS value
    FROM mlp_inputs AS x
    JOIN mlp_weights AS w
      ON w.role = 'weight1' AND w.input_index = x.feature_index
    LEFT JOIN mlp_weights AS b
      ON b.role = 'bias1' AND b.output_index = w.output_index
    GROUP BY x.sample_index, w.output_index, b.value"""

_RELU = """CREATE TEMP TABLE mlp_relu AS
    SELECT sample_index, feature_index,
           CASE WHEN value > 0.0 THEN value ELSE 0.0 END AS value
    FROM mlp_linear1"""

_LINEAR2 = """CREATE TEMP TABLE mlp_linear2 AS
    SELECT x.sample_index, w.output_index AS feature_index,
           SUM(x.value * w.value) + COALESCE(b.value, 0.0) AS value
    FROM mlp_relu AS x
    JOIN mlp_weights AS w
      ON w.role = 'weight2' AND w.input_index = x.feature_index
    LEFT JOIN mlp_weights AS b
      ON b.role = 'bias2' AND b.output_index = w.output_index
    GROUP BY x.sample_index, w.output_index, b.value"""


def _name(value, description):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{description} must be a nonempty string without NUL")
    return value


def _inputs(values):
    if isinstance(values, (str, bytes, dict)):
        raise ValueError("inputs must be a nonempty rectangular 2D batch")
    try:
        batches = list(values)
        if not batches:
            raise ValueError("inputs must be a nonempty rectangular 2D batch")
        result = []
        for row in batches:
            if isinstance(row, (str, bytes, dict)):
                raise ValueError("inputs must be a nonempty rectangular 2D batch")
            converted = []
            for value in row:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError("inputs must contain finite real numbers")
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError("inputs must contain finite real numbers")
                converted.append(value)
            if not converted or (result and len(converted) != len(result[0])):
                raise ValueError("inputs must be a nonempty rectangular 2D batch")
            result.append(converted)
        return result
    except (TypeError, OverflowError) as exc:
        raise ValueError("inputs must be a finite rectangular 2D batch") from exc


def _tensor(db, model_id, name, headers):
    row = db.execute("""SELECT file_name,dtype,shape_json,n_elements,itemsize,
                               data_offset,nbytes,sha256
                        FROM main.checkpoint_tensors
                        WHERE model_id=? AND tensor_name=?""", (model_id, name)).fetchone()
    if row is None:
        raise ValueError(f"missing checkpoint tensor: {name}")
    file_name, dtype, shape_json, elements, itemsize, offset, nbytes, expected_hash = row
    if dtype not in ("F32", "F64"):
        raise ValueError(f"execution supports only F32/F64 tensors: {name}")
    try:
        shape = json.loads(shape_json)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid tensor shape: {name}") from exc
    if (not isinstance(shape, list) or len(shape) not in (1, 2)
            or any(type(dim) is not int or dim <= 0 for dim in shape)):
        raise ValueError(f"tensor shape must have positive dimensions and rank 1 or 2: {name}")
    if file_name not in headers:
        file = db.execute("""SELECT header_bytes,nbytes FROM main.checkpoint_files
                             WHERE model_id=? AND file_name=?""", (model_id, file_name)).fetchone()
        if file is None or not isinstance(file[0], bytes):
            raise ValueError(f"missing or invalid shard header: {name}")
        headers[file_name] = {spec.name: spec for spec in parse_header(file[0], file[1])}
    spec = headers[file_name].get(name)
    if (spec is None or spec.dtype != dtype or list(spec.shape) != shape
            or any(type(v) is not int for v in (elements, itemsize, offset, nbytes))
            or (elements, itemsize, offset, nbytes) != (
                spec.n_elements, spec.itemsize, spec.data_start, spec.data_end - spec.data_start)):
        raise ValueError(f"tensor metadata disagrees with preserved header: {name}")
    digest = hashlib.sha256()
    count = 0
    for index, bits, value in db.execute("""SELECT element_index,value_bits,value
            FROM main.checkpoint_weights WHERE model_id=? AND tensor_name=?
            ORDER BY element_index""", (model_id, name)):
        if type(index) is not int or index != count or index >= elements:
            raise ValueError(f"missing, extra or invalid scalar index: {name}")
        if not isinstance(bits, bytes) or len(bits) != itemsize:
            raise ValueError(f"invalid scalar bits: {name}")
        decoded = struct.unpack("<f" if dtype == "F32" else "<d", bits)[0]
        if (not math.isfinite(decoded) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f"nonfinite or NULL checkpoint value: {name}")
        if value != decoded:
            raise ValueError(f"numeric value disagrees with canonical bits: {name}")
        digest.update(bits)
        count += 1
    if count != elements:
        raise ValueError(f"missing scalar rows: {name}")
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"tensor hash mismatch: {name}")
    return shape, expected_hash


def _literal(value):
    # Only strings, integers and already-validated finite floats are rendered.
    # Parameters are bound during execution; this rendering is for replay.
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return repr(value)


def _script_statement(sql, parameters):
    parts = sql.split("?")
    assert len(parts) == len(parameters) + 1
    return "".join(part + (_literal(parameters[i]) if i < len(parameters) else "")
                   for i, part in enumerate(parts)).rstrip() + ";"


def _stage(db, name, batch, width):
    # name is selected only from the three fixed internal stage names.
    rows = db.execute(f"""SELECT sample_index,feature_index,value FROM mlp_{name}
                          ORDER BY sample_index,feature_index""").fetchall()
    if len(rows) != batch * width:
        raise ValueError(f"incomplete SQL result at {name}")
    dense = [[] for _ in range(batch)]
    for position, (sample, feature, value) in enumerate(rows):
        if (sample, feature) != divmod(position, width):
            raise ValueError(f"invalid SQL coordinates at {name}")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"nonfinite intermediate or output at {name}")
        dense[sample].append(float(value))
    return dense, [list(row) for row in rows]


def run_mlp(db_path: str | Path, model_id: str, inputs, *,
            weight1: str = "mlp.fc1.weight", weight2: str = "mlp.fc2.weight",
            bias1: str | None = None, bias2: str | None = None) -> dict:
    """Execute ``ReLU(X @ W1.T + b1) @ W2.T + b2`` in SQLite.

    Inputs are a nonempty rectangular batch. Weight shapes are [out, in];
    selected biases have shape [out]. None omits a bias. The archive is opened
    read-only and pinned to one transaction during validation and execution.
    Results contain dense stages, ordered SQL rows, provenance and a replayable
    SQL script. The script assumes preflight validation has already succeeded.
    """
    _name(model_id, "model_id")
    names = {"weight1": weight1, "weight2": weight2, "bias1": bias1, "bias2": bias2}
    for role, name in names.items():
        if name is not None:
            _name(name, role)
        elif role.startswith("weight"):
            raise ValueError(f"{role} must name a checkpoint tensor")
    values = _inputs(inputs)
    path = Path(db_path).resolve()
    if path.suffix not in (".sqlite", ".db"):
        raise ValueError("MLP execution requires a SQLite .sqlite or .db archive")
    db = None
    try:
        db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("BEGIN")
        model = db.execute("""SELECT format_version,manifest_sha256
            FROM main.checkpoint_models WHERE model_id=?""", (model_id,)).fetchone()
        if model is None:
            raise ValueError(f"unknown checkpoint model_id: {model_id}")
        if (model[0] != FORMAT_VERSION or not isinstance(model[1], str)
                or len(model[1]) != 64 or any(c not in "0123456789abcdef" for c in model[1])):
            raise ValueError("unsupported or malformed checkpoint manifest")
        tensors, headers = {}, {}
        for name in names.values():
            if name is not None and name not in tensors:
                tensors[name] = _tensor(db, model_id, name, headers)
        shapes = {role: tensors[name][0] for role, name in names.items() if name is not None}
        if len(shapes["weight1"]) != 2 or len(shapes["weight2"]) != 2:
            raise ValueError("MLP weights must have rank-2 matrix shapes")
        hidden, input_width = shapes["weight1"]
        output_width, second_width = shapes["weight2"]
        if len(values[0]) != input_width or second_width != hidden:
            raise ValueError("incompatible MLP input or weight shapes")
        for role, width in (("bias1", hidden), ("bias2", output_width)):
            if role in shapes and shapes[role] != [width]:
                raise ValueError(f"incompatible {role} shape; expected [{width}]")
        script = ["-- sql_mlp_v1: run against the validated archive; all work tables are temporary.",
                  "PRAGMA temp_store=MEMORY;", "BEGIN;"]

        def execute(sql, parameters=()):
            db.execute(sql, parameters)
            script.append(_script_statement(sql, parameters))

        for sql in _SETUP:
            execute(sql)
        execute("INSERT INTO mlp_context VALUES (?)", (model_id,))
        for role, shape in shapes.items():
            execute("INSERT INTO mlp_layout VALUES (?, ?, ?)",
                    (role, names[role], shape[1] if len(shape) == 2 else 1))
        for sample, row in enumerate(values):
            for feature, value in enumerate(row):
                execute("INSERT INTO mlp_inputs VALUES (?, ?, ?)", (sample, feature, value))
        stages, rows = {}, {}
        for stage, query, width in (("linear1", _LINEAR1, hidden),
                                    ("relu", _RELU, hidden),
                                    ("linear2", _LINEAR2, output_width)):
            execute(query)
            stages[stage], rows[stage] = _stage(db, stage, len(values), width)
            script.append(f"SELECT '{stage}' AS stage, sample_index, feature_index, value "
                          f"FROM mlp_{stage} ORDER BY sample_index, feature_index;")
        script.append("ROLLBACK;")
        return {
            "query_version": QUERY_VERSION,
            "model_id": model_id,
            "manifest_sha256": model[1],
            "tensor_sha256": {name: tensor[1] for name, tensor in tensors.items()},
            "validation_scope": "consumed_tensors",
            "tensor_names": names,
            "sqlite_version": sqlite3.sqlite_version,
            "arithmetic": "float64",
            "dimensions": {"batch": len(values), "input": input_width,
                           "hidden": hidden, "output": output_width},
            "inputs": values,
            "stages": stages,
            "rows": rows,
            "output": stages["linear2"],
            "sql": "\n\n".join(script) + "\n",
        }
    except sqlite3.Error as exc:
        raise ValueError(f"invalid SQLite checkpoint or SQL execution: {exc}") from exc
    finally:
        if db is not None:
            db.close()
