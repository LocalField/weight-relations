"""Tiny bias-free or affine operator matrices as SQLite views over weights.

These views expose full matrix entries for inspection. They use the same
Qwen2 split-half RoPE convention as the thin-factor diagnostics, while keeping
normalization, delta-zero scope, and admissible gauges explicit.
"""
import math
from numbers import Integral, Real
from pathlib import Path

from .execution import _name
from .sql_runtime import Session


QUERY_VERSION = "sql_operator_views_v1"
AFFINE_QUERY_VERSION = "sql_affine_operator_views_v1"


def _integer(value, description):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{description} must be a positive integer")
    return int(value)


def _offsets(values):
    if values is None:
        return None
    if isinstance(values, (str, bytes, dict)):
        raise ValueError("offsets must be a nonempty sequence of signed integers")
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError("offsets must be a nonempty sequence of signed integers") from exc
    if not values or any(isinstance(value, bool) or not isinstance(value, Integral)
                         or abs(int(value)) > 2**53 - 1 for value in values):
        raise ValueError("offsets must contain integers in [-2^53+1, 2^53-1]")
    return [int(value) for value in values]


def _reshape(values, shape):
    if len(shape) == 1:
        return list(values)
    stride = math.prod(shape[1:])
    return [_reshape(values[i * stride:(i + 1) * stride], shape[1:])
            for i in range(shape[0])]


def _collect(session, name, shape, columns):
    coords = ", ".join(columns)
    rows = session.execute(f"SELECT '{name}' AS stage, {coords}, value "
                           f"FROM op_{name} ORDER BY {coords}").fetchall()
    if len(rows) != math.prod(shape):
        raise ValueError(f"incomplete operator view: {name}")
    clean, values = [], []
    for index, row in enumerate(rows):
        coordinates = []
        remainder = index
        for width in reversed(shape):
            coordinates.append(remainder % width)
            remainder //= width
        coordinates.reverse()
        if list(row[1:-1]) != coordinates:
            raise ValueError(f"invalid operator coordinates: {name}")
        value = row[-1]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"nonfinite operator value: {name}")
        clean.append([*coordinates, float(value)])
        values.append(float(value))
    return _reshape(values, shape), clean


def run_operator_views(db_path: str | Path, model_id: str, *, query_heads: int,
                       kv_heads: int, head_dim: int,
                       prefix: str = "model.layers.0.self_attn.",
                       normalization: str = "folded", rope_theta: float = 10000.0,
                       bias_mode: str = "none", offsets=None) -> dict:
    """Read QK, OV and cosine/sine RoPE sector entries from temporary SQL views.

    By default QK is the bias-free, unscaled delta-zero operator. In augmented
    mode a final constant input coordinate includes q/k/v biases, absent biases
    are exact zero, and the global output bias is returned separately. Folded
    factors [Q*gamma | b] act on [x/rms(x), 1]; unfolded factors act on
    [gamma*x/rms(x), 1]. Optional offsets evaluate the additive bias-only
    positional logit contribution before the 1/sqrt(head_dim) scale.
    The archive is opened read-only; no persistent operator tables are added.
    """
    query_heads = _integer(query_heads, "query_heads")
    kv_heads = _integer(kv_heads, "kv_heads")
    head_dim = _integer(head_dim, "head_dim")
    if query_heads % kv_heads:
        raise ValueError("query_heads must be divisible by kv_heads")
    if head_dim % 2:
        raise ValueError("RoPE operator views require an even head_dim")
    _name(prefix, "prefix")
    if normalization not in ("folded", "unfolded"):
        raise ValueError("normalization must be folded or unfolded")
    if bias_mode not in ("none", "augmented"):
        raise ValueError("bias_mode must be none or augmented")
    offsets = _offsets(offsets)
    if bias_mode == "none" and offsets is not None:
        raise ValueError("offsets require bias_mode='augmented'")
    augmented = bias_mode == "augmented"
    if isinstance(rope_theta, bool) or not isinstance(rope_theta, Real):
        raise ValueError("plain rope_theta must be finite and greater than one")
    try:
        rope_theta = float(rope_theta)
    except (OverflowError, ValueError) as exc:
        raise ValueError("plain rope_theta must be finite and greater than one") from exc
    if not math.isfinite(rope_theta) or rope_theta <= 1:
        raise ValueError("plain rope_theta must be finite and greater than one")
    names = {role: prefix + projection + ".weight" for role, projection in
             (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "o_proj"))}
    gamma_name = None
    if normalization == "folded":
        if not prefix.endswith("self_attn."):
            raise ValueError("folded views require a prefix ending in self_attn.")
        gamma_name = prefix.removesuffix("self_attn.") + "input_layernorm.weight"
        names["gamma"] = gamma_name
    group = query_heads // kv_heads
    half = head_dim // 2

    with Session(db_path, model_id) as session:
        bias_tensors = {role: None for role in ("q", "k", "v", "o")}
        if augmented:
            for role in bias_tensors:
                name = prefix + role + "_proj.bias"
                present = session.db.execute("""SELECT 1 FROM main.checkpoint_tensors
                    WHERE model_id=? AND tensor_name=?""", (model_id, name)).fetchone()
                if present:
                    bias_tensors[role] = name
                    names[role + "b"] = name
        shapes = {role: session.tensor(name)[0] for role, name in names.items()}
        if len(shapes["q"]) != 2:
            raise ValueError("q_proj must be a rank-2 matrix")
        hidden = shapes["q"][1]
        expected = {"q": [query_heads * head_dim, hidden],
                    "k": [kv_heads * head_dim, hidden],
                    "v": [kv_heads * head_dim, hidden],
                    "o": [hidden, query_heads * head_dim]}
        if gamma_name:
            expected["gamma"] = [hidden]
        for role, width in (("q", query_heads * head_dim), ("k", kv_heads * head_dim),
                            ("v", kv_heads * head_dim), ("o", hidden)):
            if bias_tensors[role] is not None:
                expected[role + "b"] = [width]
        for role, shape in expected.items():
            if list(shapes[role]) != shape:
                raise ValueError(f"incompatible {role} tensor shape: expected {shape}")

        session.execute("CREATE TEMP TABLE op_context (model_id TEXT NOT NULL)")
        session.execute("INSERT INTO op_context VALUES (?)", (model_id,))
        session.execute("""CREATE TEMP TABLE op_layout (
            role TEXT PRIMARY KEY, tensor_name TEXT NOT NULL, columns INTEGER NOT NULL)""")
        for role, shape in shapes.items():
            session.execute("INSERT INTO op_layout VALUES (?, ?, ?)",
                            (role, names[role], shape[1] if len(shape) == 2 else 1))
        session.execute("""CREATE TEMP VIEW op_weights AS
            SELECT l.role, CAST(w.element_index / l.columns AS INTEGER) AS row_index,
                   w.element_index % l.columns AS col_index, w.value
            FROM main.checkpoint_weights AS w
            JOIN op_context AS c ON c.model_id = w.model_id
            JOIN op_layout AS l ON l.tensor_name = w.tensor_name""")
        gamma_join = ("JOIN op_weights AS g ON g.role='gamma' AND g.row_index=w.col_index"
                      if gamma_name else "")
        gamma_product = " * g.value" if gamma_name else ""
        for role in ("q", "k", "v"):
            constant_coordinate = (f"""
                UNION ALL
                SELECT CAST(w.row_index / {head_dim} AS INTEGER),
                       w.row_index % {head_dim}, {hidden}, COALESCE(b.value,0.0)
                FROM op_weights AS w
                LEFT JOIN op_weights AS b ON b.role='{role}b' AND b.row_index=w.row_index
                WHERE w.role='{role}' AND w.col_index=0""" if augmented else "")
            session.execute(f"""CREATE TEMP VIEW op_{role} AS
                SELECT CAST(w.row_index / {head_dim} AS INTEGER) AS head,
                       w.row_index % {head_dim} AS channel, w.col_index AS residual,
                       w.value{gamma_product} AS value
                FROM op_weights AS w {gamma_join} WHERE w.role='{role}'
                {constant_coordinate}""")
        # Folding applies to the V reading matrix, not O's writing matrix.
        session.execute(f"""CREATE TEMP VIEW op_o AS
            SELECT CAST(col_index / {head_dim} AS INTEGER) AS head,
                   col_index % {head_dim} AS channel, row_index AS residual, value
            FROM op_weights WHERE role='o'""")
        # Folding can overflow even when every stored scalar is finite. Check
        # these factors before a later SUM could ignore a NULL product.
        for role in ("q", "k", "v", "o"):
            for (value,) in session.execute(f"SELECT value FROM op_{role}"):
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"nonfinite folded operator factor: {role}")
        session.execute(f"""CREATE TEMP VIEW op_qk AS
            SELECT q.head AS query_head, q.residual AS row_index,
                   k.residual AS col_index, SUM(q.value * k.value) AS value
            FROM op_q AS q JOIN op_k AS k
              ON k.head=CAST(q.head / {group} AS INTEGER) AND k.channel=q.channel
            GROUP BY q.head, q.residual, k.residual""")
        session.execute(f"""CREATE TEMP VIEW op_ov AS
            SELECT o.head AS query_head, o.residual AS row_index,
                   v.residual AS col_index, SUM(o.value * v.value) AS value
            FROM op_o AS o JOIN op_v AS v
              ON v.head=CAST(o.head / {group} AS INTEGER) AND v.channel=o.channel
            GROUP BY o.head, o.residual, v.residual""")
        session.execute(f"""CREATE TEMP VIEW op_cosine AS
            SELECT q.head AS query_head, q.channel % {half} AS plane_index,
                   q.residual AS row_index, k.residual AS col_index,
                   SUM(q.value * k.value) AS value
            FROM op_q AS q JOIN op_k AS k
              ON k.head=CAST(q.head / {group} AS INTEGER) AND k.channel=q.channel
            GROUP BY q.head, q.channel % {half}, q.residual, k.residual""")
        session.execute(f"""CREATE TEMP VIEW op_sine AS
            SELECT q.head AS query_head, q.channel % {half} AS plane_index,
                   q.residual AS row_index, k.residual AS col_index,
                   SUM(CASE WHEN q.channel < {half} THEN -q.value * k.value
                            ELSE q.value * k.value END) AS value
            FROM op_q AS q JOIN op_k AS k
              ON k.head=CAST(q.head / {group} AS INTEGER)
             AND k.channel=CASE WHEN q.channel < {half} THEN q.channel + {half}
                                ELSE q.channel - {half} END
            GROUP BY q.head, q.channel % {half}, q.residual, k.residual""")
        stages, rows, row_columns = {}, {}, {}
        operator_input = hidden + int(augmented)
        for name in ("qk", "ov", "cosine", "sine"):
            sector = name in ("cosine", "sine")
            shape = [query_heads, *([half] if sector else []),
                     hidden if name == "ov" else operator_input, operator_input]
            columns = ["query_head", *(["plane_index"] if sector else []), "row_index", "col_index"]
            stages[name], rows[name] = _collect(session, name, shape, columns)
            row_columns[name] = [*columns, "value"]
        frequencies = [session.execute("SELECT wr_pow(?, -2.0 * ? / ?)",
                                       (rope_theta, plane, head_dim)).fetchone()[0]
                       for plane in range(half)]
        if any(not isinstance(f, (int, float)) or not math.isfinite(f) or f <= 0 for f in frequencies):
            raise ValueError("RoPE frequencies are not finite positive float64 values")
        if augmented:
            for component in ("cosine", "sine"):
                session.execute(f"""CREATE TEMP VIEW op_bias_{component} AS
                    SELECT query_head,plane_index,value FROM op_{component}
                    WHERE row_index={hidden} AND col_index={hidden}""")
                name = "bias_" + component
                columns = ["query_head", "plane_index"]
                stages[name], rows[name] = _collect(session, name, [query_heads, half], columns)
                row_columns[name] = [*columns, "value"]
            session.execute("""CREATE TEMP VIEW op_output_bias AS
                SELECT w.row_index,COALESCE(b.value,0.0) AS value
                FROM op_weights AS w LEFT JOIN op_weights AS b
                  ON b.role='ob' AND b.row_index=w.row_index
                WHERE w.role='o' AND w.col_index=0""")
            stages["output_bias"], rows["output_bias"] = _collect(
                session, "output_bias", [hidden], ["row_index"])
            row_columns["output_bias"] = ["row_index", "value"]
            if offsets is not None:
                session.execute("CREATE TEMP TABLE op_offsets(offset_index INTEGER PRIMARY KEY,delta INTEGER)")
                for index, delta in enumerate(offsets):
                    session.execute("INSERT INTO op_offsets VALUES (?,?)", (index, delta))
                session.execute("CREATE TEMP TABLE op_frequencies(plane_index INTEGER PRIMARY KEY,value REAL)")
                for plane, frequency in enumerate(frequencies):
                    session.execute("INSERT INTO op_frequencies VALUES (?,?)", (plane, frequency))
                session.execute("""CREATE TEMP VIEW op_position_bias AS
                    SELECT c.query_head,o.offset_index,
                           SUM(c.value*wr_cos(o.delta*f.value)+s.value*wr_sin(o.delta*f.value)) AS value
                    FROM op_bias_cosine AS c JOIN op_bias_sine AS s
                      ON s.query_head=c.query_head AND s.plane_index=c.plane_index
                    JOIN op_frequencies AS f ON f.plane_index=c.plane_index
                    CROSS JOIN op_offsets AS o GROUP BY c.query_head,o.offset_index""")
                columns = ["query_head", "offset_index"]
                stages["position_bias"], rows["position_bias"] = _collect(
                    session, "position_bias", [query_heads, len(offsets)], columns)
                row_columns["position_bias"] = [*columns, "value"]
        affine = "affine_" if augmented else ""
        return session.result(
            AFFINE_QUERY_VERSION if augmented else QUERY_VERSION, None, stages, rows,
            dimensions={"hidden": hidden, "query_heads": query_heads,
                        "kv_heads": kv_heads, "head_dim": head_dim, "planes": half,
                        **({"operator_input": operator_input} if augmented else {})},
            row_columns=row_columns, normalization=normalization,
            normalization_tensor=gamma_name, tensor_names=names,
            rope_theta=rope_theta, frequencies=frequencies,
            relative_position_convention="key_position - query_position",
            operator_ir_version="operator_ir_affine_v1" if augmented else "operator_ir_v2",
            scopes={"qk": f"weight_only_{affine}rope_delta0", "ov": f"weight_only_{affine}ov",
                    "cosine": f"weight_only_{affine}rope_sector", "sine": f"weight_only_{affine}rope_sector"},
            relative_position=0, relative_position_scope="qk",
            bias_scope=("augmented q/k/v biases; global output bias separate; softmax and attention scaling excluded"
                        if augmented else "bias-free; softmax and attention scaling excluded"),
            **({"bias_mode": bias_mode, "bias_tensors": bias_tensors,
                "constant_coordinate": hidden,
                "input_convention": "[x/rms(x),1]" if gamma_name else "[gamma*x/rms(x),1]",
                "position_bias_offsets": offsets,
                "position_bias_interpretation": "additive content-independent score contribution; not a guarantee of attention preference",
                "position_bias_scaling": "unscaled; divide by sqrt(head_dim) for pre-softmax logits",
                "output_bias_application": "add once after summing attention heads, not once per head"}
               if augmented else {}),
            gauge_contract={
                "qk": "paired Q->AQ, K->A^(-T)K in the plain RoPE commutant; shared per GQA group",
                "ov": "paired O->O A^(-1), V->AV with invertible A; shared per GQA group",
                "sector": "full matrices invariant under the commutant; spectra are weaker diagnostics",
                **({"biases": "bq->A bq, bk->A^(-T) bk, bv->A bv; output bias unchanged"}
                   if augmented else {}),
            },
            formal_status="not_submitted_to_lean",
        )
