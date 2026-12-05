"""Tiny SQLite grouped-query attention, with optional plain Qwen2 RoPE.

Only scalar math functions run outside SQLite. Projections, attention scores,
softmax reductions, value aggregation, and output projection are SQL queries.
Inputs are one sequence of supplied residual vectors, not token IDs.
"""
import math
from numbers import Integral, Real

from .execution import _name
from .sql_runtime import Session


QUERY_VERSION = "sql_attention_v1"


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _collect(session, table, columns, shape, *, stage=None):
    """Read a complete finite SQL tensor, then reshape without arithmetic."""
    if not table.isidentifier() or any(not col.isidentifier() for col in columns):
        raise ValueError("invalid internal SQL tensor name")
    select = ", ".join(columns)
    sql = f"SELECT {select}, value FROM {table} ORDER BY {select}"
    if stage is None:
        raw = session.db.execute(sql).fetchall()
    else:
        cursor = session.execute(f"SELECT '{stage}' AS stage, {select}, value "
                                 f"FROM {table} ORDER BY {select}")
        raw = [row[1:] for row in cursor.fetchall()]
    if len(raw) != math.prod(shape):
        raise ValueError(f"incomplete SQL result at {stage or table}")
    values = []
    for flat, row in enumerate(raw):
        expected, remainder = [], flat
        for dimension in reversed(shape):
            remainder, index = divmod(remainder, dimension)
            expected.append(index)
        if tuple(row[:-1]) != tuple(reversed(expected)):
            raise ValueError(f"invalid SQL coordinates at {stage or table}")
        value = row[-1]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"nonfinite intermediate or output at {stage or table}")
        values.append(float(value))
    iterator = iter(values)

    def reshape(dimensions):
        if len(dimensions) == 1:
            return [next(iterator) for _ in range(dimensions[0])]
        return [reshape(dimensions[1:]) for _ in range(dimensions[0])]

    return reshape(shape), [list(row) for row in raw]


def _input_shape(session, table):
    if not isinstance(table, str) or not table.isidentifier():
        raise ValueError("invalid internal attention input table")
    tokens, width = session.db.execute(
        f"SELECT MAX(token_index)+1, MAX(feature_index)+1 FROM {table}").fetchone()
    if type(tokens) is not int or type(width) is not int or tokens <= 0 or width <= 0:
        raise ValueError("attention inputs must be a nonempty rectangular sequence")
    _collect(session, table, ("token_index", "feature_index"), (tokens, width))
    return tokens, width


def _positions(position_ids, tokens, rope_theta, head_dim, rope_scaling):
    if rope_scaling is not None:
        raise ValueError("only plain, unscaled RoPE is supported")
    if rope_theta is None:
        if position_ids is not None:
            raise ValueError("position_ids require RoPE to be enabled")
        return None, None
    if isinstance(rope_theta, bool) or not isinstance(rope_theta, Real):
        raise ValueError("rope_theta must be finite and greater than one")
    try:
        theta = float(rope_theta)
    except (OverflowError, ValueError) as exc:
        raise ValueError("rope_theta must be finite and greater than one") from exc
    if not math.isfinite(theta) or theta <= 1:
        raise ValueError("rope_theta must be finite and greater than one")
    if head_dim % 2:
        raise ValueError("RoPE requires an even head dimension")
    if position_ids is None:
        return list(range(tokens)), theta
    try:
        positions = list(position_ids)
    except TypeError as exc:
        raise ValueError("position_ids must be a sequence of nonnegative integers") from exc
    if (len(positions) != tokens or any(isinstance(p, bool) or not isinstance(p, Integral)
            or p < 0 or p > 2**53 - 1 for p in positions)):
        raise ValueError("position_ids must match the sequence and be integers in [0, 2^53-1]")
    return [int(p) for p in positions], theta


def attention(session, input_table, *, query_heads, kv_heads, head_dim,
              prefix="model.layers.0.self_attn.", q_bias=None, k_bias=None,
              v_bias=None, o_bias=None, causal=True, position_ids=None,
              rope_theta=None, rope_scaling=None):
    """Compose attention inside an existing validated SQL session.

    ``input_table`` must contain token_index, feature_index, value. Internal
    tables use the attn_ prefix; one attention operation is supported per
    session. The caller can continue from attn_output for decoder composition.
    """
    query_heads = _positive_int(query_heads, "query_heads")
    kv_heads = _positive_int(kv_heads, "kv_heads")
    head_dim = _positive_int(head_dim, "head_dim")
    if query_heads % kv_heads:
        raise ValueError("query_heads must be divisible by kv_heads")
    if type(causal) is not bool:
        raise ValueError("causal must be a boolean")
    _name(prefix, "prefix")
    tokens, hidden = _input_shape(session, input_table)
    positions, theta = _positions(position_ids, tokens, rope_theta, head_dim, rope_scaling)
    names = {"q": prefix + "q_proj.weight", "k": prefix + "k_proj.weight",
             "v": prefix + "v_proj.weight", "o": prefix + "o_proj.weight",
             "qb": q_bias, "kb": k_bias, "vb": v_bias, "ob": o_bias}
    widths = {"q": query_heads * head_dim, "k": kv_heads * head_dim,
              "v": kv_heads * head_dim, "o": hidden}
    expected = {role: [width, query_heads * head_dim if role == "o" else hidden]
                for role, width in widths.items()}
    expected.update({role + "b": [width] for role, width in widths.items()})
    layout = []
    for role, name in names.items():
        if name is None:
            continue
        _name(name, role)
        shape, _ = session.tensor(name)
        if shape != expected[role]:
            raise ValueError(f"incompatible attention {role} shape; expected {expected[role]}")
        layout.append((role, name, shape[1] if len(shape) == 2 else 1))
    session.execute("""CREATE TEMP TABLE attn_layout (
        role TEXT PRIMARY KEY, tensor_name TEXT NOT NULL, columns INTEGER NOT NULL)""")
    for row in layout:
        session.execute("INSERT INTO attn_layout VALUES (?, ?, ?)", row)
    # A one-row context avoids bound parameters inside SQLite view definitions.
    session.execute("CREATE TEMP TABLE attn_context (model_id TEXT NOT NULL)")
    session.execute("INSERT INTO attn_context VALUES (?)", (session.model_id,))
    session.execute("""CREATE TEMP VIEW attn_weights AS
        SELECT layout.role,
               CAST(w.element_index / layout.columns AS INTEGER) AS output_index,
               w.element_index % layout.columns AS input_index, w.value
        FROM main.checkpoint_weights AS w
        JOIN attn_layout AS layout ON layout.tensor_name = w.tensor_name
        JOIN attn_context AS context ON context.model_id = w.model_id""")
    session.execute("CREATE TEMP TABLE attn_head_map (query_head INTEGER PRIMARY KEY, kv_head INTEGER)")
    for head in range(query_heads):
        session.execute("INSERT INTO attn_head_map VALUES (?, ?)",
                        (head, head // (query_heads // kv_heads)))
    stages, rows, row_columns = {}, {}, {}

    def collect(stage, table, columns, shape):
        stages[stage], rows[stage] = _collect(session, table, columns, shape, stage=stage)
        row_columns[stage] = [*columns, "value"]

    for role in ("q", "k", "v"):
        session.execute(f"""CREATE TEMP TABLE attn_{role} AS
            SELECT x.token_index, w.output_index AS feature_index,
                   SUM(x.value*w.value) + COALESCE(b.value, 0.0) AS value
            FROM {input_table} AS x
            JOIN attn_weights AS w ON w.role = ? AND w.input_index = x.feature_index
            LEFT JOIN attn_weights AS b ON b.role = ? AND b.output_index = w.output_index
            GROUP BY x.token_index, w.output_index, b.value""", (role, role + "b"))
        collect(role, f"attn_{role}", ("token_index", "feature_index"), (tokens, widths[role]))
    q_table, k_table = "attn_q", "attn_k"
    if theta is not None:
        session.execute("CREATE TEMP TABLE attn_positions (token_index INTEGER PRIMARY KEY, position INTEGER)")
        for index, position in enumerate(positions):
            session.execute("INSERT INTO attn_positions VALUES (?, ?)", (index, position))
        session.execute("CREATE TEMP TABLE attn_planes (plane_index INTEGER PRIMARY KEY)")
        for plane in range(head_dim // 2):
            session.execute("INSERT INTO attn_planes VALUES (?)", (plane,))
        session.execute("""CREATE TEMP TABLE attn_frequencies AS
            SELECT plane_index, wr_pow(?, -2.0 * plane_index / ?) AS value
            FROM attn_planes""", (theta, head_dim))
        frequencies, _ = _collect(session, "attn_frequencies", ("plane_index",), (head_dim // 2,))
        if any(f <= 0 for f in frequencies):
            raise ValueError("RoPE frequencies must be finite and positive")
        for role in ("q", "k"):
            session.execute(f"""CREATE TEMP TABLE attn_{role}_rot AS
                SELECT a.token_index, a.feature_index,
                  a.value * wr_cos(p.position*f.value) +
                  CASE WHEN a.feature_index % ? < ? THEN -b.value ELSE b.value END
                    * wr_sin(p.position*f.value) AS value
                FROM attn_{role} AS a
                JOIN attn_{role} AS b ON b.token_index = a.token_index
                  AND b.feature_index = a.feature_index +
                      CASE WHEN a.feature_index % ? < ? THEN ? ELSE -? END
                JOIN attn_positions AS p ON p.token_index = a.token_index
                JOIN attn_frequencies AS f ON f.plane_index = a.feature_index % ?""",
                (head_dim, head_dim // 2, head_dim, head_dim // 2,
                 head_dim // 2, head_dim // 2, head_dim // 2))
            collect(role + "_rot", "attn_" + role + "_rot",
                    ("token_index", "feature_index"), (tokens, widths[role]))
        q_table, k_table = "attn_q_rot", "attn_k_rot"
    session.execute(f"""CREATE TEMP TABLE attn_scores AS
        SELECT m.query_head, q.token_index AS query_token, k.token_index AS key_token,
               SUM(q.value*k.value) / wr_sqrt(?) AS value
        FROM {q_table} AS q
        JOIN attn_head_map AS m ON m.query_head = CAST(q.feature_index / ? AS INTEGER)
        JOIN {k_table} AS k ON CAST(k.feature_index / ? AS INTEGER) = m.kv_head
             AND k.feature_index % ? = q.feature_index % ?
        GROUP BY m.query_head, q.token_index, k.token_index""",
        (head_dim, head_dim, head_dim, head_dim, head_dim))
    score_columns = ("query_head", "query_token", "key_token")
    score_shape = (query_heads, tokens, tokens)
    collect("scores", "attn_scores", score_columns, score_shape)
    mask = "WHERE key_token <= query_token" if causal else ""
    session.execute(f"CREATE TEMP TABLE attn_allowed AS SELECT * FROM attn_scores {mask}")
    session.execute("""CREATE TEMP TABLE attn_maxima AS
        SELECT query_head,query_token,MAX(value) AS value FROM attn_allowed
        GROUP BY query_head,query_token""")
    session.execute("""CREATE TEMP TABLE attn_shifted AS
        SELECT a.query_head,a.query_token,a.key_token,a.value-m.value AS value
        FROM attn_allowed AS a JOIN attn_maxima AS m
          ON m.query_head=a.query_head AND m.query_token=a.query_token""")
    # Allowed causal tensors are ragged, so validate their scalar values directly.
    for (value,) in session.db.execute("SELECT value FROM attn_shifted"):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("nonfinite softmax score shift")
    session.execute("""CREATE TEMP TABLE attn_exponentials AS
        SELECT query_head,query_token,key_token,wr_exp(value) AS value FROM attn_shifted""")
    session.execute("""CREATE TEMP TABLE attn_denominators AS
        SELECT query_head,query_token,SUM(value) AS value FROM attn_exponentials
        GROUP BY query_head,query_token""")
    for (value,) in session.db.execute("SELECT value FROM attn_denominators"):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid softmax denominator")
    session.execute("""CREATE TEMP TABLE attn_probabilities AS
        SELECT s.query_head,s.query_token,s.key_token,
               CASE WHEN e.key_token IS NULL THEN 0.0 ELSE e.value/d.value END AS value
        FROM attn_scores AS s
        LEFT JOIN attn_exponentials AS e ON e.query_head=s.query_head
          AND e.query_token=s.query_token AND e.key_token=s.key_token
        JOIN attn_denominators AS d ON d.query_head=s.query_head AND d.query_token=s.query_token""")
    collect("probabilities", "attn_probabilities", score_columns, score_shape)
    session.execute("""CREATE TEMP TABLE attn_head_outputs AS
        SELECT p.query_token AS token_index,p.query_head,
               v.feature_index % ? AS channel_index,SUM(p.value*v.value) AS value
        FROM attn_probabilities AS p
        JOIN attn_head_map AS m ON m.query_head=p.query_head
        JOIN attn_v AS v ON v.token_index=p.key_token
          AND CAST(v.feature_index / ? AS INTEGER)=m.kv_head
        GROUP BY p.query_token,p.query_head,v.feature_index % ?""", (head_dim, head_dim, head_dim))
    collect("head_outputs", "attn_head_outputs", ("token_index", "query_head", "channel_index"),
            (tokens, query_heads, head_dim))
    session.execute("""CREATE TEMP TABLE attn_concat AS
        SELECT token_index,query_head * ? + channel_index AS feature_index,value
        FROM attn_head_outputs""", (head_dim,))
    collect("concat", "attn_concat", ("token_index", "feature_index"), (tokens, query_heads * head_dim))
    session.execute("""CREATE TEMP TABLE attn_output AS
        SELECT x.token_index,w.output_index AS feature_index,
               SUM(x.value*w.value)+COALESCE(b.value,0.0) AS value
        FROM attn_concat AS x
        JOIN attn_weights AS w ON w.role='o' AND w.input_index=x.feature_index
        LEFT JOIN attn_weights AS b ON b.role='ob' AND b.output_index=w.output_index
        GROUP BY x.token_index,w.output_index,b.value""")
    collect("output", "attn_output", ("token_index", "feature_index"), (tokens, hidden))
    return {"stages": stages, "rows": rows, "row_columns": row_columns,
            "output_table": "attn_output",
            "output": stages["output"], "tensor_names": names,
            "dimensions": {"tokens": tokens, "hidden": hidden, "query_heads": query_heads,
                           "kv_heads": kv_heads, "head_dim": head_dim},
            "causal": causal, "rope_theta": theta, "position_ids": positions,
            "relative_position_convention": "key_position - query_position"}


def run_attention(db_path, model_id, inputs, *, query_heads, kv_heads, head_dim,
                  prefix="model.layers.0.self_attn.", q_bias=None, k_bias=None,
                  v_bias=None, o_bias=None, causal=True, position_ids=None,
                  rope_theta=None, rope_scaling=None):
    """Run tiny GQA attention from read-only SQLite scalar checkpoint rows.

    Inputs have shape [tokens, hidden]. With RoPE disabled, position_ids must
    be omitted. With plain RoPE enabled, positions default to 0..tokens-1;
    explicit positions must be integers in [0, 2^53-1]. Masking follows sequence
    order rather than numeric position IDs. Bias tensor names are opt-in.
    """
    with Session(db_path, model_id) as session:
        values = session.inputs("attention_inputs", inputs)
        result = attention(session, "attention_inputs", query_heads=query_heads,
                           kv_heads=kv_heads, head_dim=head_dim, prefix=prefix,
                           q_bias=q_bias, k_bias=k_bias, v_bias=v_bias, o_bias=o_bias,
                           causal=causal, position_ids=position_ids,
                           rope_theta=rope_theta, rope_scaling=rope_scaling)
        stages, rows = result.pop("stages"), result.pop("rows")
        return session.result(QUERY_VERSION, values, stages, rows, **result)
