"""A single tiny Qwen2-style decoder block expressed as SQL operations."""
import hashlib
import json
import math
from numbers import Integral, Real

from .sql_runtime import Session


def _collect(session, table, label, tokens, width):
    rows = session.execute(f"""SELECT '{label}' AS stage,token_index,feature_index,value
        FROM {table} ORDER BY token_index,feature_index""").fetchall()
    if len(rows) != tokens * width:
        raise ValueError(f"incomplete SQL stage: {label}")
    dense = [[] for _ in range(tokens)]
    values = []
    for index, (_, token, feature, value) in enumerate(rows):
        if (token, feature) != divmod(index, width):
            raise ValueError(f"invalid SQL coordinates: {label}")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"nonfinite SQL stage: {label}")
        dense[token].append(float(value))
        values.append([token, feature, float(value)])
    return dense, values


def _config(session):
    row = session.db.execute("""SELECT contents,sha256 FROM main.checkpoint_assets
        WHERE model_id=? AND file_name='config.json'""", (session.model_id,)).fetchone()
    if row is None or not isinstance(row[0], bytes):
        raise ValueError("decoder execution requires an archived config.json")
    if hashlib.sha256(row[0]).hexdigest() != row[1]:
        raise ValueError("archived config.json hash mismatch")
    try:
        config = json.loads(row[0])
    except (ValueError, UnicodeError) as exc:
        raise ValueError("invalid archived config.json") from exc
    if not isinstance(config, dict) or config.get("model_type") != "qwen2":
        raise ValueError("decoder execution supports Qwen2-style configs only")
    for key in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"invalid decoder config: {key}")
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    if hidden % heads or heads % config["num_key_value_heads"]:
        raise ValueError("invalid decoder head dimensions or GQA grouping")
    if (type(config.get("head_dim", hidden // heads)) is not int
            or config.get("head_dim", hidden // heads) != hidden // heads):
        raise ValueError("decoder head_dim must equal hidden_size / num_attention_heads")
    if config.get("hidden_act", "silu") != "silu":
        raise ValueError("decoder supports the SiLU gated MLP only")
    if config.get("use_sliding_window", False) or config.get("rope_scaling") is not None:
        raise ValueError("decoder supports full causal attention and plain RoPE only")
    # Transformers 5 saves plain RoPE in rope_parameters. Preserve and verify
    # that original asset; normalize only this in-memory interpretation.
    rope_parameters = config.get("rope_parameters")
    if rope_parameters is not None:
        if (not isinstance(rope_parameters, dict)
                or rope_parameters.get("rope_type", "default") != "default"
                or set(rope_parameters) - {"rope_type", "rope_theta"}
                or "rope_theta" not in rope_parameters):
            raise ValueError("decoder supports plain/default rope_parameters only")
        parameter_theta = rope_parameters["rope_theta"]
        if "rope_theta" in config and config["rope_theta"] != parameter_theta:
            raise ValueError("conflicting legacy and rope_parameters theta")
        config["rope_theta"] = parameter_theta
    layer_types = config.get("layer_types")
    if layer_types is not None and (not isinstance(layer_types, list) or not layer_types
            or any(kind != "full_attention" for kind in layer_types)):
        raise ValueError("decoder layer_types must list full_attention layers only")
    for key, default, lower in (("rms_norm_eps", 1e-6, 0), ("rope_theta", 10000.0, 1)):
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"invalid decoder config: {key}")
        try:
            value = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"invalid decoder config: {key}") from exc
        if not math.isfinite(value) or value <= lower:
            raise ValueError(f"invalid decoder config: {key}")
        config[key] = value
    return config, row[1]


def _norm(session, source, target, role, epsilon, width):
    session.execute(f"""CREATE TEMP TABLE {target}_scales AS
        SELECT token_index,0 AS feature_index,
               wr_sqrt(SUM(value*value) / ? + ?) AS value
        FROM {source} GROUP BY token_index""", (width, epsilon))
    session.execute(f"""CREATE TEMP TABLE {target} AS
        SELECT x.token_index,x.feature_index,x.value / scale.value * gamma.value AS value
        FROM {source} AS x
        JOIN {target}_scales AS scale ON scale.token_index=x.token_index
        JOIN dec_weights AS gamma ON gamma.role=? AND gamma.output_index=x.feature_index""", (role,))


def run_decoder_block(db_path, model_id, inputs, *, layer=0, position_ids=None):
    """Evaluate one causal Qwen2-style block from a validated SQL archive.

    Inputs are [tokens, hidden] residual vectors; no embedding, tokenization,
    KV cache or language-model head is included. The archived config selects
    dimensions, plain RoPE frequencies and RMSNorm epsilon. All neural
    arithmetic, including both norms and SwiGLU, takes place in SQLite.
    """
    from .attention import attention

    if isinstance(layer, bool) or not isinstance(layer, Integral) or layer < 0:
        raise ValueError("layer must be a nonnegative integer")
    layer = int(layer)
    with Session(db_path, model_id) as session:
        config, config_hash = _config(session)
        layers = config.get("num_hidden_layers")
        if layers is not None and (type(layers) is not int or layers <= layer):
            raise ValueError("layer is outside the archived config")
        hidden, middle = config["hidden_size"], config["intermediate_size"]
        prefix = f"model.layers.{layer}."
        roles = {
            "norm1": (prefix + "input_layernorm.weight", [hidden]),
            "norm2": (prefix + "post_attention_layernorm.weight", [hidden]),
            "gate": (prefix + "mlp.gate_proj.weight", [middle, hidden]),
            "up": (prefix + "mlp.up_proj.weight", [middle, hidden]),
            "down": (prefix + "mlp.down_proj.weight", [hidden, middle]),
        }
        for role, (name, expected) in roles.items():
            if session.tensor(name)[0] != expected:
                raise ValueError(f"incompatible decoder {role} shape")
        values = session.inputs("dec_inputs", inputs)
        tokens = len(values)
        if len(values[0]) != hidden:
            raise ValueError("input width differs from archived hidden_size")
        session.execute("CREATE TEMP TABLE dec_context(model_id TEXT)")
        session.execute("INSERT INTO dec_context VALUES (?)", (model_id,))
        session.execute("""CREATE TEMP TABLE dec_layout(
            role TEXT PRIMARY KEY,tensor_name TEXT,columns INTEGER)""")
        for role, (name, shape) in roles.items():
            session.execute("INSERT INTO dec_layout VALUES (?,?,?)",
                            (role, name, shape[1] if len(shape) == 2 else 1))
        session.execute("""CREATE TEMP VIEW dec_weights AS
            SELECT layout.role,CAST(w.element_index / layout.columns AS INTEGER) AS output_index,
                   w.element_index % layout.columns AS input_index,w.value
            FROM main.checkpoint_weights AS w
            JOIN dec_context AS context ON context.model_id=w.model_id
            JOIN dec_layout AS layout ON layout.tensor_name=w.tensor_name""")
        stages, rows, columns = {}, {}, {}

        def collect(table, label, width):
            stages[label], rows[label] = _collect(session, table, label, tokens, width)
            columns[label] = ["token_index", "feature_index", "value"]

        _norm(session, "dec_inputs", "dec_norm1", "norm1", config["rms_norm_eps"], hidden)
        collect("dec_norm1_scales", "input_rms_denominator", 1)
        collect("dec_norm1", "input_norm", hidden)
        biases = {}
        for projection in ("q", "k", "v", "o"):
            name = prefix + f"self_attn.{projection}_proj.bias"
            exists = session.db.execute("""SELECT 1 FROM main.checkpoint_tensors
                WHERE model_id=? AND tensor_name=?""", (model_id, name)).fetchone()
            biases[projection + "_bias"] = name if exists else None
        attn = attention(
            session, "dec_norm1", query_heads=config["num_attention_heads"],
            kv_heads=config["num_key_value_heads"],
            head_dim=hidden // config["num_attention_heads"], prefix=prefix + "self_attn.",
            causal=True, position_ids=position_ids, rope_theta=config["rope_theta"],
            rope_scaling=None, **biases)
        for label in attn["stages"]:
            name = "attention_output" if label == "output" else label
            stages[name] = attn["stages"][label]
            rows[name] = attn["rows"][label]
            columns[name] = attn["row_columns"][label]
        output_table = attn["output_table"]
        if not output_table.isidentifier():
            raise ValueError("invalid internal attention output table")
        collect(output_table, "attention_output", hidden)
        session.execute(f"""CREATE TEMP TABLE dec_post_attention AS
            SELECT x.token_index,x.feature_index,x.value+a.value AS value
            FROM dec_inputs AS x JOIN {output_table} AS a
              ON a.token_index=x.token_index AND a.feature_index=x.feature_index""")
        collect("dec_post_attention", "post_attention", hidden)
        _norm(session, "dec_post_attention", "dec_norm2", "norm2", config["rms_norm_eps"], hidden)
        collect("dec_norm2_scales", "post_attention_rms_denominator", 1)
        collect("dec_norm2", "post_attention_norm", hidden)
        for role in ("gate", "up"):
            session.execute(f"""CREATE TEMP TABLE dec_{role} AS
                SELECT x.token_index,w.output_index AS feature_index,SUM(x.value*w.value) AS value
                FROM dec_norm2 AS x JOIN dec_weights AS w
                  ON w.role=? AND w.input_index=x.feature_index
                GROUP BY x.token_index,w.output_index""", (role,))
            collect("dec_" + role, role, middle)
        session.execute("""CREATE TEMP TABLE dec_swiglu AS
            SELECT g.token_index,g.feature_index,
              (CASE WHEN g.value>=0 THEN g.value/(1.0+wr_exp(-g.value))
                    ELSE g.value*wr_exp(g.value)/(1.0+wr_exp(g.value)) END)*u.value AS value
            FROM dec_gate AS g JOIN dec_up AS u
              ON u.token_index=g.token_index AND u.feature_index=g.feature_index""")
        collect("dec_swiglu", "swiglu", middle)
        session.execute("""CREATE TEMP TABLE dec_down AS
            SELECT x.token_index,w.output_index AS feature_index,SUM(x.value*w.value) AS value
            FROM dec_swiglu AS x JOIN dec_weights AS w
              ON w.role='down' AND w.input_index=x.feature_index
            GROUP BY x.token_index,w.output_index""")
        collect("dec_down", "down", hidden)
        session.execute("""CREATE TEMP TABLE dec_output AS
            SELECT r.token_index,r.feature_index,r.value+d.value AS value
            FROM dec_post_attention AS r JOIN dec_down AS d
              ON d.token_index=r.token_index AND d.feature_index=r.feature_index""")
        collect("dec_output", "output", hidden)
        return session.result(
            "sql_qwen2_block_v1", values, stages, rows,
            output=stages["output"], row_columns=columns, layer=layer,
            dimensions={"tokens": tokens, "hidden": hidden, "intermediate": middle,
                        "query_heads": config["num_attention_heads"],
                        "kv_heads": config["num_key_value_heads"],
                        "head_dim": hidden // config["num_attention_heads"]},
            config_sha256=config_hash, rms_norm_eps=config["rms_norm_eps"],
            rope_theta=config["rope_theta"],
            position_ids=attn.get("position_ids"), attention_biases=biases,
            scope="single_qwen2_style_block_float64")
