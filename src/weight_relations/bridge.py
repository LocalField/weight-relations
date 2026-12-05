"""Read-only JSONL evidence adapter for a future Lean/RDF harness.

Source databases are never initialized or migrated by this module.
"""
import json
import sqlite3
from pathlib import Path


_STAT_COLUMNS = (
    "rank", "rank_tolerance", "structural_rank_bound", "spectral_norm",
    "frobenius_norm", "nuclear_norm", "stable_rank", "effective_rank",
    "singular_values_json",
)


def _records(con, sql, parameters=()):
    cursor = con.execute(sql, parameters)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _measurement(row):
    result = {name: row[name] for name in _STAT_COLUMNS[:-1]}
    result["singular_values"] = json.loads(row["singular_values_json"])
    return result


QKNORM_SCOPE = "weight_only_qknorm_delta0"


def _gauge_contract(ir_version, kind, scope=None):
    if ir_version == "operator_ir_v1":
        return "paired_head_factorization_product_v1"
    if ir_version == "operator_ir_v2":
        if kind == "qk":
            # Qwen3: orthogonal per-plane rotations in the gain frames, not the plain commutant.
            return "rope_qknorm_gauge_v1" if scope == QKNORM_SCOPE else "rope_qk_commutant_v2"
        return "paired_head_factorization_product_v2"
    raise ValueError(f"unsupported operator IR version: {ir_version}")


def _qk_norm_planes(con, model_id):
    """Each layer's q/k-norm gain classification; empty for databases without the table."""
    try:
        rows = _records(con, """SELECT * FROM qk_norm_planes WHERE model_id=?
                        ORDER BY layer, plane_index""", (model_id,))
    except Exception:  # sqlite3.OperationalError / duckdb.CatalogException: no such table
        return {}
    layers = {}
    for row in rows:
        if row["verification_status"] != "exact_gain_comparison":
            raise ValueError("q/k-norm plane evidence must remain exact_gain_comparison")
        layers.setdefault(row["layer"], []).append({
            "plane_index": row["plane_index"], "frequency": row["frequency"],
            "q_gains": [row["q_gain_first"], row["q_gain_second"]],
            "k_gains": [row["k_gain_first"], row["k_gain_second"]],
            "q_relative_gap": row["q_relative_gap"], "k_relative_gap": row["k_relative_gap"],
            "q_pair_symmetric": bool(row["q_pair_symmetric"]),
            "k_pair_symmetric": bool(row["k_pair_symmetric"]),
            "gauge": row["gauge"], "formal_reference": row["formal_reference"],
        })
    return layers


def _sectors(con, model_id):
    """Group the two component measurements without mixing conventions."""
    rows = _records(con, """SELECT * FROM rope_sectors WHERE model_id=?
                    ORDER BY layer, query_head, normalization, plane_index, component""", (model_id,))
    groups = {}
    for row in rows:
        if row["verification_status"] != "numerical_only":
            raise ValueError("sector evidence must remain numerical_only")
        key = (row["layer"], row["query_head"], row["kv_head"], row["normalization"])
        planes = groups.setdefault(key, {})
        plane = planes.setdefault(row["plane_index"], {
            "plane_index": row["plane_index"], "frequency": row["frequency"],
        })
        component = row["component"]
        if component not in ("cosine", "sine") or component in plane:
            raise ValueError("invalid or duplicate RoPE sector component")
        if plane["frequency"] != row["frequency"]:
            raise ValueError("RoPE sector components disagree on frequency")
        plane[component] = _measurement(row)
    for planes in groups.values():
        if any("cosine" not in plane or "sine" not in plane for plane in planes.values()):
            raise ValueError("RoPE sector is missing its cosine or sine measurement")
    return {key: list(planes.values()) for key, planes in groups.items()}


def export_evidence(db_path: str | Path, output: str | Path, model_id: str) -> int:
    """Export scoped numerical measurements, including unmigrated v0.1 rows."""
    path, dest = Path(db_path), Path(output)
    if dest.resolve() == path.resolve() or (dest.exists() and path.exists() and dest.samefile(path)):
        raise ValueError("evidence output must differ from the source database")
    if path.suffix == ".duckdb":
        try:
            import duckdb  # type: ignore
        except ImportError as exc:
            raise RuntimeError("DuckDB backend requires pip install -e '.[duckdb]'") from exc
        con = duckdb.connect(str(path), read_only=True)
    else:
        con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        models = _records(con, """SELECT architecture, config_sha256, checkpoint_sha256,
                          hidden_size, head_dim FROM models WHERE model_id=?""", (model_id,))
        if not models:
            raise ValueError(f"unknown model_id: {model_id}")
        model = models[0]
        circuit_columns = {column[0] for column in con.execute("SELECT * FROM circuits LIMIT 0").description}
        pair_columns = {column[0] for column in con.execute("SELECT * FROM operator_pairs LIMIT 0").description}
        modern = "normalization" in circuit_columns
        if modern != ("normalization" in pair_columns):
            raise ValueError("circuits and operator_pairs have incompatible normalization schemas")
        normalization_order = ", c.normalization" if modern else ""
        if modern:
            context = """c.normalization, c.structural_rank_bound,
                         p.normalization_tensor, p.relative_position"""
            normalization_join = "AND c.normalization=p.normalization"
            sectors = _sectors(con, model_id)
            gain_planes = _qk_norm_planes(con, model_id)
        else:
            # Add context in the output without changing the historical database.
            context = """'unfolded' AS normalization,
                         min(m.hidden_size,m.head_dim) AS structural_rank_bound,
                         NULL AS normalization_tensor,
                         CASE WHEN c.kind='qk' THEN 0 ELSE NULL END AS relative_position"""
            if path.suffix == ".duckdb":
                context = context.replace("min(m.hidden_size,m.head_dim)", "least(m.hidden_size,m.head_dim)")
            normalization_join = ""
            sectors = {}
            gain_planes = {}
        rows = _records(con, f"""SELECT c.layer, c.kind, c.query_head, c.kv_head,
                         c.rank, c.rank_tolerance, c.spectral_norm, c.frobenius_norm,
                         c.nuclear_norm, c.stable_rank, c.effective_rank,
                         c.singular_values_json, c.scope, c.verification_status,
                         p.left_tensor, p.left_slice, p.right_tensor, p.right_slice,
                         p.product, p.gauge_rule, p.assumptions_json, p.ir_version,
                         {context}
                         FROM circuits c JOIN operator_pairs p
                         ON c.model_id=p.model_id AND c.layer=p.layer
                         AND c.kind=p.kind AND c.query_head=p.query_head
                         AND c.kv_head=p.kv_head {normalization_join}
                         JOIN models m ON c.model_id=m.model_id
                         WHERE c.model_id=?
                         ORDER BY c.layer, c.kind, c.query_head{normalization_order}""", (model_id,))
        payloads = []
        for row in rows:
            if row["verification_status"] != "numerical_only":
                raise ValueError("circuit evidence must remain numerical_only")
            assumptions = json.loads(row["assumptions_json"])
            context_fields = {name: row[name] for name in (
                "normalization", "normalization_tensor", "relative_position", "ir_version")}
            left = {"tensor": row["left_tensor"], "selection": row["left_slice"]}
            right = {"tensor": row["right_tensor"], "selection": row["right_slice"]}
            payload = {
                "schema_version": "0.2.0", "kind": "numerical_observation",
                "subject": {"model_id": model_id, "architecture": model["architecture"],
                            "config_sha256": model["config_sha256"],
                            "checkpoint_sha256": model["checkpoint_sha256"],
                            "layer": row["layer"], "circuit": row["kind"],
                            "query_head": row["query_head"], "kv_head": row["kv_head"]},
                "operator": f"({left['tensor']}::{left['selection']}) @ ({right['tensor']}::{right['selection']})",
                "operator_ir": {
                    "left": left, "right": right, "composition": row["product"],
                    "paired_factorization_rule": row["gauge_rule"],
                    "assumptions": assumptions, **context_fields,
                },
                **context_fields,
                "scope": row["scope"],
                "gauge_contract": _gauge_contract(row["ir_version"], row["kind"], row["scope"]),
                "assumptions": assumptions + [
                    "numerical diagnostics only; no Lean certification",
                    "not a claim of full model functional equivalence",
                ],
                "measurement": _measurement(row),
                "evidence_kind": "numerical", "verification_status": "numerical_only",
                "formal_status": "not_submitted_to_lean",
            }
            if row["kind"] == "qk":
                key = (row["layer"], row["query_head"], row["kv_head"], row["normalization"])
                payload["rope_sectors"] = sectors.get(key, []) if row["ir_version"] == "operator_ir_v2" else []
                if row["scope"] == QKNORM_SCOPE:
                    if row["layer"] not in gain_planes:
                        raise ValueError("Qwen3 QK evidence requires its layer's qk_norm_planes")
                    payload["qk_norm_planes"] = gain_planes[row["layer"]]
            payloads.append(payload)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as handle:
            for payload in payloads:
                handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        return len(payloads)
    finally:
        con.close()
