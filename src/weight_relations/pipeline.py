"""Index and analyze a Qwen2 or Qwen3 safetensors checkpoint, CPU only.

The claim boundary is intentionally narrow: QK/OV are weight-only
operators, not full transformer behavior. Biases, nonlinear normalization
denominators, softmax, masking and contextual activations are excluded.

Qwen3 adds per-head q/k RMSNorm gains before RoPE. Its QK operators always
fold those gains (without them the product is not invariant under the
QK-norm gauge), and each layer's gains are classified plane by plane in
``qk_norm_planes`` (see ``qk_norm.py``).
"""
import json
from pathlib import Path
import numpy as np
from .checkpoints import SafetensorsCheckpoint
from .spectral import gqa_kv_head, qk_circuit, ov_circuit, neuron_features
from .storage import connect_database, upsert
from .operator_ir import qk_pair, ov_pair
from .rope import iter_rope_sectors
from .qk_norm import FORMAL_REFERENCE, classify_planes

QK_NORM_PLANE_COLUMNS = (
    "model_id", "layer", "plane_index", "frequency", "q_gain_first", "q_gain_second",
    "k_gain_first", "k_gain_second", "q_relative_gap", "k_relative_gap",
    "q_pair_symmetric", "k_pair_symmetric", "gauge", "formal_reference", "scope",
    "verification_status")


STAT_COLUMNS = ("rank", "rank_tolerance", "structural_rank_bound", "spectral_norm",
                "frobenius_norm", "nuclear_norm", "stable_rank", "effective_rank",
                "singular_values_json")


def _statistics(summary):
    return (summary.rank, summary.tolerance, summary.structural_rank_bound,
            summary.spectral_norm, summary.frobenius_norm, summary.nuclear_norm,
            summary.stable_rank, summary.effective_rank, json.dumps(summary.singular_values))


def _norm_weights(model, name, hidden_size):
    try:
        gamma = model.tensor(name).astype(np.float64)
    except KeyError as exc:
        raise ValueError(f"folded normalization requires {name}; use normalization='unfolded' to omit it") from exc
    if gamma.shape != (hidden_size,) or not np.isfinite(gamma).all():
        raise ValueError(f"expected finite RMSNorm vector of length {hidden_size}: {name}")
    return gamma


def _head_norm_weights(model, name, head_dim):
    try:
        gain = model.tensor(name).astype(np.float64)
    except KeyError as exc:
        raise ValueError(f"qwen3 checkpoint is missing its q/k norm gain {name}") from exc
    if gain.shape != (head_dim,) or not np.isfinite(gain).all():
        raise ValueError(f"expected finite q/k norm vector of length {head_dim}: {name}")
    return gain


def ingest(checkpoint: str | Path, db_path: str | Path, model_id: str,
           max_layers: int | None = None, include_neurons: bool = True,
           hash_shards: bool = True, normalization: str = "folded") -> dict:
    if not model_id.strip():
        raise ValueError("model_id is required")
    if normalization not in ("folded", "unfolded"):
        raise ValueError("normalization must be folded or unfolded")
    model = SafetensorsCheckpoint(checkpoint)
    cfg = model.config
    stop = cfg.num_hidden_layers if max_layers is None else min(cfg.num_hidden_layers, max_layers)
    if stop < 0:
        raise ValueError("max_layers must be >= 0")
    db = connect_database(db_path)
    counts = {"layers": 0, "circuits": 0, "neurons": 0, "tensors": 0, "rope_sectors": 0}
    if cfg.qk_norm:
        counts["qk_norm_planes"] = 0
    try:
        prior = db.execute("SELECT config_sha256, checkpoint_sha256 FROM models WHERE model_id=?", (model_id,)).fetchone()
        if prior and prior[1] is None:
            measured = any(db.execute(f"SELECT 1 FROM {table} WHERE model_id=? LIMIT 1", (model_id,)).fetchone()
                           for table in ("circuits", "neurons", "rope_sectors", "weight_rows", "qk_norm_planes"))
            if measured:
                raise ValueError("model_id has unhashed measurements; use a new model_id to avoid mixing checkpoints")
        # Never replace an existing content fingerprint with an unchecked scan.
        checkpoint_hash = model.checkpoint_sha256() if hash_shards or (prior and prior[1]) else None
        if prior and (prior[0] != cfg.config_sha256 or
                      (checkpoint_hash is not None and prior[1] is not None and prior[1] != checkpoint_hash)):
            raise ValueError("model_id already refers to a different checkpoint; choose a new ID")
        db.execute("BEGIN TRANSACTION")
        upsert(db, "models", (
            "model_id", "architecture", "hidden_size", "query_heads", "kv_heads",
            "head_dim", "layers", "config_sha256", "checkpoint_sha256", "schema_version"),
            [(model_id, cfg.architecture, cfg.hidden_size, cfg.num_attention_heads,
              cfg.num_key_value_heads, cfg.head_dim, cfg.num_hidden_layers,
              cfg.config_sha256, checkpoint_hash, "0.2.0")])
        batch = []
        for name, shard, dtype, shape in model.describe():
            elements = 1
            for dim in shape:
                elements *= dim
            batch.append((model_id, name, shard, dtype, json.dumps(shape), elements))
        db.execute("DELETE FROM tensors WHERE model_id=?", (model_id,))
        upsert(db, "tensors", ("model_id", "name", "shard", "dtype", "shape_json", "n_elements"), batch)
        counts["tensors"] = len(batch)
        db.execute("COMMIT")
        h, kv, r, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size
        for layer in range(stop):
            prefix = f"model.layers.{layer}."
            attn = prefix + "self_attn."
            q = model.tensor(attn + "q_proj.weight")
            k = model.tensor(attn + "k_proj.weight")
            v = model.tensor(attn + "v_proj.weight")
            o = model.tensor(attn + "o_proj.weight")
            if q.shape != (h*r, d) or k.shape != (kv*r, d) or v.shape != (kv*r, d) or o.shape != (d, h*r):
                raise ValueError(f"incorrect Q/K/V/O shapes at layer {layer}")
            gamma = _norm_weights(model, prefix + "input_layernorm.weight", d) if normalization == "folded" else None
            planes = []
            if cfg.qk_norm:
                q_gain = _head_norm_weights(model, attn + "q_norm.weight", r)
                k_gain = _head_norm_weights(model, attn + "k_norm.weight", r)
                for plane in classify_planes(q_gain, k_gain, cfg.rope_theta, cfg.rms_norm_eps):
                    planes.append((model_id, layer, plane.plane_index, plane.frequency,
                                   *plane.q_gains, *plane.k_gains,
                                   plane.q_relative_gap, plane.k_relative_gap,
                                   int(plane.q_pair_symmetric), int(plane.k_pair_symmetric), plane.gauge,
                                   None if plane.gauge == "outside_theorem" else FORMAL_REFERENCE,
                                   "weight_only_qk_norm_gains", "exact_gain_comparison"))
            qk_scope = "weight_only_qknorm_delta0" if cfg.qk_norm else "weight_only_rope_delta0"
            sector_scope = "weight_only_qknorm_rope_sector" if cfg.qk_norm else "weight_only_rope_sector"
            rows = []
            pairs = []
            sectors = []
            for head in range(h):
                kv_head = gqa_kv_head(head, h, kv)
                qr = q[head*r:(head+1)*r, :]
                kr = k[kv_head*r:(kv_head+1)*r, :]
                vr = v[kv_head*r:(kv_head+1)*r, :]
                orow = o[:, head*r:(head+1)*r]
                if cfg.qk_norm:
                    # The gained kernel between normalized head vectors: always fold q/k gains.
                    qr, kr = q_gain[:, None] * qr, k_gain[:, None] * kr
                if gamma is not None:
                    # float64 multiplication avoids extra rounding when folding.
                    qr, kr, vr = qr * gamma, kr * gamma, vr * gamma
                pairs.extend((qk_pair(model_id, layer, head, kv_head, attn, r, normalization,
                                      qk_norm=cfg.qk_norm).sql_row(),
                              ov_pair(model_id, layer, head, kv_head, attn, r, normalization).sql_row()))
                for kind, summary in (("qk", qk_circuit(qr, kr)), ("ov", ov_circuit(orow, vr))):
                    rows.append((model_id, layer, kind, head, kv_head, normalization,
                                 *_statistics(summary),
                                 qk_scope if kind == "qk" else "weight_only_ov",
                                 "numerical_only", 0 if kind == "qk" else None))
                for sector in iter_rope_sectors(qr, kr, cfg.rope_theta):
                    for component, summary in (("cosine", sector.cosine_summary), ("sine", sector.sine_summary)):
                        sectors.append((model_id, layer, head, kv_head, normalization,
                                        sector.plane_index, component, sector.frequency,
                                        *_statistics(summary), sector_scope, "numerical_only"))
            nrows = []
            if include_neurons:
                mlp = prefix + "mlp."
                gate = model.tensor(mlp + "gate_proj.weight")
                up = model.tensor(mlp + "up_proj.weight")
                down = model.tensor(mlp + "down_proj.weight")
                if normalization == "folded":
                    mlp_gamma = _norm_weights(model, prefix + "post_attention_layernorm.weight", d)
                    gate, up = gate * mlp_gamma, up * mlp_gamma
                nrows = [(model_id, layer, i, gn, un, dn, cosine, "basis_dependent", normalization)
                         for i, gn, un, dn, cosine in neuron_features(gate, up, down)]
            # Commit a complete layer together on both SQL backends.
            db.execute("BEGIN TRANSACTION")
            try:
                upsert(db, "operator_pairs", (
                    "model_id", "layer", "kind", "query_head", "kv_head",
                    "left_tensor", "left_slice", "right_tensor", "right_slice",
                    "product", "middle_dim", "gauge_rule", "assumptions_json",
                    "ir_version", "normalization", "normalization_tensor", "relative_position"), pairs)
                upsert(db, "circuits", (
                    "model_id", "layer", "kind", "query_head", "kv_head", "normalization",
                    *STAT_COLUMNS, "scope", "verification_status", "relative_position"), rows)
                upsert(db, "rope_sectors", (
                    "model_id", "layer", "query_head", "kv_head", "normalization",
                    "plane_index", "component", "frequency", *STAT_COLUMNS,
                    "scope", "verification_status"), sectors)
                upsert(db, "neurons", (
                    "model_id", "layer", "neuron", "gate_in_norm", "up_in_norm",
                    "down_out_norm", "gate_up_cosine", "scope", "normalization"), nrows)
                upsert(db, "qk_norm_planes", QK_NORM_PLANE_COLUMNS, planes)
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
            if cfg.qk_norm:
                counts["qk_norm_planes"] += len(planes)
            counts["circuits"] += len(rows)
            counts["rope_sectors"] += len(sectors)
            counts["neurons"] += len(nrows)
            counts["layers"] += 1
        return counts
    finally:
        db.close()


def materialize_rows(checkpoint: str | Path, db_path: str | Path,
                     model_id: str, tensor_name: str, max_rows: int = 32) -> int:
    """Optional queryable raw matrix rows, JSON-encoded for SQL portability.

    The stored values are float32 interpretations; original dtype remains
    in the `tensors` catalog. Only the requested row range is decoded.
    """
    model = SafetensorsCheckpoint(checkpoint)
    rows = model.rows(tensor_name, max_rows)
    db = connect_database(db_path)
    try:
        existing = db.execute("SELECT config_sha256, checkpoint_sha256 FROM models WHERE model_id=?", (model_id,)).fetchone()
        if not existing:
            raise ValueError("ingest the model before materializing raw rows")
        if existing[0] != model.config.config_sha256:
            raise ValueError("model_id config hash differs from checkpoint")
        if existing[1] is None:
            raise ValueError("raw rows require a hashed checkpoint; ingest with hashing under a new model_id")
        if existing[1] is not None and existing[1] != model.checkpoint_sha256():
            raise ValueError("model_id checkpoint hash differs from source")
        records = ((model_id, tensor_name, i, json.dumps(row.tolist()), "raw_selected_rows")
                   for i, row in enumerate(rows))
        upsert(db, "weight_rows", (
            "model_id", "tensor_name", "row_index", "values_json", "scope"), records)
        if hasattr(db, "commit"):
            db.commit()
        return len(rows)
    finally:
        db.close()
