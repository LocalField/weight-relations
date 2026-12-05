"""Explicit factor sources, normalization and numerical-only contracts."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class OperatorPair:
    model_id: str
    layer: int
    kind: str
    query_head: int
    kv_head: int
    left_tensor: str
    left_slice: str
    right_tensor: str
    right_slice: str
    product: str
    middle_dim: int
    gauge_rule: str
    assumptions: tuple[str, ...]
    normalization: str
    normalization_tensor: str | None
    relative_position: int | None

    def sql_row(self):
        return (self.model_id, self.layer, self.kind, self.query_head,
                self.kv_head, self.left_tensor, self.left_slice,
                self.right_tensor, self.right_slice, self.product,
                self.middle_dim, self.gauge_rule,
                json.dumps(self.assumptions), "operator_ir_v2", self.normalization,
                self.normalization_tensor, self.relative_position)


def _normalization(attn_prefix, normalization):
    if normalization not in ("folded", "unfolded"):
        raise ValueError("normalization must be folded or unfolded")
    return attn_prefix.removesuffix("self_attn.") + "input_layernorm.weight" if normalization == "folded" else None


QKNORM_GAUGE_RULE = (
    "Q_h -> A Q_h; K_g -> B K_g; A = diag(q_norm)^-1 R^T diag(q_norm), "
    "B = diag(k_norm)^-1 R^T diag(k_norm); R a rotation (a_j^2+b_j^2=1) on each plane (j,j+r/2), "
    "b_j = 0 unless |q_norm| and |k_norm| are both pair-symmetric on plane j "
    "(Lean: WeightRelations.qknorm_gauge_int_iff)")


def qk_pair(model_id: str, layer: int, head: int, kv_head: int,
            attn_prefix: str, head_dim: int, normalization: str = "folded",
            qk_norm: bool = False) -> OperatorPair:
    r = head_dim
    gamma = _normalization(attn_prefix, normalization)
    left = f"rows[{head*r}:{(head+1)*r}].T"
    right = f"rows[{kv_head*r}:{(kv_head+1)*r}]"
    if qk_norm:
        left, right = f"{left} @ diag(q_norm)", f"diag(k_norm) @ {right}"
    if gamma:
        left, right = f"diag(gamma) @ {left}", f"{right} @ diag(gamma)"
    if qk_norm:
        return OperatorPair(
            model_id, layer, "qk", head, kv_head,
            attn_prefix + "q_proj.weight", left,
            attn_prefix + "k_proj.weight", right, "left @ right", r,
            QKNORM_GAUGE_RULE,
            ("bias-free; per-head RMS denominators, softmax and attention scaling excluded; "
             "circuit spectrum is delta=0 of the gained kernel only",
             "q_norm/k_norm gains are always folded: without them the product is not invariant "
             "under the QK-norm gauge",
             "the per-head RMS denominator removes each head's scale, so absolute spectra are not "
             "logit properties; ratios within a head are",
             "plain RoPE, distinct frequencies, rotate_half pairing (j,j+r/2)",
             "shared GQA K requires a common rotation within a query group",
             "folded spectra are invariant under consistent orthogonal residual changes; not arbitrary GL(D)"
             if gamma else "unfolded operators omit the input RMSNorm weights"),
            normalization, gamma, 0,
        )
    return OperatorPair(
        model_id, layer, "qk", head, kv_head,
        attn_prefix + "q_proj.weight", left,
        attn_prefix + "k_proj.weight", right, "left @ right", r,
        "Q_h -> A Q_h; K_g -> A^(-T) K_g; A invertible in the RoPE commutant; "
        "plane (j,j+r/2) blocks a_j I + b_j J, a_j^2+b_j^2 > 0",
        ("bias-free; softmax and attention scaling excluded; circuit spectrum is delta=0 only",
         "plain RoPE, distinct frequencies, rotate_half pairing (j,j+r/2)",
         "shared GQA K requires a common A within a query group",
         "commutant preserves all relative-position bilinear operators, not a whole-model proof",
         "folded spectra are invariant under consistent orthogonal residual changes; not arbitrary GL(D)"
         if gamma else "unfolded operators omit RMSNorm weights"),
        normalization, gamma, 0,
    )


def ov_pair(model_id: str, layer: int, head: int, kv_head: int,
            attn_prefix: str, head_dim: int, normalization: str = "folded") -> OperatorPair:
    r = head_dim
    gamma = _normalization(attn_prefix, normalization)
    right = f"rows[{kv_head*r}:{(kv_head+1)*r}]"
    if gamma:
        right += " @ diag(gamma)"
    return OperatorPair(
        model_id, layer, "ov", head, kv_head,
        attn_prefix + "o_proj.weight", f"cols[{head*r}:{(head+1)*r}]",
        attn_prefix + "v_proj.weight", right, "left @ right", r,
        "O_h -> O_h A^(-1); V_g -> A V_g; A invertible",
        ("attention weights, V bias and softmax excluded",
         "shared GQA V requires a common A within a query group",
         "folded spectra are invariant under consistent orthogonal residual changes; not arbitrary GL(D)"
         if gamma else "unfolded operators omit RMSNorm weights"),
        normalization, gamma, None,
    )
