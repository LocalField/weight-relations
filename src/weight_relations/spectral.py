"""Finite-dimensional spectral diagnostics for paired operator factorizations.

For A ∈ R^(m×r) and B ∈ R^(r×n), nonzero singular values of AB
are equal to those of R_A R_B.T where A=Q_A R_A and
B.T=Q_B R_B are reduced QR factorizations. No m×n matrix is formed.

'Invariant' here means invariant under transformations preserving the
specified *product*, NOT arbitrary model reparameterizations.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SpectralSummary:
    """Product spectra with distinct numerical rank and dimensional bound.

    ``rank`` counts singular values above ``tolerance`` (float64 arithmetic
    precision), not a rank certified at the checkpoint's quantization scale.
    ``structural_rank_bound`` depends only on the factor dimensions.
    """
    singular_values: tuple[float, ...]
    rank: int
    structural_rank_bound: int
    frobenius_norm: float
    spectral_norm: float
    nuclear_norm: float
    stable_rank: float
    effective_rank: float
    tolerance: float


def thin_singular_values(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return singular values of left @ right without forming the product.

    left: (m, r), right: (r, n); assumes real-valued weights.
    The input dtype is promoted to float64 for the thin decomposition.
    """
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected a compatible rank-2 pair")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("nonfinite weights are not supported")
    if a.size == 0 or b.size == 0:
        return np.array([], dtype=np.float64)
    _, ra = np.linalg.qr(a, mode="reduced")
    _, rb = np.linalg.qr(b.T, mode="reduced")
    return np.linalg.svd(ra @ rb.T, compute_uv=False)


def summarize(left: np.ndarray, right: np.ndarray) -> SpectralSummary:
    values = thin_singular_values(left, right)
    # Observed output shape for relative numerical rank, not the thin core shape.
    m, n = left.shape[0], right.shape[1]
    top = float(values[0]) if len(values) else 0.0
    tol = float(max(m, n) * np.finfo(np.float64).eps * top)
    valid = values[values > tol]
    fro = float(np.linalg.norm(values))
    nuclear = float(np.sum(values))
    stable = float((fro / top)**2) if top > 0 else 0.0
    if nuclear > 0:
        p = values[values > 0] / nuclear
        erank = float(np.exp(-np.sum(p * np.log(p))))
    else:
        erank = 0.0
    return SpectralSummary(
        singular_values=tuple(map(float, values)), rank=int(len(valid)),
        structural_rank_bound=min(m, left.shape[1], n),
        frobenius_norm=fro, spectral_norm=top, nuclear_norm=nuclear,
        stable_rank=stable, effective_rank=erank, tolerance=tol,
    )


def qk_circuit(q: np.ndarray, k: np.ndarray) -> SpectralSummary:
    """Weight-only pre-RoPE Q^T K circuit: q,k are (head_dim, hidden)."""
    return summarize(q.T, k)


def ov_circuit(o: np.ndarray, v: np.ndarray) -> SpectralSummary:
    """Weight-only O V circuit: o=(hidden, head_dim), v=(head_dim,hidden)."""
    return summarize(o, v)


def gqa_kv_head(query_head: int, num_query_heads: int, num_kv_heads: int) -> int:
    if num_query_heads < 1 or num_kv_heads < 1 or num_query_heads % num_kv_heads:
        raise ValueError("grouped-query attention requires Hq divisible by Hkv")
    if not 0 <= query_head < num_query_heads:
        raise ValueError("query head out of range")
    return query_head // (num_query_heads // num_kv_heads)


def neuron_features(gate: np.ndarray, up: np.ndarray, down: np.ndarray):
    """SwiGLU per-neuron basis-dependent norms; not gauge invariants.

    gate/up = (intermediate, hidden), down = (hidden, intermediate).
    """
    gate = np.asarray(gate, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    down = np.asarray(down, dtype=np.float64)
    if gate.ndim != 2 or up.shape != gate.shape or down.shape != gate.T.shape:
        raise ValueError("incompatible SwiGLU tensor shapes")
    gn = np.linalg.norm(gate, axis=1)
    un = np.linalg.norm(up, axis=1)
    dn = np.linalg.norm(down, axis=0)
    dots = np.sum(gate * up, axis=1)
    cos = np.divide(dots, gn * un, out=np.zeros_like(dots), where=(gn * un) > 0)
    for i in range(gate.shape[0]):
        yield (i, float(gn[i]), float(un[i]), float(dn[i]), float(cos[i]))
