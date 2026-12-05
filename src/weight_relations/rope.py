"""Frequency-plane diagnostics for bias-free, unscaled Qwen2 RoPE scores.

For the ``rotate_half`` convention, plane j consists of rows j and j+r/2.
Its cosine and sine operators are Q_j.T @ K_j and Q_j.T @ J @ K_j,
where J = [[0, -1], [1, 0]]. Their weighted sum reconstructs Q.T @ R(delta)
@ K. These operators are invariant under paired invertible scaled rotations
within each plane. No claim of complete factorization invariants is made for
degenerate factors, or of a complete model symmetry including biases.

Only two-row factors are decomposed; no hidden-by-hidden operator is formed.
"""
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Iterator

import numpy as np

from .spectral import SpectralSummary, summarize


@dataclass(frozen=True)
class RoPESectorSummary:
    plane_index: int
    frequency: float
    cosine_summary: SpectralSummary
    sine_summary: SpectralSummary


def rope_frequencies(head_dim: int, theta: float = 10000.0) -> np.ndarray:
    """Return theta**(-2*j/head_dim) for the rotate_half frequency planes.

    Positive theta is enough to define these diagnostics. Characterizing the
    full RoPE commutant additionally requires distinct, nonaliased frequencies;
    for example, theta=1 gives repeated frequencies and a larger commutant.
    """
    if isinstance(head_dim, (bool, np.bool_)) or not isinstance(head_dim, Integral):
        raise ValueError("RoPE head_dim must be a positive even integer")
    if head_dim <= 0 or head_dim % 2:
        raise ValueError("RoPE head_dim must be a positive even integer")
    if isinstance(theta, (bool, np.bool_)) or not isinstance(theta, Real):
        raise ValueError("RoPE theta must be finite and positive")
    theta = float(theta)
    if not np.isfinite(theta) or theta <= 0:
        raise ValueError("RoPE theta must be finite and positive")
    with np.errstate(over="ignore", under="ignore"):
        frequencies = np.exp(-2.0 * np.arange(head_dim // 2) / head_dim * np.log(theta))
    if not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0):
        raise ValueError("RoPE frequencies must be representable as finite positive float64 values")
    return frequencies


def iter_rope_sectors(
    q: np.ndarray, k: np.ndarray, theta: float = 10000.0,
) -> Iterator[RoPESectorSummary]:
    """Yield thin-factor summaries for matching real (head_dim, hidden) Q/K.

    Inputs may already include folded input RMSNorm weights. The caller records
    that normalization scope; this function operates on the supplied factors.
    The sine convention corresponds to delta = key_position - query_position.
    """
    q, k = np.asarray(q), np.asarray(k)
    if q.ndim != 2 or k.shape != q.shape or q.shape[1] == 0:
        raise ValueError("RoPE Q and K must have matching nonempty (head_dim, hidden) shapes")
    if any(not np.issubdtype(value.dtype, np.number) or np.iscomplexobj(value) for value in (q, k)):
        raise ValueError("RoPE Q and K must contain real numeric weights")
    q, k = np.asarray(q, dtype=np.float64), np.asarray(k, dtype=np.float64)
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(k))):
        raise ValueError("nonfinite RoPE weights are not supported")
    frequencies = rope_frequencies(q.shape[0], theta)
    half = q.shape[0] // 2
    generator = np.array([[0.0, -1.0], [1.0, 0.0]])
    for plane_index, frequency in enumerate(frequencies):
        indices = [plane_index, plane_index + half]
        q_pair, k_pair = q[indices], k[indices]
        yield RoPESectorSummary(
            plane_index=plane_index,
            frequency=float(frequency),
            cosine_summary=summarize(q_pair.T, k_pair),
            sine_summary=summarize(q_pair.T, generator @ k_pair),
        )
