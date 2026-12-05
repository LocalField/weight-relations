"""Read Qwen3's q/k RMSNorm gains plane by plane against the Lean classification.

Qwen3 normalizes each head's query and key, x / sqrt(mean(x^2) + eps), then
multiplies by a learned gain (``q_norm.weight``, ``k_norm.weight``), then applies
RoPE. ``WeightRelations.qknorm_gauge_int_iff`` (``formal/WeightRelations/QKNorm.lean``)
classifies the maps ``Q_h -> A Q_h``, ``K_g -> B K_g`` that preserve every score at
every integer offset, assuming nonzero gains, distinct RoPE angles in (0, pi) and
eps > 0. On each rotate_half plane (j, j + r/2) the gauge is

* ``circle``: a rotation by any angle, when ``|q[j]| == |q[j + r/2]|`` and
  ``|k[j]| == |k[j + r/2]|`` (both gains pair-symmetric);
* ``sign``: the identity or a half-turn, otherwise.

Gains are compared exactly as stored; BF16 and float32 values decode exactly
into float64. A zero gain or ``eps <= 0`` falls outside the theorem's hypotheses
and is reported as ``outside_theorem`` rather than classified.
"""
from dataclasses import dataclass

import numpy as np

from .rope import rope_frequencies

FORMAL_REFERENCE = "WeightRelations.qknorm_gauge_int_iff"
GAUGES = ("circle", "sign", "outside_theorem")


@dataclass(frozen=True)
class QKNormPlane:
    plane_index: int
    frequency: float
    q_gains: tuple[float, float]
    k_gains: tuple[float, float]
    q_relative_gap: float
    k_relative_gap: float
    q_pair_symmetric: bool
    k_pair_symmetric: bool
    gauge: str


def _relative_gap(a: float, b: float) -> float:
    largest = max(abs(a), abs(b))
    return 0.0 if largest == 0 else abs(abs(a) - abs(b)) / largest


def _gain_vector(name: str, gain) -> np.ndarray:
    values = np.asarray(gain)
    if values.ndim != 1 or values.size == 0 or values.size % 2:
        raise ValueError(f"{name} gain must be a nonempty vector of even length")
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError(f"{name} gain must be real")
    values = values.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} gain must be finite")
    return values


def classify_planes(q_gain, k_gain, theta: float, eps: float) -> list[QKNormPlane]:
    """Classify every rotate_half plane of one layer's q/k gains."""
    q, k = _gain_vector("q_norm", q_gain), _gain_vector("k_norm", k_gain)
    if q.shape != k.shape:
        raise ValueError("q_norm and k_norm gains must have the same length")
    half = q.size // 2
    frequencies = rope_frequencies(q.size, theta)
    planes = []
    for j in range(half):
        qa, qb, ka, kb = (float(x) for x in (q[j], q[j + half], k[j], k[j + half]))
        q_sym, k_sym = abs(qa) == abs(qb), abs(ka) == abs(kb)
        if eps <= 0 or 0.0 in (qa, qb, ka, kb):
            gauge = "outside_theorem"
        else:
            gauge = "circle" if q_sym and k_sym else "sign"
        planes.append(QKNormPlane(j, float(frequencies[j]), (qa, qb), (ka, kb),
                                  _relative_gap(qa, qb), _relative_gap(ka, kb), q_sym, k_sym, gauge))
    return planes


def gauge_pair(q_gain, k_gain, angles) -> tuple[np.ndarray, np.ndarray]:
    """The pair ``(A, B)`` of the classification for one rotation angle per plane.

    ``A = diag(q)^-1 R^T diag(q)`` and ``B = diag(k)^-1 R^T diag(k)``, where ``R``
    rotates plane j by ``angles[j]``. Both are orthogonal, and the pair preserves
    every score, exactly when every plane with a nonzero, non-half-turn angle has
    gauge ``circle`` (``WeightRelations.gainConj``).
    """
    q, k = _gain_vector("q_norm", q_gain), _gain_vector("k_norm", k_gain)
    angles = np.asarray(angles, dtype=np.float64)
    if q.shape != k.shape or angles.shape != (q.size // 2,):
        raise ValueError("need matching gains and one angle per plane")
    if np.any(q == 0) or np.any(k == 0):
        raise ValueError("gauge_pair requires nonzero gains")
    half = q.size // 2
    rotation = np.eye(q.size)
    for j, angle in enumerate(angles):
        c, s = np.cos(angle), np.sin(angle)
        rotation[j, j], rotation[j, j + half] = c, -s
        rotation[j + half, j], rotation[j + half, j + half] = s, c
    a = np.diag(1.0 / q) @ rotation.T @ np.diag(q)
    b = np.diag(1.0 / k) @ rotation.T @ np.diag(k)
    return a, b
