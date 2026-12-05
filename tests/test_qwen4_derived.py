"""Numerical checks of the derived (not Lean-proved) Qwen4 statements in docs/qwen4.md.

A head with QK-norm (gain 1 + w, RMS over the full head) and partial RoPE (first `ROT` dims, rotate_half pairs):
  - a rotation of a rotary plane whose q and k gains are both pair-symmetric preserves every score; one whose gains
    are not does not;
  - in the position-free block, an orthogonal mix of coordinates with equal |g_q g_k| preserves every score even when
    the individual gains differ; mixing unequal products, or a rotary with a position-free coordinate, does not;
  - with a sigmoid output gate between V and O, a diagonal V-side change (undone in O) preserves the head's output,
    a rotation does not.
"""
import numpy as np

HD, ROT, EPS = 8, 4, 1e-6
THETA = np.array([1.0, 0.31])                 # two rotary planes: pairs (0, 2) and (1, 3)


def rms(v):
    return v / np.sqrt(np.mean(v * v) + EPS)


def rope(v, pos):
    out = v.copy()
    h = ROT // 2
    c, s = np.cos(THETA * pos), np.sin(THETA * pos)
    x1, x2 = v[:h], v[h:ROT]
    out[:h] = x1 * c - x2 * s
    out[h:ROT] = x2 * c + x1 * s
    return out


def score(u, v, gq, gk, ps, pt, A=None, B=None):
    nu, nv = rms(u if A is None else A @ u), rms(v if B is None else B @ v)
    return float(rope(gq * nu, ps) @ rope(gk * nv, pt))


def gains():
    # plane 0 = (0, 2): both pair-symmetric in |g|; plane 1 = (1, 3): asymmetric.
    # position-free 4..7: |gq*gk| equal on (4, 5) with different individual gains; 6, 7 distinct.
    gq = np.array([1.3, 0.9, -1.3, 1.4, 1.2, 1.5, 0.8, 1.1])
    gk = np.array([0.7, 1.1, 0.7, 0.6, 1.25, 1.0, 1.3, 0.9])
    assert abs(abs(gq[4] * gk[4]) - abs(gq[5] * gk[5])) < 1e-15
    return gq, gk


def rot(i, j, phi):
    R = np.eye(HD)
    c, s = np.cos(phi), np.sin(phi)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def max_change(A, B, trials=40, seed=0):
    rng = np.random.default_rng(seed)
    gq, gk = gains()
    worst = 0.0
    for _ in range(trials):
        u, v = rng.normal(size=HD), rng.normal(size=HD)
        ps, pt = rng.integers(0, 50, size=2)
        worst = max(worst, abs(score(u, v, gq, gk, ps, pt, A, B) - score(u, v, gq, gk, ps, pt)))
    return worst


def gauge_from_X(X):
    """The QK-norm gauge pair for X in the RoPE commutant: A = D_q⁻¹ Xᵀ D_q, B = D_k⁻¹ X⁻¹ D_k (qknorm_gauge_iff)."""
    gq, gk = gains()
    Dq, Dk = np.diag(gq), np.diag(gk)
    return np.linalg.inv(Dq) @ X.T @ Dq, np.linalg.inv(Dk) @ np.linalg.inv(X) @ Dk


def orthogonal(M):
    return np.allclose(M @ M.T, np.eye(HD))


def test_circle_plane_rotation_is_a_symmetry():
    A, B = gauge_from_X(rot(0, 2, 0.7))          # |g| pair-symmetric on both sides (q signs differ: allowed)
    assert orthogonal(A) and orthogonal(B)
    assert max_change(A, B) < 1e-12


def test_asymmetric_plane_rotation_is_not():
    A, B = gauge_from_X(rot(1, 3, 0.7))
    assert not (orthogonal(A) and orthogonal(B))
    assert max_change(A, B) > 1e-3


def test_position_free_equal_products_mix():
    A = rot(4, 5, 0.9)
    gq, gk = gains()
    G = np.diag(gq * gk)
    B = np.linalg.inv(G) @ A @ G                 # derived: B = G⁻¹ A G (here = A on the tied pair)
    assert np.allclose(B @ B.T, np.eye(HD))
    assert max_change(A, B) < 1e-12


def test_position_free_unequal_products_do_not_mix():
    A = rot(6, 7, 0.9)
    assert max_change(A, A) > 1e-3


def test_rotary_and_position_free_do_not_mix():
    A = rot(0, 4, 0.9)
    assert max_change(A, A) > 1e-3


def test_sign_flips_are_symmetries_everywhere():
    S = np.diag([1, -1, 1, -1, -1, 1, -1, 1.0])  # rotary pairs flipped together: (0,2) +,+ ; (1,3) -,-
    assert max_change(S, S) < 1e-12


def test_gated_output_allows_diagonal_not_rotation():
    rng = np.random.default_rng(1)
    d, D = 6, 5
    WO, WG = rng.normal(size=(D, d)), rng.normal(size=(d, D))
    sig = lambda z: 1 / (1 + np.exp(-z))
    out = lambda WO, A, v, x: WO @ (sig(WG @ x) * (A @ v))
    Dg = np.diag(rng.uniform(0.5, 2.0, size=d))
    R = np.linalg.qr(rng.normal(size=(d, d)))[0]
    dmax = rmax = 0.0
    for _ in range(20):
        v, x = rng.normal(size=d), rng.normal(size=D)
        base = out(WO, np.eye(d), v, x)
        dmax = max(dmax, np.abs(out(WO @ np.linalg.inv(Dg), Dg, v, x) - base).max())
        rmax = max(rmax, np.abs(out(WO @ R.T, R, v, x) - base).max())
    assert dmax < 1e-12
    assert rmax > 1e-3
