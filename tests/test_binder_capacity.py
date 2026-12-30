"""Checks for prereg/binder-move-capacity.md W0 on synthetic arrays (and the real tokenizers if present)."""
from pathlib import Path

import numpy as np
import pytest

from weight_relations.binder_capacity import (
    EXISTS_TAIL, FORALL, PREFIX, check_token_facts, contrast_matrix, control_pairs, free_capacities,
    head_capacities, predicted_heads, rank_heads, registered_contrasts, residual_directions, TokenFacts)

D, H, KV, HD, V = 24, 6, 2, 4, 40


def _model(seed=0):
    rng = np.random.default_rng(seed)
    return dict(
        wu=rng.normal(size=(V, D)), gf=rng.uniform(0.5, 2.0, D), gl=rng.uniform(0.5, 2.0, D),
        wo=rng.normal(size=(D, H * HD)), wv=rng.normal(size=(KV * HD, D)))


def _caps(m, coeffs):
    r = residual_directions(m["wu"], m["gf"], coeffs)
    return head_capacities(r, m["wo"], m["wv"] * m["gl"][None, :], H, KV, HD)


def _explicit(m, coeffs):
    out = np.empty((coeffs.shape[0], H))
    for h in range(H):
        g = h // (H // KV)
        mh = m["wo"][:, h * HD:(h + 1) * HD] @ m["wv"][g * HD:(g + 1) * HD] @ np.diag(m["gl"])
        for k, c in enumerate(coeffs):
            out[k, h] = np.linalg.norm((m["gf"] * (m["wu"].T @ c)) @ mh)
    return out


def _coeffs(seed=1, k=5):
    return np.random.default_rng(seed).normal(size=(k, V))


def test_capacity_matches_explicit_product():
    m, c = _model(), _coeffs()
    assert np.allclose(_caps(m, c), _explicit(m, c), rtol=1e-12, atol=1e-12)


def test_folding_the_gains_changes_nothing():
    m, c = _model(), _coeffs()
    folded = dict(m, wu=m["wu"] * m["gf"][None, :], gf=np.ones(D), wv=m["wv"] * m["gl"][None, :], gl=np.ones(D))
    assert np.allclose(_caps(m, c), _caps(folded, c), rtol=1e-12)


def test_residual_rotation_preserves_capacity_but_not_coordinates():
    m, c = _model(), _coeffs()
    folded = dict(wu=m["wu"] * m["gf"][None, :], gf=np.ones(D), wv=m["wv"] * m["gl"][None, :], gl=np.ones(D),
                  wo=m["wo"])
    q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(D, D)))
    rotated = dict(folded, wu=folded["wu"] @ q.T, wo=q @ folded["wo"], wv=folded["wv"] @ q.T)
    assert np.allclose(_caps(folded, c), _caps(rotated, c), rtol=1e-10)
    f0 = free_capacities(folded["gf"], folded["wo"], folded["wv"], H, KV, HD)
    f1 = free_capacities(rotated["gf"], rotated["wo"], rotated["wv"], H, KV, HD)
    assert np.allclose(f0, f1, rtol=1e-10)
    # Vacuity witness: a coordinate readout of the same write is not invariant.
    def argmax_coords(mm):
        r = mm["wu"].T @ c[0]
        return [int(np.argmax(np.abs(r @ mm["wo"][:, h * HD:(h + 1) * HD] @ mm["wv"][(h // 3) * HD:(h // 3 + 1) * HD])))
                for h in range(H)]
    assert argmax_coords(folded) != argmax_coords(rotated)


def test_ov_gauge_per_kv_group_preserves_capacity():
    m, c = _model(), _coeffs()
    rng = np.random.default_rng(11)
    wo, wv = m["wo"].copy(), m["wv"].copy()
    for g in range(KV):
        a = rng.normal(size=(HD, HD)) + 3 * np.eye(HD)
        wv[g * HD:(g + 1) * HD] = a @ wv[g * HD:(g + 1) * HD]
        for h in range(g * (H // KV), (g + 1) * (H // KV)):
            wo[:, h * HD:(h + 1) * HD] = wo[:, h * HD:(h + 1) * HD] @ np.linalg.inv(a)
    gauged = dict(m, wo=wo, wv=wv)
    assert np.allclose(_caps(m, c), _caps(gauged, c), rtol=1e-9)
    assert np.allclose(free_capacities(m["gf"], m["wo"], m["wv"] * m["gl"], H, KV, HD),
                       free_capacities(m["gf"], wo, wv * m["gl"], H, KV, HD), rtol=1e-9)


def test_head_relabelling_permutes_capacities():
    m, c = _model(), _coeffs()
    perm = [2, 0, 1, 4, 5, 3]  # within each KV group
    wo = np.concatenate([m["wo"][:, p * HD:(p + 1) * HD] for p in perm], axis=1)
    assert np.allclose(_caps(dict(m, wo=wo), c), _caps(m, c)[:, perm], rtol=1e-12)


def test_free_capacity_is_the_spectral_norm():
    m = _model()
    f = free_capacities(m["gf"], m["wo"], m["wv"] * m["gl"], H, KV, HD)
    for h in range(H):
        g = h // (H // KV)
        mh = np.diag(m["gf"]) @ m["wo"][:, h * HD:(h + 1) * HD] @ m["wv"][g * HD:(g + 1) * HD] @ np.diag(m["gl"])
        assert f[h] == pytest.approx(np.linalg.norm(mh, 2), rel=1e-10)


def test_ranking_breaks_ties_by_layer_then_head():
    values = np.array([[1.0, 2.0, 2.0], [2.0, 0.0, 1.0]])
    assert rank_heads(values)[:3] == [(0, 1), (0, 2), (1, 0)]
    assert len(predicted_heads(np.zeros((7, 11)))) == 8  # ceil(0.1 * 77)


def test_registered_contrasts_and_controls():
    facts = TokenFacts(completions=tuple(range(300, 359)), prefix_symbols="", single_symbols="")
    pool = list(range(1000, 1300))
    pairs = control_pairs(pool)
    assert pairs == control_pairs(list(reversed(pool)))  # draw is from the sorted pool
    assert len(pairs) == 100 and all(a != b and a in pool and b in pool for a, b in pairs)
    ids, contrasts = registered_contrasts(facts, pairs)
    coeffs = contrast_matrix(ids, contrasts)
    assert coeffs.shape == (102, len(ids))
    assert np.allclose(coeffs.sum(axis=1), 0.0)  # every contrast is invariant to a constant logit shift
    assert coeffs[0, ids.index(FORALL)] == 1 and coeffs[0, ids.index(PREFIX)] == -1
    assert coeffs[1, ids.index(EXISTS_TAIL)] == 1 and coeffs[1, ids.index(300)] == pytest.approx(-1 / 59)


_HUB = Path.home() / ".cache/huggingface/hub"
_TOKENIZERS = sorted(str(p) for m in ("models--Goedel-LM--Goedel-Formalizer-V2-8B",
                                      "models--stepfun-ai--StepFun-Formalizer-7B")
                     for p in (_HUB / m).glob("snapshots/*/tokenizer.json"))


@pytest.mark.skipif(len(_TOKENIZERS) != 2, reason="both formalizer tokenizers not present locally")
def test_real_tokenizers_match_registration():
    tokenizers = pytest.importorskip("tokenizers")
    toks = [tokenizers.Tokenizer.from_file(p) for p in _TOKENIZERS]
    facts = check_token_facts(toks)
    assert len(facts.completions) == 59
    assert facts.single_symbols == "∀∈−∧≠≤≥"


# --- addendum W0b: scale-free alignment --------------------------------------------------------------

from weight_relations.binder_capacity import alignments, operator_norms  # noqa: E402


def _alpha(m, coeffs):
    r = residual_directions(m["wu"], m["gf"], coeffs)
    wv = m["wv"] * m["gl"][None, :]
    caps = head_capacities(r, m["wo"], wv, H, KV, HD)
    return alignments(caps, np.linalg.norm(r, axis=1), operator_norms(m["wo"], wv, H, KV, HD))


def test_alignment_is_bounded_and_reaches_one_on_the_top_singular_vector():
    m, c = _model(), _coeffs(k=20)
    a = _alpha(m, c)
    assert np.all(a >= 0) and np.all(a <= 1 + 1e-12)
    # Unembedding whose only row is the top left singular vector of head 0's write map (no gains).
    mh = m["wo"][:, :HD] @ m["wv"][:HD]
    top = np.linalg.svd(mh)[0][:, 0]
    one = dict(m, wu=np.vstack([top, np.zeros((V - 1, D))]), gf=np.ones(D), gl=np.ones(D))
    e0 = np.zeros((1, V)); e0[0, 0] = 1.0
    assert _alpha(one, e0)[0, 0] == pytest.approx(1.0, abs=1e-12)


def test_folding_gamma_f_keeps_alignment_but_changes_w0_free_norm():
    m, c = _model(), _coeffs()
    folded = dict(m, wu=m["wu"] * m["gf"][None, :], gf=np.ones(D))
    assert np.allclose(_alpha(m, c), _alpha(folded, c), rtol=1e-12)
    wv = m["wv"] * m["gl"][None, :]
    f_w0 = free_capacities(m["gf"], m["wo"], wv, H, KV, HD)
    f_w0_folded = free_capacities(folded["gf"], m["wo"], wv, H, KV, HD)
    assert not np.allclose(f_w0, f_w0_folded, rtol=1e-3)  # vacuity witness: W0's f_h moves under the fold


def test_alignment_survives_rotation_gauge_and_relabelling():
    m, c = _model(), _coeffs()
    folded = dict(m, wu=m["wu"] * m["gf"][None, :], gf=np.ones(D), wv=m["wv"] * m["gl"][None, :], gl=np.ones(D))
    base = _alpha(folded, c)
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(D, D)))
    rotated = dict(folded, wu=folded["wu"] @ q.T, wo=q @ folded["wo"], wv=folded["wv"] @ q.T)
    assert np.allclose(_alpha(rotated, c), base, rtol=1e-10)
    rng = np.random.default_rng(5)
    wo, wv = folded["wo"].copy(), folded["wv"].copy()
    for g in range(KV):
        a = rng.normal(size=(HD, HD)) + 3 * np.eye(HD)
        wv[g * HD:(g + 1) * HD] = a @ wv[g * HD:(g + 1) * HD]
        for h in range(g * (H // KV), (g + 1) * (H // KV)):
            wo[:, h * HD:(h + 1) * HD] = wo[:, h * HD:(h + 1) * HD] @ np.linalg.inv(a)
    assert np.allclose(_alpha(dict(folded, wo=wo, wv=wv), c), base, rtol=1e-9)
    perm = [1, 2, 0, 5, 3, 4]
    wo_p = np.concatenate([folded["wo"][:, p * HD:(p + 1) * HD] for p in perm], axis=1)
    assert np.allclose(_alpha(dict(folded, wo=wo_p), c), base[:, perm], rtol=1e-12)
