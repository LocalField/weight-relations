import numpy as np
import pytest

from weight_relations.rope import iter_rope_sectors, rope_frequencies
from weight_relations.spectral import gqa_kv_head


def _rotate_half_rope(factor, position, theta=10000.0):
    """Independent HF-style rotation oracle acting directly on factor rows."""
    head_dim = factor.shape[0]
    angle = position / theta ** (np.arange(0, head_dim, 2, dtype=float) / head_dim)
    cosine = np.concatenate([np.cos(angle), np.cos(angle)])[:, None]
    sine = np.concatenate([np.sin(angle), np.sin(angle)])[:, None]
    rotated_half = np.concatenate([-factor[head_dim // 2:], factor[:head_dim // 2]])
    return factor * cosine + rotated_half * sine


def _sector_matrices(q, k, plane):
    other = plane + q.shape[0] // 2
    cosine = np.outer(q[plane], k[plane]) + np.outer(q[other], k[other])
    sine = np.outer(q[other], k[plane]) - np.outer(q[plane], k[other])
    return cosine, sine


def _commutant(head_dim, rng):
    transform = np.zeros((head_dim, head_dim))
    for plane in range(head_dim // 2):
        other = plane + head_dim // 2
        angle = rng.uniform(-np.pi, np.pi)
        scale = rng.uniform(0.5, 2.0)
        a, b = scale * np.cos(angle), scale * np.sin(angle)
        transform[np.ix_([plane, other], [plane, other])] = [[a, -b], [b, a]]
    return transform


def test_rope_sector_summaries_match_dense_operators():
    rng = np.random.default_rng(36)
    q, k = rng.normal(size=(6, 9)), rng.normal(size=(6, 9))
    sectors = list(iter_rope_sectors(q, k, theta=2500.0))
    assert [sector.plane_index for sector in sectors] == [0, 1, 2]
    np.testing.assert_allclose([sector.frequency for sector in sectors],
                               2500.0 ** (-np.arange(3) / 3))
    for sector in sectors:
        dense = _sector_matrices(q, k, sector.plane_index)
        for summary, matrix in zip((sector.cosine_summary, sector.sine_summary), dense):
            np.testing.assert_allclose(summary.singular_values,
                                       np.linalg.svd(matrix, compute_uv=False)[:2],
                                       atol=1e-12, rtol=1e-12)
            assert summary.frobenius_norm == pytest.approx(np.linalg.norm(matrix), abs=1e-12)


@pytest.mark.parametrize("positions", [(0, 0), (3, 1), (17, 40), (500, 2)])
def test_frequency_sectors_reconstruct_relative_position_score(positions):
    rng = np.random.default_rng(37)
    q, k = rng.normal(size=(8, 11)), rng.normal(size=(8, 11))
    query_position, key_position = positions
    delta = key_position - query_position
    reconstructed = np.zeros((11, 11))
    for sector in iter_rope_sectors(q, k, theta=1234.0):
        cosine, sine = _sector_matrices(q, k, sector.plane_index)
        reconstructed += (np.cos(delta * sector.frequency) * cosine
                          + np.sin(delta * sector.frequency) * sine)
    direct = (_rotate_half_rope(q, query_position, theta=1234.0).T
              @ _rotate_half_rope(k, key_position, theta=1234.0))
    np.testing.assert_allclose(reconstructed, direct, atol=1e-11, rtol=1e-11)


def test_common_commutant_per_gqa_group_preserves_scores_and_sector_summaries():
    rng = np.random.default_rng(38)
    queries, keys = rng.normal(size=(4, 6, 9)), rng.normal(size=(2, 6, 9))
    transforms = [_commutant(6, rng) for _ in keys]
    transformed_keys = [np.linalg.solve(a.T, k) for a, k in zip(transforms, keys)]
    for head, q in enumerate(queries):
        group = gqa_kv_head(head, len(queries), len(keys))
        k = keys[group]
        transformed_q, transformed_k = transforms[group] @ q, transformed_keys[group]
        for query_position, key_position in [(0, 0), (3, 1), (17, 40), (500, 2)]:
            original = _rotate_half_rope(q, query_position).T @ _rotate_half_rope(k, key_position)
            changed = (_rotate_half_rope(transformed_q, query_position).T
                       @ _rotate_half_rope(transformed_k, key_position))
            np.testing.assert_allclose(changed, original, atol=1e-11, rtol=1e-11)
        for before, after in zip(iter_rope_sectors(q, k),
                                 iter_rope_sectors(transformed_q, transformed_k)):
            for original, changed in zip(_sector_matrices(q, k, before.plane_index),
                                         _sector_matrices(transformed_q, transformed_k, after.plane_index)):
                np.testing.assert_allclose(changed, original, atol=1e-12, rtol=1e-12)
            for original, changed in [(before.cosine_summary, after.cosine_summary),
                                       (before.sine_summary, after.sine_summary)]:
                np.testing.assert_allclose(changed.singular_values, original.singular_values,
                                           atol=1e-12, rtol=1e-12)
                assert changed.frobenius_norm == pytest.approx(original.frobenius_norm, abs=1e-12)


def test_generic_head_gauge_preserves_delta_zero_but_changes_rope_scores():
    rng = np.random.default_rng(39)
    q, k = rng.normal(size=(6, 9)), rng.normal(size=(6, 9))
    transform = rng.normal(size=(6, 6)) + 3.0 * np.eye(6)
    transformed_q, transformed_k = transform @ q, np.linalg.solve(transform.T, k)
    np.testing.assert_allclose(transformed_q.T @ transformed_k, q.T @ k,
                               atol=1e-12, rtol=1e-12)
    original = _rotate_half_rope(q, 3).T @ _rotate_half_rope(k, 1)
    changed = _rotate_half_rope(transformed_q, 3).T @ _rotate_half_rope(transformed_k, 1)
    assert np.linalg.norm(changed - original) > 1.0
    assert any(np.linalg.norm(changed - original) > 1.0
               for plane in range(3)
               for original, changed in zip(_sector_matrices(q, k, plane),
                                             _sector_matrices(transformed_q, transformed_k, plane)))


@pytest.mark.parametrize("head_dim", [0, -2, 1, 3, 2.0, True])
def test_invalid_rope_head_dimensions_are_rejected(head_dim):
    with pytest.raises(ValueError, match="positive even integer"):
        rope_frequencies(head_dim)


@pytest.mark.parametrize("theta", [0, -1, np.nan, np.inf, 1j, True])
def test_invalid_rope_theta_is_rejected(theta):
    with pytest.raises(ValueError, match="finite and positive"):
        rope_frequencies(4, theta)


@pytest.mark.parametrize("q,k", [
    (np.zeros((2, 3)), np.zeros((2, 4))),
    (np.zeros(2), np.zeros(2)),
    (np.zeros((2, 0)), np.zeros((2, 0))),
    (np.zeros((0, 3)), np.zeros((0, 3))),
    (np.zeros((3, 3)), np.zeros((3, 3))),
    (np.full((2, 3), np.nan), np.zeros((2, 3))),
    (np.zeros((2, 3)), np.full((2, 3), np.inf)),
    (np.zeros((2, 3), dtype=complex), np.zeros((2, 3))),
    (np.full((2, 3), "1"), np.zeros((2, 3))),
])
def test_invalid_rope_factors_are_rejected(q, k):
    with pytest.raises(ValueError):
        list(iter_rope_sectors(q, k))


def test_zero_sector_factors_have_zero_summaries():
    for sector in iter_rope_sectors(np.zeros((4, 7)), np.ones((4, 7))):
        for summary in (sector.cosine_summary, sector.sine_summary):
            assert summary.frobenius_norm == 0.0
            assert summary.effective_rank == 0.0
            assert summary.stable_rank == 0.0
