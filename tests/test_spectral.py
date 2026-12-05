import numpy as np
import pytest
from weight_relations.spectral import thin_singular_values, summarize, qk_circuit, ov_circuit, gqa_kv_head, neuron_features


def test_thin_svd_equals_dense_product():
    rng = np.random.default_rng(17)
    a = rng.standard_normal((21, 4))
    b = rng.standard_normal((4, 15))
    actual = thin_singular_values(a, b)
    expected = np.linalg.svd(a @ b, compute_uv=False)[:4]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("diagonal, expected_rank", [
    ([0., 0.], 0),
    ([1., 0.], 1),
    ([1., 1e-17], 1),
    ([1., 0.5], 2),
])
def test_numerical_rank_can_differ_from_structural_bound(diagonal, expected_rank):
    left = np.vstack((np.diag(diagonal), np.zeros((2, 2))))
    right = np.eye(2, 3)
    summary = summarize(left, right)
    assert summary.structural_rank_bound == 2
    assert summary.rank == expected_rank
    expected_tolerance = 4 * np.finfo(np.float64).eps * max(diagonal)
    assert summary.tolerance == expected_tolerance


def test_structural_rank_bound_accounts_for_output_dimensions():
    rng = np.random.default_rng(7)
    left, right = rng.normal(size=(2, 5)), rng.normal(size=(5, 4))
    summary = summarize(left, right)
    assert summary.structural_rank_bound == 2
    assert summary.rank == 2


def test_qk_circuit_preserved_under_paired_head_gl_change():
    rng = np.random.default_rng(1)
    q, k = rng.normal(size=(3, 9)), rng.normal(size=(3, 9))
    a = np.array([[1.4, 0.2, 0.1], [0.0, 0.8, 0.4], [0.2, 0.0, 1.1]])
    transformed_q = a @ q
    transformed_k = np.linalg.inv(a).T @ k
    np.testing.assert_allclose(q.T @ k, transformed_q.T @ transformed_k, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(qk_circuit(q, k).singular_values,
                               qk_circuit(transformed_q, transformed_k).singular_values,
                               rtol=1e-12, atol=1e-12)


def test_ov_circuit_preserved_under_paired_head_gl_change():
    rng = np.random.default_rng(3)
    o, v = rng.normal(size=(10, 3)), rng.normal(size=(3, 10))
    a = np.array([[2., 0., 0.], [0.2, 1.4, 0.], [0.2, -0.5, 1.]])
    np.testing.assert_allclose(o @ v, (o @ np.linalg.inv(a)) @ (a @ v), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ov_circuit(o, v).singular_values,
                               ov_circuit(o @ np.linalg.inv(a), a @ v).singular_values,
                               rtol=1e-12, atol=1e-12)


def test_gqa_mapping_and_errors():
    assert [gqa_kv_head(i, 14, 2) for i in range(14)] == [0]*7 + [1]*7
    with pytest.raises(ValueError):
        gqa_kv_head(4, 5, 2)


def test_neuron_features_are_basis_dependent_stats():
    g = np.ones((3, 4)); u = -np.ones((3, 4)); d = np.ones((4, 3))
    vals = list(neuron_features(g, u, d))
    assert len(vals) == 3
    assert vals[0][1] == 2
    assert vals[0][-1] == pytest.approx(-1)
