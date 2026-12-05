"""Pure checks of the registered predictor and descriptive statistics."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def experiment():
    path = Path(__file__).resolve().parents[1] / "examples" / "previous_token_experiment.py"
    spec = importlib.util.spec_from_file_location("previous_token_experiment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_average_tie_ranks(experiment):
    np.testing.assert_array_equal(experiment.ranks([30., 10., 10., 20.]), [3., .5, .5, 2.])


def test_spearman_handles_ties_without_pearson_on_raw_magnitudes(experiment):
    # The average-rank vectors are [0,1.5,1.5] and [0,1,2]. Their centered
    # inner product is 1.5 and norm product sqrt(3), giving sqrt(3)/2.
    assert experiment.correlation([1., 9., 9.], [10., 20., 1000.]) == pytest.approx(np.sqrt(3)/2)
    assert experiment.correlation([1., 3., 2.], [2., 6., 4.]) == pytest.approx(1.)
    assert experiment.correlation([1., 2., 3.], [9., 4., 1.]) == pytest.approx(-1.)


@pytest.mark.parametrize("left,right", [
    ([1., 1., 1.], [1., 2., 3.]),
    ([1., 2., 3.], [7., 7., 7.]),
    ([0.], [1.]),
    ([0., 0.], [0., 0.]),
])
def test_constant_rank_vectors_have_undefined_correlation(experiment, left, right):
    assert experiment.correlation(left, right) is None


def test_margin_uses_key_minus_query_sign_and_exact_registered_offsets(experiment):
    # p(delta)=cos(.1*(delta+1)) peaks exactly at delta=-1. Over the frozen
    # offsets -32..-2, the next-best value is cos(.1), at delta=-2.
    frequency = .1
    a = np.array([[np.cos(frequency)], [-np.cos(frequency)]])
    s = np.array([[-np.sin(frequency)], [np.sin(frequency)]])
    curves, margin = experiment.margins(a, s, np.array([frequency]))
    assert curves.shape == (2, 32)
    assert curves[0, -1] == pytest.approx(1.)
    assert curves[0, 0] == pytest.approx(np.cos(-3.1))
    assert margin[0] == pytest.approx(1-np.cos(.1))
    assert margin[0] > 0 and margin[1] < 0


def test_plane_controls_preserve_pairs_against_fixed_frequencies(experiment, monkeypatch):
    a = np.array([[1., 2., 4., 8.], [11., 12., 14., 18.]])
    s = 3*a + 100
    frequencies = np.array([1., .2, .05, .01])
    captured = []
    real_margins = experiment.margins

    def observe(shuffled_a, shuffled_s, fixed_frequencies):
        captured.append((shuffled_a.copy(), shuffled_s.copy(), fixed_frequencies.copy()))
        return real_margins(shuffled_a, shuffled_s, fixed_frequencies)

    monkeypatch.setattr(experiment, "margins", observe)
    first = experiment.plane_controls(a, s, frequencies)
    first_inputs = captured[:]
    captured.clear()
    second = experiment.plane_controls(a, s, frequencies)
    assert first == second
    assert np.asarray(first).shape == (100, 2)
    for (ca, cs, cf), (da, ds, df) in zip(first_inputs, captured):
        np.testing.assert_array_equal(cf, frequencies)
        np.testing.assert_array_equal(df, frequencies)
        np.testing.assert_array_equal(ca, da)
        np.testing.assert_array_equal(cs, ds)
        for head in range(len(a)):
            assert set(zip(ca[head], cs[head])) == set(zip(a[head], s[head]))
    assert any(not np.array_equal(ca, a) for ca, _, _ in captured)
    assert experiment.plane_controls(a, s, frequencies, seed=17) != first


def test_single_plane_control_is_the_same_predictor(experiment):
    a, s, frequencies = np.array([[2.], [-1.]]), np.array([[3.], [4.]]), np.array([.1])
    expected = experiment.margins(a, s, frequencies)[1].tolist()
    assert experiment.plane_controls(a, s, frequencies, repetitions=3) == [expected] * 3
