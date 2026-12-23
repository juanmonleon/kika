"""``shares``: the parts of a sum come back from their fractions, between the nodes too."""
from __future__ import annotations

import numpy as np
import pytest

import kika.algebra as A


def _worst(tables, tol):
    """The worst relative error of fraction × sum over a dense probe of every interval."""
    x, f = A.shares(tables, tol)
    u, total = A.add(tables)
    nodes = np.unique(np.concatenate([x, u]))
    t = np.linspace(0.0, 1.0, 41)[1:-1]
    q = (nodes[:-1, None] + np.diff(nodes)[:, None] * t).ravel()
    worst = 0.0
    for table, row in zip(tables, f):
        true = A.evaluate(*table, q, outside="zero")
        got = A.evaluate(x, row, 2, q) * A.evaluate(u, total, 2, q)
        assert np.all(got[true == 0] == 0)
        worst = max(worst, np.max(np.abs(got - true)[true > 0] / true[true > 0]))
    return x, f, worst


@pytest.mark.parametrize("tol", [1e-2, 1e-3, 1e-5])
def test_each_part_comes_back_within_the_tolerance_and_not_far_below_it(tol):
    tables = [([1.0, 5.0, 20.0], [0.0, 3.0, 1.0], 2), ([2.0, 20.0], [0.0, 90.0], 2), ([1.0, 9.0, 20.0], [4.0, 0.0, 7.0], 2)]
    x, f, worst = _worst(tables, tol)
    assert 0.2 * tol < worst <= tol * (1 + 1e-9)
    assert np.allclose(f.sum(axis=0), 1.0, atol=1e-15)


def test_a_part_that_starts_or_ends_above_zero_makes_a_step():
    tables = [([1.0, 10.0], [2.0, 2.0], 2), ([3.0, 6.0], [2.0, 2.0], 2)]
    x, f = A.shares(tables, 1e-3)
    assert x.tolist() == [1.0, 3.0, 3.0, 6.0, 6.0, 10.0]
    assert f[1].tolist() == [0.0, 0.0, 0.5, 0.5, 0.0, 0.0]


def test_where_the_sum_vanishes_the_fractions_are_their_limits():
    # both rise from the same threshold, and meet a node where both are zero
    tables = [([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.0, 3.0], 2), ([1.0, 2.0, 3.0, 4.0], [0.0, 3.0, 0.0, 1.0], 2)]
    x, f, worst = _worst(tables, 1e-6)
    assert x.tolist() == [1.0, 2.0, 3.0, 3.0, 4.0]
    assert f[0].tolist() == [0.25, 0.25, 0.25, 0.75, 0.75]
    assert worst < 1e-15


def test_over_a_dark_interval_the_fractions_are_the_next_ones():
    tables = [([1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 0.0, 3.0], 2), ([1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 0.0, 1.0], 2)]
    x, f = A.shares(tables, 1e-3)
    assert x.tolist() == [1.0, 2.0, 2.0, 3.0, 4.0]
    assert f[0].tolist() == [0.5, 0.5, 0.75, 0.75, 0.75]
    assert A.shares([(t[0][:3], [0.0] * 3, 2) for t in tables])[0].size == 0


def test_a_logarithmic_part_keeps_the_tolerance():
    *_, worst = _worst([([1.0, 100.0], [1.0, 50.0], 5), ([1.0, 100.0], [30.0, 2.0], 2)], 1e-3)
    assert worst <= 1e-3


def test_what_it_refuses():
    with pytest.raises(ValueError, match="negative"):
        A.shares([([0.0, 1.0], [1.0, -1.0], 2)])
    with pytest.raises(ValueError, match="positive"):
        A.shares([([0.0, 1.0], [1.0, 1.0], 2)], tol=0.0)
