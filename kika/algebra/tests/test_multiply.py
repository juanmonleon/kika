"""The product of two tables, against its exact value between the nodes."""
import numpy as np
import pytest

import kika.algebra as A


def _worst(f, g, x, y, tol, floor, n=33):
    """The largest error of the table over what it is allowed, inside every panel."""
    lo, hi = x[:-1], x[1:]
    wide = hi > lo
    t = (np.arange(1, n) / n)[None, :]
    q = (lo[wide, None] + (hi - lo)[wide, None] * t).ravel()
    exact = A.evaluate(*f, q) * A.evaluate(*g, q)
    return np.max(np.abs(A.evaluate(x, y, 2, q) - exact) / (tol * np.abs(exact) + floor))


def test_the_product_of_two_linlin_tables_is_within_its_tolerance_everywhere():
    rng = np.random.default_rng(3)
    f = (np.sort(rng.uniform(1.0, 9.0, 40)), rng.uniform(0.0, 5.0, 40), 2)
    g = (np.sort(rng.uniform(0.0, 8.0, 25)), rng.uniform(-1.0, 2.0, 25), 2)
    x, y = A.multiply(f, g, tol=1e-3, floor=1e-9)
    assert (x[0], x[-1]) == (max(f[0][0], g[0][0]), min(f[0][-1], g[0][-1]))
    assert _worst(f, g, x, y, 1e-3, 1e-9) <= 1.0 + 1e-6


def test_the_chord_of_the_nodes_alone_is_far_off():
    f = g = ([0.0, 1.0], [0.0, 1.0], 2)
    x, y = A.multiply(f, g, tol=1e-3, floor=1e-12)
    assert _worst(f, g, x, y, 1e-3, 1e-12) <= 1.0 + 1e-6
    assert _worst(f, g, np.array([0.0, 1.0]), np.array([0.0, 1.0]), 1e-3, 1e-12) > 100
    assert len(x) < 600


def test_a_constant_factor_adds_no_points():
    f = (np.array([1.0, 2.0, 2.0, 5.0]), np.array([3.0, 1.0, 4.0, 0.0]), 2)
    x, y = A.multiply(f, ([1.0, 5.0], [0.25, 0.25], 2), tol=1e-3)
    assert np.array_equal(x, f[0]) and np.array_equal(y, 0.25 * f[1])


def test_a_step_of_either_table_stays_a_step():
    f = ([0.0, 4.0], [1.0, 1.0], 2)
    g = ([0.0, 1.0, 3.0, 4.0], [2.0, 5.0, 0.0, 0.0], 1)
    x, y = A.multiply(f, g, tol=1e-3)
    assert A.left_limit(x, y, 2, 1.0) == 2.0 and A.right_limit(x, y, 2, 1.0) == 5.0
    assert A.left_limit(x, y, 2, 3.0) == 5.0 and A.right_limit(x, y, 2, 3.0) == 0.0


def test_an_end_that_starts_with_a_step_is_read_from_inside():
    f = ([0.0, 1.0, 1.0, 2.0], [9.0, 9.0, 3.0, 3.0], 2)
    x, y = A.multiply(f, ([1.0, 2.0], [1.0, 1.0], 2), tol=1e-3)
    assert x[0] == 1.0 and y[0] == 3.0


@pytest.mark.parametrize("law", [3, 4, 5])
def test_log_laws_share_the_tolerance(law):
    f = ([1.0, 10.0, 100.0], [1.0, 50.0, 2.0], law)
    g = ([1.0, 30.0, 100.0], [0.2, 0.9, 0.4], 5)
    x, y = A.multiply(f, g, tol=1e-3)
    assert _worst(f, g, x, y, 1e-3, 0.0) <= 1.0 + 1e-6


def test_tables_that_share_no_interval_give_an_empty_table():
    x, y = A.multiply(([0.0, 1.0], [1.0, 1.0], 2), ([1.0, 2.0], [1.0, 1.0], 2))
    assert x.size == y.size == 0


def test_a_tolerance_that_is_not_positive_is_refused():
    with pytest.raises(ValueError):
        A.multiply(([0.0, 1.0], [1.0, 1.0], 2), ([0.0, 1.0], [1.0, 1.0], 2), tol=0.0)


def _sum(pairs, q):
    return sum(A.evaluate(*f, q, outside="zero") * A.evaluate(*g, q, outside="zero") for f, g in pairs)


def test_a_sum_of_products_is_within_its_tolerance_everywhere():
    rng = np.random.default_rng(5)
    pairs = []
    for lo, hi in ((0.0, 9.0), (2.0, 9.0), (3.0, 6.0)):
        pairs.append(tuple((np.r_[lo, np.sort(rng.uniform(lo, hi, n)), hi], rng.uniform(0.1, 5.0, n + 2), 2) for n in (30, 12)))
    x, y = A.add_products(pairs, tol=1e-3, floor=1e-9)
    lo, hi = x[:-1][np.diff(x) > 0], x[1:][np.diff(x) > 0]
    q = (lo[:, None] + (hi - lo)[:, None] * np.linspace(0.03, 0.97, 32)).ravel()
    exact = _sum(pairs, q)
    assert np.all(np.abs(A.evaluate(x, y, 2, q) - exact) <= 1.000001 * (1e-3 * exact + 1e-9))
    assert np.count_nonzero(x == 2.0) == np.count_nonzero(x == 6.0) == 2  # the edges of a term are steps of the sum


def test_a_small_term_of_a_sum_asks_for_no_points():
    ramp = ([0.0, 1.0], [0.0, 1.0], 2)
    flat = (([0.0, 1.0], [1.0e4, 1.0e4], 2), ([0.0, 1.0], [1.0, 1.0], 2))
    assert A.add_products([flat, (ramp, ramp)], tol=1e-3)[0].tolist() == [0.0, 1.0]
    assert A.multiply(ramp, ramp, tol=1e-3, floor=1e-6)[0].size > 10


def test_two_bends_that_cancel_ask_for_no_points():
    up, down, one = ([0.0, 1.0], [0.0, 1.0], 2), ([0.0, 1.0], [1.0, 0.0], 2), ([0.0, 1.0], [1.0, 1.0], 2)
    x, y = A.add_products([(up, up), (up, down)], tol=1e-3)  # x² + x(1 - x) = x
    assert x.tolist() == [0.0, 1.0] and y.tolist() == [0.0, 1.0]
    assert A.add_products([], tol=1e-3)[0].size == 0
    assert np.allclose(A.multiply(up, one, tol=1e-3)[1], [0.0, 1.0])
