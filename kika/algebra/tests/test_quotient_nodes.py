"""``quotient_nodes``: a quotient of two lines read as a line, times its denominator."""
import numpy as np
import pytest

from kika.algebra import evaluate, quotient_nodes, union

T = np.linspace(0.0, 1.0, 41)


def _worst(x, n, d, more):
    u = union([x, more])
    nu, du = evaluate(x, n, 2, u), evaluate(x, d, 2, u)
    q = (u[:-1, None] + np.diff(u)[:, None] * T).ravel()
    product = evaluate(u, nu / du, 2, q) * evaluate(u, du, 2, q)
    return np.max(np.abs(product - evaluate(x, n, 2, q)) / np.abs(evaluate(x, n, 2, q)))


def test_the_product_gives_the_numerator_back():
    x, n, d = np.array([1.0, 2.0, 5.0, 6.0]), np.array([1.0, 30.0, 2.0, 2.0]), np.array([4.0, 1.0, 9.0, 9.0])
    assert _worst(x, n, d, np.zeros(0)) > 0.1
    more = quotient_nodes(x, n, d, 1e-3)
    assert 0.2e-3 < _worst(x, n, d, more) <= 1e-3
    assert not np.any(more > 5.0)


def test_a_proportional_or_constant_pair_needs_none():
    x, d = np.array([1.0, 2.0, 3.0]), np.array([1.0, 8.0, 3.0])
    assert quotient_nodes(x, 2.0 * d, d).size == 0
    assert quotient_nodes(x, d, np.full(3, 4.0)).size == 0


def test_a_step_is_not_split_and_a_change_of_sign_ends():
    x, n, d = np.array([1.0, 2.0, 2.0, 3.0]), np.array([1.0, 1.0, 9.0, -4.0]), np.array([1.0, 1.0, 6.0, 1.0])
    more = quotient_nodes(x, n, d, 1e-3)
    assert more.size and np.all(more > 2.0)


def test_what_it_refuses():
    for x, d, tol in (([2.0, 1.0], [1.0, 1.0], 1e-3), ([1.0, 2.0], [1.0, -1.0], 1e-3), ([1.0, 2.0], [1.0, 1.0], 0.0)):
        with pytest.raises(ValueError):
            quotient_nodes(x, [1.0, 1.0], d, tol)


def test_a_numerator_with_the_product_of_two_lines():
    x, g, h, d = np.array([1.0, 9.0]), np.array([1.0, 3.0]), np.array([5.0, 1.0]), np.array([2.0, 4.0])
    more = quotient_nodes(x, g * h, d, 1e-3, bend=-np.diff(g) * np.diff(h))
    u, q = union([x, more]), np.linspace(1.0, 9.0, 3001)
    def true(e):
        return evaluate(x, g, 2, e) * evaluate(x, h, 2, e)
    read = evaluate(u, true(u) / evaluate(x, d, 2, u), 2, q) * evaluate(x, d, 2, q)
    assert 0.2e-3 < np.max(np.abs(read / true(q) - 1.0)) <= 1e-3
