import numpy as np
import pytest

from kika.algebra import chebyshev_basis, chebyshev_points


@pytest.mark.parametrize("n", [2, 3, 8, 13])
def test_points_are_increasing_symmetric_and_hold_both_ends(n):
    x = chebyshev_points(n)
    assert x[0] == -1 and x[-1] == 1 and np.all(np.diff(x) > 0)
    assert np.array_equal(x, -x[::-1])


@pytest.mark.parametrize("n", [2, 5, 12])
def test_basis_reproduces_every_polynomial_of_its_degree(n):
    t = np.linspace(-1, 1, 501)
    coefficients = np.random.default_rng(3).normal(size=n)
    values = np.polynomial.chebyshev.chebval(chebyshev_points(n), coefficients)
    assert np.allclose(chebyshev_basis(t, n) @ values, np.polynomial.chebyshev.chebval(t, coefficients), rtol=0, atol=1e-13)


@pytest.mark.parametrize("n", [2, 5, 12])
def test_basis_is_exact_at_the_points_and_next_to_them(n):
    x = chebyshev_points(n)
    assert np.array_equal(chebyshev_basis(x, n), np.eye(n))
    beside = np.clip(np.r_[np.nextafter(x, 2), np.nextafter(x, -2)], -1, 1)
    assert np.allclose(chebyshev_basis(beside, n), np.vstack([np.eye(n)] * 2), atol=1e-13)


def test_basis_of_no_positions_is_empty():
    assert chebyshev_basis([], 6).shape == (0, 6)
