"""kika.algebra.legendre against numpy and hand values."""
import numpy as np
import pytest

from kika import algebra as A
from kika.algebra import legendre as L


def test_values_are_numpys_bit_for_bit_with_and_without_the_compiled_kernel(monkeypatch):
    c = np.array([0.5, 0.45, -0.25, 0.035])
    for points in (0.7, np.array([-1.0, 0.0, 1.0]), np.arange(6.0).reshape(2, 3) / 5, np.array([-2.0, 1.1])):
        expected = np.polynomial.legendre.legval(points, c)
        with monkeypatch.context() as patch:
            for kernel in (L._native, None):
                patch.setattr(L, "_native", kernel)
                got = A.legendre_values(c, points)
                assert np.shape(got) == np.shape(points)
                np.testing.assert_array_equal(got, expected)


def test_zeros_are_the_real_ones_inside_the_interval():
    # P2 is zero at +-1/sqrt(3); 2 + P1 at -2, outside; 1 + P2 nowhere
    np.testing.assert_allclose(A.legendre_zeros([0, 0, 1]), [-(3 ** -0.5), 3 ** -0.5], rtol=1e-14)
    assert A.legendre_zeros([2.0, 1.0]).size == 0
    assert A.legendre_zeros([1.0, 0.0, 1.0]).size == 0
    assert A.legendre_zeros([1.0]).size == 0


def test_lobes_are_the_exact_integrals_between_the_zeros():
    # 1/2 + 3/2 x changes sign at -1/3; its positive part has mean 5/9 and mean square 11/27
    edges, integrals = A.legendre_lobes([0.5, 1.5], order=2)
    np.testing.assert_allclose(edges, [-1, -1 / 3, 1], rtol=1e-15)
    np.testing.assert_allclose(integrals[0], [-1 / 3, 4 / 3], rtol=1e-14)
    np.testing.assert_allclose(integrals[1:, 1] / integrals[0, 1], [5 / 9, 11 / 27], rtol=1e-14)


def test_the_lobes_of_a_positive_series_are_one():
    edges, integrals = A.legendre_lobes([0.5, 0.03, 0.1, 0.035], order=2)
    assert edges.tolist() == [-1, 1]
    np.testing.assert_allclose(integrals[:, 0], [1, 0.02, 1 / 3 + 2 * 0.04 / 3], rtol=1e-14)


def test_a_steep_series_of_order_60_keeps_its_integral():
    b = np.arange(61)
    _, integrals = A.legendre_lobes(0.9 ** b * (2 * b + 1) / 2, order=1)
    assert integrals.sum(axis=1) == pytest.approx([1.0, 0.9], rel=1e-12)


def test_many_series_at_once_are_numpys_one_by_one():
    rng = np.random.default_rng(1)
    c, x = rng.normal(size=(4, 1, 7)), rng.uniform(-1, 1, (4, 5))
    values, below = A.legendre_rows(c, x), A.legendre_cumulative(c, x)
    for row, at, v, b in zip(c[:, 0], x, values, below):
        np.testing.assert_allclose(v, np.polynomial.legendre.legval(at, row), rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(b, np.polynomial.legendre.legval(at, np.polynomial.legendre.legint(row, lbnd=-1)),
                                   rtol=1e-12, atol=1e-14)
