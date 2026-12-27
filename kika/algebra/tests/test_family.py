"""Integrals of a family of functions against one measure, over the cells of a mesh."""
import numpy as np
import pytest

from kika.algebra import RefinementError, interpolation_integrals, smooth_integrals
from kika.algebra.measure import Measure

GAUSS = np.polynomial.legendre.leggauss(24)
NODES = np.array([1.2, 1.5, 1.9, 1.9, 2.4, 2.7])
MESH = np.array([0.5, 1.0, 1.3, 1.45, 2.0, 2.05, 2.6, 4.0])


@pytest.fixture
def rough():
    rng = np.random.default_rng(5)
    x = np.unique(np.r_[1.0, rng.uniform(1, 3, 300), 3.0])
    y = rng.uniform(0.0, 5.0, x.size)

    def quadrature(function, a, b, breaks):
        cuts = np.unique(np.clip(np.r_[a, b, x, breaks], max(a, 1.0), min(b, 3.0))) if b > 1.0 else np.zeros(1)
        lo, hi = cuts[:-1, None], cuts[1:, None]
        e = lo + (hi - lo) * (GAUSS[0] + 1) / 2
        return float((np.interp(e, x, y) / e * function(e) * GAUSS[1] * (hi - lo) / 2).sum())

    return Measure([(x, y, 2)], [lambda e: 1 / e], cuts=MESH), quadrature


@pytest.mark.parametrize("laws", [1, 2, 3, [2, 1, 2, 3, 1]])
def test_interpolation_weights_give_the_integral_of_what_is_read_between_the_nodes(rough, laws):
    measure, quadrature = rough
    c = np.array([1.0, 3.0, -2.0, 5.0, 0.5, 2.0])
    each = np.broadcast_to(laws, 5)

    def read(e):
        i = np.searchsorted(NODES, e, side="right") - 1
        inside = (e >= NODES[0]) & (e < NODES[-1])
        i = np.clip(i, 0, 4)
        a, b = NODES[i], NODES[i + 1]
        t = np.where(each[i] == 1, 0.0, np.where(each[i] == 2, (e - a) / (b - a), np.log(e / a) / np.log(b / a)))
        return inside * (c[i] + t * (c[i + 1] - c[i]))

    got = interpolation_integrals(measure, NODES, laws, MESH) @ c
    expected = [quadrature(read, a, b, NODES) for a, b in zip(MESH[:-1], MESH[1:])]
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-13)


def test_law_3_over_nine_decades_keeps_its_tolerance_in_narrow_cells():
    a, b = 1.0e-5, 1.0e4
    mesh = np.r_[a * (1 + 1e-6), np.geomspace(1.00002e-5, 1.0e-4, 400)]
    got = interpolation_integrals(Measure([([a, b], [1.0, 1.0], 2)], cuts=mesh), [a, b], 3, mesh).toarray()
    width = np.diff(mesh)[:, None]
    past = (mesh[:-1] - a)[:, None] + width * (GAUSS[0] + 1) / 2
    high = (np.log1p(past / a) / np.log(b / a) * GAUSS[1] * width / 2).sum(axis=1)
    np.testing.assert_allclose(got, np.column_stack([width[:, 0] - high, high]), rtol=1e-11)


def test_interpolation_weights_add_to_the_measure(rough):
    measure, _ = rough
    mesh = np.r_[1.3, 1.45, 2.6]
    hats = interpolation_integrals(measure, NODES, 3, mesh)
    np.testing.assert_allclose(np.asarray(hats.sum(axis=1)).ravel(), measure.integrals(mesh)[0], rtol=1e-12)
    assert hats.min() >= 0


def test_a_law_that_is_not_linear_in_the_node_values_is_refused(rough):
    with pytest.raises(ValueError, match="laws 1, 2 and 3"):
        interpolation_integrals(rough[0], NODES, 5, MESH)


def test_smooth_functions_between_cuts(rough):
    measure, quadrature = rough
    cuts = np.array([1.1, 1.7, 2.9])
    functions = [lambda e: np.exp(-3 * e), lambda e: np.abs(e - 1.7), lambda e: np.sqrt(np.abs(e - 1.09))]

    def values(k, start, past):
        e = start[:, None] + past
        return np.stack([f(e) for f in functions], axis=2)

    got, errors = smooth_integrals(measure, cuts, values, 3, MESH, tol=1e-11)
    for j, f in enumerate(functions):
        expected = [quadrature(lambda e: f(e) * (e >= 1.1) * (e <= 2.9), a, b, cuts) for a, b in zip(MESH[:-1], MESH[1:])]
        np.testing.assert_allclose(got[:, j], expected, rtol=1e-10, atol=1e-14)
        assert np.all(np.abs(got[:, j] - expected) <= errors[:, j] + 1e-13)


def test_bounded_functions_that_cancel_are_judged_by_the_measure(rough):
    measure, quadrature = rough
    got, _ = smooth_integrals(measure, [1.0, 3.0], lambda k, a, q: np.sin(9 * (a[:, None] + q))[:, :, None], 1, MESH,
                              tol=1e-10, bounded=True)
    sizes = measure.integrals(MESH)[1]
    for i in range(MESH.size - 1):
        assert abs(got[i, 0] - quadrature(lambda e: np.sin(9 * e), MESH[i], MESH[i + 1], [])) <= 1e-10 * sizes[i]


def test_what_does_not_reach_the_tolerance_is_an_error(rough):
    with pytest.raises(RefinementError):
        smooth_integrals(rough[0], [1.0, 3.0], lambda k, a, q: 1.0 * (a[:, None] + q > 2.1234567)[:, :, None], 1, MESH,
                         tol=1e-18)
