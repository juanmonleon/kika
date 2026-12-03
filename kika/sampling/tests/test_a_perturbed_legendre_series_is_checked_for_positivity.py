"""A perturbed Legendre series with f(mu) < 0 anywhere in [-1, 1] is projected back.

The minimum is the series' own, from the roots of its derivative: a check on
101 evenly spaced cosines let a peaked Pb-208 series dip below zero between
them, before and after the projection.
"""
import numpy as np
import pytest
from numpy.polynomial import polynomial
from numpy.polynomial.legendre import leg2poly, legfit, legval, poly2leg

from kika.nuclear_data.model.functions.higher import XYs2d
from kika.nuclear_data.model.functions.simple import Legendre
from kika.sampling.mf4_positivity import (check_mf4_positivity, legendre_minima,
                                          legendre_minimum, project_mf4_to_positive)
from kika.sampling.perturbation_set import _legendrePositivity

DENSE = np.linspace(-1.0, 1.0, 200001)


def _dense_minimum(a):
    return legval(DENSE, (2 * np.arange(a.size) + 1) * a).min()


def _endf(power_coefficients):
    """The ENDF a-vector (a_0 = 1) of the polynomial with these power-series coefficients."""
    b = poly2leg(power_coefficients)
    a = b / (2 * np.arange(b.size) + 1)
    return a / a[0]


def _dip_between_grid_nodes():
    """(mu - 0.01)^2 - 1e-6: positive at every cosine of linspace(-1, 1, 101), negative at 0.01."""
    return _endf(polynomial.polysub(polynomial.polypow([-0.01, 1.0], 2), [1e-6]))


def _angular(*coefficients):
    return XYs2d(function1ds=[Legendre(coefficients=np.array(c), outerDomainValue=1.0e6 * (i + 1))
                              for i, c in enumerate(coefficients)])


def test_a_dip_between_the_old_grid_nodes_is_found():
    a = _dip_between_grid_nodes()
    b = (2 * np.arange(a.size) + 1) * a
    assert legval(np.linspace(-1.0, 1.0, 101), b).min() > 0.0
    low, mu = legendre_minimum(a)
    assert low < 0.0 and mu == pytest.approx(0.01, abs=1e-9)
    assert low == pytest.approx(_dense_minimum(a), rel=1e-6)
    assert not check_mf4_positivity(a)[0]


def test_the_minimum_is_the_dense_one_on_peaked_high_order_series():
    rng = np.random.default_rng(3)
    mu = np.linspace(-1.0, 1.0, 4001)
    shape = legfit(mu, np.exp((mu - 1.0) / 0.08), 15)
    base = _endf(leg2poly(legfit(mu, legval(mu, shape) ** 2 + 1e-3, 30)))
    series = np.array([base * np.r_[1.0, 1.0 + 0.05 * rng.standard_normal(5), np.ones(25)]
                       for _ in range(40)])
    minima, _mu = legendre_minima(series)
    dense = np.array([_dense_minimum(a) for a in series])
    assert np.all(minima <= dense + 1e-12)
    np.testing.assert_allclose(minima, dense, atol=1e-6 * np.abs(dense).max())
    assert (minima < 0).sum() > 10


def test_the_projection_is_non_negative_everywhere():
    projected = project_mf4_to_positive(_dip_between_grid_nodes())
    assert projected[0] == 1.0
    assert _dense_minimum(projected) >= 0.0
    assert check_mf4_positivity(projected)[0]


def test_a_series_with_every_order_pinned_cannot_be_projected():
    with pytest.raises(RuntimeError, match="every order is pinned"):
        project_mf4_to_positive(np.array([1.0, 0.9, 0.05]), frozen_indices={1: 0.9, 2: 0.05})


def test_the_model_route_repairs_within_the_perturbed_band():
    angular = _angular([1.0, 0.9, 0.05], [1.0, 0.2, 0.0])
    info = _legendrePositivity(angular, 1)
    assert info["n_series"] == 2 and info["n_negative_series"] == 1
    assert info["n_repaired"] == 1 and info["n_unrepaired"] == 0
    assert info["min_sum"] < 0 and info["energy_range"] == [1.0e6, 1.0e6]
    a = np.asarray(angular.function1ds[0].coefficients)
    assert a[0] == 1.0 and a[2] == 0.05
    assert a[1] < 0.9 and info["max_coefficient_change"] == pytest.approx(0.9 - a[1])
    assert _dense_minimum(a) >= 0.0
    np.testing.assert_array_equal(angular.function1ds[1].coefficients, [1.0, 0.2, 0.0])


def test_the_model_route_counts_what_it_cannot_repair():
    """a_2 = 2 makes f(0) < 0, and a_1 (the only free order) is zero at mu = 0."""
    angular = _angular([1.0, 0.0, 2.0])
    info = _legendrePositivity(angular, 1)
    assert info["n_negative_series"] == 1
    assert info["n_repaired"] == 0 and info["n_unrepaired"] == 1
    np.testing.assert_array_equal(angular.function1ds[0].coefficients, [1.0, 0.0, 2.0])
