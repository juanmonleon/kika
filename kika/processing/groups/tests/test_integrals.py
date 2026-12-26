"""Weights and the integrals of a cross section and of its factors, against closed forms and quadrature."""
import numpy as np
import pytest
from scipy import integrate, special

from kika.nuclear_data.forward import BOLTZMANN_EV_PER_K
from kika.processing.groups import GroupState, ReactionRate, Weight, checked_structure, cross_section_groups, factor_groups

EDGES = [1e-5, 0.5, 1e3, 1e6, 2e7]
SIGMA = (np.array([1e-5, 2e7]), np.array([1.0, 5.0]))
T = 293.6
KT = T * BOLTZMANN_EV_PER_K


def moments(function, points):
    """The integral of the weight and of weight times energy, per group, by adaptive quadrature."""
    out = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        inside = sorted({a, b, *[p for p in points if a < p < b]})
        out.append([sum(integrate.quad(lambda e: function(e) * e ** k, p, q, epsrel=1e-13, epsabs=0, limit=400)[0]
                        for p, q in zip(inside, inside[1:])) for k in (0, 1)])
    return np.array(out).T


CLOSED = {
    "constant": (Weight.constant(), lambda e: 1.0, []),
    "slowing down": (Weight.slowing_down(), lambda e: 1 / e, [1e-4, 1e-2, 10, 1e4, 1e5]),
    "Maxwellian": (Weight.maxwellian(T), lambda e: e * np.exp(-e / KT), [KT, 10 * KT, 1, 5]),
    "fission": (Weight.fission(1.29e6), lambda e: np.sqrt(e) * np.exp(-e / 1.29e6), [1e5, 1e7]),
    "Watt": (Weight.watt(9.88e5, 2.249e-6),
             lambda e: np.exp(-e / 9.88e5) * np.sinh(np.sqrt(2.249e-6 * e)), [1e5, 1e7]),
    "fusion": (Weight.fusion_peak(14.1e6, 2.4e5), lambda e: np.exp(-0.5 * ((e - 14.1e6) / 2.4e5) ** 2),
               [13e6, 14.1e6, 15e6]),
}


@pytest.mark.parametrize("name", CLOSED)
def test_closed_weights(name):
    weight, function, points = CLOSED[name]
    flux, first = moments(function, points)
    got = cross_section_groups(*SIGMA, EDGES, weight)
    slope = 4.0 / (2e7 - 1e-5)
    live = got.state == GroupState.OK
    assert live[-1] or name == "Maxwellian"
    expected = flux + slope * (first - 1e-5 * flux)
    big = flux > 1e-250 * flux.max()
    np.testing.assert_allclose(got.divisor[big], flux[big], rtol=1e-10)
    np.testing.assert_allclose(got.integral[big], expected[big], rtol=1e-10)


def test_a_maxwellian_is_a_flux():
    got = cross_section_groups(*SIGMA, EDGES, Weight.maxwellian(T))
    assert got.divisor[0] == pytest.approx(KT ** 2 * (special.gammainc(2, 0.5 / KT) - special.gammainc(2, 1e-5 / KT)), rel=1e-12)
    assert got.state.tolist() == [0, 0, GroupState.NO_WEIGHT, GroupState.NO_WEIGHT]
    assert np.isnan(got.average[2])


def test_a_join_is_continuous():
    flux = Weight.joined([Weight.maxwellian(T), Weight.slowing_down(), Weight.fission(1.29e6)], [0.1, 8.2e5])
    below, above = flux(np.array([0.1 * (1 - 1e-12), 8.2e5 * (1 - 1e-12)])), flux(np.array([0.1 * (1 + 1e-12), 8.2e5 * (1 + 1e-12)]))
    np.testing.assert_allclose(below, above, rtol=1e-10)
    got = cross_section_groups([1e-5, 2e7], [1.0, 1.0], [0.1, 10.0, 8.2e5], flux)
    assert got.divisor[1] / got.divisor[0] == pytest.approx(np.log(8.2e4) / np.log(100), rel=1e-12)


def test_a_flux_that_is_not_a_weight():
    with pytest.raises(TypeError, match="Weight.table"):
        cross_section_groups(*SIGMA, EDGES, lambda e: 1 / e)


def test_a_table_and_a_table_per_lethargy():
    x, y = [1e-5, 1.0, 2e7], [2.0, 1.0, 3.0]
    plain = cross_section_groups(*SIGMA, EDGES, Weight.table(x, y))
    lethargy = cross_section_groups(*SIGMA, EDGES, Weight.table(x, np.ones(3), per_lethargy=True))
    assert plain.divisor.sum() == pytest.approx(1.5 * (1 - 1e-5) + 2 * (2e7 - 1), rel=1e-13)
    np.testing.assert_allclose(lethargy.average, cross_section_groups(*SIGMA, EDGES, Weight.slowing_down()).average, rtol=1e-13)


def test_a_threshold_divides_by_the_whole_group():
    got = cross_section_groups([4.0, 5.0, 10.0], [0.0, 2.0, 2.0], [1.0, 3.0, 6.0, 10.0], Weight.constant())
    assert got.state.tolist() == [0, 0, 0]
    np.testing.assert_allclose(got.average, [0.0, 3.0 / 3.0, 2.0], rtol=1e-14)


def test_data_that_end_inside_a_group():
    got = cross_section_groups([2.0, 7.0], [1.0, 1.0], [1.0, 3.0, 6.0, 9.0, 12.0], Weight.constant())
    assert got.state.tolist() == [GroupState.PARTIAL_DATA, GroupState.OK, GroupState.PARTIAL_DATA, GroupState.NO_DATA]
    np.testing.assert_allclose(got.integral, [1, 3, 1, 0], rtol=1e-14)
    np.testing.assert_allclose(got.covered, [1, 3, 1, 0], rtol=1e-14)
    assert np.isnan(got.average).tolist() == [True, False, True, True]


def test_an_end_one_bit_short_of_the_structure_is_whole():
    got = cross_section_groups([1.0, np.nextafter(9.0, 0)], [1.0, 1.0], [1.0, 9.0], Weight.constant())
    assert got.state.tolist() == [GroupState.OK]


def test_a_multiplicity_conserves_the_production():
    e, sigma = [1.0, 2.0, 5.0], [0.0, 3.0, 1.0]
    got = factor_groups(ReactionRate(e, sigma, [0.5, 1.0, 2.0, 5.0], Weight.constant()), ([2.0, 5.0], [2.0, 4.0], 2))
    assert got.state.tolist() == [GroupState.ZERO_RATE, GroupState.NO_DATA, GroupState.OK]
    assert got.integral[2] == pytest.approx(integrate.quad(lambda x: (3 - (x - 2) * 2 / 3) * (2 + (x - 2) * 2 / 3), 2, 5)[0], rel=1e-13)
    assert got.divisor[2] == pytest.approx(6.0, rel=1e-14)


def test_collapse_is_the_coarse_structure():
    fine = np.geomspace(1e-5, 2e7, 40)
    x = np.geomspace(3e-3, 1e7, 500)
    y = 1 + np.sin(np.arange(500.0)) ** 2
    direct = cross_section_groups(x, y, fine[[0, 3, 11, 30, 39]], Weight.slowing_down())
    summed = cross_section_groups(x, y, fine, Weight.slowing_down()).collapse(fine[[0, 3, 11, 30, 39]])
    np.testing.assert_allclose(summed.integral, direct.integral, rtol=1e-12)
    assert summed.state.tolist() == direct.state.tolist()
    with pytest.raises(ValueError, match="holds"):
        direct.collapse([1e-5, 1.0])


@pytest.mark.parametrize("edges", [[1.0], [2.0, 1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, np.nan]])
def test_structures_refused(edges):
    with pytest.raises(ValueError, match="group structure"):
        checked_structure(edges)


def test_weights_refused():
    with pytest.raises(ValueError, match="above zero"):
        cross_section_groups(*SIGMA, [0.0, 1.0], Weight.slowing_down())
    with pytest.raises(ValueError, match="tabulated from"):
        cross_section_groups(*SIGMA, EDGES, Weight.table([1.0, 2.0], [1.0, 1.0]))
    with pytest.raises(ValueError, match="none negative"):
        Weight.table([1.0, 2.0], [1.0, -1.0])
    with pytest.raises(ValueError, match="continuous"):
        Weight.joined([Weight.maxwellian(T), Weight.slowing_down()], [1e3])
