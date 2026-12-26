"""Spectra per incident group and outgoing band, against quadrature that shares no code with them."""
import numpy as np
import pytest
from scipy import integrate, special

from kika.processing.groups import GroupState, ReactionRate, Weight
from kika.processing.groups.spectra import Emission, Formula, Line, PhaseSpace, Table, Tables, spectrum_groups

EDGES = [1.0, 2.0, 3.5, 5.0]
BOUNDS = [0.5, 1.0, 2.0]
SIGMA = (np.array([1.0, 5.0]), np.array([2.0, 6.0]))
YIELD = (np.array([1.0, 3.0, 5.0]), np.array([1.0, 3.0, 2.0]), 2)
A = Table(1.0, [([0.2, 0.8, 1.5], [1.0, 3.0, 0.5], 2)])
B = Table(3.0, [([0.1, 2.2], [1.0, 2.0], 2)])
C = Table(5.0, [([0.4, 1.2, 3.0], [2.0, 2.0, 1.0], 2)])


def rate(weight=None):
    return ReactionRate(*SIGMA, EDGES, weight or Weight.slowing_down())


def produced(e, factor=YIELD):
    return (1 + e) / e * np.interp(e, factor[0], factor[1])


def density(table, x):
    (at, y, _), = table.curves
    return np.interp(x, at, y, left=0, right=0) / np.trapezoid(y, at)


def reference(between, points=()):
    """The production in every band by nested adaptive quadrature; ``between(e, lo, hi)`` is the part of a band."""
    limits = np.r_[-1.0, BOUNDS, 50.0]
    out = np.zeros((3, 4))
    for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
        for j, (lo, hi) in enumerate(zip(limits, limits[1:])):
            cuts = sorted({a, b, *[p for p in (3.0, *points) if a < p < b]})
            out[i, j] = sum(integrate.quad(lambda e: produced(e) * between(e, lo, hi), p, q, epsabs=1e-12, epsrel=1e-11,
                                           limit=300)[0] for p, q in zip(cuts, cuts[1:]))
    return out


def part(table, lo, hi):
    at = table.curves[0][0]
    x = np.unique(np.clip(np.r_[at, lo, hi], max(lo, at[0]), max(min(hi, at[-1]), max(lo, at[0]))))
    return np.trapezoid(density(table, x), x) if x.size > 1 else 0.0


def pair(e):
    return (A, B) if e < 3 else (B, C)


def share(e, law):
    a, b = pair(e)
    return {1: 0.0, 2: (e - a.energy) / (b.energy - a.energy), 3: np.log(e / a.energy) / np.log(b.energy / a.energy)}[law]


@pytest.mark.parametrize("law", [1, 2, 3])
def test_tables_at_a_fixed_outgoing_energy(law):
    def between(e, lo, hi):
        t, (a, b) = share(e, law), pair(e)
        return (1 - t) * part(a, lo, hi) + t * part(b, lo, hi)

    got = spectrum_groups(rate(), [Emission((YIELD,), Tables([(law, [A, B, C])]))], BOUNDS)
    np.testing.assert_allclose(got.integral, reference(between), rtol=1e-10)
    np.testing.assert_allclose(got.average.sum(axis=1), 1.0, rtol=1e-13)
    assert np.all(got.state == GroupState.OK)


def test_tables_by_unit_base():
    def between(e, lo, hi):
        t, (a, b) = share(e, 2), pair(e)
        x, z = a.curves[0][0], b.curves[0][0]
        ends = [(1 - t) * x[k] + t * z[k] for k in (0, -1)]
        v = np.clip((np.array([lo, hi]) - ends[0]) / (ends[1] - ends[0]), 0, 1)
        return sum(w * part(s, *(s.curves[0][0][0] + v * np.ptp(s.curves[0][0]))) for w, s in ((1 - t, a), (t, b)))

    got = spectrum_groups(rate(), [Emission((YIELD,), Tables([(22, [A, B, C])]))], BOUNDS)
    crossings = np.linspace(1, 5, 41)
    np.testing.assert_allclose(got.integral, reference(between, crossings), rtol=2e-9)
    assert np.all(got.error <= 1e-8 * got.integral.max())


def test_lines_before_a_continuum():
    mixed = Table(1.0, [([0.9, 0.2, 0.8], [0.25, 1.0, 1.5], 2)], lines=1)
    whole = 0.25 + 0.6 * 1.25
    same = Table(5.0, mixed.curves, lines=1)
    got = spectrum_groups(rate(), [Emission((), Tables([(2, [mixed, same])]))], BOUNDS)
    low = 0.3 * (1.0 + 1.25) / 2
    np.testing.assert_allclose(got.average, np.tile([low / whole, 1 - low / whole, 0, 0], (3, 1)), rtol=1e-13, atol=1e-15)


def test_a_line_that_moves_with_the_incident_energy():
    got = spectrum_groups(rate(), [Emission((YIELD,), Line(0.1, 0.4))], BOUNDS)
    at = [(b - 0.1) / 0.4 for b in BOUNDS]
    expected = reference(lambda e, lo, hi: float(lo <= 0.1 + 0.4 * e < hi), at)
    np.testing.assert_allclose(got.integral, expected, rtol=1e-11, atol=1e-12)


def test_a_line_on_a_bound_goes_up_except_on_the_last():
    for energy, column in ((0.5, 1), (1.0, 2), (2.0, 2)):
        got = spectrum_groups(rate(), [Emission((), Line(energy))], BOUNDS)
        assert np.all(np.argmax(got.integral, axis=1) == column) and np.all(np.count_nonzero(got.integral, axis=1) == 1)


def test_a_formula_with_a_threshold():
    theta = lambda e: 0.3 + 0.1 * e
    law = Formula(lambda x, t: x * np.exp(-x / t), lambda e: (theta(e),), np.array([1.0, 5.0]), 0.4, 6.0, threshold=0.5,
                  norm=lambda e: theta(e) ** 2 * special.gammainc(2, (e - 0.5) / theta(e)))

    def between(e, lo, hi):
        t = theta(e)
        x = np.clip([lo, hi], 0, e - 0.5) / t
        return np.diff(special.gammainc(2, x))[0] / special.gammainc(2, (e - 0.5) / t)

    got = spectrum_groups(rate(), [Emission((YIELD,), law)], BOUNDS)
    expected = reference(between, [b + 0.5 for b in BOUNDS])
    np.testing.assert_allclose(got.integral, expected, rtol=1e-9)


def test_a_formula_that_disagrees_with_its_closed_form_stops():
    law = Formula(lambda x, t: x * np.exp(-x / t), lambda e: (np.full(e.shape, 0.5),), np.array([1.0, 5.0]), 0.5, 6.0,
                  threshold=0.0, norm=lambda e: 1.0, what="evaporation of MT91")
    with pytest.raises(ArithmeticError, match="evaporation of MT91"):
        spectrum_groups(rate(), [Emission((), law)], BOUNDS)


@pytest.mark.parametrize("bodies", [3, 4, 5])
def test_phase_space(bodies):
    law = PhaseSpace(bodies, 0.5, -1.0, 0.8)

    def between(e, lo, hi):
        top = 0.8 * (0.5 * e - 1.0)
        if top <= 0:
            return 0.0
        return np.diff(special.betainc(1.5, 1.5 * bodies - 3, np.clip(np.array([lo, hi]) / top, 0, 1)))[0]

    got = spectrum_groups(rate(), [Emission((YIELD,), law)], BOUNDS)
    np.testing.assert_allclose(got.integral, reference(between, [2.0] + [2 * (b / 0.8 + 1) for b in BOUNDS]), rtol=1e-9, atol=1e-13)
    assert got.state[0] == GroupState.NO_DATA


def test_bands_of_a_few_ev_above_a_threshold_in_the_mev():
    start, bounds = 3.01e6, [1e-5, 1.0, 1e4]
    law = PhaseSpace(3, 2 / 3, -2 / 3 * start, 0.5)
    got = spectrum_groups(ReactionRate([1.0, start, 3.5e6], [0.0, 0.0, 1.0], [3.0e6, 3.1e6, 3.5e6], Weight.constant()),
                          [Emission((), law)], bounds)

    def below(bound, lo, hi):
        """By quadrature in the energy above the threshold, a third of which is the largest energy."""
        cuts = np.unique(np.clip(np.r_[lo, 3 * bound * 4.0 ** np.arange(20), hi], lo, hi))
        return sum(integrate.quad(lambda e: e / 4.9e5 * special.betainc(1.5, 1.5, min(3 * bound / e, 1.0)), a, b,
                                  epsabs=0, epsrel=1e-12)[0] for a, b in zip(cuts, cuts[1:]))

    for g, group in enumerate(((0.0, 9e4), (9e4, 4.9e5))):
        np.testing.assert_allclose(np.cumsum(got.integral[g])[:3], [below(b, *group) for b in bounds], rtol=1e-8)


def test_a_law_narrower_than_the_rate_is_partial():
    late = Tables([(2, [B, C])])
    got = spectrum_groups(rate(), [Emission((), late)], BOUNDS)
    assert got.state.tolist() == [GroupState.NO_DATA, GroupState.PARTIAL_DATA, GroupState.OK]
    assert np.isnan(got.average[0]).all()


def test_no_probability_where_there_is_production_stops():
    empty = Table(3.0, [([0.1, 2.0], [0.0, 0.0], 2)])
    with pytest.raises(ValueError, match="no probability at an incident energy of 3 eV"):
        spectrum_groups(rate(), [Emission((), Tables([(2, [A, empty, C])], "neutron of MT16"))], BOUNDS)


def test_a_negative_part_is_dropped_and_counted():
    odd = Table(3.0, [([0.1, 0.5, 2.0], [1.0, 1.0, -1.0], 2)])
    got = spectrum_groups(rate(), [Emission((), Tables([(2, [A, odd, C])]))], BOUNDS)
    assert got.clipped == 1
    np.testing.assert_allclose(got.average.sum(axis=1), 1.0, rtol=1e-13)


def test_a_yield_that_is_negative_in_a_group():
    e, minus = [1.0, 2.0, 5.0], [-1e-9, -1e-9, 1.0]
    got = spectrum_groups(rate(), [Emission(((e, minus, 2),), Tables([(2, [A, B, C])]))], BOUNDS)
    plain = spectrum_groups(rate(), [Emission((), Tables([(2, [A, B, C])]))], BOUNDS)
    assert got.divisor[0] < 0
    np.testing.assert_allclose(got.average[0], plain.average[0], rtol=1e-12)


def test_joined_bands_add_up():
    fine = spectrum_groups(rate(), [Emission((YIELD,), Tables([(22, [A, B, C])]))], [0.5, 0.7, 1.0, 1.4, 2.0])
    coarse = spectrum_groups(rate(), [Emission((YIELD,), Tables([(22, [A, B, C])]))], BOUNDS)
    np.testing.assert_allclose(fine.join_bands(BOUNDS).integral, coarse.integral, rtol=1e-9)
    np.testing.assert_allclose(fine.join_bands([0.5, 2.0]).integral[:, 1], coarse.integral[:, 1:3].sum(axis=1), rtol=1e-9)
