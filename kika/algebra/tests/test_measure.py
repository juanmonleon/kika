"""Integrals against products of tables, and band integrals of a family read by unit base."""
import numpy as np
import pytest

from kika.algebra import RefinementError, integral
from kika.algebra.measure import Measure, ScaledMeasure
from kika.algebra.unit_base import unit_base_band_integrals

GAUSS = np.polynomial.legendre.leggauss(24)


def quadrature(function, cuts):
    """``int function`` over the cuts, with no code of the package."""
    a, b = np.asarray(cuts[:-1])[:, None], np.asarray(cuts[1:])[:, None]
    return float((function(a + (b - a) * (GAUSS[0] + 1) / 2) * GAUSS[1] * (b - a) / 2).sum())


@pytest.fixture
def product():
    rng = np.random.default_rng(3)
    x = np.unique(np.r_[1.0, rng.uniform(1, 3, 90), 3.0])
    first, second = (x, rng.uniform(0.1, 5, x.size)), (np.linspace(0.5, 2.9, 7), rng.uniform(1, 2, 7))
    measure = Measure([(*first, 2), (*second, 2)], [lambda e: 1 / e], cuts=[1.5, 2.0])

    def density(e):
        return np.interp(e, *first) * np.interp(e, *second) / e

    def cuts(a, b):
        every = np.r_[a, b, first[0], second[0]]
        return np.unique(every[(every >= a) & (every <= b)])

    return measure, density, cuts


def test_integrals_per_cell(product):
    measure, density, cuts = product
    values, sizes = measure.integrals([0.0, 0.5, 1.5, 1.5, 2.0, 9.0])
    expected = [0.0, quadrature(density, cuts(1.0, 1.5)), 0.0, quadrature(density, cuts(1.5, 2.0)),
                quadrature(density, cuts(2.0, 2.9))]
    np.testing.assert_allclose(values, expected, rtol=1e-13)
    np.testing.assert_array_equal(values, sizes)


def test_cell_points_carry_the_first_eight_moments(product):
    measure, density, cuts = product
    cells, x, w = measure.cell_points([0.0, 0.5, 1.5, 2.0, 9.0])
    assert cells.tolist() == [1, 2, 3]
    for row, (a, b) in enumerate([(1.0, 1.5), (1.5, 2.0), (2.0, 2.9)]):
        for power in range(8):
            expected = quadrature(lambda e: density(e) * (e - a) ** power, cuts(a, b))
            assert np.sum(w[row] * (x[row] - a) ** power) == pytest.approx(expected, rel=1e-12)


def test_integrate_between_any_bounds(product):
    measure, density, cuts = product
    rng = np.random.default_rng(1)
    lo, hi = np.sort(rng.uniform(1, 2.9, (2, 60)), axis=0)
    lo[0], hi[0] = measure.range
    values, errors = measure.integrate(lambda i, a, q: 3 + np.cos(4 * (a[:, None] + q)), lo, hi, 1e-12)
    expected = [quadrature(lambda e: density(e) * (3 + np.cos(4 * e)), cuts(a, b)) for a, b in zip(lo, hi)]
    np.testing.assert_allclose(values, expected, rtol=1e-12)
    assert np.all(errors <= 1e-12 * values)


def test_bounds_have_to_be_cuts(product):
    with pytest.raises(ValueError, match="cuts"):
        product[0].integrals([1.1234, 2.0])


def test_no_common_range():
    measure = Measure([([0.0, 1.0], [1.0, 1.0], 2), ([2.0, 3.0], [1.0, 1.0], 2)])
    assert np.isnan(measure.range[0])
    assert measure.integrals([0.0, 5.0])[0].tolist() == [0.0]


def test_a_step_between_two_even_rules_is_seen():
    def integral(at, cuts=()):
        return Measure([([0.0, 1.0], [1.0, 1.0], 2)], [lambda e: 1.0 + (e > at)], cuts=cuts).integrals([0.0, 1.0])[0][0]

    for at in (0.47, 0.5123, 0.53):
        assert integral(at, [at]) == pytest.approx(2 - at, rel=1e-14)
        try:
            assert integral(at) == pytest.approx(2 - at, rel=1e-4)
        except RefinementError:
            pass


def test_a_function_that_is_nowhere_near_smooth_is_an_error():
    with pytest.raises(RefinementError):
        Measure([([0.0, 1.0], [1.0, 1.0], 2)], [lambda e: np.sin(1 / (e - 0.3) ** 2) * 1e3])


def brute_band(e, tables, pair, low, high, density, a, b):
    """The band read by unit base at every quadrature energy, on panels that shrink towards every break."""
    (xa, ya), (xb, yb) = tables[pair], tables[pair + 1]

    def share(x, y, u1, u2):
        area = np.r_[0.0, np.cumsum(np.diff(x) * (y[1:] + y[:-1]) / 2)]

        def upto(v):
            k = np.clip(np.searchsorted(x, v, "right") - 1, 0, x.size - 2)
            d = v - x[k]
            return area[k] + d * (y[k] + (y[k + 1] - y[k]) / (x[k + 1] - x[k]) * d / 2)

        return upto(x[0] + u2 * (x[-1] - x[0])) - upto(x[0] + u1 * (x[-1] - x[0]))

    def function(at):
        t = (at - e[pair]) / (e[pair + 1] - e[pair])
        lo = (1 - t) * xa[0] + t * xb[0]
        width = (1 - t) * (xa[-1] - xa[0]) + t * (xb[-1] - xb[0])
        u1, u2 = np.clip((low - lo) / width, 0, 1), np.clip((high - lo) / width, 0, 1)
        return density(at) * ((1 - t) * share(xa, ya, u1, u2) + t * share(xb, yb, u1, u2))

    breaks = [a, b]
    for bound in (low, high):
        for v in np.r_[(xa - xa[0]) / (xa[-1] - xa[0]), (xb - xb[0]) / (xb[-1] - xb[0])]:
            start, slope = (xa[0] + v * (xa[-1] - xa[0])), (xb[0] + v * (xb[-1] - xb[0]))
            if np.isfinite(bound) and slope != start:
                breaks.append(e[pair] + (bound - start) / (slope - start) * (e[pair + 1] - e[pair]))
    breaks = np.unique(np.clip(breaks, a, b))
    graded = [breaks]
    for p, q in zip(breaks[:-1], breaks[1:]):
        steps = (q - p) * 0.5 ** np.arange(1, 25)
        graded += [p + steps, q - steps]
    return quadrature(function, np.unique(np.concatenate(graded)))


def test_band_integrals_against_quadrature():
    rng = np.random.default_rng(11)
    e = np.array([1.0, 1.7, 2.2])
    tables = [(np.sort(rng.uniform(lo, hi, 6)), rng.uniform(0.2, 2, 6)) for lo, hi in ((0, 1), (0.2, 3), (1, 7))]
    bounds, mesh = np.array([0.4, 0.9, 2.5]), np.array([0.5, 1.2, 2.0, 3.0])
    sigma = (np.array([0.0, 1.5, 4.0]), np.array([1.0, 3.0, 0.5]))
    measure = Measure([(*sigma, 2)], cuts=np.r_[mesh, e])
    got, errors = unit_base_band_integrals(measure, e, [(x, y, 2) for x, y in tables], [0, 1], bounds, mesh)
    edges = np.r_[-np.inf, bounds, np.inf]
    for cell in range(3):
        for band in range(4):
            expected = 0.0
            for pair in range(2):
                a, b = max(mesh[cell], e[pair]), min(mesh[cell + 1], e[pair + 1])
                if a < b:
                    for p, q in zip(np.unique(np.clip([a, 1.5, b], a, b))[:-1], np.unique(np.clip([a, 1.5, b], a, b))[1:]):
                        expected += brute_band(e, tables, pair, edges[band], edges[band + 1],
                                               lambda at: np.interp(at, *sigma), p, q)
            assert got[cell, band] == pytest.approx(expected, rel=1e-9, abs=1e-15)
    assert np.all(errors <= 1e-9 * got)


def test_a_threshold_table_of_almost_no_width():
    """The share below 1e-5 falls as the inverse of the width, within 1e-6 of the threshold."""
    e, first = np.array([6.0e6, 6.5e6]), 1.0e-5
    flat = [([0.0, w], [1 / w, 1 / w], 2) for w in (first, 1.0e6)]
    measure = Measure([(e, [1.0, 1.0], 2)])
    got, errors = unit_base_band_integrals(measure, e, flat, [0], [first], e)
    step, grow = 5.0e5, 1.0e6 - first
    # int first / (first + t grow) dt
    assert got[0, 0] == pytest.approx(step * first / grow * np.log1p(grow / first), rel=2e-10)
    assert got[0].sum() == pytest.approx(step, rel=2e-10)
    assert np.all(errors <= 1e-9 * got)


def test_a_band_the_spectrum_only_just_enters():
    low, top = 1.6e7, 1.6e7 + 1e-3
    e, triangle = np.array([8.0e6, 9.0e6]), [([0.0, h], [2 / h, 0.0], 2) for h in (1.5e7, top)]
    measure = Measure([(e, [1.0, 1.0], 2)])
    got, errors = unit_base_band_integrals(measure, e, triangle, [0], [low], e)
    # The band of both triangles at t is the square of what sticks out, over the width.
    rise, gap = top - 1.5e7, top - low
    length = 1e6 * gap / rise
    assert got[0, 1] == pytest.approx(length * (gap / top) ** 2 / 3, rel=1e-6)
    assert errors[0, 1] <= 1e-9 * got[0, 1]


@pytest.mark.parametrize("law", [1, 2, 3, 4, 5])
def test_equal_members_give_their_own_bands(law):
    x, y = np.array([1.0, 2.0, 5.0]), np.array([1.0, 3.0, 0.5])
    measure = Measure([([0.0, 1.0], [2.0, 2.0], 2)])
    got, _ = unit_base_band_integrals(measure, [0.0, 1.0], [(x, y, law)] * 2, [0], [2.0], [0.0, 1.0])
    first = integral(x[:2], y[:2], law)
    np.testing.assert_allclose(got[0], [2 * first, 2 * (integral(x, y, law) - first)], rtol=1e-13)


def test_unit_base_on_a_cell_of_a_few_roundings():
    x = np.linspace(0.0, 1.0, 7)
    tables = [(1e6 * x, 1.0 + x, 2), (3.1e6 * x, 2.0 - x, 2)]
    e, mesh = np.array([3e6, 4e6]), 4e6 * np.array([1 - 2e-6, 1 - 1e-6])
    bounds = np.r_[1e3, np.geomspace(1.02e6, 3.0999e6, 40)]
    measure = Measure([(e, [1.0, 1.0], 2)], cuts=mesh)
    got, _ = unit_base_band_integrals(measure, e, tables, [0], bounds, mesh)
    whole = np.array([1.5e6, 1.5 * 3.1e6])
    t = 1 - 0.75e-6 * 8
    assert got.sum() == pytest.approx(np.ptp(mesh) * ((1 - t) * whole[0] + t * whole[1]), rel=1e-12)


def test_a_narrow_peak_that_leaves_a_band_just_after_a_cell_starts():
    e, cell = [1.1e7, 1.2e7], [11052000.0, 11052100.0]
    peaks = [(np.array([0.0, end - 1000.0, end]), np.array([0.0, 1e-3, 0.0]), 1) for end in (8556000.0, 9558000.0)]
    measure = Measure([(np.array(e), np.ones(2), 2)], cuts=cell)
    got, errors = unit_base_band_integrals(measure, e, peaks, [0], [8187300.0, 8607100.0], cell)

    def below(x):
        t = (x - 1.1e7) / 1e6
        v = np.clip(8607100.0 / (8556000.0 + 1002000.0 * t), 0, 1)
        return sum(w * np.maximum(v * end - (end - 1000.0), 0.0) * 1e-3 for w, end in ((1 - t, 8556000.0), (t, 9558000.0)))

    x, w = np.polynomial.legendre.leggauss(2000)
    expected = 50.0 * w @ below(11052050.0 + 50.0 * x)
    assert expected > 0
    np.testing.assert_allclose(got[0], [0.0, expected, 100.0 - expected], atol=2e-5)
    assert np.all(errors[0] < 1e-9 * 100.0)


def test_scaled_by_tables_as_if_they_were_part_of_it():
    rng = np.random.default_rng(5)
    x = np.sort(np.r_[1.0, 9.0, rng.uniform(1.0, 9.0, 300)])
    sigma = (x, rng.uniform(0.1, 5.0, x.size), 2)
    first = ([0.5, 2.0, 2.0, 5.5, 8.5], [1.0, 3.0, 2.0, 0.0, 4.0], [2, 2, 1, 2])
    second = ([1.5, 4.0, 12.0], [0.2, 1.0, 0.7], 2)
    mesh = np.array([1.0, 2.3, 4.1, 4.2, 9.0])
    weight = [lambda e: 1 / e]
    plain = Measure([sigma, first, second], weight, cuts=mesh)
    scaled = ScaledMeasure(Measure([sigma], weight), [first, second])
    assert scaled.range == plain.range
    np.testing.assert_allclose(scaled.integrals(mesh)[0], plain.integrals(mesh)[0], rtol=1e-12)
    lo, hi = np.array([1.6, 2.0, 3.0]), np.array([1.61, 8.4, 3.0001])

    def power(i, start, past):
        return (start[:, None] + past) ** 5

    np.testing.assert_allclose(scaled.integrate(power, lo, hi, 1e-11)[0], plain.integrate(power, lo, hi, 1e-11)[0], rtol=1e-11)


def test_a_measure_is_not_scaled_by_a_curved_table():
    with pytest.raises(ValueError, match="laws 1 and 2"):
        ScaledMeasure(Measure([([1.0, 2.0], [1.0, 1.0], 2)]), [([1.0, 2.0], [1.0, 3.0], 5)])
