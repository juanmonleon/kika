"""Covariances of averaged Legendre coefficients against tables moved one interval at a time and against plain integrals."""
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss, legval, legvander

from kika.algebra import LINLIN
from kika.processing.covariances import Component, IntervalState, Stated
from kika.processing.covariances.angular import CENTER, LAB, AngularAverages, AngularDistribution, AngularTables
from kika.processing.groups import Weight
from kika.processing.groups.angular import Cosines, TwoBody, legendre_groups
from kika.processing.groups.integrals import ReactionRate

FLUX = Weight.slowing_down()
MESH = np.array([1e4, 3e5, 9e5, 2.2e6, 6e6])
EDGES = np.array([2e5, 6e5, 1e6, 3e6, 5e6])
ENERGIES = np.array([1e4, 5e5, 1.4e6, 6e6])
NODES = [np.array(c) for c in ([1, .02, .01, 0, 0], [1, .2, .08, .02, .01], [1, -.1, .15, .05, .03], [1, .5, .3, .1, .04])]
SECTION = np.array([1e4, 4e5, 4.2e5, 1e6, 2e6, 6e6]), np.array([10., 8., 14., 5., 6., 3.])
ORDERS = (1, 2)
ELASTIC, LEVEL = TwoBody(1.0, 11.9, 1.0), TwoBody(1.0, 11.9, 1.0, -7e5)


def symmetric(seed, size):
    a = np.random.default_rng(seed).normal(size=(size, size))
    return .01 * a @ a.T


def problem(stated=CENTER, body=ELASTIC, by_rate=True, edges=EDGES, flux=FLUX):
    """Both orders and the cross section, all correlated."""
    n = MESH.size - 1
    whole = symmetric(3, 3 * n)
    names = [2, *((2, l, stated) for l in ORDERS)]
    blocks = {(p, q): [Component(whole[i * n:(i + 1) * n, j * n:(j + 1) * n], MESH, MESH, True)]
              for i, p in enumerate(names) for j, q in enumerate(names) if j >= i}
    tables = AngularTables({2: AngularDistribution(Cosines([(LINLIN, ENERGIES, NODES)], CENTER), body, stated, ORDERS)})
    return AngularAverages(Stated(blocks), {2: (*SECTION, LINLIN)}.__getitem__, edges, flux, tables, by_rate), names, whole


def stepped(x, y, low, high, change):
    """A lin-lin table multiplied by a number between two energies, with a step at each."""
    x, y = (np.concatenate([v, np.repeat(w, 2)]) for v, w in ((x, [low, high]), (y, np.interp([low, high], x, y))))
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order].copy()
    keep = ~(np.r_[False, x[1:] == x[:-1]] & np.r_[x[1:] == x[:-1], False])
    x, y = x[keep], y[keep]
    left = np.r_[x[1:] == x[:-1], False]
    y[((x > low) & (x < high)) | ((x == low) & ~left) | ((x == high) & left)] *= 1 + change
    return x, y


def moved(orders, frame, body, name, low, high, change):
    """The averages with one quantity multiplied by a number between two energies."""
    columns = [stepped(ENERGIES, np.array([n[l] for n in NODES]), low, high, change if name == l else 0.0) for l in range(5)]
    nodes = [np.array(c) for c in zip(*(y for _, y in columns))]
    rate = ReactionRate(*stepped(*SECTION, low, high, change if name == "rate" else 0.0), EDGES, FLUX)
    return legendre_groups(rate, Cosines([(LINLIN, columns[0][0], nodes)], CENTER), orders, body if frame == LAB else None).average


@pytest.mark.parametrize("frame, body", [(CENTER, ELASTIC), (LAB, ELASTIC), (LAB, LEVEL)])
def test_both_parts_are_what_the_averages_do_when_the_tables_move(frame, body):
    found, _, whole = problem(body=body)
    derivatives = {}
    for part, sources, step in (("own", ORDERS, 1.0), ("weight", ("rate",), 1e-4)):
        derivatives[part] = np.array([(moved(ORDERS, frame, body, q, a, b, step) - moved(ORDERS, frame, body, q, a, b, -step)) / (2 * step)
                                      for q in sources for a, b in zip(MESH, MESH[1:])])
    n = MESH.size - 1
    both = np.concatenate([derivatives["weight"], derivatives["own"]])
    for i, l in enumerate(ORDERS):
        for j, m in enumerate(ORDERS):
            pair = (2, l, frame), (2, m, frame)
            for part, matrix, first in ((None, whole, both), ("own", whole[n:, n:], derivatives["own"]), ("weight", whole[:n, :n], derivatives["weight"])):
                wanted = first[:, :, i].T @ matrix @ first[:, :, j]
                np.testing.assert_allclose(found.covariance(*pair, (part, part))[0], wanted, rtol=0, atol=2e-7 * abs(wanted).max())
    assert max(found.checks.values()) <= 1


def to_center(body, energy, order):
    """The coefficients of the laboratory, and what each puts in one of the centre of mass, by the density in the laboratory."""
    mu, w = leggauss(400)
    lab, slope = body.lab_cosine(mu, energy), np.gradient(body.lab_cosine(mu, energy), mu, edge_order=2)
    slope[1:-1] = (body.lab_cosine(mu[1:-1] + 1e-6, energy) - body.lab_cosine(mu[1:-1] - 1e-6, energy)) / 2e-6
    c = np.array([np.interp(energy, ENERGIES, [n[l] for n in NODES]) for l in range(5)])
    b = legvander(lab, 40).T @ (w * legval(mu, c * (np.arange(5) + .5)))
    return b, (np.arange(41) + .5) * ((w * slope * legvander(mu, order)[:, order]) @ legvander(lab, 40)), c[order]


def test_from_the_laboratory_to_the_centre_of_mass():
    found, _, whole = problem(stated=LAB, flux=Weight.constant())
    n, order = MESH.size - 1, 1
    parts = np.zeros((2 * n, EDGES.size - 1))
    cuts = np.unique(np.concatenate([MESH, EDGES, ENERGIES, SECTION[0]]))
    x, w = leggauss(12)
    rate = np.zeros(EDGES.size - 1)
    for low, high in zip(cuts, cuts[1:]):
        g = np.searchsorted(EDGES, low, side="right") - 1
        if not 0 <= g < EDGES.size - 1 or low >= EDGES[-1]:
            continue
        for node, weight in zip(x, w):
            e = .5 * (low + high) + .5 * node * (high - low)
            r = .5 * weight * (high - low) * np.interp(e, *SECTION)
            b, change, wanted = to_center(ELASTIC, e, order)
            assert change @ b == pytest.approx(wanted, abs=1e-7)
            rate[g] += r
            k = np.searchsorted(MESH, low, side="right") - 1
            for i, m in enumerate(ORDERS):
                parts[i * n + k, g] += r * change[m] * b[m]
    parts /= rate
    wanted = parts.T @ whole[n:, n:] @ parts
    np.testing.assert_allclose(found.covariance((2, order, CENTER), None, ("own", "own"))[0], wanted, rtol=0, atol=1e-6 * abs(wanted).max())


def test_the_numbers_of_the_file_come_back():
    for stated in (CENTER, LAB):
        found, names, whole = problem(stated=stated, by_rate=False, edges=MESH)
        n = MESH.size - 1
        a, b = (found.average(q).average for q in names[1:])
        np.testing.assert_allclose(found.covariance(*names[1:])[0] / a[:, None] / b, whole[n:2 * n, 2 * n:], rtol=1e-9)


def test_what_is_left_out_is_counted_and_an_order_without_its_own_is_not_given():
    found, _, _ = problem()
    share = found.missing((2, 1, LAB))
    assert np.all((share > 0) & (share < .1)) and not found.missing((2, 1, CENTER)).any()
    assert np.all(found.state((2, 1, LAB)) == IntervalState.GIVEN) and np.all(found.state((2, 3, LAB)) == IntervalState.NOT_GIVEN)


def test_where_two_cosines_share_one_of_the_laboratory_nothing_is_given_in_the_centre_of_mass():
    edges = np.array([2e5, 7.5e5, 7.7e5, 1e6, 5e6])
    found, _, _ = problem(stated=LAB, body=LEVEL, edges=edges)
    assert LEVEL.threshold < LEVEL.equal < 7.7e5
    np.testing.assert_array_equal(found.state((2, 1, CENTER))[1:], [IntervalState.PARTIAL, IntervalState.GIVEN, IntervalState.GIVEN])


def test_a_distribution_that_ends_in_zeros_ends_before():
    from kika.processing.groups.angular import CosineTable
    null = CosineTable(np.array([-1., 1.]), np.zeros(2))
    regions = [(LINLIN, np.append(ENERGIES, [7e6, 2e7]), [*NODES, null, null])]
    table = AngularTables({2: AngularDistribution(Cosines(regions, CENTER), ELASTIC, CENTER, ORDERS)}).table((2, 1, CENTER))
    assert table[0][-1] == ENERGIES[-1]
