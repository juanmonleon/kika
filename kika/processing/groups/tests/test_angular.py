"""Legendre coefficients per group, in both frames, against quadrature that shares no code with them."""
from decimal import Decimal, localcontext
from functools import lru_cache

import numpy as np
import pytest
from scipy import integrate
from scipy.special import eval_legendre

from kika.processing.groups import GroupState, ReactionRate, Weight
from kika.processing.groups.angular import Cosines, CosineTable, TwoBody, legendre_groups
from kika.processing.kinematics import NEUTRON_REST_ENERGY

EDGES = [1.0, 2.0, 3.5, 5.0]
ORDERS = [0, 1, 2, 5]
SERIES = [np.array([1.0, 0.3]), np.array([1.0, 0.5, 0.2, 0.05]), np.array([1.0, 0.1, 0.3])]
TABLES = [CosineTable([-1.0, 0.2, 1.0], [0.3, 0.4, 0.9]), CosineTable([-1.0, 0.0, 0.7, 1.0], [0.6, 0.2, 0.5, 2.0], [2, 4, 2]),
          CosineTable([-0.9, 0.9], [0.5, 0.5])]
ENERGIES = np.array([1.0, 2.5, 5.0])


def rate():
    return ReactionRate([1.0, 5.0], [2.0, 6.0], EDGES, Weight.slowing_down())


def density(node, mu):
    if isinstance(node, CosineTable):
        y = np.interp(mu, node.mu, node.f)
        if np.ndim(node.laws) and 0 < mu < 0.7:
            y = 0.2 * (0.5 / 0.2) ** (mu / 0.7)
        return y
    return sum((l + 0.5) * a * eval_legendre(l, mu) for l, a in enumerate(node))


def size(node):
    return integrate.quad(lambda m: density(node, m), -1, 1, points=[-0.9, 0.0, 0.2, 0.7, 0.9], epsabs=1e-13)[0]


def reference(nodes, law, cosine=lambda mu, e: mu, points=()):
    """The two integrals nested, both adaptive."""
    whole = [size(n) for n in nodes]

    def coefficient(e, l):
        i = 0 if e < 2.5 else 1
        a, b = ENERGIES[i:i + 2]
        t = {1: 0.0, 2: (e - a) / (b - a), 3: np.log(e / a) / np.log(b / a)}[law]
        f = lambda m: (1 - t) * density(nodes[i], m) / whole[i] + t * density(nodes[i + 1], m) / whole[i + 1]
        cuts = [-1, -0.9, 0.0, 0.2, 0.7, 0.9, 1]
        return sum(integrate.quad(lambda m: f(m) * eval_legendre(l, cosine(m, e)), p, q, epsabs=1e-10, epsrel=1e-10)[0]
                   for p, q in zip(cuts, cuts[1:]))

    out = np.zeros((3, len(ORDERS)))
    for g, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
        cuts = sorted({a, b, *[p for p in (2.5, *points) if a < p < b]})
        x, w = np.polynomial.legendre.leggauss(12)
        for p, q in zip(cuts, cuts[1:]):
            for e, u in zip(0.5 * (p + q) + 0.5 * (q - p) * x, 0.5 * (q - p) * w):
                out[g] += [u * (1 + e) / e * coefficient(e, l) for l in ORDERS]
    return out


@pytest.mark.parametrize("nodes", [SERIES, TABLES], ids=["series", "tables"])
@pytest.mark.parametrize("law", [1, 2, 3])
def test_in_the_frame_of_the_file(nodes, law):
    got = legendre_groups(rate(), Cosines([(law, ENERGIES, nodes)], "centerOfMass"), ORDERS)
    np.testing.assert_allclose(got.integral, reference(nodes, law), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got.average[:, 0], 1.0, rtol=1e-13)
    assert got.frame == "centerOfMass"


def lab(reaction, scale=1.0):
    """The cosine from the momenta of both products, with 40 digits, at ``scale`` times the energy given."""
    unit = Decimal(NEUTRON_REST_ENERGY)

    @lru_cache(None)
    def momenta(e):
        with localcontext() as context:
            context.prec = 40
            e = Decimal(float(e)) * Decimal(scale)
            m, target, light = (unit * Decimal(x) for x in (reaction.projectile, reaction.target, reaction.product))
            heavy, whole = m + target - light - Decimal(reaction.q), e + m + target
            s = whole ** 2 - e * (e + 2 * m)
            p = ((s - (heavy + light) ** 2) * (s - (heavy - light) ** 2) / (4 * s)).sqrt()
            return float(p), float(whole / s.sqrt()), float(((e * (e + 2 * m) / s) * (p * p + light ** 2)).sqrt())

    def cosine(mu, e):
        p, gamma, forward = momenta(e)
        along = gamma * p * mu + forward
        return along / np.sqrt(along ** 2 + p * p * (1 - mu) * (1 + mu))
    return cosine


@pytest.mark.parametrize("reaction, scale", [
    (TwoBody(1, 11.9, 1), 1.0), (TwoBody(1, 11.9, 1), 3e7), (TwoBody(1, 0.99917, 1), 1.0), (TwoBody(1, 0.99917, 1), 3e7),
    (TwoBody(1, 6.0, 1, -0.5), 1.0), (TwoBody(1, 6.0, 1, -5e6), 1e7), (TwoBody(1, 3.0, 2, 1.0), 1.0)],
    ids=["elastic", "elastic to 150 MeV", "hydrogen", "hydrogen to 150 MeV", "level", "level to 50 MeV", "exothermic"])
def test_in_the_laboratory(reaction, scale):
    e = scale * np.array([1.0, 5.0])
    moved = ReactionRate(e, [2.0, 6.0], scale * np.array(EDGES), Weight.slowing_down())
    got = legendre_groups(moved, Cosines([(2, scale * ENERGIES, SERIES)], "centerOfMass"), ORDERS, to_lab=reaction)
    np.testing.assert_allclose(got.integral, reference(SERIES, 2, lab(reaction, scale)), rtol=2e-8, atol=2e-8)
    assert got.frame == "lab"


def test_a_photon_as_projectile():
    q, target = -1.6654e6, 8.93478
    reaction = TwoBody(0.0, target, 1.0, q)
    mu = np.linspace(-1, 1, 9)
    for e in (1.7e6, 2.5e6, 1e7, 2e7):
        np.testing.assert_allclose(reaction.lab_cosine(mu, e), lab(reaction)(mu, e), atol=1e-12)
    assert reaction.slowness(reaction.threshold) == 0 and reaction.slowness(reaction.equal) == pytest.approx(1.0, rel=1e-9)
    assert reaction.threshold == pytest.approx(-q * (1 - q / (2 * target * NEUTRON_REST_ENERGY)), rel=1e-12)

    edges = [1.0e6, 2.0e6, 2.0e7]
    flat = Cosines([(2, [1.0e6, 2.0e7], [np.array([1.0])] * 2)], "centerOfMass")
    got = legendre_groups(ReactionRate([reaction.threshold, 2e7], [0.0, 1.0], edges, Weight.constant()), flat, [1], to_lab=reaction)
    x, w = np.polynomial.legendre.leggauss(300)
    for g, (lo, hi) in enumerate(((reaction.threshold, 2e6), (2e6, 2e7))):
        e = lo + (hi - lo) * (0.5 * (x + 1)) ** 2
        mean = [0.5 * w @ lab(reaction)(x, one) for one in e]
        over = w * 0.5 * (x + 1) * (e - reaction.threshold)
        assert got.average[g, 0] == pytest.approx(over @ mean / over.sum(), rel=1e-6)


def test_a_photon_as_product_stays_in_its_frame():
    with pytest.raises(ValueError, match="without mass"):
        legendre_groups(rate(), Cosines([(2, ENERGIES, SERIES)], "centerOfMass"), [1], to_lab=TwoBody(1, 6.0, 0.0, 2.0))


def test_where_both_speeds_are_equal():
    reaction = TwoBody(1, 2.0, 1, -1.0)
    assert reaction.threshold == pytest.approx(1.5) and reaction.equal == pytest.approx(2.0)
    flat = [np.array([1.0])] * 3
    got = legendre_groups(ReactionRate([1.5, 5.0], [0.0, 3.5], EDGES, Weight.constant()), Cosines([(2, [1.5, 2.5, 5.0], flat)],
                          "centerOfMass"), [1], to_lab=reaction)

    def mean(e):
        g = np.sqrt(0.25 * e / (e - 1.5))
        return 2 * g / 3 if g < 1 else 1 - 1 / (3 * g * g)

    for g, (a, b) in enumerate(((1.5, 2.0), (2.0, 3.5), (3.5, 5.0))):
        assert got.integral[g, 0] == pytest.approx(integrate.quad(lambda e: (e - 1.5) * mean(e), a, b, epsrel=1e-12)[0], rel=3e-9)


def test_a_series_that_gives_way_to_tables():
    joined = Cosines([(2, ENERGIES[:2], SERIES[:2]), (2, ENERGIES[1:], TABLES[1:])], "centerOfMass")
    both = legendre_groups(rate(), joined, ORDERS)
    parts = [legendre_groups(rate(), Cosines([region], "centerOfMass"), ORDERS) for region in joined.regions]
    np.testing.assert_allclose(both.integral, sum(p.integral for p in parts), rtol=1e-13)
    assert both.state.tolist() == [0, 0, 0]
    assert parts[1].state.tolist() == [GroupState.NO_DATA, GroupState.PARTIAL_DATA, GroupState.OK]


def test_a_weight_for_every_order():
    x = np.array([1.0, 2.2, 5.0])
    for order, phi in ((0, [1.0, 1.0, 1.0]), (1, [1.0, 0.2, 0.7]), (2, [1.0, 3.0, 0.1])):
        rate = ReactionRate([1.0, 5.0], [2.0, 6.0], EDGES, Weight.table(x, phi))
        got = legendre_groups(rate, Cosines([(2, ENERGIES, SERIES)], "lab"), [order])
        a = [s[order] if order < s.size else 0.0 for s in SERIES]
        flux = lambda e: (1 + e) * np.interp(e, x, phi)
        for g, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
            both = [integrate.quad(f, lo, hi, points=[2.2, 2.5], epsabs=1e-13)[0]
                    for f in (lambda e: flux(e) * np.interp(e, ENERGIES, a), flux)]
            assert got.average[g, 0] == pytest.approx(both[0] / both[1], rel=1e-9, abs=1e-14)


def test_the_laboratory_stays():
    got = legendre_groups(rate(), Cosines([(2, ENERGIES, SERIES)], "lab"), [1], to_lab=TwoBody(1, 6.0, 1))
    same = legendre_groups(rate(), Cosines([(2, ENERGIES, SERIES)], "lab"), [1])
    np.testing.assert_array_equal(got.integral, same.integral)


def test_a_cross_section_that_changes_sign_inside_a_group():
    e = np.array([1.0, 2.0, 3.0, 4.0])
    rate = ReactionRate(e, [0.0, 1.0, -1.0 - 1e-6, 0.0], [1.0, 4.0], Weight.constant())
    out = legendre_groups(rate, Cosines([(2, e[[0, 3]], [[1.0, 0.5], [1.0, 0.5]])], "lab"), [0, 1])
    assert out.size[0] == pytest.approx([1.5, 1.5], rel=1e-2)
    assert out.average[0] == pytest.approx([1.0, 0.5])


@pytest.mark.parametrize("off, state", [(1e-15, GroupState.OK), (-1e-15, GroupState.OK), (1e-11, GroupState.PARTIAL_DATA)])
def test_rounding_in_a_rate_that_cancels_is_not_missing_data(off, state):
    rate = ReactionRate([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, -1.0 - 1e-6, 0.0], [1.0, 4.0], Weight.constant())
    integral, size = rate.times().integrals(rate.edges)
    assert rate.result(integral, size, 1e-11 * size, integral, integral + off * size).state[0] == state
