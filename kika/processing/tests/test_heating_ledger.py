"""The energy ledger: relativistic kinematics, moments under the file's interpolation law, and the recoil."""
import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing.heating import NEUTRON_REST_ENERGY as MN
from kika.processing.heating_ledger import Boost, Moments, momentsOf, momentumRecoil


def _table(x, p, outer, flat=False):
    x, p = np.asarray(x, float), np.asarray(p, float)
    area = np.sum(np.diff(x) * (p[:-1] if flat else (p[:-1] + p[1:]) / 2))
    return m.Xs_pdf_cdf1d(xs=x, pdf=p / area, cdf=np.linspace(0, 1, len(x)), outerDomainValue=outer,
                          interpolation=m.Interpolation.flat if flat else m.Interpolation.linlin)


def _dense(x, y, n=200001):
    """∫ y dx of a function on [x0, x1] by the midpoint rule in √x."""
    r = np.linspace(np.sqrt(x[0]), np.sqrt(x[1]), n)
    c = 0.5 * (r[:-1] + r[1:])
    return np.sum(y(c * c) * 2 * c * np.diff(r))


@pytest.mark.parametrize("A, Q", [(0.9991673, 0.0), (11.9, -4.44e6), (55.454, -846778.0), (236.0, 2.0e6)])
def test_two_body_products_close_energy_and_momentum(A, Q):
    boost = Boost(np.array([1e6, 8e6, 2e7]) + 1.2 * max(-Q, 0.0), A)
    partner = boost.masses - Q - MN
    Tn, pn = boost.twoBody(Q, MN)
    TR, pR = boost.twoBody(Q, partner)
    np.testing.assert_allclose(pn, pR, rtol=1e-9)
    for mu in (-1.0, 0.3, 1.0):
        total = boost.toLab(Tn, mu * pn, MN) + boost.toLab(TR, -mu * pR, partner)
        np.testing.assert_allclose(total, boost.E + Q, rtol=1e-9)


def test_two_body_tends_to_the_newtonian_limit():
    A = 55.454
    boost = Boost(np.array([1.0]), A)
    np.testing.assert_allclose(boost.twoBody(0.0, MN)[0], (A / (A + 1)) ** 2, rtol=1e-6)


def test_frames_are_inverse():
    boost = Boost(np.array([2e7]), 8.9)
    T, p = np.array([3.1e6]), np.array([2.2e7])
    lab = boost.toLab(T, p, MN)
    forward = (1 + boost.coshLess1) * p + boost.sinh * (T + MN)
    back = boost.toCM(lab, forward, MN)
    np.testing.assert_allclose(back[0], T, rtol=1e-9)
    np.testing.assert_allclose(back[1], p, rtol=1e-9)


@pytest.mark.parametrize("lows", [(0.0, 0.0), (1e4, 3e5)])
@pytest.mark.parametrize("points", [3, 60])
def test_unit_base_moments_are_those_of_the_interpolated_distribution(lows, points):
    (a0, a1), (b0, b1) = (lows[0], 1.3e6), (lows[1], 6.0e6)
    xa, xb = np.linspace(a0, a1, 6), np.linspace(b0, b1, 9)
    pa, pb = np.array([1, 4, 3, 2, 1, 0.0]), np.array([0, 5, 6, 4, 3, 2, 1, 0.5, 0.0])
    mua, mub = np.linspace(0.0, 0.5, 6), np.linspace(0.1, 0.9, 9)
    angular = lambda mus, xs, E: m.XYs2d(function1ds=[                                      # noqa: E731
        _table([-1, 1], [0.5 - 1.5 * c / 3 * 1, 0.5 + 1.5 * c / 3 * 1], x) for c, x in zip(mus, xs)], outerDomainValue=E)
    form = m.EnergyAngularMC(
        energy=m.XYs2d(function1ds=[_table(xa, pa, 2e6), _table(xb, pb, 8e6)],
                       interpolationQualifier=m.InterpolationQualifier.unitBase),
        energyAngular=m.XYs3d(function2ds=[angular(mua, xa, 2e6), angular(mub, xb, 8e6)]),
        productFrame=m.Frame.centerOfMass)
    boost = Boost(np.linspace(2e6, 8e6, points), 55.454)
    got = momentsOf(form, boost, MN, 0.0)
    i = points // 2
    f = (boost.E[i] - 2e6) / 6e6
    low, high = (1 - f) * a0 + f * b0, (1 - f) * a1 + f * b1
    expected = np.zeros(3)
    for w, x, table, mus in ((1 - f, xa, form.energy.function1ds[0], mua), (f, xb, form.energy.function1ds[1], mub)):
        back = lambda e, x=x: x[0] + (e - low) / (high - low) * (x[-1] - x[0])              # noqa: E731
        # the mean cosine of the angular tables above is c/3
        density = lambda e: np.interp(back(e), x, table.pdf) * (x[-1] - x[0]) / (high - low)  # noqa: E731,B023
        cosine = lambda e: np.interp(back(e), x, mus) / 3                                    # noqa: E731,B023
        for k, g in enumerate((lambda e: e, lambda e: e * e, lambda e: cosine(e) * np.sqrt(e * (e + 2 * MN)))):  # noqa: B023
            expected[k] += w * _dense((low, high), lambda e: density(e) * g(e))              # noqa: B023
    np.testing.assert_allclose([got.energy[i], got.square[i], got.forward[i]], expected, rtol=2e-6)


def test_without_unit_base_the_moments_are_linear():
    form = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.lab, energy=m.XYs2d(function1ds=[
        _table([0, 1e6], [1, 1], 1e6), _table([0, 4e6], [1, 1], 5e6)]))
    got = momentsOf(form, Boost(np.array([1e6, 3e6, 5e6, 9e6]), 100.0), MN, 0.0)
    np.testing.assert_allclose(got.energy, [5e5, 1.25e6, 2e6, 2e6], rtol=1e-12)


def test_recoil_of_one_particle_is_the_two_body_one():
    A, Q = 8.9, -1.7e6
    boost = Boost(np.array([5e6, 2e7]), A)
    T, p = boost.twoBody(Q, MN)
    recoil = momentumRecoil([(np.ones(2), MN, Moments(T, T * T, 0.4 * p, True))], boost, Q)
    np.testing.assert_allclose(recoil + boost.toLab(T, 0.4 * p, MN), boost.E + Q, rtol=1e-9)


def test_recoil_of_two_particles_against_simulation():
    A, Q, n = 55.454, -1.12e7, 400000
    rng = np.random.default_rng(5)
    boost = Boost(np.array([1.5e7]), A)
    e = rng.uniform(2e5, 2e6, (2, n))
    mu = 2 * np.sqrt(rng.uniform(0, 1, (2, n))) - 1
    p = np.sqrt(e * (e + 2 * MN))
    phi = rng.uniform(0, 2 * np.pi, (2, n))
    side = p * np.sqrt(1 - mu * mu)
    vector = -np.array([(side * np.cos(phi)).sum(0), (side * np.sin(phi)).sum(0), (p * mu).sum(0)])
    M = boost.masses - Q - 2 * MN
    T = np.sqrt(M * M + (vector ** 2).sum(0)) - M
    expected = np.mean(boost.toLab(T, vector[2], M))
    moments = Moments(np.array([e.mean()]), np.array([(e * e).mean()]), np.array([(p * mu).mean()]), True)
    np.testing.assert_allclose(momentumRecoil([(np.full(1, 2.0), MN, moments)], boost, Q), expected, rtol=5e-3)
