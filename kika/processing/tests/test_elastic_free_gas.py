"""Elastic heat on a free gas, against an average over the target's velocities written apart from it."""
import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing import heating as H
from kika.processing.tabulation.tables import pdfTable

KB = 8.617333262e-5


def _onEveryVelocity(E, A, T, sigma, cosine):
    """(sigma, heat per collision): target velocities V of a Maxwellian, relative direction uniform in cosine.

    Speeds in units where the neutron's energy is v**2. The neutron leaves with the mean velocity
    Vcm + cosine*(A/(A+1))*(v - V), and with the speed A/(A+1)*|v - V| in the centre of mass.
    """
    kT, v = KB * T, np.sqrt(E)
    t, w = np.polynomial.legendre.leggauss(1200)
    c, wc = np.polynomial.legendre.leggauss(400)
    V = 7 * np.sqrt(kT / A) * 0.5 * (1 + t)
    wV = w * V ** 2 * np.exp(-A * V ** 2 / kT)
    V, c = V[:, None], c[None, :]
    relative = v * v + V * V - 2 * v * V * c
    centre2 = (v * v + A * A * V * V + 2 * A * v * V * c) / (A + 1) ** 2
    along = (v * v - A * V * V + (A - 1) * v * V * c) / (A + 1)          # Vcm . (v - V)
    b = A / (A + 1)
    after = centre2 + b * b * relative + 2 * b * cosine(relative) * along
    rate = wV[:, None] * wc[None, :] * np.sqrt(relative) * sigma(relative)
    return rate.sum() / (v * 2 * wV.sum()), (rate * (E - after)).sum() / rate.sum()


@pytest.mark.parametrize("A, T", [(0.99917, 293.6), (11.8969, 600.), (236.0058, 1200.)])
def test_the_heat_is_the_average_over_the_gas(A, T):
    # A resonance at 6 eV a tenth of an eV wide, and a mean cosine that follows the energy.
    sigma = lambda e: 9. + 400. / (1 + ((e - 6.) / 0.1) ** 2)
    cosine = lambda e: 0.02 * e
    kT = KB * T
    e = np.unique(np.concatenate([np.geomspace(1e-9, 40., 6000), np.linspace(4., 8., 6000)]))
    grid = np.array([1e-3, 0.0253, 0.3, 2., 5.7, 6., 6.3, 12.])
    got = H._gasElasticHeat(grid, np.sqrt(A * e / kT), sigma(e), 1 - cosine(e), A, kT)
    expected = np.array([_onEveryVelocity(E, A, T, sigma, cosine)[1] for E in grid])
    np.testing.assert_allclose(got, expected, atol=2e-6 * np.maximum(grid, kT).max() / 400, rtol=2e-5)


def test_the_kernel_gives_the_definition(monkeypatch):
    if H._heating_native is None:
        pytest.skip("no native kernel")
    A, kT = 11.8969, KB * 293.6
    e = np.concatenate([np.geomspace(1e-5, 1., 40), np.linspace(1.01, 3., 3000), [50., 2e4, 2e4, 2e7]])
    s, f = 5 + np.sin(9 * np.arange(len(e))), 1 - 0.3 * np.linspace(0, 1, len(e))
    grid = np.geomspace(1e-6, 2.5e7, 300)
    arguments = (grid, np.sqrt(A * e / kT), s, f, A, kT)
    native = H._gasElasticHeat(*arguments)
    monkeypatch.setattr(H, "_heating_native", None)
    np.testing.assert_allclose(native, H._gasElasticHeat(*arguments), rtol=1e-8, atol=1e-10 * kT)


def _suiteHeat(grid, **options):
    from kika.processing.heating_ledger import momentsOf, labEnergy
    A = 55.454
    mu = np.linspace(-1, 1, 5)
    P1 = lambda E, c: pdfTable(mu, 0.5 * (1 + 3 * c * mu), outer=E)[0]
    form = m.AngularTwoBody(angular=m.XYs2d(function1ds=[P1(1e-5, 0.), P1(1e5, .1), P1(2e7, .3)]),
                            productFrame=m.Frame.centerOfMass)
    boost = H.Boost(grid, A)
    rest = grid - labEnergy([(1., H.NEUTRON_REST_ENERGY, momentsOf(form, boost, H.NEUTRON_REST_ENERGY, 0.))], boost)
    elastic = (np.array([1e-5, 1e3, 2e7]), np.array([10., 8., 2.]))
    return rest, H._elasticHeat(grid, rest, form, A, elastic, 293.6, options.get("thnmax"))


def test_a_fast_neutron_finds_the_target_at_rest_with_the_evaluations_cosine():
    rest, moving = _suiteHeat(np.array([1.3e4, 1.7e5, 1e6, 1.4e7]))
    np.testing.assert_allclose(moving, rest, rtol=1e-5)
    np.testing.assert_allclose(moving[2:], rest[2:], rtol=2e-7)


def test_the_gas_heats_a_slow_neutron_and_stops_at_thnmax():
    grid = np.array([1e-4, 1e-3, 1., 5., 50.])
    rest, moving = _suiteHeat(grid, thnmax=5.)
    assert np.all(moving[:2] < 0) and np.all(rest > 0)
    assert np.all(moving[:4] != rest[:4]) and moving[4] == rest[4]
