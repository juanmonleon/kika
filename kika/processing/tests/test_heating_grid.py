"""The energies the heat is given at: lin-lin between them holds, and the cross sections stay as they were."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing import heating as H
from kika.processing.heating_grid import HEATING_TOLERANCE, heatingOnGrid

IRON = dict(awr=55.454, Z=26)
ONE = m.Polynomial1d(coefficients=np.array([1.0]), domainMin_=0.0, domainMax_=1e8)


def _table(xs, pdf, E):
    xs, pdf = np.asarray(xs, float), np.asarray(pdf, float)
    cdf = np.r_[0.0, np.cumsum(np.diff(xs) * (pdf[1:] + pdf[:-1]) / 2)]
    return m.Xs_pdf_cdf1d(xs=xs, pdf=pdf / cdf[-1], cdf=cdf / cdf[-1], outerDomainValue=E)


def _suite(angular, *levels):
    form = m.AngularTwoBody(angular=angular, productFrame=m.Frame.centerOfMass)
    n = NS(pid="n", distribution=NS(forms={"MonteCarlo": form}), multiplicity=NS(forms={}, form=ONE))
    return NS(reactions=[NS(ENDF_MT=mt, outputChannel=NS(Q=NS(value=Q), products=[n])) for mt, Q in ((2, 0.0), *levels)])


def _missed(suite, grid, sigma, result):
    middle = (grid[1:] + grid[:-1])[np.diff(grid) > 1e-11 * grid[1:]] / 2
    points = np.r_[grid[0], middle, grid[-1]]
    exact = H.heatingOf(suite, points, {mt: np.interp(points, grid, v) for mt, v in sigma.items()}, **IRON)
    return max(np.max(np.abs(np.interp(middle, grid, getattr(result, name)) - getattr(exact, name)[1:-1])
                      / np.maximum(getattr(exact, name)[1:-1], 1e-9)) for name in ("kerma", "kermaLocal", "damage"))


def test_the_heat_and_the_damage_are_linear_between_the_energies_given():
    angular = m.XYs2d(function1ds=[_table([-1, 1], [1, 1], 1e-5), _table([-1, 1], [1, 1], 1e5), _table([-1, 1], [0.1, 1.9], 3e6),
                                   _table([-1, 1], [0.4, 1.6], 2e7)])
    suite = _suite(angular, (51, -8.46e5))
    grid = np.r_[np.geomspace(1e-5, 8.6e5, 60), np.linspace(8.7e5, 2e7, 40)]
    sigma = {2: 3.0 + np.sin(np.arange(100)), 51: np.where(grid > 8.65e5, 1.0, 0.0)}
    assert _missed(suite, grid, sigma, H.heatingOf(suite, grid, sigma, **IRON)) > 0.1
    points, cross, result, steps = heatingOnGrid(suite, grid, sigma, **IRON)
    assert not steps and np.all(np.isin(grid, points)) and len(points) < 6 * len(grid)
    assert _missed(suite, points, cross, result) <= HEATING_TOLERANCE * 1.01
    for mt, values in sigma.items():
        np.testing.assert_allclose(cross[mt], np.interp(points, grid, values), rtol=1e-14)
    # The damage opens where the hardest recoil gives E_d, and one of the energies is that one.
    first = np.flatnonzero(result.damage > 1e-6)[0] - 1
    hardest = 4 * 55.454 / 56.454 ** 2 * points[first]
    assert H.lindhard(hardest * 1.001, 26, 55.454, 26, 55.454, 40.0) > 0 == H.lindhard(hardest * 0.999, 26, 55.454, 26, 55.454, 40.0)
    np.testing.assert_allclose(result.perReaction[2][0] * cross[2] + result.perReaction[51][0] * cross[51], result.kerma)


def test_a_step_of_the_evaluation_is_two_energies_one_after_the_other():
    before, after = _table([-1, 1], [1, 1], 1e6), _table([-1, 1], [0.1, 1.9], 5.0e6)
    angular = m.XYs2d(function1ds=[_table([-1, 1], [1, 1], 1e-5), before, after], interpolation=m.Interpolation.flat)
    suite, grid = _suite(angular), np.r_[1e-5, np.geomspace(1e2, 2e7, 300)]
    points, cross, result, steps = heatingOnGrid(suite, grid, {2: np.full(301, 4.0)}, **IRON)
    assert not steps
    pair = np.flatnonzero(np.diff(points) <= 3e-12 * points[1:])
    np.testing.assert_allclose(points[pair], [5.0e6], rtol=1e-11)
    assert result.kerma[pair[0] + 1] < 0.8 * result.kerma[pair[0]]
    assert _missed(suite, points, cross, result) <= HEATING_TOLERANCE * 1.01


@pytest.mark.parametrize("at, end", [(5e6, 2e7), (5e6, 5e6)])
def test_a_step_where_the_cross_sections_have_one_takes_no_other_energy(at, end):
    angular = m.XYs2d(function1ds=[_table([-1, 1], [1, 1], 1e-5), _table([-1, 1], [0.1, 1.9], at)],
                      interpolation=m.Interpolation.flat)
    face = np.nextafter(at, 0.0)
    grid = np.unique(np.r_[1e-5, np.geomspace(1e2, face, 200), at, np.geomspace(at, end, 50)[1:]])
    points, cross, result, steps = heatingOnGrid(_suite(angular), grid, {2: np.where(grid < at, 4.0, 5.0)}, **IRON)
    assert not steps
    i = np.searchsorted(points, at)
    assert points[i - 1] == face and points[i - 1] - points[i - 2] > 1e3
    heat = lambda mean: 2 * 55.454 / 56.454 ** 2 * at * (1 - mean)                              # noqa: E731
    np.testing.assert_allclose(result.kerma[i - 1:i + 1], [4 * heat(0.0), 5 * heat(0.3)], rtol=5e-3)


def _photons(lines, A):
    """Isotropic photons of one energy each, ``{eV: number per capture}``."""
    return [NS(pid="photon", rate=rate, multiplicity=NS(forms={}, form=ONE), distribution=NS(forms={"MonteCarlo": m.Uncorrelated(
        energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=e, atomicWeightRatio=A), productFrame=m.Frame.lab)}))
        for e, rate in lines.items()]


def test_the_damage_of_a_capture_below_the_threshold_takes_no_energies(monkeypatch):
    # The photons alone displace no Be-11: what is computed there is the rounding of the convolution.
    A, photons = 9.93, _photons({3.7e5: 1.57, 7.4e5: 1e-12}, 9.93)
    monkeypatch.setattr(H, "_yield", lambda p, E: np.full(len(E), p.rate))
    suite = NS(reactions=[NS(ENDF_MT=102, outputChannel=NS(Q=NS(value=5e5), products=photons))])
    grid = np.geomspace(1e-5, 1e3, 400)
    points, cross, result, steps = heatingOnGrid(suite, grid, {102: grid ** -0.5}, awr=A, Z=4)
    assert not steps and len(points) < 1.5 * len(grid)
    exact = H.heatingOf(suite, np.r_[grid[0], np.geomspace(30, 900, 50), grid[-1]], {102: np.ones(52)}, awr=A, Z=4)
    got = np.interp(exact.grid, points, result.damage) / np.interp(exact.grid, points, cross[102])
    assert any("eV per capture" in note for note in result.notes)
    assert exact.damage[-2] > 50 and np.all(np.abs(got - exact.damage) <= 2 * (HEATING_TOLERANCE * exact.damage + 1e-3))


def test_a_step_of_half_an_ev_per_capture_is_still_a_step(monkeypatch):
    # One capture in a hundred gives, from 10 eV on, a photon that displaces an atom.
    A, photons = 9.93, _photons({1.2e6: 0.01}, 9.93)
    monkeypatch.setattr(H, "_yield", lambda p, E: np.where(np.asarray(E) < 10.0, 0.0, p.rate))
    suite = NS(reactions=[NS(ENDF_MT=102, outputChannel=NS(Q=NS(value=5e5), products=photons))])
    grid = np.geomspace(1.0, 100.0, 40)
    points, _, result, steps = heatingOnGrid(suite, grid, {102: np.ones(40)}, awr=A, Z=4)
    assert 0.1 < result.damage[points > 10.1][0] < 1.0
    assert [energy for energy, _ in steps] == pytest.approx([10.0])


def test_a_grid_that_needs_nothing_comes_back_as_it_was():
    suite = _suite(m.Isotropic2d())
    grid = np.r_[1e-5, np.geomspace(2e3, 2e4, 2000)]
    onset = heatingOnGrid(suite, grid[1:], {2: np.full(2000, 4.0)}, **IRON)
    np.testing.assert_array_equal(onset[0], grid[1:])
    np.testing.assert_array_equal(onset[2].damage, H.heatingOf(suite, grid[1:], {2: np.full(2000, 4.0)}, **IRON).damage)
