"""The cell means of the MF34 collapse against adaptive quadrature of the same integrals."""
import numpy as np
import pytest
from scipy import integrate

from kika.cov.multigroup.collapse import LegendreSource, _weight, compute_base_cell_means, reaction_rate
from kika.processing.groups.angular import TwoBody

_E = np.array([1e-5, 1.0, 1e3, 1e5, 1e6, 5e6, 2e7])
_A1 = np.array([0.0, 0.01, 0.05, 0.2, 0.5, 0.7, 0.9])
_GRID = np.array([1e-5, 0.1, 10.0, 1e4, 3e5, 2e6, 2e7])
_SIGMA = (np.array([1e-5, 0.05, 3.0, 2e4, 2.1e4, 2.2e4, 4e6, 2e7]), np.array([9.0, 3.0, 5.0, 4.0, 60.0, 2.0, 3.0, 1.0]))
_FLUX = {"constant": lambda e: 1.0, "lethargy": lambda e: 1.0 / e, "maxwellian": lambda e: e * np.exp(-e / 0.0253),
         "fission": lambda e: np.sqrt(e) * np.exp(-e / 1.29e6)}


def integrals(function, grid, breaks):
    out = []
    for lo, hi in zip(grid[:-1], grid[1:]):
        x = np.unique(np.r_[lo, hi, breaks[(breaks > lo) & (breaks < hi)], np.geomspace(lo, hi, 12)[1:-1]])
        out.append(sum(integrate.quad(function, a, b, epsrel=1e-13, epsabs=0.0)[0] for a, b in zip(x[:-1], x[1:])))
    return np.array(out)


@pytest.mark.parametrize("name", _FLUX)
@pytest.mark.parametrize("section", [None, _SIGMA], ids=["flux alone", "sigma"])
def test_the_means_are_the_integrals(name, section):
    phi = _FLUX[name]
    grid = _GRID[:3] if name == "maxwellian" else _GRID

    def rate(e):
        return phi(e) * (1.0 if section is None else np.interp(e, *section))

    breaks = np.union1d(_E, _SIGMA[0])
    flux = integrals(rate, grid, breaks)
    wanted = integrals(lambda e: rate(e) * np.interp(e, _E, _A1), grid, breaks) / flux
    source = LegendreSource(_E, {0: np.ones_like(_E), 1: _A1}, frame="LAB")
    means, got = compute_base_cell_means(reaction_rate(grid, _weight(name)[0], section), source, [0, 1])
    assert np.array_equal(means[0], np.ones(grid.size - 1))
    assert np.allclose(got, flux, rtol=1e-9, atol=0)
    assert np.allclose(means[1], wanted, rtol=1e-9, atol=0)


@pytest.mark.parametrize("q", [0.0, -846.8e3])
def test_the_change_of_frame_is_done_at_every_energy(q):
    awr = 55.45
    kinematics = TwoBody(1.0, awr, 1.0, q)
    mu, w = np.polynomial.legendre.leggauss(60)
    P = np.polynomial.legendre.legvander(mu, 5)
    threshold = -q * (awr + 1) / awr
    grid = np.array([1.05 * threshold + 1e5, 1.5e6, 2e6, 2e7])
    a = np.array([[1.0, 0.1, 0.02, 0.0, 0.0, 0.0], [1.0, 0.5, 0.3, 0.1, 0.05, 0.01], [1.0, 0.8, 0.6, 0.4, 0.3, 0.2]])
    e = np.array([grid[0], 3e6, 2e7])

    def laboratory(energy, l):
        now = np.array([np.interp(energy, e, column) for column in a.T])
        f = P @ (now * (np.arange(6) + 0.5))
        return (w * f) @ np.polynomial.legendre.legvander(kinematics.lab_cosine(mu, energy), l)[:, l]

    source = LegendreSource(e, dict(enumerate(a.T)), frame="CM", to_lab=kinematics)
    means, _ = compute_base_cell_means(reaction_rate(grid, _weight("constant")[0]), source, [1, 3])
    for l in (1, 3):
        wanted = integrals(lambda x: laboratory(x, l), grid, e) / np.diff(grid)
        assert np.allclose(means[l], wanted, rtol=0, atol=1e-9)


def test_nothing_is_averaged_where_there_is_no_cross_section():
    section = (np.array([1e5, 1e6]), np.array([2.0, 2.0]))
    source = LegendreSource(_E, {0: np.ones_like(_E), 1: _A1}, frame="LAB")
    means, flux = compute_base_cell_means(reaction_rate(_GRID, _weight("constant")[0], section), source, [0, 1])
    assert np.array_equal(flux > 0, [False, False, False, True, True, False])
    assert np.array_equal(means[0], flux > 0) and np.all(means[1][flux == 0] == 0)
