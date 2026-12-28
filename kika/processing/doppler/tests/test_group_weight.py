"""The group weight at a temperature, against exact integrals and against the broadened table."""
import numpy as np
import pytest
from scipy.special import erf

from kika._constants import BOLTZMANN_CONSTANT
from kika.algebra import parabola_weights
from kika.processing.doppler import DopplerContext, DopplerOptions, SupportPolicy, evaluate_broadened, prepare_curve
from kika.processing.doppler.group_weight import group_weights, point_weights

AWR, ROOM = 55.454, 293.6


def constant(e):
    return np.ones_like(e)


def slowing_down(e):
    return 1 / e


def gauss(function, edges, pieces=400):
    t, w = np.polynomial.legendre.leggauss(8)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.geomspace(lo, hi, pieces + 1)
        half = .5 * np.diff(x)[:, None]
        out.append(np.sum(half * w * function(x[:-1, None] + half * (t + 1))))
    return np.array(out)


def test_a_parabola_per_panel_integrates_quadratics_against_any_points():
    x = np.array([0., 1., 1.5, 4.])
    panel = np.array([0, 0, 1, 2, 2, 2])
    points, weights = np.array([.2, .9, 1.1, 1.5, 3., 4.]), np.array([1., -2., .5, 3., .25, 1.])
    row = np.array([0, 1, 1, 0, 1, 0])
    nodes, matrix = parabola_weights(x, panel, points, weights, row, 2)
    f = lambda q: 3 * q * q - 2 * q + 5
    np.testing.assert_allclose(nodes, [0, .5, 1, 1.25, 1.5, 2.75, 4])
    np.testing.assert_allclose(matrix @ f(nodes), np.bincount(row, weights * f(points)), rtol=1e-14)
    with pytest.raises(ValueError, match="outside its panel"):
        parabola_weights(x, [0], [1.2], [1.])


@pytest.mark.parametrize("flux", [constant, slowing_down])
def test_at_zero_kelvin_it_is_the_integral_over_the_group(flux):
    grid = np.geomspace(1., 100., 60)
    edges = np.array([1.7, 3.3, 3.4, 50.])
    energies, w = group_weights(grid, edges, flux, temperature=0., atomic_weight_ratio=AWR)
    f = lambda e: 2 + .3 * e - .001 * e * e
    np.testing.assert_allclose(w @ f(energies), gauss(lambda e: flux(e) * f(e), edges), rtol=1e-10)


@pytest.mark.parametrize("flux", [constant, slowing_down])
@pytest.mark.parametrize("awr", [.9992, AWR, 236.])
def test_an_inverse_speed_cross_section_does_not_change_with_temperature(flux, awr):
    grid = np.geomspace(1e-9, 2000., 6000)
    edges = np.geomspace(1e-3, 900., 40)
    energies, w = group_weights(grid, edges, flux, temperature=ROOM, atomic_weight_ratio=awr)
    wanted = gauss(lambda e: flux(e) / np.sqrt(e), edges)
    np.testing.assert_allclose(w @ (1 / np.sqrt(energies)), wanted, rtol=3e-7)


@pytest.mark.parametrize("temperature", [ROOM, 1200.])
def test_it_gives_the_group_integrals_of_the_table_the_doppler_module_broadens(temperature):
    width, centre = .05, 40.
    offsets = np.concatenate([[0], np.geomspace(1e-3, 38, 600)])
    grid = np.unique(np.r_[centre - offsets, centre + offsets])
    table = 500 / (1 + ((grid - centre) / width) ** 2) + 10 / np.sqrt(grid)
    edges = np.array([25., 39.5, 39.98, 40.01, 40.4, 55.])
    curve = prepare_curve(((grid, table),), context=DopplerContext(AWR), source_temperature=0.,
                          support=SupportPolicy("zero", "zero"))
    options = DopplerOptions(rtol=1e-9, atol=1e-12)

    def hot(e):
        order = np.argsort(e.ravel())
        out = np.empty(e.size)
        out[order] = evaluate_broadened(curve, e.ravel()[order], temperature=temperature, options=options).values
        return out.reshape(e.shape)
    energies, w = group_weights(grid, edges, slowing_down, temperature=temperature, atomic_weight_ratio=AWR)
    straight = np.interp(energies, grid, table)
    np.testing.assert_allclose(w @ straight, gauss(lambda e: hot(e) / e, edges, 60), rtol=1e-8)
    at = np.array([40.01, 26., 39.5, 54.])
    nodes, w = point_weights(grid, at, temperature=temperature, atomic_weight_ratio=AWR)
    np.testing.assert_allclose(w @ np.interp(nodes, grid, table), hot(at), rtol=1e-8)


@pytest.mark.parametrize("temperature", [ROOM, 1200.])
@pytest.mark.parametrize("awr", [15.9, 236.])
def test_below_the_grid_a_constant_and_an_inverse_speed_go_on(awr, temperature):
    grid = np.geomspace(1e-5, 5., 3000)
    edges = np.array([1e-5, 1e-4, .1])
    at = np.geomspace(1e-5, .1, 40)
    nodes, w = point_weights(grid, at, temperature=temperature, atomic_weight_ratio=awr, continued=True)
    y = np.sqrt(awr * at / (1e6 * BOLTZMANN_CONSTANT * temperature))
    constant = (1 + .5 / y ** 2) * erf(y) + np.exp(-y * y) / (y * np.sqrt(np.pi))
    np.testing.assert_allclose(w @ (2 + .3 / np.sqrt(nodes)), 2 * constant + .3 / np.sqrt(at), rtol=1e-8)
    energies, w = group_weights(grid, edges, slowing_down, temperature=temperature, atomic_weight_ratio=awr, continued=True)
    np.testing.assert_allclose(w @ (1 / np.sqrt(energies)), 2 * (edges[:-1] ** -.5 - edges[1:] ** -.5), rtol=1e-9)
