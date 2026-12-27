"""Group covariance from the covariance of the resonance parameters.

The derivatives of the group averages are held to differences of tables reconstructed with
moved parameters and broadened by the Doppler module, which share no formula with them.
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.model_adapter.parameter_covariances import decodeMF32MT
from kika.endf.reconstruction import context_from_endf
from kika.processing.doppler import DopplerContext, DopplerOptions, SupportPolicy, evaluate_broadened, prepare_curve
from kika.processing.groups import Weight
from kika.processing.resonances import prepare_resolved_derivatives, prepare_resonances
from kika.processing.resonances.derivative_checks import _moved, evaluate_region
from kika.processing.resonances.parameter_covariance import PanelCheckError, group_derivatives, link_covariance, point_derivatives
from kika.processing.resonances.parameter_matching import UnmatchedResonanceError

DATA = Path(__file__).parents[2] / "endf" / "tests" / "data"


@pytest.fixture(scope="module")
def materials():
    cache = {}

    def load(name):
        if name not in cache:
            tape = read_endf(str(DATA / f"{name}.endf"))
            decoded = decodeReactionSuite(tape)
            suite = decoded[0] if isinstance(decoded, tuple) else decoded
            context = context_from_endf(tape, suite)[0]
            derivatives = prepare_resolved_derivatives(suite.resonances, context)
            listed = [c for c in decodeMF32MT(tape.mf[32].mt[151])[0] if hasattr(c.form, "parameters")]
            cache[name] = suite.resonances, context, derivatives, listed
        return cache[name]
    return load


def around(centre, width, reach, points):
    """Energies that follow a level of one width out to ``reach``."""
    steps = width * np.sinh(np.linspace(0, np.arcsinh(reach / width), points))
    return np.unique(np.r_[centre - steps, centre + steps])


SLOWING_DOWN = Weight.slowing_down()


@pytest.mark.parametrize("temperature", [0., 293.6])
def test_the_group_derivatives_are_the_change_of_the_averages_of_the_broadened_tables(materials, temperature):
    resonances, context, derivatives, listed = materials("micro_na23_mf32")
    linked = link_covariance(derivatives, listed)
    centre, width = 53191., 1000.
    level = min((p for p in derivatives.parameters if p.name == "ER"), key=lambda p: abs(p.value - centre))
    centre = level.value
    widths = {p.name: p for p in derivatives.parameters if (p.group, p.resonance) == (level.group, level.resonance)}
    width = widths["GN"].value + widths["GG"].value
    window = centre - 20 * width, centre + 20 * width
    grid = around(centre, width, 20 * width, 400)
    edges = np.array([centre - 12 * width, centre - width, centre, centre + 3 * width])
    found = group_derivatives(derivatives, linked, grid, edges, SLOWING_DOWN, temperature=temperature, window=window,
                              atomic_weight_ratio=context.atomic_weight_ratio)
    fine = around(centre, width, 20 * width, 12000)
    t, w = np.polynomial.legendre.leggauss(6)
    ends = np.unique(np.r_[edges, fine[(fine > edges[0]) & (fine < edges[-1])][::6]])
    half = .5 * np.diff(ends)[:, None]
    points = ends[:-1, None] + half * (t + 1)
    measure = half * w / points
    group = np.searchsorted(edges, points[:, 0]) - 1

    def averages(moves):
        region = next(r for r in prepare_resonances(_moved(resonances, 0, moves), context).regions
                      if r.low == derivatives.low and r.approximation != "Unresolved")
        sigma, out = evaluate_region(fine, region, context), {}
        for mt in (2, 102):
            values = np.interp(points.ravel(), fine, sigma[mt])
            if temperature:
                curve = prepare_curve(((fine, sigma[mt]),), context=DopplerContext(context.atomic_weight_ratio),
                                      source_temperature=0., support=SupportPolicy("zero", "zero"))
                values = evaluate_broadened(curve, points.ravel(), temperature=temperature,
                                            options=DopplerOptions(rtol=1e-9, atol=1e-13)).values
            out[mt] = np.bincount(group, (values.reshape(points.shape) * measure).sum(axis=1)) / np.bincount(group, measure.sum(axis=1))
        return out
    for name, step in (("ER", 1e-3 * width), ("GN", 1e-3 * widths["GN"].value), ("GG", 1e-3 * widths["GG"].value)):
        up, down = averages({widths[name]: step}), averages({widths[name]: -step})
        column = derivatives.parameters.index(widths[name])
        for mt in (2, 102):
            change = (up[mt] - down[mt]) / (2 * step)
            np.testing.assert_allclose(found.averages[mt][:, column], change, atol=2e-5 * abs(change).max())


def test_each_row_of_the_matrix_goes_to_the_parameter_it_names(materials):
    _, _, derivatives, listed = materials("micro_cl35_mf32")
    linked = link_covariance(derivatives, listed)
    levels = derivatives.levels
    for (columns, matrix), covariance in zip(linked.blocks, listed):
        names = [(levels[p.group, p.resonance].energy, p.name) for p in (derivatives.parameters[i] for i in columns)]
        form = covariance.form
        energy = {link.matrixStartIndex + j: form.parameterValues[link.matrixStartIndex]
                  for link in form.parameters for j in range(link.nParameters)}
        label = [n for link in form.parameters for n in link.parameterNames]
        rows = [next(j for j in energy if label[j] == name and abs(energy[j] - e) <= 1e-5 * abs(e)) for e, name in names]
        assert len(set(rows)) == len(rows)
        np.testing.assert_array_equal(matrix, form.matrix[np.ix_(rows, rows)])


def test_the_covariance_is_that_of_the_whole_matrix(materials):
    _, _, derivatives, listed = materials("micro_cm244_mf32")
    linked = link_covariance(derivatives, listed)
    whole = np.zeros((len(derivatives.parameters),) * 2)
    for columns, matrix in linked.blocks:
        whole[np.ix_(columns, columns)] += matrix
    a, b = np.random.default_rng(5).normal(size=(2, 4, len(whole)))
    np.testing.assert_allclose(linked.covariance(a), a @ whole @ a.T, rtol=1e-12)
    np.testing.assert_allclose(linked.covariance(a, b), a @ whole @ b.T, rtol=1e-12)
    np.testing.assert_allclose(linked.variance(a), np.diag(a @ whole @ a.T), rtol=1e-12)


def test_one_uncertainty_moves_every_radius_together_and_several_are_independent(materials):
    _, _, derivatives, listed = materials("micro_na23_mf32")
    radii = [i for i, p in enumerate(derivatives.parameters) if p.group is None]
    stated = lambda *values: link_covariance(derivatives, [replace(c, radiusUncertainty=values) for c in listed])
    a = np.random.default_rng(3).normal(size=(4, len(derivatives.parameters)))
    one = stated(.2)
    columns, matrix = one.blocks[-1]
    assert list(columns) == radii and one.radii_known and not one.radii
    np.testing.assert_allclose(matrix, .04)
    np.testing.assert_array_equal(one.variance_together(a), one.variance(a))
    several = stated(.2, .1, .3)
    np.testing.assert_allclose(several.blocks[-1][1], np.diag([.01, .09, .04][:len(radii)]))
    assert several.radii_known
    whole = link_covariance(derivatives, listed).variance(a) + (a[:, radii] @ [.1, .3, .2][:len(radii)]) ** 2
    np.testing.assert_allclose(several.variance_together(a), whole)
    assert not stated(.2, 0., .3).radii_known


def test_the_index_compares_an_energy_with_what_it_has_to_cross(materials):
    _, _, derivatives, listed = materials("micro_na23_mf32")
    linked = link_covariance(derivatives, listed)
    k = int(np.argmax(linked.energies[:, 1] > 0))
    energy, shift, width = linked.energies[k]
    column = next(i for i in np.flatnonzero(linked.resonance == k) if derivatives.parameters[i].name == "ER")
    a = np.zeros((1, len(derivatives.parameters)))
    a[0, column] = 1.
    widest = linked.relative[linked.resonance == k].max()
    assert linked.index_at(a, [energy])[0] == pytest.approx(max(shift / width, widest))
    assert linked.index_at(a, [energy], 1e9)[0] == pytest.approx(max(widest, 0.), abs=1e-3)
    assert linked.index_over(a, np.array([energy - 4 * shift, energy + 9 * shift]))[0] == pytest.approx(.25)
    assert linked.index_over(a, np.array([energy, energy + 9 * shift]))[0] == 1


def test_the_rounding_of_the_correlations_is_that_of_every_pair(materials):
    _, _, derivatives, listed = materials("micro_cl35_mf32")
    linked = link_covariance(derivatives, listed)
    a = np.random.default_rng(4).normal(size=(3, len(derivatives.parameters)))
    spread, worst = 0, 0
    for columns, matrix in linked.blocks:
        v = abs(a[:, columns]) * np.sqrt(np.diag(matrix))
        off = np.where(matrix != 0, .005, .01)
        np.fill_diagonal(off, 0)
        worst += np.einsum("ij,jk,ik->i", v, off, v)
        spread += 2 / 3 * np.einsum("ij,jk,ik->i", v * v, off * off, v * v)
    found = linked.rounding(a, 2)
    np.testing.assert_allclose(found[0], np.sqrt(spread) / linked.variance(a), rtol=1e-5)
    np.testing.assert_allclose(found[1], worst / linked.variance(a), rtol=1e-5)


def test_a_width_of_zero_with_a_variance_is_left_out_and_named(materials):
    resonances, context, _, listed = materials("micro_cl35_mf32")
    resonances = deepcopy(resonances)
    group = resonances.resolved[0].formalism.spinGroups[0]
    channel = next(k for k, v in enumerate(group.widths[0]) if v and k)
    group.widths[0][channel] = 0.
    linked = link_covariance(prepare_resolved_derivatives(resonances, context), listed)
    assert [(energy, p.name) for energy, p, _ in linked.left_out] == [(group.energies[0], f"GAM{channel + 1}")]


def test_a_matrix_about_other_resonances_is_refused(materials):
    resonances, context, _, listed = materials("micro_na23_mf32")
    resonances = deepcopy(resonances)
    resonances.resolved[0].formalism.resonanceParameters.spinGroups[0].resonances[-1].energy *= 1.01
    with pytest.raises(UnmatchedResonanceError):
        link_covariance(prepare_resolved_derivatives(resonances, context), listed)


def test_a_grid_that_misses_the_shape_of_the_derivatives_stops_the_run(materials):
    _, context, derivatives, listed = materials("micro_na23_mf32")
    linked = link_covariance(derivatives, listed)
    with pytest.raises(PanelCheckError):
        group_derivatives(derivatives, linked, np.geomspace(700., 4e5, 300), [1e3, 1e4, 1e5], SLOWING_DOWN, temperature=0.,
                          atomic_weight_ratio=context.atomic_weight_ratio)


def test_the_derivatives_at_an_energy_are_those_of_a_group_around_it(materials):
    _, context, derivatives, listed = materials("micro_na23_mf32")
    linked = link_covariance(derivatives, listed)
    centre = min((p.value for p in derivatives.parameters if p.name == "ER"), key=lambda e: abs(e - 53191.))
    grid = around(centre, 1000., 20000., 400)
    common = dict(atomic_weight_ratio=context.atomic_weight_ratio, window=(grid[0], grid[-1]))
    at = np.array([centre + 700., centre - 1500.])
    for temperature in (0., 293.6):
        found, _ = point_derivatives(derivatives, linked, grid, at, temperature=temperature, **common)
        for k, e in enumerate(at):
            narrow = group_derivatives(derivatives, linked, grid, [e - .5, e + .5], Weight.constant(), temperature=temperature, **common)
            for mt in (2, 102):
                np.testing.assert_allclose(found[mt][k], narrow.averages[mt][0], atol=1e-5 * abs(found[mt][k]).max())


def test_first_order_is_the_spread_of_drawn_parameters_only_where_the_index_is_small(materials):
    resonances, context, derivatives, listed = materials("micro_na23_mf32")
    linked = link_covariance(derivatives, listed)
    (columns, matrix), = linked.blocks
    listed_values = np.array([p.value for p in derivatives.parameters])
    steps = np.zeros((300, len(listed_values)))
    steps[:, columns] = np.random.default_rng(1).multivariate_normal(np.zeros(len(columns)), matrix, 300)
    is_width = np.array([p.name != "ER" for p in derivatives.parameters])
    steps = np.where(is_width & ((listed_values + steps) * listed_values < 0), -steps - 2 * listed_values, steps)

    def ratios(energy, offsets):
        level = min(derivatives.levels.values(), key=lambda v: abs(v.energy - energy))
        points = level.energy + sum(map(abs, level.widths.values())) * np.array(offsets)
        sets = []
        for step in steps:
            moves = {p: s for p, s in zip(derivatives.parameters, step) if s}
            region = next(r for r in prepare_resonances(_moved(resonances, 0, moves), context).regions if r.low == derivatives.low)
            sets.append(evaluate_region(points, region, context)[102])
        table = derivatives.evaluate(points)[102]
        return np.sqrt(linked.variance(table)) / np.std(sets, axis=0), linked.index_at(table, points)

    ratio, index = ratios(2810., [-.5, 0., .5])
    assert index.max() < .03 and abs(ratio - 1).max() < .15
    ratio, index = ratios(7617., [-20., -.5, .5, 20.])
    assert index.min() > 10 and ratio[[0, 3]].max() < .1 and ratio[1:3].min() > 50
