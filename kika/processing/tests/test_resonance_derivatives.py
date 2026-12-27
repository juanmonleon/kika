"""The derivatives of the cross sections with respect to the listed resonance parameters.

They are held to differences of the reconstruction itself with one listed number moved, which
share no formula with them.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.reconstruction import context_from_endf
from kika.nuclear_data.model.resonances.breit_wigner import CompetitiveChannel
from kika.processing.resonances import (DerivativeCheckError, UnsupportedResonanceError, prepare_resolved_derivatives, prepare_resonances,
                                        prepare_unresolved_derivatives)
from kika.processing.resonances import _rm_acceleration, derivative_checks, parameter_derivatives, unresolved_derivatives
from kika.processing.resonances.fluctuations import width_products
from kika.processing.resonances.unresolved_derivatives import width_product_derivatives

DATA = Path(__file__).parents[2] / "endf" / "tests" / "data"
RESOLVED = ("micro_na23_mf32", "micro_th232_mf32", "micro_mn55_mf2", "micro_cl35_mf32", "micro_cm244_mf32")
EIGHTH_ORDER = ((1, 4 / 5), (2, -1 / 5), (3, 4 / 105), (4, -1 / 280))


@pytest.fixture(scope="module")
def materials():
    cache = {}

    def load(name):
        if name not in cache:
            tape = read_endf(str(DATA / f"{name}.endf"), mf_numbers=[1, 2, 3])
            decoded = decodeReactionSuite(tape)
            suite = decoded[0] if isinstance(decoded, tuple) else decoded
            cache[name] = suite.resonances, context_from_endf(tape, suite)[0]
        return cache[name]
    return load


def moved(resonances, parameter, step):
    """A copy of the resonances with one listed number changed by ``step``."""
    copy = deepcopy(resonances)
    formalism = copy.resolved[0].formalism
    if hasattr(formalism, "resonanceParameters"):
        row = formalism.resonanceParameters.spinGroups[parameter.group].resonances[parameter.resonance]
        name = dict(ER="energy", GN="neutronWidth", GG="captureWidth", GF="fissionWidth")[parameter.name]
        setattr(row, name, getattr(row, name) + step)
        if parameter.name != "ER" and row.totalWidth is not None:
            row.totalWidth += step
        return copy
    group = formalism.spinGroups[parameter.group]
    if parameter.name == "ER":
        energies = list(group.energies)
        energies[parameter.resonance] += step
        group.energies = type(group.energies)(energies) if isinstance(group.energies, (list, tuple)) else np.array(energies)
        return copy
    row = list(group.widths[parameter.resonance])
    column = [k for k, value in enumerate(row) if value == parameter.value][0]
    if parameter.name.startswith("GAM"):
        column = int(parameter.name[3:]) - 1
    row[column] += step
    if isinstance(group.widths, np.ndarray):
        group.widths = group.widths.copy()
        group.widths[parameter.resonance, column] += step
    else:
        group.widths[parameter.resonance] = type(group.widths[parameter.resonance])(row)
    return copy


@pytest.mark.parametrize("name", RESOLVED)
def test_a_derivative_is_the_change_of_the_reconstruction_when_a_listed_number_moves(materials, name):
    resonances, context = materials(name)
    derivatives = prepare_resolved_derivatives(resonances, context)
    listed = [p for p in derivatives.parameters if p.group is not None]
    rows = sorted({(p.group, p.resonance) for p in listed if derivatives.low < p.value < derivatives.high and p.name == "ER"})
    chosen = {rows[i] for i in (0, len(rows) // 2, len(rows) - 1)}
    wanted = [p for p in listed if (p.group, p.resonance) in chosen and p.value]
    widths = {row: sum(abs(p.value) for p in wanted if (p.group, p.resonance) == row and p.name != "ER") for row in chosen}
    centres = {(p.group, p.resonance): p.value for p in wanted if p.name == "ER"}
    computed = derivatives.select(wanted)
    for column, p in enumerate(wanted):
        width = widths[p.group, p.resonance]
        energies = np.clip(centres[p.group, p.resonance] + width * np.array([-3., -.4, .6, 5.]), derivatives.low, derivatives.high)
        step = 2e-3 * (width if p.name == "ER" else abs(p.value))
        got, expected = computed.evaluate(energies), 0.
        for k, weight in EIGHTH_ORDER:
            up, down = (prepare_resonances(moved(resonances, p, sign * k * step), context).evaluate(energies) for sign in (1, -1))
            expected = {mt: (expected[mt] if expected else 0.) + weight * (up[mt] - down[mt]) / step for mt in got if mt in up}
        size = max(np.max(abs(v)) for v in expected.values())
        for mt, value in expected.items():
            np.testing.assert_allclose(got[mt][:, column], value, rtol=0, atol=1e-6 * size, err_msg=f"{p} MT{mt}")


@pytest.mark.parametrize("name", RESOLVED)
def test_the_compiled_sums_are_those_of_the_formulas(materials, name):
    if _rm_acceleration._native is None:
        pytest.skip("optional extension unavailable")
    resonances, context = materials(name)
    derivatives = prepare_resolved_derivatives(resonances, context)
    energies = np.geomspace(max(derivatives.low, 1e-2), 0.999 * derivatives.high, 40)
    shape = len(derivatives.reactions) - 1, len(energies), len(derivatives.parameters)
    results = []
    for native in (True, False):
        values, out = np.empty(shape[:2]), np.empty(shape)
        derivatives._fill(energies, values, out, 3 if native else 1, native=native)
        results.append((values, out))
    (values, out), (expected_values, expected) = results
    np.testing.assert_allclose(values, expected_values, rtol=0, atol=1e-13 * expected_values.max())
    assert np.all(abs(out - expected) <= 1e-9 * abs(expected).max(axis=0) + 1e-300)
    sigma = prepare_resonances(resonances, context).evaluate(energies)
    np.testing.assert_allclose(values.sum(axis=0), sigma[1], rtol=1e-10)


def test_the_reduced_forms_are_the_products_with_the_whole_table(materials, monkeypatch):
    resonances, context = materials("micro_na23_mf32")
    derivatives = prepare_resolved_derivatives(resonances, context)
    energies = np.linspace(derivatives.low + 1, derivatives.high, 23)
    table = derivatives.evaluate(energies)
    monkeypatch.setattr(parameter_derivatives, "_BLOCK_BYTES", 1)
    rng = np.random.default_rng(3)
    weights, matrix = rng.random((2, 23)), rng.random((len(derivatives.parameters), 3))
    weighted, projected = derivatives.weighted(energies, weights), derivatives.projected(energies, matrix)
    for mt in table:
        np.testing.assert_allclose(weighted[mt], weights @ table[mt], rtol=1e-12, atol=1e-12 * abs(table[mt]).max())
        np.testing.assert_allclose(projected[mt], table[mt] @ matrix, rtol=1e-12, atol=1e-12 * abs(table[mt]).max())
    np.testing.assert_allclose(table[1], sum(table[mt] for mt in table if mt != 1), rtol=1e-12, atol=1e-300)
    every_other = derivatives.evaluate(energies[::2])
    np.testing.assert_allclose(every_other[2], table[2][::2], rtol=1e-12, atol=1e-12 * abs(table[2]).max())


@pytest.mark.parametrize("name", RESOLVED)
def test_each_run_reports_the_checks_of_its_region(materials, name):
    derivatives = prepare_resolved_derivatives(*materials(name))
    check = derivatives.check
    assert {"all", "ER"} <= set(check.probes)
    assert max(check.probes.values()) < 1e-7
    assert (check.identity is not None) == (name in ("micro_th232_mf32", "micro_mn55_mf2", "micro_cl35_mf32"))
    assert derivatives.select(derivatives.parameters[:1]).check is check


def broken(derivatives, attribute, change):
    for sector in derivatives._sectors:
        setattr(sector, attribute, change(getattr(sector, attribute)))
    return derivatives


@pytest.mark.parametrize("attribute, change, message", [
    ("width_slope", lambda v: 1.001 * v, "moving GN"),
    ("energy_slope", lambda v: 0 * v, "moving ER"),
    ("capture_sign", lambda v: -v, "moving GG"),
    ("radius_moves_widths", lambda v: False, "moving AP"),
    ("a", lambda v: 1.0001 * v, "differ from the reconstruction"),
])
def test_an_error_in_the_derivatives_stops_the_run(materials, attribute, change, message):
    derivatives = broken(prepare_resolved_derivatives(*materials("micro_th232_mf32")), attribute, change)
    derivatives._check = None if message.startswith("moving") else "passed"
    with pytest.raises(DerivativeCheckError, match=message):
        derivatives.evaluate([0.5 * derivatives.high])


def test_an_error_in_the_sums_stops_the_run(materials, monkeypatch):
    derivatives = prepare_resolved_derivatives(*materials("micro_th232_mf32"))
    kind = type(derivatives._sectors[0])
    monkeypatch.setattr(kind, "native", False)
    right = kind.accumulate

    def wrong(self, functions, columns, radius_column, out, values, total):
        right(self, functions, columns, radius_column, out, values, total)
        out[0][:, columns[:, 1]] *= 1.0001
    monkeypatch.setattr(kind, "accumulate", wrong)
    with pytest.raises(DerivativeCheckError, match="sum over the reactions"):
        derivatives.check


def test_a_width_derivative_that_goes_through_zero_is_not_an_error(materials):
    """Half a width from a level with a tiny neutron width, the derivatives of its capture width are lost to rounding."""
    resonances, context = materials("micro_th232_mf32")
    resonances = deepcopy(resonances)
    for group in resonances.resolved[0].formalism.spinGroups:
        group.widths = [(1e-6 * neutron, *others) for neutron, *others in group.widths]
    derivatives = prepare_resolved_derivatives(resonances, context)
    energies = derivative_checks.probe_energies(derivatives)
    assert derivative_checks._flux_identity(derivatives, energies, 1)[0] < 1e-13


def test_two_exchanged_columns_and_a_wrong_zero_width_stop_the_run(materials):
    derivatives = prepare_resolved_derivatives(*materials("micro_na23_mf32"))
    columns = max(derivatives._columns, key=len)
    columns[[0, 1], 1] = columns[[1, 0], 1]
    with pytest.raises(DerivativeCheckError, match="moving GN"):
        derivatives.check
    derivatives = prepare_resolved_derivatives(*materials("micro_na23_mf32"))
    for columns in derivatives._columns:
        columns[:, 3] = columns[:, 3][::-1]
    with pytest.raises(DerivativeCheckError, match="moving zero"):
        derivatives.check


def test_a_reaction_without_derivatives_stops_the_run(materials, monkeypatch):
    derivatives = prepare_resolved_derivatives(*materials("micro_na23_mf32"))
    kind = type(derivatives._sectors[0])
    monkeypatch.setattr(kind, "native", False)
    right = kind.accumulate

    def wrong(self, energies, columns, radius_column, out, values):
        right(self, energies, columns, radius_column, out, values)
        out[1] = 0.
    monkeypatch.setattr(kind, "accumulate", wrong)
    with pytest.raises(DerivativeCheckError, match=r"1\.0e\+00 \(moving"):
        derivatives.check


def test_an_error_in_a_column_that_weighs_little_stops_the_run(materials, monkeypatch):
    derivatives = prepare_resolved_derivatives(*materials("micro_cl35_mf32"))
    right, energies = derivatives._blocks, derivative_checks.probe_energies(derivatives)
    sigma = derivative_checks.evaluate_region(energies, derivatives._region, derivatives._context, native=True)[1]
    names, steps = derivative_checks._directions(derivatives.parameters)
    share = derivative_checks._probe(derivatives, energies, names, steps, sigma, 1, {})[1]
    column = next(i for i, p in enumerate(derivatives.parameters) if p.name == "ER" and share[i] < 5e-5)
    assert derivatives.check.unseen == 12 and derivatives.check.unseen_effect < 1e-6
    derivatives._check = None

    def wrong(energies, workers):
        for chosen, values, block in right(energies, workers):
            block = block.copy()
            block[..., column] *= 1.01
            yield chosen, values, block
    monkeypatch.setattr(derivatives, "_blocks", wrong)
    with pytest.raises(DerivativeCheckError, match=r"moving hidden\)$"):
        derivatives.check


@pytest.mark.parametrize("name", RESOLVED)
def test_the_energies_between_the_probes_pass_them_too(materials, name, monkeypatch):
    derivatives = prepare_resolved_derivatives(*materials(name))
    low = max(derivatives.low, 1e-3)
    levels = np.array([p.value for p in derivatives.parameters if p.name == "ER" and low < p.value < derivatives.high])
    dense = np.geomspace(low, 0.9999 * derivatives.high, 1500)
    monkeypatch.setattr(derivative_checks, "probe_energies", lambda _: np.unique(np.r_[dense, levels[:300]]))
    assert max(derivatives.check.probes.values()) < 5e-7


def test_a_probe_that_fails_for_its_step_is_made_again_with_a_smaller_one(materials, monkeypatch):
    """The error of the difference falls with the step; that of a derivative does not."""
    monkeypatch.setattr(derivative_checks, "_STEP", 40 * derivative_checks._STEP)
    derivatives = prepare_resolved_derivatives(*materials("micro_na23_mf32"))
    check = derivatives.check
    assert check.repeated and min(check.repeated.values()) > derivative_checks.PROBE_TOLERANCE
    assert all(check.probes[name] <= derivative_checks.PROBE_TOLERANCE for name in check.repeated)
    derivatives = prepare_resolved_derivatives(*materials("micro_na23_mf32"))
    right = type(derivatives)._blocks

    def wrong(self, *args, **kwargs):
        for chosen, values, block in right(self, *args, **kwargs):
            yield chosen, values, block * (1 + 1e-6)
    monkeypatch.setattr(type(derivatives), "_blocks", wrong)
    with pytest.raises(DerivativeCheckError, match="moving"):
        derivatives.check


def test_the_scattering_radius_moves_the_hard_sphere_and_the_widths_of_l_above_zero(materials):
    resonances, context = materials("micro_th232_mf32")
    derivatives = prepare_resolved_derivatives(resonances, context)
    radii = [p for p in derivatives.parameters if p.group is None]
    assert [p.name for p in radii] == ["AP0", "AP1"]
    energies = np.array([25., 200., 3000.])
    got = derivatives.select(radii).evaluate(energies)
    prepared = prepare_resonances(resonances, context).regions[0]
    from dataclasses import replace
    from kika.processing.resonances.prepare import PreparedResonances
    from kika.processing.resonances.radii import RadiusFunction
    for column, l in enumerate((0, 1)):
        step, expected = 1e-3, 0.
        for k, weight in EIGHTH_ORDER:
            sides = []
            for sign in (1, -1):
                groups = []
                for g in prepared.groups:
                    if g.l == l:
                        old, new = g.phase_radius.constant, g.phase_radius.constant + sign * k * step
                        k2 = (g.context or context).k_squared_per_ev
                        levels = tuple(replace(lv, neutron_amplitude=lv.neutron_amplitude * np.sqrt(_penetrability(
                            l, np.sqrt(k2 * abs(lv.energy)) * old) / _penetrability(l, np.sqrt(k2 * abs(lv.energy)) * new)))
                            for lv in g.levels)
                        g = replace(g, channel_radius=RadiusFunction(constant=new), phase_radius=RadiusFunction(constant=new),
                                    levels=levels)
                    groups.append(g)
                sides.append(_evaluate(replace(prepared, groups=tuple(groups)), energies, context))
            expected = {mt: (expected[mt] if expected else 0.) + weight * (sides[0][mt] - sides[1][mt]) / step for mt in sides[0]}
        for mt in (1, 2, 102):
            np.testing.assert_allclose(got[mt][:, column], expected[mt], rtol=1e-6, atol=1e-9)


def _penetrability(l, rho):
    from kika.processing.resonances.channel_functions import neutral_channel_functions
    return neutral_channel_functions(l, np.atleast_1d(rho))[0][0]


def _evaluate(region, energies, context):
    from kika.processing.resonances.prepare import evaluate_region
    return evaluate_region(energies, region, context)


def test_a_particle_width_of_zero_has_no_column(materials):
    resonances, context = materials("micro_cl35_mf32")
    derivatives = prepare_resolved_derivatives(resonances, context)
    assert all(p.value for p in derivatives.parameters if p.name.startswith("GAM") and p.name != "GAM1")


def test_the_total_leaves_out_a_competitive_reaction_of_the_background_and_any_other_is_refused(materials):
    resonances, context = materials("micro_na23_mf32")
    changed = deepcopy(resonances)
    for group in changed.resolved[0].formalism.resonanceParameters.spinGroups:
        group.competitiveChannel = CompetitiveChannel(Q=-1e3, L=0, channelRadius=5., inEvaluatedBackground=True)
        for r in group.resonances:
            r.totalWidth = r.neutronWidth + r.captureWidth + r.fissionWidth + 0.5 * r.captureWidth
    derivatives = prepare_resolved_derivatives(changed, context)
    level = next(p for p in derivatives.parameters if p.name == "ER" and derivatives.low < p.value < derivatives.high)
    energies, step = level.value * (1 + 1e-3 * np.array([-3., -.4, .6, 5.])), 1e-6 * level.value
    got = derivatives.evaluate(energies)
    assert prepare_resonances(changed, context).evaluate(energies)[51].min() > 0 and 51 not in got
    for p in (level, *(q for q in derivatives.parameters if (q.group, q.resonance) == (level.group, level.resonance) and q.name in ("GN", "GG"))):
        h = step if p is level else 2e-3 * p.value
        change = {}
        for k, weight in EIGHTH_ORDER:
            for sign in (1, -1):
                for mt, value in prepare_resonances(moved(changed, p, sign * k * h), context).evaluate(energies).items():
                    change[mt] = change.get(mt, 0.) + sign * weight * value / h
        change[1] = change[1] - change[51]
        for mt, value in got.items():
            np.testing.assert_allclose(value[:, derivatives.parameters.index(p)], change[mt], rtol=0, atol=1e-6 * abs(change[1]).max(), err_msg=f"{p} MT{mt}")
    for group in changed.resolved[0].formalism.resonanceParameters.spinGroups:
        group.competitiveChannel.inEvaluatedBackground = False
    with pytest.raises(UnsupportedResonanceError, match="competitive reaction outside"):
        prepare_resolved_derivatives(changed, context)


def test_what_has_no_derivative_is_refused_by_name(materials):
    resonances, context = materials("micro_cl35_mf32")
    changed = deepcopy(resonances)
    changed.resolved[0].formalism.reducedWidthAmplitudes = True
    with pytest.raises(UnsupportedResonanceError, match="reduced amplitudes"):
        prepare_resolved_derivatives(changed, context)
    derivatives = prepare_resolved_derivatives(resonances, context)
    with pytest.raises(ValueError, match="lie in the region"):
        derivatives.evaluate(np.array([2 * derivatives.high]))


def test_the_average_width_products_and_their_derivatives_keep_their_sums():
    means = np.array([[.3, .04, .2, .1], [2e-6, .04, 0., 3.], [0., 1., 1., 0.]])
    degrees = (1., 0., 2., 1.)
    products, moved_products = width_product_derivatives(means, degrees)
    for row, value in zip(means, products):
        np.testing.assert_allclose(value, width_products(row, degrees), rtol=1e-11)
    np.testing.assert_allclose(moved_products.sum(axis=2), products, rtol=1e-12, atol=1e-18)
    balance = np.zeros((3, 4))
    balance[:, 0] = means[:, 0]
    np.testing.assert_allclose(moved_products.sum(axis=1), balance, rtol=0, atol=1e-13)


@pytest.mark.parametrize("name", ["micro_th232_mf32", "data_checks/micro_u241_b81_mf2"])
def test_an_unresolved_derivative_is_the_change_of_the_dilute_averages(materials, name):
    from dataclasses import replace
    from kika.processing.resonances.unresolved import _physics
    resonances, context = materials(name)
    derivatives = prepare_unresolved_derivatives(resonances, context)
    region = derivatives._region
    energies = np.geomspace(derivatives.low, derivatives.high, 5)
    got = derivatives.evaluate(energies)
    assert max(derivatives.check.probes.values()) < 1e-7

    def scaled(average, factor):
        return replace(average, constant=None if average.constant is None else average.constant * factor,
                       curves=tuple((x, tuple(v * factor for v in y), law) for x, y, law in average.curves))
    for column, p in enumerate(derivatives.parameters):
        index = ("D", "GN0", "GG", "GF", "GX").index(p.name)
        expected = 0.
        for k, weight in EIGHTH_ORDER:
            sides = []
            for sign in (1, -1):
                factor = 1 + sign * k * 1e-2
                groups = []
                for g in region.groups:
                    if (g.l, g.spin) == (p.l, p.j):
                        g = (replace(g, spacing=scaled(g.spacing, factor)) if index == 0 else replace(g, averages=tuple(
                            scaled(a, factor) if i == index - 1 else a for i, a in enumerate(g.averages))))
                    groups.append(g)
                sides.append(_physics(energies, groups))
            expected = {mt: (expected[mt] if expected else 0.) + weight * (sides[0][mt] - sides[1][mt]) / 1e-2 for mt in got}
        size = max(np.max(abs(v)) for v in expected.values())
        for mt in got:
            np.testing.assert_allclose(got[mt][:, column], expected[mt], rtol=0, atol=1e-7 * size, err_msg=f"{p} MT{mt}")


def test_an_error_in_the_unresolved_derivatives_stops_the_run(materials, monkeypatch):
    derivatives = prepare_unresolved_derivatives(*materials("data_checks/micro_u241_b81_mf2"))
    right = unresolved_derivatives.width_product_derivatives

    def wrong(means, degrees):
        products, moved = right(means, degrees)
        return products, moved * 1.00001
    monkeypatch.setattr(unresolved_derivatives, "width_product_derivatives", wrong)
    with pytest.raises(DerivativeCheckError, match="unresolved range"):
        derivatives.evaluate([derivatives.low])
