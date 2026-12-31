"""The sum of the covariance of the resonance parameters and that of File 33."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from kika.algebra import LINLIN
from kika.endf import resonance_covariance as rc
from kika.endf.cross_section_covariance import CombinedCovariance
from kika.endf.tests.test_resonance_covariance import run, run_of, tapes  # noqa: F401 - fixtures
from kika.processing.covariances import Component, IntervalCovariance, IntervalState, PairState, ShortRange, Stated
from kika.processing.groups import Weight

FLUX = Weight.slowing_down()
EDGES = np.array([100., 2e3, 1e4, 6e4, 4e5, 1e6, 2e6])
GIVEN, PARTIAL, NOT_GIVEN = IntervalState


def matrix(*deviations, mesh=(1e-5, 1e4, 2e7)):
    return Component(np.diag(np.square(deviations)), np.array(mesh), np.array(mesh), True)


def parts_of(run):  # noqa: F811
    """The File 32 part of a run, and the tables of its cross sections from 1e-5 eV to 20 MeV with a non-elastic one."""
    cold = {mt: (np.r_[1e-5, t[0], 2e7], np.r_[t[1][0], t[1], t[1][-1]], LINLIN) for mt, t in run.cross_sections(0).items()}
    return run.resonance_covariance(), {**cold, 3: cold[102]}


@pytest.fixture(scope="module")
def parts(run):  # noqa: F811
    return parts_of(run)


def both(parts, blocks, **stated):
    resonances, tables = parts
    given = Stated({pair: [c] for pair, c in blocks.items()}, **stated)
    whole = CombinedCovariance(given, tables.__getitem__, 0., resonances)
    return whole, whole.groups(EDGES, FLUX), IntervalCovariance(given, tables.__getitem__).groups(EDGES, FLUX), resonances.groups(EDGES, FLUX, 0)


def test_the_two_parts_are_added(parts):
    blocks = {(1, 1): matrix(.01, .01), (2, 2): matrix(.01, .02), (2, 102): matrix(.01, .01), (102, 102): matrix(.03, .04)}
    _, whole, file33, file32 = both(parts, blocks)
    for pair in ((2, 2), (102, 102), (2, 102)):
        wanted = file33.covariance(*pair) + np.nan_to_num(file32.covariance(*pair))
        assert np.isfinite(wanted).all()
        np.testing.assert_allclose(whole.covariance(*pair), wanted, rtol=1e-13)
    np.testing.assert_allclose(whole.relative_deviation(102), whole.deviation(102) / file33.average(102))
    np.testing.assert_allclose(whole.index(102)[:5], file32.index(102)[:5], rtol=1e-13)
    assert whole.index(102)[5] == 0 and whole.reliable(102)[5]


def test_a_reaction_that_contains_those_of_the_resonances_takes_their_part(parts):
    _, whole, file33, file32 = both(parts, {(3, 3): matrix(0., .02), **{(q, q): matrix(0., .02) for q in (1, 2, 18, 102)}})
    parts_of_it = sum(np.nan_to_num(file32.covariance(p, q)) for p in (18, 102) for q in (18, 102))
    np.testing.assert_allclose(whole.covariance(3), file33.covariance(3) + parts_of_it, rtol=1e-12)
    assert any("the sum of MT18, MT102" in n for n in whole.notes(3))


def test_where_file_33_is_silent_file_32_stands_alone(parts):
    region = parts[0].regions[-1]
    source, whole, _, file32 = both(parts, {(q, q): matrix(.02, mesh=(region.high, 2e7)) for q in (1, 2, 18, 102)})
    np.testing.assert_array_equal(whole.state(102), [PARTIAL] + [GIVEN] * 5)
    np.testing.assert_allclose(whole.covariance(102)[1:4, 1:4], file32.covariance(102)[1:4, 1:4], rtol=1e-13)
    assert any("that of File 32 alone" in n for n in whole.notes(102))


def test_a_reaction_file_33_leaves_out_is_not_given_beside_another_it_has(parts):
    _, whole, _, _ = both(parts, {(2, 2): matrix(.01, .01), (1, 1): matrix(.01, .01)})
    assert (whole.state(102) == NOT_GIVEN).all() and np.isnan(whole.covariance(102)).all()
    assert (whole.state(2) == GIVEN).all()


def test_a_pair_known_in_part_has_that_part_and_says_so(parts):
    source, whole, _, file32 = both(parts, {(1, 1): matrix(.01, .01), (2, 2): matrix(.01, .01), (102, 102): matrix(0., .01)})
    found, state = whole.covariance(2, 102), whole.pair_state(2, 102)
    clean, inside = EDGES[1:] <= 1e4, EDGES[:-1] < source.resonances.regions[-1].high
    np.testing.assert_array_equal(state == PairState.GIVEN, np.outer(np.ones(6, dtype=bool), clean))
    np.testing.assert_array_equal(state == PairState.PARTIAL, np.outer(inside, inside & ~clean))
    np.testing.assert_array_equal(np.isnan(found), state == PairState.NOT_GIVEN)
    known = np.isfinite(found)
    assert (state == PairState.NOT_GIVEN).any() and np.any(found[state == PairState.PARTIAL])
    np.testing.assert_allclose(found[known], np.nan_to_num(file32.covariance(2, 102))[known], rtol=1e-13)
    np.testing.assert_array_equal(whole.pair_state(102, 2), state.T)
    assert whole.not_given_between(2, 102) == ((2, 102),) and (whole.pair_state(2) == PairState.GIVEN).all()
    assert any("its whole covariance with MT1, MT102" in n for n in whole.notes(2))


def test_what_file_32_should_give_and_does_not_is_not_given(parts):
    resonances, tables = parts
    lost = SimpleNamespace(regions=tuple(
        replace(r, states={**r.states, 102: rc.CovarianceState.NOT_GIVEN}, reasons=("MT102: a reason",)) for r in resonances.regions))
    stated = Stated({(q, q): [matrix(.01, .01)] for q in (1, 2, 3, 18, 102)})
    found = CombinedCovariance(stated, tables.__getitem__, 0., lost).groups(EDGES, FLUX)
    for q in (102, 3):
        np.testing.assert_array_equal(found.state(q), [PARTIAL] + [NOT_GIVEN] * 3 + [PARTIAL, GIVEN])


def test_a_part_of_a_reaction_of_file_32_is_not_given(parts):
    region = SimpleNamespace(low=1e-5, high=1e3, resolved=True, states={1: 0, 2: 0, 18: 0})
    stated = Stated({(q, q): [matrix(.01, .01)] for q in (18, 19)})
    found = CombinedCovariance(stated, parts[1].__getitem__, 0., SimpleNamespace(regions=(region,)))
    assert found._parts[0][19] is None and found._beside[19][1] == [(1e-5, 1e3)]


def test_on_the_energies_of_the_evaluation(parts):
    source, _, _, _ = both(parts, {(q, q): matrix(.01, .02) for q in (1, 2, 102)})
    found, top = source.intervals(102), parts[0].regions[-1].high
    np.testing.assert_array_equal(found.edges, np.unique([1e-5, parts[0].regions[0].low, 1e4, top, 2e7]))
    assert found is source.intervals(102)
    alone = parts[0].groups(found.edges, Weight.constant(), 0)
    np.testing.assert_allclose(np.diag(found.relative_covariance(102)),
                               np.array([.01, .01, .02, .02]) ** 2 + np.nan_to_num(alone.relative_deviation(102)) ** 2, rtol=1e-12)


def test_a_short_range_variance_counts_as_stated(parts):
    short = {102: [ShortRange(np.array([1e-5, 2e7]), np.array([1e-6]))]}
    source, whole, file33, file32 = both(parts, {(q, q): matrix(0., 0.) for q in (1, 2, 102)}, short=short)
    assert source._live(102, 1., 10.) and not source._live(2, 1., 10.)
    np.testing.assert_allclose(whole.deviation(102)[:4] ** 2, file33.deviation(102)[:4] ** 2 + file32.deviation(102)[:4] ** 2, rtol=1e-12)


def test_the_neutrons_per_fission_take_both_through_the_fission(tapes):  # noqa: F811
    from kika.processing.groups import ReactionRate, factor_groups
    resonances, tables = parts_of(run_of(tapes, "cm244"))
    edges = np.array([1e-3, .5, 20., 150., 500., 900.])
    number = (np.array([1e-5, 10., 400., 2e7]), np.array([2., 2.5, 3.5, 6.]), LINLIN)
    stated = Stated({(q, q): [matrix(.01, .02)] for q in (1, 2, 18, 102)} | {(452, 452): [matrix(.003, .004)], (18, 452): []})
    table = {**tables, 452: number}.__getitem__
    whole = CombinedCovariance(stated, table, 0., resonances).groups(edges, FLUX)
    alone = IntervalCovariance(stated, table).groups(edges, FLUX)
    np.testing.assert_allclose(whole.covariance(452, part="own"), alone.covariance(452, part="own"), rtol=1e-14)

    # The same average with every parameter moved in turn, by a File 3 that has the change of the fission.
    (region, moved, _), = whole._resonances[1]
    x, values = tables[18][0], tables[18][1]
    inside = (x >= region.low) & (x <= region.high)
    fine = np.unique(np.concatenate([x[inside], .5 * (x[inside][1:] + x[inside][:-1])]))
    change = region.derivatives.evaluate(fine)[18]
    base = factor_groups(ReactionRate(x, values, edges, FLUX), number).average
    for column in np.argsort(-np.abs(moved[452]).max(axis=0))[:5]:
        step = 1e-6 * np.interp(fine, x, values).max() / np.abs(change[:, column]).max()
        def average(sign):
            y = np.interp(fine, x, values) + sign * step * change[:, column]
            left, right = x < region.low, x > region.high
            return factor_groups(ReactionRate(np.r_[x[left], fine, x[right]], np.r_[values[left], y, values[right]], edges, FLUX), number).average
        wanted = (average(1) - average(-1)) / (2 * step)
        assert np.abs(moved[452][:, column] - wanted).max() < 2e-5 * np.abs(wanted).max()
    added = whole.covariance(452) - alone.covariance(452)
    np.testing.assert_allclose(added, region.covariance.covariance(moved[452]), rtol=1e-6, atol=1e-12 * np.abs(added).max())
    np.testing.assert_allclose(whole.covariance(452, part="weight") - alone.covariance(452, part="weight"), added, rtol=1e-6,
                               atol=1e-10 * np.abs(added).max())


def test_the_neutrons_per_fission_are_known_in_part_with_a_reaction(tapes):  # noqa: F811
    resonances, tables = parts_of(run_of(tapes, "cm244"))
    edges, number = np.array([1e-3, .5, 20., 150., 500., 900.]), (np.array([1e-5, 2e7]), np.array([2., 6.]), LINLIN)
    given = {(q, q): matrix(.01, .02) for q in (1, 2, 18, 102)}
    extra = {(452, 452): matrix(.003, .004), (456, 456): matrix(.003, .004), (2, 18): matrix(.001, .001)}

    def asked(blocks):
        return CombinedCovariance(Stated({p: [c] for p, c in blocks.items()}), {**tables, 452: number, 456: number}.__getitem__, 0., resonances).groups(edges, FLUX)
    found = asked({**given, **extra})
    # The fission rate that weighs the average is related with both; the number itself with neither.
    for other in (2, 18):
        assert found.not_given_between(452, other) == ((452, other),) and (found.pair_state(452, other) == PairState.PARTIAL).all()
        assert np.isfinite(found.covariance(452, other)).all()
    assert found.not_given_between(452, 102) == ((452, 102), (18, 102))
    assert found.not_given_between(452, 456) == ((452, 456), (452, 18), (18, 456)) and (found.pair_state(452, 456) == PairState.PARTIAL).all()
    assert found.not_given_between(452, 456, "weight") == ()
    whole = asked({**given, **extra, (452, 456): matrix(.002, .002)})
    assert whole.not_given_between(452, 456) == () and (whole.pair_state(452, 456) == PairState.GIVEN).all()


def test_of_a_run(run):  # noqa: F811
    whole = run.cross_section_covariance()
    assert whole.temperature == 0 and whole.groups("VITAMINJ175", FLUX).covariance(102).shape == (175, 175)
    found = whole.groups(EDGES, FLUX)
    np.testing.assert_allclose(found.covariance(102)[:4, :4], run.resonance_covariance().groups(EDGES, FLUX).covariance(102)[:4, :4], rtol=1e-13)
