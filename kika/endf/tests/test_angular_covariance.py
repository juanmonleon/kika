"""The covariances of the Legendre coefficients as a run delivers them: File 34 as it is read, and what the resonances add."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import kika
from kika.algebra import LINLIN
from kika.endf import StageReport, read_endf
from kika.endf import resonance_covariance as rc
from kika.endf.interval_covariance import stated_and_tables
from kika.endf.angular_covariance import AngularCovariance, _read, _zaid
from kika.endf.cross_section_covariance import CombinedCovariance
from kika.endf.tests.test_cross_section_covariance import EDGES, FLUX, matrix, parts_of
from kika.endf.tests.test_resonance_covariance import run, run_of, tapes  # noqa: F401 - fixtures
from kika.processing.covariances import Stated
from kika.processing.covariances.angular import CENTER, LAB, AngularDistribution, AngularTables
from kika.processing.groups import ReactionRate, Weight
from kika.processing.groups.angular import Cosines, TwoBody, legendre_groups

DATA = Path(__file__).parent / "data"


def no_resonances(sections=None):
    given = SimpleNamespace(_temperature=lambda T: T, cross_sections=lambda T=None: sections)
    return rc.ResonanceCovariance(given, (), None, StageReport("covariance", "done", 0.0, None, "", dict(requests=[], regions=[])), 1)


def of_tape(name):
    """The covariances of a micro tape, with its File 3 as the cross sections."""
    path = DATA / f"micro_{name}.endf"
    tape = read_endf(str(path))
    sections = {int(mt): tuple(np.asarray(v, dtype=float) for v in (s.energies, s.cross_sections)) for mt, s in tape.mf[3].mt.items()}
    resonances = no_resonances(sections)
    suite = kika.read(str(path), covariances=False)
    found = SimpleNamespace(source_format="endf", cross_sections=lambda T=None: sections, _shared_suite=lambda category: (suite, {}),
                            reconstruction=SimpleNamespace(path=path, suite=suite))
    stated, table, _ = stated_and_tables(found, 0.0)
    distributions, unread = _read(found, stated)
    return AngularCovariance(stated, table, 0.0, resonances, AngularTables(distributions), unread, _zaid(suite)), tape


@pytest.fixture(scope="module")
def uranium():
    return of_tape("u238_mf34_l0")


@pytest.fixture(scope="module")
def neon():
    return of_tape("ne20_covcheck")


def test_what_file_34_says_comes_back(uranium, neon):
    for (found, tape), frame in ((uranium, LAB), (neon, CENTER)):
        assert found.frames == {2: frame} and not found.notes
        for sub in tape.mf[34].mt[2]._subsections:
            for block in sub.sub_subsections:
                if not block.l or not block.l1:
                    continue
                record, = block.records
                got = found.intervals((2, block.l), (2, block.l1))
                values = got.relative_covariance((2, block.l), (2, block.l1))
                wanted, there = found.stated.between((2, block.l, frame), (2, block.l1, frame))[0].between(got.edges)
                live = np.isfinite(values) & there
                assert live.any() and len(record.energies) >= 2
                np.testing.assert_allclose(values[live], wanted[live], rtol=1e-9, atol=1e-300)


def test_the_covariance_with_the_cross_section_is_read(uranium):
    found, _ = uranium
    got = found.groups([1e3, 1e5, 1e6, 5e6], FLUX)
    pair = got.covariance((2, 1), 2)
    assert np.isfinite(pair).all() and not np.allclose(pair, got.covariance((2, 1), 2, part="weight"))
    np.testing.assert_allclose(got.covariance(2, (2, 1)), pair.T, rtol=1e-12)


def test_the_parts_and_the_frames(uranium, neon):
    (heavy, _), (light, _) = uranium, neon
    edges = [3e6, 5e6, 7e6, 1e7]
    given = light.groups(edges, FLUX)
    assert np.isfinite(given.covariance((2, 1), part="own")).all()
    # Without a covariance of the cross section only the part that does not need it is given.
    assert np.isnan(given.covariance((2, 1))).all() and np.isnan(given.covariance((2, 1), part="weight")).all()
    lab = light.groups(edges, FLUX, frame=LAB)
    assert np.all(lab.average((2, 1)) > given.average((2, 1))) and np.isfinite(lab.deviation((2, 1), "own")).all()
    assert 0 < lab.missing((2, 6)).max() < 1 and np.isnan(lab.average(2)).sum() == 0
    with pytest.raises(KeyError):
        lab.covariance((2, 9))
    center = heavy.groups(edges, FLUX, frame=CENTER)
    assert np.isfinite(center.covariance((2, 1))).all() and np.all(center.average((2, 1)) < heavy.groups(edges, FLUX).average((2, 1)))
    with pytest.raises(ValueError, match="only in"):
        heavy.groups(edges, FLUX, frame="other")


def test_impossible_numbers_are_told_apart_from_eigenvalues(neon):
    found, _ = neon
    given = found.intervals((2, 1))
    assert found.largest_correlation((2, 1))[1] and not given.recommended((2, 1))
    assert any("larger than its variances allow" in n for n in given.notes((2, 1)))
    distribution = AngularDistribution(Cosines([(LINLIN, np.array([1e-5, 2e7]), [np.array([1., .5])] * 2)], CENTER), None, CENTER, (1,))

    def one(deviation):
        stated = Stated({((2, 1, CENTER),) * 2: [matrix(deviation, deviation)]})
        tables = {2: (np.array([1e-5, 2e7]), np.ones(2), LINLIN)}
        return AngularCovariance(stated, tables.__getitem__, 0.0, no_resonances(), AngularTables({2: distribution}))

    # a = 0.5: the variance cannot pass 0.5 * 1.5.
    assert one(1.7).impossible_variances((2, 1)) == (0, pytest.approx(1.7 ** 2 / 3))
    assert one(1.8).impossible_variances((2, 1))[0] == 2 and not one(1.8).intervals((2, 1)).recommended((2, 1))
    assert one(1.7).intervals((2, 1)).recommended((2, 1))


def test_the_resonance_parameters_move_the_average_through_the_cross_section(run):  # noqa: F811
    resonances, tables = parts_of(run)
    e = np.array([1e-5, 1e3, 5e4, 2e5, 2e7])
    nodes = [np.array(c) for c in ([1, .0, .0], [1, .1, .02], [1, -.2, .1], [1, .4, .1], [1, .8, .5])]
    body = TwoBody(1.0, 22.8, 1.0)
    distribution = AngularDistribution(Cosines([(LINLIN, e, nodes)], CENTER), body, CENTER, (1, 2))
    stated = Stated({(q, q): [matrix(.0, .0)] for q in (1, 2, 102)} | {((2, l, CENTER),) * 2: [matrix(.1, .1)] for l in (1, 2)}
                    | {((2, 1, CENTER), (2, 2, CENTER)): [matrix(.0, .0)]})
    source = AngularCovariance(stated, tables.__getitem__, 0.0, resonances, AngularTables({2: distribution}))
    x, values = tables[2][:2]
    for frame in (CENTER, LAB):
        found = source.groups(EDGES, FLUX, frame)
        (region, moved, _), = found._resonances[1]
        fine = np.unique(x[(x >= region.low) & (x <= region.high)])
        for _ in range(2):
            fine = np.unique(np.concatenate([fine, .5 * (fine[1:] + fine[:-1])]))
        change = region.derivatives.evaluate(fine)[2]
        for order in (1, 2):
            quantity = (2, order, frame)
            for column in np.argsort(-np.abs(moved[quantity]).max(axis=0))[:3]:
                step = 1e-6 * np.interp(fine, x, values).max() / np.abs(change[:, column]).max()

                def average(sign):
                    y = np.interp(fine, x, values) + sign * step * change[:, column]
                    left, right, ends = x < region.low, x > region.high, np.interp(fine[[0, -1]], x, values)
                    rate = ReactionRate(np.r_[x[left], fine[0], fine, fine[-1], x[right]],
                                        np.r_[values[left], ends[0], y, ends[1], values[right]], EDGES, FLUX)
                    return legendre_groups(rate, distribution.cosines, [order], body if frame == LAB else None).average[:, 0]
                wanted = (average(1) - average(-1)) / (2 * step)
                assert np.abs(moved[quantity][:, column] - wanted).max() < 2e-5 * np.abs(wanted).max()
            whole, own = found.covariance((2, order)), found.covariance((2, order), part="own")
            np.testing.assert_allclose(whole - own, region.covariance.covariance(moved[quantity]), atol=1e-9 * np.abs(whole).max())
            np.testing.assert_array_equal(found.resonance_part((2, order)), region.covariance.covariance(moved[quantity]))
    # On the energies of the evaluation nothing weighs a coefficient.
    np.testing.assert_allclose(source.intervals((2, 1)).relative_deviation((2, 1)), .1, rtol=1e-9)


def test_the_neutrons_per_fission_are_those_of_the_cross_sections(tapes):  # noqa: F811
    resonances, tables = parts_of(run_of(tapes, "cm244"))
    number = (np.array([1e-5, 10., 400., 2e7]), np.array([2., 2.5, 3.5, 6.]), LINLIN)
    table = {**tables, 452: number}.__getitem__
    given = {(q, q): [matrix(.01, .02)] for q in (1, 2, 18, 102)} | {(452, 452): [matrix(.003, .004)], (18, 452): []}
    nodes = [np.array([1, .1, .02]), np.array([1, .4, .1])]
    distribution = AngularDistribution(Cosines([(LINLIN, np.array([1e-5, 2e7]), nodes)], LAB), None, LAB, (1,))
    edges = np.array([1e-3, .5, 20., 150., 500., 900.])
    wanted = CombinedCovariance(Stated(dict(given)), table, 0., resonances).groups(edges, FLUX)
    stated = Stated({**given, ((2, 1, LAB),) * 2: [matrix(.1, .1)]})
    found = AngularCovariance(stated, table, 0., resonances, AngularTables({2: distribution})).groups(edges, FLUX)
    np.testing.assert_array_equal(found.average(452), wanted.average(452))
    for part in (None, "own", "weight"):
        np.testing.assert_allclose(found.covariance(452, part=part), wanted.covariance(452, part=part), rtol=1e-13)
    np.testing.assert_allclose(found.covariance(452, 18), wanted.covariance(452, 18), rtol=1e-13)
    assert np.isfinite(found.covariance(452, 18)).all() and np.any(found.covariance(452, 18))


def test_of_a_run_without_file_34(run):  # noqa: F811
    assert run.angular_covariance().quantities == ()


def test_one_object_for_the_plots_and_the_propagation(neon):
    found, _ = neon
    edges = np.array([1e5, 2e5, 5e5, 1e6, 5e6, 1.9e7])
    got = found.groups(edges, Weight.slowing_down())
    whole = got.to_multigroup()
    assert whole.isotopes == [10020] and set(whole.frame) == {"CM"} and whole.legendre_indices == [l for _, l in found.quantities]
    size = edges.size - 1
    for i, one in enumerate(found.quantities):
        for j, other in enumerate(found.quantities):
            at = np.s_[i * size:(i + 1) * size, j * size:(j + 1) * size]
            np.testing.assert_allclose(whole.covariance_matrix[at], got.relative_covariance(one, other), rtol=1e-13)
            np.testing.assert_allclose(whole.absolute_covariance_matrix[at], got.covariance(one, other), rtol=1e-13)
    assert whole.plot_legendre_coefficients(10020, 2) is not None and whole.to_heatmap_data(10020, 2, [1, 2]) is not None
    assert "1/E" in str(whole) and not whole.summary().empty


def test_the_propagation_takes_it(uranium, neon):
    from kika.sensitivities.sdf import SDFData, SDFReactionData
    from kika.UQ import sandwich_uncertainty_propagation

    def propagated(found, zaid, edges):
        got = found.groups(edges, Weight.slowing_down())
        profile = SDFData(title="t", energy="e", pert_energies=[e / 1e6 for e in edges], r0=1.0, e0=0.0,
                          data=[SDFReactionData(zaid=zaid, mt=4001, sensitivity=[0.1, 0.2, 0.05], error=[0.0] * 3)])
        return got, sandwich_uncertainty_propagation(sdf_data=profile, legendre_cov_mat=got.to_multigroup(), verbose=False)

    got, result = propagated(uranium[0], 92238, [1e3, 1e5, 1e6, 5e6])
    s = np.array([0.1, 0.2, 0.05])
    assert result.total_variance == pytest.approx(s @ got.relative_covariance((2, 1)) @ s, rel=1e-9)
    assert result.complete and result.interval == (result.relative_uncertainty,) * 2
    got, result = propagated(neon[0], 10020, [1e6, 3e6, 5e6, 1.9e7])
    assert np.isnan(got.covariance((2, 1))).any() and not result.complete and result.interval == (0.0, np.inf)
