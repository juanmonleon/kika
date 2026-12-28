"""The covariance of the resonance parameters as a run delivers it: its values, and what it refuses to give."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import kika
from kika.endf import ProcessingOutputError, ProcessingPlan, StageReport, read_endf
from kika.endf import resonance_covariance as rc
from kika.endf.classes.mf import MF
from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.processing_report import _covariance_checks
from kika.endf.reconstruction import context_from_endf
from kika.nuclear_data.model import RangeQuantity
from kika.nuclear_data.model.covariances import CovarianceMatrix, CovarianceSection, DataLink, Mixed, ShortRangeSelfScalingVariance, Sum, Summand
from kika.endf.process import EndfProcessing
from kika.processing.groups import Weight
from kika.processing.resonances import ReconstructionOptions, prepare_resonances, tabulate_resonances
from kika.processing.resonances.parameter_covariance import PanelCheckError
from kika.processing.resonances.suite import suite_context, suite_resonances

DATA = Path(__file__).parent / "data"
FLUX = Weight.slowing_down()
GIVEN, NOT_GIVEN, FILE_33, OUTSIDE = rc.CovarianceState


def section(mt, form):
    return CovarianceSection(f"MT{mt}", rowData=DataLink(href="", ENDF_MFMT=f"33/{mt}"), form=form)


def matrix(*variances, grid=None):
    grid = np.linspace(0, 1e6, len(variances) + 1) if grid is None else grid
    return CovarianceMatrix(np.diag(variances), rowGrid=np.array(grid, dtype=float))


@pytest.fixture(scope="module")
def tapes():
    cache = {}

    def load(name):
        if name not in cache:
            tape = read_endf(str(DATA / f"micro_{name}.endf"))
            suite = decodeReactionSuite(tape)[0]
            cache[name] = suite, context_from_endf(tape, suite)[0], rc.ranges_of_tape(tape)[0]
        return cache[name]
    return load


def regions_of(tapes, name, sections=(), mts=(1, 2, 102)):
    suite, context, ranges = tapes(name)
    return rc.build_regions(suite.resonances, context, ranges, sections, mts)


def run_of(tapes, name):
    """A run of a tape with File 2 and File 32 only: the resonance part as its cross sections at 0 K."""
    suite, context, _ = tapes(f"{name}_mf32")
    table = tabulate_resonances(prepare_resonances(suite.resonances, context), options=ReconstructionOptions(max_points=2_000_000))
    sections = {}
    for mt, form in table.forms.items():
        pieces = getattr(form, "function1ds", [form])
        sections[getattr(mt, "mt", mt)] = tuple(np.concatenate([np.asarray(getattr(p, a), float) for p in pieces]) for a in ("xs", "ys"))
    sections.setdefault(1, (sections[2][0], sections[2][1] + np.interp(sections[2][0], *sections[102])))
    found = EndfProcessing(SimpleNamespace(suite=suite, context=context, path=DATA / f"micro_{name}_mf32.endf"),
                           ProcessingPlan(temperatures=(), workers=2), [], {}, None, {})
    found._cold = sections
    return found


@pytest.fixture(scope="module")
def run(tapes):
    return run_of(tapes, "na23")


def test_the_groups_of_a_run(run):
    covariance = run.resonance_covariance()
    assert covariance is run.resonance_covariance() and covariance.complete
    edges = np.array([100., 2e3, 1e4, 6e4, 4e5, 1e6, 2e6])
    found = covariance.groups(edges, FLUX)
    np.testing.assert_array_equal(found.state(102), [GIVEN] * 5 + [OUTSIDE])
    whole = found.covariance(102)
    assert np.isnan(whole[5]).all() and np.isnan(whole[:, 5]).all()
    np.testing.assert_allclose(np.sqrt(np.diag(whole)[:5]), found.deviation(102)[:5], rtol=1e-12)
    np.testing.assert_allclose(found.covariance(2, 102), found.covariance(102, 2).T)
    np.testing.assert_allclose(found.relative_deviation(102), found.deviation(102) / found.cross_section(102))
    np.testing.assert_array_equal(found.reliable(102), np.nan_to_num(found.index(102), nan=9.) <= .3)
    assert "2 groups are cut" in found.notes[0] and "stored with 3 digits" in found.notes[1]
    with pytest.raises(KeyError):
        found.covariance(103)


def test_an_energy_is_a_narrow_group(run):
    covariance = run.resonance_covariance()
    at = np.array([3e3, 55e3, 9e5])
    points = covariance.at(at)
    groups = covariance.groups([3e3 - .1, 3e3 + .1, 55e3 - .1, 55e3 + .1], Weight.constant())
    np.testing.assert_allclose(points.deviation(2)[:2], groups.deviation(2)[[0, 2]], rtol=1e-4)
    np.testing.assert_allclose(points.cross_section(2)[:2], groups.cross_section(2)[[0, 2]], rtol=1e-4)
    np.testing.assert_array_equal(points.state(2), [GIVEN, GIVEN, OUTSIDE])
    with pytest.raises(ValueError, match="positive"):
        covariance.at([0.])


def test_the_stage_records_what_was_asked_and_what_was_not_reliable(run):
    run.resonance_covariance().groups([1e3, 1e4], FLUX)
    record = run.stage("covariance")
    asked = record.details["requests"][-1]
    assert record.status == "done" and asked["asked"] == "1 groups at 0 K" and asked["reactions"][102]["given"] == 1
    checks = {c["id"]: c for c in _covariance_checks(record.details, "covariance")}
    assert checks["covariance_given"]["status"] == checks["covariance_matrix"]["status"] == "passed"


@pytest.mark.parametrize("error", [PanelCheckError, FloatingPointError])
def test_a_check_that_fails_gives_nothing(run, monkeypatch, error):
    def fails(*_, **__):
        raise error("off")
    covariance = run.resonance_covariance()
    record = run.stage("covariance")
    monkeypatch.setattr(rc, "group_derivatives", fails)
    with pytest.raises(ProcessingOutputError) as caught:
        covariance.groups([1e3, 1e4], FLUX)
    assert caught.value.category == record.category == "covariance-failed" and record.status == "rejected"
    record.status, record.category, record.summary = "done", None, ""


def test_a_correlation_of_no_parameter_leaves_the_range_not_given(tapes):
    resolved = regions_of(tapes, "k41_covcheck")[0]
    assert resolved.resolved and set(resolved.states.values()) == {NOT_GIVEN}
    assert "outside the" in resolved.reasons[0] and resolved.covariance is None
    checks = {c["id"]: c for c in _covariance_checks(dict(regions=rc.stage_details([resolved])), "covariance")}
    assert checks["covariance_given"]["status"] == "warning" and "MT102" in checks["covariance_given"]["items"][0]


def test_the_unresolved_range_is_in_file_33_or_not_given(tapes):
    short = ShortRangeSelfScalingVariance(matrix(.01))
    sections = [section(1, Sum([Summand("", 1., "33/2")])), section(2, Mixed([matrix(0.), matrix(0., .01)])),
                section(102, Mixed([matrix(0.), short]))]
    unresolved = regions_of(tapes, "k41_covcheck", sections)[1]
    assert not unresolved.resolved and unresolved.derivatives is None
    # The variance of MT2 starts at 500 keV, above the range.
    assert unresolved.file33 == {1: "zero", 2: "zero", 102: "short-range"} and set(unresolved.states.values()) == {NOT_GIVEN}
    sections[1] = section(2, matrix(.01))
    unresolved = regions_of(tapes, "k41_covcheck", sections)[1]
    assert unresolved.states == {1: FILE_33, 2: FILE_33, 102: NOT_GIVEN}
    assert set(regions_of(tapes, "k41_covcheck")[1].file33.values()) == {"none"}


def test_a_gnds_evaluation_gives_what_its_tape_gives(tapes, tmp_path):
    path = tmp_path / "na23.gnds.xml"
    source = kika.read(str(DATA / "micro_na23_mf32.endf"), covariances=True)
    # The tape has no File 3, which is where the energy domain would come from.
    source.styles.styles[0].projectileEnergyDomain = RangeQuantity(1e-5, 2e7, "eV")
    kika.write(source, path, format="gnds")
    suite = kika.read(str(path), format="gnds")
    context = suite_context(suite)
    ranges, sections = rc.ranges_of_tape(rc.tape_of_suite(suite))
    (found,) = rc.build_regions(suite_resonances(suite, context), context, ranges, sections, (1, 2, 102))
    (stated,) = regions_of(tapes, "na23_mf32")
    assert (found.low, found.high, found.states) == (stated.low, stated.high, stated.states)
    energies = np.geomspace(1e3, 4e5, 40)
    ours, theirs = (r.derivatives.evaluate(energies) for r in (found, stated))
    for mt in (1, 2, 102):
        np.testing.assert_allclose(found.covariance.variance(ours[mt]), stated.covariance.variance(theirs[mt]), rtol=1e-8)


def test_a_zero_of_file_33_that_file_32_does_not_contradict_is_the_statement_of_the_evaluation(tapes):
    # The average parameters of K-41 have no fission width.
    region = regions_of(tapes, "k41_covcheck", [section(mt, matrix(0.)) for mt in (18, 102)], mts=(18, 102))[1]
    assert region.states == {18: FILE_33, 102: NOT_GIVEN} and "MT18" not in " ".join(region.reasons)


def test_average_parameters_that_give_the_cross_section_give_its_covariance(tapes):
    widths = tapes("k41_covcheck")[0].resonances.unresolved.tabulatedWidths
    stated, widths.selfShieldingOnly = widths.selfShieldingOnly, False
    try:
        region = regions_of(tapes, "k41_covcheck", [section(102, matrix(0.))])[1]
    finally:
        widths.selfShieldingOnly = stated
    assert region.states == {1: GIVEN, 2: GIVEN, 102: GIVEN}
    table = region.derivatives.evaluate([1.5e5])
    assert region.covariance.variance(table[102])[0] > 0


def test_a_width_of_zero_is_left_out_and_its_effect_is_said(tapes):
    suite, context, ranges = tapes("cl35_mf32")
    resonances = deepcopy(suite.resonances)
    group = resonances.resolved[0].formalism.spinGroups[0]
    assert group.channels[1].resonanceReaction == "MT2"
    group.widths = [list(w) for w in group.widths]
    group.widths[0][1] = 0.
    region, = rc.build_regions(resonances, context, ranges, [], (1, 2, 102))
    note, = [n for n in region.notes if "is zero" in n]
    assert note.startswith("GAM2 of the resonance at 54932 eV") and "by one deviation (6.1 eV) takes MT2 there from 1.398 to 17.08 b" in note


def test_what_file_33_adds_is_named_and_not_summed(tapes):
    region, = regions_of(tapes, "na23_mf32", [section(2, matrix(.01))])
    assert region.file33 == {1: "none", 2: "nonzero", 102: "none"} and region.states[2] == GIVEN
    said = {c["id"]: c for c in _covariance_checks(dict(regions=rc.stage_details([region])), "covariance")}["covariance_file33"]
    assert said["status"] == "note" and "sum of run.cross_section_covariance()" in said["result"]


def test_the_report_counts_the_repeated_probes_and_the_parameters_they_do_not_see(tapes):
    from kika.processing.resonances import DerivativeCheck
    run = run_of(tapes, "na23")
    found = run.resonance_covariance()
    found.groups([1e3, 1e4], Weight.slowing_down())
    details = run.stages[-1].details
    told = lambda: {c["id"]: c for c in _covariance_checks(details, "covariance")}["covariance_derivatives"]
    assert details["regions"][0]["check"]["energies"] > 0 and "limit, 5e-7" in told()["result"]
    details["regions"][0]["check"] = rc._check_details(DerivativeCheck(4, {"all": 1e-8}, repeated={"all": 6e-7}, unseen=3, unseen_effect=2e-4, unprobed=("GF",)))
    assert told()["status"] == "note" and "6.0e-07" in told()["items"][0] and "3 parameters" in told()["items"][1] and "0.02 %" in told()["items"][1]
    assert "GF" in told()["items"][2]
    details["regions"][0]["check"] = rc._check_details(DerivativeCheck(4, {"all": 1e-8}, unprobed=("GF",)))
    assert told()["status"] == "note" and len(told()["items"]) == 1


def test_a_gnds_suite_states_the_same_as_its_tape(tapes):
    from kika.nuclear_data.model.covariances import CovarianceSuite
    empty = SimpleNamespace(covarianceSuite=CovarianceSuite(parameterCovariances=[], covarianceSections=[], evaluation="", projectile="n", target=""))
    assert rc.ranges_of_tape(rc.tape_of_suite(empty)) == ([], [])


def test_a_radius_that_is_not_settled_takes_the_elastic_and_the_total(tapes):
    suite, context, ranges = tapes("na23_mf32")
    entry = dict(ranges[0], covariances=[replace(c, radiusUncertainty=(.2, 0., .1)) for c in ranges[0]["covariances"]])
    region, = rc.build_regions(suite.resonances, context, [entry], [], (1, 2, 102))
    assert region.states == {1: NOT_GIVEN, 2: NOT_GIVEN, 102: GIVEN}


def test_a_file_that_cannot_be_read_whole_is_not_an_absent_one():
    for change, said in ((lambda t: t.mf[32].parse_errors.update({151: "IndexError"}), "MF32/MT151 cannot be read"),
                         (lambda t: t.mf[32].mt[151].isotopes.append(t.mf[32].mt[151].isotopes[0]), "several isotopes"),
                         (lambda t: t.mf[32].mt[151].isotopes[0].energy_ranges.pop(), "fewer ranges")):
        tape = read_endf(str(DATA / "micro_k41_covcheck.endf"))
        change(tape)
        with pytest.raises(ValueError, match=said):
            rc.ranges_of_tape(tape)


def test_a_section_of_file_33_that_cannot_be_read_is_not_an_absent_one(tapes):
    suite, context, _ = tapes("k41_covcheck")
    tape = read_endf(str(DATA / "micro_k41_covcheck.endf"))
    tape.files.setdefault(33, MF(number=33)).parse_errors[102] = "IndexError"
    regions = rc.build_regions(suite.resonances, context, *rc.ranges_of_tape(tape), (1, 2, 102))
    assert all(r.file33 == {1: "none", 2: "none", 102: "unread"} for r in regions)
    assert regions[1].states[102] == NOT_GIVEN and "cannot be read" in " ".join(regions[1].reasons)


def test_a_part_of_file_32_that_kika_does_not_decode_leaves_the_range_not_given(tapes):
    suite, context, _ = tapes("na23_mf32")
    tape = read_endf(str(DATA / "micro_na23_mf32.endf"))
    tape.mf[32].mt[151].isotopes[0].energy_ranges[0].nro = 1
    region, = rc.build_regions(suite.resonances, context, *rc.ranges_of_tape(tape), (1, 2, 102))
    assert set(region.states.values()) == {NOT_GIVEN} and "NRO=1" in region.reasons[0] and region.covariance is None


def test_a_tape_without_file_32_has_no_regions(run):
    path = DATA / "micro_mn55_mf2.endf"
    other = EndfProcessing(SimpleNamespace(suite=None, context=None, path=path, report_document=None), ProcessingPlan(), [], {}, None, {})
    other._cold = {}
    other.reconstruction.suite = SimpleNamespace(resonances=None)
    assert other.resonance_covariance().regions == () and other.stage("covariance").category == "covariance-absent"
