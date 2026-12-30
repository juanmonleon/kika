"""The staged ENDF processing entry the app calls (kika.endf.process_endf)."""
import pickle
from pathlib import Path

import numpy as np
import pytest

from kika._nuclear_data import nuclear_data

from kika.endf import (PROCESSING_REJECTION_CATEGORIES, EndfProcessing, ProcessingPlan,
                       inspect_endf_processing, process_endf)
from kika.endf import process as staged

TAPE = Path(__file__).resolve().parents[2] / "endf/tests/data/micro_fe56_structural.endf"
TEMPERATURES = (293.6, 900.0)


@pytest.fixture
def few_ladders(monkeypatch):
    """16 ladders per energy and no stopping rule, so a whole tape's tables take seconds."""
    _urr_options(monkeypatch, ladders=16, errorTarget=None)


def _urr_options(monkeypatch, **changes):
    import dataclasses

    from kika.hdf5 import processing as hp
    tables = hp.urrTablesOf

    def changed(*args, options, **kwargs):
        return tables(*args, options=dataclasses.replace(options, **changes), **kwargs)

    monkeypatch.setattr(hp, "urrTablesOf", changed)


@pytest.fixture(scope="module")
def run():
    events = []
    result = process_endf(TAPE, ProcessingPlan(temperatures=TEMPERATURES, workers=2),
                          progress=lambda stage, fraction: events.append((stage, fraction)))
    return result, events


def test_every_stage_is_reported_in_order(run):
    result, _ = run
    assert [s.stage for s in result.stages] == ["read", "decode", "reconstruct", "broaden", "urr", "heating"]
    status = {s.stage: s.status for s in result.stages}
    assert status == dict(read="done", decode="done", reconstruct="done", broaden="done",
                          urr="skipped", heating="skipped")
    assert result.stage("urr").category == "urr-absent"
    assert result.stage("heating").category is None          # not requested
    broaden = result.stage("broaden")
    assert broaden.details["temperatures"] == list(TEMPERATURES)
    top = max(x[-1] for x, _ in result.cross_sections().values())
    assert broaden.details["thnmax_eV"] == result.thnmax == top
    assert broaden.details["zero_kelvin_above_thnmax"] == []
    assert result.stage("reconstruct").details["n_resonances"] == 320


def test_the_broadening_lists_the_steps_whose_nudge_was_cut_short(run):
    # None in this tape: no step has a node within 1e-12 above it.
    result, _ = run
    assert result.stage("broaden").details["short_steps"] == {f"{T:g}": {} for T in TEMPERATURES}


def test_group_averages_are_those_of_the_tables_of_the_run(run):
    from kika.energy_grids.grids import ECCO33
    from kika.processing.groups import Weight, cross_section_groups
    result, _ = run
    weight, edges = Weight.slowing_down(), np.array([float(f"{1e6 * e:.15g}") for e in ECCO33])
    for T in (0, 900.0):
        groups = result.group_averages("ECCO33", weight, T)
        assert set(groups.mts) == set(result.cross_sections(T))
        expected = cross_section_groups(*result.cross_sections(T)[102], edges, weight)
        np.testing.assert_array_equal(groups.cross_section(102).average, expected.average)
    np.testing.assert_allclose(groups.legendre(2, 2).average[:, 0], 1.0, rtol=1e-9)
    np.testing.assert_array_equal(result.group_averages(edges, weight, 900.0).cross_section(2).integral,
                                  groups.cross_section(2).integral)


def test_a_named_structure_starts_where_a_flux_tabulated_from_1e_5_ev_does(run):
    from kika.processing.groups import Weight
    groups = run[0].group_averages("VITAMINJ175", Weight.table([1e-5, 2e7], [1.0, 1.0]), 900.0)
    assert groups.edges[0] == 1e-5
    assert np.isfinite(groups.cross_section(102).average[0])


def test_group_averages_say_what_is_missing(run):
    from kika.processing.groups import Weight
    result, _ = run
    with pytest.raises(ValueError, match="several temperatures"):
        result.group_averages("ECCO33", Weight.constant())
    with pytest.raises(KeyError, match="500"):
        result.group_averages("ECCO33", Weight.constant(), 500.0)
    with pytest.raises(ValueError, match="not a group structure"):
        result.group_averages("ECCO34", Weight.constant(), 900.0)
    with pytest.raises(TypeError, match="Weight.table"):
        result.group_averages("ECCO33", np.ones(33), 900.0)


def test_progress_names_each_temperature(run):
    _, events = run
    stages = {s for s, _ in events}
    assert {"read", "decode", "reconstruct", "broaden:293.6", "broaden:900"} <= stages
    for T in ("293.6", "900"):
        fractions = [f for s, f in events if s == f"broaden:{T}"]
        assert fractions[0] is None and fractions[-1] == pytest.approx(1.0)
        assert all(0 < f <= 1 for f in fractions[1:])


def test_heated_tables_keep_the_reactions_and_the_sum_rule(run):
    result, _ = run
    cold = result.cross_sections()
    assert result.temperatures == TEMPERATURES
    for T in TEMPERATURES:
        hot = result.cross_sections(T)
        assert set(hot) == set(cold) == {1, 2, 102}
        for x, y in hot.values():
            assert x.dtype == y.dtype == np.float64 and x.flags.c_contiguous and y.flags.c_contiguous
            assert np.all(np.diff(x) > 0)
        x1, y1 = hot[1]
        parts = sum(np.interp(x1, *hot[mt], left=0.0) for mt in (2, 102))
        assert np.allclose(y1, parts, rtol=1e-12, atol=0.0)


@pytest.fixture(scope="module")
def capped():
    return process_endf(TAPE, ProcessingPlan(temperatures=(900.0,), urr=False, thnmax=8.5e5, workers=2))


@pytest.mark.parametrize("value", ["njoy", "1e6", True, 0.0, float("nan")])
def test_a_ceiling_that_is_not_an_energy_is_refused(value):
    with pytest.raises(ValueError):
        ProcessingPlan(thnmax=value)


def test_a_ceiling_is_a_number_or_none():
    assert ProcessingPlan().thnmax is None
    assert ProcessingPlan(thnmax=np.int64(850000)).thnmax == 8.5e5


def test_a_set_ceiling_names_the_reactions_left_at_zero_kelvin(capped):
    broaden = capped.stage("broaden")
    kept = broaden.details["zero_kelvin_above_thnmax"]
    assert 2 in kept and 102 in kept
    assert f"{len(kept)} reactions keep their 0 K values above 850000 eV" in broaden.summary


def test_broadening_stops_at_thnmax(capped):
    result = capped
    x0, y0 = result.cross_sections()[2]
    x, y = result.cross_sections(900)[2]
    above = x > result.thnmax
    assert above.any()
    # Off the steps, the 0 K values are taken unchanged above thnmax.
    steps = x0[:-1][np.diff(x0) == 0]
    clear = above & ~np.isin(x, steps)
    assert np.allclose(y[clear], np.interp(x[clear], x0, y0), rtol=2e-3)
    # Below it the resonances are broadened: the peak comes down.
    window = (x > 1.0e3) & (x < result.thnmax)
    window0 = (x0 > 1.0e3) & (x0 < result.thnmax)
    assert y[window].max() < y0[window0].max()


def test_the_thinned_tables_pass_the_check_against_the_broadened_ones(run):
    result, _ = run
    check = result.stage("broaden").details["thinning_check"]
    assert set(check) == {f"{T:g}" for T in TEMPERATURES}
    assert all(0 <= r <= 1 for table in check.values() for r in table.values())


def test_a_thinned_table_that_drifts_is_refused(monkeypatch):
    tables = staged._heated_tables

    def drifted(*args, **kwargs):
        out = tables(*args, **kwargs)
        x, y = out[102]
        y = y.copy()
        y[len(y) // 2] *= 1.01
        out[102] = (x, y)
        return out

    monkeypatch.setattr(staged, "_heated_tables", drifted)
    broaden = process_endf(TAPE, ProcessingPlan(temperatures=(900.0,), urr=False, workers=2)).stage("broaden")
    assert broaden.status == "rejected" and broaden.category == "doppler-verification-failed"


def test_nothing_is_recorded_below_tables_that_start_at_the_first_energy(run):
    result, _ = run
    below = result.stage("broaden").details["below_threshold_b"]
    assert below == {f"{T:g}": {} for T in TEMPERATURES}


def test_no_sum_is_listed_below_tables_that_start_at_the_first_energy(run):
    result, _ = run
    assert result.stage("broaden").details["sums_below_threshold"] == {f"{T:g}": {} for T in TEMPERATURES}


def test_a_sum_out_of_tolerance_below_a_threshold_is_listed(monkeypatch):
    """MT51 opens at 200 keV on MT91's 1 b with 0.02 b, MT52 at 250 keV with 1e-5 b, inside the tolerance."""
    from types import SimpleNamespace as NS

    from kika.nuclear_data.model import XYs1d
    from kika.processing.resonances import suite as engine

    def reaction(mt):
        return NS(ENDF_MT=mt, crossSection=NS(forms={"eval": None}))
    keys = {mt: type("Key", (), dict(label=f"MT{mt}"))() for mt in (4, 51, 52, 91)}
    monkeypatch.setattr(engine, "_entries", lambda work: {k: reaction(mt) for mt, k in keys.items()})
    monkeypatch.setattr(engine, "_graph", lambda entries, label: ({keys[4]: (keys[51], keys[52], keys[91])}, None))
    forms = {"MT91": XYs1d(xs=[1.0e5, 3.0e5], ys=[1.0, 1.0]),
             "MT51": XYs1d(xs=[1.0e5, 1.9e5, 2.0e5, 3.0e5], ys=[0.0, 0.0, 0.02, 0.02]),
             "MT52": XYs1d(xs=[1.0e5, 2.4e5, 2.5e5, 3.0e5], ys=[0.0, 0.0, 1.0e-5, 1.0e-5])}
    below51, below52 = np.nextafter(2.0e5, 0), np.nextafter(2.5e5, 0)
    tables = {91: (np.array([1.0e5, 3.0e5]), np.ones(2)), 51: (np.array([2.0e5, 3.0e5]), np.full(2, 0.02)),
              52: (np.array([2.5e5, 3.0e5]), np.full(2, 1.0e-5)),
              4: (np.array([1.0e5, below51, 2.0e5, below52, 2.5e5, 3.0e5]),
                  np.array([1.0, 1.0, 1.02, 1.02, 1.02001, 1.02001]))}
    listed = staged._sums_below_threshold(None, "eval", forms, tables, 2.0e7, 1.0e-3)
    assert listed == {"4": dict(thresholds=1, missing_b=pytest.approx(0.02), share=pytest.approx(0.02 / 1.02),
                                partial=51, energy_eV=2.0e5)}
    assert staged._sums_below_threshold(None, "eval", forms, tables, 2.0e7, 3.0e-2) == {}

    from kika.endf.processing_report import _sums_text
    text = _sums_text({"293.6": listed, "900": {}})
    assert "MT4 below 1 threshold, where it misses up to 0.02 b (2.0 % of it), under MT51" in text and text.isascii()
    assert _sums_text({"293.6": {}}) == ""


LI7 = nuclear_data("endf", "jendl5", "n_003-Li-007.dat") or Path("missing")
C11 = nuclear_data("endf", "jendl5", "n_006-C-011.dat") or Path("missing")


@pytest.mark.skipif(not LI7.exists(), reason="JENDL-5 Li-7 not on this machine")
def test_the_listed_tail_is_the_free_gas_integral_at_the_threshold():
    """The reference is the integral over the target's velocity done by quadrature, without the Doppler engine."""
    from scipy.integrate import quad
    T = 900.0
    result = process_endf(LI7, ProcessingPlan(temperatures=(T,), urr=False, workers=1))
    row = result.stage("broaden").details["sums_below_threshold"]["900"]["3"]
    assert row["partial"] == 51 and row["thresholds"] == 1
    E, sigma = result.cross_sections()[51]
    alpha = result.reconstruction.evaluation["awr"] / (8.617333262e-5 * T)
    u = np.sqrt(alpha * row["energy_eV"])
    exact = quad(lambda x: x * x * np.interp(x * x / alpha, E, sigma) * np.exp(-(x - u) ** 2), u, u + 8,
                 epsabs=0, epsrel=1e-9, limit=400)[0] / (u * u * np.sqrt(np.pi))
    assert row["missing_b"] == pytest.approx(exact, rel=1.0e-3)


def test_the_check_runs_on_any_delivered_table():
    from kika.hdf5 import processing as hp
    from kika.nuclear_data.model import XYs1d
    from kika.processing.doppler import DopplerConvergenceError
    x = np.linspace(1.0, 1.0e6, 201)
    source = XYs1d(xs=x, ys=x * 1.0e-6 - 0.25)
    table = (x, np.maximum(x * 1.0e-6 - 0.25, 0.0))
    assert hp._thinningCheck({102: source}, {102: table}, 1.0e6, 1.0e-3, 900.0, clip=True) == {"102": 0.0}
    with pytest.raises(DopplerConvergenceError):
        hp._thinningCheck({102: source}, {102: table}, 1.0e6, 1.0e-3, 900.0)
    with pytest.raises(DopplerConvergenceError, match="MT102 at 900 K"):
        hp._thinningCheck({102: source}, {102: (table[0], table[1] * 1.01)}, 1.0e6, 1.0e-3, 900.0)


def test_the_check_allows_the_thinnings_absolute_floor_and_no_more():
    """At 1e-4 a table 1.2e-12 b off a 5e-9 b source is what the thinning allows (0.45 rtol |y| + 1e-12 b);
    5e-12 b off is four times that."""
    from kika.hdf5 import processing as hp
    from kika.nuclear_data.model import XYs1d
    from kika.processing.doppler import DopplerConvergenceError
    x = np.linspace(1.0e3, 1.0e6, 51)
    source = XYs1d(xs=x, ys=np.full_like(x, 5.0e-9))
    within = hp._thinningCheck({107: source}, {107: (x, np.full_like(x, 5.0e-9 + 1.2e-12))}, 1.0e6, 1.0e-4, 293.6)
    assert within["107"] == pytest.approx(0.6)
    with pytest.raises(DopplerConvergenceError, match="MT107"):
        hp._thinningCheck({107: source}, {107: (x, np.full_like(x, 5.0e-9 + 5.0e-12))}, 1.0e6, 1.0e-4, 293.6)


def test_a_zero_next_to_a_rise_is_written_on_the_field():
    from kika.processing.resonances.grid import _endf_field, field_neighbours
    x = np.array([10.0, 1234567.89123, 1234569.0, 2.0e6, 2000123.45678])
    y = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
    moved = staged._zeros_on_field(x, y)
    assert moved[1] == field_neighbours(x[1])[1] and x[1] < moved[1] < x[2]
    assert moved[4] == field_neighbours(x[4])[0] and x[3] < moved[4] < x[4]
    assert _endf_field(moved[[1, 4]]).tolist() == moved[[1, 4]].tolist()
    assert moved[0] == x[0] and moved[2] == x[2]


def test_a_level_opening_above_a_continuum_gets_its_left_face_on_the_field():
    from kika.processing.resonances.grid import _endf_field
    continuum, level, inelastic = "MT91", "MT51", "MT4"
    graph = {inelastic: [continuum, level]}
    grid = np.array([1.0e5, 150705.3522, 150705.4, 1.6e5])
    values = {continuum: np.array([1e-12, 6.3e-12, 6.3e-12, 7e-12]), level: np.array([0.0, 0.0, 4.7e-7, 9e-5])}
    values[inelastic] = values[continuum] + values[level]
    starts = {continuum: 0, level: 2, inelastic: 0}
    faces = staged._threshold_faces(graph, [continuum, level], values, starts, grid)
    assert len(faces) == 1 and grid[1] < faces[0] < grid[2]
    assert _endf_field(faces).tolist() == faces.tolist()
    values[continuum][:] = 0.0
    values[inelastic] = values[level].copy()
    assert len(staged._threshold_faces(graph, [continuum, level], values, starts, grid)) == 0


def test_broadened_nodes_sit_on_the_field_except_the_faces_of_a_step():
    from kika.processing.resonances.grid import _endf_field
    step = 3491.6
    grid = np.array([step, step * (1 + 1e-12), 3516.6383840359013, 3516.661683190562, 3516.7])
    out = staged._on_field(grid)
    assert step in out and step * (1 + 1e-12) in out
    rest = out[out != step * (1 + 1e-12)]
    assert _endf_field(rest).tolist() == rest.tolist()
    assert 3516.661683 in out and 3516.661683190562 not in out


def test_unknown_temperature_is_a_key_error(run):
    result, _ = run
    with pytest.raises(KeyError):
        result.cross_sections(600)


def test_to_dict_is_plain_and_picklable(run):
    result, _ = run
    d = result.to_dict()
    assert d["temperatures"] == [0.0, *TEMPERATURES]
    table = d["cross_sections"][900.0][1]
    assert isinstance(table["energies"], np.ndarray) and table["energies"].dtype == np.float64
    assert d["probability_tables"] is None
    pickle.loads(pickle.dumps(d))
    pickle.loads(pickle.dumps(result.stages))


def test_report_answers_first_whether_it_went_well(run):
    result, _ = run
    report = result.report_document()
    d = report.to_dict()
    assert d["schema"] == "kika-processing-report/1"
    assert d["summary"]["status"] == "passed" and not d["summary"]["incomplete"]
    assert d["summary"]["headline"] == "Processed and verified"
    # The micro tape is a cut: its stored MT1 still holds the reactions that were removed. That is of the
    # evaluation, and does not change how the run went.
    assert {c["id"]: (c["about"], c["status"]) for c in d["checks"]}["source_sums"] == ("evaluation", "warning")
    assert d["summary"]["evaluation"]["status"] == "warning"
    assert d["summary"]["evaluation"]["detail"].startswith("It is about the data you started from")
    assert [s["id"] for s in d["stages"]] == ["read", "reconstruct", "broaden", "urr", "heating", "write"]
    stage = {s["id"]: s for s in d["stages"]}
    assert stage["urr"]["status"] == "skipped" and stage["heating"]["status"] == "not requested"
    assert [c["id"] for c in stage["broaden"]["checks"]] == ["doppler"]
    assert stage["broaden"]["checks"][0]["status"] == "passed"
    assert "pendf" not in {c["id"] for c in d["checks"]}      # files are checked under "Files written"
    assert all(c["stage"] for c in d["checks"])
    # What the app reads for its verdict, and the run's own record.
    assert d["summary"]["status"] in {c["status"] for c in d["checks"]}
    assert [s["stage"] for s in d["processing_stages"]][:3] == ["read", "decode", "reconstruct"]
    ratios = result.stage("broaden").details["verification"]
    assert set(ratios) == {"293.6", "900"} and all(0 < r <= 1 for v in ratios.values() for r in v.values())

    text = report.to_text()
    assert text.isascii()
    order = ["PROCESSED AND VERIFIED", "THE EVALUATION HAS SOMETHING TO REVIEW", "FILES WRITTEN\n", "CHECKS\n", "THE EVALUATION\n",
             "CHOICES MADE FOR YOU", "WHAT WAS DONE", "DETAILS",
             "RUN DETAILS", "ABOUT THE CHECKS"]
    assert [text.index(h) for h in order] == sorted(text.index(h) for h in order)
    assert "No file was written in this run." in text
    for jargon in ("EndfProcessing", "write_pendf", "rtol", "atol", "budget", "thnmax"):
        assert jargon not in text, jargon
    html = report.to_html()
    assert html.startswith("<!doctype html>") and "<script" not in html.lower()
    assert "<title>Processing of Fe-56</title>" in html and 'id="kp-check-doppler"' in html


def _with_a_table(run, issues=()):
    """The report of *run* with an ACE table written, whose values were examined and have *issues*."""
    import copy
    result = copy.copy(run[0])
    answers = [dict(id="numbers", checked=10, level="broken", issues=[]),
               dict(id="cross_sections", checked=10, level="doubtful", issues=[]),
               dict(id="probabilities", checked=1200, level="broken", issues=[])]
    for k, issue in issues:
        next(a for a in answers if a["id"] == k)["issues"].append(issue)
    result.stages = list(run[0].stages) + [staged.StageReport("write", "done", 0.5, None, "ACE 26056.02c", dict(
        format="ace", path="out", temperatures=[293.6], files=["out/26056.02c"], physics={"26056.02c": answers}))]
    report = result.report_document()
    return report, {c["id"]: c for c in report.to_dict()["checks"]}["physics"]


def test_report_says_what_the_values_of_an_ace_file_look_like(run):
    report, check = _with_a_table(run)
    assert check["status"] == "passed" and check["about"] == "run" and "(1,200 tables)" in check["result"]
    assert "no cross section or yield is negative" in check["result"]

    negative = dict(block="SIG", where="MT=102", message="negative cross section (min -0.1)")
    report, check = _with_a_table(run, [("cross_sections", negative)])
    assert check["status"] == "warning" and check["items"] == ["26056.02c, SIG MT=102: negative cross section (min -0.1)."]
    assert report.to_dict()["summary"]["headline"] == "Processed, with warnings to review"

    broken = dict(block="AND", where="elastic", message="a probability of -0.2")
    report, check = _with_a_table(run, [("cross_sections", negative), ("probabilities", broken)])
    assert check["status"] == "failed" and len(check["items"]) == 2
    assert report.to_dict()["summary"]["headline"] == "Verification failed"


def test_report_lists_the_data_findings_by_what_kika_does_with_them(monkeypatch, tmp_path):
    import kika.endf.checks.data as data
    from kika.endf import processing_report as pr
    from kika.endf.checks.findings import DEFECT, NOTE, WARN
    from types import SimpleNamespace as NS

    finding = lambda check, level: NS(check=check, level=level, location=NS(mf=4, mt=2), summary=check)
    monkeypatch.setattr(data, "check_data", lambda path: [
        finding("kinematic_limit", DEFECT), finding("legendre_negative", WARN), finding("q_mass", NOTE)])
    tape = tmp_path / "a.endf"
    tape.write_text("a tape")
    status, result, items, groups = pr._evaluation_check(str(tape))
    assert status == "warning" and len(items) == 3
    assert result.endswith("1 corrected in the ACE and HDF5 files and 1 left as the evaluation states it.")
    assert [(title, len(cases)) for title, _, cases in groups] == [
        ("Corrected in the ACE and HDF5 files", 1), ("Left as the evaluation states it", 1), ("Notes", 1)]
    assert "not a cross section" in groups[0][1]


def test_report_a_file_not_written_makes_the_run_incomplete(run):
    import copy
    result = copy.copy(run[0])
    result.stages = list(run[0].stages) + [staged.StageReport(
        "write", "rejected", 0.5, "ace-failed", "The ACE table could not be written.",
        dict(format="ace", path="out", temperatures=[293.6], files=[]))]
    d = result.report_document().to_dict()
    assert d["summary"]["incomplete"] and d["summary"]["headline"] == "Processing incomplete"
    (out,) = d["outputs"]
    assert not out["written"] and out["status_check"] == "failed"
    assert {s["id"]: s["state"] for s in d["stages"]}["write"] == "rejected"


def test_the_0K_pendf_lists_what_its_verification_accepted_at_the_field_limit():
    from kika.endf.processing_report import _output
    record = dict(status="done", seconds=1.0, details=dict(format="pendf", path="x.pendf", temperatures=[0.0, 900.0]))
    jump = "MT102 (n,g): the cross section jumps at 30 MeV"
    out = _output(record, [jump])
    assert out["status_check"] == "note" and out["items"] == [f"0 K: {jump}"]
    heated = dict(record, details=dict(record["details"], temperatures=[900.0]))
    assert _output(heated, [jump])["status_check"] == "passed"


def test_a_doppler_rejection_keeps_the_0K_result(monkeypatch):
    from kika.hdf5 import processing as hp
    from kika.processing.doppler import UnsupportedDopplerError

    def refuse(*args, **kwargs):
        raise UnsupportedDopplerError("bound-target", "refused for the test")
    monkeypatch.setattr(hp, "_broadenAll", refuse)
    result = process_endf(TAPE, ProcessingPlan(temperatures=(600.0,)))
    broaden = result.stage("broaden")
    assert broaden.status == "rejected" and broaden.category == "doppler-unsupported-target"
    assert broaden.details["engine_category"] == "bound-target"
    assert result.temperatures == () and {1, 2, 102} <= set(result.cross_sections())


def _dead_pool(*args, **kwargs):
    from concurrent.futures.process import BrokenProcessPool
    raise BrokenProcessPool("A process in the process pool was terminated abruptly.")


def test_a_dead_worker_pool_raises_and_says_what_usually_kills_it(monkeypatch):
    """A dead pool is the run's fault, not the material's: it must not pass as a rejection."""
    from concurrent.futures.process import BrokenProcessPool
    from kika.hdf5 import processing as hp

    monkeypatch.setattr(hp, "_broadenAll", _dead_pool)
    with pytest.raises(RuntimeError, match="workers=1") as raised:
        process_endf(TAPE, ProcessingPlan(temperatures=(600.0,)))
    assert '__name__ == "__main__"' in str(raised.value)
    assert isinstance(raised.value.__cause__, BrokenProcessPool)


def test_a_dead_worker_pool_in_the_urr_tables_raises(monkeypatch):
    from types import SimpleNamespace
    from kika.hdf5 import processing as hp

    monkeypatch.setattr(hp, "urrTransportXS", lambda *a, **k: None)
    monkeypatch.setattr(hp, "urrTablesOf", _dead_pool)
    rec = SimpleNamespace(suite=None, context=None)
    with pytest.raises(RuntimeError, match="workers=1"):
        staged._urr(rec, ProcessingPlan(temperatures=(600.0,)), dict(range_eV=[1e3, 1e5]),
                    lambda *_: None, work=object())


def test_a_worker_importing_an_unguarded_script_does_not_run_it(monkeypatch):
    """A spawned worker re-imports the main script; a run at its top level stops."""
    import multiprocessing
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)
    with pytest.raises(RuntimeError, match="__main__"):
        process_endf(TAPE, ProcessingPlan(temperatures=(600.0,)))


def test_zero_kelvin_only():
    result = process_endf(TAPE, ProcessingPlan(temperatures=()))
    assert result.stage("broaden").status == "skipped" and result.temperatures == ()
    assert isinstance(result, EndfProcessing)


def test_plan_rejects_non_positive_temperatures():
    with pytest.raises(ValueError):
        ProcessingPlan(temperatures=(0.0,))
    assert ProcessingPlan(temperatures=(900, 293.6, 900)).temperatures == (293.6, 900.0)


def test_inspection_reads_mf1_mf2_only():
    info = inspect_endf_processing(TAPE)
    assert info["resolved"]["formalisms"] == ["Reich-Moore"] and info["resolved"]["resonances"] == 320
    assert info["unresolved"] is None and {1, 2, 102} <= set(info["reactions"])
    assert info["stages"]["reconstruct"]["predicted_rejection"] is None
    assert info["stages"]["urr"] == dict(applicable=False, predicted_rejection="urr-absent",
                                         reason=PROCESSING_REJECTION_CATEGORIES["urr-absent"])


def test_every_category_has_a_sentence():
    assert set(staged._DOPPLER_GROUPS.values()) <= set(PROCESSING_REJECTION_CATEGORIES)
    assert all(isinstance(v, str) and v.endswith(".") for v in PROCESSING_REJECTION_CATEGORIES.values())


def test_urr_tables_on_a_whole_tape(cf252_b81_tape, few_ladders):
    result = process_endf(cf252_b81_tape, ProcessingPlan(temperatures=(293.6,)))
    assert result.stage("urr").status == "done", result.stage("urr").summary
    table = result.probability_tables[293.6]
    ne = len(table["energies"])
    assert ne == result.stage("urr").details["n_energies"]
    for row in ("cdf", "total", "elastic", "fission", "capture"):
        assert table[row].shape == (ne, 20) and table[row].dtype == np.float64
    assert np.allclose(table["cdf"][:, -1], 1.0) and np.all(np.diff(table["cdf"], axis=1) >= 0)
    assert table["factors"] is True


def test_a_daemonic_caller_runs_in_process(monkeypatch):
    # A daemonic process may not start children: the pools stay in-process,
    # while the plan keeps the count the caller asked for (threads may use it).
    import concurrent.futures
    import multiprocessing

    class Daemon:
        daemon = True

    class NoPool:
        def __init__(self, *args, **kwargs):
            raise AssertionError("a daemonic process started a process pool")
    monkeypatch.setattr(multiprocessing, "current_process", lambda: Daemon())
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", NoPool)
    result = process_endf(TAPE, ProcessingPlan(temperatures=(600.0,), workers=3))
    assert result.stage("broaden").status == "done"
    assert result.plan.workers == 3 and result.reconstruction.workers == 3


def test_urr_tables_short_of_their_error_stop_the_files(cf252_b81_tape, monkeypatch, tmp_path):
    _urr_options(monkeypatch, ladders=16, minimumLadders=8, errorTarget=1e-12)
    result = process_endf(cf252_b81_tape, ProcessingPlan(temperatures=(293.6,)))
    urr = result.stage("urr")
    assert urr.status == "rejected" and urr.category == "urr-target-not-reached"
    assert result.probability_tables is None and urr.details["missed_eV"][293.6]
    for write in (lambda: result.write_ace(tmp_path), lambda: result.write_pendf(tmp_path / "t.pendf"),
                  lambda: result.write_hdf5(tmp_path / "t.h5")):
        with pytest.raises(staged.ProcessingOutputError) as error:
            write()
        assert error.value.category == "urr-target-not-reached"


def test_urr_bands_a_negative_background_makes_impossible_stop_the_files(cf252_b81_tape, monkeypatch, tmp_path):
    from kika.hdf5 import processing as hp
    from kika.processing.resonances.probability_tables import NegativeBackgroundError

    def impossible(*args, **kwargs):
        raise NegativeBackgroundError("The capture band of the probability table at 1e+04 eV, 293.6 K is -0.01")

    monkeypatch.setattr(hp, "urrTablesOf", impossible)
    result = process_endf(cf252_b81_tape, ProcessingPlan(temperatures=(293.6,)))
    urr = result.stage("urr")
    assert urr.status == "rejected" and urr.category == "urr-negative-background"
    assert "capture band" in urr.summary
    with pytest.raises(staged.ProcessingOutputError) as error:
        result.write_ace(tmp_path)
    assert error.value.category == "urr-negative-background"


def test_a_negative_resonance_part_stops_the_files(cf252_b81_tape, monkeypatch, tmp_path):
    from kika.hdf5 import processing as hp
    from kika.processing.resonances.probability_tables import NegativeResonanceError

    def fault(*args, **kwargs):
        raise NegativeResonanceError("The resonance capture cross section of a ladder sample is -1 b")

    monkeypatch.setattr(hp, "urrTablesOf", fault)
    result = process_endf(cf252_b81_tape, ProcessingPlan(temperatures=(293.6,)))
    assert result.stage("urr").category == "urr-negative-resonance"
    for write in (result.write_pendf, result.write_ace, result.write_hdf5):
        with pytest.raises(staged.ProcessingOutputError) as error:
            write(tmp_path / "out")
        assert error.value.category == "urr-negative-resonance"


def test_the_report_warns_of_samples_a_negative_background_takes_below_zero():
    from kika.endf.processing_report import WARN, PASS, _urr_background_check

    point = dict(energy_eV=4.0e4, drawn=640000, total=0, elastic=0, fission=0, capture=3200)
    check = _urr_background_check({"details": {"negative_samples": {293.6: [point]}}}, "urr")
    assert check["status"] == WARN and "0.5 %" in check["result"]
    assert len(check["items"]) == 1 and check["items"][0].startswith("293.6 K") and "3,200 capture" in check["items"][0]
    assert _urr_background_check({"details": {}}, "urr")["status"] == PASS


def test_urr_tables_without_broadening(cf252_b81_tape, few_ladders):
    result = process_endf(cf252_b81_tape, ProcessingPlan(temperatures=(293.6,), broaden=False))
    broaden = result.stage("broaden")
    assert broaden.status == "skipped" and broaden.category is None
    assert result.temperatures == () and result.stage("urr").status == "done"
    assert set(result.probability_tables) == {293.6}
    with pytest.raises(KeyError):
        result.cross_sections(293.6)


def test_outputs_append_one_write_stage_each(run, tmp_path):
    result, _ = run
    before = len(result.stages)
    result.write_pendf(tmp_path / "fe56.pendf")
    out = result.write_hdf5(tmp_path / "fe56.h5")
    assert out.exists() and not (tmp_path / "cross_sections.xml").exists()
    writes = result.stages[before:]
    assert [(s.stage, s.status, s.details["format"]) for s in writes] == [
        ("write", "done", "pendf"), ("write", "done", "hdf5")]
    assert writes[1].details["temperatures"] == list(TEMPERATURES)
    tabulated = result._processed[1]
    assert set(writes[1].details["notes"]) >= {*tabulated.losses, *tabulated.approximations, *tabulated.warnings}
    import kika
    suite = kika.read(out, format="hdf5")
    assert {"heated_294K", "heated_900K"} <= set(suite.styles.labels)


def test_hdf5_needs_a_broadened_temperature(tmp_path):
    from kika.endf import ProcessingOutputError
    result = process_endf(TAPE, ProcessingPlan(temperatures=()))
    with pytest.raises(ProcessingOutputError) as caught:
        result.write_hdf5(tmp_path / "fe56.h5")
    assert caught.value.category == "hdf5-needs-temperature"
    assert caught.value.category in PROCESSING_REJECTION_CATEGORIES
    last = result.stages[-1]
    assert (last.stage, last.status, last.category) == ("write", "rejected", "hdf5-needs-temperature")


def test_hdf5_equals_the_hdf5_writer_from_scratch(cf252_b81_tape, tmp_path):
    """Reusing the broadening and URR tables changes nothing in the file."""
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.hdf5 import records as R
    from kika.hdf5.writer import writeSuite
    result = process_endf(cf252_b81_tape, ProcessingPlan(temperatures=(293.6,)))
    result.write_hdf5(tmp_path / "ours.h5")
    suite, _ = decodeReactionSuite(read_endf(str(cf252_b81_tape)))
    writeSuite(suite, tmp_path, temperatures=[293.6], fileName="ref.h5", index=False, endf=cf252_b81_tape)
    assert R.compareTrees(R.readFile(tmp_path / "ref.h5"), R.readFile(tmp_path / "ours.h5"), limit=5) == []


def _materials(path):
    """``[(TEMP, LRP, {MF2 MTs})]`` per material of a tape, by its records."""
    from kika._records import parse_number
    out = []
    for line in Path(path).read_text().split("\n"):
        # MF1/451: LRP on the first record, TEMP on the fourth.
        if line[70:75] == " 1451" and line[75:80].strip() == "1":
            out.append([None, int(line[22:33]), set()])
        elif line[70:75] == " 1451" and line[75:80].strip() == "4" and out:
            out[-1][0] = parse_number(line[0:11])
        elif line[70:72] == " 2" and line[72:75].strip() not in ("", "0") and out:
            out[-1][2].add(int(line[72:75]))
    return [tuple(m) for m in out]


def test_pendf_has_one_material_per_temperature(run, tmp_path):
    from kika.endf import process as staged_module
    from kika.endf.read_endf import read_endf
    result, _ = run
    assert staged_module.PENDF_TEMPERATURES_SUPPORTED is True
    path = result.write_pendf(tmp_path / "fe56.pendf")
    materials = _materials(path)
    assert [round(m[0], 3) for m in materials] == [0.0, *TEMPERATURES]
    assert all(lrp == 2 for _, lrp, _ in materials)
    # The first material reads back as the 0 K tape kika always wrote.
    tape = read_endf(str(path), mf_numbers=[1, 3])
    assert set(tape.mf[3].mt) >= {1, 2, 102}
    write = result.stages[-1]
    assert write.details["format"] == "pendf" and write.details["temperatures"] == [0.0, *TEMPERATURES]


def test_pendf_refuses_an_unprocessed_temperature(run, tmp_path):
    from kika.endf import ProcessingOutputError
    result, _ = run
    with pytest.raises(ProcessingOutputError) as caught:
        result.write_pendf(tmp_path / "x.pendf", temperatures=[600.0])
    assert caught.value.category == "pendf-temperature-not-processed"
    assert not (tmp_path / "x.pendf").exists()


def _reload_ratio(x, y, xr, yr):
    """The heated reload check on one table: memory ``(x, y)``, file ``(xr, yr)``."""
    from types import SimpleNamespace
    from kika.processing.resonances.grid import error_ratio
    lone, j = staged._lone_nudged_faces(x, xr, x)
    back = np.interp(x, xr, yr)
    back[lone] = yr[j[lone]]
    return float(np.max(error_ratio(back, y, SimpleNamespace(rtol=1e-3, atol=1e-12)))), int(lone.sum())


def test_reload_compares_a_lone_nudged_face_at_the_field_energy():
    E, nudged = 808040.5, 808040.5 * (1 + 1e-12)
    slope = 9.037766e-13 / (E * 1e-12)
    x, y = np.array([808040.0, nudged, 834134.0]), np.array([0.0, 9.037766e-13, slope * (834134.0 - E)])
    xr = np.array([808040.0, E, 834134.0])
    # The field writes the face at E, where interpolating the memory table gives about half.
    assert _reload_ratio(x, y, xr, y) == (0.0, 1)
    assert _reload_ratio(x, y, xr, y + np.array([0, 1e-11, 0]))[0] > 0.5
    # Not a nudge: a 3e-8 rounding on a steep rise, a one-ULP mismatch, a partner kept.
    rounded = np.array([E - 1.0, E * (1 + 3e-8), E + 1.0])
    assert _reload_ratio(rounded, np.array([0.0, 1.0242, 2.0]), np.array([E - 1, E, E + 1]),
                         np.array([0.0, 1.0242, 2.0]))[1] == 0
    ulp = np.array([E - 1.0, np.nextafter(E, np.inf), E + 1.0])
    assert _reload_ratio(ulp, np.array([0, 1e-12, 2e-12]), np.array([E - 1, E, E + 1]),
                         np.array([0, 3e-12, 2e-12])) == (pytest.approx(1.99, abs=0.01), 0)
    paired = np.array([E - 1.0, E, nudged, E + 1.0])
    assert staged._lone_nudged_faces(paired, np.array([E - 1, E, E, E + 1]), paired)[0].sum() == 0


def test_a_step_at_the_domains_last_energy_stays_one_ulp_wide():
    from kika.hdf5 import processing as hp
    top = 2e7
    x = np.array([1.8e7, 1.9e7, 1.9e7 * (1 + 1e-12), np.nextafter(top, 0), top])
    y = np.array([0.0072, 0.0072, 0.0116, 0.0116, 0.0166])
    xs = staged._steps_at_one_energy(x)
    assert list(xs) == [1.8e7, 1.9e7, 1.9e7, np.nextafter(top, 0), top]
    assert hp._flatten(hp._pieces(xs, y))[1][-1] == 0.0166
    rounding = np.r_[y[:4], 0.0116 * (1 + 4e-16)]
    tail = np.r_[4.65e-8, 4.65e-8, 4.65e-8, 1.8e-22, 0.0]
    assert staged._domain_end_steps({28: (x, y), 2: (x, rounding), 52: (x, tail)}) == [28]
    # Inside the grid a one-ULP pair is still put back at one energy.
    inner = np.r_[x, 2.1e7]
    assert staged._steps_at_one_energy(inner)[4] == np.nextafter(top, 0)


def test_mt153_states_the_lssf_of_its_tables(tmp_path):
    import types

    def card(text, mf, mt, seq):
        return f"{text:<66}{9999:>4}{mf:>2}{mt:>3}{seq:>5}"

    for multiply, lssf in ((True, 1), (False, 0)):
        table = types.SimpleNamespace(
            bands=2, energies=np.array([1.0e3]), inelastic=-1, absorption=-1, interpolation=2,
            multiplySmooth=multiply,
            row=lambda name: np.array([[0.5, 1.0]]) if name == "cdf" else np.array([[2.0, 3.0]]))
        path = tmp_path / f"lssf{lssf}.pendf"
        path.write_text("".join(c + "\n" for c in (card("", 1, 451, 1), card("", 2, 151, 1), card("", 2, 0, 99999))))
        staged._insert_mt153(path, table, 293.6, za=26058.0, awr=57.4)
        mt153 = [l for l in path.read_text().splitlines() if l[70:72] == " 2" and l[72:75] == "153"]
        assert int(mt153[1][22:33]) == lssf


def test_pendf_carries_mt153_at_each_temperature(cf252_b81_tape, tmp_path, few_ladders):
    result = process_endf(cf252_b81_tape, ProcessingPlan(temperatures=(293.6, 600.0)))
    path = result.write_pendf(tmp_path / "cf252.pendf", temperatures=[293.6, 600.0])
    materials = _materials(path)
    assert [round(m[0], 3) for m in materials] == [293.6, 600.0]
    assert all(153 in mf2 and 151 in mf2 for _, _, mf2 in materials)
    assert result.stages[-1].details["mt153"] == [293.6, 600.0]


def test_gnds_has_a_heated_style_per_temperature(run, tmp_path):
    import kika
    result, _ = run
    path = result.write_gnds(tmp_path / "fe56.gnds.xml")
    back = kika.read(path, format="gnds", covariances=False)
    styles = {s.label: s for s in back.styles}
    assert {"eval", "recon", "heated_000", "heated_001"} <= set(styles)
    assert [float(styles[l].temperature.value) for l in ("heated_000", "heated_001")] == list(TEMPERATURES)
    assert styles["heated_001"].derivedFrom == "recon"
    # gnds.xsd requires a date on every style; the derived ones carry the day
    # they were made (the file FUDGE reads should also validate).
    assert all(styles[l].date for l in ("eval", "recon", "heated_000", "heated_001"))
    elastic = next(r for r in back.reactions if r.ENDF_MT == 2)
    x, y = result.cross_sections(900)[2]
    from kika.hdf5.processing import _flatten
    xb, yb = _flatten(elastic.crossSection["heated_001"])
    # Off the steps (a nudged pair in memory, a repeated energy in the file).
    step = np.flatnonzero(np.diff(x) <= 2e-12 * x[1:])
    keep = np.ones(len(x), bool)
    keep[step] = keep[step + 1] = False
    assert np.allclose(np.interp(x[keep], xb, yb), y[keep], rtol=1e-12, atol=0)
    write = result.stages[-1]
    assert write.details["format"] == "gnds" and write.details["styles"] == ["recon", "heated_000", "heated_001"]


#: FUDGE's H-2 (ENDF/B-VIII.1), committed whole: no resonance parameters, a
#: production under MT102. The committed resonance fixtures are trimmed and do
#: not span their evaluated domain, so none of them can be reconstructed.
H2_GNDS = Path(__file__).resolve().parents[2] / "gnds/tests/data/n-001_H_002.endf.gnds.xml"


@pytest.fixture(scope="module")
def gnds_run():
    import kika.gnds
    return kika.gnds.process_gnds(H2_GNDS, ProcessingPlan(temperatures=(600.0,), workers=2))


def test_process_gnds_runs_every_stage(gnds_run):
    from kika.endf import EndfProcessing
    assert isinstance(gnds_run, EndfProcessing) and gnds_run.source_format == "gnds"
    status = {s.stage: s.status for s in gnds_run.stages}
    assert status["reconstruct"] == "done" and status["broaden"] == "done"
    assert gnds_run.stage("decode").details["source_format"] == "gnds"
    assert gnds_run.reconstruction.evaluation["mat"] == 128
    assert {1, 2, 102} <= set(gnds_run.cross_sections()) and gnds_run.temperatures == (600.0,)


def test_process_gnds_outputs(gnds_run, tmp_path):
    import kika
    assert gnds_run.write_pendf(tmp_path / "h2.pendf").exists()      # see test_pendf_from_gnds.py
    back = kika.read(gnds_run.write_gnds(tmp_path / "h2.gnds.xml"), format="gnds", covariances=False)
    assert {"eval", "recon", "heated_000"} <= {s.label for s in back.styles}
    assert gnds_run.write_hdf5(tmp_path / "h2.h5").exists()
    formats = [(s.details["format"], s.status) for s in gnds_run.stages if s.stage == "write"]
    assert formats == [("pendf", "done"), ("gnds", "done"), ("hdf5", "done")]


def test_process_gnds_reprocesses_kikas_own_gnds(run, tmp_path):
    """kika's own processed GNDS carries recon and heated styles; they are set
    aside, and the evaluation is reconstructed again from PoPs's target mass and
    spin (the ENDF decoder moves MF2's SPI there, as FUDGE does). Both
    routes use MF2's AWRI, which the formalism's PoPs states as FUDGE does, so
    they agree point by point to rounding."""
    from kika.endf import process_gnds
    result, _ = run
    source = result.write_gnds(tmp_path / "fe56.gnds.xml")
    back = process_gnds(source, ProcessingPlan(temperatures=()))
    decode = back.stage("decode").details
    assert decode["context_source"] == "PoPs mass and spin"
    assert decode["source_reconstruction"] == "recon, heated_000, heated_001 in the file, ignored"
    ours, theirs = result.reconstruction.tables_by_mt(), back.reconstruction.tables_by_mt()
    assert set(ours) == set(theirs)
    for mt, table in ours.items():
        other = theirs[mt]
        assert np.allclose(other.energies, table.energies, rtol=1e-13, atol=0)
        assert np.allclose(other.values, table.values, rtol=1e-12, atol=0), mt


def test_gnds_and_endf_routes_agree_once_broadened(tmp_path):
    """The same evaluation through both doors: Au-197 B-VIII.1, ENDF and GNDS."""
    root = nuclear_data("endf") or Path("missing")
    endf = root / "endfb81/n-079_Au_197.endf"
    gnds = root.parent / "gnds/endfb81/n-079_Au_197.endf.gnds.xml"
    if not (endf.exists() and gnds.exists()):
        pytest.skip("Au-197 B-VIII.1 in ENDF and GNDS not on this machine")
    from kika.endf import process_gnds
    plan = ProcessingPlan(temperatures=(293.6,), urr=False)
    a, b = process_endf(endf, plan), process_gnds(gnds, plan)
    assert b.reconstruction.evaluation["mat"] == 7925
    assert b.stage("decode").details["source_reconstruction"] == "recon in the file, ignored"
    for mt in (1, 2, 102):
        xa, ya = a.cross_sections(293.6)[mt]
        xb, yb = b.cross_sections(293.6)[mt]
        rel = np.abs(np.interp(xa, xb, yb) - ya) / np.maximum(np.abs(ya), 1e-8)
        assert np.quantile(rel, 0.999) < 1e-3, mt


@pytest.fixture(scope="module")
def heated_run():
    return process_endf(TAPE, ProcessingPlan(temperatures=(293.6,), heating=True, workers=1))


def test_the_heating_stage_gives_mt301_and_mt444_on_each_mt1_grid(heated_run):
    stage = heated_run.stage("heating")
    assert (stage.status, stage.category) == ("done", None)
    assert stage.details["temperatures"] == [0.0, 293.6] and stage.details["local"] == 0
    heating = heated_run.heating
    assert set(heating) == {0.0, 293.6}
    for T, tables in heating.items():
        assert set(tables) == {301, 444}
        e1, _ = heated_run.cross_sections(T)[1]
        x, h = tables[301]
        added = stage.details["added_points"][f"{T:g}"]
        assert 0 < added < 0.02 * len(e1) and len(x) == len(e1) + added
        assert np.all(np.min(np.abs(x[np.clip(np.searchsorted(x, e1) + np.array([[-1], [0]]), 0, len(x) - 1)] / e1 - 1), axis=0) < 1e-11)
        assert np.all(np.isfinite(h)) and np.all(np.isfinite(tables[444][1]))
        # Elastic and capture heat a structural nuclide at every energy.
        assert np.all(h[x > 1.0] > 0)
    balance = stage.details["energy_balance"]
    assert balance[2]["way"] == "two-body" and abs(balance[2]["defect_share"]) < 1e-9
    assert all(entry["energy_eV"] <= 2e7 for entry in balance.values() if "energy_eV" in entry)
    assert not any("as NJOY HEATR" in note for note in stage.details["notes"])  # elastic and capture alone


def test_the_heating_and_the_damage_have_group_averages(heated_run):
    from kika.processing.groups import Weight, cross_section_groups
    edges, weight = np.geomspace(1.0, 2e7, 20), Weight.slowing_down()
    groups = heated_run.group_averages(edges, weight)
    for mt in (301, 444):
        expected = cross_section_groups(*heated_run.heating[293.6][mt], edges, weight)
        np.testing.assert_array_equal(groups.cross_section(mt).average, expected.average)


def test_a_fission_without_its_energy_release_gives_the_damage_alone(monkeypatch, tmp_path):
    import dataclasses
    import kika
    from kika.endf import read_endf
    from kika.processing import heating as H
    real = H.heatingOf
    monkeypatch.setattr(H, "heatingOf", lambda *a, **k: dataclasses.replace(real(*a, **k), fissionWithoutHeat=1e-5))
    run = process_endf(TAPE, ProcessingPlan(temperatures=(293.6,), heating=True, workers=1))
    stage = run.stage("heating")
    assert (stage.status, stage.category, stage.details["mts"]) == ("done", "heating-unsupported", [444])
    assert all(set(tables) == {444} for tables in run.heating.values())
    run.write_pendf(tmp_path / "x.pendf")
    sections = read_endf(str(tmp_path / "x.pendf"), mf_numbers=[3]).mf[3].mt
    assert "heating (MT444)" in run.stages[-1].summary
    assert 444 in sections and 301 not in sections
    run.write_hdf5(tmp_path / "x.h5")
    assert run.stages[-1].details["omitted"] == [staged.NO_KERMA_HDF5]
    responses = {r.ENDF_MT for r in kika.read(tmp_path / "x.h5").productions}
    assert 444 in responses and not responses & {301, 901}
    checks = {c["id"]: c["status"] for c in run.report_document().to_dict()["checks"]}
    assert checks["heating_fission"] == "warning" and "heating_sign" not in checks


def test_the_report_says_which_covariances_have_no_cross_section(heated_run, monkeypatch):
    from kika.endf import interval_covariance as I
    from kika.processing.covariances import Component, Stated, SumRule
    one = [Component(np.array([[0.01]]), np.array([1.0, 2.0]), np.array([1.0, 2.0]), True)]
    checks = lambda: {c["id"]: c for c in heated_run.report_document().to_dict()["checks"]}
    given = {mt: ([1.0, 2.0], [1.0, 1.0], 2) for mt in (2, 4)}
    sums = {4: [SumRule(1.0, 2.0, ((1.0, 2), (-1.0, 11)))]}
    for blocks, status in (({(2, 2): one, (851, 851): one}, "passed"), ({(2, 2): one, (11, 11): one}, "warning")):
        monkeypatch.setattr(I, "stated_and_tables", lambda *a: (Stated(blocks, members={851: [2]}, sums=sums), given.__getitem__, False))
        found = checks()["covariance_quantity"]
        assert (found["status"], found["stage"]) == (status, "read")
    assert "Defect of the evaluation" in found["result"] and [i.split(":")[0] for i in found["items"]] == ["MT4", "MT11"]
    assert found["items"][0].endswith("no cross section of MT11.")


def test_the_heating_stage_gives_the_displacements_on_mt444s_grid(heated_run):
    # Fe-56: NRT and arc-dpa (Nordlund's constants exist for iron), b*displacements;
    # at high energy NRT is 0.8 MT444/(2 E_d) and arc-dpa a fraction of it.
    shown = heated_run.displacements
    assert set(shown) == {0.0, 293.6}
    for T, tables in shown.items():
        assert set(tables) == {"nrt", "arc-dpa"}
        x, d = heated_run.heating[T][444]
        xn, nrt = tables["nrt"]
        _, arc = tables["arc-dpa"]
        assert np.array_equal(x, xn)
        high = x > 1e6
        np.testing.assert_allclose(nrt[high], 0.8 * d[high] / 80.0, rtol=1e-3)
        assert np.all(arc[high] < 0.5 * nrt[high]) and np.all(arc[high] > 0.25 * nrt[high])
    assert "displacements" in heated_run.stage("heating").summary


def test_the_pendf_carries_the_heating_in_every_material(heated_run, tmp_path):
    from kika._records import parse_number
    path = heated_run.write_pendf(tmp_path / "fe56.pendf")
    per_material, directory = [], []
    for line in Path(path).read_text().split("\n"):
        if line[70:75] == " 1451" and line[75:80].strip() == "1":
            per_material.append(set())
            directory.append(set())
        elif line[70:72] == " 3" and line[72:75].strip() not in ("", "0"):
            per_material[-1].add(int(line[72:75]))
        elif line[70:75] == " 1451" and line[:22].strip() == "" and line[22:33].strip() == "3":
            directory[-1].add(int(line[33:44]))
    assert len(per_material) == 2
    assert all({301, 444} <= mts for mts in per_material)
    assert all({301, 444} <= mts for mts in directory)
    assert heated_run.stages[-1].details["heating"] == [301, 444]


def test_a_kerma_past_1e10_reads_back_as_its_six_digit_fields(heated_run, tmp_path, monkeypatch):
    # U-235's 0 K MT301 is 5e12 eV*b at 1e-5 eV: a field with a two-digit
    # exponent keeps six digits, and the readback refused it at rtol 1e-6.
    from kika._records import round_to_endf_field
    x, h = heated_run.heating[0.0][301]
    big = h * (5.3e12 / np.max(np.abs(h))) * (1 + 1e-6 * np.cos(np.arange(len(h))))
    assert np.max(np.abs(round_to_endf_field(big) / big - 1)) > 1e-6   # what rtol 1e-6 refused
    tables = dict(heated_run._heating[0.0])
    tables[301] = (x, big)
    monkeypatch.setitem(heated_run._heating, 0.0, tables)
    heated_run.write_pendf(tmp_path / "big.pendf")      # raised ProcessingOutputError


@pytest.mark.slow
def test_a_heated_table_is_within_the_tolerance_it_states():
    """The 0 K source, the Doppler table and the thinning share the stated
    tolerance (kika.processing.tolerances): the table delivered at 1e-3 is within
    1e-3 of one processed at 1e-4 (source and thinning), five times tighter below
    0.4999 eV, for every reaction, with the broadening stopped at 10 eV."""
    from kika.endf.reconstruction import DEFAULT_MAX_POINTS
    from kika.processing.resonances import ReconstructionOptions
    from kika.processing.tolerances import thermalFactor

    T, reference = 293.6, 1.0e-4
    stated = process_endf(TAPE, ProcessingPlan(temperatures=(T,), urr=False, thnmax=10.0, workers=2))
    tight = process_endf(TAPE, ProcessingPlan(
        temperatures=(T,), urr=False, thnmax=10.0, workers=2, thinning=reference,
        reconstruction=ReconstructionOptions(rtol=reference, max_points=DEFAULT_MAX_POINTS)))
    for mt, (x, y) in tight.cross_sections(T).items():
        inside = (x <= 10.0) & (y > 0)
        x, y = x[inside], y[inside]
        error = np.abs(np.interp(x, *stated.cross_sections(T)[mt]) - y) / y
        assert np.all(error <= (stated.plan.thinning + reference) / thermalFactor(x)), mt


@pytest.mark.parametrize("heating", [None, False])
def test_the_files_carry_heating_unless_the_plan_says_no(heating, tmp_path, monkeypatch):
    """``heating=None`` (the default) puts KERMA in the ACE table; ``False`` leaves it out
    (heating numbers 0, said in ``omitted``) and does not compute it."""
    from kika.ace import read_ace
    import kika.processing.heating as H
    if heating is False:
        def refused(*args, **kwargs):
            raise AssertionError("heatingOf ran under heating=False")
        monkeypatch.setattr(H, "heatingOf", refused)
    result = process_endf(TAPE, ProcessingPlan(temperatures=(293.6,), heating=heating, workers=2))
    assert result.stage("heating").status == "skipped"
    [table] = result.write_ace(tmp_path)
    heat = np.asarray(read_ace(str(table)).esz_block.heating_numbers)
    omitted = result.stages[-1].details["omitted"]
    if heating is None:
        assert np.any(heat > 0)
        assert staged.NO_HEATING_ACE not in omitted
    else:
        assert not np.any(heat)
        assert staged.NO_HEATING_ACE in omitted
        result.write_hdf5(tmp_path / "fe56.h5")
        assert staged.NO_HEATING_HDF5 in result.stages[-1].details["omitted"]


def test_the_monte_carlo_outputs_omit_what_the_decoded_tape_keeps_aside(
        zr90_b81_tape, monkeypatch, tmp_path):
    """Processing and writers stubbed: each write stage's ``omitted`` names the decoded tape's loss."""
    import importlib
    from types import SimpleNamespace

    import kika
    import kika.ace.model_adapter as ace
    import kika.endf.process as process
    import kika.hdf5.processing as hp
    import kika.hdf5.writer as hdf5Writer
    from kika.endf import EndfProcessing
    from kika.nuclear_data.model import ConversionReport

    # The package re-exports a function under the module's name.
    aceWriter = importlib.import_module("kika.ace.writers.write_ace")
    work = kika.read(zr90_b81_tape, covariances=False)
    processed = SimpleNamespace(provenance=None)
    table = SimpleNamespace(header=SimpleNamespace(zaid="40090", extension=".02c"))
    monkeypatch.setattr(hp, "processSuite", lambda *args, **kwargs: processed)
    monkeypatch.setattr(process, "_neutrons_and_photons", lambda suite: suite)
    monkeypatch.setattr(hdf5Writer, "writeSuite", lambda *args, **kwargs: ConversionReport())
    monkeypatch.setattr(ace, "encodeAce", lambda *args, **kwargs: (table, None))
    monkeypatch.setattr(aceWriter, "write_ace_checked", lambda *args, **kwargs: None)
    run = EndfProcessing.__new__(EndfProcessing)
    run._processed, run._decoded, run._urr, run.stages = None, None, {}, []
    run._heated = run._broadened = {293.6: None}
    run.thnmax, run.plan = None, ProcessingPlan(heating=False)
    run.reconstruction = SimpleNamespace(context=None)
    run._full_suite = lambda *args, **kwargs: work
    run.write_hdf5(tmp_path / "Zr90.h5")
    run.write_ace(tmp_path / "ace", xsdir=False)
    loss = "MF3/MT651: QM -6128816 eV; QI plus Y89_e1's energy gives -6128786 eV"
    stages = {s.details["format"]: s for s in run.stages if s.stage == "write"}
    for fmt, written in (("hdf5", "the HDF5 library"), ("ace", "the ACE tables")):
        assert stages[fmt].status == "done"
        assert (f"not in {written}, kept only in the suite's ENDF provenance to write the tape "
                f"back: {loss}") in stages[fmt].details["omitted"]


@pytest.mark.skipif(not C11.exists(), reason="JENDL-5 C-11 not on this machine")
def test_a_tape_without_the_file_6_its_lr_names_is_refused(tmp_path):
    from kika.processing.resonances import UnsupportedResonanceError
    lines = C11.read_bytes().splitlines(keepends=True)
    tape = tmp_path / "c11.endf"
    tape.write_bytes(b"".join(line for line in lines if line[70:75] != b" 6610"))
    plan = ProcessingPlan(temperatures=(), urr=False, workers=1)
    assert process_endf(C11, plan).stage("reconstruct").status == "done"
    with pytest.raises(UnsupportedResonanceError, match="^MT610: .*LR = 1") as refused:
        process_endf(tape, plan)
    assert refused.value.category == "incomplete-reactions"


def test_a_distribution_that_cannot_be_tabulated_is_the_evaluations_fault(monkeypatch):
    from kika.hdf5 import processing as hp
    from kika.hdf5.exceptions import HDF5FormatError

    def refused(*args, **kwargs):
        raise HDF5FormatError("MT2 n: AngularTwoBody not tabulated (the density integrates to zero)")

    monkeypatch.setattr(hp, "_tabulatedProduct", refused)
    run = process_endf(TAPE, ProcessingPlan(temperatures=(293.6,), heating=True, workers=1))
    stage = run.stage("heating")
    assert (stage.status, stage.category) == ("rejected", "heating-distribution")
    assert "integrates to zero" in stage.summary and "internal error" not in stage.summary
