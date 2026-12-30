"""ACE, HDF5 and G4NDL from a PENDF and the evaluation it was made from."""
from pathlib import Path

import numpy as np
import pytest

import kika
from kika._process import ProcessingRouteError
from kika.endf import ProcessingPlan, process_endf, process_pendf
from kika.endf.from_pendf import pendf_temperatures
from kika.endf.read_endf import read_endf

DATA = Path(__file__).parent / "data"
FE56 = DATA / "micro_fe56_structural.endf"
H1 = DATA / "data_checks" / "micro_h1_b81_clean.endf"


@pytest.fixture(scope="module")
def fe56(tmp_path_factory):
    """Fe-56 processed from its evaluation, with its PENDF at 0 K and 293.6 K."""
    out = tmp_path_factory.mktemp("fe56")
    run = process_endf(FE56, ProcessingPlan(temperatures=(293.6,), workers=2))
    run.write_pendf(out / "both.pendf")
    run.write_pendf(out / "hot.pendf", temperatures=[293.6])
    run.write_pendf(out / "cold.pendf", temperatures=[0])
    return run, out


@pytest.fixture(scope="module")
def h1(tmp_path_factory):
    out = tmp_path_factory.mktemp("h1") / "H1.pendf"
    process_endf(H1, ProcessingPlan(temperatures=(), workers=1)).write_pendf(out)
    return out


def _on_nodes(table, reference):
    x, y = reference
    inner = (x > table[0][0]) & (x < table[0][-1])
    return np.interp(x[inner], *table), y[inner]


def test_a_temperature_of_the_pendf_is_taken_as_the_tape_states_it(fe56):
    _, out = fe56
    run = process_pendf(out / "both.pendf", FE56, ProcessingPlan(temperatures=(293.6,), workers=1))
    stage = run.stage("broaden")
    assert stage.details["given"] == [293.6] and "taken from the PENDF" in stage.summary
    materials = (out / "hot.pendf")
    tape = read_endf(str(materials), mf_numbers=[3])
    for mt in (2, 102):
        section = tape.mf[3].mt[mt]
        e, s = np.asarray(section.energies), np.asarray(section.cross_sections)
        single = np.flatnonzero((np.diff(e, prepend=0) > 1e-9 * e) & (np.diff(e, append=np.inf) > 1e-9 * e))
        got = np.interp(e[single], *run.cross_sections(293.6)[mt])
        np.testing.assert_allclose(got, s[single], rtol=1e-9, atol=1e-12)


def test_the_ace_table_is_that_of_the_evaluation(fe56, tmp_path):
    whole, out = fe56
    run = kika.process(out / "hot.pendf", evaluation=FE56, workers=2)
    assert run.temperatures == (293.6,) and run.formats == ("ace", "hdf5", "gnds")
    assert run.pendf.zeroKelvin is False and run.pendf.notes == []
    ace, h5 = run.write(tmp_path / "pendf", ["ace", "hdf5"])
    reference, = whole.write_ace(tmp_path / "endf")
    a, b = kika.read(ace), kika.read(reference)
    assert {r.ENDF_MT for r in a.reactions} == {r.ENDF_MT for r in b.reactions}
    for mt in (2, 102):
        forms = [next(iter(next(r for r in s.reactions if r.ENDF_MT == mt).crossSection.forms.values())) for s in (a, b)]
        got, expected = _on_nodes(*[(np.asarray(f.xs), np.asarray(f.ys)) for f in forms])
        assert np.max(np.abs(got - expected)) < 3e-3 * np.max(expected)
    assert h5.is_file()
    data = run.report_document().to_dict()
    assert any(c["topic"] == "Source of the data" for c in data["choices"])
    assert {c["id"]: c["status"] for c in data["checks"]}["pendf_source"] == "passed"
    assert "doppler" not in {c["id"] for c in data["checks"]}


def test_another_temperature_is_broadened_from_0_K_and_refused_without_it(fe56):
    whole, out = fe56
    run = process_pendf(out / "cold.pendf", FE56, ProcessingPlan(temperatures=(293.6,), workers=2))
    assert run.reconstruction.pendf and run.stage("broaden").details["given"] == []
    got, expected = _on_nodes(run.cross_sections(293.6)[102], whole.cross_sections(293.6)[102])
    np.testing.assert_allclose(got, expected, rtol=5e-3, atol=1e-9)
    assert "0 K cross sections from cold.pendf" in run.report_document().to_text().replace("\n   ", " ").replace("  ", " ")
    with pytest.raises(ValueError, match="neither 600 K nor the 0 K"):
        process_pendf(out / "hot.pendf", FE56, ProcessingPlan(temperatures=(600,)))


def test_a_pendf_that_is_not_the_evaluations_is_refused_or_said(fe56, h1, tmp_path):
    with pytest.raises(ProcessingRouteError, match="is a PENDF"):
        kika.process(h1)
    with pytest.raises(ProcessingRouteError, match="is for a PENDF"):
        kika.process(H1, evaluation=H1)
    with pytest.raises(ProcessingRouteError, match="is of H1 and"):
        kika.process(h1, evaluation=FE56)
    with pytest.raises(ProcessingRouteError, match="no evaluation of H1"):
        kika.process(h1, evaluation=[FE56, FE56])
    # The elastic of H-1 multiplied by 1.1: a perturbed PENDF goes on, and the report says it.
    from kika._records import format_endf_number, parse_number
    lines = h1.read_text().splitlines()
    rows = [i for i, l in enumerate(lines) if l[70:75] == " 3  2"][3:]
    for i in rows:
        for k in (1, 3, 5):
            field = lines[i][11 * k:11 * (k + 1)]
            if field.strip():
                lines[i] = lines[i][:11 * k] + format_endf_number(1.1 * parse_number(field)) + lines[i][11 * (k + 1):]
    perturbed = tmp_path / "perturbed.pendf"
    perturbed.write_text("\n".join(lines) + "\n")
    run = process_pendf(perturbed, H1, ProcessingPlan(temperatures=(), workers=1))
    assert "MT2 +10 %" in run.pendf.notes[0]


def test_a_pendf_at_0_K_goes_to_g4ndl_with_its_evaluation(h1, tmp_path):
    kika.convert(H1, tmp_path / "endf", format="g4ndl")
    folder = tmp_path / "evaluations"
    folder.mkdir()
    (folder / H1.name).write_bytes(H1.read_bytes())
    plan, = kika.conversion_plan([h1], "g4ndl", evaluation=folder)
    assert plan["refused"] is None and plan["temperatures"] == [0.0]
    assert Path(plan["evaluation"]).name == H1.name and plan["evaluationRefused"] is None
    assert kika.conversion_plan([h1], "ace")[0]["evaluationRefused"]
    report = kika.convert([h1], tmp_path / "pendf", format="g4ndl", evaluation=folder)
    entry, = report.files
    assert entry["error"] is None and entry["source"]["format"] == "pendf"
    assert "0 K cross sections are those of the PENDF" in report.to_text()
    a, b = (kika.read(tmp_path / d, format="g4ndl", target="H1") for d in ("pendf", "endf"))
    for r, s in zip(a.reactions, b.reactions):
        f, g = (next(iter(q.crossSection.forms.values())) for q in (r, s))
        got, expected = _on_nodes((np.asarray(f.xs), np.asarray(f.ys)), (np.asarray(g.xs), np.asarray(g.ys)))
        np.testing.assert_allclose(got, expected, rtol=3e-3)
    entry, = kika.convert([h1], tmp_path / "none", format="g4ndl").files
    assert "pass the evaluation" in entry["error"]


def test_a_heated_pendf_does_not_go_to_g4ndl(fe56):
    _, out = fe56
    plan, = kika.conversion_plan([out / "hot.pendf"], "g4ndl", evaluation=FE56)
    assert "it is at 293.6 K" in plan["refused"]
    assert pendf_temperatures(out / "both.pendf") == [0.0, 293.6]


def test_the_evaluation_can_be_gnds(h1, tmp_path):
    kika.convert(H1, tmp_path / "h1.gnds.xml")
    run = kika.process(h1, evaluation=tmp_path / "h1.gnds.xml", temperatures=[293.6], workers=1)
    table, = run.write(tmp_path / "ace", "ace")
    assert table.is_file()
