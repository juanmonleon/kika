"""kika.convert and its report: both stages kept apart, every entry in exactly one group."""
from __future__ import annotations

from pathlib import Path

import pytest

import kika
from kika._nuclear_data import nuclear_data
from kika.conversion_report import GROUPS, ConversionRecord, ConversionRunReport, stage
from kika.nuclear_data.model import ConversionReport

H1 = Path(kika.__file__).parent / "endf" / "tests" / "data" / "data_checks" / "micro_h1_b81_clean.endf"


def _tape(library, name):
    path = (nuclear_data("endf") or Path("missing")) / library / name
    if not path.is_file():
        pytest.skip(f"needs {path}")
    return path


def _entries(report: ConversionReport) -> int:
    return len(report.losses) + len(report.unsupported) + len(report.approximations) + len(report.warnings)


def test_a_routine_entry_is_grouped_apart_and_an_unmarked_one_is_not():
    report = ConversionReport()
    report.lost("the tape identification record was written with kika's own label", routine=True)
    report.lost("MF33/MT42 is on the tape and could not be read")
    report.approximated("a step in the energy is opened", routine=True)
    report.approximated("linearised to 1e-4")
    report.unsupportedNode("GNDS BreitWigner has no native competitive descriptor")
    report.warn("RM L0: ENDF states no target parity")
    grouped = stage(report)
    assert grouped["lost"] == ["MF33/MT42 is on the tape and could not be read",
                               "GNDS BreitWigner has no native competitive descriptor"]
    assert grouped["changed"] == ["linearised to 1e-4"]
    assert grouped["notes"] == ["RM L0: ENDF states no target parity"]
    assert len(grouped["routine"]) == 2
    assert report.losses[0].startswith("the tape identification")


def test_extend_keeps_what_is_routine():
    one, two = ConversionReport(), ConversionReport()
    two.warn("written as FUDGE writes it", routine=True)
    one.extend(two)
    assert one.routine == ["written as FUDGE writes it"]


def test_a_micro_tape_converts_and_every_entry_is_in_one_group(tmp_path):
    report = kika.convert(H1, tmp_path / "h1.gnds.xml", format="gnds")
    assert (tmp_path / "h1.gnds.xml").is_file()
    entry, = report.files
    assert entry["source"]["format"] == "endf" and entry["error"] is None
    suite = kika.read(H1)
    written = kika.write(suite, tmp_path / "again.gnds.xml", format="gnds")
    for key, source in (("read", suite.report), ("write", written)):
        assert sum(len(entry["stages"][key][g]) for g, _ in GROUPS) == _entries(source)
    page = report.to_html()
    assert page.startswith("<!doctype html>") and "H-1 to GNDS" in page
    assert "**" not in page


def test_a_single_file_that_cannot_be_converted_raises(tmp_path):
    with pytest.raises(Exception):
        kika.convert(tmp_path / "nothing.endf", tmp_path / "out.gnds.xml")


def test_a_batch_goes_on_past_a_file_it_cannot_read(tmp_path):
    report = kika.convert([tmp_path / "nothing.endf", H1], tmp_path / "out", format="gnds")
    missing, h1 = report.files
    assert missing["status"] == "failed" and missing["error"].startswith("could not be read")
    assert missing["target"]["path"] is None
    assert h1["error"] is None and Path(h1["target"]["path"]).name == "micro_h1_b81_clean.gnds.xml"
    assert report.status == "failed"
    assert "not written" in report.to_html() and "nothing written" in report.to_text()


def test_a_refused_write_is_a_row_with_its_reason(tmp_path):
    report = kika.convert([H1], tmp_path / "g4", format="g4ndl")
    entry, = report.files
    assert entry["status"] == "failed" and entry["error"].startswith("not written: G4NDLUnsupportedError")
    assert entry["stages"]["read"] is not None and entry["stages"]["write"] is None


@pytest.mark.parametrize("library, name, lostWhen", [
    ("jeff40", "n_28-Ni-059g.jeff", {"read", "write"}),
    ("jeff40", "n_17-Cl-035g.jeff", {"read"}),
    ("endfb81", "n-094_Pu_242.endf", set())])
def test_a_real_tape_reports_each_stage_whole(tmp_path, library, name, lostWhen):
    source = _tape(library, name)
    suite = kika.read(source)
    written = kika.write(suite, tmp_path / "a.gnds.xml", format="gnds")
    report = ConversionRunReport.build([ConversionRecord(
        source=str(source), target=str(tmp_path / "a.gnds.xml"), format="gnds", sourceFormat="endf",
        read=suite.report, write=written)])
    entry, = report.files
    for key, original in (("read", suite.report), ("write", written)):
        grouped = entry["stages"][key]
        assert sum(len(grouped[g]) for g, _ in GROUPS) == _entries(original)
        assert sorted(m for g, _ in GROUPS for m in grouped[g]) == sorted(
            original.losses + original.unsupported + original.approximations + original.warnings)
    assert {key for key, s in entry["stages"].items() if s["lost"]} == lostWhen
    assert entry["status"] == ("warning" if lostWhen else "note")


def test_a_record_built_by_hand_renders(tmp_path):
    read = ConversionReport()
    read.lost("MF33/MT42 is on the tape and could not be read")
    report = ConversionRunReport.build([
        ConversionRecord(source=str(H1), target=str(tmp_path / "a.xml"), format="gnds", sourceFormat="endf",
                         read=read, write=ConversionReport(), material={"target": "H1", "mat": 125})])
    assert report.status == "warning"
    text = report.to_text()
    assert "MF33/MT42" in text and "Writing GNDS" in text
    assert report.save(tmp_path / "r.json").read_text(encoding="utf-8").startswith("{")
