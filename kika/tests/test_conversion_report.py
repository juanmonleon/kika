"""kika.convert and its report: both stages kept apart, every entry in exactly one group."""
from __future__ import annotations

import re
import os
from pathlib import Path

import numpy as np
import pytest

import kika
from kika._convert import _name, _readWithoutCovariances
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
    decay = Path(kika.__file__).parent / "endf" / "tests" / "data" / "dec-026_Fe_056.endf"
    entry, = kika.convert([decay], tmp_path / "g4", format="g4ndl").files
    assert entry["status"] == "failed" and entry["error"].startswith("not written: ValueError: a decay evaluation")
    assert entry["reconstruction"] is None
    assert entry["stages"]["read"] is not None and entry["stages"]["write"] is None


def test_nothing_is_written_over_without_replace(tmp_path):
    out = tmp_path / "out"
    first, = kika.convert([H1], out, format="gnds").files
    path = Path(first["target"]["path"])
    path.write_text("mine")
    entry, = kika.convert([H1], out, format="gnds").files
    assert entry["status"] == "failed" and "already holds" in entry["error"] and path.read_text() == "mine"
    with pytest.raises(FileExistsError):
        kika.convert(H1, path)
    assert kika.convert([H1], out, format="gnds", replace=True).files[0]["error"] is None
    assert path.read_text() != "mine"


def test_a_file_being_converted_is_never_written_over(tmp_path):
    source = tmp_path / "h1.endf"
    source.write_bytes(H1.read_bytes())
    entry, = kika.convert([source], tmp_path, format="endf", replace=True).files
    assert "one of the files being converted" in entry["error"] and source.read_bytes() == H1.read_bytes()


@pytest.mark.parametrize("fmt", ["gnds", "g4ndl"])
def test_two_sources_of_one_output_are_not_both_converted(tmp_path, fmt):
    sources = []
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        sources.append(tmp_path / folder / "h1.endf")
        sources[-1].write_bytes(H1.read_bytes())
    first, second = kika.convert(sources, tmp_path / "out", format=fmt, replace=True).files
    assert first["error"] is None
    assert "this run wrote" in second["error"] and str(sources[0]) in second["error"]


def _ownFiles(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


def _copies(tmp_path, *names):
    out = []
    for name in names:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(H1.read_bytes())
        out.append(tmp_path / name)
    return out


@pytest.mark.parametrize("fmt", ["gnds", "g4ndl"])
def test_the_result_does_not_depend_on_the_workers(tmp_path, fmt):
    data = Path(kika.__file__).parent
    sources = _copies(tmp_path, "a/h1.endf", "b/h1.endf") + [
        tmp_path / "nothing.endf", data / "endf" / "tests" / "data" / "dec-026_Fe_056.endf"]
    reports = [kika.convert(sources, tmp_path / f"out{n}", format=fmt, workers=n) for n in (1, 3)]
    serial, parallel = ([(f["source"]["name"], f["status"], f["stages"], f["material"],
                          f["target"]["files"], f["target"]["bytes"]) for f in r.files] for r in reports)
    assert serial == parallel
    assert _ownFiles(tmp_path / "out1") == _ownFiles(tmp_path / "out3")
    assert [f["error"] is None for f in reports[1].files][:3] == [True, False, False]
    assert "this run wrote" in reports[1].files[1]["error"]


def test_a_run_tells_each_file_and_stops_between_them(tmp_path):
    sources = _copies(tmp_path, "a.endf", "b.endf", "c.endf")
    seen = []
    report = kika.convert(sources, tmp_path / "out", format="gnds", should_stop=lambda: len(seen) == 2,
                          on_result=lambda done, total, entry: seen.append((done, total, entry["source"]["name"])))
    assert seen == [(1, 3, "a.endf"), (2, 3, "b.endf")]
    assert len(report.files) == 2 and report.to_dict()["planned"] == 3
    assert "1 of 3 files not started" in report.to_html() and "1 of 3 files not started" in report.to_text()


def test_a_worker_process_that_ends_costs_its_files_and_not_the_run(tmp_path, monkeypatch):
    from concurrent.futures import ProcessPoolExecutor
    from kika import _convert
    submit = ProcessPoolExecutor.submit
    monkeypatch.setattr(ProcessPoolExecutor, "submit", lambda pool, task, job, group: (
        submit(pool, os._exit, 1) if group == [0] else submit(pool, task, job, group)))
    monkeypatch.setattr(_convert, "_workers", lambda workers, groups: 1 if groups == 1 else 2)
    sources = _copies(tmp_path, *(f"{name}.endf" for name in "abcd"))
    files = kika.convert(sources, tmp_path / "out", format="gnds").files
    assert "a worker process ended" in files[0]["error"]
    assert [f["source"]["name"] for f in files] == [s.name for s in sources]
    # Which file the other worker holds at that moment depends on how fast each one starts.
    assert sum(f["error"] is not None for f in files) <= 2


def test_the_entry_says_what_was_written(tmp_path):
    entry, = kika.convert([H1], tmp_path, format="g4ndl").files
    written = [p for p in tmp_path.rglob("1_1_Hydrogen*")]
    assert entry["target"]["files"] == len(written) > 0
    assert entry["target"]["bytes"] == sum(p.stat().st_size for p in written)
    assert Path(entry["target"]["output"]).name == "1_1_Hydrogen" and entry["seconds"] > 0


def test_the_plan_tells_from_the_headers_what_a_conversion_would_refuse(tmp_path):
    data = Path(kika.__file__).parent / "endf" / "tests" / "data"
    warm = _above_zero_kelvin(tmp_path)
    gnds = tmp_path / "h1.gnds.xml"
    kika.convert(H1, gnds)
    text = tmp_path / "notes.txt"
    text.write_text("nothing nuclear")
    plan = kika.conversion_plan([H1, gnds, warm, data / "dec-026_Fe_056.endf", text], "g4ndl")
    assert [p["output"] for p in plan] == ["1_1_Hydrogen", "1_1_Hydrogen", None, None, None]
    assert [p["refused"] and p["refused"][:20] for p in plan] == [
        None, None, "it is at 293.6 K, an"[:20], "not an incident-neut", "not an evaluation or"]
    assert [p["refused"] for p in kika.conversion_plan([H1, gnds], "endf")] == ["already ENDF-6", None]
    assert kika.conversion_plan([H1], "gnds")[0]["output"] == "micro_h1_b81_clean.gnds.xml"


def test_a_write_that_fails_leaves_the_isotope_as_it_was(tmp_path, monkeypatch):
    import kika.g4ndl.capture
    out = tmp_path / "lib"
    kika.convert([H1], out, format="g4ndl")
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}

    def fails(*args, **kwargs):
        raise RuntimeError("disk full")
    monkeypatch.setattr(kika.g4ndl.capture, "writeCapture", fails)
    for folder, expected in ((out, before), (tmp_path / "empty", {})):
        entry, = kika.convert([H1], folder, format="g4ndl", compressed=True, replace=True).files
        assert "disk full" in entry["error"]
        assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == expected


def test_negative_cross_sections_go_to_g4ndl_as_zero(tmp_path):
    report = kika.convert([_tape("endfb81", "n-026_Fe_054.endf")], tmp_path, format="g4ndl")
    entry, = report.files
    assert entry["error"] is None
    assert any(m.startswith("MT2: 99 negative cross-section") for m in entry["stages"]["write"]["changed"])


@pytest.mark.parametrize("name, stem", [("n-026_Fe_056.endf.gnds.xml", "n-026_Fe_056"),
                                        ("n_17-Cl-035g.jeff", "n_17-Cl-035g"), (".endf", ".endf")])
def test_the_output_is_named_without_the_source_format(name, stem):
    assert _name(Path(name), "endf") == stem + ".endf"


def test_a_thermal_law_says_how_it_goes_to_g4ndl(tmp_path):
    path = (nuclear_data("tsl") or Path("missing")) / "endfb80" / "tsl-Be-metal.endf"
    if not path.is_file():
        pytest.skip(f"needs {path}")
    entry, = kika.convert([path], tmp_path, format="g4ndl").files
    assert "kika.process(path).write(directory, format)" in entry["error"]


def _above_zero_kelvin(tmp_path) -> Path:
    """The H-1 micro tape with TEMP = 293.6 K in its fourth MF1/451 control record."""
    lines = H1.read_bytes().decode("ascii").splitlines(True)
    at = [i for i, line in enumerate(lines) if line[70:75] == " 1451"][3]
    lines[at] = " 2.936000+2" + lines[at][11:]
    out = tmp_path / "warm.endf"
    out.write_bytes("".join(lines).encode("ascii"))
    return out


def test_an_evaluation_above_zero_kelvin_is_a_row_with_its_reason(tmp_path):
    report = kika.convert([_above_zero_kelvin(tmp_path)], tmp_path / "g4", format="g4ndl")
    entry, = report.files
    assert entry["status"] == "failed" and entry["reconstruction"] is None
    assert entry["error"] == ("not reconstructed at 0 K: ValueError: the evaluation is at 293.6 K, and "
                              "G4NDL holds cross sections at 0 K")
    assert entry["stages"]["read"] is not None and entry["stages"]["write"] is None
    assert not (tmp_path / "g4").exists()


def test_an_evaluation_is_reconstructed_at_zero_kelvin_before_g4ndl(tmp_path):
    report = kika.convert(H1, tmp_path / "g4", format="g4ndl")
    report = ConversionRunReport(report.to_dict() | {"files": report.files * 2})
    entry = report.files[1]
    assert entry["error"] is None and (tmp_path / "g4" / "Elastic").is_dir()
    zeroKelvin = entry["reconstruction"]
    assert zeroKelvin["by"] == "kika" and zeroKelvin["report"]["schema"] == "kika-reconstruction-report/1"
    assert [c["id"] for c in zeroKelvin["checks"]] == [
        c["id"] for c in zeroKelvin["report"]["checks"] if c["id"] not in ("pendf", "conversion")]
    page, text = report.to_html(), report.to_text()
    assert "Tables reproduce the reference cross sections" in page and "Cross sections at 0 K" in text
    ids = re.findall(r' id="([^"]+)"', page)
    assert len(ids) == len(set(ids)), "every anchor is one place, whatever the number of files"
    assert set(re.findall(r'href="#([^"]+)"', page)) <= set(ids)


def test_the_gnds_and_endf_routes_write_the_same_g4ndl(tmp_path):
    kika.convert(H1, tmp_path / "h1.gnds.xml", format="gnds")
    kika.convert(H1, tmp_path / "endf", format="g4ndl")
    report = kika.convert(tmp_path / "h1.gnds.xml", tmp_path / "gnds", format="g4ndl")
    assert report.files[0]["reconstruction"]["by"] == "kika"
    written = [{p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
               for root in (tmp_path / "endf", tmp_path / "gnds")]
    assert written[0] and written[0] == written[1]


def test_zero_kelvin_cross_sections_of_the_file_are_written_as_they_are(tmp_path):
    from kika.endf.process import _add_zero_kelvin_forms
    from kika.endf.reconstruction import reconstruct_endf
    suite = kika.read(H1)
    _add_zero_kelvin_forms(reconstruct_endf(H1), suite)
    kika.write(suite, tmp_path / "recon.gnds.xml", format="gnds")
    report = kika.convert(tmp_path / "recon.gnds.xml", tmp_path / "g4", format="g4ndl")
    zeroKelvin = report.files[0]["reconstruction"]
    assert zeroKelvin["by"] == "file" and "style recon" in report.to_text()
    redone = kika.convert(tmp_path / "recon.gnds.xml", tmp_path / "redone", format="g4ndl",
                          redoReconstruction=True).files[0]["reconstruction"]
    assert redone["by"] == "kika" and redone["style"] == "recon" and redone["checks"]
    assert "They replace the 0 K cross sections the file held" in redone["summary"]


def test_redoing_the_reconstruction_replaces_what_the_file_holds(tmp_path):
    from kika._convert import _zeroKelvin
    from kika.endf.process import _add_zero_kelvin_forms
    from kika.endf.reconstruction import reconstruct_endf
    suite = kika.read(H1)
    _add_zero_kelvin_forms(reconstruct_endf(H1), suite)
    form = suite.reactions[2].crossSection["recon"]
    kikas = form.ys.copy()
    form.ys = kikas * 2
    _zeroKelvin(suite, H1, False)
    assert (suite.reactions[2].crossSection["recon"].ys == kikas * 2).all()
    _zeroKelvin(suite, H1, True)
    assert (suite.reactions[2].crossSection["recon"].ys == kikas).all()


def test_redoing_the_reconstruction_is_only_for_g4ndl(tmp_path):
    with pytest.raises(ValueError, match="g4ndl"):
        kika.convert(H1, tmp_path / "a.gnds.xml", format="gnds", redoReconstruction=True)


@pytest.mark.parametrize("fmt, named, options", [("g4ndl", "G4NDL", {}),
                                                 ("hdf5", "OpenMC HDF5", {"temperatures": [293.6]})])
def test_a_format_without_covariances_notes_those_of_the_source(tmp_path, fmt, named, options):
    entry, = kika.convert(_tape("endfb81", "n-001_H_001.endf"), tmp_path / "out", format=fmt, **options).files
    assert entry["stages"]["write"]["notes"][-1] == (
        f"the source has covariances (MF33); {named} files do not hold any, so they are not included")
    assert not entry["stages"]["read"]["lost"] and entry["status"] == "note"


def test_a_covariance_that_cannot_be_read_is_no_loss_for_a_format_without_them():
    suite, covariances = _readWithoutCovariances(_tape("jeff40", "n_28-Ni-059g.jeff"), None)
    assert "MF33" in covariances
    assert not [m for m in suite.report.losses if m.startswith("MF33/")]


def test_unread_covariances_leave_no_redirect_in_the_report():
    source = Path(kika.__file__).parent / "endf" / "tests" / "data" / "micro_nb93_b81_mf40.endf"
    suite, covariances = _readWithoutCovariances(source, None)
    assert covariances == ["MF40"]
    assert not any("decodeCovarianceSuite" in entry for entry in suite.report.unsupported)


def _photonsOf(root, channel, mt, stem):
    from kika.g4ndl.inelastic_parse import parse_inelastic_fs
    from kika.g4ndl.tokens import TokenStream
    record = parse_inelastic_fs(TokenStream((root / "Inelastic" / channel / stem).read_text()), channel)
    return next(s.body for s in record.sections if (s.sfType, s.dataType) == (mt, 13))


def test_photons_stated_for_a_sum_go_to_g4ndl_and_the_rest_are_reported_lost(tmp_path):
    path = _tape("endfb81", "n-007_N_014.endf")
    entry, = kika.convert([path], tmp_path, format="g4ndl").files
    mf13 = kika.read_endf(str(path)).mf[13].mt
    energies = np.array([8e6, 1.4e7])
    for channel, mt in (("F01", 4), ("F23", 103), ("F27", 107)):
        body = _photonsOf(tmp_path, channel, mt, "7_14_Nitrogen")
        assert len(body.partials) == mf13[mt].num_photons
        got = sum(np.interp(energies, p.sigma.x, p.sigma.y) for p in body.partials)
        total = mf13[mt].total
        assert got == pytest.approx(np.interp(energies, total.x, total.y), rel=1e-5)
    lost = entry["stages"]["write"]["lost"]
    assert [m.split(":")[0] for m in lost] == ["MT28", "MT32"]


@pytest.mark.parametrize("name, stem", [("n-094_Pu_243.endf", "94_243_Plutonium"),
                                        ("n-092_U_240.endf", "92_240_Uranium")])  # MT18 is a sum
def test_the_photons_of_fission_go_to_g4ndl(tmp_path, name, stem):
    from kika.g4ndl.fission import parse_fission_fs
    from kika.g4ndl.tokens import TokenStream
    path = _tape("endfb81", name)
    entry, = kika.convert([path], tmp_path, format="g4ndl").files
    record = parse_fission_fs(TokenStream((tmp_path / "Fission" / "FS" / stem).read_text()))
    bodies = {s.dataType: s.body for s in record.sections if s.infoType == 1}
    assert {12, 14, 15} <= set(bodies)
    section = kika.read_endf(str(path)).mf[12].mt[18]
    total = section.total or section.photons[0]
    energies = np.array([1.0, 1e5, 1e6])
    got = sum(np.interp(energies, line.yield_.x, line.yield_.y) for line in bodies[12].lines)
    assert got == pytest.approx(np.interp(energies, total.x, total.y), rel=1e-6)
    assert not any("MT18" in m for m in entry["stages"]["write"]["lost"])


def test_an_lr_gnds_has_no_node_for_is_lost_to_gnds_and_stated_by_g4ndl(tmp_path):
    tapes = {"LR=40": _tape("endfb81", "n-005_B_010.endf"), "LR=1,": _tape("jendl5", "n_006-C-013.dat")}
    for lr, path in tapes.items():
        for fmt, group in (("gnds", "lost"), ("g4ndl", "routine")):
            entry, = kika.convert([path], tmp_path / fmt, format=fmt).files
            assert [g for g, messages in entry["stages"]["read"].items()
                    if any(lr in m for m in messages)] == [group], (lr, fmt)

    from kika.g4ndl.inelastic_parse import parse_inelastic_fs
    from kika.g4ndl.tokens import TokenStream
    text = (tmp_path / "g4ndl" / "Inelastic" / "F23" / "5_10_Boron").read_text()
    body = next(s.body for s in parse_inelastic_fs(TokenStream(text), "F23").sections
                if (s.sfType, s.dataType) == (604, 3))
    assert body.LR == 40


def test_the_level_scheme_geant4_also_reads_is_named_while_it_is_not_there(tmp_path):
    path = _tape("endfb81", "n-005_B_010.endf")
    def named():
        entry, = kika.convert([path], tmp_path, format="g4ndl", replace=True).files
        return any(m.startswith("Inelastic/Gammas/z5.a10") for m in entry["stages"]["write"]["notes"])
    assert named()
    (tmp_path / "Inelastic" / "Gammas").mkdir()
    (tmp_path / "Inelastic" / "Gammas" / "z5.a10").write_text("0 0 0")
    assert not named()


def test_a_reaction_without_a_geant4_channel_is_reported_lost(tmp_path):
    entry, = kika.convert([_tape("jendl5", "n_013-Al-026.dat")], tmp_path, format="g4ndl").files
    assert any(m.startswith("MT155: Geant4 has no channel") for m in entry["stages"]["write"]["lost"])


def test_the_background_of_a_gnds_file_is_not_written_as_its_cross_section(tmp_path):
    from kika.g4ndl.encode import writeSuite
    from kika.g4ndl.exceptions import G4NDLUnsupportedError
    path = (nuclear_data("gnds") or Path("missing")) / "endfb81" / "n-013_Al_026m1.endf.gnds.xml"
    if not path.is_file():
        pytest.skip(f"needs {path}")
    suite = kika.read(path)
    with pytest.raises(G4NDLUnsupportedError, match="only the background"):
        writeSuite(suite, tmp_path, processes=["elastic"], crossSectionLabel="eval")


def test_a_failed_reconstruction_check_is_a_warning():
    from kika.conversion_report import FAIL, _status
    entry = dict(error=None, stages={}, reconstruction=dict(checks=[dict(id="x", status=FAIL)]))
    assert _status(entry) == "warning"


@pytest.mark.parametrize("library, name", [("jeff40", "n_28-Ni-059g.jeff"), ("endfb81", "n-026_Fe_056.endf")])
def test_a_real_tape_goes_to_g4ndl(tmp_path, library, name):
    """Ni-59: a covariance that cannot be read. Fe-56: covariances that add a sum MF3 lacks."""
    entry, = kika.convert(_tape(library, name), tmp_path, format="g4ndl").files
    assert entry["reconstruction"]["by"] == "kika" and entry["stages"]["write"]["lost"] == []
    assert not any(c["status"] == "failed" for c in entry["reconstruction"]["checks"])


def test_a_reconstruction_warning_is_not_lost_data():
    report = dict(checks=[dict(id="negatives", title="No negative cross sections", status="warning",
                               result="3 negative values", items=["MT2"])],
                  summary=dict(total_time_s=1.0), resonance_ranges=[], points=dict(stored=10))
    built = ConversionRunReport.build([ConversionRecord(
        source="a.endf", target="lib", format="g4ndl", sourceFormat="endf", read=ConversionReport(),
        write=ConversionReport(), reconstruction=dict(by="kika", report=report))])
    assert built.status == "note"
    assert "Reconstructed at 0 K: 1 check, 1 warning." in built.to_text()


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


@pytest.mark.parametrize("name", ["dec-055_Cs_137", "nfy-096_Cm_242", "sfy-100_Fm_254"])
def test_a_decay_or_yield_tape_goes_to_gnds_and_back(tmp_path, name):
    tape = H1.parents[1] / f"{name}.endf"
    to_gnds, = kika.convert([tape], tmp_path / "gnds", format="gnds").files
    assert to_gnds["error"] is None
    gnds = tmp_path / "gnds" / f"{name}.gnds.xml"
    assert to_gnds["target"]["output"] == str(gnds) and gnds.is_file()
    back, = kika.convert([gnds], tmp_path / "endf", format="endf").files
    assert back["error"] is None and (tmp_path / "endf" / f"{name}.endf").is_file()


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
