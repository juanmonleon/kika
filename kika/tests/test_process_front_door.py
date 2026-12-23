"""``kika.process``: one door for every evaluation kika processes, and the ``kika`` command."""
from pathlib import Path

import pytest

import kika
from kika._process import NSUB_ROUTES, ProcessingRouteError, endf_header

DATA = Path(__file__).resolve().parents[1] / "endf/tests/data"
NEUTRON = DATA / "micro_fe56_structural.endf"
PHOTOATOMIC = DATA / "b81_h_photoatomic.endf"


def test_the_header_says_what_the_tape_is():
    head = endf_header(NEUTRON)
    assert head["nsub"] == 10 and head["materials"] == 1 and head["mat"] == 2631
    assert NSUB_ROUTES[head["nsub"]] == "neutron"
    assert endf_header(PHOTOATOMIC)["nsub"] == 3
    assert endf_header(DATA / "b81_h_relaxation.endf")["nsub"] == 6
    assert endf_header(DATA / "b81_h_electrons.endf")["nsub"] == 113


def test_what_is_not_an_evaluation_to_process_is_refused_with_a_reason(tmp_path):
    table = tmp_path / "rates.csv"
    table.write_text("energy,rate\n1,2\n3,4\n")
    with pytest.raises(ProcessingRouteError, match="not an evaluation to process"):
        kika.process(table)
    with pytest.raises(ProcessingRouteError, match="atomic relaxation"):
        kika.process(DATA / "b81_h_relaxation.endf")
    with pytest.raises(ProcessingRouteError, match="kind must be"):
        kika.process(NEUTRON, kind="decay")
    with pytest.raises(FileNotFoundError):
        kika.process(tmp_path / "missing.endf")


def test_options_of_another_route_are_refused_not_ignored():
    with pytest.raises(ProcessingRouteError, match="heating= is for neutron"):
        kika.process(PHOTOATOMIC, heating=True)
    with pytest.raises(ProcessingRouteError, match="name= is for thermal"):
        kika.process(PHOTOATOMIC, name="c_H_in_H2O")


@pytest.fixture(scope="module")
def neutron(tmp_path_factory):
    out = tmp_path_factory.mktemp("process")
    run = kika.process(NEUTRON, temperatures=[293.6], workers=2)
    written = run.write(out, ["pendf", "hdf5"])
    return run, out, written


def test_a_neutron_tape_goes_through_process_endf(neutron):
    run, out, written = neutron
    assert run.kind == "neutron" and "ace" in run.formats
    assert run.temperatures == (293.6,)                       # reached through the processing result
    assert [p.name for p in written] == ["Fe56.pendf", "Fe56.h5"]
    assert (out / "cross_sections.xml").is_file()             # an HDF5 library is indexed
    with pytest.raises(ValueError, match="written as"):
        run.write(out, "xyz")
    # The Monte Carlo tabulation is made once and shared by the ACE and HDF5
    # writers; it is a cache, left out of the result's state.
    assert run.run._processed is not None
    assert run.run.__getstate__()["_processed"] is None


def test_the_neutron_report_lists_what_was_written(neutron):
    run, out, _ = neutron
    d = run.report_document().to_dict()
    assert [o["format"] for o in d["outputs"]] == ["pendf", "hdf5"]
    assert all(o["written"] for o in d["outputs"]) and not d["summary"]["incomplete"]
    assert "Files written and read back: PENDF, OpenMC HDF5." in d["summary"]["detail"]


def test_a_photoatomic_tape_finds_its_relaxation_and_electron_tapes(tmp_path):
    run = kika.process(PHOTOATOMIC)
    assert run.kind == "photoatomic" and run.formats == ("ace", "hdf5")
    assert run.relaxation.name == "b81_h_relaxation.endf" and run.electrons.name == "b81_h_electrons.endf"
    table, photons = run.write(tmp_path, ["ace", "hdf5"])
    assert table.name.startswith("1000.") and (tmp_path / "xsdir").is_file()
    assert photons.name == "H.h5" and 'materials="H"' in (tmp_path / "cross_sections.xml").read_text()
    d = run.report_document().to_dict()
    assert d["kind"] == "photoatomic" and d["reconstruction"] is None and d["summary"]["status"] in ("passed", "note")
    html = run.report_document().to_html()
    assert html.startswith("<!doctype html>") and "Photo-atomic" in html
    text = run.report_document().to_text()
    assert text.isascii() and "CHOICES MADE FOR YOU" in text


def test_a_photoatomic_tape_without_its_siblings_says_what_is_missing(tmp_path):
    alone = tmp_path / "lib" / "photoat"
    alone.mkdir(parents=True)
    copy = alone / PHOTOATOMIC.name
    copy.write_bytes(PHOTOATOMIC.read_bytes())
    with pytest.raises(ProcessingRouteError, match="relaxation="):
        kika.process(copy)


def test_the_command_processes_and_reports(tmp_path, capsys):
    from kika._cli import main
    status = main(["process", str(PHOTOATOMIC), "--to", "ace", "pendf", "-o", str(tmp_path)])
    assert status == 0
    line = capsys.readouterr().out
    assert "b81_h_photoatomic.endf" in line and "not written as pendf" in line
    assert (tmp_path / "b81_h_photoatomic.report.html").is_file()
    # A folder: what is not an evaluation to process is skipped, not a failure.
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "notes.txt").write_text("nothing to process here\n")
    assert main(["process", str(folder), "-o", str(tmp_path / "out")]) == 0
    assert "skip" in capsys.readouterr().out


def test_thermal_ace_tables_get_their_xsdir_lines(tmp_path, monkeypatch):
    """Each thermal table written by the front door is named in the folder's
    xsdir (as ACER's tables are), and a second write refuses to shadow it."""
    from kika._process import ThermalProcessing
    from kika.endf.process import ProcessingOutputError
    from kika.tsl import ace_writer
    from kika.tsl.ace import read_ace_thermal_header
    from kika.tsl.tests.test_ace_thermal_writer import _block

    def fake_write(suite, path, temperature, *, extension):
        suffix = extension if extension.startswith(".") else "." + extension
        return ace_writer.write_ace_thermal(_block(None), path, zaid=f"hh2o{suffix}", awr=0.999167,
                                            izaw=[1001], kt=temperature * 8.617333262e-11, nieb=64)

    monkeypatch.setattr(ace_writer, "write_thermal_suite", fake_write)
    run = ThermalProcessing(tmp_path / "tsl-HinH2O.endf", "c_H_in_H2O")
    run.suite, run.temperatures = object(), (293.6, 600.0)
    paths = run.write(tmp_path / "out", "ace")
    lines = (tmp_path / "out" / "xsdir").read_text().splitlines()
    assert [line.split()[0] for line in lines] == ["hh2o.02t", "hh2o.06t"]
    for line, path in zip(lines, paths):
        fields = line.split()
        assert fields[2] == path.name and int(fields[6]) == read_ace_thermal_header(path).nxs[1]
    with pytest.raises(ProcessingOutputError) as refused:
        run.write(tmp_path / "out", "ace")
    assert refused.value.category == "ace-table-exists"
    run.write(tmp_path / "out", "ace", replace=True)
    assert len((tmp_path / "out" / "xsdir").read_text().splitlines()) == 2


def test_a_thermal_table_takes_any_name_with_its_nuclides(tmp_path):
    from kika.hdf5.exceptions import HDF5FormatError
    from kika.hdf5.thermal_processing import processThermal
    from kika.tsl.ace import read_ace_thermal_header

    tape = Path(kika.__file__).parent / "endf" / "tests" / "data" / "micro_tsl_sch4.endf"
    with pytest.raises(HDF5FormatError, match="nuclides="):
        processThermal(tape, name="c_H_in_my_methane")
    with pytest.raises(HDF5FormatError, match="hydrogen"):
        processThermal(tape, name="c_H_in_my_methane", nuclides="hydrogen")
    mine = kika.process(tape, name="c_H_in_my_methane", nuclides=["H1"], workers=1)
    path, = mine.write(tmp_path, "ace")
    header = read_ace_thermal_header(path)
    assert header.zaid.startswith("hinmym.") and header.izaw[0] == 1001
    assert any("per 1 atom" in c["choice"] for c in mine._report_parts()["choices"])
    mine.write(tmp_path, "hdf5")
    assert kika.read(tmp_path / "c_H_in_my_methane.h5").provenance.attributes["nuclides"] == ["H1"]


def test_a_thermal_table_is_per_atom_of_what_its_law_holds():
    from types import SimpleNamespace as NS
    from kika.hdf5.thermal_processing import _atomsPerTable
    from kika.nuclear_data import model as m

    def atom(count, kernel):
        return NS(numberPerMolecule=count, selfScatteringKernel=NS(kernel=kernel))

    silicon = atom(1, None)
    assert _atomsPerTable(NS(principal=silicon, scatteringAtoms=[silicon, atom(2, m.SCTApproximation())])) == 3
    hydrogen = atom(2, None)
    assert _atomsPerTable(NS(principal=hydrogen, scatteringAtoms=[hydrogen, atom(1, m.FreeGasApproximation())])) == 1
