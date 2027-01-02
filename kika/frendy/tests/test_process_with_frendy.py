"""The runner against a small FRENDY of our own, and against the real one where there is one.

``KIKA_FRENDY`` names FRENDY's program and turns the last tests on.
"""
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from kika.frendy import FrendyCancelled, FrendyError, FrendyFileExists, check_source, find_frendy, process_with_frendy, reconstruct_with_frendy

DATA = Path(__file__).parents[2] / "endf" / "tests" / "data"
TAPE = DATA / "micro_mn55_mf2.endf"
LAW = DATA / "micro_tsl_sch4.endf"

PROGRAM = r"""
import os, pathlib, re, sys, time
print("FRENDY\n\n  Version : 9.80.000 (2026/Jan/01)")
if len(sys.argv) < 2:
    sys.exit(3)
text = pathlib.Path(sys.argv[1]).read_text()
asked = {line.split()[0]: line.split(None, 1)[1] for line in text.splitlines()[1:] if line.startswith("  ") and len(line.split()) > 1}
T, fake = float(asked.get("temp", 0)), os.environ.get("FAKE_FRENDY")
banner = lambda what, mark="*" * 30: print("", mark, what, mark, "", flush=True)
banner("Resonance reconstruct calculation")
if fake == "hang":
    time.sleep(60)
if fake == "stop" and T > 500:
    print("  <Error message>\n    No resonances\n    today.\n\nterminate called"); sys.exit(134)
print("  <Class name>\n    ResonanceXSCalculator\n\n  <Function name>\n    f()\n\n  <Warning message>\n    A resonance is odd.\n    Look at it.\n")
print("  <Class name>\n    AceInputReader\n\n  <Function name>\n    f()\n\n  <Warning message>\n    Of the input.\n")
banner("Doppler broadening calculation")
banner("Probability Table calculation")
if text.startswith("ace_file_generation_thermal"):
    assert pathlib.Path("nuclide.endf").read_text().count("\n") > 20 and pathlib.Path("law.endf").is_file()
    banner("Thermal scattering xs calculation")
ace = asked.get("ace_file_name", "evaluation.endf.ace")
if asked.get("process_ace") != "no":
    banner("Ace file generation")
    name = asked.get("thermal_za_id_name", "25055") + "." + asked["suffix_id"][2:] + ("t" if "thermal_za_id_name" in asked else "c")
    words = [0] * 48; words[0] = 1234; words[38] = 77 if asked.get("process_prob_table") != "no" else 0
    kt = 0 if fake == "cold" else T * 8.617333e-11
    lines = ["%10s%12.6f %11.4e   20260101" % (name, 54.466, kt or 1e-12), asked["ace_label_data"].strip('"')] + ["0"] * 4
    lines += ["".join("%9d" % w for w in words[i:i + 8]) for i in range(0, 48, 8)] + ["1.0"]
    pathlib.Path(ace).write_text("\n".join(lines) + "\n")
if "pendf_file_name_gas" in asked:
    pathlib.Path(asked["pendf_file_name_gas"]).write_text("title".ljust(66) + "   1 0  0    0\n" + ("%g" % T).ljust(66) + "2525 1451    1\n" + " " * 66 + "   0 0  0    0\n" + " " * 66 + "  -1 0  0    0\n")
if text.startswith("mg_"):
    banner("Input data for FRENDY/MG", "=" * 10)
    for form in re.findall("[A-Z]+", asked["mg_edit_option"]):
        pathlib.Path("groups_%s_25055.00c.mg" % form).write_text(text)
if "pendf_file_name_resonance_reconstruction" in asked:
    assert not {"temp", "ace_file_name"} & set(asked) and asked["process_doppler_broadening"] == asked["process_ace"] == "no"
    pathlib.Path(asked["pendf_file_name_resonance_reconstruction"]).write_text("0 K to " + asked["error"])
if fake != "short":
    print("FRENDY CALCULATION STATUS: NORMAL TERMINATION ( input: x )")
"""


@pytest.fixture
def program(tmp_path):
    folder = tmp_path / "a folder"
    folder.mkdir()
    (folder / "fake.py").write_text(textwrap.dedent(PROGRAM))
    made = folder / ("frendy.cmd" if os.name == "nt" else "frendy")
    made.write_text(f'@"{sys.executable}" "%~dp0fake.py" %*\n' if os.name == "nt"
                    else f'#!/bin/sh\nexec "{sys.executable}" "{folder / "fake.py"}" "$@"\n')
    made.chmod(0o755)
    return made


@pytest.fixture
def frendy(program):
    return find_frendy(program)


def files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_find_frendy_says_which_one_it_is(program):
    assert find_frendy(program).version == "9.80"
    if os.name != "nt":
        assert find_frendy(program.parent) == find_frendy(program)


def test_another_program_is_not_frendy(tmp_path):
    with pytest.raises(FrendyError, match="is not FRENDY"):
        find_frendy(sys.executable)
    with pytest.raises(FrendyError, match="There is no FRENDY in"):
        find_frendy(tmp_path)
    with pytest.raises(FrendyError, match="There is no file"):
        find_frendy(tmp_path / "frendy")


def test_every_file_goes_to_its_place(frendy, tmp_path):
    out, stages = tmp_path / "out", []
    done = process_with_frendy(TAPE, out, [600, 293.6], frendy=frendy, outputs=("ace", "pendf", "gendf", "matxs"), first_suffix=70,
                               workers=1, progress=lambda *s: stages.append(s))
    assert files(out) == ["Mn55.pendf", "ace/Mn55.70c.ace", "ace/Mn55.71c.ace", "ace/xsdir", "multigroup/Mn55.293.6K.gendf",
                          "multigroup/Mn55.293.6K.matxs", "multigroup/Mn55.600K.gendf", "multigroup/Mn55.600K.matxs"]
    assert stages == [(s, t) for t in (293.6, 600.0) for s in ("reconstruct", "heat", "tables", "ace", "groups")]
    assert done.temperatures == [293.6, 600.0] and [p.name for p in done.ace] == ["Mn55.70c.ace", "Mn55.71c.ace"]
    entries = done.xsdir.read_text().splitlines()
    assert entries[0] == "25055.70c 54.466000 Mn55.70c.ace 0 1 1 1234 0 0 2.530E-08 ptable"
    # One tape, with a material for each temperature.
    assert [line[:66].strip() for line in done.pendf.read_text().splitlines()] == ["title", "293.6", "", "600", "", ""]
    assert done.warnings == ["A resonance is odd. Look at it."]
    assert "mg_neutron_mode" in done.log and "NORMAL TERMINATION" in done.log and "600 K" in done.log


def test_the_groups_and_the_flux_reach_frendy(frendy, tmp_path):
    done = process_with_frendy(TAPE, tmp_path, [300], frendy=frendy, outputs=("matxs",), groups=[1e-5, 0.625, 2e7], flux="slowing_down", accuracy=0.01)
    text = done.matxs[0].read_text()
    for said in ("1.00000000e-05 6.25000000e-01 2.00000000e+07 )", "mg_weighting_spectrum ( 1/e )", "mg_edit_option ( MATXS )", "error 0.01"):
        assert said in text
    assert files(tmp_path / "multigroup") == ["Mn55.300K.matxs"] and not done.ace
    named = process_with_frendy(TAPE, tmp_path / "b", [300], frendy=frendy, outputs=("gendf",), groups="ECCO33")
    assert named.gendf[0].read_text().split("mg_structure (")[1].split(")")[0].split()[::33] == ["1.00001000e-05", "1.96403300e+07"]


def test_without_the_probability_tables(frendy, tmp_path):
    stages = []
    done = process_with_frendy(TAPE, tmp_path / "out", [300], frendy=frendy, unresolved_tables=False, progress=lambda *s: stages.append(s))
    assert "tables" not in [s for s, _ in stages] and "ptable" not in done.xsdir.read_text()


def test_a_scattering_law_needs_no_other_file(frendy, tmp_path):
    assert check_source(LAW) == "thermal"
    done = process_with_frendy(LAW, tmp_path / "out", [], frendy=frendy, table="c_H_in_CH4_solid")
    assert done.temperatures and len(done.ace) == len(done.temperatures)
    assert all(line.split()[0].endswith("t") for line in done.xsdir.read_text().splitlines())
    with pytest.raises(FrendyError, match="has no scattering law at 293.6 K"):
        process_with_frendy(LAW, tmp_path / "b", [293.6], frendy=frendy, table="c_H_in_CH4_solid")
    with pytest.raises(ValueError, match="nuclides must say"):
        process_with_frendy(LAW, tmp_path / "b", [], frendy=frendy, table="mine")
    with pytest.raises(ValueError, match="only goes to ACE"):
        process_with_frendy(LAW, tmp_path / "b", [], frendy=frendy, table="c_H_in_CH4_solid", outputs=("gendf",))


def test_the_reason_frendy_stops_reaches_the_caller(frendy, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FRENDY", "stop")
    with pytest.raises(FrendyError, match="stopped at 600 K: No resonances today") as stopped:
        process_with_frendy(TAPE, tmp_path / "out", [300, 600], frendy=frendy)
    assert "ace_fast_mode" in stopped.value.log
    assert files(tmp_path / "out") == []


@pytest.mark.parametrize("how, said", [("short", "FRENDY stopped"), ("cold", "not at 300 K")])
def test_a_run_that_did_not_end_well_leaves_nothing(frendy, tmp_path, monkeypatch, how, said):
    monkeypatch.setenv("FAKE_FRENDY", how)
    with pytest.raises(FrendyError, match=said):
        process_with_frendy(TAPE, tmp_path / "out", [300], frendy=frendy)
    assert files(tmp_path / "out") == []


def test_cancel_stops_every_temperature(frendy, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FRENDY", "hang")
    running, start = [], time.monotonic()
    with pytest.raises(FrendyCancelled):
        process_with_frendy(TAPE, tmp_path / "out", [300, 600, 900], frendy=frendy, workers=2, progress=lambda *s: running.append(s),
                            cancelled=lambda: len(running) >= 2)
    assert time.monotonic() - start < 30 and files(tmp_path / "out") == []


def test_what_is_there_is_not_written_over(frendy, tmp_path):
    process_with_frendy(TAPE, tmp_path, [300], frendy=frendy)
    with pytest.raises(FrendyFileExists, match="already has Mn55.00c.ace"):
        process_with_frendy(TAPE, tmp_path, [600], frendy=frendy)
    (tmp_path / "ace" / "Mn55.00c.ace").unlink()
    with pytest.raises(FrendyFileExists, match="already has 25055.00c"):
        process_with_frendy(TAPE, tmp_path, [600], frendy=frendy)
    process_with_frendy(TAPE, tmp_path, [600], frendy=frendy, replace=True)
    assert (tmp_path / "ace" / "xsdir").read_text().count("25055.00c") == 1


@pytest.mark.parametrize("change", [dict(temperatures=[]), dict(temperatures=[0]), dict(outputs=("hdf5",)), dict(outputs=()), dict(accuracy=0),
                                    dict(first_suffix=99, temperatures=[300, 600]), dict(flux="blue"), dict(legendre_order=10),
                                    dict(outputs=("gendf",), groups="FINE"), dict(outputs=("gendf",), groups=[2.0, 1.0])])
def test_arguments_out_of_range(frendy, tmp_path, change):
    with pytest.raises(ValueError):
        process_with_frendy(TAPE, tmp_path, **{"temperatures": [293.6], "frendy": frendy, **change})


@pytest.mark.parametrize("name, why", [("micro_p_he3_mf6.endf", "not an incident-neutron evaluation"), ("dec-055_Cs_137.endf", "nor a thermal"),
                                       ("../../../fudge/run.py", "is not one")])
def test_only_what_frendy_reads(name, why):
    with pytest.raises(FrendyError, match=why):
        check_source(DATA / name)


def _tape(folder, za, library, version, release, lrp=1):
    lines = [f" {za / 10 ** 4:.6f}+4 8.700000+1{lrp:11d}{0:11d}{library:11d}{1:11d}", " 0.000000+0 0.000000+0" + "          0" * 3 + "          6",
             f" 1.000000+0 2.000000+7{release:11d}{0:11d}{10:11d}{version:11d}", " 0.000000+0 0.000000+0" + "          0" * 4]
    path = folder / "x.endf"
    path.write_text("".ljust(66) + "   1 0  0    0\n" + "".join(f"{line:66}9437 1451{i + 1:5d}\n" for i, line in enumerate(lines)))
    return path


def test_the_evaluations_its_notes_warn_of(tmp_path):
    with pytest.raises(FrendyError, match="ENDF/B-VIII.1, FRENDY 2.05 gives wrong cross sections"):
        check_source(_tape(tmp_path, 94239, 0, 8, 1))
    with pytest.raises(FrendyError, match="stops"):
        check_source(_tape(tmp_path, 38088, 0, 8, 1))
    # The same nuclides elsewhere, and others there, are fine.
    assert {check_source(_tape(tmp_path, 94239, *rest)) for rest in ((0, 8, 0), (6, 5, 0))} == {"neutron"}
    assert check_source(_tape(tmp_path, 92235, 0, 8, 1)) == "neutron"
    with pytest.raises(FrendyError, match="is a PENDF"):
        check_source(_tape(tmp_path, 92235, 0, 8, 0, lrp=2))


def test_only_the_resonances(frendy, tmp_path):
    stages, said = [], []
    done = reconstruct_with_frendy(TAPE, tmp_path / "new" / "mn.pendf", frendy=frendy, accuracy=0.002,
                                   progress=lambda *at: stages.append(at), log_line=said.append)
    assert done.pendf.read_text() == "0 K to 0.002" and done.temperatures == [0.0] and done.ace == []
    assert stages == [("reconstruct", None)] and any("A resonance is odd" in w for w in done.warnings)
    assert any("NORMAL TERMINATION" in line for line in said)
    with pytest.raises(FrendyFileExists):
        reconstruct_with_frendy(TAPE, done.pendf, frendy=frendy)
    assert reconstruct_with_frendy(TAPE, done.pendf, frendy=frendy, replace=True).pendf.read_text() == "0 K to 0.001"


def test_a_reconstruction_that_did_not_end_well_leaves_nothing(frendy, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FRENDY", "short")
    with pytest.raises(FrendyError):
        reconstruct_with_frendy(TAPE, tmp_path / "mn.pendf", frendy=frendy)
    assert not (tmp_path / "mn.pendf").exists()
    with pytest.raises((FrendyError, ValueError)):
        reconstruct_with_frendy(LAW, tmp_path / "law.pendf", frendy=frendy)


def test_cancel_stops_a_reconstruction(frendy, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FRENDY", "hang")
    start = time.monotonic()
    with pytest.raises(FrendyCancelled):
        reconstruct_with_frendy(TAPE, tmp_path / "mn.pendf", frendy=frendy, cancelled=lambda: time.monotonic() - start > 1)
    assert time.monotonic() - start < 20


real = pytest.mark.skipif(not os.environ.get("KIKA_FRENDY"), reason="KIKA_FRENDY is not set")


@real
def test_the_real_one_agrees_with_kika(tmp_path):
    """The total of both ACE tables, for the evaluation in ``KIKA_FRENDY_TAPE``."""
    numpy = pytest.importorskip("numpy")
    import kika
    tape = os.environ.get("KIKA_FRENDY_TAPE")
    if not tape:
        pytest.skip("KIKA_FRENDY_TAPE is not set")
    done = process_with_frendy(tape, tmp_path / "frendy", [293.6], frendy=find_frendy(os.environ["KIKA_FRENDY"]), outputs=("ace", "pendf", "gendf", "matxs"))
    ours, theirs = (kika.read_ace(p) for p in (kika.process(tape, temperatures=[293.6]).write_ace(tmp_path / "kika", xsdir=False)[0], done.ace[0]))
    e = numpy.asarray(theirs.energies)
    ratio = numpy.asarray(theirs.total_xs) / numpy.interp(e, ours.energies, ours.total_xs)
    assert abs(numpy.median(ratio) - 1) < 1e-3
    assert numpy.quantile(abs(ratio - 1), 0.95) < 1e-2
    assert kika.identify(done.pendf) == "endf"


@real
def test_the_real_one_makes_a_thermal_table(tmp_path):
    """From the scattering law in ``KIKA_FRENDY_LAW``, H in H2O."""
    from kika.tsl.ace import read_ace_thermal
    law = os.environ.get("KIKA_FRENDY_LAW")
    if not law:
        pytest.skip("KIKA_FRENDY_LAW is not set")
    done = process_with_frendy(law, tmp_path, [296], frendy=find_frendy(os.environ["KIKA_FRENDY"]), table="c_H_in_H2O")
    assert read_ace_thermal(done.ace[0]).temperatures


@real
def test_the_real_one_reconstructs_as_kika(tmp_path):
    """Total and capture at 0 K, for the evaluation in ``KIKA_FRENDY_TAPE``."""
    numpy = pytest.importorskip("numpy")
    from kika.endf import read_endf
    from kika.endf.reconstruction import reconstruct_endf
    from kika.nuclear_data.cross_section import CrossSection
    tape = os.environ.get("KIKA_FRENDY_TAPE")
    if not tape:
        pytest.skip("KIKA_FRENDY_TAPE is not set")
    done = reconstruct_with_frendy(tape, tmp_path / "frendy.pendf", frendy=find_frendy(os.environ["KIKA_FRENDY"]))
    ours = tmp_path / "kika.pendf"
    reconstruct_endf(tape).write_pendf(ours)
    theirs, mine = ({mt: CrossSection.from_endf(s) for mt, s in read_endf(str(p), mf_numbers=[3]).mf[3].mt.items()} for p in (done.pendf, ours))
    for mt in (1, 102):
        e = numpy.geomspace(1.1e-5, 1e6, 20001)
        ratio = numpy.interp(e, theirs[mt].energies, theirs[mt].values) / numpy.interp(e, mine[mt].energies, mine[mt].values)
        assert abs(numpy.median(ratio) - 1) < 1e-3 and numpy.quantile(abs(ratio - 1), 0.99) < 5e-3


def test_a_first_energy_that_is_there_twice_is_kept_once(tmp_path):
    from kika.frendy.run import _drop_false_start

    def section(mt, points):
        fields = [f"{x:11.6f}" for point in points for x in point]
        body = ["".join(f"{x:>11}" for x in (26056.0, 55.45, 0, 0, 0, 0)), "".join(f"{x:>11}" for x in (0.0, 0.0, 0, 0, 1, len(points))),
                f"{len(points):11d}{2:11d}", *("".join(fields[i:i + 6]) for i in range(0, len(fields), 6))]
        return [f"{line:<66}2631 3{mt:3d}{n:5d}" for n, line in enumerate(body, 1)] + [f"{'':66}2631 3  099999"]

    again, plain = [(1, 9), (1, 8), (2, 7), (3, 6), (3, 5), (4, 4)], [(1, 3), (2, 2)]
    pendf = tmp_path / "a.pendf"
    pendf.write_text("\n".join([f"{'':66}   1 0  0    0", *section(2, again), *section(102, plain), f"{'':66}2631 0  0    0"]) + "\n")
    _drop_false_start(pendf)
    lines = pendf.read_text().splitlines()
    assert lines[1:-1] == section(2, [(1, 9), *again[2:]]) + section(102, plain)


@real
def test_the_real_one_starts_once(tmp_path):
    from kika.endf import read_endf
    tape = os.environ.get("KIKA_FRENDY_TAPE")
    if not tape:
        pytest.skip("KIKA_FRENDY_TAPE is not set")
    frendy = find_frendy(os.environ["KIKA_FRENDY"])
    for pendf in (reconstruct_with_frendy(tape, tmp_path / "a.pendf", frendy=frendy).pendf,
                  process_with_frendy(tape, tmp_path / "b", [293.6], frendy=frendy, outputs=("pendf",)).pendf):
        for section in read_endf(str(pendf), mf_numbers=[3]).mf[3].mt.values():
            assert section.energies[0] < section.energies[1]
