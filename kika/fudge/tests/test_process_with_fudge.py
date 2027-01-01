"""The launcher and the runner against a small FUDGE of our own, and against the real one where there is one.

``KIKA_FUDGE_HOME`` names a folder with FUDGE's packages (the one the KIKA app ships) and turns the last tests on.
"""
import hashlib
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from kika.fudge import FudgeCancelled, FudgeError, FudgeFileExists, find_fudge, process_with_fudge, reconstruct_with_fudge

DATA = Path(__file__).parents[2] / "endf" / "tests" / "data"
TAPE = DATA / "micro_mn55_mf2.endf"

SCRIPTS = {
    "endf2gnds.py": """
        import sys, pathlib
        if pathlib.Path("evaluation.endf").read_text().startswith("BAD"):
            sys.stderr.write("WARNING: read ENDF error: MF6 is broken\\n"); sys.exit(1)
        suite = '<reactionSuite projectile="n" target="Mn55" interaction="nuclear">'
        if "--skipCovariances" not in sys.argv:
            pathlib.Path("Covariances").mkdir()
            pathlib.Path("Covariances/evaluation-covar.xml").write_text('<externalFile label="reactions" path="../evaluation.xml"/>')
            suite += '<externalFile label="covariances" path="Covariances/evaluation-covar.xml" checksum="0" algorithm="sha1"/>'
        pathlib.Path(sys.argv[2]).write_text(suite, encoding="utf-8")
        with open("accents", "w") as f: f.write("\u03c3")
        if pathlib.Path("accents").read_bytes() != b"\\xcf\\x83": sys.exit("not UTF-8")
        if "\u03c3" != pathlib.Path("accents").read_text(): sys.exit("not UTF-8")
        print("Iteration #1: adding 5011 points to interpolation grid"); print("an oddity"); sys.exit(1)
    """,
    "processProtare.py": """
        import getpass, multiprocessing, os, socket, subprocess, sys, pathlib, time
        multiprocessing.set_start_method("fork")
        from LUPY import locateFudgeBin
        locateFudgeBin.locateMerced(exceptionIfNotFound=True)
        subprocess.run(["ls", "-l", "x"], stdout=subprocess.PIPE).stdout.decode()
        if os.environ.get("FAKE_FUDGE") == "hang":
            print("Reconstructing resonances", flush=True); time.sleep(60)
        if os.environ.get("FAKE_FUDGE") == "stop":
            raise ValueError("no resonances today")
        a = sys.argv
        print("signed by", getpass.getuser(), "on", socket.gethostname())
        print("Reconstructing resonances"); print("Processing average product data")
        ts = [a[i + 1] for i, x in enumerate(a) if x == "-t"]
        for i, t in enumerate(ts): print("Processing for temperature %s K (%d of %d)" % (t, i + 1, len(ts)))
        print("choices", *[x for x in a if x.startswith("--heat") or x == "--formatVersion"], *[a[i + 1] for i, x in enumerate(a) if x in ("--heatingEnergyMinimum", "--formatVersion")])
        pathlib.Path(a[-1]).write_text(" ".join(ts))
    """,
}
TO_ACE = """
    import os, pathlib, sys
    first = int(sys.argv[sys.argv.index("-i") + 1])
    for i, t in enumerate(pathlib.Path(sys.argv[1]).read_text().split()):
        if os.environ.get("FAKE_FUDGE") == "cold": t = 1
        pathlib.Path("n-Mn55.%02d.ace" % (first + i)).write_text("25055.%02dc 54.4 %.6E 01/01/26" % (first + i, float(t) * 8.617333e-11))
    pathlib.Path("xsdir").write_text(chr(10).join(
        " 25055.%02dc  54.4 n-Mn55.%02d.ace 0 1 1 10 0 0 2.5E-08" % (first + i, first + i) for i in range(len(pathlib.Path(sys.argv[1]).read_text().split()))))
"""


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "a home"
    files = {
        "fudge/__init__.py": "", "fudge/fudgeVersion.py": "__version__ = '9.8.7+d20260101'", "fudge/reactionSuite.py": "",
        "fudge/processing/__init__.py": "", "fudge/processing/resonances/__init__.py": "",
        "fudge/processing/resonances/reconstructResonances.py": "debug = False",
        "fudge/reactionData/__init__.py": "", "fudge/reactionData/doubleDifferentialCrossSection/__init__.py": "",
        "fudge/reactionData/doubleDifferentialCrossSection/thermalNeutronScatteringLaw/__init__.py": "",
        "fudge/reactionData/doubleDifferentialCrossSection/thermalNeutronScatteringLaw/incoherentInelasticMisc.py":
            "import multiprocessing\nmultiprocessing.set_start_method('fork')\ndebug = False",
        "numericalFunctions/__init__.py": "", "numericalFunctions/pointwiseXY_C.py": "",
        "LUPY/__init__.py": "", "LUPY/locateFudgeBin.py":
            "def locateMerced(exceptionIfNotFound=False): raise FileNotFoundError('merced')",
        "brownies/LANL/toACE/toACE_multiTemperature.py": textwrap.dedent(TO_ACE),
        **{f"scripts/{name}": textwrap.dedent(text) for name, text in SCRIPTS.items()},
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def fudge(home):
    return find_fudge(home=home)


def test_find_fudge_says_which_one_it_is(fudge):
    assert (fudge.version, fudge.python) == ("9.8.7", "%d.%d" % sys.version_info[:2])


def test_find_fudge_takes_the_folder_of_an_environment(home, tmp_path):
    if os.name == "nt":
        pytest.skip("needs a symbolic link")
    (tmp_path / "env" / "bin").mkdir(parents=True)
    (tmp_path / "env" / "bin" / "python3").symlink_to(sys.executable)
    assert find_fudge(tmp_path / "env", home).version == "9.8.7"


def test_a_python_without_fudge_is_told(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FudgeError, match="does not have FUDGE installed"):
        find_fudge((sys.executable, "-I", str(Path(process_with_fudge.__code__.co_filename).with_name("_launch.py"))),
                   tmp_path / "empty")
    with pytest.raises(FudgeError, match="no Python in"):
        find_fudge(tmp_path / "empty")


def test_a_run_writes_its_files_and_says_where_it_is(fudge, tmp_path):
    stages, lines = [], []
    out = tmp_path / "out"
    done = process_with_fudge(TAPE, out, [600, 293.6], fudge=fudge, outputs=("ace", "gnds"), first_suffix=80,
                              progress=lambda *s: stages.append(s), log_line=lines.append)
    assert stages == [("translate", None), ("reconstruct", None), ("products", None), ("heat", 293.6), ("heat", 600.0),
                      ("ace", None)]
    assert [p.name for p in done.ace] == ["n-Mn55.80.ace", "n-Mn55.81.ace"]
    assert done.temperatures == [293.6, 600.0] and done.warnings == ["an oddity"]
    assert sorted(p.name for p in out.iterdir()) == ["ace", "micro_mn55_mf2.processed.gnds.xml"]
    assert done.log.splitlines() == lines
    ran = [line.split()[1] for line in lines if line.startswith("$ ")]
    assert ran == ["endf2gnds.py", "processProtare.py", "toACE_multiTemperature.py"]
    assert ".fudge-" not in done.log


def test_a_python_that_does_not_speak_utf8(home, tmp_path):
    """The Python inside a packaged program ignores PYTHONUTF8."""
    launcher = str(Path(process_with_fudge.__code__.co_filename).with_name("_launch.py"))
    fudge = find_fudge((sys.executable, "-X", "utf8=0", launcher), home)
    process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge)


def test_the_choices_reach_fudge(fudge, tmp_path):
    def said(**choices):
        done = process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge, replace=True, **choices)
        return next(line for line in done.log.splitlines() if line.startswith("choices"))
    assert said() == "choices"
    assert said(broaden_thresholds=True, lowest_energy=2.0, gnds_version="2.1") == (
        "choices --heatBelowThreshold --heatingEnergyMinimum --formatVersion 2e-06 2.1")


def test_the_user_and_the_computer_stay_out(fudge, tmp_path, monkeypatch):
    # FUDGE writes both in its files, and stops where one is not ASCII.
    monkeypatch.setenv("LOGNAME", "Jos\u00e9")
    done = process_with_fudge(TAPE, tmp_path / "out", [300], fudge=fudge)
    assert "signed by KIKA on unnamed" in done.log.splitlines()


def test_only_what_was_asked_is_left(fudge, tmp_path):
    process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge, outputs=("gnds",))
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["micro_mn55_mf2.processed.gnds.xml"]


def test_the_reason_fudge_stops_reaches_the_caller(fudge, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FUDGE", "stop")
    with pytest.raises(FudgeError, match="ValueError: no resonances today") as stopped:
        process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge)
    assert "Traceback" in stopped.value.log
    assert list((tmp_path / "out").iterdir()) == []


def test_an_evaluation_is_translated_with_its_covariances(fudge, tmp_path):
    source, out, stages = tmp_path / "Mn & co.endf", tmp_path / "out", []
    source.write_bytes(TAPE.read_bytes())
    done = process_with_fudge(source, out, [], fudge=fudge, outputs=("evaluation",), progress=lambda *s: stages.append(s))
    assert stages == [("translate", None)] and not done.ace
    assert done.evaluation == out / "Mn & co.gnds.xml"
    covariances = out / "Covariances" / "Mn & co.gnds-covar.xml"
    assert sorted(p for p in out.rglob("*") if p.is_file()) == sorted([done.evaluation, covariances])
    assert 'path="../Mn &amp; co.gnds.xml"' in covariances.read_text()
    checksum = hashlib.sha1(covariances.read_bytes()).hexdigest()
    assert f'path="Covariances/Mn &amp; co.gnds-covar.xml" checksum="{checksum}"' in done.evaluation.read_text()
    with pytest.raises(FudgeFileExists, match="already has Mn & co.gnds.xml"):
        process_with_fudge(source, out, [], fudge=fudge, outputs=("evaluation",))
    with pytest.raises(FudgeError, match="is a GNDS file already"):
        process_with_fudge(done.evaluation, out, [], fudge=fudge, outputs=("evaluation",))


def test_the_evaluation_and_the_tables_in_one_run(fudge, tmp_path):
    done = process_with_fudge(TAPE, tmp_path / "out", [300], fudge=fudge, outputs=("evaluation", "ace"))
    assert done.evaluation.is_file() and len(done.ace) == 1 and done.gnds is None


def test_a_table_at_another_temperature_is_an_error(fudge, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FUDGE", "cold")
    with pytest.raises(FudgeError, match="not at"):
        process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge)


def test_cancel_stops_it_at_once(fudge, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FUDGE", "hang")
    running = []
    start = time.monotonic()
    with pytest.raises(FudgeCancelled):
        process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge, progress=lambda *s: running.append(s),
                           cancelled=lambda: ("reconstruct", None) in running)
    assert time.monotonic() - start < 30
    assert list((tmp_path / "out").iterdir()) == []


def test_a_second_run_adds_to_the_xsdir_and_does_not_write_over(fudge, tmp_path):
    out, stages = tmp_path / "out", []
    process_with_fudge(TAPE, out, [293.6], fudge=fudge, first_suffix=70)
    process_with_fudge(TAPE, out, [600], fudge=fudge, first_suffix=71)
    names = [line.split()[0] for line in (out / "ace" / "xsdir").read_text().splitlines() if line.split()[0] != "directory"]
    assert names == ["25055.70c", "25055.71c"]
    with pytest.raises(FudgeFileExists, match="already has n-Mn55.71.ace"):
        process_with_fudge(TAPE, out, [900], fudge=fudge, first_suffix=71, progress=lambda *s: stages.append(s))
    assert stages == [("translate", None)]
    done = process_with_fudge(TAPE, out, [900], fudge=fudge, first_suffix=71, replace=True)
    assert done.ace[0].read_text().split()[2].startswith("7.75")
    assert (out / "ace" / "xsdir").read_text().count("25055.71c") == 1


@pytest.mark.parametrize("change", [dict(temperatures=[]), dict(temperatures=[0]), dict(outputs=("hdf5",)), dict(outputs=()),
                                    dict(accuracy=0), dict(lowest_energy=1.0),
                                    dict(broaden_thresholds=True, lowest_energy=0), dict(gnds_version="3"), dict(first_suffix=99, temperatures=[300, 600])])
def test_arguments_out_of_range(fudge, tmp_path, change):
    with pytest.raises(ValueError):
        process_with_fudge(TAPE, tmp_path, **{"temperatures": [293.6], "fudge": fudge, **change})


@pytest.mark.parametrize("name", ["micro_tsl_sch4.endf", "micro_p_he3_mf6.endf", "dec-055_Cs_137.endf"])
def test_only_incident_neutrons(fudge, tmp_path, name):
    with pytest.raises(FudgeError, match="not an incident-neutron evaluation"):
        process_with_fudge(DATA / name, tmp_path, [293.6], fudge=fudge)


def test_what_is_wrong_in_the_file_is_said():
    from kika.fudge.run import _last_words
    assert _last_words(["MT102 has no end", "WARNING: read ENDF error: len( info.doRaise ) > 0"]) == "it finds an error in the file: MT102 has no end"


real = pytest.mark.skipif(not os.environ.get("KIKA_FUDGE_HOME"), reason="KIKA_FUDGE_HOME is not set")


@real
def test_the_real_one_agrees_with_kika(tmp_path):
    """The total of both ACE tables, for the evaluation in ``KIKA_FUDGE_TAPE``."""
    numpy = pytest.importorskip("numpy")
    import kika
    tape = os.environ.get("KIKA_FUDGE_TAPE")
    if not tape:
        pytest.skip("KIKA_FUDGE_TAPE is not set")
    done = process_with_fudge(tape, tmp_path / "fudge", [293.6], fudge=find_fudge(home=os.environ["KIKA_FUDGE_HOME"]),
                              outputs=("ace", "gnds"))
    ours_at = kika.process(tape, temperatures=[293.6]).write_ace(tmp_path / "kika", xsdir=False)[0]

    def total(table):
        lines = Path(table).read_text().splitlines()
        points = int(lines[6].split()[2])
        words = numpy.array(" ".join(lines[12:12 + points // 2 + 1]).split()[:2 * points], dtype=float)
        return words[:points], words[points:]
    (e, theirs), (ek, ours) = total(done.ace[0]), total(ours_at)
    inside = e > 1e-10
    ratio = theirs[inside] / numpy.interp(e[inside], ek, ours)
    assert abs(numpy.median(ratio) - 1) < 2e-3
    assert numpy.quantile(abs(ratio - 1), 0.99) < 1e-2


@real
def test_the_real_one_reconstructs_as_kika(tmp_path):
    """Total and capture at 0 K, for the evaluation in ``KIKA_FUDGE_TAPE``."""
    numpy = pytest.importorskip("numpy")
    from kika.endf import read_endf
    from kika.endf.reconstruction import reconstruct_endf
    from kika.nuclear_data.cross_section import CrossSection
    tape = os.environ.get("KIKA_FUDGE_TAPE")
    if not tape:
        pytest.skip("KIKA_FUDGE_TAPE is not set")
    done = reconstruct_with_fudge(tape, tmp_path / "fudge.pendf", fudge=find_fudge(home=os.environ["KIKA_FUDGE_HOME"]))
    ours = tmp_path / "kika.pendf"
    reconstruct_endf(tape).write_pendf(ours)
    theirs, mine = ({mt: CrossSection.from_endf(s) for mt, s in read_endf(str(p), mf_numbers=[3]).mf[3].mt.items()} for p in (done.pendf, ours))
    for mt in (1, 102):
        e = numpy.geomspace(1.1e-5, 1e6, 20001)
        ratio = numpy.interp(e, theirs[mt].energies, theirs[mt].values) / numpy.interp(e, mine[mt].energies, mine[mt].values)
        assert abs(numpy.median(ratio) - 1) < 1e-3 and numpy.quantile(abs(ratio - 1), 0.99) < 5e-3
