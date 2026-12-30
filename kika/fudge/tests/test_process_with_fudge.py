"""The launcher and the runner against a small FUDGE of our own, and against the real one where there is one.

``KIKA_FUDGE_HOME`` names a folder with FUDGE's packages (the one the KIKA app ships) and turns the last tests on.
"""
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from kika.fudge import FudgeCancelled, FudgeError, find_fudge, process_with_fudge

DATA = Path(__file__).parents[2] / "endf" / "tests" / "data"
TAPE = DATA / "micro_mn55_mf2.endf"

SCRIPTS = {
    "endf2gnds.py": """
        import sys, pathlib
        if pathlib.Path("evaluation.endf").read_text().startswith("BAD"):
            sys.stderr.write("WARNING: read ENDF error: MF6 is broken\\n"); sys.exit(1)
        pathlib.Path(sys.argv[2]).write_text("gnds " + " ".join(sys.argv[3:]))
        with open("accents", "w") as f: f.write("\u03c3")
        if pathlib.Path("accents").read_bytes() != b"\\xcf\\x83": sys.exit("not UTF-8")
        if "\u03c3" != pathlib.Path("accents").read_text(): sys.exit("not UTF-8")
        print("an oddity"); sys.exit(1)
    """,
    "processProtare.py": """
        import multiprocessing, os, subprocess, sys, pathlib, time
        multiprocessing.set_start_method("fork")
        from LUPY import locateFudgeBin
        locateFudgeBin.locateMerced(exceptionIfNotFound=True)
        subprocess.run(["ls", "-l", "x"], stdout=subprocess.PIPE).stdout.decode()
        if os.environ.get("FAKE_FUDGE") == "hang":
            print("Reconstructing resonances", flush=True); time.sleep(60)
        if os.environ.get("FAKE_FUDGE") == "stop":
            raise ValueError("no resonances today")
        a = sys.argv
        print("Reconstructing resonances"); print("Processing average product data")
        ts = [a[i + 1] for i, x in enumerate(a) if x == "-t"]
        for i, t in enumerate(ts): print("Processing for temperature %s K (%d of %d)" % (t, i + 1, len(ts)))
        pathlib.Path(a[-1]).write_text(" ".join(ts))
    """,
}
TO_ACE = """
    import os, pathlib, sys
    first = int(sys.argv[sys.argv.index("-i") + 1])
    for i, t in enumerate(pathlib.Path(sys.argv[1]).read_text().split()):
        if os.environ.get("FAKE_FUDGE") == "cold": t = 1
        pathlib.Path("n-Mn55.%02d.ace" % (first + i)).write_text("25055.%02dc 54.4 %.6E 01/01/26" % (first + i, float(t) * 8.617333e-11))
    pathlib.Path("xsdir").write_text("lines")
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
        (root / name).write_text(text)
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


def test_a_python_that_does_not_speak_utf8(home, tmp_path):
    """The Python inside a packaged program ignores PYTHONUTF8."""
    launcher = str(Path(process_with_fudge.__code__.co_filename).with_name("_launch.py"))
    fudge = find_fudge((sys.executable, "-X", "utf8=0", launcher), home)
    process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge)


def test_only_what_was_asked_is_left(fudge, tmp_path):
    process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge, outputs=("gnds",))
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["micro_mn55_mf2.processed.gnds.xml"]


def test_the_reason_fudge_stops_reaches_the_caller(fudge, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FUDGE", "stop")
    with pytest.raises(FudgeError, match="ValueError: no resonances today") as stopped:
        process_with_fudge(TAPE, tmp_path / "out", [293.6], fudge=fudge)
    assert "Traceback" in stopped.value.log
    assert list((tmp_path / "out").iterdir()) == []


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


@pytest.mark.parametrize("change", [dict(temperatures=[]), dict(temperatures=[0]), dict(outputs=("hdf5",)), dict(outputs=()),
                                    dict(accuracy=0), dict(first_suffix=99, temperatures=[300, 600])])
def test_arguments_out_of_range(fudge, tmp_path, change):
    with pytest.raises(ValueError):
        process_with_fudge(TAPE, tmp_path, **{"temperatures": [293.6], "fudge": fudge, **change})


@pytest.mark.parametrize("name", ["micro_tsl_sch4.endf", "micro_p_he3_mf6.endf", "dec-055_Cs_137.endf"])
def test_only_incident_neutrons(fudge, tmp_path, name):
    with pytest.raises(FudgeError, match="not an incident-neutron evaluation"):
        process_with_fudge(DATA / name, tmp_path, [293.6], fudge=fudge)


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
