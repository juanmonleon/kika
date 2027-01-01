"""Run one step of FUDGE in this Python, on any platform.

    python _launch.py [--home DIR] probe
    python _launch.py [--home DIR] {endf2gnds,process,toace} ARGUMENTS...
    python _launch.py [--home DIR] reconstruct GNDS OUT ACCURACY

It runs in the Python that has FUDGE, which need not have kika: standard library only. ``DIR`` is
a folder that holds FUDGE's packages and is not installed in that Python.

FUDGE 6.14 is written for Linux and macOS. What it asks for and Windows does not have is
answered here, and none of its files is touched: the ``fork`` start method (it stops on import;
without it FUDGE runs in one process), the ``ls`` command (for its log), and ``merced``, whose path
it also writes in the log and which only its multigroup route runs.

FUDGE signs its files with the names of the user and of the computer, and stops if they are not
ASCII. Here it gets neither, so they do not reach the results.
"""
import builtins
import getpass
import io
import json
import multiprocessing
import os
import runpy
import socket
import subprocess
import sys

SCRIPTS = {"endf2gnds": "endf2gnds.py", "process": "processProtare.py"}
TO_ACE = os.path.join("LANL", "toACE", "toACE_multiTemperature.py")


def _script(step, home):
    if step == "toace":
        import brownies
        candidates = [os.path.join(folder, TO_ACE) for folder in brownies.__path__]
    else:
        import sysconfig
        folders = [os.path.join(home, "scripts")] if home else []
        folders += [os.path.dirname(sys.executable), sysconfig.get_path("scripts"), sysconfig.get_path("scripts", _user_scheme())]
        try:
            # A clone that is on the path, not installed.
            import fudge
            import brownies
            clone = os.path.dirname(os.path.dirname(os.path.abspath(fudge.__file__)))
            folders += [os.path.join(clone, "bin")] + [os.path.join(p, "bin") for p in brownies.__path__]
        except ImportError:
            pass
        candidates = [os.path.join(folder, SCRIPTS[step]) for folder in folders if folder]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise SystemExit("FUDGE is here, but not its script %s" % os.path.basename(candidates[0]))


def _user_scheme():
    return {"nt": "nt_user"}.get(os.name, "posix_user")


def _speak_utf8():
    """A program with its own Python ignores PYTHONUTF8 and PYTHONUNBUFFERED, so both are said here too."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if sys.flags.utf8_mode:
        return
    plain = io.open

    def utf8_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if "b" not in mode and encoding in (None, "locale"):
            encoding = "utf-8"
        return plain(file, mode, buffering, encoding, *args, **kwargs)
    builtins.open = io.open = utf8_open


def _adapt():
    getpass.getuser = lambda: "KIKA"
    socket.gethostname = lambda: "unnamed"

    if "fork" in multiprocessing.get_all_start_methods():
        serial = False
        # A frozen program or an earlier import may have chosen already.
        choose = multiprocessing.set_start_method
        multiprocessing.set_start_method = lambda method=None, force=False: choose(method, force=True)
    else:
        serial = True
        multiprocessing.set_start_method = lambda method=None, force=False: None

    run = subprocess.run

    def run_or_skip_ls(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and command and command[0] == "ls":
            return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")
        return run(command, *args, **kwargs)
    subprocess.run = run_or_skip_ls

    from LUPY import locateFudgeBin
    locateFudgeBin.locateMerced = lambda exceptionIfNotFound=False: "merced (not used)"

    if serial:
        from fudge.processing.resonances import reconstructResonances
        from fudge.reactionData.doubleDifferentialCrossSection.thermalNeutronScatteringLaw import (
            incoherentInelasticMisc)
        reconstructResonances.debug = True
        incoherentInelasticMisc.debug = True


def _probe(home):
    from fudge import fudgeVersion
    _adapt()
    for step in ("endf2gnds", "process", "toace"):
        _script(step, home)
    from fudge import reactionSuite  # noqa: F401 - the import that fails when a piece is missing
    from numericalFunctions import pointwiseXY_C  # noqa: F401
    print(json.dumps({"fudge": fudgeVersion.__version__.split("+")[0], "python": "%d.%d" % sys.version_info[:2]}))


def _reconstruct(gnds, out, accuracy):
    """Write OUT, the evaluation with every cross section as a linear table at 0 K, with the label "recon".

    FUDGE has no script for this step alone. Its reconstruction leaves the reactions without resonances as they are
    evaluated, which may not be linear.
    """
    from fudge import GNDS_file, styles

    accuracy = float(accuracy)
    suite = GNDS_file.read(gnds)
    suite.cullProcessedData(include_reconstructed_data=True)
    style = styles.CrossSectionReconstructed("recon", suite.styles.getEvaluatedStyle().label)
    print("Reconstructing resonances", flush=True)
    if suite.supportsResonanceReconstruction():
        suite.reconstructResonances(style, accuracy)
    if style.label not in suite.styles:
        suite.styles.add(style)
    for group in (suite.reactions, suite.sums.crossSectionSums, suite.productions, suite.fissionComponents):
        for reaction in group:
            if style.label not in reaction.crossSection:
                table = reaction.crossSection.evaluated.toPointwise_withLinearXYs(accuracy=accuracy, lowerEps=1e-8, upperEps=1e-8)
                table.label = style.label
                reaction.crossSection.add(table)
    suite.saveToFile(out)


def main(argv):
    _speak_utf8()
    home = None
    if argv[:1] == ["--home"]:
        home, argv = argv[1], argv[2:]
        sys.path.insert(0, home)
    step, arguments = argv[0], argv[1:]
    if step == "probe":
        return _probe(home)
    _adapt()
    if step == "reconstruct":
        return _reconstruct(*arguments)
    script = _script(step, home)
    sys.argv = [script] + arguments
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    # The folder of this file is not a place to import from.
    if sys.path and os.path.abspath(sys.path[0] or ".") == os.path.dirname(os.path.abspath(__file__)):
        del sys.path[0]
    main(sys.argv[1:])
