"""Run FUDGE on an evaluation: ENDF-6 or GNDS in, GNDS and ACE out.

FUDGE (https://github.com/LLNL/fudge) is Livermore's processing code. kika neither imports nor needs it:
:func:`process_with_fudge` starts a Python that has it, once per step, through ``_launch.py``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape, unescape

from kika._programs import no_window, run_printing

__all__ = ["GNDS_VERSIONS", "FudgeCancelled", "FudgeError", "FudgeFileExists", "FudgeInstall", "FudgeResult", "check_source", "find_fudge", "process_with_fudge",
           "reconstruct_with_fudge"]

_LAUNCHER = str(Path(__file__).with_name("_launch.py"))
_BOLTZMANN_MEV_PER_K = 8.617333262e-11
_NEUTRON_SUBLIBRARY = 10
#: The versions of the GNDS format that FUDGE writes.
GNDS_VERSIONS = ("1.10", "2.0", "2.1", "2.2.rc1")

#: What FUDGE prints besides, where ``_launch.py`` sets its debug mode to keep it in one process.
_DEBUG = re.compile(r"\s*(Iteration #\d+: adding|Working egrid:)")

#: The program of FUDGE that each step runs, as ``_launch.py`` finds it.
_SCRIPTS = {"endf2gnds": "endf2gnds.py", "process": "processProtare.py", "toace": "toACE_multiTemperature.py",
            # Not a script of FUDGE: kika's own call to it.
            "reconstruct": "reactionSuite.reconstructResonances"}

#: What FUDGE prints with ``-v``, and the stage it opens.
_STAGES = (
    (re.compile(r"^Reconstructing resonances"), lambda m: ("reconstruct", None)),
    (re.compile(r"^Processing average product data"), lambda m: ("products", None)),
    (re.compile(r"^Processing for temperature (\S+) K"), lambda m: ("heat", float(m.group(1)))),
)


class FudgeError(RuntimeError):
    """FUDGE is missing, refused the file or stopped. ``log`` holds what it printed."""

    def __init__(self, message: str, log: str = ""):
        super().__init__(message)
        self.log = log


class FudgeCancelled(FudgeError):
    """The caller asked to stop."""


class FudgeFileExists(FudgeError):
    """A file to write is there already, and ``replace`` was not asked for."""


@dataclass(frozen=True)
class FudgeInstall:
    """A FUDGE that starts: the command of its Python, its folder if it is not installed there, and its version."""

    command: Tuple[str, ...]
    home: Optional[str]
    version: str
    python: str


@dataclass
class FudgeResult:
    """What a run wrote. ``ace`` goes from the lowest temperature to the highest, as ``temperatures``.

    ``log`` holds the programs of FUDGE that ran, with their arguments, and what they printed.
    """

    temperatures: List[float]
    evaluation: Optional[Path] = None
    gnds: Optional[Path] = None
    pendf: Optional[Path] = None
    ace: List[Path] = field(default_factory=list)
    xsdir: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)
    log: str = ""
    fudge_version: str = ""


def _environment() -> Dict[str, str]:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", MPLBACKEND="Agg",
               # It forks workers, and NumPy's threads do not survive a fork.
               OPENBLAS_NUM_THREADS="1")
    # kika's own path must not decide what the other Python imports.
    env.pop("PYTHONHOME", None)
    return env


def _python_in(path: Union[str, os.PathLike]) -> str:
    # Absolute, because each step runs in a folder of its own; not resolved, because the link is what names an environment.
    path = Path(path).expanduser().absolute()
    if path.is_file():
        return str(path)
    for inside in ("Scripts/python.exe", "python.exe", "bin/python3", "bin/python", "python3", "python"):
        if (path / inside).is_file():
            return str(path / inside)
    raise FudgeError(f"There is no Python in {path}. Choose the Python where FUDGE is installed, or its environment's folder.")


def find_fudge(python: Union[str, os.PathLike, Sequence[str], None] = None,
               home: Union[str, os.PathLike, None] = None, *, timeout: float = 120.0) -> FudgeInstall:
    """Start FUDGE once and say which one it is.

    Parameters
    ----------
    python
        The Python that has FUDGE: the executable, or the folder of its environment. A sequence is a
        command that takes the arguments of ``kika/fudge/_launch.py``, for programs that carry their own
        Python. By default, the Python that runs kika.
    home
        A folder with FUDGE's packages, when they are not installed in that Python.
    timeout
        Seconds to wait for it.

    Raises
    ------
    FudgeError
        If it does not start, with the reason.
    """
    if python is None:
        command: Tuple[str, ...] = (sys.executable, _LAUNCHER)
    elif isinstance(python, (str, os.PathLike)):
        command = (_python_in(python), _LAUNCHER)
    else:
        command = tuple(str(part) for part in python)
    home = str(Path(home).resolve()) if home else None
    try:
        done = subprocess.run([*command, *(["--home", home] if home else []), "probe"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout, env=_environment(),
                              stdin=subprocess.DEVNULL, **no_window())
    except subprocess.TimeoutExpired:
        raise FudgeError(f"FUDGE did not answer in {timeout:g} s") from None
    except OSError as error:
        raise FudgeError(f"{command[0]} does not start: {error}") from None
    try:
        found = json.loads(done.stdout.strip().splitlines()[-1])
        return FudgeInstall(command, home, str(found["fudge"]), str(found["python"]))
    except (IndexError, ValueError, KeyError, TypeError):
        log = done.stderr.strip()
        if re.search(r"No module named '(fudge|LUPY)'", log):
            raise FudgeError("This Python does not have FUDGE installed", log) from None
        raise FudgeError(f"FUDGE does not start: {log.splitlines()[-1] if log else 'it printed nothing'}", log) from None


class _Steps:
    """The steps of one run of FUDGE, and what they say. ``log`` keeps what was run and what it printed."""

    def __init__(self, install: FudgeInstall, progress: Optional[Callable[[str, Optional[float]], None]],
                 log_line: Optional[Callable[[str], None]], cancelled: Optional[Callable[[], bool]]):
        self.install, self.log_line, self.cancelled = install, log_line, cancelled
        self.tell = progress or (lambda stage, temperature: None)
        self.log: List[str] = []

    def note(self, line: str) -> None:
        self.log.append(line)
        if self.log_line:
            self.log_line(line)
        for pattern, stage in _STAGES:
            found = pattern.match(line)
            if found:
                self.tell(*stage(found))

    def run(self, name: str, arguments: Sequence[str], cwd: Path, wrote: Path) -> List[str]:
        self.note(f"$ {_SCRIPTS[name]} {shlex.join(a.replace(f'{cwd.parent}{os.sep}', '') for a in arguments)}")
        install = self.install
        command = [*install.command, *(["--home", install.home] if install.home else []), name, *arguments]
        code, printed = run_printing(command, cwd, self.note, self.cancelled, _environment())
        if code is None:
            raise FudgeCancelled("Cancelled", "\n".join(self.log))
        # endf2gnds ends with the number of oddities it found, having written the file; the rest end with zero.
        if not wrote.is_file() or (code and name != "endf2gnds"):
            raise FudgeError(f"FUDGE stopped: {_last_words(printed)}", "\n".join(self.log))
        return printed


def check_source(source: Union[str, os.PathLike]) -> str:
    """Whether :func:`process_with_fudge` takes a file, from its header alone.

    Returns ``"endf"`` or ``"gnds"``, its format.

    Raises
    ------
    FudgeError
        With the reason, if it is not an evaluation of incident neutrons in one of the two.
    """
    from kika._identify import identify
    from kika._read import UnknownFormatError
    from kika.library_index import _endf_header

    source = Path(source)
    if not source.is_file():
        raise FudgeError(f"There is no file {source}")
    try:
        kind = identify(source)
    except UnknownFormatError:
        kind = None
    with open(source, encoding="utf-8", errors="replace") as f:
        head = f.read(4096)
    if kind == "endf":
        header = _endf_header(head)
        if header is None or header[4] != _NEUTRON_SUBLIBRARY:
            raise FudgeError(f"{source.name} is not an incident-neutron evaluation")
        return "endf"
    if kind == "gnds":
        root = re.search(r"<reactionSuite\b[^>]*>", head)
        if not root or not re.search(r'\bprojectile="n"', root.group()) or "TNSL" in root.group():
            raise FudgeError(f"{source.name} is not an incident-neutron evaluation")
        return "gnds"
    raise FudgeError(f"FUDGE processes ENDF-6 and GNDS evaluations; {source.name} is neither")


def _ace_temperature(table: Path) -> float:
    with open(table, encoding="utf-8", errors="replace") as f:
        words = f.readline().split()
        # The 2.0.0 header has its own first line; the temperature is on the second.
        if words and words[0].startswith("2."):
            words = f.readline().split()
            return float(words[1]) / _BOLTZMANN_MEV_PER_K
    return float(words[2]) / _BOLTZMANN_MEV_PER_K


def _last_words(printed: Sequence[str]) -> str:
    said = [line.strip() for line in printed if line.strip()]
    if len(said) > 1 and "info.doRaise" in said[-1]:
        # endf2gnds.py ends with the name of its own variable; what it found wrong is in the lines before.
        return f"it finds an error in the file: {said[-2]}"
    return re.sub(r"^WARNING: ", "", said[-1]) if said else "it printed nothing"


def process_with_fudge(source: Union[str, os.PathLike], out_dir: Union[str, os.PathLike], temperatures: Sequence[float],
                       *, fudge: Optional[FudgeInstall] = None, outputs: Sequence[str] = ("ace",), accuracy: float = 1e-3,
                       first_suffix: int = 0, broaden_thresholds: bool = False, lowest_energy: Optional[float] = None,
                       gnds_version: Optional[str] = None, skip_bad_data: bool = False, replace: bool = False,
                       progress: Optional[Callable[[str, Optional[float]], None]] = None,
                       log_line: Optional[Callable[[str], None]] = None,
                       cancelled: Optional[Callable[[], bool]] = None) -> FudgeResult:
    """Process an incident-neutron evaluation with FUDGE.

    With ``outputs=("evaluation",)`` it is translated from ENDF-6 to GNDS and nothing is computed. Otherwise,
    FUDGE reconstructs the resonances, broadens the cross sections to each temperature and prepares the
    distributions of the products, all of it in one GNDS file; the ACE tables are written from there.

    The ACE tables that FUDGE writes are for the transport of neutrons: they have no photon production and their
    heating numbers are zero. They have no probability tables of the unresolved range either, which FUDGE computes in a
    separate step that this function does not run.

    Parameters
    ----------
    source
        An evaluation of incident neutrons, ENDF-6 or GNDS. What a GNDS file already has processed is
        discarded and computed again.
    out_dir
        Where the files go. It is created.
    temperatures
        In kelvin, above zero. Empty when the evaluation is only translated.
    fudge
        The FUDGE to run, from :func:`find_fudge`. By default, the one in the Python that runs kika.
    outputs
        One or more of ``"ace"``, a table for each temperature in ``out_dir/ace``, added to the ``xsdir`` there; ``"gnds"``,
        the processed GNDS file, ``out_dir/<name>.processed.gnds.xml``; and ``"evaluation"``, an ENDF-6 evaluation as GNDS,
        ``out_dir/<name>.gnds.xml``. The covariances of a GNDS file go to ``out_dir/Covariances``, as :func:`kika.convert` has them.
    accuracy
        Relative accuracy of the reconstruction of the resonances.
    first_suffix
        ZAID suffix of the lowest temperature, 0 to 99; the next ones follow it.
    broaden_thresholds
        Let the Doppler broadening take a threshold reaction below its threshold. FUDGE keeps the threshold by default.
    lowest_energy
        With ``broaden_thresholds``, the energy it may go down to, in eV. By default, that of the evaluation.
    gnds_version
        Version of the GNDS format of the files, one of :data:`GNDS_VERSIONS`. By default, FUDGE's own.
    skip_bad_data
        Go on when the ENDF-6 file has data that FUDGE takes as wrong, and leave them out.
    replace
        Write over the files and the ``xsdir`` entries that are there already. Without it, one in the way
        stops the run before FUDGE starts to process.
    progress
        Called as ``progress(stage, temperature)`` when a stage starts: ``"translate"``, ``"reconstruct"``,
        ``"products"``, ``"heat"`` (with its temperature) and ``"ace"``.
    log_line
        Called with each line that FUDGE prints.
    cancelled
        Asked a few times per second; when it returns true FUDGE is stopped and :class:`FudgeCancelled` raised.

    Returns
    -------
    FudgeResult

    Raises
    ------
    FudgeError
        If the file is not one that FUDGE processes, or FUDGE stops or does not write what was asked.
    FudgeFileExists
        If a file or an ``xsdir`` entry is in the way and ``replace`` is false.
    ValueError
        If an argument is out of range.
    """
    source, out_dir = Path(source).resolve(), Path(out_dir).resolve()
    temperatures = sorted({float(t) for t in temperatures})
    if not outputs or set(outputs) - {"ace", "gnds", "evaluation"}:
        raise ValueError(f"outputs must be of 'ace', 'gnds' and 'evaluation', got {outputs!r}")
    processes = bool(set(outputs) - {"evaluation"})
    if processes and not temperatures or not all(0 < t < float("inf") for t in temperatures):
        raise ValueError("temperatures: at least one, in kelvin and above zero")
    if not 0 < accuracy < 1:
        raise ValueError(f"accuracy must be between 0 and 1, got {accuracy!r}")
    if not (0 <= first_suffix and first_suffix + max(len(temperatures), 1) - 1 <= 99):
        raise ValueError("the ZAID suffixes must stay between 0 and 99")
    if lowest_energy is not None and not (broaden_thresholds and 0 < lowest_energy < float("inf")):
        raise ValueError("lowest_energy goes with broaden_thresholds, in eV and above zero")
    if gnds_version is not None and gnds_version not in GNDS_VERSIONS:
        raise ValueError(f"gnds_version must be one of {', '.join(GNDS_VERSIONS)}, got {gnds_version!r}")
    kind = check_source(source)
    if kind == "gnds" and "evaluation" in outputs:
        raise FudgeError(f"{source.name} is a GNDS file already")
    fudge = fudge or find_fudge()

    steps = _Steps(fudge, progress, log_line, cancelled)
    result = FudgeResult(temperatures=temperatures, fudge_version=fudge.version)

    out_dir.mkdir(parents=True, exist_ok=True)
    steps.note(f"FUDGE {fudge.version}: {source.name}")
    # Beside the result, not in the system's temporary folder: a processed file can take hundreds of MB, and moving it is free.
    with tempfile.TemporaryDirectory(prefix=".fudge-", dir=out_dir, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        kept_evaluation, kept_gnds = (out_dir / f"{_plain_name(source)}{end}" for end in (".gnds.xml", ".processed.gnds.xml"))
        if not replace:
            for file in ([kept_evaluation] if "evaluation" in outputs else []) + ([kept_gnds] if "gnds" in outputs else []):
                _refuse_existing(file, _covariances_of(file))
        # Its own names: FUDGE takes arguments that start with a dash for options, and puts the name of the source in the files.
        gnds, processed = work / "evaluation.xml", work / "processed.xml"
        if kind == "endf":
            steps.tell("translate", None)
            shutil.copyfile(source, work / "evaluation.endf")
            said = steps.run("endf2gnds", [
                "evaluation.endf", gnds.name,
                # They take no part in an ACE table.
                *(["--skipCovariances"] if set(outputs) == {"ace"} else []),
                *(["--skipBadData"] if skip_bad_data else []),
                *(["--formatVersion", gnds_version] if gnds_version and "evaluation" in outputs else [])], work, gnds)
            result.warnings = _oddities(said)
        else:
            shutil.copyfile(source, gnds)
            if "gnds" in outputs:
                _copy_covariances(source, work)
        if "ace" in outputs and not replace:
            target = _gnds_root(gnds, "target")
            _refuse_existing(*(out_dir / "ace" / f"n-{target}.{first_suffix + i:02d}.ace" for i in range(len(temperatures))))
        # FUDGE works in MeV.
        choices = [*(["--heatBelowThreshold"] if broaden_thresholds else []),
                   *(["--heatingEnergyMinimum", repr(lowest_energy * 1e-6)] if lowest_energy is not None else []),
                   *(["--formatVersion", gnds_version] if gnds_version else [])]
        if processes:
            steps.run("process", [
                "-mc", "-vv", *(part for t in temperatures for part in ("-t", repr(t))), "--temperatureUnit", "K",
                "--reconAccuracy", repr(accuracy), "--cullProcessedData", *choices, gnds.name, processed.name], work, processed)
        if "ace" in outputs:
            steps.tell("ace", None)
            ace = work / "ace"
            ace.mkdir()
            steps.run("toace", [str(processed), "-o", ".", "-i", str(first_suffix)], ace, ace / "xsdir")
            tables = sorted(ace.glob("*.ace"))
            result.ace, result.xsdir = _keep_ace(tables, ace, out_dir / "ace", temperatures, replace, steps.log)
        if "gnds" in outputs:
            result.gnds = _keep_gnds(processed, kept_gnds)
        if "evaluation" in outputs:
            result.evaluation = _keep_gnds(gnds, kept_evaluation)
    result.log = "\n".join(steps.log)
    return result


def _oddities(said: Sequence[str]) -> List[str]:
    """What the translation from ENDF-6 found odd in the file."""
    return [line.strip() for line in said if line.strip() and not _DEBUG.match(line)]


def reconstruct_with_fudge(source: Union[str, os.PathLike], pendf: Union[str, os.PathLike], *, fudge: Optional[FudgeInstall] = None,
                           accuracy: float = 1e-3, skip_bad_data: bool = False, replace: bool = False,
                           progress: Optional[Callable[[str, Optional[float]], None]] = None,
                           log_line: Optional[Callable[[str], None]] = None,
                           cancelled: Optional[Callable[[], bool]] = None) -> FudgeResult:
    """Reconstruct the cross sections of an incident-neutron evaluation at 0 K with FUDGE, and write them as a PENDF.

    FUDGE translates the evaluation to GNDS, if it is ENDF-6, and reconstructs its resonances; nothing else is
    processed. FUDGE writes no PENDF: kika writes it from FUDGE's tables.

    Parameters
    ----------
    source
        The evaluation, ENDF-6 or GNDS.
    pendf
        The file to write. Its folder is created.
    fudge, skip_bad_data, log_line, cancelled
        As in :func:`process_with_fudge`.
    accuracy
        Relative accuracy of the linear interpolation between the points of the tables.
    replace
        Write over *pendf* if it is there already.
    progress
        Called as ``progress(stage, None)`` when a stage starts: ``"translate"``, ``"reconstruct"`` and ``"pendf"``.

    Returns
    -------
    FudgeResult
        With ``pendf``, at the temperature 0.

    Raises
    ------
    FudgeError
        If the file is not one that FUDGE processes, or FUDGE stops.
    FudgeFileExists
        If *pendf* is there and ``replace`` is false.
    ValueError
        If *accuracy* is out of range.
    """
    source, pendf = Path(source).resolve(), Path(pendf).resolve()
    if not 0 < accuracy < 1:
        raise ValueError(f"accuracy must be between 0 and 1, got {accuracy!r}")
    kind = check_source(source)
    if not replace:
        _refuse_existing(pendf)
    fudge = fudge or find_fudge()
    steps = _Steps(fudge, progress, log_line, cancelled)
    result = FudgeResult(temperatures=[0.0], fudge_version=fudge.version)
    pendf.parent.mkdir(parents=True, exist_ok=True)
    steps.note(f"FUDGE {fudge.version}: {source.name}, 0 K")
    with tempfile.TemporaryDirectory(prefix=".fudge-", dir=pendf.parent, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        gnds, tables = work / "evaluation.xml", work / "reconstructed.xml"
        if kind == "endf":
            steps.tell("translate", None)
            shutil.copyfile(source, work / "evaluation.endf")
            result.warnings = _oddities(steps.run("endf2gnds", ["evaluation.endf", gnds.name, "--skipCovariances",
                                                                *(["--skipBadData"] if skip_bad_data else [])], work, gnds))
        else:
            shutil.copyfile(source, gnds)
        steps.run("reconstruct", [gnds.name, tables.name, repr(accuracy)], work, tables)
        steps.tell("pendf", None)
        _write_pendf(tables, work / "result.pendf", source if kind == "endf" else None, steps.log)
        os.replace(work / "result.pendf", pendf)
    result.pendf, result.log = pendf, "\n".join(steps.log)
    return result


def _write_pendf(tables: Path, pendf: Path, tape: Optional[Path], log: List[str]) -> None:
    from kika._read import read
    from kika.endf.writers.pointwise import writeProcessedPendf

    mat, sums = None, set()
    if tape:
        with open(tape, encoding="ascii", errors="replace") as f:
            for line in f:
                if mat is None and line[70:75] == " 1451":
                    mat = int(line[66:70])
                # FUDGE drops these sums of its evaluation, which the resonances reach.
                if line[70:75] in (" 3  3", " 3 27"):
                    sums.add(int(line[72:75]))
    try:
        writeProcessedPendf(read(tables), pendf, [0.0], mat=mat, sums=sorted(sums))
    except ValueError as error:
        raise FudgeError(f"The cross sections of FUDGE do not go in a PENDF: {error}", "\n".join(log)) from error


def _refuse_existing(*files: Path) -> None:
    for file in files:
        if file.exists():
            raise FudgeFileExists(f"{file.parent} already has {file.name}")


#: The other file of the pair that an evaluation and its covariances are. It stands before the data.
_EXTERNAL = re.compile(rb'(<externalFile\b[^>]*\blabel="(?:covariances|reactions)"[^>]*\bpath=")([^"]*)(")([^>]*>)')
_HEAD = 1 << 16


def _covariances_of(gnds: Path) -> Path:
    """Where FUDGE and kika write the covariances of a GNDS file."""
    return gnds.parent / "Covariances" / f"{gnds.name[:-len('.xml')]}-covar.xml"


def _point_to(file: Path, path: str, checksum: Optional[str] = None) -> None:
    """Change the path that a file of the pair has of the other, and its checksum."""
    def pointed(found):
        rest = found[4]
        if checksum:
            rest = re.sub(rb'checksum="[^"]*"', f'checksum="{checksum}"'.encode(), rest)
        return found[1] + escape(path, {'"': "&quot;"}).encode() + found[3] + rest
    changed = file.with_name(file.name + ".new")
    with open(file, "rb") as old, open(changed, "wb") as new:
        new.write(_EXTERNAL.sub(pointed, old.read(_HEAD), count=1))
        shutil.copyfileobj(old, new)
    os.replace(changed, file)


def _keep_gnds(made: Path, kept: Path) -> Path:
    """Move a GNDS file and its covariances to their names, which each states of the other."""
    covariances, kept_covariances = _covariances_of(made), _covariances_of(kept)
    if covariances.is_file():
        _point_to(covariances, f"../{kept.name}")
        with open(covariances, "rb") as f:
            checksum = hashlib.file_digest(f, "sha1").hexdigest()
        _point_to(made, f"Covariances/{kept_covariances.name}", checksum)
        kept_covariances.parent.mkdir(exist_ok=True)
        os.replace(covariances, kept_covariances)
    os.replace(made, kept)
    return kept


def _copy_covariances(source: Path, work: Path) -> None:
    """Put the covariances of a GNDS file where its copy in ``work`` looks for them."""
    with open(source, "rb") as f:
        found = _EXTERNAL.search(f.read(_HEAD))
    path = Path(unescape(found[2].decode("utf-8", "replace"), {"&quot;": '"'})) if found else None
    if path and not path.is_absolute() and ".." not in path.parts and (source.parent / path).is_file():
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.parent / path, work / path)


def _keep_ace(tables: List[Path], made: Path, kept: Path, temperatures: Sequence[float], replace: bool,
              log: List[str]) -> Tuple[List[Path], Path]:
    from kika.ace.xsdir import XsdirEntryExists, add_xsdir_entry

    held = [_ace_temperature(table) for table in tables]
    if len(held) != len(temperatures) or any(abs(a / t - 1) > 1e-3 for a, t in zip(held, temperatures)):
        raise FudgeError(f"FUDGE wrote ACE tables at {held} K, not at {list(temperatures)} K", "\n".join(log))
    kept.mkdir(exist_ok=True)
    try:
        for line in (made / "xsdir").read_text(encoding="utf-8").splitlines():
            if line.strip():
                add_xsdir_entry(kept / "xsdir", " ".join(line.split()), replace=replace)
    except XsdirEntryExists as error:
        raise FudgeFileExists(str(error)) from None
    for table in tables:
        os.replace(table, kept / table.name)
    return [kept / table.name for table in tables], kept / "xsdir"


def _gnds_root(gnds: Path, attribute: str) -> str:
    with open(gnds, encoding="utf-8", errors="replace") as f:
        found = re.search(rf'<reactionSuite\b[^>]*\b{attribute}="([^"]*)"', f.read(4096))
    return found.group(1) if found else ""


def _plain_name(source: Path) -> str:
    return re.sub(r"(\.gnds)?\.(xml|endf|dat|txt)$", "", source.name, flags=re.IGNORECASE)
