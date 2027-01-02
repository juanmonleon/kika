"""Run FRENDY on an ENDF-6 evaluation: ACE, PENDF and multigroup files out.

FRENDY (https://rpg.jaea.go.jp/main/en/program_frendy/) is the processing code of the Japan Atomic Energy Agency.
kika neither has nor needs it: :func:`process_with_frendy` starts the program with an input of its own
format, not the NJOY one it also reads, once per temperature.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from kika._programs import no_window, run_printing

__all__ = ["GROUP_FORMATS", "FrendyCancelled", "FrendyError", "FrendyFileExists", "FrendyInstall", "FrendyResult", "check_source", "find_frendy",
           "process_with_frendy", "reconstruct_with_frendy"]

_BOLTZMANN_MEV_PER_K = 8.617333262e-11
_NEUTRON_SUBLIBRARY = 10
_THERMAL_SUBLIBRARY = 12
#: The formats of the multigroup files, and the ending of each.
GROUP_FORMATS = {"gendf": ".gendf", "matxs": ".matxs"}

#: The flux that weighs the groups, in FRENDY's words; the numbers are the ends of its parts, in eV.
_FLUXES = {
    "thermal": "fission+1/e+maxwell 2.0e7 1.0e-5 1.29e6 8.2e5 0.1",
    "fast": "fission+1/e+maxwell 2.0e7 1.0e-5 1.29e6 8.2e5 1.0e-5",
    "slowing_down": "1/e",
    "constant": "const",
}

#: What opens each part of FRENDY's output, and the stage it is.
_STAGES = {
    "Resonance reconstruct calculation": "reconstruct", "Doppler broadening calculation": "heat",
    "Probability Table calculation": "tables", "Thermal scattering xs calculation": "scatter",
    "Ace file generation": "ace", "Input data for FRENDY/MG": "groups",
}
_BANNER = re.compile(r"[*=]{10,} ([A-Z].*?) [*=]{10,}")
_DONE = "FRENDY CALCULATION STATUS: NORMAL TERMINATION"

#: By nuclide, what the notes of FRENDY 2.05 say that it does with its evaluation of ENDF/B-VIII.1.
_KNOWN_BAD = {
    14029: "gives wrong cross sections", 45103: "gives wrong cross sections", 94239: "gives wrong cross sections",
    38088: "stops",
}
_KNOWN_BAD_VERSION = "2.05"


#: Cautions that say what FRENDY does with most evaluations, or of the names kika gives it.
_ROUTINE = re.compile(r"maximum energy is modified to the upper limit of the resonance region|"
                      r"material has no unresolved resonance data|mass number of material data \(moderator_za_data")


class FrendyError(RuntimeError):
    """FRENDY is missing, refused the file or stopped. ``log`` holds what it printed."""

    def __init__(self, message: str, log: str = ""):
        super().__init__(message)
        self.log = log


class FrendyCancelled(FrendyError):
    """The caller asked to stop."""


class FrendyFileExists(FrendyError):
    """A file to write is there already, and ``replace`` was not asked for."""


@dataclass(frozen=True)
class FrendyInstall:
    """A FRENDY that starts: its program and its version."""

    program: str
    version: str


@dataclass
class FrendyResult:
    """What a run wrote. ``ace``, ``gendf`` and ``matxs`` go from the lowest temperature to the highest, as ``temperatures``.

    ``log`` holds the input of each run of FRENDY and what it printed, one temperature after another.
    ``warnings`` are FRENDY's own cautions.
    """

    temperatures: List[float]
    pendf: Optional[Path] = None
    ace: List[Path] = field(default_factory=list)
    gendf: List[Path] = field(default_factory=list)
    matxs: List[Path] = field(default_factory=list)
    xsdir: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)
    log: str = ""
    frendy_version: str = ""


def _environment() -> Dict[str, str]:
    # One run per temperature already fills the machine.
    return dict(os.environ, OMP_NUM_THREADS="1")


def find_frendy(program: Union[str, os.PathLike, None] = None, *, timeout: float = 60.0) -> FrendyInstall:
    """Start FRENDY once and say which one it is.

    Parameters
    ----------
    program
        The program, or the folder that holds it (``frendy.exe`` or ``frendy``). By default, the one in the ``PATH``.
    timeout
        Seconds to wait for it.

    Raises
    ------
    FrendyError
        If it does not start, with the reason.
    """
    names = ("frendy.exe", "frendy")
    if program is None:
        found = next(filter(None, map(shutil.which, names)), None)
        if not found:
            raise FrendyError("There is no FRENDY in the PATH")
        path = Path(found)
    else:
        path = Path(program).expanduser().absolute()
        if path.is_dir():
            inside = next((path / d / n for d in ("", "main", "frendy/main") for n in names if (path / d / n).is_file()), None)
            if inside is None:
                raise FrendyError(f"There is no FRENDY in {path}. Choose its program, frendy.exe.")
            path = inside
        elif not path.is_file():
            raise FrendyError(f"There is no file {path}")
    try:
        # With nothing to do it says who it is and ends with an error.
        done = subprocess.run([str(path)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, stdin=subprocess.DEVNULL, **no_window())
    except subprocess.TimeoutExpired:
        raise FrendyError(f"{path.name} did not answer in {timeout:g} s") from None
    except OSError as error:
        raise FrendyError(f"{path} does not start: {error}") from None
    version = re.search(r"Version : (\d+(?:\.\d+)+)", done.stdout)
    if not version or "FRENDY" not in done.stdout:
        raise FrendyError(f"{path.name} is not FRENDY", done.stdout + done.stderr)
    # 2.05.000 is the release 2.05.
    return FrendyInstall(str(path), re.sub(r"\.0+$", "", version[1]))


def _header(source: Path):
    from kika._identify import identify
    from kika._read import UnknownFormatError
    from kika.library_index import _endf_header

    if not source.is_file():
        raise FrendyError(f"There is no file {source}")
    try:
        kind = identify(source)
    except UnknownFormatError:
        kind = None
    with open(source, encoding="utf-8", errors="replace") as f:
        head = f.read(4096)
    header = _endf_header(head) if kind == "endf" else None
    if header is None:
        raise FrendyError(f"FRENDY processes ENDF-6 evaluations; {source.name} is not one")
    lines = [line for line in head.splitlines() if line[70:75] == " 1451"]
    # LRP, then the library (NLIB), its version (NVER) and its release (LREL).
    words = [lines[0][22:33], lines[0][44:55], lines[2][55:66], lines[2][22:33]]
    lrp, *library = (int(w) if w.strip().lstrip("-").isdigit() else 0 for w in words)
    return header, lrp, tuple(library)


def check_source(source: Union[str, os.PathLike]) -> str:
    """Whether :func:`process_with_frendy` takes a file, from its header alone.

    Returns ``"neutron"`` or ``"thermal"``, the kind of its data.

    Raises
    ------
    FrendyError
        With the reason, if it is not an ENDF-6 evaluation of incident neutrons nor a thermal scattering law, or
        it is one that FRENDY is known to process wrongly: those of ENDF/B-VIII.1 that the notes of its version 2.05 name.
    """
    source = Path(source)
    (za, _, _, _, sublibrary, _), lrp, library = _header(source)
    if sublibrary == _THERMAL_SUBLIBRARY:
        return "thermal"
    if sublibrary != _NEUTRON_SUBLIBRARY:
        raise FrendyError(f"{source.name} is not an incident-neutron evaluation nor a thermal scattering law")
    if lrp == 2:
        raise FrendyError(f"{source.name} is a PENDF: FRENDY starts from the evaluation")
    if library == (0, 8, 1) and za in _KNOWN_BAD:
        raise FrendyError(f"With this evaluation of ENDF/B-VIII.1, FRENDY {_KNOWN_BAD_VERSION} {_KNOWN_BAD[za]}, as its own notes say")
    return "neutron"


def _bounds(groups: Union[str, Sequence[float]]) -> List[float]:
    from kika.energy_grids import grids
    from kika.processing.groups import checked_structure

    if isinstance(groups, str):
        if not isinstance(getattr(grids, groups, None), (list, tuple)):
            raise ValueError(f"unknown group structure: {groups!r}")
        groups = [float(f"{e * 1e6:.9g}") for e in getattr(grids, groups)]
    return [float(e) for e in checked_structure(groups)]


def _in_lines(values: Sequence[float]) -> str:
    texts = [f"{v:.8e}" for v in values]
    return "\n    ".join(" ".join(texts[i:i + 6]) for i in range(0, len(texts), 6))


def process_with_frendy(source: Union[str, os.PathLike], out_dir: Union[str, os.PathLike], temperatures: Sequence[float],
                        *, frendy: Optional[FrendyInstall] = None, outputs: Sequence[str] = ("ace",), accuracy: float = 1e-3,
                        first_suffix: int = 0, unresolved_tables: bool = True,
                        groups: Union[str, Sequence[float]] = "ECCO33", flux: str = "thermal", legendre_order: int = 3,
                        table: Optional[str] = None, nuclides: Optional[Sequence[str]] = None,
                        workers: Optional[int] = None, replace: bool = False,
                        progress: Optional[Callable[[str, Optional[float]], None]] = None,
                        log_line: Optional[Callable[[str], None]] = None,
                        cancelled: Optional[Callable[[], bool]] = None) -> FrendyResult:
    """Process an ENDF-6 evaluation with FRENDY: of incident neutrons, or a thermal scattering law.

    Its ACE tables have the production of photons and, on request, the probability tables of the unresolved range.
    Their heating numbers are zero: FRENDY does not compute them. In nuclides without resonances (H-1, O-16), the 2.05 that
    JAEA publishes also loses part of the cross section in the last keV of the evaluation, half of it at the last energy.

    Parameters
    ----------
    source
        The evaluation.
    out_dir
        Where the files go. It is created.
    temperatures
        In kelvin, above zero. Each one is a run of FRENDY of its own. Of a thermal scattering law, those it has;
        with none, all of them.
    frendy
        The FRENDY to run, from :func:`find_frendy`. By default, the one in the ``PATH``.
    outputs
        One or more of ``"ace"``, a table for each temperature in ``out_dir/ace``, added to the ``xsdir`` there; ``"pendf"``,
        ``out_dir/<nuclide>.pendf``, with a material for each temperature; and ``"gendf"`` and ``"matxs"``, multigroup files for
        deterministic transport, one for each temperature in ``out_dir/multigroup``. A thermal scattering law only goes to ACE.
    accuracy
        Relative accuracy of the reconstruction of the resonances and of the Doppler broadening.
    first_suffix
        ZAID suffix of the lowest temperature, 0 to 99; the next ones follow it. The tables of a scattering law have
        those of :func:`kika.process`.
    unresolved_tables
        Compute the probability tables of the unresolved range for the ACE table. They can take most of the time.
    groups
        Of the multigroup files: a structure of :mod:`kika.energy_grids`, by its name, or the bounds in eV, increasing.
    flux
        The one that weighs the groups: ``"thermal"``, a Maxwellian at the temperature of the material up to 0.1 eV, 1/E up to
        820 keV and a fission spectrum above; ``"fast"``, the same without the Maxwellian; ``"slowing_down"``, 1/E; or ``"constant"``.
    legendre_order
        Highest order of the scattering matrices, 0 to 9.
    table
        Of a scattering law, the name of its table: one of OpenMC's (``"c_H_in_H2O"``) or, with *nuclides*, any other.
        By default, the one of the material the file says.
    nuclides
        Of a scattering law, those the table is for (``["Zr90"]``). By default, those OpenMC gives that name.
    workers
        Temperatures processed at once. By default, half the processors, four at most.
    replace
        Write over the files and the ``xsdir`` entries that are there already. Without it, one in the way
        stops the run before FRENDY starts.
    progress
        Called as ``progress(stage, temperature)`` when a stage starts: ``"reconstruct"``, ``"heat"``, ``"tables"``,
        ``"scatter"`` (the thermal law), ``"ace"`` and ``"groups"``. With several workers, from several threads.
    log_line
        Called with each line that FRENDY prints, after the temperature in brackets when there are several.
    cancelled
        Asked a few times per second; when it returns true FRENDY is stopped and :class:`FrendyCancelled` raised.

    Returns
    -------
    FrendyResult

    Raises
    ------
    FrendyError
        If the file is not one that FRENDY processes, or FRENDY stops or does not write what was asked.
    FrendyFileExists
        If a file or an ``xsdir`` entry is in the way and ``replace`` is false.
    ValueError
        If an argument is out of range.
    """
    source, out_dir = Path(source).resolve(), Path(out_dir).resolve()
    temperatures = sorted({float(t) for t in temperatures})
    if not outputs or set(outputs) - {"ace", "pendf", *GROUP_FORMATS}:
        raise ValueError(f"outputs must be of 'ace', 'pendf', 'gendf' and 'matxs', got {outputs!r}")
    if not all(0 < t < float("inf") for t in temperatures):
        raise ValueError("temperatures: in kelvin and above zero")
    if not 0 < accuracy < 1:
        raise ValueError(f"accuracy must be between 0 and 1, got {accuracy!r}")
    if not (0 <= first_suffix and first_suffix + max(len(temperatures), 1) - 1 <= 99):
        raise ValueError("the ZAID suffixes must stay between 0 and 99")
    if flux not in _FLUXES:
        raise ValueError(f"flux must be one of {', '.join(_FLUXES)}, got {flux!r}")
    if not 0 <= legendre_order <= 9:
        raise ValueError(f"legendre_order must be between 0 and 9, got {legendre_order!r}")
    kind = check_source(source)
    if kind == "thermal":
        if set(outputs) != {"ace"}:
            raise ValueError("a thermal scattering law only goes to ACE")
        job = _thermal(source, temperatures, table, nuclides)
    else:
        if not temperatures:
            raise ValueError("temperatures: at least one")
        by_group = [f for f in GROUP_FORMATS if f in outputs]
        job = _neutron(source, temperatures, first_suffix, "ace" in outputs, unresolved_tables, by_group and [
            f"mg_edit_option ( {' '.join(f.upper() for f in by_group)} )", "mg_file_name groups", f"legendre_order {legendre_order}",
            f"mg_structure (\n    {_in_lines(_bounds(groups))} )", f"mg_weighting_spectrum ( {_FLUXES[flux]} )"], "pendf" in outputs)
    kept = {(output, t): job.file(output, t, out_dir) for output in outputs for t in job.temperatures}
    if not replace:
        for file in kept.values():
            if file.exists():
                raise FrendyFileExists(f"{file.parent} already has {file.name}")
        if "ace" in outputs:
            _refuse_entries(out_dir / "ace" / "xsdir", job.tables.values())
    frendy = frendy or find_frendy()

    result = FrendyResult(temperatures=job.temperatures, frendy_version=frendy.version)
    several = len(job.temperatures) > 1
    lock, failed = threading.Lock(), threading.Event()
    logs: Dict[float, List[str]] = {t: [] for t in job.temperatures}

    def run(t: float) -> List[str]:
        def on_line(line: str) -> None:
            logs[t].append(line)
            with lock:
                if log_line:
                    log_line(f"[{t:g} K] {line}" if several and line else line)
                stage = _BANNER.fullmatch(line.strip())
                if progress and stage and stage[1] in _STAGES and (stage[1] != "Probability Table calculation" or job.computes_tables):
                    progress(_STAGES[stage[1]], t)
        if failed.is_set():
            return []
        folder = work / f"{t:g}"
        folder.mkdir()
        text = job.input(t, accuracy)
        (folder / "input.txt").write_text(text, encoding="ascii", newline="\n")
        for line in [f"FRENDY {frendy.version}: {source.name}, {t:g} K", *text.splitlines()]:
            on_line(line)
        for name, content in job.beside.items():
            (folder / name).write_text(content, encoding="ascii", newline="\n")
        shutil.copyfile(source, folder / job.copy)
        code, printed = run_printing([frendy.program, "input.txt"], folder, on_line,
                                     lambda: failed.is_set() or bool(cancelled and cancelled()), _environment())
        if code is None:
            return []
        if not _ended_well(code, printed):
            failed.set()
            raise FrendyError(f"FRENDY stopped{f' at {t:g} K' if several else ''}: {_fatal(printed)}", "\n".join(logs[t]))
        return printed

    out_dir.mkdir(parents=True, exist_ok=True)
    # Beside the result, not in the system's temporary folder: the files can take hundreds of MB, and moving them is free.
    with tempfile.TemporaryDirectory(prefix=".frendy-", dir=out_dir, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        with ThreadPoolExecutor(workers or max(1, min(4, (os.cpu_count() or 1) // 2))) as pool:
            runs = [pool.submit(run, t) for t in job.temperatures]
        error = next((r.exception() for r in runs if r.exception()), None)
        text = "\n".join(line for t in job.temperatures for line in logs[t])
        if error:
            raise error
        if cancelled and cancelled() or any(not r.result() for r in runs):
            raise FrendyCancelled("Cancelled", text)
        result.warnings = list(dict.fromkeys(w for r in runs for w in _cautions(r.result())))
        made = {}
        for output, t in kept:
            found = sorted((work / f"{t:g}").glob(job.made[output]))
            if len(found) != 1:
                raise FrendyError(f"FRENDY did not write the {output.upper()} file at {t:g} K", text)
            made[output, t] = found[0]
        if "ace" in outputs:
            (out_dir / "ace").mkdir(exist_ok=True)
            result.xsdir = out_dir / "ace" / "xsdir"
            for t in job.temperatures:
                result.ace.append(_keep_ace(made["ace", t], kept["ace", t], job.tables[t], t, result.xsdir, replace))
        for output in GROUP_FORMATS:
            for t in job.temperatures if output in outputs else ():
                kept[output, t].parent.mkdir(exist_ok=True)
                os.replace(made[output, t], kept[output, t])
                getattr(result, output).append(kept[output, t])
        if "pendf" in outputs:
            for t in job.temperatures:
                _drop_false_start(made["pendf", t])
            result.pendf = kept["pendf", job.temperatures[0]]
            _join_materials([made["pendf", t] for t in job.temperatures], result.pendf)
    result.log = text
    return result


def _drop_false_start(pendf: Path) -> None:
    """Take the second point off the tables of MF3 that state their first energy twice.

    FRENDY writes a point of 1.005e-5 eV as 1.0e-5, beside the one that is there, so a table starts with a step that is
    not in the evaluation (0.25 % in the capture of Al-27), and no energy before it to read the first value from.
    """
    lines = pendf.read_text(encoding="ascii", errors="replace").splitlines()
    kept: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line[70:72] != " 3" or line[72:75].strip() in ("", "0"):
            kept.append(line)
            i += 1
            continue
        end = i
        while end < len(lines) and lines[end][70:75] == line[70:75]:
            end += 1
        kept.extend(_one_start(lines[i:end]))
        i = end
    if kept != lines:
        pendf.write_text("\n".join(kept) + "\n", encoding="ascii", newline="\n")


def _one_start(section: List[str]) -> List[str]:
    """A section of MF3 whose first energy is there once."""
    regions, points = int(section[1][44:55]), int(section[1][55:66])
    first = 2 + (regions + 2) // 3
    if points < 3 or section[first][:11] != section[first][22:33]:
        return section
    data = "".join(line[:66] for line in section[first:])[:22 * points]
    data = data[:22] + data[44:]
    ranges = "".join(line[:66] for line in section[2:first])[:22 * regions]
    ranges = "".join(f"{int(ranges[k:k + 11]) - 1:11d}{ranges[k + 11:k + 22]}" for k in range(0, len(ranges), 22))
    body = [section[0][:66], f"{section[1][:55]}{points - 1:11d}"]
    body += [text[k:k + 66].ljust(66) for text in (ranges, data) for k in range(0, len(text), 66)]
    return [f"{text}{section[0][66:75]}{n:5d}" for n, text in enumerate(body, 1)]


def _ended_well(code: int, printed: Sequence[str]) -> bool:
    return code == 0 and any(_DONE in line for line in printed[-10:])


def reconstruct_with_frendy(source: Union[str, os.PathLike], pendf: Union[str, os.PathLike], *, frendy: Optional[FrendyInstall] = None,
                            accuracy: float = 1e-3, replace: bool = False,
                            progress: Optional[Callable[[str, Optional[float]], None]] = None,
                            log_line: Optional[Callable[[str], None]] = None,
                            cancelled: Optional[Callable[[], bool]] = None) -> FrendyResult:
    """Reconstruct the cross sections of an incident-neutron evaluation at 0 K with FRENDY, and write them as a PENDF.

    Only the first stage of FRENDY runs: the resonances and the background of MF3, as tables with linear interpolation.

    Parameters
    ----------
    source
        The evaluation, ENDF-6.
    pendf
        The file to write. Its folder is created.
    frendy, log_line, cancelled
        As in :func:`process_with_frendy`.
    accuracy
        Relative accuracy of the linear interpolation between the points of the tables.
    replace
        Write over *pendf* if it is there already.
    progress
        Called as ``progress("reconstruct", None)`` when FRENDY starts.

    Returns
    -------
    FrendyResult
        With ``pendf``, at the temperature 0.

    Raises
    ------
    FrendyError
        If the file is not one that FRENDY processes, or FRENDY stops or does not write the PENDF.
    FrendyFileExists
        If *pendf* is there and ``replace`` is false.
    ValueError
        If *accuracy* is out of range.
    """
    source, pendf = Path(source).resolve(), Path(pendf).resolve()
    if not 0 < accuracy < 1:
        raise ValueError(f"accuracy must be between 0 and 1, got {accuracy!r}")
    if check_source(source) != "neutron":
        raise FrendyError(f"{source.name} is a thermal scattering law: it has no resonances")
    if pendf.exists() and not replace:
        raise FrendyFileExists(f"{pendf.parent} already has {pendf.name}")
    frendy = frendy or find_frendy()
    log: List[str] = []

    def on_line(line: str) -> None:
        log.append(line)
        if log_line:
            log_line(line)

    text = "\n  ".join(["ace_fast_mode", "nucl_file_name evaluation.endf", f"error {accuracy!r}",
                        "write_pendf_resonance_reconstruction yes", "pendf_file_name_resonance_reconstruction result.pendf",
                        *(f"process_{stage} no" for stage in ("doppler_broadening", "gas_production", "prob_table", "ace"))]) + "\n"
    pendf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".frendy-", dir=pendf.parent, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        (work / "input.txt").write_text(text, encoding="ascii", newline="\n")
        shutil.copyfile(source, work / "evaluation.endf")
        for line in [f"FRENDY {frendy.version}: {source.name}, 0 K", *text.splitlines()]:
            on_line(line)
        if progress:
            progress("reconstruct", None)
        code, printed = run_printing([frendy.program, "input.txt"], work, on_line, cancelled, _environment())
        if code is None:
            raise FrendyCancelled("Cancelled", "\n".join(log))
        if not _ended_well(code, printed):
            raise FrendyError(f"FRENDY stopped: {_fatal(printed)}", "\n".join(log))
        if not (work / "result.pendf").is_file():
            raise FrendyError("FRENDY did not write the PENDF", "\n".join(log))
        _drop_false_start(work / "result.pendf")
        os.replace(work / "result.pendf", pendf)
    return FrendyResult(temperatures=[0.0], pendf=pendf, warnings=list(dict.fromkeys(_cautions(printed))), log="\n".join(log),
                        frendy_version=frendy.version)


@dataclass
class _Job:
    """What each run is told, and where its files are and go."""

    temperatures: List[float]
    #: The names of the tables in the ACE files, by temperature.
    tables: Dict[float, str]
    name: str
    mode: str
    #: The name of the copy of the source.
    copy: str
    options: List[str]
    made: Dict[str, str]
    title: str
    beside: Dict[str, str] = field(default_factory=dict)
    computes_tables: bool = False

    def input(self, t: float, accuracy: float) -> str:
        suffix = self.tables[t].rpartition(".")[2][:2]
        lines = [self.mode, *self.options, f"temp {t!r}", f"error {accuracy!r}", f"suffix_id 0.{suffix}",
                 f'ace_label_data "{self.title}, {t:g} K"']
        return "\n  ".join(lines) + "\n"

    def file(self, output: str, t: float, out_dir: Path) -> Path:
        if output == "pendf":
            return out_dir / f"{self.name}.pendf"
        if output == "ace":
            return out_dir / "ace" / f"{self.name}.{self.tables[t].rpartition('.')[2]}.ace"
        return out_dir / "multigroup" / f"{self.name}.{t:g}K{GROUP_FORMATS[output]}"


def _title(name: str, source: Path) -> str:
    # Its input has comments and lists: no marks of them in a name.
    return f"{name} from {re.sub(r'[^A-Za-z0-9_.+-]', '_', source.name)[:30]}, FRENDY"


def _neutron(source: Path, temperatures: List[float], first_suffix: int, ace: bool, unresolved: bool, multigroup: List[str], pendf: bool) -> _Job:
    from kika._utils import zaid_to_symbol

    (za, _, _, isomer, _, _), _, _ = _header(source)
    name = zaid_to_symbol(za) + (f"m{isomer}" if isomer else "")
    # An isomer as MCNP reads it, and as kika's own tables have it.
    zaid = za + (300 + 100 * isomer if isomer else 0)
    options = ["nucl_file_name evaluation.endf"]
    if not unresolved or not (ace or multigroup):
        options.append("process_prob_table no")
    if pendf:
        options += ["write_pendf_gas yes", "pendf_file_name_gas result.pendf"]
    if multigroup:
        # It writes the ACE table too, with the name of its source.
        options += multigroup
    elif ace:
        options.append("ace_file_name evaluation.endf.ace")
    else:
        options.append("process_ace no")
    return _Job(temperatures, {t: f"{zaid}.{first_suffix + i:02d}c" for i, t in enumerate(temperatures)}, name,
                "mg_neutron_mode" if multigroup else "ace_fast_mode", "evaluation.endf", options,
                {"ace": "evaluation.endf.ace", "pendf": "result.pendf", "gendf": "groups_GENDF_*.mg", "matxs": "groups_MATXS_*.mg"},
                _title(name, source), computes_tables=unresolved and (ace or bool(multigroup)))


def _thermal(source: Path, temperatures: List[float], table: Optional[str], nuclides: Optional[Sequence[str]]) -> _Job:
    from kika._constants import ZAID_TO_ENDF_MAT
    from kika._process import ProcessingRouteError, thermal_table_name
    from kika._utils import symbol_to_zaid
    from kika.endf import read_endf
    from kika.hdf5.thermal_names import THERMAL_DATA
    from kika.tsl.ace_writer import ace_thermal_name, thermal_extensions

    law = read_endf(source, mf_numbers=[1, 7]).files[7].sections.get(4)
    if law is None:
        raise FrendyError(f"{source.name} has no inelastic scattering law")
    if not table:
        try:
            table = thermal_table_name(source)
        except ProcessingRouteError as error:
            raise FrendyError(str(error).replace("name=", "table=")) from error
    zaids = [symbol_to_zaid(n) for n in nuclides] if nuclides else list(THERMAL_DATA[table].zaids) if table in THERMAL_DATA else None
    if not zaids:
        raise ValueError(f"{table!r} is not one of OpenMC's tables: nuclides must say which it is for")
    held = [float(t) for t in law.temperatures]
    asked = []
    for t in temperatures or held:
        near = min(held, key=lambda h: abs(h - t))
        if abs(near - t) > 1e-3 * t:
            raise FrendyError(f"{source.name} has no scattering law at {t:g} K, only at {', '.join(f'{h:g}' for h in held)} K")
        asked.append(near)
    asked = sorted(set(asked))
    name = ace_thermal_name(table)
    extensions = thermal_extensions(asked)
    return _Job(asked, {t: f"{name}.{extensions[t].lstrip('.')}" for t in asked}, name, "ace_file_generation_thermal_scatter_mode",
                "law.endf", ["nucl_file_name nuclide.endf", "nucl_file_name_tsl law.endf", f"thermal_za_id_name {name}",
                             f"moderator_za_data ( {' '.join(map(str, zaids))} )", "ace_file_name result.ace"],
                {"ace": "result.ace"}, _title(table, source),
                # FRENDY asks for the evaluation of the nuclide, of which a thermal table takes the nuclide and its mass.
                {"nuclide.endf": _bare_nuclide(zaids[0], float(law.principal_awr), ZAID_TO_ENDF_MAT.get(zaids[0]) or zaids[0] // 1000 * 100 + 25,
                                               float(law.free_atom_xs / (law.n_principal_atoms or 1)))})


def _bare_nuclide(za: int, awr: float, mat: int, elastic: float) -> str:
    """The shortest incident-neutron evaluation that FRENDY reads: a constant elastic cross section, that of the free
    atom in the scattering law, which FRENDY compares with the one it computes at the highest energy."""
    from kika.endf.utils import format_endf_data_line

    lines, number = ["kika".ljust(66) + "   1 0  0    0"], 0

    def record(mf, mt, *values):
        nonlocal number
        number += 1
        text = "".join(format_endf_data_line([v], mat, mf, mt, 0)[:11] if isinstance(v, float) else f"{v:11d}" for v in values)
        lines.append(f"{text:66}{mat:4d}{mf:2d}{mt:3d}{number:5d}")

    def end(mf, mt=0, material=mat):
        nonlocal number
        lines.append(f"{'':66}{material:4d}{mf:2d}{mt:3d}{99999 if mf else 0:5d}")
        number = 0

    head = (float(za), awr)
    sections = ((1, 451, 9), (2, 151, 4), (3, 1, 4), (3, 2, 4))
    record(1, 451, *head, -1, 0, 0, 0)
    record(1, 451, 0.0, 0.0, 0, 0, 0, 6)
    record(1, 451, 1.0, 2.0e7, 0, 0, 10, 0)
    record(1, 451, 0.0, 0.0, 0, 0, 1, len(sections))
    record(1, 451)
    for section in sections:
        record(1, 451, 0.0, 0.0, *section, 0)
    end(1)
    end(0)
    record(2, 151, *head, 0, 0, 1, 0)
    record(2, 151, float(za), 1.0, 0, 0, 1, 0)
    record(2, 151, 1.0e-5, 1.0e5, 0, 0, 0, 0)
    record(2, 151, 0.5, 1.0, 0, 0, 0, 0)
    end(2)
    end(0)
    for mt in (1, 2):
        record(3, mt, *head, 0, 0, 0, 0)
        record(3, mt, 0.0, 0.0, 0, 0, 1, 2)
        record(3, mt, 2, 2)
        record(3, mt, 1.0e-5, elastic, 2.0e7, elastic)
        end(3)
    end(0)
    end(0, material=0)
    end(0, material=-1)
    return "\n".join(lines) + "\n"


def _message(lines: Sequence[str], start: int) -> str:
    """The text under ``<Error message>`` or ``<Warning message>``, on one line."""
    said = []
    for line in lines[start:]:
        if line.strip() and not line.startswith("    "):
            break
        said.append(line.strip())
    return re.sub(r"\s+", " ", " ".join(said)).strip()


def _fatal(printed: Sequence[str]) -> str:
    said = [_message(printed, i + 1) for i, line in enumerate(printed) if line.strip() == "<Error message>"]
    if said:
        return said[-1]
    last = [line.strip() for line in printed if line.strip()]
    return last[-1] if last else "it printed nothing"


def _cautions(printed: Sequence[str]) -> List[str]:
    found = []
    for i, line in enumerate(printed):
        if line.strip() == "<Warning message>":
            of = next((printed[j + 1].strip() for j in range(i - 1, max(i - 12, 0), -1) if printed[j].strip() == "<Class name>"), "")
            # What it says of its own input is ours, not of the evaluation.
            if not of.endswith("InputReader"):
                found.append(_message(printed, i + 1))
    return [f for f in found if f and not _ROUTINE.search(f)]


def _refuse_entries(xsdir: Path, tables) -> None:
    from kika.ace.xsdir import _entries

    if xsdir.is_file():
        there = {name for name, _ in _entries(xsdir.read_text(encoding="utf-8"))[1]}
        for table in tables:
            if table in there:
                raise FrendyFileExists(f"{xsdir} already has {table}")


def _keep_ace(made: Path, kept: Path, table: str, temperature: float, xsdir: Path, replace: bool) -> Path:
    """Move an ACE table to its place, with its name in it, and add it to the ``xsdir``."""
    from kika.ace.xsdir import add_xsdir_entry, build_xsdir_line

    with open(made, "rb+") as f:
        first = f.readline().decode("ascii", "replace")
        _, awr, kt = first.split()[:3]
        if abs(float(kt) / (temperature * _BOLTZMANN_MEV_PER_K) - 1) > 1e-3:
            raise FrendyError(f"FRENDY wrote a table at kT = {kt} MeV, not at {temperature:g} K")
        # In the same ten columns: FRENDY gives an isomer the name of its ground state.
        f.seek(0)
        f.write(f"{table:>10}".encode())
        f.seek(len(first))
        lines = [f.readline().decode("ascii", "replace") for _ in range(11)]
    words = [int(line[i:i + 9]) for line in lines[5:] for i in range(0, 72, 9)]
    # Of its arrays, NXS(1) is the length and JXS(23) says where the probability tables are.
    line = build_xsdir_line(table, float(awr), kept.name, words[0], float(kt), has_ptable=table.endswith("c") and words[16 + 22] > 0)
    os.replace(made, kept)
    add_xsdir_entry(xsdir, line, replace=replace)
    return kept


def _join_materials(tapes: Sequence[Path], kept: Path) -> None:
    """Put the materials of several tapes in one."""
    made = tapes[0].with_name("joined.pendf")
    with open(made, "w", encoding="ascii", newline="\n") as out:
        for i, tape in enumerate(tapes):
            with open(tape, encoding="ascii", errors="replace") as f:
                title = f.readline()
                if i == 0:
                    out.write(title)
                for line in f:
                    if line[66:70].strip() == "-1":
                        break
                    out.write(line)
        out.write(f"{'':66}  -1 0  0    0\n")
    os.replace(made, kept)
