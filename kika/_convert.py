"""``kika.convert``: read a file, write it in another format, and report both stages."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Callable, List, Optional

from kika.conversion_report import FORMAT_NAMES, ConversionRecord, ConversionRunReport, fileEntry

__all__ = ["convert", "conversion_plan"]

_EXTENSION = {"gnds": ".gnds.xml", "endf": ".endf", "ace": ".ace", "hdf5": ".h5", "pendf": ".pendf"}

#: Formats that hold no covariances: they are not read, and the report says so.
_NO_COVARIANCES = ("g4ndl", "hdf5", "ace", "pendf")

_SOURCE_SUFFIXES = (".gnds.xml", ".xml", ".endf", ".endf6", ".pendf", ".jeff", ".dat", ".txt", ".tendl", ".ace", ".h5")


def convert(source, target, format: str = "gnds", *, sourceFormat: Optional[str] = None,
            redoReconstruction: bool = False, evaluation=None, replace: bool = False, workers: Optional[int] = None,
            on_result: Optional[Callable[[int, int, dict], None]] = None,
            should_stop: Optional[Callable[[], bool]] = None, **options) -> ConversionRunReport:
    """Read *source*, write it to *target* as *format*, and report what each stage lost or changed.

    G4NDL holds cross sections at 0 K. A neutron evaluation in ENDF-6 or GNDS is
    reconstructed first, as :func:`kika.endf.process_endf` does it, and the report
    carries that reconstruction's checks; 0 K cross sections already in a GNDS
    file (a ``recon`` style) are written as they are, unless *redoReconstruction*.
    An evaluation stated above 0 K is refused, and negative values are written as 0.
    From a PENDF, G4NDL takes its 0 K cross sections and the rest from *evaluation*.
    G4NDL, OpenMC HDF5 and ACE hold no covariances, and the report says so when the
    source has them.

    Parameters
    ----------
    source
        A file, or a list of files. An isotope or a thermal material of a G4NDL library is
        the directory with its name in it: ``"G4NDL4.7/Fe56"``, ``"G4NDL4.7/ThermalScattering/h_water"``. For a list, *target* is a directory: each file
        is written there under its own name with the format's extension (G4NDL and HDF5
        name their files by the nuclide), and a file
        that cannot be read or written is a row of the report, with the reason.
        A single file that cannot be converted raises.
    target
        The file written; a directory for a list, for G4NDL and for HDF5.
    format
        As in :func:`kika.write`.
    sourceFormat
        As ``format`` in :func:`kika.read`; detected from the content by default.
    redoReconstruction
        G4NDL only. Replace the 0 K cross sections a GNDS file already holds with
        kika's own reconstruction of its resonance parameters.
    evaluation
        PENDF to G4NDL only, which needs it: the ENDF-6 or GNDS evaluation the PENDF was made from. For
        several, a list of files or a folder: each PENDF takes the one of its nuclide.
    replace
        Write over what is already at *target* (for G4NDL, the files of the same
        isotope). Without it that file is not converted, and the reason says so. The
        files being converted are never written over, nor what this same call wrote.
    workers
        How many files of a list are converted at once, each in its own process of about
        1 GB; by default ``KIKA_WORKERS``, else 1. HDF5 files are written one by one. The result does not depend on it. On
        Windows and macOS the calling script needs ``if __name__ == "__main__":``.
    on_result
        ``on_result(done, total, entry)`` as each file of a list ends, with its entry
        of the report. With several workers, in the order they end.
    should_stop
        Asked before each file of a list: once true, no other file starts, and the
        report says how many were left.
    options
        Passed to :func:`kika.write`: ``temperatures``, the one temperature of an ACE table
        written from an HDF5 file or a G4NDL thermal material that holds several, or those of a
        PENDF (all by default).

    Returns
    -------
    ConversionRunReport
        One entry per file, with the reading and the writing reports kept apart.
    """
    fmt = format.lower()
    if redoReconstruction and fmt != "g4ndl":
        raise ValueError("redoReconstruction is for format='g4ndl'")
    if evaluation is not None:
        if fmt != "g4ndl":
            raise ValueError("evaluation is for a PENDF to format='g4ndl'; ACE and HDF5: kika.process(path, evaluation=...)")
        from kika.endf.from_pendf import Evaluations
        evaluation = Evaluations(evaluation)
    if isinstance(source, (str, Path)):
        return ConversionRunReport.build([_one(Path(source), Path(target), fmt, sourceFormat, options, raises=True,
                                               evaluations=evaluation,
                                               redo=redoReconstruction, outputs=_Outputs([source], replace))])
    sources = [Path(s) for s in source]
    job = _Job(sources, Path(target), fmt, sourceFormat, options, redoReconstruction, replace, evaluation)
    entries, total = {}, len(sources)

    def add(done):
        for index, entry in done:
            entries[index] = entry
            if on_result is not None:
                on_result(len(entries), total, entry)

    stop = should_stop or (lambda: False)
    groups, rest = _groups(job)
    # Every HDF5 file adds its line to the directory's one cross_sections.xml.
    count = 1 if job.fmt == "hdf5" else _workers(workers, len(groups))
    if count > 1:
        _inProcesses(job, groups, count, add, stop)
    else:
        rest = range(total)
    outputs = _Outputs(sources, replace)
    outputs.written.update((outputs.key(e["target"]["output"]), e["source"]["path"])
                           for e in entries.values() if e["target"]["output"])
    for index in rest:
        if stop():
            break
        add([(index, job.convert(index, outputs))])
    return ConversionRunReport.of([entries[i] for i in sorted(entries)], planned=total)


class _Job:
    """The files of a run and how they are converted; it is sent to the worker processes."""

    def __init__(self, sources, directory: Path, fmt: str, sourceFormat, options, redo: bool, replace: bool,
                 evaluations=None):
        self.sources, self.directory, self.fmt, self.sourceFormat = sources, directory, fmt, sourceFormat
        self.options, self.redo, self.replace, self.evaluations = options, redo, replace, evaluations

    def convert(self, index: int, outputs: "_Outputs") -> dict:
        source = self.sources[index]
        target = self.directory if _intoDirectory(self.fmt, self.options) else self.directory / _name(source, self.fmt)
        return fileEntry(_one(source, target, self.fmt, self.sourceFormat, self.options, raises=False,
                              redo=self.redo, outputs=outputs, evaluations=self.evaluations))

    def lost(self, index: int) -> dict:
        return fileEntry(ConversionRecord(
            source=str(self.sources[index]), target=None, format=self.fmt, sourceFormat=self.sourceFormat,
            error="not converted: a worker process ended while converting it or a file beside it (often for lack of "
                  "memory), so what it left in the target may be incomplete. Convert it again with fewer workers"))


def _groups(job: _Job):
    """``(groups, rest)`` of file indices: those of one output together, so that the first one
    writes it whatever the workers; *rest*, the files whose output their header does not tell."""
    groups, rest = {}, []
    for index, source in enumerate(job.sources):
        key = (_headerNuclide(source) if _intoDirectory(job.fmt, job.options)
               else os.path.normcase(_name(source, job.fmt)))
        rest.append(index) if key is None else groups.setdefault(key, []).append(index)
    return list(groups.values()), rest


def _workers(workers: Optional[int], groups: int) -> int:
    import multiprocessing

    from kika.processing.workers import can_spawn, resolve
    count = min(resolve(workers, 1), max(groups, 1))
    if count > 1 and getattr(multiprocessing.current_process(), "_inheriting", False):
        raise RuntimeError("a conversion was started while a worker process was importing the main script. Put the "
                           "code that calls kika.convert under 'if __name__ == \"__main__\":', or pass workers=1.")
    return count if can_spawn() else 1


def _inProcesses(job: _Job, groups, count: int, add, stop) -> None:
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    waiting = list(reversed(groups))
    while waiting and not stop():
        running = {}
        with ProcessPoolExecutor(count, initializer=_oneThread) as pool:
            try:
                while running or waiting:
                    while waiting and len(running) < count and not stop():
                        running[pool.submit(_convertGroup, job, waiting[-1])] = waiting[-1]
                        waiting.pop()
                    if not running:
                        return
                    for future in wait(running, timeout=0.5, return_when=FIRST_COMPLETED).done:
                        add(future.result())
                        del running[future]
            except BrokenProcessPool:  # one of these files ended its process, which ends the pool
                add([(index, job.lost(index)) for group in running.values() for index in group])


def _oneThread() -> None:
    from kika.processing.workers import ENV
    os.environ[ENV] = "1"


def _convertGroup(job: _Job, indices: List[int]):
    outputs = _Outputs(job.sources, job.replace)
    return [(index, job.convert(index, outputs)) for index in indices]


_HEADER_BYTES = 1 << 16


def _gndsHeader(path) -> str:
    """A GNDS file up to the end of its ``styles``."""
    text = b""
    with open(path, "rb") as handle:
        while b"</styles>" not in text[-2 * _HEADER_BYTES:]:
            block = handle.read(_HEADER_BYTES)
            if not block:
                break
            text += block
    return text.split(b"</styles>")[0].decode("utf-8", errors="replace")


def _header(path) -> dict:
    """What the first lines of a file say of it, without parsing it."""
    from kika._identify import identify
    from kika._read import UnknownFormatError, sniff_format
    from kika.library_index import _endf_header, _head, target_name
    thermal = _g4ndlThermal(Path(path))
    if thermal is not None:
        from kika.tsl.g4ndl import thermal_temperatures
        from kika.tsl.tables import g4ndl_table_name
        return dict(format="g4ndl", nuclide=g4ndl_table_name(Path(path).name), projectile="n", thermalLaw=True,
                    temperatures=thermal_temperatures(thermal))
    if _g4ndlIsotope(Path(path)):
        return dict(format="g4ndl", nuclide=Path(path).name, projectile="n", thermalLaw=False, temperature=0.0)
    try:
        fmt = identify(path)
    except UnknownFormatError:  # it leaves OpenMC's HDF5 and the thermal ACE tables to kika.read
        fmt = sniff_format(path)
    if fmt == "ace":
        return _aceHeader(path)
    if fmt == "hdf5":
        return _hdf5Header(path)
    if fmt == "gnds":
        text = _gndsHeader(path)
        suite = re.search(r"<reactionSuite\b[^>]*>", text)
        attributes = dict(re.findall(r'(\w+)="([^"]*)"', suite.group(0))) if suite else {}
        kelvin = [float(v) for block in re.findall(r"<evaluated\b.*?</evaluated>", text, re.S)
                  for v in re.findall(r'<temperature\b[^>]*value="([^"]+)"[^>]*unit="K"', block)]
        return dict(format=fmt, nuclide=attributes.get("target"), projectile=attributes.get("projectile"),
                    thermalLaw=attributes.get("interaction") == "thermalNeutronScatteringLaw", pendf=False,
                    temperature=max(kelvin, default=0.0), zeroKelvin=bool(re.search(r'\blabel="recon"', text)))
    if fmt != "endf":
        return dict(format=fmt)
    from kika._process import endf_header
    found = _endf_header(_head(Path(path)))
    if found is None:
        return dict(format=fmt)
    za, _, _, liso, nsub, temperature = found
    pendf = nsub == 10 and endf_header(path, materials=False)["lrp"] == 2
    more = {}
    if pendf:
        from kika.endf.from_pendf import pendf_temperatures
        more["temperatures"] = pendf_temperatures(path)
        temperature = min(more["temperatures"], default=temperature)
    return dict(format=fmt, nuclide=target_name(za // 1000, za % 1000 or None, liso),
                projectile="n" if nsub in (10, 12) else None, thermalLaw=nsub == 12, zeroKelvin=False,
                pendf=pendf, temperature=temperature or 0.0, **more)


def _aceHeader(path) -> dict:
    from kika.library_index import _ace_header, _head, _zaid_nuclide, target_name
    found = _ace_header(_head(Path(path)))
    if found is None:
        return dict(format="ace")
    zaid, awr, _ = found
    if zaid.endswith("t"):
        from kika.tsl.ace import read_ace_thermal_header
        from kika.tsl.tables import ace_table_name
        name = ace_table_name(zaid.partition(".")[0], read_ace_thermal_header(path).title)
        return dict(format="ace", nuclide=name, projectile="n", thermalLaw=True)
    nuclide = _zaid_nuclide(zaid, awr) if zaid.endswith("c") else None
    return dict(format="ace", nuclide=None if nuclide is None else target_name(*nuclide),
                projectile="n" if zaid.endswith("c") else None, thermalLaw=False)


def _hdf5Header(path) -> dict:
    """An OpenMC file: its nuclide or thermal table, and its temperatures in kelvin."""
    import h5py
    from kika.hdf5.names import K_BOLTZMANN
    with h5py.File(path, "r") as handle:
        kind = handle.attrs.get("filetype", b"")
        kind = kind.decode() if isinstance(kind, bytes) else str(kind)
        name = next((key for key, group in handle.items() if "kTs" in group), None)
        if kind not in ("data_neutron", "data_thermal") or name is None:
            return dict(format="hdf5", nuclide=None, projectile=None, thermalLaw=False)
        kelvin = sorted(float(f"{float(kT[()]) / K_BOLTZMANN:.6g}") for kT in handle[name]["kTs"].values())
    return dict(format="hdf5", nuclide=name, projectile="n", thermalLaw=kind == "data_thermal", temperatures=kelvin)


def _headerNuclide(path):
    """The nuclide of a neutron evaluation, or ``None`` when its header does not tell it."""
    try:
        header = _header(path)
        return None if header.get("thermalLaw") else _isotope(header.get("nuclide"))
    except (OSError, ValueError):
        return None


def _isotope(name: Optional[str]):
    from kika.g4ndl.names import parse_target
    return None if name is None else parse_target(name.replace("_", ""))


def conversion_plan(sources, format: str, *, evaluation=None) -> List[dict]:
    """What :func:`convert` would do with each file, from its header: nothing is converted.

    One entry per file, in order: its ``format`` (a PENDF is ``"pendf"``); ``refused``, why kika
    does not convert it to *format* (``None`` when it does); ``output``, what the target directory
    names it by (two files with the same one cannot both go); ``zeroKelvin``, whether a GNDS
    file already holds the 0 K cross sections G4NDL needs; ``temperatures``, those of an
    OpenMC HDF5 file or a G4NDL thermal material, one of which an ACE table is written at, or of
    a PENDF; and ``evaluation``, the file of *evaluation* (as in :func:`convert`) that a PENDF is
    processed with for ACE, HDF5 or G4NDL, or ``None``, with the reason in ``evaluationRefused``.
    A file that passes here can
    still fail when it is read whole. :func:`kika.conversion_table` gives every pair.
    """
    fmt = format.lower()
    if fmt not in _PLANNED:
        raise ValueError(f"conversion_plan is for {', '.join(FORMAT_NAMES[f] for f in _PLANNED)}, not {format!r}")
    if evaluation is not None:
        from kika.endf.from_pendf import Evaluations
        evaluation = Evaluations(evaluation)
    return [_plan(Path(source), fmt) | _evaluationOf(Path(source), fmt, evaluation) for source in sources]


def _evaluationOf(source: Path, fmt: str, evaluations) -> dict:
    """``evaluation`` and ``evaluationRefused`` of a plan's entry."""
    from kika._conversion_table import _pair
    from kika.endf.from_pendf import PendfInputError
    entry = dict(evaluation=None, evaluationRefused=None)
    try:
        if not _header(source).get("pendf") or "evaluation" not in _pair("neutron", "pendf", fmt)["asks"]:
            return entry
        if evaluations is None:
            return entry | dict(evaluationRefused="it needs the evaluation it was made from")
        return entry | dict(evaluation=str(evaluations.of(source)))
    except PendfInputError as exc:
        return entry | dict(evaluationRefused=str(exc))
    except (OSError, ValueError):
        return entry  # the plan of the file says why


_PLANNED = ("endf", "gnds", "g4ndl", "ace", "hdf5", "pendf")


def _plan(source: Path, fmt: str) -> dict:
    entry = dict(source=str(source), format=None, refused=None, output=None, zeroKelvin=False, temperatures=[])
    try:
        header = _header(source)
    except OSError as exc:
        return entry | dict(refused=f"could not be read: {exc}")
    except ValueError:
        header = dict(format=None)
    held = "pendf" if header.get("pendf") else header["format"]
    entry.update(format=held, zeroKelvin=bool(header.get("zeroKelvin")), temperatures=header.get("temperatures", []))
    if "nuclide" not in header:
        return entry | dict(refused="not an evaluation or a table kika converts")
    if held == fmt:
        return entry | dict(refused=f"already {FORMAT_NAMES[fmt]}")
    refused = _refusal(header, held, fmt)
    if refused:
        return entry | dict(refused=refused)
    if fmt == "g4ndl" and header["thermalLaw"]:
        from kika.tsl.tables import g4ndl_stems
        return entry | dict(output=g4ndl_stems(header["nuclide"])[0])
    if fmt == "g4ndl":
        from kika.g4ndl.names import file_name
        try:
            return entry | dict(output=file_name(_isotope(header["nuclide"])))
        except ValueError as exc:
            return entry | dict(refused=str(exc))
    return entry | dict(output=f"{header['nuclide']}.h5" if fmt == "hdf5" else _name(source, fmt))


def _refusal(header: dict, held: str, fmt: str) -> Optional[str]:
    """Why kika does not convert the file to *fmt*, or ``None``."""
    from kika._conversion_table import _pair
    thermal, evaluation = header["thermalLaw"], held in ("endf", "gnds")
    if evaluation and fmt in ("endf", "gnds"):
        return None  # any evaluation, not only those the table is about
    if fmt == "g4ndl" and held in ("endf", "gnds", "pendf") and not thermal:
        if header["nuclide"] in ("n", "Z01"):
            return "the target is the free neutron, which G4NDL does not hold"
        if header["projectile"] != "n":
            return "not an incident-neutron evaluation"
        if header["temperature"] > 0 and not header["zeroKelvin"]:
            return f"it is at {header['temperature']:g} K, and G4NDL holds cross sections at 0 K"
        return None
    if header["projectile"] != "n":
        return "neither incident-neutron data nor a thermal scattering law"
    pair = _pair("thermal" if thermal else "neutron", held, fmt)
    if pair["how"] == "direct":
        return None
    if pair["how"] == "processed" and held == "pendf":
        return f"processed with its evaluation to give {FORMAT_NAMES[fmt]}: kika.process(path, evaluation=...)"
    if pair["how"] == "processed":
        return f"{'an evaluation' if evaluation else FORMAT_NAMES[held]}, which is processed to give {FORMAT_NAMES[fmt]}: kika.process"
    if pair["how"] == "planned":
        return f"kika does not write {FORMAT_NAMES[fmt]} from it yet"
    note = pair["note"] or f"{'a thermal scattering law' if thermal else 'data'} that {FORMAT_NAMES[fmt]} does not hold"
    return note[:1].lower() + note[1:] if note[1:2].islower() or note[1:2] == " " else note


class _Outputs:
    """What a run may write over: never a source nor what it wrote itself, and the rest with ``replace``."""

    def __init__(self, sources, replace: bool):
        self.sources = {self.key(s) for s in sources}
        self.replace = replace
        self.written = {}

    @staticmethod
    def key(path) -> str:
        return os.path.normcase(os.path.abspath(path))

    def check(self, path: Path, exists: bool) -> None:
        key = self.key(path)
        if key in self.written:
            raise FileExistsError(f"{path} is what this run wrote from {self.written[key]}")
        if key in self.sources:
            raise FileExistsError(f"{path} is one of the files being converted")
        if exists and not self.replace:
            raise FileExistsError(f"{path.parent} already holds {path.name}; replace=True writes over it")

    def wrote(self, path: Path, source: Path) -> None:
        self.written[self.key(path)] = source


def _perNuclide(suite, target: Path, fmt: str):
    """``(what names the nuclide's files in the directory target, whether they exist)``."""
    if fmt == "g4ndl" and _isThermal(suite):
        files = _thermalFiles(suite, target)
        return files[0].parents[2] / files[0].stem, any(path.exists() for path in files)
    if fmt == "g4ndl":
        from kika.g4ndl.encode import isotopeFiles, targetKey
        from kika.g4ndl.names import file_name
        return target / file_name(targetKey(suite)), bool(isotopeFiles(suite, target))
    path = target / f"{suite.target}.h5"
    return path, path.exists()


def _isThermal(suite) -> bool:
    return getattr(suite, "interaction", None) == "thermalNeutronScatteringLaw"


def _thermalFiles(suite, target: Path) -> List[Path]:
    """The ``ThermalScattering`` files a thermal suite can have in the G4NDL library *target*."""
    from kika.tsl.g4ndl import thermal_files
    from kika.tsl.tables import g4ndl_stems
    return [path for stem in g4ndl_stems(suite.target) for path in thermal_files(target, stem)]


def _intoDirectory(fmt, options) -> bool:
    return fmt in ("g4ndl", "hdf5")


def _name(source: Path, fmt: str) -> str:
    name = source.name
    while True:  # NNDC names its GNDS files n-026_Fe_056.endf.gnds.xml
        suffix = next((s for s in _SOURCE_SUFFIXES if name.lower().endswith(s) and len(name) > len(s)), None)
        if suffix is None:
            return name + _EXTENSION.get(fmt, "")
        name = name[:-len(suffix)]


def _g4ndlThermal(source: Path) -> Optional[dict]:
    """The files of ``<G4NDL library>/<thermal material>`` (``ThermalScattering/h_water``), or ``None``."""
    from kika.tsl.g4ndl import g4ndl_thermal_root, list_g4ndl_thermal
    if source.exists() or not source.parent.is_dir():
        return None
    root = g4ndl_thermal_root(source.parent)
    return None if root is None else list_g4ndl_thermal(root).get(source.name)


def _g4ndlIsotope(source: Path) -> bool:
    """Whether *source* is ``<G4NDL library>/<isotope>``, which is not a file."""
    from kika._read import UnknownFormatError, sniff_format
    if source.exists() or not source.parent.is_dir():
        return False
    try:
        return sniff_format(source.parent) == "g4ndl"
    except UnknownFormatError:
        return False


def _read(source: Path, sourceFormat, **how):
    import kika
    if _g4ndlIsotope(source):
        return kika.read(source.parent, format="g4ndl", target=source.name, **how)
    return kika.read(source, format=sourceFormat, **how)


def _isPendf(source: Path) -> bool:
    try:
        return bool(_header(source).get("pendf"))
    except (OSError, ValueError):
        return False


def _readWithoutCovariances(source: Path, sourceFormat):
    """``(suite, where the source's covariances are)``. Reading them can add sums MF3 does not state."""
    from kika._read import COVARIANCE_MF, _dropRedirectsWeActedOn
    suite = _read(source, sourceFormat, covariances=False)
    report = getattr(suite, "report", None)
    if report is None:
        return suite, []
    files = [f"MF{mf}" for mf in COVARIANCE_MF
             if any(m.startswith(f"MF{mf} is present and parsed;") for m in report.unsupported)]
    files += [entry.path for entry in getattr(suite, "externalFiles", None) or ()
              if "covariance" in entry.label.lower()]
    _dropRedirectsWeActedOn(report, COVARIANCE_MF)
    unread = tuple(f"MF{mf}/" for mf in COVARIANCE_MF)
    report.losses[:] = [m for m in report.losses if not m.startswith(unread)]
    return suite, files


def _zeroKelvinOfPendf(suite, pendf: Path, evaluation: Path) -> dict:
    """Give *suite*, read from *evaluation*, the 0 K cross sections of *pendf*."""
    from kika.endf.from_pendf import reconstruction_from_pendf
    from kika.endf.process import _add_zero_kelvin_forms, _set_aside_processed
    rec, found = reconstruction_from_pendf(pendf, evaluation)
    _set_aside_processed(suite)
    _add_zero_kelvin_forms(rec, suite)
    for note in found.notes:
        suite.report.warn(note)
    return dict(by="file", style="recon", evaluation=evaluation.name)


def _zeroKelvin(suite, source: Path, redo: bool) -> Optional[dict]:
    """Give *suite* its 0 K cross sections; what did it, for the report, or ``None`` when G4NDL needs nothing.

    The file is read again for it: what its covariances or distributions lost does not stop it."""
    from kika.nuclear_data.model import Evaluated, ReactionSuite
    sourceFormat = getattr(getattr(suite, "provenance", None), "sourceFormat", None)
    if (not isinstance(suite, ReactionSuite) or sourceFormat not in ("endf", "gnds")
            or suite.projectile != "n" or suite.interaction == "thermalNeutronScatteringLaw"):
        return None
    held = "recon" in suite.styles.labels
    if held and not redo:
        return dict(by="file", style="recon")
    for style in suite.styles:
        temperature = getattr(style, "temperature", None) if isinstance(style, Evaluated) else None
        if temperature is not None and temperature.convertedTo("K").value > 0:
            raise ValueError(f"the evaluation is at {temperature.convertedTo('K').value:g} K, and G4NDL "
                             f"holds cross sections at 0 K")
    from kika.endf.process import _add_zero_kelvin_forms, _reconstruct_gnds, _set_aside_processed
    from kika.endf.reconstruction import reconstruct_endf
    reconstruction = reconstruct_endf(source) if sourceFormat == "endf" else _reconstruct_gnds(source)[0]
    _set_aside_processed(suite)
    _add_zero_kelvin_forms(reconstruction, suite)
    return dict(by="kika", style="recon" if held else None, report=reconstruction.report_document().to_dict())


def _one(source: Path, target: Path, fmt: str, sourceFormat, options, **how) -> ConversionRecord:
    started = time.perf_counter()
    record = _convertFile(source, target, fmt, sourceFormat, options, **how)
    record.seconds = time.perf_counter() - started
    return record


def _written(suite, output: Path, fmt: str, inDirectory: bool) -> List[Path]:
    if fmt == "g4ndl" and _isThermal(suite):
        return [path for path in _thermalFiles(suite, output.parent) if path.is_file()]
    if fmt == "g4ndl":
        from kika.g4ndl.encode import isotopeFiles
        return isotopeFiles(suite, output.parent)
    covariances = output.parent / "Covariances" / f"{output.name.replace('.xml', '')}-covar.xml"
    # A decay or fission-yield tape is a PoPs, which has no covariance suite.
    hasCovariances = getattr(suite, "covarianceSuite", None) is not None
    return [p for p in (output, covariances if fmt == "gnds" and hasCovariances else None)
            if p is not None and p.is_file()]


def _convertFile(source: Path, target: Path, fmt: str, sourceFormat, options, *, raises: bool,
                 redo: bool, outputs: _Outputs, evaluations=None) -> ConversionRecord:
    import kika
    from kika.nuclear_data.model import ReactionSuite
    record = ConversionRecord(source=str(source), target=str(target), format=fmt, sourceFormat=sourceFormat)
    covariances = []
    output, inDirectory = target, _intoDirectory(fmt, options)
    if not inDirectory:
        try:
            outputs.check(output, output.exists())
        except FileExistsError as exc:
            if raises:
                raise
            record.error, record.target = f"not converted: {exc}", None
            return record
    evaluation = None
    try:
        if fmt == "g4ndl" and _isPendf(source):
            if evaluations is None:
                raise ValueError("a PENDF has the cross sections and not the angles and energies: pass the evaluation "
                                 "it was made from, evaluation=...")
            evaluation = evaluations.of(source)
            suite, covariances = _readWithoutCovariances(evaluation, None)
        elif fmt in _NO_COVARIANCES:
            suite, covariances = _readWithoutCovariances(source, sourceFormat)
        else:
            suite = _read(source, sourceFormat, covarianceChecks=False)
    except Exception as exc:
        if raises:
            raise
        record.error = f"could not be read: {type(exc).__name__}: {exc}"
        record.target = None
        return record
    record.read = getattr(suite, "report", None)
    if fmt == "g4ndl" and record.read is not None:
        # A G4NDL section states LR itself, so what a GNDS file has no node for is not lost here.
        record.read.routine.extend(m for m in record.read.losses if ": LR=" in m and "kika's own block" in m)
    provenance = getattr(suite, "provenance", None)
    record.sourceFormat = "pendf" if evaluation else sourceFormat or getattr(provenance, "sourceFormat", None)
    record.material = {key: value for key, value in dict(
        target=getattr(suite, "target", None), projectile=getattr(suite, "projectile", None),
        evaluation=getattr(suite, "evaluation", None), mat=getattr(provenance, "mat", None)).items()
        if value is not None}
    if (inDirectory or fmt == "ace") and _isThermal(suite):
        from kika.nuclear_data.model import ConversionReport
        from kika.tsl.tables import table_suite
        record.read = ConversionReport()  # what the reader says it lost is what GNDS has no node for
        try:
            suite = table_suite(suite, record.read)
        except Exception as exc:
            if raises:
                raise
            record.error, record.target = f"not converted: {exc}", None
            return record
        record.material["target"] = suite.target
    if inDirectory and isinstance(suite, ReactionSuite):
        try:
            output, exists = _perNuclide(suite, target, fmt)
            outputs.check(output, exists)
        except Exception as exc:
            if raises:
                raise
            record.error, record.target = f"not converted: {exc}", None
            return record
    if fmt == "g4ndl":
        try:
            record.reconstruction = (_zeroKelvinOfPendf(suite, source, evaluation) if evaluation else
                                     _zeroKelvin(suite, source, redo))
        except Exception as exc:
            if raises:
                raise
            record.error = f"not reconstructed at 0 K: {type(exc).__name__}: {exc}"
            record.target = None
            return record
    try:
        record.write = kika.write(suite, target, format=fmt, **options)
        outputs.wrote(output, source)
        record.output, record.files = str(output), [str(p) for p in _written(suite, output, fmt, inDirectory)]
        if covariances:
            record.write.warn(f"the source has covariances ({', '.join(covariances)}); "
                              f"{FORMAT_NAMES[fmt]} files do not hold any, so they are not included")
    except Exception as exc:
        if raises:
            raise
        record.error = f"not written: {type(exc).__name__}: {exc}"
        record.target = None
    return record
