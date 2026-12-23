"""``kika.convert``: read a file, write it in another format, and report both stages."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from kika.conversion_report import FORMAT_NAMES, ConversionRecord, ConversionRunReport

__all__ = ["convert"]

_EXTENSION = {"gnds": ".gnds.xml", "endf": ".endf", "ace": ".ace", "hdf5": ".h5"}

#: Formats that hold no covariances: they are not read, and the report says so.
_NO_COVARIANCES = ("g4ndl", "hdf5", "ace")

_SOURCE_SUFFIXES = (".gnds.xml", ".xml", ".endf", ".endf6", ".jeff", ".dat", ".txt", ".tendl", ".ace", ".h5")


def convert(source, target, format: str = "gnds", *, sourceFormat: Optional[str] = None,
            redoReconstruction: bool = False, replace: bool = False, **options) -> ConversionRunReport:
    """Read *source*, write it to *target* as *format*, and report what each stage lost or changed.

    G4NDL holds cross sections at 0 K. A neutron evaluation in ENDF-6 or GNDS is
    reconstructed first, as :func:`kika.endf.process_endf` does it, and the report
    carries that reconstruction's checks; 0 K cross sections already in a GNDS
    file (a ``recon`` style) are written as they are, unless *redoReconstruction*.
    An evaluation stated above 0 K is refused, and negative values are written as 0.
    G4NDL, OpenMC HDF5 and ACE hold no covariances, and the report says so when the
    source has them.

    Parameters
    ----------
    source
        A file, or a list of files. For a list, *target* is a directory: each file
        is written there under its own name with the format's extension (G4NDL
        writes every isotope into the library directory *target*), and a file
        that cannot be read or written is a row of the report, with the reason.
        A single file that cannot be converted raises.
    target
        The file written; a directory for a list, for G4NDL, and for HDF5 with
        ``temperatures``.
    format
        As in :func:`kika.write`.
    sourceFormat
        As ``format`` in :func:`kika.read`; detected from the content by default.
    redoReconstruction
        G4NDL only. Replace the 0 K cross sections a GNDS file already holds with
        kika's own reconstruction of its resonance parameters.
    replace
        Write over what is already at *target* (for G4NDL, the files of the same
        isotope). Without it that file is not converted, and the reason says so. The
        files being converted are never written over, nor what this same call wrote.
    options
        Passed to :func:`kika.write`.

    Returns
    -------
    ConversionRunReport
        One entry per file, with the reading and the writing reports kept apart.
    """
    fmt = format.lower()
    if redoReconstruction and fmt != "g4ndl":
        raise ValueError("redoReconstruction is for format='g4ndl'")
    if isinstance(source, (str, Path)):
        return ConversionRunReport.build([_one(Path(source), Path(target), fmt, sourceFormat, options, raises=True,
                                               redo=redoReconstruction, outputs=_Outputs([source], replace))])
    directory, sources = Path(target), [Path(s) for s in source]
    outputs = _Outputs(sources, replace)
    records = [_one(s, directory if _intoDirectory(fmt, options) else directory / _name(s, fmt), fmt,
                    sourceFormat, options, raises=False, redo=redoReconstruction, outputs=outputs) for s in sources]
    return ConversionRunReport.build(records)


class _Outputs:
    """What a run may write over: never a source nor what it wrote itself, and the rest with ``replace``."""

    def __init__(self, sources, replace: bool):
        self.sources = {self._key(s) for s in sources}
        self.replace = replace
        self.written = {}

    @staticmethod
    def _key(path) -> str:
        return os.path.normcase(os.path.abspath(path))

    def check(self, path: Path, exists: bool) -> None:
        key = self._key(path)
        if key in self.written:
            raise FileExistsError(f"{path} is what this run wrote from {self.written[key]}")
        if key in self.sources:
            raise FileExistsError(f"{path} is one of the files being converted")
        if exists and not self.replace:
            raise FileExistsError(f"{path.parent} already holds {path.name}; replace=True writes over it")

    def wrote(self, path: Path, source: Path) -> None:
        self.written[self._key(path)] = source


def _perNuclide(suite, target: Path, fmt: str):
    """``(what names the nuclide's files in the directory target, whether they exist)``."""
    if fmt == "g4ndl":
        from kika.g4ndl.encode import isotopeFiles, targetKey
        from kika.g4ndl.names import file_name
        return target / file_name(targetKey(suite)), bool(isotopeFiles(suite, target))
    path = target / f"{suite.target}.h5"
    return path, path.exists()


def _intoDirectory(fmt, options) -> bool:
    return fmt == "g4ndl" or (fmt == "hdf5" and options.get("temperatures") is not None)


def _name(source: Path, fmt: str) -> str:
    name = source.name
    while True:  # NNDC names its GNDS files n-026_Fe_056.endf.gnds.xml
        suffix = next((s for s in _SOURCE_SUFFIXES if name.lower().endswith(s) and len(name) > len(s)), None)
        if suffix is None:
            return name + _EXTENSION.get(fmt, "")
        name = name[:-len(suffix)]


def _readWithoutCovariances(source: Path, sourceFormat):
    """``(suite, where the source's covariances are)``. Reading them can add sums MF3 does not state."""
    import kika
    from kika._read import COVARIANCE_MF, _dropRedirectsWeActedOn
    suite = kika.read(source, format=sourceFormat, covariances=False)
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


def _one(source: Path, target: Path, fmt: str, sourceFormat, options, *, raises: bool,
         redo: bool, outputs: _Outputs) -> ConversionRecord:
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
    try:
        if fmt in _NO_COVARIANCES:
            suite, covariances = _readWithoutCovariances(source, sourceFormat)
        else:
            suite = kika.read(source, format=sourceFormat, covarianceChecks=False)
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
    record.sourceFormat = sourceFormat or getattr(provenance, "sourceFormat", None)
    record.material = {key: value for key, value in dict(
        target=getattr(suite, "target", None), projectile=getattr(suite, "projectile", None),
        evaluation=getattr(suite, "evaluation", None), mat=getattr(provenance, "mat", None)).items()
        if value is not None}
    if inDirectory and isinstance(suite, ReactionSuite):
        try:
            if fmt == "g4ndl" and suite.interaction == "thermalNeutronScatteringLaw":
                raise ValueError("a thermal scattering law is processed at its temperatures for G4NDL: "
                                 "kika.tsl.write_g4ndl_thermal")
            output, exists = _perNuclide(suite, target, fmt)
            outputs.check(output, exists)
        except Exception as exc:
            if raises:
                raise
            record.error, record.target = f"not converted: {exc}", None
            return record
    if fmt == "g4ndl":
        try:
            record.reconstruction = _zeroKelvin(suite, source, redo)
        except Exception as exc:
            if raises:
                raise
            record.error = f"not reconstructed at 0 K: {type(exc).__name__}: {exc}"
            record.target = None
            return record
    try:
        record.write = kika.write(suite, target, format=fmt, **options)
        outputs.wrote(output, source)
        if covariances:
            record.write.warn(f"the source has covariances ({', '.join(covariances)}); "
                              f"{FORMAT_NAMES[fmt]} files do not hold any, so they are not included")
    except Exception as exc:
        if raises:
            raise
        record.error = f"not written: {type(exc).__name__}: {exc}"
        record.target = None
    return record
