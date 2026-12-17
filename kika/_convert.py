"""``kika.convert``: read a file, write it in another format, and report both stages."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from kika.conversion_report import ConversionRecord, ConversionRunReport

__all__ = ["convert"]

_EXTENSION = {"gnds": ".gnds.xml", "endf": ".endf", "ace": ".ace", "hdf5": ".h5"}

_SOURCE_SUFFIXES = (".gnds.xml", ".xml", ".endf", ".endf6", ".jeff", ".dat", ".txt", ".tendl", ".ace", ".h5")


def convert(source, target, format: str = "gnds", *, sourceFormat: Optional[str] = None,
            **options) -> ConversionRunReport:
    """Read *source*, write it to *target* as *format*, and report what each stage lost or changed.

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
    options
        Passed to :func:`kika.write`.

    Returns
    -------
    ConversionRunReport
        One entry per file, with the reading and the writing reports kept apart.
    """
    fmt = format.lower()
    if isinstance(source, (str, Path)):
        return ConversionRunReport.build([_one(Path(source), Path(target), fmt, sourceFormat, options,
                                               raises=True)])
    directory = Path(target)
    records = [_one(Path(s), directory if _intoDirectory(fmt, options) else directory / _name(Path(s), fmt),
                    fmt, sourceFormat, options, raises=False) for s in source]
    return ConversionRunReport.build(records)


def _intoDirectory(fmt, options) -> bool:
    return fmt == "g4ndl" or (fmt == "hdf5" and options.get("temperatures") is not None)


def _name(source: Path, fmt: str) -> str:
    name = source.name
    for suffix in _SOURCE_SUFFIXES:
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name + _EXTENSION.get(fmt, "")


def _one(source: Path, target: Path, fmt: str, sourceFormat, options, *, raises: bool) -> ConversionRecord:
    import kika
    record = ConversionRecord(source=str(source), target=str(target), format=fmt, sourceFormat=sourceFormat)
    try:
        suite = kika.read(source, format=sourceFormat)
    except Exception as exc:
        if raises:
            raise
        record.error = f"could not be read: {type(exc).__name__}: {exc}"
        record.target = None
        return record
    record.read = getattr(suite, "report", None)
    provenance = getattr(suite, "provenance", None)
    record.sourceFormat = sourceFormat or getattr(provenance, "sourceFormat", None)
    record.material = {key: value for key, value in dict(
        target=getattr(suite, "target", None), projectile=getattr(suite, "projectile", None),
        evaluation=getattr(suite, "evaluation", None), mat=getattr(provenance, "mat", None)).items()
        if value is not None}
    try:
        record.write = kika.write(suite, target, format=fmt, **options)
    except Exception as exc:
        if raises:
            raise
        record.error = f"not written: {type(exc).__name__}: {exc}"
        record.target = None
    return record
