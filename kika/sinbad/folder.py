"""The entries of a folder, without opening each of them in full.

SINBAD entries are distributed one directory per benchmark. :func:`find_entries`
walks a folder, recognises the benchmark files by their root element and reads
the header of each: what it is, not its numbers.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

from kika.sinbad._constants import BENCHMARK_ROOT, CALCULATIONS_DIRNAME, CALCULATIONS_ROOT
from kika.sinbad.entry import Documentation, Identification, Status

__all__ = ["EntryHeader", "find_entries"]


@dataclass(frozen=True)
class EntryHeader:
    """
    What a benchmark file says it is.

    Attributes
    ----------
    path : pathlib.Path
        The benchmark XML file, which :func:`kika.sinbad.read` opens.
    id, short_code, title, abstract : str
    format_version : str or None
    identification : Identification
        The nomenclature keys: domain, purpose, geometry, material, ...
    availability : str
    year : int or None
    calculations : int
        How many calculations files are beside it.
    error : str or None
        Why the file could not be read. Everything else is then empty.
    """

    path: Path
    id: str = ""
    short_code: str = ""
    title: str = ""
    abstract: str = ""
    format_version: Optional[str] = None
    identification: Identification = Identification()
    availability: str = ""
    year: Optional[int] = None
    calculations: int = 0
    error: Optional[str] = None


def _root_tag(path: Path) -> Optional[str]:
    """The root element of an XML file, reading no further than its start tag."""
    try:
        with open(path, "rb") as stream:
            for _, element in ET.iterparse(stream, events=("start",)):
                return element.tag
    except (ET.ParseError, OSError):
        pass
    return None


def _header(path: Path) -> EntryHeader:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        return EntryHeader(path=path, short_code=path.stem, error=str(exc))
    documentation = Documentation._read(root.find("documentation"))
    folder = path.parent / CALCULATIONS_DIRNAME
    return EntryHeader(
        path=path,
        id=root.get("id", ""),
        short_code=root.get("shortCode", "") or path.stem,
        title=documentation.title,
        abstract=documentation.abstract,
        format_version=root.get("formatVersion"),
        identification=Identification._read(root.find("identification")),
        availability=Status._read(root.find("status")).availability,
        year=documentation.year,
        calculations=sum(
            _root_tag(p) == CALCULATIONS_ROOT for p in folder.glob("*.xml")
        ) if folder.is_dir() else 0,
    )


def find_entries(folder: Union[str, Path], max_depth: int = 4) -> List[EntryHeader]:
    """
    The SINBAD benchmarks under a folder, with the header of each.

    Any XML file whose root is ``sinbad`` is one; every other file is passed
    over. Hidden directories are not entered.

    Parameters
    ----------
    folder : str or pathlib.Path
        The folder to look in, or the directory of a single entry.
    max_depth : int, default 4
        How many levels of directories below *folder* to enter.

    Returns
    -------
    list of EntryHeader
        Sorted by short code. A benchmark that is not well-formed XML further
        down is listed with its ``error``.

    Raises
    ------
    NotADirectoryError
        If *folder* is not a directory.

    Examples
    --------
    >>> [e.short_code for e in sinbad.find_entries("Benchmarks")]   # doctest: +SKIP
    ['asp_fe88', 'pca_repl']
    """
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a folder")
    found = []
    for current, directories, files in os.walk(root):
        depth = len(Path(current).relative_to(root).parts)
        directories[:] = sorted(
            d for d in directories if not d.startswith(".") and depth < max_depth
        )
        for name in sorted(files):
            path = Path(current) / name
            if path.suffix.lower() == ".xml" and _root_tag(path) == BENCHMARK_ROOT:
                found.append(_header(path))
    return sorted(found, key=lambda e: (e.short_code, str(e.path)))
