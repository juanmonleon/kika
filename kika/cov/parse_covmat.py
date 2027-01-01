"""Readers and writers of multigroup covariance files: COVERX, BOXER and COVFIL.

COVERX and BOXER (SCALE and NJOY COVR) and COVFIL (NJOY GENDF covariance
tapes) are read into a covariance object and written back from one. The
readers and writers do not convert covariance values between relative and
absolute.

Each reader takes an optional ``diagnostics`` list. Given one, the reader
appends a :class:`ReadEvent` for what the file declares and for everything it
drops, tolerates or cannot tell, and returns the same object as without it.
"""
import re
import struct
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple, List, Optional, Union

import numpy as np
import pandas as pd

from kika._text import read_lines
from kika._constants import MT_TO_REACTION, ENDF_MAT_TO_ZAID, ZAID_TO_ENDF_MAT
from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.cov.legendre_covariance import LegendreCovariance
from kika._records import (
    parse_number, parse_line, parse_endf_id,
    format_endf_number, format_endf_data_line,
    ENDF_FORMAT_FLOAT, ENDF_FORMAT_INT,
)


class EmptyParsingError(Exception):
    """Raised when no data was extracted during parsing."""
    pass

class InvalidDataFormatError(Exception):
    """Raised when the data format is invalid or corrupted."""
    pass


@dataclass(frozen=True)
class ReadEvent:
    """Something a reader saw in a multigroup covariance file and did not keep as it was.

    Attributes
    ----------
    kind : str
        One of :data:`READ_EVENT_KINDS`: ``declared`` (a header as written),
        ``unit_assumed`` (the file does not say relative or absolute; the flag
        set), ``reaction_not_stated``, ``dropped_block`` (``reason``: ``zero``,
        ``unknown_mt`` or ``unfinished``), ``dropped_values`` (in a TENDL
        listing, ``reason``: ``overflow`` or ``stddev_differs``),
        ``count_mismatch``, ``count_defaulted`` (a blank or zero count or
        boundary the reader supplied), ``record_longer``,
        ``index_out_of_range``, ``row_order``, ``repeated_block`` (a pair of
        reactions given twice, in either orientation), ``skipped_line`` (a
        matrix header whose matrix could not be read), and ``raw_stddev`` and
        ``raw_correlation`` (values as written, before the reader uses them).
    message : str
        One sentence, with the numbers.
    where : dict
        The indices that apply, as the file writes them: ``mat``, ``mt``,
        ``mat1``, ``mt1``, ``l``, ``l1``, ``row`` (1-based group), ``record``
        (0-based matrix in file order).
    evidence : dict
        The values behind the message, such as the header fields of
        ``declared`` or the arrays of ``raw_stddev`` and ``raw_correlation``.
    """

    kind: str
    message: str
    where: Dict[str, Any] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)


READ_EVENT_KINDS = (
    "declared", "unit_assumed", "reaction_not_stated", "dropped_block", "dropped_values",
    "count_mismatch", "count_defaulted", "record_longer", "index_out_of_range", "row_order",
    "repeated_block", "skipped_line", "raw_stddev", "raw_correlation",
)


def _note(diagnostics: Optional[list], kind: str, message: str,
          where: Optional[Dict[str, Any]] = None, **evidence) -> None:
    if diagnostics is not None:
        diagnostics.append(ReadEvent(kind, message, dict(where or {}), evidence))


def _note_repeated_blocks(covmat, diagnostics: Optional[list]) -> None:
    """A pair of reactions stored twice, in the same or the other orientation."""
    if diagnostics is None:
        return
    l_rows = getattr(covmat, "l_rows", None) or [-1] * len(covmat.matrices)
    l_cols = getattr(covmat, "l_cols", None) or [-1] * len(covmat.matrices)
    nodes = [((ir, rr, lr), (ic, rc, lc)) for ir, rr, lr, ic, rc, lc in zip(
        covmat.isotope_rows, covmat.reaction_rows, l_rows,
        covmat.isotope_cols, covmat.reaction_cols, l_cols)]
    first: Dict[Tuple, int] = {}
    for k, (a, b) in enumerate(nodes):
        key = (a, b) if a <= b else (b, a)
        if key not in first:
            first[key] = k
            continue
        same = nodes[first[key]] == (a, b)
        where = {"mat": a[0], "mt": a[1], "mat1": b[0], "mt1": b[1]}
        if a[2] >= 0:
            where.update(l=a[2], l1=b[2])
        _note(diagnostics, "repeated_block",
              f"MAT{a[0]}/MT{a[1]} x MAT{b[0]}/MT{b[1]} is stored again "
              f"({'same' if same else 'other'} orientation); covariance_matrix keeps the last",
              where, first=first[key], again=k, same_orientation=same)


# ---------------------------------------------------------------------------
# COVERX format helpers
# ---------------------------------------------------------------------------

def _read_fortran_record(f, endian: str) -> bytes:
    """
    Read a single Fortran unformatted sequential record.

    Parameters
    ----------
    f : file object
        Open binary file handle
    endian : str
        Struct endian prefix: '>' for big-endian, '<' for little-endian

    Returns
    -------
    bytes
        The record payload (without markers), or None at EOF.

    Raises
    ------
    InvalidDataFormatError
        If record markers do not match.
    """
    marker_fmt = endian + 'i'
    head = f.read(4)
    if len(head) < 4:
        return None
    rec_len = struct.unpack(marker_fmt, head)[0]
    data = f.read(rec_len)
    tail = struct.unpack(marker_fmt, f.read(4))[0]
    if rec_len != tail:
        raise InvalidDataFormatError(
            f"Fortran record marker mismatch: header={rec_len}, trailer={tail}"
        )
    return data


def _note_long_record(diagnostics: Optional[list], what: str, found: int, needed: int,
                      where: Dict[str, Any]) -> None:
    if found > needed:
        _note(diagnostics, "record_longer",
              f"the {what} record holds {found} bytes; its counts need {needed}",
              where, record_bytes=found, needed_bytes=needed)


def _write_fortran_record(f, data: bytes, endian: str) -> None:
    """
    Write a single Fortran unformatted sequential record.

    Parameters
    ----------
    f : file object
        Open binary file handle
    data : bytes
        Record payload
    endian : str
        Struct endian prefix: '>' for big-endian, '<' for little-endian
    """
    marker = struct.pack(endian + 'i', len(data))
    f.write(marker + data + marker)


def _dense_to_banded(matrix: np.ndarray):
    """
    Convert a dense matrix to COVERX banded storage.

    For each row, find the first and last non-zero column indices
    and pack the contiguous band (including interior zeros).

    Parameters
    ----------
    matrix : np.ndarray
        Dense square matrix of shape (ngroup, ngroup)

    Returns
    -------
    jband : list of int
        Band width for each row
    ijj : list of int
        Diagonal offset for each row (1-based: ``row - first_col + 1``)
    values : list of float
        Packed band values (concatenated across rows)
    """
    ngroup = matrix.shape[0]
    jband, ijj, values = [], [], []
    for j in range(ngroup):
        nz = np.nonzero(matrix[j, :])[0]
        if len(nz) == 0:
            jband.append(0)
            ijj.append(j + 1)
        else:
            c1, c2 = int(nz[0]), int(nz[-1])
            jband.append(c2 - c1 + 1)
            ijj.append(j - c1 + 1)
            values.extend(matrix[j, c1:c2 + 1].tolist())
    return jband, ijj, values


def _detect_coverx_format(file_path: str) -> str:
    """
    Detect whether a COVERX file is text or binary.

    Returns
    -------
    str
        ``'text'`` or ``'binary'``
    """
    with open(file_path, 'rb') as f:
        header = f.read(4)
    if len(header) < 4:
        raise InvalidDataFormatError(f"File too small: {file_path}")
    # A record marker of a few hundred bytes has a zero byte in either byte order;
    # a text title has none, whatever its encoding or accents.
    return 'binary' if b"\x00" in header else 'text'


def _detect_endianness(file_path: str) -> str:
    """
    Detect endianness of a binary COVERX file.

    The first Fortran record marker encodes the byte-length of Record 1
    (typically 22 bytes).

    Returns
    -------
    str
        ``'>'`` for big-endian, ``'<'`` for little-endian.
    """
    with open(file_path, 'rb') as f:
        raw = f.read(4)
    big = struct.unpack('>i', raw)[0]
    little = struct.unpack('<i', raw)[0]
    if 4 <= big <= 1000:
        return '>'
    elif 4 <= little <= 1000:
        return '<'
    raise InvalidDataFormatError(
        f"Cannot determine endianness from first 4 bytes: {raw.hex()}"
    )


def _ev_grid_in(values, energy_unit: str) -> List[float]:
    """An eV grid from a file, in *energy_unit* (``'eV'`` or ``'MeV'``)."""
    if energy_unit not in ("eV", "MeV"):
        raise ValueError("energy_unit must be 'eV' or 'MeV'")
    values = [float(v) for v in values]
    return [v * 1.0e-6 for v in values] if energy_unit == "MeV" else values


def _coverx_energy_grid(
    values: List[float],
    energy_unit: str,
    *,
    ascending: bool,
) -> Tuple[List[float], bool]:
    """Convert a COVERX eV grid and report whether data must be reversed."""
    if energy_unit not in ("eV", "MeV"):
        raise ValueError("energy_unit must be 'eV' or 'MeV'")
    if len(values) < 2:
        return [], False

    file_ascending = values[0] < values[-1]
    reverse = ascending and not file_ascending
    grid = list(reversed(values)) if reverse else list(values)
    if energy_unit == "MeV":
        grid = [value * 1.0e-6 for value in grid]
    return grid, reverse


# ---------------------------------------------------------------------------
# Public API — COVERX (text or binary, auto-detected)
# ---------------------------------------------------------------------------

def read_coverx(file_path: str, ascending: bool = True, energy_unit: str = 'eV',
                diagnostics: Optional[list] = None) -> CrossSectionCovariance:
    """
    Read a COVERX covariance file (text or binary) and return a CrossSectionCovariance object.

    The format is auto-detected: if the first bytes are printable ASCII the
    file is treated as text; otherwise it is parsed as a Fortran unformatted
    binary COVERX file.

    COVERX holds its group boundaries in eV, in descending order. Each matrix
    is stored under ``(isotope_row, mt_row, isotope_col, mt_col)``, with the
    vertical parameter of the file as the row and the horizontal one as the
    column. A binary file says what its matrices are (NTYPE): relative
    covariances (2) are flagged relative, covariances (1) absolute, and
    correlations (3) are multiplied by the standard deviations of their two
    pairs and flagged absolute. Its matrices may be split into blocks of
    consecutive groups (NBLOK), which are put back together. A text file may
    give its grid as the NGROUP upper bounds only, as SCALE's libraries do; the
    lowest boundary is then the one of the ``kika.energy_grids`` structure with
    those upper bounds. The text reader leaves ``is_relative`` empty (no
    per-matrix flag). A matrix whose MT is not
    a known reaction is skipped, in both formats. A matrix whose values are all
    zero is skipped by the binary reader only; the text reader keeps it.

    Parameters
    ----------
    file_path : str
        Path to the COVERX covariance file
    ascending : bool, optional
        If True (default) and the file's grid is descending, the grid, the
        cross-section vectors and both axes of every matrix are reversed, so
        group 0 is the lowest energy. If False the file's order is kept.
    energy_unit : str, optional
        ``'eV'`` (default) or ``'MeV'``. The file holds eV: ``'MeV'`` converts
        the grid values and sets ``energy_unit`` of the result. Matrix values
        and cross sections are not touched.
    diagnostics : list, optional
        If given, :class:`ReadEvent` entries are appended to it: the header
        as declared and everything the reader drops or tolerates. The result
        does not depend on it.

    Returns
    -------
    CrossSectionCovariance
        The grid is in ``energy_grid`` (``num_groups + 1`` boundaries).
        ``cross_sections`` is filled from a binary file only (a vector that is
        all zero is dropped) and stays empty for a text file.

    Raises
    ------
    EmptyParsingError
        If no valid covariance matrices were found in the file
    InvalidDataFormatError
        If the binary structure is corrupted (its blocks do not add up to the
        groups, or a correlation matrix has no standard deviations), or the
        energy grid of a text file does not hold ``num_groups + 1`` numbers
    ValueError
        If *energy_unit* is not ``'eV'`` or ``'MeV'``
    """
    fmt = _detect_coverx_format(file_path)
    if fmt == 'binary':
        covmat = _read_coverx_binary(file_path, ascending, energy_unit, diagnostics)
    else:
        covmat = _read_coverx_text(file_path, ascending, energy_unit, diagnostics)
    if not covmat.is_relative:
        _note(diagnostics, "unit_assumed",
              "no relative/absolute flag is kept, so kika reads every matrix as relative",
              is_relative=None)
    _note_repeated_blocks(covmat, diagnostics)
    return covmat


# ---------------------------------------------------------------------------
# COVERX text parser (formerly read_scale_covmat)
# ---------------------------------------------------------------------------

def _read_coverx_text(file_path: str, ascending: bool = True, energy_unit: str = 'eV',
                      diagnostics: Optional[list] = None) -> CrossSectionCovariance:
    """
    Read a SCALE covariance matrix text file and convert it to a CrossSectionCovariance object.

    Parameters
    ----------
    file_path : str
        Path to the SCALE covariance matrix text file
    ascending : bool, optional
        If True, the energies will be ordered in ascending order (default is True)
    energy_unit : str, optional
        Energy unit for the energy grid: 'eV' (default) or 'MeV'

    Returns
    -------
    CrossSectionCovariance
        CrossSectionCovariance object containing the parsed covariance data

    Raises
    ------
    EmptyParsingError
        If no data was extracted from the file
    FileNotFoundError
        If the input file does not exist
    """
    file_lines = read_lines(file_path)

    # Parse the group number from the second line
    num_groups = int(file_lines[1].split()[0])
    _note(diagnostics, "declared",
          f"COVERX text, {num_groups} groups; control line {file_lines[1].split()}",
          format="coverx-text", title=file_lines[0].strip(), control=file_lines[1].split())

    # COVERX stores energy boundaries in eV immediately after the control line.
    # Parse the file's own grid instead of inferring one from the group count.
    energy_values = []
    cursor = 2
    while cursor < len(file_lines) and len(energy_values) < num_groups + 1:
        if len(energy_values) == num_groups and _is_coverx_text_header(file_lines[cursor]):
            break
        try:
            energy_values.extend(
                float(token.replace("D", "E"))
                for token in file_lines[cursor].split()
            )
        except ValueError as exc:
            raise InvalidDataFormatError(
                "Invalid COVERX text energy grid"
            ) from exc
        cursor += 1

    if len(energy_values) == num_groups:
        energy_values = _complete_upper_bounds(energy_values, file_path, diagnostics)

    if len(energy_values) != num_groups + 1:
        raise InvalidDataFormatError(
            f"Expected {num_groups + 1} COVERX energy boundaries, "
            f"found {len(energy_values)}"
        )

    energy_grid, reverse = _coverx_energy_grid(
        energy_values,
        energy_unit,
        ascending=ascending,
    )
    covmat = CrossSectionCovariance(
        num_groups,
        energy_grid=energy_grid,
        energy_unit=energy_unit,
    )

    # Parse the file
    headers = 0
    for i in range(cursor, len(file_lines)):
        line = file_lines[i]
        if len(line.split()) == 5:
            tokens = line.split()
            is_header = all(t.lstrip("-").isdigit() for t in tokens)
            where = ({"mat": int(tokens[2]), "mt": int(tokens[3]), "mat1": int(tokens[0]),
                      "mt1": int(tokens[1]), "record": headers} if is_header else {})
            headers += is_header
            try:
                # COVERX labels the first pair as the horizontal (column)
                # parameter and the second as the vertical (row) parameter.
                reaction_horizontal = int(line.split()[1])
                reaction_vertical = int(line.split()[3])

                if not (_known_mt(reaction_horizontal) and _known_mt(reaction_vertical)):
                    _note(diagnostics, "dropped_block",
                          f"MT{reaction_vertical} x MT{reaction_horizontal}: an MT kika does not "
                          "know, so the matrix is skipped", where, reason="unknown_mt", line=i + 1)
                else:

                    isotope_horizontal = int(line.split()[0])
                    isotope_vertical = int(line.split()[2])

                    # Read matrix values
                    matrix_values = []
                    values_read = 0
                    j = 0
                    while values_read < num_groups * num_groups:
                        for val in file_lines[i + 1 + j].split():
                            matrix_values.append(float(val))
                        values_read += len(file_lines[i + 1 + j].split())
                        j += 1

                    # Convert to numpy array and reshape
                    matrix = np.array(matrix_values).reshape(num_groups, num_groups)

                    if reverse:
                        matrix = np.flipud(np.fliplr(matrix))

                    # Add to CrossSectionCovariance object
                    covmat.add_matrix(
                        isotope_vertical,
                        reaction_vertical,
                        isotope_horizontal,
                        reaction_horizontal,
                        matrix,
                    )
            except (ValueError, IndexError) as exc:
                # Data lines of five values land here too; only a header is worth saying.
                if is_header:
                    _note(diagnostics, "skipped_line",
                          f"line {i + 1} is a matrix header whose matrix could not be read "
                          f"({type(exc).__name__}: {exc}); the matrix is skipped",
                          where, line=i + 1)
                continue

    _note(diagnostics, "declared", f"{headers} matrix headers in the file",
          format="coverx-text", matrix_headers=headers)

    # Verify we found at least some valid data
    if covmat.num_matrices == 0:
        raise EmptyParsingError(f"No valid data was extracted from the covariance matrix file: {file_path}")

    return covmat


# ---------------------------------------------------------------------------
# COVERX binary parser
# ---------------------------------------------------------------------------

def _is_coverx_text_header(line: str) -> bool:
    tokens = line.split()
    return len(tokens) == 5 and all(t.lstrip("-").isdigit() for t in tokens)


def _complete_upper_bounds(upper_ev: List[float], file_path, diagnostics: Optional[list],
                           rtol: float = 1e-6, what: str = "COVERX text grid") -> List[float]:
    """A grid of upper bounds only, with the lowest boundary of the kika structure it matches."""
    from kika.energy_grids import grids

    upper = np.sort(np.asarray(upper_ev, dtype=float))
    matches = {}
    for name, preset in vars(grids).items():
        if not name.isupper() or not isinstance(preset, list) or len(preset) != upper.size + 1:
            continue
        edges = np.sort(np.asarray(preset, dtype=float))
        edges_ev = edges * (1.0e6 if edges[-1] < 1.0e3 else 1.0)
        if np.allclose(edges_ev[1:], upper, rtol=rtol, atol=0.0):
            matches[name] = float(edges_ev[0])
    if len(set(matches.values())) > 1:
        raise InvalidDataFormatError(
            f"the {what} gives {upper.size} upper bounds and no lowest boundary, and the "
            f"structures with these upper bounds disagree on it ({matches}): {file_path}")
    if not matches:
        raise InvalidDataFormatError(
            f"the {what} gives {upper.size} upper bounds and no lowest boundary, and "
            f"no group structure in kika.energy_grids has these upper bounds: {file_path}")
    name, emin = sorted(matches.items())[0]
    _note(diagnostics, "count_defaulted",
          f"the grid gives the {upper.size} upper bounds only; the lowest boundary, "
          f"{emin:g} eV, is the one of {name}, whose upper bounds these are",
          structure=name, emin_ev=emin)
    descending = upper_ev[0] > upper_ev[-1]
    return list(upper_ev) + [emin] if descending else [emin] + list(upper_ev)


#: NTYPE (ORNL/TM-7181, appendix A): 1 covariance, 2 relative covariance, 3 correlation.
_COVERX_NTYPE_RELATIVE = {1: False, 2: True, 3: False}


def _read_coverx_binary(file_path: str, ascending: bool = True, energy_unit: str = 'eV',
                        diagnostics: Optional[list] = None) -> CrossSectionCovariance:
    """
    Read a binary COVERX covariance file and return a CrossSectionCovariance object.

    Supports both big-endian and little-endian Fortran unformatted files
    (endianness is auto-detected).

    Parameters
    ----------
    file_path : str
        Path to the binary COVERX file
    ascending : bool, optional
        If True, reorder energies and matrices to ascending order (default True)
    energy_unit : str, optional
        Energy unit: ``'eV'`` (default) or ``'MeV'``

    Returns
    -------
    CrossSectionCovariance
        Parsed covariance data

    Raises
    ------
    EmptyParsingError
        If no valid covariance matrices were found
    InvalidDataFormatError
        If record markers are inconsistent
    """
    endian = _detect_endianness(file_path)

    with open(file_path, 'rb') as f:
        # Record 1: File identification (hname + huse + ivers)
        _read_fortran_record(f, endian)

        # Record 2: File control — 7 integers
        rec2 = _read_fortran_record(f, endian)
        ngroup, nngrup, _nggrup, _ntype, nmmp, nmtrix, nholl = struct.unpack(
            endian + '7i', rec2
        )
        _note(diagnostics, "declared",
              f"COVERX binary ({'big' if endian == '>' else 'little'}-endian): NGROUP={ngroup}, "
              f"NNGRUP={nngrup}, NGGRUP={_nggrup}, NTYPE={_ntype}, NMMP={nmmp}, NMTRIX={nmtrix}",
              format="coverx-binary", ngroup=ngroup, nngrup=nngrup, nggrup=_nggrup,
              ntype=_ntype, nmmp=nmmp, nmtrix=nmtrix, nholl=nholl)

        # Record 3: File description
        _read_fortran_record(f, endian)

        # Record 4: Energy group boundaries — (nngrup + 1) floats
        rec4 = _read_fortran_record(f, endian)
        n_energies = nngrup + 1
        energy_grid = list(struct.unpack(endian + f'{n_energies}f',
                                         rec4[:n_energies * 4]))
        _note_long_record(diagnostics, "group boundaries", len(rec4), n_energies * 4, {})

        # Record 5: Material-reaction pair metadata — nmmp × (matid, mtid, mwgt)
        rec5 = _read_fortran_record(f, endian)
        triplets = struct.unpack(endian + f'{nmmp * 3}i', rec5)
        pairs = [(triplets[i * 3], triplets[i * 3 + 1]) for i in range(nmmp)]
        _note(diagnostics, "declared", f"{nmmp} material-reaction pairs with their MWGT",
              format="coverx-binary",
              pairs=[[triplets[i * 3], triplets[i * 3 + 1], triplets[i * 3 + 2]] for i in range(nmmp)])

        # Records 6 … 6+nmmp-1: cross sections and standard deviations per (matid, mtid) pair
        xs_data: Dict[Tuple[int, int], np.ndarray] = {}
        stddevs: Dict[Tuple[int, int], np.ndarray] = {}
        for matid, mtid in pairs:
            rec = _read_fortran_record(f, endian)
            xs = np.array(struct.unpack(endian + f'{ngroup}f', rec[:ngroup * 4]))
            if not np.allclose(xs, 0.0):
                xs_data[(matid, mtid)] = xs
            elif diagnostics is not None:
                _note(diagnostics, "dropped_values",
                      f"MAT{matid}/MT{mtid}: the cross sections are all zero and are not kept",
                      {"mat": matid, "mt": mtid}, values="cross_sections")
            where = {"mat": matid, "mt": mtid}
            if len(rec) >= 2 * ngroup * 4:
                stddevs[(matid, mtid)] = np.array(
                    struct.unpack(endian + f'{ngroup}f', rec[ngroup * 4:2 * ngroup * 4]))
                _note(diagnostics, "raw_stddev",
                      f"MAT{matid}/MT{mtid}: the standard deviations the file gives (NTYPE={_ntype})",
                      where, stddev=stddevs[(matid, mtid)].copy(), order="file")
            _note_long_record(diagnostics, "cross sections and standard deviations",
                              len(rec), 2 * ngroup * 4, where)

        relative = _COVERX_NTYPE_RELATIVE.get(_ntype)
        if _ntype not in _COVERX_NTYPE_RELATIVE:
            _note(diagnostics, "unit_assumed",
                  f"NTYPE={_ntype} is none of 1 (covariance), 2 (relative covariance) or "
                  "3 (correlation); the matrices are kept as written, with no flag",
                  ntype=_ntype, is_relative=None)

        # --- Covariance matrix blocks (nmtrix total) ----------------------
        covmat = CrossSectionCovariance(num_groups=ngroup, energy_unit=energy_unit)

        converted_grid, reverse = _coverx_energy_grid(
            energy_grid,
            energy_unit,
            ascending=ascending,
        )
        covmat.energy_grid = converted_grid

        # Store cross-sections (flip to ascending order if requested)
        for key, xs in xs_data.items():
            covmat.cross_sections[key] = xs[::-1] if reverse else xs

        for record in range(nmtrix):
            # Control record: mat1, mt1, mat2, mt2, nblock
            rec_ctrl = _read_fortran_record(f, endian)
            mat1, mt1, mat2, mt2, nblock = struct.unpack(endian + '5i', rec_ctrl)
            where = {"mat": mat2, "mt": mt2, "mat1": mat1, "mt1": mt1, "record": record}

            # Band + Legendre record: ngroup×(jband,ijj) + nblock×lgpr
            rec_band = _read_fortran_record(f, endian)
            n_ints = 2 * ngroup + nblock
            ints = struct.unpack(endian + f'{n_ints}i', rec_band[:n_ints * 4])

            jband = [ints[i * 2] for i in range(ngroup)]
            ijj = [ints[i * 2 + 1] for i in range(ngroup)]

            _note_long_record(diagnostics, "band", len(rec_band), n_ints * 4, where)

            # One data record per block of LGRP(N) consecutive groups (rows).
            lgrp = list(ints[2 * ngroup:2 * ngroup + nblock])
            if sum(lgrp) != ngroup:
                if nblock != 1:
                    raise InvalidDataFormatError(
                        f"COVERX matrix {record} (MAT{mat2}/MT{mt2} x MAT{mat1}/MT{mt1}): its "
                        f"{nblock} blocks hold {sum(lgrp)} groups (LGRP={lgrp}), not {ngroup}: "
                        f"{file_path}")
                _note(diagnostics, "count_mismatch",
                      f"LGRP={lgrp[0]} for the one block of a {ngroup}-group matrix; read as "
                      f"{ngroup}", where, declared=lgrp[0], found=ngroup)
                lgrp = [ngroup]
            vals: List[float] = []
            first_row = 0
            for rows in lgrp:
                kmax = sum(jband[first_row:first_row + rows])
                rec_data = _read_fortran_record(f, endian)
                vals.extend(struct.unpack(endian + f'{kmax}f', rec_data[:kmax * 4]))
                _note_long_record(diagnostics, "matrix data", len(rec_data), kmax * 4,
                                  dict(where, row=first_row + 1))
                first_row += rows

            if diagnostics is not None:
                outside = [j + 1 for j in range(ngroup) if jband[j] > 0
                           and (j - ijj[j] + 1 < 0 or j - ijj[j] + 1 + jband[j] > ngroup)]
                if outside:
                    _note(diagnostics, "index_out_of_range",
                          f"{len(outside)} rows have a band (JBAND, IJJ) that reaches outside "
                          f"the {ngroup}x{ngroup} matrix", where, rows=outside[:10], n=len(outside))

            # Unpack banded sparse into dense matrix
            matrix = np.zeros((ngroup, ngroup))
            offset = 0
            for j in range(ngroup):
                if jband[j] > 0:
                    start_col = j - ijj[j] + 1
                    matrix[j, start_col:start_col + jband[j]] = vals[offset:offset + jband[j]]
                    offset += jband[j]

            # Skip blocks that are exactly zero. Not "sums to about zero": a
            # small relative covariance, or one whose negative correlations
            # cancel its variances, sums to nearly nothing and is still data.
            if not np.any(matrix):
                _note(diagnostics, "dropped_block", "the matrix is all zero and is skipped",
                      where, reason="zero")
                continue

            # Skip unknown reaction types
            if not (_known_mt(mt1) and _known_mt(mt2)):
                _note(diagnostics, "dropped_block",
                      f"MT{mt2} x MT{mt1}: an MT kika does not know, so the matrix is skipped",
                      where, reason="unknown_mt")
                continue

            if _ntype == 3:
                sd_row, sd_col = stddevs.get((mat2, mt2)), stddevs.get((mat1, mt1))
                if sd_row is None or sd_col is None:
                    raise InvalidDataFormatError(
                        f"COVERX correlation matrix (NTYPE 3) MAT{mat2}/MT{mt2} x MAT{mat1}/MT{mt1} "
                        f"has no standard deviations for both pairs, so it cannot be turned "
                        f"into a covariance: {file_path}")
                _note(diagnostics, "raw_correlation",
                      f"MAT{mat2}/MT{mt2} x MAT{mat1}/MT{mt1}: the correlations (NTYPE 3) as "
                      "written, before the standard deviations multiply them",
                      where, correlation=matrix.copy(), order="file")
                matrix = matrix * np.outer(sd_row, sd_col)

            if reverse:
                matrix = np.flipud(np.fliplr(matrix))

            # COVERX control fields 1/2 identify the horizontal (column)
            # parameter; fields 3/4 identify the vertical (row) parameter.
            covmat.add_matrix(mat2, mt2, mat1, mt1, matrix, is_relative=relative)

    if covmat.num_matrices == 0:
        raise EmptyParsingError(
            f"No valid data was extracted from the binary COVERX file: {file_path}"
        )

    return covmat


# ---------------------------------------------------------------------------
# COVERX writers
# ---------------------------------------------------------------------------

def _write_coverx_binary(
    data: CrossSectionCovariance, file_path: str, title: str = '', endian: str = '>'
) -> None:
    """
    Write a :class:`CrossSectionCovariance` to a binary COVERX file (Fortran unformatted).

    Parameters
    ----------
    data : CrossSectionCovariance
        Covariance data to write.
    file_path : str
        Output file path.
    title : str, optional
        File title (max 18 characters). Default ``''``.
    endian : str, optional
        Endianness: ``'>'`` big-endian (default), ``'<'`` little-endian.
    """
    warnings.warn(
        "COVERX binary uses float32: covariance values will be truncated "
        "to ~7 significant figures.",
        stacklevel=3,
    )

    ngroup = data.num_groups
    energy_grid = list(data.energy_grid) if data.energy_grid else []

    # Collect unique (isotope, mt) pairs from matrices and cross_sections
    pairs_set = set()
    for idx in range(data.num_matrices):
        pairs_set.add((data.isotope_rows[idx], data.reaction_rows[idx]))
        pairs_set.add((data.isotope_cols[idx], data.reaction_cols[idx]))
    for key in data.cross_sections:
        pairs_set.add(key)
    pairs = sorted(pairs_set)

    nmmp = len(pairs)
    nmtrix = data.num_matrices
    nholl = max(1, (len(title) + 5) // 6)  # 6-byte COVERX Hollerith words

    # Determine if energy grid needs flipping (must be descending for COVERX)
    ascending_input = len(energy_grid) >= 2 and energy_grid[0] < energy_grid[-1]

    # Convert energy to eV if in MeV
    eg = list(energy_grid)
    if data.energy_unit == 'MeV':
        eg = [e * 1e6 for e in eg]

    # Ensure descending order
    if ascending_input:
        eg = list(reversed(eg))

    with open(file_path, 'wb') as f:
        # Record 1: File identification — title (18 bytes) + ivers (4 bytes)
        title_bytes = title[:18].ljust(18).encode('ascii')
        rec1 = title_bytes + struct.pack(endian + 'i', 1)
        _write_fortran_record(f, rec1, endian)

        # Record 2: File control — 7 integers
        rec2 = struct.pack(
            endian + '7i',
            ngroup, ngroup, 0, 2, nmmp, nmtrix, nholl,
        )
        _write_fortran_record(f, rec2, endian)

        # Record 3: File description — Hollerith words
        desc = title[:nholl * 6].ljust(nholl * 6).encode('ascii')
        _write_fortran_record(f, desc, endian)

        # Record 4: Energy group boundaries — (ngroup+1) float32, descending
        n_energies = ngroup + 1
        rec4 = struct.pack(endian + f'{n_energies}f', *eg[:n_energies])
        _write_fortran_record(f, rec4, endian)

        # Record 5: Pair metadata — nmmp × (matid, mtid, mwgt=4)
        triplets = []
        for iso, mt in pairs:
            triplets.extend([iso, mt, 4])
        rec5 = struct.pack(endian + f'{nmmp * 3}i', *triplets)
        _write_fortran_record(f, rec5, endian)

        # Records 6..6+nmmp-1: Cross-section data per pair
        pair_index = {p: i for i, p in enumerate(pairs)}
        for iso, mt in pairs:
            key = (iso, mt)
            if key in data.cross_sections:
                xs = np.array(data.cross_sections[key], dtype=np.float32)
                if ascending_input:
                    xs = xs[::-1]
            else:
                xs = np.zeros(ngroup, dtype=np.float32)
            # Standard COVERX stores the cross section followed by its
            # fractional error.  CrossSectionCovariance has no error-vector
            # field, so emit explicit zeros for the latter.
            errors = np.zeros(ngroup, dtype=np.float32)
            rec = struct.pack(endian + f'{2 * ngroup}f', *xs, *errors)
            _write_fortran_record(f, rec, endian)

        # Covariance blocks — one per matrix
        for idx in range(data.num_matrices):
            # COVERX writes the horizontal (column) parameter first and the
            # vertical (row) parameter second.
            mat1 = data.isotope_cols[idx]
            mt1 = data.reaction_cols[idx]
            mat2 = data.isotope_rows[idx]
            mt2 = data.reaction_rows[idx]
            matrix = data.matrices[idx].copy()

            # Flip to descending order if input is ascending
            if ascending_input:
                matrix = np.flipud(np.fliplr(matrix))

            # Control record: mat1, mt1, mat2, mt2, nblock=1
            ctrl = struct.pack(endian + '5i', mat1, mt1, mat2, mt2, 1)
            _write_fortran_record(f, ctrl, endian)

            # Compute banded storage
            jband, ijj, vals = _dense_to_banded(matrix)

            # Band record: interleaved jband[j], ijj[j] + lgpr=[ngroup]
            band_ints = []
            for j in range(ngroup):
                band_ints.append(jband[j])
                band_ints.append(ijj[j])
            band_ints.append(ngroup)  # lgpr for single block
            rec_band = struct.pack(endian + f'{len(band_ints)}i', *band_ints)
            _write_fortran_record(f, rec_band, endian)

            # Data record: packed band values as float32
            rec_data = struct.pack(endian + f'{len(vals)}f', *[float(v) for v in vals])
            _write_fortran_record(f, rec_data, endian)


def _write_e15_values(f, values: list) -> None:
    """Write floats 5 per line in Fortran E15.7 format."""
    buf = []
    for v in values:
        buf.append(f"{v:15.7E}")
        if len(buf) == 5:
            f.write(''.join(buf) + '\n')
            buf = []
    if buf:
        f.write(''.join(buf) + '\n')


def _write_coverx_text(data: CrossSectionCovariance, file_path: str, title: str = '') -> None:
    """
    Write a :class:`CrossSectionCovariance` to a text COVERX file.

    The output mirrors the format of SCALE text covariance files
    (e.g. ``scale.rev05.44groupcov.txt``).

    Parameters
    ----------
    data : CrossSectionCovariance
        Covariance data to write.
    file_path : str
        Output file path.
    title : str, optional
        File title. Default ``''``.
    """
    if data.cross_sections:
        warnings.warn(
            f"COVERX text format does not support cross-section storage. "
            f"{len(data.cross_sections)} cross-section vector(s) will be lost.",
            stacklevel=3,
        )

    ngroup = data.num_groups
    energy_grid = list(data.energy_grid) if data.energy_grid else []
    nmtrix = data.num_matrices

    # Collect unique (isotope, mt) pairs
    pairs_set = set()
    for idx in range(data.num_matrices):
        pairs_set.add((data.isotope_rows[idx], data.reaction_rows[idx]))
        pairs_set.add((data.isotope_cols[idx], data.reaction_cols[idx]))
    nmmp = len(pairs_set)

    # Determine if energy grid needs flipping
    ascending_input = len(energy_grid) >= 2 and energy_grid[0] < energy_grid[-1]

    # Convert to eV if needed
    eg = list(energy_grid)
    if data.energy_unit == 'MeV':
        eg = [e * 1e6 for e in eg]

    # Ensure descending order
    if ascending_input:
        eg = list(reversed(eg))

    with open(file_path, 'w') as f:
        # Line 1: Title
        f.write(title + '\n')

        # Line 2: ngroup, 2, nmmp, nmtrix in I12 format
        f.write(f"{ngroup:12d}{2:12d}{nmmp:12d}{nmtrix:12d}\n")

        # Energy grid: ngroup+1 values, E15.7, descending
        _write_e15_values(f, eg)

        # Covariance matrices
        for idx in range(data.num_matrices):
            iso_r = data.isotope_rows[idx]
            mt_r = data.reaction_rows[idx]
            iso_c = data.isotope_cols[idx]
            mt_c = data.reaction_cols[idx]
            matrix = data.matrices[idx].copy()

            # Flip to descending if input ascending
            if ascending_input:
                matrix = np.flipud(np.fliplr(matrix))

            # Header: horizontal/column pair, then vertical/row pair.
            f.write(
                f"{iso_c:12d}{mt_c:12d}{iso_r:12d}{mt_r:12d}{1:12d}\n"
            )

            # Dense values: ngroup² values, 5 per line, E15.7
            flat = matrix.flatten().tolist()
            _write_e15_values(f, flat)


def _known_mt(mt: int) -> bool:
    """A reaction of ENDF-6 (MT 1 to 891, the lumped 851-870 included) or one of kika's table, as SCALE's 1018."""
    return 1 <= mt <= 891 or mt in MT_TO_REACTION


def _as_relative(data):
    """*data* itself if every block is relative (a missing flag counts), else a copy made relative."""
    flags = list(data.is_relative) + [True] * (len(data.matrices) - len(data.is_relative))
    if all(flags):
        return data
    if isinstance(data, LegendreCovariance):
        raise ValueError(
            "the file holds relative covariances and this MF34 covariance has absolute "
            "(LB=0) blocks; there is no a_L here to convert them"
        )
    relative = data.copy()
    for i, is_relative in enumerate(flags):
        if is_relative:
            continue
        row = (relative.isotope_rows[i], relative.reaction_rows[i])
        col = (relative.isotope_cols[i], relative.reaction_cols[i])
        xs_row, xs_col = relative.cross_sections.get(row), relative.cross_sections.get(col)
        if xs_row is None or xs_col is None:
            raise ValueError(
                f"the file holds relative covariances and block {row} x {col} is "
                f"absolute with no stored cross section to convert it"
            )
        scale = np.outer(np.asarray(xs_row, dtype=float), np.asarray(xs_col, dtype=float))
        if np.any(scale == 0.0):
            raise ValueError(
                f"the file holds relative covariances and block {row} x {col} is "
                f"absolute over a zero cross section"
            )
        relative.matrices[i] = np.asarray(relative.matrices[i], dtype=float) / scale
    relative.is_relative = [True] * len(relative.matrices)
    return relative


def _refuse_not_given(data, file_format: str) -> None:
    """ValueError if a covariance has a value that is not finite, which *file_format* cannot hold."""
    from kika._utils import zaid_to_symbol

    reactions = sorted({(int(zaid), int(mt)) for zaid, mt, matrix in zip(
        data.isotope_rows, data.reaction_rows, data.matrices) if not np.isfinite(matrix).all()})
    if reactions:
        raise ValueError(
            f"a {file_format} file cannot hold a covariance that is not given in some groups (nan): "
            + ", ".join(f"{zaid_to_symbol(zaid)} MT{mt}" for zaid, mt in reactions))


def write_coverx(
    data: CrossSectionCovariance, file_path: str, fmt: str = 'binary',
    title: str = '', endian: str = '>',
) -> None:
    """
    Write a :class:`~kika.cov.CrossSectionCovariance` to a COVERX covariance file (text or binary).

    The file holds its group boundaries in eV, descending: an ascending grid is
    reversed on output, together with both axes of every matrix and the
    cross-section vectors, and an ``energy_unit`` of ``'MeV'`` is converted to
    eV. The file holds relative covariances: a relative block (or one with no
    flag) is written as stored, an absolute one divided by the outer product of
    the stored cross sections of its row and column reactions. *data* is not
    modified.

    Parameters
    ----------
    data : CrossSectionCovariance
        Covariance data to write.
    file_path : str
        Output file path.
    fmt : str, optional
        ``'text'`` writes a text file, which keeps no cross-section vectors (a
        warning says how many are lost). Any other value, ``'binary'`` by
        default, writes a binary file, which stores values as float32 (about
        seven significant figures; a warning is issued) and a zero cross-section
        vector for a reaction that has none.
    title : str, optional
        File title / description. A binary file requires ASCII.
    endian : str, optional
        Byte order of a binary file: ``'>'`` big-endian (default) or ``'<'``
        little-endian. A text file ignores it.

    Raises
    ------
    TypeError
        If *data* is a :class:`~kika.cov.LegendreCovariance`.
    ValueError
        If an absolute block has no stored cross section for its row or column
        reaction, or one of them is zero.
    """
    if isinstance(data, LegendreCovariance):
        raise TypeError(
            "COVERX format does not support MF34 (angular distribution) covariances. "
            "Use write_covfil() instead."
        )
    data = _as_relative(data)
    if fmt == 'text':
        _write_coverx_text(data, file_path, title=title)
    else:
        _write_coverx_binary(data, file_path, title=title, endian=endian)


# ---------------------------------------------------------------------------
# BOXER format constants
# ---------------------------------------------------------------------------

# Value field formats: nvf -> (values_per_line, field_width)
# Fortran formats from NJOY BOXR subroutine
_BOXER_VALUE_FORMATS = {
    7:  (11, 7),   # (11F7.4)
    8:  (10, 8),   # (10F8.5)
    9:  (8,  9),   # (1P8E9.2)
    10: (8,  10),  # (1P8E10.3) — NJOY default
    11: (7,  11),  # (1P7E11.4)
    12: (6,  12),  # (1P6E12.5)
    13: (6,  13),  # (1P6E13.6)
    14: (5,  14),  # (1P5E14.7)
}

# Control integer field formats: ncf -> (values_per_line, field_width)
_BOXER_CONTROL_FORMATS = {
    1: (80, 1), 2: (40, 2), 3: (26, 3),
    4: (20, 4), 5: (16, 5), 6: (13, 6),
}


# ---------------------------------------------------------------------------
# BOXER header parsing / formatting
# ---------------------------------------------------------------------------

def _parse_boxer_header(line: str) -> dict:
    """
    Parse a BOXER 80-character header card.

    Fortran format: ``(I1, A3, 8A4, 2(I5,I4), 2(I4,I3), 3I4)``

    Returns
    -------
    dict
        Keys: itype, hlib, hdescr, mat, mt, mat1, mt1,
              nval, nvf, ncon, ncf, nrowm, nrowh, ncolh
    """
    # Pad line to at least 80 chars
    line = line.rstrip('\n').ljust(80)
    return {
        'itype':  int(line[0:1].strip() or 0),
        'hlib':   line[1:4],
        'hdescr': line[4:36],
        'mat':    int(line[36:41].strip() or 0),
        'mt':     int(line[41:45].strip() or 0),
        'mat1':   int(line[45:50].strip() or 0),
        'mt1':    int(line[50:54].strip() or 0),
        'nval':   int(line[54:58].strip() or 0),
        'nvf':    int(line[58:61].strip() or 0),
        'ncon':   int(line[61:65].strip() or 0),
        'ncf':    int(line[65:68].strip() or 0),
        'nrowm':  int(line[68:72].strip() or 0),
        'nrowh':  int(line[72:76].strip() or 0),
        'ncolh':  int(line[76:80].strip() or 0),
    }


def _format_boxer_header(
    itype: int, mat: int, mt: int, mat1: int, mt1: int,
    nval: int, nvf: int, ncon: int, ncf: int,
    nrowm: int, nrowh: int, ncolh: int,
    hlib: str = '', hdescr: str = '',
) -> str:
    """
    Format a BOXER 80-character header card.

    Fortran format: ``(I1, A3, 8A4, 2(I5,I4), 2(I4,I3), 3I4)``
    """
    text = f"{itype:1d}"
    text += f"{hlib:3s}"
    text += f"{hdescr:32s}"
    text += f"{mat:5d}{mt:4d}{mat1:5d}{mt1:4d}"
    text += f"{nval:4d}{nvf:3d}{ncon:4d}{ncf:3d}"
    text += f"{nrowm:4d}{nrowh:4d}{ncolh:4d}"
    return text


# ---------------------------------------------------------------------------
# BOXER value / control integer I/O
# ---------------------------------------------------------------------------

def _read_boxer_values(lines: list, cursor: int, nval: int, nvf: int):
    """
    Read *nval* floating-point values from BOXER value lines.

    Returns ``(values, new_cursor)``.
    """
    if nval == 0:
        return [], cursor
    vpl, width = _BOXER_VALUE_FORMATS[nvf]
    values = []
    while len(values) < nval:
        line = lines[cursor].rstrip('\n')
        for i in range(vpl):
            if len(values) >= nval:
                break
            field = line[i * width:(i + 1) * width]
            if not field.strip():
                values.append(0.0)
            else:
                values.append(float(field))
        cursor += 1
    return values, cursor


def _read_boxer_controls(lines: list, cursor: int, ncon: int, ncf: int):
    """
    Read *ncon* control integers from BOXER control lines.

    Returns ``(controls, new_cursor)``.
    """
    if ncon == 0:
        return [], cursor
    vpl, width = _BOXER_CONTROL_FORMATS[ncf]
    controls = []
    while len(controls) < ncon:
        line = lines[cursor].rstrip('\n')
        for i in range(vpl):
            if len(controls) >= ncon:
                break
            field = line[i * width:(i + 1) * width]
            if not field.strip():
                controls.append(0)
            else:
                controls.append(int(field))
        cursor += 1
    return controls, cursor


def _write_boxer_values(f, values: list, nvf: int) -> None:
    """Write floating-point values using BOXER value format *nvf*."""
    vpl, width = _BOXER_VALUE_FORMATS[nvf]
    # Determine Fortran-style format
    if nvf <= 8:
        # Fw.d format (fixed-point)
        decimals = width - 3  # sign + digit + dot
    else:
        # 1PEw.d format (scientific): sign + digit + dot + d + E + sign + 2-digit exp = 7 + d
        decimals = width - 7
    buf = []
    for i, v in enumerate(values):
        if nvf <= 8:
            s = f"{v:{width}.{decimals}f}"
        else:
            s = f"{v:>{width}.{decimals}E}"
        buf.append(s)
        if len(buf) == vpl:
            f.write(''.join(buf) + '\n')
            buf = []
    if buf:
        f.write(''.join(buf) + '\n')


def _write_boxer_controls(f, controls: list, ncf: int) -> None:
    """Write control integers using BOXER control format *ncf*."""
    vpl, width = _BOXER_CONTROL_FORMATS[ncf]
    buf = []
    for c in controls:
        buf.append(f"{c:{width}d}")
        if len(buf) == vpl:
            f.write(''.join(buf) + '\n')
            buf = []
    if buf:
        f.write(''.join(buf) + '\n')


# ---------------------------------------------------------------------------
# BOXER decompression (from NJOY BOXR algorithm)
# ---------------------------------------------------------------------------

def _decompress_boxer(
    xval: list, icons: list,
    nrowh: int, ncolh: int,
    istart: int = 0, matrix: np.ndarray = None,
) -> np.ndarray:
    """
    Decompress BOXER compressed data into a dense matrix.

    Parameters
    ----------
    xval : list of float
        Compressed values.
    icons : list of int
        Control integers (positive = carry-down, negative = new value).
    nrowh : int
        Total number of rows in the matrix.
    ncolh : int
        Number of columns (0 → symmetric, matrix is nrowh×nrowh).
    istart : int
        Starting row for continuation blocks.
    matrix : np.ndarray or None
        Existing matrix for continuation; created if None.

    Returns
    -------
    np.ndarray
        Decompressed matrix.
    """
    symmetric = (ncolh == 0)
    ncol = nrowh if symmetric else ncolh
    if matrix is None:
        matrix = np.zeros((nrowh, ncol))

    controls = np.asarray(icons, dtype=np.int64)
    counts, loads = np.abs(controls), controls < 0
    values = np.zeros(len(controls))
    values[loads] = xval[:int(loads.sum())]
    loads, values = np.repeat(loads, counts), np.repeat(values, counts)

    start, i = 0, istart
    while start < len(loads):
        first = i if symmetric else 0
        stop = min(start + ncol - first, len(loads))
        cells = slice(first, first + stop - start)
        # A page carries nothing down from the one before it.
        above = matrix[i - 1, cells] if i > istart else 0.0
        row = np.where(loads[start:stop], values[start:stop], above)
        matrix[i, cells] = row
        if symmetric:
            matrix[cells, i] = row
        start, i = stop, i + 1

    return matrix


# ---------------------------------------------------------------------------
# BOXER compression
# ---------------------------------------------------------------------------

#: Values and controls of one page, as NJOY's COVR (covr.f90 press). The header has four
#: characters for each count, so a matrix that needs more goes in several pages.
_BOXER_PAGE_VALUES, _BOXER_PAGE_CONTROLS = 880, 900
_BOXER_LARGEST_COUNT = 9999


def _compress_boxer(matrix: np.ndarray, symmetric: bool = True, paged: bool = False):
    """
    Compress a dense matrix into BOXER format, as one or more pages.

    Parameters
    ----------
    matrix : np.ndarray
        Dense matrix to compress. Numbers below 1e-30 are written as zero.
    symmetric : bool
        If True, only traverse the upper triangle.
    paged : bool
        If True, start a page when the next row may not fit in one of COVR's; the first
        row of a page takes nothing from the row above. Otherwise there is one page.

    Returns
    -------
    list of tuple
        For each page: the row after its last one, the values (list of float) and the
        control integers (list of int: positive = carry-down, negative = new value).

    Raises
    ------
    ValueError
        If a page has more numbers than its header can count.
    """
    small = 1e-30
    matrix = np.where(np.abs(matrix) < small, 0.0, matrix)
    nrow, ncol = matrix.shape
    pages, xval, icons = [], [], []

    def close(row):
        if max(len(xval), len(icons)) > _BOXER_LARGEST_COUNT:
            raise ValueError(f"a BOXER page counts up to {_BOXER_LARGEST_COUNT} numbers and one here needs "
                             f"{max(len(xval), len(icons))}: use write_coverx() or write_covfil()")
        pages.append((row, xval[:], icons[:]))
        xval.clear()
        icons.clear()

    for i in range(nrow):
        row = matrix[i, i if symmetric else 0:]
        if paged and icons and (len(xval) + len(row) + 1 > _BOXER_PAGE_VALUES
                                or len(icons) + len(row) + 1 > _BOXER_PAGE_CONTROLS):
            close(i)
        above = matrix[i - 1, i if symmetric else 0:] if icons else np.zeros(len(row))
        carried = np.abs(row - above) <= small
        begins = np.ones(len(row), dtype=bool)
        begins[1:] = (carried[1:] != carried[:-1]) | (~carried[1:] & (np.abs(row[1:] - row[:-1]) > small))
        first = np.flatnonzero(begins)
        for k, count in zip(first, np.diff(np.append(first, len(row)))):
            if carried[k]:
                if icons and icons[-1] > 0:
                    icons[-1] += int(count)
                else:
                    icons.append(int(count))
            elif k == 0 and icons and icons[-1] < 0 and abs(row[0] - xval[-1]) <= small:
                icons[-1] -= int(count)
            else:
                icons.append(-int(count))
                xval.append(float(row[k]))
    close(nrow)
    return pages


def _write_boxer_block(f, matrix: np.ndarray, nvf: int, *, symmetric: bool = False, **header) -> None:
    """Write a vector (ITYPE 0, 1, 2; one page) or a matrix (ITYPE 3, 4) with a header per page."""
    nrow, ncol = matrix.shape
    for end, xval, icons in _compress_boxer(matrix, symmetric=symmetric, paged=ncol > 1):
        ncf = _choose_boxer_ncf(icons)
        f.write(_format_boxer_header(nval=len(xval), nvf=nvf, ncon=len(icons), ncf=ncf, nrowm=nrow - end,
                                     nrowh=nrow, ncolh=0 if symmetric else ncol, **header) + '\n')
        _write_boxer_values(f, xval, nvf)
        _write_boxer_controls(f, icons, ncf)


def _choose_boxer_ncf(controls: list) -> int:
    """Pick the smallest NCF that fits the maximum |control value|."""
    if not controls:
        return 4
    max_pos = max((c for c in controls if c > 0), default=0)
    max_neg_abs = max((abs(c) for c in controls if c < 0), default=0)
    has_neg = max_neg_abs > 0
    for ncf in sorted(_BOXER_CONTROL_FORMATS.keys()):
        _, width = _BOXER_CONTROL_FORMATS[ncf]
        # Positive: up to 10^width - 1
        max_pos_repr = 10 ** width - 1
        # Negative: sign takes 1 char, so up to -(10^(width-1) - 1)
        max_neg_repr = 10 ** (width - 1) - 1 if width > 1 else 0
        if max_pos <= max_pos_repr and (not has_neg or max_neg_abs <= max_neg_repr):
            return ncf
    return 6  # largest available


# ---------------------------------------------------------------------------
# Public API — BOXER format
# ---------------------------------------------------------------------------

def read_boxer(file_path: str, energy_unit: str = 'eV',
               diagnostics: Optional[list] = None) -> CrossSectionCovariance:
    """
    Read a BOXER card-image (ASCII) covariance file and return a CrossSectionCovariance.

    BOXER is produced by NJOY's COVR module. It stores energy boundaries,
    cross-section vectors, standard-deviation vectors, and covariance or
    correlation matrices in a compressed card-image format.

    The energy grid is kept in the order of the file (no reordering). A
    covariance matrix (ITYPE 3) is stored as read; a correlation matrix
    (ITYPE 4) is multiplied by the outer product of the standard-deviation
    vectors (ITYPE 2) of its row and column reactions, wherever they are in the
    file, so it comes back as a covariance in the units of those vectors. The reader leaves ``is_relative``
    empty (no per-matrix flag). A block that is exactly zero is skipped.

    Parameters
    ----------
    file_path : str
        Path to the BOXER file.
    energy_unit : str, optional
        Energy unit for the energy grid: ``'eV'`` (default) or ``'MeV'``.
        BOXER holds eV; ``'MeV'`` converts the values, not just the label.
        Matrix values, standard deviations and cross sections are not touched.
    diagnostics : list, optional
        If given, :class:`ReadEvent` entries are appended to it: each header
        as declared, the standard deviations and correlations as written, and
        everything the reader drops. The result does not depend on it.

    Returns
    -------
    CrossSectionCovariance
        The grid is in ``energy_grid``, and ``num_groups`` is one less than its
        length. ``cross_sections`` holds the ITYPE 1 vectors, as stored.

    Raises
    ------
    EmptyParsingError
        If no valid covariance matrices were found.
    InvalidDataFormatError
        If a correlation matrix (ITYPE 4) comes without the standard
        deviations (ITYPE 2) of both its reactions.
    ValueError
        If *energy_unit* is not ``'eV'`` or ``'MeV'``.
    """
    _ev_grid_in([], energy_unit)  # validates the unit before reading anything
    lines = read_lines(file_path)

    covmat = CrossSectionCovariance(energy_unit=energy_unit)
    stddevs: Dict[Tuple[int, int], np.ndarray] = {}  # for correlation→covariance
    cursor = 0

    # Current matrix being assembled (for continuation blocks)
    cur_matrix = None
    cur_mat = cur_mt = cur_mat1 = cur_mt1 = 0
    cur_nrowh = cur_ncolh = 0
    cur_itype = 0
    cur_row = 0
    cur_cells = 0
    cur_where: Dict[str, Any] = {}
    itypes: Dict[int, int] = {}
    finished: List[Tuple[int, int, int, int, int, np.ndarray, Dict[str, Any]]] = []

    while cursor < len(lines):
        line = lines[cursor]
        if len(line.strip()) == 0:
            cursor += 1
            continue

        hdr = _parse_boxer_header(line)
        cursor += 1

        itype = hdr['itype']
        mat = hdr['mat']
        mt = hdr['mt']
        mat1 = hdr['mat1']
        mt1 = hdr['mt1']
        nval = hdr['nval']
        nvf = hdr['nvf']
        ncon = hdr['ncon']
        ncf = hdr['ncf']
        nrowm = hdr['nrowm']
        nrowh = hdr['nrowh']
        ncolh = hdr['ncolh']

        # Read values and controls
        header_line = cursor
        xval, cursor = _read_boxer_values(lines, cursor, nval, nvf)
        icons, cursor = _read_boxer_controls(lines, cursor, ncon, ncf)
        if diagnostics is not None:
            itypes[itype] = itypes.get(itype, 0) + 1
            where = {"mat": mat, "mt": mt, "mat1": mat1, "mt1": mt1, "line": header_line}
            if sum(itypes.values()) == 1:
                _note(diagnostics, "declared",
                      f"BOXER {hdr['hlib']!r} {hdr['hdescr'].strip()!r}",
                      format="boxer", hlib=hdr['hlib'], hdescr=hdr['hdescr'].strip())
            new_values = sum(1 for ic in icons if ic < 0)
            if new_values != nval:
                _note(diagnostics, "count_mismatch",
                      f"ITYPE {itype}: NVAL={nval} values declared, the controls load {new_values}",
                      where, declared=nval, found=new_values, itype=itype)

        if itype == 0:
            # Energy boundaries
            # Decompress the vector
            vec = _decompress_boxer(xval, icons, nrowh, ncolh if ncolh > 0 else 1)
            energy_grid = vec[:, 0].tolist() if vec.shape[1] == 1 else vec[0, :].tolist()
            energy_grid = _ev_grid_in(energy_grid, energy_unit)  # BOXER holds eV
            covmat.energy_grid = energy_grid
            covmat.num_groups = len(energy_grid) - 1

        elif itype == 1:
            # Cross-section vector
            vec = _decompress_boxer(xval, icons, nrowh, ncolh if ncolh > 0 else 1)
            xs = vec[:, 0] if vec.shape[1] == 1 else vec[0, :]
            zaid = int(_map_mat(str(mat)))
            covmat.cross_sections[(zaid, mt)] = xs

        elif itype == 2:
            # Standard-deviation vector
            vec = _decompress_boxer(xval, icons, nrowh, ncolh if ncolh > 0 else 1)
            sd = vec[:, 0] if vec.shape[1] == 1 else vec[0, :]
            zaid = int(_map_mat(str(mat)))
            stddevs[(zaid, mt)] = sd
            _note(diagnostics, "raw_stddev", f"MAT{mat}/MT{mt}: the standard deviations (ITYPE 2)",
                  {"mat": mat, "mt": mt}, stddev=np.array(sd, copy=True), order="file")

        elif itype in (3, 4):
            # Covariance (3) or correlation (4) matrix.
            # BOXER emits blocks in forward row order; ``nrowm`` is the count of
            # rows still BELOW this block, i.e. (nrowh - 1) - last_row_in_block.
            # The first block of a matrix carries the largest ``nrowm``; the
            # final block has ``nrowm == 0``. ``nrowm`` is NOT a starting row.
            key = (mat, mt, mat1, mt1, itype)
            is_new_matrix = (
                cur_matrix is None
                or key != (cur_mat, cur_mt, cur_mat1, cur_mt1, cur_itype)
            )
            if is_new_matrix:
                if cur_matrix is not None:
                    _note(diagnostics, "dropped_block",
                          f"the matrix MAT{cur_mat}/MT{cur_mt} x MAT{cur_mat1}/MT{cur_mt1} "
                          "ends before its last block (NROWM never reached 0) and is lost",
                          cur_where, reason="unfinished")
                cur_cells = 0
                cur_where = {"mat": mat, "mt": mt, "mat1": mat1, "mt1": mt1, "line": header_line}
                ncol_init = nrowh if ncolh == 0 else ncolh
                cur_matrix = np.zeros((nrowh, ncol_init))
                cur_mat, cur_mt, cur_mat1, cur_mt1 = mat, mt, mat1, mt1
                cur_nrowh, cur_ncolh = nrowh, ncolh
                cur_itype = itype
                cur_row = 0

            cur_matrix = _decompress_boxer(
                xval, icons, cur_nrowh, cur_ncolh,
                istart=cur_row, matrix=cur_matrix,
            )
            cur_row = nrowh - nrowm
            cur_cells += sum(abs(ic) for ic in icons)

            if nrowm == 0:
                expected = (cur_nrowh * (cur_nrowh + 1) // 2 if cur_ncolh == 0
                            else cur_nrowh * cur_ncolh)
                if cur_cells != expected:
                    _note(diagnostics, "count_mismatch",
                          f"the controls fill {cur_cells} cells of a matrix that has {expected}",
                          cur_where, declared=expected, found=cur_cells, itype=cur_itype)
                finished.append((cur_mat, cur_mt, cur_mat1, cur_mt1, cur_itype, cur_matrix, cur_where))
                cur_matrix = None
                cur_row = 0

    if cur_matrix is not None:
        _note(diagnostics, "dropped_block",
              f"the matrix MAT{cur_mat}/MT{cur_mt} x MAT{cur_mat1}/MT{cur_mt1} ends with the "
              "file before its last block (NROWM never reached 0) and is lost",
              cur_where, reason="unfinished")

    # COVR writes a correlation before the standard deviations of its second reaction.
    for m, r, m1, r1, itype_, matrix, where in finished:
        zaid_row, zaid_col = int(_map_mat(str(m))), int(_map_mat(str(m1)))
        if itype_ == 4:
            sd_row, sd_col = stddevs.get((zaid_row, r)), stddevs.get((zaid_col, r1))
            if sd_row is None or sd_col is None:
                missing = [f"MAT{a} MT{b}" for a, b, s in ((m, r, sd_row), (m1, r1, sd_col))
                           if s is None]
                raise InvalidDataFormatError(
                    f"BOXER correlation matrix (ITYPE 4) MAT{m} MT{r} x MAT{m1} MT{r1} has no "
                    f"standard deviations (ITYPE 2) for {', '.join(missing)} in the file, so it "
                    f"cannot be turned into a covariance: {file_path}"
                )
            _note(diagnostics, "raw_correlation",
                  f"MAT{m}/MT{r} x MAT{m1}/MT{r1}: the correlations (ITYPE 4) as written, "
                  "before the standard deviations multiply them",
                  where, correlation=np.array(matrix, copy=True), order="file")
            matrix = matrix * np.outer(sd_row, sd_col)
        if np.any(matrix):  # only an exactly-zero block is skipped
            covmat.add_matrix(zaid_row, r, zaid_col, r1, matrix)
        else:
            _note(diagnostics, "dropped_block", "the matrix is all zero and is skipped",
                  where, reason="zero")
    if diagnostics is not None:
        _note(diagnostics, "declared",
              "headers by ITYPE: " + ", ".join(f"{k}: {v}" for k, v in sorted(itypes.items())),
              format="boxer", itypes=dict(sorted(itypes.items())))
        if not covmat.is_relative:
            _note(diagnostics, "unit_assumed",
                  "BOXER does not say whether its covariances are relative (it follows the "
                  "irelco of COVR); no flag is kept, so kika reads every matrix as relative",
                  is_relative=None)
        _note_repeated_blocks(covmat, diagnostics)
    if covmat.num_matrices == 0:
        raise EmptyParsingError(
            f"No valid data was extracted from the BOXER file: {file_path}"
        )
    return covmat


def write_boxer(
    data: CrossSectionCovariance, file_path: str,
    hlibid: str = '', hdescr: str = '',
    nvf: int = 10,
) -> None:
    """
    Write a :class:`~kika.cov.CrossSectionCovariance` to a BOXER card-image (ASCII) file.

    The energy grid is written in the order held (no reordering), in eV (an
    ``energy_unit`` of ``'MeV'`` is converted, with a warning). Each matrix is
    written as a relative covariance (ITYPE 3): a relative block (or one with no
    flag) as stored, an absolute one divided by the outer product of the stored
    cross sections of its row and column reactions (*data* is not modified).
    For every diagonal block (same isotope and
    MT on both axes) the file also gets a standard-deviation vector, the square
    root of the diagonal with negative entries taken as zero, and every
    cross-section vector found for a reaction of a matrix is written once.

    Parameters
    ----------
    data : CrossSectionCovariance
        Covariance data to write.
    file_path : str
        Output file path.
    hlibid : str, optional
        Library identifier (3 chars max). Default ``''``.
    hdescr : str, optional
        Description (32 chars max). Default ``''``.
    nvf : int, optional
        Value format code (7–14). Default 10 (``1P8E10.3``, four significant
        figures). A code of 10 or less issues a warning about the precision.

    Raises
    ------
    TypeError
        If *data* is a :class:`~kika.cov.LegendreCovariance`.
    ValueError
        If a covariance is not given (``nan``) in some group,
        an isotope maps to a MAT above 99999 (the field has five characters),
        or an absolute block has no stored cross section for its row or column
        reaction, or one of them is zero.
    """
    if isinstance(data, LegendreCovariance):
        raise TypeError(
            "BOXER format does not support MF34 (angular distribution) covariances. "
            "Use write_covfil() instead."
        )
    _refuse_not_given(data, "BOXER")
    data = _as_relative(data)

    # Check for MAT overflow (BOXER I5 field: max 99999)
    bad_zaids = set()
    for idx in range(data.num_matrices):
        for zaid in [data.isotope_rows[idx], data.isotope_cols[idx]]:
            mat_val = _own_mat(data, zaid)
            if mat_val > 99999:
                bad_zaids.add(zaid)
    if bad_zaids:
        raise ValueError(
            f"BOXER MAT field is 5 characters (max 99999). "
            f"The following isotope IDs exceed this limit and would produce "
            f"corrupted output: {sorted(bad_zaids)}. "
            f"Use write_coverx() for these isotopes."
        )

    if nvf <= 10:
        warnings.warn(
            f"BOXER NVF={nvf} provides {nvf - 6} significant figures. "
            f"Consider nvf=14 for higher precision.",
            stacklevel=2,
        )

    energy_grid = list(data.energy_grid) if data.energy_grid else []

    # Convert MeV to eV if needed
    if data.energy_unit == 'MeV':
        energy_grid = [e * 1e6 for e in energy_grid]
        warnings.warn(
            "Energy grid converted from MeV to eV for BOXER output.",
            stacklevel=2,
        )

    label = dict(hlib=hlibid[:3], hdescr=hdescr[:32])

    def column(values):
        return np.asarray(values, dtype=float).reshape(-1, 1)

    with open(file_path, 'w') as f:
        # --- ITYPE=0: Energy boundaries ---
        if energy_grid:
            _write_boxer_block(f, column(energy_grid), nvf, itype=0, mat=0, mt=0, mat1=0, mt1=0, **label)

        # --- ITYPE=1/2: Cross-sections and std-devs for diagonal blocks ---
        written_xs = set()
        blocks = list(zip(data.isotope_rows, data.reaction_rows, data.isotope_cols, data.reaction_cols, data.matrices))
        for iso_r, mt_r, iso_c, mt_c, matrix in blocks:
            for key in ((iso_r, mt_r), (iso_c, mt_c)):
                if key not in written_xs and key in data.cross_sections:
                    _write_boxer_block(f, column(data.cross_sections[key]), nvf, itype=1,
                                       mat=_own_mat(data, key[0]), mt=key[1], mat1=0, mt1=0, **label)
                    written_xs.add(key)
            if iso_r == iso_c and mt_r == mt_c:
                _write_boxer_block(f, column(np.sqrt(np.maximum(np.diag(matrix), 0.0))), nvf, itype=2,
                                   mat=_own_mat(data, iso_r), mt=mt_r, mat1=0, mt1=0, **label)

        # --- ITYPE=3: Covariance matrices ---
        for iso_r, mt_r, iso_c, mt_c, matrix in blocks:
            _write_boxer_block(f, np.asarray(matrix, dtype=float), nvf, symmetric=iso_r == iso_c and mt_r == mt_c,
                               itype=3, mat=_own_mat(data, iso_r), mt=mt_r, mat1=_own_mat(data, iso_c), mt1=mt_c, **label)


# ---------------------------------------------------------------------------
# Public API — COVFIL / GENDF (NJOY format)
_TENDL_MATMT = re.compile(r"mat-mt=\(\s*(\d+),\s*(\d+)\)")


def _tendl_table(lines: List[str], cursor: int, columns: int, where: Dict[str, Any],
                 diagnostics: Optional[list]) -> Tuple[np.ndarray, int]:
    """The group table after a ``material`` header: one row per group, ``columns`` numbers each."""
    rows = []
    while cursor < len(lines):
        tokens = lines[cursor].split()
        if len(tokens) != columns or not tokens[0].isdigit():
            break
        try:
            rows.append([float(t) for t in tokens])
        except ValueError:
            break
        cursor += 1
    table = np.array(rows, dtype=float).reshape(-1, columns)
    if table.size and not np.array_equal(table[:, 0], np.arange(1, len(table) + 1)):
        _note(diagnostics, "row_order", "the group numbers of the table are not 1, 2, 3, ...",
              where, groups=table[:, 0].astype(int).tolist())
    return table, cursor


def _tendl_correlation(lines: List[str], cursor: int, ngroup: int, where: Dict[str, Any],
                       diagnostics: Optional[list]) -> Tuple[np.ndarray, int]:
    """The panels after ``<<< correlation matrix >>>``, in thousandths; ``*****`` becomes NaN."""
    rho = np.zeros((ngroup, ngroup))
    overflow = []
    out_of_range = 0
    cursor += 2  # the marker and the 'column material ... vs row material ...' line
    while cursor < len(lines) and lines[cursor].split()[:1] == ["row"]:
        cols = [int(t) - 1 for t in lines[cursor].split()[1:]]
        cursor += 2  # the 'row' header and the 'column-----' rule
        while cursor < len(lines):
            line = lines[cursor]
            head = line[:6].strip()
            if not head.isdigit():
                break
            g = int(head) - 1
            for k, c in enumerate(cols):
                field_ = line[6 + 5 * k: 11 + 5 * k]
                if not (0 <= g < ngroup and 0 <= c < ngroup):
                    out_of_range += 1
                    continue
                if "*" in field_:
                    rho[g, c] = np.nan
                    overflow.append((g + 1, c + 1))
                else:
                    rho[g, c] = int(field_) / 1000.0
            cursor += 1
    if overflow:
        _note(diagnostics, "dropped_values",
              f"{len(overflow)} correlations are printed as ***** (the value does not fit "
              "the field) and are kept as NaN", where, reason="overflow", cells=overflow)
    if out_of_range:
        _note(diagnostics, "index_out_of_range",
              f"{out_of_range} correlations sit at a group outside 1..{ngroup} and are dropped",
              where, count=out_of_range, ngroup=ngroup)
    return rho, cursor


def read_tendl_matrix(file_path: str, energy_unit: str = 'eV',
                      diagnostics: Optional[list] = None) -> CrossSectionCovariance:
    """
    Read a TENDL covariance listing (``*-njoy-cov-187g.all.300.K.matrix``).

    For many of its nuclides TENDL publishes a text listing of the covariances
    processed with NJOY. For each reaction it gives a table of groups (upper
    boundary in eV, cross section, relative and absolute standard deviation);
    for each pair of reactions, a table with both cross sections and both
    relative standard deviations. Each table is followed by the correlation
    matrix in thousandths, in panels of 25 groups, with only the groups whose
    standard deviation is not zero printed. The lines of a panel are the groups
    of the first reaction of the pair and its columns those of the second.

    Each block comes back as a relative covariance (``is_relative`` True):
    the correlation times the relative standard deviations of the two
    reactions, taken from their own tables. Groups that are not printed are
    zero. A correlation printed as ``*****`` is NaN. The grid keeps the order
    of the file (descending); the listing gives upper bounds only, and the
    lowest boundary is the one of the kika group structure whose upper bounds
    match (the 187-group listings are the LANL 187-group structure). The
    listing gives MAT numbers and no ZA: a MAT outside kika's table stays the
    isotope of its blocks.

    Parameters
    ----------
    file_path : str
        Path to the listing.
    energy_unit : str, optional
        Unit of the returned grid: ``'eV'`` (default) or ``'MeV'``.
    diagnostics : list, optional
        If given, :class:`ReadEvent` entries are appended to it: the tables as
        declared, the standard deviations and correlations as written, and
        everything the reader drops or supplies. The result does not depend on it.

    Returns
    -------
    CrossSectionCovariance

    Raises
    ------
    InvalidDataFormatError
        If a correlation matrix has no table before it, or the grid matches no
        kika group structure.
    EmptyParsingError
        If the file holds no table.
    """
    with open(file_path, 'r', encoding='ascii', errors='replace') as f:
        lines = f.read().splitlines()

    grid_desc: Optional[List[float]] = None
    tables: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    blocks = []
    cursor, n_self, n_cross = 0, 0, 0
    while cursor < len(lines):
        line = lines[cursor]
        stripped = line.strip()
        is_self = stripped.startswith("material mat-mt=")
        is_cross = stripped.startswith("1st material mat-mt=")
        if not (is_self or is_cross):
            if stripped:
                _note(diagnostics, "skipped_line", f"line {cursor + 1} is not part of a table "
                      "or a correlation matrix and is skipped", {"line": cursor + 1},
                      text=stripped[:80])
            cursor += 1
            continue
        pairs = [(int(m), int(t)) for m, t in _TENDL_MATMT.findall(line)]
        (mat, mt), (mat1, mt1) = pairs[0], pairs[-1]
        where = {"mat": mat, "mt": mt, "mat1": mat1, "mt1": mt1, "record": len(blocks)}
        table, cursor = _tendl_table(lines, cursor + 2, 5 if is_self else 6, where, diagnostics)
        if grid_desc is None:
            grid_desc = table[:, 1].tolist()
        elif table.shape[0] != len(grid_desc) or not np.allclose(table[:, 1], grid_desc,
                                                                  rtol=1e-6, atol=0.0):
            _note(diagnostics, "count_mismatch",
                  f"the table has {table.shape[0]} groups whose energies are not those of the "
                  f"first table ({len(grid_desc)} groups); its block is dropped",
                  where, declared=len(grid_desc), found=table.shape[0])
            while cursor < len(lines) and not lines[cursor].strip().startswith(
                    ("material mat-mt=", "1st material mat-mt=")):
                cursor += 1
            continue
        if is_self:
            n_self += 1
            key = (mat, mt)
            if key in tables:
                _note(diagnostics, "repeated_block", f"MAT{mat}/MT{mt} has a second table; "
                      "the reader keeps the last", where)
            tables[key] = {"xs": table[:, 2], "rsd": table[:, 3]}
            rsd_row = rsd_col = table[:, 3]
            _note(diagnostics, "raw_stddev", f"MAT{mat}/MT{mt}: the relative standard "
                  "deviations as written", where, stddev=table[:, 3].copy(), relative=True,
                  order="file")
        else:
            n_cross += 1
            rsd_row, rsd_col = table[:, 4], table[:, 5]
        if cursor >= len(lines) or "correlation matrix" not in lines[cursor]:
            raise InvalidDataFormatError(
                f"the table of MAT{mat}/MT{mt} x MAT{mat1}/MT{mt1} is not followed by its "
                f"correlation matrix (line {cursor + 1}): {file_path}")
        rho, cursor = _tendl_correlation(lines, cursor, len(grid_desc), where, diagnostics)
        _note(diagnostics, "raw_correlation", f"MAT{mat}/MT{mt} x MAT{mat1}/MT{mt1}: the "
              "correlations as written (thousandths divided by 1000)", where,
              correlation=rho.copy(), order="file", resolution=1e-3)
        blocks.append((mat, mt, mat1, mt1, rho, rsd_row, rsd_col, where))

    if grid_desc is None:
        raise EmptyParsingError(f"No table was found in the TENDL listing: {file_path}")

    edges = _complete_upper_bounds(grid_desc, file_path, diagnostics, rtol=1e-4,
                                   what="TENDL listing")
    covmat = CrossSectionCovariance(num_groups=len(grid_desc),
                                    energy_grid=_ev_grid_in(edges, energy_unit),
                                    energy_unit=energy_unit)
    for mat in sorted({m for m, _ in tables} | {b[2] for b in blocks}):
        if mat not in ENDF_MAT_TO_ZAID:
            _note(diagnostics, "declared", f"MAT {mat} is not in kika's MAT table and the "
                  "listing gives no ZA: its blocks keep the MAT as their isotope",
                  {"mat": mat}, mat_kept=mat)
    for (mat, mt), table in tables.items():
        covmat.cross_sections[(int(_map_mat(str(mat))), mt)] = table["xs"]
    for mat, mt, mat1, mt1, rho, rsd_row, rsd_col, where in blocks:
        own = [tables.get((mat, mt)), tables.get((mat1, mt1))]
        for side, (given, table) in enumerate(zip((rsd_row, rsd_col), own)):
            if table is not None and not np.allclose(given, table["rsd"], rtol=1e-4, atol=0.0):
                _note(diagnostics, "dropped_values",
                      f"the {'1st' if side == 0 else '2nd'} relative standard deviations of "
                      "this pair differ from the reaction's own table, which the reader uses",
                      where, reason="stddev_differs", given=np.array(given),
                      own=np.array(table["rsd"]))
        rsd_row = own[0]["rsd"] if own[0] is not None else rsd_row
        rsd_col = own[1]["rsd"] if own[1] is not None else rsd_col
        matrix = rho * np.outer(rsd_row, rsd_col)
        if np.any(matrix != 0):  # NaN counts as not zero
            covmat.add_matrix(int(_map_mat(str(mat))), mt, int(_map_mat(str(mat1))), mt1,
                              matrix, is_relative=True)
        else:
            _note(diagnostics, "dropped_block", "the matrix is all zero and is skipped",
                  where, reason="zero")
    if diagnostics is not None:
        _note(diagnostics, "declared",
              f"{n_self} reaction tables and {n_cross} pair tables in {len(grid_desc)} groups",
              format="tendl_matrix", reactions=n_self, pairs=n_cross, ngroup=len(grid_desc))
        _note_repeated_blocks(covmat, diagnostics)
    if covmat.num_matrices == 0:
        raise EmptyParsingError(f"No valid data was extracted from the TENDL listing: {file_path}")
    return covmat


# ---------------------------------------------------------------------------

def _read_n_values(lines: List[str], cursor: int, n: int) -> Tuple[List[float], int]:
    """
    Read exactly *n* ENDF float values from consecutive lines starting at *cursor*.

    Each 80-column ENDF line carries up to 6 values in 11-char fields (columns 1-66).
    Uses :func:`parse_number` for robust parsing of ENDF scientific notation.

    Returns
    -------
    values : list of float
        Parsed values (length *n*).
    new_cursor : int
        Line index immediately after the last consumed line.
    """
    values: List[float] = []
    while len(values) < n:
        line = lines[cursor]
        for i in range(6):
            if len(values) >= n:
                break
            field = line[i * 11:(i + 1) * 11]
            val = parse_number(field)
            if val is None:
                val = 0.0
            values.append(float(val))
        cursor += 1
    return values, cursor


def _note_covfil_row(diagnostics: Optional[list], where: Dict[str, Any], row_head,
                     ng: int, rows_seen: List[int]) -> None:
    """What is wrong with one row record (0, 0, NW, ISTART, NW, IROW) of a COVFIL block."""
    if diagnostics is None:
        return
    nw = int(row_head['C3'] or 0)
    nw2 = int(row_head['C5'] or 0)
    istart = int(row_head['C4'] or 0)
    irow = int(row_head['C6'] or 0)
    here = dict(where, row=irow)
    if nw != nw2:
        _note(diagnostics, "count_mismatch",
              f"row {irow}: NW is {nw} in C3 and {nw2} in C5", here, declared=nw, found=nw2)
    if not 1 <= irow <= ng or (nw > 0 and (istart < 1 or istart - 1 + nw > ng)):
        # A 0 is read as 1, so such a row lands on row or column 1 without an error.
        _note(diagnostics, "index_out_of_range",
              f"row {irow}, columns {istart}-{istart + nw - 1}: outside the {ng}x{ng} block",
              here, irow=irow, istart=istart, nw=nw, ng=ng)
    irow = irow or 1
    if rows_seen and irow <= rows_seen[-1]:
        _note(diagnostics, "row_order",
              f"row {irow} comes after row {rows_seen[-1]}"
              + ("; it was given before" if irow in rows_seen else ""),
              here, previous=rows_seen[-1], repeated=irow in rows_seen)
    rows_seen.append(irow)


def _note_pair_count(diagnostics: Optional[list], lines: List[str], cursor: int, declared: int,
                     where: Dict[str, Any]) -> None:
    """After NMT1 pairs the section must end; a pair more means NMT1 was short."""
    if diagnostics is None or cursor >= len(lines):
        return
    _, mf, mt = parse_endf_id(lines[cursor])
    if mf != 0 and mt != 0:
        _note(diagnostics, "count_mismatch",
              f"NMT1={declared} pairs read and the section goes on (line {cursor + 1}); the "
              "rest is read as if it were a new section", where, declared=declared, line=cursor + 1)


def _covfil_zaid(mat: int, za: float) -> int:
    """The ZAID of the tape's own material: kika's table for a known MAT, else the ZA of the file."""
    if mat in ENDF_MAT_TO_ZAID:
        return ENDF_MAT_TO_ZAID[mat]
    return int(round(za)) if za > 0 else mat


def _parse_covfil_mf1(lines: List[str], cursor: int) -> Tuple[float, float, float, int, List[float], int]:
    """
    Parse MF1 MT451 energy-grid section of a COVFIL file.

    Returns
    -------
    za : float
        ZA identifier (Z*1000 + A).
    awr : float
        Atomic weight ratio.
    temperature : float
        Temperature in K (CONT C1 field).
    ngrp : int
        Number of energy groups.
    energy_grid : list of float
        Energy-group boundaries (length ngrp+1).
    new_cursor : int
        Line index after the MF1 block (past SEND/FEND).
    """
    # HEAD record
    head = parse_line(lines[cursor])
    za = float(head['C1'] or 0)
    awr = float(head['C2'] or 0)
    cursor += 1

    # CONT record — contains TEMP in C1, NGRP in C3, NGRP+1 in C5
    cont = parse_line(lines[cursor])
    temperature = float(cont['C1'] or 0)
    ngrp = int(cont['C3'] or 0)
    n_energies = int(cont['C5'] or 0)
    cursor += 1

    # Read energy boundaries
    energy_grid, cursor = _read_n_values(lines, cursor, n_energies)

    # Skip SEND (MT=0) and FEND (MF=0) lines
    while cursor < len(lines):
        _, mf, mt = parse_endf_id(lines[cursor])
        cursor += 1
        if mf == 0:  # FEND
            break
    return za, awr, temperature, ngrp, energy_grid, cursor


def _parse_covfil_mf3(
    lines: List[str], cursor: int, ngrp: int, own_zaid: Optional[int] = None,
    energies: Optional[Dict[int, float]] = None,
) -> Tuple[Dict[Tuple[int, int], np.ndarray], int]:
    """
    Parse all MF3 cross-section sections until FEND (MF=0), or the MF5 spectra of an MF35 tape.

    C2 of each HEAD goes to *energies* as ``{mt: energy}``: in MF5 it is the incident energy.

    Returns
    -------
    xs_dict : dict
        ``{(zaid, mt): np.ndarray}`` with group-averaged cross sections.
    new_cursor : int
        Line index after the MF3 FEND line.
    """
    xs_dict: Dict[Tuple[int, int], np.ndarray] = {}
    while cursor < len(lines):
        mat, mf, mt = parse_endf_id(lines[cursor])
        # FEND — end of MF3
        if mf == 0:
            cursor += 1
            break
        # SEND — skip
        if mt == 0:
            cursor += 1
            continue

        # HEAD for this MT section: (ZA, 0, 0, 0, NGRP, 0)
        head = parse_line(lines[cursor])
        cursor += 1
        n_vals = int(head['C5'] or ngrp)
        if energies is not None:
            energies[mt] = float(head['C2'] or 0)

        # Read cross-section values
        values, cursor = _read_n_values(lines, cursor, n_vals)

        zaid = own_zaid if own_zaid is not None else int(_map_mat(str(mat)))
        xs_dict[(zaid, mt)] = np.array(values)
    return xs_dict, cursor


def _parse_covfil_mf33(
    lines: List[str], cursor: int, ngrp: int, mat: int, diagnostics: Optional[list] = None,
    zaid: Optional[int] = None, products: Optional[Dict[int, Tuple[int, int]]] = None,
) -> Tuple[List[Tuple[int, int, int, int, np.ndarray]], int]:
    """
    Parse all MF33 covariance sections until FEND.

    MF40 has the same layout, except that C2 of each HEAD holds 10*ZA + LFS of
    the product instead of AWR; it goes to *products* as ``{mt: (za, lfs)}``.

    Returns
    -------
    blocks : list of (iso_row, mt_row, iso_col, mt_col, matrix)
    new_cursor : int
    """
    if zaid is None:
        zaid = int(_map_mat(str(mat)))
    blocks: List[Tuple[int, int, int, int, np.ndarray]] = []

    while cursor < len(lines):
        rmat, mf, mt = parse_endf_id(lines[cursor])
        # FEND
        if mf == 0:
            cursor += 1
            break
        # SEND
        if mt == 0:
            cursor += 1
            continue

        # HEAD record for this MT section
        head = parse_line(lines[cursor])
        nmt1 = int(head['C6'] or 0)
        mt_row = mt
        section = f"MF{mf} MT{mt}"
        mf_section = mf
        if mf == 40 and products is not None:
            products[mt] = divmod(int(round(head['C2'] or 0)), 10)
        cursor += 1
        _note(diagnostics, "declared", f"{section}: HEAD (ZA, AWR, L1, L2, N1, NMT1)",
              {"mat": rmat, "mf": mf_section, "mt": mt}, format="covfil",
              head=[head[k] for k in ("C1", "C2", "C3", "C4", "C5", "C6")])

        # Loop over NMT1 reaction pairs
        for _ in range(nmt1):
            # CONT: (0, 0, MAT1, MT1, 0, NG)
            cont = parse_line(lines[cursor])
            mat1 = int(cont['C3'] or 0)
            mt1 = int(cont['C4'] or 0)
            ng = int(cont['C6'] or ngrp)
            where = {"mat": rmat, "mf": mf_section, "mt": mt_row, "mat1": mat1, "mt1": mt1}
            if diagnostics is not None:
                if parse_endf_id(lines[cursor])[2] == 0:
                    _note(diagnostics, "count_mismatch",
                          f"{section}: NMT1={nmt1} but the section ends at line {cursor + 1}",
                          {"mat": rmat, "mf": mf_section, "mt": mt_row}, declared=nmt1, line=cursor + 1)
                if not int(cont['C6'] or 0):
                    _note(diagnostics, "count_defaulted",
                          f"NG of the pair is blank or zero; the file's {ngrp} groups are used",
                          where, used=ngrp)
                elif ng != ngrp:
                    _note(diagnostics, "count_mismatch",
                          f"NG={ng} for the pair, {ngrp} groups in MF1", where, declared=ngrp, found=ng)
            cursor += 1
            rows_seen: List[int] = []

            iso_col = int(_map_mat(str(mat1))) if mat1 not in (0, mat) else zaid
            if mat1 not in (0, mat) and mat1 not in ENDF_MAT_TO_ZAID:
                _note(diagnostics, "declared",
                      f"MAT1={mat1} is not in kika's MAT table: the block keeps the MAT as its isotope",
                      where, mat1_kept=mat1)

            sub_mat = np.zeros((ng, ng))

            # Read row-by-row LIST records until IROW == NG or next CONT/SEND
            while cursor < len(lines):
                # Peek: is it a row header or the next CONT/SEND?
                peek_mat, peek_mf, peek_mt = parse_endf_id(lines[cursor])
                if peek_mt == 0 or peek_mf == 0:
                    break  # SEND or FEND — done with this pair

                row_head = parse_line(lines[cursor])
                nw = int(row_head['C3'] or 0)
                istart = int(row_head['C4'] or 1)
                irow = int(row_head['C6'] or 1)
                _note_covfil_row(diagnostics, where, row_head, ng, rows_seen)
                cursor += 1

                if nw > 0:
                    vals, cursor = _read_n_values(lines, cursor, nw)
                    sub_mat[irow - 1, istart - 1: istart - 1 + nw] = vals

                # Check if this was a CONT for the next pair
                # (next line could be another row header or a new CONT)
                if cursor < len(lines):
                    next_head = parse_line(lines[cursor])
                    next_mat, next_mf, next_mt = parse_endf_id(lines[cursor])
                    # If next line is a CONT (C3≠0 means MAT1, C5=0, C4=MT1 pattern)
                    # or a SEND/FEND, we're done with this pair
                    if next_mt == 0 or next_mf == 0:
                        break
                    # Detect if next line is a new CONT (not a row header)
                    # Row headers have C3=NW>0 or C3=0 and C4>0(ISTART) and C6>0(IROW)
                    # CONTs for pairs have C4=MT1>0 and C5=0 and C6=NG
                    # Key difference: row headers have C3=NW, C4=ISTART, C5=NW(dup), C6=IROW
                    # CONTs have C3=MAT1, C4=MT1, C5=0, C6=NG
                    # If C5==0 and C3 is small and C4 is large (MT number), it's a CONT
                    # But the safest check: if irow == ng, we're done with this pair
                    if irow == ng:
                        break

            if np.any(sub_mat):  # only an exactly-zero block is skipped
                blocks.append((zaid, mt_row, iso_col, mt1, sub_mat))
            else:
                _note(diagnostics, "dropped_block", "the matrix is all zero and is skipped",
                      where, reason="zero")
        _note_pair_count(diagnostics, lines, cursor, nmt1, {"mat": rmat, "mf": mf_section, "mt": mt_row})

    return blocks, cursor


def _parse_covfil_mf34(
    lines: List[str], cursor: int, ngrp: int, mat: int, energy_grid: List[float],
    diagnostics: Optional[list] = None, zaid: Optional[int] = None,
) -> Tuple[List[Tuple[int, int, int, int, int, int, np.ndarray, bool]], int]:
    """
    Parse all MF34 covariance sections until FEND.

    ERRORR writes MT251 with irelco, not NMT1, in C4 (errorr.f90, covout).

    Returns
    -------
    blocks : list of (iso_row, mt_row, l_row, iso_col, mt_col, l_col, matrix, is_relative)
    new_cursor : int
    """
    if zaid is None:
        zaid = int(_map_mat(str(mat)))
    blocks: List[Tuple[int, int, int, int, int, int, np.ndarray, bool]] = []

    while cursor < len(lines):
        rmat, mf, mt = parse_endf_id(lines[cursor])
        # FEND
        if mf == 0:
            cursor += 1
            break
        # SEND
        if mt == 0:
            cursor += 1
            continue

        # HEAD: (ZA, AWR, LTT, NMT1, NL, NL1)
        head = parse_line(lines[cursor])
        nmt1 = int(head['C4'] or 0)
        mt_row = mt
        cursor += 1
        _note(diagnostics, "declared",
              f"MF34 MT{mt}: HEAD (ZA, AWR, C3, C4, C5, C6); ERRORR writes C4=irelco, C5=L, C6=L1",
              {"mat": rmat, "mf": 34, "mt": mt}, format="covfil",
              head=[head[k] for k in ("C1", "C2", "C3", "C4", "C5", "C6")])
        errorr = mt == 251
        relative = True
        if errorr:
            relative = nmt1 != 0
            _note(diagnostics, "reaction_not_stated",
                  "ERRORR writes MF34 under MT251: the reaction whose Legendre coefficients these "
                  "are is not in the file", {"mat": rmat, "mf": 34, "mt": mt})
        else:
            _note(diagnostics, "unit_assumed",
                  "an MF34 section not written by ERRORR does not say whether it is relative; "
                  "its blocks are flagged relative", {"mat": rmat, "mf": 34, "mt": mt},
                  is_relative=True)

        # Loop over reaction pairs (including L/L1 combinations)
        pairs = 0
        while (cursor < len(lines) and parse_endf_id(lines[cursor])[2] != 0 if errorr
               else pairs < nmt1):
            pairs += 1
            # CONT: (0, 0, MT1, L, L1, NG)
            cont = parse_line(lines[cursor])
            mt1 = int(cont['C3'] or 0)
            l_row = int(cont['C4'] or 0)
            l_col = int(cont['C5'] or 0)
            ng = int(cont['C6'] or ngrp)
            where = {"mat": rmat, "mf": 34, "mt": mt_row, "mt1": mt1, "l": l_row, "l1": l_col}
            if diagnostics is not None and not int(cont['C6'] or 0):
                _note(diagnostics, "count_defaulted",
                      f"NG of the pair is blank or zero; the file's {ngrp} groups are used",
                      where, used=ngrp)
            cursor += 1
            rows_seen: List[int] = []

            sub_mat = np.zeros((ng, ng))

            # Read row-by-row LIST records
            while cursor < len(lines):
                peek_mat, peek_mf, peek_mt = parse_endf_id(lines[cursor])
                if peek_mt == 0 or peek_mf == 0:
                    break

                row_head = parse_line(lines[cursor])
                nw = int(row_head['C3'] or 0)
                istart = int(row_head['C4'] or 1)
                irow = int(row_head['C6'] or 1)
                _note_covfil_row(diagnostics, where, row_head, ng, rows_seen)
                cursor += 1

                if nw > 0:
                    vals, cursor = _read_n_values(lines, cursor, nw)
                    sub_mat[irow - 1, istart - 1: istart - 1 + nw] = vals

                if cursor < len(lines):
                    next_mat, next_mf, next_mt = parse_endf_id(lines[cursor])
                    if next_mt == 0 or next_mf == 0:
                        break
                    if irow == ng:
                        break

            if np.any(sub_mat):  # only an exactly-zero block is skipped
                blocks.append((zaid, mt_row, l_row, zaid, mt1, l_col, sub_mat, relative))
            else:
                _note(diagnostics, "dropped_block", "the matrix is all zero and is skipped",
                      where, reason="zero")
        if not errorr:
            _note_pair_count(diagnostics, lines, cursor, nmt1, {"mat": rmat, "mf": 34, "mt": mt_row})

    return blocks, cursor


def read_covfil(file_path: str, energy_unit: str = 'eV',
                diagnostics: Optional[list] = None) -> Union[CrossSectionCovariance, LegendreCovariance]:
    """
    Parse an NJOY-generated COVFIL/GENDF covariance file.

    Returns a :class:`~kika.cov.CrossSectionCovariance` for MF33 files (cross-section covariances), MF40
    files (production of one nuclide in one state per reaction, as ERRORR writes them) and MF35 files (the
    spectrum for one incident energy), or an
    :class:`~kika.cov.LegendreCovariance` for MF34 files (angular-distribution covariances).

    MF3 cross sections are stored in ``CrossSectionCovariance.cross_sections`` (MF33 and MF40).
    For MF40 they are the production cross sections, and ``metadata['products']`` names the
    product of each reaction, ``{mt: (za, lfs)}``. For MF35 they are the probabilities of the
    groups of outgoing energy (MF5), and ``metadata['incident_energy']`` is the incident energy in eV.

    The file is one material and holds its group boundaries in eV; the grid is
    kept in the order of the file (no reordering). The material's isotope is
    its ZAID from kika's MAT table, or the ZA of the file when the MAT is not in
    it. An MF33 matrix is flagged ``is_relative=True`` (ERRORR's default; its
    ``irelco`` is not written). An MF34 section under MT251, as ERRORR writes
    it, takes the flag from ``irelco`` in its HEAD and keeps 251 as the
    reaction, since the file does not name it; any other MF34 section is
    flagged relative. A block that is exactly zero is skipped. In an MF34 file the
    rows and columns of a block index the groups of the file's grid, and the
    block belongs to the Legendre orders ``l_row`` and ``l_col`` of its
    section; the frame is ``"unknown"`` (the file does not say). The grouped
    Legendre coefficients (MF3 sections with MT = 250 + L, L of 1 or more) go to
    ``legendre_coefficients`` of the result under ``(zaid, mt, L)``, with *mt*
    the reaction of the MF34 blocks.

    Parameters
    ----------
    file_path : str
        Path to the NJOY-generated covariance file.
    energy_unit : str, optional
        Energy unit for the energy grid: ``'eV'`` (default) or ``'MeV'``.
        The file holds eV; ``'MeV'`` converts the values, not just the label.
        Matrix values and cross sections are not touched.
    diagnostics : list, optional
        If given, :class:`ReadEvent` entries are appended to it: each header
        as declared and everything the reader drops, defaults or cannot tell.
        The result does not depend on it.

    Returns
    -------
    CrossSectionCovariance or LegendreCovariance
        :class:`~kika.cov.CrossSectionCovariance` if the covariance data is MF33, MF35 or MF40 (grid in
        ``energy_grid``; ``metadata`` holds ``'awr'`` and ``'temperature'``), or
        :class:`~kika.cov.LegendreCovariance` if it is MF34 (grid in every entry of
        ``energy_grids``; same ``metadata``).

    Raises
    ------
    EmptyParsingError
        If no valid covariance matrices were found, or the covariance section
        of the file is none of MF33, MF34, MF35 and MF40.
    ValueError
        If *energy_unit* is not ``'eV'`` or ``'MeV'``, or an MF34 file holds
        Legendre coefficients and blocks of more than one reaction.
    """
    lines = read_lines(file_path)

    # Line 0 is tape header — skip it
    cursor = 1

    # --- MF1 MT451: energy grid (eV in the file) ---
    za, awr, temperature, ngrp, energy_grid, cursor = _parse_covfil_mf1(lines, cursor)
    mat, _, _ = parse_endf_id(lines[1])  # MAT from first data line
    _note(diagnostics, "declared",
          f"COVFIL MAT{mat}: ZA={za:g}, AWR={awr:g}, T={temperature:g} K, {ngrp} groups",
          {"mat": mat, "mf": 1, "mt": 451}, format="covfil", za=za, awr=awr,
          temperature=temperature, ngroup=ngrp, boundaries=len(energy_grid))
    if len(energy_grid) != ngrp + 1:
        _note(diagnostics, "count_mismatch",
              f"MF1 declares {ngrp} groups and {len(energy_grid)} boundaries",
              {"mat": mat, "mf": 1, "mt": 451}, declared=ngrp + 1, found=len(energy_grid))
    energy_grid = _ev_grid_in(energy_grid, energy_unit)

    own_zaid = _covfil_zaid(mat, za)

    # --- MF3: cross sections (optional), or the spectrum of MF5 ---
    xs_dict: Dict[Tuple[int, int], np.ndarray] = {}
    incident: Dict[int, float] = {}
    if cursor < len(lines):
        peek_mat, peek_mf, peek_mt = parse_endf_id(lines[cursor])
        if peek_mf in (3, 5):
            xs_dict, cursor = _parse_covfil_mf3(lines, cursor, ngrp, own_zaid, incident)

    # --- Determine covariance type: MF33 or MF34 ---
    if cursor < len(lines):
        peek_mat, peek_mf, peek_mt = parse_endf_id(lines[cursor])
    else:
        raise EmptyParsingError(
            f"No covariance data found in file: {file_path}"
        )

    if peek_mf in (33, 35, 40):
        products: Dict[int, Tuple[int, int]] = {}
        blocks, cursor = _parse_covfil_mf33(lines, cursor, ngrp, mat, diagnostics, own_zaid, products)
        covmat = CrossSectionCovariance(num_groups=ngrp, energy_unit=energy_unit)
        covmat.energy_grid = energy_grid
        covmat.metadata['awr'] = awr
        covmat.metadata['temperature'] = temperature
        if products:
            covmat.metadata['products'] = products
        if peek_mf == 35 and incident:
            covmat.metadata['incident_energy'] = next(iter(incident.values()))
        for iso_row, mt_row, iso_col, mt_col, matrix in blocks:
            covmat.add_matrix(iso_row, mt_row, iso_col, mt_col, matrix, is_relative=True)
        covmat.cross_sections.update(xs_dict)
        _note(diagnostics, "unit_assumed",
              f"COVFIL MF{peek_mf} does not say whether its covariances are relative (ERRORR's irelco is "
              "not written); every matrix is flagged relative, ERRORR's default",
              {"mat": mat, "mf": peek_mf}, is_relative=True)
        _note_repeated_blocks(covmat, diagnostics)
        if covmat.num_matrices == 0:
            raise EmptyParsingError(
                f"No valid data was extracted from the NJOY covariance matrix file: {file_path}"
            )
        return covmat

    elif peek_mf == 34:
        blocks34, cursor = _parse_covfil_mf34(lines, cursor, ngrp, mat, energy_grid, diagnostics,
                                              own_zaid)
        mf34 = LegendreCovariance(energy_unit=energy_unit)
        mf34.metadata['awr'] = awr
        mf34.metadata['temperature'] = temperature
        for iso_row, mt_row, l_row, iso_col, mt_col, l_col, matrix, relative in blocks34:
            mf34.add_matrix(
                isotope_row=iso_row, reaction_row=mt_row, l_row=l_row,
                isotope_col=iso_col, reaction_col=mt_col, l_col=l_col,
                matrix=matrix, energy_grid=energy_grid,
                is_relative=relative, frame="unknown",
            )
        _note_repeated_blocks(mf34, diagnostics)
        if mf34.num_matrices == 0:
            raise EmptyParsingError(
                f"No valid data was extracted from the NJOY covariance matrix file: {file_path}"
            )
        coefficient_sections = {
            key: values for key, values in xs_dict.items() if key[1] - 250 >= 1
        }
        if coefficient_sections:
            reactions = set(mf34.reaction_rows) | set(mf34.reaction_cols)
            if len(reactions) != 1:
                raise ValueError(
                    f"{file_path}: MF3 sections 251+ hold the a_L of one reaction, "
                    f"but the MF34 blocks cover MTs {sorted(reactions)}"
                )
            (reaction,) = reactions
            for (zaid, mt_xs), values in coefficient_sections.items():
                mf34.legendre_coefficients[(zaid, reaction, mt_xs - 250)] = values
        return mf34

    else:
        raise EmptyParsingError(
            f"Expected MF33, MF34, MF35 or MF40 covariance data, found MF={peek_mf} in: {file_path}"
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _map_mat(mat_str: str) -> str:
    """
    Returns the ZAID code corresponding to a MAT.
    If there is no entry in the dictionary, it is left as is.

    Parameters
    ----------
    mat_str : str
        The MAT field as read (it may contain spaces).

    Returns
    -------
    str
        MAT translated to ZAID, as a string, so that everything
        continues to flow exactly as before.
    """
    try:
        mat_int = int(mat_str.strip())
    except ValueError:
        return mat_str
    return str(ENDF_MAT_TO_ZAID.get(mat_int, mat_int))


def _zaid_to_mat(zaid: int) -> int:
    """Convert a ZAID code to an ENDF MAT number (reverse of ``_map_mat``)."""
    return ZAID_TO_ENDF_MAT.get(zaid, zaid)


def _own_mat(data, zaid: int) -> int:
    """The MAT a nuclide is filed under: the one ``metadata["mat"]`` states for it, else that of kika's table."""
    stated = (getattr(data, 'metadata', None) or {}).get('mat') or {}
    return int(stated.get(int(zaid), _zaid_to_mat(zaid)))


# ---------------------------------------------------------------------------
# Write helpers — COVFIL / GENDF format
# ---------------------------------------------------------------------------

def _write_list_values(
    f, values: List[float], mat: int, mf: int, mt: int, seq: int
) -> int:
    """
    Write a sequence of floats in ENDF format (6 per line).

    Returns the next sequence number after writing.
    """
    for i in range(0, len(values), 6):
        chunk = values[i:i + 6]
        line = format_endf_data_line(chunk, mat, mf, mt, seq)
        f.write(line + '\n')
        seq += 1
    return seq


def _write_send(f, mat: int, mf: int, seq: int = 99999) -> None:
    """Write a SEND record (MT=0)."""
    f.write(format_endf_data_line([], mat, mf, 0, seq) + '\n')


def _write_fend(f, mat: int) -> None:
    """Write a FEND record (MF=0, MT=0)."""
    f.write(format_endf_data_line([], mat, 0, 0, 0) + '\n')


def _write_mend(f) -> None:
    """Write a MEND record (MAT=0)."""
    f.write(format_endf_data_line([], 0, 0, 0, 0) + '\n')


def _write_tend(f) -> None:
    """Write a TEND record (MAT=-1)."""
    f.write(format_endf_data_line([], -1, 0, 0, 0) + '\n')


def _covfil_mf33_sections(covmat: CrossSectionCovariance, zaid: int) -> Dict[int, list]:
    """The ``(isotope, reaction, matrix)`` of each section of MF33; None for a pair without a matrix.

    ERRORR writes every pair of the reactions of MF3, and COVR stops at one that is missing.
    """
    sections: Dict[int, list] = {}
    own = set()
    for iso_col, mt_row, mt_col, matrix in zip(covmat.isotope_cols, covmat.reaction_rows, covmat.reaction_cols, covmat.matrices):
        sections.setdefault(mt_row, []).append((iso_col, mt_col, matrix))
        if int(iso_col) == zaid:
            own |= {(mt_row, mt_col), (mt_col, mt_row)}
    names = sorted(int(mt) for isotope, mt in covmat.cross_sections if int(isotope) == zaid)
    lacking = [(p, q) for i, p in enumerate(names) for q in names[i:] if (p, q) not in own]
    for p, q in lacking:
        sections.setdefault(p, []).append((zaid, q, None))
    if not lacking:
        return sections
    # ascending, as in ERRORR's file, the other materials after the own one
    return {mt: sorted(sections[mt], key=lambda b: (int(b[0]) != zaid, int(b[0]), b[1])) for mt in sorted(sections)}


def _covfil_kind(data) -> Tuple[int, int, int]:
    """MF of the averages, MF of the covariances and N1 of MF1, the flag by which COVR tells the tapes of ERRORR apart."""
    meta = getattr(data, 'metadata', None) or {}
    if isinstance(data, LegendreCovariance):
        return 3, 34, -11
    if meta.get('incident_energy') is not None:
        return 5, 35, -12
    return (3, 40, -14) if meta.get('products') else (3, 33, -11)


def _product_id(data, mt: int) -> float:
    """``10 ZA + LFS`` of the product of a reaction, which ERRORR writes in place of AWR."""
    za, lfs = data.metadata['products'][mt]
    return float(10 * int(za) + int(lfs))


def _write_covfil_mf33(covmat: CrossSectionCovariance, f, mat: int, za: float, awr: float) -> None:
    """Write all the covariance sections of *covmat*: MF33, and MF35 and MF40, which have the same layout."""
    mf = _covfil_kind(covmat)[1]
    ngrp = covmat.num_groups

    sections = _covfil_mf33_sections(covmat, int(za))
    empty = np.zeros((ngrp, ngrp))

    for mt_row, blocks in sections.items():
        nmt1 = len(blocks)
        seq = 1

        # HEAD: (ZA, AWR, 0, 0, 0, NMT1)
        head_line = format_endf_data_line(
            [za, _product_id(covmat, mt_row) if mf == 40 else awr, 0, 0, 0, nmt1], mat, mf, mt_row, seq,
            formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                     ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                     ENDF_FORMAT_INT, ENDF_FORMAT_INT],
        )
        f.write(head_line + '\n')
        seq += 1

        for iso_col, mt_col, matrix in blocks:
            matrix = empty if matrix is None else matrix
            mat1 = _own_mat(covmat, iso_col)
            mat1 = 0 if mat1 == mat else mat1

            # CONT: (0, 0, MAT1, MT1, 0, NG)
            cont_line = format_endf_data_line(
                [0, 0, mat1, mt_col, 0, ngrp], mat, mf, mt_row, seq,
                formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                         ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                         ENDF_FORMAT_INT, ENDF_FORMAT_INT],
            )
            f.write(cont_line + '\n')
            seq += 1

            # Write rows
            for irow in range(ngrp):
                row = matrix[irow, :]
                # Find contiguous non-zero span
                nonzero_idx = np.nonzero(row)[0]
                if len(nonzero_idx) > 0:
                    istart = int(nonzero_idx[0]) + 1  # 1-based
                    iend = int(nonzero_idx[-1]) + 1
                    nw = iend - istart + 1
                    vals = row[istart - 1: istart - 1 + nw].tolist()
                elif irow == ngrp - 1:
                    # Last row always written as terminator
                    istart = ngrp
                    nw = 1
                    vals = [0.0]
                else:
                    continue  # skip all-zero rows (except last)

                # Row LIST header: (0, 0, NW, ISTART, NW, IROW)
                row_head = format_endf_data_line(
                    [0, 0, nw, istart, nw, irow + 1], mat, mf, mt_row, seq,
                    formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                             ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                             ENDF_FORMAT_INT, ENDF_FORMAT_INT],
                )
                f.write(row_head + '\n')
                seq += 1
                seq = _write_list_values(f, vals, mat, mf, mt_row, seq)

        _write_send(f, mat, mf)


def _write_covfil_mf34(mf34: LegendreCovariance, f, mat: int, za: float, awr: float) -> None:
    """Write all MF34 covariance sections for *mf34*."""
    # Group matrices by MT (row reaction) to form sections
    from collections import defaultdict
    mt_groups: Dict[int, List[int]] = defaultdict(list)
    for idx in range(mf34.num_matrices):
        mt_groups[mf34.reaction_rows[idx]].append(idx)

    for mt_row, indices in mt_groups.items():
        nmt1 = len(indices)

        # Determine NL, NL1 from unique L/L1 values
        nl_set = set()
        nl1_set = set()
        for idx in indices:
            nl_set.add(mf34.l_rows[idx])
            nl1_set.add(mf34.l_cols[idx])
        nl = len(nl_set)
        nl1 = len(nl1_set)

        seq = 1
        # HEAD: (ZA, AWR, LTT=0, NMT1, NL, NL1); under MT251, as ERRORR writes it, (ZA, AWR, 0, irelco, L, L)
        fields = [int(any(mf34.is_relative)), mf34.l_rows[indices[0]], mf34.l_cols[indices[0]]] if mt_row == 251 else [nmt1, nl, nl1]
        head_line = format_endf_data_line(
            [za, awr, 0, *fields], mat, 34, mt_row, seq,
            formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                     ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                     ENDF_FORMAT_INT, ENDF_FORMAT_INT],
        )
        f.write(head_line + '\n')
        seq += 1

        for idx in indices:
            mt_col = mf34.reaction_cols[idx]
            l_row = mf34.l_rows[idx]
            l_col = mf34.l_cols[idx]
            matrix = mf34.matrices[idx]
            ngrp = matrix.shape[0]

            # CONT: (0, 0, MT1, L, L1, NG)
            cont_line = format_endf_data_line(
                [0, 0, mt_col, l_row, l_col, ngrp], mat, 34, mt_row, seq,
                formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                         ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                         ENDF_FORMAT_INT, ENDF_FORMAT_INT],
            )
            f.write(cont_line + '\n')
            seq += 1

            # Write rows
            for irow in range(ngrp):
                row = matrix[irow, :]
                nonzero_idx = np.nonzero(row)[0]
                if len(nonzero_idx) > 0:
                    istart = int(nonzero_idx[0]) + 1
                    iend = int(nonzero_idx[-1]) + 1
                    nw = iend - istart + 1
                    vals = row[istart - 1: istart - 1 + nw].tolist()
                elif irow == ngrp - 1:
                    istart = ngrp
                    nw = 1
                    vals = [0.0]
                else:
                    continue

                row_head = format_endf_data_line(
                    [0, 0, nw, istart, nw, irow + 1], mat, 34, mt_row, seq,
                    formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                             ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                             ENDF_FORMAT_INT, ENDF_FORMAT_INT],
                )
                f.write(row_head + '\n')
                seq += 1
                seq = _write_list_values(f, vals, mat, 34, mt_row, seq)

        _write_send(f, mat, 34)


def write_covfil(
    data: Union[CrossSectionCovariance, LegendreCovariance],
    file_path: str,
    tape_label: str = '',
    temperature: Optional[float] = None,
    awr: Optional[float] = None,
) -> None:
    """
    Write a :class:`~kika.cov.CrossSectionCovariance` or :class:`~kika.cov.LegendreCovariance` to an NJOY COVFIL/GENDF text file.

    Parameters
    ----------
    data : CrossSectionCovariance or LegendreCovariance
        Covariance data to write.
    file_path : str
        Output file path.
    tape_label : str, optional
        Label for the tape header line (max 66 chars). Default ``''``.
    temperature : float, optional
        Temperature in K written into MF1 MT451 CONT record. If ``None``
        (default), uses ``data.metadata['temperature']`` (set by
        :func:`read_covfil`), falling back to ``0.0``.
    awr : float, optional
        Atomic weight ratio written into MF1 MT451 HEAD and each MF33/MF34
        section HEAD. If ``None`` (default), uses ``data.metadata['awr']``
        (set by :func:`read_covfil`), falling back to ``0.0``.

    Raises
    ------
    ValueError
        If a covariance is not given (``nan``) in some group, if an isotope
        maps to a MAT above 9999 (the field has four characters), if the rows span more than one isotope (a COVFIL holds one
        material), if an MF34 object has columns of another isotope or an
        absolute (LB=0) block, or if an absolute MF33 block has no stored cross
        section for its row or column reaction, or one of them is zero.

    Notes
    -----
    The grid is written in the order held, in eV (an ``energy_unit`` of
    ``'MeV'`` is converted, with a warning): for an MF34 object it is the grid
    of its first matrix. NJOY covariance tapes hold relative covariances: a
    relative block (or one with no flag) is written as stored, an absolute MF33
    block divided by the outer product of the stored cross sections of its row
    and column reactions (*data* is not modified). Each section is filed under
    the MAT of the first row isotope. A pair of the reactions that have a cross
    section and no block between them is written as zeros, as ERRORR does: COVR
    needs it, and :func:`read_covfil` skips it.
    Cross-section vectors are written only for that isotope and only for an MF33
    object. An MF34 object under MT251 is written as ERRORR does, with its
    ``legendre_coefficients``; those of any other are not written.

    With ``metadata['incident_energy']`` the covariances are those of a spectrum, and the
    tape has MF5 and MF35; with ``metadata['products']`` they are those of the
    production of nuclides, and it has MF40. :func:`read_covfil` sets both.
    """
    is_mf33 = isinstance(data, CrossSectionCovariance)
    _refuse_not_given(data, "COVFIL")
    # only under MT251 has the tape a place to say that it is absolute
    if is_mf33 or set(data.reaction_rows) != {251} or any(data.is_relative):
        data = _as_relative(data)
    meta = getattr(data, 'metadata', None) or {}
    if temperature is None:
        temperature = float(meta.get('temperature') or 0.0)
    if awr is None:
        awr = float(meta.get('awr') or 0.0)

    # Check for MAT overflow (COVFIL 4-char field: max 9999)
    bad_zaids = set()
    for idx in range(data.num_matrices):
        for zaid in [data.isotope_rows[idx], data.isotope_cols[idx]]:
            mat_val = _own_mat(data, zaid)
            if mat_val > 9999:
                bad_zaids.add(zaid)
    if bad_zaids:
        raise ValueError(
            f"COVFIL MAT field is 4 characters (max 9999). "
            f"The following isotope IDs exceed this limit and would produce "
            f"corrupted output: {sorted(bad_zaids)}. "
            f"Use write_coverx() for these isotopes."
        )

    # 31: a COVFIL is one material. Every section is filed under the MAT of the
    # tape, so a second row isotope would be written as if it were the first
    # (and read_covfil reads one material back).
    row_isotopes = sorted({int(z) for z in data.isotope_rows})
    if len(row_isotopes) > 1:
        raise ValueError(
            f"a COVFIL holds one material, and these covariances have rows for "
            f"{len(row_isotopes)} isotopes ({row_isotopes}); write one file per "
            f"isotope, or use write_coverx() / write_boxer()"
        )
    if not is_mf33:
        other = sorted({int(z) for z in data.isotope_cols} - set(row_isotopes))
        if other:
            raise ValueError(
                f"an MF34 COVFIL section has no MAT1 field, so the cross-material "
                f"blocks with isotopes {other} cannot be written")

    # Determine MAT, ZA, NGRP. AWR is taken from the resolved parameter above
    # (data.awr by default, or an explicit override).
    if is_mf33:
        ngrp = data.num_groups
        energy_grid = list(data.energy_grid) if data.energy_grid else []
        first_zaid = data.isotope_rows[0] if data.isotope_rows else 0
        za = float(first_zaid)
        mat = _own_mat(data, first_zaid)
    else:
        energy_grid = list(data.energy_grids[0]) if data.energy_grids else []
        ngrp = len(energy_grid) - 1 if energy_grid else 0
        first_zaid = data.isotope_rows[0] if data.isotope_rows else 0
        za = float(first_zaid)
        mat = _own_mat(data, first_zaid)

    # Convert MeV to eV if needed
    if data.energy_unit == 'MeV':
        energy_grid = [e * 1e6 for e in energy_grid]
        warnings.warn(
            "Energy grid converted from MeV to eV for COVFIL output.",
            stacklevel=2,
        )

    with open(file_path, 'w') as f:
        # --- Tape header ---
        header = tape_label[:66].ljust(66) + f"{0:4d}{0:2d}{0:3d}{0:5d}"
        f.write(header + '\n')

        # --- MF1 MT451: energy grid ---
        seq = 1
        # HEAD: (ZA, AWR, 6, 0, -11, 0), as ERRORR writes it (errorr.f90 sigc, musigc, fssigc):
        # L1 the ENDF format version, N1 the flag of a covariance tape, which COVR
        # checks before it reads one.
        mf_averages, _, flag = _covfil_kind(data)
        head = format_endf_data_line(
            [za, awr, 6, 0, flag, 0], mat, 1, 451, seq,
            formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                     ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                     ENDF_FORMAT_INT, ENDF_FORMAT_INT],
        )
        f.write(head + '\n')
        seq += 1

        # CONT: (temperature, 0, NGRP, 0, NGRP+1, 0)
        n_energies = len(energy_grid)
        cont = format_endf_data_line(
            [temperature, 0.0, ngrp, 0, n_energies, 0], mat, 1, 451, seq,
            formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                     ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                     ENDF_FORMAT_INT, ENDF_FORMAT_INT],
        )
        f.write(cont + '\n')
        seq += 1

        # Energy values
        seq = _write_list_values(f, energy_grid, mat, 1, 451, seq)

        _write_send(f, mat, 1)
        _write_fend(f, mat)

        # --- MF3: cross sections, or the coefficients of MT251; MF5: a spectrum ---
        averages = data.cross_sections if is_mf33 else {
            (zaid, 250 + l): values for (zaid, mt, l), values in data.legendre_coefficients.items() if mt == 251}
        if averages:
            for (xs_zaid, xs_mt), xs_vals in sorted(averages.items()):
                if int(xs_zaid) != int(za):
                    continue  # another material's cross section has no place here
                second = (meta['incident_energy'] if mf_averages == 5
                          else _product_id(data, xs_mt) if flag == -14 else 0.0)
                seq = 1
                n = len(xs_vals)
                head3 = format_endf_data_line(
                    [0.0 if mf_averages == 5 else za, second, 0, 0, n, 0], mat, mf_averages, xs_mt, seq,
                    formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                             ENDF_FORMAT_INT, ENDF_FORMAT_INT,
                             ENDF_FORMAT_INT, ENDF_FORMAT_INT],
                )
                f.write(head3 + '\n')
                seq += 1
                seq = _write_list_values(f, np.asarray(xs_vals, dtype=float).tolist(), mat, mf_averages, xs_mt, seq)
                _write_send(f, mat, mf_averages)
            _write_fend(f, mat)

        # --- MF33 or MF34 covariance data ---
        if is_mf33:
            _write_covfil_mf33(data, f, mat, za, awr)
        else:
            _write_covfil_mf34(data, f, mat, za, awr)

        _write_fend(f, mat)
        _write_mend(f)
        _write_tend(f)


# ---------------------------------------------------------------------------
# Backward-compatible aliases
# ---------------------------------------------------------------------------
read_scale_covmat = read_coverx
read_njoy_covmat = read_covfil
