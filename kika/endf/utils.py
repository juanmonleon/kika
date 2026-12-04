"""
Utility functions for ENDF file parsing and writing.

Contains helper functions for handling the specific formatting requirements of ENDF files.
"""
import re
from dataclasses import dataclass
from typing import Dict,Union, List, Optional, Tuple, Sequence, Any
from .classes.mt import MT
from .classes.mf1.mf1mt451 import MF1MT451
from .classes.mf import MF
import numpy as np
import math
from numpy.typing import ArrayLike

#: The fixed-width record grammar, re-exported from :mod:`kika._records`.
#:
#: It moved out of this module because it is not ENDF's:
#: COVERX/COVFIL/BOXER share the same 11-column convention, and
#: ``kika/cov/parse_covmat.py`` importing it from here was the one import-time
#: format dependency in ``kika/cov``. These names stay importable from
#: ``kika.endf.utils`` -- ``test_library_export_surface.py`` pins
#: ``parse_endf_id`` here as public surface, and every parser, writer and MF
#: class in this package reaches them by this path.
from .._records import (
    ENDF_FORMAT_BLANK,
    ENDF_FORMAT_FLOAT,
    ENDF_FORMAT_PRECISE,
    ENDF_FORMAT_INT,
    ENDF_FORMAT_INT_ZERO,
    ENDF_FORMAT_PRESERVE,
    MAX_SEQUENCE_NUMBER,
    format_endf_data_line,
    format_endf_data_lines,
    format_endf_fields,
    format_endf_id_columns,
    format_endf_number,
    parse_endf_id,
    parse_endf_ids,
    parse_line,
    parse_number,
    parse_record_values,
    read_body_fields,
)




#: Field types of a termination record's data part.
#:
#: ENDF-6 types the first two fields of SEND/FEND/MEND/TEND as floats (C1, C2)
#: and the remaining four as integers, so a terminator reads
#: ``" 0.000000+0 0.000000+0          0          0          0          0"``.
#: Nine emitters used to build this by hand with ``[ENDF_FORMAT_INT] * 6``,
#: rendering the two float fields as right-aligned integer zeros.
_TERMINATION_FORMATS = [
    ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
    ENDF_FORMAT_INT, ENDF_FORMAT_INT, ENDF_FORMAT_INT, ENDF_FORMAT_INT,
]

#: Sequence number ENDF-6 requires on a SEND record, verbatim.
SEND_SEQUENCE_NUMBER = 99999


def format_endf_send_record(mat: int, mf: int) -> str:
    """The SEND record closing a section: MT=0, sequence number 99999.

    Parameters
    ----------
    mat, mf : int
        The material number (columns 67-70) and file number (71-72) written
        in the record.

    Returns
    -------
    str
        One 80-column record with the C1 and C2 fields as floats and the other
        four as integers.
    """
    return format_endf_data_line(
        [0.0, 0.0, 0, 0, 0, 0], mat, mf, 0, SEND_SEQUENCE_NUMBER,
        formats=_TERMINATION_FORMATS,
    )


def format_endf_fend_record(mat: int) -> str:
    """The FEND record closing a file: MF=0, MT=0, sequence number 0.

    Parameters
    ----------
    mat : int
        The material number written in columns 67-70.

    Returns
    -------
    str
        One 80-column record with the C1 and C2 fields as floats and the other
        four as integers.
    """
    return format_endf_data_line(
        [0.0, 0.0, 0, 0, 0, 0], mat, 0, 0, 0, formats=_TERMINATION_FORMATS,
    )


def format_endf_mend_record() -> str:
    """The MEND record closing a material: MAT=0."""
    return format_endf_data_line(
        [0.0, 0.0, 0, 0, 0, 0], 0, 0, 0, 0, formats=_TERMINATION_FORMATS,
    )


def format_endf_tend_record() -> str:
    """The TEND record closing a tape: MAT=-1."""
    return format_endf_data_line(
        [0.0, 0.0, 0, 0, 0, 0], -1, 0, 0, 0, formats=_TERMINATION_FORMATS,
    )


def record_width(lines: Sequence[str]) -> int:
    """75 or 80, whichever *lines* use — the sequence-number field is optional.

    ENDF-6 puts a five-digit sequence number in columns 76-80 and does not
    require it. Most distributions carry it; ENDF/B-VIII.1's thermal-scattering
    sublibrary does not, and JEFF-4.0's ``tsl/`` is mixed *within one directory*.
    kika's emitters always write one, so anything that splices generated records
    into an existing tape has to trim them back or leave a file whose record
    width changes partway through — which NJOY reads without complaint and
    processes wrongly.

    Measured from the widest data line and not the first, so blank lines and
    terminators (which are shorter, and legitimately so) do not decide it.

    Parameters
    ----------
    lines : sequence of str
        Tape lines, with or without their line ending.

    Returns
    -------
    int
        80 if any line, trailing blanks ignored, is longer than 75 characters;
        75 otherwise, including for no lines. Lines under 75 characters are not
        looked at.
    """
    return 80 if max(map(len, map(str.rstrip, lines)), default=0) > 75 else 75


def line_ending(path) -> str:
    r"""CRLF or LF, whichever the tape at *path* ends its first line with.

    The other half of :func:`record_width`: what a splice must preserve so the
    tape is still the tape it was outside the spliced section. Text mode hides
    the ending, and on Windows writing in text mode turns every line of an LF
    tape into CRLF. Pass the result as ``newline=`` when writing and the
    internal newline comes out as the source had it.

    Parameters
    ----------
    path : str or os.PathLike
        The tape to inspect.

    Returns
    -------
    str
        ``"\r\n"`` if the first line ends with CRLF, else ``"\n"`` (also for an
        empty file); only the first line is read.
    """
    with open(path, 'rb') as f:
        first = f.readline()
    return '\r\n' if first.endswith(b'\r\n') else '\n'




def group_lines_by_mt_with_positions(lines: List[str]) -> Tuple[Dict[int, List[str]], Dict[int, int]]:
    """Group the lines of one file by MT number, with the line count of each.

    A line whose MT is 0 (SEND, FEND) closes the section being collected and is
    not kept. A line with no readable MT (shorter than 75 characters, or
    non-numeric identification fields) ends the section being collected and is
    dropped; no ``None`` key appears in the result.

    Parameters
    ----------
    lines : list of str
        Tape lines in order.

    Returns
    -------
    (dict, dict)
        The lines of each section, keyed by MT, and the number of lines of each,
        keyed by MT. When an MT appears in two separate runs, the later run
        replaces the earlier one.
    """
    result: Dict[int, List[str]] = {}
    line_counts: Dict[int, int] = {}
    current_mt = None
    current_lines: List[str] = []
    
    for line, (_, _, mt) in zip(lines, parse_endf_ids(lines)):
        try:
            # Skip MT=0 as a data section (it's a marker)
            if mt == 0:
                # If we were collecting a section, finalize it before the MT=0 marker
                if current_mt is not None and current_lines:
                    result[current_mt] = current_lines
                    line_counts[current_mt] = len(current_lines)
                    current_mt = None
                    current_lines = []
                continue
            
            # Handle section changes
            if current_mt is None:
                # Start a new section
                current_mt = mt
                current_lines = [line]
            elif mt != current_mt:
                # Complete the previous section
                result[current_mt] = current_lines
                line_counts[current_mt] = len(current_lines)
                
                # Start a new section
                current_mt = mt
                current_lines = [line]
            else:
                # Continue current section
                current_lines.append(line)
        except Exception:
            # If we can't parse the line, just add it to the current section if we have one
            if current_mt is not None:
                current_lines.append(line)
    
    # Add the last section if needed
    if current_mt is not None and current_lines:
        result[current_mt] = current_lines
        line_counts[current_mt] = len(current_lines)
    
    return result, line_counts


# Interpolation scheme codes and their meanings based on ENDF format specification
INTERPOLATION_SCHEMES = {
    1: "constant in x (histogram)",
    2: "linear-linear",
    3: "linear-log",
    4: "log-linear",
    5: "log-log",
    6: "special one-dimensional interpolation for charged-particle cross sections",
    11: "method of corresponding points (interpolation law 1)",
    12: "method of corresponding points (interpolation law 2)",
    13: "method of corresponding points (interpolation law 3)",
    14: "method of corresponding points (interpolation law 4)",
    15: "method of corresponding points (interpolation law 5)",
    21: "unit base interpolation (interpolation law 1)",
    22: "unit base interpolation (interpolation law 2)",
    23: "unit base interpolation (interpolation law 3)",
    24: "unit base interpolation (interpolation law 4)",
    25: "unit base interpolation (interpolation law 5)"
}

def get_interpolation_scheme_name(scheme_code):
    """Descriptive name of an ENDF interpolation law, from its INT code.

    Parameters
    ----------
    scheme_code : int
        The INT code: 1 to 6 for the laws of a table, 11 to 15 for corresponding
        points, 21 to 25 for unit base.

    Returns
    -------
    str
        The name, for instance ``"linear-linear"`` for 2; ``"Unknown scheme
        (<code>)"`` for any other code.
    """
    return INTERPOLATION_SCHEMES.get(scheme_code, f"Unknown scheme ({scheme_code})")

def describe_interpolation_region(nbt, int_code):
    """Describe one ``(NBT, INT)`` interpolation region in words.

    Parameters
    ----------
    nbt : int
        The NBT of the region: the 1-based index of its last point.
    int_code : int
        The INT code of the region, as in :func:`get_interpolation_scheme_name`.

    Returns
    -------
    str
        ``"Points up to <nbt> use <name of the law>"``.
    """
    scheme_name = get_interpolation_scheme_name(int_code)
    return f"Points up to {nbt} use {scheme_name}"



# Moved to kika/processing/interpolation.py during the GNDS migration:
# interpolation law codes 1-5 are shared with GNDS (§3.4.4) and are not
# ENDF-specific. This is a *live* re-export -- eight call sites in kika/endf
# import interpolate_1d_endf -- not a shim awaiting deletion.
from kika.processing.interpolation import interpolate_1d as interpolate_1d_endf
from kika.algebra import interpolate_between, interval_laws, legendre_coefficients



def parse_interp_pairs(lines, start, nr):
    """
    Read NR interpolation (NBT, INT) pairs from ENDF lines.

    Parameters
    ----------
    lines : list of str
        ENDF lines.
    start : int
        Index of the first line containing pairs.
    nr : int
        Number of (NBT, INT) pairs to read.

    Returns
    -------
    pairs : list of tuple(int, int)
    next_idx : int
        Index of the next line after all pairs have been read.
    """
    pairs = []
    idx = start
    remaining = nr
    while remaining > 0 and idx < len(lines):
        values = parse_record_values(lines[idx])
        n_this_line = min(3, remaining)
        for i in range(n_this_line):
            nbt = values[i * 2]
            interp = values[i * 2 + 1]
            if nbt is not None and interp is not None:
                pairs.append((int(nbt), int(interp)))
        remaining -= n_this_line
        idx += 1
    return pairs, idx


def _body_value(line, position, value):
    """Field *position* (0-5) of a LIST/TAB1 body line, as a float.

    A blank field is a zero, which is what ENDF-6 means by one. A field that is
    neither blank nor a number is refused: skipping it would shift every later
    value one slot, or return fewer points than the record declares, and the
    section would read as valid.
    """
    if value is not None:
        return value
    text = line[position * 11:(position + 1) * 11]
    if not text.strip():
        return 0.0
    # parse_record_values gives a short line (< 66 columns) no values at all.
    value = parse_number(text)
    if value is not None:
        return value
    raise ValueError(
        f"unreadable number {text!r} in field {position + 1} of ENDF line "
        f"{line[66:80].strip() or line.rstrip()!r}")


def parse_data_pairs(lines, start, np_count):
    """
    Read NP x/y data pairs (3 pairs per line) from ENDF lines.

    Parameters
    ----------
    lines : list of str
        ENDF lines.
    start : int
        Index of the first data line.
    np_count : int
        Number of (x, y) pairs to read.

    Returns
    -------
    x_list : list of float
    y_list : list of float
    next_idx : int
    """
    if read_body_fields is not None and type(lines) is list and start >= 0:
        values, idx = read_body_fields(lines, start, 2 * np_count, _body_value)
        return values[0::2], values[1::2], idx
    x_list = []
    y_list = []
    idx = start
    num_lines_needed = (np_count + 2) // 3
    for _ in range(num_lines_needed):
        if idx >= len(lines):
            break
        line = lines[idx]
        values = parse_record_values(line)
        idx += 1
        for i in range(3):
            if len(x_list) >= np_count:
                break
            x_list.append(_body_value(line, i * 2, values[i * 2]))
            y_list.append(_body_value(line, i * 2 + 1, values[i * 2 + 1]))
    return x_list, y_list, idx


#: How a writer fills the unused fields of a record's last, short line. Both
#: are legal ENDF-6 and both occur: ENDF/B-VIII.1 and most of JEFF-4.0 leave
#: them blank, while JEFF-4.0's own TSL evaluations write explicit zeros.
PAD_BLANK = "blank"
PAD_ZERO = "zero"


@dataclass(frozen=True)
class PadStyle:
    """Padding convention per record kind, because it is not one convention.

    ``tsl_4-Be.txt`` settles this. Inside a *single* MF7/MT2 section it ends the
    TAB1's x/y body with blanks::

        1.591491+0 9.636365-1                                              26 7  2  544

    and the LIST body eleven records later with explicit zeros::

        9.497413-1 0.000000+0 0.000000+0 0.000000+0 0.000000+0 0.000000+0  26 7  2  816

    So a single flag per section is not enough to write the file back, and a
    single flag per *tape* would be worse. The two bodies are tracked apart:
    ``pairs`` for TAB1 x/y bodies, ``values`` for LIST bodies, ``interp`` for
    the (NBT, INT) records of a TAB1 or TAB2.

    The interpolation records follow neither of the other two. ``tsl_4-Be.txt``
    writes ``       1621          1`` followed by blanks on the same tape whose
    data lines end in explicit zeros. ENDF/B-VIII.1's *neutron* tapes do the
    opposite: O-16's MF6 ends its one-pair interpolation records with four
    explicit zeros::

        16          2          0          0          0          0

    Attributes
    ----------
    pairs : str
        Padding of TAB1 x/y bodies: ``"blank"`` (``PAD_BLANK``) or ``"zero"``
        (``PAD_ZERO``). Blank by default.
    values : str
        Padding of LIST bodies, with the same two values.
    interp : str
        Padding of the ``(NBT, INT)`` records of a TAB1 or TAB2, with the same
        two values.
    """

    pairs: str = PAD_BLANK
    values: str = PAD_BLANK
    interp: str = PAD_BLANK


#: Fields in a record line, and their width.
FIELDS_PER_LINE = 6
FIELD_WIDTH = 11


class PaddingProbe:
    """Works out how this section's writer fills a short line's unused fields.

    Both conventions are legal and both are in use, so re-emitting a section
    faithfully means knowing which one it arrived in. The three record kinds are
    probed apart because they disagree inside a single real section — see
    :class:`PadStyle`.

    The first short record of each kind decides it, and then that kind stops
    being looked at: checking every record would cost a field lookup per line on a
    file with a million of them, for a property that does not change within a
    section. A body that fills all six fields tells us nothing and is skipped,
    which is why a section can finish with a kind still unknown — that resolves
    to blanks, the convention kika emitted before any of this existed.
    """

    def __init__(self) -> None:
        self.pairs = None
        self.values = None
        self.interp = None

    def _read(self, lines: List[str], end_idx: int, n_fields: int):
        used = n_fields % FIELDS_PER_LINE
        if used == 0 or end_idx <= 0 or end_idx > len(lines):
            return None
        field = lines[end_idx - 1][used * FIELD_WIDTH:(used + 1) * FIELD_WIDTH]
        if not field.strip():
            return PAD_BLANK
        return PAD_ZERO if parse_number(field) == 0 else None

    def observe_pairs(self, lines: List[str], end_idx: int, n_pairs: int) -> None:
        """Look at a TAB1 x/y body, which uses two fields per point.

        Parameters
        ----------
        lines : list of str
            The tape lines.
        end_idx : int
            Index one past the last line of the body.
        n_pairs : int
            Number of x/y points in the body.
        """
        if self.pairs is None:
            self.pairs = self._read(lines, end_idx, 2 * n_pairs)

    def observe_values(self, lines: List[str], end_idx: int, n: int) -> None:
        """Look at a LIST body, one field per value.

        Parameters
        ----------
        lines : list of str
            The tape lines.
        end_idx : int
            Index one past the last line of the body.
        n : int
            Number of values in the body.
        """
        if self.values is None:
            self.values = self._read(lines, end_idx, n)

    def observe_interp(self, lines: List[str], end_idx: int, n_pairs: int) -> None:
        """Look at an interpolation record, two fields per (NBT, INT) pair.

        Parameters
        ----------
        lines : list of str
            The tape lines.
        end_idx : int
            Index one past the last line of the record.
        n_pairs : int
            Number of ``(NBT, INT)`` pairs (NR). Zero is ignored.
        """
        if self.interp is None and n_pairs:
            self.interp = self._read(lines, end_idx, 2 * n_pairs)

    def resolve(self) -> PadStyle:
        """The padding found for each kind, with blank for a kind not yet decided."""
        return PadStyle(pairs=self.pairs or PAD_BLANK,
                        values=self.values or PAD_BLANK,
                        interp=self.interp or PAD_BLANK)


def _tail_format(pad: str) -> str:
    return ENDF_FORMAT_FLOAT if pad == PAD_ZERO else ENDF_FORMAT_BLANK


def _tail_value(pad: str):
    return 0.0 if pad == PAD_ZERO else None


def format_data_values(values, mat, mf, mt, start_line, formats=None,
                       pad=PAD_BLANK):
    """
    Format N scalar values into ENDF LIST-record body lines (6 values per line).

    Counterpart of :func:`parse_data_values`.

    Parameters
    ----------
    values : list of float/int
        Scalar values to write.
    mat, mf, mt : int
        ENDF identification numbers.
    start_line : int
        Starting line sequence number.
    formats : list of str, optional
        Per-value format codes (ENDF_FORMAT_*).  If *None*, all values
        are written as floats.
    pad : str, optional
        ``"blank"`` (default, :data:`PAD_BLANK`) or ``"zero"`` for the unused
        fields of the final short line.

    Returns
    -------
    lines : list of str
        The 80-character records, six values each.
    next_line_num : int
        The sequence number following the last record.
    """
    n = len(values)
    tail = (-n) % 6
    if formats is None:
        all_values = list(values) + [_tail_value(pad)] * tail
        all_formats = None
    else:
        all_values, all_formats = [], []
        for i in range(0, n, 6):
            chunk = list(values[i:i + 6])
            fmts = list(formats[i:i + 6])
            fmts.extend([ENDF_FORMAT_FLOAT] * (len(chunk) - len(fmts)))
            fmts.extend([_tail_format(pad)] * (6 - len(chunk)))
            chunk.extend([_tail_value(pad)] * (6 - len(chunk)))
            all_values.extend(chunk)
            all_formats.extend(fmts[:6])
    lines = format_endf_data_lines(all_values, mat, mf, mt, start_line, all_formats)
    return lines, start_line + len(lines)


def parse_data_values(lines, start, n_values):
    """
    Read N scalar values (6 per line) from ENDF lines (LIST record body).

    Parameters
    ----------
    lines : list of str
        ENDF lines.
    start : int
        Index of the first data line.
    n_values : int
        Number of scalar values to read.

    Returns
    -------
    values : list of float
    next_idx : int
    """
    if read_body_fields is not None and type(lines) is list and start >= 0:
        return read_body_fields(lines, start, n_values, _body_value)
    values = []
    idx = start
    num_lines_needed = (n_values + 5) // 6
    for _ in range(num_lines_needed):
        if idx >= len(lines):
            break
        line = lines[idx]
        fields = parse_record_values(line)
        idx += 1
        for i in range(1, 7):
            if len(values) >= n_values:
                break
            # A blank field inside a LIST body is a zero, not an absent value.
            # Skipping it shifted every later value one slot: JEFF-4.0
            # Gd-155/157 leave two RML channel columns blank, and their whole
            # MF2 was lost behind a logged IndexError.
            values.append(_body_value(line, i - 1, fields[i - 1]))
    return values, idx


# ----------------------------------------------------------------------
# INTG records — the packed correlation matrix of an MF32 LCOMP=2 subsection
# ----------------------------------------------------------------------

#: NDIGIT → (NROW, field width, separator width after JJ).
#:
#: ENDF-102 §32.2.3 gives these as five Fortran FORMAT statements rather than a
#: formula, and the widths are exactly what makes each line land on 66 columns:
#:
#:   NDIGIT=2  (I5, I5, 1X, 18I3, 1X)   10 + 1 + 54 + 1 = 66
#:   NDIGIT=3  (I5, I5, 1X, 13I4, 3X)   10 + 1 + 52 + 3 = 66
#:   NDIGIT=4  (I5, I5, 1X, 11I5)       10 + 1 + 55     = 66
#:   NDIGIT=5  (I5, I5, 1X,  9I6, 1X)   10 + 1 + 54 + 1 = 66
#:   NDIGIT=6  (I5, I5,      8I7)       10 +      56    = 66
#:
#: NDIGIT=6 is the only one with no ``1X`` after JJ, which is why the five cases
#: are a table and not an arithmetic expression. Getting that wrong shifts every
#: field of an NDIGIT=6 record by one column, and no tape on this machine uses
#: NDIGIT=6 to catch it.
_INTG_LAYOUT: Dict[int, Tuple[int, int, int]] = {
    2: (18, 3, 1),
    3: (13, 4, 1),
    4: (11, 5, 1),
    5: (9, 6, 1),
    6: (8, 7, 0),
}


def intg_row_length(ndigit: int) -> int:
    """How many correlation coefficients one INTG record of *ndigit* holds.

    Parameters
    ----------
    ndigit : int
        Digits of the packed integers, 2 to 6.

    Returns
    -------
    int
        The row length: 18, 13, 11, 9 or 8 for 2 to 6 digits.

    Raises
    ------
    ValueError
        If ``ndigit`` is not 2 to 6.
    """
    try:
        return _INTG_LAYOUT[ndigit][0]
    except KeyError:
        raise ValueError(
            f"NDIGIT={ndigit} is not an ENDF-6 INTG width; §32.2.3 allows 2-6"
        ) from None


def parse_intg(lines: List[str], start: int, ndigit: int,
               nm: int) -> Tuple[List[Tuple[int, int, List[int]]], int]:
    """
    Read *nm* INTG records — the packed correlation matrix of MF32 LCOMP=2.

    Each record locates itself with ``(II, JJ)`` and then carries up to NROW
    integers standing for the correlation coefficients ``C[II,JJ]``,
    ``C[II,JJ+1]``, … A coefficient that mapped to zero may be written either as
    a blank field or as an explicit ``0``; both read back as ``0`` here, so this
    function is **not** enough on its own to rewrite a tape byte-identically.
    The caller keeps the raw text for that, as ``IntgMatrix`` of the MF32 MT151
    class does.

    Parameters
    ----------
    lines : list of str
        ENDF lines.
    start : int
        Index of the first INTG record (the CONT carrying NDIGIT/NNN/NM is the
        caller's to consume).
    ndigit : int
        Number of digits of the packed integers, 2-6.
    nm : int
        Number of INTG records to read.

    Returns
    -------
    entries : list of (ii, jj, values)
        One tuple per record: the two integers (blank reads as 0) and the list
        of ``NROW`` packed integers (a blank field reads as 0).
    next_idx : int
        Index of the line after the last record read. Fewer than ``nm``
        records are returned when the lines run out.
    """
    nrow, width, sep = _INTG_LAYOUT[ndigit] if ndigit in _INTG_LAYOUT else (
        intg_row_length(ndigit), 0, 0)

    entries: List[Tuple[int, int, List[int]]] = []
    idx = start
    for _ in range(nm):
        if idx >= len(lines):
            break
        line = lines[idx]
        idx += 1
        ii = int(line[0:5]) if line[0:5].strip() else 0
        jj = int(line[5:10]) if line[5:10].strip() else 0
        values: List[int] = []
        offset = 10 + sep
        for n in range(nrow):
            field = line[offset + n * width: offset + (n + 1) * width]
            values.append(int(field) if field.strip() else 0)
        entries.append((ii, jj, values))
    return entries, idx


def format_intg(entries: Sequence[Tuple[int, int, Sequence[int]]], ndigit: int,
                mat: int, mf: int, mt: int,
                start_line: int) -> Tuple[List[str], int]:
    """
    Write INTG records. Counterpart of :func:`parse_intg`.

    Zeros are written as blank fields, which is what every evaluation measured
    does; §32.2.3 permits an explicit ``0`` too, so a
    tape written this way may differ from its source in whitespace alone. That
    is why the round-trip path re-emits stored text instead of calling this —
    this function is for covariance matrices kika *builds*, not ones it read.

    Parameters
    ----------
    entries : sequence of (int, int, sequence of int)
        ``(II, JJ, values)`` per record. Only the first ``NROW`` values of each
        are written; a record with fewer is padded with blank fields.
    ndigit : int
        Digits of the packed integers, 2 to 6.
    mat, mf, mt : int
        ENDF identification numbers.
    start_line : int
        Sequence number of the first record.

    Returns
    -------
    lines : list of str
        One 80-character record per entry.
    next_line_num : int
        The sequence number following the last record.

    Raises
    ------
    ValueError
        If ``ndigit`` is not 2 to 6.
    """
    nrow, width, sep = _INTG_LAYOUT[ndigit] if ndigit in _INTG_LAYOUT else (
        intg_row_length(ndigit), 0, 0)

    result_lines: List[str] = []
    line_num = start_line
    for ii, jj, values in entries:
        fields = "".join(
            (f"{int(v):{width}d}" if v else " " * width)
            for v in list(values)[:nrow]
        )
        body = f"{int(ii):5d}{int(jj):5d}{' ' * sep}{fields}".ljust(66)
        result_lines.append(f"{body}{mat:4d}{mf:2d}{mt:3d}{line_num:5d}")
        line_num += 1
    return result_lines, line_num


def parse_tab1(lines, start):
    """
    Parse a complete TAB1 record starting at *start*.

    A TAB1 record consists of:
      - A header line with C1..C6
      - NR interpolation (NBT, INT) pairs
      - NP x/y data pairs

    Parameters
    ----------
    lines : list of str
        ENDF lines.
    start : int
        Index of the TAB1 header line.

    Returns
    -------
    header : dict
        Parsed header fields (C1..C6, MAT, MF, MT).
    interp_pairs : list of tuple(int, int)
    x_data : list of float
    y_data : list of float
    next_idx : int
    """
    header = parse_line(lines[start])
    nr = int(header.get("C5", 0) or 0)
    np_count = int(header.get("C6", 0) or 0)
    idx = start + 1
    interp_pairs = []
    if nr > 0:
        interp_pairs, idx = parse_interp_pairs(lines, idx, nr)
    x_data, y_data, idx = parse_data_pairs(lines, idx, np_count)
    return header, interp_pairs, x_data, y_data, idx


def format_interp_pairs(pairs, mat, mf, mt, start_line, pad=PAD_BLANK):
    """
    Format NR interpolation (NBT, INT) pairs into ENDF lines.

    *pad* fills the unused fields of the last line: blanks, or explicit integer
    zeros. Both are in use — see :class:`PadStyle`.

    Parameters
    ----------
    pairs : sequence of (int, int)
        The ``(NBT, INT)`` pairs, three to a record.
    mat, mf, mt : int
        ENDF identification numbers.
    start_line : int
        Sequence number of the first record.
    pad : str, optional
        ``"blank"`` (default, :data:`PAD_BLANK`) or ``"zero"`` for the unused
        fields of the last record.

    Returns
    -------
    lines : list of str
        The 80-character records; empty for no pairs.
    next_line_num : int
        The sequence number following the last record.
    """
    result_lines = []
    line_num = start_line
    remaining = list(pairs)
    while remaining:
        chunk = remaining[:3]
        remaining = remaining[3:]
        values = []
        fmts = []
        for nbt, interp in chunk:
            values.extend([nbt, interp])
            fmts.extend([ENDF_FORMAT_INT, ENDF_FORMAT_INT])
        while len(values) < 6:
            values.append(0 if pad == PAD_ZERO else None)
            fmts.append(ENDF_FORMAT_INT if pad == PAD_ZERO else ENDF_FORMAT_BLANK)
        result_lines.append(format_endf_data_line(values, mat, mf, mt, line_num, formats=fmts))
        line_num += 1
    return result_lines, line_num


def format_data_pairs(x_data, y_data, mat, mf, mt, start_line, pad=PAD_BLANK,
                      data_format=ENDF_FORMAT_FLOAT):
    """
    Format NP x/y data pairs into ENDF lines (3 pairs per line).

    *pad* fills the unused fields of the final short line — see
    :data:`PAD_BLANK`.

    Parameters
    ----------
    x_data, y_data : sequence of float
        The abscissae and ordinates, of equal length.
    mat, mf, mt : int
        ENDF identification numbers.
    start_line : int
        Sequence number of the first record.
    pad : str, optional
        ``"blank"`` (default) or ``"zero"``.
    data_format : str, optional
        An ``ENDF_FORMAT_*`` code applied to every value; the default is the
        standard 7-digit float. Only the float and precise codes use the batch
        path, which gives the same text as the general one.

    Returns
    -------
    lines : list of str
        The 80-character records, three pairs each.
    next_line_num : int
        The sequence number following the last record.
    """
    if data_format in (ENDF_FORMAT_PRECISE, ENDF_FORMAT_FLOAT):
        fast = _format_float_pairs(x_data, y_data, mat, mf, mt, start_line, pad, data_format)
        if fast is not None:
            return fast
    result_lines = []
    line_num = start_line
    n = len(x_data)
    i = 0
    tail, tail_fmt = _tail_value(pad), _tail_format(pad)
    while i < n:
        values = []
        fmts = []
        for j in range(3):
            if i + j < n:
                values.extend([x_data[i + j], y_data[i + j]])
                fmts.extend([data_format, data_format])
            else:
                values.extend([tail, tail])
                fmts.extend([tail_fmt, tail_fmt])
        result_lines.append(format_endf_data_line(values, mat, mf, mt, line_num, formats=fmts))
        line_num += 1
        i += 3
    return result_lines, line_num


def _format_float_pairs(x_data, y_data, mat, mf, mt, start_line, pad, data_format):
    """The float body of a TAB1 in one pass: same text as the line-by-line path.

    A PENDF is mostly this (U-238: tens of millions of fields), so the fields
    are formatted in a batch and joined six to a line. Returns None for data
    that is not plain floats, which keeps the general path.
    """
    x = np.asarray(x_data)
    y = np.asarray(y_data)
    if x.dtype.kind != "f" or y.dtype.kind != "f" or x.shape != y.shape or x.ndim != 1:
        return None
    pairs = np.empty(2 * len(x))
    pairs[0::2], pairs[1::2] = x, y
    fields = format_endf_fields(pairs.tolist(), data_format)
    remainder = len(fields) % 6
    if remainder:
        filler = " 0.000000+0" if pad == PAD_ZERO else " " * 11
        fields.extend([filler] * (6 - remainder))
    prefix = f"{mat:4d}{mf:2d}{mt:3d}"
    lines = []
    line_num = start_line
    for start in range(0, len(fields), 6):
        sequence = line_num if line_num <= MAX_SEQUENCE_NUMBER else ((line_num - 1) % MAX_SEQUENCE_NUMBER) + 1
        lines.append("".join(fields[start:start + 6]) + f"{prefix}{sequence:5d}")
        line_num += 1
    return lines, line_num


class NonMonotonicTable(ValueError):
    """A TAB1's abscissae descend, so the record would not be a function.

    ENDF-6 requires the x column of a TAB1 to be non-decreasing; a repeated
    abscissa is how the format writes a step, and a *descending* one is not a
    table at all. It is raised, not warned, because there is no reader that
    recovers from it and no consumer that reports it:
    :func:`kika.njoy.run_njoy.run_njoy_with_pendf` on a PENDF carrying one
    returns ``0`` and writes an ACE built from the wrong numbers.

    A subclass of ``ValueError``, raised by :func:`format_tab1` when it is asked
    to write such a table. It carries the position of the first descent and the
    two abscissae around it.

    Parameters
    ----------
    message : str
        The error text.
    mf, mt : int
        File and section of the table (0 when unknown).
    index : int
        Zero-based position of the first abscissa that is followed by a smaller
        one (-1 when unknown).
    previous, current : float
        That abscissa and the one after it.
    """

    def __init__(self, message: str, *, mf: int = 0, mt: int = 0,
                 index: int = -1, previous: float = 0.0, current: float = 0.0):
        super().__init__(message)
        self.mf, self.mt = mf, mt
        self.index, self.previous, self.current = index, previous, current


def format_tab1(c1, c2, l1, l2, interp_pairs, x_data, y_data, mat, mf, mt,
                start_line, pad=PAD_BLANK, interp_pad=PAD_BLANK, data_format=ENDF_FORMAT_FLOAT,
                header_format=ENDF_FORMAT_FLOAT):
    """
    Format a complete TAB1 record to ENDF lines.

    *pad* reaches the x/y body and *interp_pad* the interpolation record. They
    are separate because the two disagree inside one section: ``tsl_4-Be.txt``
    writes ``       1621          1`` followed by blanks on the same tape whose
    data lines end in explicit zeros, and ENDF/B-VIII.1's O-16 does the reverse.

    *header_format* reaches C1-C2 of the header, apart from *data_format*: a
    header float can be a Q value written to 8 digits in fixed point
    (ENDF/B-VIII.1 In-115, MF9/MT102: ``  6783389.7``), which the canonical
    7-digit field rounds to a different number.

    Parameters
    ----------
    c1, c2 : float
        Header float fields.
    l1, l2 : int
        Header integer fields (positions C3, C4).
    interp_pairs : list of tuple(int, int)
        The ``(NBT, INT)`` pairs; their count is written as NR. With none, no
        interpolation record is written.
    x_data, y_data : list of float
        The abscissae and ordinates; their count is written as NP. ``x_data``
        must be non-decreasing.
    mat, mf, mt : int
        ENDF identification numbers.
    start_line : int
        Sequence number of the header record.
    pad : str, optional
        ``"blank"`` (default) or ``"zero"``: the filling of the x/y body.
    interp_pad : str, optional
        The same for the interpolation record.
    data_format : str, optional
        An ``ENDF_FORMAT_*`` code applied to the x/y values (7-digit float by
        default).
    header_format : str, optional
        An ``ENDF_FORMAT_*`` code applied to ``c1`` and ``c2``.

    Returns
    -------
    lines : list of str
        The 80-character records: header, interpolation, then x/y body.
    next_line_num : int
        The sequence number following the last record.

    Raises
    ------
    NonMonotonicTable
        If ``x_data`` has a descending step.
    """
    _assertAscending(x_data, mf, mt)

    nr = len(interp_pairs)
    np_count = len(x_data)
    line_num = start_line
    result_lines = []

    # Header line
    header = format_endf_data_line(
        [c1, c2, l1, l2, nr, np_count],
        mat, mf, mt, line_num,
        formats=[header_format, header_format,
                 ENDF_FORMAT_INT_ZERO, ENDF_FORMAT_INT, ENDF_FORMAT_INT, ENDF_FORMAT_INT],
    )
    result_lines.append(header)
    line_num += 1

    # Interpolation pairs
    if nr > 0:
        ip_lines, line_num = format_interp_pairs(
            interp_pairs, mat, mf, mt, line_num, pad=interp_pad)
        result_lines.extend(ip_lines)

    # Data pairs
    dp_lines, line_num = format_data_pairs(x_data, y_data, mat, mf, mt,
                                           line_num, pad=pad, data_format=data_format)
    result_lines.extend(dp_lines)

    return result_lines, line_num


def parse_tab2(lines, start):
    """
    Parse a TAB2 record starting at *start*.

    A TAB2 record consists of a header line (C1..C6) followed by NR
    interpolation (NBT, INT) pairs.  Unlike TAB1, it carries no x/y
    data — NZ (C6) indicates how many sub-records follow.

    Parameters
    ----------
    lines : list of str
        ENDF lines.
    start : int
        Index of the TAB2 header line.

    Returns
    -------
    header : dict
        Parsed header fields (C1..C6, MAT, MF, MT).
    interp_pairs : list of tuple(int, int)
    next_idx : int
    """
    header = parse_line(lines[start])
    nr = int(header.get("C5", 0) or 0)
    idx = start + 1
    interp_pairs = []
    if nr > 0:
        interp_pairs, idx = parse_interp_pairs(lines, idx, nr)
    return header, interp_pairs, idx



def _assertAscending(x_data, mf: int, mt: int) -> None:
    """Refuse to write a TAB1 whose abscissae go backwards.

    **This gate exists because of a defect**, and
    the reason it sits *here* rather than in the code that had the defect is the
    whole point. ``_augment_with_step_duplicates`` inserted step points at bin
    edges in the wrong order when two edges fell in one interval; that produced a
    descending table for every perturbed MT of every replica, NJOY accepted it
    with ``returncode 0``, and the ACE that came out had elastic cross sections
    up to 145% wrong between 10 and 30 MeV. Nothing anywhere said a word.

    ``format_tab1`` is the one place every TAB1 in the library is written --
    MF1, MF2, MF3, MF5, MF6 and MF7 all come through it -- so a check here
    covers the defects nobody has written yet, which is the only kind worth
    guarding against. Measured before it was turned into a hard error: of the
    27 tapes available here, including the whole JEFF-4.0 Fe-56, **zero**
    sections violate it, so this refuses nothing that a real evaluation writes.

    The cost is one pass over the abscissae per section written. It is a
    scan of a table that is about to be turned into text, which is orders more
    work.
    """
    if x_data is None:
        return
    x = np.asarray(x_data, dtype=float)
    if x.size < 2:
        return
    descending = np.flatnonzero(np.diff(x) < 0.0)
    if descending.size == 0:
        return

    first = int(descending[0])
    raise NonMonotonicTable(
        f"MF{mf}/MT{mt}: the TAB1 abscissae descend at point {first + 1} of "
        f"{x.size} -- {x[first]:.8g} is followed by {x[first + 1]:.8g}, and "
        f"{descending.size} pair(s) go backwards in all. ENDF-6 requires a "
        f"non-decreasing x column: a repeated abscissa is a step, a descending "
        f"one is not a function. Nothing downstream reports this -- NJOY "
        f"accepts such a tape and writes an ACE from it -- so it is refused "
        f"here. If points were inserted into this table, they were inserted "
        f"out of order",
        mf=mf, mt=mt, index=first,
        previous=float(x[first]), current=float(x[first + 1]),
    )

def format_tab2(c1, c2, l1, l2, interp_pairs, nz, mat, mf, mt, start_line,
                interp_pad=PAD_BLANK):
    """
    Format a TAB2 record to ENDF lines.

    Parameters
    ----------
    c1, c2 : float
        Header float fields.
    l1, l2 : int
        Header integer fields (positions C3, C4).
    interp_pairs : list of tuple(int, int)
        Interpolation (NBT, INT) pairs.
    nz : int
        Number of sub-records (written to C6).
    mat, mf, mt : int
    start_line : int
    interp_pad : str, optional
        How the interpolation record's unused fields are filled.

    Returns
    -------
    lines : list of str
    next_line_num : int
    """
    nr = len(interp_pairs)
    line_num = start_line
    result_lines = []

    header = format_endf_data_line(
        [c1, c2, l1, l2, nr, nz],
        mat, mf, mt, line_num,
        formats=[ENDF_FORMAT_FLOAT, ENDF_FORMAT_FLOAT,
                 ENDF_FORMAT_INT_ZERO, ENDF_FORMAT_INT_ZERO,
                 ENDF_FORMAT_INT, ENDF_FORMAT_INT],
    )
    result_lines.append(header)
    line_num += 1

    if nr > 0:
        ip_lines, line_num = format_interp_pairs(
            interp_pairs, mat, mf, mt, line_num, pad=interp_pad)
        result_lines.extend(ip_lines)

    return result_lines, line_num


def project_tabulated_to_legendre(
    mu: ArrayLike,
    fmu: ArrayLike,
    max_order: int,
    ang_nbt_int: Optional[Sequence[Tuple[int, int]]] = None,
) -> np.ndarray:
    """Legendre coefficients ``a_0..a_L`` of a tabulated f(mu), normalised to ``a_0 = 1``.

    ``a_l = int f(mu) P_l(mu) dmu / int f(mu) dmu`` -- the convention
    ``f = sum (2l+1)/2 a_l P_l`` -- with f read under the table's own angular
    (NBT, INT) and held at its end values out to mu = -1 and +1, as
    :func:`evaluate_tabulated_pdf` reads it: :func:`kika.algebra.legendre_coefficients`,
    exact on lin-lin and histogram tables.

    Parameters
    ----------
    mu, fmu : array_like
        The table: cosines, ascending, and ``f(mu)`` at each. The result is
        divided by the integral of ``f``, so its scale does not matter.
    max_order : int
        Highest order :math:`L` returned.
    ang_nbt_int : sequence of (int, int), optional
        The table's ``(NBT, INT)`` regions. None is one lin-lin region.

    Returns
    -------
    numpy.ndarray
        Shape ``(max_order + 1,)``, with ``a_0 = 1`` (left unscaled when the
        integral of ``f`` is 1e-15 or less in magnitude). Zeros when either
        input is empty.

    Raises
    ------
    ValueError
        If the table is not valid (see :func:`kika.algebra.legendre_coefficients`).
    """
    mu = np.asarray(mu, dtype=float)
    fmu = np.asarray(fmu, dtype=float)
    if mu.size == 0 or fmu.size == 0:
        return np.zeros(max_order + 1, dtype=float)
    laws = interval_laws(mu.size, ang_nbt_int or [(mu.size, 2)]) if mu.size > 1         else np.zeros(0, dtype=np.int64)
    return legendre_coefficients(mu, fmu, laws, max_order)


def evaluate_tabulated_pdf(
    mu_points,
    E: float,
    *,
    energies,
    cosines,
    probabilities,
    angular_interp=None,
    energy_interp=None,
    out_of_range: str = "zero",
) -> np.ndarray:
    r"""Read :math:`f(\mu, E)` straight out of a tabulated MF4 distribution.

    ENDF-correct 2D interpolation, in the order the format prescribes:

    1. inside each energy's table, interpolate in :math:`\mu` under that
       table's own ``(NBT, INT)``;
    2. then interpolate between the two bracketing energies under the energy
       ``(NBT, INT)``.

    This is the distribution the evaluator wrote, not a reconstruction of it.
    Shared by ``MF4MTTabulated`` and the tabulated branch of ``MF4MTMixed``
    so the two cannot drift.

    ``out_of_range`` applies to the *energy* grid: ``"zero"`` returns zeros
    outside it, ``"hold"`` clamps to the nearest end table.  Interpolation in
    :math:`\mu` always holds, since a cosine outside a table's own range is
    the table's endpoint and not an absence of data.

    Parameters
    ----------
    mu_points : array_like
        Cosines at which to read :math:`f`.
    E : float
        Incident energy, in the units of ``energies`` (eV in an ENDF tape).
    energies : array_like
        The incident-energy grid of the section, ascending.
    cosines, probabilities : sequence of array_like
        One table per energy: the cosines and the values of :math:`f` at them
        (per unit cosine).
    angular_interp : sequence of sequence of (int, int), optional
        The ``(NBT, INT)`` regions of each energy's table. A missing or empty
        entry is one lin-lin region.
    energy_interp : sequence of (int, int), optional
        The ``(NBT, INT)`` regions of the energy grid. None is lin-lin.
    out_of_range : {"zero", "hold"}
        What to do for ``E`` outside the grid. Any other string behaves as
        ``"hold"``.

    Returns
    -------
    numpy.ndarray
        :math:`f(\mu, E)` at ``mu_points``, of their shape. Zeros when
        ``energies`` is empty.
    """
    mu_points = np.asarray(mu_points, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if energies.size == 0:
        return np.zeros_like(mu_points, dtype=float)

    E = float(E)
    if out_of_range == "zero" and (E < energies[0] or E > energies[-1]):
        return np.zeros_like(mu_points, dtype=float)

    if E <= energies[0]:
        idx0 = idx1 = 0
    elif E >= energies[-1]:
        idx0 = idx1 = energies.size - 1
    else:
        idx1 = int(np.searchsorted(energies, E, side="right"))
        idx0 = idx1 - 1

    angular_interp = angular_interp or []

    def _table(i: int) -> np.ndarray:
        mu_i = np.asarray(cosines[i], dtype=float)
        f_i = np.asarray(probabilities[i], dtype=float)
        pairs = (
            angular_interp[i]
            if i < len(angular_interp) and angular_interp[i]
            else [(len(mu_i), 2)]
        )
        return interpolate_1d_endf(mu_i, f_i, pairs, mu_points, out_of_range="hold")

    f0 = _table(idx0)
    if idx1 == idx0:
        return f0

    pairs = energy_interp if energy_interp else [(energies.size, 2)]
    code = int(interval_laws(energies.size, pairs)[idx1 - 1])
    return interpolate_between(energies[idx0], f0, energies[idx1], _table(idx1), code, E)


def auto_trim_legendre_tail(
    coeffs_by_l: Dict[int, Union[float, np.ndarray]],
    tol: float = 1e-6,
    min_order: int = 0
) -> Dict[int, Union[float, np.ndarray]]:
    """Drop the Legendre orders above the smallest L with ``sum_{l>L} |a_l| < tol``.

    If the values are arrays over energies, L is *global*: the largest of the
    per-energy values, so that the keys stay the same for every energy.

    Parameters
    ----------
    coeffs_by_l : dict
        Order ``l`` to its coefficient (a scalar, or an array over energies),
        with every order from 0 to the highest present as a key.
    tol : float
        Bound on the sum of the absolute values of the dropped coefficients
        (the coefficients' own unit, dimensionless for :math:`a_l`).
    min_order : int
        Lowest L allowed: orders 0 to ``min_order`` are always kept. It must not
        exceed the highest order present.

    Returns
    -------
    dict
        The entries of ``coeffs_by_l`` for orders 0 to L, as the same objects.
        An empty input is returned as it is.
    """
    if not coeffs_by_l:
        return coeffs_by_l
        
    # collect in order
    max_l = max(coeffs_by_l) if coeffs_by_l else 0
    arrs = [np.atleast_1d(coeffs_by_l.get(l, 0.0)) for l in range(max_l + 1)]
    A = np.vstack(arrs)  # shape: (L+1, nE)
    absA = np.abs(A)
    # tail sums S_l = sum_{j>l} |a_j|
    tail = np.flipud(np.cumsum(np.flipud(absA), axis=0))  # S_l includes |a_l|; we want >l, so shift
    tail_gt = np.vstack([tail[1:, :], np.zeros((1, tail.shape[1]))])  # shift up
    # For each energy (column), find smallest L with tail_gt[L] < tol
    per_energy_L = [int(np.argmax(tail_gt[:, j] < tol)) for j in range(tail_gt.shape[1])]
    L_global = max(per_energy_L) if per_energy_L else max_l
    
    # Ensure we keep at least up to min_order
    L_global = max(L_global, min_order)
    
    return {l: coeffs_by_l[l] for l in range(L_global + 1)}


def pick_mixed_branch(E: float, E_leg: np.ndarray, E_tab: np.ndarray) -> str:
    """For LTT=3, decide which representation to read at energy *E*.

    The Legendre branch is taken up to the top of its range, the tabulated
    branch from the bottom of its range; between two disjoint ranges the closer
    boundary decides, a tie going to the Legendre branch.

    Parameters
    ----------
    E : float
        Incident energy, in the units of the two grids (eV in an ENDF tape).
    E_leg, E_tab : numpy.ndarray
        The energies of the Legendre part and of the tabulated part.

    Returns
    -------
    str
        ``"leg"`` or ``"tab"``; ``"none"`` when both arrays are empty.
    """
    has_leg = E_leg.size > 0
    has_tab = E_tab.size > 0
    if not has_leg and not has_tab:
        return "none"
    if has_leg and (E <= E_leg.max()):
        return "leg"
    if has_tab and (E >= E_tab.min()):
        return "tab"
    if has_leg and has_tab:
        return "leg" if abs(E - E_leg.max()) <= abs(E - E_tab.min()) else "tab"
    return "leg" if has_leg else "tab"
