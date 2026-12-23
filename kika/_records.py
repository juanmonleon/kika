"""The fixed-width record grammar the nuclear-data formats share.

ENDF-6 writes 11-character numeric fields, six to a line, followed by a
14-character identification field. **That convention is not ENDF's property.**
COVERX, COVFIL and BOXER use the same one, which is why
``kika/cov/parse_covmat.py`` used to import all of this from
``kika.endf.utils`` -- the single import in ``kika/cov`` that ran at *import*
time rather than at call time, and the one the layering ratchet called "the
genuine leak".

Moved here on the precedent set by moving
``interpolate_1d_endf`` -> ``kika.processing.interpolation``: the interpolation
laws are not ENDF's property either, and the fix for a real shared dependency
is to put the shared thing where both callers can reach it without one
importing the other.

``kika.endf.utils`` re-exports every name below, and that is **not** tidiness:
``kika/tests/test_library_export_surface.py`` pins
``("kika.endf.utils", "parse_endf_id")`` as public surface, and the MF1/MF2/MF4
classes, the parsers, the writers and ``scripts/build_group_cross.py`` all
import from there.

What deliberately stayed behind in ``kika.endf.utils``: the SEND/FEND/MEND/TEND
emitters and ``_TERMINATION_FORMATS``. A terminator record is an ENDF-6
structural statement, not a fixed-width convention -- COVERX has no SEND.

This module is a leaf. It imports nothing from kika but :mod:`kika._native`,
itself a leaf, to load its compiled half.
"""
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def _mantissa_precision(exponent: int) -> int:
    """Decimal places the mantissa gets, so the field stays 11 characters wide."""
    if abs(exponent) < 10:
        return 6
    if abs(exponent) < 100:
        return 5
    return 4


def _scientific_parts(abs_val):
    """``(mantissa digits, exponent)`` of the 11-column scientific field.

    The decimals depend on the exponent's width and the exponent on the
    rounding, so the two are iterated together. Just below 1e-9 or 1e-99 they
    have no common fixed point: 9.999995000000001e-10 rounds to 1.00000e-09
    with five decimals and back to 9.999995e-10 with six. That used to loop
    forever. The field that fits is the carried one, ``1.000000-9``.
    """
    prec = _mantissa_precision(int(math.floor(math.log10(abs_val))))
    seen = {}
    while True:
        mantissa_str, exponent_str = f"{abs_val:.{prec}e}".split("e")
        exponent = int(exponent_str)
        if _mantissa_precision(exponent) == prec:
            return mantissa_str, exponent
        seen[prec] = exponent
        prec = _mantissa_precision(exponent)
        if prec in seen:
            carried = max(seen[prec], exponent)
            return "1." + "0" * _mantissa_precision(carried), carried


def _format_endf_scientific(value: Union[int, float, None], width: int = 11) -> str:
    """
    The normalised scientific spelling of an ENDF field: seven significant digits.

    Not the writer any more -- :func:`format_endf_number` is, and it falls back
    to this whenever plain decimals do not name the value more closely.

    The output is an 11-character field made up as follows:
      - The first character is '-' if the number is negative or a blank if positive.
      - The number is written in scientific notation without an 'E'.
      - When the exponent (after normalization) has only one digit (|exponent| < 10),
        the mantissa is printed with 6 decimal digits and the exponent with one digit.
      - When the exponent has two digits (|exponent| >= 10), the mantissa is printed with 5 decimal digits and the exponent with two digits.
      - When the exponent has three digits (|exponent| >= 100), the mantissa is
        printed with 4 decimal digits and the exponent with three digits.

    For example:
      - A number like -3.14159e-1 will be formatted as "-3.141590-1".
      - A number like 1.234567e+5 will be formatted as " 1.234567+5".
      - A number like 1.0e10 will be formatted as " 1.00000+10".
      - A number like 1.5963e-100 will be formatted as " 1.5963-100".

    The three-digit case is not hypothetical and used to be **written as zero**.
    ``tsl-ortho-H.endf`` tabulates S(α, β) down to 1e-100 and below — 1 403 of
    its MF7/MT4 records carry such a value — and every one of them came back
    from this function as ``" 0.000000+0"``. Silently: nothing warned, and the
    line stayed the right width, so the loss was invisible to a caller that did
    not diff against the source. Three digits is also the end of the ladder,
    since a finite double cannot exceed 1e308.

    Args:
        value: The number to be formatted. If None, returns a blank field.
        width: The total field width (default is 11 characters).

    Returns:
        A string representing the formatted number in ENDF style.
    """
    if value is None:
        return " " * width

    # Special handling for zero: use exponent 0 (one-digit) and 6 decimal places.
    if value == 0:
        return " 0.000000+0"

    if not math.isfinite(value):
        raise ValueError(f"Cannot format non-finite ENDF value: {value}")

    sign_char = "-" if value < 0 else " "
    abs_val = abs(value)

    # Python's own scientific formatting rounds the exact binary value once,
    # correctly. The mantissa used to be ``abs_val / 10**exponent`` rounded
    # afterwards -- a division that rounds first and a format that rounds
    # again, so 7.0760435e-4 (NNDC's Fe-56 MT103) came out 7.076043 where
    # FUDGE and any correct rounding write 7.076044. The reader had the same
    # defect and lost it on 2026-08-24 (memory `endf-float-parse-rounded-twice`).
    # The number of decimals keeps the field at 11 characters: one is given up
    # for each extra digit the exponent needs, and a carry that changes the
    # exponent's width (9.99999e9 -> 1.0e10) is formatted again.
    mantissa_str, exponent = _scientific_parts(abs_val)

    exp_str = f"{abs(exponent):d}" if abs(exponent) < 10 else (
        f"{abs(exponent):02d}" if abs(exponent) < 100
        else f"{abs(exponent):03d}"
    )
    exp_sign = '+' if exponent >= 0 else '-'

    formatted = f"{sign_char}{mantissa_str}{exp_sign}{exp_str}"
    return formatted.rjust(width)


#: ``10.0 ** k`` for ``|k| <= 22``: the powers of ten a double holds exactly.
_EXACT_POWERS = {k: float(10 ** k) for k in range(23)}


def _round_to_scientific_field(values) -> "np.ndarray":
    """Each of *values* as :func:`_format_endf_scientific` writes it and it reads back.

    The same doubles as ``parse_number(format_endf_number(v))``, bit for bit,
    without a string per value: the mantissa is rounded to its 7 (6, 5)
    significant digits as an integer ``N`` and the field's value is
    ``N * 10**k`` or ``N / 10**-k``, one correctly rounded operation on two
    exact operands while ``|k| <= 22`` -- which is what a decimal-to-double
    conversion of those digits gives. Values whose rounding is too close to a
    tie to decide in floating point, or whose ``k`` is out of that range, go
    through the strings.
    """
    import numpy as np

    v = np.asarray(values, dtype=float).ravel()
    if not np.all(np.isfinite(v)):
        raise ValueError("Cannot format non-finite ENDF value")
    out = np.zeros(v.size)
    a = np.abs(v)
    live = np.flatnonzero(a > 0)
    if live.size == 0:
        return out
    a = a[live]
    with np.errstate(divide="ignore"):
        exponent = np.floor(np.log10(a)).astype(np.int64)
    # The mantissa as _format_endf_scientific computes it, divisor and all.
    divisor = np.empty(a.size)
    for e in np.unique(exponent):
        divisor[exponent == e] = 10 ** int(e)
    mantissa = a / divisor
    places = np.where(np.abs(exponent) < 10, 6,
                      np.where(np.abs(exponent) < 100, 5, 4))
    scaled = mantissa * np.power(10.0, places)
    n = np.rint(scaled)
    k = exponent - places
    slow = ((np.abs(scaled - np.floor(scaled) - 0.5) < 1e-6)   # near a tie
            | (mantissa < 1.0) | (n >= 10.0 * np.power(10.0, places))  # carry
            | (np.abs(k) > 22))
    value = np.empty(a.size)
    up, down = (~slow) & (k >= 0), (~slow) & (k < 0)
    for e in np.unique(k[up | down]):
        at = (k == e) & ~slow
        if e >= 0:
            value[at] = n[at] * _EXACT_POWERS[int(e)]
        else:
            value[at] = n[at] / _EXACT_POWERS[int(-e)]
    for i in np.flatnonzero(slow):
        value[i] = float(parse_number(_format_endf_scientific(float(a[i]))))
    out[live] = np.copysign(value, v[live])
    return out



def format_endf_number(value: Union[int, float, None], width: int = 11) -> str:
    """The closest legal ENDF field to *value* (ENDF-102 2023, 0.6.2).

    An 11-column field can be spent two ways. The normalised scientific
    spelling (``" 1.234567+5"``, :func:`_format_endf_scientific`) keeps seven
    significant digits wherever the value is; plain decimals with no exponent
    (``" 0.12640975"``, ``" 1680612.75"``) keep up to nine for a value between
    roughly 0.1 and 1e10. This writes whichever names a double closer to
    *value*, and **the scientific one on a tie**.

    The tie rule is what keeps an unchanged evaluation byte for byte: a field
    read from a tape that wrote seven digits parses to a double the scientific
    spelling reproduces exactly, so it comes back as it was read. A value
    computed by kika, or read from a tape that spent the field on more digits,
    now keeps them. Until 2026-10-14 every writer but the PENDF, MF12, MF14 and
    the MF5 derivation used the scientific spelling alone, and writing back a
    nine-digit field rounded it at the seventh digit (97 fields of ENDF/B-VIII.1,
    worst 4.8e-7 relative).
    """
    if width == 11 and value is not None and value != 0:
        # The same text, ~2x faster: the batch writer reads the scientific
        # field back with float() instead of the ENDF grammar.
        return format_endf_fields((value,))[0]
    legacy = _format_endf_scientific(value, width)
    if value is None or value == 0:
        return legacy
    legacy_error = abs(parse_number(legacy) - value)
    if legacy_error == 0.0:
        return legacy
    candidate = _plain_decimal(value, width)
    # Ties keep the scientific field. Fixed text is plain Python float syntax,
    # so float() reads it back exactly as parse_number would; only the
    # scientific field needs the ENDF grammar.
    if candidate is not None and abs(candidate[1] - value) < legacy_error:
        return candidate[0].rjust(width)
    return legacy


def _without_leading_zero(text: str) -> str:
    """``0.0619`` -> ``.0619``: the column a value below one does not need."""
    if text.startswith("0."):
        return text[1:]
    if text.startswith("-0."):
        return "-" + text[2:]
    return text


def _fixed_text(value: float, width: int, dropZero: bool):
    """``(text, double)``: the finest plain-decimal field of *value* that fits."""
    magnitude = abs(value)
    sign = int(value < 0)
    digits = int(math.floor(math.log10(magnitude))) + 1
    digits = max(0, digits) if dropZero else max(1, digits)
    if digits + sign > width:
        return None
    # Among fixed decimals the finest fitting quantum cannot round worse than
    # a coarser one. A rounding carry may require one fewer place.
    places = max(0, width - digits - sign - 1)
    while places >= 0:
        fixed = f"{value:.{places}f}"
        fixed = _without_leading_zero(fixed) if dropZero else fixed
        if len(fixed) <= width:
            # The fewest places that still name the same double. The finest
            # quantum writes 20000000.1 as ``20000000.10``, eleven columns
            # with no blank before it, where JEFF-4.0 B-10 writes
            # `` 20000000.1``: the same value, and only the latter is the
            # source's text.
            named = float(fixed)
            while places > 0:
                shorter = f"{value:.{places - 1}f}"
                shorter = _without_leading_zero(shorter) if dropZero else shorter
                if float(shorter) != named:
                    break
                fixed, places = shorter, places - 1
            return fixed, named
        places -= 1
    return None


def _plain_decimal(value: float, width: int = 11):
    """``(text, double)`` of the closest plain-decimal field, or None.

    A value below one keeps its leading zero (`` 0.12640975``,
    ``0.279110747``) unless dropping it names a closer double -- which is how
    a negative value spends the field on nine digits (``-.061916773``): with
    the zero it would hold one fewer, and a writer that always kept it would
    still round there.

    Where both name the same double, tapes disagree on the text: the neutron
    evaluations write `` .025870388`` (5 131 fields of the local cache and the
    committed slices), the ENDF/B-VIII.1 photo-atomic slice ``0.279110747``
    (9). Keeping the zero is what the PENDF writer always did and what keeps
    the photo-atomic byte-for-byte gate; the neutron fields come back with the
    same value and the zero (90 of them in ENDF/B-VIII.1 U-235 MF3).
    """
    kept = _fixed_text(value, width, dropZero=False)
    if abs(value) < 1:
        dropped = _fixed_text(value, width, dropZero=True)
        if dropped is not None and (kept is None
                                    or abs(dropped[1] - value) < abs(kept[1] - value)):
            return dropped
    return kept


#: The name the closest-field writer had while it was opt-in. Same function.
format_endf_number_precise = format_endf_number


def format_endf_fields(values, data_format=None):
    """Many floats as 11-column fields, the same text as one call per value.

    :func:`format_endf_number` calls this for an 11-column field, and
    :func:`_plain_decimal` is the same choice spelled out for any width: the
    scientific field is read back with ``float()`` on its own digits instead
    of the ENDF grammar. A PENDF body is millions of these (U-238: ~3.3 M).
    Measured 2026-10-14 against the seven-digit writer it replaced: 1.3 vs
    1.1 us a value for a field read from a seven-digit tape, 3.2 vs 1.1 us
    for a computed one, and 31.2 vs 30.3 s to write MF3/MF4/MF6 of the 39
    tapes in the local cache. *data_format* is accepted for the callers that pass
    ``ENDF_FORMAT_PRECISE`` or ``ENDF_FORMAT_FLOAT``; both name the same field
    since 2026-10-14.
    """
    out = []
    append = out.append
    floor, log10, isfinite = math.floor, math.log10, math.isfinite
    for value in values:
        value = float(value)
        if value == 0:
            append(" 0.000000+0")
            continue
        if not isfinite(value):
            raise ValueError(f"Cannot format non-finite ENDF value: {value}")
        abs_val = -value if value < 0 else value
        mantissa_str, exponent = _scientific_parts(abs_val)
        sign_char = "-" if value < 0 else " "
        exp_sign = "+" if exponent >= 0 else "-"
        legacy = f"{sign_char}{mantissa_str}{exp_sign}{abs(exponent)}"
        legacy_error = abs(float(f"{sign_char.strip()}{mantissa_str}e{exp_sign}{abs(exponent)}") - value)
        if legacy_error == 0.0:
            # Nothing names the value more closely, and a tie keeps this one:
            # every field of a tape written with seven digits ends here.
            append(legacy)
            continue
        # _plain_decimal, inlined: this is the PENDF writer's hottest loop.
        digits = int(floor(log10(abs_val))) + 1
        sign = 1 if value < 0 else 0
        best, best_error = legacy, legacy_error
        for drop in ((False, True) if digits <= 0 else (False,)):
            d = (digits if digits > 0 else 0) if drop else (digits if digits > 1 else 1)
            if d + sign > 11:
                continue
            places = 11 - d - sign - 1
            if places < 0:
                places = 0
            while places >= 0:
                fixed = f"{value:.{places}f}"
                if drop:
                    fixed = _without_leading_zero(fixed)
                if len(fixed) <= 11:
                    named = float(fixed)
                    while places > 0:
                        shorter = f"{value:.{places - 1}f}"
                        if drop:
                            shorter = _without_leading_zero(shorter)
                        if float(shorter) != named:
                            break
                        fixed, places = shorter, places - 1
                    error = abs(named - value)
                    if error < best_error:
                        best, best_error = fixed.rjust(11), error
                    break
                places -= 1
        append(best)
    return out


def round_to_precise_endf_field(values):
    """Readback of the closest 11-column field, without ordinary-case strings.

    Exact integer powers of ten let one division round the chosen fixed
    decimal to float64. Ambiguous ties, exponent boundaries and carries use
    the scalar formatter. Scientific notation retains the existing guarded
    readback calculation. Returns a flat array, as ``round_to_endf_field``.
    """
    import numpy as np
    v=np.asarray(values,dtype=float).ravel()
    if len(v)>32768:
        # The returned grid is retained output; bound the additional decimal
        # temporaries independently of a material's millions of ordinates.
        out=np.empty_like(v)
        for start in range(0,len(v),32768):
            out[start:start+32768]=round_to_precise_endf_field(v[start:start+32768])
        return out
    with np.errstate(over='ignore',under='ignore',divide='ignore',invalid='ignore'):
        out=_round_to_scientific_field(v)
    a=np.abs(v);live=np.flatnonzero((a>0)&(a<1e11))
    if not len(live):return out
    magnitude=a[live];sign=(v[live]<0).astype(np.int64)
    exponent=np.floor(np.log10(magnitude)).astype(np.int64)
    digits=np.maximum(1,exponent+1)
    places=np.maximum(0,11-digits-sign-1)
    factor=np.power(10.,places)
    scaled=magnitude*factor;integer=np.rint(scaled)
    fixed=np.copysign(integer/factor,v[live])
    eps=np.finfo(float).eps
    # Below one, the field without its leading zero holds one more decimal
    # and wins when it names a closer double (_plain_decimal).
    below=magnitude<1
    factorDropped=np.power(10.,places+1)
    scaledDropped=magnitude*factorDropped;integerDropped=np.rint(scaledDropped)
    fixedDropped=np.copysign(integerDropped/factorDropped,v[live])
    useDropped=below&(abs(fixedDropped-v[live])<abs(fixed-v[live]))
    fixed=np.where(useDropped,fixedDropped,fixed)
    # Log10 near a power of ten and rounding across a digit boundary can
    # change how many decimals fit. These uncommon inputs stay scalar.
    with np.errstate(over='ignore',under='ignore'):
        lower=np.power(10.,exponent);upper=lower*10
    slow=((abs(scaled-np.floor(scaled)-.5)<=8*eps*np.maximum(1.,scaled))
          | (abs(magnitude-lower)<=8*eps*magnitude)
          | (abs(magnitude-upper)<=8*eps*magnitude)
          | (integer>=np.power(10.,digits+places))
          | (below&(abs(scaledDropped-np.floor(scaledDropped)-.5)<=8*eps*np.maximum(1.,scaledDropped)))
          | (below&(integerDropped>=factorDropped))
          | (digits+sign>11))
    better=abs(fixed-v[live])<abs(out[live]-v[live])
    at=live[better&~slow];out[at]=fixed[better&~slow]
    # Grid midpoints of two fields are exact ties, so a reconstructed grid sends millions here: one batch.
    at=live[slow]
    if len(at):out[at]=[parse_number(text) for text in format_endf_fields(v[at].tolist())]
    return out


#: Each of *values* as :func:`format_endf_number` writes it and it reads back.
round_to_endf_field = round_to_precise_endf_field


# Format constants for ENDF data types
#: Both float formats write :func:`format_endf_number`'s closest field since
#: 2026-10-14; the two names stay because ~100 call sites pass one or the other.
ENDF_FORMAT_PRECISE = 'float_precise'
ENDF_FORMAT_FLOAT = 'float'
ENDF_FORMAT_INT = 'int'           # Integer format (e.g., "         11")
ENDF_FORMAT_BLANK = 'blank'       # Blank field
ENDF_FORMAT_PRESERVE = 'preserve' # Use value's own type to determine format

#: Alias for :data:`ENDF_FORMAT_INT`, kept for the ~30 call sites that use it.
#:
#: It read "integer with zero rendered as 0 (not blank)", implying a contrast
#: with ENDF_FORMAT_INT. There has never been one: ``format_endf_data_line``
#: gave both constants the same branch, and neither has ever blanked a zero —
#: blanking is what ENDF_FORMAT_BLANK does. Making it an alias states that
#: outright, rather than leaving two names that look like a choice.
#:
#: Do not add the promised behaviour instead. Roughly forty call sites pass
#: ENDF_FORMAT_INT for fields whose zeros must be written as 0, and giving the
#: name real meaning would move every one of them.
ENDF_FORMAT_INT_ZERO = ENDF_FORMAT_INT


def format_endf_data_line(values: Sequence[Union[int, float, None]],
                         mat: int, mf: int, mt: int, line_num: int = 0,
                         formats: Optional[List[str]] = None) -> str:
    """
    Format a complete ENDF line with both data and identification parts.
    
    Args:
        values: Sequence of up to 6 numeric values for the data part
        mat: Material number
        mf: File number
        mt: Section number
        line_num: Line sequence number (optional)
        formats: Optional list of format types for each value (ENDF_FORMAT_*)
        
    Returns:
        Formatted 80-character ENDF line
    """
    # Format the data part (columns 1-66)
    parts = []

    # Apply formats if provided, otherwise use default formatting
    if formats:
        # Make sure formats list matches values length
        format_list = formats + [ENDF_FORMAT_PRESERVE] * (len(values) - len(formats))
        format_list = format_list[:len(values)]

        for value, fmt in zip(values, format_list):
            if fmt == ENDF_FORMAT_INT and value is not None:
                # ENDF_FORMAT_INT_ZERO is an alias for this, so one branch
                # serves both — as it always did, in two identical copies.
                parts.append(f"{int(value):11d}")
            elif fmt == ENDF_FORMAT_BLANK or value is None:
                parts.append("           ")
            else:
                parts.append(format_endf_number(value))
    else:
        for value in values[:6]:
            parts.append(format_endf_number(value))

    # Pad to 66 characters if needed
    data_part = ''.join(parts).ljust(66)

    return data_part + format_endf_id_columns(mat, mf, mt, line_num)


def format_endf_data_lines(values: Sequence[Union[int, float, None]], mat: int, mf: int,
                           mt: int, line_num: int = 1,
                           formats: Optional[Sequence[str]] = None) -> List[str]:
    """Six values a record, numbered from *line_num*: each record the text
    :func:`format_endf_data_line` gives for its six values and formats, with the
    float fields formatted in one :func:`format_endf_fields` call."""
    values = list(values)
    n = len(values)
    blank = " " * 11
    if formats is None and None not in values:
        fields = format_endf_fields(values)
    elif formats is None:
        fields = [blank] * n
        at = [i for i, value in enumerate(values) if value is not None]
        for i, text in zip(at, format_endf_fields([values[i] for i in at])):
            fields[i] = text
    else:
        fields = [blank] * n
        at = []
        for i, value in enumerate(values):
            fmt = formats[i] if formats is not None and i < len(formats) else None
            if value is None or fmt == ENDF_FORMAT_BLANK:
                continue
            if fmt == ENDF_FORMAT_INT:
                fields[i] = f"{int(value):11d}"
            else:
                at.append(i)
        for i, text in zip(at, format_endf_fields([values[i] for i in at])):
            fields[i] = text
    head = f"{mat:4d}{mf:2d}{mt:3d}"
    lines = []
    for k in range(0, n, 6):
        if line_num > MAX_SEQUENCE_NUMBER:
            line_num = ((line_num - 1) % MAX_SEQUENCE_NUMBER) + 1
        lines.append("".join(fields[k:k + 6]).ljust(66) + head + f"{line_num:5d}")
        line_num += 1
    return lines


#: Highest sequence number the five-character NS field can hold. ENDF-6 counts
#: records from 1 within a section and wraps here rather than widening: the
#: record after 99999 is 1 again, not 100000.
MAX_SEQUENCE_NUMBER = 99999


def format_endf_id_columns(mat: int, mf: int, mt: int, line_num: int) -> str:
    """Columns 67-80: MAT, MF, MT and the wrapped sequence number.

    The wrap is not cosmetic. ``f"{100000:5d}"`` is six characters wide, so a
    section long enough to reach it used to be written 81 columns wide from that
    line on. Only two sections on this machine are long enough to show it —
    Ta-181's MF32 at 240 131 lines and Pu-239's at 190 445 — and both wrap
    99999 → 1, which is ``((n - 1) % 99999) + 1``.

    SEND, FEND, MEND and TEND pass their own fixed numbers through here
    unchanged: 99999 maps to itself and 0 stays 0.
    """
    if line_num > MAX_SEQUENCE_NUMBER:
        line_num = ((line_num - 1) % MAX_SEQUENCE_NUMBER) + 1
    return f"{mat:4d}{mf:2d}{mt:3d}{line_num:5d}"


_ENDF_NUMBER = re.compile(r'([-+]?\d*\.\d*)([+-]\d+)')


def parse_number(text: str) -> Union[float, int, None]:
    """
    Parse an ENDF-formatted number.
    
    ENDF uses a special format where numbers can be written in forms like:
    "1.234+5" meaning 1.234×10^5
    
    Args:
        text: The text representation of the number
        
    Returns:
        Parsed number as float or int, or None if parsing fails
    """
    text = text.strip()
    if not text:
        return None

    # Most ENDF fields omit E. Recognize that grammar before float() rather
    # than throwing a ValueError for almost every value in a LIST/TAB1 body.
    # Full matching keeps Python float syntax (including underscores, NaN,
    # infinity and explicit exponents) on its original path. One decimal
    # conversion, never mantissa * 10**exponent, preserves exact rounding.
    # A decimal point excludes integer controls; E/e excludes the explicit
    # exponent syntax used by the other fixed-width formats.
    if '.' in text and 'e' not in text and 'E' not in text:
        match = _ENDF_NUMBER.fullmatch(text)
        if match is not None:
            try:
                value = float(f"{match[1]}e{match[2]}")
            except ValueError:
                # The historical regex also matches an empty mantissa ".";
                # ".+3" has always returned None rather than raising.
                return None
            return int(value) if value.is_integer() else value
    
    try:
        # Try standard float parsing first
        value = float(text)
        # Return as int if it's a whole number
        if value.is_integer():
            return int(value)
        return value
    except ValueError:
        # Handle ENDF-specific format where "+" or "-" might be used instead of "E"
        # For example, "1.234+5" instead of "1.234E+5"
        match = _ENDF_NUMBER.search(text)
        if match:
            try:
                # Reassembled into one decimal string and converted once, NOT
                # ``mantissa * 10 ** exponent``. The multiplication rounds
                # twice -- once into the mantissa, once into the product --
                # and lands a unit in the last place away from the value the
                # digits name: ``2.427894 * 10**7`` is 24278940.000000004,
                # where ``float("2.427894e+7")`` is 24278940.0 exactly.
                # Python's own decimal-to-double conversion is correctly
                # rounded, so it gives the nearest double to what the field
                # says and nothing closer exists.
                #
                # A ulp is invisible in a printed cross section and is not
                # invisible to a fixed point: C-12's ENDF/B-VIII.1 MF3/MT5
                # writes its grid as ``24278940.0``, kika writes it back as
                # ``2.427894+7``, and the two used to decode to different
                # doubles -- which is
                # ``test_a_tape_with_mf6_comes_back_with_all_of_it[c12]``.
                value = float(f"{match.group(1)}e{match.group(2)}")
                if value.is_integer():
                    return int(value)
                return value
            except (ValueError, IndexError):
                pass

        # Fortran reads a numeric field with its blanks ignored (BLANK='NULL',
        # the default), so " 1.35462+ 7" is 1.35462e7 to NJOY: IRDFF-II's
        # master tape writes exponents that way.
        if any(ch.isspace() for ch in text):
            return parse_number("".join(text.split()))

        # If all parsing fails
        return None


def parse_record_values(line: str) -> Tuple[Optional[Union[float, int]], ...]:
    """Six data fields of a record, retaining identification-field validation.

    LIST/TAB1 bodies need positional values, not a dict with C1..C6 keys.
    Short lines and invalid ID fields keep parse_line's existing behavior.
    """
    if len(line) >= 75:
        for field in (line[66:70], line[70:72], line[72:75]):
            if field.strip():
                int(field)
    if len(line) >= 80 and line[75:80].strip():
        int(line[75:80])
    if len(line) < 66:
        return (None,) * 6
    return (parse_number(line[:11]), parse_number(line[11:22]),
            parse_number(line[22:33]), parse_number(line[33:44]),
            parse_number(line[44:55]), parse_number(line[55:66]))


def parse_line(line: str) -> Dict[str, Any]:
    """
    Parse a standard ENDF record line into its components.
    
    Args:
        line: An 80-character ENDF line
        
    Returns:
        Dictionary with parsed components
    """
    result = {}
    
    # Parse data fields (columns 1-66)
    if len(line) >= 66:
        result = {"C1": parse_number(line[:11]), "C2": parse_number(line[11:22]),
                  "C3": parse_number(line[22:33]), "C4": parse_number(line[33:44]),
                  "C5": parse_number(line[44:55]), "C6": parse_number(line[55:66])}
    
    # Parse identification fields (columns 67-80)
    if len(line) >= 75:
        result["MAT"] = int(line[66:70]) if line[66:70].strip() else None
        result["MF"] = int(line[70:72]) if line[70:72].strip() else None
        result["MT"] = int(line[72:75]) if line[72:75].strip() else None
        
    if len(line) >= 80:
        result["SEQ"] = int(line[75:80]) if line[75:80].strip() else None
    
    return result


def parse_endf_id(line: str) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """
    Parse the identification fields from an ENDF line.
    
    ENDF format specifies:
    - Columns 67-70 (0-indexed: 66-69): MAT number
    - Columns 71-72 (0-indexed: 70-71): MF number
    - Columns 73-75 (0-indexed: 72-74): MT number
    
    Args:
        line: A line from an ENDF file
        
    Returns:
        Tuple of (MAT, MF, MT) numbers
    """
    if len(line) < 75:
        return None, None, None
    
    try:
        # ENDF format has specific columns for MAT, MF, MT
        mat_str = line[66:70].strip()
        mf_str = line[70:72].strip()
        mt_str = line[72:75].strip()
        
        # Convert to integers, handling empty strings
        mat = int(mat_str) if mat_str else None
        mf = int(mf_str) if mf_str else None
        mt = int(mt_str) if mt_str else None
        
        return mat, mf, mt
    except ValueError as e:
        # This might happen if the fields contain non-numeric data
        return None, None, None


#: How tapes are decoded and encoded: one character per byte, so no column
#: moves, and the same on every platform. cp1252 because it is what kika read
#: on Windows (IRDFF-II writes an en dash as 0x96); surrogateescape carries the
#: five bytes cp1252 leaves undefined through unchanged instead of failing.
TAPE_ENCODING = "cp1252"
TAPE_ERRORS = "surrogateescape"


def parse_endf_ids(lines) -> List[Tuple[Optional[int], Optional[int], Optional[int]]]:
    """:func:`parse_endf_id` of every line, each distinct columns 67-75 parsed once.

    The lines of a section share those columns, so a tape of 300 000 lines has a
    few hundred distinct ones.
    """
    cache = {}
    out = []
    append = out.append
    none = (None, None, None)
    for line in lines:
        if len(line) < 75:
            append(none)
            continue
        key = line[66:75]
        ids = cache.get(key)
        if ids is None:
            ids = cache[key] = parse_endf_id(line)
        append(ids)
    return out


def scan_mf_numbers(lines) -> List[Optional[int]]:
    """``int(line[70:72])`` of every line of 72 columns or more, else None.

    None also where the field is not an integer.
    """
    cache = {}
    out = []
    append = out.append
    for line in lines:
        if len(line) < 72:
            append(None)
            continue
        key = line[70:72]
        if key in cache:
            append(cache[key])
            continue
        try:
            mf = int(key)
        except ValueError:
            mf = None
        cache[key] = mf
        append(mf)
    return out


# The four hot functions above, in C (kika/_records_native.c). Each C function
# decides the common case with CPython's own decimal conversions -- the same
# doubles and the same text -- and calls the Python definition above for
# anything else, so those stay the definition: kika/tests/test_records_native.py
# holds the two to the same results. Reading a tape is ~half field conversion
# and writing one ~60 % field formatting, which is what this takes away.
_python_definitions = (parse_number, parse_record_values, format_endf_fields, format_endf_number)
from kika._native import load as _load_native
_records_native = _load_native("kika._records_native", 3)
#: ``read_body_fields(lines, start, n, body_value)`` and
#: ``read_nonblank_fields(lines, start, n)`` in C, or None: the body readers of
#: kika.endf use them on a list and keep their Python loops otherwise.
#: ``format_xss_rows(values, flags)`` and ``join_float_reprs(values)`` likewise for the
#: ACE and GNDS writers (None for what they do not decide).
read_body_fields = read_nonblank_fields = format_xss_rows = join_float_reprs = None
if _records_native is not None:
    format_xss_rows = _records_native.format_xss_rows
    join_float_reprs = _records_native.join_float_reprs
    _records_native.install(*_python_definitions)
    parse_number = _records_native.parse_number
    parse_record_values = _records_native.parse_record_values
    format_endf_fields = _records_native.format_endf_fields
    format_endf_number = format_endf_number_precise = _records_native.format_endf_number
    read_body_fields = _records_native.read_body_fields
    read_nonblank_fields = _records_native.read_nonblank_fields
    _python_parse_endf_ids, _python_scan_mf_numbers = parse_endf_ids, scan_mf_numbers
    _NO_ID = (None, None, None)

    def _mf_number(line):
        try:
            return int(line[70:72])
        except ValueError:
            return None

    def parse_endf_ids(lines) -> List[Tuple[Optional[int], Optional[int], Optional[int]]]:
        if type(lines) is list:
            return _records_native.map_columns(lines, 75, 66, 75, parse_endf_id, _NO_ID)
        return _python_parse_endf_ids(lines)

    def scan_mf_numbers(lines) -> List[Optional[int]]:
        if type(lines) is list:
            return _records_native.map_columns(lines, 72, 70, 72, _mf_number, None)
        return _python_scan_mf_numbers(lines)

    parse_endf_ids.__doc__ = _python_parse_endf_ids.__doc__
    scan_mf_numbers.__doc__ = _python_scan_mf_numbers.__doc__
