"""Shared helpers for NJOY module generators and parsers."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, Iterable, List

Lines = List[str]


def _get(p: dict, key: str, default=None):
    """Like dict.get but treats None values as missing (returns default)."""
    val = p.get(key)
    return val if val is not None else default

_IPRINT_MAP = {"min": 0, "max": 1, "check": 2}


def parse_iprint(value) -> int | None:
    """Convert iprint string/value to integer.

    "min" → 0, "max" → 1, "check" → 2. Returns *None* for unrecognised
    values so callers can decide on their own default.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    return int(text) if text.isdigit() else _IPRINT_MAP.get(text)


# ------------------------------------------------------------------
# Parsing utilities (used by per-module parse() functions)
# ------------------------------------------------------------------


def parse_card_values(line: str) -> list[str]:
    """Extract numeric/token data from an NJOY card line.

    In NJOY input, ``/`` terminates the data portion of a card — everything
    after the first ``/`` (outside single quotes) is treated as a comment.
    Returns the list of whitespace-separated tokens from the data portion.
    """
    line = line.strip()
    # Find the first '/' that is not inside single quotes
    in_quote = False
    for i, ch in enumerate(line):
        if ch == "'":
            in_quote = not in_quote
        elif ch == "/" and not in_quote:
            line = line[:i].strip()
            break
    return line.split()


def parse_multiline_card(card_lines: list[str], start: int) -> tuple[list[str], int]:
    """Parse a multi-line card (e.g., energy group boundaries).

    Reads from ``card_lines[start]`` onward.  Lines without a ``/`` are
    continuation lines; the first line containing ``/`` is the last line
    of the card.

    Returns ``(values, lines_consumed)`` where *values* is the combined
    list of tokens from all lines and *lines_consumed* is how many card
    lines were read.
    """
    values: list[str] = []
    consumed = 0
    for i in range(start, len(card_lines)):
        raw = card_lines[i].strip()
        has_slash = False
        # Check for '/' outside quotes
        in_quote = False
        for ch in raw:
            if ch == "'":
                in_quote = not in_quote
            elif ch == "/" and not in_quote:
                has_slash = True
                break
        values.extend(parse_card_values(card_lines[i]))
        consumed += 1
        if has_slash:
            break
    return values, consumed


def resolve_mat(p: dict, key: str = "mat") -> str | int:
    """Return MAT number or ``{MAT}`` placeholder when isotope is unset."""
    isotope = p.get(key, "")
    if is_empty(isotope) or is_placeholder(isotope) or isotope == 0:
        return "{MAT}"
    from ..isotopes import get_mat_number
    return get_mat_number(isotope)


def is_empty(value) -> bool:
    """A field nobody filled in: None, blank text, or an empty list."""
    return value is None or (isinstance(value, str) and not value.strip()) or (
        isinstance(value, (list, tuple, dict)) and len(value) == 0)


def is_placeholder(value) -> bool:
    """Text such as ``{MAT}``, which marks a field still to be filled in."""
    return isinstance(value, str) and value.strip().startswith("{")


def card_int(p: dict, key: str, default: int | None = None) -> int | None:
    """An integer field that may come as text (``"1"``); empty means *default*."""
    val = p.get(key)
    if is_empty(val):
        return default
    number = to_number(val, key)
    if number != int(number):
        raise ValueError(f"{key} must be a whole number, not {val!r}")
    return int(number)


def to_number(value, what: str = "value") -> int | float:
    """A number, or its text as Fortran writes it (``5.56-3`` has no ``E``)."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    match = re.fullmatch(r"([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)", text)
    try:
        return float(f"{match.group(1)}e{match.group(2)}" if match else re.sub("[dD]", "e", text))
    except ValueError:
        raise ValueError(f"{what}: {value!r} is not a number") from None


def fmt_number(value, what: str = "value") -> str:
    """A number for a card, with all its digits.

    Like ``fmt_float`` it writes no bare decimal (see there), but it keeps every
    digit: ``0.040375`` is ``4.0375e-2``. Placeholders pass through.
    """
    if is_placeholder(value):
        return value.strip()
    number = to_number(value, what)
    if number == int(number) and abs(number) < 1e15:
        return str(int(number))
    return format(Decimal(repr(float(number))), "e")


def card_number(p: dict, key: str, default=None) -> str:
    """A real field ready for the card. Without a value it is *default*, or the
    placeholder ``{KEY}`` when there is no default either."""
    val = p.get(key)
    if is_empty(val):
        val = default
    return "{" + key.upper() + "}" if val is None else fmt_number(val, key)


def card_required_int(p: dict, key: str) -> int | str:
    """An integer field NJOY has no default for: ``{KEY}`` when it is empty."""
    val = p.get(key)
    if is_placeholder(val):
        return val.strip()
    number = card_int(p, key)
    return "{" + key.upper() + "}" if number is None else number


def number_list(value, what: str = "value") -> list[int | float]:
    """The numbers of a list field, given as a list or as pasted text.

    Text may use spaces, commas, semicolons or line breaks, and Fortran's
    ``58*0.0`` for a repeated value.
    """
    if is_empty(value):
        return []
    if isinstance(value, (int, float)):
        return [value]
    items: Iterable[Any] = re.split(r"[\s,;]+", value.strip()) if isinstance(value, str) else value
    numbers: list[int | float] = []
    for item in items:
        if is_empty(item):
            continue
        head, star, tail = str(item).partition("*")
        if star and head.isdigit():
            numbers.extend([to_number(tail, what)] * int(head))
        else:
            numbers.append(to_number(item, what))
    return numbers


def text_lines(value) -> list[str]:
    """Lines of free text, given as a list or as one text with line breaks."""
    if value is None:
        return []
    lines = value.splitlines() if isinstance(value, str) else [str(v) for v in value]
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def text_names(value) -> list[str]:
    """Short names, given as a list or as text separated by spaces or commas."""
    if is_empty(value):
        return []
    if isinstance(value, str):
        return [v for v in re.split(r"[\s,;]+", value.strip()) if v]
    return [str(v) for v in value if not is_empty(v)]


def records(value, what: str, keys: tuple[str, ...] = ()) -> list[dict]:
    """The rows of a repeated card, as dicts. Rows with nothing filled in are left out.

    With *keys*, a row may also be a plain sequence in that order.
    """
    if is_empty(value):
        return []
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, str):
        raise ValueError(f"{what} must be a list of rows, not the text {value!r}")
    rows = []
    for row in value:
        if not isinstance(row, dict):
            if not keys or not isinstance(row, (list, tuple)):
                raise ValueError(f"{what}: {row!r} is not a row with named fields")
            row = dict(zip(keys, row))
        if any(not is_empty(v) for v in row.values()):
            rows.append(row)
    return rows


def quoted(text, width: int | None = None) -> str:
    """Text between quotes for a card, cut to the *width* NJOY keeps of it."""
    text = "" if text is None else str(text)
    return "'" + text[:width].replace("'", "''") + "'"


def wrap_card(tokens: Iterable[Any], width: int = 72) -> list[str]:
    """One card over as many lines as it takes, ended by ``/``."""
    lines = [""]
    for token in tokens:
        token = str(token)
        if lines[-1] and len(lines[-1]) + 1 + len(token) > width:
            lines.append("")
        lines[-1] = f"{lines[-1]} {token}" if lines[-1] else token
    lines[-1] = (lines[-1] + " /").strip()
    return lines


def number_card(value, what: str) -> list[str]:
    """The card of a list of numbers; ``{WHAT} /`` while there is none."""
    numbers = number_list(value, what)
    if not numbers:
        return ["{" + what.upper() + "} /"]
    return wrap_card(fmt_number(v, what) for v in numbers)


def resolve_mat_value(value) -> int | str:
    """``resolve_mat`` for a value that is not in a parameter dict."""
    return resolve_mat({"mat": value}, "mat")


def card_option(value, names: tuple[str, ...]) -> int:
    """The number of an option given by its name, or already as its number (which is
    what a parser returns). Without a value it is the first one."""
    if is_empty(value):
        return 0
    if value in names:
        return names.index(value)
    return int(to_number(value, "option"))


def resolve_temp(p: dict, key: str = "temp") -> str:
    """Return temperature string or ``{TEMP}`` placeholder when unset."""
    val = p.get(key, "")
    if val is None or str(val).strip() == "":
        return "{TEMP}"
    return str(val)


def resolve_temps(p: dict, key: str = "temperatures") -> tuple[list[str], int]:
    """Return (list of temp strings, count) with ``{TEMP}`` fallback.

    When the temperature value is empty or missing, returns ``(["{TEMP}"], 1)``
    so the card still renders with a placeholder.
    """
    temps = value_texts(p.get(key)) or ["{TEMP}"]
    return (temps, len(temps))


def value_texts(value) -> list[str]:
    """The values of a list field as text: what the user typed, or a list that a
    parser returned, whose ``300.0`` is ``300``."""
    if isinstance(value, (int, float)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return text_names(value)
    return [str(int(v)) if isinstance(v, float) and v == int(v) else str(v) for v in value]


def fmt_float(v) -> str:
    """Format a numeric value for Fortran list-directed I/O.

    Uses scientific notation for non-integer, non-zero values to avoid
    locale-dependent decimal point parsing.  On systems where the locale
    uses ',' as the decimal separator, bare decimals like ``0.001`` are
    silently mis-read as ``0`` by gfortran's list-directed read.
    Scientific notation (``1.0000e-03``) is parsed correctly regardless
    of locale because the ``e`` marker makes the intent unambiguous.
    """
    if isinstance(v, str) and v.startswith("{"):
        return v  # placeholder — pass through
    f = float(v)
    if f == 0.0:
        return "0"
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return _scientific(f)


def _scientific(f: float) -> str:
    """Four decimals, or all of them when four would change the number."""
    text = f"{f:.4e}"
    return text if float(text) == f else format(Decimal(repr(f)), "e")


def _fmt_value(v: str) -> str:
    """Normalize a numeric string to scientific notation, keeping its value."""
    try:
        return _scientific(float(v))
    except (ValueError, TypeError):
        return v


def format_multiline_card(values: list[str], cols: int = 5) -> list[str]:
    """Format a list of values into multiple NJOY card lines.

    Each value is written in scientific notation, with four decimals or as many
    as it has.
    Writes *cols* values per line. The final line is terminated with ``/``.

    Returns a list of strings (one per output line).
    """
    formatted = [_fmt_value(v) for v in values]
    result: list[str] = []
    for i in range(0, len(formatted), cols):
        chunk = formatted[i : i + cols]
        line = " ".join(chunk)
        if i + cols >= len(formatted):
            line += " /"
        result.append(line)
    return result


def quoted_strings(line: str) -> list[str]:
    """Every text of a card written between ``'`` or ``*`` delimiters.

    Decks from the NJOY99 days use ``*``; NJOY2016 reads the asterisks as part
    of the text, so kika writes quotes.
    """
    return [(a or b).replace("''", "'") if (a or b) else ""
            for a, b in re.findall(r"'((?:[^']|'')*)'|\*([^*]*)\*", line)]


def without_strings(line: str) -> str:
    """The card without its quoted texts, to read the numbers around them."""
    return re.sub(r"'(?:[^']|'')*'|\*[^*]*\*", " ", line)


def parse_quoted_string(line: str) -> str:
    """Extract text between single quotes from a ``'label'/`` card."""
    texts = quoted_strings(line)
    if not texts:
        raise ValueError(f"no quoted text in the card {line.strip()!r}")
    return texts[0]


def material_name(isotope) -> str:
    """The name a library gives a material when the user has not written one."""
    if is_empty(isotope) or is_placeholder(isotope):
        return "{NAME}"
    text = str(isotope).strip()
    return f"mat{text}" if text.lstrip("-").isdigit() else text
