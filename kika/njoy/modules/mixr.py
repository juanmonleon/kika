"""MIXR — mix cross sections of several materials into one ENDF or PENDF tape."""

from __future__ import annotations

from ._base import (
    Lines, card_number, card_required_int, number_card, number_list, parse_card_values,
    parse_quoted_string, quoted, records, resolve_mat_value,
)

_MAX_TAPES = 10
_MAX_REACTIONS = 20


def generate(p: dict) -> Lines:
    """Cards of MIXR.

    ``materials`` has one row per component: ``tape`` (its input unit), ``mat`` and
    ``weight``. NJOY takes the n-th material from the n-th tape.
    """
    rows = records(p.get("materials"), "materials", ("tape", "mat", "weight")) or [{}]
    if len(rows) > _MAX_TAPES:
        raise ValueError(f"MIXR mixes up to {_MAX_TAPES} materials, not {len(rows)}")
    mtn = number_list(p.get("mtn"), "mtn")
    if len(mtn) > _MAX_REACTIONS:
        raise ValueError(f"MIXR writes up to {_MAX_REACTIONS} reactions, not {len(mtn)}")

    pairs = [f"{resolve_mat_value(row.get('mat'))} {card_number(row, 'weight')}" for row in rows]
    return [
        "-- mix cross sections",
        "mixr",
        # Card 1: nout nin1 nin2 ...
        " ".join(str(v) for v in [card_required_int(p, "nout"), *(card_required_int(r, "tape") for r in rows)]) + " /",
        *number_card(mtn, "mtn"),                      # Card 2
        " ".join(pairs) + " /",                        # Card 3
        f"{card_number(p, 'temp', 0)} /",              # Card 4
        # Card 5: matd za awr
        f"{card_required_int(p, 'matd')} {card_number(p, 'za')} {card_number(p, 'awr')} /",
        f"{quoted(p.get('des') or 'mixed with kika', 66)}/",   # Card 6
    ]


def parse(card_lines: list[str]) -> dict:
    """Parse MIXR card lines into a parameter dict."""
    units = [int(v) for v in parse_card_values(card_lines[0])]
    pairs = parse_card_values(card_lines[2])
    c5 = parse_card_values(card_lines[4])
    return {
        "nout": units[0],
        "mtn": [int(v) for v in parse_card_values(card_lines[1])],
        "materials": [
            {"tape": tape, "mat": int(mat), "weight": float(weight)}
            for tape, mat, weight in zip(units[1:], pairs[::2], pairs[1::2])
        ],
        "temp": float(parse_card_values(card_lines[3])[0]),
        "matd": int(c5[0]),
        "za": float(c5[1]),
        "awr": float(c5[2]),
        "des": parse_quoted_string(card_lines[5]),
        "_line_map": {
            "nout": [0], "mtn": [1], "materials": [0, 2], "temp": [3], "matd": [4], "za": [4], "awr": [4], "des": [5],
        },
    }
