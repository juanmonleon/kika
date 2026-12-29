"""PLOTR — generate plot commands from ENDF/PENDF/GENDF tape data."""

from __future__ import annotations

from . import _plots
from ._base import Lines, card_int, parse_card_values


def generate(p: dict) -> Lines:
    """Cards of PLOTR: the plots come in ``plot_def`` (a ``PlotrJob``) or as the
    dicts of ``plots`` that ``parse`` returns."""
    return [
        "-- generate plot commands",
        "plotr",
        f"{card_int(p, 'nplt', 0)} {card_int(p, 'nplt0', 0)} /",
        *_plots.generate(p, from_tape=True),
    ]


def parse(card_lines: list[str]) -> dict:
    """Parse PLOTR card lines into a parameter dict."""
    c0 = parse_card_values(card_lines[0])
    lm: dict[str, list[int]] = {"nplt": [0], "nplt0": [0]}
    result: dict = {"nplt": int(c0[0]), "nplt0": int(c0[1]) if len(c0) > 1 else 0, "_line_map": lm}
    _plots.parse(card_lines, 1, result, lm, from_tape=True)
    return result
