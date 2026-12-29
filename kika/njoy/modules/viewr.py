"""VIEWR — produce publication-quality plots."""

from __future__ import annotations

import warnings

from . import _plots
from ._base import Lines, is_empty, parse_card_values

_STANDARD_INPUT = 5


def generate(p: dict) -> Lines:
    """Cards of VIEWR. With plots of its own (``plot_def``, a ``ViewrPlot``, or the
    dicts of ``plots``) it is told to read them from the deck; without them, from
    ``infile``. NJOY 2016 rewinds that unit first, and cannot when it is the deck."""
    plots = _plots.generate(p, from_tape=False)
    if plots:
        warnings.warn("NJOY 2016 cannot read the plots of VIEWR from the deck; write them with PLOTR", stacklevel=2)
    infile = _STANDARD_INPUT if plots else p.get("infile")
    nps = p.get("nps")
    return [
        "-- produce plots",
        "viewr",
        f"{'{INFILE}' if is_empty(infile) else infile} {'{NPS}' if is_empty(nps) else nps} /",
        *plots,
    ]


def parse(card_lines: list[str]) -> dict:
    """Parse VIEWR card lines into a parameter dict."""
    c0 = parse_card_values(card_lines[0])
    lm: dict[str, list[int]] = {"infile": [0], "nps": [0]}
    result: dict = {"infile": int(c0[0]), "nps": int(c0[1]), "_line_map": lm}
    if result["infile"] == _STANDARD_INPUT:
        _plots.parse(card_lines, 1, result, lm, from_tape=False)
    return result
