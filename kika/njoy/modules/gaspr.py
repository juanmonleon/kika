"""GASPR — calculate gas production cross sections."""

from __future__ import annotations

from ._base import Lines, parse_card_values, card_required_int


def generate(p: dict) -> Lines:
    nendf = card_required_int(p, "nendf")
    nin = card_required_int(p, "nin")
    nout = card_required_int(p, "nout")
    return [
        "-- calculate gas production",
        "gaspr",
        f"{nendf} {nin} {nout}",
    ]


def parse(card_lines: list[str]) -> dict:
    """Parse GASPR card lines into a parameter dict."""
    vals = parse_card_values(card_lines[0])
    return {"nendf": int(vals[0]), "nin": int(vals[1]), "nout": int(vals[2]),
            "_line_map": {"nendf": [0], "nin": [0], "nout": [0]}}
