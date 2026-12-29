"""GAMINR — compute multigroup photoatomic cross sections."""

from __future__ import annotations

import re

from ..._constants import SYMBOL_TO_ATOMIC_NUMBER
from ._base import (
    Lines, card_int, card_required_int, parse_card_values, parse_iprint, parse_multiline_card,
    parse_quoted_string, quoted, resolve_mat,
)
from .groupr import boundary_cards, reaction_cards


def _photoatomic_mat(p: dict) -> int | str:
    """The MAT of the element. Photoatomic data are per element, with MAT = 100 Z,
    so the name of an isotope is not its neutron MAT here."""
    name = str(p.get("matb") or "").strip()
    symbol = re.match(r"[A-Za-z]{0,2}", name).group().capitalize()
    if symbol in SYMBOL_TO_ATOMIC_NUMBER:
        return 100 * SYMBOL_TO_ATOMIC_NUMBER[symbol]
    return resolve_mat(p, "matb")


def generate(p: dict) -> Lines:
    nendf = card_required_int(p, "nendf")
    npend = card_required_int(p, "npend")
    ngam1 = p.get("ngam1", 0)
    ngam2 = card_required_int(p, "ngam2")

    matb = _photoatomic_mat(p)
    mat_str = p.get("matb") or matb

    igg = card_required_int(p, "igg")
    iwt = card_required_int(p, "iwt")
    lord = card_int(p, "lord", 0)

    # Validate unsupported iwt values
    if iwt == 1:
        raise ValueError(
            "iwt=1 (tabulated TAB1 weight function) is not supported. "
            "Use iwt=2 (constant) or iwt=3 (1/E + roll-offs)."
        )

    title = p.get("title") or f"photoatomic data for {mat_str}"

    # Card 2: matb igg iwt lord [iprint]
    iprint = parse_iprint(p.get("iprint"))

    card2_parts = [str(matb), str(igg), str(iwt), str(lord)]
    if iprint is not None:
        card2_parts.append(str(iprint))

    lines: Lines = [
        "-- compute multigroup photoatomic cross sections",
        "gaminr",
        f"{nendf} {npend} {ngam1} {ngam2}",
        " ".join(card2_parts) + " /",
        f"{quoted(title)}/",
    ]

    # Card 4: custom gamma group boundaries (only when igg=1)
    if igg == 1:
        lines.extend(boundary_cards(p, "egg", "ngg"))

    # Card 6: reaction list, or -1 for all of them
    reactions = reaction_cards(p.get("reactions"))
    lines.extend([*reactions, "0 /"] if reactions else ["-1 /"])

    # Card 7: material terminator
    lines.append("0 /")

    return lines


def parse(card_lines: list[str]) -> dict:
    """Parse GAMINR card lines into a parameter dict."""
    # Card 1: nendf npend ngam1 ngam2
    c1 = parse_card_values(card_lines[0])
    # Card 2: matb igg iwt lord [iprint]
    c2 = parse_card_values(card_lines[1])
    # Card 3: 'title'/
    title = parse_quoted_string(card_lines[2])

    igg = int(c2[1])

    result: dict = {
        "nendf": int(c1[0]),
        "npend": int(c1[1]),
        "ngam1": int(c1[2]),
        "ngam2": int(c1[3]),
        "matb": int(c2[0]),
        "igg": igg,
        "iwt": int(c2[2]),
        "lord": int(c2[3]),
        "title": title,
    }
    if len(c2) > 4:
        result["iprint"] = int(c2[4])

    lm: dict[str, list[int]] = {
        "nendf": [0], "npend": [0], "ngam1": [0], "ngam2": [0],
        "matb": [1], "igg": [1], "iwt": [1], "lord": [1], "iprint": [1],
        "title": [2],
    }

    idx = 3

    # Card 4: custom gamma group boundaries (igg=1, may span multiple lines)
    if igg == 1:
        ngg_vals = parse_card_values(card_lines[idx])
        result["ngg"] = int(ngg_vals[0])
        lm["ngg"] = [idx]
        idx += 1
        egg_vals, egg_lines = parse_multiline_card(card_lines, idx)
        result["egg"] = [float(v) for v in egg_vals]
        lm["egg"] = list(range(idx, idx + egg_lines))
        idx += egg_lines

    # Card 6: reactions (terminated by 0 / or -1 / for auto)
    reactions: list[dict] = []
    while idx < len(card_lines):
        vals = parse_card_values(card_lines[idx])
        mfd = int(vals[0])
        idx += 1
        if mfd == 0:
            # Reaction terminator — next 0 / is material terminator
            break
        if mfd == -1:
            # Auto mode — no explicit reactions
            break
        rxn: list = [mfd]
        if len(vals) > 1:
            rxn.append(int(vals[1]))
            # Check for optional quoted name
            line_stripped = card_lines[idx - 1].strip()
            if "'" in line_stripped:
                mtname = parse_quoted_string(line_stripped)
                rxn.append(mtname)
        reactions.append(dict(zip(("mfd", "mtd", "mtname"), rxn)))

    if reactions:
        result["reactions"] = reactions
    # Remaining 0 / is the material terminator — skipped
    result["_line_map"] = lm
    return result
