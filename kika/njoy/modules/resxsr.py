"""RESXSR — generate resonance cross section files (RESXS format)."""

from __future__ import annotations

from ._base import (
    Lines, card_int, card_number, card_required_int, is_empty, material_name, parse_card_values,
    parse_quoted_string, quoted, records, resolve_mat_value, text_lines,
)


def generate(p: dict) -> Lines:
    materials = records(p.get("materials"), "materials", ("name", "mat", "unit")) or [{}]
    comments = text_lines(p.get("comments"))
    lines: Lines = [
        "-- generate resonance cross section file",
        "resxsr",
        # Card 1: nout
        f"{card_required_int(p, 'nout')} /",
        # Card 2: nmat maxt nholl efirst elast eps
        f"{len(materials)} {card_int(p, 'maxt', 1)} {len(comments)} {card_number(p, 'efirst', 4.0)} "
        f"{card_number(p, 'elast', 500.0)} {card_number(p, 'eps', 0.001)} /",
        # Card 3: 'huse' ivers
        f"{quoted(p.get('huse') or 'NJOY')} {card_int(p, 'ivers', 0)} /",
        # Card 4: comments
        *(f"{quoted(comment, 72)}/" for comment in comments),
    ]
    # Card 5: hmat mat unit, once per material
    for row in materials:
        mat = row.get("name") if is_empty(row.get("mat")) else row["mat"]
        name = row.get("name") or material_name(mat)
        lines.append(f"{quoted(name, 8)} {resolve_mat_value(mat)} {card_required_int(row, 'unit')} /")
    return lines


def parse(card_lines: list[str]) -> dict:
    """Parse RESXSR card lines into a parameter dict."""
    # Card 1: nout
    c1 = parse_card_values(card_lines[0])
    nout = int(c1[0])

    # Card 2: nmat maxt nholl efirst elast eps
    c2 = parse_card_values(card_lines[1])
    nmat = int(c2[0])
    maxt = int(c2[1])
    nholl = int(c2[2])
    efirst = float(c2[3])
    elast = float(c2[4])
    eps = float(c2[5])

    # Card 3: 'huse' ivers
    huse = parse_quoted_string(card_lines[2])
    c3_rest = parse_card_values(card_lines[2].split("'")[-1])
    ivers = int(c3_rest[0]) if c3_rest else 0

    idx = 3

    # Card 4: hollerith comments (nholl times)
    comments: list[str] = []
    for _ in range(nholl):
        comments.append(parse_quoted_string(card_lines[idx]))
        idx += 1

    # Card 5: materials (nmat times)
    materials: list[dict] = []
    for _ in range(nmat):
        name = parse_quoted_string(card_lines[idx])
        rest = parse_card_values(card_lines[idx].split("'")[-1])
        mat = int(rest[0])
        unit = int(rest[1]) if len(rest) > 1 else 0
        materials.append({"name": name, "mat": mat, "unit": unit})
        idx += 1

    lm: dict[str, list[int]] = {
        "nout": [0],
        "nmat": [1], "maxt": [1], "nholl": [1], "efirst": [1], "elast": [1], "eps": [1],
        "huse": [2], "ivers": [2],
        "comments": list(range(3, 3 + nholl)),
        "materials": list(range(3 + nholl, 3 + nholl + nmat)),
    }

    return {
        "nout": nout,
        "nmat": nmat,
        "maxt": maxt,
        "nholl": nholl,
        "efirst": efirst,
        "elast": elast,
        "eps": eps,
        "huse": huse,
        "ivers": ivers,
        "comments": comments,
        "materials": materials,
        "_line_map": lm,
    }
