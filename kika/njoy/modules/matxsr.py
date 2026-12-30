"""MATXSR — format multigroup cross sections into a MATXS library."""

from __future__ import annotations

from ._base import (
    Lines, card_int, card_required_int, material_name, parse_card_values, parse_quoted_string, quoted,
    quoted_strings, records, resolve_mat_value, text_lines, without_strings, wrap_card,
)


def _parse_word_list(line: str) -> list[str]:
    """Split unquoted space-separated names from a card line (strip ``/``)."""
    line = line.strip()
    if line.endswith("/"):
        line = line[:-1].strip()
    return line.split()


def generate(p: dict) -> Lines:
    hsetid = text_lines(p.get("hsetid")) or ["matxs library"]
    particles = records(p.get("particles"), "particles", ("name", "ngrp")) or [{}]
    data_types = records(p.get("data_types"), "data_types", ("name", "jinp", "joutp")) or [{}]
    materials = records(p.get("materials"), "materials", ("hmat", "matno", "matgg")) or [{}]
    for row in data_types:
        for key in ("jinp", "joutp"):
            number = card_int(row, key, 1)
            if number > len(particles):
                raise ValueError(f"MATXSR: {key} {number} of data type {row.get('name')!r} is not one of the "
                                 f"{len(particles)} particle(s)")

    # Card 1: tape units with trailing zeros trimmed
    tapes = [card_required_int(p, "ngen1"), card_int(p, "ngen2", 0), card_required_int(p, "nmatx"),
             *(card_int(p, f"ngen{n}", 0) for n in range(3, 9))]
    while len(tapes) > 3 and tapes[-1] == 0:
        tapes.pop()

    lines: Lines = [
        "-- format multigroup cross sections into matxs library",
        "matxsr",
        " ".join(str(t) for t in tapes) + " /",
        f"{card_int(p, 'ivers', 0)} {quoted(p.get('huse'))}/",                          # Card 2
        f"{len(particles)} {len(data_types)} {len(hsetid)} {len(materials)} /",         # Card 3
        *(f"{quoted(line, 72)}/" for line in hsetid),                                   # Card 4
        *wrap_card(row.get("name") or "{PARTICLE}" for row in particles),               # Card 5
        *wrap_card(card_required_int(row, "ngrp") for row in particles),                # Card 6
        *wrap_card(row.get("name") or "{TYPE}" for row in data_types),                  # Card 7
        *wrap_card(card_int(row, "jinp", 1) for row in data_types),                     # Card 8
        *wrap_card(card_int(row, "joutp", 1) for row in data_types),                    # Card 9
    ]

    # Card 10: hmat matno [matgg], once per material
    for row in materials:
        matno = row.get("matno")
        parts = [row.get("hmat") or material_name(matno), resolve_mat_value(matno)]
        if card_int(row, "matgg", 0):
            parts.append(card_int(row, "matgg"))
        lines.append(" ".join(str(v) for v in parts) + " /")

    return lines


def parse(card_lines: list[str]) -> dict:
    """Parse MATXSR card lines into a parameter dict."""
    # Card 1: ngen1 ngen2 nmatx [ngen3..ngen8]
    c1 = parse_card_values(card_lines[0])
    result: dict = {
        "ngen1": int(c1[0]),
        "ngen2": int(c1[1]) if len(c1) > 1 else 0,
        "nmatx": int(c1[2]) if len(c1) > 2 else 0,
    }
    gen_keys = ["ngen3", "ngen4", "ngen5", "ngen6", "ngen7", "ngen8"]
    for i, key in enumerate(gen_keys):
        if len(c1) > 3 + i:
            result[key] = int(c1[3 + i])

    lm: dict[str, list[int]] = {
        "ngen1": [0], "ngen2": [0], "nmatx": [0],
        "ngen3": [0], "ngen4": [0], "ngen5": [0],
        "ngen6": [0], "ngen7": [0], "ngen8": [0],
    }

    idx = 1

    # Card 2: ivers 'huse'/
    c2 = parse_card_values(without_strings(card_lines[idx]))
    result["ivers"] = int(c2[0]) if c2 else 0
    result["huse"] = "".join(quoted_strings(card_lines[idx])[:1])
    lm["ivers"] = [idx]; lm["huse"] = [idx]
    idx += 1

    # Card 3: npart ntype nholl nmat
    c3 = parse_card_values(card_lines[idx])
    npart = int(c3[0])
    ntype = int(c3[1])
    nholl = int(c3[2])
    nmat = int(c3[3])
    lm["npart"] = [idx]; lm["ntype"] = [idx]; lm["nholl"] = [idx]; lm["nmat"] = [idx]
    idx += 1

    # Card 4: 'hsetid'/ — repeated nholl times
    hsetid_start = idx
    hsetid = []
    for _ in range(nholl):
        hsetid.append(parse_quoted_string(card_lines[idx]))
        idx += 1
    result["hsetid"] = hsetid
    lm["hsetid"] = list(range(hsetid_start, idx))

    # Card 5: particle names (unquoted)
    pnames_idx = idx
    pnames = _parse_word_list(card_lines[idx])
    idx += 1

    # Card 6: ngrp per particle
    ngrp_idx = idx
    ngrp_vals = parse_card_values(card_lines[idx])
    idx += 1

    particles = []
    for i in range(npart):
        particles.append({"name": pnames[i], "ngrp": int(ngrp_vals[i])})
    result["particles"] = particles
    lm["particles"] = [pnames_idx, ngrp_idx]

    # Card 7: data type names (unquoted)
    tnames_idx = idx
    tnames = _parse_word_list(card_lines[idx])
    idx += 1

    # Card 8: jinp per data type
    jinp_idx = idx
    jinp_vals = parse_card_values(card_lines[idx])
    idx += 1

    # Card 9: joutp per data type
    joutp_idx = idx
    joutp_vals = parse_card_values(card_lines[idx])
    idx += 1

    data_types = []
    for j in range(ntype):
        data_types.append({
            "name": tnames[j],
            "jinp": int(jinp_vals[j]),
            "joutp": int(joutp_vals[j]),
        })
    result["data_types"] = data_types
    lm["data_types"] = [tnames_idx, jinp_idx, joutp_idx]

    # Card 10: hmat matno [matgg] / — repeated nmat times
    mat_start = idx
    materials = []
    for _ in range(nmat):
        vals = parse_card_values(card_lines[idx])
        mat_entry: dict = {"hmat": vals[0], "matno": int(vals[1])}
        if len(vals) > 2:
            mat_entry["matgg"] = int(vals[2])
        materials.append(mat_entry)
        idx += 1
    result["materials"] = materials
    lm["materials"] = list(range(mat_start, idx))

    result["_line_map"] = lm
    return result
