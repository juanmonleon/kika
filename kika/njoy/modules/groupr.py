"""GROUPR — compute multigroup cross sections and scattering matrices."""

from __future__ import annotations

from ._base import (
    Lines, card_int, card_number, card_required_int, fmt_number, format_multiline_card, number_list,
    parse_card_values, parse_iprint, parse_multiline_card, parse_quoted_string, quoted, records, resolve_mat,
    resolve_temps,
)


def generate(p: dict) -> Lines:
    nendf = card_required_int(p, "nendf")
    npend = card_required_int(p, "npend")
    ngout1 = p.get("ngout1", 0)
    ngout2 = card_required_int(p, "ngout2")

    matb = resolve_mat(p, "matb")

    ign = card_int(p, "ign", 0) or card_required_int(p, "ign")
    igg = card_int(p, "igg", 0)
    iwt = card_int(p, "iwt")
    lord = card_int(p, "lord", 0)

    if iwt is None:
        raise ValueError("GROUPR needs a weight function (iwt)")

    # Validate unsupported iwt values
    if iwt == 0:
        raise ValueError(
            "iwt=0 (read flux from input tape) is not supported."
        )
    if iwt < 0:
        raise ValueError(
            "iwt<0 (flux calculator) is not supported."
        )
    if iwt == 1:
        raise ValueError(
            "iwt=1 (tabulated TAB1 weight function) is not supported. "
            "Use iwt=2..12 for predefined/analytic weight functions."
        )

    # Temperatures and sigma-zero values
    temps, ntemp = resolve_temps(p, "temperatures")

    sigz_values = [fmt_number(v) for v in number_list(p.get("sigz"), "sigz") or [1e10]]
    nsigz = len(sigz_values)

    mat_label = p.get("matb", "") or "{ISOTOPE}"
    title = p.get("title") or f"multigroup data for {mat_label}"

    # Card 2: matb ign igg iwt lord ntemp nsigz [iprint] [ismooth]
    iprint = parse_iprint(p.get("iprint"))
    ismooth = p.get("ismooth")

    card2_parts = [str(matb), str(ign), str(igg), str(iwt),
                   str(lord), str(ntemp), str(nsigz)]
    if ismooth is not None:
        card2_parts.append(str(iprint if iprint is not None else 1))
        card2_parts.append(str(ismooth))
    elif iprint is not None:
        card2_parts.append(str(iprint))

    lines: Lines = [
        "-- compute multigroup cross sections",
        "groupr",
        f"{nendf} {npend} {ngout1} {ngout2}",
        " ".join(card2_parts) + " /",
        f"{quoted(title)}/",
    ]

    # Card 4: temperatures
    lines.append(" ".join(temps) + " /")

    # Card 5: sigma-zero values
    lines.append(" ".join(sigz_values) + " /")

    # Card 6a/6b: custom neutron group boundaries (only when ign=1)
    if ign == 1:
        lines.extend(boundary_cards(p, "egn", "ngn"))

    # Card 7a/7b: custom photon group boundaries (only when igg=1)
    if igg == 1:
        lines.extend(boundary_cards(p, "egg", "ngg"))

    # Card 8c: analytic flux params (only when |iwt|=4)
    if abs(iwt) == 4:
        lines.append(" ".join(card_number(p, key) for key in ("eb", "tb", "ec", "tc")) + " /")

    # Card 9: reaction list — repeated for each temperature.
    # GROUPR reads reaction cards inside its temperature loop
    # (do itemp=1,ntemp), so we must output one set per temperature.
    reactions = reaction_cards(p.get("reactions")) or ["3 /"]
    for _ in range(ntemp):
        lines.extend([*reactions, "0 /"])

    # Card 10: material terminator
    lines.append("0 /")

    return lines


def boundary_cards(p: dict, key: str, count_key: str) -> Lines:
    """The two cards of a custom group structure: how many groups, and their limits."""
    limits = number_list(p.get(key), key)
    if not limits:
        return ["{" + count_key.upper() + "} /", "{" + key.upper() + "} /"]
    return [f"{len(limits) - 1} /", *format_multiline_card([str(v) for v in limits])]


def reaction_cards(reactions) -> Lines:
    """One card ``mfd [mtd ['mtname']]`` per reaction."""
    lines: Lines = []
    for row in records(reactions, "reactions", ("mfd", "mtd", "mtname")):
        card = str(card_required_int(row, "mfd"))
        if card_int(row, "mtd", 0):
            card += f" {card_int(row, 'mtd')}"
            if row.get("mtname"):
                card += f" {quoted(row['mtname'])}"
        lines.append(card + " /")
    return lines


def parse(card_lines: list[str]) -> dict:
    """Parse GROUPR card lines into a parameter dict."""
    # Card 1: nendf npend ngout1 ngout2
    c1 = parse_card_values(card_lines[0])
    # Card 2: matb ign igg iwt lord ntemp nsigz [iprint] [ismooth]
    c2 = parse_card_values(card_lines[1])
    # Card 3: 'title'/
    title = parse_quoted_string(card_lines[2])

    ign = int(c2[1])
    igg = int(c2[2])
    iwt = int(c2[3])
    ntemp = int(c2[5])
    nsigz = int(c2[6])

    result: dict = {
        "nendf": int(c1[0]),
        "npend": int(c1[1]),
        "ngout1": int(c1[2]),
        "ngout2": int(c1[3]),
        "matb": int(c2[0]),
        "ign": ign,
        "igg": igg,
        "iwt": iwt,
        "lord": int(c2[4]),
        "ntemp": ntemp,
        "nsigz": nsigz,
        "title": title,
    }
    if len(c2) > 7:
        result["iprint"] = int(c2[7])
    if len(c2) > 8:
        result["ismooth"] = int(c2[8])

    lm: dict[str, list[int]] = {
        "nendf": [0], "npend": [0], "ngout1": [0], "ngout2": [0],
        "matb": [1], "ign": [1], "igg": [1], "iwt": [1], "lord": [1],
        "ntemp": [1], "nsigz": [1], "iprint": [1], "ismooth": [1],
        "title": [2],
    }

    idx = 3
    # Card 4: temperatures (may span multiple lines)
    temp_vals, temp_lines = parse_multiline_card(card_lines, idx)
    result["temperatures"] = [float(v) for v in temp_vals]
    lm["temperatures"] = list(range(idx, idx + temp_lines))
    idx += temp_lines
    # Card 5: sigma-zero values (may span multiple lines)
    sigz_vals, sigz_lines = parse_multiline_card(card_lines, idx)
    result["sigz"] = [float(v) for v in sigz_vals]
    lm["sigz"] = list(range(idx, idx + sigz_lines))
    idx += sigz_lines

    # Card 6a/6b: custom neutron group boundaries (ign=1, may span multiple lines)
    if ign == 1:
        ngn_vals = parse_card_values(card_lines[idx])
        result["ngn"] = int(ngn_vals[0])
        lm["ngn"] = [idx]
        idx += 1
        egn_vals, egn_lines = parse_multiline_card(card_lines, idx)
        result["egn"] = [float(v) for v in egn_vals]
        lm["egn"] = list(range(idx, idx + egn_lines))
        idx += egn_lines

    # Card 7a/7b: custom photon group boundaries (igg=1, may span multiple lines)
    if igg == 1:
        ngg_vals = parse_card_values(card_lines[idx])
        result["ngg"] = int(ngg_vals[0])
        lm["ngg"] = [idx]
        idx += 1
        egg_vals, egg_lines = parse_multiline_card(card_lines, idx)
        result["egg"] = [float(v) for v in egg_vals]
        lm["egg"] = list(range(idx, idx + egg_lines))
        idx += egg_lines

    # Card 8c: analytic flux params (|iwt|=4)
    if abs(iwt) == 4:
        c8 = parse_card_values(card_lines[idx])
        result["eb"] = float(c8[0])
        result["tb"] = float(c8[1])
        result["ec"] = float(c8[2])
        result["tc"] = float(c8[3])
        lm["eb"] = [idx]; lm["tb"] = [idx]; lm["ec"] = [idx]; lm["tc"] = [idx]
        idx += 1

    # Card 9: reactions (terminated by 0 /)
    reactions: list[dict] = []
    while idx < len(card_lines):
        vals = parse_card_values(card_lines[idx])
        idx += 1
        if int(vals[0]) == 0:
            # Check if this is the reaction terminator or material terminator
            # First 0 / terminates reactions, second terminates materials
            break
        mfd = int(vals[0])
        mtd = int(vals[1]) if len(vals) > 1 else 0
        rxn: list = [mfd, mtd]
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
