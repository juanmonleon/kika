"""DTFR — prepare DTF-IV transport tables from GROUPR output."""

from __future__ import annotations

from ._base import (
    Lines, card_int, card_number, card_required_int, is_empty, material_name, parse_card_values, parse_iprint,
    quoted, quoted_strings, records, resolve_mat_value, text_names, without_strings, wrap_card,
)


def generate(p: dict) -> Lines:
    iedit = card_int(p, "iedit", 0)
    nlmax = card_required_int(p, "nlmax")
    ng = card_required_int(p, "ng")

    lines: Lines = [
        "-- prepare DTF transport tables",
        "dtfr",
        # Card 1: nin nout npend nplot
        f"{card_required_int(p, 'nin')} {card_required_int(p, 'nout')} {card_int(p, 'npend', 0)} {card_int(p, 'nplot', 0)}",
        # Card 2: iprint ifilm iedit
        f"{parse_iprint(p.get('iprint')) or 0} {card_int(p, 'ifilm', 0)} {iedit} /",
    ]

    if iedit == 0:
        # Card 3: nlmax ng iptotl ipingp itabl ned ntherm
        names = text_names(p.get("edit_names"))
        edits = records(p.get("edits"), "edits", ("jpos", "mt", "mult"))
        # The edits go in the positions before absorption, nu*fission and total.
        iptotl = card_int(p, "iptotl", len(names) + 3)
        if len(names) != iptotl - 3:
            raise ValueError(
                f"DTFR: the total in position {iptotl} (iptotl) needs {iptotl - 3} edit name(s), "
                f"one per position before the last three, and there are {len(names)}"
            )
        ipingp = card_int(p, "ipingp", iptotl + 1)
        # The table ends at the last downscatter position, ng - 1 after the in-group one.
        itabl = card_int(p, "itabl", "{ITABL}" if isinstance(ng, str) else ipingp + ng - 1)
        ntherm = card_int(p, "ntherm", 0)
        lines.append(f"{nlmax} {ng} {iptotl} {ipingp} {itabl} {len(edits)} {ntherm} /")

        # Card 3a: mti mtc nlc
        if ntherm > 0:
            lines.append(f"{card_required_int(p, 'mti')} {card_int(p, 'mtc', 0)} {card_int(p, 'nlc', 0)} /")
        # Card 4: the names of the edits, six characters each
        if names:
            lines.append(" ".join(quoted(n, 6) for n in names) + " /")
        # Card 5: jpos mt mult of every edit. It is a single card: a "/" after the
        # first edit would end it.
        if edits:
            lines.extend(wrap_card(v for edit in edits for v in (
                card_required_int(edit, "jpos"), card_required_int(edit, "mt"), card_int(edit, "mult", 1))))
    else:
        # Card 6 (iedit=1, CLAW): nlmax ng
        lines.append(f"{nlmax} {ng} /")

    # Card 7: nptabl ngp (gamma tables)
    lines.append(f"{card_int(p, 'nptabl', 0)} {card_int(p, 'ngp', 0)} /")

    # Card 8: hisnam mat jsigz dtemp, ended by an empty card
    for row in records(p.get("materials"), "materials") or [{"dtemp": "{TEMP}"}]:
        isotope = row["mat"] if is_empty(row.get("isotope")) and "mat" in row else row.get("isotope")
        lines.append(f"{quoted(row.get('name') or material_name(isotope), 6)} {resolve_mat_value(isotope)} "
                     f"{card_int(row, 'jsigz', 1)} {card_number(row, 'dtemp', 293.6)} /")
    lines.append("/")

    return lines


def parse(card_lines: list[str]) -> dict:
    """Parse DTFR card lines into a parameter dict."""
    # Card 1: nin nout npend nplot
    c1 = parse_card_values(card_lines[0])
    # Card 2: iprint ifilm iedit
    c2 = parse_card_values(card_lines[1])

    iedit = int(c2[2]) if len(c2) > 2 else 0

    result: dict = {
        "nin": int(c1[0]),
        "nout": int(c1[1]),
        "npend": int(c1[2]) if len(c1) > 2 else 0,
        "nplot": int(c1[3]) if len(c1) > 3 else 0,
        "iprint": int(c2[0]) if len(c2) > 0 else 0,
        "ifilm": int(c2[1]) if len(c2) > 1 else 0,
        "iedit": iedit,
    }

    lm: dict[str, list[int]] = {
        "nin": [0], "nout": [0], "npend": [0], "nplot": [0],
        "iprint": [1], "ifilm": [1], "iedit": [1],
    }

    idx = 2

    if iedit == 0:
        # Card 3: nlmax ng iptotl ipingp itabl ned ntherm
        c3 = parse_card_values(card_lines[idx])
        lm["nlmax"] = [idx]; lm["ng"] = [idx]; lm["iptotl"] = [idx]
        lm["ipingp"] = [idx]; lm["itabl"] = [idx]; lm["ntherm"] = [idx]
        idx += 1
        nlmax = int(c3[0])
        ng = int(c3[1])
        iptotl = int(c3[2])
        ipingp = int(c3[3]) if len(c3) > 3 else 0
        itabl = int(c3[4]) if len(c3) > 4 else 0
        ned = int(c3[5]) if len(c3) > 5 else 0
        ntherm = int(c3[6]) if len(c3) > 6 else 0

        result.update({
            "nlmax": nlmax,
            "ng": ng,
            "iptotl": iptotl,
            "ipingp": ipingp,
            "itabl": itabl,
            "ntherm": ntherm,
        })

        # Card 3a (if ntherm > 0): mti mtc nlc
        if ntherm > 0:
            c3a = parse_card_values(card_lines[idx])
            lm["mti"] = [idx]; lm["mtc"] = [idx]; lm["nlc"] = [idx]
            idx += 1
            result["mti"] = int(c3a[0])
            result["mtc"] = int(c3a[1]) if len(c3a) > 1 else 0
            result["nlc"] = int(c3a[2]) if len(c3a) > 2 else 0

        # Card 4: iptotl-3 edit names
        num_names = iptotl - 3
        if num_names > 0:
            result["edit_names"] = quoted_strings(card_lines[idx])
            lm["edit_names"] = [idx]
            idx += 1

        # Card 5: ned triplets of jpos mt mult, on as many lines as they take
        edits_start = idx
        numbers: list[int] = []
        while len(numbers) < 3 * ned and idx < len(card_lines):
            numbers.extend(int(v) for v in parse_card_values(card_lines[idx]))
            idx += 1
        edits = [dict(zip(("jpos", "mt", "mult"), numbers[i:i + 3])) for i in range(0, 3 * ned, 3)]
        if edits:
            result["edits"] = edits
            lm["edits"] = list(range(edits_start, idx))
    else:
        # Card 6 (iedit=1, CLAW): nlmax ng
        c6 = parse_card_values(card_lines[idx])
        lm["nlmax"] = [idx]; lm["ng"] = [idx]
        idx += 1
        result["nlmax"] = int(c6[0])
        result["ng"] = int(c6[1])

    # Card 7: nptabl ngp
    c7 = parse_card_values(card_lines[idx])
    lm["nptabl"] = [idx]; lm["ngp"] = [idx]
    idx += 1
    result["nptabl"] = int(c7[0])
    result["ngp"] = int(c7[1]) if len(c7) > 1 else 0

    # Card 8: materials (terminated by bare /)
    mat_start = idx
    materials: list[dict] = []
    while idx < len(card_lines):
        line = card_lines[idx].strip()
        idx += 1
        # Bare / terminates material list
        if line == "/":
            break
        # hisnam mat jsigz dtemp
        names = quoted_strings(line)
        vals = parse_card_values(without_strings(line))
        mat_entry: dict = {"name": names[0].strip() if names else ""}
        if len(vals) > 0:
            mat_entry["mat"] = int(vals[0])
        if len(vals) > 1:
            mat_entry["jsigz"] = int(vals[1])
        if len(vals) > 2:
            mat_entry["dtemp"] = float(vals[2])
        materials.append(mat_entry)

    if materials:
        result["materials"] = materials
        lm["materials"] = list(range(mat_start, idx - 1))  # exclude bare /

    result["_line_map"] = lm
    return result
