"""POWR — format multigroup data for EPRI-CELL and EPRI-CPM codes."""

from __future__ import annotations

from ._base import (
    Lines, card_int, card_number, card_required_int, fmt_number, material_name, number_card, number_list,
    parse_card_values, parse_iprint, parse_multiline_card, quoted, quoted_strings, records, resolve_mat_value,
    wrap_card,
)

_CARD5_THERMAL = ("xi", "alpha", "mubar", "nu", "kf", "kc", "lambda", "sigma_s")


def generate(p: dict) -> Lines:
    lib = card_int(p, "lib", 1)
    lines: Lines = [
        "-- format data for EPRI codes",
        "powr",
        f"{card_required_int(p, 'ngendf')} {card_required_int(p, 'nout')}",                                        # Card 1
        f"{lib} {parse_iprint(p.get('iprint')) or 0} {card_int(p, 'iclaps', 0)} /",          # Card 2
    ]
    if lib == 1:
        lines.extend(_fast_cards(p))
    elif lib == 2:
        lines.extend(_thermal_cards(p))
    elif lib == 3:
        lines.extend(_cpm_cards(p))
    else:
        raise ValueError(f"POWR lib={lib} is not valid (expected 1, 2, or 3)")
    return lines


def _material(row: dict, key: str = "matd") -> int | str:
    mat = resolve_mat_value(row.get(key))
    if isinstance(mat, int) and mat < 0:
        raise ValueError("POWR: NJOY 2016 ends the module at a negative MAT, so absorption-only materials "
                         "cannot be written")
    return mat


def _fast_cards(p: dict) -> Lines:
    lines: Lines = []
    for row in records(p.get("materials"), "materials") or [{}]:
        # Card 3: matd rtemp iff nsgz izref
        lines.append(f"{_material(row)} {card_number(row, 'rtemp', 300)} {card_int(row, 'iff', 1)} "
                     f"{card_int(row, 'nsgz', 0)} {card_int(row, 'izref', 1)} /")
        lines.append(f"{quoted(row.get('word') or material_name(row.get('matd')), 16)}/")    # Card 4
        lines.append(f"{quoted(row.get('fsn') or ' ', 40)}/")                                # Card 5
    return [*lines, "0 /"]


def _thermal_cards(p: dict) -> Lines:
    lines: Lines = []
    for row in records(p.get("materials"), "materials") or [{}]:
        # Card 3: matd idtemp 'name'
        lines.append(f"{_material(row)} {card_int(row, 'idtemp', 300)} "
                     f"{quoted(row.get('name') or material_name(row.get('matd')), 10)}/")
        # Card 4: itrc mti mtc
        lines.append(f"{card_int(row, 'itrc', 0)} {card_int(row, 'mti', 0)} {card_int(row, 'mtc', 0)} /")
        # Card 5: xi alpha mubar nu kappa-fission kappa-capture lambda sigma-s
        lines.append(" ".join(card_number(row, key, 0) for key in _CARD5_THERMAL) + " /")
    return [*lines, "0 /"]


def _cpm_cards(p: dict) -> Lines:
    """Cards of the CPM library: the nuclides, then the burnup, then the lambdas."""
    iopt = card_int(p, "iopt", 0)
    if5 = card_int(p, "if5", 0)
    nuclides = records(p.get("nuclides"), "nuclides") or [{}]
    mats = p.get("mat_list") or [row.get("mat") for row in nuclides]
    if isinstance(mats, str):
        mats = mats.split()
    newmat = len(mats) if iopt == 0 else card_int(p, "newmat", len(nuclides))
    if len(nuclides) != newmat:
        raise ValueError(f"POWR: {newmat} material(s) and {len(nuclides)} nuclide row(s)")

    # Card 3: nlib idat newmat iopt mode if5 if4
    lines: Lines = [f"{card_int(p, 'nlib', 1)} {card_int(p, 'idat', 0)} {newmat} {iopt} "
                    f"{card_int(p, 'mode', 0)} {if5} {card_int(p, 'if4', 1)} /"]
    # Card 4: the MAT numbers
    if iopt == 0:
        lines.extend(wrap_card(_material({"mat": mat}, "mat") for mat in mats))

    # Card 5, once per nuclide
    for row in nuclides:
        nina = card_int(row, "nina", 0)
        if nina in (2, 3):
            raise ValueError(f"POWR: nina={nina}, cross sections given in the deck, is not supported")
        lines.append(
            f"{nina} {card_int(row, 'ntemp', 0)} {card_int(row, 'nsigz', 0)} {card_number(row, 'sgref', 1e10)} "
            f"{card_int(row, 'ires', 0)} {card_number(row, 'sigp', 0)} {card_int(row, 'mti', 0)} "
            f"{card_int(row, 'mtc', 0)} {card_int(row, 'ip1opt', 0)} {card_int(row, 'inorf', 0)} "
            f"{card_int(row, 'pos', 0)} {card_int(row, 'posr', 0)} /"
        )

    if if5 > 0:
        lines.extend(_cpm_burnup_cards(p, if5))

    # Card 10: the Goldstein lambdas of each nuclide with resonance data
    for row in nuclides:
        if card_int(row, "nina", 0) == 0:
            lambdas = number_list(row.get("lambdas"), "lambdas") or [0] * 13
            lines.extend(wrap_card(fmt_number(v) for v in lambdas))
    return lines


def _cpm_burnup_cards(p: dict, if5: int) -> Lines:
    """Cards 6 to 9, from the rows of ``burnup_nuclides`` or, as they are, from the
    lines of ``burnup_data``."""
    given = p.get("burnup_data")
    if given:
        return [str(line).rstrip(" /") + " /" for line in given]
    fissionable = number_list(p.get("fissionable"), "fissionable")
    rows = records(p.get("burnup_nuclides"), "burnup_nuclides") or [{}]
    lines: Lines = [f"{len(rows)} {len(fissionable) or '{NFIS}'} /"]             # Card 6: ntis nfis
    lines.extend(number_card(fissionable, "ident"))                              # Card 7
    for row in rows:                                                             # Card 8: ident decay yields
        yields = number_list(row.get("yields"), "yields")
        if len(yields) > len(fissionable):
            raise ValueError(f"POWR: {len(yields)} yields for {len(fissionable)} fissionable nuclide(s)")
        lines.extend(wrap_card([card_required_int(row, "ident"), card_number(row, "decay", 0),
                                *(fmt_number(v) for v in yields)]))
    if if5 == 2:                                                                 # Card 9: aw indfis ntemp
        lines.extend(f"{card_number(row, 'aw')} {card_int(row, 'indfis', 0)} {card_int(row, 'ntemp', 1)} /"
                     for row in rows)
    return lines


# ------------------------------------------------------------------
# Parser
# ------------------------------------------------------------------

def parse(card_lines: list[str]) -> dict:
    """Parse POWR card lines into a parameter dict."""
    # Card 1: ngendf nout
    c1 = parse_card_values(card_lines[0])
    # Card 2: lib iprint iclaps
    c2 = parse_card_values(card_lines[1])

    lib = int(c2[0])
    result: dict = {
        "ngendf": int(c1[0]),
        "nout": int(c1[1]),
        "lib": lib,
        "iprint": int(c2[1]) if len(c2) > 1 else 0,
        "iclaps": int(c2[2]) if len(c2) > 2 else 0,
    }

    lm: dict[str, list[int]] = {
        "ngendf": [0], "nout": [0],
        "lib": [1], "iprint": [1], "iclaps": [1],
    }

    if lib == 1:
        _parse_fast(result, card_lines, 2, lm)
    elif lib == 2:
        _parse_thermal(result, card_lines, 2, lm)
    elif lib == 3:
        _parse_cpm(result, card_lines, 2, lm)

    result["_line_map"] = lm
    return result


def _parse_fast(result: dict, card_lines: list[str], offset: int, lm: dict[str, list[int]]) -> None:
    """Parse lib=1 (fast) material cards."""
    materials: list[dict] = []
    mat_start = offset
    idx = offset
    while idx < len(card_lines):
        c = parse_card_values(card_lines[idx])
        matd = int(c[0])
        if matd == 0:
            break
        mat: dict = {"matd": matd}
        if len(c) > 1:
            mat["rtemp"] = float(c[1])
        if len(c) > 2:
            mat["iff"] = int(c[2])
        if len(c) > 3:
            mat["nsgz"] = int(c[3])
        if len(c) > 4:
            mat["izref"] = int(c[4])
        idx += 1

        if matd > 0:
            # Card 4: *word*/
            mat["word"] = "".join(quoted_strings(card_lines[idx])[:1]).strip()
            idx += 1
            # Card 5: *fsn*/
            mat["fsn"] = "".join(quoted_strings(card_lines[idx])[:1]).strip()
            idx += 1

        materials.append(mat)

    result["materials"] = materials
    lm["materials"] = list(range(mat_start, idx))


def _parse_thermal(result: dict, card_lines: list[str], offset: int, lm: dict[str, list[int]]) -> None:
    """Parse lib=2 (thermal) material cards."""
    materials: list[dict] = []
    mat_start = offset
    idx = offset
    while idx < len(card_lines):
        line = card_lines[idx]
        # Check for terminator before parsing
        c = parse_card_values(line)
        if int(c[0]) == 0:
            break

        # Card 3 contains matd [idtemp] *name*/
        mat: dict = {"matd": int(c[0])}
        matd = int(c[0])

        # Parse idtemp from numeric values before the star-delimited string
        if len(c) > 1 and not c[1].startswith(("*", "'")):
            mat["idtemp"] = int(c[1])

        # Extract the star-delimited name
        mat["name"] = "".join(quoted_strings(line)[:1]).strip()
        idx += 1

        if matd > 0:
            # Card 4: itrc mti mtc
            c4 = parse_card_values(card_lines[idx])
            mat["itrc"] = int(c4[0])
            if len(c4) > 1:
                mat["mti"] = int(c4[1])
            if len(c4) > 2:
                mat["mtc"] = int(c4[2])
            idx += 1

            # Card 5: xi alpha mubar nu kf kc lambda sigma_s
            c5 = parse_card_values(card_lines[idx])
            if len(c5) > 0:
                mat["xi"] = float(c5[0])
            if len(c5) > 1:
                mat["alpha"] = float(c5[1])
            if len(c5) > 2:
                mat["mubar"] = float(c5[2])
            if len(c5) > 3:
                mat["nu"] = float(c5[3])
            if len(c5) > 4:
                mat["kf"] = float(c5[4])
            if len(c5) > 5:
                mat["kc"] = float(c5[5])
            if len(c5) > 6:
                mat["lambda"] = float(c5[6])
            if len(c5) > 7:
                mat["sigma_s"] = float(c5[7])
            idx += 1

        materials.append(mat)

    result["materials"] = materials
    lm["materials"] = list(range(mat_start, idx))


def _parse_cpm(result: dict, card_lines: list[str], offset: int, lm: dict[str, list[int]]) -> None:
    """Parse lib=3 (CPM) cards."""
    # Card 3: nlib idat newmat iopt mode if5 if4
    c3 = parse_card_values(card_lines[offset])
    nlib = int(c3[0])
    iopt = int(c3[3]) if len(c3) > 3 else 0
    if5 = int(c3[5]) if len(c3) > 5 else 0

    result["nlib"] = nlib
    result["idat"] = int(c3[1]) if len(c3) > 1 else 0
    result["newmat"] = int(c3[2]) if len(c3) > 2 else 1
    result["iopt"] = iopt
    result["mode"] = int(c3[4]) if len(c3) > 4 else 0
    result["if5"] = if5
    result["if4"] = int(c3[6]) if len(c3) > 6 else 0
    lm["nlib"] = [offset]; lm["idat"] = [offset]; lm["newmat"] = [offset]
    lm["iopt"] = [offset]; lm["mode"] = [offset]; lm["if5"] = [offset]; lm["if4"] = [offset]

    idx = offset + 1

    # Card 4: MAT numbers (only when iopt=0), kept in the row of each nuclide
    mats: list[int] = []
    if iopt == 0:
        c4, used = parse_multiline_card(card_lines, idx)
        mats = [int(v) for v in c4]
        lm["nuclides"] = list(range(idx, idx + used))
        idx += used
    else:
        lm["nuclides"] = []

    # Card 5, once per nuclide
    nuclides: list[dict] = []
    keys = ("nina", "ntemp", "nsigz", "sgref", "ires", "sigp", "mti", "mtc", "ip1opt", "inorf", "pos", "posr")
    for number in range(result["newmat"]):
        row: dict = {"mat": mats[number]} if number < len(mats) else {}
        for key, token in zip(keys, parse_card_values(card_lines[idx])):
            row[key] = float(token) if key in ("sgref", "sigp") else int(float(token))
        nuclides.append(row)
        lm["nuclides"].append(idx)
        idx += 1
    result["nuclides"] = nuclides

    # Cards 6 to 9: burnup
    if if5 > 0:
        start = idx
        ntis, nfis = (int(v) for v in parse_card_values(card_lines[idx])[:2])
        c7, used = parse_multiline_card(card_lines, idx + 1)
        result["fissionable"] = [int(v) for v in c7[:nfis]]
        idx += 1 + used
        rows = []
        for _ in range(ntis):
            c8, used = parse_multiline_card(card_lines, idx)
            rows.append({"ident": int(c8[0]), "decay": float(c8[1]) if len(c8) > 1 else 0.0,
                         "yields": [float(v) for v in c8[2:]]})
            idx += used
        for row in rows if if5 == 2 else []:
            c9 = parse_card_values(card_lines[idx]); idx += 1
            row.update(zip(("aw", "indfis", "ntemp"), (float(c9[0]), *(int(v) for v in c9[1:3]))))
        result["burnup_nuclides"] = rows
        lm["fissionable"] = [start, start + 1]
        lm["burnup_nuclides"] = list(range(start, idx))

    # Card 10: lambdas
    for row in nuclides:
        if row.get("nina", 0) in (0, 3) and idx < len(card_lines):
            c10, used = parse_multiline_card(card_lines, idx)
            row["lambdas"] = [float(v) for v in c10]
            lm["nuclides"].extend(range(idx, idx + used))
            idx += used
