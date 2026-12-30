"""WIMSR — prepare WIMS-D/WIMS-E library data from GENDF tapes."""

from __future__ import annotations

from ._base import (
    Lines, card_int, card_number, card_required_int, fmt_number, number_card, number_list, parse_card_values,
    parse_iprint, parse_multiline_card, records, resolve_mat, wrap_card,
)

_CAPTURE = ("capture_id", "capture_yield")
_DECAY = ("decay_id", "decay_constant")
_RESONANCE_GROUPS = 13  # of the 69-group WIMS structure


def generate(p: dict) -> Lines:
    igroup = card_int(p, "igroup", 0)
    iburn = card_int(p, "iburn", 0)
    jp1 = card_int(p, "jp1", 0)
    mat = resolve_mat(p, "mat")

    lines: Lines = [
        "-- prepare WIMS library data",
        "wimsr",
        f"{card_required_int(p, 'ngendf')} {card_required_int(p, 'nout')}",                                      # Card 1
        f"{parse_iprint(p.get('iprint')) or 0} {card_int(p, 'iverw', 4)} {igroup} /",      # Card 2
    ]

    # Card 2a: ngnd nfg nrg [igref] (only when igroup=9)
    nrg = _RESONANCE_GROUPS
    if igroup == 9:
        nrg = card_required_int(p, "nrg")
        igref = card_int(p, "igref")
        lines.append(f"{card_required_int(p, 'ngnd')} {card_required_int(p, 'nfg')} {nrg}"
                     + (" /" if igref is None else f" {igref} /"))

    # Card 3: mat nfid(=0) rdfid iburn
    lines.append(f"{mat} 0 {card_number(p, 'rdfid', mat)} {iburn} /")

    # Card 4: ntemp nsigz sgref ires sigp mti mtc ip1opt inorf isof ifprod jp1
    lines.append(" ".join(str(v) for v in (
        card_int(p, "ntemp", 0), card_int(p, "nsigz", 0), card_number(p, "sgref", 1e10), card_int(p, "ires", 0),
        card_number(p, "sigp", 0), card_int(p, "mti", 0), card_int(p, "mtc", 0), card_int(p, "ip1opt", 1),
        card_int(p, "inorf", 0), card_int(p, "isof", 0), card_int(p, "ifprod", 0), jp1,
    )) + " /")

    if iburn > 0:
        lines.extend(_burnup_cards(p))

    # Card 7: Goldstein lambdas, one per resonance group; 0 when not given
    lambdas = number_list(p.get("lambdas"), "lambdas")
    if not lambdas and not isinstance(nrg, str):
        lambdas = [0] * nrg
    if lambdas and not isinstance(nrg, str) and len(lambdas) != nrg:
        raise ValueError(f"WIMSR: {len(lambdas)} lambdas for {nrg} resonance groups")
    lines.extend(wrap_card(fmt_number(v) for v in lambdas) if lambdas or nrg == 0 else ["{LAMBDAS} /"])

    # Card 8: current spectrum values (only when jp1 > 0)
    if jp1 > 0:
        lines.extend(number_card(p.get("p1flx"), "p1flx"))

    return lines


def _burnup_cards(p: dict) -> Lines:
    """Cards 5 and 6. The values come as fields (``efiss``, ``capture_id`` ...) or in
    the ``burnup`` dict of ``InputDeck.wimsr``. NJOY reads the capture and the decay
    card always, and one card per fission product: ``ntis`` counts them all."""
    values = dict(p)
    given = p.get("burnup") or {}
    values.update({key: value for key, value in given.items() if key in ("efiss", "fission_products")})
    for keys, pair in ((_CAPTURE, given.get("capture")), (_DECAY, given.get("decay"))):
        if pair is not None:
            values.update(zip(keys, pair))
    products = records(values.get("fission_products"), "fission_products", ("ident", "yield"))
    return [
        f"{len(products) + 2} {card_number(values, 'efiss', 0)} /",
        *(f"{card_int(values, ident, 0)} {card_number(values, value, 0)} /" for ident, value in (_CAPTURE, _DECAY)),
        *(f"{card_required_int(row, 'ident')} {card_number(row, 'yield')} /" for row in products),
    ]


# ------------------------------------------------------------------
# Parser
# ------------------------------------------------------------------


def parse(card_lines: list[str]) -> dict:
    """Parse WIMSR card lines into a parameter dict."""
    # Card 1: ngendf nout
    c1 = parse_card_values(card_lines[0])
    # Card 2: iprint iverw igroup
    c2 = parse_card_values(card_lines[1])

    iprint = int(c2[0])
    iverw = int(c2[1])
    igroup = int(c2[2])

    result: dict = {
        "ngendf": int(c1[0]),
        "nout": int(c1[1]),
        "iprint": iprint,
        "iverw": iverw,
        "igroup": igroup,
    }

    lm: dict[str, list[int]] = {
        "ngendf": [0], "nout": [0],
        "iprint": [1], "iverw": [1], "igroup": [1],
    }

    idx = 2

    # Card 2a: ngnd nfg nrg [igref] (only when igroup=9)
    if igroup == 9:
        c2a = parse_card_values(card_lines[idx])
        result["ngnd"] = int(c2a[0])
        result["nfg"] = int(c2a[1])
        result["nrg"] = int(c2a[2])
        if len(c2a) > 3:
            result["igref"] = int(c2a[3])
        lm["ngnd"] = [idx]; lm["nfg"] = [idx]; lm["nrg"] = [idx]; lm["igref"] = [idx]
        idx += 1

    # Card 3: mat nfid rdfid iburn
    c3 = parse_card_values(card_lines[idx])
    mat = int(c3[0])
    iburn = int(c3[3])
    result["mat"] = mat
    result["rdfid"] = float(c3[2])
    result["iburn"] = iburn
    lm["mat"] = [idx]; lm["rdfid"] = [idx]; lm["iburn"] = [idx]
    idx += 1

    # Card 4: ntemp nsigz sgref ires sigp mti mtc ip1opt inorf isof ifprod jp1
    c4 = parse_card_values(card_lines[idx])
    result["ntemp"] = int(c4[0])
    result["nsigz"] = int(c4[1])
    result["sgref"] = float(c4[2])
    result["ires"] = int(c4[3])
    result["sigp"] = float(c4[4])
    result["mti"] = int(c4[5])
    result["mtc"] = int(c4[6])
    result["ip1opt"] = int(c4[7])
    result["inorf"] = int(c4[8])
    result["isof"] = int(c4[9])
    result["ifprod"] = int(c4[10])
    jp1 = int(c4[11])
    result["jp1"] = jp1
    lm["ntemp"] = [idx]; lm["nsigz"] = [idx]; lm["sgref"] = [idx]
    lm["ires"] = [idx]; lm["sigp"] = [idx]; lm["mti"] = [idx]
    lm["mtc"] = [idx]; lm["ip1opt"] = [idx]; lm["inorf"] = [idx]
    lm["isof"] = [idx]; lm["ifprod"] = [idx]; lm["jp1"] = [idx]
    idx += 1

    # Card 5: ntis efiss (only when iburn > 0)
    if iburn > 0:
        c5 = parse_card_values(card_lines[idx])
        ntis = int(c5[0])
        result["efiss"] = float(c5[1]) if len(c5) > 1 else 0.0
        lm["efiss"] = [idx]
        idx += 1
        # Cards 6a and 6b: capture and decay products
        for ident, value in (_CAPTURE, _DECAY):
            c6 = parse_card_values(card_lines[idx])
            result[ident], result[value] = int(c6[0]), float(c6[1]) if len(c6) > 1 else 0.0
            lm[ident] = lm[value] = [idx]
            idx += 1
        # Card 6c: fission products
        products = [parse_card_values(line) for line in card_lines[idx:idx + ntis - 2]]
        result["fission_products"] = [{"ident": int(c[0]), "yield": float(c[1])} for c in products]
        lm["fission_products"] = list(range(idx, idx + len(products)))
        idx += len(products)

    # Card 7: lambdas (may span multiple lines)
    if idx < len(card_lines):
        lam_vals, lam_lines = parse_multiline_card(card_lines, idx)
        result["lambdas"] = [float(v) for v in lam_vals]
        lm["lambdas"] = list(range(idx, idx + lam_lines))
        idx += lam_lines

    # Card 8: current spectrum values (only when jp1 > 0, may span multiple lines)
    if jp1 > 0 and idx < len(card_lines):
        p1_vals, p1_lines = parse_multiline_card(card_lines, idx)
        result["p1flx"] = [float(v) for v in p1_vals]
        lm["p1flx"] = list(range(idx, idx + p1_lines))
        idx += p1_lines

    result["_line_map"] = lm
    return result
