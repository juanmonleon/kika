"""LEAPR — prepare thermal scattering law S(α,β) in ENDF-6 format."""

from __future__ import annotations

import re
from itertools import zip_longest

from ._base import (
    Lines, card_int, card_number, card_required_int, fmt_number, is_empty, is_placeholder, number_card, number_list,
    parse_card_values, parse_iprint, parse_quoted_string, quoted, quoted_strings, records, text_lines, to_number,
)

# NJOY copies this many characters of a card 20 into the ENDF tape.
_COMMENT_WIDTH = 66


def generate(p: dict) -> Lines:
    """Generate LEAPR input lines from parameter dict.

    Every field of cards 3 to 7 is written, default or not: NJOY's own defaults
    are not kika's (its ``lat`` is 0), so a field left out changes the grid.
    """
    alphas = number_list(p.get("alphas"), "alpha")
    betas = number_list(p.get("betas"), "beta")
    temperatures = records(p.get("temperatures"), "temperatures")

    iprint = parse_iprint(p.get("iprint")) or 0
    nsk = card_int(p, "nsk", 0)
    nss = card_int(p, "nss", 0)
    b7 = card_int(p, "b7", 0)

    lines: Lines = [
        "-- prepare thermal scattering law",
        "leapr",
        f"{card_int(p, 'nout', 24)} /",                                    # Card 1
        quoted(p.get("title") or "thermal scattering law via leapr") + "/",  # Card 2
        f"{max(len(temperatures), 1)} {iprint} {card_int(p, 'nphon', 100)} /",  # Card 3
    ]

    # Card 4: mat za isabt ilog [smin]
    card4 = [card_required_int(p, "mat"), card_required_int(p, "za"),
             card_int(p, "isabt", 0), card_int(p, "ilog", 0)]
    if not is_empty(p.get("smin")):
        card4.append(fmt_number(p["smin"], "smin"))
    lines.append(_card(*card4))
    # Card 5: awr spr npr iel ncold nsk
    lines.append(_card(card_number(p, "awr"), card_number(p, "spr"), card_int(p, "npr", 1),
                       card_int(p, "iel", 0), card_int(p, "ncold", 0), nsk))
    # Card 6: nss b7 aws sps mss
    lines.append(_card(nss, b7, card_number(p, "aws", 0), card_number(p, "sps", 0),
                       card_int(p, "mss", 0)) if nss else "0 /")
    # Card 7: nalpha nbeta lat
    lines.append(_card(len(alphas) or "{NALPHA}", len(betas) or "{NBETA}", card_int(p, "lat", 1)))
    lines.extend(number_card(alphas, "alpha"))   # Card 8
    lines.extend(number_card(betas, "beta"))     # Card 9

    # Cards 10-19, principal scatterer
    lines.extend(_temperature_blocks(temperatures or [{}], nsk, "temperature"))

    # Cards 10-16 again for a secondary scatterer with its own S(alpha,beta),
    # one block per temperature
    if nss > 0 and b7 == 0:
        secondary = records(p.get("secondary_temperatures"), "secondary_temperatures")
        if len(secondary) > max(len(temperatures), 1):
            raise ValueError(
                f"LEAPR: the secondary scatterer has {len(secondary)} temperature(s) and the "
                f"principal one {len(temperatures)}; NJOY reads one of each per temperature"
            )
        # Its temperatures are those of the principal one unless they are given, and
        # the ones it has no block for take the spectrum of its last
        secondary = [{**row, "temp": t.get("temp") if is_empty(row.get("temp")) else row["temp"]}
                     for t, row in zip_longest(temperatures or [{}], secondary, fillvalue={})]
        lines.extend(_temperature_blocks(secondary, 0, "secondary temperature"))

    # Card 20: comments, ended by an empty card. LEAPR reads on until it finds it.
    for text in text_lines(p.get("comments")):
        pieces = [text[i:i + _COMMENT_WIDTH] for i in range(0, len(text), _COMMENT_WIDTH)] or [" "]
        lines.extend(quoted(piece) + "/" for piece in pieces)
    lines.append("/")

    return lines


def _card(*fields) -> str:
    return " ".join(str(f) for f in fields) + " /"


# ------------------------------------------------------------------
# Temperature blocks
# ------------------------------------------------------------------


def _temperature_blocks(blocks: list[dict], nsk: int, what: str) -> Lines:
    """Cards 10-19 of every temperature.

    A block without a spectrum takes the one of the temperature before it, which
    NJOY is told with a negative temperature.
    """
    lines: Lines = []
    has_spectrum = False
    for number, block in enumerate(blocks, start=1):
        label = f"LEAPR {what} {number}"
        temp = block.get("temp")
        reuse = is_empty(block.get("rho"))
        if not is_empty(temp) and not is_placeholder(temp):
            temp = to_number(temp, f"{label}: temp")
            reuse = reuse or temp < 0
            temp = abs(temp)
        if reuse and has_spectrum:
            lines.append(f"-{card_number({'temp': temp}, 'temp')} /")
            continue
        lines.append(f"{card_number({'temp': temp}, 'temp')} /")   # Card 10
        lines.extend(_spectrum_cards(block, nsk, label))
        has_spectrum = True
    return lines


def _spectrum_cards(t: dict, nsk: int, label: str) -> Lines:
    """Cards 11-19 of one temperature. The counts are those of the lists."""
    rho = number_list(t.get("rho"), f"{label}: rho")
    energies = number_list(t.get("energies"), f"{label}: energies")
    weights = number_list(t.get("weights"), f"{label}: weights")
    if len(energies) != len(weights):
        raise ValueError(f"{label}: {len(energies)} oscillator energies and {len(weights)} weights")

    lines: Lines = [_card(card_number(t, "delta"), len(rho) or "{NI}")]   # Card 11
    lines.extend(number_card(rho, "rho"))                                 # Card 12
    # Card 13. The weights of the translational, continuous and discrete parts add up to 1.
    twt = to_number(t["twt"], f"{label}: twt") if not is_empty(t.get("twt")) else 0
    rest = round(1 - twt - sum(weights), 10)
    lines.append(_card(fmt_number(twt), card_number(t, "c", 0), card_number(t, "tbeta", rest)))
    lines.append(_card(len(energies)))                                    # Card 14
    if energies:
        lines.extend(number_card(energies, "energies"))                   # Card 15
        lines.extend(number_card(weights, "weights"))                     # Card 16
    if nsk != 0:
        kappas = number_list(t.get("kappas"), f"{label}: kappas")
        lines.append(_card(len(kappas), card_number(t, "dka", 0)))        # Card 17
        if kappas:
            lines.extend(number_card(kappas, "kappas"))                   # Card 18
        if nsk == 2:
            lines.append(_card(card_number(t, "cfrac", 0)))               # Card 19
    return lines


# ------------------------------------------------------------------
# Parser
# ------------------------------------------------------------------


def _int(token) -> int:
    """An integer card field. NJOY reads list-directed input, so ``26056.`` is a
    valid ZA (ENDF/B-VIII.1's ``tsl-026_Fe_056.leapr`` writes it so)."""
    return int(_float(token))


def _float(token) -> float:
    """A real card field, list-directed: ``5.569960-3`` (no ``E``) is valid."""
    text = str(token).strip()
    match = re.fullmatch(r"([+-]?\d*\.?\d*)([+-]\d+)", text)
    if match and match.group(1) not in ("", "+", "-"):
        return float(f"{match.group(1)}e{match.group(2)}")
    return float(text)


def _title(line: str) -> str:
    """Card 2. NJOY's decks quote it (``'H in H2O'/``); ENDF/B-VIII.1's
    ``.leapr`` inputs mostly do not (``H in H2O, CAB Model ... / TITLE``)."""
    if "'" in line.split("/")[0]:
        return parse_quoted_string(line)
    return line.split("/")[0].strip()


def _read_values(card_lines: list[str], idx: int, count: int) -> tuple[list[float], int]:
    """*count* values of a card that may wrap over several lines.

    List-directed, as NJOY reads it: the card takes records until it has
    *count* values or meets a ``/``, and ``r*c`` is *c* repeated *r* times.
    ENDF/B-VIII.1's decks write the 100-odd rho values of card 12 five per
    line, and ``tsl-HinUH3.leapr`` writes ``58*0.00000E+00``.
    """
    values: list[float] = []
    while len(values) < count and idx < len(card_lines):
        line = card_lines[idx]
        idx += 1
        for token in parse_card_values(line):
            head, star, tail = token.partition("*")
            if star and head.isdigit():
                values.extend([_float(tail)] * int(head))
            else:
                values.append(_float(token))
        if "/" in line:
            break
    return values[:count], idx


def parse(card_lines: list[str]) -> dict:
    """Parse LEAPR card lines into a parameter dict."""
    idx = 0

    lm: dict[str, list[int]] = {}

    # Card 1: nout
    c1 = parse_card_values(card_lines[idx])
    lm["nout"] = [idx]
    idx += 1
    nout = _int(c1[0])

    # Card 2: 'title'/
    title = _title(card_lines[idx])
    lm["title"] = [idx]
    idx += 1

    # Card 3: ntempr [iprint] [nphon]
    c3 = parse_card_values(card_lines[idx])
    lm["ntempr"] = [idx]; lm["iprint"] = [idx]; lm["nphon"] = [idx]
    idx += 1
    ntempr = _int(c3[0])
    iprint = _int(c3[1]) if len(c3) > 1 else 0
    nphon = _int(c3[2]) if len(c3) > 2 else 100

    # Card 4: mat za [isabt] [ilog] [smin]
    c4 = parse_card_values(card_lines[idx])
    lm["mat"] = [idx]; lm["za"] = [idx]; lm["isabt"] = [idx]
    lm["ilog"] = [idx]; lm["smin"] = [idx]
    idx += 1
    mat = _int(c4[0])
    za = _int(c4[1])
    isabt = _int(c4[2]) if len(c4) > 2 else 0
    ilog = _int(c4[3]) if len(c4) > 3 else 0
    smin = _float(c4[4]) if len(c4) > 4 else None

    # Card 5: awr spr [npr] [iel] [ncold] [nsk]
    c5 = parse_card_values(card_lines[idx])
    lm["awr"] = [idx]; lm["spr"] = [idx]; lm["npr"] = [idx]
    lm["iel"] = [idx]; lm["ncold"] = [idx]; lm["nsk"] = [idx]
    idx += 1
    awr = _float(c5[0])
    spr = _float(c5[1])
    npr = _int(c5[2]) if len(c5) > 2 else 1
    iel = _int(c5[3]) if len(c5) > 3 else 0
    ncold = _int(c5[4]) if len(c5) > 4 else 0
    nsk = _int(c5[5]) if len(c5) > 5 else 0

    # Card 6: nss [b7] [aws] [sps] [mss]
    c6 = parse_card_values(card_lines[idx])
    lm["nss"] = [idx]; lm["b7"] = [idx]; lm["aws"] = [idx]
    lm["sps"] = [idx]; lm["mss"] = [idx]
    idx += 1
    nss = _int(c6[0])
    b7 = _int(c6[1]) if len(c6) > 1 else 0
    aws = _float(c6[2]) if len(c6) > 2 else 0.0
    sps = _float(c6[3]) if len(c6) > 3 else 0.0
    mss = _int(c6[4]) if len(c6) > 4 else 0

    # Card 7: nalpha nbeta [lat]
    c7 = parse_card_values(card_lines[idx])
    lm["nalpha"] = [idx]; lm["nbeta"] = [idx]; lm["lat"] = [idx]
    idx += 1
    nalpha = _int(c7[0])
    nbeta = _int(c7[1])
    lat = _int(c7[2]) if len(c7) > 2 else 0

    # Card 8: alphas (may span multiple lines)
    start = idx
    alphas, idx = _read_values(card_lines, idx, nalpha)
    lm["alphas"] = list(range(start, idx))

    # Card 9: betas (may span multiple lines)
    start = idx
    betas, idx = _read_values(card_lines, idx, nbeta)
    lm["betas"] = list(range(start, idx))

    # Temperature blocks for principal scatterer
    start = idx
    temperatures = []
    for _ in range(ntempr):
        t_block, idx = _parse_temperature_block(card_lines, idx, nsk)
        temperatures.append(t_block)
    lm["temperatures"] = list(range(start, idx))

    result: dict = {
        "nout": nout,
        "title": title,
        "ntempr": ntempr,
        "iprint": iprint,
        "nphon": nphon,
        "mat": mat,
        "za": za,
        "isabt": isabt,
        "ilog": ilog,
        "awr": awr,
        "spr": spr,
        "npr": npr,
        "iel": iel,
        "ncold": ncold,
        "nsk": nsk,
        "nss": nss,
        "b7": b7,
        "aws": aws,
        "sps": sps,
        "mss": mss,
        "nalpha": nalpha,
        "nbeta": nbeta,
        "lat": lat,
        "alphas": alphas,
        "betas": betas,
        "temperatures": temperatures,
    }
    if smin is not None:
        result["smin"] = smin

    # Secondary scatterer temperature blocks (nss > 0 and b7 == 0)
    if nss > 0 and b7 == 0:
        # One block per temperature, as for the principal: the comment cards
        # (card 20) follow, and are not temperatures.
        start = idx
        sec_temps = []
        for _ in range(ntempr):
            if idx >= len(card_lines):
                break
            t_block, idx = _parse_temperature_block(card_lines, idx, 0)
            sec_temps.append(t_block)
        if sec_temps:
            result["secondary_temperatures"] = sec_temps
            lm["secondary_temperatures"] = list(range(start, idx))

    # Card 20: comments, up to the empty card
    start = idx
    comments = []
    while idx < len(card_lines):
        line = card_lines[idx]
        texts = quoted_strings(line)
        if not texts and not line.split("/")[0].strip():
            break
        comments.append((texts[0] if texts else line.split("/")[0]).rstrip())
        idx += 1
    if comments:
        result["comments"] = comments
        lm["comments"] = list(range(start, idx))

    result["_line_map"] = lm
    return result


def _parse_temperature_block(
    card_lines: list[str], idx: int, nsk: int
) -> tuple[dict, int]:
    """Parse one temperature block, returning (block_dict, next_idx)."""
    # Card 10: temp
    c10 = parse_card_values(card_lines[idx]); idx += 1
    temp = _float(c10[0])
    block: dict = {"temp": temp}

    if temp < 0:
        return block, idx  # negative → reuse previous spectrum

    # Card 11: delta ni
    c11 = parse_card_values(card_lines[idx]); idx += 1
    block["delta"] = _float(c11[0])
    block["ni"] = _int(c11[1])

    # Card 12: rho values, as many lines as it takes
    block["rho"], idx = _read_values(card_lines, idx, block["ni"])

    # Card 13: twt c tbeta
    c13 = parse_card_values(card_lines[idx]); idx += 1
    block["twt"] = _float(c13[0])
    block["c"] = _float(c13[1])
    block["tbeta"] = _float(c13[2])

    # Card 14: nd
    c14 = parse_card_values(card_lines[idx]); idx += 1
    nd = _int(c14[0])
    block["nd"] = nd

    # Cards 15-16: discrete oscillator energies and weights
    if nd > 0:
        block["energies"], idx = _read_values(card_lines, idx, nd)
        block["weights"], idx = _read_values(card_lines, idx, nd)

    # Cards 17-19: pair correlation (principal scatterer only)
    if nsk != 0:
        c17 = parse_card_values(card_lines[idx]); idx += 1
        nka = _int(c17[0])
        dka = _float(c17[1])
        block["nka"] = nka
        block["dka"] = dka
        if nka > 0:
            block["kappas"], idx = _read_values(card_lines, idx, nka)
        if nsk == 2:
            c19 = parse_card_values(card_lines[idx]); idx += 1
            block["cfrac"] = _float(c19[0])

    return block, idx
