"""CCCCR — produce CCCC interface files (ISOTXS, BRKOXS, DLAYXS)."""

from __future__ import annotations

from ._base import (
    Lines, card_int, card_number, card_required_int, is_empty, material_name, number_card, number_list,
    parse_card_values, parse_multiline_card, quoted, quoted_strings, records, resolve_mat_value,
    without_strings,
)

_ISOTXS_KEYS = ("kbr", "amass", "efiss", "ecapt", "temp", "sigpot", "adens")


def generate(p: dict) -> Lines:
    """Cards of CCCCR. Each isotope may carry its ISOTXS values in its own row, or
    apart, in the row of ``isotxs_params`` with the same index."""
    nisot = card_int(p, "nisot", 0)
    nbrks = card_int(p, "nbrks", 0)
    ngroup = card_required_int(p, "ngroup")

    isotopes = records(p.get("isotopes"), "isotopes") or [{}]
    apart = records(p.get("isotxs_params"), "isotxs_params")
    if apart and len(apart) != len(isotopes):
        raise ValueError(f"CCCCR: {len(isotopes)} isotope(s) and {len(apart)} row(s) of isotxs_params")

    huse = p.get("huse")
    hsetid = p.get("hsetid")
    lines: Lines = [
        "-- produce CCCC interface files",
        "ccccr",
        # Card 1: nin nisot nbrks ndlay
        f"{card_required_int(p, 'nin')} {nisot} {nbrks} {card_int(p, 'ndlay', 0)}",
        # Card 2: lprint ivers 'huse'
        f"{card_int(p, 'lprint', 0)} {card_int(p, 'ivers', 0)}" + (" /" if is_empty(huse) else f" {quoted(huse, 12)}/"),
        # Card 3: 'hsetid'
        "/" if is_empty(hsetid) else f"{quoted(hsetid, 72)}/",
        # Card 4: ngroup nggrup niso maxord ifopt
        f"{ngroup} {card_int(p, 'nggrup', 0)} {len(isotopes)} {card_int(p, 'maxord', 0)} {card_int(p, 'ifopt', 1)}",
    ]

    # Card 5 (niso times): 'hisnm' 'habsid' 'hident' 'hmat' imat xspo
    for iso in isotopes:
        imat = resolve_mat_value(iso.get("imat"))
        name = iso.get("hisnm") or material_name(iso.get("imat"))
        texts = (name, iso.get("habsid") or name, iso.get("hident") or "endf", iso.get("hmat") or imat)
        lines.append(" ".join(quoted(t, 8) for t in texts) + f" {imat} {card_number(iso, 'xspo', 0)}")

    # CISOTX cards
    if nisot > 0:
        ichix = card_int(p, "ichix", -1)
        # Card 1: nsblok maxup maxdn ichix
        lines.append(f"{card_int(p, 'nsblok', 1)} {card_int(p, 'maxup', 0)} "
                     f"{card_int(p, 'maxdn', ngroup)} {ichix}")
        # Card 2 (ichix=1, the spectrum) or 3 (ichix>1, the spectrum of each group)
        if ichix >= 1:
            spec = number_list(p.get("spec"), "spec")
            if spec and not isinstance(ngroup, str) and len(spec) != ngroup:
                raise ValueError(f"CCCCR: the fission spectrum has {len(spec)} values for {ngroup} groups")
            lines.extend(number_card(spec, "spec"))
        # Card 4 (niso times): kbr amass efiss ecapt temp sigpot adens
        for iso, extra in zip(isotopes, apart or isotopes):
            row = {**iso, **extra}
            lines.append(f"{card_int(row, 'kbr', 0)} {card_number(row, 'amass')} {card_number(row, 'efiss', 0)} "
                         f"{card_number(row, 'ecapt', 0)} {card_number(row, 'temp')} "
                         f"{card_number(row, 'sigpot', _first(iso.get('xspo'), 0))} {card_number(row, 'adens', 0)}")

    # CBRKOXS cards
    if nbrks > 0:
        atem = number_list(p.get("atem"), "atem")
        asig = number_list(p.get("asig"), "asig")
        # Card 1: nti nzi. A list gives its own count; without one, -n takes the first n of the tape.
        nti = len(atem) or card_int(p, "nti", -1)
        nzi = len(asig) or card_int(p, "nzi", -1)
        lines.append(f"{nti} {nzi}")
        if nti > 0:
            lines.extend(number_card(atem, "atem"))   # Card 2
        if nzi > 0:
            lines.extend(number_card(asig, "asig"))   # Card 3

    # CDLAYXS: no additional input required

    return lines


def _first(value, default):
    return default if is_empty(value) else value


def parse(card_lines: list[str]) -> dict:
    """Parse CCCCR card lines into a parameter dict."""
    idx = 0

    # Card 1: nin nisot nbrks ndlay
    c1 = parse_card_values(card_lines[idx])
    lm: dict[str, list[int]] = {
        "nin": [idx], "nisot": [idx], "nbrks": [idx], "ndlay": [idx],
    }
    idx += 1

    # Card 2: lprint ivers 'huse'/
    line2 = card_lines[idx]
    huse = "".join(quoted_strings(line2)[:1])
    c2 = parse_card_values(without_strings(line2))
    lprint = int(c2[0]) if c2 else 0
    ivers = int(c2[1]) if len(c2) > 1 else 0
    lm["lprint"] = [idx]; lm["ivers"] = [idx]; lm["huse"] = [idx]
    idx += 1

    nin = int(c1[0])
    nisot = int(c1[1])
    nbrks = int(c1[2])
    ndlay = int(c1[3])

    # Card 3: 'hsetid'/
    hsetid = "".join(quoted_strings(card_lines[idx])[:1])
    lm["hsetid"] = [idx]
    idx += 1

    # Card 4: ngroup nggrup niso maxord ifopt
    c4 = parse_card_values(card_lines[idx])
    ngroup = int(c4[0])
    nggrup = int(c4[1])
    niso = int(c4[2])
    maxord = int(c4[3])
    ifopt = int(c4[4])
    lm["ngroup"] = [idx]; lm["nggrup"] = [idx]; lm["maxord"] = [idx]; lm["ifopt"] = [idx]
    idx += 1

    result: dict = {
        "nin": nin,
        "nisot": nisot,
        "nbrks": nbrks,
        "ndlay": ndlay,
        "lprint": lprint,
        "ivers": ivers,
        "huse": huse,
        "hsetid": hsetid,
        "ngroup": ngroup,
        "nggrup": nggrup,
        "maxord": maxord,
        "ifopt": ifopt,
    }

    # Card 5 (niso times): 'hisnm' 'habsid' 'hident' 'hmat' imat xspo
    iso_start = idx
    isotopes = []
    for _ in range(niso):
        line = card_lines[idx]; idx += 1
        stars = [t.strip() for t in quoted_strings(line)]
        nums = parse_card_values(without_strings(line))
        isotopes.append({
            "hisnm": stars[0] if len(stars) > 0 else "",
            "habsid": stars[1] if len(stars) > 1 else "",
            "hident": stars[2] if len(stars) > 2 else "",
            "hmat": stars[3] if len(stars) > 3 else "",
            "imat": int(nums[0]),
            "xspo": float(nums[1]),
        })
    result["isotopes"] = isotopes
    if niso > 0:
        lm["isotopes"] = list(range(iso_start, idx))

    # CISOTX cards (if nisot > 0)
    if nisot > 0:
        c_iso1 = parse_card_values(card_lines[idx])
        nsblok = int(c_iso1[0])
        maxup = int(c_iso1[1])
        maxdn = int(c_iso1[2])
        ichix = int(c_iso1[3])
        result["nsblok"] = nsblok
        result["maxup"] = maxup
        result["maxdn"] = maxdn
        result["ichix"] = ichix
        lm["nsblok"] = [idx]; lm["maxup"] = [idx]; lm["maxdn"] = [idx]; lm["ichix"] = [idx]
        idx += 1

        if ichix >= 1:
            spec_vals, spec_lines = parse_multiline_card(card_lines, idx)
            result["spec"] = [float(v) for v in spec_vals]
            lm["spec"] = list(range(idx, idx + spec_lines))
            idx += spec_lines

        # Card 4: the ISOTXS values of each isotope, kept in its row
        for isotope in isotopes:
            values = [float(v) for v in parse_card_values(card_lines[idx])]
            isotope.update(zip(_ISOTXS_KEYS, values), kbr=int(values[0]))
            lm["isotopes"].append(idx)
            idx += 1

    # CBRKOXS cards (if nbrks > 0)
    if nbrks > 0:
        c_brk1 = parse_card_values(card_lines[idx])
        nti = int(c_brk1[0])
        nzi = int(c_brk1[1])
        result["nti"] = nti
        result["nzi"] = nzi
        lm["nti"] = [idx]; lm["nzi"] = [idx]
        idx += 1

        if nti > 0:
            atem_vals, atem_lines = parse_multiline_card(card_lines, idx)
            result["atem"] = [float(v) for v in atem_vals]
            lm["atem"] = list(range(idx, idx + atem_lines))
            idx += atem_lines

        if nzi > 0:
            asig_vals, asig_lines = parse_multiline_card(card_lines, idx)
            result["asig"] = [float(v) for v in asig_vals]
            lm["asig"] = list(range(idx, idx + asig_lines))
            idx += asig_lines

    # CDLAYXS: no additional cards

    result["_line_map"] = lm
    return result
