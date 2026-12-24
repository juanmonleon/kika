"""How many protons, deuterons, tritons, He-3 and alphas a reaction leaves: the counts of MT203-207.

File 6 may list every product, the particles emitted before a breakup, or none, and the MT names
the rest. Both are read and closed by charge and nucleons.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from kika.algebra import interval_laws, left_limit, refine, right_limit, to_linlin
from kika.algebra.refine import LINEARIZATION_TOLERANCE

__all__ = ["EMITTED_BY_MT", "GAS_BY_ZA", "GAS_SERIES", "UNBOUND", "gasMultiplicities", "gasState",
           "requireProducts"]

#: The light particles by ZA, and the gas MT that counts each.
_LIGHT_ZA = {"n": 1, "p": 1001, "d": 1002, "t": 1003, "h": 2003, "a": 2004}
_PID_ZA = {"n": 1, "H1": 1001, "H2": 1002, "H3": 1003, "He3": 2003, "He4": 2004}
GAS_BY_ZA = {1001: 203, 1002: 204, 1003: 205, 2003: 206, 2004: 207}

#: The particles each ENDF-6 MT emits by its definition (ENDF-102 Appendix B;
#: n, p, d, t, h = He-3, a = alpha). MT102 emits none: its residual is the whole
#: compound nucleus. MT4, 51-91, 600-849 and 875-891 are in ``_named``.
EMITTED_BY_MT = {
    11: "nnd", 16: "nn", 17: "nnn", 22: "na", 23: "naaa", 24: "nna", 25: "nnna",
    28: "np", 29: "naa", 30: "nnaa", 32: "nd", 33: "nt", 34: "nh", 35: "ndaa", 36: "ntaa",
    37: "nnnn", 41: "nnp", 42: "nnnp", 44: "npp", 45: "npa",
    102: "", 103: "p", 104: "d", 105: "t", 106: "h", 107: "a", 108: "aa", 109: "aaa",
    111: "pp", 112: "pa", 113: "taa", 114: "daa", 115: "pd", 116: "pt", 117: "da",
    152: "nnnnn", 153: "nnnnnn", 154: "nnt", 155: "ta", 156: "nnnnp", 157: "nnnd", 158: "nda",
    159: "nnpa", 160: "nnnnnnn", 161: "nnnnnnnn", 162: "nnnnnp", 163: "nnnnnnp",
    164: "nnnnnnnp", 165: "nnnna", 166: "nnnnna", 167: "nnnnnna", 168: "nnnnnnna",
    169: "nnnnd", 170: "nnnnnd", 171: "nnnnnnd", 172: "nnnt", 173: "nnnnt", 174: "nnnnnt",
    175: "nnnnnnt", 176: "nnh", 177: "nnnh", 178: "nnnnh", 179: "nnnpp", 180: "nnnaa",
    181: "nnnpa", 182: "dt", 183: "npd", 184: "npt", 185: "ndt", 186: "nph", 187: "ndh",
    188: "nth", 189: "nta", 190: "nnpp", 191: "ph", 192: "dh", 193: "ha", 194: "nnnnpp",
    195: "nnnnaa", 196: "nnnnpa", 197: "ppp", 198: "nppp", 199: "nnnppa", 200: "nnnnnpp",
}
#: The discrete-level series of charged-particle emission: MT600-649 (p) … 800-849 (α).
GAS_SERIES = {600: "p", 650: "d", 700: "t", 750: "h", 800: "a"}

#: The nuclei up to magnesium whose ground state emits nucleons or alphas: what
#: they emit, and the ZA left (0 for none). The test finds them all in AME2020.
UNBOUND = {
    1004: ("nt", 0), 1005: ("nnt", 0), 1006: ("nnnt", 0), 1007: ("nnnnt", 0),
    2002: ("pp", 0), 2005: ("na", 0), 2007: ("n", 2006), 2009: ("n", 2008), 2010: ("nn", 2008),
    3003: ("ppp", 0), 3004: ("ph", 0), 3005: ("pa", 0), 3010: ("n", 3009), 3012: ("n", 3011), 3013: ("nn", 3011),
    4005: ("pph", 0), 4006: ("ppa", 0), 4008: ("aa", 0),
    4013: ("n", 4012), 4015: ("n", 4014), 4016: ("nn", 4014),
    5006: ("ppph", 0), 5007: ("pppa", 0), 5009: ("paa", 0),
    5016: ("n", 5015), 5018: ("n", 5017), 5020: ("n", 5019), 5021: ("nn", 5019),
    6008: ("ppppa", 0), 6021: ("n", 6020), 6023: ("n", 6022),
    7010: ("p", 6009), 7011: ("p", 6010), 7024: ("n", 7023), 7025: ("nn", 7023),
    8011: ("pp", 6009), 8012: ("pp", 6010), 8025: ("n", 8024), 8026: ("nn", 8024), 8027: ("nnn", 8024),
    8028: ("nnnn", 8024),
    9013: ("ppp", 6010), 9014: ("p", 8013), 9015: ("p", 8014), 9016: ("p", 8015), 9028: ("n", 9027),
    10015: ("pp", 8013), 10016: ("pp", 8014),
    11017: ("ppp", 8014), 11018: ("p", 10017), 11019: ("p", 10018), 12019: ("pp", 10017),
}

_LETTERS = "npdtha"
_CHARGE = np.array([_LIGHT_ZA[c] // 1000 for c in _LETTERS], dtype=float)
_NUCLEONS = np.array([_LIGHT_ZA[c] % 1000 for c in _LETTERS], dtype=float)
#: Yields are written to a few digits: a balance closes within this.
_CLOSES = 1.0e-3


def requireProducts(suite, listed=None) -> None:
    """Refuse an evaluation with a reaction whose products (LR = 1) should be in File 6 and are not.

    A sum of other reactions has its products there. ``listed`` gives the MTs of File 6 when
    ``suite`` was decoded without it.
    """
    from kika.processing.resonances import UnsupportedResonanceError

    missing = []
    for container in ("reactions", "fissionComponents"):
        for reaction in getattr(suite, container):
            provenance = reaction.provenance
            if int(getattr(provenance, "lr", 0) or 0) != 1:
                continue
            given = "mf6" in (getattr(provenance, "headerFields", None) or {}) if listed is None \
                else reaction.ENDF_MT in listed
            if not given:
                missing.append(f"MT{reaction.ENDF_MT}")
    if missing:
        raise UnsupportedResonanceError(
            f"{', '.join(missing)}: MF3 says the products are in MF6 (LR = 1) and the evaluation has no such "
            f"section, so what the reaction emits is not known", category="incomplete-reactions")


def _tally(letters: str) -> np.ndarray:
    return np.array([letters.count(c) for c in _LETTERS], dtype=float)


def _nucleus(za: int) -> np.ndarray:
    """What a nucleus ends as: six light-particle counts, then the charge and nucleons still bound."""
    out = np.zeros(8)
    letter = next((c for c, v in _LIGHT_ZA.items() if v == za), None)
    if letter is not None:
        out[:6] = _tally(letter)
    elif za in UNBOUND:
        letters, left = UNBOUND[za]
        out[:6] = _tally(letters)
        out[6:] = divmod(left, 1000)
    elif za // 1000 == 0:
        out[0] = za
    else:
        out[6:] = divmod(za, 1000)
    return out


def _named(reaction) -> Optional[np.ndarray]:
    """Counts of what the MT and its LR emit, or ``None`` for an MT with no fixed list."""
    from kika.nuclear_data.model.endf_conversion import LR_PRODUCTS

    mt = reaction.ENDF_MT
    if mt is None:
        return None
    if mt == 4 or 50 <= mt <= 91:
        letters = "n"
    elif 875 <= mt <= 891:
        letters = "nn"
    elif 600 <= mt < 850:
        letters = GAS_SERIES[mt - mt % 50]
    else:
        letters = EMITTED_BY_MT.get(mt)
    if letters is None:
        return None
    out = _tally(letters)
    lr = int(getattr(getattr(reaction, "provenance", None), "lr", 0) or 0)
    for pid, count in LR_PRODUCTS.get(lr, {}).items():
        out += count * _nucleus(_PID_ZA[pid])[:6]
    return out


def _linear(form) -> Tuple[np.ndarray, np.ndarray]:
    from kika.nuclear_data.model import Polynomial1d

    if isinstance(form, Polynomial1d):
        ends = np.array([form.domainMin, form.domainMax], dtype=float)
        if len(form.coefficients) <= 2:
            return ends, form.evaluate(ends)
        made = refine(ends, form.evaluate(ends), lambda e, _: form.evaluate(e),
                      lambda actual, chord: np.abs(chord - actual) / (LINEARIZATION_TOLERANCE * np.abs(actual)))
        return made.x, made.y
    if hasattr(form, "toEndfRegions"):
        x, y, pairs = form.toEndfRegions()
        laws = interval_laws(len(x), pairs)
    else:
        x, y, laws = form.xs, form.ys, form.endfInterpolationCode
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return (x, y) if np.all(np.asarray(laws) == 2) else tuple(to_linlin(x, y, laws)[:2])


def _stated(products, weight=(1.0, None)) -> Tuple[List[tuple], bool]:
    """``([(what one unit ends as, constant, form)], every nucleus known)`` of the listed products."""
    from kika.nuclear_data.model import Constant1d, Function1d
    from kika.nuclear_data.model.pops import zaFromPid

    out, known = [], True
    for product in products:
        if product.pid in ("photon", "e-", "e+"):
            continue
        form = product.multiplicity.form if getattr(product, "multiplicity", None) is not None else None
        constant, varying = weight
        if isinstance(form, Constant1d):
            constant = constant * form.constant
        elif isinstance(form, Function1d):
            if varying is not None:
                raise ValueError(f"{product.pid}: an energy-dependent multiplicity inside the decay of "
                                 f"a product that has one too")
            varying = form
        elif form is not None:
            known = False
            continue
        channel = getattr(product, "outputChannel", None)
        if channel is not None and any(p.pid != "photon" for p in channel.products):
            parts, complete = _stated(channel.products, (constant, varying))
            out += parts
            known &= complete
            continue
        try:
            za = zaFromPid(product.pid)
        except ValueError:
            za = None
        if za is None or za % 1000 == 0:
            known = False
            continue
        out.append((_nucleus(za), constant, varying))
    return out, known


def _ends(parts, nodes) -> Tuple[np.ndarray, np.ndarray]:
    """What the listed products end as, at both ends of every interval of *nodes*."""
    left, right = np.zeros((nodes.size - 1, 8)), np.zeros((nodes.size - 1, 8))
    tables: Dict[int, tuple] = {}
    for what, constant, form in parts:
        if form is None:
            left += constant * what
            right += constant * what
            continue
        x, y = tables.setdefault(id(form), _linear(form))
        left += np.outer(constant * right_limit(x, y, 2, nodes[:-1]), what)
        right += np.outer(constant * left_limit(x, y, 2, nodes[1:]), what)
    return left, right


def _completed(left, right, name, zaCompound):
    """The counts at both ends of every interval, and which intervals exceed the compound or stay open."""
    least = np.maximum(left[:, :6], name), np.maximum(right[:, :6], name)
    exceeds = stays = np.zeros(len(left), dtype=bool)
    if zaCompound is None:
        return *least, exceeds, stays
    Z, A = divmod(zaCompound, 1000)
    rest = [np.stack([Z - ends[:, 6] - n @ _CHARGE, A - ends[:, 7] - n @ _NUCLEONS], axis=1)
            for ends, n in zip((left, right), least)]
    whole = np.round(rest[0])
    steady = np.all([np.abs(r - whole) <= _CLOSES for r in rest], axis=(0, 2))
    exceeds = np.any([r < -_CLOSES for r in rest], axis=(0, 2))
    nucleus = steady & (whole[:, 1] >= 1) & (whole[:, 0] >= 0) & (whole[:, 0] <= whole[:, 1])
    stays = ~exceeds & ~nucleus & ~(steady & np.all(whole == 0, axis=1))
    for za in np.unique(whole[nucleus] @ (1000.0, 1.0)).astype(int):
        on = nucleus & (whole @ (1000.0, 1.0) == za)
        for n in least:
            n[on] += _nucleus(za)[:6]
    if exceeds.any():
        z, a = Z - name @ _CHARGE, A - name @ _NUCLEONS
        implied = name + (_nucleus(int(1000 * z + a))[:6] if a >= 1 and 0 <= z <= a else 0.0)
        for n in least:
            n[exceeds] = implied
    return *least, exceeds, stays


def _function(nodes, left, right):
    from kika.nuclear_data.model import Constant1d, XYs1d

    if np.all(left == left[0]) and np.all(right == left[0]):
        return Constant1d(constant=float(left[0]), domainMin_=0.0, domainMax_=float("inf"))
    x, y = np.repeat(nodes, 2)[1:-1], np.stack([left, right], axis=1).ravel()
    same = np.append(False, (np.diff(x) == 0) & np.isclose(y[1:], y[:-1], rtol=1e-12, atol=0.0))
    return XYs1d(xs=x[~same], ys=y[~same])


def _count(products, name, targetZA):
    """``(nodes, counts at both ends of every interval, where they exceed, where they stay open)``."""
    parts, known = _stated(products)
    forms = {id(form): form for _, _, form in parts if form is not None}
    nodes = np.unique(np.concatenate([_linear(f)[0] for f in forms.values()])) if forms else np.array([0.0, 1.0])
    left, right = _ends(parts, nodes)
    compound = targetZA + 1 if targetZA is not None and targetZA % 1000 and known else None
    if name is None:
        over = np.zeros(len(left), dtype=bool)
        if compound is not None:
            for ends in (left[:, :6], right[:, :6]):
                over |= (ends @ _CHARGE > compound // 1000 + _CLOSES) | (ends @ _NUCLEONS > compound % 1000 + _CLOSES)
        return nodes, left[:, :6], right[:, :6], over, np.zeros(len(left), dtype=bool)
    # The larger of two lines has a corner where they cross.
    below, above = left[:, :6] - name, right[:, :6] - name
    i, k = np.nonzero(below * above < 0)
    if i.size:
        at = nodes[i] + np.diff(nodes)[i] * below[i, k] / (below[i, k] - above[i, k])
        nodes = np.unique(np.concatenate([nodes, at]))
        left, right = _ends(parts, nodes)
    return nodes, *_completed(left, right, name, compound)


def gasState(reaction, targetZA: Optional[int] = None) -> Tuple[Dict[int, object], str, Tuple[float, float]]:
    """:func:`gasMultiplicities`, how the list closed, and the energies (eV) between which it did not.

    ``""``: it closed. ``"exceeds"``: the products carry more charge or nucleons than there are, and
    the MT's own list is used there; ``"overfull"``: the light ones alone do, of an MT with no list,
    and they are counted as listed. ``"open"``: they do not leave one nucleus, and it is not counted.
    """
    name = _named(reaction)
    products = list(reaction.outputChannel.products)
    nodes, left, right, exceeds, stays = _count(products, name, targetZA)
    if name is not None and exceeds.any():
        # The nucleus of a level can stand beside the particles it breaks up into (Be-9 MT875-890 of JEFF-4.0).
        apart = [p for p in products if getattr(p, "outputChannel", None) is None]
        again = _count(apart, name, targetZA)
        if len(apart) < len(products) and not again[3].any():
            nodes, left, right, exceeds, stays = again
    status = ("overfull" if name is None else "exceeds") if exceeds.any() else "open" if stays.any() else ""
    on = np.flatnonzero(exceeds if exceeds.any() else stays)
    where = (float(nodes[on[0]]), float(nodes[on[-1] + 1])) if status else (0.0, 0.0)
    return {GAS_BY_ZA[_LIGHT_ZA[c]]: _function(nodes, left[:, k], right[:, k])
            for k, c in enumerate(_LETTERS) if c != "n" and (left[:, k].any() or right[:, k].any())}, status, where


def gasMultiplicities(reaction, targetZA: Optional[int] = None) -> Dict[int, object]:
    """``{gas MT: multiplicity function}`` of the light particles a reaction leaves.

    Each particle is counted as often as the products say or as the MT and its LR
    say, whichever is more; if charge and nucleons then leave one nucleus, that is
    the residual. A nucleus that does not hold together (:data:`UNBOUND`) counts as
    what it breaks up into, listed or not. MT5 and fission have no list of their
    own: only their products count.

    Parameters
    ----------
    reaction
        A reaction of the model, with its output channel.
    targetZA
        ``1000 Z + A`` of the target. ``None``, or an element (``A = 0``), leaves
        the residual out unless the products list it.

    Returns
    -------
    dict
        ``{203..207: multiplicity}``, the key being the gas MT. Each value is a
        model function of the incident energy in eV, dimensionless: the number of
        that particle per reaction (a constant, or a lin-lin table with an energy
        given twice where it jumps). A particle the reaction never leaves has no key.
    """
    return gasState(reaction, targetZA)[0]
