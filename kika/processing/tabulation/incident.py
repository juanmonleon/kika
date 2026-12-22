"""Tables at the incident energies, written for a code that reads between them by unit base.

MCNP, OpenMC and Serpent take one of the two tables around an incident energy at
random, linearly in that energy, and scale the sampled energy between the ends of
both: ENDF-6 INT=22. The other laws become tables that this reading reproduces:

- INT=2 (Cartesian): the tables of a region get one common range, with no
  density where they had none, so that the scaling does nothing;
- INT=3 (linear in the logarithm of the incident energy): tables in between, as
  many as keep the cumulative within the tolerance;
- INT=1 (constant): each table again just below the next energy.

A parametrised law gets tables between the energies of its parameters in the
same way, until unit base gives its spectrum within the tolerance.

Corresponding points (INT=12) are left to the reader's unit base.
"""
from __future__ import annotations

from typing import List

import numpy as np

from .tables import TabulationOptions, pdfTable

__all__ = ["betweenEnergies", "checkedLaws", "forUnitBase", "incidentLaws", "mapFunction2d"]

#: The part of ``rtol`` a cumulative may miss between two incident energies.
INCIDENT_SHARE = 0.5


def _m():
    from kika.nuclear_data import model

    return model


def mapFunction2d(form, convert):
    """The same XYs2d / regions2d with every inner function replaced by ``convert(f, k)``.

    Parameters
    ----------
    form
        A model ``XYs2d`` or ``Regions2d``.
    convert
        ``convert(f, k)`` takes an inner function and its running index ``k``
        (counted from 0 over all regions, in order) and returns its replacement.

    Returns
    -------
    XYs2d or Regions2d
        A new object of the same structure, with the outer coordinates and
        interpolation of the original.

    Raises
    ------
    TypeError
        If *form* is not a two-dimensional table.
    """
    m = _m()
    counter = [0]

    def walk(node):
        if isinstance(node, m.XYs2d):
            out = []
            for f in node.function1ds:
                out.append(convert(f, counter[0]))
                counter[0] += 1
            return m.XYs2d(function1ds=out, interpolation=node.interpolation,
                           interpolationQualifier=node.interpolationQualifier,
                           outerDomainValue=node.outerDomainValue, index=node.index)
        if isinstance(node, m.Regions2d):
            return m.Regions2d(function2ds=[walk(r) for r in node.function2ds],
                               outerDomainValue=node.outerDomainValue, index=node.index)
        raise TypeError(f"a {type(node).__name__} is not a two-dimensional table")

    return walk(form)


def _regions(form) -> list:
    """The regions of a two- or three-dimensional table, in order."""
    for name in ("function2ds", "function3ds"):
        inner = getattr(form, name, None)
        if inner is not None and not hasattr(form, "interpolation"):
            return [r for node in inner for r in _regions(node)]
    return [form]


def incidentLaws(form) -> List[int]:
    """The ENDF-6 INT code of each region of incident energies of a distribution.

    Parameters
    ----------
    form
        A model ``XYs2d``, ``Regions2d`` or ``XYs3d``.

    Returns
    -------
    list of int
        1 to 6, plus 10 for corresponding points or 20 for unit base.
    """
    return [int(region.endfInterpolationCode) for region in _regions(form)]


def checkedLaws(form, known, what: str) -> List[int]:
    """:func:`incidentLaws`, all of them among ``known``.

    Parameters
    ----------
    form
        A model ``XYs2d``, ``Regions2d`` or ``XYs3d``.
    known
        The codes with a tabulation.
    what : str
        Name of the distribution in the error.

    Returns
    -------
    list of int
        The code of each region.

    Raises
    ------
    ValueError
        If a region states another one.
    """
    laws = incidentLaws(form)
    for law in laws:
        if law not in known:
            raise ValueError(f"{what}: INT={law} between incident energies has no tabulation")
    return laws


def _continuum(table) -> slice:
    return slice(int(table.numberOfDiscrete or 0), None)


def _commonRange(tables: list) -> list:
    """The tables with their continua on one range, the density zero where a table had none."""
    m = _m()
    spans = [t.xs[_continuum(t)] for t in tables]
    spans = [x for x in spans if len(x) > 1]
    if not spans:
        return tables
    lo, hi = min(x[0] for x in spans), max(x[-1] for x in spans)
    out = []
    for table in tables:
        part = _continuum(table)
        x, p, c = table.xs[part], table.pdf[part], table.cdf[part]
        if len(x) < 2 or (x[0] == lo and x[-1] == hi):
            out.append(table)
            continue
        flat = table.interpolation == m.Interpolation.flat
        below, above = x[0] > lo, x[-1] < hi
        zero = np.zeros
        if below:
            step = int(not flat and p[0] != 0)
            x, p, c = (np.r_[lo, x[:1][:step], x], np.r_[zero(1 + step), p], np.r_[c[:1], c[:1][:step], c])
        if above:
            step = int(not flat and p[-1] != 0)
            if flat:
                p = np.r_[p[:-1], 0.0]
            x, p, c = (np.r_[x, x[-1:][:step], hi], np.r_[p, zero(1 + step)], np.r_[c, c[-1:][:step], c[-1]])
        lines = slice(0, part.start)
        out.append(m.Xs_pdf_cdf1d(xs=np.r_[table.xs[lines], x], pdf=np.r_[table.pdf[lines], p],
                                  cdf=np.r_[table.cdf[lines], c], interpolation=table.interpolation,
                                  numberOfDiscrete=table.numberOfDiscrete, outerDomainValue=table.outerDomainValue))
    return out


def _at(table, energy: float):
    """The same table at another incident energy."""
    return _m().Xs_pdf_cdf1d(xs=table.xs, pdf=table.pdf, cdf=table.cdf, interpolation=table.interpolation,
                             numberOfDiscrete=table.numberOfDiscrete, outerDomainValue=float(energy))


def _mixture(a, b, weight: float, energy: float, options: TabulationOptions):
    """``(1 - weight) a + weight b`` as one table at ``energy``."""
    from kika.algebra import add, evaluate
    from kika.algebra.laws import HISTOGRAM, LINLIN

    flat = _m().Interpolation.flat
    laws = [HISTOGRAM if t.interpolation == flat else LINLIN for t in (a, b)]
    if laws == [HISTOGRAM, HISTOGRAM]:
        x = np.union1d(a.xs, b.xs)
        p = sum(w * evaluate(t.xs, t.pdf, HISTOGRAM, x) for w, t in ((1.0 - weight, a), (weight, b)))
        return pdfTable(x, p, histogram=True, options=options, outer=energy)[0]
    x, p = add([(t.xs, t.pdf, law) for t, law in zip((a, b), laws)], [1.0 - weight, weight])
    return pdfTable(x, p, options=options, outer=energy)[0]


def _distance(a, b) -> float:
    """A bound of the largest distance between two cumulatives: half the area between the densities."""
    from kika.algebra import evaluate
    from kika.algebra.laws import HISTOGRAM, LINLIN

    flat = _m().Interpolation.flat
    x = np.union1d(a.xs, b.xs)
    mid = 0.5 * (x[1:] + x[:-1])
    gap = [np.abs(np.subtract(*(evaluate(t.xs, t.pdf, HISTOGRAM if t.interpolation == flat else LINLIN, at)
                                for t in (a, b)))) for at in (x[:-1], mid, x[1:])]
    return 0.5 * float(np.sum(np.diff(x) * np.maximum(np.maximum(gap[0], gap[2]), gap[1])))


def _logarithmic(tables: list, options: TabulationOptions, what: str) -> list:
    """Tables between those of an INT=3 region, equally spaced in the logarithm of the energy."""
    if any(t.numberOfDiscrete for t in tables):
        raise ValueError(f"{what}: lines with INT=3 between incident energies are not supported")
    out = []
    for a, b in zip(tables, tables[1:]):
        out.append(a)
        low, high = a.outerDomainValue, b.outerDomainValue
        if not high > low:
            continue
        distance, whole = _distance(a, b), np.log(high / low)
        parts = 1
        while True:
            # the logarithm's largest distance to its chord in one part, of the part's own change
            log, ratio = whole / parts, np.expm1(whole / parts)
            bend = np.log(ratio / log) / log - 1.0 / log + 1.0 / ratio
            if distance / parts * bend <= INCIDENT_SHARE * options.rtol:
                break
            parts += 1
        out += [_mixture(a, b, k / parts, low * np.exp(whole * k / parts), options) for k in range(1, parts)]
    return out + tables[-1:]


def _constant(tables: list) -> list:
    out = []
    for a, b in zip(tables, tables[1:]):
        out.append(a)
        if b.outerDomainValue > a.outerDomainValue:
            out.append(_at(a, np.nextafter(b.outerDomainValue, -np.inf)))
    return out + tables[-1:]


def _unitCumulative(table, u):
    """The cumulative of a lin-lin table at fractions ``u`` of its range."""
    from kika.algebra import evaluate
    from kika.algebra.laws import LINLIN

    x = np.clip(table.xs[0] + u * (table.xs[-1] - table.xs[0]), table.xs[0], table.xs[-1])
    i = np.clip(np.searchsorted(table.xs, x, side="right") - 1, 0, len(table.xs) - 2)
    p = evaluate(table.xs, table.pdf, LINLIN, x)
    return table.cdf[i] + 0.5 * (x - table.xs[i]) * (table.pdf[i] + p)


def _unitBaseMisses(a, b, table) -> float:
    """The largest distance between the cumulative of ``table`` and the one read at its energy from ``a`` and ``b``."""
    r = (table.outerDomainValue - a.outerDomainValue) / (b.outerDomainValue - a.outerDomainValue)
    lo, hi = (t0 + r * (t1 - t0) for t0, t1 in ((a.xs[0], b.xs[0]), (a.xs[-1], b.xs[-1])))
    fractions = [(t.xs - t.xs[0]) / (t.xs[-1] - t.xs[0]) for t in (a, b)]
    x = np.unique(np.concatenate([table.xs, *(lo + u * (hi - lo) for u in fractions)]))
    x = x[(x >= table.xs[0]) & (x <= table.xs[-1])]
    u = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    read = (1.0 - r) * _unitCumulative(a, u) + r * _unitCumulative(b, u)
    stated = _unitCumulative(table, (x - table.xs[0]) / (table.xs[-1] - table.xs[0]))
    return float(np.max(np.abs(read - stated)))


def betweenEnergies(tableAt, tables: list, options: TabulationOptions, misses=_unitBaseMisses) -> list:
    """The tables of a parametrised law, with those that unit base needs between them.

    Parameters
    ----------
    tableAt
        ``tableAt(E)`` gives the lin-lin table of the law at an incident energy (eV).
    tables
        The tables at the energies of the law's parameters, increasing.
    options : TabulationOptions
        Half of ``rtol`` bounds the cumulative read at a quarter, the half and
        three quarters of every interval.
    misses
        ``misses(a, b, table)``: the distance of that cumulative for the tables around
        an interval and the one inside it. Default: of two spectra.

    Returns
    -------
    list
        The tables in order of incident energy.
    """
    out, pending = [tables[0]], list(tables[:0:-1])
    while pending:
        a, b = out[-1], pending[-1]
        low, high = a.outerDomainValue, b.outerDomainValue
        inside = [tableAt(low + t * (high - low)) for t in (0.5, 0.25, 0.75)]
        if high - low > 1e-9 * high and max(misses(a, b, t) for t in inside) > INCIDENT_SHARE * options.rtol:
            pending.append(inside[0])
        else:
            out.append(pending.pop())
    return out


def _same(a, b) -> bool:
    return (a.interpolation == b.interpolation and np.array_equal(a.xs, b.xs) and np.array_equal(a.pdf, b.pdf))


def forUnitBase(form, options: TabulationOptions, *, cartesian: bool = True, what: str = "distribution"):
    """The tables of a distribution, such that unit base between them gives the stated law.

    Parameters
    ----------
    form
        A model ``XYs2d`` or ``Regions2d`` of ``Xs_pdf_cdf1d``, one per incident
        energy (eV).
    options : TabulationOptions
        Half of ``rtol`` bounds the cumulative between two energies of an INT=3
        region.
    cartesian : bool
        INT=2 is Cartesian (default). False reads it as unit base.
    what : str
        Name of the distribution in an error.

    Returns
    -------
    XYs2d
        Linear-linear in the incident energy. Where the energy repeats (a step, or
        two regions that end differently) the first table is at the double below.

    Raises
    ------
    ValueError
        If a region has another law, or the energies decrease.
    """
    m = _m()
    out: list = []
    regions = _regions(form)
    for region, law in zip(regions, checkedLaws(form, (1, 2, 3, 11, 12, 21, 22), what)):
        tables = list(region.function1ds)
        if law in (1, 11, 21):
            tables = _constant(tables)
        elif law == 3 or (law == 2 and cartesian):
            tables = _commonRange(tables)
            if law == 3:
                tables = _logarithmic(tables, options, what)
        if out and tables and out[-1].outerDomainValue == tables[0].outerDomainValue and _same(out[-1], tables[0]):
            out.pop()
        out += tables
    for i in range(len(out) - 2, -1, -1):
        here, above = out[i].outerDomainValue, out[i + 1].outerDomainValue
        if here > above and above != np.nextafter(here, -np.inf):
            raise ValueError(f"{what}: the incident energies must be nondecreasing")
        if here >= above:
            out[i] = _at(out[i], np.nextafter(above, -np.inf))
    qualifiers = {r.interpolationQualifier for r in regions}
    return m.XYs2d(function1ds=out,
                   interpolationQualifier=qualifiers.pop() if len(qualifiers) == 1 else None,
                   outerDomainValue=form.outerDomainValue, index=form.index)
