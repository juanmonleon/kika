"""A second look at the finished tables, before they are written.

The construction refines a table until its own probes pass. This module reads the
finished one as a transport code does and compares it with the evaluation, at four
positions of every interval that no probe uses. A table farther than its tolerance
raises :class:`TableCheckError`: the fault is kika's, not the evaluation's.

Passing is not a bound of the error everywhere: it is the largest one seen.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .angular import SERIES_FLOOR
from .incident import INCIDENT_SHARE, _regions, incidentLaws
from .kalbach import kalbachSlope
from .tables import TabulationOptions

__all__ = ["TableCheckError", "TableChecks", "checkBoosted", "checkBoostedBetween", "checkJoint", "checkTables"]

#: Fractions of an interval where a finished table is read.
POSITIONS = np.array([0.145898, 0.381966, 0.618034, 0.854102])
#: Cosines where a joint cumulative is read; at 1 it is the outgoing spectrum's.
COSINES = np.array([-0.93, -0.61, -0.27, 0.11, 0.43, 0.71, 0.89, 0.98, 1.0])
#: And of the tables sent to the laboratory, whose edges move with the energy.
BOOSTED_COSINES = np.concatenate([np.linspace(-1.0, 1.0, 66)[:-1] + 0.0123, [1.0]])
#: The part of ``rtol`` a joint cumulative may be off.
JOINT_LIMIT = 0.5


def _m():
    from kika.nuclear_data import model

    return model


class TableCheckError(ValueError):
    """A finished table is farther from the evaluation than its tolerance."""


class TableChecks:
    """How many finished tables were read again, and the largest distance seen.

    Attributes
    ----------
    found : dict
        ``{kind: (tables, distance)}``. The kinds are ``"cosine"`` and ``"spectrum"``
        (relative, of a density), ``"joint"`` and ``"incident"`` (of a cumulative).
    """

    def __init__(self):
        self.found: Dict[str, Tuple[int, float]] = {}

    def add(self, kind: str, distance: float, limit: float, what: str, allowance: float = 0.0) -> None:
        """Count one table.

        Parameters
        ----------
        kind : str
            Kind of distance.
        distance, limit : float
            What was seen and what is allowed.
        what : str
            Name of the table, for the error.
        allowance : float
            Share of the evaluation that is negative and the table leaves out.

        Raises
        ------
        TableCheckError
            If *distance* is above *limit* plus *allowance*, or not a number.
        """
        distance = float(distance)
        if not distance <= limit + allowance:
            raise TableCheckError(f"{what}: the finished table is {distance:.2e} away from the evaluation "
                                  f"({kind}), over {limit + allowance:.2e}")
        count, largest = self.found.get(kind, (0, 0.0))
        self.found[kind] = count + 1, max(largest, distance - allowance)

    def join(self, other: "TableChecks") -> None:
        """Count the tables of another."""
        for kind, (more, distance) in other.found.items():
            count, largest = self.found.get(kind, (0, 0.0))
            self.found[kind] = count + more, max(largest, distance)


def _gauss(order: int):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes + 1.0) / 2.0, weights / 2.0


def _tables(form) -> list:
    if hasattr(form, "function1ds"):
        return list(form.function1ds)
    return [t for region in form.function2ds for t in _tables(region)]


def _between(x, at):
    """Interval of ``x`` each value of ``at`` falls in."""
    return np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)


def _inside(x, where=POSITIONS):
    return x[:-1, None] + np.diff(x)[:, None] * where


def _cumulative(table, at):
    """The cumulative a reader gives a table's continuum at ``at``."""
    first = int(table.numberOfDiscrete or 0)
    x, p, c = table.xs[first:], table.pdf[first:], table.cdf[first:]
    i = _between(x, at)
    d, h = np.clip(at, x[0], x[-1]) - x[i], x[i + 1] - x[i]
    rise = np.divide(p[i + 1] - p[i], h, out=np.zeros(np.shape(h)), where=h > 0)
    if table.interpolation == _m().Interpolation.flat:
        rise = np.zeros(np.shape(h))
    return c[i] + d * (p[i] + 0.5 * rise * d)


def _cumulatives(tables, at):
    """:func:`_cumulative` of many tables (rows) at the same values (columns); the short ones of a size together."""
    out = np.empty((len(tables), len(at)))
    groups = {}
    for k, t in enumerate(tables):
        short = len(t.xs) <= 8 and not t.numberOfDiscrete and t.interpolation == _m().Interpolation.linlin
        groups.setdefault(len(t.xs) if short else -1 - k, []).append(k)
    for size, rows in groups.items():
        if size < 0:
            out[rows[0]] = _cumulative(tables[rows[0]], at)
            continue
        x, p, c = (np.array([getattr(tables[k], name) for k in rows]) for name in ("xs", "pdf", "cdf"))
        if size == 2:
            h = x[:, 1:] - x[:, :1]
            d = np.clip(at, x[:, :1], x[:, 1:]) - x[:, :1]
            rise = np.divide(p[:, 1:] - p[:, :1], h, out=np.zeros(h.shape), where=h > 0)
            out[rows] = c[:, :1] + d * (p[:, :1] + 0.5 * rise * d)
            continue
        i = np.clip(np.sum(x[:, None, :] <= at[None, :, None], axis=2) - 1, 0, size - 2)
        pick = lambda v, i: np.take_along_axis(v, i, axis=1)  # noqa: E731
        left, h = pick(x, i), pick(x, i + 1) - pick(x, i)
        d = np.clip(at, x[:, :1], x[:, -1:]) - left
        rise = np.divide(pick(p, i + 1) - pick(p, i), h, out=np.zeros(h.shape), where=h > 0)
        out[rows] = pick(c, i) + d * (pick(p, i) + 0.5 * rise * d)
    return out


def seriesDistance(coefficients, table) -> float:
    """Largest relative distance of a cosine table to the positive part of its Legendre series, normalised.

    Parameters
    ----------
    coefficients : numpy.ndarray
        The ENDF-6 coefficients ``a_l`` from ``l = 0``.
    table : Xs_pdf_cdf1d
        The finished table.

    Returns
    -------
    float
        The largest distance, in units of the density or of 5e-9 where it is smaller.
    """
    from kika.algebra import legendre_values

    a = np.asarray(coefficients, dtype=float)
    a = a * (2.0 * np.arange(len(a)) + 1.0) / 2.0
    x, p = table.xs, table.pdf
    whole = 2.0 * a[0]
    if not p.all():
        nodes, weights = _gauss(8)
        whole = float(np.diff(x) @ np.maximum(legendre_values(a, _inside(x, nodes)), 0.0) @ weights)
    exact = np.maximum(legendre_values(a, _inside(x)), 0.0) / whole
    return float(np.max(np.abs(_inside(p) - exact) / np.maximum(exact, SERIES_FLOOR)))


def jointDistance(table, given, eOut, f, basis):
    """``(distance, served)`` of a lin-lin joint table read by the nearer node in cumulative probability.

    Parameters
    ----------
    table : Xs_pdf_cdf1d
        The finished spectrum.
    given : numpy.ndarray
        Cumulative of the cosine table of each of its nodes (rows) at some cosines, the last one 1.
    eOut, f : numpy.ndarray
        The evaluation: outgoing energies and, in rows, the joint density there in
        some basis of functions of the cosine, linear in between.
    basis : numpy.ndarray
        The integral of each function of the basis (rows) to those cosines.

    Returns
    -------
    tuple
        The largest distance of the joint cumulatives, and the density in the cosine each node serves
        (rows, in the basis, not normalised).
    """
    x, p = table.xs, table.pdf
    h = np.diff(x)
    k = _between(eOut, (x[:-1] + x[1:]) / 2.0)
    width = eOut[k + 1] - eOut[k]
    at = [np.divide(e - eOut[k], width, out=np.zeros(len(k)), where=width > 0)[:, None] for e in (x[:-1], x[1:])]
    low, high = (f[k] + w * (f[k + 1] - f[k]) for w in at)
    mass = (p[:-1] + p[1:]) / 2.0 * h
    reached = p[:-1] + np.sqrt((p[:-1] ** 2 + p[1:] ** 2) / 2.0)
    half = np.divide((p[:-1] + p[1:]) / 2.0, reached, out=np.full(len(h), 0.5), where=reached > 0)[:, None]

    def stated(u):
        return (u * low + u * u / 2.0 * (high - low)) * h[:, None]

    first, all_ = stated(half), stated(1.0)
    served = np.zeros((len(x), f.shape[1]))
    served[:-1] += first
    served[1:] += (1.0 - half) * h[:, None] * (low + high + half * (high - low)) / 2.0
    whole = float(np.sum(all_ @ basis[:, -1]))
    if not whole > 0:
        return 0.0, served
    off = all_ @ basis / whole - mass[:, None] / 2.0 * (given[:-1] + given[1:])
    before = np.vstack([np.zeros(given.shape[1]), np.cumsum(off, axis=0)])
    worst = np.max(np.abs(before))
    for u in POSITIONS:
        part = ((u * p[:-1] + u * u / 2.0 * np.diff(p)) * h)[:, None]
        near = np.minimum(part, mass[:, None] / 2.0)
        read = near * given[:-1] + (part - near) * given[1:]
        worst = max(worst, np.max(np.abs(before[:-1] + stated(u) @ basis / whole - read)))
    return float(worst), served


def _legendreBasis(order: int):
    P = np.polynomial.legendre.legvander(COSINES, order + 1)
    return np.array([(COSINES + 1.0) / 2.0 if l == 0 else (P[:, l + 1] - P[:, l - 1]) / 2.0 for l in range(order + 1)])


def _energyAngular(form, made, negative, checks, options, what, discrete):
    m = _m()
    for k, (surface, table, cosines) in enumerate(zip(form.xys3d.function2ds, _tables(made.energy),
                                                      made.energyAngular.function2ds)):
        nodes = list(surface.function1ds)
        if not all(isinstance(n, m.Legendre) for n in nodes):
            continue
        name = f"{what} at {surface.outerDomainValue:g} eV"
        lines = int(discrete[k]) if discrete is not None and k < len(discrete) else 0
        c = np.zeros((len(nodes), max(1, max(len(n.coefficients) for n in nodes))))
        for row, n in zip(c, nodes):
            row[:len(n.coefficients)] = n.coefficients
        c[c[:, 0] <= 0] = 0.0
        eOut, cosineTables = np.array([n.outerDomainValue for n in nodes], dtype=float), list(cosines.function1ds)
        series = c
        if surface.interpolation != m.Interpolation.flat and len(nodes) - lines > 1:
            basis = _legendreBasis(c.shape[1] - 1)
            continuum = m.Xs_pdf_cdf1d(xs=table.xs[lines:], pdf=table.pdf[lines:], cdf=table.cdf[lines:])
            share = table.cdf[-1] - table.cdf[lines]
            if share > 0:
                continuum.pdf = continuum.pdf / share
            given = _cumulatives(cosineTables[lines:], COSINES)
            distance, served = jointDistance(continuum, given, eOut[lines:], c[lines:], basis)
            checks.add("joint", distance * share, JOINT_LIMIT * options.rtol, name, negative.get(surface.outerDomainValue, 0.0))
            series = np.vstack([c[:lines], served])
        if len(series) != len(cosineTables):
            raise TableCheckError(f"{name}: {len(cosineTables)} cosine tables for {len(series)} outgoing energies")
        for row, t in zip(series, cosineTables):
            if row[0] > 0:
                checks.add("cosine", seriesDistance(row / row[0], t), options.rtol, f"{name}, E'={t.outerDomainValue:g} eV")


def _angularEnergy(form, made, negative, checks, options, what):
    from kika.algebra import cumulative_integral, evaluate, sample_on_union, union
    from kika.algebra.laws import HISTOGRAM, LINLIN

    from .correlated import _statedCurves

    m = _m()
    for surface, table, cosines in zip(form.xys3d.function2ds, _tables(made.energy), made.energyAngular.function2ds):
        curves, histogram = _statedCurves(surface.function1ds, what)
        mu = np.array([c.outerDomainValue for c in surface.function1ds], dtype=float)
        if histogram or len(mu) < 2:
            continue
        eOut = union(x for x, _, _ in curves)
        f = np.maximum(np.array([sample_on_union(x, y, law, eOut) for x, y, law in curves]).T, 0.0)
        law = HISTOGRAM if surface.interpolation == m.Interpolation.flat else LINLIN
        at = np.union1d(mu, COSINES)
        basis = np.array([cumulative_integral(at, evaluate(mu, row, law, at), law) for row in np.eye(len(mu))])
        given = _cumulatives(cosines.function1ds, COSINES)
        distance, _ = jointDistance(table, given, eOut, f, basis[:, np.searchsorted(at, COSINES)])
        checks.add("joint", distance, JOINT_LIMIT * options.rtol, f"{what} at {surface.outerDomainValue:g} eV",
                   negative.get(surface.outerDomainValue, 0.0))


def _kalbachCumulative(a, r):
    a = np.maximum(a, 1e-6)[..., None]
    return ((np.sinh(a * COSINES) + np.sinh(a) + r[..., None] * (np.cosh(a * COSINES) - np.cosh(a)))
            / (2.0 * np.sinh(a)))


def kalbachDistance(x, mass, r, a, slope) -> float:
    """Largest distance of the joint cumulatives of a Kalbach-Mann histogram with one slope per interval.

    Parameters
    ----------
    x : numpy.ndarray
        Edges of the intervals of outgoing energy.
    mass, r, a : numpy.ndarray
        Probability, precompound fraction and slope of each interval of the finished table.
    slope : callable
        The slope of the evaluation at an array of outgoing energies.

    Returns
    -------
    float
        The largest distance at the cosines and positions of the check.
    """
    nodes, weights = _gauss(3)
    given = _kalbachCumulative(a, r)

    def true(low, high):
        e = _inside(x, low + (high - low) * nodes)
        return (high - low) * np.tensordot(_kalbachCumulative(slope(e), np.broadcast_to(r[:, None], e.shape)),
                                           weights, (1, 0))

    off = mass[:, None] * (true(0.0, 0.5) + true(0.5, 1.0) - given)
    before = np.vstack([np.zeros(len(COSINES)), np.cumsum(off, axis=0)])
    return float(max(np.max(np.abs(before)), max(np.max(np.abs(before[:-1] + mass[:, None] * (true(0.0, u) - u * given)))
                                                 for u in POSITIONS)))


def _kalbachMann(form, made, negative, checks, options, what, zaEmitted, zaTarget):
    m = _m()
    for f, r, a in zip(*map(_tables, (made.f, made.r, made.a))):
        lines, energy = int(f.numberOfDiscrete or 0), float(f.outerDomainValue)
        if f.interpolation != m.Interpolation.flat or len(f.xs) - lines < 2:
            continue
        distance = kalbachDistance(f.xs[lines:], np.diff(f.cdf[lines:]), np.asarray(r.ys)[lines:-1],
                                   np.asarray(a.ys)[lines:-1], lambda e: kalbachSlope(energy, e, zaEmitted, zaTarget))
        checks.add("joint", distance, JOINT_LIMIT * options.rtol, f"{what} at {energy:g} eV")


def _unitBase(a, b, energy):
    """``(nodes, cumulative)`` a reader makes at an energy between two finished tables."""
    part = (energy - a.outerDomainValue) / (b.outerDomainValue - a.outerDomainValue)
    spans = [t.xs[int(t.numberOfDiscrete or 0):] for t in (a, b)]
    low, high = ((1.0 - part) * spans[0][k] + part * spans[1][k] for k in (0, -1))
    nodes = np.unique(np.concatenate([low + (x - x[0]) / (x[-1] - x[0]) * (high - low) for x in spans]))

    def cumulative(at):
        u = np.clip((at - low) / (high - low), 0.0, 1.0)
        return sum(w * _cumulative(t, x[0] + u * (x[-1] - x[0])) for w, t, x in zip((1.0 - part, part), (a, b), spans))

    return nodes, cumulative


def _logarithmic(form, made, checks, options, what):
    """The regions of a table stated with INT=3 between incident energies."""
    finished = _tables(made)
    energies = np.array([t.outerDomainValue for t in finished])

    def at(energy):
        # where two regions meet there are two tables, the first one just below the energy
        return np.flatnonzero(np.abs(energies - energy) <= 4.0 * np.spacing(energy))

    for region, law in zip(_regions(form), incidentLaws(form)):
        if law != 3:
            continue
        stated = [t.outerDomainValue for t in _tables(region)]
        for low, high in zip(stated, stated[1:]):
            if not high > low:
                continue
            inside = finished[at(low)[-1]:at(high)[0] + 1]
            a, b, worst = inside[0], inside[-1], 0.0
            for left, right in zip(inside, inside[1:]):
                for energy in _inside(np.array([left.outerDomainValue, right.outerDomainValue]))[0]:
                    w = np.log(energy / a.outerDomainValue) / np.log(b.outerDomainValue / a.outerDomainValue)
                    nodes, read = _unitBase(left, right, energy)
                    x = np.unique(np.concatenate([nodes, a.xs, b.xs]))
                    x = np.concatenate([x, (x[1:] + x[:-1]) / 2.0])
                    worst = max(worst, np.max(np.abs(read(x) - (1.0 - w) * _cumulative(a, x) - w * _cumulative(b, x))))
            checks.add("incident", worst, INCIDENT_SHARE * options.rtol, f"{what} between {low:g} and {high:g} eV")


def _angular(form, made, checks, options, what):
    m = _m()
    if not isinstance(form, (m.XYs2d, m.Regions2d)) or not isinstance(made, m.XYs2d):
        return
    finished = _tables(made)
    energies = np.array([t.outerDomainValue for t in finished])
    for function in _tables(form):
        if not isinstance(function, m.Legendre):
            continue
        # where the evaluation repeats an energy, the first of its tables is just below it
        energy = function.outerDomainValue
        there = np.flatnonzero(np.abs(energies - energy) <= 4.0 * np.spacing(energy))
        if not len(there):
            raise TableCheckError(f"{what}: no table at {energy:g} eV")
        checks.add("cosine", min(seriesDistance(function.coefficients, finished[i]) for i in there), options.rtol,
                   f"{what} at {energy:g} eV")
    _logarithmic(form, made, checks, options, what)


def _madlandNix(law, made, checks, options, what):
    from .energy import SPECTRUM_FLOOR

    nodes, weights = _gauss(6)
    tables = _tables(made)
    for t in tables:
        energy = float(t.outerDomainValue)
        q = _inside(t.xs)
        exact = law.evaluate(energy, q.ravel()).reshape(q.shape)
        checks.add("spectrum", np.max(np.abs(_inside(t.pdf) - exact) / np.maximum(exact, SPECTRUM_FLOOR * t.pdf.max())),
                   options.rtol, f"{what} at {energy:g} eV")
    for a, b in zip(tables, tables[1:]):
        worst = 0.0
        for energy in _inside(np.array([a.outerDomainValue, b.outerDomainValue]))[0]:
            x, read = _unitBase(a, b, energy)
            q = _inside(x, nodes)
            stated = np.r_[0.0, np.cumsum(np.diff(x) * (law.evaluate(float(energy), q.ravel()).reshape(q.shape) @ weights))]
            worst = max(worst, np.max(np.abs(read(x) - stated / stated[-1])))
        checks.add("incident", worst, INCIDENT_SHARE * options.rtol,
                   f"{what} between {a.outerDomainValue:g} and {b.outerDomainValue:g} eV")


def checkJoint(law, made, checks: TableChecks, options: TabulationOptions, *, what: str = "distribution") -> None:
    """Read again the joint tables of :func:`.two_frames.tabulateJoint`.

    Parameters
    ----------
    law : TwoFrames or PhaseSpace
        The law of the evaluation, with its density in the laboratory.
    made : EnergyAngularMC
        The finished tables.
    checks : TableChecks
        Where they are counted.
    options : TabulationOptions
        The tolerances.
    what : str
        Name of the product, for an error.

    Raises
    ------
    TableCheckError
        If a table is farther from the evaluation than half of ``options.rtol``.
    """
    nodes, weights = _gauss(6)
    for table, cosines in zip(_tables(made.energy), made.energyAngular.function2ds):
        energy = float(table.outerDomainValue)
        x, mass = table.xs, np.diff(table.cdf)
        given = _cumulatives(cosines.function1ds, COSINES)

        def true(high):
            e = _inside(x, high * nodes)
            weight = np.diff(x)[:, None] * high * weights * law.spectrum(energy, e.ravel()).reshape(e.shape)
            return np.einsum("ij,ijk->ik", weight, law.cumulative(energy, e, COSINES)), weight.sum()

        every, whole = true(1.0)
        before = np.vstack([np.zeros(len(COSINES)),
                            np.cumsum(every / whole - mass[:, None] / 2.0 * (given[:-1] + given[1:]), axis=0)])
        worst = np.max(np.abs(before))
        for u in POSITIONS:
            part = ((u * table.pdf[:-1] + u * u / 2.0 * np.diff(table.pdf)) * np.diff(x))[:, None]
            near = np.minimum(part, mass[:, None] / 2.0)
            worst = max(worst, np.max(np.abs(before[:-1] + true(u)[0] / whole - near * given[:-1]
                                             - (part - near) * given[1:])))
        checks.add("joint", worst, JOINT_LIMIT * options.rtol, f"{what} at {energy:g} eV")


def _jointRead(table, cosines, places):
    """The joint cumulative a reader of law 61 gives a table at energies ``places``, its cosines read at some of them (``cosines``)."""
    i = _between(table.xs, places)
    c = _cumulative(table, places)
    half = (table.cdf[i] + table.cdf[i + 1]) / 2.0
    below = np.vstack([np.zeros(cosines.shape[1]),
                       np.cumsum(np.diff(table.cdf)[:, None] / 2.0 * (cosines[:-1] + cosines[1:]), axis=0)])
    return (below[i] + (np.minimum(c, half) - table.cdf[i])[:, None] * cosines[i]
            + np.maximum(c - half, 0.0)[:, None] * cosines[i + 1])


def checkBoostedBetween(product, made, checks: TableChecks, options: TabulationOptions, *, production=None,
                        what: str = "distribution") -> list:
    """Read the tables of :func:`.boosted.tabulateBoosted` between their incident energies.

    Parameters
    ----------
    product : BoostedProduct
        The law of the evaluation.
    made : EnergyAngularMC
        The finished tables.
    checks : TableChecks
        Where they are counted.
    options : TabulationOptions
        The tolerances.
    production : callable, optional
        The one the tables were made with.
    what : str
        Name of the product, for an error.

    Returns
    -------
    list of tuple
        ``(energy, distance)`` of the pairs farther than that next to the opening of the channel.

    Raises
    ------
    TableCheckError
        If the joint cumulative read at an energy is farther from the evaluation than its tolerance.
    """
    from .boosted import justOpen, nothingMade, onThreads

    tables = _tables(made.energy)
    joint = made.energyAngular.function2ds

    def read(k):
        """``(energy, distance, whether the channel has just opened)`` between two tables."""
        a, b = tables[k:k + 2]
        low, high = a.outerDomainValue, b.outerDomainValue
        r = POSITIONS[1]
        energy = low + r * (high - low)
        if not high - low > 1e-12 * high or nothingMade(production, low, energy, high):
            return None
        ends = [(1.0 - r) * p + r * q for p, q in ((a.xs[0], b.xs[0]), (a.xs[-1], b.xs[-1]))]
        exact = product.at(energy)
        places = np.linspace(exact.low, exact.high, 98)
        u = np.clip((places - ends[0]) / (ends[1] - ends[0]), 0.0, 1.0)
        cosines = exact.places(BOOSTED_COSINES)
        pair = [_cumulatives(joint[i].function1ds, cosines) for i in (k, k + 1)]
        given = sum(w * _jointRead(t, c, t.xs[0] + u * (t.xs[-1] - t.xs[0]))
                    for w, t, c in ((1.0 - r, a, pair[0]), (r, b, pair[1])))
        return energy, float(np.max(np.abs(given - exact.joint(places, cosines)))), justOpen(low, high, exact, product.width)

    far, limit = [], (JOINT_LIMIT + INCIDENT_SHARE) * options.rtol
    for k, found in enumerate(onThreads(read, range(len(tables) - 1), product.at(product.energies[0], 0).line is None)):
        if found is None:
            continue
        energy, distance, opening = found
        if distance > limit and opening:
            far.append((energy, distance))
        else:
            checks.add("incident", distance, limit, f"{what} between {tables[k].outerDomainValue:g} and "
                                                    f"{tables[k + 1].outerDomainValue:g} eV")
    return far


def checkBoosted(emissions, made, checks: TableChecks, options: TabulationOptions, *, what: str = "distribution") -> None:
    """Read again the joint tables of :func:`.boosted.tabulateBoosted`.

    Parameters
    ----------
    emissions : iterable
        The exact emission at each incident energy of the tables.
    made : EnergyAngularMC
        The finished tables.
    checks : TableChecks
        Where they are counted.
    options : TabulationOptions
        The tolerances.
    what : str
        Name of the product, for an error.

    Raises
    ------
    TableCheckError
        If the density of the energy, that of a cosine table or the joint cumulative is
        farther from the evaluation than its tolerance.
    """
    from .boosted import GRAIN, onThreads
    from .joint import _halves

    nodes, weights = _gauss(4)

    def read(item):
        emission, table, cosines = item
        checks = TableChecks()
        name = f"{what} at {float(table.outerDomainValue):g} eV"
        x, p, tables = table.xs, table.pdf, cosines.function1ds
        at = _inside(x, nodes)
        exact = emission.spectrum(at.ravel()).reshape(at.shape)
        exact = exact / (np.diff(x) @ exact @ weights)
        checks.add("spectrum", np.max(np.abs(_inside(p, nodes) - exact) / (exact + options.atol / options.rtol * p.max())),
                   options.rtol, name)

        ends = np.concatenate([x[:1], _halves(x, p)[0], x[-1:]])
        sizes = np.array([t.xs.size for t in tables])
        starts = np.cumsum(sizes) - sizes
        cosine, pdf = (np.concatenate([getattr(t, name) for t in tables]) for name in ("xs", "pdf"))
        within = np.ones(cosine.size - 1, dtype=bool)
        within[starts[1:] - 1] = False
        step = np.diff(cosine)[within]
        mu, given = (_inside(v, nodes)[within].ravel() for v in (cosine, pdf))
        steps = np.outer(step, weights).ravel()
        zone = np.repeat(np.arange(x.size), 4 * (sizes - 1))
        density = emission.zone(ends[zone], ends[zone + 1], mu, orders=(7, 32))
        whole = np.bincount(zone, density * steps, minlength=x.size)
        # an interval of one or two grains cannot be halved, and a node without probability is never read
        wide = np.repeat(step > 2.5 * GRAIN, 4)
        half = (table.cdf[1:] + table.cdf[:-1]) / 2.0
        chosen = np.diff(np.concatenate([[0.0], half, [1.0]])) > 0
        served = (chosen & (whole > 0))[zone] & wide
        density = density[served] / whole[zone][served]
        off = np.abs(given[served] - density) / np.maximum(density, SERIES_FLOOR)
        seen, first = np.unique(zone[served], return_index=True)
        # the allowance: where the edge of its cone falls
        for k, distance, highest in zip(seen, np.maximum.reduceat(off, first) if first.size else (),
                                        np.maximum.reduceat(pdf, starts)[seen]):
            checks.add("cosine", distance, options.rtol, f"{name}, E'={x[k]:g} eV", allowance=GRAIN * highest)

        cosines = emission.places(BOOSTED_COSINES)
        given = _cumulatives(tables, cosines)
        places = np.sort(np.concatenate([x, _inside(x).ravel()]))
        checks.add("joint", np.max(np.abs(_jointRead(table, given, places) - emission.joint(places, cosines, order=6))),
                   JOINT_LIMIT * options.rtol, name)
        return checks

    for found in onThreads(read, zip(emissions, _tables(made.energy), made.energyAngular.function2ds), emissions[0].line is None):
        checks.join(found)


def checkTables(form, made, checks: TableChecks, options: TabulationOptions, *, negative=(), what: str = "distribution",
                discrete=None, zaEmitted: int = 1, zaTarget: int = 0) -> None:
    """Read again the finished tables of one distribution.

    Parameters
    ----------
    form
        The evaluated form: a table ``P(mu|E)`` or ``P(E'|E)``, a Madland-Nix law, a
        Kalbach-Mann, energy-angular or angle-energy distribution. Others hold nothing
        approximated and are not looked at.
    made
        What the tabulation returned for it.
    checks : TableChecks
        Where they are counted.
    options : TabulationOptions
        The tolerances the tables were made with.
    negative : sequence of tuple
        ``(negative part, incident energy)`` of the evaluation, which the tables leave out.
    what : str
        Name of the product, for an error.
    discrete : sequence of int or None
        Per incident energy, how many leading outgoing points are lines.
    zaEmitted, zaTarget : int
        For the slope of Kalbach's systematics.

    Raises
    ------
    TableCheckError
        If a table is farther from the evaluation than its tolerance.
    """
    m = _m()
    left = {}
    for part, energy in negative:
        left[energy] = max(part, left.get(energy, 0.0))
    if isinstance(form, m.EnergyAngular):
        _energyAngular(form, made, left, checks, options, what, discrete)
    elif isinstance(form, m.AngularEnergy):
        _angularEnergy(form, made, left, checks, options, what)
    elif isinstance(form, m.KalbachMann):
        if form.a is None:
            _kalbachMann(form, made, left, checks, options, what, zaEmitted, zaTarget)
    elif isinstance(form, m.MadlandNix):
        _madlandNix(form, made, checks, options, what)
    else:
        _angular(form, made, checks, options, what)
