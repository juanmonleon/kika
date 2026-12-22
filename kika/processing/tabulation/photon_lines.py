"""A photon spectrum of discrete lines and a continuum, for the readers of ACE and of OpenMC's HDF5.

MCNP joins the k-th line of a table to the k-th of the next one, so every table of a
spectrum lists the same lines (:func:`commonLines`, ACE law 4). OpenMC takes a line from
one of the two tables around the incident energy, and a primary line moves with that
energy, so its file has a law for each line and one for the continuum (:func:`lineLaws`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

import numpy as np

from .incident import INCIDENT_SHARE, _at, _distance, _mixture, _regions
from .tables import TabulationOptions, pdfTable

__all__ = ["PhotonLines", "commonLines", "lineLaws"]


def _m():
    from kika.nuclear_data import model

    return model


@dataclass(frozen=True)
class PhotonLines:
    """Which line each leading point of the tables of a spectrum is.

    Attributes
    ----------
    nodes : sequence of sequence of str
        Per incident energy, the name of the line at each leading point.
    primary : mapping of str to float
        The energy (eV) of each primary line at zero incident energy.
    ratio : float
        ``A/(A+1)``, the part of the incident energy a primary line gains.
    """

    nodes: Sequence[Sequence[str]]
    primary: Mapping[str, float]
    ratio: float

    def ordered(self, form) -> list:
        """``(name, primary flag, energy)`` of every line of ``form``, by decreasing energy.

        The flag is that of ACE law 2: 2 for a primary line, whose energy is the one at
        zero incident energy, else 0.
        """
        functions = [f for region in _regions(form) for f in region.function1ds]
        if len(functions) != len(self.nodes):
            raise ValueError(f"lines at {len(self.nodes)} incident energies for {len(functions)} spectra")
        found = {}
        for function, names in zip(functions, self.nodes):
            for name, energy in zip(names, function.xs):
                found.setdefault(name, float(self.primary.get(name, energy)))
        return [(name, 2 if name in self.primary else 0, found[name])
                for name in sorted(found, key=lambda name: -found[name])]


def _onRange(table, lo: float, hi: float):
    """The continuum ``table`` scaled to ``[lo, hi]``."""
    first, last = table.xs[0], table.xs[-1]
    if first == lo and last == hi:
        return table
    scale = (hi - lo) / (last - first)
    x = np.minimum(lo + (table.xs - first) * scale, hi)
    x[-1] = hi
    return _m().Xs_pdf_cdf1d(xs=x, pdf=table.pdf / scale, cdf=table.cdf, interpolation=table.interpolation,
                             outerDomainValue=table.outerDomainValue)


def commonLines(form, lines: PhotonLines, options: TabulationOptions):
    """The tables of a spectrum, each with all its lines in one order.

    A line has probability 0 where the evaluation leaves it out. A table of lines only
    takes the range of the nearest continuum, with density 0.

    Parameters
    ----------
    form
        A model ``XYs2d`` or ``Regions2d`` whose tables open with their lines (eV,
        probability).
    lines : PhotonLines
        The lines.
    options : TabulationOptions
        What to do with a negative density.

    Returns
    -------
    tuple
        ``(tables, clipped)``: the ``Xs_pdf_cdf1d`` of each incident energy, with the lines
        in the order of :meth:`PhotonLines.ordered`, and how many had negative densities.

    Raises
    ------
    ValueError
        If the lines are not one name per leading point, or a table integrates to zero.
    """
    from .angular import _linlinXY

    m = _m()
    order = lines.ordered(form)
    functions = [f for region in _regions(form) for f in region.function1ds]
    column = {name: k for k, (name, _, _) in enumerate(order)}
    moves = np.array([lines.ratio if flag else 0.0 for _, flag, _ in order])
    base = np.array([energy for _, _, energy in order])
    continua = []
    for function, names in zip(functions, lines.nodes):
        nd = len(names)
        continua.append(None if len(function.xs) == nd else _linlinXY(
            m.XYs1d(xs=function.xs[nd:], ys=function.ys[nd:], interpolation=function.interpolation)))
    stated = [k for k, c in enumerate(continua) if c is not None]
    tables, clipped = [], 0
    for k, (function, names) in enumerate(zip(functions, lines.nodes)):
        energy = float(function.outerDomainValue)
        weights = np.zeros(len(order))
        np.add.at(weights, [column[name] for name in names], function.ys[:len(names)])
        x, y, histogram = np.zeros(0), np.zeros(0), True
        if continua[k] is not None:
            x, y, histogram = continua[k]
        elif stated:
            x, y, histogram = continua[next((j for j in stated if j > k), stated[-1])]
            x, y = np.array([x[0], x[-1]]), np.zeros(2)
        table, negative = pdfTable(np.r_[base + moves * energy, x], np.r_[weights, y], histogram=histogram,
                                   options=options, discrete=len(order), outer=energy,
                                   what=f"P(E'|E={energy:g} eV)")
        tables.append(table)
        clipped += negative
    return tables, clipped


def _shares(tables: list, lines: int) -> np.ndarray:
    """The part of each table that is continuum."""
    return np.array([t.cdf[-1] - t.cdf[lines] if len(t.xs) > lines else 0.0 for t in tables])


def _continuum(tables: list, shares: np.ndarray, lines: int, options: TabulationOptions) -> list:
    """The continuum alone, each table normalised, with tables between where two shares differ.

    A reader mixes two normalised tables by the incident energy alone, and the spectrum
    mixes them by the share of each too.
    """
    shapes = [None if not share > 0.0 else pdfTable(
        t.xs[lines:], t.pdf[lines:], histogram=t.interpolation == _m().Interpolation.flat, options=options,
        outer=t.outerDomainValue)[0] for t, share in zip(tables, shares)]
    ends = [(t.xs[min(lines, len(t.xs) - 1)], t.xs[-1]) for t in tables]
    out = []

    def add(table):
        if out and out[-1].outerDomainValue >= table.outerDomainValue:
            out[-1] = _at(out[-1], np.nextafter(table.outerDomainValue, -np.inf))
        out.append(table)

    for k in range(len(tables) - 1):
        (a, b), (low, high) = shapes[k:k + 2], (tables[k].outerDomainValue, tables[k + 1].outerDomainValue)
        if a is None and b is None:
            continue
        a = a or _at(_onRange(b, *ends[k]), low)
        b = b or _at(_onRange(a, *ends[k + 1]), high)
        if not out or out[-1] is not a:
            add(a)
        for at, weight in _inserted(a, b, *shares[k:k + 2], options):
            energy = low + at * (high - low)
            if low < energy < high:
                unit = _mixture(_onRange(a, 0.0, 1.0), _onRange(b, 0.0, 1.0), weight, energy, options)
                add(_onRange(unit, *((1.0 - at) * e + at * f for e, f in zip(ends[k], ends[k + 1]))))
        add(b)
    return out or [shape for shape in shapes if shape is not None]


def _inserted(a, b, one: float, two: float, options: TabulationOptions) -> list:
    """``(place, weight of b)`` of the tables between two continua with shares ``one`` and ``two``."""
    if not (one > 0.0 and two > 0.0) or one == two:
        return []
    apart = _distance(_onRange(a, 0.0, 1.0), _onRange(b, 0.0, 1.0))
    share = lambda t: (1.0 - t) * one + t * two  # noqa: E731
    weight = lambda t: t * two / share(t)  # noqa: E731
    found, pending = [], [(0.0, 1.0)]
    while pending:
        u, v = pending.pop()
        # the two mixtures differ by t (1 - t) of the change of the share, at a point t between u and v
        if 0.25 * abs(share(v) - share(u)) * (weight(v) - weight(u)) * apart > INCIDENT_SHARE * options.rtol:
            middle = 0.5 * (u + v)
            found.append((middle, weight(middle)))
            pending += [(u, middle), (middle, v)]
    return sorted(found)


def lineLaws(form, constants: Sequence[Tuple[int, float]], awr: float,
             options: TabulationOptions = TabulationOptions()):
    """The spectrum of :func:`commonLines` as one law per line and one for the continuum.

    Parameters
    ----------
    form
        The ``Uncorrelated`` whose tables open with the same lines, linear between incident
        energies.
    constants
        ``(primary flag, energy)`` of each line, in the order of the tables.
    awr : float
        Target mass ratio.
    options : TabulationOptions
        Half of ``rtol`` bounds what the cumulative of the spectrum misses between two
        tables of the continuum.

    Returns
    -------
    DistributionMixture or Uncorrelated
        Each law weighted by its probability at the incident energy; the law itself if
        there is only one.
    """
    from kika.algebra import compress_flat

    m = _m()
    tables = list(form.energy.function1ds)
    energies = np.array([t.outerDomainValue for t in tables])
    shares = _shares(tables, len(constants))
    weights = np.array([t.pdf[:len(constants)] for t in tables])

    def law(probability, energy, angular):
        x, y, _ = compress_flat(energies, probability)
        return m.Weighted(weight=m.XYs1d(xs=x, ys=y), functional=m.Uncorrelated(
            angular=angular, energy=energy, label=form.label, productFrame=form.productFrame))

    laws = []
    if np.any(shares > 0.0):
        apart = m.XYs2d(function1ds=_continuum(tables, shares, len(constants), options),
                        interpolationQualifier=form.energy.interpolationQualifier)
        laws.append(law(shares, apart, form.angular))
    for k in np.argsort(-weights.mean(axis=0), kind="stable"):
        if np.any(weights[:, k] > 0.0):
            flag, energy = constants[k]
            laws.append(law(weights[:, k], m.DiscretePhotonEnergy(
                primaryFlag=int(flag), energy=float(energy), atomicWeightRatio=float(awr)), m.Isotropic2d()))
    if len(laws) == 1:
        single = laws[0].functional
        single.angular = form.angular
        return single
    return m.DistributionMixture(weighted=laws, label=form.label)
