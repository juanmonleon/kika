"""Parametric MF5 laws as tables, where Geant4 would not sample the law as evaluated.

Its samplers of laws 7, 9 and 11 have no ``E' <= E - U`` cut, and those of laws
5 and 12 read theta(E), T_M(E) and p(E) at the incident energy in MeV on a grid
in eV. Its table sampler (law 1) does neither, and scales E' between incident
energies by the tables' ends, which for these laws is ``E - U`` itself.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

from kika.algebra import RefinementError, refine
from kika.g4ndl.exceptions import G4NDLUnsupportedError
from kika.nuclear_data.model import GeneralEvaporation, MadlandNix, PhysicalQuantity, XYs1d, XYs2d
from kika.nuclear_data.model.energy_spectra import _at, _energyValue

__all__ = ["TABLE_TOLERANCE", "geant4SamplesIt", "tabulated"]

#: Of the outgoing density (relative), and of the cumulative probability Geant4
#: samples (absolute): inside a table, and between two incident energies.
TABLE_TOLERANCE = 1.0e-3

#: ``G4ParticleHPArbitaryTab`` keeps its ends in arrays of this length.
_MAX_INCIDENT = 1000
_MAX_OUTGOING = 20000

#: Where Geant4 takes a table's density as zero when it looks for its ends.
_GEANT4_ZERO = 1.0e-20

_SHARE = np.unique(np.concatenate([np.geomspace(1e-5, 1.0, 300), np.linspace(0.0, 1.0, 600)]))


def _incident(form) -> np.ndarray:
    """The incident energies the law is tabulated at, from just above ``U``."""
    nodes = np.asarray(form.incidentEnergies(), dtype=float)
    u = _energyValue(form.U)
    first = max(float(nodes[0]), u * (1.0 + 1.0e-5) if u > 0 else float(nodes[0]))
    if first >= nodes[-1]:
        raise G4NDLUnsupportedError(f"a {type(form).__name__} with U = {u:g} eV has no incident "
                                    f"energy above it (its parameters end at {nodes[-1]:g} eV)")
    return np.concatenate([[first], nodes[nodes > first]])


def _constant(function) -> bool:
    y = np.asarray(function.toEndfRegions()[1], dtype=float)
    return bool(np.all(np.abs(y - y[0]) <= 1.0e-9 * np.abs(y[0])))


def geant4SamplesIt(form, weight=None) -> Optional[float]:
    """The largest share of the law above ``E - U`` when Geant4 samples it, else ``None``."""
    if isinstance(form, (GeneralEvaporation, MadlandNix)) and not (
            all(_constant(f) for f in form._parameters()) and (weight is None or _constant(weight))):
        return None
    if form.U is None:
        return 0.0
    uncut = dataclasses.replace(form, U=PhysicalQuantity(value=-1.0e9, unit="eV"))
    share = 0.0
    for energy in _incident(form):
        whole = uncut._norm(float(energy))
        if whole > 0:
            share = max(share, 1.0 - form._norm(float(energy)) / whole)
    return share if share <= TABLE_TOLERANCE else None


def _spectrum(form, energy: float) -> XYs1d:
    top = form.upperBound(energy)
    if not np.isfinite(top):
        top = form._displayTop(energy)
    if isinstance(form, GeneralEvaporation):
        x = np.unique(form.outgoingGrid(energy))
    else:
        x = np.concatenate([[0.0], top * np.geomspace(1.0e-4, 1.0, 17)])
    y = form.evaluate(energy, x)
    peak = float(np.max(y))
    if not peak > 0:
        raise G4NDLUnsupportedError(f"a {type(form).__name__} is zero at {energy:g} eV")

    def exceeds(actual, chord):
        return np.abs(actual - chord) / (TABLE_TOLERANCE * (np.abs(actual) + 1.0e-3 * peak))

    try:
        out = refine(x, y, lambda q, owner: form.evaluate(energy, q), exceeds, max_points=20000)
    except RefinementError as error:
        raise G4NDLUnsupportedError(f"a {type(form).__name__} at {energy:g} eV does not "
                                    f"tabulate: {error}") from error
    x, y = _unbiased(out.x, out.y, lambda q: form.evaluate(energy, q))
    return XYs1d(xs=x, ys=y, outerDomainValue=float(energy))


def _unbiased(x: np.ndarray, y: np.ndarray, density) -> tuple:
    """``(x, y)`` split until Geant4's rejection keeps each bin's probability.

    ``G4ParticleHPVector::Sample`` draws the bin again after a rejection, so a
    bin is sampled in proportion to its probability times its mean over its
    maximum.
    """
    while x.size < _MAX_OUTGOING:
        mean, top = 0.5 * (y[1:] + y[:-1]), np.maximum(y[1:], y[:-1])
        p = mean * np.diff(x)
        q = p * np.divide(mean, top, out=np.zeros_like(top), where=top > 0)
        drift = q / q.sum() - p / p.sum()
        if np.max(np.abs(np.cumsum(drift))) <= TABLE_TOLERANCE:
            return x, y
        worst = np.flatnonzero(np.abs(drift) >= 0.25 * np.max(np.abs(drift)))
        middle = 0.5 * (x[worst] + x[worst + 1])
        x = np.insert(x, worst + 1, middle)
        y = np.insert(y, worst + 1, density(middle))
    raise G4NDLUnsupportedError(f"a spectrum needs more than {_MAX_OUTGOING} outgoing energies")


class _Sampled:
    """One table as Geant4 holds it: its cumulative and the two ends it scales by."""

    def __init__(self, table: XYs1d):
        self.x, y = np.asarray(table.xs, dtype=float), np.asarray(table.ys, dtype=float)
        cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(self.x))])
        self.cumulative, self.y = cumulative / cumulative[-1], y / cumulative[-1]
        live = np.flatnonzero(y > _GEANT4_ZERO)
        self.low = self.x[max(live[0] - 1, 0)]
        self.high = self.x[min(live[-1] + 1, self.x.size - 1)]

    def below(self, x):
        x = np.clip(x, self.x[0], self.x[-1])
        k = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, self.x.size - 2)
        step = x - self.x[k]
        slope = (self.y[k + 1] - self.y[k]) / (self.x[k + 1] - self.x[k])
        return self.cumulative[k] + step * (self.y[k] + 0.5 * slope * step)


def _between(a: _Sampled, b: _Sampled, share: float, x: np.ndarray) -> np.ndarray:
    """The cumulative Geant4 samples a *share* of the way from *a* to *b*."""
    low = a.low + share * (b.low - a.low)
    high = a.high + share * (b.high - a.high)
    u = (x - low) / (high - low)
    return ((1.0 - share) * a.below(a.low + u * (a.high - a.low))
            + share * b.below(b.low + u * (b.high - b.low)))


def tabulated(form) -> XYs2d:
    """The law as lin-lin tables, dense enough for Geant4's own interpolation."""
    energies = list(_incident(form))
    tables = {e: _spectrum(form, float(e)) for e in energies}
    sampled = {e: _Sampled(t) for e, t in tables.items()}
    pending = list(zip(energies[:-1], energies[1:]))
    while pending:
        a, b = pending.pop()
        middle = 0.5 * (a + b)
        if not a < middle < b:
            continue
        table = _spectrum(form, middle)
        exact = _Sampled(table)
        x = _SHARE * exact.x[-1]
        if np.max(np.abs(_between(sampled[a], sampled[b], 0.5, x) - exact.below(x))) \
                <= TABLE_TOLERANCE:
            continue
        tables[middle], sampled[middle] = table, exact
        if len(tables) > _MAX_INCIDENT:
            raise G4NDLUnsupportedError(f"a {type(form).__name__} needs more than "
                                        f"{_MAX_INCIDENT} incident energies, which is all "
                                        f"Geant4 holds")
        pending += [(a, middle), (middle, b)]
    out = XYs2d()
    out.function1ds.extend(tables[e] for e in sorted(tables))
    return out
