"""The energies of what a reaction emits, per outgoing band and incident group.

Every law of outgoing energy is one of three things, whatever file states it:
tables at some incident energies (:class:`Tables`), one energy that is fixed or
moves with the incident one (:class:`Line`), or a formula whose parameters
depend on the incident energy (:class:`Formula`, :class:`PhaseSpace`). Each one
is a probability: it is divided by its own integral at every incident energy.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, List, Sequence, Tuple

import numpy as np

from ...algebra import (HISTOGRAM, LINLIN, LINLOG, group_integrals, interpolation_integrals, smooth_integrals,
                        unit_base_band_integrals)
from .integrals import GroupIntegrals, GroupState, ReactionRate, checked_structure

__all__ = ["Emission", "Formula", "Line", "PhaseSpace", "SpectrumIntegrals", "Table", "Tables", "spectrum_groups"]

#: Unit base in the outgoing energy, as ENDF-6 codes it.
UNIT_BASE = 22
#: Rounding allowed to the sum of the bands, over the production of the group.
CLOSURE = 1.0e-10
#: Argument past which an exponential tail is left out.
TAIL = 690.0

_X, _W = np.polynomial.legendre.leggauss(10)


@dataclass(frozen=True)
class SpectrumIntegrals(GroupIntegrals):
    """The production of one kind of particle per incident group and outgoing band.

    ``integral`` has two more columns than there are bands: the first is what is
    emitted below the first bound and the last what is emitted above the last, so
    a row adds up to the production. ``average`` is the probability of each band.

    Attributes
    ----------
    bounds : numpy.ndarray
        The bounds of the bands, in eV.
    clipped : int
        Incident energies whose table has a negative density, taken as zero.
    """

    bounds: np.ndarray = None
    clipped: int = 0

    def join_bands(self, bounds) -> "SpectrumIntegrals":
        """The same with bands whose bounds are all among those of this one.

        Raises
        ------
        ValueError
            If a bound is not.
        """
        bounds = checked_structure(bounds)
        at = np.searchsorted(self.bounds, bounds)
        if at[-1] >= self.bounds.size or np.any(self.bounds[at] != bounds):
            raise ValueError("bands can only be joined at bounds that the spectrum holds")
        starts = np.r_[0, at + 1]
        return replace(self, bounds=bounds, **{name: np.add.reduceat(getattr(self, name), starts, axis=1)
                                               for name in ("integral", "size", "error")})


@dataclass
class Table:
    """A density of outgoing energy at one incident energy: ``lines`` leading points that are probabilities, and a table."""

    energy: float
    x: np.ndarray
    y: np.ndarray
    laws: object = LINLIN
    lines: int = 0


@dataclass
class Tables:
    """Densities at some incident energies, in regions with one interpolation law each.

    ``law`` is an ENDF-6 code: 1, 2 and 3 read the density at a fixed outgoing
    energy, 22 by unit base.
    """

    regions: List[Tuple[int, List[Table]]]
    what: str = "spectrum"


@dataclass
class Line:
    """The energy ``start + slope * incident energy``."""

    start: float
    slope: float = 0.0


@dataclass
class Formula:
    """A density ``shape(outgoing energy, *parameters)`` between 0 and ``E - threshold``.

    ``parameters(E)`` gives one array per parameter. ``nodes`` are the incident
    energies where one is not smooth, the first and the last its range, and
    ``marks`` the outgoing energies where the shape is not. ``scale`` is an
    energy over which the shape changes little more than an exponential does over
    its unit, and ``top`` one past which it is negligible.
    """

    shape: Callable
    parameters: Callable
    nodes: np.ndarray
    scale: float
    top: float
    threshold: float = -np.inf
    marks: Sequence[float] = ()
    norm: Callable = None
    what: str = "spectrum"


@dataclass
class PhaseSpace:
    """The energy of one of ``bodies`` particles that share ``E * share + energy`` in the centre of mass (MF6 LAW=6).

    ``part`` is the largest fraction of it that the particle can take.
    """

    bodies: int
    share: float
    energy: float
    part: float


@dataclass
class Emission:
    """How many particles leave, as factors of the reaction rate, and their energies.

    ``factors`` are tables ``(energies, values, laws)`` or functions of the energy.
    """

    factors: Tuple
    law: object
    #: Where the law is known, when that is less than what it states itself.
    range: Tuple[float, float] = field(default=(-np.inf, np.inf))


def spectrum_groups(rate: ReactionRate, emissions: Sequence[Emission], bounds) -> SpectrumIntegrals:
    """The integral of ``rate * yield * probability`` per incident group and band of outgoing energy.

    Parameters
    ----------
    rate : ReactionRate
        The cross section and the weight.
    emissions : sequence of Emission
        What is added up.
    bounds : array_like
        Bounds of the bands, in eV.

    Returns
    -------
    SpectrumIntegrals
        Its ``divisor`` is the production.

    Raises
    ------
    ValueError
        If a law has no probability at an incident energy where particles are produced.
    ArithmeticError
        If the bands of a group do not add up to its production.
    """
    work = _Work(rate, checked_structure(bounds))
    for emission in emissions:
        work.add(emission)
    return work.result()


class _Work:
    def __init__(self, rate, bounds):
        self.rate, self.bounds = rate, bounds
        self.cells, self.bands = rate.edges.size - 1, bounds.size + 1
        self.integral, self.error = np.zeros((2, self.cells, self.bands))
        self.divisor, self.covered = np.zeros((2, self.cells))
        self.clipped = 0
        self._yields = {}

    def result(self):
        rows = self.integral.sum(axis=1)
        off = np.abs(rows - self.covered)
        if np.any(off > CLOSURE * np.abs(self.covered)):
            i = int(np.argmax(off / np.where(self.covered > 0, self.covered, np.inf)))
            raise ArithmeticError(f"the bands of the group from {self.rate.edges[i]:g} eV add up to {rows[i]:.12g} and "
                                  f"its production is {self.covered[i]:.12g}")
        out = self.rate.result(self.integral, np.abs(self.integral), self.error, self.divisor, self.covered)
        return SpectrumIntegrals(**{k: getattr(out, k) for k in out.__dataclass_fields__}, bounds=self.bounds,
                                 clipped=self.clipped)

    def add(self, emission):
        law = emission.law
        if isinstance(law, Line):
            return self._line(emission.factors, law)
        whole = self.rate.times(emission.factors).integrals(self.rate.edges)[0]
        self.divisor += whole
        return {Tables: self._tables, Formula: self._formula, PhaseSpace: self._phase_space}[type(law)](
            emission.factors, law)

    def _cover(self, factors, lo, hi):
        self.covered += self.rate.between(factors, lo, hi)

    # Lines ------------------------------------------------------------

    def _line(self, factors, line):
        crossings = np.zeros(0)
        if line.slope:
            crossings = (self.bounds - line.start) / line.slope
            crossings = crossings[(crossings > self.rate.edges[0]) & (crossings < self.rate.edges[-1])]
        mesh = np.unique(np.r_[self.rate.edges, crossings])
        values = self._produced(factors, mesh)
        inside = mesh[:-1] + 0.5 * np.diff(mesh)
        at = line.start + line.slope * inside
        band = np.searchsorted(self.bounds, at, side="right") - (at == self.bounds[-1])
        cell = np.searchsorted(self.rate.edges, inside, side="right") - 1
        np.add.at(self.integral, (cell, band), values)
        np.add.at(self.error, (cell, band), 1e-11 * np.abs(values))
        total = np.bincount(cell, values, self.cells)
        self.divisor += total
        self.covered += total

    def _produced(self, factors, mesh):
        """The production per cell of *mesh*, which holds the structure."""
        plain = self.rate.times()
        if len(factors) == 1 and not callable(factors[0]):
            x, y, laws = factors[0]
            laws = np.broadcast_to(np.asarray(laws, dtype=int), (len(x) - 1,))
            if np.all(laws <= LINLOG):
                key = np.asarray(x).tobytes(), laws.tobytes(), mesh.tobytes()
                if key not in self._yields:
                    self._yields[key] = interpolation_integrals(plain, x, laws, mesh)
                return self._yields[key] @ np.asarray(y, dtype=float)
        measure = self.rate.times(factors)
        lo, hi = np.clip(mesh[:-1], *measure.range), np.clip(mesh[1:], *measure.range)
        some = np.flatnonzero(lo < hi)
        out = np.zeros(mesh.size - 1)
        out[some] = measure.integrate(lambda i, a, q: np.ones(q.shape), lo[some], hi[some], 1.0)[0]
        return out

    # Tables -----------------------------------------------------------

    def _tables(self, factors, law):
        nodes = np.concatenate([[t.energy for t in tables] for _, tables in law.regions])
        measure = self.rate.times(factors, nodes)
        for code, tables in law.regions:
            e = np.array([t.energy for t in tables])
            self._cover(factors, e[0], e[-1])
            laws = np.full(e.size - 1, LINLIN if code == UNIT_BASE else code)
            hats = interpolation_integrals(measure, e, laws, self.rate.edges)
            needed = np.asarray(abs(hats).sum(axis=0)).ravel() > 0
            made = [self._normalised(t, needed[k], law.what) for k, t in enumerate(tables)]
            lines, masses = (np.array([m[k] for m in made]) for k in (0, 1))
            if code != UNIT_BASE:
                self._reading(hats, lines + masses)
                continue
            self._reading(hats, lines)
            wide = np.array([m[2] is not None for m in made])
            pairs = np.flatnonzero(wide[:-1] & wide[1:])
            for i in np.flatnonzero(~(wide[:-1] & wide[1:]) & (np.diff(e) > 0)):
                self._reading(interpolation_integrals(measure, e[i:i + 2], LINLIN, self.rate.edges), masses[i:i + 2])
            if pairs.size:
                spare = next(m[2] for m in made if m[2] is not None)
                values, errors = unit_base_band_integrals(measure, e, [m[2] or spare for m in made], pairs, self.bounds,
                                                          self.rate.edges)
                self.integral += values
                self.error += errors

    def _reading(self, hats, masses):
        values = hats @ masses
        self.integral += values
        self.error += 1e-11 * np.abs(values)

    def _normalised(self, table, needed, what):
        """The lines and the continuum of a table per band, and the continuum as a table, over their sum."""
        nd = table.lines
        x, y = np.asarray(table.x, dtype=float), np.asarray(table.y, dtype=float)
        if np.any(y < 0):
            self.clipped += 1
            y = np.maximum(y, 0.0)
        lines, mass = np.zeros((2, self.bands))
        at = np.searchsorted(self.bounds, x[:nd], side="right") - (x[:nd] == self.bounds[-1])
        np.add.at(lines, at, y[:nd])
        x, y, laws = x[nd:], y[nd:], table.laws if np.ndim(table.laws) == 0 else np.asarray(table.laws)[nd:]
        if x.size > 1:
            mass = group_integrals(x, y, laws, np.r_[min(x[0], self.bounds[0]), self.bounds, max(x[-1], self.bounds[-1])])
        total = lines.sum() + mass.sum()
        if not (np.isfinite(total) and total > 0):
            if needed:
                raise ValueError(f"{what}: no probability at an incident energy of {table.energy:g} eV, where particles "
                                 "are produced")
            total = np.inf
        wide = x.size > 1 and x[-1] > x[0] and np.isfinite(total)
        return lines / total, mass / total, (x, y / total, laws) if wide else None

    # Formulas ---------------------------------------------------------

    def _formula(self, factors, law):
        lo = max(law.nodes[0], law.threshold)
        cuts = law.nodes
        if np.isfinite(law.threshold):
            cuts = np.r_[cuts, law.threshold, law.threshold + self.bounds]
        self._smooth(factors, _Bands(law, self.bounds), np.unique(np.clip(cuts, lo, law.nodes[-1])))

    def _phase_space(self, factors, law):
        start = -law.energy / law.share
        cuts = (self.bounds / law.part - law.energy) / law.share
        top = max(self.rate.edges[-1], start)
        self._smooth(factors, _PhaseSpaceBands(law, self.bounds),
                     np.unique(np.clip(np.r_[cuts, self.rate.edges[0]], max(start, 0.0), top)))

    def _smooth(self, factors, masses, cuts):
        self._cover(factors, cuts[0], cuts[-1])
        measure = self.rate.times(factors)

        def function(k, start, past):
            e = start[:, None] + past
            return masses(e.ravel()).reshape(e.shape + (self.bands,))

        values, errors = smooth_integrals(measure, cuts, function, self.bands, self.rate.edges)
        self.integral += values
        self.error += errors


class _Bands:
    """The part of a :class:`Formula` in every band at any incident energies, by quadrature in the speed."""

    def __init__(self, law, bounds):
        self.law = law
        ends = np.unique(np.clip(np.r_[0.0, bounds, law.marks, law.top], 0.0, law.top))
        root = np.sqrt(ends)
        parts = np.maximum(np.ceil(np.diff(root) / (0.6 * np.sqrt(law.scale))).astype(int), 1)
        fine = np.concatenate([a + (b - a) * np.arange(n) / n for a, b, n in zip(root, root[1:], parts)] + [root[-1:]])
        self.lo, self.hi = fine[:-1], fine[1:]
        middle = (0.5 * (self.lo + self.hi)) ** 2
        self.first = np.searchsorted(np.searchsorted(bounds, middle, side="right"), np.arange(bounds.size + 1))
        self.block = max(int(2e6 / (self.lo.size * _X.size)), 1)

    def __call__(self, e):
        return np.concatenate([self._some(e[i:i + self.block]) for i in range(0, e.size, self.block)])

    def _some(self, e):
        law = self.law
        given = [np.asarray(p)[:, None, None] for p in law.parameters(e)]
        lo, hi = self.lo[None], self.hi[None]
        if np.isfinite(law.threshold):
            end = np.sqrt(np.maximum(e - law.threshold, 0.0))[:, None]
            lo, hi = np.minimum(lo, end), np.minimum(hi, end)
        half = 0.5 * (hi - lo)
        root = lo[..., None] + half[..., None] * (_X + 1.0)
        part = np.einsum("nsq,q->ns", law.shape(root * root, *given) * root, 2.0 * _W) * half
        mass = np.add.reduceat(np.c_[part, np.zeros(e.size)], self.first, axis=1) * (np.diff(np.r_[self.first, self.lo.size]) > 0)
        whole = part.sum(axis=1)
        if law.norm is not None:
            closed = np.array([law.norm(x) for x in e])
            wrong = np.abs(whole - closed) > 1e-10 * closed
            if np.any(wrong & (closed > 0)):
                i = int(np.argmax(wrong))
                raise ArithmeticError(f"{law.what}: its integral at {e[i]:g} eV is {whole[i]:.12g} by quadrature and "
                                      f"{closed[i]:.12g} in closed form")
        return mass / np.where(whole > 0, whole, 1.0)[:, None]


class _PhaseSpaceBands:
    """The part of :class:`PhaseSpace` in every band: a beta distribution of the fraction of the largest energy."""

    def __init__(self, law, bounds):
        self.law, self.bounds = law, np.r_[0.0, bounds, np.inf]

    def __call__(self, e):
        from scipy.special import betainc, betaincc

        law = self.law
        largest = law.part * np.maximum(law.share * e + law.energy, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.clip(np.nan_to_num(self.bounds / largest[:, None], nan=0.0, posinf=1.0), 0.0, 1.0)
        a, b = 1.5, 1.5 * law.bodies - 3.0
        low, high = betainc(a, b, x), betaincc(a, b, x)
        return np.where(x[:, :-1] < 0.5, np.diff(low, axis=1), -np.diff(high, axis=1))
