"""Covariances of the group probabilities of an energy spectrum.

An evaluation gives them on a mesh of outgoing energies, one matrix for each range of incident energies: at every
energy of the range the probabilities of the mesh deviate together by the same amounts, so an average inside one range
deviates by those too. Between ranges it says nothing. Inside an interval of the mesh a deviation is spread evenly
over the energy, as eq. 35.3 of the ENDF-6 manual has it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from ...algebra import overlap_fractions
from ..groups.integrals import checked_structure, checked_weight, on_the_ends, verified
from ..groups.weights import Weight
from .contribution import NEGLIGIBLE, ROUNDING
from .intervals import IntervalState

__all__ = ["SpectrumContribution", "SpectrumCovariance", "SpectrumRange"]

#: What eq. 35.1 of the ENDF-6 manual allows to the sum of a row, over the probability of its interval.
FORMAT = 1.0e-5
#: What the arithmetic is allowed, over the sum of the same terms without signs.
ARITHMETIC = 1.0e-12
#: A correlation above this is not one.
CORRELATION = 1.01


def half_digit(values) -> np.ndarray:
    """Half a unit of the last digit of some numbers, written with the fewest digits (up to seven) that give all of them."""
    size = np.abs(np.asarray(values, dtype=float))
    power = np.floor(np.log10(size, out=np.zeros_like(size), where=size > 0) + 1e-12)
    for digits in range(1, 8):
        unit = 10.0 ** (power - digits + 1)
        if np.all(np.abs(size - np.round(size / unit) * unit) <= 1e-10 * size):
            break
    return np.where(size > 0, 0.5 * unit, 0.0)


@dataclass(frozen=True)
class SpectrumRange:
    """What an evaluation gives of a spectrum for a range of incident energies, on its own mesh.

    Attributes
    ----------
    low, high : float
        The incident energies, in eV. Equal, it is about one energy and no average has it.
    bounds : ndarray
        The mesh of outgoing energies, in eV.
    covariance : ndarray
        Of the probabilities of its intervals, absolute, as the evaluation gives it.
    average : ndarray
        The probabilities, averaged over the range with a constant flux.
    outside : float
        The part of the spectrum that the mesh leaves out.
    """

    low: float
    high: float
    bounds: np.ndarray
    covariance: np.ndarray
    average: np.ndarray = None
    outside: float = 0.0

    @property
    def deviation(self) -> np.ndarray:
        """The standard deviation of every probability; ``nan`` where the variance is negative."""
        variance = np.diag(self.covariance)
        return np.sqrt(np.where(variance < 0, np.nan, variance))

    @property
    def relative_deviation(self) -> np.ndarray:
        """The same over the probability; ``nan`` where this is zero."""
        return np.divide(self.deviation, self.average, out=np.full(self.average.size, np.nan), where=self.average != 0)

    @property
    def unbalance(self) -> float:
        """The largest sum of a row over the probability of its interval, which eq. 35.1 of the ENDF-6 manual limits to 1e-5."""
        rows, some = np.abs(self.covariance.sum(axis=1)), self.average > 0
        return float((rows[some] / self.average[some]).max()) if some.any() else 0.0

    @property
    def normalised(self) -> bool:
        """Whether the rows add up to zero, as far as the format asks or as far as the digits of the numbers allow."""
        rows = np.abs(self.covariance.sum(axis=1))
        return bool(np.all(rows < FORMAT * self.average) or np.all(rows <= half_digit(self.covariance).sum(axis=1)))

    @cached_property
    def defects(self) -> tuple:
        """Why the matrix is not recommended; empty if it is."""
        out, variance = [], np.diag(self.covariance)
        if not self.covariance.any():
            return ("the matrix is null: the spectrum would have no uncertainty",)
        if not self.normalised:
            whole = float(self.covariance.sum())
            out.append(f"its rows do not add up to zero (up to {self.unbalance:.3g} of the probability, where the format allows {FORMAT:g})"
                       + (f": the integral of the spectrum would have a standard deviation of {np.sqrt(whole):.2g}" if whole > 0 else ""))
        most = self.average * (1 - self.average)
        if np.any(variance > CORRELATION * most):
            out.append(f"{np.sum(variance > CORRELATION * most)} variances are larger than a probability can have")
        if np.any(variance < 0):
            out.append(f"{np.sum(variance < 0)} variances are negative")
        scale = np.sqrt(np.maximum(variance, 0))
        entries = np.abs(self.covariance) > CORRELATION * np.outer(scale, scale)
        if entries.any():
            out.append(f"{entries.sum()} entries are larger than their variances allow")
        return tuple(out)

    @property
    def recommended(self) -> bool:
        """Whether the matrix has no defect that makes its numbers impossible."""
        return not self.defects

    @cached_property
    def notes(self) -> tuple:
        """What there is to know of the matrix, in sentences."""
        where = f"from {self.low:g} to {self.high:g} eV"
        out = [f"{where}: {d}; given as it is, not recommended" for d in self.defects]
        if self.covariance.any():
            values = np.linalg.eigvalsh(0.5 * (self.covariance + self.covariance.T))
            if values[0] < -ROUNDING * abs(values[-1]):
                out.append(f"{where}: the matrix is not positive semidefinite (eigenvalues from {values[0]:.3g} to {values[-1]:.3g}): given as it is")
        if self.low == 0:
            out.append(f"{where}: it starts at 0 eV, below any cross section; given as it is, and its average starts with the cross section")
        if self.outside > NEGLIGIBLE:
            out.append(f"{where}: {self.outside:.2g} of the spectrum is out of the mesh, and has no covariance")
        return tuple(out)


class SpectrumCovariance:
    """The covariances of the spectra of an evaluation, at one temperature.

    Returned by :meth:`~kika.endf.EndfProcessing.spectrum_covariance`.

    Parameters
    ----------
    stated : dict
        ``{MT: [(low, high, bounds, covariance), ...]}``.
    spectrum : callable
        ``spectrum(mt, edges, weight, bounds)``, a :class:`~kika.processing.groups.spectra.SpectrumIntegrals`.
    temperature : float
        In K.
    notes : sequence of str
        What could not be read.
    ends : tuple of float, optional
        The first and the last energy of the cross sections, in eV.

    Attributes
    ----------
    quantities : tuple of int
        The MT numbers with a covariance.
    temperature : float
        In K.
    notes : tuple of str
        What is not read of the evaluation.
    """

    def __init__(self, stated: Dict[int, list], spectrum: Callable, temperature: float, notes: Sequence[str] = (), ends=None):
        self._ends, self._stated, self.spectrum, self.temperature, self.notes = ends, stated, spectrum, temperature, tuple(notes)
        self.quantities, self._ranges = tuple(sorted(stated)), {}

    def ranges(self, mt: int = 18) -> Tuple[SpectrumRange, ...]:
        """What the evaluation gives, on its own mesh.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        tuple of SpectrumRange
            In order of incident energy.

        Raises
        ------
        KeyError
            The evaluation gives no covariance of that spectrum.
        """
        if mt not in self._ranges:
            self._ranges[mt] = tuple(self._range(mt, *one) for one in self._known(mt))
        return self._ranges[mt]

    def _known(self, mt):
        if mt not in self._stated:
            raise KeyError(f"the evaluation gives no covariance of the spectrum of MT{mt}")
        return self._stated[mt]

    def _range(self, mt, low, high, bounds, covariance):
        # One incident energy: the average over a sliver above it.
        edges = [low, high if high > low else low * (1 + 1e-9)]
        found = self.spectrum(mt, edges, Weight.constant(), bounds)
        # A range written from 0 eV starts before any cross section: the average is that of what there is.
        found = found.average[0] if low > 0 else found.integral[0] / found.production[0]
        return SpectrumRange(low, high, bounds, covariance, found[1:-1], float(found[0] + found[-1]))

    def groups(self, bounds, weight: Weight, incident=None) -> "SpectrumContribution":
        """The covariance of the group probabilities.

        Parameters
        ----------
        bounds : str or array_like
            The groups of outgoing energy, in eV, as in :meth:`~kika.endf.EndfProcessing.group_averages`.
        weight : ~kika.processing.groups.Weight
            The flux, over the incident energy.
        incident : str or array_like, optional
            The groups of incident energy, in eV. The same as *bounds* without it.

        Returns
        -------
        SpectrumContribution
        """
        over, rounded = on_the_ends(bounds if incident is None else incident, self._ends)
        out = SpectrumContribution(self, over, over if incident is None else checked_structure(bounds), checked_weight(weight))
        out.rounded = rounded
        return out


@dataclass
class _Groups:
    """The averages of one spectrum: by incident group, and what every range has of each."""

    average: np.ndarray
    shares: np.ndarray
    state: np.ndarray
    parts: Dict[int, np.ndarray] = field(default_factory=dict)


class SpectrumContribution:
    """The covariances of the group probabilities of the spectra of an evaluation.

    Returned by :meth:`SpectrumCovariance.groups`. A value is ``nan`` where the evaluation gives no covariance: in the
    incident groups that go over more than one of its ranges, and in the outgoing groups that its mesh does not cover.

    Parameters
    ----------
    source, edges, bounds, weight
        Set by :meth:`SpectrumCovariance.groups`; not meant to be given by hand.

    Attributes
    ----------
    edges, bounds : ndarray
        The incident and the outgoing groups, in eV.
    quantities : tuple of int
        The MT numbers with a covariance.
    checks : dict
        The largest error found by every check, over what it allows.
    rounded : tuple of (float, float)
        The incident bounds that missed an end of the evaluation by rounding, and the end that each is taken as.
    """

    def __init__(self, source: SpectrumCovariance, edges, bounds, weight):
        self._source, self.edges, self.bounds, self._weight = source, edges, bounds, weight
        self.quantities, self.checks, self._kept, self.rounded = source.quantities, {}, {}, ()

    def _record(self, found):
        for name, ratio in found.items():
            self.checks[name] = max(self.checks.get(name, 0.0), ratio)

    def _of(self, mt) -> _Groups:
        if mt not in self._kept:
            self._kept[mt] = self._made(mt)
        return self._kept[mt]

    def _made(self, mt):
        stated = self._source._known(mt)
        limits = np.array([x for low, high, _, _ in stated for x in (low, high)])
        ends = np.array([x for *_, mesh, _ in stated for x in mesh[[0, -1]]])
        cells = np.unique(np.r_[self.edges, limits[(limits > self.edges[0]) & (limits < self.edges[-1])]])
        fine = np.unique(np.r_[self.bounds, ends[(ends > self.bounds[0]) & (ends < self.bounds[-1])]])
        found = self._source.spectrum(mt, cells, self._weight, fine)
        group = np.searchsorted(self.edges, cells[:-1], side="right") - 1
        joined = found.join_bands(self.bounds).integral[:, 1:-1]
        size = self.edges.size - 1
        production = np.bincount(group, found.divisor, size)
        average = np.array([np.bincount(group, column, size) for column in joined.T]).T
        with np.errstate(divide="ignore", invalid="ignore"):
            average = average / production[:, None]
            shares = np.array([np.bincount(group, found.divisor * ((cells[:-1] >= low) & (cells[1:] <= high)), size) for low, high, _, _ in stated]).T
            shares = shares / production[:, None]

        # What the mesh of every range leaves out of every outgoing group, in its own cells.
        band = np.searchsorted(self.bounds, fine[:-1], side="right") - 1
        state = np.full((size, self.bounds.size - 1), IntervalState.NOT_GIVEN)
        for r, (low, high, mesh, _) in enumerate(stated):
            covered = (fine[:-1] >= mesh[0]) & (fine[1:] <= mesh[-1])
            some = np.bincount(band, covered, self.bounds.size - 1) > 0
            for g in np.flatnonzero(shares[:, r] > 0):
                here = found.integral[(group == g) & (cells[:-1] >= low) & (cells[1:] <= high), 1:-1].sum(axis=0)
                left = np.bincount(band, here * ~covered, self.bounds.size - 1)
                whole = left <= NEGLIGIBLE * np.bincount(band, here, self.bounds.size - 1)
                alone = self._alone(shares[g], r)
                state[g] = np.minimum(state[g], np.where(some & whole & alone, IntervalState.GIVEN,
                                                         np.where(some, IntervalState.PARTIAL, IntervalState.NOT_GIVEN)))
        return _Groups(average, shares, state)

    @staticmethod
    def _alone(shares, r) -> bool:
        return shares[r] >= 1 - NEGLIGIBLE and np.sum(shares > NEGLIGIBLE) == 1

    def _projected(self, mt, r) -> np.ndarray:
        """The matrix of a range on the outgoing groups, checked."""
        kept = self._of(mt).parts
        if r not in kept:
            _, _, mesh, stated = self._source._known(mt)[r]
            fractions = overlap_fractions(mesh, self.bounds)
            out, size = fractions @ stated @ fractions.T, fractions @ np.abs(stated) @ fractions.T
            allowed = ARITHMETIC * (size + size.max(initial=0.0) * np.finfo(float).eps)
            self._record(verified("covariance of a spectrum against its sum over cells", np.abs(out - self._by_cell(mesh, stated)), allowed, self.bounds))
            whole = overlap_fractions(mesh, np.unique(np.r_[mesh[[0, -1]], self.bounds[(self.bounds > mesh[0]) & (self.bounds < mesh[-1])]]))
            self._record(verified("sums of the rows of a spectrum", np.abs((whole @ stated @ whole.T).sum(axis=1) - whole @ stated.sum(axis=1)),
                                  ARITHMETIC * (whole @ np.abs(stated)).sum(axis=1), self.bounds))
            kept[r] = 0.5 * (out + out.T)
        return kept[r]

    def _by_cell(self, mesh, stated):
        """The same from the density of the covariance in the cells that both meshes make."""
        cells = np.unique(np.r_[mesh, self.bounds])
        low, width = cells[:-1], np.diff(cells)
        k, g = (np.searchsorted(x, low, side="right") - 1 for x in (mesh, self.bounds))
        live = np.flatnonzero((k >= 0) & (k < mesh.size - 1) & (g >= 0) & (g < self.bounds.size - 1))
        out = np.zeros((self.bounds.size - 1,) * 2)
        if live.size:
            k, g, width = k[live], g[live], width[live]
            density = stated[np.ix_(k, k)] / np.outer(np.diff(mesh)[k], np.diff(mesh)[k]) * np.outer(width, width)
            first = np.flatnonzero(np.r_[True, np.diff(g) > 0])
            out[np.ix_(g[first], g[first])] = np.add.reduceat(np.add.reduceat(density, first, axis=0), first, axis=1)
        return out

    def average(self, mt: int = 18) -> np.ndarray:
        """The probability of every outgoing group, a row per incident group.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        ndarray
            ``nan`` in an incident group without reactions.
        """
        return self._of(mt).average

    def shares(self, mt: int = 18) -> np.ndarray:
        """The part of the particles of every incident group that leaves in each range of the evaluation.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        ndarray
            A column per range. A row below one is about energies for which the evaluation gives nothing.
        """
        return self._of(mt).shares

    def state(self, mt: int = 18) -> np.ndarray:
        """What the evaluation gives of every probability.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        ndarray of IntervalState
            A row per incident group. ``PARTIAL`` where the group goes over several ranges, or over the end of a mesh.
        """
        return self._of(mt).state

    def covariance(self, mt: int = 18, group: int = 0, other: Optional[int] = None) -> np.ndarray:
        """The covariance between the outgoing groups.

        Parameters
        ----------
        mt : int
            One of ``quantities``.
        group, other : int
            The incident groups of the rows and of the columns; the same without *other*.

        Returns
        -------
        ndarray
            Absolute; ``nan`` where it is not given, as between incident groups of different ranges.

        Raises
        ------
        KeyError
            The evaluation gives no covariance of that spectrum.
        """
        kept, other = self._of(mt), group if other is None else other
        out = np.full((self.bounds.size - 1,) * 2, np.nan)
        at = [np.flatnonzero(kept.state[g] == IntervalState.GIVEN) for g in (group, other)]
        if all(a.size for a in at):
            first, second = (int(np.argmax(kept.shares[g])) for g in (group, other))
            if first == second:
                here = np.ix_(*at)
                out[here] = self._projected(mt, first)[here]
        return out

    def deviation(self, mt: int = 18) -> np.ndarray:
        """The standard deviation of every probability.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        ndarray
            A row per incident group; ``nan`` where it is not given or the variance is negative.
        """
        kept = self._of(mt)
        out = np.full(kept.average.shape, np.nan)
        for g in np.flatnonzero((kept.state == IntervalState.GIVEN).any(axis=1)):
            variance = np.diag(self._projected(mt, int(np.argmax(kept.shares[g]))))
            given = (kept.state[g] == IntervalState.GIVEN) & (variance >= 0)
            out[g, given] = np.sqrt(variance[given])
        return out

    def relative_deviation(self, mt: int = 18) -> np.ndarray:
        """The standard deviation over the probability; ``nan`` where this is zero.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        ndarray
        """
        value, average = self.deviation(mt), self.average(mt)
        return np.divide(value, average, out=np.full(value.shape, np.nan), where=average > 0)

    def deviation_between(self, mt: int = 18) -> Tuple[np.ndarray, np.ndarray]:
        """Where an incident group goes over several ranges, the deviation if they were independent and if they went together.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        tuple of ndarray
            Neither is of the evaluation, which does not say how its ranges are correlated. Both are :meth:`deviation` where a
            group is in one range, and ``nan`` where a part of it has no covariance.
        """
        kept = self._of(mt)
        shape = kept.average.shape
        square, linear, unknown = np.zeros(shape), np.zeros(shape), kept.shares.sum(axis=1) < 1 - NEGLIGIBLE
        for r, (_, _, mesh, _) in enumerate(self._source._known(mt)):
            some = np.flatnonzero(kept.shares[:, r] > NEGLIGIBLE)
            if some.size:
                variance = np.diag(self._projected(mt, r)).copy()
                variance[(variance < 0) | (self.bounds[1:] <= mesh[0]) | (self.bounds[:-1] >= mesh[-1])] = np.nan
                part = kept.shares[some, r][:, None] * np.sqrt(variance)
                square[some] += part ** 2
                linear[some] += part
        out = np.sqrt(square), linear
        for value in out:
            value[unknown | ~np.isfinite(kept.shares.sum(axis=1))] = np.nan
        return out

    def cuts(self, mt: int = 18) -> np.ndarray:
        """Where a limit of an outgoing group is inside an interval of the mesh.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        ndarray of bool
            A row per incident group. There the deviation follows from spreading that of the interval evenly over the energy.
        """
        kept = self._of(mt)
        out = np.zeros(kept.average.shape, dtype=bool)
        for r, (_, _, mesh, _) in enumerate(self._source._known(mt)):
            fractions = overlap_fractions(mesh, self.bounds)
            out[kept.shares[:, r] > 0] |= ((fractions > 0) & (fractions < 1)).any(axis=1)
        return out

    def recommended(self, mt: int = 18) -> np.ndarray:
        """Whether the matrix of every incident group is one that a spectrum can have.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        ndarray of bool
            See :attr:`SpectrumRange.defects`. False where no covariance is given.
        """
        kept, good = self._of(mt), np.array([r.recommended for r in self._source.ranges(mt)])
        given = (kept.state == IntervalState.GIVEN).any(axis=1)
        return given & good[np.argmax(np.nan_to_num(kept.shares), axis=1)]

    def notes(self, mt: int = 18) -> tuple:
        """What there is to know of the covariance of a spectrum, in sentences.

        Parameters
        ----------
        mt : int
            One of ``quantities``.

        Returns
        -------
        tuple of str
        """
        kept, out = self._of(mt), []
        several = np.flatnonzero(np.sum(kept.shares > NEGLIGIBLE, axis=1) > 1)
        if several.size:
            out.append(f"{several.size} incident groups go over more than one range, and the evaluation does not say how the ranges are "
                       "correlated: not given (deviation_between has the two extremes)")
        lacking = np.flatnonzero(kept.shares.sum(axis=1) < 1 - NEGLIGIBLE)
        if lacking.size:
            out.append(f"{lacking.size} incident groups have energies for which the evaluation gives no covariance: not given")
        cut = self.cuts(mt).any(axis=0).sum()
        if cut:
            out.append(f"{cut} outgoing groups cut an interval of the mesh: its deviation is spread evenly over the energy")
        for r, one in enumerate(self._source.ranges(mt)):
            if np.any(kept.shares[:, r] > NEGLIGIBLE):
                out += one.notes
        return tuple(out)
