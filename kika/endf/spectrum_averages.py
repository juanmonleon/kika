"""The spectrum averages of a nuclide, as the cross section of the reaction and its neutrons move them.

The probability of an outgoing group, averaged over the incident energies of a group, is weighed by the neutrons that the
reaction makes. A deviation of either of the two factors of that rate moves the average, although no probability moves.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Callable, Dict

import numpy as np

from ..algebra import LINLIN, evaluate
from ..processing.covariances.angular import AngularAverages, Family
from ..processing.covariances.shapes import Shapes, shapes_of
from ..processing.groups.integrals import checked_structure, flux_groups

__all__ = ["Emitted", "NuclideAverages", "Shape"]

#: What moves the average of a spectrum, besides its probabilities.
FISSION, NEUTRONS = "fission", "neutrons"
SPECTRUM = "spectrum"


def is_spectrum(quantity) -> bool:
    """Whether a quantity is the spectrum of an incident group, ``(MT, "spectrum", g)``."""
    return isinstance(quantity, tuple) and len(quantity) == 3 and quantity[1] == SPECTRUM


@dataclass(frozen=True)
class Shape:
    """One of the functions of the incident energy that make up the probabilities of a spectrum; the last one is one everywhere."""

    mt: int
    index: int


@dataclass(frozen=True)
class Emitted:
    """The neutrons of a reaction, for the averages of their spectrum.

    Parameters
    ----------
    number : int
        The MT number of how many there are.
    probabilities : callable
        ``probabilities(energies, bounds)``: a row per energy, with what is out of the bounds in the first and last columns.
    below : float
        The energy, in eV, up to which the resonance parameters move the cross section.
    """

    number: int
    probabilities: Callable
    below: float


class NuclideAverages(AngularAverages):
    """:class:`~kika.processing.covariances.angular.AngularAverages` with the :class:`Shape` of the spectra among its quantities.

    The average of one is, in every group, that over the incident group of the spectrum that holds it. Its deviation
    is what the group puts in that of the incident group: the sum over its groups is the whole.

    Parameters
    ----------
    emitted : dict
        ``{MT: Emitted}``.
    bounds : array_like
        The outgoing groups, in eV.
    incident : array_like
        The incident groups of the spectra, in eV, all of them among the edges.
    """

    def __init__(self, *arguments, emitted: Dict[int, Emitted], bounds, incident, **options):
        super().__init__(*arguments, **options)
        self.emitted, self.bounds, self.incident = emitted, bounds, checked_structure(incident)
        self.starts = np.searchsorted(self.edges, self.incident)
        if self.starts[-1] >= self.edges.size or np.any(self.edges[self.starts] != self.incident):
            raise ValueError("the incident groups of a spectrum start and end at energies of the groups of the cross sections")

    @cached_property
    def holds(self) -> np.ndarray:
        """The incident group of every group, or -1."""
        out = np.searchsorted(self.incident, self.edges[:-1], side="right") - 1
        return np.where(out < self.incident.size - 1, out, -1)

    def shapes(self, mt) -> Shapes:
        """The functions that make up the probabilities of a spectrum."""
        def make():
            x, y = self.table(mt)[:2]
            live = np.flatnonzero(np.asarray(y) != 0)
            if not live.size or x[live[0]] >= self.edges[-1] or x[live[-1]] <= self.edges[0]:
                return Shapes(self.edges[[0, -1]], np.empty((2, 0)), np.empty((0, self.bounds.size + 1)), 0)
            low, high = max(x[max(live[0] - 1, 0)], self.edges[0]), min(x[min(live[-1] + 1, len(x) - 1)], self.edges[-1])
            inside = self.edges[(self.edges > low) & (self.edges < high)]
            return shapes_of(lambda e: self.emitted[mt].probabilities(e, self.bounds), np.r_[low, inside, high], self.emitted[mt].below)
        return self._once(("shapes", mt), make)

    def names(self, mt, moved_by_resonances=False) -> list:
        """Every :class:`Shape` of a spectrum but the last."""
        found = self.shapes(mt)
        return [Shape(mt, k) for k in range(found.low if moved_by_resonances else len(found.shapes))]

    def whole(self, mt) -> Shape:
        """The :class:`Shape` that is one everywhere."""
        return Shape(mt, len(self.shapes(mt).shapes))

    def table(self, quantity):
        if not isinstance(quantity, Shape):
            return super().table(quantity)
        found = self.shapes(quantity.mt)
        if quantity.index == len(found.shapes):
            return found.energies[[0, -1]], np.ones(2), LINLIN
        return found.energies, found.values[:, quantity.index], LINLIN

    def together(self, names) -> tuple:
        """Some shapes times the number of neutrons, ``(function, marks)``: a column each, smooth between the marks."""
        number = self.table(self.emitted[names[0].mt].number)
        tables = [self.table(q) for q in names]

        def function(energies):
            at = np.ravel(energies)
            return (np.stack([evaluate(*t, at) for t in tables], axis=-1) * evaluate(*number, at)[:, None]).reshape(*np.shape(energies), len(tables))
        return function, np.unique(np.concatenate([number[0], *(t[0] for t in tables)]))

    def average(self, quantity):
        if not isinstance(quantity, Shape):
            return super().average(quantity)

        def make():
            mt = quantity.mt
            made = super(NuclideAverages, self).average(self.emitted[mt].number)
            value, size = self._integral(self.edges, (mt, self.emitted[mt].number, quantity))
            inside = self.holds >= 0

            def over(values):
                return np.where(inside, np.add.reduceat(np.r_[values, 0.0], np.r_[self.starts[:-1], self.starts[-1]])[:-1][self.holds], 0.0)
            return replace(made, integral=over(value), size=over(size), error=1e-11 * over(size), divisor=over(made.integral), covered=over(made.integral), checks={})
        return self._once(("average", quantity), make)

    def flux(self) -> np.ndarray:
        """The integral of the flux over every group."""
        return self._once(("flux",), lambda: flux_groups(self.edges, self.weight))

    def _family(self, mt) -> Family:
        """Every :class:`Shape` of a spectrum. None is above one: each is a row of probabilities along a unit direction."""
        def make():
            found = self.shapes(mt)
            values = np.column_stack([found.values, np.ones(found.energies.size)])
            slopes = np.diff(values, axis=0) / np.diff(found.energies)[:, None]

            def function(start, past):
                at = np.searchsorted(found.energies, start, side="right") - 1
                return values[at][:, None] + ((start - found.energies[at])[:, None] + past)[..., None] * slopes[at][:, None]
            return Family(("shapes", mt), found.energies, function, values.shape[1])
        return self._once(("shape family", mt), make)

    def _integral(self, cells, names, times=1):
        shape = next((q for q in names if isinstance(q, Shape)), None)
        if shape is None:
            return super()._integral(cells, names, times)
        others = tuple(q for q in names if q != shape)
        values, size = self._once(("shapes", shape.mt, cells.tobytes(), others, times),
                                  lambda: self._integrals_of(cells, others, (self._family(shape.mt),), times))
        return values[:, shape.index], size

    def _whole(self, quantity, names):
        if any(isinstance(q, Shape) for q in names):
            return self._integral(self.edges, names)[0]
        return super()._whole(quantity, names)

    def _averaged_over(self, quantity):
        return (self.incident, self.holds) if isinstance(quantity, Shape) else super()._averaged_over(quantity)

    def _parts(self, quantity, part):
        if not isinstance(quantity, Shape):
            return super()._parts(quantity, part)
        mt, number, found = quantity.mt, self.emitted[quantity.mt].number, self.average(quantity)
        one = ((self.holds >= 0) & self.moves_with_rate(quantity)).astype(float)
        less = -np.divide(found.integral, found.divisor, out=np.zeros(one.size), where=(found.divisor != 0) & (one > 0))
        moved = {FISSION: (mt, ((one, (number, quantity)), (less, (number,)))), NEUTRONS: (number, ((one, (mt, quantity)), (less, (mt,))))}
        return [piece for name, piece in moved.items() if part in (None, "weight", name)]
