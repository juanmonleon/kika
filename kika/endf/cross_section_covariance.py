"""The covariance of the cross sections of a processing run: that of File 33 and that of the resonance parameters, added."""
from __future__ import annotations

from typing import Hashable, Optional

import numpy as np

from ..processing.covariances import NU, IntervalContribution, IntervalCovariance, IntervalState, PairState
from ..processing.covariances.intervals import EVERYWHERE, _common, _covers, _joined, _outside
from ..processing.groups.integrals import flux_groups
from .interval_covariance import stated_and_tables
from .resonance_covariance import RELIABLE, CovarianceState, combined_index
from .writers.redundant import resolve_sum_components

__all__ = ["CombinedCovariance", "CombinedContribution"]


def cross_section_covariance(run, temperature: float) -> "CombinedCovariance":
    """What :meth:`~kika.endf.EndfProcessing.cross_section_covariance` gives."""
    stated, table, _ = stated_and_tables(run, temperature)
    return CombinedCovariance(stated, table, temperature, run.resonance_covariance())


class CombinedCovariance(IntervalCovariance):
    """The covariances of the cross sections of an evaluation, at one temperature.

    Returned by :meth:`~kika.endf.EndfProcessing.cross_section_covariance`. In a resolved range
    with a covariance of the resonance parameters (File 32) it is that plus the covariance of
    File 33; elsewhere it is that of File 33, or that of File 32 in an unresolved range that File 33
    leaves out and the parameters describe. The cross sections are infinitely dilute. The neutrons
    per fission (File 31) take both through the fission rate that weighs them.
    The productions of File 40 are not here: they are asked of
    :meth:`~kika.endf.EndfProcessing.interval_covariance`.

    Parameters
    ----------
    stated, table, temperature, resonances
        Set by :meth:`~kika.endf.EndfProcessing.cross_section_covariance`; not meant to be given by hand.

    Attributes
    ----------
    quantities : tuple of int
        The MT numbers with a covariance.
    resonances : ResonanceCovariance
        The part of the resonance parameters.
    """

    def __init__(self, stated, table, temperature, resonances):
        super().__init__(stated, table, temperature)
        self.resonances = resonances
        #: File 33 alone.
        self._stated_part = IntervalCovariance(stated, table, temperature)
        self._stated_part._checked = self._checked
        own = [q for q in self.quantities if isinstance(q, int)]
        self.quantities = tuple(sorted({*own, *(mt for r in resonances.regions for mt in r.states)}))
        #: By region, the reactions of its derivatives that make up each quantity.
        self._parts = [self._shares(region) for region in resonances.regions]
        self._beside, self._silent = self._coverage()

    def _shares(self, region):
        """``{quantity: reactions of File 32 that it is the sum of}``, None where only a part of one of them is known to be."""
        own, out = set(region.states) - {1}, {mt: (mt,) for mt in region.states}
        for q in self.quantities:
            if q in out or q in NU:
                continue
            found = own.intersection(self.stated.members.get(q, ())) or resolve_sum_components(q, own)
            if found:
                out[q] = tuple(sorted(found))
            elif any(q in resolve_sum_components(mt, self.quantities) for mt in own):
                out[q] = None
        return out

    def _coverage(self):
        """``{quantity: (given, unknown)}`` of File 32, and ``{quantity: ranges}`` where it is given and File 33 states nothing."""
        given, unknown, silent = {}, {}, {}
        for region, shares in zip(self.resonances.regions, self._parts):
            window = np.array([[region.low, region.high]])
            for q, parts in shares.items():
                states = {CovarianceState.NOT_GIVEN} if parts is None else {region.states[p] for p in parts}
                if not region.resolved and q not in region.states and self._live(q, region.low, region.high):
                    continue
                if CovarianceState.NOT_GIVEN in states:
                    unknown.setdefault(q, []).append((region.low, region.high))
                elif CovarianceState.GIVEN in states:
                    given.setdefault(q, []).append((region.low, region.high))
                    for low, high in _common(window, _outside(EVERYWHERE, self._stated_on(q))):
                        # Another reaction of the resonances has something there: this one is not without it.
                        lost = region.resolved and any(self._live(p, low, high) for p in shares if p != q)
                        (unknown if lost else silent).setdefault(q, []).append((low, high))
        return {q: (given.get(q, ()), unknown.get(q, ())) for q in {*given, *unknown}}, silent

    def _stated_on(self, quantity):
        """Where File 33 states something of a quantity, a zero included."""
        return _joined([*self.stated.domain(quantity), *((r.low, r.high) for r in self.stated.sums.get(quantity, ()))])

    def _live(self, quantity, low, high) -> bool:
        """Whether File 33 states a variance of a quantity between two energies that is not zero."""
        def inside(mesh):
            return (mesh[:-1] < high) & (mesh[1:] > low)

        stated = self.stated
        return (any(np.any(np.diag(c.matrix)[inside(c.rows)]) for c in stated.blocks.get((quantity, quantity), ()))
                or any(np.any(s.values[inside(s.mesh)]) for s in stated.short.get(quantity, ()))
                or any(self._live(q, max(low, a), min(high, b)) for a, b, basis in stated.segments(quantity)
                       if quantity in stated.sums and max(low, a) < min(high, b) for q in basis or () if q != quantity))

    def _meshes(self, quantity, other):
        out = super()._meshes(quantity, other)
        ends = [np.array([r.low, r.high]) for r, parts in zip(self.resonances.regions, self._parts)
                if any(self._gives(r, parts, q) for q in (quantity, other))]
        return out + ends

    @staticmethod
    def _gives(region, shares, quantity) -> bool:
        parts = shares.get(quantity)
        return bool(parts) and any(region.states[p] == CovarianceState.GIVEN for p in parts)

    def _answer(self, averages) -> "CombinedContribution":
        return CombinedContribution(self, averages)

    def largest_correlation(self, quantity: Hashable):
        """As :meth:`~kika.processing.covariances.IntervalCovariance.largest_correlation`, of File 33 alone.

        Parameters
        ----------
        quantity : int
            One of ``quantities``.

        Returns
        -------
        tuple of (float, int)
        """
        return self._stated_part.largest_correlation(quantity) if quantity in self._stated_part.quantities else (0.0, 0)


class CombinedContribution(IntervalContribution):
    """The covariances of averaged cross sections, those of Files 32 and 33 added.

    Returned by :meth:`CombinedCovariance.groups` and :meth:`CombinedCovariance.intervals`.
    A value is ``nan`` where one of the two should have a covariance and does not.

    Parameters
    ----------
    source, averages
        Set by :class:`CombinedCovariance`; not meant to be given by hand.

    Attributes
    ----------
    edges : ndarray
        The groups, in eV.
    temperature : float
        In K.
    quantities : tuple of int
        The MT numbers with a covariance.
    """

    def __init__(self, source, averages):
        super().__init__(source, averages)
        self._kept = None

    @property
    def _resonances(self):
        """The part of File 32 and, by region, its derivatives with those of the sums and of the neutrons per fission."""
        if self._kept is None:
            averages, weight = self._averages, self._averages.weight
            weighing = self._weighed()
            numbers = [q for names, _ in weighing for q in names]
            found, weighed = self._source.resonances._over_groups(self.edges, weight, self.temperature, [by for _, by in weighing])
            shares = {id(r): s for r, s in zip(self._source.resonances.regions, self._source._parts)}
            tables = []
            for region, given, index in found._parts:
                own = {q: [given[p] for p in parts if p in given] for q, parts in shares[id(region)].items() if parts}
                own = {q: sum(t[1:], t[0]) for q, t in own.items() if t}
                sums = {}
                for q, times in zip(numbers, weighed[id(region)]):
                    parts = [p for p in shares[id(region)].get(averages._rate(q)) or () if p in given]
                    if parts:
                        sums[q] = sum((times[p] for p in parts[1:]), times[parts[0]])
                own.update({q: self._with_the_rate(q, sums, own) for q in sums})
                tables.append((region, own, index))
            self._kept = found, tables
        return self._kept

    def _with_the_rate(self, quantity, sums, sections):
        """The derivatives of an average over a reaction rate, from those of the averages of its number times the cross section."""
        # It moves with the rate by the number less its own average.
        number = self._averages.average(quantity)
        scale = np.divide(flux_groups(self.edges, self._averages.weight), number.divisor, out=np.zeros(number.divisor.size), where=number.divisor != 0)
        return scale[:, None] * (sums[quantity] - np.nan_to_num(number.average)[:, None] * sections[self._averages._rate(quantity)])

    @property
    def _sections(self) -> tuple:
        """The quantities of Files 31 and 33."""
        return self.quantities

    def _weighed(self) -> list:
        """The quantities averaged over a reaction rate, ``(quantities, table or function)``."""
        averages = self._averages
        return [((q,), averages.table(q)) for q in self._sections if q in NU and averages._rate(q) and averages.table(q) is not None]

    def _moved(self, quantity) -> list:
        """The parts of File 32 in a quantity: ``(region, derivatives, index)``."""
        return self._resonances[1] if self._moves(quantity, None) else []

    def _moves(self, quantity, part) -> bool:
        """Whether a part of the deviation of a quantity comes from the cross sections."""
        return part is None or (part == "weight") == (self._averages._rate(quantity) is not None)

    def covariance(self, quantity: Hashable, other: Optional[Hashable] = None, part: Optional[str] = None) -> np.ndarray:
        """The covariance of one averaged cross section, or between two.

        Parameters
        ----------
        quantity, other : int
            Two of ``quantities``.
        part : {None, "own", "weight"}
            As in :meth:`~kika.processing.covariances.IntervalContribution.covariance`: File 32 is in the ``"weight"`` of the neutrons per fission.

        Returns
        -------
        ndarray
            A row per group of *quantity* and a column per group of *other*, absolute. Where only a part of the
            covariance is known (that of File 32 between two reactions that File 33 does not relate, or that of the
            fission rate between a reaction and the neutrons per fission) it is that part, and :meth:`pair_state` marks it.

        Raises
        ------
        KeyError
            The evaluation gives no covariance of one of them.
        ProcessingOutputError
            If the derivatives do not pass their checks (``covariance-failed``).
        """
        quantity = self._known(quantity)
        other = quantity if other is None else self._known(other)
        if any(self._averages.table(q) is None for q in (quantity, other)):
            return np.full((self.edges.size - 1,) * 2, np.nan)
        out = self._averages.covariance(quantity, other, (part, part))[0] + self.resonance_part(quantity, other, part)
        out[self.pair_state(quantity, other, part) == PairState.NOT_GIVEN] = np.nan
        return out

    def _live(self, quantity, source, part):
        key = quantity, source
        if key not in self._alive:
            part = self._sources(quantity)[source]
            self._alive[key] = np.diag(self._averages.covariance(quantity, quantity, (part, part))[0]) != 0
        return self._alive[key]

    def _from_another(self, quantity, other, part):
        out = np.zeros((self.edges.size - 1,) * 2, dtype=bool)
        if self._moves(quantity, part) and self._moves(other, part):
            reactions = [self._averages._rate(q) or q for q in (quantity, other)]
            for region, shares in zip(self._source.resonances.regions, self._source._parts):
                if all(self._source._gives(region, shares, q) for q in reactions):
                    inside = _covers([(region.low, region.high)], self.edges)
                    out |= np.outer(inside, inside)
        return out

    def resonance_part(self, quantity: Hashable, other: Optional[Hashable] = None, part: Optional[str] = None) -> np.ndarray:
        """What the covariance of the resonance parameters (File 32) gives to :meth:`covariance`.

        Parameters
        ----------
        quantity, other, part
            As in :meth:`covariance`.

        Returns
        -------
        ndarray
            Absolute, with the shape of :meth:`covariance`; zero where File 32 gives nothing.
        """
        self._known(quantity)
        other = quantity if other is None else self._known(other)
        out = np.zeros((self.edges.size - 1,) * 2)
        for region, tables, _ in self._resonances[1] if self._moves(quantity, part) and self._moves(other, part) else ():
            if quantity in tables and other in tables:
                out += region.covariance.covariance(tables[quantity], None if quantity == other else tables[other])
        return out

    def index(self, quantity: Hashable) -> np.ndarray:
        """How far the part of the resonance parameters is from first order, as :meth:`~kika.endf.resonance_covariance.ResonanceContribution.index`.

        Parameters
        ----------
        quantity : int
            One of ``quantities``.

        Returns
        -------
        ndarray
            Per group; zero where the resonance parameters give nothing, ``nan`` where there is no covariance.
        """
        quantity = self._known(quantity)
        value = combined_index(self._moved(quantity), quantity, self.edges.size - 1)
        return np.where(self.state(quantity) == IntervalState.GIVEN, value, np.nan)

    def reliable(self, quantity: Hashable) -> np.ndarray:
        """Whether :meth:`index` is at most 0.3, where first order is a fair approximation. It is no guarantee.

        Parameters
        ----------
        quantity : int
            One of ``quantities``.

        Returns
        -------
        ndarray
            Of bool, per group; False where there is no covariance.
        """
        return np.nan_to_num(self.index(quantity), nan=np.inf) <= RELIABLE

    def recommended(self, quantity: Hashable) -> bool:
        """Whether neither File 32 nor File 33 has a matrix for this reaction that is wrong in itself.

        Parameters
        ----------
        quantity : int
            One of ``quantities``.

        Returns
        -------
        bool
        """
        quantity = self._known(quantity)
        return super().recommended(quantity) and all(r.recommended for r, tables, _ in self._moved(quantity) if quantity in tables)

    def notes(self, quantity: Hashable) -> tuple:
        """What a user should know of the covariance of one cross section.

        Parameters
        ----------
        quantity : int
            One of ``quantities``.

        Returns
        -------
        tuple of str
            As :meth:`~kika.processing.covariances.IntervalContribution.notes`, and what the part of File 32 has to say.
        """
        quantity = self._known(quantity)
        source, out = self._source, [*super().notes(quantity)]
        moved = self._averages._rate(quantity) or quantity
        for low, high in source._silent.get(moved, ()):
            out.append(f"{low:.6g} to {high:.6g} eV: File 33 states nothing of {'it' if moved == quantity else 'the fission'}, "
                       "and the covariance is that of File 32 alone")
        for region, shares in zip(source.resonances.regions, source._parts):
            if moved in shares and region.low < self.edges[-1] and region.high > self.edges[0]:
                where = f"{region.low:.6g} to {region.high:.6g} eV"
                parts = shares[moved]
                if parts is None:
                    out.append(f"{where}: File 32 gives the covariance of a sum it is a part of, and not its own")
                elif parts != (moved,):
                    out.append(f"{where}: File 32 gives it as the sum of {', '.join(f'MT{p}' for p in parts)}")
                out += [f"{where}: {text}" for text in (*region.reasons, *region.notes)]
                if not region.recommended:
                    out.append(f"{where}: the covariance of File 32 is wrong in itself: not recommended")
        if any(quantity in t for _, t, _ in self._moved(quantity)):
            out += [n for n in self._resonances[0].notes if "File 33" not in n]
        bad = int(np.sum(self.index(quantity) > RELIABLE))
        if bad:
            out.append(f"{bad} group{'s are' if bad > 1 else ' is'} not to be trusted: first order does not hold there "
                       f"(an index above {RELIABLE:g})")
        apart = [q for q in self._sections if q != quantity and quantity in source.stated.quantities
                 and q in source.stated.quantities and self._lacking(quantity, q)]
        if apart:
            out.append(f"the evaluation does not give its whole covariance with {', '.join(f'MT{q}' for q in apart)}: pair_state() says "
                       "where a part is known, which is given, and where nothing is")
        return tuple(out)
