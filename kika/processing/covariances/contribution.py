"""The covariances that an evaluation states on intervals of energy (Files 31, 33 and 40), as numbers to use."""
from __future__ import annotations

from functools import cached_property
from typing import Callable, Hashable, List, Optional, Tuple
from weakref import WeakValueDictionary

import numpy as np

from ...algebra import LINLIN, add
from ..groups import Weight
from ..groups.integrals import on_the_ends
from .intervals import AverageCovariance, IntervalState, PairState, Stated, _common, _covers, _joined

__all__ = ["IntervalCovariance", "IntervalContribution"]

#: The neutrons per fission: total, delayed and prompt.
NU = (452, 455, 456)
#: Smallest eigenvalue, over the largest, that is taken as rounding of the numbers of the file.
ROUNDING = 5.0e-7
#: Relative difference between a cross section and the sum it is stated as that is worth telling.
CLOSURE = 1.0e-2
#: On the energies of the evaluation, the part of a sum that may have no covariance and leave it given.
NEGLIGIBLE = 1.0e-8
#: A correlation this far above one is not the rounding of the numbers of a file.
CORRELATION = 1.0e-2


class IntervalCovariance:
    """The covariances that an evaluation states on intervals of energy, at one temperature.

    Parameters
    ----------
    stated : Stated
        What the evaluation says.
    table : callable
        The ``(energies, values, laws)`` of a quantity at the temperature; a ``KeyError`` without one.
    temperature : float
        In K.
    notes : sequence of str
        What a user should know of all of it.

    Attributes
    ----------
    quantities : tuple
        What has a covariance of its own: the MT number of a cross section or of the neutrons per
        fission (452, 455, 456), or the label of a production (``"MT102 Ag110_e1"``).
    """

    def __init__(self, stated: Stated, table: Callable, temperature: float = 0.0, notes=()):
        self.stated, self.temperature = stated, float(temperature)
        self._given, self._tables, self._largest, self._by_mesh, self._beside, self._checked = table, {}, {}, {}, {}, {}
        self._in_groups = WeakValueDictionary()
        self.quantities = stated.quantities
        self._said = tuple(notes)

    @cached_property
    def notes(self) -> tuple:
        """What a user should know of all of it: what is not read, and what is stated and the evaluation does not have."""
        return self._said + tuple(_notes(self.stated, self._has))

    def _has(self, quantity) -> bool:
        try:
            self.table(quantity)
        except KeyError:
            return False
        return True

    def table(self, quantity: Hashable) -> tuple:
        """The ``(energies, values, laws)`` of a quantity, that of a lumped reaction being the sum of its members.

        Parameters
        ----------
        quantity : int or str
            The MT number, or the label of a production.

        Returns
        -------
        tuple of (ndarray, ndarray, int or ndarray)
            eV; b, or neutrons per fission; and the interpolation law of each interval, or one for all.

        Raises
        ------
        KeyError
            The evaluation does not have the quantity.
        """
        if quantity not in self._tables:
            members = self.stated.members.get(quantity)
            if members:
                x, y = add([self.table(m) for m in members])
                self._tables[quantity] = x, y, LINLIN
            else:
                self._tables[quantity] = self._given(quantity)
        return self._tables[quantity]

    def groups(self, edges, weight: Weight) -> "IntervalContribution":
        """The covariances of the averages over groups.

        Parameters
        ----------
        edges : str or array_like
            A structure of ``kika.energy_grids.grids`` by its name (``"VITAMINJ175"``), or its bounds in eV, increasing.
        weight : Weight
            The flux. The neutrons per fission are averaged over the fission rate, if the evaluation has the fission.

        Returns
        -------
        IntervalContribution
            The averages and their covariances, each computed when it is asked for.
        """
        edges, rounded = on_the_ends(edges, self.stated.ends)
        out = self._while_held(weight, (edges.tobytes(), rounded), lambda: self._answer(self._averages(edges, weight, self._weighing)))
        out.rounded = rounded
        return out

    def _while_held(self, weight, key, make):
        """The same object for the same groups and flux while somebody has it, so that its averages are made once."""
        key = id(self), id(weight), key  # a copy with other statements shares the dictionary
        found = self._in_groups.get(key)
        if found is None:
            found = make()
            found._flux, self._in_groups[key] = weight, found
        return found

    def _weighing(self, quantity):
        """The reaction whose rate weighs the average of a quantity that is not a cross section."""
        return 18 if quantity in NU and self._has(18) else None

    def _averages(self, edges, weight, rate=lambda quantity: None, negligible=0.0) -> AverageCovariance:
        return AverageCovariance(self.stated, self.table, edges, weight, rate, negligible, self._beside, self._checked)

    def _answer(self, averages: AverageCovariance) -> "IntervalContribution":
        return IntervalContribution(self, averages)

    def intervals(self, quantity: Hashable, other: Optional[Hashable] = None) -> "IntervalContribution":
        """The covariances of one quantity, or of two, on the energies where the evaluation states them.

        The averages take a constant flux, so that the numbers of the file come back.

        Parameters
        ----------
        quantity, other : int or str
            Two of ``quantities``, or one.

        Returns
        -------
        IntervalContribution
            On every energy where something of the two, or of the terms of their sums, is stated.

        Raises
        ------
        KeyError
            The evaluation states nothing of the two that is read.
        """
        other = quantity if other is None else other
        meshes = [m for pair in dict.fromkeys(((quantity, quantity), (other, other), (quantity, other))) for m in self._meshes(*pair)]
        if not meshes:
            raise KeyError(f"the evaluation states no covariance of {quantity}")
        edges = np.unique(np.concatenate(meshes))
        key = edges.tobytes()
        if key not in self._by_mesh:
            self._by_mesh[key] = self._answer(self._averages(edges, Weight.constant(), negligible=NEGLIGIBLE))
            self._by_mesh[key]._as_stated = True
        return self._by_mesh[key]

    def largest_correlation(self, quantity: Hashable) -> Tuple[float, int]:
        """The largest correlation of the covariance as it is stated, without its sign, and how many are above one.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``.

        Returns
        -------
        tuple of (float, int)
            Between two different intervals; 0 where nothing can be calculated. One within 1 % above one does not
            count: the numbers of a file are rounded.
        """
        if quantity not in self._largest and not self._meshes(quantity, quantity):
            self._largest[quantity] = 0.0, 0
        if quantity not in self._largest:
            given = self.intervals(quantity)
            matrix = given.covariance(quantity) if self._has(quantity) else given.relative_covariance(quantity)
            deviation = np.sqrt(np.abs(np.diag(matrix)))
            with np.errstate(invalid="ignore", divide="ignore"):
                found = np.nan_to_num(np.abs(matrix) / deviation[:, None] / deviation, nan=0.0)
            np.fill_diagonal(found, 0.0)
            self._largest[quantity] = float(found.max()), int(np.sum(found > 1 + CORRELATION))
        return self._largest[quantity]

    def _closure_notes(self, quantity: Hashable, given: "IntervalContribution") -> List[str]:
        """What the derivation of a quantity from the sums it is stated as took for granted."""
        out, average = [], given._averages.average
        for rule in self.stated.sums.get(quantity, []):
            if rule.unread:
                out.append(rule.unread)
                continue
            where = f"from {rule.low:g} to {rule.high:g} eV it is a sum of others"
            basis = [q for low, high, found in self.stated.segments(quantity) if found and low >= rule.low and high <= rule.high for q in found]
            lacking = {q: found for q, ends in given._averages.lacking(quantity).items()
                       if (found := _common(ends, np.array([[rule.low, rule.high]]))).size}
            if lacking:
                ends = _joined([pair for found in lacking.values() for pair in found])
                out.append(f"{where}, and the evaluation gives the covariance of {', '.join(map(str, lacking))} and does not have "
                           f"the quantity itself{_blame(next(iter(lacking)))}: not given "
                           + ", ".join(f"from {low:g} to {high:g} eV" for low, high in ends))
                if np.array_equal(ends, [[rule.low, rule.high]]):
                    continue
            again = self.stated.restated(quantity, rule.low, rule.high)
            if again:
                out.append(f"{where}, and its covariance with {', '.join(map(str, again))} is stated there too: "
                           "that of the sum is given")
            absent = [t for _, t in rule.terms if not self._has(t)]
            if set(absent) - set(lacking):
                out.append(f"{where}, and the evaluation does not have {', '.join(str(t) for t in absent if t not in lacking)}")
            total = sum((c * average(t).integral for c, t in rule.terms if t not in absent), np.zeros(given.edges.size - 1))
            inside = (given.edges[:-1] >= rule.low) & (given.edges[1:] <= rule.high) & (given.state(quantity, "own") == IntervalState.GIVEN)
            own = average(quantity).integral
            scale = sum((abs(c) * average(t).size for c, t in rule.terms if t not in absent), np.abs(own))
            apart = inside & (np.abs(own - total) > ROUNDING * scale)
            if np.any(apart & (own == 0)):
                out.append(f"{where}, which is not zero in {np.sum(apart & (own == 0))} groups where it is")
            off = np.abs(own - total)[apart & (own != 0)] / np.abs(own[apart & (own != 0)])
            if off.size and off.max() > CLOSURE:
                out.append(f"{where}, which is up to {100 * off.max():.2g} % away from it in a group")
            basis = [q for q in dict.fromkeys(basis) if q not in lacking and (self.stated.blocks.get((q, q)) or self.stated.short.get(q))]
            alone = sum(not self.stated.between(p, q) for i, p in enumerate(basis) for q in basis[i + 1:])
            if alone:
                out.append(f"{where}: {alone} pairs of them have no covariance stated and count as uncorrelated")
        return out

    def _meshes(self, quantity, other) -> List[np.ndarray]:
        """The energies on which something of the covariance of a pair is stated, each where its sums apply."""
        stated, out = self.stated, []
        for low, high, terms in stated.segments(quantity):
            for floor, top, others in stated.segments(other):
                for p, q in ((p, q) for p in terms or () for q in others or ()):
                    found = [(m, *ends) for c in stated.between(p, q) for m, ends in ((c.rows, (low, high)), (c.columns, (floor, top)))]
                    found += [(s.mesh, max(low, floor), min(high, top)) for s in stated.short.get(p, ()) if p == q]
                    out += [np.append(m[(m >= a) & (m <= b)], [e for e in (a, b) if m[0] < e < m[-1]]) for m, a, b in found]
        return out


class IntervalContribution:
    """The covariances of averages that Files 31, 33 and 40 give.

    Where the evaluation has a covariance of its resonance parameters (File 32), it is to be
    added to that of the cross sections. A value is ``nan`` where the evaluation does not give it.

    Parameters
    ----------
    source : IntervalCovariance
        What :meth:`IntervalCovariance.groups` or :meth:`IntervalCovariance.intervals` was asked of.
    averages : AverageCovariance
        The calculation on one set of groups.

    Attributes
    ----------
    edges : ndarray
        The groups, in eV.
    temperature : float
        In K.
    quantities : tuple
        As in :class:`IntervalCovariance`.
    rounded : tuple of (float, float)
        The bounds of the groups that missed an end of the evaluation by rounding, and the end that each is taken as.
    """

    #: On the energies of the evaluation.
    _as_stated = False
    rounded = ()

    def __init__(self, source: IntervalCovariance, averages: AverageCovariance):
        self._source, self._averages = source, averages
        self.edges, self.temperature, self.quantities = averages.edges, source.temperature, source.quantities
        self._alive = {}

    @property
    def checks(self) -> dict:
        """The largest discrepancy found by each check of the covariances so far, over what it allows: ``{check: ratio}``, at most 1."""
        return dict(self._averages.checks)

    def _known(self, quantity):
        """A quantity as the calculation knows it."""
        if quantity not in self.quantities:
            raise KeyError(f"the evaluation states no covariance of {quantity}")
        return quantity

    def _inside(self, quantity):
        return quantity

    def average(self, quantity: Hashable) -> np.ndarray:
        """The averages of a quantity.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``, or another that the evaluation has.

        Returns
        -------
        ndarray
            One value per group: b, or neutrons per fission. ``nan`` where the evaluation does not have the quantity.
        """
        quantity = self._inside(quantity)
        if self._averages.table(quantity) is None:
            return np.full(self.edges.size - 1, np.nan)
        return self._averages.average(quantity).average

    def state(self, quantity: Hashable, part: Optional[str] = None) -> np.ndarray:
        """Whether the evaluation gives the covariance of each average.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``.
        part : {None, "own", "weight"}
            As in :meth:`covariance`.

        Returns
        -------
        ndarray of int8
            An :class:`~kika.processing.covariances.IntervalState` per group.
        """
        quantity = self._known(quantity)
        averages, rate = self._averages, self._averages._rate(quantity)
        if averages.table(quantity) is None:
            return np.full(self.edges.size - 1, IntervalState.NOT_GIVEN, dtype=np.int8)
        out = averages.state(quantity)
        if rate is None or part == "own":
            return out
        weight = averages.state(rate)
        return weight if part == "weight" else np.maximum(out, weight)

    def coverage(self, quantity: Hashable) -> np.ndarray:
        """The part of what each group averages where the evaluation gives a covariance.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``.

        Returns
        -------
        ndarray
            From 0 to 1, per group.
        """
        quantity = self._known(quantity)
        if self._averages.table(quantity) is None:
            return np.zeros(self.edges.size - 1)
        return self._averages.coverage(quantity).copy()

    def covariance(self, quantity: Hashable, other: Optional[Hashable] = None, part: Optional[str] = None) -> np.ndarray:
        """The covariance of the averages of one quantity, or of two.

        Parameters
        ----------
        quantity, other : int or str
            Two of ``quantities``.
        part : {None, "own", "weight"}
            Of the neutrons per fission: ``"own"``, with the fission rate that weighs them held fixed;
            ``"weight"``, what the uncertainty of that rate adds. None gives the whole, with the covariance
            between the two parts, which neither of them has.

        Returns
        -------
        ndarray
            A row per group of *quantity* and a column per group of *other*, absolute: the product of their units.

        Raises
        ------
        KeyError
            The evaluation states no covariance of one of them.
        """
        quantity = self._known(quantity)
        other = quantity if other is None else self._known(other)
        if any(self._averages.table(q) is None for q in (quantity, other)):
            return np.full((self.edges.size - 1,) * 2, np.nan)
        out = self._averages.covariance(quantity, other, (part, part))[0]
        out[self.pair_state(quantity, other, part) == PairState.NOT_GIVEN] = np.nan
        return out

    def relative_covariance(self, quantity: Hashable, other: Optional[Hashable] = None, part: Optional[str] = None) -> np.ndarray:
        """:meth:`covariance` over the product of the averages.

        Of a quantity that the evaluation does not have, it is the relative part of what the evaluation states, on its
        own energies (:meth:`~kika.processing.covariances.IntervalCovariance.intervals`), and ``nan`` on any other groups.

        Parameters
        ----------
        quantity, other : int or str
            Two of ``quantities``.
        part : {None, "own", "weight"}
            As in :meth:`covariance`.

        Returns
        -------
        ndarray
            Not finite where an average is zero.
        """
        quantity = self._known(quantity)
        other = quantity if other is None else self._known(other)
        if any(self._averages.table(q) is None for q in (quantity, other)):
            return self._stated_relative(quantity, other, part)
        by = self.average(quantity), self.average(other)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.covariance(quantity, other, part) / by[0][:, None] / by[1]

    def _stated_relative(self, quantity, other, part):
        stated, out = self._source.stated, np.full((self.edges.size - 1,) * 2, np.nan)
        components = [c for c in stated.between(quantity, other) if c.relative]
        weighed = part != "own" and any(self._averages._rate(q) is not None for q in (quantity, other))
        if self._as_stated and components and not (weighed or stated.reasons(quantity, other) or {quantity, other} & {*stated.sums}):
            values, there = zip(*(c.between(self.edges) for c in components))
            there = np.any(there, axis=0)
            out = np.where(np.outer(there.any(axis=1), there.any(axis=0)), np.sum(values, axis=0), np.nan)
        return out

    def deviation(self, quantity: Hashable, part: Optional[str] = None) -> np.ndarray:
        """The standard deviation of each average.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``.
        part : {None, "own", "weight"}
            As in :meth:`covariance`.

        Returns
        -------
        ndarray
            In the units of the average; ``nan`` also where the variance is negative.
        """
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self.covariance(quantity, part=part)))

    def relative_deviation(self, quantity: Hashable, part: Optional[str] = None) -> np.ndarray:
        """:meth:`deviation` over the absolute value of the average.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``.
        part : {None, "own", "weight"}
            As in :meth:`covariance`.

        Returns
        -------
        ndarray
            Not finite where the average is zero.
        """
        quantity = self._known(quantity)
        with np.errstate(invalid="ignore", divide="ignore"):
            if self._averages.table(quantity) is None:
                return np.sqrt(np.diag(self.relative_covariance(quantity, part=part)))
            return self.deviation(quantity, part) / abs(self.average(quantity))

    def stated_between(self, quantity: Hashable, other: Hashable) -> bool:
        """Whether the evaluation states a covariance between two quantities, or it follows from the sums it states
        or from the fission rate that weighs the neutrons per fission.

        Parameters
        ----------
        quantity, other : int or str
            Two of ``quantities``.

        Returns
        -------
        bool
            False also where a part of what is stated between them is not read.
        """
        quantity, other = self._inside(quantity), self._inside(other)
        averages, stated = self._averages, self._source.stated
        sides = [[q for p in ([q0] if averages._rate(q0) is None else [q0, averages._rate(q0)]) for q in averages.basis(p)]
                 for q0 in (quantity, other)]
        pairs = [(p, q) for p in sides[0] for q in sides[1]]
        if any(stated.reasons(p, q) for p, q in pairs):
            return False
        return any(stated.between(p, q) or p == q for p, q in pairs)

    def _sources(self, quantity, part=None) -> dict:
        """What moves an average, ``{quantity: part}``: itself, and the reaction whose rate weighs it."""
        rate = self._averages._rate(quantity)
        found = {quantity: "own"} if rate is None else {quantity: "own", rate: "weight"}
        return {q: p for q, p in found.items() if part in (None, p)}

    def _states(self, one, other) -> bool:
        """Whether all that the evaluation has between two of :meth:`_sources` is read, and it has something; :meth:`state` says it of one alone."""
        if one == other:
            return True
        stated, pairs = self._source.stated, [(p, q) for p in self._averages.basis(one) for q in self._averages.basis(other)]
        return not any(stated.reasons(*pair) for pair in pairs) and any(p == q or stated.between(p, q) for p, q in pairs)

    def _lacking(self, quantity, other, part=None) -> list:
        """The pairs of :meth:`_sources` of two averages between which the evaluation has nothing that can be used."""
        pairs = [(p, q) for p in self._sources(quantity, part) for q in self._sources(other, part)]
        lacking = [pair for pair in pairs if not self._states(*pair)]
        rate = self._averages._rate(quantity)
        if rate is not None and rate == self._averages._rate(other) and (quantity, other) not in lacking:
            # As in each of the two variances, a quantity and the rate that weighs it are independent unless it is stated.
            return []
        return lacking

    def not_given_between(self, quantity: Hashable, other: Hashable, part: Optional[str] = None) -> tuple:
        """The covariances that are missing in that of two averages.

        Parameters
        ----------
        quantity, other, part
            As in :meth:`covariance`.

        Returns
        -------
        tuple of (hashable, hashable)
            Pairs of what moves each average: the quantity itself, or the reaction whose rate weighs it. Empty if none is missing.
        """
        return tuple(tuple(map(self._outside, pair)) for pair in self._lacking(self._known(quantity), self._known(other), part))

    def _outside(self, quantity):
        """A quantity as the user knows it."""
        return quantity

    def _live(self, quantity, source, part) -> np.ndarray:
        """The groups where what moves an average can have a covariance with anything: where its variance is not zero."""
        key = quantity, source
        if key not in self._alive:
            part = self._sources(quantity)[source]
            self._alive[key] = (np.ones(self.edges.size - 1, dtype=bool) if self._averages.table(quantity) is None
                                else np.diag(self._averages.covariance(quantity, quantity, (part, part))[0]) != 0)
        return self._alive[key]

    def _from_another(self, quantity, other, part) -> np.ndarray:
        """Where another source gives a part of a covariance that is not stated."""
        return np.zeros((self.edges.size - 1,) * 2, dtype=bool)

    def pair_state(self, quantity: Hashable, other: Optional[Hashable] = None, part: Optional[str] = None) -> np.ndarray:
        """Whether the evaluation gives the covariance between each two averages.

        Parameters
        ----------
        quantity, other, part
            As in :meth:`covariance`.

        Returns
        -------
        ndarray of int8
            A :class:`~kika.processing.covariances.PairState` per entry of :meth:`covariance`. Of one that is
            ``PARTIAL``, :meth:`not_given_between` says what is missing.
        """
        quantity = self._known(quantity)
        other = quantity if other is None else self._known(other)
        out = np.full((self.edges.size - 1,) * 2, PairState.GIVEN, dtype=np.int8)
        lacking = self._lacking(quantity, other, part)
        if lacking:
            missing = np.any([np.outer(self._live(quantity, p, part), self._live(other, q, part)) for p, q in lacking], axis=0)
            nothing = len(lacking) == len(self._sources(quantity, part)) * len(self._sources(other, part))
            out[missing] = PairState.PARTIAL
            if nothing:
                out[missing & ~self._from_another(quantity, other, part)] = PairState.NOT_GIVEN
        out[self.state(quantity, part) != IntervalState.GIVEN] = PairState.NOT_GIVEN
        out[:, self.state(other, part) != IntervalState.GIVEN] = PairState.NOT_GIVEN
        return out

    def eigenvalues(self, quantity: Hashable) -> Tuple[float, float]:
        """The smallest and the largest eigenvalue of the relative covariance, over the groups where it is given.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``.

        Returns
        -------
        tuple of (float, float)
            Both ``nan`` if no group is given.
        """
        matrix = self.relative_covariance(quantity)
        good = np.isfinite(np.diag(matrix))
        if not good.any():
            return np.nan, np.nan
        matrix = matrix[np.ix_(good, good)]
        found = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        return float(found[0]), float(found[-1])

    def recommended(self, quantity: Hashable) -> bool:
        """Whether the covariance of a quantity can be used as it is given.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``.

        Returns
        -------
        bool
            False if the evaluation does not have the quantity, or if it states an entry larger than the two
            variances allow, on its own energies.
        """
        quantity = self._known(quantity)
        return self._averages.table(quantity) is not None and not self._source.largest_correlation(quantity)[1]

    def notes(self, quantity: Hashable) -> tuple:
        """What a user should know of the covariance of one quantity.

        Parameters
        ----------
        quantity : int or str
            One of ``quantities``.

        Returns
        -------
        tuple of str
            What is not given and why, what a sum takes for granted, and what is wrong with the matrix.
        """
        quantity = self._known(quantity)
        source, out = self._source, list(self._source.stated.reasons(quantity, quantity))
        if self._averages.table(quantity) is None:
            out.append(f"{_WITHOUT_ITSELF}{_blame(quantity)}: there is no average to give")
            if not np.isfinite(source.intervals(quantity).relative_covariance(quantity) if source._meshes(quantity, quantity) else np.nan).any():
                return tuple(out)
            out.append("its relative covariance is given as it is stated, on the energies of the evaluation only: not recommended")
            if quantity in source.stated.short or not all(c.relative for c in source.stated.between(quantity, quantity)):
                out.append("the evaluation states an absolute part too, which is not in it: it needs the average")
            return (*out, *(self._matrix_notes(quantity) if self._as_stated else ()))
        covered, unknown = self.coverage(quantity), np.isnan(self.average(quantity))
        lacking = _covers([ends for where in self._averages.lacking(quantity).values() for ends in where], self.edges)
        for groups, reason in ((unknown, "the evaluation does not have the quantity over all of each"),
                               ((covered == 0) & ~unknown & ~lacking, "the evaluation gives no covariance in them")):
            if groups.any():
                at = np.flatnonzero(groups)
                out.append(f"{at.size} groups between {self.edges[at[0]]:g} and {self.edges[at[-1] + 1]:g} eV are not given: {reason}")
        null = np.flatnonzero(self._null(quantity))
        if null.size:
            out.append(f"{null.size} groups between {self.edges[null[0]]:g} and {self.edges[null[-1] + 1]:g} eV {NULL}")
        overlooked = self._averages.overlooked(quantity)
        if overlooked.any():
            out.append(f"in {np.sum(overlooked > 0)} intervals a term of the sum has no covariance and is left out "
                       f"(at most {overlooked.max():.2g} of the sum of the terms)")
        partial = np.flatnonzero((covered > 0) & (covered < 1) & (overlooked == 0) & ~unknown)
        if partial.size:
            out.append(f"{partial.size} groups have a covariance of only a part of their range (the smallest, "
                       f"{100 * covered[partial].min():.3g} %): not given")
        out += self._matrix_notes(quantity)
        out += source._closure_notes(quantity, self) if source.stated.sums.get(quantity) else []
        return tuple(out)

    def _null(self, quantity) -> np.ndarray:
        """The groups with a variance that is given and is zero, and an average that is not."""
        return (self.state(quantity) == IntervalState.GIVEN) & (np.nan_to_num(self.average(quantity)) != 0) & (np.diag(self.covariance(quantity)) == 0)

    def _matrix_notes(self, quantity):
        """What is wrong with the numbers of the matrix."""
        out, (largest, count) = [], self._source.largest_correlation(quantity)
        if count:
            out.append(f"{count} entries of the covariance that the evaluation states are larger than its variances allow "
                       f"(a correlation of up to {largest:.3g}): not recommended")
        low, high = self.eigenvalues(quantity)
        if low < -ROUNDING * abs(high):
            out.append(f"the matrix is not positive semidefinite (eigenvalues from {low:.3g} to {high:.3g}): given as it is")
        return out


#: Of groups with a null variance, which may be no uncertainty or one that was not evaluated.
NULL = "have a variance of zero in the evaluation: their covariance with any other average is zero"
_WITHOUT_ITSELF = "the evaluation gives its covariance and does not have the quantity itself"


def _blame(quantity) -> str:
    # a production (a label) can be missing because kika could not make it
    return "" if isinstance(quantity, str) else ", which is a defect of the evaluation"


def _notes(stated: Stated, has: Callable):
    """What there is to know before any average is taken."""
    for total, members in stated.members.items():
        yield f"{', '.join(f'MT{m}' for m in members)}: no covariance of their own, only that of their sum, MT{total}"
    if stated.other_materials:
        yield f"{len(stated.other_materials)} covariances with other materials are not given"
    for quantity in stated.quantities:
        if not has(quantity):
            yield f"{quantity}: {_WITHOUT_ITSELF}{_blame(quantity)}"
    for (a, b), reasons in stated.rejected.items():
        yield from reasons
