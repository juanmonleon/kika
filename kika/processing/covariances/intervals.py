"""The covariance of averages, from what an evaluation states on intervals of energy.

What is stated is the covariance of the deviation of a quantity from one energy to another: a relative number
is multiplied by the quantity at both, an absolute one is not. An average is linear in that deviation, so its
covariance is a finite sum over the cells into which the groups and the intervals cut each other. A quantity
stated as a sum of others has the sum of their deviations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, Dict, Hashable, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from ...algebra import HISTOGRAM, Measure
from ..groups import GroupState, ReactionRate, Weight, checked_structure, factor_groups
from ..groups.integrals import checked_weight, verified

__all__ = ["AverageCovariance", "Component", "IntervalState", "PairState", "ShortRange", "Stated", "SumRule"]

Intervals = np.ndarray  # (n, 2), sorted and disjoint
EVERYWHERE = np.array([[0.0, np.inf]])
#: Of an entry, over the sum of what makes it up without signs.
PROMISE = 1.0e-8
#: Groups on each side whose entries every covariance computes twice.
SAMPLE = 64


@dataclass(frozen=True)
class Component:
    """Covariances constant on rectangles of energy."""

    matrix: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    relative: bool

    @property
    def transposed(self) -> "Component":
        """The same with the quantities in the other order."""
        return Component(self.matrix.T, self.columns, self.rows, self.relative)

    def between(self, edges) -> Tuple[np.ndarray, np.ndarray]:
        """The number of every pair of intervals of *edges*, none of them over an energy of the component, and where it has one."""
        rows, columns = (np.searchsorted(mesh, edges[:-1], side="right") - 1 for mesh in (self.rows, self.columns))
        there = np.outer((rows >= 0) & (rows < len(self.rows) - 1), (columns >= 0) & (columns < len(self.columns) - 1))
        out = np.zeros(there.shape)
        out[there] = self.matrix[tuple(np.broadcast_to(i, there.shape)[there] for i in (rows[:, None], columns))]
        return out, there


@dataclass(frozen=True)
class ShortRange:
    """The absolute variance of the average over each interval, inverse to the width of what is averaged (LB=8)."""

    mesh: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class SumRule:
    """Between two energies the deviation of a quantity is that of a sum ``((coefficient, quantity), ...)``."""

    low: float
    high: float
    terms: Tuple[Tuple[float, Hashable], ...]
    #: Why what is stated there is not read: the covariance is then not given between those energies.
    unread: str = ""


@dataclass
class Stated:
    """The covariances of an evaluation, as it states them.

    Attributes
    ----------
    blocks : dict
        ``{(a, b): [Component, ...]}``, the matrices of each pair, which add.
    short : dict
        ``{a: [ShortRange, ...]}``, the short-range variances (LB=8).
    sums : dict
        ``{a: [SumRule, ...]}``, the energies between which a quantity is stated as a sum of others, or in a way
        that is not read.
    rejected : dict
        ``{(a, b): [reason, ...]}``, the matrices that could not be read.
    members : dict
        ``{a: [b, ...]}``, the quantities that share the covariance of their sum *a* and have none of their own.
    other_materials : list
        ``(quantity, material, reaction)`` of the covariances with other evaluations, which are not here.
    beyond : dict
        ``{material: Stated}``, what is read of them: its pairs are ``(quantity, (material, quantity of it))``.
    checks : dict
        ``{check: ratio}``, the largest discrepancy of the reading over what it allows.
    ends : tuple of float or None
        The first and the last energy of the evaluation, in eV.
    cuts : dict
        ``{a: [energies, ...]}``, where something is stated of a quantity elsewhere.
    """

    blocks: Dict[Tuple[Hashable, Hashable], List[Component]] = field(default_factory=dict)
    short: Dict[Hashable, List[ShortRange]] = field(default_factory=dict)
    sums: Dict[Hashable, List[SumRule]] = field(default_factory=dict)
    rejected: Dict[Tuple[Hashable, Hashable], List[str]] = field(default_factory=dict)
    members: Dict[Hashable, List[Hashable]] = field(default_factory=dict)
    other_materials: List[tuple] = field(default_factory=list)
    beyond: Dict[Hashable, "Stated"] = field(default_factory=dict)
    checks: Dict[str, float] = field(default_factory=dict)
    ends: Optional[Tuple[float, float]] = None
    cuts: Dict[Hashable, List[np.ndarray]] = field(default_factory=dict)

    @property
    def quantities(self) -> tuple:
        """Every quantity of which the evaluation states a covariance with itself."""
        own = [a for a, b in [*self.blocks, *self.rejected] if a == b]
        return tuple(dict.fromkeys([*own, *self.short, *self.sums]))

    def reject(self, a, b, reason: str) -> None:
        """Note that something stated of a pair is not read: its covariance is then not given."""
        self.rejected.setdefault((a, b), []).append(reason)

    def reasons(self, a, b) -> list:
        """Why the covariance of a pair is not read; empty if all of it is."""
        return self.rejected.get((a, b), []) + (self.rejected.get((b, a), []) if a != b else [])

    def between(self, a, b) -> List[Component]:
        """The components of a pair, in that order; stated either way round."""
        if (a, b) in self.blocks or a == b:
            return self.blocks.get((a, b), [])
        return [c.transposed for c in self.blocks.get((b, a), [])]

    def meshes(self, quantity) -> List[np.ndarray]:
        """Every list of energies on which something is stated of a quantity."""
        out = [s.mesh for s in self.short.get(quantity, [])]
        for (a, b), components in self.blocks.items():
            out += [c.rows for c in components if a == quantity] + [c.columns for c in components if b == quantity]
        return out

    def domain(self, quantity) -> Intervals:
        """Where the quantity has a covariance with itself, its sums aside."""
        meshes = [c.rows for c in self.blocks.get((quantity, quantity), [])] + [s.mesh for s in self.short.get(quantity, [])]
        return _joined([(m[0], m[-1]) for m in meshes])

    def not_zero(self, quantity) -> Intervals:
        """Where the evaluation does not say that every covariance of a quantity is zero."""
        if any(quantity in pair for pair in self.rejected):
            return EVERYWHERE
        out = [*_outside(EVERYWHERE, self.domain(quantity))]
        for pair, components in self.blocks.items():
            for c in (c if side == 0 else c.transposed for side in (0, 1) if pair[side] == quantity for c in components):
                out += [(c.rows[i], c.rows[i + 1]) for i in np.flatnonzero(np.any(c.matrix != 0, axis=1))]
        for s in self.short.get(quantity, []):
            out += [(s.mesh[i], s.mesh[i + 1]) for i in np.flatnonzero(s.values)]
        return _joined(out)

    def bounds(self, quantity) -> set:
        """The ends of the sums that a quantity depends on."""
        seen, todo, out = set(), [quantity], set()
        while todo:
            q = todo.pop()
            if q not in seen:
                seen.add(q)
                for rule in self.sums.get(q, []):
                    out |= {rule.low, rule.high}
                    todo += [term for _, term in rule.terms]
        return out

    def restated(self, quantity, low, high) -> list:
        """The quantities with which *quantity* has a covariance between two energies where it has none with itself.

        Inside a sum that is the covariance of the sum given a second time: it is not added to it.
        """
        def numbers(pair):
            return any(np.any(c.matrix[(c.rows[1:] > low) & (c.rows[:-1] < high)]) for c in self.between(*pair))

        others = [b if a == quantity else a for a, b in self.blocks if (a == quantity) != (b == quantity)]
        found = [q for q in dict.fromkeys(others) if numbers((quantity, q))]
        own = found and (numbers((quantity, quantity)) or any(
            np.any(s.values[(s.mesh[1:] > low) & (s.mesh[:-1] < high)]) for s in self.short.get(quantity, [])))
        return [] if own else found

    def segments(self, quantity) -> list:
        """``(low, high, {basis: coefficient})``: whose own deviations make up that of a quantity; None in a circle."""
        cuts = [0.0, *sorted(b for b in self.bounds(quantity) if 0 < b < np.inf), np.inf]
        return [(low, high, self._resolved(quantity, low, high, ())) for low, high in zip(cuts, cuts[1:])]

    def _resolved(self, quantity, low, high, path):
        rules = [r for r in self.sums.get(quantity, []) if r.low <= low and high <= r.high]
        if quantity in path or len(rules) > 1 or any(r.unread for r in rules):
            return None
        out = {} if rules and self.restated(quantity, low, high) else {quantity: 1.0}
        for coefficient, term in rules[0].terms if rules else ():
            inner = self._resolved(term, low, high, (*path, quantity))
            if inner is None:
                return None
            for q, c in inner.items():
                out[q] = out.get(q, 0.0) + coefficient * c
        return out


class IntervalState(IntEnum):
    """What the evaluation says of an average."""

    #: There is a covariance.
    GIVEN = 0
    #: It covers a part of the group.
    PARTIAL = 1
    #: There is none.
    NOT_GIVEN = 2


class PairState(IntEnum):
    """What the evaluation says of the covariance between two averages."""

    #: All of it.
    GIVEN = 0
    #: Only a part: what is given leaves out the covariances that the evaluation does not have.
    PARTIAL = 1
    #: Nothing.
    NOT_GIVEN = 2


def _joined(intervals) -> Intervals:
    out: List[List[float]] = []
    for low, high in sorted(map(tuple, intervals)):
        if out and low <= out[-1][1]:
            out[-1][1] = max(out[-1][1], high)
        elif high > low:
            out.append([low, high])
    return np.array(out, dtype=float).reshape(-1, 2)


def _common(a: Intervals, b: Intervals) -> Intervals:
    return _joined([(max(p[0], q[0]), min(p[1], q[1])) for p in a for q in b if max(p[0], q[0]) < min(p[1], q[1])])


def _outside(a: Intervals, b: Intervals) -> Intervals:
    """What *a* has out of *b*."""
    return _common(a, np.r_[-np.inf, b.ravel(), np.inf].reshape(-1, 2))


def _covers(ranges, edges) -> np.ndarray:
    """Which of the intervals between *edges* touch one of the ranges."""
    out = np.zeros(len(edges) - 1, dtype=bool)
    for low, high in ranges:
        out |= (edges[1:] > low) & (edges[:-1] < high)
    return out


def _support(table) -> Intervals:
    """Where a table is not identically zero."""
    x, y = np.asarray(table[0], dtype=float), np.asarray(table[1], dtype=float)
    live = np.r_[False, (y[:-1] != 0) | ((y[1:] != 0) & (np.asarray(table[2]) != HISTOGRAM)), False]
    turn = np.flatnonzero(live[1:] != live[:-1])
    return _joined(np.column_stack((x[turn[::2]], x[turn[1::2]])))


class AverageCovariance:
    """The covariance of the averages over groups of the quantities of one evaluation, at one temperature.

    Parameters
    ----------
    stated : Stated
        What the evaluation says.
    table : callable
        The ``(energies, values, laws)`` of a quantity; a ``KeyError`` if the evaluation does not have it.
    edges : array_like
        The groups, in eV, increasing.
    weight : Weight
        The flux.
    rate : callable
        The quantity whose reaction rate weighs the average of another (fission, for the neutrons per
        fission), or None where the flux does.
    negligible : float
        A group inside the range of a sum is given although some of its terms have no covariance there, if
        they are at most this part of the sum of all of them without signs (see :meth:`overlooked`).
    beside : dict
        ``{quantity: (given, unknown)}``: the energies where another source gives the covariance of a quantity
        that is not stated here, and those where it should and does not.
    checked : dict
        What :meth:`_check_against_the_file` has found, to share between the groups asked of one evaluation.
    """

    def __init__(self, stated: Stated, table: Callable, edges, weight: Weight, rate: Callable = lambda quantity: None,
                 negligible: float = 0.0, beside: Optional[dict] = None, checked: Optional[dict] = None):
        self.beside, self._checked = beside or {}, {} if checked is None else checked
        self.stated, self.edges, self.weight = stated, checked_structure(edges), checked_weight(weight)
        self._table, self._rate, self.negligible = table, rate, negligible
        #: The largest discrepancy found by every check so far, over what it allows. Above 1 is an ``ArithmeticError``.
        self.checks: Dict[str, float] = dict(stated.checks)
        self._kept: Dict[tuple, object] = {}
        self._segments = {q: stated.segments(q) for q in stated.sums}

    def _once(self, key, make):
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def table(self, quantity) -> Optional[tuple]:
        """The table of a quantity, or None if the evaluation does not have it."""
        def make():
            try:
                return self._table(quantity)
            except KeyError:
                return None
        return self._once(("table", quantity), make)

    def segments(self, quantity) -> list:
        """As :meth:`Stated.segments`."""
        return self._segments.get(quantity) or [(0.0, np.inf, {quantity: 1.0})]

    def basis(self, quantity) -> tuple:
        """The quantities whose own deviations make up that of *quantity*; one that the evaluation does not have adds nothing."""
        found = dict.fromkeys(q for _, _, found in self.segments(quantity) if found for q in found)
        return tuple(q for q in found if self.table(q) is not None)

    def lacking(self, quantity) -> Dict[Hashable, Intervals]:
        """The terms of a sum that the evaluation does not have, and the energies where their covariance is not zero."""
        out = {}
        for low, high, basis in self.segments(quantity):
            for q in basis or ():
                if self.table(q) is None and q in self.stated.quantities:
                    out[q] = _joined([*out.get(q, ()), *_common(self.stated.not_zero(q), np.array([[low, high]]))])
        return {q: where for q, where in out.items() if where.size}

    def _unresolved(self, quantity) -> list:
        """The energies where a quantity is stated as a sum that cannot be calculated."""
        return [*((low, high) for low, high, basis in self.segments(quantity) if basis is None),
                *(ends for where in self.lacking(quantity).values() for ends in where)]

    def absent(self, quantity) -> Intervals:
        """Where a quantity is not zero and the evaluation gives no covariance of it."""
        return self._once(("absent", quantity), lambda: self._absent(quantity, ()))

    def _absent(self, quantity, path):
        table = self.table(quantity)
        if table is None:
            return np.zeros((0, 2))
        if self.stated.reasons(quantity, quantity) or quantity in path:
            return _support(table)
        rules, found = self.stated.sums.get(quantity, []), []
        for rule in rules:
            for _, term in rule.terms:
                found += [*_common(self._absent(term, (*path, quantity)), np.array([[rule.low, rule.high]]))]
        found += self._unresolved(quantity)
        given, unknown = self.beside.get(quantity, ((), ()))
        found += [*unknown]
        own = _joined([*((r.low, r.high) for r in rules), *self.stated.domain(quantity), *given])
        return _common(_joined([*found, *_outside(EVERYWHERE, own)]), _support(table))

    def average(self, quantity):
        """The average of a quantity, as a :class:`~kika.processing.groups.GroupIntegrals`."""
        def make():
            table, rate = self.table(quantity), self._rate(quantity)
            if table is None:
                raise KeyError(f"the evaluation does not have {quantity}")
            if rate is None:
                return self._reaction_rate(quantity).cross_section()
            return factor_groups(self._once(("rate", rate), lambda: self._reaction_rate(rate)), table)
        return self._once(("average", quantity), make)

    def _reaction_rate(self, quantity):
        x, y, laws = self.table(quantity)
        return ReactionRate(x, y, self.edges, self.weight, laws)

    def _cells(self, quantity) -> np.ndarray:
        def make():
            cuts = [self.edges, *self.stated.meshes(quantity), *self.stated.cuts.get(quantity, [])]
            cuts += [np.array(sorted(self.stated.bounds(q))) for q in self.stated.sums if quantity in self.basis(q)]
            grid = np.unique(np.concatenate(cuts))
            return grid[(grid >= self.edges[0]) & (grid <= self.edges[-1])]
        return self._once(("cells", quantity), make)

    def _integral(self, cells, names, times=1):
        """The integral over cells of the flux to a power times the tables of some quantities, and of its absolute value."""
        shapes, functions, marks = self.weight.factors(cells[0], cells[-1])
        return Measure([*map(self.table, names), *shapes * times], [*functions] * times, np.concatenate([cells, marks]),
                       cells[0], cells[-1]).integrals(cells)

    def _over_cells(self, quantity, names, times=1):
        """:meth:`_integral` over the cells of a quantity, of the tables of others."""
        names = tuple(sorted(names, key=str))

        def make():
            cells = self._cells(quantity)
            value, size = self._integral(cells, names, times)
            group = np.searchsorted(self.edges, cells[:-1], side="right") - 1
            whole = self._whole(quantity, names) if times == 1 else self._integral(self.edges, names, times)[0]
            self._record(verified(f"cells of {quantity} add up to the group", abs(np.bincount(group, value, whole.size) - whole),
                                  0.1 * PROMISE * np.bincount(group, size, whole.size), self.edges))
            return value, size
        return self._once(("integral", quantity, names, times), make)

    def _parts(self, quantity, part):
        """``(whose deviation, ((factor by group, tables that weigh it), ...))`` of the parts of an average's deviation."""
        rate, one = self._rate(quantity), np.ones(self.edges.size - 1)
        own = (quantity, ((one, () if rate is None else (rate,)),))
        if rate is None:
            return [own] if part != "weight" else []
        average, moves = self.average(quantity).average, self.moves_with_rate(quantity)
        weighed = (rate, ((1.0 * moves, (quantity,)), (-np.where(np.isfinite(average) & moves, average, 0.0), ())))
        return {None: [own, weighed], "own": [own], "weight": [weighed]}[part]

    def _averaged_over(self, quantity) -> tuple:
        """The bounds of what each average of a quantity is taken over, and which of them every group is in, or -1."""
        return self.edges, np.arange(self.edges.size - 1)

    def moves_with_rate(self, quantity) -> np.ndarray:
        """The groups where the average of a quantity depends on the rate that weighs it: not where it is constant."""
        def make():
            (x, y), (bounds, holds) = self.table(quantity)[:2], self._averaged_over(quantity)
            steps = np.r_[0, np.cumsum(np.diff(y) != 0)]
            first, last = np.searchsorted(x, bounds[:-1], side="right") - 1, np.searchsorted(x, bounds[1:])
            within = (first >= 0) & (last < len(x))
            return (~within | (steps[np.minimum(last, len(x) - 1)] != steps[np.maximum(first, 0)]))[holds]
        return self._once(("moves", quantity), make)

    def _by_interval(self, average, part, basis, mesh, relative):
        """:meth:`_by_cell` with the interval of *mesh* that holds each cell, or -1. Zero in an average that is inside one
        interval of a relative covariance of what weighs it: all its weight moves by one factor, and the average does not."""
        (source, weights), (bounds, holds) = part, self._averaged_over(average)
        cells, (coefficient, group) = self._cells(basis), self._shares(source, basis)
        interval = np.where(cells[1:] <= mesh[-1], np.searchsorted(mesh, cells[:-1], side="right") - 1, -1)
        value, size = self._by_cell(average, part, basis, relative)
        if relative and basis == source and len(weights) == 2:
            over = holds[group]
            apart = (interval < 0) | (coefficient != 1) | np.r_[False, (interval[1:] != interval[:-1]) & (over[1:] == over[:-1])]
            whole = np.bincount(over + 1, apart, bounds.size)[1:] == 0
            left, right = (np.bincount(over + 1, v, bounds.size)[1:] for v in (value, size))
            self._record(verified(f"what the weight of {average} cannot move", np.where(whole, abs(left), 0.0), 1.0e-3 * PROMISE * right, bounds))
            value = np.where((over >= 0) & whole[over], 0.0, value)
        return value, size, interval

    def _shares(self, quantity, basis):
        """The coefficient of the deviation of *basis* in every cell of it, and the group of the cell."""
        def make():
            cells = self._cells(basis)
            coefficient = np.zeros(cells.size - 1)
            for low, high, found in self.segments(quantity):
                if found and basis in found:
                    coefficient[(cells[:-1] >= low) & (cells[1:] <= high)] = found[basis]
            return coefficient, np.searchsorted(self.edges, cells[:-1], side="right") - 1
        return self._once(("shares", quantity, basis), make)

    def _by_cell(self, average, part, basis, relative):
        """What every cell of *basis* puts in its group of *average* for a unit deviation, and without signs."""
        source, weights = part
        coefficient, group = self._shares(source, basis)
        value, size = np.zeros((2, group.size))
        for factor, tables in weights:
            v, s = self._over_cells(basis, (*tables, basis) if relative else tables)
            value, size = value + factor[group] * v, size + abs(factor[group]) * s
        divisor = self.average(average).divisor[group]
        with np.errstate(invalid="ignore", divide="ignore"):
            return coefficient * value / divisor, abs(coefficient) * size / divisor

    def _factor(self, average, part, basis, mesh, relative):
        """How much each interval of *mesh* counts in every group, and the same without signs."""
        value, size, interval = self._by_interval(average, part, basis, mesh, relative)
        inside, group = interval >= 0, self._shares(part[0], basis)[1]
        shape, at = (self.edges.size - 1, len(mesh) - 1), (group[inside], interval[inside])
        return tuple(csr_matrix((v[inside], at), shape) for v in (value, size))

    def covariance(self, a, b=None, parts=(None, None)) -> Tuple[np.ndarray, np.ndarray]:
        """The covariance of the averages of two quantities, and the sum of what makes it up without signs.

        Parameters
        ----------
        a, b : hashable
            The quantities; the variance of the first without the second.
        parts : tuple of {None, "own", "weight"}
            For an average over a reaction rate: the deviation of the quantity itself, that of the rate that
            weighs it, or both.
        """
        b = a if b is None else b
        out, size = self._assembled(a, b, parts)
        self._check_by_cell(out, size, a, b, parts)
        self._check_transposed(out, size, a, b, parts)
        for p, q in self._stated_pairs(a, b, parts):
            self._check_against_the_file(p, q)
        return out, size

    def _stated_pairs(self, a, b, parts):
        """The pairs of quantities whose stated matrices make up a covariance."""
        found = dict.fromkeys((p, q) for left in self._parts(a, parts[0]) for right in self._parts(b, parts[1])
                              for p in self.basis(left[0]) for q in self.basis(right[0]))
        return [pair for pair in found if self.stated.between(*pair)]

    def _assembled(self, a, b, parts):
        out, size = np.zeros((2, self.edges.size - 1, self.edges.size - 1))
        for left in self._parts(a, parts[0]):
            for right in self._parts(b, parts[1]):
                for p in self.basis(left[0]):
                    for q in self.basis(right[0]):
                        for c in self.stated.between(p, q):
                            rows, rows_size = self._factor(a, left, p, c.rows, c.relative)
                            columns, columns_size = self._factor(b, right, q, c.columns, c.relative)
                            out += (columns @ (rows @ c.matrix).T).T
                            size += (columns_size @ (rows_size @ abs(c.matrix)).T).T
                    if p in self.stated.short and p in self.basis(right[0]):
                        self._add_short(out, size, a, b, left, right, p)
        return out, size

    def _add_short(self, out, size, a, b, left, right, basis):
        (first, group), (second, _) = self._shares(left[0], basis), self._shares(right[0], basis)
        density = first * second * self._density(basis) / (self.average(a).divisor * self.average(b).divisor)[group]
        diagonal = np.arange(self.edges.size - 1)
        for f, tables in left[1]:
            for h, others in right[1]:
                value, magnitude = self._over_cells(basis, (*tables, *others), 2)
                factor = density * (f * h)[group]
                out[diagonal, diagonal] += np.bincount(group, factor * value, diagonal.size)
                size[diagonal, diagonal] += np.bincount(group, abs(factor) * magnitude, diagonal.size)

    def _density(self, quantity):
        """The variance times the width of the interval, in every cell of a quantity with a short-range variance."""
        cells = self._cells(quantity)
        out = np.zeros(cells.size - 1)
        for part in self.stated.short[quantity]:
            at = np.searchsorted(part.mesh, cells[:-1], side="right") - 1
            inside = (at >= 0) & (cells[1:] <= part.mesh[-1])
            out[inside] += (part.values * np.diff(part.mesh))[at[inside]]
        return out

    def _whole(self, quantity, names):
        """The integral over whole groups of what :meth:`_over_cells` integrates over cells, from the averages."""
        rate = self._rate(quantity)
        if names == (() if rate is None else (rate,)):
            return self.average(quantity).divisor
        for q in names:
            if [n for n in names if n != q] == [n for n in (self._rate(q),) if n is not None]:
                return self.average(q).integral
        return self._integral(self.edges, names)[0]

    def _check_by_cell(self, out, size, a, b, parts):
        """Some entries against a plain double sum over the cells of their two groups."""
        groups = self.edges.size - 1
        rows, columns = (np.unique(np.linspace(shift, groups - 1, min(groups, SAMPLE)).astype(int)) for shift in (0, min(1, groups - 1)))
        plain = np.zeros((rows.size, columns.size))
        for left in self._parts(a, parts[0]):
            for right in self._parts(b, parts[1]):
                for p in self.basis(left[0]):
                    for q in self.basis(right[0]):
                        kernels = self.stated.between(p, q)
                        if kernels:
                            plain += self._plain(a, b, left, right, p, q, kernels, rows, columns)
                    if p in self.stated.short and p in self.basis(right[0]):
                        plain += self._plain_short(a, b, left, right, p, rows, columns)
        at = np.ix_(rows, columns)
        self._record(verified(f"covariance of {a} and {b} against its sum over cells", abs(out[at] - plain),
                              1.0e-3 * PROMISE * size[at], self.edges[rows]))

    def _plain(self, a, b, left, right, p, q, kernels, rows, columns):
        """The sum over pairs of cells for the groups *rows* and *columns*, the kernel read from the interval that holds each cell."""
        def side(average, part, basis, chosen, meshes):
            cells, group = self._cells(basis), self._shares(part[0], basis)[1]
            kept = np.flatnonzero(np.isin(group, chosen))
            gather = (group[kept][:, None] == chosen).astype(float)
            values = {key: self._by_interval(average, part, basis, mesh, key[0])[0][kept] for key, mesh in meshes.items()}
            return (cells[kept], cells[kept + 1]), gather, values

        def inside(mesh, x):
            # By its ends: a cell between two neighbouring numbers has no middle.
            hit = (x[0][:, None] >= mesh[:-1]) & (x[1][:, None] <= mesh[1:])
            return hit.astype(float)

        named = [((c.relative, c.rows.tobytes()), (c.relative, c.columns.tobytes())) for c in kernels]
        (x, by_row, first), (y, by_column, second) = (
            side(a, left, p, rows, {k[0]: c.rows for k, c in zip(named, kernels)}), side(b, right, q, columns, {k[1]: c.columns for k, c in zip(named, kernels)}))
        total = np.zeros((x[0].size, y[0].size))
        for (row, column), c in zip(named, kernels):
            total += first[row][:, None] * (inside(c.rows, x) @ c.matrix @ inside(c.columns, y).T) * second[column]
        return by_row.T @ total @ by_column

    def _plain_short(self, a, b, left, right, basis, rows, columns):
        """The same for the short-range variance of *basis*: a sum over its cells, one group at a time."""
        cells = self._cells(basis)
        (first, group), (second, _) = self._shares(left[0], basis), self._shares(right[0], basis)
        total = np.zeros((rows.size, columns.size))
        for i, j in np.argwhere(rows[:, None] == columns):
            g = rows[i]
            k = np.flatnonzero(group == g)
            variance = sum(((part.mesh[:-1] <= cells[k][:, None]) & (cells[k + 1][:, None] <= part.mesh[1:])) @ (part.values * np.diff(part.mesh))
                           for part in self.stated.short[basis])
            square = sum(f[g] * h[g] * self._over_cells(basis, (*tables, *others), 2)[0][k] for f, tables in left[1] for h, others in right[1])
            total[i, j] = np.sum(first[k] * second[k] * variance * square) / (self.average(a).divisor[g] * self.average(b).divisor[g])
        return total

    def _check_transposed(self, out, size, a, b, parts):
        """Every entry against that of the pair the other way round, unless the evaluation states two that differ."""
        for p, q in self._stated_pairs(a, b, parts):
            if p == q and not all(np.array_equal(c.rows, c.columns) and np.array_equal(c.matrix, c.matrix.T) for c in self.stated.between(p, q)):
                return
            if p != q and (p, q) in self.stated.blocks and (q, p) in self.stated.blocks:
                return
        other = out if a == b and parts[0] == parts[1] else self._assembled(b, a, parts[::-1])[0]
        self._record(verified(f"covariance of {a} and {b} against that of {b} and {a}", abs(out - other.T), 1.0e-3 * PROMISE * size, self.edges))

    def _check_against_the_file(self, p, q):
        """The numbers stated of a pair, against this calculation on the energies where they are stated; once for each pair."""
        name = f"numbers stated of {p} and {q}"
        if (p, q) not in self._checked:
            components = self.stated.between(p, q)
            grid = np.unique(np.concatenate([mesh for c in components for mesh in (c.rows, c.columns)]))
            own = _OnTheFile(Stated({(p, q): components}), self._integrals_of_the_file(grid), grid)
            value, size = own._assembled(p, q, (None, None))
            averages, wanted = np.outer(own.average(p).average, own.average(q).average), np.zeros_like(value)
            there = np.isfinite(averages)
            for c in components:
                wanted += c.between(grid)[0] * (np.where(there, averages, 0.0) if c.relative else 1.0)
            self._checked[p, q] = verified(name, np.where(there, abs(value - wanted), 0.0), 1.0e-3 * PROMISE * size, grid)
        self._record(self._checked[p, q])

    def _integrals_of_the_file(self, grid):
        """The averages on every energy where something is stated, *grid* among them, shared by all the pairs."""
        found = self._checked.get("energies")
        if found is None or not np.isin(grid, found.edges).all():
            stated = self.stated
            meshes = [m for q in {*stated.short, *(q for pair in stated.blocks for q in pair)} for m in stated.meshes(q)]
            everywhere = np.unique(np.concatenate([grid, *meshes, *([] if found is None else [found.edges])]))
            found = self._checked["energies"] = self._alone(everywhere)
        return found

    def _alone(self, edges) -> "AverageCovariance":
        """The averages of the same quantities over other groups, under a constant flux."""
        return AverageCovariance(Stated(), self._table, edges, Weight.constant())

    def _record(self, found):
        for name, ratio in found.items():
            self.checks[name] = max(self.checks.get(name, 0.0), ratio)

    def coverage(self, quantity) -> np.ndarray:
        """The part of what each group averages where the evaluation gives a covariance of a quantity."""
        lost, size = self._uncovered(quantity)
        return np.where(size > 0, (size - lost) / np.where(size > 0, size, 1.0), 1.0)

    def _uncovered(self, quantity) -> tuple:
        """The integral of a quantity without signs in every group where there is no covariance of it, and all of it."""
        return self._once(("uncovered", quantity), lambda: self._split(quantity))

    def _split(self, quantity):
        groups = self.edges.size - 1
        absent = _common(self.absent(quantity), self.edges[[0, -1]].reshape(1, 2))
        if not absent.size:
            return np.zeros(groups), self.average(quantity).size
        cells = np.unique(np.concatenate([self.edges, absent.ravel()]))
        rate = self._rate(quantity)
        size = self._integral(cells, [q for q in (quantity, rate) if q is not None])[1]
        lost = (np.searchsorted(absent[:, 0], cells[:-1], side="right")
                > np.searchsorted(absent[:, 1], cells[:-1], side="right"))
        group = np.searchsorted(self.edges, cells[:-1], side="right") - 1
        return tuple(np.bincount(group, size * keep, groups) for keep in (lost, np.ones(lost.size)))

    def _without(self, quantity, where) -> tuple:
        """In the groups *where*, the part of a quantity, or of the terms it is a sum of, without a covariance; and all of it."""
        lost, size = map(np.array, self._uncovered(quantity))
        for rule in self.stated.sums.get(quantity, []):
            inside = where & (self.edges[:-1] >= rule.low) & (self.edges[1:] <= rule.high)
            inside &= ~_covers(self._unresolved(quantity), self.edges)
            if inside.any():
                parts = [(abs(c), *self._without(q, inside)) for c, q in rule.terms if self.table(q) is not None]
                lost[inside] = sum((c * gone for c, gone, _ in parts), np.zeros(lost.size))[inside]
                size[inside] = sum((c * whole for c, _, whole in parts), np.zeros(lost.size))[inside]
        return lost, size

    def overlooked(self, quantity) -> np.ndarray:
        """The part of the sum a quantity is that has no covariance, in the groups given in spite of it; zero elsewhere."""
        def make():
            out = np.zeros(self.edges.size - 1)
            partial = self.coverage(quantity) < 1
            if self.negligible and quantity in self.stated.sums and partial.any():
                lost, size = self._without(quantity, partial)
                share = np.divide(lost, size, out=np.ones(out.size), where=size > 0)
                found = partial & (share <= self.negligible)
                out[found] = np.maximum(share[found], np.finfo(float).tiny)
            return out
        return self._once(("overlooked", quantity), make)

    def state(self, quantity) -> np.ndarray:
        """An :class:`IntervalState` per group."""
        covered = np.where(self.overlooked(quantity) > 0, 1.0, self.coverage(quantity))
        out = np.full(covered.size, IntervalState.GIVEN, dtype=np.int8)
        out[covered < 1] = IntervalState.PARTIAL
        out[(covered == 0) | (self.average(quantity).state != GroupState.OK)] = IntervalState.NOT_GIVEN
        return out


class _OnTheFile(AverageCovariance):
    """The covariance on the energies where a pair is stated, with the integrals of *fine* added over each interval."""

    def __init__(self, stated: Stated, fine: AverageCovariance, edges):
        super().__init__(stated, fine._table, edges, fine.weight)
        self._fine = fine

    def average(self, quantity):
        return self._once(("average", quantity), lambda: self._fine.average(quantity).collapse(self.edges))

    def _over_cells(self, quantity, names, times=1):
        first, last = np.searchsorted(self._fine.edges, self.edges[:-1]), np.searchsorted(self._fine.edges, self.edges[-1])
        return tuple(np.add.reduceat(v[:last], first) for v in self._fine._over_cells(quantity, names, times))
