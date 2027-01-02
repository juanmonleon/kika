"""The integrals of one reaction per group, and what each group could be given."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Sequence, Tuple

import numpy as np

from ...algebra import LINLIN, Measure, ScaledMeasure, evaluate, left_limit, validate
from .weights import Weight

__all__ = ["GroupIntegrals", "GroupState", "ReactionRate", "checked_structure", "cross_section_groups", "factor_groups"]

#: A group misses data when more than this part of its weight has none.
COVERAGE = 1.0e-9
#: Largest estimated error of an integral, over the integral of the absolute value.
PROMISE = 1.0e-9
#: A bound at less than this part of an end of the evaluation from it is that end.
END = 1.0e-6
#: The same integral along two sets of panels, over itself.
CLOSURE = 1.0e-10
#: Two integrals of the same differ by rounding up to this part of the integral of the absolute value.
CANCELLATION = 1.0e-13


class GroupState(IntEnum):
    """What a group has: an average (:attr:`OK`) or the reason why there is none."""

    OK = 0
    #: The data end inside the group.
    PARTIAL_DATA = 1
    #: The data reach no part of the group.
    NO_DATA = 2
    #: The weight is zero in the whole group.
    NO_WEIGHT = 3
    #: The reaction rate that divides is zero in the whole group.
    ZERO_RATE = 4


def checked_structure(edges) -> np.ndarray:
    """A group structure as an array: finite energies in eV, increasing, the first not negative.

    Parameters
    ----------
    edges : str or array_like
        The energies, or the name of a structure of ``kika.energy_grids.grids``.

    Returns
    -------
    ndarray

    Raises
    ------
    ValueError
        If it is anything else. A decreasing structure is not turned around.
    """
    if isinstance(edges, str):
        from ...energy_grids import grids
        bounds = getattr(grids, edges, None)
        if not isinstance(bounds, list):
            raise ValueError(f"{edges!r} is not a group structure of kika.energy_grids.grids")
        # 1e-11 * 1e6 is below 1e-5, where evaluations and tabulated fluxes start
        edges = [float(f"{bound * 1.0e6:.15g}") for bound in bounds]
    edges = np.array(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges)) or edges[0] < 0 or np.any(np.diff(edges) <= 0):
        raise ValueError("a group structure is an increasing list of two or more energies in eV, none negative")
    return edges


def on_the_ends(edges, ends) -> Tuple[np.ndarray, tuple]:
    """A structure with its bounds on the ends of an evaluation, where they miss them by rounding.

    Parameters
    ----------
    edges : str or array_like
        As in :func:`checked_structure`.
    ends : sequence of float or None
        The first and the last energy of the evaluation, in eV. None leaves the structure as it is.

    Returns
    -------
    tuple of (ndarray, tuple)
        The structure, and ``(asked, taken)`` of every bound that moved, by less than a millionth of itself.
    """
    edges, moved = checked_structure(edges).copy(), []
    for end in ends or ():
        near = int(np.argmin(np.abs(edges - end)))
        if 0 < abs(edges[near] - end) < END * end:
            moved.append((float(edges[near]), float(end)))
            edges[near] = end
    return edges, tuple(moved)


def rounding_note(moved) -> str:
    """What :func:`on_the_ends` did, in a sentence; empty if nothing."""
    if not moved:
        return ""
    most = max(abs(asked - taken) / taken for asked, taken in moved)
    return " and ".join(f"the bound at {asked:.17g} eV" for asked, _ in moved) + (
        f" {'is' if len(moved) == 1 else 'are'} taken as the end of the evaluation, {' and '.join(f'{taken:g}' for _, taken in moved)} eV (off by {most:.1g} of it at most)")


def checked_weight(weight) -> Weight:
    """*weight*, or a ``TypeError`` if it is not a :class:`Weight`."""
    if not isinstance(weight, Weight):
        raise TypeError(f"the flux has to be a Weight, not a {type(weight).__name__}: Weight.table takes any other shape")
    return weight


@dataclass(frozen=True)
class GroupIntegrals:
    """Integrals of one quantity over the groups of a structure.

    Attributes
    ----------
    edges : numpy.ndarray
        The structure, in eV.
    integral : numpy.ndarray
        ``int weight * quantity dE``, the groups along the first axis.
    size, error : numpy.ndarray
        The integral of the absolute value and the estimated error of the
        integral, of the same shape.
    divisor : numpy.ndarray
        What an average divides by, one per group: the integral of the weight for
        a cross section, and of weight times reaction rate for a factor of it.
    covered : numpy.ndarray
        The part of *divisor* where there are data.
    state : numpy.ndarray
        A :class:`GroupState` per group.
    checks : dict
        The largest discrepancy of every check that was made, over what it allows.
    """

    edges: np.ndarray
    integral: np.ndarray
    size: np.ndarray
    error: np.ndarray
    divisor: np.ndarray
    covered: np.ndarray
    state: np.ndarray
    checks: dict = field(default_factory=dict)

    @property
    def average(self) -> np.ndarray:
        """``integral / divisor``; ``nan`` in a group whose state is not :attr:`GroupState.OK`."""
        shape = (-1,) + (1,) * (self.integral.ndim - 1)
        good = self.state == GroupState.OK
        divisor = np.where(good, self.divisor, np.nan).reshape(shape)
        return self.integral / divisor

    def collapse(self, edges) -> "GroupIntegrals":
        """The same on a structure whose energies are all among the edges of this one.

        Raises
        ------
        ValueError
            If an energy is not.
        """
        edges = checked_structure(edges)
        at = np.searchsorted(self.edges, edges)
        if at[-1] >= self.edges.size or np.any(self.edges[at] != edges):
            raise ValueError("a structure can only be collapsed to energies that it holds")

        def total(values):
            return np.add.reduceat(values[:at[-1]], at[:-1], axis=0)

        parts = {name: total(getattr(self, name)) for name in ("integral", "size", "error", "divisor", "covered")}
        zero = GroupState.ZERO_RATE if np.any(self.state == GroupState.ZERO_RATE) else GroupState.NO_WEIGHT
        return replace(self, edges=edges, state=_states(parts["divisor"], parts["covered"], zero), **parts)


def _states(divisor, covered, zero):
    state = np.full(divisor.size, GroupState.OK, dtype=np.int8)
    state[np.abs(divisor - covered) > COVERAGE * np.abs(divisor)] = GroupState.PARTIAL_DATA
    state[(covered == 0) & (divisor != 0)] = GroupState.NO_DATA
    state[divisor == 0] = zero
    return state


def verified(name: str, off, allowed, edges) -> dict:
    """``{name: largest off / allowed}``.

    Raises
    ------
    ArithmeticError
        If one is above what is allowed.
    """
    off, allowed = np.broadcast_arrays(off, allowed)
    if not off.size:
        return {name: 0.0}
    ratio = np.where(off > 0, off / np.where(allowed > 0, allowed, np.finfo(float).tiny), 0.0)
    if not np.all(ratio <= 1):
        i = np.unravel_index(int(np.argmax(np.where(np.isnan(ratio), np.inf, ratio))), ratio.shape)
        raise ArithmeticError(f"{name}: the group from {edges[i[0]]:g} eV is off by {off[i]:.3g}, and {allowed[i]:.3g} is allowed")
    return {name: float(ratio.max())}


def _range(table, edges) -> Tuple[np.ndarray, np.ndarray]:
    """The smallest and the largest value of a table in every group, zero below its start."""
    x, y, laws = validate(*table)
    lo, hi = edges[:-1], edges[1:]
    start, stop = evaluate(x, y, laws, lo), left_limit(x, y, laws, hi)
    first, last = np.searchsorted(x, lo, side="right"), np.searchsorted(x, hi, side="left")
    at, some = np.column_stack((first, np.maximum(first, last))).ravel(), last > first
    low, high = np.minimum(start, stop), np.maximum(start, stop)
    for out, ufunc in ((low, np.minimum), (high, np.maximum)):
        out[some] = ufunc(out, ufunc.reduceat(np.r_[y, 0.0], at)[::2])[some]
    return low, high


def _between_bounds(out: GroupIntegrals, table) -> GroupIntegrals:
    """*out*, once every average is seen to lie between two values of the table it averages."""
    good = out.state == GroupState.OK
    low, high = (v[good] for v in _range(table, out.edges))
    mean = out.average[good]
    off = np.maximum(np.maximum(low - mean, mean - high), 0.0)
    return replace(out, checks=out.checks | verified("average between bounds", off, 2 * PROMISE * np.maximum(-low, high).clip(0.0)
                                                     + 2 * PROMISE * np.abs(mean), out.edges[:-1][good]))


def _domain(tables: Sequence[Tuple], edges) -> Tuple[float, float]:
    """Where a product of tables is known: a table that starts at zero is zero below its start."""
    lo, hi = edges[0], edges[-1]
    for x, y, _ in tables:
        if y[0] != 0:
            lo = max(lo, x[0])
        hi = min(hi, x[-1])
    return lo, hi


def _measure(weight: Weight, tables, edges, cuts=()) -> Measure:
    shapes, functions, marks = weight.factors(edges[0], edges[-1])
    return Measure([*tables, *shapes], functions, np.concatenate([edges, marks, cuts]), edges[0], edges[-1])


def flux_groups(edges, weight: Weight) -> np.ndarray:
    """The integral of a weight over every group."""
    edges = checked_structure(edges)
    return _measure(checked_weight(weight), [], edges).integrals(edges)[0]


def _part(measure: Measure, edges, lo, hi) -> np.ndarray:
    """The integral of a measure per group, over what lies between *lo* and *hi* (both among its cuts)."""
    if not lo < hi:
        return np.zeros(edges.size - 1)
    return measure.integrals(np.clip(edges, lo, hi))[0]


def cross_section_groups(energies, values, edges, weight: Weight, laws=2) -> GroupIntegrals:
    """The integrals of a cross section, whose average divides by the weight of the whole group.

    Parameters
    ----------
    energies, values : array_like
        The table, in eV. Below a first point of value zero the cross section is
        zero; below any other, and above the last point, it has no data.
    edges : array_like
        The structure, in eV.
    weight : Weight
        The flux.
    laws
        One ENDF-6 interpolation code (1 to 5) for all, or one per interval.

    Returns
    -------
    GroupIntegrals
        In the unit of *values* times that of the weight times eV.
    """
    return ReactionRate(energies, values, edges, weight, laws).cross_section()


class ReactionRate:
    """A weight times a cross section over a structure, and the integrals of anything else against it.

    Parameters
    ----------
    energies, values, laws
        The cross section, as in :func:`cross_section_groups`.
    edges : array_like
        The structure, in eV.
    weight : Weight
        The flux.

    Attributes
    ----------
    edges : numpy.ndarray
        The structure.
    known : numpy.ndarray
        Whether the cross section has data in the whole of each group.
    positive : bool
        Whether the cross section is nowhere negative.
    """

    def __init__(self, energies, values, edges, weight: Weight, laws=2):
        self.edges = checked_structure(edges)
        self._weight = checked_weight(weight)
        self._section = (np.asarray(energies, dtype=float), np.asarray(values, dtype=float), laws)
        self._kept = {}
        self._domain = lo, hi = _domain([self._section], self.edges)
        self.known = (self.edges[:-1] >= lo) & (self.edges[1:] <= hi)
        self.positive = bool(np.all(self._section[1] >= 0))
        self.checks = self._weight_closure()

    def _weight_closure(self):
        """The flux on the panels of the cross section against the flux on its own."""
        x = self._section[0]
        lo, hi = max(x[0], self.edges[0]), min(x[-1], self.edges[-1])
        if not lo < hi:
            return {}
        cells = np.clip(self.edges, lo, hi)
        own = _measure(self._weight, [], self.edges, [lo, hi]).integrals(cells)[0]
        here = _measure(self._weight, [(x, np.ones(x.size), LINLIN)], self.edges).integrals(cells)[0]
        return verified("flux along the cross section", np.abs(here - own), CLOSURE * own, self.edges)

    def cross_section(self) -> GroupIntegrals:
        """The integrals of the cross section, whose average divides by the flux of the whole group."""
        lo, hi = self._domain
        flux = _measure(self._weight, [], self.edges, [lo, hi])
        integral, size = self.times().integrals(self.edges)
        out = _result(self.edges, integral, size, 1e-11 * size, _part(flux, self.edges, self.edges[0], self.edges[-1]),
                      _part(flux, self.edges, lo, hi), GroupState.NO_WEIGHT)
        return _between_bounds(replace(out, checks=out.checks | self.checks), self._section)

    def times(self, factors=()) -> Measure:
        """The measure ``weight * cross section * factors``.

        Parameters
        ----------
        factors : sequence
            Tables ``(energies, values, laws)`` or functions of an array of energies.
        """
        key = tuple(id(f) for f in factors)
        if key not in self._kept:
            for old in [k for k in self._kept if k][:-3]:
                del self._kept[old]
            if 0 < len(factors) < 3 and not any(callable(f) or np.any(np.asarray(f[2]) > LINLIN) for f in factors):
                self._kept[key] = ScaledMeasure(self.times(), factors), factors
                return self._kept[key][0]
            shapes, functions, marks = self._weight.factors(self.edges[0], self.edges[-1])
            tables = [f for f in factors if not callable(f)]
            self._kept[key] = Measure([self._section, *tables, *shapes], [*functions, *(f for f in factors if callable(f))],
                                      np.concatenate([self.edges, marks]), self.edges[0], self.edges[-1]), factors
        return self._kept[key][0]

    @property
    def groups(self) -> np.ndarray:
        """The reaction rate of every group."""
        return self.times().integrals(self.edges)[0]

    def between(self, factors, lo, hi) -> np.ndarray:
        """The integral of :meth:`times` per group, over what lies between two energies."""
        measure = self.times(factors)
        lo, hi = max(lo, measure.range[0]), min(hi, measure.range[1])
        out = np.zeros(self.edges.size - 1)
        if lo < hi:
            bounds = np.clip(self.edges, lo, hi)
            some = np.flatnonzero(np.diff(bounds) > 0)
            out[some] = measure.integrate(lambda i, a, q: np.ones(q.shape), bounds[some], bounds[some + 1], 1.0)[0]
        return out

    def result(self, integral, size, error, divisor, covered, zero=GroupState.ZERO_RATE, rounding=0.0) -> GroupIntegrals:
        """Integrals against the rate, with the state of each group."""
        if not self.positive:
            # a rate that cancels is small beside the rounding of its parts
            near = np.abs(divisor - covered) <= CANCELLATION * self.times().integrals(self.edges)[1]
            covered = np.where(near & (covered != 0), divisor, covered)
        out = _result(self.edges, integral, size, error, divisor, covered, zero, rounding)
        out.state[~self.known & (out.state == GroupState.OK)] = GroupState.PARTIAL_DATA
        return replace(out, checks=out.checks | self.checks)


def factor_groups(rate: ReactionRate, factor) -> GroupIntegrals:
    """The integrals of a factor of a cross section, whose average divides by the reaction rate.

    Parameters
    ----------
    rate : ReactionRate
        The cross section and the weight.
    factor : tuple
        The factor's ``(energies, values, laws)``: a multiplicity, a yield.

    Returns
    -------
    GroupIntegrals
        ``divisor`` is the reaction rate, so an average conserves the production.
    """
    factor = tuple(np.asarray(v, dtype=float) for v in factor[:2]) + (factor[2],)
    lo, hi = _domain([factor], rate.edges)
    integral, size = rate.times([factor]).integrals(rate.edges)
    out = rate.result(integral, size, 1e-11 * size, rate.times().integrals(rate.edges)[0], rate.between((), lo, hi))
    return _between_bounds(out, factor) if rate.positive else out


def _result(edges, integral, size, error, divisor, covered, zero, rounding=0.0) -> GroupIntegrals:
    checks = verified("estimated error", error, PROMISE * size + rounding, edges)
    state = _states(divisor, covered, zero)
    none = state == GroupState.NO_DATA
    checks |= verified("nothing where there are no data", np.abs(integral[none]), 0.0, edges[:-1][none])
    return GroupIntegrals(edges, integral, size, error, divisor, covered, state, checks)
