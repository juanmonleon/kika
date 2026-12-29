"""The covariance of averaged Legendre coefficients, in the frame of the evaluation and in the other one.

A coefficient of one frame is a sum of those of the other, with factors that depend on the incident energy. What an
evaluation states of some orders is taken through that sum before the average, and the orders of which it states
nothing are left out and counted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from ...algebra import HISTOGRAM, LINLIN, Measure, legendre_projection, refine, smooth_integrals
from ..groups import GroupIntegrals, ReactionRate, Weight
from ..groups.angular import Cosines, CosineTable, TwoBody, _coefficients, _in_laboratory, _quadrature, legendre_groups
from .intervals import AverageCovariance, Stated, _joined

__all__ = ["AngularAverages", "AngularDistribution", "AngularTables", "CENTER", "LAB"]

LAB, CENTER = "lab", "centerOfMass"
#: The orders of the laboratory that a coefficient of the centre of mass is made of.
SERIES = 40
#: Of a coefficient read as a table that is not one, for the derivatives with respect to the resonance parameters.
LINEAR = 1.0e-8
_WIDEST = 1.0e12  # eV, above any evaluation


@dataclass(frozen=True)
class AngularDistribution:
    """The distribution of one reaction, and the orders of which there is a covariance.

    Parameters
    ----------
    cosines : Cosines
        The distributions, in their frame.
    kinematics : TwoBody or None
        Those of the change of frame; None if there is none.
    stated : str
        The frame of the covariances, ``"lab"`` or ``"centerOfMass"``.
    orders : tuple of int
        Those with a covariance of their own.
    """

    cosines: Cosines
    kinematics: Optional[TwoBody]
    stated: str
    orders: Tuple[int, ...]

    @property
    def frames(self) -> tuple:
        """The frames in which the covariance can be given, that of the evaluation first."""
        if self.kinematics is None or self.cosines.frame == LAB:
            return (self.stated,)
        return self.stated, CENTER if self.stated == LAB else LAB


@dataclass(frozen=True)
class _Change:
    """What multiplies the coefficient *source* of the frame of the covariances in the coefficient *order* of *frame*."""

    mt: int
    frame: str
    source: int
    order: int


@dataclass(frozen=True)
class _Family:
    """Functions of the energy, smooth between *cuts*: ``function(start, past)`` has one column for each."""

    key: tuple
    cuts: np.ndarray
    function: Callable
    count: int


class AngularTables:
    """The Legendre coefficients ``(MT, order, frame)`` of an evaluation, as tables or as functions of the energy.

    Parameters
    ----------
    distributions : dict
        ``{MT: AngularDistribution}``.
    """

    def __init__(self, distributions: Dict[int, AngularDistribution]):
        self.distributions, self._kept = distributions, {}

    def _once(self, key, make):
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def is_table(self, q) -> bool:
        """Whether a coefficient is a table: in the frame of the distributions."""
        return q[2] == self.distributions[q[0]].cosines.frame

    def stated(self, q) -> bool:
        """Whether a coefficient is in the frame of the covariances."""
        return q[2] == self.distributions[q[0]].stated

    def top(self, mt) -> int:
        """The highest order with a covariance."""
        return max(self.distributions[mt].orders)

    def table(self, q) -> tuple:
        """A coefficient against the energy, or one wherever there is a distribution if it is not a table."""
        if q[0] not in self.distributions:
            raise KeyError(q)
        return self._once(("table", q), lambda: self._table(q))

    def _table(self, q):
        x, y, laws = [], [], []
        for law, e, nodes in self.regions(q[0]):
            if x:
                laws.append([LINLIN])
            x.append(e)
            y.append(_coefficients(nodes, np.array([0, q[1]]))[:, 1] if self.is_table(q) else np.ones(e.size))
            laws.append(np.full(e.size - 1, law if self.is_table(q) else HISTOGRAM))
        return np.concatenate(x), np.concatenate(y), np.concatenate(laws).astype(int)

    def linear(self, q) -> tuple:
        """A coefficient as a table, to :data:`LINEAR` if it is not one."""
        if self.is_table(q):
            return self.table(q)

        def make():
            family, order = self.function(q)
            # Every cut twice, as the end of one piece and the start of the next: there can be a step in it.
            x = np.repeat(family.cuts, 2)[1:-1]

            def value(energies, owner):
                start = x[owner]
                return family.function(start, (energies - start)[:, None])[:, 0, order]

            piece = np.arange(x.size) // 2 * 2
            found = refine(x, value(x, piece), value, lambda actual, chord: abs(actual - chord) / LINEAR, log_x=np.ones(x.size - 1, dtype=bool))
            return found.x, found.y, LINLIN
        return self._once(("linear", q), make)

    def regions(self, mt) -> list:
        """The distributions up to the first that is zero, which some evaluations have at their highest energies."""
        def make():
            out = []
            for law, e, nodes in self.distributions[mt].cosines.regions:
                e = np.minimum(np.asarray(e, dtype=float), _WIDEST)
                null = [k for k, node in enumerate(nodes) if not np.any(node.f if isinstance(node, CosineTable) else np.asarray(node)[:1])]
                last = null[0] if null else e.size
                if last > 1:
                    out.append((law, e[:last], nodes[:last]))
                if null:
                    break
            if not out:
                raise KeyError(mt)
            return out
        return self._once(("regions", mt), make)

    def one_to_one(self, mt) -> float:
        """The energy above which each cosine of the laboratory is one of the centre of mass."""
        body = self.distributions[mt].kinematics
        return max((c for c in (body.threshold, body.equal) if np.isfinite(c)), default=0.0)

    def function(self, name) -> Optional[Tuple[_Family, int]]:
        """The functions one of which is *name*, and which; None for a table."""
        if isinstance(name, _Change):
            return self._change(name.mt, name.frame, name.source, max(name.order, self.top(name.mt))), name.order
        if isinstance(name, tuple) and not self.is_table(name):
            top = self.top(name[0])
            return self._in_laboratory(name[0], top if name[1] <= top else SERIES), name[1]
        return None

    def _in_laboratory(self, mt, top) -> _Family:
        """Every order up to *top* in the laboratory, of a distribution in the centre of mass."""
        def make():
            body, orders = self.distributions[mt].kinematics, np.arange(top + 1)
            parts = [(e[0], *_in_laboratory(law, e, nodes, orders, body)) for law, e, nodes in self.regions(mt)]
            starts = np.array([p[0] for p in parts])

            def function(start, past):
                which = np.maximum(np.searchsorted(starts, start, side="right") - 1, 0)
                out = np.empty(past.shape + (top + 1,))
                for k in np.unique(which):
                    here = which == k
                    out[here] = parts[k][2](None, start[here], past[here])
                return out
            return _Family(("lab", mt, top), np.unique(np.concatenate([p[1] for p in parts])), function, top + 1)
        return self._once(("lab", mt, top), make)

    def _change(self, mt, frame, source, top) -> _Family:
        """:class:`_Change` for every order up to *top*."""
        def make():
            body, found = self.distributions[mt].kinematics, self.regions(mt)
            first, last = found[0][1][0], found[-1][1][-1]
            series = max(SERIES, top) if frame == CENTER or source > self.top(mt) else self.top(mt)
            low = max(first, self.one_to_one(mt)) if frame == CENTER else first
            mu, (w,) = _quadrature((np.ones(1),), series + top)
            w = 2.0 * w
            known = self._kept.setdefault(("projections", mt, frame, top, series), {})

            def function(start, past):
                key = start.tobytes() + past.tobytes()
                if key not in known:
                    while len(known) > 8:
                        del known[next(iter(known))]
                    x = (start[:, None] + past)[..., None]
                    lab = body.lab_cosine(mu, x)
                    known[key] = (legendre_projection(w, lab, mu, top, series) if frame == LAB
                                  else legendre_projection(w * body.lab_slope(mu, x), mu, lab, top, series))
                return known[key][..., source]

            inside = [c for c in (body.threshold, body.equal) if low < c < last]
            return _Family(("change", mt, frame, source, top), np.unique(np.r_[low, inside, last]), function, top + 1)
        return self._once(("change", mt, frame, source, top), make)


class AngularAverages(AverageCovariance):
    """:class:`AverageCovariance` with the Legendre coefficients ``(MT, order, frame)`` among its quantities.

    Parameters
    ----------
    stated, table, edges, weight, negligible, beside, checked
        As in :class:`AverageCovariance`, the table for the quantities that are not coefficients.
    angular : AngularTables
        The coefficients.
    by_rate : bool
        Whether a coefficient is averaged over the reaction rate, or over the flux alone.
    """

    def __init__(self, stated: Stated, table: Callable, edges, weight: Weight, angular: AngularTables, by_rate: bool = True,
                 negligible: float = 0.0, beside=None, checked=None):
        self.angular, self._by_rate, self._sections = angular, by_rate, table
        super().__init__(stated, lambda q: angular.table(q) if isinstance(q, tuple) else table(q), edges, weight,
                         lambda q: q[0] if by_rate and isinstance(q, tuple) else None, negligible, beside, checked)

    def _alone(self, edges):
        return AngularAverages(Stated(), self._sections, edges, Weight.constant(), self.angular, by_rate=False)

    def _elsewhere(self, quantity) -> bool:
        """Whether a quantity is a coefficient out of the frame of the covariances."""
        return isinstance(quantity, tuple) and not self.angular.stated(quantity)

    def average(self, quantity):
        if not isinstance(quantity, tuple) or self.angular.is_table(quantity):
            return super().average(quantity)
        (mt, order, _), (x, _, _) = quantity, self.table(quantity)
        distribution, top = self.angular.distributions[mt], max(order, self.angular.top(mt))

        def make():
            rate = (self._once(("rate", mt), lambda: self._reaction_rate(mt)) if self._by_rate
                    else ReactionRate(np.array([x[0], x[-1]]), np.ones(2), self.edges, self.weight))
            return legendre_groups(rate, Cosines(self.angular.regions(mt), distribution.cosines.frame), np.arange(top + 1), distribution.kinematics)

        found = self._once(("averages", mt, top), make)
        return GroupIntegrals(found.edges, found.integral[:, order], found.size[:, order], found.error[:, order],
                              found.divisor, found.covered, found.state, found.checks)

    def _integral(self, cells, names, times=1):
        smooth = [found for found in map(self.angular.function, names) if found is not None]
        if not smooth:
            return super()._integral(cells, names, times)
        tables = tuple(n for n in names if self.angular.function(n) is None)
        families, at = zip(*smooth)
        key = ("family", cells.tobytes(), tables, times, *(f.key for f in families))
        values, size = self._once(key, lambda: self._integrals_of(cells, tables, families, times))
        return values[:, np.ravel_multi_index(at, [f.count for f in families])], size

    def _integrals_of(self, cells, tables, families, times):
        """The integrals of every product of one function of each family, and that of the rest without signs."""
        shapes, functions, marks = self.weight.factors(cells[0], cells[-1])
        measure = Measure([*map(self.table, tables), *shapes * times], [*functions] * times, np.concatenate([cells, marks]), cells[0], cells[-1])
        low, high = max(f.cuts[0] for f in families), min(f.cuts[-1] for f in families)
        cuts = np.unique(np.concatenate([f.cuts for f in families]))
        cuts = cuts[(cuts >= low) & (cuts <= high)]

        def product(_, start, past):
            out = families[0].function(start, past)
            for f in families[1:]:
                out = (out[..., None] * f.function(start, past)[..., None, :]).reshape(past.shape + (-1,))
            return out

        values, _ = smooth_integrals(measure, cuts, product, int(np.prod([f.count for f in families])), cells, bounded=True)
        return values, measure.integrals(cells)[1]

    def _parts(self, quantity, part):
        if not self._elsewhere(quantity):
            return super()._parts(quantity, part)
        (mt, order, frame), one = quantity, np.ones(self.edges.size - 1)
        distribution, rate = self.angular.distributions[mt], (mt,) if self._by_rate else ()
        own = [((mt, m, distribution.stated), ((one, (*rate, _Change(mt, frame, m, order))),)) for m in distribution.orders]
        return ([] if part == "weight" else own) + (super()._parts(quantity, "weight") if part != "own" else [])

    def _absent(self, quantity, path):
        if not self._elsewhere(quantity):
            return super()._absent(quantity, path)
        mt, order, frame = quantity
        out = super()._absent((mt, order, self.angular.distributions[mt].stated), path)
        return _joined([*out, (0.0, self.angular.one_to_one(mt))]) if frame == CENTER else out

    def missing(self, quantity) -> np.ndarray:
        """The part of each average that comes from orders without a covariance, the parts of all of them taken without signs."""
        mt, order, frame = quantity
        distribution = self.angular.distributions[mt]
        if not self._elsewhere(quantity):
            return np.zeros(self.edges.size - 1)
        rate = (mt,) if self._by_rate else ()
        size = {m: abs(self._integral(self.edges, (*rate, (mt, m, distribution.stated), _Change(mt, frame, m, order)))[0])
                for m in range(1, SERIES + 1)}
        whole = sum(size.values())
        return np.divide(sum(v for m, v in size.items() if m not in distribution.orders), whole, out=np.zeros(whole.size), where=whole > 0)
