"""Integrals against a rough measure ``f_1(x) f_2(x) ... dx``: products of tables and smooth functions.

A :class:`Measure` cuts the line wherever a factor is not smooth and integrates
every panel by Gauss-Legendre, comparing two rules and halving the panels where
they differ. Another function ``g`` is integrated against it without going back
to the panels: on any interval the measure is replaced by eight points that give
the same integral for every polynomial up to degree 7, so ``g`` is evaluated a
few times however many panels the interval holds.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Sequence, Tuple

import numpy as np

from .evaluate import panel_value
from .laws import HISTOGRAM, LINLIN, validate
from .refine import RefinementError

__all__ = ["Measure", "ScaledMeasure"]

#: The two rules of a panel may differ by this part of the integral of the absolute value.
PANEL_AGREEMENT = 1.0e-11
#: Halvings of one panel, or of one interval of :meth:`Measure.integrate`, before it is an error.
MAX_HALVINGS = 60
#: Pieces still being halved, per piece at the start and on top of that, before it is an error.
MAX_GROWTH = (64, 4096)


@lru_cache(maxsize=64)
def _gauss(order: int):
    return np.polynomial.legendre.leggauss(order)


_POINTS = 8
_X, _W = _gauss(_POINTS)
_P = np.polynomial.legendre.legvander(_X, _POINTS - 1)
_FROM_MOMENTS = (np.arange(_POINTS) + 0.5)[:, None] * _P.T * _W
_TAIL = _FROM_MOMENTS[-2:]
#: Panels worked out at once, so that the arrays stay in the cache.
_ROWS = 512


def _middle(a, b):
    """Halfway in ``x``, or in ``ln x`` for a positive interval wider than a factor of 2."""
    with np.errstate(invalid="ignore"):
        return np.where((a > 0) & (b > 2 * a), np.sqrt(np.abs(a)) * np.sqrt(np.abs(b)), 0.5 * (a + b))


def _past(lo, hi, nodes=_X):
    """How far past *lo* the *nodes* of ``[-1, 1]`` fall in ``[lo, hi]``."""
    return 0.5 * (hi - lo)[:, None] * (nodes + 1.0)


def _moments(past, weight, lo, hi):
    """Moments of the points ``lo + past`` with *weight*, against the Legendre polynomials of ``[lo, hi]``."""
    out = np.empty((past.shape[0], _POINTS))
    for start in range(0, past.shape[0], _ROWS):
        rows = slice(start, start + _ROWS)
        u, w = 2.0 * past[rows] / (hi[rows] - lo[rows])[:, None] - 1.0, weight[rows]
        before, now, after = np.zeros_like(u), np.ones_like(u), np.empty_like(u)
        for k in range(_POINTS):
            out[rows, k] = np.einsum("ij,ij->i", w, now)
            # ((2 k + 1) u now - k before) / (k + 1)
            np.multiply(2 * k + 1, u, out=after)
            after *= now
            before *= k
            after -= before
            after /= k + 1
            before, now, after = now, after, before
    return out


class Measure:
    """The measure ``prod f_i(x) dx`` of some tables and smooth functions, on the range that every table covers.

    Parameters
    ----------
    tables : sequence of tuple
        Each ``(x, y, laws)``: abscissae (non-decreasing), ordinates, and one
        interpolation law per interval (codes 1-5) or one code for all.
    functions : sequence of callable
        Smooth functions of an array of abscissae.
    cuts : array_like
        Points where a function is not smooth, or that a later call needs as a
        bound: every mesh given to :meth:`integrals` has to be among them. They
        are the caller's word: a step or a narrow feature that no cut marks may go
        unnoticed, and the integral is then wrong.
    lo, hi : float
        The range, narrowed to the one the tables share. Needed when there is no table.

    Raises
    ------
    ValueError
        If a table is not valid, or the range is not finite.
    RefinementError
        If the two rules still differ on some panel after 60 halvings.
    """

    def __init__(self, tables: Sequence[Tuple], functions: Sequence[Callable] = (), cuts=(),
                 lo: float = -np.inf, hi: float = np.inf):
        self._tables = [validate(*t) for t in tables]
        self._functions = tuple(functions)
        for x, _, _ in self._tables:
            if x.size < 2:
                raise ValueError("a table of the product needs at least two points")
            lo, hi = max(lo, float(x[0])), min(hi, float(x[-1]))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError("a measure needs a finite range")
        grid = np.unique(np.concatenate([[lo, hi]] + [x for x, _, _ in self._tables] + [np.asarray(cuts, dtype=float)]))
        grid = grid[(grid >= lo) & (grid <= hi)] if hi > lo else np.zeros(0)
        order = _POINTS + (len(self._tables) + _POINTS) // 2
        self._rule = _gauss(order)
        self._build(grid[:-1], grid[1:])
        self._levels = None

    def _build(self, a, b):
        order = self._rule[0].size
        # Of the other parity: two even rules give a step near the middle the same value.
        control = _gauss(order - 3)
        rows = [np.searchsorted(x, a, side="right") - 1 for x, _, _ in self._tables]
        done, most = [], MAX_GROWTH[0] * a.size + MAX_GROWTH[1]
        for _ in range(MAX_HALVINGS + 1):
            if a.size > most:
                raise RefinementError(f"the product is not smooth near x = {a[0]:.8g}: a cut is missing there", "points")
            values = self._values(rows, a, b, self._rule)
            fine, size = values.sum(axis=1), np.abs(values).sum(axis=1)
            bad = np.abs(fine - self._values(rows, a, b, control).sum(axis=1)) > PANEL_AGREEMENT * size
            good = ~bad
            done.append((a[good], b[good], [r[good] for r in rows], values[good], fine[good], size[good]))
            if not bad.any():
                break
            a, b, rows = a[bad], b[bad], [r[bad] for r in rows]
            mid = _middle(a, b)
            a, b, rows = np.r_[a, mid], np.r_[mid, b], [np.r_[r, r] for r in rows]
        else:
            raise RefinementError(f"the product is not smooth near x = {a[0]:.8g}: a cut is missing there", "points")
        self._a, self._b, self._values_, self._fine, self._size = (
            np.concatenate([d[k] for d in done]) for k in (0, 1, 3, 4, 5))
        self._rows = [np.concatenate([d[2][k] for d in done]) for k in range(len(rows))]
        if len(done) > 1:
            by = np.argsort(self._a, kind="stable")
            self._a, self._b, self._values_ = self._a[by], self._b[by], self._values_[by]
            self._fine, self._size, self._rows = self._fine[by], self._size[by], [r[by] for r in self._rows]

    def _values(self, rows, a, b, rule):
        """The product at the nodes of *rule* on every ``[a, b]``, times the weights."""
        if a.size <= _ROWS:
            return self._product(rows, a, b, rule)
        out = np.empty((a.size, rule[0].size))
        for start in range(0, a.size, _ROWS):
            at = slice(start, start + _ROWS)
            out[at] = self._product([r[at] for r in rows], a[at], b[at], rule)
        return out

    def _product(self, rows, a, b, rule):
        nodes, weights = rule
        s = 0.5 * (nodes + 1.0)
        width = (b - a)[:, None]
        out = 0.5 * width * weights
        q = None
        if self._functions:
            q = a[:, None] + width * s
            for f in self._functions:
                out = out * f(q)
        for (x, y, laws), i in zip(self._tables, rows):
            law, x1, x2, y1, y2 = laws[i], x[i], x[i + 1], y[i], y[i + 1]
            first = np.where(law == HISTOGRAM, y1, y1 + (a - x1) / (x2 - x1) * (y2 - y1))
            last = np.where(law == HISTOGRAM, y1, np.where(b == x2, y2, y1 + (b - x1) / (x2 - x1) * (y2 - y1)))
            read = first[:, None] * (1.0 - s) + last[:, None] * s
            curved = law > LINLIN
            if curved.any():
                at = a[curved, None] + width[curved] * s
                read[curved] = panel_value(x1[curved, None], y1[curved, None], x2[curved, None], y2[curved, None],
                                           law[curved, None], at)
            out = out * read
        return out

    @property
    def range(self) -> Tuple[float, float]:
        """``(lo, hi)``, or ``(nan, nan)`` when the tables share no range."""
        return (float(self._a[0]), float(self._b[-1])) if self._a.size else (np.nan, np.nan)

    def integrals(self, mesh) -> Tuple[np.ndarray, np.ndarray]:
        """The integral of the measure, and of its absolute value, over every cell of *mesh*.

        Parameters
        ----------
        mesh : array_like
            Bounds, non-decreasing. Those inside the range have to be among the
            *cuts* or the abscissae of the tables. The measure is zero outside its range.

        Returns
        -------
        values, sizes : numpy.ndarray
            ``len(mesh) - 1`` each.
        """
        at = self._places(mesh)
        return tuple(np.add.reduceat(np.r_[v, 0.0], at)[:-1] * (np.diff(at) > 0) for v in (self._fine, self._size))

    def _places(self, mesh):
        mesh = np.asarray(mesh, dtype=float)
        if mesh.ndim != 1 or mesh.size < 2 or np.any(np.diff(mesh) < 0):
            raise ValueError("a mesh is a non-decreasing 1-d array of at least two bounds")
        if not self._a.size:
            return np.zeros(mesh.size, dtype=int)
        at = np.searchsorted(self._a, mesh)
        inside = (mesh > self._a[0]) & (mesh < self._b[-1])
        if np.any(self._a[at[inside]] != mesh[inside]):
            raise ValueError("a bound of the mesh inside the range is not among the cuts of the measure")
        return np.where(mesh >= self._b[-1], self._a.size, at)

    def cell_points(self, mesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Eight points per cell of *mesh* that integrate polynomials up to degree 7 as the measure does.

        Parameters
        ----------
        mesh : array_like
            As in :meth:`integrals`.

        Returns
        -------
        cells : numpy.ndarray
            The cells that the measure reaches, as indices into *mesh*.
        x, weights : numpy.ndarray
            Of shape ``(len(cells), 8)``. The points are the Gauss-Legendre nodes
            of the part of the cell inside the range; a weight may be negative.
        """
        at = self._places(mesh)
        cells = np.flatnonzero(np.diff(at) > 0)
        if not cells.size:
            return cells, np.zeros((0, _POINTS)), np.zeros((0, _POINTS))
        first, last = at[cells], at[cells + 1] - 1
        lo, hi = self._a[first], self._b[last]
        owner = np.repeat(np.arange(cells.size), last - first + 1)
        inside = slice(first[0], last[-1] + 1)
        a, b = self._a[inside], self._b[inside]
        past = (a - lo[owner])[:, None] + _past(a, b, self._rule[0])
        each = _moments(past, self._values_[inside], lo[owner], hi[owner])
        return cells, lo[:, None] + _past(lo, hi), np.add.reduceat(each, first - first[0], axis=0) @ _FROM_MOMENTS

    def _tree(self):
        if self._levels is None:
            lo, hi = self._a, self._b
            levels = [(lo, hi, _moments(_past(lo, hi, self._rule[0]), self._values_, lo, hi))]
            while levels[-1][0].size > 1:
                lo, hi, m = levels[-1]
                n = lo.size // 2
                lo, hi, w = lo[:2 * n], hi[:2 * n], m[:2 * n] @ _FROM_MOMENTS
                a, b = lo[::2], hi[1::2]
                past = (lo - np.repeat(a, 2))[:, None] + _past(lo, hi)
                levels.append((a, b, _moments(past.reshape(n, -1), w.reshape(n, -1), a, b)))
            self._levels = levels
        return self._levels

    def points(self, lo, hi) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Points that stand for the measure on intervals that may overlap and end anywhere in its range.

        Each interval ``[lo_i, hi_i]`` is split into a few parts, about twice the
        logarithm of the number of panels in it, and each part gets eight points
        that integrate polynomials up to degree 7 as the measure does.

        Parameters
        ----------
        lo, hi : array_like
            The ends, one-dimensional, with ``lo < hi`` and inside the range.

        Returns
        -------
        owner : numpy.ndarray
            The interval of every part.
        start : numpy.ndarray
            Where every part starts.
        past, weights : numpy.ndarray
            Of shape ``(parts, 8)``: the points are ``start + past``, a sum that
            loses the digits of ``past`` when the part is narrow.
        """
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        if lo.size and not (np.all(lo < hi) and lo.min() >= self._a[0] and hi.max() <= self._b[-1]):
            raise ValueError("the intervals have to be inside the range of the measure, with lo < hi")
        levels = self._tree()
        first = np.searchsorted(self._a, lo, side="right") - 1
        last = np.searchsorted(self._a, hi, side="left") - 1
        whole_first, whole_last = self._a[first] == lo, self._b[last] == hi
        one = first == last
        cut = [(one, first, lo, hi),
               (~one & ~whole_first, first, lo, self._b[first]),
               (~one & ~whole_last, last, self._a[last], hi)]
        owner, start, past, w = [], [], [], []

        def add(k, a, b, moments):
            owner.append(k), start.append(a), past.append(_past(a, b)), w.append(moments @ _FROM_MOMENTS)

        for m, panel, a, b in cut:
            k = np.flatnonzero(m)
            if k.size:
                a, b, panel = a[k], b[k], panel[k]
                v = self._values([r[panel] for r in self._rows], a, b, self._rule)
                add(k, a, b, _moments(_past(a, b, self._rule[0]), v, a, b))
        left, right = first + ~whole_first, last + whole_last
        left, right = np.where(one, 0, left), np.where(one, 0, right)
        for a, b, m in levels:
            if not np.any(left < right):
                break
            for take, node in ((left & 1 == 1, left), (right & 1 == 1, right - 1)):
                k = np.flatnonzero(take & (left < right))
                if k.size:
                    add(k, a[node[k]], b[node[k]], m[node[k]])
                if node is left:
                    left = left + (take & (left < right))
            right = right - (right & 1)
            left, right = left >> 1, np.maximum(right >> 1, left >> 1)
        if not owner:
            return np.zeros(0, dtype=int), np.zeros(0), np.zeros((0, _POINTS)), np.zeros((0, _POINTS))
        return tuple(np.concatenate(v) for v in (owner, start, past, w))

    def gathered(self, lo, hi) -> Tuple[np.ndarray, np.ndarray]:
        """:meth:`points` with one part per interval: ``(past, weights)``, of shape ``(len(lo), 8)``."""
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        owner, start, past, w = self.points(lo, hi)
        each = _moments((start - lo[owner])[:, None] + past, w, lo[owner], hi[owner])
        total = np.column_stack([np.bincount(owner, each[:, k], lo.size) for k in range(_POINTS)])
        return _past(lo, hi), total @ _FROM_MOMENTS

    def integrate(self, function: Callable, lo, hi, tol: float, into=None,
                  size: int = 0, noise: float = 0.0, begin=None) -> Tuple[np.ndarray, np.ndarray]:
        """``int function d(measure)`` over intervals on which *function* is smooth, added into totals.

        The error of an interval is what the last two of the eight Legendre terms
        that its points resolve may add. While the errors of a total sum more
        than *tol* of its integral of ``|function|``, its worst intervals are halved.

        Parameters
        ----------
        function : callable
            ``function(i, start, past)``: the values at ``start[:, None] + past``,
            of shape ``(parts, 8)``, for the intervals ``i`` (one index per row).
        lo, hi : array_like
            As in :meth:`points`.
        tol : float
            Relative tolerance of every total.
        into : array_like of int, optional
            The total each interval adds to. ``None`` gives each its own.
        size : int
            The number of totals, when *into* is given.
        noise : float
            The rounding error of *function*. Where halving does not converge, an
            interval whose error is no more than that times its measure is taken.
        begin : tuple, optional
            What :meth:`points` gives for these intervals, when the caller already has it.

        Returns
        -------
        totals, errors : numpy.ndarray
            The totals and the sum of the errors of their intervals.

        Raises
        ------
        RefinementError
            If an interval does not converge in 60 halvings.
        """
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        which = np.arange(lo.size)
        into, size = (which, lo.size) if into is None else (np.asarray(into, dtype=int), int(size))
        out, scale, missed = np.zeros(size), np.zeros(size), np.zeros(size)
        most, floor = MAX_GROWTH[0] * lo.size + MAX_GROWTH[1], 0.0
        for _ in range(MAX_HALVINGS + 1):
            if not which.size:
                return out, missed
            if which.size > most:
                if floor == noise:
                    break
                floor = noise
            owner, start, past, w = self.points(lo, hi) if begin is None else begin
            begin = None
            f = function(which[owner], start, past)
            mass = np.abs(w).sum(axis=1)
            value, large, error, mass_of = (np.bincount(owner, v, lo.size) for v in (
                np.einsum("ij,ij->i", f, w), np.einsum("ij,ij->i", np.abs(f), np.abs(w)),
                np.abs(f @ _TAIL.T).sum(axis=1) * mass, mass))
            at = into[which]
            allowed = tol * (scale + np.bincount(at, large, size))
            over = missed + np.bincount(at, error, size) > allowed
            share = allowed / (2 * np.maximum(np.bincount(at, minlength=size), 1))
            mid = 0.5 * (lo + hi)
            bad = over[at] & (error > share[at]) & (error > floor * mass_of) & (lo < mid) & (mid < hi)
            out += np.bincount(at[~bad], value[~bad], size)
            scale += np.bincount(at[~bad], large[~bad], size)
            missed += np.bincount(at[~bad], error[~bad], size)
            lo, hi, which = np.r_[lo[bad], mid[bad]], np.r_[mid[bad], hi[bad]], np.r_[which[bad], which[bad]]
        raise RefinementError(f"the function is not smooth near x = {lo[0]:.8g}", "points")


class ScaledMeasure(Measure):
    """A measure times one or two tables of few nodes, read from the points of the first.

    The points of :meth:`points` then integrate exactly polynomials up to degree 7 less
    one per table, on intervals that may still end anywhere.

    Parameters
    ----------
    base : Measure
        The measure.
    tables : sequence of tuple
        Each ``(x, y, laws)``, with laws 1 and 2 only. The product is zero outside any of them.

    Raises
    ------
    ValueError
        If there are more tables, or another law.
    """

    def __init__(self, base: Measure, tables: Sequence[Tuple]):
        self._base, self._tables = base, [validate(*t) for t in tables]
        if len(self._tables) > 2 or any(np.any(laws > LINLIN) for _, _, laws in self._tables):
            raise ValueError("a measure is scaled by at most two tables of laws 1 and 2")
        lo, hi = base.range
        for x, _, _ in self._tables:
            lo, hi = np.maximum(lo, x[0]), np.minimum(hi, x[-1])
        self._range = (float(lo), float(hi)) if lo < hi else (np.nan, np.nan)
        self._nodes = np.unique(np.concatenate([x for x, _, _ in self._tables]))

    @property
    def range(self) -> Tuple[float, float]:
        return self._range

    def integrals(self, mesh) -> Tuple[np.ndarray, np.ndarray]:
        """As :meth:`Measure.integrals`, with bounds anywhere; the size is that of the points."""
        mesh = np.asarray(mesh, dtype=float)
        out, size = np.zeros((2, mesh.size - 1))
        if np.isfinite(self._range[0]):
            bounds = np.clip(mesh, *self._range)
            some = np.flatnonzero(np.diff(bounds) > 0)
            owner, _, _, w = self.points(bounds[some], bounds[some + 1])
            out[some], size[some] = (np.bincount(owner, v.sum(axis=1), some.size) for v in (w, np.abs(w)))
        return out, size

    def cell_points(self, mesh):
        raise NotImplementedError("a scaled measure gives its points by interval: points")

    def points(self, lo, hi):
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        if lo.size and not (np.all(lo < hi) and lo.min() >= self._range[0] and hi.max() <= self._range[1]):
            raise ValueError("the intervals have to be inside the range of the measure, with lo < hi")
        first, last = np.searchsorted(self._nodes, lo, side="right"), np.searchsorted(self._nodes, hi, side="left")
        parts = last - first + 1
        of = np.repeat(np.arange(lo.size), parts)
        rank = np.arange(of.size) - np.repeat(np.cumsum(parts) - parts, parts)
        node = first[of] + rank
        a = np.where(rank == 0, lo[of], self._nodes[node - 1])
        b = np.where(rank == parts[of] - 1, hi[of], self._nodes[np.minimum(node, self._nodes.size - 1)])
        owner, start, past, w = self._base.points(a, b)
        for x, y, laws in self._tables:
            i = np.searchsorted(x, a, side="right") - 1
            slope = np.where(laws[i] == HISTOGRAM, 0.0, (y[i + 1] - y[i]) / (x[i + 1] - x[i]))
            w = w * (y[i[owner]][:, None] + slope[owner, None] * ((start - x[i[owner]])[:, None] + past))
        return of[owner], start, past, w
