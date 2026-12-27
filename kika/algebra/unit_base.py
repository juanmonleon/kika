"""Integrals over bands of a family of tables read by unit base between its members.

The family is ``y(x; e)``, tabulated in ``x`` at some values of ``e``. Unit base
reads it at a fraction ``t`` of the way between two members by scaling both to
``[0, 1]``: with ``v = (x - L_t) / W_t``, where ``L_t`` and ``W_t`` are the start
and the width of the range, linear in ``t``,
``W_t y_t(x) = (1 - t) W_a y_a(L_a + v W_a) + t W_b y_b(L_b + v W_b)``.
The integral of ``y_t`` over a band of ``x`` is then a smooth function of ``t``
except where a bound of the band meets an abscissa of either table.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .evaluate import panel_value
from .integrate import _integrate_panels
from .laws import LINLIN, validate
from .measure import Measure

__all__ = ["unit_base_band_integrals"]

#: Rows of points worked at a time, so that their arrays stay in the cache.
_BLOCK = 1024


class _Members:
    """The tables end to end, with what a partial integral of one interval needs."""

    def __init__(self, tables):
        self.x, self.y = (np.concatenate([t[k] for t in tables]) for k in (0, 1))
        self.laws = np.concatenate([np.r_[t[2], LINLIN] for t in tables])
        self.start = np.cumsum([0] + [t[0].size for t in tables])
        self.lo = np.array([t[0][0] for t in tables])
        self.hi = np.array([t[0][-1] for t in tables])
        self.width = np.array([t[0][-1] - t[0][0] for t in tables])
        self.height = np.r_[np.diff(self.x), 0.0]
        self.slope = np.divide(np.r_[np.diff(self.y), 0.0], self.height, out=np.zeros_like(self.y), where=self.height > 0)
        self.slope[self.laws == 1] = 0.0
        self.last = np.where(self.laws == 1, self.y, np.r_[self.y[1:], 0.0])
        whole = _integrate_panels(self.x[:-1], self.x[1:], self.y[:-1], self.y[1:], self.laws[:-1], None)
        self.whole = np.r_[whole, 0.0]
        self.whole[self.start[1:] - 1] = 0.0
        size = np.add.reduceat(np.abs(self.whole), self.start[:-1])
        # Rounding moves every abscissa, which counts most under a narrow peak.
        top = np.maximum.reduceat(np.maximum(np.abs(self.y), np.abs(self.last)), self.start[:-1])
        self.noise = 8 * np.finfo(float).eps * np.maximum(size, top * np.maximum(abs(self.lo), abs(self.hi)))
        self.curved = bool(np.any(self.laws > LINLIN))

    def nodes(self, k):
        return self.x[self.start[k]:self.start[k + 1]]

    def interval(self, k, x):
        """The interval of member *k* that holds each *x*."""
        n = self.nodes(k)
        return self.start[k] + np.clip(np.searchsorted(n, x, side="right") - 1, 0, n.size - 2)

    def between(self, i, d1, width, left):
        """The integral of interval *i* over *width* from *d1* past its start, *left* before its end."""
        near = d1 + 0.5 * width
        flat = width * np.where(near < 0.5 * self.height[i], self.y[i] + self.slope[i] * near,
                                self.last[i] - self.slope[i] * (left + 0.5 * width))
        if self.curved:
            m = np.broadcast_to(self.laws[i] > LINLIN, flat.shape) & (width > 0)
            if m.any():
                at = np.broadcast_to(i, flat.shape)[m]
                x1, x2, y1, y2, law = self.x[at], self.x[at + 1], self.y[at], self.y[at + 1], self.laws[at]
                p, q = x1 + d1[m], np.minimum(x1 + d1[m] + width[m], x2)
                flat[m] = _integrate_panels(p, q, panel_value(x1, y1, x2, y2, law, p),
                                            panel_value(x1, y1, x2, y2, law, q), law, None)
        return flat


def _breaks(members, a, b, bounds):
    """``(bound, t)`` for every crossing of a bound with an abscissa of *a* or *b*, in ``0 < t < 1``."""
    la, lb, wa, wb = members.lo[a], members.lo[b], members.width[a], members.width[b]
    v = np.unique(np.r_[(members.nodes(a) - la) / wa, (members.nodes(b) - lb) / wb])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (bounds[:, None] - la - v * wa) / ((lb - la) + v * (wb - wa))
    k, j = np.nonzero((t > 0) & (t < 1))
    return k, t[k, j]


def unit_base_band_integrals(measure: Measure, e, tables: Sequence[Tuple], pairs, bounds, mesh,
                             tol: float = 2e-10) -> Tuple[np.ndarray, np.ndarray]:
    """``int d(measure)(e) int_band y(x; e) dx`` of a family of tables read by unit base.

    Parameters
    ----------
    measure : Measure
        The measure in ``e``. Its cuts have to hold *mesh* and the members' ``e``.
    e : array_like
        The outer coordinate of every member, increasing.
    tables : sequence of tuple
        The members, each ``(x, y, laws)`` with at least two different abscissae.
    pairs : array_like of int
        The intervals ``[e_i, e_{i+1}]`` to integrate; the others are left out.
    bounds : array_like
        Bounds of the bands in ``x``, increasing.
    mesh : array_like
        Bounds of the cells in ``e``, non-decreasing.
    tol : float
        Relative tolerance of what every pair adds to a band.

    Returns
    -------
    integrals, errors : numpy.ndarray
        Of shape ``(len(mesh) - 1, len(bounds) + 1)``: the first column is what
        lies below the first bound and the last one what lies above the last.
        Errors are estimates from above, of the integral over ``e``.

    Raises
    ------
    RefinementError
        If a contribution does not converge.
    """
    e, bounds, mesh = (np.asarray(v, dtype=float) for v in (e, bounds, mesh))
    members = _Members([validate(*t) for t in tables])
    n_bands = bounds.size + 1
    out, missed = np.zeros((2, mesh.size - 1, n_bands))
    if not np.isfinite(measure.range[0]):
        return out, missed
    first, last = max(measure.range[0], mesh[0]), min(measure.range[1], mesh[-1])
    low, high = np.r_[-np.inf, bounds], np.r_[bounds, np.inf]
    inner = np.unique(np.clip(np.r_[mesh, e], first, last))
    for i in np.asarray(pairs, dtype=int):
        start, stop = max(e[i], first), min(e[i + 1], last)
        if not start < stop:
            continue
        cells = inner[(inner >= start) & (inner <= stop)]
        at, t = _breaks(members, i, i + 1, bounds)
        broken = e[i] + t * (e[i + 1] - e[i])
        keep = (broken > start) & (broken < stop)
        at, broken = at[keep], broken[keep]
        band = np.concatenate([np.repeat(np.arange(n_bands), cells.size), at, at + 1])
        point = np.concatenate([np.tile(cells, n_bands), broken, broken])
        order = np.lexsort((point, band))
        band, point = band[order], point[order]
        piece = np.flatnonzero((band[1:] == band[:-1]) & (point[1:] > point[:-1]))
        band, lo, hi = band[piece], point[piece], point[piece + 1]
        share = _Share(members, i, e, band, low[band], high[band], 0.5 * (lo + hi))
        some = share.present
        if not some.any():
            continue
        band, lo, hi = band[some], lo[some], hi[some]
        begin = _begin(measure, cells, lo, hi)
        cell = np.searchsorted(mesh, lo, side="right") - 1
        first_cell, n_cells = cell.min(), cell.max() - cell.min() + 1
        into = (cell - first_cell) * n_bands + band
        for total, part in zip((out, missed),
                               measure.integrate(share.only(some), lo, hi, tol, into, n_cells * n_bands,
                                                 members.noise[i:i + 2].max(), begin)):
            total[first_cell:first_cell + n_cells] += part.reshape(n_cells, n_bands)
    return out, missed


def _begin(measure, cells, lo, hi):
    """The points of every ``[lo, hi]``, which the bands that take a whole cell share."""
    at = np.searchsorted(cells, lo, side="right") - 1
    whole = (cells[at] == lo) & (cells[np.minimum(at + 1, cells.size - 1)] == hi)
    used, which = np.unique(at[whole], return_inverse=True)
    shared, rest = np.flatnonzero(whole), np.flatnonzero(~whole)
    past, weights = measure.gathered(cells[used], cells[used + 1])
    owner, start, own, w = measure.points(lo[rest], hi[rest])
    return (np.r_[shared, rest[owner]], np.r_[lo[shared], start], np.concatenate([past[which], own]),
            np.concatenate([weights[which], w]))


class _Share:
    """The integral over a band, at any ``e`` of a piece on which its bounds stay inside the same intervals."""

    def __init__(self, members, i, e, band, low, high, middle):
        self.m, self.i, self.e0, self.step = members, i, e[i], e[i + 1] - e[i]
        self.low, self.high = low, high
        t = (middle - self.e0) / self.step
        self.sides = []
        self.present = np.zeros(band.size, dtype=bool)
        v1, v2, _ = self._scaled(t, 1.0 - t, low, high)
        for k in (i, i + 1):
            x1, x2 = members.lo[k] + v1 * members.width[k], members.lo[k] + v2 * members.width[k]
            s1, s2 = members.interval(k, x1), members.interval(k, x2)
            ends = np.column_stack((s1 + 1, np.maximum(s2, s1 + 1))).ravel()
            whole = np.add.reduceat(np.r_[members.whole, 0.0], ends)[::2] * (s2 > s1 + 1)
            self.sides.append((k, s1, s2, whole))
            self.present |= v2 > v1

    def only(self, some):
        self.low, self.high = self.low[some], self.high[some]
        self.sides = [(k, s1[some], s2[some], whole[some]) for k, s1, s2, whole in self.sides]
        return self

    def _scaled(self, t, s, low, high):
        """Where the band starts and ends in ``[0, 1]``, and its width there, at ``t = 1 - s``."""
        m, a, b = self.m, self.i, self.i + 1
        width = s * m.width[a] + t * m.width[b]

        def past(end, bound):
            # Measured from the member closest to the bound: a band that the
            # range only just enters keeps its digits.
            da, db = bound - end[a], bound - end[b]
            return np.where(np.abs(da) < np.abs(db), da + t * (end[a] - end[b]), db + s * (end[b] - end[a])) / width

        with np.errstate(invalid="ignore"):
            v1, v2 = past(m.lo, low), past(m.lo, high)
            u1, u2 = -past(m.hi, low), -past(m.hi, high)
        starts, ends = v1 > 0, u2 > 0
        size = np.where(starts & ends, (high - low) / width, np.where(starts, u1, np.where(ends, v2, 1.0)))
        return np.where(starts, np.minimum(v1, 1.0), 0.0), np.where(ends, np.maximum(v2, 0.0), 1.0), np.maximum(size, 0.0)

    def __call__(self, piece, start, past):
        out = np.empty_like(past)
        for k in range(0, piece.size, _BLOCK):
            block = slice(k, k + _BLOCK)
            out[block] = self._integrals(piece[block], start[block], past[block])
        return out

    def _integrals(self, piece, start, past):
        m = self.m
        t = ((start - self.e0)[:, None] + past) / self.step
        s = ((self.e0 + self.step - start)[:, None] - past) / self.step
        v1, v2, size = self._scaled(t, s, self.low[piece, None], self.high[piece, None])
        out = 0.0
        for (k, first, last, whole), part in zip(self.sides, (s, t)):
            first, last, whole = first[piece, None], last[piece, None], whole[piece, None]
            h1, h2 = m.height[first], m.height[last]
            d1 = np.clip(m.lo[k] + v1 * m.width[k] - m.x[first], 0.0, h1)
            left = np.where(v2 < 1.0, np.clip(m.x[last] + h2 - m.lo[k] - v2 * m.width[k], 0.0, h2), 0.0)
            here = (first == last)[:, 0]
            share = np.empty_like(d1)
            i, d, r = first[here], d1[here], left[here]
            share[here] = m.between(i, d, size[here] * m.width[k], r)
            here = ~here
            i, j, d, r = first[here], last[here], d1[here], left[here]
            zero = np.zeros_like(d)
            share[here] = m.between(i, d, h1[here] - d, zero) + whole[here] + m.between(j, zero, h2[here] - r, r)
            out = out + part * share
        return out
