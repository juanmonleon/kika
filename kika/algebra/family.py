"""Integrals of a family of functions against one :class:`~kika.algebra.Measure`, over the cells of a mesh.

Two kinds of family, each integrated once for all of its members. In
:func:`interpolation_integrals` the members are read linearly between their
values at some nodes, so what is needed is one weight per cell and node. In
:func:`smooth_integrals` they are smooth functions between shared cuts, and a
polynomial per interval between cuts serves every cell inside it.
"""
from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

from .laws import HISTOGRAM, LINLIN, LINLOG
from .measure import _FROM_MOMENTS, _X, MAX_GROWTH, MAX_HALVINGS, Measure
from .refine import RefinementError

__all__ = ["interpolation_integrals", "smooth_integrals"]

#: Intervals of :func:`smooth_integrals` worked at a time.
_BLOCK = 128


def interpolation_integrals(measure: Measure, e, laws, mesh, tol: float = 1e-11):
    """The weights ``H`` with which node values give the integral of what is read between them.

    ``H @ c`` is ``int c(x) d(measure)`` over every cell, for ``c`` given at the nodes *e*
    and read between them by *laws*. It is zero outside the nodes.

    Parameters
    ----------
    measure : Measure
        Zero outside its range.
    e : array_like
        The nodes, non-decreasing. A repeated node is a step.
    laws : array_like of int
        One per interval: 1 (constant), 2 (linear in ``x``) or 3 (linear in ``ln x``).
    mesh : array_like
        Bounds of the cells, increasing.
    tol : float
        Relative tolerance of law 3. The other two are exact.

    Returns
    -------
    scipy.sparse.csr_matrix
        Of shape ``(len(mesh) - 1, len(e))``.

    Raises
    ------
    ValueError
        If a law is another one.
    """
    from scipy.sparse import csr_matrix

    e, mesh = np.asarray(e, dtype=float), np.asarray(mesh, dtype=float)
    laws = np.broadcast_to(np.asarray(laws, dtype=int), (max(e.size - 1, 0),))
    if not np.isin(laws, (HISTOGRAM, LINLIN, LINLOG)).all():
        raise ValueError("the values between two nodes have to be linear in those at the nodes: laws 1, 2 and 3")
    shape = (mesh.size - 1, e.size)
    bounds = _inside(measure, np.r_[mesh, e], max(mesh[0], e[0]), min(mesh[-1], e[-1]))
    if bounds.size < 2:
        return csr_matrix(shape)
    piece, begin, past, w = measure.points(bounds[:-1], bounds[1:])
    start = bounds[:-1]
    i = np.searchsorted(e, start, side="right") - 1
    law, step = laws[i], e[i + 1] - e[i]
    at, size = i[piece], step[piece, None]
    up, down = ((begin - e[at])[:, None] + past) / size, ((e[at + 1] - begin)[:, None] - past) / size
    whole, high, low = (np.bincount(piece, v, start.size) for v in (
        w.sum(axis=1), np.einsum("ij,ij->i", w, up), np.einsum("ij,ij->i", w, down)))
    high, low = np.where(law == HISTOGRAM, 0.0, high), np.where(law == HISTOGRAM, whole, low)
    log = np.flatnonzero(law == LINLOG)
    if log.size:
        a, b = e[i[log]], e[i[log] + 1]
        for side, out in ((a, high), (b, low)):
            out[log] = measure.integrate(
                lambda k, begin, past: np.abs(_log_ratio(begin, past, side[k])) / np.log(b[k] / a[k])[:, None],
                start[log], bounds[log + 1], tol)[0]
    cell = np.searchsorted(mesh, start, side="right") - 1
    return csr_matrix((np.r_[low, high], (np.r_[cell, cell], np.r_[i, i + 1])), shape=shape)


def _log_ratio(begin, past, side):
    """``ln((begin + past) / side)``, to rounding both next to *side* and decades from it."""
    off = ((begin - side)[:, None] + past) / side[:, None]
    near = np.abs(off) < 0.5
    return np.where(near, np.log1p(np.where(near, off, 0.0)), np.log((begin[:, None] + past) / side[:, None]))


def smooth_integrals(measure: Measure, cuts, function: Callable, count: int, mesh, tol: float = 2e-10,
                     bounded: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """``int f_j d(measure)`` over every cell for many functions, smooth between the same cuts.

    On every interval between cuts each function is replaced by the polynomial of
    degree 7 through its Gauss-Legendre points, which is integrated exactly over
    each cell. An interval is halved while the last two terms of the polynomials
    are more than the tolerance allows in some cell.

    Parameters
    ----------
    measure : Measure
        Its cuts have to hold *mesh*, and no others.
    cuts : array_like
        Non-decreasing; the functions are left out outside them.
    function : callable
        ``function(k, start, past)``: the values at ``start[:, None] + past``, inside the
        intervals ``k`` between cuts, of shape ``(len(k), 8, count)``.
    count : int
        How many functions.
    mesh : array_like
        Bounds of the cells, increasing.
    tol : float
        Relative tolerance of every integral, or of the integral of the measure when *bounded*.
    bounded : bool
        The functions are not above 1 in absolute value and may cancel.

    Returns
    -------
    integrals, errors : numpy.ndarray
        Of shape ``(len(mesh) - 1, count)``.

    Raises
    ------
    RefinementError
        If a function is not smooth inside an interval.
    """
    mesh, cuts = np.asarray(mesh, dtype=float), np.asarray(cuts, dtype=float)
    out, missed = np.zeros((2, mesh.size - 1, count))
    if not np.isfinite(measure.range[0]):
        return out, missed
    lo, hi = np.maximum(cuts[:-1], max(measure.range[0], mesh[0])), np.minimum(cuts[1:], min(measure.range[1], mesh[-1]))
    some = np.flatnonzero(lo < hi)
    for block in np.array_split(some, max(1, -(-some.size // _BLOCK))):
        if block.size:
            cells = slice(np.searchsorted(mesh, lo[block[0]], side="right") - 1, np.searchsorted(mesh, hi[block[-1]]))
            values, errors = _smooth_block(measure, block, lo[block], hi[block], function,
                                           mesh[cells.start:cells.stop + 1], tol, bounded)
            out[cells] += values
            missed[cells] += errors
    return out, missed


def _smooth_block(measure, which, lo, hi, function, mesh, tol, bounded):
    done, most = None, MAX_GROWTH[0] * lo.size + MAX_GROWTH[1]
    for _ in range(MAX_HALVINGS + 1):
        if lo.size > most:
            break
        half = 0.5 * (hi - lo)[:, None]
        terms = np.einsum("ji,nim->njm", _FROM_MOMENTS, function(which, lo, half * (_X + 1.0)))
        owner, cell, moments, mass = _piece_moments(measure, lo, hi, mesh)
        value = np.einsum("pj,pjm->pm", moments, terms[owner])
        error = np.abs(terms[:, -2:]).sum(axis=1)[owner] * mass[:, None]
        add = _adder(cell, mesh.size - 1)
        if done is None:
            done = np.zeros((3,) + (mesh.size - 1, value.shape[1]))
        size = np.broadcast_to(mass[:, None], value.shape) if bounded else np.abs(value)
        allowed = tol * (done[2] + add @ size)
        over = done[1] + add @ error > allowed
        share = allowed / (2.0 * np.maximum(np.bincount(cell, minlength=mesh.size - 1), 1))[:, None]
        bad = np.zeros(lo.size, dtype=bool)
        np.logical_or.at(bad, owner, np.any(over[cell] & (error > share[cell]), axis=1))
        mid = 0.5 * (lo + hi)
        bad &= (lo < mid) & (mid < hi)
        keep = _adder(cell, mesh.size - 1, ~bad[owner])
        done += np.stack([keep @ value, keep @ error, keep @ size])
        if not bad.any():
            return done[0], done[1]
        lo, hi, which = np.r_[lo[bad], mid[bad]], np.r_[mid[bad], hi[bad]], np.r_[which[bad], which[bad]]
        by = np.argsort(lo, kind="stable")
        lo, hi, which = lo[by], hi[by], which[by]
    raise RefinementError(f"a function is not smooth near x = {lo[0]:.8g}", "points")


def _piece_moments(measure, lo, hi, mesh):
    """Legendre moments of the measure on every ``[lo, hi]``, one row per part of it inside a cell."""
    owner, start, stop = [], [], []
    first, last = np.searchsorted(mesh, lo, side="right"), np.searchsorted(mesh, hi, side="left")
    n = last - first + 1
    owner = np.repeat(np.arange(lo.size), n)
    k = np.arange(owner.size) - np.repeat(np.cumsum(n) - n, n)
    start = np.where(k == 0, lo[owner], mesh[np.minimum(first[owner] + k - 1, mesh.size - 1)])
    stop = np.where(k == n[owner] - 1, hi[owner], mesh[np.minimum(first[owner] + k, mesh.size - 1)])
    part, begin, past, w = measure.points(start, stop)
    at = owner[part]
    u = 2.0 * ((begin - lo[at])[:, None] + past) / (hi - lo)[at, None] - 1.0
    each = np.einsum("pi,pij->pj", w, np.polynomial.legendre.legvander(u, _X.size - 1))
    add = _adder(part, start.size)
    return owner, np.searchsorted(mesh, start, side="right") - 1, add @ each, add @ np.abs(w).sum(axis=1)


def _adder(into, size, keep=True):
    from scipy.sparse import csr_matrix

    return csr_matrix((np.ones(into.size) * keep, (into, np.arange(into.size))), shape=(size, into.size))


def _inside(measure, points, lo, hi):
    lo, hi = max(lo, measure.range[0]), min(hi, measure.range[1])
    if not lo < hi:
        return np.zeros(0)
    return np.unique(np.clip(points, lo, hi))
