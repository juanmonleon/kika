"""Thinning several tables that share one grid, to a stated error.

The inverse of refinement: given rows ``y[k, :]`` tabulated on one
non-decreasing grid ``x`` and read lin-lin, drop grid points while every row,
interpolated between the points kept, still reproduces **every** point it
loses to ``|y_interp - y| <= rtol*|y| + atol``. ``rtol`` may be one value per
point, the tolerance of a chord that starts there (the processing chain tightens it below
0.4999 eV by the left node: :mod:`kika.processing.tolerances`). The values at the points kept
are never changed, so the thinned table is a subset of the original one.

The sweep is greedy from the left: from each kept point the farthest next
point is found by doubling the step and then bisecting, each candidate tested
on all rows at once. Points named in ``keep`` (and the two ends) are never
dropped, and no interval spans one.

It follows ``thinb`` of NJOY's BROADR (``broadr.f90``), which also tests every
dropped point of every reaction; here the tolerance is relative per node and
absolute per row.
"""
from __future__ import annotations

from bisect import bisect_right
from typing import Iterable, Optional

import numpy as np

try:
    from . import _thin_native as _native
except ImportError:
    _native = None
if getattr(_native, "API_VERSION", None) != 1:
    _native = None

__all__ = ["thin_common_grid"]


def _fits(x, ys, i, j, rtol, atol, order, starts):
    """Rows read lin-lin from ``i`` to ``j`` reproduce every point strictly between."""
    if j <= i + 1:
        return True
    xi, xj = x[i], x[j]
    inner = x[i + 1:j]
    if xj == xi:
        return False
    t = (inner - xi) / (xj - xi)
    # A row that is still zero at j reproduces its zeros, whatever the tolerance.
    active = order[:bisect_right(starts, j)]
    window = ys[active, i:j + 1]
    left, actual = window[:, :1], window[:, 1:-1]
    chord = left + (window[:, -1:] - left) * t
    return bool(np.all(np.abs(chord - actual) <= rtol[i] * np.abs(actual) + atol[active]))


def thin_common_grid(x, ys, rtol: float = 1e-3, atol: float = 0.0,
                     keep: Optional[Iterable[int]] = None) -> np.ndarray:
    """Indices of the points of ``x`` to keep.

    Parameters
    ----------
    x : array_like
        The shared grid, non-decreasing.
    ys : array_like
        The rows, of shape ``(rows, len(x))``; a one-dimensional array is one
        row.
    rtol : float or array_like
        Relative tolerance; one value, or one per point of *x* (the tolerance of
        a chord that starts there).
    atol : float or array_like
        Absolute tolerance, in the units of ``y``; one value, or one per row
        (a floor for each reaction).
    keep : iterable of int, optional
        Indices of points that are never dropped, besides the two ends.

    Returns
    -------
    numpy.ndarray
        The indices of the kept points, ascending integers, always including
        the first and the last; every index for a grid of two points or fewer.

    Raises
    ------
    ValueError
        If the rows do not have as many points as *x*.
    """
    x = np.asarray(x, dtype=float)
    ys = np.atleast_2d(np.asarray(ys, dtype=float))
    n = x.size
    if ys.shape[1] != n:
        raise ValueError(f"rows have {ys.shape[1]} points and the grid {n}")
    atol = np.asarray(atol, dtype=float)
    atol = np.broadcast_to(atol[:, None] if atol.ndim == 1 else atol, (len(ys), 1))
    rtol = np.broadcast_to(np.asarray(rtol, dtype=float), (n,))
    if n <= 2:
        return np.arange(n)
    mandatory = np.zeros(n, dtype=bool)
    mandatory[[0, n - 1]] = True
    if keep is not None:
        mandatory[np.asarray(list(keep), dtype=int)] = True
    nonzero = ys != 0
    first = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), n)
    del nonzero
    order = np.argsort(first, kind="stable")
    if _native is not None:
        kept = np.empty(n, dtype=np.int64)
        count = _native.thin(np.ascontiguousarray(x), np.ascontiguousarray(ys),
                             np.ascontiguousarray(rtol), np.ascontiguousarray(atol[:, 0]),
                             mandatory.view(np.uint8), order.astype(np.int64),
                             first[order].astype(np.int64), np.empty(n, dtype=np.int64), kept)
        return kept[:count].astype(int)
    nextMandatory = np.empty(n, dtype=int)
    upcoming = n - 1
    for k in range(n - 1, -1, -1):
        nextMandatory[k] = upcoming
        if mandatory[k]:
            upcoming = k
    starts = first[order].tolist()
    kept = [0]
    i = 0
    while i < n - 1:
        limit = nextMandatory[i]
        step = 1
        good = i + 1
        while True:
            candidate = min(i + 2 * step, limit)
            if candidate <= good:
                break
            if _fits(x, ys, i, candidate, rtol, atol, order, starts):
                good = candidate
                if candidate == limit:
                    break
                step *= 2
            else:
                lo, hi = good, candidate
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if _fits(x, ys, i, mid, rtol, atol, order, starts):
                        lo = mid
                    else:
                        hi = mid
                good = lo
                break
        kept.append(good)
        i = good
    return np.asarray(kept, dtype=int)
