"""Sums and products of tables, exact between the nodes and at every step.

A sum of tables is lin-lin on the union of their grids only once every table
*is* lin-lin: two log-log partials summed at their union nodes and read lin-lin
are right at the nodes and up to 10 % wrong between them (8.1 % on B-10 of
ENDF/B-VIII.1). So each table goes through :func:`~kika.algebra.to_linlin`
first, and the sum is then exact up to that tolerance.

Each table is zero outside its own domain. One that starts or ends at a
non-zero value inside the range of the sum puts a step in the sum there; the
union grid carries that abscissa twice (:func:`~kika.algebra.union`'s
*steps*), and :func:`~kika.algebra.sample_on_union` gives its first
copy the left limit and its second the right one. Leaving it out turned the
step into a ramp across the neighbouring interval: +66 % in the case that found
it. FUDGE refuses the same situation (``nfu_domainsNotMutual``) unless told to
replace the step by a ramp of width ``eps``; a repeated abscissa needs no
width.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import numpy as np

from .evaluate import left_limit, right_limit, sample_on_union
from .grid import union
from .laws import validate
from .refine import LINEARIZATION_TOLERANCE, to_linlin

__all__ = ["add", "domain_steps", "multiply", "on_common_grid"]


def domain_steps(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> list:
    """The domain edges of a table that are steps inside ``[lo, hi]``.

    An edge is a step when the table's value there is not zero and the range
    carries on past it.
    """
    out = []
    if x.size:
        if x[0] > lo and y[0] != 0.0:
            out.append(float(x[0]))
        if x[-1] < hi and y[-1] != 0.0:
            out.append(float(x[-1]))
    return out


def add(tables: Sequence, coefficients: Optional[Sequence[float]] = None, *,
        tol: float = LINEARIZATION_TOLERANCE, snap: Optional[Callable] = None,
        grids: Sequence[np.ndarray] = ()):
    """``sum_i c_i f_i`` as one lin-lin table ``(x, y)``.

    *tables* are ``(x, y, laws)`` triples; *coefficients* default to one each.
    Every table is re-expressed lin-lin to *tol* (with *snap*, see
    :func:`~kika.algebra.refine`), and the result lives on the union of
    those grids, plus any extra *grids* the caller wants carried. Its range is
    the union of the tables' domains and of the extra grids' ranges; each table
    is zero off its own.

    Parameters
    ----------
    tables : sequence of (x, y, laws)
        The tables to sum: each with abscissae (non-decreasing), ordinates and
        one interpolation law per interval (codes 1-5, or one code for all).
    coefficients : sequence of float, optional
        One coefficient per table. None is 1 for every table.
    tol : float
        Relative tolerance of the lin-lin re-expression of each table
        (:func:`~kika.algebra.to_linlin`).
    snap : callable, optional
        As in :func:`~kika.algebra.refine`.
    grids : sequence of array_like
        Extra abscissae the result must carry; empty grids are ignored. The
        sum is zero where such a grid reaches past every table.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y)``: the abscissae, non-decreasing, with a repeated abscissa at
        each step, and the sum there. Both are empty when no table or grid has
        a point.

    Raises
    ------
    ValueError
        If a table is not valid (:func:`~kika.algebra.validate`), or the
        number of *coefficients* differs from the number of tables.
    RefinementError
        If the lin-lin re-expression of a table does not converge
        (:func:`~kika.algebra.to_linlin`).
    """
    tables = [validate(*t) for t in tables]
    if coefficients is None:
        coefficients = [1.0] * len(tables)
    if len(coefficients) != len(tables):
        raise ValueError("one coefficient per table")
    linear = [to_linlin(x, y, laws, tol, snap=snap) for x, y, laws in tables]
    extra = [np.asarray(g, dtype=float) for g in grids if len(g)]
    spans = [lx for lx, _ in linear if lx.size] + extra
    if not spans:
        return np.zeros(0), np.zeros(0)
    lo = min(float(g[0]) for g in spans)
    hi = max(float(g[-1]) for g in spans)
    steps = [e for lx, ly in linear for e in domain_steps(lx, ly, lo, hi)]
    u = union([lx for lx, _ in linear] + extra, steps=steps)
    total = np.zeros(u.size)
    for c, (lx, ly) in zip(coefficients, linear):
        total += float(c) * sample_on_union(lx, ly, 2, u)
    return u, total


def multiply(f, g, *, tol: float = LINEARIZATION_TOLERANCE, floor: float = 0.0):
    """``f(x) g(x)`` as one lin-lin table ``(x, y)`` within ``tol |f g| + floor`` everywhere.

    The product of two lin-lin panels is a quadratic: its chord is off by
    ``df dg t (1 - t)``, ``|df dg| / 4`` at most, so the panels that need points are
    known without sampling. Where both tables vanish at the same end no chord has a
    bounded relative error and *floor* decides how close to it the points go. The
    result lives where both tables do, and is zero elsewhere.

    Parameters
    ----------
    f, g : tuple
        The two tables, each ``(x, y, laws)``: abscissae (non-decreasing),
        ordinates and one interpolation law per interval (codes 1-5, or one code
        for all). A table with a log law is first re-expressed lin-lin
        (:func:`~kika.algebra.to_linlin`) with a quarter of *tol*.
    tol : float
        Relative tolerance of the result, positive.
    floor : float
        Absolute tolerance added to it, in the units of the product.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y)``: every abscissa of both tables in the range they share plus the
        points added, with a repeated abscissa at each step. Both are empty when
        the tables share no interval.

    Raises
    ------
    ValueError
        If a table is not valid (:func:`~kika.algebra.validate`), *tol* is not
        positive or *floor* is negative.
    RefinementError
        If the lin-lin re-expression of a table does not converge.
    """
    if not tol > 0 or not floor >= 0:
        raise ValueError("tol must be positive and floor non-negative")
    tables = [validate(*t) for t in (f, g)]
    curved = [bool(np.any(laws > 2)) for _, _, laws in tables]
    share = tol * (1.0 - 0.25 * sum(curved))
    linear = [to_linlin(x, y, laws, 0.25 * tol) for x, y, laws in tables]
    if any(x.size < 2 for x, _ in linear):
        return np.zeros(0), np.zeros(0)
    lo, hi = max(x[0] for x, _ in linear), min(x[-1] for x, _ in linear)
    if not lo < hi:
        return np.zeros(0), np.zeros(0)
    u = union([x for x, _ in linear])
    u = np.concatenate([[lo], u[(u > lo) & (u < hi)], [hi]])
    a, b = (_from_inside(x, y, u) for x, y in linear)
    while True:
        da, db = np.diff(a), np.diff(b)
        p = np.abs(a * b)
        least = np.where((a[:-1] * a[1:] < 0) | (b[:-1] * b[1:] < 0), 0.0, np.minimum(p[:-1], p[1:]))
        middle = 0.5 * (u[:-1] + u[1:])
        cut = np.flatnonzero((np.abs(da * db) > 4.0 * (share * least + floor)) & (middle > u[:-1]) & (middle < u[1:]))
        if not cut.size:
            return u, a * b
        t = (middle[cut] - u[cut]) / (u[cut + 1] - u[cut])
        u = np.insert(u, cut + 1, middle[cut])
        a, b = (np.insert(v, cut + 1, v[cut] + d[cut] * t) for v, d in ((a, da), (b, db)))


def _from_inside(x, y, u):
    """A lin-lin table on the union grid *u*, each end of *u* read from inside."""
    values = sample_on_union(x, y, 2, u)
    values[0], values[-1] = right_limit(x, y, 2, u[0]), left_limit(x, y, 2, u[-1])
    return values


def on_common_grid(tables: Sequence, grid: Union[str, int] = "union"):
    """Several tables read on one grid, over the span they all cover.

    *tables* are ``(x, y, laws)`` triples, each read under its own laws.
    *grid* is ``"union"`` -- every abscissa of every table, steps kept
    (:func:`~kika.algebra.union`) -- or the index of the table whose own
    abscissae are used. Returns ``(u, values)`` with ``values`` of shape
    ``(len(tables), u.size)``; a repeated abscissa of *u* carries the left
    limit on its first copy and the right limit on its last
    (:func:`~kika.algebra.sample_on_union`).

    This is how two tables are compared point by point. On the union no
    table loses a node: the difference of two lin-lin tables is itself lin-lin
    there, so its extremes are among the returned points. On one table's grid
    the other is only sampled, and a peak of it that falls between the chosen
    nodes is not in the result at all.

    Parameters
    ----------
    tables : sequence of (x, y, laws)
        The tables to read: each with abscissae (non-decreasing), ordinates and
        one interpolation law per interval (codes 1-5, or one code for all).
        Each must have at least one point.
    grid : {"union"} or int
        ``"union"`` or the index of the table whose abscissae are used. Only
        the part inside the span shared by every table is kept.

    Returns
    -------
    tuple of numpy.ndarray
        ``(u, values)``: the abscissae, non-decreasing, and the readings, one
        row per table. A step at either end of the shared span appears once, as
        a value.

    Raises
    ------
    ValueError
        If a table is not valid (:func:`~kika.algebra.validate`); if
        *tables* is empty or holds an empty table; if the tables share no span
        of positive width; or if *grid* is a string other than ``"union"``.
    """
    tables = [validate(*t) for t in tables]
    if not tables:
        raise ValueError("no tables to read")
    if any(x.size == 0 for x, _, _ in tables):
        raise ValueError("an empty table has no domain to share")
    lo = max(float(x[0]) for x, _, _ in tables)
    hi = min(float(x[-1]) for x, _, _ in tables)
    if not lo < hi:
        raise ValueError(f"the tables share no span: [{lo!r}, {hi!r}]")
    if isinstance(grid, str):
        if grid != "union":
            raise ValueError(f"grid must be 'union' or a table index, got {grid!r}")
        u = union([x for x, _, _ in tables])
    else:
        u = tables[int(grid)][0]
    u = u[(u >= lo) & (u <= hi)]
    # A step at an end of the shared span would read its outer limit there --
    # zero, off some table's domain -- so the ends are kept once, as values.
    u = u[(np.r_[True, u[1:] != u[:-1]] | (u != lo)) & (np.r_[u[1:] != u[:-1], True] | (u != hi))]
    values = np.vstack([sample_on_union(x, y, laws, u) for x, y, laws in tables])
    return u, values
