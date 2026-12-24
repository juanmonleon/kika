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

__all__ = ["add", "domain_steps", "multiply", "on_common_grid", "quotient_nodes", "shares"]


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
    return add_products([(f, g)], tol=tol, floor=floor)


def add_products(pairs: Sequence, *, tol: float = LINEARIZATION_TOLERANCE, floor: float = 0.0):
    """``Σ f(x) g(x)`` over *pairs* as one lin-lin table ``(x, y)`` within ``tol |Σ f g| + floor`` everywhere.

    A product is zero outside the range its two tables share. The tolerance is the
    sum's, so a term that is a small part of it adds few points or none. Between two
    abscissae of the tables the sum is a quadratic, whose chord is off by
    ``Σ df dg t (1 - t)``: the panels that need points are known without sampling.

    Parameters
    ----------
    pairs : sequence of tuple
        The products, each ``(f, g)`` with ``f`` and ``g`` as in :func:`multiply`.
    tol : float
        Relative tolerance of the sum, positive.
    floor : float
        Absolute tolerance added to it, in the units of the sum.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y)``: every abscissa of the tables where their product exists plus the
        points added, with a repeated abscissa at each step. Both are empty when no
        pair shares an interval.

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
    terms, curved = [], 0
    for pair in pairs:
        tables = [validate(*t) for t in pair]
        curved = max(curved, sum(bool(np.any(laws > 2)) for _, _, laws in tables))
        linear = [to_linlin(x, y, laws, 0.25 * tol) for x, y, laws in tables]
        if any(x.size < 2 for x, _ in linear):
            continue
        lo, hi = max(x[0] for x, _ in linear), min(x[-1] for x, _ in linear)
        if lo < hi:
            u = union([x for x, _ in linear])
            terms.append((linear, np.concatenate([[lo], u[(u > lo) & (u < hi)], [hi]])))
    if not terms:
        return np.zeros(0), np.zeros(0)
    lo, hi = min(u[0] for _, u in terms), max(u[-1] for _, u in terms)
    ends = [e for (f, g), u in terms for e, limit in ((u[0], right_limit), (u[-1], left_limit))
            if lo < e < hi and limit(*f, 2, e) * limit(*g, 2, e) != 0]
    u = union([u for _, u in terms], steps=ends)

    def values(u):
        """The sum at ``u`` and, per panel, the coefficient of its quadratic."""
        total, bend = np.zeros(u.size), np.zeros(u.size - 1)
        for tables, own in terms:
            i, j = np.searchsorted(u, own[0], "right") - 1, np.searchsorted(u, own[-1], "left") + 1
            a, b = (_from_inside(x, y, u[i:j]) for x, y in tables)
            total[i:j] += a * b
            bend[i:j - 1] += np.diff(a) * np.diff(b)
        return total, bend

    y, bend = values(u)
    share = tol * (1.0 - 0.25 * curved)
    left, right, first, last = u[:-1], u[1:], y[:-1], y[1:]
    added = [np.zeros(0)]
    while True:
        middle = 0.5 * (left + right)
        slope = last - first - bend
        with np.errstate(divide="ignore", invalid="ignore"):
            turn = -0.5 * slope / bend
        inside = (turn > 0) & (turn < 1)
        extreme = np.where(inside, first + 0.5 * slope * np.where(inside, turn, 0.0), first)
        low, high = np.minimum(np.minimum(first, last), extreme), np.maximum(np.maximum(first, last), extreme)
        least = np.where(low * high <= 0, 0.0, np.minimum(np.abs(low), np.abs(high)))
        cut = np.flatnonzero((np.abs(bend) > 4.0 * (share * least + floor)) & (middle > left) & (middle < right))
        if not cut.size:
            break
        added.append(middle[cut])
        x0, x1, xm, q0, q1, d = left[cut], right[cut], middle[cut], first[cut], last[cut], bend[cut]
        t = (xm - x0) / (x1 - x0)
        qm = q0 + t * (q1 - q0) - d * t * (1.0 - t)
        left, right = np.concatenate([x0, xm]), np.concatenate([xm, x1])
        first, last = np.concatenate([q0, qm]), np.concatenate([qm, q1])
        bend = np.concatenate([d * t ** 2, d * (1.0 - t) ** 2])
    added = np.concatenate(added)
    if added.size:
        u = np.sort(np.concatenate([u, added]), kind="stable")
        y, _ = values(u)
    return u, y


def shares(tables: Sequence, tol: float = LINEARIZATION_TOLERANCE):
    """The fraction that each table is of the sum of all, as lin-lin tables on one grid.

    Each fraction times the sum (:func:`add`, linear between the same nodes) gives its
    table back within ``tol`` of its value everywhere. Between two nodes the fraction is a
    quotient of two lines; read as a line, it is off by ``df ds t (1 - t)`` in the product,
    whose worst relative value is known, so no point is sampled. Where the sum vanishes the
    fractions are their limits, and over an interval where it is zero, those of the next one.

    Parameters
    ----------
    tables : sequence of (x, y, laws)
        The parts of the sum, non-negative: each with abscissae (non-decreasing),
        ordinates and one interpolation law per interval (codes 1-5, or one code for
        all). Each is zero off its own domain.
    tol : float
        Relative tolerance, positive; a quarter of it is the lin-lin re-expression's
        when a table has another law.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, f)``: the abscissae, non-decreasing, with a repeated one where a fraction
        steps, and the fractions, one row per table. Both are empty when the sum is zero
        everywhere.

    Raises
    ------
    ValueError
        If a table is not valid (:func:`~kika.algebra.validate`) or has a negative
        ordinate, or *tol* is not positive.
    RefinementError
        If the lin-lin re-expression of a table does not converge.
    """
    if not tol > 0:
        raise ValueError("tol must be positive")
    tables = [validate(*t) for t in tables]
    if any(np.any(y < 0) for _, y, _ in tables):
        raise ValueError("the parts of a sum to divide must not be negative")
    curved = any(np.any(laws > 2) for _, _, laws in tables)
    linear = [to_linlin(x, y, laws, 0.25 * tol) for x, y, laws in tables]
    spans = [lx for lx, _ in linear if lx.size]
    empty = np.zeros(0), np.zeros((len(tables), 0))
    if not spans:
        return empty
    lo, hi = min(x[0] for x in spans), max(x[-1] for x in spans)
    u = union(spans, steps=[e for lx, ly in linear for e in domain_steps(lx, ly, lo, hi)])
    parts = np.array([sample_on_union(lx, ly, 2, u) for lx, ly in linear])
    wide = np.flatnonzero(np.diff(u) > 0)
    x1, x2, p1, p2 = u[wide], u[wide + 1], parts[:, wide], parts[:, wide + 1]
    share = tol * (0.75 if curved else 1.0)
    while True:
        s1, s2 = p1.sum(axis=0), p2.sum(axis=0)
        lit = s1 + s2 > 0
        if not lit.any():
            return empty
        f1 = np.where(s1 > 0, p1, p2) / np.where(s1 > 0, s1, np.where(lit, s2, 1.0))
        f2 = np.where(s2 > 0, p2, p1) / np.where(s2 > 0, s2, np.where(lit, s1, 1.0))
        roots = (np.sqrt(p1) + np.sqrt(p2)) ** 2
        off = (np.abs(f2 - f1) * np.abs(s2 - s1) / np.where(roots > 0, roots, 1.0)).max(axis=0)
        middle = 0.5 * (x1 + x2)
        cut = np.flatnonzero((off > share) & (middle > x1) & (middle < x2))
        if not cut.size:
            break
        t = (middle[cut] - x1[cut]) / (x2[cut] - x1[cut])
        at = p1[:, cut] + t * (p2[:, cut] - p1[:, cut])
        x2, p2 = np.insert(x2, cut, middle[cut]), np.insert(p2, cut, at, axis=1)
        x1, p1 = np.insert(x1, cut + 1, middle[cut]), np.insert(p1, cut + 1, at, axis=1)
    index = np.flatnonzero(lit)
    source = index[np.minimum(np.searchsorted(index, np.arange(lit.size)), index.size - 1)]
    after = source > np.arange(lit.size)
    f1 = np.where(lit, f1, np.where(after, f1[:, source], f2[:, source]))
    f2 = np.where(lit, f2, f1)
    x = np.stack([x1, x2], axis=1).ravel()
    f = np.stack([f1, f2], axis=2).reshape(len(tables), -1)
    keep = np.ones(x.size, bool)
    keep[1:] = (np.diff(x) > 0) | np.any(np.diff(f, axis=1) != 0, axis=0)
    return x[keep], f[:, keep]


def quotient_nodes(x, numerator, denominator, tol: float = LINEARIZATION_TOLERANCE, *, bend=0.0) -> np.ndarray:
    """The abscissae to add so that a quotient read lin-lin, times its denominator, gives its numerator back.

    Between two nodes the product is off by ``df ds t (1 - t)``, with ``df`` and ``ds`` the
    changes of the quotient and of the denominator. Its worst value relative to the numerator
    is known, so no point is sampled. Where the numerator changes sign, the error is
    relative to the larger of its two ends.

    Parameters
    ----------
    x : array_like
        Abscissae, non-decreasing; a repeated one is a step.
    numerator, denominator : array_like
        Ordinates at *x*, both lin-lin between them. The denominator must not be negative;
        where it is zero the quotient counts as zero.
    tol : float
        Relative tolerance, positive.
    bend : array_like
        What the numerator adds to its line in each interval, over ``t (1 - t)``. A numerator that
        contains the product of two lines has minus the product of their changes. Zero by default.

    Returns
    -------
    numpy.ndarray
        The new abscissae, increasing: middles of the intervals that fail and of their halves.

    Raises
    ------
    ValueError
        If the lengths differ, *x* decreases, the denominator is negative or *tol* is not positive.
    """
    x, n, d = (np.asarray(v, dtype=float) for v in (x, numerator, denominator))
    if not (x.shape == n.shape == d.shape) or x.ndim != 1:
        raise ValueError("x, numerator and denominator must have the same length")
    if np.any(np.diff(x) < 0) or np.any(d < 0) or not tol > 0:
        raise ValueError("x must not decrease, the denominator must not be negative and tol must be positive")
    x1, x2, n1, n2, d1, d2 = x[:-1], x[1:], n[:-1], n[1:], d[:-1], d[1:]
    c = np.broadcast_to(np.asarray(bend, dtype=float), x1.shape)
    added = []
    while True:
        f1, f2 = (np.divide(a, b, out=np.zeros(a.size), where=b > 0) for a, b in ((n1, d1), (n2, d2)))
        size = np.where(n1 * n2 >= 0, (np.sqrt(np.abs(n1)) + np.sqrt(np.abs(n2))) ** 2, 4 * np.maximum(np.abs(n1), np.abs(n2)))
        middle = 0.5 * (x1 + x2)
        cut = (np.abs((f2 - f1) * (d2 - d1) + c) > tol * size) & (middle > x1) & (middle < x2)
        if not cut.any():
            return np.sort(np.concatenate(added)) if added else np.zeros(0)
        x1, x2, m, n1, n2, d1, d2, c = (v[cut] for v in (x1, x2, middle, n1, n2, d1, d2, c))
        added.append(m)
        nm, dm, c = 0.5 * (n1 + n2) + 0.25 * c, 0.5 * (d1 + d2), np.tile(0.25 * c, 2)
        x1, x2 = np.concatenate([x1, m]), np.concatenate([m, x2])
        n1, n2, d1, d2 = (np.concatenate(v) for v in ((n1, nm), (nm, n2), (d1, dm), (dm, d2)))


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
