"""
Positivity check / projection for MF4 angular distributions.

The MF4 angular probability density is

    f(mu, E) = (1/2) * sum_l (2l+1) * a_l(E) * P_l(mu),   a_0 = 1

with a_l stored in ENDF (a_0 = 1 implicit). f(mu) >= 0 is the physicality
requirement; it is equivalent to the angular CDF being non-decreasing in mu.

These helpers take ENDF a_l vectors (a_0 included). The check finds the
minimum of the series over the whole of [-1, 1] from the roots of its
derivative, so no mu-grid decides it. The projection finds the L^2-nearest
coefficients with f(mu) >= 0 everywhere: SLSQP on a set of constraint cosines
that grows with the low minima of each result, until the check passes. The
(2l+1) weighting is applied internally so callers pass the raw ENDF a-vector.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional

import numpy as np
from numpy.polynomial.legendre import legcompanion, legder, legroots, legvander

from kika._legendre_frames import correctionBasis


#: What the projection asks of sum (2l+1) a_l P_l at its constraint cosines (1 is
#: the isotropic value) at first; raised when SLSQP stops short of it. Above the
#: few 1e-9 that ENDF's seven significant figures can take off a repaired series.
PROJECTION_FLOOR = 1e-6
#: Rounds of adding the low minima to the constraint set before giving up.
PROJECTION_ROUNDS = 50
#: Below this (1 is isotropic) a candidate minimum joins the constraint set: the
#: near-zero ones, not only the negative ones, so fewer rounds are needed.
PROJECTION_NEAR = 0.1


def _legendre_weights(L_plus_one: int) -> np.ndarray:
    return 2.0 * np.arange(L_plus_one) + 1.0


def _series_values(B: np.ndarray, X: np.ndarray) -> np.ndarray:
    """``sum_l B[r, l] P_l(X[r, j])`` for every row r, by the three-term recurrence."""
    previous = np.ones_like(X)
    out = B[:, :1] * previous
    if B.shape[1] > 1:
        current = X.copy()
        out = out + B[:, 1:2] * current
        for l in range(1, B.shape[1] - 1):
            previous, current = current, ((2 * l + 1) * X * current - l * previous) / (l + 1)
            out = out + B[:, l + 1:l + 2] * current
    return out


def _stationary_cosines(D: np.ndarray) -> np.ndarray:
    """Row-wise roots of the Legendre series *D* that are real or nearly so; NaN pads.

    A double root can come out of the eigenvalue solver as a close complex pair,
    so roots with ``|Im| < 1e-3`` are kept by their real part.
    """
    rows, degree = D.shape[0], D.shape[1] - 1
    roots = np.full((rows, max(degree, 0)), np.nan)
    if degree < 1:
        return roots
    lead = D[:, -1]
    full = lead != 0.0
    if degree == 1:
        roots[full, 0] = -D[full, 0] / lead[full]
    elif full.any():
        base = legcompanion(np.r_[np.zeros(degree), 1.0])
        scale = 1.0 / np.sqrt(2 * np.arange(degree) + 1)
        companions = np.repeat(base[np.newaxis], int(full.sum()), axis=0)
        companions[:, :, -1] -= ((D[full, :-1] / lead[full, np.newaxis])
                                 * (scale / scale[-1]) * (degree / (2 * degree - 1)))
        found = np.linalg.eigvals(companions)
        roots[full] = np.where(np.abs(found.imag) < 1e-3, found.real, np.nan)
    for row in np.flatnonzero(~full):
        trimmed = np.trim_zeros(D[row], "b")
        if trimmed.size >= 2:
            found = legroots(trimmed)
            found = found[np.abs(found.imag) < 1e-3].real
            roots[row, :found.size] = found
    return np.clip(roots, -1.0, 1.0)


@lru_cache(maxsize=None)
def _guard_grid(order: int) -> tuple[np.ndarray, np.ndarray]:
    """The Chebyshev-Lobatto guard cosines for *order*, and ``P_l`` there (rows: cosines)."""
    mu = np.cos(np.pi * np.arange(8 * order + 1) / (8 * order))
    return mu, legvander(mu, order)


@lru_cache(maxsize=None)
def _fine_grid(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Where the projection looks for its next constraints between exact checks: 64L + 1 cosines, and P_l there."""
    mu = np.cos(np.pi * np.arange(64 * order + 1) / (64 * order))
    return mu, legvander(mu, order)


def _low_minima(cosines: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The cosines below PROJECTION_NEAR that are local minima of *values* (or every one, if unordered)."""
    if np.all(np.diff(cosines) < 0) or np.all(np.diff(cosines) > 0):
        left = np.r_[True, values[1:] <= values[:-1]]
        right = np.r_[values[:-1] <= values[1:], True]
        keep = left & right & (values < PROJECTION_NEAR)
    else:
        keep = values < PROJECTION_NEAR
    return cosines[keep]


def _candidates(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every cosine where each row's ``sum_l B_l P_l`` can have its minimum, and the values there.

    The ends, the stationary points (raw and after one Newton step) and a
    Chebyshev-Lobatto guard grid of ``8L + 1`` points.
    """
    rows, order = B.shape[0], B.shape[1] - 1
    local = np.tile([-1.0, 1.0], (rows, 1))
    if order >= 2:
        d1 = legder(B, axis=1)
        stationary = _stationary_cosines(d1)
        slope = _series_values(legder(d1, axis=1), stationary)
        step = np.divide(_series_values(d1, stationary), slope,
                         out=np.zeros_like(slope), where=slope != 0.0)
        polished = np.clip(stationary - step, -1.0, 1.0)
        local = np.concatenate([local, stationary, polished], axis=1)
    local = np.where(np.isnan(local), 1.0, local)
    values = _series_values(B, local)
    if order < 1:
        return local, values
    mu, vandermonde = _guard_grid(order)
    return (np.concatenate([local, np.tile(mu, (rows, 1))], axis=1),
            np.concatenate([values, B @ vandermonde.T], axis=1))


def legendre_minima(a_endf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise :func:`legendre_minimum` of a 2-D array of ENDF a-vectors of one length.

    Parameters
    ----------
    a_endf : np.ndarray
        Shape (n_series, L+1), a_0 included.

    Returns
    -------
    minima, mu : np.ndarray
        Shape (n_series,) each.
    """
    A = np.atleast_2d(np.asarray(a_endf, dtype=float))
    X, values = _candidates(A * _legendre_weights(A.shape[1]))
    at = np.argmin(values, axis=1)
    rows = np.arange(A.shape[0])
    return values[rows, at], X[rows, at]


def legendre_minimum(a_endf: np.ndarray) -> tuple[float, float]:
    """The minimum over [-1, 1] of ``sum_l (2l+1) a_l P_l(mu)``, and the cosine where it is.

    Taken over the ends and every stationary point (the roots of the
    derivative), so it is exact up to root-finding precision whatever the
    order of the series and however peaked it is.

    Parameters
    ----------
    a_endf : np.ndarray
        ENDF Legendre coefficients including a_0. Shape (L+1,).

    Returns
    -------
    minimum : float
        The minimum of the un-normalized polynomial (2 f(mu); 1 where f is isotropic).
    mu : float
        The cosine where it is reached.
    """
    minima, where = legendre_minima(np.asarray(a_endf, dtype=float)[np.newaxis])
    return float(minima[0]), float(where[0])


def check_mf4_positivity(a_endf: np.ndarray) -> tuple[bool, float]:
    """
    Test whether f(mu) = (1/2) sum_l (2l+1) a_l P_l(mu) >= 0 on the whole of [-1, 1].

    Parameters
    ----------
    a_endf : np.ndarray
        ENDF Legendre coefficients including a_0. Shape (L+1,).

    Returns
    -------
    is_positive : bool
    sigma_min : float
        Minimum value of the (un-normalized) polynomial
        sum_l (2l+1) a_l P_l(mu) over [-1, 1] (:func:`legendre_minimum`).
        Negative iff the sample is unphysical.
    """
    low, _mu = legendre_minimum(a_endf)
    return low >= 0.0, low


def project_mf4_to_positive(
    a_endf: np.ndarray,
    frozen_indices: Optional[Dict[int, float]] = None,
) -> np.ndarray:
    """
    Project ENDF a_l to the L^2-nearest set producing f(mu) >= 0 on all of [-1, 1].

    Minimizes ``||a* - a||^2`` subject to::

        sum_l (2l+1) a*_l P_l(mu_j) >= PROJECTION_FLOOR  at the constraint cosines
        a*_0 = 1                                         (always pinned)
        a*_i = v                                         for (i, v) in frozen_indices

    It runs SLSQP over the orders that are not pinned. The constraint cosines start as a
    Chebyshev-Lobatto grid of ``4L + 1`` points and the input's local minima
    below PROJECTION_NEAR on a grid of ``64L + 1``; after each solve the
    result's low minima are added (from that grid while it shows a negative
    value, then from :func:`legendre_minimum`'s candidates) and the problem
    solved again, until the exact check passes.

    Returns the input unchanged if it is already non-negative.

    Parameters
    ----------
    a_endf : np.ndarray
        Input ENDF a-vector (a_0 included).
    frozen_indices : dict, optional
        Coefficient index -> pinned value. Used to hold the high-l tail
        (outside the perturbed band) at its baseline. a_0 is always pinned
        to 1.0 and does not need to be included here.

    Returns
    -------
    np.ndarray
        Projected coefficients, same shape as input.

    Raises
    ------
    RuntimeError
        When the result is still negative somewhere after PROJECTION_ROUNDS
        rounds. With the pins there may be no non-negative solution: the
        evaluation itself negative where the free orders cannot reach.
    """
    a = np.asarray(a_endf, dtype=float).copy()
    n = len(a)
    if check_mf4_positivity(a)[0]:
        return a
    pins: Dict[int, float] = {0: 1.0}
    if frozen_indices:
        pins.update(frozen_indices)
    for idx, val in pins.items():
        if 0 <= idx < n:
            a[idx] = val
    if all(i in pins for i in range(n)):
        raise RuntimeError("the Legendre series is negative and every order is pinned")
    projected, _before, low = project_mf4_rows(a[np.newaxis], [i for i in pins if 0 <= i < n])
    if low[0] < 0.0:
        raise RuntimeError(
            f"the Legendre series has no non-negative projection within "
            f"{PROJECTION_ROUNDS} rounds (minimum {low[0]:.3g} of sum (2l+1) a_l P_l); "
            f"pinned orders: {sorted(i for i in pins if 0 <= i < n)}")
    return projected[0]


def project_mf4_rows(a_endf: np.ndarray, pinned) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`project_mf4_to_positive` of many series of one length at once.

    The rounds go in step: SLSQP solves each row, and the candidates of every
    row still negative are evaluated together. Rows that are already
    non-negative come back unchanged.

    Parameters
    ----------
    a_endf : np.ndarray
        Shape (n_series, L+1), a_0 included.
    pinned : iterable of int
        Orders held at each row's own value; a_0 is held at 1 whatever it is.

    Returns
    -------
    projected : np.ndarray
        Same shape as *a_endf*.
    before : np.ndarray
        Shape (n_series,): the exact minimum of each input.
    minimum : np.ndarray
        Shape (n_series,): the exact minimum of each result
        (:func:`legendre_minima`). Negative where the projection failed
        (every order pinned, or no non-negative series within
        PROJECTION_ROUNDS rounds); that row is returned as given.
    """
    A = np.array(np.atleast_2d(a_endf), dtype=float)
    rows, n = A.shape
    A[:, 0] = 1.0
    pinned = np.array(sorted(set(int(i) for i in pinned) | {0}), dtype=int)
    free = np.setdiff1d(np.arange(n), pinned)
    weights = _legendre_weights(n)
    before, _mu = legendre_minima(A)
    minimum = before.copy()
    active = minimum < 0.0
    X = A.copy()
    if free.size == 0 or not active.any():
        return X, before, minimum

    order = max(n - 1, 1)
    fineMu, fineP = _fine_grid(order)
    start = np.cos(np.pi * np.arange(4 * order + 1) / (4 * order))
    fine = (A * weights) @ fineP.T
    mus = {r: np.union1d(start, _low_minima(fineMu, fine[r])) for r in np.flatnonzero(active)}
    floors = np.full(rows, PROJECTION_FLOOR)
    for _ in range(PROJECTION_ROUNDS):
        rowsLeft = np.flatnonzero(active)
        if rowsLeft.size == 0:
            break
        for r in rowsLeft:
            C = legvander(mus[r], n - 1) * weights[np.newaxis, :]
            offset = C[:, pinned] @ A[r, pinned] - floors[r]
            X[r, free] = _nearest_satisfying(A[r, free], C[:, free], offset, x0=X[r, free])
        B = X[rowsLeft] * weights
        fine = B @ fineP.T
        clean = fine.min(axis=1) >= 0.0
        if clean.any():
            exactMu, exactValues = _candidates(B[clean])
        exactAt = np.cumsum(clean) - 1
        for k, r in enumerate(rowsLeft):
            if clean[k]:
                cosines, values = exactMu[exactAt[k]], exactValues[exactAt[k]]
            else:
                cosines, values = fineMu, fine[k]
            low = float(values.min())
            minimum[r] = low
            if low >= 0.0:
                active[r] = False
                continue
            if np.isin(cosines[values < 0.0], mus[r]).all():
                # SLSQP stopped a few 1e-9 short of a constraint it already had.
                floors[r] = 10.0 * floors[r] - 2.0 * low
            mus[r] = np.union1d(mus[r], _low_minima(cosines, values))
    X[active] = A[active]
    minimum[active] = before[active]
    return X, before, minimum


def _nearest_satisfying(target: np.ndarray, C: np.ndarray, offset: np.ndarray,
                        x0: Optional[np.ndarray] = None) -> np.ndarray:
    """``argmin 1/2 ||x - target||^2`` subject to ``offset + C x >= 0``, by SLSQP.

    The problem both projections here are: on Legendre coefficients, where
    ``x`` is the free orders and ``offset`` what the pinned ones give, and on a
    tabulated table's corrections, where ``offset`` is the evaluated table and
    ``x`` the shifts of the perturbed orders. SLSQP may stop a few 1e-9 short
    of a constraint; callers check the result.
    """
    from scipy.optimize import minimize

    result = minimize(
        lambda x: 0.5 * float((x - target) @ (x - target)),
        x0=target if x0 is None else x0,
        jac=lambda x: x - target,
        method="SLSQP",
        constraints={"type": "ineq", "fun": lambda x: offset + C @ x, "jac": lambda x: C},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return np.asarray(result.x, dtype=float)


def repair_tabulated_positivity(mu, p, p_prime, info, pairs=None):
    """The model applier's ``repair`` for a tabulated f(mu): the nearest positive table.

    ``applyTabulatedFactors`` calls this for a node whose perturbed table went
    negative. The table is ``f + sum_l (2l+1)/2 d_l P_l`` with ``d_l`` the
    drawn shifts of the perturbed orders (``info["deltas"]``); this finds the
    ``d*`` nearest to them in L^2 with ``f + sum (2l+1)/2 d*_l P_l(mu_i)`` at
    least ``PROJECTION_FLOOR / 2`` (the floor of the Legendre path, on f), or at
    least ``f`` where the evaluation is below that, at every node. Lin-lin in mu makes the node constraints the whole
    constraint. When the covariance is in the other frame (``info["frame"]``),
    the ``d_l`` are that frame's shifts and the basis carries them back with the
    cosine map's Jacobian (``kika._legendre_frames.correctionBasis``): the
    repair moves the coefficients the covariance describes.

    **Never a clip and a renormalisation.** Only the perturbed orders move, and
    by as little as positivity needs; the evaluated table, and every order the
    covariance does not name, stay what they were. ``project_mf4_to_positive``
    is close but not the same: it pins a_0 and the orders *above* the highest
    perturbed one, so an unperturbed order below it may still move.

    The nearest set is found by SLSQP (tolerance 1e-12, at most 500 iterations);
    ``min_after`` says how close to zero it ended.

    Parameters
    ----------
    mu, p
        The unperturbed table: ascending cosines over [-1, 1] and ``f`` at each.
    p_prime : numpy.ndarray
        The perturbed table on the same nodes, before the repair. Only its minimum
        is read, for the event.
    info : dict
        What :func:`~kika.nuclear_data.model.angular_tables.perturbTabulatedAngular`
        returns for that table: ``info["deltas"]`` is ``{order: d_l}``, the shifts
        ``(c_l - 1) a_l`` of the perturbed orders, and ``info.get("frame")`` the
        ``(γ, direction)`` of the covariance's frame, or None for the table's own.
    pairs
        Accepted so that the applier can pass the table's ``(NBT, INT)``; not
        read.

    Returns
    -------
    table : numpy.ndarray
        The repaired table, ``p + C d*`` on the nodes of *mu*.
    event : dict
        ``min_before`` (the minimum of *p_prime*), ``min_after`` (the minimum of
        the repaired table) and ``max_delta_change`` (the largest ``|d*_l - d_l|``
        over the perturbed orders). The ENDF path's positivity events have this
        shape, less the MT and the energy.
    """
    mu = np.asarray(mu, dtype=float)
    p = np.asarray(p, dtype=float)
    orders = sorted(int(order) for order in info["deltas"])
    target = np.array([info["deltas"][order] for order in orders], dtype=float)
    C = correctionBasis(mu, orders, info.get("frame"))
    shifts = _nearest_satisfying(target, C, p - np.clip(p, 0.0, 0.5 * PROJECTION_FLOOR))
    repaired = p + C @ shifts
    event = {
        "min_before": float(np.min(p_prime)),
        "min_after": float(np.min(repaired)),
        "max_delta_change": float(np.max(np.abs(shifts - target))),
    }
    return repaired, event
