"""Corrections that change the entries a defect touches and leave the rest as stated.

A projection onto the positive semi-definite cone spreads its change over the whole
matrix. These act on the rows or blocks where the fault is, and the result may still
need a projection.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

__all__ = ["row_ranges", "rows_of", "zero_regions", "zero_rows", "bounded_log",
           "restore_sum_rule"]


def row_ranges(rows: Iterable[int]) -> List[List[int]]:
    """The sorted ``[start, stop)`` runs that cover *rows*, the form a plan stores.

    Parameters
    ----------
    rows : iterable of int
        Row indices, in any order.

    Returns
    -------
    list of [int, int]
        One pair per run of consecutive rows.
    """
    index = np.unique(np.asarray(list(rows), dtype=int))
    if not index.size:
        return []
    cuts = np.flatnonzero(np.diff(index) > 1) + 1
    return [[int(run[0]), int(run[-1]) + 1] for run in np.split(index, cuts)]


def rows_of(ranges: Sequence[Sequence[int]]) -> np.ndarray:
    """The row indices of a list of ranges, the inverse of :func:`row_ranges`.

    Parameters
    ----------
    ranges : sequence of [int, int]
        The ``[start, stop)`` ranges, 0-based.

    Returns
    -------
    ndarray of int
        Every row of the ranges, in the order given.
    """
    if not len(ranges):
        return np.zeros(0, dtype=int)
    return np.concatenate([np.arange(int(a), int(b)) for a, b in ranges])


def _rows_within(ranges: Sequence[Sequence[int]], order: int) -> np.ndarray:
    for a, b in ranges:
        if not 0 <= a < b <= order:
            raise ValueError(f"rows [{a}, {b}) are not in a block of {order} rows")
    return rows_of(ranges)


def zero_regions(matrix: np.ndarray, regions: Sequence[Mapping[str, Any]]
                 ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Set the blocks named by *regions*, and their transposes, to zero.

    Parameters
    ----------
    matrix : np.ndarray
        Square symmetric matrix. It is not modified.
    regions : sequence of mapping
        Each has ``rows`` and ``cols``, lists of ``[start, stop)`` ranges.

    Returns
    -------
    tuple of (np.ndarray, dict)
        The new matrix, and ``n_zeroed``, the entries that were not zero before.

    Raises
    ------
    ValueError
        If a range is empty or reaches outside the matrix.
    """
    out = np.array(matrix, dtype=float)
    for region in regions:
        rows = _rows_within(region["rows"], len(out))
        cols = _rows_within(region["cols"], len(out))
        out[np.ix_(rows, cols)] = 0.0
        out[np.ix_(cols, rows)] = 0.0
    return out, {"n_zeroed": int(np.count_nonzero(matrix) - np.count_nonzero(out))}


def zero_rows(matrix: np.ndarray, rows: Sequence[Sequence[int]]
              ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Set the rows and columns named by *rows* to zero, keeping the order of the matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Square symmetric matrix. It is not modified.
    rows : sequence of [int, int]
        ``[start, stop)`` ranges.

    Returns
    -------
    tuple of (np.ndarray, dict)
        The new matrix, and ``n_rows``.

    Raises
    ------
    ValueError
        If a range is empty or reaches outside the matrix.
    """
    out = np.array(matrix, dtype=float)
    index = _rows_within(rows, len(out))
    out[index, :] = 0.0
    out[:, index] = 0.0
    return out, {"n_rows": int(index.size)}


def bounded_log(matrix: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Give a value to the entries of ``log1p(Σ)`` that have none, and bound the rest.

    A relative covariance of -1 or below has no log-normal counterpart. Such an entry
    takes the most negative value its two log variances allow, ``-sqrt(L_ii L_jj)``,
    and every other entry is limited to ``±sqrt(L_ii L_jj)``. The diagonal is kept.
    The result is usually not positive semi-definite.

    Parameters
    ----------
    matrix : np.ndarray
        ``log1p(Σ)``, with ``nan`` or ``-inf`` where Σ is -1 or below.

    Returns
    -------
    tuple of (np.ndarray, dict)
        The bounded matrix, and ``n_undefined`` (entries that had no value) and
        ``n_limited`` (entries that had one beyond the limit).

    Raises
    ------
    ValueError
        If a diagonal entry is not finite.
    """
    matrix = np.asarray(matrix, dtype=float)
    diagonal = np.diag(matrix)
    if not np.all(np.isfinite(diagonal)):
        raise ValueError("a variance is not finite, so its row has no log-space bound")
    sd = np.sqrt(np.clip(diagonal, 0.0, None))
    limit = np.outer(sd, sd)
    undefined = ~np.isfinite(matrix)
    out = np.where(undefined, -limit, matrix)
    beyond = np.abs(out) > limit
    np.fill_diagonal(beyond, False)
    out = np.where(beyond, np.sign(out) * limit, out)
    return out, {"n_undefined": int(undefined.sum()), "n_limited": int(beyond.sum())}


def restore_sum_rule(matrix: np.ndarray, probabilities: Sequence[float]
                     ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The covariance of group probabilities once their sum is held at one.

    If ``P + δ`` is renormalised, the first-order deviation is ``J δ`` with
    ``J = I - P 1ᵀ``, so its covariance is ``J C Jᵀ``, whose rows sum to zero.

    Parameters
    ----------
    matrix : np.ndarray
        Absolute covariance of the group probabilities.
    probabilities : sequence of float
        The group probabilities ``P``. They are normalised to a sum of one.

    Returns
    -------
    tuple of (np.ndarray, dict)
        ``J C Jᵀ``, symmetrised, and an empty dict.

    Raises
    ------
    ValueError
        If there is not one probability per row, or they do not have a positive sum.
    """
    matrix = np.asarray(matrix, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (matrix.shape[0],):
        raise ValueError(f"{p.size} probabilities for {matrix.shape[0]} rows")
    if not np.isfinite(p).all() or p.sum() <= 0.0:
        raise ValueError("the probabilities need a positive, finite sum")
    p = p / p.sum()
    row = matrix.sum(axis=1)
    out = matrix - np.outer(p, row) - np.outer(row, p) + np.outer(p, p) * row.sum()
    return (out + out.T) / 2.0, {}
