"""Polynomial interpolation on Chebyshev points of the interval [-1, 1]."""
from __future__ import annotations

import numpy as np

__all__ = ["chebyshev_points", "chebyshev_basis"]


def chebyshev_points(n: int) -> np.ndarray:
    """The ``n`` (at least 2) Chebyshev points of the second kind, increasing, with both ends."""
    return np.sin(np.pi * np.arange(1 - n, n, 2) / (2 * (n - 1)))


def chebyshev_basis(t, n: int) -> np.ndarray:
    """The Lagrange basis of :func:`chebyshev_points` at ``t``.

    Barycentric formula of the second form, exact at the points themselves.

    Parameters
    ----------
    t : array_like
        Positions in [-1, 1], one dimension.
    n : int
        Number of points.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(t), n)``. Its product with the values at the points is the
        interpolating polynomial of degree ``n - 1``; the product of its absolute
        value with their errors bounds what those errors do to it.
    """
    t = np.asarray(t, dtype=float)
    distance = t[:, None] - chebyshev_points(n)
    rows, columns = np.nonzero(np.abs(distance) < 1e-150)
    weights = (-1.0) ** np.arange(n)
    distance[rows] = weights
    weights[[0, -1]] *= 0.5
    basis = weights / distance
    basis /= basis.sum(axis=1, keepdims=True)
    basis[rows] = 0.0
    basis[rows, columns] = 1.0
    return basis
