"""Legendre series ``sum_l c_l P_l(x)`` on [-1, 1]: values, zeros and the exact integral of every lobe."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.polynomial import legendre

try:
    from . import _polynomial_native as _native
except ImportError:
    _native = None
if getattr(_native, "API_VERSION", None) != 1:
    _native = None

__all__ = ["legendre_cumulative", "legendre_projection", "legendre_rows", "legendre_values", "legendre_zeros", "legendre_lobes"]


def legendre_values(c, x) -> np.ndarray:
    """``sum_l c_l P_l(x)``, the values of ``numpy.polynomial.legendre.legval`` bit for bit.

    Parameters
    ----------
    c : array_like
        The coefficients ``c_l`` from ``l = 0``.
    x : float or array_like
        Where to evaluate, of any shape.

    Returns
    -------
    numpy.ndarray
        The values, of the shape of *x* (a scalar for a scalar *x*).
    """
    c, x = np.asarray(c, dtype=float), np.asarray(x, dtype=float)
    if _native is not None and c.ndim == 1 and len(c):
        points = np.ascontiguousarray(x).ravel()
        out = np.empty_like(points)
        if _native.legendre_values(np.ascontiguousarray(c), points, out):
            return out.reshape(x.shape)[()]
    return legendre.legval(x, c)


def legendre_projection(weights, left, right, rows: int, columns: int) -> np.ndarray:
    """``(2m+1)/2 int P_l(left) P_m(right)``: what multiplies the coefficient ``m`` of a series to make ``l`` of the series in another variable.

    With ``right`` the variable of the first series and ``left`` that of the second at the same points, the coefficients
    ``a_l = int P_l f`` of a density follow from those of the same density in the first variable.

    Parameters
    ----------
    weights : array_like
        The weights of a quadrature, along the last axis: those of the first variable.
    left, right : array_like
        Both variables at its points; the three shapes broadcast.
    rows, columns : int
        The highest ``l`` and ``m``.

    Returns
    -------
    numpy.ndarray
        With ``l`` and ``m`` along the last two axes.
    """
    P, Q = legendre.legvander(np.asarray(left, dtype=float), rows), legendre.legvander(np.asarray(right, dtype=float), columns)
    first = np.moveaxis(P * np.asarray(weights, dtype=float)[..., None], -1, -2)
    return np.matmul(first, Q) * (np.arange(columns + 1) + 0.5)


def legendre_rows(c, x) -> np.ndarray:
    """``sum_l c_l P_l(x)`` of many series, one for each value of ``x``.

    Parameters
    ----------
    c : array_like
        The coefficients, ``l`` along the last axis.
    x : array_like
        Where to evaluate: its shape broadcasts with that of *c* without its last axis.

    Returns
    -------
    numpy.ndarray
        The values, of the broadcast shape.
    """
    c, x = np.asarray(c, dtype=float), np.asarray(x, dtype=float)
    out = c[..., 0] + np.zeros_like(x)
    before, now = 1.0, x
    for l in range(1, c.shape[-1]):
        out = out + c[..., l] * now
        before, now = now, ((2 * l + 1) * x * now - l * before) / (l + 1)
    return out


def legendre_cumulative(c, x) -> np.ndarray:
    """The integral from -1 to ``x`` of ``sum_l c_l P_l``, of many series.

    Parameters
    ----------
    c, x : array_like
        As in :func:`legendre_rows`.

    Returns
    -------
    numpy.ndarray
        The integrals, of the broadcast shape.
    """
    c, x = np.asarray(c, dtype=float), np.asarray(x, dtype=float)
    out = c[..., 0] * (1.0 + x)
    before, now = 1.0, x
    for l in range(1, c.shape[-1]):
        after = ((2 * l + 1) * x * now - l * before) / (l + 1)
        out = out + c[..., l] * (after - before) / (2 * l + 1)
        before, now = now, after
    return out


def legendre_zeros(c) -> np.ndarray:
    """The real zeros of ``sum_l c_l P_l(x)`` inside (-1, 1), increasing.

    Parameters
    ----------
    c : array_like
        The coefficients ``c_l`` from ``l = 0``, finite.

    Returns
    -------
    numpy.ndarray
        The zeros: the real eigenvalues of the companion matrix. Empty where
        ``c_0`` is above the sum of ``|c_l|``, since ``|P_l| <= 1``.
    """
    c = np.asarray(c, dtype=float)
    if len(c) < 2 or c[0] > np.sum(np.abs(c[1:])) * (1 + 64 * np.finfo(float).eps):
        return np.zeros(0)
    z = legendre.legroots(c)
    z = np.real(z[np.abs(np.imag(z)) < 1e-9])
    return np.unique(z[(z > -1) & (z < 1)])


def legendre_lobes(c, order: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """A series cut at its zeros, with the integral of every lobe times ``x**k``.

    Parameters
    ----------
    c : array_like
        The coefficients ``c_l`` from ``l = 0``, finite.
    order : int
        The largest power ``k``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(edges, integrals)``: -1, the zeros and 1; and, in row ``k``, the
        integral of ``x**k`` times the series between consecutive edges. The
        sign of row 0 is that of the series in the lobe.
    """
    edges = np.concatenate([[-1.0], legendre_zeros(c), [1.0]])
    term, rows = np.asarray(c, dtype=float), []
    for _ in range(order + 1):
        rows.append(np.diff(legendre_values(legendre.legint(term, lbnd=-1), edges)))
        term = legendre.legmulx(term)
    return edges, np.array(rows)
