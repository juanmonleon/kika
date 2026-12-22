"""The cosine table of every outgoing energy, so that a reader keeps the joint distribution of energy and cosine.

In a lin-lin table a reader draws the outgoing energy from the spectrum and takes the
cosine table of the node nearer in cumulative probability. Every node therefore gets the
average of the density over the energies it serves, which keeps the distribution of the
cosine exactly, and nodes are added where the cumulative in energy and cosine is still
farther than the tolerance from the evaluation's.
"""
from __future__ import annotations

import numpy as np

__all__ = ["servedCosines"]

#: Where the joint cumulative is compared inside the part of an interval a node serves.
_INSIDE = np.arange(1, 9) / 8
#: The part of the tolerance asked of the energies and cosines compared; a denser comparison finds up to 3 % more.
MARGIN = 0.9


def _halves(x, p):
    """Where every interval of a lin-lin density reaches half its probability."""
    reached = p[:-1] + np.sqrt((p[:-1] ** 2 + p[1:] ** 2) / 2)
    t = np.divide((p[:-1] + p[1:]) / 2, reached, out=np.full(len(reached), 0.5), where=reached > 0)
    return x[:-1] + t * np.diff(x), t


def _averages(x, f, cumulative):
    """``(shapes, error, local)``: the average of every node, normalised, the largest joint distance and
    the largest one each interval makes on its own."""
    p = f @ cumulative[:, -1]
    middle, t = _halves(x, p)
    at = f[:-1] + t[:, None] * np.diff(f, axis=0)
    left = (f[:-1] + at) / 2 * (middle - x[:-1])[:, None]
    right = (at + f[1:]) / 2 * (x[1:] - middle)[:, None]
    served = np.zeros_like(f)
    served[:-1] += left
    served[1:] += right
    mass = served @ cumulative[:, -1]
    whole = mass.sum()
    shapes = np.divide(served, mass[:, None], out=np.zeros_like(f), where=mass[:, None] > 0)
    own = np.divide(f, p[:, None], out=np.zeros_like(f), where=p[:, None] > 0)
    # nodes with one law keep it to the last bit, and share its table
    shapes = np.where(np.max(np.abs(shapes - own), axis=1)[:, None] <= 1.0e-13, own, shapes)

    # the parts of the intervals in order: each has a density linear in energy and one cosine table
    parts = np.stack([left, right], axis=1).reshape(-1, f.shape[1])
    first = np.stack([f[:-1], at], axis=1).reshape(parts.shape)
    last = np.stack([at, f[1:]], axis=1).reshape(parts.shape)
    width = np.stack([middle - x[:-1], x[1:] - middle], axis=1).ravel()[:, None]
    given = np.stack([shapes[:-1], shapes[1:]], axis=1).reshape(parts.shape)
    difference = parts - (parts @ cumulative[:, -1])[:, None] * given
    before = np.vstack([np.zeros(f.shape[1]), np.cumsum(difference, axis=0)[:-1]])
    error, local = 0.0, np.zeros(len(parts))
    for u in _INSIDE:
        part = (u * first + u * u / 2 * (last - first)) * width
        made = (part - (part @ cumulative[:, -1])[:, None] * given) @ cumulative
        local = np.maximum(local, np.max(np.abs(made), axis=1))
        error = max(error, np.max(np.abs(before @ cumulative + made)))
    if not whole > 0:
        return shapes, 0.0, local[::2]
    return shapes, float(error / whole), np.maximum(local[::2], local[1::2])


def servedCosines(x, f, cumulative, tolerance: float, maxPoints: int):
    """Nodes of outgoing energy and the cosine distribution each of them serves.

    Parameters
    ----------
    x : numpy.ndarray
        Outgoing energies, not decreasing.
    f : numpy.ndarray
        One row per energy: the joint density in a basis of functions of the
        cosine, linear in the energy between nodes.
    cumulative : numpy.ndarray
        The integral from -1 of each function of the basis (rows) at a grid of
        cosines ending at 1 (columns).
    tolerance : float
        Largest distance between the joint cumulatives, over the whole integral.
    maxPoints : int
        Largest number of nodes.

    Returns
    -------
    tuple
        ``(x, f, shapes)``: the nodes, the joint density there and, in the same
        basis, the normalised distribution of the cosine of each node, zero for
        a node that serves no probability.

    Raises
    ------
    ValueError
        If *maxPoints* nodes do not reach the tolerance.
    """
    f = np.where((f @ cumulative[:, -1] > 0)[:, None], f, 0.0)
    if len(x) < 2:
        return x, f, f / max(float(f[0] @ cumulative[:, -1]), np.finfo(float).tiny)
    while True:
        shapes, error, local = _averages(x, f, cumulative)
        if error <= MARGIN * tolerance:
            return x, f, shapes
        cut = np.flatnonzero(local >= 0.5 * local.max())
        if len(x) + len(cut) > maxPoints:
            raise ValueError(f"the cosine tables of {maxPoints} outgoing energies do not keep the joint "
                             f"distribution within {tolerance:.1e} (it is at {error:.1e})")
        x = np.insert(x, cut + 1, (x[cut] + x[cut + 1]) / 2)
        f = np.insert(f, cut + 1, (f[cut] + f[cut + 1]) / 2, axis=0)
