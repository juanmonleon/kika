"""The weight that turns a cross section at 0 K into its group integrals at a temperature.

The group integral of a broadened cross section is linear in the one at 0 K::

    int_g flux(E) sigma_T(E) dE = int K_g(E) sigma_0(E) dE

    K_g(v^2) = v beta / sqrt(pi) int_g flux(u^2)/u [exp(-beta^2 (v - u)^2) - exp(-beta^2 (v + u)^2)] du

with ``beta^2 = A/kT`` and speeds ``v = sqrt(E)``. What is known of the 0 K cross section
on a grid (its derivatives with respect to resonance parameters, say) goes straight to
the groups at any temperature without broadening it first.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
from scipy.sparse import csr_matrix

from kika._constants import BOLTZMANN_CONSTANT
from kika.algebra import parabola_weights

__all__ = ["group_weights", "point_weights"]

#: Reach of the free-gas kernel in thermal speeds: what lies beyond is below 1e-16 of the whole.
REACH = 6.0
#: Longest piece of the group integral, in thermal speeds, and largest ratio of its ends.
_CELL, _RATIO = 1.0, 1.6
#: Longest piece of a panel over which the weight of a group is integrated, in thermal speeds.
_PIECE = 0.5
_INNER = np.polynomial.legendre.leggauss(8)
_OUTER = np.polynomial.legendre.leggauss(4)
#: Panel pieces summed at once, and speeds at which the kernel is worked out at once.
_BLOCK, _SPEEDS = 20_000, 4_000


def _split(cuts, longest, ratio):
    """Points between the increasing *cuts* so that no piece is longer than *longest* nor its ends in a larger *ratio*."""
    # Up to here the ratio is the shorter piece and from here the length, so that no interval needs both.
    turn = longest / (ratio - 1)
    kept = np.arange(len(cuts) - 1)
    if cuts[0] < turn < cuts[-1] and turn not in cuts:
        at = np.searchsorted(cuts, turn)
        cuts, kept = np.insert(cuts, at, turn), np.insert(kept, at, at - 1)
    low, high = cuts[:-1], cuts[1:]
    with np.errstate(divide="ignore"):
        by_ratio = np.where(low > 0, np.log(high / np.where(low > 0, low, 1.)) / np.log(ratio), 1.)
    pieces = np.maximum(np.ceil(np.maximum((high - low) / longest, by_ratio) - 1e-9), 1).astype(int)
    owner = np.repeat(np.arange(len(low)), pieces)
    part = np.arange(len(owner)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    share = part / pieces[owner]
    # Even in the logarithm where the ratio decides, even in the abscissa elsewhere.
    logarithmic = (low[owner] > 0) & (by_ratio[owner] > (high - low)[owner] / longest)
    base = np.where(low[owner] > 0, low[owner], 1.)
    points = np.where(logarithmic, base * (high[owner] / base) ** share, low[owner] + share * (high - low)[owner])
    points[part == 0] = low
    return np.append(points, cuts[-1]), kept[owner]


def _gauss(ends, rule):
    nodes, weights = rule
    half = 0.5 * np.diff(ends)[:, None]
    return ends[:-1, None] + half * (nodes + 1), half * weights


def group_weights(grid, edges, flux: Callable, *, temperature: float, atomic_weight_ratio: float, marks=(),
                  continued: bool = False, workers: int = 1):
    """The matrix that takes a 0 K function on *grid* to its group integrals at a temperature.

    On every panel of the grid the function is read as the parabola through its ends and its
    midpoint; outside the grid it is zero, or below it what *continued* says.

    Parameters
    ----------
    grid : array_like
        Energies in eV, increasing.
    edges : array_like
        The groups, in eV, increasing.
    flux : callable
        The weighting flux, a function of an array of energies. With one more axis in what it returns, one flux per
        column: the rows of the matrix are then the groups of the first, those of the second, and so on.
    temperature : float
        In K. Zero is no broadening.
    atomic_weight_ratio : float
        Mass of the target over that of the neutron.
    marks : array_like
        Energies where the flux is not smooth.
    continued : bool
        The function goes on below the grid as ``c0 + c1 / sqrt(E)`` through its first two energies,
        which only the broadening sees.
    workers : int
        Threads; the result does not depend on them.

    Returns
    -------
    energies : numpy.ndarray
        The grid with the midpoints of its panels.
    weights : scipy.sparse.csr_matrix
        ``weights[group, energy]``: times the function at ``energies``, the integral of flux
        times broadened function over each group.
    """
    grid, edges = np.asarray(grid, dtype=float), np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not (np.all(np.diff(edges) > 0) and edges[0] >= 0):
        raise ValueError("the groups are an increasing array of at least two energies, none negative")
    if not temperature >= 0:
        raise ValueError(f"the temperature is {temperature!r} K")
    groups = len(edges) - 1
    marks = np.asarray(marks, dtype=float)
    inside = np.sqrt(np.unique(np.r_[edges, marks[(marks > edges[0]) & (marks < edges[-1])]]))
    beta = np.sqrt(atomic_weight_ratio / (1e6 * BOLTZMANN_CONSTANT * temperature)) if temperature else 0.
    longest = _CELL / beta if temperature else np.inf
    cells, _ = _split(inside, longest, _RATIO)
    u, du = _gauss(cells, _INNER)
    values = flux(u * u)
    several = values.shape[2:]
    du = (du[..., None] if several else du) * values
    rows = groups * (several[0] if several else 1)
    group_of = np.searchsorted(edges, .5 * (cells[:-1] ** 2 + cells[1:] ** 2), side="right") - 1
    if temperature:
        return _broadened(grid, u, du, cells[:-1], cells[1:], group_of, groups, beta, continued, workers, rows)

    def row_and_value(points):
        row = np.searchsorted(edges, points, side="right") - 1
        point = np.flatnonzero((row >= 0) & (row < groups))
        return _by_flux(row[point], point, flux(points[point]), groups)

    speeds = np.sqrt(grid)
    cuts = np.unique(np.r_[speeds, inside[(inside > speeds[0]) & (inside < speeds[-1])]])
    ends, owner = _split(cuts, np.inf, 1.1)
    panel = np.searchsorted(speeds, cuts[:-1], side="right")[owner] - 1
    near = np.flatnonzero((ends[1:] > cells[0]) & (ends[:-1] < cells[-1]))
    return _over_panels(grid, ends, panel, near, lambda v, points: row_and_value(points), rows, workers)


def point_weights(grid, energies, *, temperature: float, atomic_weight_ratio: float, continued: bool = False,
                  workers: int = 1):
    """As :func:`group_weights`, for the broadened function at some energies.

    Parameters
    ----------
    grid, temperature, atomic_weight_ratio, continued, workers
        As there; the temperature is above zero.
    energies : array_like
        In eV, positive, in any order.

    Returns
    -------
    nodes : numpy.ndarray
        The grid with the midpoints of its panels.
    weights : scipy.sparse.csr_matrix
        ``weights[energy, node]``.
    """
    grid, energies = np.asarray(grid, dtype=float), np.asarray(energies, dtype=float)
    if energies.ndim != 1 or not np.all(energies > 0):
        raise ValueError("the energies are a one-dimensional array of positive numbers")
    if not temperature > 0:
        raise ValueError(f"the temperature is {temperature!r} K")
    order = np.argsort(energies, kind="stable")
    u = np.sqrt(energies[order])
    beta = np.sqrt(atomic_weight_ratio / (1e6 * BOLTZMANN_CONSTANT * temperature))
    return _broadened(grid, u[:, None], .5 / u[:, None], u, u, order, len(u), beta, continued, workers)


def _by_flux(row, point, value, groups):
    """What one flux adds, or each of several: the rows of the second go after those of the first."""
    if value.ndim == 1:
        return row, point, value
    count = value.shape[1]
    return (row + groups * np.arange(count)[:, None]).ravel(), np.tile(point, count), value.T.ravel()


def _broadened(grid, u, du, starts, stops, row_of, groups, beta, continued, workers, rows=None):
    """The weights of the integrals over the speeds *u*, by cells in increasing order, of a broadened function."""
    rows = groups if rows is None else rows
    ends, panel = _split(np.sqrt(grid), _PIECE / beta, _RATIO)
    reach = REACH / beta
    near = np.flatnonzero((ends[1:] > starts[0] - reach) & (ends[:-1] < stops[-1] + reach))

    def kernel(v, points):
        return _kernel_by_parts(v, u, du, starts, stops, row_of, beta, reach, groups)
    energies, weights = _over_panels(grid, ends, panel, near, kernel, rows, workers)
    if continued and starts[0] - reach < ends[0]:
        weights = weights + _below(grid, kernel, rows, beta)
    return energies, weights


def _below(grid, kernel, rows, beta):
    """What the first two energies of the grid carry for ``c0 + c1 / v`` through them, from zero speed to the grid."""
    first, second = np.sqrt(grid[:2])
    ends, _ = _split(np.array([0., first]), _PIECE / beta, _RATIO)
    v, dv = (a.ravel() for a in _gauss(ends, _OUTER))
    row, point, value = kernel(v, v * v)
    value = value * 2 * (v * dv)[point]
    share = (1 / v[point] - 1 / first) / (1 / second - 1 / first)
    at = np.repeat([0, 2], len(row))
    return csr_matrix((np.r_[value * (1 - share), value * share], (np.r_[row, row], at)), shape=(rows, 2 * len(grid) - 1))


def _over_panels(grid, ends, panel, near, kernel, groups, workers):
    def part(piece):
        half = .5 * (ends[piece + 1] - ends[piece])[:, None]
        v = ends[piece, None] + half * (_OUTER[0] + 1)
        dv = half * _OUTER[1]
        low, high = grid[panel[piece], None], grid[panel[piece] + 1, None]
        points, measure = np.clip(v * v, low, high), 2 * v * dv
        at = np.broadcast_to(panel[piece, None], v.shape)
        row, point, value = kernel(v.ravel(), points.ravel())
        return parabola_weights(grid, at.ravel()[point], points.ravel()[point],
                                value * measure.ravel()[point], row, groups)

    energies, weights = parabola_weights(grid, [], [], [], [], groups)
    with ThreadPoolExecutor(max(workers, 1)) as pool:
        for _, block in pool.map(part, (near[start:start + _BLOCK] for start in range(0, len(near), _BLOCK))):
            weights = weights + block
    return energies, weights


def _kernel_by_parts(v, *args):
    """:func:`_kernel` a stretch of speeds at a time, which bounds its working arrays."""
    starts = range(0, len(v), _SPEEDS)
    rows, points, values = zip(*(_kernel(v[s:s + _SPEEDS], *args) for s in starts))
    return np.concatenate(rows), np.concatenate([p + s for p, s in zip(points, starts)]), np.concatenate(values)


def _kernel(v, u, du, starts, stops, row_of, beta, reach, groups):
    """``(row, point, K(v))`` for the cells within reach of every speed."""
    first = np.searchsorted(stops, v - reach, side="right")
    last = np.searchsorted(starts, v + reach, side="left")
    count = np.maximum(last - first, 0)
    point = np.repeat(np.arange(len(v)), count)
    cell = np.arange(len(point)) - np.repeat(np.cumsum(count) - count, count) + first[point]
    at, speed = u[cell], v[point, None]
    # The difference of the two gaussians, without cancellation at low speed.
    inner = np.exp(-(beta * (speed - at)) ** 2) * -np.expm1(-4 * beta * beta * speed * at)
    if du.ndim == 3:
        value = (beta / np.sqrt(np.pi)) * v[point, None] * np.einsum("ij,ijk->ik", inner / at, du[cell])
        # The cells of a group go together, and the energies are fewer than the cells within reach of them.
        row = row_of[cell]
        first = np.flatnonzero(np.r_[True, (np.diff(row) != 0) | (np.diff(point) != 0)][:row.size])
        return _by_flux(row[first], point[first], np.add.reduceat(value, first) if first.size else value, groups)
    value = (beta / np.sqrt(np.pi)) * v[point] * np.einsum("ij,ij->i", inner, du[cell] / at)
    return row_of[cell], point, value
