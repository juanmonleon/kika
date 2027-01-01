"""The covariance between the averages of two evaluations.

What one of them states with the other is folded with what each interval of it puts in the averages of its own side, so that
all that a quantity moves is moved here too: the sums it is in and the averages that it weighs.
"""
from __future__ import annotations

from typing import Dict, Hashable, List, Tuple

import numpy as np

from ..groups.integrals import verified
from .intervals import PROMISE, SAMPLE, AverageCovariance, Component

__all__ = ["AveragesBetween"]


class AveragesBetween:
    """The covariances of the averages of one evaluation with those of another.

    Parameters
    ----------
    blocks : dict
        ``{(p, q): [Component, ...]}`` of a quantity *p* of the first and *q* of the second.
    one, other : AverageCovariance
        The averages of each, whose ``stated.cuts`` have the energies of the *blocks*.
    """

    def __init__(self, blocks: Dict[Tuple[Hashable, Hashable], List[Component]], one: AverageCovariance, other: AverageCovariance):
        self.blocks, self.one, self.other = blocks, one, other
        #: As in :class:`AverageCovariance`.
        self.checks: Dict[str, float] = {}
        self._factors: Dict[tuple, tuple] = {}
        self._read: set = set()

    def _pieces(self, a, b, parts):
        """``(part of a, p, part of b, q, component)`` of everything that relates two averages."""
        for left in self.one._parts(a, parts[0]):
            for right in self.other._parts(b, parts[1]):
                for (p, q), components in self.blocks.items():
                    if p in self.one.basis(left[0]) and q in self.other.basis(right[0]):
                        yield from ((left, p, right, q, c) for c in components)

    def relates(self, a, b, parts=(None, None)) -> bool:
        """Whether anything that moves one of the averages is stated with something that moves the other."""
        return any(True for _ in self._pieces(a, b, parts))

    def covariance(self, a, b, parts=(None, None)) -> Tuple[np.ndarray, np.ndarray]:
        """The covariance of the averages of *a*, of the first evaluation, with those of *b*, and the sum of what makes it up without signs.

        Parameters
        ----------
        a, b : hashable
        parts : tuple of {None, "own", "weight"}
            As in :meth:`AverageCovariance.covariance`.
        """
        groups = self.one.edges.size - 1, self.other.edges.size - 1
        out, size = np.zeros((2, *groups))
        rows, columns = (np.unique(np.linspace(0, n - 1, min(n, SAMPLE)).astype(int)) for n in groups)
        plain = np.zeros((rows.size, columns.size))
        for left, p, right, q, c in self._pieces(a, b, parts):
            first, second = self._factor(0, a, left, p, c.rows, c.relative), self._factor(1, b, right, q, c.columns, c.relative)
            out += (second[0] @ (first[0] @ c.matrix).T).T
            size += (second[1] @ (first[1] @ abs(c.matrix)).T).T
            plain += _gathered(self.one, a, left, p, rows, c.rows, c.relative) @ c.matrix @ _gathered(self.other, b, right, q, columns, c.columns, c.relative).T
            if (p, q) not in self._read:
                self._read.add((p, q))
                self._check_against_the_file(p, q)
        self._record(verified(f"covariance of {a} and {b} of two evaluations against its sum over cells", abs(out[np.ix_(rows, columns)] - plain),
                              1.0e-3 * PROMISE * size[np.ix_(rows, columns)], self.one.edges[rows]))
        return out, size

    def _factor(self, side, average, part, basis, mesh, relative):
        key = side, average, part[0], basis, mesh.tobytes(), relative
        if key not in self._factors:
            self._factors[key] = (self.one, self.other)[side]._factor(average, part, basis, mesh, relative)
        return self._factors[key]

    def _check_against_the_file(self, p, q):
        """The numbers stated of a pair, against this calculation on the energies where they are stated."""
        components = self.blocks[p, q]
        grids = [np.unique(np.concatenate(meshes)) for meshes in zip(*((c.rows, c.columns) for c in components))]
        sides = [averages._alone(grid) for averages, grid in zip((self.one, self.other), grids)]
        (first,), (second,) = sides[0]._parts(p, None), sides[1]._parts(q, None)
        averages = np.outer(sides[0].average(p).average, sides[1].average(q).average)
        there, value, size, wanted = np.isfinite(averages), *np.zeros((3, *averages.shape))
        for c in components:
            (left, left_size), (right, right_size) = sides[0]._factor(p, first, p, c.rows, c.relative), sides[1]._factor(q, second, q, c.columns, c.relative)
            value += (right @ (left @ c.matrix).T).T
            size += (right_size @ (left_size @ abs(c.matrix)).T).T
            (k, inside), (m, within) = _held(c.rows, grids[0]), _held(c.columns, grids[1])
            wanted += np.where(np.outer(inside, within), c.matrix[np.ix_(k, m)], 0.0) * (np.where(there, averages, 0.0) if c.relative else 1.0)
        self._record(verified(f"numbers stated of {p} and {q} of another evaluation", np.where(there, abs(value - wanted), 0.0), 1.0e-3 * PROMISE * size, grids[0]))

    def _record(self, found):
        for name, ratio in found.items():
            self.checks[name] = max(self.checks.get(name, 0.0), ratio)


def _held(mesh, grid):
    """The interval of *mesh* that holds each one of *grid*, and whether there is one."""
    at = np.searchsorted(mesh, grid[:-1], side="right") - 1
    inside = (at >= 0) & (grid[1:] <= mesh[-1])
    return np.where(inside, at, 0), inside


def _gathered(averages, average, part, basis, chosen, mesh, relative):
    """What every cell of some groups puts in them, added by the interval of *mesh* whose ends hold those of the cell."""
    cells, group = averages._cells(basis), averages._shares(part[0], basis)[1]
    kept = np.flatnonzero(np.isin(group, chosen))
    holds = (cells[kept][:, None] >= mesh[:-1]) & (cells[kept + 1][:, None] <= mesh[1:])
    value = averages._by_interval(average, part, basis, mesh, relative)[0][kept]
    return (group[kept][:, None] == chosen).T @ (value[:, None] * holds)
