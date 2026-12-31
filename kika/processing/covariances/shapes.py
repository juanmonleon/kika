"""A family of functions of the energy as a few functions times a few shapes.

The probabilities of the outgoing groups of a spectrum change with the incident energy all together, so that some tens or
hundreds of functions are combinations of a few. An integral of each of those few gives the integrals of all.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ...algebra import refine

__all__ = ["Shapes", "shapes_of"]

#: Of a probability, between two energies of the table.
CHORD = 1.0e-6
#: Of a probability, that of leaving shapes out.
LEFT_OUT = 1.0e-8


@dataclass(frozen=True)
class Shapes:
    """``values @ shapes`` at every energy, linear between them.

    Attributes
    ----------
    energies : ndarray
        In eV.
    values : ndarray
        A column per shape. Those from *low* on are zero below the energy that was asked for.
    shapes : ndarray
        A row per shape.
    low : int
        How many shapes there are below that energy.
    """

    energies: np.ndarray
    values: np.ndarray
    shapes: np.ndarray
    low: int


def shapes_of(function: Callable, start, below: float = 0.0) -> Shapes:
    """The functions that ``function(energies)`` has in its columns, from a table refined until its chords are good to :data:`CHORD`.

    Parameters
    ----------
    function : callable
        A row per energy.
    start : array_like
        The first energies of the table, in eV, increasing.
    below : float
        An energy, in eV, below which as few shapes as possible are wanted.
    """
    start = np.unique(np.r_[start, [e for e in (below,) if start[0] < e < start[-1]]])
    found = refine(start, function(start), lambda x, _: function(x), lambda actual, chord: abs(actual - chord) / CHORD,
                   log_x=np.ones(start.size - 1, dtype=bool), min_width_ulps=1024, unresolvable="accept")
    under = found.x <= below
    first = _directions(found.y[under]) if under.any() else np.empty((0, found.y.shape[1]))
    rest = found.y - (found.y @ first.T) @ first
    rest[under] = 0.0
    shapes = np.vstack([first, _directions(rest)])
    return Shapes(found.x, np.where(under[:, None] & (np.arange(len(shapes)) >= len(first)), 0.0, found.y @ shapes.T), shapes, len(first))


def _directions(table) -> np.ndarray:
    """Orthonormal rows, as few as leave no more than :data:`LEFT_OUT` of any entry of a table out."""
    _, size, rows = np.linalg.svd(table, full_matrices=False)
    left = table.copy()
    for k in range(size.size + 1):
        if not left.size or abs(left).max() <= LEFT_OUT:
            return rows[:k]
        left -= np.outer(left @ rows[k], rows[k]) if k < size.size else 0.0
    return rows
