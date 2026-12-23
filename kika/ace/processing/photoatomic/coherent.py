"""The coherent form factor's table: exact integrals, and nodes where a reader needs them.

A transport code draws x² by inverting I(x²) = ∫ F² d(x²) between nodes, where it reads I
linearly in x² (OpenMC) or log-log (MCNP). F is lin-lin in x, so I bends between the
evaluation's nodes; and the mean of 1 - cos θ, which goes as the first moment of x²,
weighs the tail, where I hardly changes.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from kika.algebra import GAUSS3_FRACTIONS, GAUSS3_WEIGHTS, LINLIN, evaluate
from kika.algebra.refine import PANEL_TEST_FRACTIONS

__all__ = ["coherentNodes", "COHERENT_RTOL", "MOMENT_FLOOR"]

#: How far I, read either way, and the first moment of x² of a panel may be from the exact ones.
COHERENT_RTOL = 1.0e-3
#: A panel whose moment misses by less than this part of the moment up to it is accepted.
MOMENT_FLOOR = 1.0e-7


def _moments(x, f, lo, hi):
    """``(∫ F² d(x²), ∫ x² F² d(x²))`` of each [lo, hi] inside one interval of the table: exact, F being linear."""
    width = hi - lo
    at = lo[:, None] + width[:, None] * GAUSS3_FRACTIONS
    w = 2.0 * width[:, None] * GAUSS3_WEIGHTS * at * evaluate(x, f, LINLIN, at) ** 2
    return w.sum(axis=1), (w * at * at).sum(axis=1)


def coherentNodes(x, f) -> Tuple[np.ndarray, np.ndarray, int]:
    """``(nodes, integral, forgiven)`` of the form factor ``f`` tabulated lin-lin on ``x``.

    Parameters
    ----------
    x, f : numpy.ndarray
        The evaluation's table, increasing in ``x``, from x = 0.

    Returns
    -------
    tuple
        ``nodes``, those of ``x`` and the ones added; ``integral``, ∫ F² d(x²) from 0 to each;
        and ``forgiven``, how many panels miss their first moment of x² by more than
        ``COHERENT_RTOL`` and are accepted by ``MOMENT_FLOOR``.
    """
    nodes = np.asarray(x, dtype=float)
    while True:
        lo, hi = nodes[:-1], nodes[1:]
        q, steps = nodes ** 2, np.diff(nodes ** 2)
        mass, moment = _moments(x, f, lo, hi)
        total = np.concatenate(([0.0], np.cumsum(mass)))
        bad = np.zeros(lo.size, dtype=bool)
        for t in PANEL_TEST_FRACTIONS:
            at = q[:-1] + t * steps
            true = total[:-1] + _moments(x, f, lo, np.sqrt(at))[0]
            linear = total[:-1] + t * mass
            with np.errstate(divide="ignore", invalid="ignore"):
                power = np.log(at / q[:-1]) / np.log(q[1:] / q[:-1])
                loglog = np.where(lo > 0.0, total[:-1] * (total[1:] / total[:-1]) ** power, linear)
            for read in (linear, loglog):
                bad |= np.abs(read - true) > COHERENT_RTOL * true
        miss = np.abs(0.5 * mass * (q[:-1] + q[1:]) - moment)
        over = miss > COHERENT_RTOL * moment
        small = miss <= MOMENT_FLOOR * np.cumsum(moment)
        bad |= over & ~small
        if not bad.any():
            return nodes, total, int((over & small).sum())
        nodes = np.sort(np.concatenate((nodes, np.sqrt(0.5 * (q[:-1] + q[1:]))[bad])))
