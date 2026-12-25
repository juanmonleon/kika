"""Damage of a capture: one recoil, with the neutron's momentum and those of the photons added as vectors.

An evaluation states the mean number ``y`` of photons and their inclusive spectrum, not which
photons come together. Each capture emits ``floor(y)`` or ``ceil(y)`` of them here, drawn from that
spectrum in independent isotropic directions, so that the mean squared momentum is the
evaluation's, the one MT301 uses.

The projection on an axis of an isotropic vector of length ``p`` is uniform on ``[-p, p]``, and
projections of independent vectors add. The density ``f`` of the projection of the photons' sum is
then a convolution power, and for any function ``h`` of the length ``S`` of that sum

    <h(S)> = 2 integral_0^inf f(x) d(x h(x))/dx dx .

The neutron's momentum ``P`` is at an isotropic angle to the sum: ``h(S)`` is the damage averaged
over a squared momentum uniform on ``[(P - S)^2, (P + S)^2]``.
"""
from __future__ import annotations

from typing import Callable, List, NamedTuple, Optional, Sequence

import numpy as np

from kika.algebra import LINLIN, cumulative_integral, evaluate

from .kinematics import kineticOf

__all__ = ["MovingRecoil", "PhotonSpectrum", "cascadeDamage"]

#: Bins of the projection between 0 and its largest value.
_BINS = 2048

#: Absolute error of the damage energy per capture, in eV, where the evaluation gives photons.
CAPTURE_DAMAGE_ERROR = 1.0e-3


class PhotonSpectrum(NamedTuple):
    """Part of a capture's photons: its number at each energy of the grid, and its spectrum.

    ``rules`` are ``(photon energies, weights)`` at the incident ``energies``, mixed between them;
    a line of moving energy has ``energies`` None and its energy on the grid as ``rules``.
    """

    rate: np.ndarray
    energies: Optional[np.ndarray]
    rules: Sequence
    flat: bool = False


class MovingRecoil:
    """Mean damage of a body of rest energy ``mass`` that adds a kick ``S`` to a momentum ``P``, at an isotropic angle.

    ``damage(T)`` gives rows of values at recoil energies ``T``; ``cuts`` are the energies where a row steps or
    bends, that of the first row before the others.
    """

    def __init__(self, damage: Callable, mass: float, highest: float, cuts: Sequence[float] = (), points: int = 8000):
        top = max(float(kineticOf(highest * highest, mass)), 1.0) * 1.0001
        T = np.r_[0.0, np.geomspace(min(1e-3, 1e-6 * top), top, points)]
        sides = [side for cut in cuts for side in (cut * (1 - 4e-12), cut) if 0 < side < top]
        T = np.unique(np.r_[T, sides])
        self.square = T * (T + 2.0 * mass)
        self.edge = float(np.sqrt(cuts[0] * (cuts[0] + 2.0 * mass))) if len(cuts) else 0.0
        self.values = np.atleast_2d(damage(T))
        self.primitive = np.array([cumulative_integral(self.square, row, LINLIN) for row in self.values])

    def _integral(self, square, i):
        q, v = self.square, self.values
        step = square - q[i]
        slope = (v[:, i + 1] - v[:, i]) / (q[i + 1] - q[i])
        return self.primitive[:, i] + step * (v[:, i] + 0.5 * step * slope), v[:, i] + step * slope

    def __call__(self, P, S):
        P, S = np.broadcast_arrays(np.asarray(P, dtype=float), np.asarray(S, dtype=float))
        lo, hi = (P - S) ** 2, (P + S) ** 2
        last = len(self.square) - 2
        below, _ = self._integral(lo, np.clip(np.searchsorted(self.square, lo, side="right") - 1, 0, last))
        above, _ = self._integral(hi, np.clip(np.searchsorted(self.square, hi, side="right") - 1, 0, last))
        middle = P * P + S * S
        _, at = self._integral(middle, np.clip(np.searchsorted(self.square, middle, side="right") - 1, 0, last))
        wide = hi - lo > 1e-6 * middle
        return np.where(wide, (above - below) / np.where(wide, hi - lo, 1.0), at)


def _tail(p, w, edges):
    """Probability that the projection of one photon is over each edge (>= 0), times the photons in ``w``."""
    order = np.argsort(p, kind="stable")
    p, w = p[order], w[order]
    above = np.r_[np.cumsum(w[::-1])[::-1], 0.0]
    inverse = np.r_[np.cumsum((w / p)[::-1])[::-1], 0.0]
    i = np.searchsorted(p, edges, side="right")
    return 0.5 * (above[i] - edges * inverse[i])


def _drawn(spectra, i, E):
    """``(photon energies, photons of each)`` of the whole cascade at the grid's point ``i``, of energy ``E``."""
    p, w = [], []
    for part in spectra:
        rate = float(part.rate[i])
        if rate <= 0:
            continue
        if part.energies is None:
            p.append(part.rules[i:i + 1])
            w.append(np.array([rate]))
            continue
        nodes = part.energies
        j = int(np.clip(np.searchsorted(nodes, E, side="right") - 1, 0, len(nodes) - 1))
        k = min(j + 1, len(nodes) - 1)
        f = 0.0 if part.flat or k == j else float(np.clip((E - nodes[j]) / (nodes[k] - nodes[j]), 0.0, 1.0))
        for n, share in ((j, 1.0 - f), (k, f)):
            if share > 0:
                p.append(part.rules[n][0])
                w.append(rate * share * part.rules[n][1])
    p, w = (np.concatenate(v) if v else np.zeros(0) for v in (p, w))
    keep = (p > 0) & (w > 0)
    return p[keep], w[keep]


def _cascadeAt(spectra, recoil, i, E, P, bins=_BINS):
    from scipy.fft import dct, idct

    p, w = _drawn(spectra, i, E)
    number = float(w.sum())
    fewer = int(np.floor(number + 1e-9))
    more = max(number - fewer, 0.0)
    value = (1.0 - more) * recoil(P, 0.0) if fewer == 0 else 0.0
    most = fewer + (more > 0)
    if most == 0:
        return value
    step = most * p.max() / bins
    if recoil.edge > step:
        step = recoil.edge / np.floor(recoil.edge / step)  # the step of the damage inside a bin costs up to 4e-3
    edges = step * np.arange(bins + 1)
    # The masses on both sides of zero, as the cosine series of an even function.
    one = dct(-np.diff(_tail(p, w / number, edges)))
    kernel = np.diff(edges * recoil(P, edges), axis=1) / step
    for count, share in ((fewer, 1.0 - more), (fewer + 1, more)):
        if count and share > 0:
            value = value + share * 2.0 * kernel @ idct(one ** count)
    return np.maximum(value, 0.0)  # the cosine sums ring by about 1e-7 of the photons


def cascadeDamage(grid, P, spectra: List[PhotonSpectrum], recoil: MovingRecoil, nodes, *, absolute, relative):
    """Damage per capture, ``(rows, len(grid))``: computed at points of ``grid`` and lin-lin between them.

    A point is added wherever one of three between two others is off the line by over ``absolute + relative |value|``;
    ``nodes`` are incident energies to start from (those of the yields and the spectra).
    """
    last = len(grid) - 1
    near = np.searchsorted(grid, np.r_[nodes, np.geomspace(max(grid[0], 1e-5), grid[-1], 32)])
    steps = np.flatnonzero(np.diff(grid) <= 4 * np.spacing(grid[1:]))
    known = {}

    def at(i):
        if i not in known:
            known[i] = _cascadeAt(spectra, recoil, i, float(grid[i]), float(P[i]))
        return known[i]

    points = np.unique(np.clip(np.r_[0, last, near, near - 1, steps, steps + 1], 0, last))
    queue = list(zip(points[:-1], points[1:]))
    for i in points:
        at(i)
    while queue:
        a, b = queue.pop()
        if b - a < 2:
            continue
        inside = np.unique(np.clip(np.searchsorted(grid, grid[a] + (grid[b] - grid[a]) * np.array([0.25, 0.5, 0.75])),
                                   a + 1, b - 1))
        found = np.array([at(i) for i in inside])
        line = known[a] + (known[b] - known[a]) * ((grid[inside] - grid[a]) / (grid[b] - grid[a]))[:, None]
        if np.any(np.abs(found - line) > absolute + relative * np.abs(found)):
            cuts = [a, *inside, b]
            queue += zip(cuts[:-1], cuts[1:])
    kept = np.array(sorted(known))
    table = np.array([known[i] for i in kept])
    return np.array([evaluate(grid[kept], row, LINLIN, grid, outside="hold") for row in table.T])
