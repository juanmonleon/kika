"""Legendre coefficients of what a reaction emits, averaged over the incident groups.

The coefficients of a distribution of the cosine, ``f = sum (2l+1)/2 a_l P_l``,
are read between incident energies as the file reads ``f``, so in the frame of
the file every group is a sum over its nodes. In the laboratory the change of
frame depends on the incident energy and is done at each one, before the
average.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from ...algebra import HISTOGRAM, LINLIN, evaluate, interpolation_integrals, smooth_integrals
from .integrals import CLOSURE, PROMISE, GroupIntegrals, ReactionRate, verified

__all__ = ["CosineTable", "Cosines", "LegendreIntegrals", "TwoBody", "legendre_groups"]

#: Cosines near -1, where the change of frame of equal masses is not smooth.
_GRADED = np.r_[-1.0, -1.0 + 2.0 * 0.25 ** np.arange(17.0)[::-1]]


@dataclass(frozen=True)
class LegendreIntegrals(GroupIntegrals):
    """The integral of the reaction rate times each Legendre coefficient; ``average`` is the coefficient.

    Attributes
    ----------
    orders : numpy.ndarray
        The order of each column.
    frame : str
        ``"lab"`` or ``"centerOfMass"``: where the cosine is measured.
    """

    orders: np.ndarray = None
    frame: str = ""


@dataclass
class CosineTable:
    """A density in the cosine; the ends of a table that stops short of -1 or 1 are held."""

    mu: np.ndarray
    f: np.ndarray
    laws: object = LINLIN


@dataclass
class Cosines:
    """Distributions of the cosine at some incident energies.

    ``regions`` holds ``(law, energies, nodes)``: ``law`` is 1, 2 or 3, and a node is a
    :class:`CosineTable` or the coefficients ``a_0, a_1, ...``.
    """

    regions: List[Tuple[int, np.ndarray, List[Union[CosineTable, np.ndarray]]]]
    frame: str


@dataclass(frozen=True)
class TwoBody:
    """The masses and the energy of a reaction with two products, in units of one mass and eV.

    Parameters
    ----------
    projectile, target, product : float
        Their masses; the residual has what is left. A photon as projectile has mass 0.
    q : float
        The energy released, minus that of the level.
    unit : float
        The rest energy of the unit of mass, in eV. Only a photon as projectile needs it.

    Raises
    ------
    ValueError
        If the projectile has neither mass nor *unit*.
    """

    projectile: float
    target: float
    product: float
    q: float = 0.0
    unit: float = np.nan

    def __post_init__(self):
        if self.projectile == 0 and not self.unit > 0:
            raise ValueError("a projectile without mass needs the rest energy of the unit of mass")

    def _at_rest(self, factor):
        """The photon energy at which *factor* times the square of the speed of the centre of mass is that of the product."""
        rest = self.target * self.unit
        return -2.0 * rest * self.q / (rest + np.sqrt(rest * rest + 2.0 * rest * self.q * (1.0 + factor)))

    @property
    def constant(self) -> bool:
        """Whether the ratio of the speeds is the same at every energy."""
        return self.projectile > 0 and self.threshold == 0

    @property
    def threshold(self) -> float:
        """The incident energy, in eV, at which the products are left at rest in the centre of mass."""
        if self.projectile == 0:
            return self._at_rest(0.0)
        return -self.q * (self.projectile + self.target) / self.target

    @property
    def _ratio(self):
        residual = self.projectile + self.target - self.product
        return self.projectile * self.product / (self.target * residual)

    def slowness(self, energies) -> np.ndarray:
        """The speed of the product in the centre of mass over that of the centre of mass."""
        e, start = np.asarray(energies, dtype=float), self.threshold
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.projectile == 0:
                # The momentum of the photon moves the centre of mass: v = E / (M c).
                left = (e - start) * (2.0 * self.target * self.unit - start - e)
                return np.sqrt(np.maximum(left, 0.0) * (self.target - self.product) / self.product) / e
            return np.sqrt(np.maximum(1.0 - start / e, 0.0) / self._ratio)

    @property
    def equal(self) -> float:
        """The incident energy, in eV, at which both speeds are the same (``nan`` if there is none)."""
        if self.projectile == 0:
            at = self._at_rest(self.product / (self.target - self.product))
        else:
            at = self.threshold / (1.0 - self._ratio) if self._ratio != 1 else 0.0
        return at if at > 0 else np.nan


def legendre_groups(rate: ReactionRate, cosines: Cosines, orders: Sequence[int], to_lab: TwoBody = None) -> LegendreIntegrals:
    """The average of Legendre coefficients over the reaction rate of every group.

    Parameters
    ----------
    rate : ReactionRate
        The cross section and the weight. A weight that depends on the order
        takes one call per order.
    cosines : Cosines
        The distributions.
    orders : sequence of int
        The orders wanted.
    to_lab : TwoBody, optional
        The kinematics with which distributions in the centre of mass are taken
        to the laboratory. Without it they stay in their frame.

    Returns
    -------
    LegendreIntegrals

    Raises
    ------
    ArithmeticError
        If order zero does not add up to the reaction rate.
    ValueError
        If a product without mass is to be taken to the laboratory.
    """
    orders = np.asarray(orders, dtype=int)
    every = np.unique(np.r_[0, orders])
    convert = to_lab is not None and cosines.frame != "lab"
    if convert and not to_lab.product > 0:
        raise ValueError("the change of frame of a product without mass is not supported")
    integral, error = np.zeros((2, rate.edges.size - 1, every.size))
    covered = np.zeros(rate.edges.size - 1)
    for law, e, nodes in cosines.regions:
        e = np.asarray(e, dtype=float)
        covered += rate.between((), e[0], e[-1])
        if convert and not to_lab.constant:
            values, errors = _converted(rate, law, e, nodes, every, to_lab)
        else:
            constant = float(to_lab.slowness(1.0)) if convert else None
            values = interpolation_integrals(rate.times(), e, law, rate.edges) @ _coefficients(nodes, every, constant)
            errors = 1e-11 * np.abs(values)
        integral += values
        error += errors
    size = covered if rate.positive else rate.times().integrals(rate.edges)[1]
    checks = verified("order zero against the reaction rate", np.abs(integral[:, 0] - covered), CLOSURE * size, rate.edges)
    if rate.positive:
        checks |= verified("coefficients between -1 and 1", np.maximum(np.abs(integral) - covered[:, None], 0.0),
                           2 * PROMISE * covered[:, None], rate.edges)
    keep = np.searchsorted(every, orders)
    out = rate.result(integral[:, keep], np.repeat(size[:, None], orders.size, axis=1), error[:, keep],
                      rate.times().integrals(rate.edges)[0], covered)
    out.checks.update(checks)
    return LegendreIntegrals(**{k: getattr(out, k) for k in out.__dataclass_fields__}, orders=orders,
                             frame="lab" if convert else cosines.frame)


def _coefficients(nodes, orders, slowness=None):
    """The coefficients at every node, in the laboratory when the constant *slowness* is given."""
    out = np.zeros((len(nodes), orders.size))
    for row, node in zip(out, nodes):
        if slowness is not None or isinstance(node, CosineTable):
            mu, w = _quadrature((node,), orders[-1])
            row[:] = w[0] @ legvander(mu if slowness is None else _lab_cosine(mu, slowness), orders[-1])[:, orders]
        else:
            a = np.asarray(node, dtype=float)
            some = orders < a.size
            row[some] = a[orders[some]] / a[0]
    return out


def _converted(rate, law, e, nodes, orders, kinematics):
    wide = np.flatnonzero(np.diff(e) > 0)
    known = {}

    def function(k, start, past):
        x = start[:, None] + past
        i = np.searchsorted(e, start, side="right") - 1
        speed = kinematics.slowness(x)
        out = np.empty(x.shape + (orders.size,))
        for j in np.unique(i):
            if j not in known:
                known[j] = _quadrature((nodes[j], nodes[j + 1]), orders[-1])
            mu, (low, high) = known[j]
            here = i == j
            if law == HISTOGRAM:
                t = np.zeros(x[here].shape)
            elif law == LINLIN:
                t = ((start[here] - e[j])[:, None] + past[here]) / (e[j + 1] - e[j])
            else:
                t = np.log(x[here] / e[j]) / np.log(e[j + 1] / e[j])
            w = low + t[..., None] * (high - low)
            for q in range(0, mu.size, 256):
                part = slice(q, q + 256)
                P = legvander(_lab_cosine(mu[part], speed[here][..., None]), orders[-1])[..., orders]
                add = np.einsum("epq,epql->epl", w[..., part], P)
                out[here] = add if q == 0 else out[here] + add
        return out

    cuts = np.unique(np.r_[e[wide], e[-1], [c for c in (kinematics.threshold, kinematics.equal) if e[0] < c < e[-1]]])
    return smooth_integrals(rate.times(), cuts, function, orders.size, rate.edges, bounded=True)


def _quadrature(nodes, order):
    """Cosines, and for every node the weights with which it integrates a function of them."""
    degree = max([1] + [len(n) - 1 for n in nodes if not isinstance(n, CosineTable)])
    x, w = leggauss((degree + order) // 2 + 10)
    ends = np.unique(np.concatenate([_GRADED] + [np.clip(n.mu, -1, 1) for n in nodes if isinstance(n, CosineTable)]))
    half = 0.5 * np.diff(ends)[:, None]
    mu, w = (ends[:-1, None] + half * (x + 1.0)).ravel(), (half * w).ravel()
    out = []
    for n in nodes:
        if isinstance(n, CosineTable):
            f = evaluate(n.mu, n.f, n.laws, mu, outside="hold")
        else:
            a = np.asarray(n, dtype=float)
            f = np.polynomial.legendre.legval(mu, a * (np.arange(a.size) + 0.5))
        out.append(f * w / np.dot(f, w))
    return mu, np.array(out)


def _lab_cosine(mu, slowness):
    s = np.asarray(slowness, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (1.0 + s * mu) / np.sqrt((1.0 - s) ** 2 + 2.0 * s * (1.0 + mu))
    return np.clip(np.where(np.isfinite(out), out, np.where(np.isinf(s), mu, 0.0)), -1.0, 1.0)
