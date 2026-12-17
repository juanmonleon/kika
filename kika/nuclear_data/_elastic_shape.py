r"""The angular correction of :mod:`kika.nuclear_data.elastic_adjustment`.

The parameters :math:`y_{lj}` are changes of :math:`a_l` at the energy nodes,

.. math:: \delta f(\mu, E) = \sum_l \tfrac{2l+1}{2} P_l(\mu) \sum_j y_{lj} g_j(E),

and are applied in proportion to the evaluation's own :math:`f_0(\mu, E)`:

.. math:: f = f_0\,\varphi(\delta f / \bar f) / Z, \qquad
          \varphi(u) = 1 + u \text{ while that is above the limit, exponential below it.}

:math:`\bar f` is :math:`f_0` averaged (weighted with the cross section) over each
node's hat, so inside a resonance region the correction keeps the fluctuations of
:math:`f_0`, and where :math:`f_0` is smooth it is the plain sum
:math:`f_0 + \delta f`.  :math:`\varphi > 0` keeps f positive and :math:`Z(E)` keeps
it normalised.  Where the cut of its series at order 64 takes f below zero, an
isotropic part below 1e-3 restores it; a larger cut is an error.
"""
from __future__ import annotations

from typing import List

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from kika.nuclear_data import ratio_correction as _rc
from kika.nuclear_data.model.functions import Legendre

#: Factor on :math:`f_0` below which the correction turns from linear to exponential.
LIMIT = 0.2

#: Highest order ENDF MF4 can state.
MAX_LEGENDRE = 64
_TRIM = 1e-9
#: Largest isotropic part that undoes the cut at MAX_LEGENDRE, the size of the error the cut itself makes.
_CUT = 1e-3
_N_QUADRATURE = 200


def factor(u: np.ndarray, limit: float):
    """:math:`(\\varphi(u), \\varphi'(u))`, continuous with its first derivative."""
    s = 1.0 + u
    slope = np.exp(np.minimum(s, limit) / limit - 1.0)
    return np.where(s < limit, limit * slope, s), slope


def _series(mu, max_order: int) -> np.ndarray:
    """``(n_mu, max_order)``: :math:`(2l+1)/2\\,P_l(\\mu)`, l = 1..max_order."""
    l = np.arange(1, max_order + 1)
    return legvander(np.atleast_1d(np.asarray(mu, float)), max_order)[:, 1:] * (2 * l + 1) / 2.0


class AngularShape:
    """An evaluation's elastic angular records and the correction applied to them."""

    def __init__(self, suite, view, nodes, extended, hats, max_order: int, limit: float = LIMIT):
        from kika.nuclear_data.model.enums import Interpolation

        self.nodes, self.extended = np.asarray(nodes, float), np.asarray(extended, float)
        self.max_order, self.limit = int(max_order), float(limit)
        self.records: List[object] = []
        self.parts, self.energies = [], []
        for leaf in _rc._leaves(_rc._angular_form(suite).angular):
            if leaf.interpolation != Interpolation.linlin or leaf.interpolationQualifier is not None:
                raise NotImplementedError("only a distribution lin-lin in incident energy is corrected")
            es = np.array([float(f.outerDomainValue) for f in leaf.function1ds])
            new = self.extended[(self.extended > es[0]) & (self.extended < es[-1])
                                & ~np.isin(self.extended, es)]
            rows = sorted([(x, f) for x, f in zip(es, leaf.function1ds)]
                          + [(float(x), _rc._record_at(leaf, float(x))) for x in new],
                          key=lambda r: r[0])
            start = len(self.records)
            self.records += [f for _, f in rows]
            self.energies += [x for x, _ in rows]
            self.parts.append(slice(start, len(self.records)))
        self.energies = np.array(self.energies)
        self.hats = hats(self.energies)
        inside = (self.energies > self.extended[0]) & (self.energies < self.extended[-1])
        self.active = np.flatnonzero(inside)
        held = np.clip(self.energies, self.nodes[0], self.nodes[-1])
        self.between = np.array([np.interp(held, self.nodes, row) for row in np.eye(self.nodes.size)]).T
        n = max((f.coefficients.size for f in self.records if isinstance(f, Legendre)), default=0)
        self._coefficients = np.array([np.pad(f.coefficients, (0, n - f.coefficients.size))
                                       if isinstance(f, Legendre) else np.zeros(n) for f in self.records])
        self._tables = np.array([not isinstance(f, Legendre) for f in self.records])
        self.weights = self._average_weights(view, hats)
        self.cut: List[tuple] = []

    def _average_weights(self, view, hats) -> np.ndarray:
        """``(n_nodes, n_records)``, rows summing to 1: the average over each node's hat."""
        x = np.unique(np.concatenate([self.extended, self.energies, view.xs_energies,
                                      np.linspace(self.extended[0], self.extended[-1], 2001)]))
        x = x[(x >= self.extended[0]) & (x <= self.extended[-1])]
        x = 0.5 * (x[1:] + x[:-1])
        width = np.gradient(x) if x.size > 1 else np.ones(x.size)
        i, r, v = self.locate(x)
        h = hats(x) * (view.sigma(x) * width)[:, None]
        out = np.zeros((self.energies.size, self.nodes.size))
        np.add.at(out, r, h[i] * v[:, None])
        total = out.sum(axis=0)
        if np.any(total <= 0):
            raise ValueError("the angular distribution does not cover every coefficient node")
        return (out / total).T

    def locate(self, energies):
        """``(rows, records, weights)``: the records each energy is interpolated between,
        the earlier region owning an energy two share."""
        e = np.asarray(energies, float)
        ends = [-np.inf] + [self.energies[p.stop - 1] for p in self.parts[:-1]] + [np.inf]
        rows, cols, vals = [], [], []
        for k, part in enumerate(self.parts):
            sel = np.flatnonzero((e > ends[k]) & (e <= ends[k + 1]))
            es = self.energies[part]
            q = np.clip(e[sel], es[0], es[-1])
            i = np.clip(np.searchsorted(es, q, side="right") - 1, 0, max(es.size - 2, 0))
            j = np.minimum(i + 1, es.size - 1)
            gap = es[j] - es[i]
            t = np.where(gap > 0, (q - es[i]) / np.where(gap > 0, gap, 1.0), 0.0)
            rows += [sel, sel]
            cols += [part.start + i, part.start + j]
            vals += [1.0 - t, t]
        return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)

    def values(self, mu) -> np.ndarray:
        """``(n_records, n_mu)``: the evaluation's f."""
        mu = np.atleast_1d(np.asarray(mu, float))
        n = self._coefficients.shape[1]
        out = np.zeros((self.energies.size, mu.size))
        if n:
            out = self._coefficients @ (legvander(mu, n - 1) * (2 * np.arange(n) + 1) / 2.0).T
        for i in np.flatnonzero(self._tables):
            out[i] = self.records[i].evaluate(mu)
        return out

    def reference_coefficients(self, max_order: int) -> np.ndarray:
        """``(n_nodes, max_order)``: :math:`a_1..` of :math:`\\bar f`."""
        mu, w = leggauss(_N_QUADRATURE)
        return self.weights @ (self.values(mu) * w) @ legvander(mu, max_order)[:, 1:]

    def _factor(self, y, mu):
        """``(f0, φ, φ', f̄)`` at the active records, each ``(n_active, n_mu)``."""
        f0 = self.values(mu)
        reference = self.between[self.active] @ (self.weights @ f0)
        if np.any(reference <= 0):
            raise ValueError("the evaluation's average angular distribution is not positive")
        delta = self.hats[self.active] @ y.T @ _series(mu, self.max_order).T
        phi, slope = factor(delta / reference, self.limit)
        return f0[self.active], phi, slope, reference

    def corrected(self, y, table_tolerance: float, points: int):
        """``(records, problems, inherited)`` for the parameters *y*, ``(max_order, n_nodes)``.

        *problems* are ``(E, min f)`` the correction made negative; *inherited*,
        ``(E, min f before, min f after)`` the evaluation already had negative.  ``cut``
        keeps the ``(E, isotropic part)`` added where the cut of the series needed one.
        """
        from kika.algebra import integral, refine
        from kika.nuclear_data.model.functions import XYs1d

        mu, w = leggauss(_N_QUADRATURE)
        f0, phi, _, _ = self._factor(y, mu)
        f = f0 * phi
        a = (f * w) @ legvander(mu, MAX_LEGENDRE) / (f @ w)[:, None]
        records, self.cut = list(self.records), []
        check = np.linspace(-1.0, 1.0, points)
        before = self.values(check)[self.active].min(axis=1)
        after = np.empty(self.active.size)
        series = (legvander(check, MAX_LEGENDRE) * (2 * np.arange(MAX_LEGENDRE + 1) + 1) / 2.0).T
        for k, r in enumerate(self.active):
            rec = self.records[r]
            if self._tables[r]:
                def total(q, owner, r=r, k=k):
                    g0, p, _, _ = self._factor(y, q)
                    return g0[k] * p[k]

                xs = np.asarray(rec.toEndfRegions()[0], float)
                res = refine(xs, total(xs, None), total,
                             lambda act, ch: np.abs(act - ch) / (table_tolerance * np.abs(act) + 1e-12))
                norm = float(integral(res.x, res.y, np.full(res.x.size - 1, 2)))
                records[r] = XYs1d(res.x, res.y / norm, axes=rec.axes, label=rec.label,
                                   outerDomainValue=rec.outerDomainValue)
                after[k] = float(np.min(records[r].ys))
                continue
            size = max(int(np.flatnonzero(np.abs(a[k]) > _TRIM)[-1]) + 1, rec.coefficients.size)
            c = a[k, :size].copy()
            c[0] = 1.0
            # f is positive, its series cut at MAX_LEGENDRE may not be: an isotropic part the size of the cut restores it
            low = (c @ series[:size]).min()
            mix = (1e-9 - low) / (0.5 - low)
            if before[k] >= 0.0 and 0.0 < mix < _CUT:
                c[1:] *= 1.0 - mix
                self.cut.append((float(self.energies[r]), float(mix)))
            records[r] = Legendre(c, axes=rec.axes, label=rec.label,
                                  outerDomainValue=rec.outerDomainValue)
            after[k] = (c @ series[:size]).min()
        negative = np.flatnonzero(after < 0.0)
        kept = [k for k in negative if before[k] < 0.0 and after[k] >= before[k]]
        energy = self.energies[self.active]
        problems = [(float(energy[k]), float(after[k])) for k in negative if k not in set(kept)]
        return records, problems, [(float(energy[k]), float(before[k]), float(after[k])) for k in kept]

    def write(self, suite, records) -> None:
        """Put *records* in *suite*'s elastic distribution, region by region."""
        for leaf, part in zip(_rc._leaves(_rc._angular_form(suite).angular), self.parts):
            leaf.function1ds = records[part]

    def derivative(self, y, mu) -> np.ndarray:
        """``(n_records, n_mu, max_order)``: :math:`\\partial f/\\partial(\\sum_j y_{lj} g_j)` at *y*."""
        mu = np.atleast_1d(np.asarray(mu, float))
        gl, w = leggauss(_N_QUADRATURE)
        f0, phi, slope, reference = self._factor(y, gl)
        norm = (f0 * phi) @ w
        dnorm = (f0 * slope / reference * w) @ _series(gl, self.max_order)
        f0, phi, slope, reference = self._factor(y, mu)
        n = norm[:, None, None]
        out = np.zeros((self.energies.size, mu.size, self.max_order))
        out[self.active] = ((f0 * slope / reference)[:, :, None] * _series(mu, self.max_order)[None]
                            - (f0 * phi)[:, :, None] * dnorm[:, None, :] / n) / n
        return out

    def coefficient_derivative(self, y) -> np.ndarray:
        """``(n_records, max_order, max_order)``: the same derivative of :math:`a_l`."""
        mu, w = leggauss(_N_QUADRATURE)
        return np.einsum("m,ml,rmk->rlk", w, legvander(mu, self.max_order)[:, 1:],
                         self.derivative(y, mu))
