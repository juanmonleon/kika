r"""Adjust an evaluation's elastic channel to a differential measurement (Bayesian update).

The evaluation is the prior, with the covariance it states; the measurement is the
data, with its own; the forward operator (:mod:`kika.nuclear_data.forward`) links
the two.  The result is a corrected evaluation and the covariance of that
correction: a posterior, not a fit to the data alone.

**Parameters.**  Two corrections, both linear in their parameters:

* the cross section, relative: :math:`\sigma(E) = \sigma_0(E)\,(1 + \sum_k x_k h_k(E))`;
* every Legendre coefficient up to ``max_order``, absolute, in the ENDF convention
  :math:`f = \sum_l \tfrac{2l+1}{2} a_l P_l`:
  :math:`a_l(E) = a_{l,0}(E) + \sum_j y_{lj} g_j(E)`.

:math:`h_k` and :math:`g_j` are hat functions on two node grids; a correction is
zero one node spacing past either end of its grid.  The coefficients are absolute
because a relative covariance of a coefficient that crosses zero is undefined
(ENDF MF34 states relative ones; they are converted with the evaluation's own
coefficients).

**Prior.**  The evaluation's MF33 for MT2 (relative, with the part an ENDF file
states as a sum of other reactions, NC LTY=0, resolved here) and its MF34 for MT2,
both read at the nodes, plus a *model-defect* term: a Gaussian process per
quantity, squared-exponential in :math:`\ln E` for the cross section and in
:math:`E` for the coefficients, independent between orders and scaled for each
order by the evaluation's own rms coefficient (an order the evaluation does not use
stays as it is).  Without it an
evaluation's broad groups would forbid the data from moving anything inside a
group.  Its amplitudes and lengths are chosen by the marginal likelihood of the
data.  A prior that is not positive semi-definite has its negative eigenvalues set
to zero, and the report says how much that took away.

**Data.**  A table of laboratory differential cross sections (energies × angles),
independent statistical uncertainties, and optional fully correlated systematic
components (a normalisation, the efficiency of one detector across energies).

**Solution.**  :func:`kika.algebra.linear_update`, iterated as Gauss-Newton,
because :math:`\sigma f` is bilinear in the two corrections.  The sensitivities
are exact for the model as written: the fold of each reading is a sum over its
nodes, and the corrections are linear between their nodes.

**Not included.**  Correlations between the corrected range and the energies
outside it: outside the node grids the evaluation and its covariance are kept as
they are.  And the dependence of the data on the evaluation, when the experiment
was corrected with a simulation that used it.

Energies are in eV, cross sections in b, differential cross sections in b/sr.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kika.nuclear_data import ratio_correction as _rc
from kika.nuclear_data.forward import (
    ElasticView, ForwardSetup, _all_nodes, _detector_cosines, forward_dcs,
)

__all__ = [
    "ElasticPrior",
    "ModelDefect",
    "ElasticAdjustment",
    "elastic_prior",
    "adjust_elastic",
]

ELASTIC_MT = 2


# =============================================================================
# The prior the evaluation states
# =============================================================================

@dataclass
class ElasticPrior:
    """The covariance an evaluation states for its elastic channel, on its own groups.

    Built by :func:`elastic_prior` from a decoded covariance suite, or by hand.

    Attributes
    ----------
    sigma_edges : numpy.ndarray
        Group boundaries of the cross-section covariance [eV]; empty for none.
    sigma_relative : numpy.ndarray
        Relative covariance of the group cross sections, ``(G, G)``.
    legendre_orders : list of int
        The Legendre orders the angular covariance covers, ascending, from 1.
    legendre_edges : numpy.ndarray
        Group boundaries of the angular covariance [eV], shared by every order;
        empty for none.
    legendre_relative : numpy.ndarray
        Relative covariance of the group Legendre coefficients,
        ``(L * G_a, L * G_a)``, order-major (all groups of the first order first).
    notes : list of str
        How each part was obtained (stated, resolved from a sum, absent).
    """

    sigma_edges: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sigma_relative: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    legendre_orders: List[int] = field(default_factory=list)
    legendre_edges: np.ndarray = field(default_factory=lambda: np.zeros(0))
    legendre_relative: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    notes: List[str] = field(default_factory=list)


def _section_mt(link) -> Optional[int]:
    from kika.sampling.model_blocks import _endf_mfmt

    mfmt = _endf_mfmt(link)
    return None if mfmt is None else int(mfmt[1])


def _group_means(suite, mt: int, edges: np.ndarray) -> np.ndarray:
    """Flat-weighted group averages of MT ``mt``'s pointwise cross section [b].

    A sum (MT1, MT4, ...) is the sum of its leaf reactions: its own MF3 is only the
    background inside a resonance region.
    """
    from kika.cov.group_arithmetic import bin_average_xs
    from kika.sampling.cross_section_sums import sumLeaves

    exclusive = [int(r.ENDF_MT) for r in suite.reactions if getattr(r, "ENDF_MT", None)]
    if mt not in exclusive:
        sums = [int(r.ENDF_MT) for r in getattr(suite, "sums", []) or []
                if getattr(r, "ENDF_MT", None)]
        leaves = sumLeaves(exclusive + sums, sums=sums, claims=[mt]).get(mt, ())
        if not leaves:
            return np.zeros(edges.size - 1)
        return np.sum([_group_means(suite, int(m), edges) for m in leaves], axis=0)
    reaction = suite.reactions[mt]
    labels = list(reaction.crossSection.keys())
    label = "recon" if "recon" in labels else "eval"
    x, y, pairs = reaction.crossSection[label].toEndfRegions()
    if {int(c) for _, c in pairs} - {2}:
        raise NotImplementedError(f"MT{mt} cross section is not lin-lin")
    return np.asarray(bin_average_xs(np.asarray(x, float), np.asarray(y, float), edges), float)


def _mt2_sum_statement(covariances):
    """``(summands, domain)`` of the MT2 self-covariance's NC sum, or ``None``."""
    from kika._covariance_forms import local_sections
    from kika.sampling.model_blocks import _is_endf_mf

    for section in local_sections(covariances):
        row, col = section.rowData, section.columnData or section.rowData
        if not (_is_endf_mf(row, 33) and _section_mt(row) == ELASTIC_MT
                and _section_mt(col) == ELASTIC_MT):
            continue
        form = section.form
        components = getattr(form, "components", None) or [form]
        for c in components:
            summands = getattr(c, "summands", None)
            if summands is not None:
                terms = [(int(str(s.ENDF_MFMT).split(",")[1]), float(s.coefficient))
                         for s in summands]
                return terms, (float(c.domainMin or 0.0), float(c.domainMax or np.inf))
    return None


def elastic_prior(covariances, suite, *, orders: Optional[Sequence[int]] = None) -> ElasticPrior:
    """The MT2 covariances an evaluation states, as an :class:`ElasticPrior`.

    The cross-section part is MF33's MT2 self-covariance.  Where the file states
    MT2 as a sum of other reactions (NC LTY=0, such as MT1 minus the partials), the
    sum is resolved with the stated covariances of its terms, in absolute units with
    the group averages of the evaluation's own cross sections, and added to the
    explicit (NI) part.  The angular part is MF34's MT2, relative, for *orders*.

    Parameters
    ----------
    covariances : CovarianceSuite
        The decoded covariance suite of the evaluation
        (:func:`kika.endf.model_adapter.decodeCovarianceSuite`).
    suite : ReactionSuite
        The evaluation, with the pointwise cross sections the sum's terms need
        (``'recon'`` where it has them).
    orders : sequence of int, optional
        Legendre orders to read; None reads every order from 1 the file states.

    Returns
    -------
    ElasticPrior
        Empty parts where the file states nothing; ``notes`` says which.
    """
    from kika.sampling import model_blocks as mb

    notes: List[str] = []
    prior = ElasticPrior(notes=notes)

    idx = mb.cross_section_covariance_index(covariances, relative=True)
    blocks = mb.cross_section_covariance_blocks(covariances, relative=True)
    if blocks:
        (key, joint), = blocks
        info = idx[key]
        pairs, stride = info["pairs"], info["stride"]
        edges = np.asarray(next(iter(info["grids"].values())), float)
        means = np.concatenate([_group_means(suite, int(mt), edges) for _za, mt in pairs])
        absolute = joint * np.outer(means, means)
        mts = [int(mt) for _za, mt in pairs]
        g = edges.size - 1
        cov2 = np.zeros((g, g))
        if ELASTIC_MT in mts:
            k = mts.index(ELASTIC_MT)
            cov2 += absolute[k * stride:k * stride + g, k * stride:k * stride + g]
            notes.append("MF33 MT2: the explicit (NI) part as stated")
        statement = _mt2_sum_statement(covariances)
        if statement is not None:
            terms, (lo, hi) = statement
            inside = (edges[:-1] >= lo * (1 - 1e-9)) & (edges[1:] <= hi * (1 + 1e-9))
            t = np.zeros((g, joint.shape[0]))
            missing = []
            for mt, coefficient in terms:
                if mt not in mts:
                    missing.append(mt)
                    continue
                k = mts.index(mt)
                t[np.arange(g), k * stride + np.arange(g)] = coefficient * inside
            cov2 += t @ absolute @ t.T
            notes.append(f"MF33 MT2: the sum over {lo:.6g}-{hi:.6g} eV resolved from "
                         f"MT {', '.join(str(m) for m, _ in terms)}"
                         + (f"; MT {missing} state no covariance and count as exact"
                            if missing else ""))
        m2 = _group_means(suite, ELASTIC_MT, edges)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = cov2 / np.outer(m2, m2)
        rel[~np.isfinite(rel)] = 0.0
        prior.sigma_edges, prior.sigma_relative = edges, 0.5 * (rel + rel.T)
    else:
        notes.append("MF33: no relative covariance stated")

    wanted = list(orders) if orders is not None else list(range(1, 65))
    lblocks = mb.legendre_covariance_blocks(covariances, mt=[ELASTIC_MT], orders=wanted,
                                            relative=True)
    if lblocks:
        (key, joint), = lblocks
        info = mb.legendre_covariance_index(covariances, mt=[ELASTIC_MT], orders=wanted,
                                            relative=True)[key]
        grids = list(info["grids"].values())
        if any(not np.array_equal(grids[0], gr) for gr in grids[1:]):
            raise NotImplementedError("MF34 orders on different energy grids")
        widths = set(info["widths"].values())
        if widths != {info["stride"]}:
            raise NotImplementedError("MF34 orders with padded grids")
        if info["frames"]:
            raise NotImplementedError(f"MF34 in a frame other than MF4's: {info['frames']}")
        prior.legendre_orders = [int(t[2]) for t in info["triplets"]]
        prior.legendre_edges = np.asarray(grids[0], float)
        prior.legendre_relative = 0.5 * (joint + joint.T)
        notes.append(f"MF34 MT2: orders {prior.legendre_orders[0]}-{prior.legendre_orders[-1]}"
                     f" on {prior.legendre_edges.size - 1} groups, relative")
    else:
        notes.append("MF34 MT2: no relative covariance stated")
    return prior


# =============================================================================
# Hats, nodes, readings
# =============================================================================

def _extended(nodes: np.ndarray) -> np.ndarray:
    """The nodes with one zero node a spacing past each end."""
    if nodes.size == 1:
        raise ValueError("a node grid needs at least two nodes")
    return np.concatenate(([2 * nodes[0] - nodes[1]], nodes, [2 * nodes[-1] - nodes[-2]]))


def _hat_terms(nodes: np.ndarray, energies: np.ndarray):
    """``(rows, cols, values)``: the two hats that are non-zero at each energy."""
    ext = _extended(nodes)
    e = np.asarray(energies, float)
    k = np.clip(np.searchsorted(ext, e, side="right") - 1, 0, ext.size - 2)
    t = (e - ext[k]) / (ext[k + 1] - ext[k])
    inside = (e >= ext[0]) & (e <= ext[-1])
    rows = np.concatenate([np.arange(e.size), np.arange(e.size)])
    cols = np.concatenate([k - 1, k])                  # node index in ``nodes``
    vals = np.concatenate([(1 - t) * inside, t * inside])
    ok = (cols >= 0) & (cols < nodes.size) & (vals != 0)
    return rows[ok], cols[ok], vals[ok]


def _hats(nodes: np.ndarray, energies) -> np.ndarray:
    """``(n_E, n_nodes)`` dense matrix of the hats at *energies*."""
    e = np.atleast_1d(np.asarray(energies, float))
    out = np.zeros((e.size, nodes.size))
    r, c, v = _hat_terms(nodes, e)
    np.add.at(out, (r, c), v)
    return out


def _group_index(edges: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Group of each energy, ``-1`` outside the edges."""
    if edges.size < 2:
        return np.full(np.size(energies), -1)
    g = np.searchsorted(edges, energies, side="right") - 1
    g[(energies < edges[0]) | (energies >= edges[-1])] = -1
    return g


def legendre_coefficients(view: ElasticView, energies, max_order: int) -> np.ndarray:
    """``(n_E, max_order)``: :math:`a_l = \\int f P_l d\\mu`, l = 1..max_order, in the
    distribution's own frame (exact for a distribution of degree < 2·64 − max_order)."""
    mu, w = np.polynomial.legendre.leggauss(64)
    f = np.array([view.pdf_native(m)(np.atleast_1d(np.asarray(energies, float))) for m in mu])
    p = np.polynomial.legendre.legvander(mu, max_order)[:, 1:]
    return np.einsum("m,mn,ml->nl", w, f, p)


# =============================================================================
# The model-defect term
# =============================================================================

@dataclass
class ModelDefect:
    r"""The Gaussian-process term added to the evaluation's covariance.

    Attributes
    ----------
    sigma_amplitude : float
        Standard deviation of the relative cross-section correction it allows.
    sigma_length : float
        Correlation length of that correction in :math:`\ln E` (0.01 is 1 %).
    legendre_amplitude : float
        Standard deviation of the angular distribution's correction, relative to the
        evaluation's :math:`f(\mu, E)` at each cosine (a defect in f, projected on
        the Legendre orders: where f is small its correction is small).
    legendre_length : float
        Correlation length of that correction in incident energy [eV].
    legendre_mu_length : float
        Correlation length of that correction in the cosine.
    """

    sigma_amplitude: float = 0.02
    sigma_length: float = 0.02
    legendre_amplitude: float = 0.2
    legendre_length: float = 5.0e5
    legendre_mu_length: float = 0.15

    def as_log(self) -> np.ndarray:
        return np.log([self.sigma_amplitude, self.sigma_length, self.legendre_amplitude,
                       self.legendre_length, self.legendre_mu_length])

    @classmethod
    def from_log(cls, v) -> "ModelDefect":
        return cls(*[float(x) for x in np.exp(v)])


#: The model-defect parameters the evidence chooses: the cross section's amplitude and
#: length.  The angular ones are the caller's stated choice: a few angles cannot see
#: the high orders, and the evidence shrinks the amplitude or stretches the length
#: until the truth's difference comes back aliased into the low orders, outside their
#: uncertainty (synthetic closure on ELISA's grid: 2σ coverage of a_1..a_4 fell from
#: ≥ 91 % to 44-83 % either way).  The defaults (20 %, 0.5 MeV, 0.15 in the cosine)
#: cover that closure: 97 % of f(μ) and ≥ 99 % of a_1..a_4 within 2σ.
FITTED = np.array([0, 1])


def _sq_exp(x: np.ndarray, length: float) -> np.ndarray:
    d = x[:, None] - x[None, :]
    return np.exp(-0.5 * (d / length) ** 2)


# =============================================================================
# The adjustment
# =============================================================================

@dataclass
class ElasticAdjustment:
    """What :func:`adjust_elastic` did, and the posterior it found.

    The parameter vector is ``[x_1..x_K, y_{1,1}..y_{1,J}, …, y_{L,1}..y_{L,J}]``:
    the relative cross-section corrections at :attr:`sigma_nodes`, then the
    absolute corrections of each Legendre order at :attr:`legendre_nodes`.

    Attributes
    ----------
    sigma_nodes, legendre_nodes : numpy.ndarray
        The node grids [eV].
    max_order : int
        The highest Legendre order corrected.
    mean : numpy.ndarray
        Posterior mean of the parameters.
    covariance : numpy.ndarray
        Posterior covariance of the parameters.
    prior_covariance : numpy.ndarray
        The prior covariance the update used (after the repair).
    model_defect : ModelDefect
        The Gaussian-process term the update used.
    chi2_prior, chi2_posterior : float
        χ² of the data against the prior and against the posterior mean, with
        the data covariance only.
    chi2_predictive : float
        χ² of the data against the prior predictive covariance at the last
        linearisation (the evidence term).
    n_data : int
        The number of data used.
    iterations : int
        Gauss-Newton steps taken.
    converged : bool
        Whether the last step moved every prediction by less than the tolerance.
    prior_repair : dict
        Per block, the most negative eigenvalue and the fraction of the trace
        removed when negative eigenvalues were set to zero.
    notes : list of str
        The prior's notes and what the update did.
    """

    sigma_nodes: np.ndarray
    legendre_nodes: np.ndarray
    max_order: int
    mean: np.ndarray
    covariance: np.ndarray
    prior_covariance: np.ndarray
    model_defect: ModelDefect
    chi2_prior: float
    chi2_posterior: float
    chi2_predictive: float
    n_data: int
    iterations: int
    converged: bool
    prior_repair: Dict[str, Dict[str, float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def _k(self) -> int:
        return self.sigma_nodes.size

    def _split(self, x):
        k, j = self._k, self.legendre_nodes.size
        return x[:k], x[k:].reshape(self.max_order, j)

    def ratio(self, energies) -> np.ndarray:
        """The posterior-mean cross-section ratio to the evaluation at *energies* [eV]."""
        return 1.0 + _hats(self.sigma_nodes, energies) @ self.mean[:self._k]

    def ratio_covariance(self, energies) -> np.ndarray:
        """Posterior covariance of the ratio at *energies* [eV], ``(n, n)``, relative."""
        h = _hats(self.sigma_nodes, energies)
        p = self.covariance[:self._k, :self._k]
        return h @ p @ h.T

    def legendre_delta(self, energies) -> np.ndarray:
        """Posterior-mean change of ``a_1..a_L`` at *energies* [eV], ``(n, L)``."""
        _, y = self._split(self.mean)
        return _hats(self.legendre_nodes, energies) @ y.T

    def legendre_covariance(self, energies) -> np.ndarray:
        """Posterior covariance of ``a_1..a_L`` at *energies* [eV], ``(n, L, n, L)``, absolute."""
        g = _hats(self.legendre_nodes, energies)
        k, j, lmax = self._k, self.legendre_nodes.size, self.max_order
        p = self.covariance[k:, k:].reshape(lmax, j, lmax, j)
        return np.einsum("aj,ljmi,bi->albm", g, p, g)

    def pdf_covariance(self, energies, mu) -> np.ndarray:
        """Posterior covariance of :math:`f(\\mu, E)` [1/unit cosine]², ``(n, n_mu, n, n_mu)``,
        with *mu* in the distribution's own frame."""
        mu = np.atleast_1d(np.asarray(mu, float))
        l = np.arange(1, self.max_order + 1)
        q = np.polynomial.legendre.legvander(mu, self.max_order)[:, 1:] * (2 * l + 1) / 2.0
        c = self.legendre_covariance(energies)
        return np.einsum("ul,albm,vm->aubv", q, c, q)

    def draws(self, n: int, seed: int = 0) -> np.ndarray:
        """``(n, n_parameters)`` draws of the posterior (through its eigendecomposition)."""
        w, v = np.linalg.eigh(0.5 * (self.covariance + self.covariance.T))
        w = np.clip(w, 0.0, None)
        z = np.random.default_rng(seed).standard_normal((n, w.size))
        return self.mean + (z * np.sqrt(w)) @ v.T

    def apply(self, suite, parameters=None, *, cross_section_label: Optional[str] = None,
              table_tolerance: float = 1e-4, grid_tolerance: float = 1e-4,
              positivity_points: int = 2001):
        """The evaluation with a parameter vector's corrections (the posterior mean by default).

        Parameters
        ----------
        suite : ReactionSuite
            The evaluation the adjustment started from.
        parameters : array_like, optional
            A parameter vector, such as a row of :meth:`draws`; None is :attr:`mean`.
        cross_section_label : str, optional
            The MT2 cross section to correct; by default ``'recon'`` when present.
        table_tolerance, grid_tolerance : float
            Lin-lin tolerances of a corrected angular table and cross section.
        positivity_points : int
            Cosines at which every corrected record is checked.

        Returns
        -------
        ReactionSuite
            A corrected copy; *suite* is not modified.

        Raises
        ------
        ValueError
            If the corrections make the angular distribution negative.
        """
        x = self.mean if parameters is None else np.asarray(parameters, float)
        label = _rc._cross_section_label(suite, cross_section_label)
        model = _Model(suite, label, np.zeros(1), np.zeros(1), None, ForwardSetup(),
                       self.sigma_nodes, self.legendre_nodes, self.max_order,
                       table_tolerance, grid_tolerance, positivity_points)
        return model.apply(x)[0]

    def group_covariances(self, suite, sigma_edges, legendre_edges, *,
                          cross_section_label: Optional[str] = None) -> dict:
        r"""The posterior on groups, relative, as ENDF MF33 and MF34 state it.

        The group cross section is :math:`\int_g \sigma_0 (1 + \sum_k x_k h_k) / \int_g
        \sigma_0`, so its relative covariance is :math:`C P C^T` with
        :math:`C_{gk} = \int_g \sigma_0 h_k / \int_g \sigma_0`. A group coefficient is
        the flat average of :math:`a_l` over the group; its relative covariance divides
        by the posterior-mean averages, and is undefined where an average is near zero
        (the ``small`` entries).  Groups outside the node grids carry no posterior
        and come back zero: the evaluation's own covariance applies there.

        Parameters
        ----------
        suite : ReactionSuite
            The evaluation the adjustment started from.
        sigma_edges, legendre_edges : array_like
            Group boundaries [eV].
        cross_section_label : str, optional
            The MT2 cross section; by default ``'recon'`` when present.

        Returns
        -------
        dict
            ``"sigma_relative"`` ``(G, G)``; ``"legendre_relative"`` and
            ``"legendre_absolute"`` ``(G_a * L, G_a * L)``, energy-major (the layout
            of :func:`kika.endf.writers.mf34_writer.create_mf34_from_covariance`);
            ``"legendre_mean"`` ``(G_a, L)``; ``"small"``, the ``(group, order)``
            pairs whose mean is below 1e-6.
        """
        se = np.asarray(sigma_edges, float)
        le = np.asarray(legendre_edges, float)
        label = _rc._cross_section_label(suite, cross_section_label)
        view = ElasticView.from_suite(suite, cross_section_label=label)
        k, j, lmax = self._k, self.legendre_nodes.size, self.max_order
        c = np.zeros((se.size - 1, k))
        for g in range(se.size - 1):
            lo, hi = se[g], se[g + 1]
            x = np.unique(np.concatenate([[lo, hi], view.xs_energies[(view.xs_energies > lo)
                                                                      & (view.xs_energies < hi)],
                                          _extended(self.sigma_nodes)]))
            x = x[(x >= lo) & (x <= hi)]
            s0 = view.sigma(x)
            den = np.trapezoid(s0, x)
            if den > 0:
                c[g] = np.trapezoid(s0[:, None] * _hats(self.sigma_nodes, x), x, axis=0) / den
        sig_rel = c @ self.covariance[:k, :k] @ c.T
        ga = le.size - 1
        dmat = np.zeros((ga, j))
        abar = np.zeros((ga, lmax))
        for g in range(ga):
            x = np.unique(np.concatenate([np.linspace(le[g], le[g + 1], 33),
                                          _extended(self.legendre_nodes)]))
            x = x[(x >= le[g]) & (x <= le[g + 1])]
            width = le[g + 1] - le[g]
            dmat[g] = np.trapezoid(_hats(self.legendre_nodes, x), x, axis=0) / width
            a = legendre_coefficients(view, x, lmax) + _hats(self.legendre_nodes, x) @ \
                self._split(self.mean)[1].T
            abar[g] = np.trapezoid(a, x, axis=0) / width
        p = self.covariance[k:, k:].reshape(lmax, j, lmax, j)
        absolute = np.einsum("gj,ljmi,hi->glhm", dmat, p, dmat).reshape(ga * lmax, ga * lmax)
        flat = abar.ravel()
        small = np.abs(flat) < 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = absolute / np.outer(flat, flat)
        relative[np.ix_(small, np.ones(flat.size, bool))] = 0.0
        relative[np.ix_(np.ones(flat.size, bool), small)] = 0.0
        return {"sigma_relative": 0.5 * (sig_rel + sig_rel.T),
                "legendre_relative": 0.5 * (relative + relative.T),
                "legendre_absolute": 0.5 * (absolute + absolute.T),
                "legendre_mean": abar,
                "small": [(int(i // lmax), int(i % lmax) + 1) for i in np.flatnonzero(small)]}


def _prior_covariance(prior: ElasticPrior, sigma_nodes, legendre_nodes, a0, max_order: int,
                      repair: Optional[dict] = None):
    """The evaluation's covariance at the nodes, negative eigenvalues set to zero."""
    k, j = sigma_nodes.size, legendre_nodes.size
    n = k + max_order * j
    stated = np.zeros((n, n))
    if prior.sigma_edges.size >= 2:
        g = _group_index(prior.sigma_edges, sigma_nodes)
        ok = g >= 0
        block = np.zeros((k, k))
        block[np.ix_(ok, ok)] = prior.sigma_relative[np.ix_(g[ok], g[ok])]
        stated[:k, :k] = block
    if prior.legendre_edges.size >= 2 and prior.legendre_orders:
        ga = _group_index(prior.legendre_edges, legendre_nodes)
        ng = prior.legendre_edges.size - 1
        okn = ga >= 0
        for il, l in enumerate(prior.legendre_orders):
            if l > max_order:
                continue
            for jl, l1 in enumerate(prior.legendre_orders):
                if l1 > max_order:
                    continue
                rel = prior.legendre_relative[il * ng:(il + 1) * ng, jl * ng:(jl + 1) * ng]
                b = np.zeros((j, j))
                b[np.ix_(okn, okn)] = rel[np.ix_(ga[okn], ga[okn])]
                b *= np.outer(a0[:, l - 1], a0[:, l1 - 1])
                r0, c0 = k + (l - 1) * j, k + (l1 - 1) * j
                stated[r0:r0 + j, c0:c0 + j] = b
    stated = 0.5 * (stated + stated.T)
    report = {}
    for name, sl in (("sigma", slice(0, k)), ("legendre", slice(k, n))):
        blk = stated[sl, sl]
        if not np.any(blk):
            report[name] = {"min_eigenvalue": 0.0, "trace_removed": 0.0}
            continue
        w, v = np.linalg.eigh(blk)
        neg = w < 0
        trace = float(np.sum(np.abs(w)))
        report[name] = {"min_eigenvalue": float(w.min()),
                        "trace_removed": float(-w[neg].sum() / trace) if trace else 0.0}
        stated[sl, sl] = (v * np.clip(w, 0.0, None)) @ v.T
    if repair is not None:
        repair.update(report)
    return stated


def _sigma_defect(sigma_nodes, defect: ModelDefect) -> np.ndarray:
    return _sq_exp(np.log(sigma_nodes), defect.sigma_length) * defect.sigma_amplitude ** 2


def _legendre_defect(a0: np.ndarray, legendre_nodes, defect: ModelDefect) -> np.ndarray:
    r"""Covariance of :math:`\delta a_l(E_j)` from a defect in :math:`f`, order-major.

    :math:`\delta f(\mu, E) = f_0(\mu, E)\,\epsilon(\mu, E)` with :math:`\epsilon` a
    Gaussian process of standard deviation ``legendre_amplitude``, squared-exponential
    in the cosine and in energy; :math:`\delta a_l = \int P_l\,\delta f\,d\mu`.
    """
    j, lmax = a0.shape
    mu, w = np.polynomial.legendre.leggauss(64)
    lv = np.polynomial.legendre.legvander(mu, lmax)
    f0 = 0.5 + (a0 * (2 * np.arange(1, lmax + 1) + 1) / 2.0) @ lv[:, 1:].T     # (J, M)
    a = (w * f0)[:, None, :] * lv[:, 1:].T[None, :, :]                     # (J, L, M)
    km = _sq_exp(mu, defect.legendre_mu_length)
    ke = _sq_exp(np.asarray(legendre_nodes, float), defect.legendre_length)
    inner = np.einsum("jlm,mn,kpn->jlkp", a, km, a)
    c = defect.legendre_amplitude ** 2 * ke[:, None, :, None] * inner
    return c.transpose(1, 0, 3, 2).reshape(lmax * j, lmax * j)


def _assemble(stated, ks, ca):
    k = ks.shape[0]
    c = stated.copy()
    c[:k, :k] += ks
    c[k:, k:] += ca
    return c


def _shape_free_rows(e, mus, mask2, shape_emin):
    """``T``: the data the update sees, as a linear map of the finite table entries.

    A row at or above *shape_emin* is used angle by angle.  Below it the shape is not
    a parameter, so only the row's integral over angle is used (each angle weighted
    by its quadrature weight in the laboratory cosine, times 2π): it depends on the
    cross section and not on the shape.  A row below with a missing angle is left out.
    """
    n_mu = mus.size
    order = np.argsort(mus)
    gl, glw = np.polynomial.legendre.leggauss(n_mu)
    if np.allclose(np.sort(mus), gl, atol=1e-5):
        w = np.empty(n_mu)
        w[order] = glw
    else:
        xs = np.sort(mus)
        edges = np.concatenate(([-1.0], 0.5 * (xs[1:] + xs[:-1]), [1.0]))
        w = np.empty(n_mu)
        w[order] = np.diff(edges)
    index = -np.ones(mask2.shape, int)
    index[mask2] = np.arange(int(mask2.sum()))
    rows = []
    for i in range(e.size):
        if e[i] >= shape_emin:
            rows.extend([("angle", index[i, a]) for a in range(n_mu) if mask2[i, a]])
        elif mask2[i].all():
            rows.append(("integral", index[i]))
    t = np.zeros((len(rows), int(mask2.sum())))
    for r, (kind, idx) in enumerate(rows):
        if kind == "angle":
            t[r, idx] = 1.0
        else:
            t[r, idx] = 2 * np.pi * w
    return t


class _Model:
    """The forward reading and its exact sensitivities, for one linearisation point."""

    def __init__(self, base, label, energies, mus, bins, setup, sigma_nodes, legendre_nodes,
                 max_order, table_tolerance, grid_tolerance, positivity_points):
        self.base, self.label = base, label
        self.e, self.mus, self.bins, self.setup = energies, mus, bins, setup
        self.sn, self.ln, self.lmax = sigma_nodes, legendre_nodes, max_order
        self.tt, self.gt, self.pp = table_tolerance, grid_tolerance, positivity_points
        self.view0 = ElasticView.from_suite(base, cross_section_label=label)

    def apply(self, x):
        """The evaluation with the corrections ``x``; raises if f goes negative."""
        out = copy.deepcopy(self.base)
        k, j = self.sn.size, self.ln.size
        xs, y = x[:k], x[k:].reshape(self.lmax, j)
        if np.any(xs):
            _rc._multiply_cross_section(out, self.label,
                                        lambda q: 1.0 + _hats(self.sn, q) @ xs,
                                        _extended(self.sn), self.gt)
        problems, inherited = [], []
        if np.any(y):
            problems, inherited, _ = _rc._add_angular(
                out, lambda q: _hats(self.ln, q) @ y.T, _extended(self.ln), self.tt, self.pp)
        if problems:
            worst = min(problems, key=lambda q: q[1])
            raise ValueError(
                f"the corrected angular distribution is negative at {len(problems)} records "
                f"(worst f = {worst[1]:.3g} at E = {worst[0]:.6g} eV). Not clipped")
        return out, inherited

    def read(self, suite):
        """``(dcs (n_E, n_mu), G (n_E * n_mu, n_parameters))`` at *suite*."""
        view = ElasticView.from_suite(suite, cross_section_label=self.label)
        nodes, w, starts = _all_nodes(view, self.setup, self.e, self.bins)
        reading = np.repeat(np.arange(self.e.size), np.diff(np.r_[starts, nodes.size]))
        sig0, sig = self.view0.sigma(nodes), view.sigma(nodes)
        n_e, n_mu = self.e.size, self.mus.size
        k, j, lmax = self.sn.size, self.ln.size, self.lmax
        l = np.arange(1, lmax + 1)
        dcs = np.zeros((n_e, n_mu))
        gs = np.zeros((n_e, n_mu, k))
        q = np.zeros((n_mu, lmax))
        rs, cs, vs = _hat_terms(self.sn, nodes)
        for a, mu in enumerate(self.mus):
            amp = np.zeros(nodes.size)
            for m, wm in zip(*_detector_cosines(self.setup, mu)):
                mu_n, jac = view.native_cosine(m)
                amp += wm * jac * view.pdf_native(mu_n)(nodes)
                q[a] += wm * jac * (2 * l + 1) / 2.0 * np.polynomial.legendre.legvander(
                    np.array([mu_n]), lmax)[0, 1:]
            amp /= 2 * np.pi
            dcs[:, a] = np.add.reduceat(w * sig * amp, starts)
            contrib = (w * sig0 * amp)[rs] * vs
            np.add.at(gs[:, a, :], (reading[rs], cs), contrib)
        q /= 2 * np.pi
        b = np.zeros((n_e, j))
        rl, cl, vl = _hat_terms(self.ln, nodes)
        np.add.at(b, (reading[rl], cl), (w * sig)[rl] * vl)
        ga = np.einsum("al,ij->ialj", q, b)
        g = np.concatenate([gs.reshape(n_e * n_mu, k), ga.reshape(n_e * n_mu, lmax * j)], axis=1)
        return dcs, g, b, q


def _chi2(r, v) -> float:
    return float(r @ np.linalg.solve(v, r))


def _log_evidence(r, s):
    from scipy.linalg import cho_factor, cho_solve

    c, low = cho_factor(s, lower=True, check_finite=False)
    alpha = cho_solve((c, low), r, check_finite=False)
    return -0.5 * (float(r @ alpha) + 2.0 * float(np.sum(np.log(np.diag(c)))))


def _fit_defect(r, fixed_part, gsig, sigma_nodes, start: ModelDefect, bounds):
    """Maximise the evidence over the fitted model-defect parameters (in log space).

    *fixed_part* is everything of the predictive covariance that does not move with
    them: ``G C_stated G^T``, the angular defect's term and the data covariance.
    """
    from scipy.optimize import minimize

    lsig = np.log(sigma_nodes)

    def predictive(theta):
        d = ModelDefect.from_log(theta)
        ks = _sq_exp(lsig, d.sigma_length) * d.sigma_amplitude ** 2
        s = fixed_part + gsig @ ks @ gsig.T
        return 0.5 * (s + s.T)

    fixed = start.as_log()

    def full(free):
        theta = fixed.copy()
        theta[FITTED] = free
        return np.clip(theta, bounds[:, 0], bounds[:, 1])

    def objective(free):
        try:
            return -_log_evidence(r, predictive(full(free)))
        except np.linalg.LinAlgError:
            return np.inf

    res = minimize(objective, full(fixed[FITTED])[FITTED], method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 300, "maxfev": 450})
    return ModelDefect.from_log(full(res.x)), float(-res.fun), res


def adjust_elastic(suite, energies_ev, mu_lab, values, errors, setup: ForwardSetup, *,
                   prior: ElasticPrior, bins_ev: Optional[Sequence[Tuple[float, float]]] = None,
                   systematics: Sequence[np.ndarray] = (),
                   sigma_nodes_ev=None, legendre_nodes_ev=None,
                   legendre_emin_ev: Optional[float] = None, legendre_emax_ev: Optional[float] = None,
                   legendre_spacing_ev: float = 1.0e5, max_order: Optional[int] = None,
                   shape_emin_ev: Optional[float] = None,
                   model_defect: Optional[ModelDefect] = None, fit_model_defect: bool = True,
                   cross_section_label: Optional[str] = None, max_iterations: int = 8,
                   tolerance: float = 0.05, table_tolerance: float = 1e-4,
                   grid_tolerance: float = 1e-4, positivity_points: int = 2001):
    r"""The elastic channel of *suite* updated with a table of differential cross sections.

    Parameters
    ----------
    suite : ReactionSuite
        The evaluation (the prior mean), with its pointwise 0 K cross section.
    energies_ev : array_like
        Incident energies of the table rows [eV], ascending.
    mu_lab : array_like
        Laboratory cosines of the table columns.
    values, errors : array_like
        ``(n_E, n_mu)`` dσ/dΩ and its independent uncertainty [b/sr]; NaN marks a
        missing point.
    setup : ForwardSetup
        Resolution, temperature and detector acceptance of the experiment.
    prior : ElasticPrior
        The evaluation's covariance (:func:`elastic_prior`).
    bins_ev : sequence of tuple, optional
        ``(lo, hi)`` per row [eV]; None reads the energies as points.
    systematics : sequence of array_like
        Fully correlated components, each ``(n_E, n_mu)`` [b/sr]: the data
        covariance gains ``u u^T`` for each.
    sigma_nodes_ev, legendre_nodes_ev : array_like, optional
        Node grids [eV].  By default the cross section has a node at every row
        energy, and the coefficients one every *legendre_spacing_ev* from
        *legendre_emin_ev* to *legendre_emax_ev*.
    legendre_emin_ev : float, optional
        Lowest coefficient node; by default the top of the resolved resonance
        region (the angular shape there comes from the resonance parameters).
    legendre_emax_ev : float, optional
        Highest coefficient node; by default the highest row energy.
    legendre_spacing_ev : float
        Spacing of the default coefficient nodes [eV].
    max_order : int, optional
        Highest Legendre order corrected; by default the highest of the prior's
        MF34 and of the evaluation's coefficients over the node range.
    shape_emin_ev : float, optional
        Below this energy a row is used only through its integral over angle (the
        shape is not a parameter there, and a shape the model cannot follow must not
        move the cross section); by default the lowest coefficient node.
    model_defect : ModelDefect, optional
        The Gaussian-process term, or its starting point when it is fitted.
    fit_model_defect : bool
        Choose the cross section's model-defect amplitude and length by the
        marginal likelihood (at the prior mean, and again at the result).  The
        coefficients' amplitude and length stay as given (see :data:`FITTED`).
    cross_section_label : str, optional
        The MT2 cross section to correct; by default ``'recon'`` when present.
    max_iterations : int
        Gauss-Newton steps at most.
    tolerance : float
        Stop when a step moves every prediction by less than this many of its
        uncertainty.
    table_tolerance, grid_tolerance : float
        Lin-lin tolerances of a corrected angular table and cross section.
    positivity_points : int
        Cosines at which every corrected record is checked to be non-negative.

    Returns
    -------
    tuple
        ``(corrected_suite, ElasticAdjustment)``; the input suite is not modified.

    Raises
    ------
    ValueError
        If the posterior mean makes the angular distribution negative, or the
        inputs do not match in shape.
    """
    from kika.algebra import linear_update

    e = np.atleast_1d(np.asarray(energies_ev, float))
    mus = np.atleast_1d(np.asarray(mu_lab, float))
    y = np.asarray(values, float).reshape(e.size, mus.size)
    dy = np.asarray(errors, float).reshape(e.size, mus.size)
    mask2 = np.isfinite(y) & np.isfinite(dy) & (dy > 0)
    mask = mask2.ravel()
    v_full = np.diag(dy.ravel()[mask] ** 2)
    for u in systematics:
        u = np.asarray(u, float).reshape(e.size, mus.size).ravel()[mask]
        v_full = v_full + np.outer(u, u)

    base = copy.deepcopy(suite)
    label = _rc._cross_section_label(base, cross_section_label)
    view0 = ElasticView.from_suite(base, cross_section_label=label)

    sn = np.sort(np.asarray(sigma_nodes_ev if sigma_nodes_ev is not None else e, float))
    if legendre_nodes_ev is not None:
        ln = np.sort(np.asarray(legendre_nodes_ev, float))
    else:
        lo = _rc._resolved_top(base) if legendre_emin_ev is None else float(legendre_emin_ev)
        hi = float(e.max()) if legendre_emax_ev is None else float(legendre_emax_ev)
        ln = np.arange(lo, hi + 0.5 * legendre_spacing_ev, legendre_spacing_ev)
    if max_order is None:
        a_probe = legendre_coefficients(view0, ln, 30)
        present = int(np.max(np.nonzero(np.any(np.abs(a_probe) > 1e-12, axis=0))[0]) + 1)
        max_order = max(present, max(prior.legendre_orders, default=0))
    a0 = legendre_coefficients(view0, ln, max_order)

    t = _shape_free_rows(e, mus, mask2, ln[0] if shape_emin_ev is None else float(shape_emin_ev))
    d = t @ y.ravel()[mask]
    v = t @ v_full @ t.T

    def reduced(dcs_now, g_now):
        return t @ dcs_now.ravel()[mask], t @ g_now[mask]

    model = _Model(base, label, e, mus, bins_ev, setup, sn, ln, max_order,
                   table_tolerance, grid_tolerance, positivity_points)
    repair: Dict[str, Dict[str, float]] = {}
    stated = _prior_covariance(prior, sn, ln, a0, max_order, repair)
    defect = model_defect or ModelDefect()
    n = sn.size + max_order * ln.size
    k = sn.size
    notes = list(prior.notes)
    notes.append(f"{d.size} data: {int(np.sum(t.sum(1) == 1))} angle by angle and "
                 f"{int(np.sum(t.sum(1) != 1))} integrated over angle")

    bounds = np.log(np.array([
        [1e-5, 0.5],
        [max(np.min(np.diff(np.log(sn))), 1e-4), 2.0],
        [1e-4, 5.0],
        [max(np.min(np.diff(ln)), 1.0), 2.0e7],
        [1e-3, 10.0],
    ]))
    ca = _legendre_defect(a0, ln, defect)

    def evidence_fit(dcs_now, g_now, b_now, q_now, x_now, start):
        mod, gm = reduced(dcs_now, g_now)
        r = d - mod + gm @ x_now
        fixed_part = gm @ stated @ gm.T + gm[:, k:] @ ca @ gm[:, k:].T + v
        return _fit_defect(r, fixed_part, gm[:, :k], sn, start, bounds)

    x = np.zeros(n)
    dcs0, g0, b0, q0 = model.read(base)
    chi2_prior = _chi2(d - reduced(dcs0, g0)[0], v)
    if fit_model_defect:
        defect, logev, _ = evidence_fit(dcs0, g0, b0, q0, x, defect)
        notes.append(f"model defect fitted at the prior mean: log evidence {logev:.6g}")

    def gauss_newton(x, defect, dcs_now, g_now):
        c = _assemble(stated, _sigma_defect(sn, defect), ca)
        converged, it = False, 0
        b_now = q_now = None
        for it in range(1, max_iterations + 1):
            mod, gm = reduced(dcs_now, g_now)
            upd = linear_update(np.zeros(n), c, gm, d - mod + gm @ x, v, check=False)
            step = gm @ (upd.mean - x)
            x = upd.mean
            cur, _inh = model.apply(x)
            dcs_now, g_now, b_now, q_now = model.read(cur)
            if np.max(np.abs(step) / np.sqrt(np.diag(v))) < tolerance:
                converged = True
                break
        return x, c, converged, it, dcs_now, g_now, b_now, q_now

    x, c, converged, iters, dcs1, g1, b1, q1 = gauss_newton(x, defect, dcs0, g0)
    if fit_model_defect:
        defect2, logev2, _ = evidence_fit(dcs1, g1, b1, q1, x, defect)
        notes.append(f"model defect refitted at the result: log evidence {logev2:.6g}")
        if not np.allclose(defect2.as_log(), defect.as_log(), atol=0.05):
            defect = defect2
            x, c, converged, more, dcs1, g1, b1, q1 = gauss_newton(x, defect, dcs1, g1)
            iters += more
    mod, gm = reduced(dcs1, g1)
    final = linear_update(np.zeros(n), c, gm, d - mod + gm @ x, v, check=True)
    corrected, inherited = model.apply(x)
    if inherited:
        notes.append(f"{len(inherited)} records the evaluation already had negative were "
                     "not deepened")
    chi2_post = _chi2(d - reduced(*model.read(corrected)[:2])[0], v)
    return corrected, ElasticAdjustment(
        sigma_nodes=sn, legendre_nodes=ln, max_order=max_order, mean=x,
        covariance=final.covariance, prior_covariance=c, model_defect=defect,
        chi2_prior=chi2_prior, chi2_posterior=chi2_post, chi2_predictive=float(final.chi2),
        n_data=int(d.size), iterations=iters, converged=converged, prior_repair=repair,
        notes=notes)
