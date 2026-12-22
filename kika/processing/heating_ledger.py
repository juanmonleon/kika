"""The energy ledger of a neutron reaction: what each product carries, and what the evaluation leaves over.

The heat of a reaction is the kinetic energy of the charged particles and the residual
it leaves, summed product by product. What is left of ``E + Q`` once every product is
counted is the evaluation's own energy defect, given apart. Kinematics are relativistic
(ENDF-102, appendix E) and a distribution between two incident energies is the one the
file's interpolation law defines, not a blend of the moments of its neighbours.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .heating import (NEUTRON_REST_ENERGY, _GL4, _LIGHT_PARTICLES, _UNIT_YIELD, _analyticSpectrumMoment,
                      _distribution, _isFlat, _levelParticle, _massRatio, _tabulateHeavy, _yield)

__all__ = ["Boost", "Moments", "ReactionLedger", "ledgerOf", "momentsOf", "momentumRecoil"]

#: Points in the incident fraction where a unit-base moment that does not scale is computed.
_CHEBYSHEV = 0.5 * (1.0 - np.cos(np.pi * (np.arange(12) + 0.5) / 12))


# ----------------------------------------------------------------------
# Kinematics
# ----------------------------------------------------------------------

class Boost:
    """The centre of mass of a neutron of energy ``E`` (eV) on a target of ``A`` neutron masses at rest."""

    def __init__(self, E, A):
        m, M = NEUTRON_REST_ENERGY, A * NEUTRON_REST_ENERGY
        self.E = np.asarray(E, dtype=float)
        self.P = np.sqrt(self.E * (self.E + 2.0 * m))
        #: Kinetic energy available in the centre of mass, before Q.
        excess = 2.0 * M * self.E
        self.rootS = np.sqrt((m + M) ** 2 + excess)
        self.available = excess / (self.rootS + m + M)
        self.sinh = self.P / self.rootS
        self.coshLess1 = self.P * self.P / (self.rootS * (self.rootS + self.E + m + M))
        self.masses = m + M

    def toLab(self, T, forward, mass):
        """⟨T_lab⟩ of a product of rest energy ``mass`` with ⟨T⟩ and ⟨p_z⟩ in the centre of mass."""
        return T + self.coshLess1 * (T + mass) + self.sinh * forward

    def toCM(self, T, forward, mass):
        """``(⟨T⟩, ⟨p_z⟩)`` in the centre of mass of a product given in the lab."""
        return (T + self.coshLess1 * (T + mass) - self.sinh * forward,
                (1.0 + self.coshLess1) * forward - self.sinh * (T + mass))

    def twoBody(self, Q, mass):
        """``(T*, p*)`` of a product of rest energy ``mass`` whose partner closes the reaction (0 below threshold)."""
        kinetic = np.clip(self.available + Q, 0.0, None)
        partner = self.masses - Q - mass
        T = kinetic * (kinetic + 2.0 * partner) / (2.0 * (kinetic + mass + partner))
        return T, np.sqrt(T * (T + 2.0 * mass))


# ----------------------------------------------------------------------
# Moments of a distribution, in the frame it is given in
# ----------------------------------------------------------------------

@dataclass
class Moments:
    """⟨T⟩ and ⟨T²⟩ (eV, eV²) and ⟨p_z⟩ (eV/c, along the beam) of one product per incident energy."""

    energy: np.ndarray
    square: np.ndarray
    forward: np.ndarray
    cm: bool

    def mixed(self, weight, other):
        return Moments(self.energy + weight * other.energy, self.square + weight * other.square,
                       self.forward + weight * other.forward, other.cm)


def _regions(form):
    """``[(tables, flat, unitBase), ...]`` of an XYs2d or Regions2d; a parametrised law is tabulated."""
    from kika.nuclear_data.model import Interpolation

    if not hasattr(form, "function1ds") and not hasattr(form, "function2ds"):
        form = form.toPointwise()
    out = []
    for region in getattr(form, "function2ds", None) or [form]:
        qualifier = getattr(region, "interpolationQualifier", None)
        out.append((list(region.function1ds), region.interpolation == Interpolation.flat,
                    str(getattr(qualifier, "value", qualifier)) == "unitBase"))
    return out


def _meanCosine(table) -> float:
    x = np.asarray(table.xs, dtype=float)
    p = np.asarray(table.pdf if hasattr(table, "pdf") else table.ys, dtype=float)
    nd = int(getattr(table, "numberOfDiscrete", 0) or 0)
    total, value = float(p[:nd].sum()), float(np.sum(p[:nd] * x[:nd]))
    x, p = x[nd:], p[nd:]
    if len(x) > 1:
        a, b, h = x[:-1], x[1:], np.diff(x)
        if _isFlat(table):
            total += float(np.sum(h * p[:-1]))
            value += float(np.sum(h * p[:-1] * (a + b) / 2.0))
        else:
            total += float(np.sum(h * (p[:-1] + p[1:]) / 2.0))
            value += float(np.sum(h * (p[:-1] * (2.0 * a + b) + p[1:] * (a + 2.0 * b)) / 6.0))
    return value / total if total > 0 else 0.0


def _langevin(a):
    safe = np.where(np.abs(a) > 0.01, a, 1.0)
    return np.where(np.abs(a) > 0.01, 1.0 / np.tanh(safe) - 1.0 / safe,
                    a * (1.0 / 3.0 + a * a * (-1.0 / 45.0 + a * a * 2.0 / 945.0)))


class _Rule:
    """One outgoing table as points and weights: the lines, and a quadrature of the continuum.

    ``cosine(i, fraction)`` is the mean cosine that far between the table's points ``i`` and
    ``i + 1``. The quadrature is in ``√E'``, where the moments needed are polynomials.
    """

    def __init__(self, table, cosine):
        x = np.asarray(table.xs, dtype=float)
        p = np.asarray(table.pdf if hasattr(table, "pdf") else table.ys, dtype=float)
        nd = int(getattr(table, "numberOfDiscrete", 0) or 0)
        self.lines, self.lineWeight = x[:nd], p[:nd].copy()
        self.lineCosine = cosine(np.arange(nd), np.zeros(nd)) if nd else np.zeros(0)
        cx, cp = x[nd:], p[nd:]
        flat = _isFlat(table)
        if len(cx) > 1:
            root = np.sqrt(np.maximum(cx, 0.0))
            nodes, weights = _GL4
            half = 0.5 * np.diff(root)[:, None]
            r = 0.5 * (root[:-1] + root[1:])[:, None] + half * nodes
            fraction = (r * r - cx[:-1, None]) / np.maximum(np.diff(cx), 1e-300)[:, None]
            density = cp[:-1, None] if flat else cp[:-1, None] + np.diff(cp)[:, None] * fraction
            index = np.broadcast_to(nd + np.arange(len(cx) - 1)[:, None], r.shape)
            self.x = (r * r).ravel()
            self.w = (half * weights * 2.0 * r * density).ravel()
            self.mu = cosine(index.ravel(), (np.zeros_like(r) if flat else fraction).ravel())
            self.low, self.width = float(cx[0]), float(cx[-1] - cx[0])
        else:
            self.x = self.w = self.mu = np.zeros(0)
            self.low, self.width = float(cx[0]) if len(cx) else 0.0, 0.0
        total = float(self.lineWeight.sum() + self.w.sum())
        if total > 0:
            self.lineWeight, self.w = self.lineWeight / total, self.w / total

    def moments(self, mass, low=None, width=None):
        """``(⟨T⟩, ⟨T²⟩, ⟨p_z⟩)`` with the continuum carried to the support ``[low, low + width]`` (arrays)."""
        lines = self.lines
        fixed = np.array([np.sum(self.lineWeight * lines), np.sum(self.lineWeight * lines ** 2),
                          np.sum(self.lineWeight * self.lineCosine * np.sqrt(lines * (lines + 2.0 * mass)))])
        if low is None:
            x = self.x[None, :]
        else:
            x = np.asarray(low)[:, None] + np.asarray(width)[:, None] * ((self.x - self.low) / self.width)[None, :]
        x = np.maximum(x, 0.0)
        return np.array([fixed[0] + x @ self.w, fixed[1] + (x * x) @ self.w,
                         fixed[2] + np.sqrt(x * (x + 2.0 * mass)) @ (self.w * self.mu)])


def _tabulated(regions, cosines, grid, mass):
    """The three moments on ``grid`` of a distribution given by tables, with each region's own law."""
    out = np.zeros((3, len(grid)))
    start = 0
    for number, (tables, flat, unitBase) in enumerate(regions):
        energies = np.array([float(t.outerDomainValue) for t in tables])
        rules = [_Rule(t, c) for t, c in zip(tables, cosines[start:start + len(tables)])]
        start += len(tables)
        first, last = number == 0, number == len(regions) - 1
        inside = ((grid >= energies[0]) | first) & ((grid < energies[-1]) | last)
        if not np.any(inside):
            continue
        query = np.clip(grid[inside], energies[0], energies[-1])
        nodal = np.array([r.moments(mass)[:, 0] for r in rules]).T
        j = np.clip(np.searchsorted(energies, query, side="right") - 1, 0, max(len(energies) - 2, 0))
        if len(energies) == 1 or flat:
            out[:, inside] = nodal[:, np.clip(np.searchsorted(energies, query, side="right") - 1, 0, len(energies) - 1)]
            continue
        span = energies[j + 1] - energies[j]
        fraction = np.divide(query - energies[j], span, out=np.ones(len(query)), where=span > 0)
        value = (1.0 - fraction) * nodal[:, j] + fraction * nodal[:, j + 1]
        if unitBase:
            for i in np.unique(j):
                a, b = rules[i], rules[i + 1]
                if a.width <= 0.0 or b.width <= 0.0:
                    continue
                at = j == i
                value[:, at] = _unitBase(a, b, fraction[at], mass)
        out[:, inside] = value
    return out


def _unitBase(a, b, fraction, mass):
    """The moments of the unit-base mixture of two tables at each ``fraction`` of the interval."""
    def exact(f):
        low, width = (1.0 - f) * a.low + f * b.low, (1.0 - f) * a.width + f * b.width
        return (1.0 - f) * a.moments(mass, low, width) + f * b.moments(mass, low, width)

    if len(fraction) <= len(_CHEBYSHEV):
        return exact(fraction)
    # Smooth in the fraction: interpolated from its Chebyshev points, after taking out √width.
    scale = lambda f: np.sqrt((1.0 - f) * a.width + f * b.width)                        # noqa: E731
    values = exact(_CHEBYSHEV)
    values[2] = values[2] / scale(_CHEBYSHEV)
    basis = np.polynomial.chebyshev.chebvander(2.0 * _CHEBYSHEV - 1.0, len(_CHEBYSHEV) - 1)
    out = (np.polynomial.chebyshev.chebvander(2.0 * fraction - 1.0, len(_CHEBYSHEV) - 1)
           @ np.linalg.solve(basis, values.T)).T
    out[2] *= scale(fraction)
    return out


def _cosineOnGrid(angular, grid):
    if angular is None or type(angular).__name__ == "Isotropic2d":
        return np.zeros(len(grid))
    out = np.zeros(len(grid))
    regions = _regions(angular)
    for number, (tables, flat, _) in enumerate(regions):
        energies = np.array([float(t.outerDomainValue) for t in tables])
        means = np.array([_meanCosine(t) for t in tables])
        inside = ((grid >= energies[0]) | (number == 0)) & ((grid < energies[-1]) | (number == len(regions) - 1))
        if flat or len(energies) == 1:
            out[inside] = means[np.clip(np.searchsorted(energies, grid[inside], side="right") - 1, 0, len(means) - 1)]
        else:
            out[inside] = np.interp(grid[inside], energies, means)
    return out


def momentsOf(form, boost: Boost, mass: float, Q: float) -> Moments:
    """The moments of one Monte Carlo form over ``boost.E``, for a product of rest energy ``mass`` (eV)."""
    from kika._constants import NEUTRON_MASS_AMU
    from kika.nuclear_data import model as m

    grid = boost.E
    zero = np.zeros(len(grid))
    if isinstance(form, m.DistributionMixture):
        out = Moments(zero, zero, zero, False)
        for term in form.weighted:
            weight = 1.0 if term.weight is None else np.asarray(term.weight.evaluate(grid), dtype=float)
            out = out.mixed(weight, momentsOf(term.functional, boost, mass, Q))
        return out
    cm = form.productFrame == m.Frame.centerOfMass
    energy = getattr(form, "energy", None)
    if isinstance(form, m.AngularTwoBody) or isinstance(energy, m.LevelEnergy):
        T, p = boost.twoBody(Q, mass)
        return Moments(T, T * T, p * _cosineOnGrid(form.angular, grid), True)
    if isinstance(form, m.KalbachMann):
        regions = _regions(form.f)
        rs, slopes = m.toEndfTab2(form.r)[0], m.toEndfTab2(form.a)[0]
        cosines = [_kalbachCosine(r, a) for r, a in zip(rs, slopes)]
        return Moments(*_tabulated(regions, cosines, grid, mass), cm)
    if isinstance(form, m.EnergyAngularMC):
        means = [np.array([_meanCosine(u) for u in surface.function1ds])
                 for surface in form.energyAngular.function2ds]
        return Moments(*_tabulated(_regions(form.energy), [_linearCosine(v) for v in means], grid, mass), cm)
    if not isinstance(form, m.Uncorrelated) or energy is None:
        raise ValueError(f"no moments of a {type(form).__name__}")
    if isinstance(energy, m.DiscretePhotonEnergy):
        T = np.broadcast_to(np.asarray(energy.outgoingEnergy(grid), dtype=float), grid.shape)
        return Moments(T, T * T, T * _cosineOnGrid(form.angular, grid), cm)
    if isinstance(energy, m.NBodyPhaseSpace):
        # ENDF-102 eq. 6.21-6.23: a beta law in E'/E_max, isotropic.
        total = float(energy.mass.value) / NEUTRON_MASS_AMU * NEUTRON_REST_ENERGY
        top = (total - mass) / total * np.clip(boost.available + Q, 0.0, None)
        b = 1.5 * int(energy.numberOfProducts) - 3.0
        return Moments(top * 1.5 / (1.5 + b), top * top * 1.5 * 2.5 / ((1.5 + b) * (2.5 + b)), zero, True)
    if isinstance(energy, (m.SimpleMaxwellianFission, m.Evaporation)):
        T, square = (_analyticSpectrumMoment(energy, grid, k) for k in (1, 2))
        cosine = _cosineOnGrid(form.angular, grid)
        forward = zero
        if np.any(cosine):
            forward = cosine * np.sqrt(2.0 * mass) * (_analyticSpectrumMoment(energy, grid, 0.5)
                                                      + _analyticSpectrumMoment(energy, grid, 1.5) / (4.0 * mass))
        return Moments(T, square, forward, cm)
    regions = _regions(energy)
    T, square, p = _tabulated(regions, [_unitCosine] * sum(len(g[0]) for g in regions), grid, mass)
    return Moments(T, square, p * _cosineOnGrid(form.angular, grid), cm)


def _unitCosine(i, fraction):
    return np.ones(len(i))


def _between(values, i, fraction):
    return values[i] + (values[np.minimum(i + 1, len(values) - 1)] - values[i]) * fraction


def _linearCosine(means):
    return lambda i, fraction: _between(means, i, fraction)


def _kalbachCosine(r, a):
    r, a = np.asarray(r.ys, dtype=float), np.asarray(a.ys, dtype=float)
    return lambda i, fraction: _between(r, i, fraction) * _langevin(_between(a, i, fraction))


# ----------------------------------------------------------------------
# The residual's recoil
# ----------------------------------------------------------------------

def momentumRecoil(emitted: Sequence[tuple], boost: Boost, Q: float) -> np.ndarray:
    """Mean lab energy (eV) of a residual the evaluation does not state, from the momentum of the rest.

    ``emitted`` holds ``(yield, rest energy, Moments)``. In the centre of mass the residual
    takes minus the sum of the momenta, each particle drawn on its own from its distribution;
    exact for one particle. Its mass is what the emitted ones and Q leave.
    """
    square = np.zeros(len(boost.E))
    forward, mass = np.zeros(len(boost.E)), boost.masses - Q
    own = np.zeros(len(boost.E))
    for y, m, moments in emitted:
        T, p = moments.energy, moments.forward
        second = moments.square
        if not moments.cm and m > 0:
            T, p = boost.toCM(T, p, m)
            second = second * np.divide(T, moments.energy, out=np.ones_like(T), where=moments.energy > 0) ** 2
        square = square + y * (second + 2.0 * m * T)
        forward = forward + y * p
        own = own + np.where(y >= 1.0, y * p * p, (y * p) ** 2)
        mass = mass - y * m
    square = np.clip(square + forward * forward - own, 0.0, None)
    T = square / (np.sqrt(mass * mass + square) + mass)
    return boost.toLab(T, -forward, mass)


# ----------------------------------------------------------------------
# One reaction
# ----------------------------------------------------------------------

@dataclass
class ReactionLedger:
    """What one reaction leaves and what it does not account for, in eV per reaction.

    ``deposit`` is the energy of its charged particles and residual, ``defect`` what is
    left of ``E + Q`` after them, the neutrons and the photons. ``way`` says how the
    residual was had: ``"two-body"``, ``"stated"``, ``"momentum"`` or, when a charged
    particle has no distribution to take it from, ``"balance"`` (its defect is zero).
    """

    deposit: np.ndarray
    defect: np.ndarray
    way: str
    neutrons: np.ndarray
    #: The recoil alone, by momentum, where the evaluation states it too: a check.
    momentum: Optional[np.ndarray] = None
    stated: Optional[np.ndarray] = None
    notes: List[str] = field(default_factory=list)


def _emittedBy(mt, lr) -> Optional[Dict[int, int]]:
    from kika.endf.model_adapter.derive.reactions import LR_PRODUCTS
    from kika.hdf5.processing import _LIGHT_ZA, _PID_ZA, EMITTED_BY_MT, GAS_SERIES

    letters = EMITTED_BY_MT.get(mt)
    if 51 <= mt <= 91:
        out = {1: 1}
        for pid, n in LR_PRODUCTS.get(lr, {}).items():
            out[_PID_ZA[pid]] = out.get(_PID_ZA[pid], 0) + n
        return out
    if letters is None:
        letters = next((p for first, p in GAS_SERIES.items() if first <= mt <= first + 49), None)
    if letters is None:
        return None
    out: Dict[int, int] = {}
    for letter in letters:
        out[_LIGHT_ZA[letter]] = out.get(_LIGHT_ZA[letter], 0) + 1
    return out


def _conversion(pops, reaction, source) -> float:
    """Energy (eV) that the residual level gives to conversion electrons on its way down."""
    from kika.nuclear_data import model as m

    if pops is None or source is None:
        return 0.0
    levels = [p.pid for p in source.outputChannel.products if p.pid not in ("n", "photon") + _LIGHT_PARTICLES]
    return float(sum((line.decays - line.photons) * line.energy
                     for pid in levels if pid in pops for line in m.cascadeLines(pops, pid)))


def ledgerOf(reaction, evaluation, boost: Boost, *, A: float, Z: int, zaTarget: int, Q: float,
             Qbal, photons, gammas) -> ReactionLedger:
    """The ledger of one reaction of a processed suite (not MT5, capture or fission).

    ``Q`` is the reaction's QI and ``Qbal`` the Q its whole balance closes with (QM), in eV.
    ``photons`` holds its ``(yield, form)`` pairs and ``gammas`` their energy per reaction.
    """
    from kika.nuclear_data.model import Isotropic2d, zaFromPid
    from kika.processing.tabulation import TabulationContext

    grid, mt = boost.E, reaction.ENDF_MT
    notes: List[str] = []
    if mt == 2:
        Q = Qbal = 0.0  # some isomeric targets state the isomer's energy here (ENDF/B-VIII.1 I-132m1)
    neutrons = []
    for product in reaction.outputChannel.products:
        form = _distribution(product) if product.pid == "n" else None
        if form is not None:
            neutrons.append((_yield(product, grid), NEUTRON_REST_ENERGY,
                             momentsOf(form, boost, NEUTRON_REST_ENERGY, Q)))
    carried = _labEnergy(neutrons, boost)
    total = grid + Qbal
    source = evaluation.findReactionByENDF_MT(mt) if evaluation is not None else None
    lr = int(getattr(getattr(reaction, "provenance", None), "lr", 0) or 0)

    def closed(deposit, way, **more):
        return ReactionLedger(deposit, total - carried - gammas - deposit, way, carried, notes=notes, **more)

    def balance(why):
        notes.append(f"MT{mt}: {why}; its heat is the energy balance")
        return ReactionLedger(total - carried - gammas, np.zeros(len(grid)), "balance", carried, notes=notes)

    if mt == 2:
        return closed(grid - carried, "two-body")
    if 51 <= mt <= 90 and neutrons:
        if lr in (0, 31, 39, 40):
            return closed(grid + Q - carried + _conversion(evaluation.PoPs if evaluation else None, reaction, source),
                          "two-body")
        if set(_emittedBy(mt, lr)) != {1} and _emittedBy(mt, lr)[1] == 1:
            return closed(total - carried - gammas, "two-body")
        return balance(f"the level breaks up (LR={lr}) into particles it gives no distribution of")
    level = _levelParticle(mt)
    if level is not None:
        return closed(grid + Q + _conversion(evaluation.PoPs if evaluation else None, reaction, source), "two-body")

    heavy, residual, found = [], None, {1: 0.0}
    for y, _, _ in neutrons:
        found[1] = found[1] + float(np.max(y))
    for product in (source.outputChannel.products if source is not None else ()):
        if product.pid in ("n", "photon"):
            continue
        forms = product.distribution.forms if product.distribution is not None else {}
        form = forms.get("eval") or (next(iter(forms.values())) if forms else None)
        multiplicity = product.multiplicity.form if product.multiplicity is not None else None
        if form is None or multiplicity is None:
            continue
        za = zaFromPid(product.pid)
        try:
            table = _tabulateHeavy(form, TabulationContext(awr=A, zaTarget=zaTarget, mt=mt, Q=Q, pid=product.pid,
                                                           zaEmitted=za))
            if table is None:
                continue
            mass = _massRatio(product.pid, evaluation.PoPs) * NEUTRON_REST_ENERGY
            entry = (np.asarray(multiplicity.evaluate(grid), dtype=float), mass, momentsOf(table, boost, mass, Q))
        except (TypeError, ValueError, NotImplementedError) as exc:
            notes.append(f"MT{mt} {product.pid}: {type(form).__name__} not used ({exc})")
            continue
        found[za] = found.get(za, 0.0) + float(np.max(entry[0]))
        if product.pid in _LIGHT_PARTICLES:
            heavy.append(entry)
        else:
            residual = entry
    compound = zaTarget + 1
    expected = _emittedBy(mt, lr)
    if expected is None:
        return balance("its particles are not fixed by the MT")
    left = compound - sum(za * n for za, n in expected.items())
    light = heavy + neutrons
    if residual is None and abs(sum(za * n for za, n in found.items()) - compound) < 0.5:
        return closed(_labEnergy(heavy, boost), "stated")
    if any(abs(found.get(za, 0.0) - n) > 0.01 for za, n in expected.items()):
        return balance("a charged particle it emits has no distribution")
    photonMoments = [(y, 0.0, momentsOf(form, boost, 0.0, Q)) for y, form in photons]
    recoil = momentumRecoil(light + photonMoments, boost, Q)
    if residual is not None:
        own = _labEnergy([residual], boost)
        return closed(_labEnergy(heavy, boost) + own, "stated", momentum=recoil, stated=own)
    notes.append(f"MT{mt}: residual {left} not stated; its recoil from the momentum of what is emitted")
    return closed(_labEnergy(heavy, boost) + recoil, "momentum")


def _labEnergy(products, boost):
    out = np.zeros(len(boost.E))
    for y, mass, moments in products:
        T = boost.toLab(moments.energy, moments.forward, mass) if moments.cm else moments.energy
        out = out + y * T
    return out
