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

from kika.algebra import HISTOGRAM, LINLIN, legendre_moments

from .heating import (_GL4, _KEPT, _LIGHT_PARTICLES, _UNIT_YIELD, _analyticSpectrumMoment,
                      _isFlat, _levelParticle, _massRatio, _readHeld, _tabulateHeavy)
from .kinematics import Boost, NEUTRON_REST_ENERGY

__all__ = ["LISTED_TWICE", "Boost", "Moments", "ReactionLedger", "labEnergy", "ledgerOf", "meanLabEnergy", "momentsOf",
           "momentumRecoil"]

#: Provenance attribute, on the first product of a reaction that is listed twice: the whole list chosen, with
#: the particles that are not written.
LISTED_TWICE = "listedTwice"

#: Points in the incident fraction where a unit-base moment that does not scale is computed.
_CHEBYSHEV = 0.5 * (1.0 - np.cos(np.pi * (np.arange(12) + 0.5) / 12))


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


def _once(name, form, make):
    """``make()``, kept with what :func:`heatingOf` needs again on another grid or temperature."""
    kept = _KEPT.get()
    if kept is None:
        return make()
    if (name, id(form)) not in kept:
        kept[name, id(form)] = make(), form  # the form too: the key has its id
    return kept[name, id(form)][0]


def _regions(form, unitBase=False):
    """``[(tables, flat, unitBase), ...]`` of an XYs2d or Regions2d; a parametrised law is tabulated."""
    from kika.nuclear_data.model import Interpolation

    if not hasattr(form, "function1ds") and not hasattr(form, "function2ds"):
        form = form.toPointwise()
    if getattr(form, "function2ds", None):
        return [found for region in form.function2ds for found in _regions(region, unitBase)]
    qualifier = getattr(form, "interpolationQualifier", None)
    return [(list(form.function1ds), form.interpolation == Interpolation.flat,
             unitBase if qualifier is None else str(getattr(qualifier, "value", qualifier)) == "unitBase")]


def _meanCosine(table) -> float:
    x = np.asarray(table.xs, dtype=float)
    p = np.asarray(table.pdf if hasattr(table, "pdf") else table.ys, dtype=float)
    nd = int(getattr(table, "numberOfDiscrete", 0) or 0)
    total, value = float(p[:nd].sum()), float(np.sum(p[:nd] * x[:nd]))
    x, p = x[nd:], p[nd:]
    if len(x) > 1:
        zeroth, first = legendre_moments(x, p, HISTOGRAM if _isFlat(table) else LINLIN, 1)
        total, value = total + float(zeroth), value + float(first)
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


class _Tables:
    """A distribution given by tables, each region with its own law, and what its moments need again on another grid."""

    def __init__(self, regions, cosines):
        self.regions, self.known = [], {}
        start = 0
        for tables, flat, unitBase in regions:
            rules = [_Rule(t, c) for t, c in zip(tables, cosines[start:start + len(tables)])]
            self.regions.append((np.array([float(t.outerDomainValue) for t in tables]), rules, flat, unitBase))
            start += len(tables)

    def moments(self, grid, mass):
        """``(⟨T⟩, ⟨T²⟩, ⟨p_z⟩)`` on ``grid``."""
        out = np.zeros((3, len(grid)))
        for number, (energies, rules, flat, unitBase) in enumerate(self.regions):
            first, last = number == 0, number == len(self.regions) - 1
            inside = ((grid >= energies[0]) | first) & ((grid < energies[-1]) | last)
            if not np.any(inside):
                continue
            query = np.clip(grid[inside], energies[0], energies[-1])
            nodal = self._known((number, mass), lambda: np.array([r.moments(mass)[:, 0] for r in rules]).T)
            j = np.clip(np.searchsorted(energies, query, side="right") - 1, 0, max(len(energies) - 2, 0))
            if len(energies) == 1 or flat:
                out[:, inside] = nodal[:, np.clip(np.searchsorted(energies, query, side="right") - 1, 0, len(energies) - 1)]
                continue
            span = energies[j + 1] - energies[j]
            fraction = np.divide(query - energies[j], span, out=np.ones(len(query)), where=span > 0)
            value = (1.0 - fraction) * nodal[:, j] + fraction * nodal[:, j + 1]
            if unitBase:
                order = np.argsort(j, kind="stable")
                for at in np.split(order, np.flatnonzero(np.diff(j[order])) + 1):
                    i = int(j[at[0]])
                    if rules[i].width > 0.0 and rules[i + 1].width > 0.0:
                        value[:, at] = self._unitBase(number, i, fraction[at], mass)
            out[:, inside] = value
        return out

    def _known(self, key, make):
        if key not in self.known:
            self.known[key] = make()
        return self.known[key]

    def _unitBase(self, number, i, fraction, mass):
        """The moments of the unit-base mixture of tables ``i`` and ``i + 1`` at each ``fraction`` of the interval."""
        a, b = self.regions[number][1][i:i + 2]

        def exact(f):
            low, width = (1.0 - f) * a.low + f * b.low, (1.0 - f) * a.width + f * b.width
            return (1.0 - f) * a.moments(mass, low, width) + f * b.moments(mass, low, width)

        if len(fraction) <= len(_CHEBYSHEV):
            return self._known((number, i, mass, fraction.tobytes()), lambda: exact(fraction))

        # Smooth in the fraction: interpolated from its Chebyshev points, after taking out √width.
        def scale(f):
            return np.sqrt((1.0 - f) * a.width + f * b.width)

        def coefficients():
            values = exact(_CHEBYSHEV)
            values[2] = values[2] / scale(_CHEBYSHEV)
            return np.linalg.solve(np.polynomial.chebyshev.chebvander(2.0 * _CHEBYSHEV - 1.0, len(_CHEBYSHEV) - 1), values.T)

        out = (np.polynomial.chebyshev.chebvander(2.0 * fraction - 1.0, len(_CHEBYSHEV) - 1)
               @ self._known((number, i, mass), coefficients)).T
        out[2] *= scale(fraction)
        return out


def _cosineMeans(angular):
    """``[(incident energies, mean cosines, flat), ...]`` of each region of an angular distribution."""
    return [(np.array([float(t.outerDomainValue) for t in tables]), np.array([_meanCosine(t) for t in tables]), flat)
            for tables, flat, _ in _regions(angular)]


def _cosineOnGrid(angular, grid):
    if angular is None or type(angular).__name__ == "Isotropic2d":
        return np.zeros(len(grid))
    out = np.zeros(len(grid))
    regions = _once("mean cosines", angular, lambda: _cosineMeans(angular))
    for number, (energies, means, flat) in enumerate(regions):
        inside = ((grid >= energies[0]) | (number == 0)) & ((grid < energies[-1]) | (number == len(regions) - 1))
        out[inside] = _readHeld(energies, means, grid[inside], flat)
    return out


def momentsOf(form, boost: Boost, mass: float, Q: float, *, unitBase: bool = False) -> Moments:
    """The moments of one Monte Carlo form over ``boost.E``, for a product of rest energy ``mass`` (eV).

    ``unitBase`` is how tables with a plain INT=2 are read: ENDF-6 does not admit it for the particles of MF6.
    """
    from kika._constants import NEUTRON_MASS_AMU
    from kika.nuclear_data import model as m

    grid = boost.E
    zero = np.zeros(len(grid))
    if isinstance(form, m.DistributionMixture):
        out = Moments(zero, zero, zero, False)
        for term in form.weighted:
            weight = 1.0 if term.weight is None else np.asarray(term.weight.evaluate(grid), dtype=float)
            out = out.mixed(weight, momentsOf(term.functional, boost, mass, Q, unitBase=unitBase))
        return out
    cm = form.productFrame == m.Frame.centerOfMass
    energy = getattr(form, "energy", None)
    if isinstance(form, m.AngularTwoBody) or isinstance(energy, m.LevelEnergy):
        T, p = boost.twoBody(Q, mass)
        return Moments(T, T * T, p * _cosineOnGrid(form.angular, grid), True)
    if isinstance(form, m.KalbachMann):
        tables = _once("tables", form, lambda: _Tables(_regions(form.f, unitBase), [
            _kalbachCosine(r, a) for r, a in zip(m.toEndfTab2(form.r)[0], m.toEndfTab2(form.a)[0])]))
        return Moments(*tables.moments(grid, mass), cm)
    if isinstance(form, m.EnergyAngularMC):
        tables = _once("tables", form, lambda: _Tables(_regions(form.energy, unitBase), [
            _linearCosine(np.array([_meanCosine(u) for u in surface.function1ds]))
            for surface in form.energyAngular.function2ds]))
        return Moments(*tables.moments(grid, mass), cm)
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
    tables = _once("tables", form, lambda: _spectrumTables(_regions(energy, unitBase)))
    T, square, p = tables.moments(grid, mass)
    return Moments(T, square, p * _cosineOnGrid(form.angular, grid), cm)


def _spectrumTables(regions):
    return _Tables(regions, [_unitCosine] * sum(len(tables) for tables, _, _ in regions))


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
    """Mean lab energy (eV) of a residual the evaluation does not state, from the momentum of the rest (``(yield, rest energy, Moments)``)."""
    forward, square = momentumLeft(emitted, boost)
    mass = boost.masses - Q
    for y, m, _ in emitted:
        mass = mass - y * m
    return recoilEnergy(forward, square, mass, boost)


def recoilEnergy(forward, square, mass, boost: Boost) -> np.ndarray:
    """Mean lab energy (eV) of what is left, of rest energy ``mass``, with the momenta of :func:`momentumLeft`."""
    T = square / (np.sqrt(mass * mass + square) + mass)
    return boost.toLab(T, -forward, mass)


def momentumLeft(emitted: Sequence[tuple], boost: Boost):
    """``(⟨p_z⟩, ⟨P²⟩)`` of what the products ``(yield, rest energy, Moments)`` of a reaction take, in the centre of mass.

    With U the mean sum of their momenta, ``⟨P²⟩ = U² + Σ_i ρ_i ⟨|p_i - ⟨p_i⟩|²⟩``: each leaves symmetrically
    from what emits it, so the others share its recoil and ``ρ_i = 1 - Σ_{j≠i} m_j / (M - m_i)``, M the
    compound's mass. Exact for one particle, the mean over both orders for two.
    """
    spread, forward = np.zeros(len(boost.E)), np.zeros(len(boost.E))
    for i, (y, m, moments) in enumerate(emitted):
        T, p = moments.energy, moments.forward
        second = moments.square
        if not moments.cm and m > 0:
            T, p = boost.toCM(T, p, m)
            second = second * np.divide(T, moments.energy, out=np.ones_like(T), where=moments.energy > 0) ** 2
        others = (sum((yj * mj for j, (yj, mj, _) in enumerate(emitted) if j != i), 0.0)
                  + np.clip(y - 1.0, 0.0, None) * m)
        own = np.where(y >= 1.0, y * p * p, (y * p) ** 2)
        spread = spread + (1.0 - others / (boost.masses - m)) * (y * (second + 2.0 * m * T) - own)
        forward = forward + y * p
    return forward, np.clip(forward * forward + spread, 0.0, None)


# ----------------------------------------------------------------------
# One reaction
# ----------------------------------------------------------------------

@dataclass
class ReactionLedger:
    """What one reaction leaves and what it does not account for, in eV per reaction.

    ``deposit`` is the energy of its charged particles and residual, ``defect`` what is
    left of ``E + Q`` after them, the neutrons and the photons. ``way`` says how the
    residual was had: ``"two-body"``, ``"stated"``, ``"momentum"`` or, when a charged
    particle has no distribution to take it from, ``"balance"`` (its defect is zero; ``why``).
    """

    deposit: np.ndarray
    defect: np.ndarray
    way: str
    neutrons: np.ndarray
    #: The recoil alone, by momentum, where the evaluation states it too: a check.
    momentum: Optional[np.ndarray] = None
    stated: Optional[np.ndarray] = None
    notes: List[str] = field(default_factory=list)
    why: str = ""
    #: The part of ``deposit`` closed by difference, which photons stated elsewhere can take.
    free: Optional[np.ndarray] = None


def _emittedBy(mt, lr) -> Optional[Dict[int, int]]:
    from kika.nuclear_data.model.endf_conversion import LR_PRODUCTS

    from .gas_production import _LIGHT_ZA, _PID_ZA, EMITTED_BY_MT, GAS_SERIES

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


def residualMassNumber(mt, lr, zaTarget) -> Optional[int]:
    """Mass number left by the particles the MT emits; ``None`` where the MT does not fix them."""
    emitted = _emittedBy(mt, lr)
    return None if emitted is None else (zaTarget + 1 - sum(za * n for za, n in emitted.items())) % 1000


def _conversion(pops, reaction, source) -> float:
    """Energy (eV) that the residual level gives to conversion electrons on its way down."""
    from kika.nuclear_data import model as m

    if pops is None or source is None:
        return 0.0
    levels = [p.pid for p in source.outputChannel.products if p.pid not in ("n", "photon") + _LIGHT_PARTICLES]
    return float(sum((line.decays - line.photons) * line.energy
                     for pid in levels if pid in pops for line in m.cascadeLines(pops, pid)))


def statedProducts(reaction, source) -> list:
    """The products ``source`` states; where it lists them twice, the list that the tables carry."""
    written = [] if reaction.outputChannel is None else list(reaction.outputChannel.products)
    for product in written:
        chosen = (getattr(getattr(product, "provenance", None), "attributes", None) or {}).get(LISTED_TWICE)
        if chosen:
            return chosen
    return [] if source is None else list(source.outputChannel.products)


def ledgerOf(reaction, evaluation, boost: Boost, *, A: float, zaTarget: int, Q: float,
             Qbal, neutrons: Sequence[tuple], photons: Sequence[tuple], lr: int = 0) -> ReactionLedger:
    """The ledger of one reaction of a processed suite (not MT5, capture or fission).

    ``Q`` is the reaction's QI and ``Qbal`` the Q its whole balance closes with (QM), in eV.
    ``neutrons`` and ``photons`` hold ``(yield, rest energy, Moments)`` of each it emits, and
    ``lr`` is MF3's flag of how the residual breaks up (1: into products the evaluation states).
    """
    from kika.nuclear_data.model import zaFromPid
    from kika.processing.tabulation import TabulationContext

    grid, mt = boost.E, reaction.ENDF_MT
    notes: List[str] = []
    if mt == 2:
        Q = Qbal = 0.0  # some isomeric targets state the isomer's energy here (ENDF/B-VIII.1 I-132m1)
    gammas = sum((y * moments.energy for y, _, moments in photons), np.zeros(len(grid)))
    carried = labEnergy(neutrons, boost)
    total = grid + Qbal
    source = evaluation.findReactionByENDF_MT(mt) if evaluation is not None else None

    def closed(deposit, way, **more):
        return ReactionLedger(deposit, total - carried - gammas - deposit, way, carried, notes=notes, **more)

    def balance(why):
        deposit = total - carried - gammas
        return ReactionLedger(deposit, np.zeros(len(grid)), "balance", carried, notes=notes, why=why,
                              free=np.clip(deposit, 0.0, None))

    if mt == 2:
        return closed(grid - carried, "two-body")
    if 51 <= mt <= 90 and neutrons and lr != 1:
        if lr in (0, 31, 39, 40):
            return closed(grid + Q - carried + _conversion(evaluation.PoPs if evaluation else None, reaction, source),
                          "two-body")
        if set(_emittedBy(mt, lr)) != {1} and _emittedBy(mt, lr)[1] == 1:
            return closed(total - carried - gammas, "two-body", free=np.clip(Qbal - Q - gammas, 0.0, None))
        return balance("a level breaks up into particles without a distribution")
    level = _levelParticle(mt)
    if level is not None and lr != 1:
        return closed(grid + Q + _conversion(evaluation.PoPs if evaluation else None, reaction, source), "two-body")

    heavy, residual, found, silent = [], None, {1: 0.0}, False
    for y, _, _ in neutrons:
        found[1] = found[1] + float(np.max(y))
    for product in statedProducts(reaction, source):
        if product.pid in ("n", "photon"):
            continue
        forms = product.distribution.forms if product.distribution is not None else {}
        form = forms.get("eval") or (next(iter(forms.values())) if forms else None)
        multiplicity = product.multiplicity.form if product.multiplicity is not None else None
        if form is None or multiplicity is None:
            silent = silent or product.pid in _LIGHT_PARTICLES
            continue
        za = zaFromPid(product.pid)
        try:
            table = _tabulateHeavy(form, TabulationContext(awr=A, zaTarget=zaTarget, mt=mt, Q=Q, pid=product.pid,
                                                           zaEmitted=za))
            if table is None:
                silent = silent or product.pid in _LIGHT_PARTICLES
                continue
            mass = _massRatio(product.pid, evaluation.PoPs) * NEUTRON_REST_ENERGY
            entry = (np.asarray(multiplicity.evaluate(grid), dtype=float), mass, momentsOf(table, boost, mass, Q, unitBase=True))
        except (TypeError, ValueError, NotImplementedError) as exc:
            notes.append(f"MT{mt} {product.pid}: {type(form).__name__} not used ({exc})")
            silent = silent or product.pid in _LIGHT_PARTICLES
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
    more = {za: n - expected.get(za, 0) for za, n in found.items() if za < 2005}
    if lr == 1 and (silent or max(more.values()) < 1e-6):
        return balance("its residual breaks up into particles without a distribution")
    light = [*heavy, *neutrons]
    if residual is None and abs(sum(za * n for za, n in found.items()) - compound) < 0.5:
        return closed(labEnergy(heavy, boost), "stated")
    if any(found.get(za, 0.0) - n < -0.01 or (lr != 1 and found.get(za, 0.0) - n > 0.01) for za, n in expected.items()):
        return balance("a charged particle it emits has no distribution")
    recoil = momentumRecoil([*light, *photons], boost, Q)
    if residual is not None:
        own = labEnergy([residual], boost)
        return closed(labEnergy(heavy, boost) + own, "stated", momentum=recoil, stated=own)
    return closed(labEnergy(heavy, boost) + recoil, "momentum")


def meanLabEnergy(form, grid, *, awr: float, awp: float, Q: float) -> np.ndarray:
    """Mean lab energy (eV) of one particle of ``awp`` neutron masses emitted as ``form`` says; tables with INT=2 by unit base."""
    boost, mass = Boost(grid, awr), awp * NEUTRON_REST_ENERGY
    return labEnergy([(np.ones(len(boost.E)), mass, momentsOf(form, boost, mass, Q, unitBase=True))], boost)


def labEnergy(products: Sequence[tuple], boost: Boost) -> np.ndarray:
    """Mean lab energy (eV per reaction) of the products ``(yield, rest energy, Moments)``."""
    out = np.zeros(len(boost.E))
    for y, mass, moments in products:
        T = boost.toLab(moments.energy, moments.forward, mass) if moments.cm else moments.energy
        out = out + y * T
    return out
