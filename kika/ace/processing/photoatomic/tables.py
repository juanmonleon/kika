"""A photo-atomic evaluation and its atomic relaxation → the blocks of an EPRDATA table.

The photon and relaxation blocks of a :class:`~kika.ace.classes.photoatomic.PhotoatomicAce`
(Hughes, LA-UR-13-27377; the NXS(6) = 3 layout of eprdata14/25), computed from
the model: the photo-atomic ``reactionSuite`` (MF23/MF27) and the relaxation PoPs
(MF28). The fluorescence block (:func:`_fluorescence`) is adapted from dryad, the code
of NJOY3 that writes LANL's eprdata25 (see ``NOTICE``). The order of the relaxation
transitions follows dryad's ``createSubshellTransitionDataBlock``.

**Energy grid.** The multiset union of every MF23 grid: a value repeated in any
table (an absorption edge) is repeated in the union, and a table that starts or
stops at a non-zero value later or earlier than the union gets its end point
repeated, so every edge is a step. At a repeated energy the first copy holds the
value below, the second the value above. Cross sections are evaluated lin-lin
(every MF23 table of ENDF/B-VIII.1 is lin-lin). The photo-electric column is the
sum of the subshells and the pair column MT515 + MT517, not the evaluated
MT522 and MT516.

**Relaxation.** A subshell's transition probabilities are normalised to one;
the radiative ones are listed first, by the subshell the vacancy moves to, then
the non-radiative ones by the two subshells. A transition's energy is the
difference of binding energies (radiative E_i − E_j; non-radiative
E_i − E_j − E_k), as GNDS defines it: ENDF's ETR is not used.

**Heating numbers** (LHNM), per collision:
``H = [σ_inc (E − Ē_inc − X_C) + σ_pair (E − 2mc²) + Σ_s σ_s (E − X_s)] / σ_tot``, with
Ē_inc the mean energy of the Compton-scattered photon, X_s the expected x-ray
energy of the whole relaxation cascade from a vacancy in subshell s
(:func:`cascadeXrayEnergies`) and X_C its mean over the electrons struck. Ē_inc and
X_C are those of the collision the transport samples, off a bound and moving
electron: the free electron's Ē (Klein-Nishina times the incoherent scattering
function) corrected by :func:`~.incoherent.bindingShift`. What
the cascade radiates leaves as photons the transport follows; the rest is
deposited. The fluorescence block (JFLO) keeps NJOY's ``alax`` model
(:func:`_fluorescence`), which is what codes without the relaxation data sample.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from kika.algebra import LINLIN, evaluate, refine, sample_on_union, union
from kika.algebra.arithmetic import domain_steps
from kika.ace.classes.photoatomic import ComptonProfile, PhotoatomicAce, RelaxationTransitionAce

from .coherent import coherentNodes
from .compton import comptonShells
from .incoherent import bindingShift

__all__ = ["photoatomicData", "photoatomicTable", "PhotoatomicData", "PhotoatomicNotes", "ELECTRON_REST_ENERGY", "unionGrid", "refinedGrid",
           "LOGLOG_RTOL", "cascadeXrayEnergies"]

#: m_e c² in eV: CODATA 2022 electron mass, as NJOY3 evaluates it (5.485799090441e-4 amu).
ELECTRON_REST_ENERGY = 510998.95069304795
#: (1e-10 e / h / c): x = sin(θ/2)/λ in 1/Å per eV of photon energy.
_X_PER_EV = 1.0e-10 * 1.602176634e-19 / 6.62607015e-34 / 299792458.0
_FIRST_SUBSHELL_MT = 534


@dataclass
class PhotoatomicNotes:
    """What the table builder did that a user should know.

    Attributes
    ----------
    compton : list of str
        The messages of the Compton-shell matching: each BMM shell dropped and each
        subshell joined to a sibling or left without a profile.
    nonPositiveTransitions : int
        The number of relaxation transitions whose energy, computed from the
        binding energies, is not positive. They are written as they come out.
    unboundBelow : float
        The energy in eV below which no electron can be struck in the impulse
        approximation: there the heating counts the collision off a free electron.
    forgivenPanels : int
        The number of panels of the coherent form factor accepted by the floor of
        their test (:func:`~.coherent.coherentNodes`).
    """

    compton: List[str] = field(default_factory=list)
    nonPositiveTransitions: int = 0
    unboundBelow: float = 0.0
    forgivenPanels: int = 0


@dataclass
class PhotoatomicData:
    """The photon and relaxation data of an element on one energy grid, in no file format.

    Energies are in eV, cross sections in barns and x in 1/Å.

    Attributes
    ----------
    z : int
        The atomic number.
    target : str
        The target the evaluation names.
    awr : float or None
        The atomic weight ratio its provenance states.
    energies : numpy.ndarray
        The grid; an energy is repeated where a cross section steps.
    coherent, incoherent, pairElectron, pairNuclear, photoelectric : numpy.ndarray
        The cross sections on ``energies``.
    subshellPhotoelectric : dict
        The cross section of each subshell on ``energies``, by its designator.
    deposited : numpy.ndarray
        The energy deposited locally times the total cross section, in eV b.
    incoherentX, scatteringFunction : numpy.ndarray
        The incoherent scattering function S(x), as tabulated.
    coherentX, formFactor : numpy.ndarray
        The form factor F(x) on the nodes of :func:`~.coherent.coherentNodes`.
    integratedFormFactor : numpy.ndarray
        The integral of F² over x² from 0 to each node, divided by Z².
    realAnomalousFactor, imaginaryAnomalousFactor
        The anomalous factors of the evaluation, or None.
    comptonShells : list of ~kika.ace.processing.photoatomic.compton.ComptonShell
        One per subshell, in the order of ``subshells``.
    subshells : list
        Each subshell's designator, electrons, binding energy and transitions.
    notes : PhotoatomicNotes
        What the build did that a user should know.
    """

    z: int
    target: str
    awr: Optional[float]
    energies: np.ndarray
    coherent: np.ndarray
    incoherent: np.ndarray
    pairElectron: np.ndarray
    pairNuclear: np.ndarray
    photoelectric: np.ndarray
    subshellPhotoelectric: Dict[int, np.ndarray]
    deposited: np.ndarray
    incoherentX: np.ndarray
    scatteringFunction: np.ndarray
    coherentX: np.ndarray
    formFactor: np.ndarray
    integratedFormFactor: np.ndarray
    realAnomalousFactor: object
    imaginaryAnomalousFactor: object
    comptonShells: list
    subshells: list
    notes: PhotoatomicNotes


# ---------------------------------------------------------------------------
# Tables on the union grid
# ---------------------------------------------------------------------------

def _trimmed(x, y):
    """A table with a step at either end loses the outer point of it."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size > 1 and x[0] == x[1]:
        x, y = x[1:], y[1:]
    if x.size > 1 and x[-1] == x[-2]:
        x, y = x[:-1], y[:-1]
    return x, y


def unionGrid(tables) -> np.ndarray:
    """The union of ``[(x, y), ...]``: a value as often as the table repeating it most,
    and the start (end) of a table that opens (closes) on a non-zero value inside the
    union repeated, so the opening is a step.

    Parameters
    ----------
    tables : list of tuple
        ``(x, y)`` pairs of numpy arrays: increasing abscissae (a value may be
        repeated to make a step) and their ordinates.

    Returns
    -------
    numpy.ndarray
        The sorted union grid. A value is repeated only when a table repeats it or
        a table opens or closes on it at a non-zero value.
    """
    lo = min(float(x[0]) for x, _ in tables)
    hi = max(float(x[-1]) for x, _ in tables)
    return union([x for x, _ in tables], [s for x, y in tables for s in domain_steps(x, y, lo, hi)])


#: How far log-log (what MCNP and OpenMC read between nodes) may stray from the
#: lin-lin the evaluation states: the tolerance of the rest of the processing.
LOGLOG_RTOL = 1.0e-3


def _openings(grid, columns, rtol=LOGLOG_RTOL):
    """A node at a + √rtol·(b − a) in every interval where a column opens from 0 (no step).

    Log-log cannot read a zero; the transport puts an infinitesimal there, so the
    first sub-interval loses its lin-lin area, which this bounds to rtol of the interval's.
    """
    a, b = grid[:-1], grid[1:]
    new = []
    for y in columns:
        opens = (b > a) & (y[:-1] == 0.0) & (y[1:] > 0.0)
        new.append(a[opens] + np.sqrt(rtol) * (b[opens] - a[opens]))
    return np.concatenate(new) if new else np.empty(0)


def refinedGrid(tables, columnsOf) -> np.ndarray:
    """The union grid with nodes added until every column reads log-log within ``LOGLOG_RTOL``.

    ``tables`` are the ``(x, y)`` the union is made of. Every node of the union is kept.

    Parameters
    ----------
    tables : list of tuple
        The ``(x, y)`` pairs of :func:`unionGrid`.
    columnsOf : callable
        ``columnsOf(grid, read)`` returns the list of columns the transport
        interpolates, at the energies ``grid``; it reads a table there with
        ``read(x, y)``.

    Returns
    -------
    numpy.ndarray
        The refined grid, sorted. Where a column opens from zero without a step,
        a node is added at a fraction sqrt(``LOGLOG_RTOL``) of the interval first.

    Raises
    ------
    ~kika.algebra.refine.RefinementError
        If an interval still misses the tolerance when it cannot be split.
    """
    def logarithms(g, read):
        values = np.array(columnsOf(g, read))
        return np.log(np.where(values > 0.0, values, np.nan)).T

    def exceeds(actual, chord):
        return np.nan_to_num(np.abs(np.expm1(chord - actual)) / LOGLOG_RTOL)

    def onNodes(g):
        return lambda x, y: sample_on_union(x, y, LINLIN, g)

    def probe(q, _):
        g = np.exp(q)
        return logarithms(g, lambda x, y: evaluate(x, y, LINLIN, g))

    grid = unionGrid(tables)
    grid = np.sort(np.concatenate((grid, _openings(grid, columnsOf(grid, onNodes(grid))))))
    start = np.log(grid)
    nodes = refine(start, logarithms(grid, onNodes(grid)), probe, exceeds).x
    return np.sort(np.concatenate((grid, np.exp(nodes[~np.isin(nodes, start)]))))


def _table(reaction):
    x, y, regions = reaction.crossSection["eval"].toEndfRegions()
    if any(int(law) != 2 for _, law in regions):
        raise ValueError(f"MT{reaction.ENDF_MT} is not lin-lin; photo-atomic tables are written lin-lin")
    return _trimmed(x, y)


# ---------------------------------------------------------------------------
# Relaxation
# ---------------------------------------------------------------------------

@dataclass
class _Transition:
    subj: int
    subk: int
    energy: float
    probability: float


@dataclass
class _Subshell:
    designator: int
    label: str
    electrons: float
    binding: float
    transitions: List[_Transition]

    def radiative(self):
        return [t for t in self.transitions if t.subk == 0]

    def totalRadiative(self):
        return sum(t.probability for t in self.radiative())

    def averageRadiative(self, lo=None, hi=None):
        rad = [t for t in self.radiative() if (lo is None or t.subj >= lo) and (hi is None or t.subj <= hi)]
        p = sum(t.probability for t in rad)
        return p, (sum(t.energy * t.probability for t in rad) / p if p else 0.0)


def _relaxation(pops, notes: PhotoatomicNotes) -> Tuple[int, List[_Subshell]]:
    from kika.nuclear_data.model import subshellDesignator

    elements = [e for e in pops.chemicalElements.values() if getattr(e, "atomic", None) is not None]
    if len(elements) != 1:
        raise ValueError("the relaxation PoPs must carry one element with atomic data")
    element = elements[0]
    configurations = element.atomic.configurations
    binding = {c.subshell: float(c.bindingEnergy.value) for c in configurations}
    out = []
    for c in sorted(configurations, key=lambda c: c.designator):
        rad, nonrad = [], []
        modes = c.decayData.decayModes.decayModes if c.decayData is not None else []
        for mode in modes:
            products = mode.decayPath.decays[0].products
            vacancy = next(p.pid for p in products if "{" in p.pid)
            labels = vacancy[vacancy.index("{") + 1:-1].split(",")
            missing = [label for label in labels if label not in binding]
            if missing:
                raise ValueError(f"a transition filling {c.subshell} leaves a vacancy in {missing}, which the "
                                 f"relaxation data states no binding energy for")
            j = subshellDesignator(labels[0])
            if len(labels) == 1:
                rad.append(_Transition(j, 0, binding[c.subshell] - binding[labels[0]], float(mode.probability)))
            else:
                k = subshellDesignator(labels[1])
                e = binding[c.subshell] - binding[labels[0]] - binding[labels[1]]
                nonrad.append(_Transition(j, k, e, float(mode.probability)))
        rad.sort(key=lambda t: t.subj)
        nonrad.sort(key=lambda t: (t.subj, t.subk))
        total = sum(t.probability for t in rad) + sum(t.probability for t in nonrad)
        for t in rad + nonrad:
            t.probability = t.probability / total
            if t.energy <= 0.0:
                notes.nonPositiveTransitions += 1
        out.append(_Subshell(c.designator, c.subshell, float(c.electronNumber), binding[c.subshell], rad + nonrad))
    return element.Z, out


# ---------------------------------------------------------------------------
# Incoherent mean outgoing energy
# ---------------------------------------------------------------------------

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
#: Extra breaks in x, ratio 1.2 from 1e-8 to 1e14 1/Å: the S table's nodes alone can
#: leave a piece where E'(x) spans orders of magnitude (a table that stops short).
_GEOMETRIC = np.geomspace(1.0e-8, 1.0e14, int(np.ceil(np.log(1.0e22) / np.log(1.2))) + 1)


def _breaks(sx):
    return np.unique(np.concatenate((sx, _GEOMETRIC)))


def _incoherentMean(energies: np.ndarray, sx: np.ndarray, sy: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Ē' of Compton scattering weighted by S(x), at each incident energy (eV).

    ∫E' f dE' / ∫ f dE' over [E/(1+2k), E], f = S(x) (1 + μ² + k k' (1−μ)²) (the
    Klein-Nishina dσ/dE' up to a constant), integrated in x, where S is lin-lin:
    16-point Gauss-Legendre on every interval of the S table, each also cut at a
    geometric ladder in x (ratio 1.2), which is exact to rounding for the smooth factors.
    """
    mc2 = ELECTRON_REST_ENERGY
    out = np.zeros(energies.size)
    xmax_tab = sx[-1]
    for start in range(0, energies.size, chunk):
        e = energies[start:start + chunk]
        k = e / mc2
        # x at the Compton edge (μ = −1): 1 − μ = 2
        xtop = _X_PER_EV * e * np.sqrt(0.5 * 2.0)
        num = np.zeros(e.size)
        den = np.zeros(e.size)
        bounds = np.concatenate((_breaks(sx), [np.inf]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            lo = np.minimum(a, xtop)
            hi = np.minimum(b, xtop)
            live = hi > lo
            if not live.any():
                continue
            h = 0.5 * (hi - lo)
            m = 0.5 * (hi + lo)
            x = m[:, None] + h[:, None] * _GL_X[None, :]
            # E'(x): 1/E' = 1/E + 2 x² / (c E)² / mc²
            ce = (_X_PER_EV * e)[:, None]
            inv = 1.0 / e[:, None] + 2.0 * (x / ce) ** 2 / mc2
            ep = 1.0 / inv
            kp = ep / mc2
            mu = 1.0 + 1.0 / k[:, None] - 1.0 / kp
            s = evaluate(sx, sy, LINLIN, np.minimum(x, xmax_tab), "hold")
            f = s * (1.0 + mu * mu + k[:, None] * kp * (1.0 - mu) ** 2)
            jac = ep * ep * 4.0 * x / (ce * ce * mc2)          # |dE'/dx|
            w = (h[:, None] * _GL_W[None, :]) * jac * live[:, None]
            num += (w * f * ep).sum(axis=1)
            den += (w * f).sum(axis=1)
        out[start:start + chunk] = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), e)
    return out


# ---------------------------------------------------------------------------
# Fluorescence (NJOY's alax model, as eprdata25 writes it)
# ---------------------------------------------------------------------------

def _isClose(a, b):
    eps = np.finfo(float).eps
    return a == b or abs(a - b) < max(100 * eps * (abs(a) + abs(b)), 100 * eps)


def _edgeRatio(binding: Optional[float], grid, pe) -> float:
    if binding is None:
        return 0.0
    for i in np.flatnonzero(grid[1:] == grid[:-1]):
        if _isClose(binding, grid[i]):
            return pe[i] / pe[i + 1]
    return 0.0


def _fluorescence(z: int, shells: List[_Subshell], grid, pe):
    """``(edges, ejection probabilities, yields, energies)`` of the alax model, in eV (dryad; ``NOTICE``)."""
    by = {s.designator: s for s in shells}
    K, L1, L2, L3 = (by[d].binding if d in by else 0.0 for d in (1, 2, 3, 4))
    Lbar = (L1 + L2 + L3) / 3.0
    rK = _edgeRatio(by[1].binding if 1 in by else None, grid, pe)
    r1 = _edgeRatio(by[2].binding if 2 in by else None, grid, pe)
    r2 = _edgeRatio(by[3].binding if 3 in by else None, grid, pe)
    r3 = _edgeRatio(by[4].binding if 4 in by else None, grid, pe)
    rL = r1 * r2 * r3
    k = by.get(1)
    PK = k.totalRadiative() if k else 0.0
    _, EK = k.averageRadiative() if k else (0.0, 0.0)

    def single(subj):
        if k is None:
            return 0.0, 0.0
        for t in k.radiative():
            if t.subj == subj:
                return t.probability, t.energy
        return 0.0, 0.0

    p2, e2 = single(3)
    p3, e3 = single(4)
    pM = eM = pO = eO = 0.0
    if k is not None and z >= 37:
        pM, eM = k.averageRadiative(5, 9)
        pO, eO = k.averageRadiative(10, 39)
    elif k is not None and 20 <= z <= 36:
        pO, eO = k.averageRadiative(5, 39)
    PL = EL = 0.0
    if z > 30:
        w1 = (r2 * r3 - rL) / (1 - rL)
        w2 = (r3 - r2 * r3) / (1 - rL)
        w3 = (1 - r3) / (1 - rL)
        P = [by[d].totalRadiative() if d in by else 0.0 for d in (2, 3, 4)]
        E = [by[d].averageRadiative()[1] if d in by else 0.0 for d in (2, 3, 4)]
        PL = P[0] * w1 + P[1] * w2 + P[2] * w3
        EL = (E[0] * P[0] * w1 + E[1] * P[1] * w2 + E[2] * P[2] * w3) / PL if PL else 0.0
    if z <= 11:
        edges = probs = yields = lines = []
    elif z <= 19:
        edges, probs, yields, lines = [K, K], [rK, 1.0], [0.0, (1 - rK) * PK], [0.0, EK]
    elif z <= 30:
        f = (1 - rK) / (p3 + p2 + pO)
        edges = [K] * 4
        probs = [rK, rK + f * p3, rK + f * (p3 + p2), 1.0]
        yields = [0.0, (1 - rK) * p3, (1 - rK) * (p3 + p2), (1 - rK) * (p3 + p2 + pO)]
        lines = [0.0, e3, e2, eO]
    elif z <= 36:
        t = rK * (p2 + p3 + pO) / (1 - rK)
        b, g = (1 - rL) * PL, (1 - rK) / rK
        edges = [Lbar, Lbar, K, K, K]
        probs = [rL, 1.0, 1 + p3 / t, 1 + (p3 + p2) / t, 1 / rK]
        yields = [0.0, b, b + g * p3, b + g * (p3 + p2), b + g * (p3 + p2 + pO)]
        lines = [0.0, EL, e3, e2, eO]
    else:
        t = rK * (p2 + p3 + pM + pO) / (1 - rK)
        b, g = (1 - rL) * PL, (1 - rK) / rK
        edges = [Lbar, Lbar, K, K, K, K]
        probs = [rL, 1.0, 1 + p3 / t, 1 + (p3 + p2) / t, 1 + (p3 + p2 + pM) / t, 1 / rK]
        yields = [0.0, b, b + g * p3, b + g * (p3 + p2), b + g * (p3 + p2 + pM), b + g * (p3 + p2 + pM + pO)]
        lines = [0.0, EL, e3, e2, eM, eO]
    return (np.asarray(edges, float), np.asarray(probs, float), np.asarray(yields, float),
            np.asarray(lines, float))


# ---------------------------------------------------------------------------
# Heating: the x-rays of the relaxation cascade leave, the rest stays
# ---------------------------------------------------------------------------

def cascadeXrayEnergies(shells: List[_Subshell]) -> Dict[int, float]:
    """The expected x-ray energy, in eV, of the whole relaxation cascade from a vacancy in each subshell.

    ``X(s) = Σ_t p_t [E_t + X(j)]`` over the radiative transitions and
    ``Σ_t p_t [X(j) + X(k)]`` over the non-radiative ones. A vacancy in a subshell
    with no transitions is filled without radiation, so its energy stays local
    (X = 0); a radiative line of non-positive energy carries nothing.
    """
    by = {s.designator: s for s in shells}
    memo: Dict[int, float] = {}

    def X(d: int) -> float:
        if d not in memo:
            total = 0.0
            for t in by[d].transitions if d in by else []:
                if t.subk == 0:
                    total += t.probability * (max(t.energy, 0.0) + X(t.subj))
                else:
                    total += t.probability * (X(t.subj) + X(t.subk))
            memo[d] = total
        return memo[d]

    return {s.designator: X(s.designator) for s in shells}


#: Energies per decade at which the effect of binding on the incoherent deposit is computed.
_PER_DECADE = 40
#: Energies per decade of the free electron's part where only the grid is being chosen: within 2e-5 of it.
_PROBES_PER_DECADE = 200


def _incoherentDeposit(lowest, highest, sx, sy, compton, xray, notes: PhotoatomicNotes):
    """``(deposit, near)``: functions of energies in [lowest, highest] giving what an incoherent collision
    leaves, its x-rays taken off. ``near`` interpolates the part ``deposit`` integrates at each energy."""
    lo, hi = np.log(lowest), np.log(highest)

    def ladder(perDecade):
        return np.linspace(lo, hi, int(np.ceil((hi - lo) / np.log(10.0) * perDecade)) + 1)

    u = ladder(_PER_DECADE)
    scattering = lambda e, turn: evaluate(sx, sy, LINLIN, _X_PER_EV * e * np.sqrt(0.5 * turn), "hold")  # noqa: E731
    shift = bindingShift(np.exp(u), ELECTRON_REST_ENERGY, scattering, compton, xray)
    struck = np.isfinite(shift)
    if not struck.all():
        notes.unboundBelow = float(np.exp(u[~struck][-1]))
    shift = np.where(struck, shift, 0.0)
    v = ladder(_PROBES_PER_DECADE)
    free = 1.0 - _incoherentMean(np.exp(v), sx, sy) / np.exp(v)

    def deposit(e):
        return e * (1.0 + evaluate(u, shift, LINLIN, np.log(e), "hold")) - _incoherentMean(e, sx, sy)

    def near(e):
        return e * (evaluate(v, free, LINLIN, np.log(e), "hold") + evaluate(u, shift, LINLIN, np.log(e), "hold"))

    return deposit, near


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def photoatomicData(photoat, relaxation) -> PhotoatomicData:
    """The photon and relaxation data of ``photoat`` and ``relaxation`` on one energy grid.

    The energy grid is the union of the evaluation's grids (eprdata25's) with
    nodes added where a table read log-log, as the transport reads it, would
    miss the lin-lin data by more than ``LOGLOG_RTOL`` (:func:`refinedGrid`).

    Parameters
    ----------
    photoat : ReactionSuite
        The photo-atomic evaluation (projectile ``photon``, interaction ``atomic``),
        with every cross section lin-lin and energies in eV.
    relaxation : ~kika.nuclear_data.model.pops.PoPs
        The element's atomic-relaxation data; one element with atomic data.

    Returns
    -------
    PhotoatomicData

    Raises
    ------
    ValueError
        If ``photoat`` is not a photo-atomic suite, a cross section is not
        lin-lin, ``relaxation`` does not carry exactly one element with atomic
        data or states no binding energy for a vacancy, the relaxation subshells
        are not the photo-ionisation subshells of ``photoat``, or the grid cannot
        be refined (see :func:`refinedGrid`).
    """
    from kika.nuclear_data.model import ATOMIC_INTERACTION

    if getattr(photoat, "interaction", None) != ATOMIC_INTERACTION or photoat.projectile != "photon":
        raise ValueError("photoat must be a photo-atomic reactionSuite (projectile photon, interaction 'atomic')")
    notes = PhotoatomicNotes()
    reactions = {r.ENDF_MT: r for r in list(photoat.reactions) + list(photoat.sums) if r.ENDF_MT is not None}
    tables = {mt: _table(r) for mt, r in sorted(reactions.items())}
    subshellMts = sorted(mt for mt in tables if mt >= _FIRST_SUBSHELL_MT)

    z, shells = _relaxation(relaxation, notes)
    if [s.designator for s in shells] != [mt - 533 for mt in subshellMts]:
        raise ValueError("the relaxation subshells are not the photo-ionisation subshells of the photo-atomic tape")
    compton, notes.compton = comptonShells(z, [(s.label, s.electrons, s.binding) for s in shells])
    xray = cascadeXrayEnergies(shells)

    form = reactions[504].doubleDifferentialCrossSection["eval"].scatteringFactor
    sx, sy = (np.asarray(v, float) for v in form.toEndfRegions()[:2])
    energies = unionGrid([tables[mt] for mt in sorted(tables)])
    deposit, near = _incoherentDeposit(energies[0], energies[-1], sx, sy, compton,
                                       [xray[s.designator] for s in shells], notes)

    def crossSections(g, read):
        """Coherent, incoherent, pair in the electrons' and in the nucleus's field, photo-electric and each subshell's."""
        zero = np.zeros(g.size)
        on = {mt: read(*tables[mt]) for mt in subshellMts}
        pair = (read(*tables[mt]) if mt in tables else zero for mt in (515, 517))
        return (read(*tables[502]), read(*tables[504]), *pair, sum(on.values(), zero), on)

    def heat(g, sections, left):
        """Energy deposited per atom, σ H: ``left`` is what an incoherent collision deposits."""
        _, inc, triplet, pair, _, on = sections
        photo = sum((on[mt] * (g - xray[mt - 533]) for mt in subshellMts), np.zeros(g.size))
        return left(g) * inc + (g - 2.0 * ELECTRON_REST_ENERGY) * (triplet + pair) + photo

    def columns(g, read):
        """What the transport interpolates: the cross sections, and the heating per collision and per atom."""
        sections = crossSections(g, read)
        coh, inc, triplet, nuclear, pe, on = sections
        pair = triplet + nuclear
        kerma = heat(g, sections, near)
        with np.errstate(divide="ignore", invalid="ignore"):
            return [coh, inc, pair, pe, *on.values(), kerma, kerma / (((coh + inc) + pair) + pe)]

    grid = refinedGrid([tables[mt] for mt in sorted(tables)], columns)
    sections = crossSections(grid, lambda x, y: sample_on_union(x, y, LINLIN, grid))
    coh, inc, triplet, pair, pe, on = sections
    coherent = reactions[502].doubleDifferentialCrossSection["eval"]
    cx, cf, _ = coherent.formFactor.toEndfRegions()
    cx, cf = np.asarray(cx, float), np.asarray(cf, float)
    nodes, integrated, notes.forgivenPanels = coherentNodes(cx, cf)
    return PhotoatomicData(
        z=int(z), target=photoat.target, awr=getattr(photoat.provenance, "awr", None), energies=grid,
        coherent=coh, incoherent=inc, pairElectron=triplet, pairNuclear=pair, photoelectric=pe,
        subshellPhotoelectric={mt - 533: on[mt] for mt in subshellMts}, deposited=heat(grid, sections, deposit),
        incoherentX=sx, scatteringFunction=sy, coherentX=nodes, formFactor=evaluate(cx, cf, LINLIN, nodes),
        integratedFormFactor=integrated / z ** 2, realAnomalousFactor=coherent.realAnomalousFactor,
        imaginaryAnomalousFactor=coherent.imaginaryAnomalousFactor, comptonShells=compton, subshells=shells,
        notes=notes)


def photoatomicTable(data: PhotoatomicData, *, extension: str = ".00p", awr: Optional[float] = None,
                     comment: Optional[str] = None, date: Optional[str] = None) -> PhotoatomicAce:
    """The photon and relaxation blocks of an EPRDATA table.

    The electron blocks are not part of it; ``electron_words`` is empty.

    Parameters
    ----------
    data : PhotoatomicData
        The element's data (:func:`photoatomicData`).
    extension : str, optional
        The ZAID suffix of the header. Default: ``".00p"``.
    awr : float, optional
        The atomic weight ratio. Default: the one the evaluation's provenance
        states, or 0.0 when it states none.
    comment : str, optional
        The header comment, cut to 70 characters. Default: the target and
        "photo-atomic, kika".
    date : str, optional
        The header date. Default: today, as ``dd/mm/yy``.

    Returns
    -------
    PhotoatomicAce
        The table, with energies in eV; the header has ZAID 1000·Z, temperature 0
        and a legacy format.
    """
    from kika.ace.classes.header import Header

    z, shells, compton, grid = data.z, data.subshells, data.comptonShells, data.energies
    coh, inc, pe, pair = data.coherent, data.incoherent, data.photoelectric, data.pairElectron + data.pairNuclear
    t = PhotoatomicAce()
    t.z, t.layout, t.format_flag = z, "eprdata", 3
    t.energies, t.incoherent, t.coherent, t.photoelectric, t.pair_production = grid, inc, coh, pe, pair
    t.incoherent_x, t.incoherent_scattering_function = data.incoherentX, data.scatteringFunction
    t.coherent_x, t.coherent_form_factor = data.coherentX, data.formFactor
    t.coherent_integrated_form_factor = data.integratedFormFactor

    edges, probs, yields, lines = _fluorescence(z, shells, grid, pe)
    t.fluorescence_edge_energies, t.fluorescence_ejection_probabilities = edges, probs
    t.fluorescence_yields, t.fluorescence_energies = yields, lines

    total = ((coh + inc) + pair) + pe
    t.heating = np.where(total > 0.0, data.deposited / np.where(total > 0.0, total, 1.0), 0.0)

    t.shell_electrons = np.array([c.electrons for c in compton])
    t.shell_binding_energies = np.array([c.bindingEnergy for c in compton])
    t.shell_probabilities = np.cumsum(t.shell_electrons) / t.shell_electrons.sum()
    t.compton_profiles = [ComptonProfile(interpolation=2, pz=c.pz, pdf=c.pdf, cdf=c.cdf) for c in compton]

    electrons = np.array([s.electrons for s in shells])
    t.subshell_designators = np.array([s.designator for s in shells], dtype=int)
    t.subshell_electrons = electrons
    t.subshell_binding_energies = np.array([s.binding for s in shells])
    t.subshell_vacancy_probabilities = np.cumsum(electrons) / electrons.sum()
    t.subshell_num_transitions = np.array([len(s.transitions) for s in shells], dtype=int)
    t.subshell_photoelectric = dict(data.subshellPhotoelectric)
    for s in shells:
        cumulative, rows = 0.0, []
        for i, tr in enumerate(s.transitions):
            cumulative += tr.probability
            p = 1.0 if i == len(s.transitions) - 1 else cumulative
            rows.append(RelaxationTransitionAce(tr.subj, tr.subk, tr.energy, p))
        t.relaxation[s.designator] = rows

    h = Header()
    h.format_version = "legacy"
    h.zaid, h.extension = 1000 * z, extension
    awr = awr if awr is not None else float(data.awr or 0.0)
    h.atomic_weight_ratio, h.temperature = float(awr), 0.0
    h.date = date or datetime.date.today().strftime("%d/%m/%y")
    h.comment = (comment or f"{data.target} photo-atomic, kika")[:70]
    h.matid, h.mat_packed = 100 * z, True
    h.izaw_array, h.izaw_decimals = [(0, 0.0)] * 17, 7
    t.header = h
    return t
