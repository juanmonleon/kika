"""KERMA and damage energy from a processed suite: products left behind and Lindhard partition.

MT301 (heating, photons transported), MT901 (heating with the photons
deposited locally) and MT444 (damage energy):

- **heat** (MT301): the kinetic energy of what stays, the charged particles and the
  residual nucleus, reaction by reaction (:mod:`kika.processing.heating_ledger`). A
  residual the evaluation does not state takes the momentum of what is emitted. Only a
  charged particle without a distribution leaves the energy balance ``E + Q_M − Σ_n y_n
  Ē_n − Σ_γ y_γ Ē_γ`` as the way. The capture's heat is the recoil of the compound nucleus,
  whose squared momentum is the neutron's plus the sum of the photons', in independent
  directions.
- **what the evaluation does not conserve**: ``E + Q_M`` minus every product is
  ``HeatingResult.defect``, reaction by reaction, outside the KERMA.
- **photons stated on a sum** (MF13 on MT3, MT4, 103-107) come out of the members whose heat
  is a balance, one fraction of their free energy for all, after those with a direct sum
  have given what they leave to photons.
- **MT901** is what the neutrons leave, ``Σ_r σ_r (E + Q_r - N_r)``: MT301, the photons
  emitted and the defect of each reaction, with its sign. MT5 states no Q and gives the
  heat and the photons it states.
- **fission**: the kinetic energy of the fragments (EFR of MF1/458) in MT301, and the
  prompt photons (EGP) too in MT901. What is released later, the delayed betas and
  photons (EB, EGD), is in neither (ENDF-102, section 1.5).
- **elastic**: the target moves as in a free gas at the temperature of the cross
  sections, over the range they are broadened; the 0 K cross section weighs its
  velocities, and a neutron slower than the gas takes energy from it.
- **damage**: the Lindhard–Robinson partition of each recoil (``df``) with
  the threshold displacement energy of the element, integrated the way HEATR does for each
  path: two-body kinematics over the angular distribution (``disbar``), one
  isotropic emission over the prompt spectrum for fission (``tabdam``), particle emission
  up to the Coulomb barrier for absorption (``capdam``).
- **capture**: one recoil with the momenta of the neutron and of its photons added as
  vectors (:mod:`kika.processing.heating_capture`), where HEATR's ``gheat`` gives every
  photon a recoil of its own.
- **one-particle recoil**: the residual of an MF6 section that lists its light
  particles (p, d, t, ³He, α) and not the residual, or states it only as a
  two-body recoil (LAW=4), recoils with the momentum of the heaviest of them,
  averaged over that particle's own energy-angle law (HEATR's ``hinit``/``getsix``
  with ``irec > 0``). It is exact for one emitted particle and for a level; HEATR
  takes the recoil at the mean lab cosine of each lab energy (``h6cm``), kika
  averages the damage over the angle.
- **independent recoil** (beyond HEATR): when such a section emits more than one
  particle (MT22, 24, 28, ..., neutrons included, whole yields), the residual takes
  the momentum balance of all of them, each drawn from its own lab energy-angle
  law with independent azimuths. The evaluation gives no correlation, so this is
  a model; against the residuals ENDF/B-VIII.1 does state it is closer than
  HEATR's one particle in every MT28 measured and equal in MT22 of medium-mass
  targets.
- **neutron recoil**: a section that states its neutrons and not the residual
  (MT16, 17, 91, ...) recoils the same way, from all its neutrons (mass A+1−n),
  exact for one. HEATR recoils an MF6 section's residual from one neutron with the
  target's mass at the mean lab cosine (``h6cm``), and an MF4/MF5 one by ``tabdam``,
  one isotropic lab emission; ``tabdam`` on an MF6 section is not HEATR's number
  (Ni-60 MT91 at 14 MeV 6 % above it).

The mean energies integrate the processed suite's Monte Carlo densities exactly
for polynomial moments on flat/linear panels (including MF6), from the
distributions OpenMC samples, not from re-reading each ENDF law: one
integral over a tabulated density covers every MF4/MF5/MF6 law the
tabulation produced. Kinematics are relativistic (ENDF-102, appendix E), and between
two incident energies the distribution is the one the file's interpolation law defines
(:mod:`kika.processing.heating_ledger`).

Approximations kika keeps from HEATR are listed in ``HEATR_APPROXIMATIONS``
and reported where they are used.

:func:`_absorptionDamage` and :func:`_kinematicUpperOf` are adapted from NJOY2016
(``heatr.f90``, ``capdam`` and ``nheat``; see ``NOTICE``).
"""
from __future__ import annotations

import contextvars
import copy
import functools
import os
import weakref
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from kika.algebra.evaluate import evaluate
from kika.algebra.integrate import integral
from kika.algebra.laws import HISTOGRAM, LINLIN

from .heating_capture import CAPTURE_DAMAGE_ERROR, MovingRecoil, PhotonSpectrum, cascadeDamage
from .kinematics import Boost, NEUTRON_REST_ENERGY, kineticOf, threshold as _openingEnergy

__all__ = ["HeatingResult", "heatingOf", "displacementEnergy", "lindhard", "NEUTRON_REST_ENERGY",
           "DisplacementModel", "displacementModels", "ARC_DPA", "DISPLACEMENT_ENERGIES", "dpa"]

#: Mass ratios to the neutron of p, d, t, ³He, α: bare nuclei, CODATA 2018 (amu).
PARTICLE_MASS_RATIO = {particle: mass / 1.00866491595 for particle, mass in (
    ("p", 1.007276466621), ("d", 2.013553212745), ("t", 3.01550071621),
    ("h", 3.014932247175), ("a", 4.001506179127))}
FISSION_MTS = (18, 19, 20, 21, 38)

HEATR_APPROXIMATIONS = {
    "fission": "one isotropic emission from the prompt spectrum in the lab, the target's Z and A for the recoil, "
               "the fragments not followed",
    "absorption": "one particle, isotropic in the centre of mass, with the energy available or the Coulomb barrier's, "
                  "because only the cross section is stated",
}

from kika._native import load as _load_native
# The NumPy reference path stays the definition.
_heating_native = _load_native("kika.processing._heating_native", 9)


def _numpySumBuffer() -> int:
    """How this NumPy sums a whole contiguous array: 0 if pairwise over all of it (NumPy
    2.5), else the buffer it goes by (8192 before), so the kernel sums as it does."""
    rng = np.random.default_rng(20261024)
    for _ in range(64):
        a = rng.normal(size=40000) * 10.0 ** rng.uniform(-8, 8, 40000)
        whole, buffered = _heating_native.total(a, 0), _heating_native.total(a, 8192)
        if whole != buffered:
            reference = float(np.sum(a))
            if reference == whole:
                return 0
            if reference == buffered:
                return 8192
    return 0


if _heating_native is not None:
    _heating_native.set_sum_buffer(_numpySumBuffer())

#: Threads for the independent incident energies of a damage quadrature: set by
#: heatingOf from the processing's ``workers`` for the length of one call.
_energyThreads = contextvars.ContextVar("kika_heating_threads", default=1)

#: A process pool kika.hdf5.processing.processSuite opens for the length of one call, on
#: which the tabulations that are pure Python start early: the charged particles' here
#: (:func:`_prefetchHeavy`), the Monte Carlo products' there. ``None`` outside it.
_PREFETCH = contextvars.ContextVar("kika_processing_prefetch", default=None)


@dataclass(frozen=True)
class DisplacementModel:
    """Displacements per primary recoil, from its damage energy ``T_d`` (Nordlund 2018).

    ``N_d = 0`` below ``ed``, 1 up to ``2 ed/0.8``, and ``0.8 T_d/(2 ed) xi(T_d)``
    above, with ``xi = 1`` for NRT (``b = 0, c = 1``) and, for arc-dpa,
    ``xi = (1 - c)/(2 ed/0.8)^b T_d^b + c`` (K. Nordlund et al., Nat. Commun. 9,
    1084 (2018), eqs. 4-5). ``T_d`` is the Lindhard-Robinson damage energy of the
    recoil, the threshold is on it, as MT444's is.

    Attributes
    ----------
    name : str
        ``"nrt"`` or ``"arc-dpa"`` in the models :func:`displacementModels` builds.
    ed : float
        Threshold displacement energy in eV, on the damage energy.
    b, c : float
        arc-dpa constants. ``b = 0, c = 1`` (the defaults) is NRT.
    """

    name: str
    ed: float
    b: float = 0.0
    c: float = 1.0

    @property
    def mode(self) -> int:
        """1 for NRT, 2 for arc-dpa: the native kernel's switch (0 is MT444)."""
        return 1 if self.b == 0.0 and self.c == 1.0 else 2

    def count(self, T):
        """Displacements produced by a recoil of damage energy *T* (eV).

        Parameters
        ----------
        T
            Damage energy in eV: a scalar or an array.

        Returns
        -------
        numpy.ndarray
            Displacements, of the shape of *T*: 0 below ``ed``, 1 from ``ed`` up to
            ``2 ed / 0.8``, and the model's formula above.
        """
        T = np.asarray(T, dtype=float)
        high = 2.0 * self.ed / 0.8
        n = (0.8 * T) / (2.0 * self.ed)
        if self.mode == 2:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                n = n * ((1.0 - self.c) / np.power(high, self.b) * np.power(T, self.b) + self.c)
        return np.where(T < self.ed, 0.0, np.where(T < high, 1.0, n))


#: arc-dpa constants ``Z -> (E_d, b, c)``, Nordlund et al. 2018, table 1 (MD fits for
#: elemental metals; no other element has them, and kika gives no arc-dpa for it).
ARC_DPA = {26: (40.0, -0.568, 0.286), 29: (33.0, -0.68, 0.16), 28: (39.0, -1.01, 0.23),
           46: (41.0, -0.88, 0.15), 78: (42.0, -1.12, 0.11), 74: (70.0, -0.56, 0.12)}


def displacementModels(Z: int, ed: Optional[float]) -> Dict[str, DisplacementModel]:
    """NRT with the processing's ``ed``; arc-dpa where its constants exist.

    Parameters
    ----------
    Z
        Atomic number of the target.
    ed
        Threshold displacement energy in eV for the NRT model; ``None`` or 0 for an
        element without one. The arc-dpa model uses its own tabulated ``E_d`` instead.

    Returns
    -------
    dict of str to DisplacementModel
        ``"nrt"`` where there is an ``ed``; ``"arc-dpa"`` only for Z of 26, 28, 29, 46, 74
        and 78, the elements with constants in ``ARC_DPA``.
    """
    models = {"nrt": DisplacementModel("nrt", float(ed))} if ed else {}
    if int(Z) in ARC_DPA:
        edArc, b, c = ARC_DPA[int(Z)]
        models["arc-dpa"] = DisplacementModel("arc-dpa", edArc, b, c)
    return models


_DPA_GROUP_WEIGHTS = {"energy": None, "lethargy": "1/x"}


def dpa(table, flux, edges=None, *, weight: Optional[str] = None):
    """Displacements per atom: a displacement cross section folded with a neutron flux.

    ``1e-24 int sigma_d(E) phi(E) dE`` with ``sigma_d`` in b·displacements and
    ``phi`` per cm²: a flux in n/(cm² s) gives dpa per second, a fluence in n/cm²
    gives dpa. The atoms are those of the nuclide *table* belongs to; for a
    material, sum the nuclides' results weighted by their atom fractions. A
    panel or group that straddles an end of the table is folded over the part
    the table covers (MCNP's first edge at 0 MeV, say); one wholly outside it
    that carries flux is refused, since the table says nothing there. A flux
    normalised per source particle gives dpa per source particle.

    Parameters
    ----------
    table : tuple of two array_like
        ``(E, sigma_d)``: energies in eV, non-decreasing, and the displacement
        cross section in b·displacements, read lin-lin. One entry of
        :attr:`kika.endf.EndfProcessing.displacements` (``run.displacements[T]["nrt"]``).
    flux : tuple of two array_like, or array_like
        Without *edges*, a pointwise spectrum ``(E, phi)``: energies in eV,
        non-decreasing, and the flux per unit energy (per eV), read lin-lin and
        zero outside its own range. With *edges*, the flux integrated over each
        group, last axis one value per group; leading axes (cells, say) are kept.
    edges : array_like, optional
        Group boundaries in eV, increasing (MCNP writes MeV: multiply by 1e6).
        None: *flux* is pointwise.
    weight : {"energy", "lethargy"}, optional
        With *edges*, how the flux is spread inside each group to average the
        cross section: flat per unit energy or flat per unit lethargy (1/E).
        Required with *edges*, since coarse groups change the result; not
        allowed without.

    Returns
    -------
    float or numpy.ndarray
        Displacements per atom per unit time of *flux* (dpa/s for a flux, dpa
        for a fluence). A float for a pointwise flux or a one-dimensional group
        flux; otherwise an array of the leading shape of *flux*.

    Raises
    ------
    ValueError
        If *table* or a pointwise *flux* is not two equal-length one-dimensional
        arrays with non-decreasing energies; if *edges* is not increasing or
        does not match the last axis of *flux*; if *weight* is missing with
        *edges*, given without them, or not one of the two above; or if a
        panel or group wholly outside the table's energy range carries flux.
    """
    from kika.algebra import LINLIN, group_averages, product_group_integrals

    x, s = _dpaTable(table, "table")
    lo, hi = float(x[0]), float(x[-1])
    if edges is None:
        if weight is not None:
            raise ValueError("weight applies to a group flux; a pointwise flux has its own shape")
        xf, f = _dpaTable(flux, "flux")
        carried = (f[:-1] != 0) | (f[1:] != 0)
        if np.any(((xf[1:] <= lo) | (xf[:-1] >= hi)) & carried):
            raise ValueError(f"the flux has panels wholly outside the table's range [{lo:g}, {hi:g}] eV")
        total = product_group_integrals((x, s, LINLIN), (xf, f, LINLIN), [min(lo, float(xf[0])), max(hi, float(xf[-1]))])
        return float(total[0] * 1e-24)
    if weight not in _DPA_GROUP_WEIGHTS:
        raise ValueError(f"a group flux needs weight in {tuple(_DPA_GROUP_WEIGHTS)}, got {weight!r}")
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be an increasing 1-d array of at least two boundaries")
    phi = np.asarray(flux, dtype=float)
    if phi.ndim == 0 or phi.shape[-1] != edges.size - 1:
        raise ValueError(f"the flux's last axis must hold one value per group ({edges.size - 1})")
    outside = (edges[1:] <= lo) | (edges[:-1] >= hi)
    carried = np.any(phi.reshape(-1, edges.size - 1) != 0, axis=0)
    if np.any(outside & carried):
        bad = np.flatnonzero(outside & carried)
        raise ValueError(f"groups {bad.tolist()} lie wholly outside the table's range [{lo:g}, {hi:g}] eV "
                         f"and carry flux")
    # Clipped, so that MCNP's first edge at 0 eV leaves the lethargy weight finite.
    with np.errstate(invalid="ignore"):
        means = group_averages(x, s, LINLIN, np.clip(edges, lo, hi), weight=_DPA_GROUP_WEIGHTS[weight])
    means[outside] = 0.0
    out = (phi @ means) * 1e-24
    return float(out) if np.ndim(out) == 0 else out


def _dpaTable(pair, name):
    try:
        x, y = (np.asarray(v, dtype=float) for v in pair)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a pair (energies, values)") from None
    if x.ndim != 1 or x.shape != y.shape or x.size < 2 or np.any(np.diff(x) < 0):
        raise ValueError(f"{name} must be two equal-length 1-d arrays, energies non-decreasing")
    return x, y


#: The displacement model the damage quadratures evaluate (None: MT444's damage
#: energy). Set by _heatingOf for its displacement passes; _evaluateAll carries it
#: into its threads.
_DISPLACEMENTS = contextvars.ContextVar("kika_displacement_model", default=None)


class _Batched:
    """A damage quadrature's ``at(E)`` whose energies the native kernel computes many at a time.

    ``compute(energies)`` gives ``at``'s value at each of them (the kernel's
    ``*_batch``, which leaves its rare cases to ``at``). :meth:`fill` computes the
    energies not known yet, in slices on the processing's threads, each slice one
    call without the GIL; calling it gives the value it found, else ``at(E)``. The
    values are ``at``'s bit for bit (``test_heating_native``), so the quadrature's
    refinement takes the same nodes and gives the same result.
    """

    def __init__(self, at, compute):
        self.at, self.compute, self.known = at, compute, {}

    def __call__(self, E):
        value = self.known.get(E)
        return self.at(E) if value is None else value

    def fill(self, energies):
        missing = [E for E in dict.fromkeys(float(E) for E in energies) if E not in self.known]
        if not missing:
            return
        threads = _energyThreads.get()
        # A few slices per thread, so that a slice of slow energies does not hold the rest.
        size = max(1, -(-len(missing) // (4 * threads))) if threads > 1 else len(missing)
        slices = [missing[i:i + size] for i in range(0, len(missing), size)]
        for part, values in zip(slices, _threadMap(self.compute, slices)):
            self.known.update(zip(part, values))


def _evaluateAll(at, energies) -> np.ndarray:
    """``[at(E) for E in energies]``, the distinct energies computed on threads.

    ``at`` is a pure, memoised function of one energy whose heavy part runs in
    the native kernel without the GIL, so the values are those of the
    sequential loop whatever thread computes them. An energy that fails raises
    as it would there. A :class:`_Batched` ``at`` computes them in slices.
    """
    energies = [float(E) for E in energies]
    if isinstance(at, _Batched):
        at.fill(energies)
        return np.array([at(E) for E in energies])
    distinct = list(dict.fromkeys(energies))
    threads = _energyThreads.get()
    if threads > 1 and len(distinct) > 1:
        from concurrent.futures import ThreadPoolExecutor
        # A pool thread does not inherit this context (the displacement model):
        # each task runs in a copy made here.
        contexts = [contextvars.copy_context() for _ in distinct]
        with ThreadPoolExecutor(max_workers=min(threads, len(distinct))) as pool:
            for _ in pool.map(lambda job: job[0].run(at, job[1]), zip(contexts, distinct)):
                pass
    return np.array([at(E) for E in energies])


def _evaluateAllRows(at, energies):
    """:func:`_evaluateAll` for an ``at`` that returns a row (a joint quadrature)."""
    energies = [float(E) for E in energies]
    if isinstance(at, _Batched):
        at.fill(energies)
        return [at(E) for E in energies]
    distinct = list(dict.fromkeys(energies))
    threads = _energyThreads.get()
    if threads > 1 and len(distinct) > 1:
        from concurrent.futures import ThreadPoolExecutor
        contexts = [contextvars.copy_context() for _ in distinct]
        with ThreadPoolExecutor(max_workers=min(threads, len(distinct))) as pool:
            for _ in pool.map(lambda job: job[0].run(at, job[1]), zip(contexts, distinct)):
                pass
    return [at(E) for E in energies]


def _threadMap(function, items) -> list:
    """``[function(item) for item in items]``, the items computed on the processing's
    threads (:data:`_energyThreads`). Each item is independent and its heavy part runs
    in the native kernel without the GIL, so the list is the sequential one, item for
    item, whatever thread computed it; an item that fails raises as it would there."""
    items = list(items)
    threads = _energyThreads.get()
    if threads > 1 and len(items) > 1:
        from concurrent.futures import ThreadPoolExecutor
        contexts = [contextvars.copy_context() for _ in items]
        with ThreadPoolExecutor(max_workers=min(threads, len(items))) as pool:
            return list(pool.map(lambda job: job[0].run(function, job[1]), zip(contexts, items)))
    return [function(item) for item in items]


_GL4 = np.polynomial.legendre.leggauss(4)
_GL8 = np.polynomial.legendre.leggauss(8)
_GL64 = np.polynomial.legendre.leggauss(64)


@dataclass
class HeatingResult:
    """KERMA factors in eV·b on ``grid``, fission excluded.

    Returned by :func:`heatingOf`.

    Attributes
    ----------
    grid : numpy.ndarray
        Incident energies in eV.
    kerma : numpy.ndarray
        MT301 without fission, in eV·b: the photons are carried away.
    kermaLocal : numpy.ndarray
        MT901 without fission, in eV·b: ``E + Q`` minus the neutrons of each reaction, and what MT5 states.
    damage : numpy.ndarray
        MT444 damage energy in eV·b, with the threshold ``ed``. Unlike the KERMA, it includes the recoil damage of fission.
    notes : list of str
        What the computation did that a reader should know: the approximations
        kept, user Q values, fallbacks.
    perReaction : dict
        ``mt -> (kerma, kermaLocal, damage)``, each an array on ``grid`` in eV per
        reaction (multiply by the cross section for its share, in ``photonCross`` for a sum: its
        photons are there when the evaluation gives none of its reactions).
    photonEnergy : dict
        ``mt -> array`` of photon energy per reaction in eV, including photons
        declared on redundant sums.
    photonCross : dict
        ``mt -> array`` in b: the cross section of each sum, or reaction without one of its
        own, on which the evaluation states photons.
    kinematicUpper : dict
        ``mt -> array`` in eV: HEATR's diagnostic upper energy per collision.
        Empty unless ``kinematic=True`` was asked, and absent for MTs whose recoil
        is not determined.
    displacements : dict
        ``model -> array`` of ``sum_r sigma_r N_d,r`` in b (displacements times
        barn), fission included. Empty unless ``displacements=True``; the models
        are ``"nrt"`` where there is an ``ed`` and, where constants exist, ``"arc-dpa"``.
    displacementsPerReaction : dict
        ``model -> mt -> array`` of displacements per reaction on ``grid``.
    defect : dict
        ``mt -> array`` in eV per reaction: the available energy minus the mean
        energy of every product the evaluation gives. Zero where it conserves
        energy; for a summed MT that states photons, minus their energy. MT5
        states no Q and has none. It is in ``kermaLocal`` with its sign; never in ``kerma``.
    ways : dict
        ``mt -> str``, how the energy left behind was had: ``"two-body"``, ``"stated"``,
        ``"momentum"`` (the residual's recoil from the momentum of what is emitted) or
        ``"balance"`` (a charged particle without a distribution).
    photonless : tuple of int
        Reactions left excited for which the evaluation gives no photons at any energy. That
        energy is in ``kermaLocal`` and in ``defect``, not in ``kerma``.
    uncovered : dict
        ``mt -> array`` in eV·b for each sum with photons: the energy that the products of its reactions
        leave to them and those photons do not carry, but for a capture without photons (``defect``).
        It is in ``kermaLocal`` and not in ``kerma``.
    fissionKerma, fissionKermaLocal : numpy.ndarray or None
        The fission part of MT301 and MT901 in eV·b, not in ``kerma`` nor ``kermaLocal``: the
        kinetic energy of the fragments, ``EFR`` of MF1/458, and that plus the prompt
        photons, ``EFR + EGP``. ``None`` without fission or without MF1/458.
    fissionWithoutHeat : float or None
        Lowest energy in eV at which the material fissions, when the evaluation has no
        MF1/458 to say what heat that leaves; ``None`` otherwise.
    ed : float or None
        Threshold displacement energy of ``damage`` in eV; ``None`` where the element has
        none and every recoil's damage energy counts.
    """

    grid: np.ndarray
    #: MT301 without fission: the photons carried away.
    kerma: np.ndarray
    #: MT901 without fission: the photons deposited.
    kermaLocal: np.ndarray
    #: MT444, the one OpenMC's files carry.
    damage: np.ndarray
    notes: List[str] = field(default_factory=list)
    #: ``mt -> (kerma, kermaLocal, damage)`` per reaction, eV per reaction
    #: (multiply by its cross section for its share of the KERMA).
    perReaction: Dict[int, tuple] = field(default_factory=dict)
    #: Photon energy per reaction, including photons declared on redundant sums.
    photonEnergy: Dict[int, np.ndarray] = field(default_factory=dict)
    fissionKerma: Optional[np.ndarray] = None
    fissionKermaLocal: Optional[np.ndarray] = None
    fissionWithoutHeat: Optional[float] = None
    #: Cross section (b) of each sum, or reaction without one, that states photons.
    photonCross: Dict[int, np.ndarray] = field(default_factory=dict)

    #: HEATR diagnostic upper energy per collision; absent for unresolved recoils.
    kinematicUpper: Dict[int, np.ndarray] = field(default_factory=dict)
    #: ``model -> Σ_r σ_r N_d,r`` in b·displacements on ``grid``, fission included:
    #: ``"nrt"`` with an ``ed``, ``"arc-dpa"`` where its constants exist (:class:`DisplacementModel`).
    #: A dpa rate is this times the flux and the time.
    displacements: Dict[str, np.ndarray] = field(default_factory=dict)
    #: ``model -> mt -> N_d`` displacements per reaction.
    displacementsPerReaction: Dict[str, Dict[int, np.ndarray]] = field(default_factory=dict)
    defect: Dict[int, np.ndarray] = field(default_factory=dict)
    ways: Dict[int, str] = field(default_factory=dict)
    photonless: Tuple[int, ...] = ()
    uncovered: Dict[int, np.ndarray] = field(default_factory=dict)
    ed: Optional[float] = None

    @property
    def complete(self) -> bool:
        """Whether MT301 and MT901 can be given: no fission below 20 MeV is without its heat."""
        return self.fissionWithoutHeat is None or self.fissionWithoutHeat >= 2.0e7

    def partialsOf(self, sigma, requested, *, fissionKerma=None,
                   fissionPhotonEnergy=None, fissionKinematicEnergy=None, local=False):
        """Requested heating/damage responses in eV·b, using already computed moments.

        ENDF-6 HEATR's selection rules apply, including charged-particle level
        families in 401/403–407/447. ``local`` gives what the neutrons of each
        reaction leave, as MT901 does.

        ``fissionKerma`` supplies independently calculated fission energy per
        collision, keyed by the exclusive fission MTs. It is required for a
        heating selection containing active fission; this class deliberately
        does not fabricate release energies from neutron spectra. MT443 uses
        HEATR's diagnostic convention (not a rigorous physical upper bound).
        Undetermined active MF6 recoils raise, and no zero is supplied in their
        place; fission requires ``fissionKinematicEnergy``. MT442 needs
        ``fissionPhotonEnergy`` on active fission channels. When ``local`` is
        true, the supplied fissionKerma must itself include local photon energy.

        Parameters
        ----------
        sigma
            Mapping from MT to the cross section in barn on ``grid`` (finite, not
            negative, same shape). It must hold every MT of ``perReaction``.
        requested
            Response identifiers, integers without repeats: 301, 303 (non-elastic),
            304 (inelastic, MT 51 to 91), 318 (fission), 401 (capture, MT 102 to 120
            and 600 to 849), 403 to 407 (charged-particle families), 442
            (photon energy), 443 (kinematic diagnostic), 444 (damage), 445 (elastic
            damage), 446 (inelastic damage), 447 (capture damage), 901, and
            ``300 + MT`` for an MT in ``perReaction`` between 2 and 141.
        fissionKerma
            Mapping from each fission MT to its release energy per collision in
            eV on ``grid``. Required for heating responses where that fission
            cross section is not zero.
        fissionPhotonEnergy
            Mapping from fission MT to photon energy in eV on ``grid``, for 442.
        fissionKinematicEnergy
            Mapping from fission MT to the recoil bound in eV on ``grid``, for 443.
        local
            If True, the heat of each reaction is all its neutrons leave (MT901 convention).

        Returns
        -------
        dict of int to numpy.ndarray
            For each identifier, the response on ``grid`` in eV·b (damage
            responses in eV·b of damage energy).

        Raises
        ------
        ValueError
            If an identifier is not an integer, is repeated or is not supported; a
            cross section is missing, has the wrong shape or is not finite and
            non-negative; or a required fission energy is missing or invalid.
        NotImplementedError
            If MT443 is asked for a reaction whose recoil energy is not determined.
        """
        ids = tuple(requested)
        if any(isinstance(mt, (bool, np.bool_)) or not isinstance(mt, (int, np.integer))
               for mt in ids):
            raise ValueError("partial response identifiers must be integers")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate partial response identifiers")
        allowed = {301, 303, 304, 318, 401, 442, 443, 444, 445, 446, 447, 901}
        allowed.update(300 + mt for mt in self.perReaction if 1 < mt <= 141)
        allowed.update(range(403, 408))
        unknown = set(ids) - allowed
        if unknown:
            raise ValueError(f"unsupported partial responses: {sorted(unknown)}")
        cross = {}
        for mt in set(self.perReaction) | set(self.photonEnergy):
            if mt in self.photonCross:
                cross[mt] = self.photonCross[mt]
                continue
            if mt not in sigma:
                raise ValueError(f"missing cross section for MT{mt}")
            values = np.asarray(sigma[mt], dtype=float)
            if values.shape != self.grid.shape or not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError(f"invalid cross section for MT{mt}")
            cross[mt] = values
        fissionKerma = fissionKerma or {}
        fissionPhotonEnergy = fissionPhotonEnergy or {}
        fissionKinematicEnergy = fissionKinematicEnergy or {}

        def selected(response, mt):
            if response in (301, 901, 442, 443, 444):
                return True
            if response == 303:
                return mt not in (2, 3)
            if response in (304, 446):
                return 51 <= mt <= 91
            if response == 318:
                return mt in FISSION_MTS
            if response in (401, 447):
                return 102 <= mt <= 120 or 600 <= mt <= 849
            if response == 445:
                return mt == 2
            if 403 <= response <= 407:
                first = 600 + 50 * (response - 403)
                return mt == response - 300 or first <= mt <= first + 49
            return mt == response - 300

        output = {}
        for response in ids:
            if response == 444:
                output[response] = self.damage.copy()
                continue
            values = np.zeros_like(self.grid)
            damage = response in (445, 446, 447)
            localResponse = (local or response == 901) and not damage
            for mt, moments in self.perReaction.items():
                if not selected(response, mt):
                    continue
                if response == 442:
                    continue
                if response == 443:
                    if not np.any(cross[mt] > 0):
                        continue
                    bounds = fissionKinematicEnergy if mt in FISSION_MTS else self.kinematicUpper
                    if mt not in bounds:
                        raise NotImplementedError(f"MT443 has no determined recoil energy for MT{mt}")
                    energy = np.asarray(bounds[mt], dtype=float)
                    if energy.shape != self.grid.shape or not np.all(np.isfinite(energy)):
                        raise ValueError(f"invalid kinematic energy for MT{mt}")
                elif damage:
                    energy = moments[2]
                elif mt in FISSION_MTS:
                    if not np.any(cross[mt] > 0):
                        continue
                    if mt not in fissionKerma:
                        raise ValueError(f"fission heating requires release energy for MT{mt}")
                    energy = np.asarray(fissionKerma[mt], dtype=float)
                    if energy.shape != self.grid.shape or not np.all(np.isfinite(energy)):
                        raise ValueError(f"invalid fission release energy for MT{mt}")
                else:
                    energy = moments[1 if localResponse else 0]
                values += cross[mt] * energy
            for mt, energy in self.photonEnergy.items() if response == 442 else ():
                # HEATR gheat maps MT4 photon production onto MT51 for
                # partial selection, and MT3 onto the total. These are
                # photon-production labels, never extra neutron reactions.
                selectionMt = (51 if mt == 4 else 1 if mt == 3 else mt)
                if selected(response, selectionMt):
                    values += cross[mt] * energy
            if response == 442:
                for mt in self.perReaction:
                    if mt not in FISSION_MTS or not np.any(cross[mt] > 0):
                        continue
                    if mt not in fissionPhotonEnergy:
                        raise ValueError(f"fission photon response requires photon energy for MT{mt}")
                    energy = np.asarray(fissionPhotonEnergy[mt], dtype=float)
                    if energy.shape != self.grid.shape or not np.all(np.isfinite(energy)):
                        raise ValueError(f"invalid fission photon energy for MT{mt}")
                    values += cross[mt] * energy
            output[response] = values
        return output


# ----------------------------------------------------------------------
# Lindhard
# ----------------------------------------------------------------------

#: ``Z -> (E_d, its uncertainty)`` in eV, the averaged threshold displacement energies of
#: Konobeyev, Fischer, Korovin and Simakov, Nucl. Energy Technol. 3 (2017) 169, table 4.
DISPLACEMENT_ENERGIES = {
    3: (19, 4), 4: (31, 6), 5: (46, 9), 6: (69, 14), 11: (17, 4), 12: (20, 4), 13: (27, 5), 14: (37, 7),
    15: (20, 5), 16: (20, 4), 19: (16, 4), 20: (23, 5), 21: (33, 7), 22: (30, 6), 23: (57, 11), 24: (40, 8),
    25: (33, 7), 26: (40, 8), 27: (36, 7), 28: (33, 7), 29: (30, 6), 30: (29, 6), 31: (23, 5), 32: (35, 7),
    33: (31, 6), 34: (23, 5), 35: (19, 4), 37: (17, 4), 38: (24, 5), 39: (36, 7), 40: (40, 8), 41: (78, 16),
    42: (65, 13), 43: (58, 12), 44: (60, 12), 45: (51, 10), 46: (41, 8), 47: (39, 8), 48: (30, 6), 49: (12, 2),
    50: (20, 10), 51: (22, 6), 52: (20, 5), 53: (16, 4), 55: (15, 4), 56: (22, 4), 57: (29, 6), 58: (28, 6),
    59: (27, 5), 60: (28, 6), 61: (30, 5), 62: (27, 5), 63: (24, 5), 64: (35, 7), 65: (36, 7), 66: (34, 7),
    67: (36, 7), 68: (37, 7), 69: (36, 7), 70: (27, 5), 71: (44, 9), 72: (61, 12), 73: (90, 18), 74: (90, 18),
    75: (60, 12), 76: (69, 14), 77: (58, 12), 78: (44, 9), 79: (43, 9), 80: (20, 5), 81: (24, 5), 82: (25, 5),
    83: (23, 5), 84: (22, 4), 85: (22, 4), 87: (34, 6), 88: (24, 5), 89: (33, 7), 90: (44, 9), 91: (43, 7),
    92: (39, 8),
}


def displacementEnergy(Z: int) -> Optional[float]:
    """The averaged threshold displacement energy of an element, in eV.

    Parameters
    ----------
    Z
        Atomic number.

    Returns
    -------
    float or None
        The value of Konobeyev et al. (2017), in ``DISPLACEMENT_ENERGIES`` with its
        uncertainty; ``None`` for an element they give none for (H, He, N, O, F, Cl, the
        noble gases, and every Z above 92).
    """
    entry = DISPLACEMENT_ENERGIES.get(int(Z))
    return None if entry is None else float(entry[0])


#: ``E_h/(9 pi^2/128)^(1/3)`` in eV and ``(32/3 pi)(m_e/m_n)^(1/2)``, CODATA 2018, for masses in neutron
#: masses (Norgett, Robinson and Torrens 1975 print 2^(3/4) of the second as 0.1337, for masses in u).
LINDHARD_ENERGY = 27.211386245988 / (9.0 * np.pi ** 2 / 128.0) ** (1.0 / 3.0)
LINDHARD_STOPPING = 32.0 / (3.0 * np.pi) * np.sqrt(5.48579909065e-4 / 1.00866491595)


def _lindhardConstants(Zr, Ar, Zl, Al):
    """``(el, fl)`` of :func:`lindhard`'s partition, which the native kernel takes as given."""
    el = LINDHARD_ENERGY * Zr * Zl * np.sqrt(Zr ** (2 / 3) + Zl ** (2 / 3)) * (Ar + Al) / Al
    denom = (Zr ** (2 / 3) + Zl ** (2 / 3)) ** 0.75 * Ar ** 1.5 * np.sqrt(Al)
    fl = LINDHARD_STOPPING * Zr ** (2 / 3) * np.sqrt(Zl) * (Ar + Al) ** 1.5 / denom
    return el, fl


def _lindhardPowers(ep):
    """``(ep^(1/6), ep^(3/4))`` of :func:`lindhard`'s partition, as sqrt(cbrt(ep)) and
    s*sqrt(s) with s = sqrt(ep): the same powers to an ulp, at about half the cost of two
    ``pow`` (sqrt is exact; the native kernel takes the same cbrt)."""
    s = np.sqrt(ep)
    return np.sqrt(np.cbrt(ep)), s * np.sqrt(s)


def lindhard(E, Zr, Ar, Zl, Al, ed):
    """Damage energy of a recoil ``(Zr, Ar)`` of energy ``E`` in a lattice ``(Zl, Al)``.

    Under a :class:`DisplacementModel` (``_DISPLACEMENTS``), its displacements instead.

    Parameters
    ----------
    E
        Recoil energy in eV: a scalar or an array.
    Zr, Ar
        Atomic number of the recoil, and its mass in neutron masses.
    Zl, Al
        Atomic number of the lattice atoms, and their mass in neutron masses.
    ed
        Threshold displacement energy in eV: a recoil whose damage energy is below it
        gives zero. It does nothing under a displacement model, which has its own.

    Returns
    -------
    numpy.ndarray
        Damage energy in eV, in the shape of *E*; zero where ``Zr`` is 0. Under a
        ``DisplacementModel`` (inside the displacement passes of
        :func:`heatingOf`) it is instead the number of displacements, from the
        model's ``count`` of the damage energy.
    """
    E = np.asarray(E, dtype=float)
    if Zr == 0:
        return np.zeros_like(E)
    el, fl = _lindhardConstants(Zr, Ar, Zl, Al)
    model = _DISPLACEMENTS.get()
    if E.ndim == 0:
        ep = np.maximum(E, 0.0) / el
        sixth, threeQuarters = _lindhardPowers(ep)
        out = E / (1.0 + fl * (3.4008 * sixth + 0.40244 * threeQuarters + ep))
        if model is not None:
            return model.count(out)
        return np.where(out >= ed, out, 0.0)
    # The same expression in place, in its order of operations: the damage
    # quadratures call this on millions of recoils at a time, and the
    # temporaries cost a fifth of it.
    ep = np.maximum(E, 0.0)
    ep /= el
    out, term = _lindhardPowers(ep)
    out *= 3.4008
    term *= 0.40244
    out += term
    out += ep
    out *= fl
    out += 1.0
    np.divide(E, out, out=out)
    if model is not None:
        return model.count(out)
    out[~(out >= ed)] = 0.0
    return out


# ----------------------------------------------------------------------
# Expectations over a tabulated density
# ----------------------------------------------------------------------

def _isFlat(table) -> bool:
    from kika.nuclear_data.model import Interpolation

    return table.interpolation == Interpolation.flat


def _expect(table, g: Callable[[np.ndarray], np.ndarray]) -> float:
    """``∫ g(x) p(x) dx`` over an ``Xs_pdf_cdf1d`` or ``XYs1d`` (lines first, then the continuum), normalised.

    The continuum is integrated on its own law, not by trapezoids over ``g·p``
    at the tabulated points as HEATR's ``getsix`` does for MF6 spectra in the
    lab (U-235 MT91's photons at 5.382 MeV: 1.473 MeV by trapezoids, 1.515
    exactly; the trapezoids were replaced in 78693cf).
    """
    x = np.asarray(table.xs, dtype=float)
    p = np.asarray(table.pdf if hasattr(table, "pdf") else table.ys, dtype=float)
    nd = int(getattr(table, "numberOfDiscrete", 0) or 0)
    total = 0.0
    value = 0.0
    if nd:
        w = p[:nd]
        total += float(w.sum())
        value += float(np.sum(w * g(x[:nd])))
    cx, cp = x[nd:], p[nd:]
    if len(cx) > 1:
        a, b = cx[:-1], cx[1:]
        nodes, weights = _GL4
        half = 0.5 * (b - a)
        mid = 0.5 * (b + a)
        pts = mid[:, None] + half[:, None] * nodes[None, :]
        if _isFlat(table):
            dens = np.broadcast_to(cp[:-1, None], pts.shape)
        else:
            slope = np.where(b > a, (cp[1:] - cp[:-1]) / np.where(b > a, b - a, 1.0), 0.0)
            dens = cp[:-1, None] + slope[:, None] * (pts - a[:, None])
        w = half[:, None] * weights[None, :] * dens
        total += float(w.sum())
        value += float(np.sum(w * g(pts)))
    return value / total if total > 0 else 0.0


def _tables(form):
    """``(incident energies, tables, flat)`` of an XYs2d or Regions2d of tables.

    A parametrised spectrum (MF5 LF=7/9/11/12; OpenMC keeps them as laws, so the
    Monte Carlo form is the law) is tabulated first, at the incident energies
    its parameters are given at (``_Spectrum.toPointwise``).
    """
    from kika.nuclear_data.model import Interpolation

    if not hasattr(form, "function1ds") and not hasattr(form, "function2ds") and hasattr(form, "toPointwise"):
        form = form.toPointwise()
    regions = getattr(form, "function2ds", None)
    if regions is None:
        tables = list(form.function1ds)
        flat = getattr(form, "interpolation", None) == Interpolation.flat
    else:
        tables = [t for region in regions for t in region.function1ds]
        flat = all(getattr(r, "interpolation", None) == Interpolation.flat for r in regions)
    energies = np.array([float(t.outerDomainValue) for t in tables])
    return energies, tables, flat


#: What :func:`heatingOf` keeps for another grid or temperature of its suite, and what the call in hand adds to it.
_KEPT = contextvars.ContextVar("kika_heating_kept", default=None)
_CURVE = contextvars.ContextVar("kika_heating_curve", default=None)


def _reused(function):
    """Keeps the nodes and values a damage quadrature ends in, to read them on the next grid with the same ends.

    ``function(form, grid, *args)`` must depend on ``grid`` through its first and last energy alone; one that
    does not return an :func:`_onGrid` as it comes is computed again each time.
    """
    def named(x):
        if isinstance(x, tuple):
            return tuple(map(named, x))
        if isinstance(x, _Kinematics):
            return x.A, x.Q, x.awp, x.photon
        return x if x is None or isinstance(x, (int, float, str, DisplacementModel)) else ("id", id(x))

    @functools.wraps(function)
    def call(form, grid, *args, **options):
        kept = _KEPT.get()
        if kept is None or not len(grid):
            return function(form, grid, *args, **options)
        key = (function.__name__, named(form), float(np.min(grid)), float(np.max(grid)), named(_DISPLACEMENTS.get()),
               named(args), named(tuple(sorted(options.items()))))
        if key in kept:
            energies, values, flat = kept[key][0]
            return _onGrid(energies, values, np.asarray(grid, dtype=float), flat)
        curves = []
        token = _CURVE.set(curves)
        try:
            out = function(form, grid, *args, **options)
        finally:
            _CURVE.reset(token)
        if curves and curves[-1][0] is out:
            kept[key] = curves[-1][1:], (form, args, options)  # the objects too: the key has their id
        return out

    return call


def _readHeld(energies, values, grid, flat=False):
    """A table over incident energies read at ``grid``, histogram or lin-lin, its end values held outside."""
    return evaluate(energies, values, HISTOGRAM if flat else LINLIN, grid, outside="hold")


def _onGrid(energies, values, grid, flat=False):
    """Values known at some incident energies (a number or a row each), read at ``grid`` (clamped at the ends)."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 2:
        out = np.stack([_readHeld(energies, column, grid, flat) for column in values.T], axis=1)
    else:
        out = _readHeld(energies, values, grid, flat)
    if _CURVE.get() is not None:
        _CURVE.get().append((out, energies, values, flat))
    return out


# ----------------------------------------------------------------------
# Mean outgoing energies of a product
# ----------------------------------------------------------------------

@dataclass
class _Kinematics:
    A: float               # target mass ratio
    Q: float               # the reaction's QI
    awp: float = 1.0       # emitted particle's mass ratio
    photon: bool = False   # the projectile is a photon (else a neutron)

    def boost(self, E):
        """The centre of mass's kinetic energy per emitted particle, ``m_b v_cm²/2`` (eV), at ``E``.

        A neutron: ``awp E/(A+1)²``. A photon, which brings momentum ``E/c`` and no
        mass: ``½ awp m_n c² β²`` with ``β = E/(E + A m_n c²)``, exact for the
        centre of mass's velocity.
        """
        if self.photon:
            beta = np.asarray(E, dtype=float) / (np.asarray(E, dtype=float) + self.A * NEUTRON_REST_ENERGY)
            return 0.5 * self.awp * NEUTRON_REST_ENERGY * beta * beta
        return self.awp / (self.A + 1.0) ** 2 * E


def _qAt(value, grid):
    """An auxiliary Q on its declared domain; never extrapolate a user table."""
    grid = np.asarray(grid, dtype=float)
    if hasattr(value, "evaluate"):
        lo, hi = float(value.domainMin), float(value.domainMax)
        if np.any(grid < lo) or np.any(grid > hi):
            raise ValueError("qbar does not cover the heating energy grid")
        result = np.asarray(value.evaluate(grid), dtype=float)
    else:
        result = np.full(grid.shape, float(value))
    if result.shape != grid.shape or not np.all(np.isfinite(result)):
        raise ValueError("auxiliary Q must give one finite value per incident energy")
    return result


def _cmToLab(grid, ecm, sqrtMu, k: _Kinematics):
    """``⟨E'_lab⟩ = ⟨E'_cm⟩ + E_c + 2√E_c⟨√E'_cm μ⟩``, ``E_c = k.boost(E)`` (``awp E/(A+1)²`` for a neutron)."""
    ec = k.boost(grid)
    return ecm + ec + 2.0 * np.sqrt(ec) * sqrtMu


def _meanMu(form, grid):
    if form is None or type(form).__name__ == "Isotropic2d":
        return np.zeros(len(grid))
    energies, tables, flat = _tables(form)
    return _onGrid(energies, [_expect(t, lambda m: m) for t in tables], grid, flat)


_crtTanh = np.vectorize(__import__("math").tanh, otypes=[float])


def _unitBaseIntegral(x, p, angular, nodes, ww, a, width, qa, qw, flat, kalbach):
    """One quadrature of :func:`_unitBaseCMMean`'s cross moment: the native kernel when it is
    built, :func:`_unitBaseIntegralNumpy` (the definition) otherwise."""
    if _heating_native is None:
        return _unitBaseIntegralNumpy(x, p, angular, nodes, ww, a, width, qa, qw, flat, kalbach)
    vector = lambda v: np.ascontiguousarray(v, dtype=float)  # noqa: E731
    rr, slope = angular if kalbach else (angular, angular)
    return _heating_native.unit_base_integral(vector(x), vector(p), vector(rr), vector(slope), vector(nodes),
                                              vector(ww), float(a), float(width), float(qa), float(qw),
                                              bool(flat), bool(kalbach))


def _unitBaseIntegralNumpy(x, p, angular, nodes, ww, a, width, qa, qw, flat, kalbach):
    mapped=qa+qw*(x-a)/width
    root=np.sqrt(np.maximum(mapped,0));left=root[:-1,None];right=root[1:,None]
    r=(left+right)/2+(right-left)/2*nodes
    original=a+(r*r-qa)*width/qw
    frac=(original-x[:-1,None])/np.maximum(np.diff(x)[:,None],1e-300)
    if flat:
        density=p[:-1,None]
        norm=float(np.sum(np.diff(x)*p[:-1]))
    else:
        density=p[:-1,None]+np.diff(p)[:,None]*frac
        norm=float(np.sum(np.diff(x)*(p[:-1]+p[1:])/2))
    if kalbach:
        rr,aa=angular
        if flat:
            rr=rr[:-1,None];aa=aa[:-1,None]
        else:
            rr=rr[:-1,None]+np.diff(rr)[:,None]*frac
            aa=aa[:-1,None]+np.diff(aa)[:,None]*frac
        safe=np.where(abs(aa)>.01,aa,1.)
        # tanh of the C runtime (math.tanh), as the native kernel takes it: NumPy's own
        # vectorised tanh differs from it in the last bit.
        langevin=np.where(abs(aa)>.01,1/_crtTanh(safe)-1/safe,
                          aa*(1/3+aa*aa*(-1/45+aa*aa*(2/945-aa*aa/4725))))
        angle=rr*langevin
    else:
        mu=angular
        angle=(mu[:-1,None] if flat else mu[:-1,None]+np.diff(mu)[:,None]*frac)
    return float(np.sum((right-left)/2*ww*2*r*r*width/qw*density*angle))/norm


def _unitBaseCMMean(form, grid, k):
    """Integrate a continuous unit-base joint law, before the lab transformation.

    A blend of moments is not the moment of a unit-base blend. Each source
    density is mapped to the interpolated support. Substitution sqrt(E')
    makes the tabulated square-root cross moment polynomial on every linear
    panel. Kalbach parameters are read before unit-base mapping, as OpenMC
    samples them; Gaussian orders are doubled until their lab cross term
    agrees to .001 eV + 1e-8 incident energy.
    Interpolation of the resulting lab mean is refined on three interior
    probes to 0.1 eV + 1e-7 times incident energy; this is a sampled criterion.
    """
    from functools import lru_cache
    from kika.nuclear_data import model as m
    kalbach = isinstance(form,m.KalbachMann)
    energies,tables,flat=_tables(form.f if kalbach else form.energy)
    if flat:return None
    if any(getattr(t,"numberOfDiscrete",0) for t in tables):return None
    gauss = {4:_GL4}
    if kalbach:
        rs=list(m.toEndfTab2(form.r)[0]);slopes=list(m.toEndfTab2(form.a)[0])
        if len(rs)!=len(tables) or len(slopes)!=len(tables):
            raise ValueError("Kalbach parameter incident grids differ")
        parameters=[]
        for table,rr,aa in zip(tables,rs,slopes):
            if not np.array_equal(table.xs,rr.xs) or not np.array_equal(table.xs,aa.xs):
                raise ValueError("Kalbach parameter outgoing grids differ")
            parameters.append((np.asarray(rr.ys),np.asarray(aa.ys)))
        gauss.update({n:_gaussRule(n) for n in (8,16,32)})
        mus=None
    else:
        angular=list(form.energyAngular.function2ds)
        mus=[np.array([_expect(u,lambda x:x) for u in a.function1ds]) for a in angular]
    means=[_expect(t,lambda e:e) for t in tables]
    ranges=[(float(t.xs[0]),float(t.xs[-1]-t.xs[0])) for t in tables]
    if any(w<=0 for _,w in ranges):return None
    if not kalbach:
        for t,mu in zip(tables,mus):
            if len(mu)!=len(t.xs):raise ValueError("energy-angle grids differ in unit-base moment")
    if not kalbach and all(a==0. for a,width in ranges):
        # A zero lower support factors sqrt(width) out of the cross moment.
        # Only normalized source moments remain; the incident mixture and
        # CM boost can then be evaluated exactly, without an incident mesh.
        unitCross=[]
        for table,mu,(a,width) in zip(tables,mus,ranges):
            x=np.asarray(table.xs);p=np.asarray(table.pdf)
            roots=np.sqrt(np.maximum(x/width,0.));left=roots[:-1,None];right=roots[1:,None]
            nodes,weights=_GL4;r=(left+right)/2+(right-left)/2*nodes
            frac=(width*r*r-x[:-1,None])/np.maximum(np.diff(x)[:,None],1e-300)
            if _isFlat(table):
                density=p[:-1,None];angle=mu[:-1,None]
            else:
                density=p[:-1,None]+np.diff(p)[:,None]*frac
                angle=mu[:-1,None]+np.diff(mu)[:,None]*frac
            norm=integral(x,p,HISTOGRAM if _isFlat(table) else LINLIN)
            unitCross.append(float(np.sum((right-left)/2*weights*2*r*r*width*density*angle))/norm)
        query=np.asarray(grid,dtype=float);widths=np.array([w for a,w in ranges]);unitMean=np.asarray(means)/widths;unitCross=np.asarray(unitCross)
        j=np.clip(np.searchsorted(energies,query,side="right")-1,0,len(energies)-1);upper=np.minimum(j+1,len(energies)-1)
        span=energies[upper]-energies[j]
        fraction=np.clip(np.divide(query-energies[j],span,out=np.zeros(len(query)),where=span>0),0.,1.)
        width=(1-fraction)*widths[j]+fraction*widths[upper]
        mean=width*((1-fraction)*unitMean[j]+fraction*unitMean[upper])
        cross=np.sqrt(width)*((1-fraction)*unitCross[j]+fraction*unitCross[upper])
        boost=k.boost(query)
        return mean+boost+2*np.sqrt(boost)*cross
    @lru_cache(maxsize=30000)
    def at(E, components=False):
        j=int(np.clip(np.searchsorted(energies,E,side="right")-1,0,len(energies)-1))
        upper=min(j+1,len(energies)-1)
        # a repeated energy (a step) has no width: its first table, as the vector form above
        theta=(E-energies[j])/(energies[upper]-energies[j]) if energies[upper]>energies[j] else 0.
        theta=float(np.clip(theta,0,1));weights=(1-theta,theta)
        qa=sum(w*ranges[i][0] for w,i in zip(weights,(j,upper)))
        qw=sum(w*ranges[i][1] for w,i in zip(weights,(j,upper)))
        mean=cross=0.
        for weight,i in zip(weights,(j,upper)):
            if weight==0:continue
            a,width=ranges[i];table=tables[i];x=np.asarray(table.xs);p=np.asarray(table.pdf)
            previous=None
            for order,(nodes,ww) in gauss.items():
                integral=_unitBaseIntegral(x,p,parameters[i] if kalbach else mus[i],nodes,ww,a,width,qa,qw,
                                           _isFlat(table),kalbach)
                if not kalbach:break
                error=(2*np.sqrt(k.boost(max(E,0))) if k.photon else 2*np.sqrt(k.awp*max(E,0))/(k.A+1))*abs(integral-previous) if previous is not None else np.inf
                if error <= .001+1e-8*max(E,0):break
                previous=integral
            else:raise ValueError("Kalbach cross-moment quadrature did not converge")
            cross+=weight*integral
            mean+=weight*(qa+qw*(means[i]-a)/width)
        if components:return mean,cross
        boost=k.boost(E)
        return mean+boost+2*np.sqrt(boost)*cross
    batched=_unitBaseBatch(at,tables,parameters if kalbach else mus,energies,ranges,means,gauss,kalbach,k)
    lo=max(float(np.min(grid)),float(energies[0]));hi=min(float(np.max(grid)),float(energies[-1]))
    def held(query, first):
        source=float(np.nextafter(energies[0],-np.inf)) if first else float(energies[-1])
        mean,cross=at(source,True)
        boost=k.boost(query)
        return mean+boost+2*np.sqrt(boost)*cross
    if hi<lo:return held(np.asarray(grid),bool(np.max(grid)<energies[0]))
    # An incident energy stated twice is a step (JEFF-4.0 B-11 MT16, two tables at
    # 20 MeV): each side is refined on its own, the left one up to the step's left
    # limit, and the step's own energy takes the right side's value, as at() does.
    unique,counts=np.unique(energies,return_counts=True)
    steps=[float(e) for e,c in zip(unique,counts) if c>1 and lo<e<hi]
    bounds=[lo,*steps,hi]
    meshes=[];total=0
    for a0,b0 in zip(bounds[:-1],bounds[1:]):
        nodes=np.unique(np.r_[a0,energies[(energies>a0)&(energies<b0)],b0])
        right=float(np.nextafter(b0,-np.inf)) if b0 in steps else float(b0)
        def value(E,right=right,b0=b0):
            return batched(right) if E==b0 else batched(float(E))
        _evaluateAll(batched,[right if float(E)==b0 else float(E) for E in nodes])
        values=np.array([value(float(E)) for E in nodes])
        for iteration in range(30):
            additions=[]
            _evaluateAll(batched,[float(a+(b-a)*fraction) for a,b in zip(nodes[:-1],nodes[1:]) if b!=a
                                  for fraction in (.25,.5,.75)])
            for a,b,va,vb in zip(nodes[:-1],nodes[1:],values[:-1],values[1:]):
                if b==a:continue
                for fraction in (.25,.5,.75):
                    E=a+(b-a)*fraction;v=batched(float(E))
                    if abs(v-(va+(vb-va)*fraction))>.1+1e-7*E:additions.append((E,v))
            if not additions:break
            if total+len(nodes)+len(additions)>20000:raise ValueError("unit-base mean refinement exceeds capacity")
            # Each new node was already integrated while checking the error.
            # Keep those exact values and the previous nodes' values; do not
            # repeat quadrature on the enlarged mesh.
            known = dict(zip(nodes, values))
            known.update(additions)
            nodes = np.array(sorted(known))
            values = np.array([known[E] for E in nodes])
        else:raise ValueError("unit-base mean refinement did not converge")
        meshes.append((nodes,values));total+=len(nodes)
    side=np.searchsorted(np.asarray(steps,dtype=float),grid,side="right")
    output=np.empty(len(grid))
    for index,(nodes,values) in enumerate(meshes):
        mask=side==index
        output[mask]=evaluate(nodes, values, LINLIN, np.asarray(grid)[mask], outside="hold")
    below=grid<lo;above=grid>hi
    if np.any(below):output[below]=held(grid[below],True)
    if np.any(above):output[above]=held(grid[above],False)
    return output


def _unitBaseSpectrumMean(energy, grid, moment):
    """OpenMC's unit-base continuum mapping, with unmapped discrete lines."""
    energies, tables, flat = _tables(energy)
    if flat:
        return _onGrid(energies, [_expect(t, lambda e: e**moment) for t in tables], grid, True)
    parts = []
    low, width = [], []
    nodes, weights = _GL4
    for table in tables:
        x, p = np.asarray(table.xs), np.asarray(table.pdf if hasattr(table, "pdf") else table.ys)
        nd = int(getattr(table, "numberOfDiscrete", 0) or 0)
        discrete = np.array([np.sum(p[:nd]*x[:nd]**k) for k in range(3)])
        cx, cp = x[nd:], p[nd:]
        if len(cx) < 2 or cx[-1] <= cx[0]:
            return _onGrid(energies, [_expect(t, lambda e: e**moment) for t in tables], grid)
        half = np.diff(cx)/2
        points = (cx[:-1]+cx[1:])[:, None]/2 + half[:, None]*nodes
        if _isFlat(table):
            density = cp[:-1, None]
        else:
            density = cp[:-1, None]+np.diff(cp)[:, None]*(nodes+1)/2
        weighted = half[:, None]*weights*density
        continuous = np.array([np.sum(weighted*points**k) for k in range(3)])
        mass = discrete[0]+continuous[0]
        if mass <= 0:
            raise ValueError("unit-base spectrum has no positive mass")
        parts.append(np.r_[discrete, continuous]/mass)
        low.append(float(cx[0])); width.append(float(cx[-1]-cx[0]))
    parts, low, width = np.asarray(parts), np.array(low), np.array(width)
    j = np.clip(np.searchsorted(energies, grid, side="right")-1, 0, len(energies)-1)
    k = np.minimum(j+1, len(energies)-1)
    span = energies[k]-energies[j]
    fraction = np.clip(np.divide(grid-energies[j], span, out=np.zeros(len(grid)), where=span>0), 0., 1.)
    qa = (1-fraction)*low[j]+fraction*low[k]
    qw = (1-fraction)*width[j]+fraction*width[k]
    output = np.zeros(len(grid))
    for weight, ids in ((1-fraction, j), (fraction, k)):
        mass = parts[ids, 3]
        u1 = (parts[ids, 4]-low[ids]*mass)/width[ids]
        value = parts[ids, 1]+qa*mass+qw*u1
        if moment == 2:
            u2 = (parts[ids, 5]-2*low[ids]*parts[ids, 4]+low[ids]**2*mass)/width[ids]**2
            value = parts[ids, 2]+qa*qa*mass+2*qa*qw*u1+qw*qw*u2
        output += weight*value
    return output


def _analyticSpectrumMoment(spectrum, grid, power):
    """Truncated gamma moment with the source's incident parameter law.

    The small-support form avoids ratios of underflowing incomplete gamma
    functions; neither branch needs a rendered outgoing-energy grid.
    """
    from scipy.special import gammainc, gammaln, hyp1f1
    from kika.nuclear_data import model as m

    shape = 1.5 if isinstance(spectrum, m.SimpleMaxwellianFission) else 2.
    grid = np.asarray(grid, dtype=float)
    top = grid + spectrum.upperBound(0.)
    theta = np.asarray(spectrum.theta.evaluate(grid, outOfRange="hold"), dtype=float)
    active = top > 0
    if (np.any(~np.isfinite(top)) or
            np.any(active & ((theta <= 0) | ~np.isfinite(theta)))):
        raise ValueError("analytic energy moments require positive theta and finite support")
    result = np.zeros(len(grid))
    x = top[active] / theta[active]
    small = x < 1.
    value = np.empty(len(x))
    value[small] = (top[active][small] ** power * shape / (shape + power)
        * hyp1f1(shape + power, shape + power + 1, -x[small])
        / hyp1f1(shape, shape + 1, -x[small]))
    value[~small] = (theta[active][~small] ** power
        * np.exp(gammaln(shape + power) - gammaln(shape))
        * gammainc(shape + power, x[~small]) / gammainc(shape, x[~small]))
    result[active] = value
    return result


def _meanEnergyOf(form, grid, k: _Kinematics, moment=1):
    """``⟨E'^moment⟩`` in the lab of one Monte Carlo form, on ``grid``."""
    from kika.nuclear_data import model as m

    if isinstance(form, m.DistributionMixture):
        out = np.zeros(len(grid))
        for term in form.weighted:
            weight = (np.asarray(term.weight.evaluate(grid), dtype=float)
                      if term.weight is not None else 1.0)
            out = out + weight * _meanEnergyOf(term.functional, grid, k, moment)
        return out
    frame = getattr(form, "productFrame", None)
    cm = frame is not None and str(getattr(frame, "value", frame)) in ("centerOfMass", "Frame.centerOfMass")
    if isinstance(form, m.AngularTwoBody):
        # Elastic or a level, two-body in the centre of mass.
        thr = (k.A + 1.0) / k.A * max(-k.Q, 0.0)
        r2 = np.clip(1.0 - thr / np.maximum(grid, 1e-300), 0.0, None)
        ecm = (k.A / (k.A + 1.0)) ** 2 * grid * r2
        mu = _meanMu(form.angular, grid)
        if moment != 1:
            raise NotImplementedError("second moment of a two-body neutron")
        return _cmToLab(grid, ecm, np.sqrt(ecm) * mu, k)
    if isinstance(form, m.Uncorrelated):
        energy = form.energy
        if isinstance(energy, m.DiscretePhotonEnergy):
            return np.asarray(energy.outgoingEnergy(grid), dtype=float) ** moment
        if isinstance(energy, m.LevelEnergy):
            ecm = np.clip(energy.outgoingEnergy(grid), 0.0, None)
            mu = _meanMu(form.angular, grid)
            return _cmToLab(grid, ecm, np.sqrt(ecm) * mu, k)
        if isinstance(energy, m.NBodyPhaseSpace):
            n = int(energy.numberOfProducts)
            from kika._constants import NEUTRON_MASS_AMU

            Ap = float(energy.mass.value) / NEUTRON_MASS_AMU
            emax = (Ap - k.awp) / Ap * (k.A / (k.A + 1.0) * grid + k.Q)
            p = 1.5 * n - 4.0
            ecm = np.clip(emax, 0.0, None) * 1.5 / (p + 2.5)
            return _cmToLab(grid, ecm, 0.0, k)
        if energy is None:
            raise ValueError("an uncorrelated form without an energy distribution")
        if isinstance(energy, (m.SimpleMaxwellianFission, m.Evaporation)):
            mean = _analyticSpectrumMoment(energy, grid, moment)
            if not cm or k.awp == 0.0:
                return mean
            if moment != 1:
                raise NotImplementedError("second moment of a centre-of-mass spectrum")
            mu = _meanMu(form.angular, grid)
            root = _analyticSpectrumMoment(energy, grid, .5) if np.any(mu) else 0.
            return _cmToLab(grid, mean, root * mu, k)
        energies, tables, flat = _tables(energy)
        lab = not cm or k.awp == 0.0
        mean = _onGrid(energies, [_expect(t, lambda e: e ** moment) for t in tables], grid, flat)
        qualifier = getattr(energy, "interpolationQualifier", None)
        if (lab and moment in (1, 2) and
                (str(getattr(qualifier, "value", qualifier)) == "unitBase"
                 or all(hasattr(t, "pdf") for t in tables))):
            return _unitBaseSpectrumMean(energy, grid, moment)
        if lab:
            return mean
        if moment != 1:
            raise NotImplementedError("second moment of a centre-of-mass spectrum")
        root = _onGrid(energies, [_expect(t, np.sqrt) for t in tables], grid, flat)
        return _cmToLab(grid, mean, root * _meanMu(form.angular, grid), k)
    if isinstance(form, m.EnergyAngularMC):
        qualifier=getattr(form.energy,"interpolationQualifier",None)
        if cm and moment==1 and str(getattr(qualifier,"value",qualifier))=="unitBase":
            exact=_unitBaseCMMean(form,grid,k)
            if exact is not None:return exact
        energies, tables, flat = _tables(form.energy)
        mean = _onGrid(energies, [_expect(t, lambda e: e ** moment) for t in tables], grid, flat)
        if not cm or k.awp == 0.0:
            if moment in (1, 2):
                return _unitBaseSpectrumMean(form.energy, grid, moment)
            return mean
        inner = list(form.energyAngular.function2ds)
        cross = []
        for t, mus in zip(tables, inner):
            mubar = np.array([_expect(u, lambda x: x) for u in mus.function1ds])
            nodes = np.asarray(t.xs, dtype=float)
            cross.append(_expect(t, lambda e, nodes=nodes, mubar=mubar:
                                 np.sqrt(e) * evaluate(nodes, mubar, LINLIN, e, outside="hold")))
        return _cmToLab(grid, mean, _onGrid(energies, cross, grid, flat), k)
    if isinstance(form, m.KalbachMann):
        if not cm or k.awp==0.:
            return _unitBaseSpectrumMean(form.f,grid,moment)
        if moment==1:
            exact=_unitBaseCMMean(form,grid,k)
            if exact is not None:return exact
        energies, tables, flat = _tables(form.f)
        mean = _onGrid(energies, [_expect(t, lambda e: e ** moment) for t in tables], grid, flat)
        rs = list(m.toEndfTab2(form.r)[0])
        As = list(m.toEndfTab2(form.a)[0])
        cross = []
        for t, r, a in zip(tables, rs, As):
            def g(e, r=r, a=a):
                rr = evaluate(r.xs, r.ys, LINLIN, e, outside="hold")
                aa = evaluate(a.xs, a.ys, LINLIN, e, outside="hold")
                safe = np.where(np.abs(aa) > 1e-6, aa, 1.0)
                mu = np.where(np.abs(aa) > 1e-6, 1.0 / np.tanh(safe) - 1.0 / safe, aa / 3.0)
                return np.sqrt(e) * rr * mu
            cross.append(_expect(t, g))
        return _cmToLab(grid, mean, _onGrid(energies, cross, grid, flat), k)
    raise ValueError(f"no mean energy for a {type(form).__name__}")


#: The style label of the processed (sampled) forms.
MONTE_CARLO = "MonteCarlo"


def _tabulatedYield(product, grid):
    """The product's multiplicity on ``grid``: its Monte Carlo form, else the evaluated one."""
    multiplicity = product.multiplicity
    if multiplicity is None:
        return np.zeros(len(grid))
    function = multiplicity.forms.get(MONTE_CARLO) or multiplicity.form
    if function is None:
        return np.zeros(len(grid))
    return np.asarray(function.evaluate(grid), dtype=float)


def _yield(product, grid):
    """The product's multiplicity on the grid being heated; of a photon of MF13, its production over the reaction there."""
    plain = _tabulatedYield(product, grid)
    produced, section = _PRODUCED.get().get(id(product), (None, None))
    if produced is None:
        return plain
    return np.divide(produced, section, out=plain.copy(), where=section > 0)


def _sectionOn(suite, evaluation, reaction, grid, sigma) -> np.ndarray:
    """The cross section on ``grid`` of a reaction, of a sum, or of what photons are stated on without either."""
    mt = reaction.ENDF_MT
    if any(reaction is orphan for orphan in getattr(suite, "orphanProducts", None) or ()):
        source = next((r for r in getattr(evaluation, "orphanProducts", None) or () if r.ENDF_MT == mt), reaction)
        return np.asarray(next(iter(source.crossSection.forms.values())).evaluate(grid), dtype=float)
    if mt in sigma:
        return np.asarray(sigma[mt], dtype=float)
    if mt == 18 and (whole := _fissionCross(sigma, grid)) is not None:
        return whole
    present = {r.ENDF_MT for r in [*suite.reactions, *getattr(suite, "fissionComponents", ())]}
    return sum((np.asarray(sigma[part], dtype=float) for part in sorted(present & set(SUM_MEMBERS.get(mt, ())))
                if part in sigma), np.zeros(len(grid)))


def _producedPhotons(suite, evaluation, grid, sigma) -> dict:
    """``{id(product): (production, cross section)}`` on ``grid`` of the photons of MF13.

    The production is that of the evaluation at every temperature, linear between its energies, which the
    multiplicity made of it is not; the cross section is the one that multiplies the yield.
    """
    from kika.algebra.evaluate import sample_on_union
    from kika.algebra.laws import LINLIN, interval_laws
    from kika.algebra.refine import to_linlin
    from kika.nuclear_data.model import Reference, XYs1d

    def table(form):
        x, y, pairs = form.toEndfRegions()
        return to_linlin(np.asarray(x, dtype=float), np.asarray(y, dtype=float), interval_laws(len(x), pairs))

    found = {}
    if evaluation is None:
        return found
    orphans = list(getattr(evaluation, "orphanProducts", None) or ())
    for source in [*evaluation.reactions, *orphans]:
        fields = getattr(getattr(source, "provenance", None), "headerFields", None) or {}
        if "mf13" not in fields:
            continue
        mt = source.ENDF_MT
        summed = next((r for r in [*suite.reactions, *suite.sums] if r.ENDF_MT == mt), None)
        host = summed or next((r for r in getattr(suite, "orphanProducts", None) or () if r.ENDF_MT == mt), None)
        if host is None:
            continue
        divisor = source.crossSection.forms.get("eval")
        if isinstance(divisor, Reference):
            divisor = evaluation.findReactionByENDF_MT(mt).crossSection.forms.get("eval")
        elif summed is not None and any(source is orphan for orphan in orphans):
            divisor = next(iter(summed.crossSection.forms.values()))
        if divisor is None:
            continue
        sx, sy = table(divisor)
        section = _sectionOn(suite, evaluation, host, grid, sigma)
        for product in host.outputChannel.products:
            if product.pid == "photon" and product.multiplicity is not None and product.multiplicity.form is not None:
                x, y = table(product.multiplicity.form)
                production = XYs1d(xs=x, ys=y * sample_on_union(sx, sy, LINLIN, x))
                found[id(product)] = (np.asarray(production.evaluate(grid), dtype=float), section)
    return found


def _distribution(product):
    component = product.distribution
    if component is None or MONTE_CARLO not in component.forms:
        return None
    return component.forms[MONTE_CARLO]


# ----------------------------------------------------------------------
# Damage per path
# ----------------------------------------------------------------------

#: The displacement models the MT444 pass computes alongside it (joint quadratures),
#: and where it keeps their values for the models' own passes to take: set by
#: _heatingOf when displacements are asked for. A quadrature that has a joint form
#: then evaluates the damage energy once per recoil for all of them.
#: What :func:`_producedPhotons` found in the suite being heated.
_PRODUCED = contextvars.ContextVar("kika_produced_photons", default={})
_JOINT = contextvars.ContextVar("kika_joint_displacements", default=None)
_JOINT_STORE = contextvars.ContextVar("kika_joint_store", default=None)


def _jointModels() -> tuple:
    """The models to compute jointly now: only on MT444's pass, when asked."""
    if _DISPLACEMENTS.get() is not None:
        return ()
    return _JOINT.get() or ()


def _jointKey(name, grid, *parts):
    grid = np.ascontiguousarray(grid, dtype=float)
    return (name, len(grid), hash(grid.tobytes())) + tuple(parts)


def _jointRecall(key):
    """A model pass's value, kept by MT444's joint quadrature (None if there is none)."""
    model, store = _DISPLACEMENTS.get(), _JOINT_STORE.get()
    if model is None or store is None or key not in store:
        return None
    return store[key].get(model.name)


def _jointKeep(key, models, values):
    store = _JOINT_STORE.get()
    if store is not None:
        store[key] = {m.name: np.array(values[:, 1 + k]) for k, m in enumerate(models)}


def _jointly(function, form, grid, *args):
    """``function(form, grid, *args)`` of the pass in hand; MT444's keeps the columns of the models for their own passes.

    ``function`` gives a column, or with ``models`` MT444's and theirs from the same recoils.
    """
    forms = form if isinstance(form, tuple) else (form,)
    key = _jointKey(function.__name__, grid, tuple(map(id, forms)),
                    *((v.A, v.Q, v.awp, v.photon) if isinstance(v, _Kinematics) else v for v in args))
    kept = _jointRecall(key)
    if kept is not None:
        return kept
    models = _jointModels()
    values = function(form, grid, *args, **(dict(models=models) if models else {}))
    if models:
        _jointKeep(key, models, values)
    return values[:, 0]


def _jointPacked(models) -> tuple:
    """(mode, ed, b, c) of up to two models for the joint native kernels."""
    packed = []
    for m_ in list(models)[:2]:
        packed += [m_.mode, float(m_.ed), float(m_.b), float(m_.c)]
    while len(packed) < 8:
        packed += [0, 0.0, 0.0, 1.0]
    return tuple(packed)


def _damageEnergy(E, Zr, Ar, Zl, Al):
    """:func:`lindhard`'s partition with no threshold, in its vector order of operations."""
    E = np.atleast_1d(np.asarray(E, dtype=float))
    if Zr == 0:
        return np.zeros_like(E)
    el, fl = _lindhardConstants(Zr, Ar, Zl, Al)
    ep = np.maximum(E, 0.0)
    ep /= el
    out, term = _lindhardPowers(ep)
    out *= 3.4008
    term *= 0.40244
    out += term
    out += ep
    out *= fl
    out += 1.0
    np.divide(E, out, out=out)
    return out


def _jointValues(E, partition, ed, models):
    """``(3, ...)``: MT444's damage energy (cut at ``ed``) and up to two models' N_d."""
    shape = np.shape(E)
    E = np.asarray(E, dtype=float).reshape(-1)
    T = _damageEnergy(E, *partition)
    out = np.zeros((3,) + E.shape)
    out[0] = np.where(T >= ed, T, 0.0)
    for k, m_ in enumerate(list(models)[:2]):
        out[1 + k] = m_.count(T)
    return out.reshape((3,) + shape)


def _damageScale(ed) -> float:
    """Factor of the quadratures' absolute tolerances, stated in eV for values over an ``E_d``:
    1e-5 without one, where any small value counts, and ``0.8/(2 E_d)`` for displacements."""
    model = _DISPLACEMENTS.get()
    if model is not None:
        return 0.8 / (2.0 * model.ed)
    return 1.0 if ed > 0 else 1e-5


#: Relative tolerance of the displacement quadratures: N_d's own constants carry
#: 2-10 % (Nordlund et al. 2018, table 1), so 1e-4 is ample; MT444 keeps its own.
DISPLACEMENT_RTOL = 1e-4


def _relTol(rtol: float) -> float:
    """A damage quadrature's relative tolerance: its own for MT444, at least
    DISPLACEMENT_RTOL under a displacement model."""
    return rtol if _DISPLACEMENTS.get() is None else max(rtol, DISPLACEMENT_RTOL)


def _recoilThreshold(ed, Zr, Ar, Zl, Al) -> float:
    """The recoil energy whose damage energy is ``ed`` (the active model's own under one),
    where the integrand steps and a quadrature has to split."""
    model = _DISPLACEMENTS.get()
    if Zr == 0:
        return ed
    return _thresholdOf(float(ed if model is None else model.ed), float(Zr), float(Ar), float(Zl), float(Al))


def _decades(edge) -> np.ndarray:
    """Recoil energies a decade apart from ``edge`` (from 1e-4 eV without a threshold)."""
    return (edge if edge > 0 else 1e-4) * 10. ** np.arange(13)


from functools import lru_cache as _lru_cache


@_lru_cache(maxsize=4096)
def _thresholdOf(target, Zr, Ar, Zl, Al) -> float:
    el, fl = _lindhardConstants(Zr, Ar, Zl, Al)

    def T(E):
        ep = E / el
        sixth, threeQuarters = _lindhardPowers(ep)
        return E / (1.0 + fl * (3.4008 * sixth + 0.40244 * threeQuarters + ep))

    lo, hi = target, 2.0 * target
    while T(hi) < target:
        lo, hi = hi, 2.0 * hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if T(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * hi:
            break
    return hi


def _recoilKink(Zr, Ar, Zl, Al) -> List[float]:
    """Under a displacement model, the recoil energy where ``T_d = 2 E_d/0.8``: N_d's
    kink (constant 1 below, linear above), where a quadrature must split too."""
    model = _DISPLACEMENTS.get()
    if model is None or Zr == 0:
        return []
    return [_thresholdOf(2.0 * float(model.ed) / 0.8, float(Zr), float(Ar), float(Zl), float(Al))]


def _nativeModel():
    """``(mode, ed, b, c)`` of the active displacement model for the native kernel."""
    model = _DISPLACEMENTS.get()
    return (0, 0.0, 0.0, 1.0) if model is None else (model.mode, float(model.ed), float(model.b), float(model.c))


def _twoBodyChunk(cuts,u,w,x,p,offset,slope,partition,ed,hist):
    """One angular quadrature of :func:`_twoBodyDamage` before its mass division:
    Gauss nodes ``u``/``w`` on each panel between ``cuts``, the recoil
    ``offset - slope*mu`` through :func:`lindhard`. Native when built;
    :func:`_twoBodyChunkNumpy` is the definition."""
    if _heating_native is None:
        return _twoBodyChunkNumpy(cuts,u,w,x,p,offset,slope,partition,ed,hist)
    el,fl=(float(c) for c in _lindhardConstants(*partition))
    return _heating_native.twobody_chunk(cuts,u,w,x,p,float(offset),float(slope),el,fl,float(ed),bool(hist),
        *_nativeModel())


def _twoBodyChunkNumpy(cuts,u,w,x,p,offset,slope,partition,ed,hist):
    half=np.diff(cuts)/2;mid=(cuts[:-1]+cuts[1:])/2
    mu=mid[:,None]+half[:,None]*u
    density=evaluate(x, p, HISTOGRAM if hist else LINLIN, mu, outside="hold")
    return float(np.sum(half[:,None]*w*density*lindhard(np.maximum(offset-slope*mu,0.),*partition,ed)))


def _twoBodyChunkJoint(cuts,u,w,x,p,offset,slope,partition,ed,hist,models):
    """:func:`_twoBodyChunk` for MT444 and the models at once: an array of 3."""
    if _heating_native is None:
        return _twoBodyChunkJointNumpy(cuts,u,w,x,p,offset,slope,partition,ed,hist,models)
    el,fl=(float(c) for c in _lindhardConstants(*partition))
    return np.array(_heating_native.twobody_chunk_joint(cuts,u,w,x,p,float(offset),float(slope),el,fl,float(ed),
        bool(hist),*_jointPacked(models)))


def _twoBodyChunkJointNumpy(cuts,u,w,x,p,offset,slope,partition,ed,hist,models):
    half=np.diff(cuts)/2;mid=(cuts[:-1]+cuts[1:])/2
    mu=mid[:,None]+half[:,None]*u
    density=evaluate(x, p, HISTOGRAM if hist else LINLIN, mu, outside="hold")
    values=_jointValues(np.maximum(offset-slope*mu,0.),partition,ed,models)
    factor=half[:,None]*w*density
    return np.array([float(np.sum(factor*values[c])) for c in range(3)])


def _emissionLaw(E, A, mass, cm=None):
    """Constants of the energy deposited by an emission of energy ``e`` at cosine ``mu``, as :func:`_lawAt` uses them.

    The residual's recoil of a lab emission (``cm`` None: ``A`` neutron masses), or the lab
    energy of the particle itself, given in the centre of mass (``cm`` true) or in the lab.
    """
    if cm is not None and not cm:
        return 0., 1., 0., 0., 2. * mass, 0.
    boost = Boost(E, A)
    if cm is None:
        return float(boost.P * boost.P), 2. * mass, 1., float(2. * boost.P), 2. * mass, A * NEUTRON_REST_ENERGY
    return float(boost.coshLess1 * mass), float(1. + boost.coshLess1), 0., float(boost.sinh), 2. * mass, 0.


def _lawAt(law, e):
    """``(centre, spread)``: ``centre - spread*mu`` is the energy, or the squared momentum of a residual."""
    c0, c1, c2, s, twice, _ = law
    return c0 + e * (c1 + c2 * e), s * np.sqrt(e * (e + twice))


def _lawEnergy(value, rest):
    return value / (np.sqrt(rest * rest + value) + rest) if rest else value


def _lawEdge(law, energy):
    """The value of ``centre - spread*mu`` at which ``energy`` is deposited."""
    return energy * (energy + 2. * law[5]) if law[5] else energy


def _lawCuts(law, energy):
    """The emission energies at which ``energy`` is deposited at ``mu = -1`` and ``mu = 1``."""
    c0, c1, _, s, twice, rest = law
    if not rest:
        centre, spread = c0 + energy * c1, s * np.sqrt(energy * (energy + twice))
        return centre - spread, centre + spread
    mass, out = 0.5 * twice, []
    for sign in (-1., 1.):
        p = 0.5 * s + sign * np.sqrt(_lawEdge(law, energy))
        out.append(p * p / (np.sqrt(mass * mass + p * p) + mass))
    return tuple(out)


def _emissionChunkJoint(cuts,g,w,mu,wm,x,p,low,width,oldwidth,law,thresholds,ed,partition,hist,lab,models):
    """:func:`_emissionChunk` for MT444 and the models at once: an array of 3. The
    angular range runs to the lowest recoil threshold of the three (``thresholds``,
    up to 3), split at the others so no Gauss panel holds a step; ``ed`` is MT444's cut."""
    thresholds=(list(thresholds)+[thresholds[-1]]*3)[:3]
    if _heating_native is None:
        return _emissionChunkJointNumpy(cuts,g,w,mu,wm,x,p,low,width,oldwidth,law,thresholds,ed,
                                        partition,hist,lab,models)
    noRecoil=partition[0]==0
    el,fl=(1.,1.) if noRecoil else (float(c) for c in _lindhardConstants(*partition))
    cuts,g,w,mu,wm,x,p=(np.ascontiguousarray(a,dtype=float) for a in (cuts,g,w,mu,wm,x,p))
    return np.array(_heating_native.emission_chunk_joint(cuts,g,w,mu,wm,x,p,float(low),float(width),float(oldwidth),
        *law,*(float(r) for r in thresholds),el,fl,float(ed),bool(hist),
        bool(lab),noRecoil,*_jointPacked(models)))


def _emissionChunkJointNumpy(cuts,g,w,mu,wm,x,p,low,width,oldwidth,law,thresholds,ed,partition,hist,lab,models):
    aa=np.sqrt(cuts[:-1]);bb=np.sqrt(cuts[1:]);half=(bb-aa)/2
    v=(aa[:,None]+bb[:,None])/2+half[:,None]*g;ep=v*v
    source=x[0]+(ep-low)*oldwidth/width
    density=evaluate(x, p, HISTOGRAM if hist else LINLIN, source, outside="hold")
    if partition[0]==0:
        angular=np.zeros((3,)+ep.shape)
    elif lab:
        angular=_jointValues(ep,partition,ed,models)
    else:
        centre,spread=_lawAt(law,ep)
        angular=np.zeros((3,)+ep.shape)
        start=np.full(ep.shape,-1.)
        for s,r in enumerate(sorted(thresholds,reverse=True)):
            if s and r==sorted(thresholds,reverse=True)[s-1]:continue
            stop=np.clip(np.divide(centre-_lawEdge(law,r),spread,out=np.ones_like(ep),where=spread>0),-1.,1.)
            stop=np.where(stop>start,stop,start)
            angle=(start[...,None]+stop[...,None])/2+((stop[...,None]-start[...,None])/2)*mu
            recoil=_lawEnergy(np.maximum(0.,centre[...,None]-spread[...,None]*angle),law[5])
            values=_jointValues(recoil,partition,ed,models)
            for c in range(3):
                angular[c]+=np.sum(wm*values[c],axis=-1)*(stop-start)/4
            start=stop
    factor=w*half[:,None]*2*v*density*oldwidth/width
    return np.array([float(np.sum(factor*angular[c])) for c in range(3)])


_ORDERS_TWO_BODY = (8, 16, 32, 64)
_ORDERS_EMISSION = (8, 16, 32, 64, 128)


@functools.lru_cache(maxsize=None)
def _gaussRule(order):
    rule = np.polynomial.legendre.leggauss(order)
    for values in rule:
        values.flags.writeable = False
    return rule


@functools.lru_cache(maxsize=None)
def _gaussConcatenated(orders):
    """The Gauss-Legendre nodes and weights of ``orders``, one order after the other."""
    rules = [_gaussRule(n) for n in orders]
    return (np.ascontiguousarray(np.concatenate([r[0] for r in rules])),
            np.ascontiguousarray(np.concatenate([r[1] for r in rules])))


def _packedTables(tables):
    """``(xs, ps, starts)``: the tables' points one table after the other."""
    xs = np.ascontiguousarray(np.concatenate([np.asarray(t[0], dtype=float) for t in tables]))
    ps = np.ascontiguousarray(np.concatenate([np.asarray(t[1], dtype=float) for t in tables]))
    starts = np.cumsum([0] + [len(t[0]) for t in tables]).astype(float)
    return xs, ps, starts


def _packedModels(models):
    """(mode, ed, b, c) twice for the batches: the joint models, else the active one."""
    if models is not None:
        return _jointPacked(models)
    return _nativeModel() + (0, 0.0, 0.0, 1.0)


def _twoBodyBatch(at, data, energies, flat, A, Q, elastic, cutoff, threshold, edLast, rcuts, partition, ed,
                  scales, rels, models=None):
    """:func:`_twoBodyDamage`'s ``at`` (joint: :func:`_twoBodyDamageJoint`'s) as a
    :class:`_Batched` over the native ``twobody_batch``; ``at`` itself without the kernel.
    The arguments are those ``at`` closes over, its constants formed as it forms them."""
    if _heating_native is None:
        return at
    xs, ps, starts = _packedTables(data)
    hists = np.array([float(bool(d[2])) for d in data])
    norms = np.array([float(d[3]) for d in data])
    u, w = _gaussConcatenated(_ORDERS_TWO_BODY)
    el, fl = (float(c) for c in _lindhardConstants(*partition))
    joint = models is not None
    constants = (float(A), float(Q), float(cutoff), float(threshold), float(edLast), el, fl,
                 float(ed), bool(elastic), bool(flat), joint) + _packedModels(models)
    vectors = (xs, ps, starts, hists, norms, np.ascontiguousarray(energies, dtype=float), u, w,
               np.ascontiguousarray(rcuts, dtype=float), np.ascontiguousarray(scales, dtype=float),
               np.ascontiguousarray(rels, dtype=float))

    def compute(points):
        points = np.ascontiguousarray(points, dtype=float)
        out = np.empty(len(points) * (3 if joint else 1))
        status = np.empty(len(points))
        _heating_native.twobody_batch(points, out, status, *vectors, *constants)
        values = [np.array(row) for row in out.reshape(-1, 3)] if joint else out.tolist()
        for i in np.flatnonzero(status):
            values[i] = at(float(points[i]))
        return values
    return _Batched(at, compute)


def _emissionBatch(at, prepared, energies, flat, A, mass, cm, extra, partition, ed,
                   edges, scales, rels, models=None):
    """:func:`_tabulatedEmissionDamage`'s ``at`` (joint: its joint form's) as a
    :class:`_Batched` over the native ``emission_batch``; ``at`` itself without the
    kernel. ``extra`` are the recoil energies whose outgoing-energy cuts ``at`` adds;
    ``edges`` the chunk's threshold or its three; ``A, mass, cm`` are :func:`_emissionLaw`'s."""
    if _heating_native is None:
        return at
    xs, ps, starts = _packedTables(prepared)
    hists = np.array([float(bool(t[2])) for t in prepared])
    widths = np.array([float(t[3]) for t in prepared])
    g, w = _gaussConcatenated(_ORDERS_EMISSION)
    noRecoil = partition[0] == 0
    el, fl = (1., 1.) if noRecoil else (float(c) for c in _lindhardConstants(*partition))
    joint = models is not None
    three = (list(edges) + [edges[-1]] * 3)[:3]
    constants = (float(A), float(mass), *(float(v) for v in three), el, fl, float(ed),
                 0 if cm is None else 1 if cm else 2, bool(flat), bool(noRecoil), joint) + _packedModels(models)
    vectors = (xs, ps, starts, hists, widths, np.ascontiguousarray(energies, dtype=float), g, w,
               np.ascontiguousarray(extra, dtype=float), np.ascontiguousarray(scales, dtype=float),
               np.ascontiguousarray(rels, dtype=float))

    def compute(points):
        points = np.ascontiguousarray(points, dtype=float)
        out = np.empty(len(points) * (3 if joint else 1))
        status = np.empty(len(points))
        _heating_native.emission_batch(points, out, status, *vectors, *constants)
        values = [np.array(row) for row in out.reshape(-1, 3)] if joint else out.tolist()
        for i in np.flatnonzero(status):
            values[i] = at(float(points[i]))
        return values
    return _Batched(at, compute)


def _unitBaseBatch(at, tables, angular, energies, ranges, means, gauss, kalbach, k):
    """:func:`_unitBaseCMMean`'s ``at`` as a :class:`_Batched` over the native
    ``unitbase_batch``; ``at`` itself without the kernel. ``angular`` is each table's
    mean cosines, or its Kalbach ``(r, a)``."""
    if _heating_native is None:
        return at
    data = [(np.asarray(t.xs, dtype=float), np.asarray(t.pdf, dtype=float)) for t in tables]
    xs, ps, starts = _packedTables(data)
    flats = np.array([float(bool(_isFlat(t))) for t in tables])
    pairs = [a if kalbach else (a, a) for a in angular]
    angle = np.ascontiguousarray(np.concatenate([np.asarray(r, dtype=float) for r, _ in pairs]))
    slope = np.ascontiguousarray(np.concatenate([np.asarray(s, dtype=float) for _, s in pairs]))
    rules = [gauss[n] for n in ((4, 8, 16, 32) if kalbach else (4,))]
    nodes = np.ascontiguousarray(np.concatenate([r[0] for r in rules]))
    weights = np.ascontiguousarray(np.concatenate([r[1] for r in rules]))
    vectors = (xs, ps, starts, flats, angle, slope, np.ascontiguousarray(energies, dtype=float),
               np.array([float(a) for a, _ in ranges]), np.array([float(w) for _, w in ranges]),
               np.array([float(m_) for m_ in means]), nodes, weights)
    constants = (float(k.awp), float(k.A), float(k.awp / (k.A + 1.0) ** 2),
                 float(0.5 * k.awp * NEUTRON_REST_ENERGY), float(k.A * NEUTRON_REST_ENERGY),
                 bool(kalbach), bool(k.photon))

    def compute(points):
        points = np.ascontiguousarray(points, dtype=float)
        out = np.empty(len(points))
        status = np.empty(len(points))
        _heating_native.unitbase_batch(points, out, status, *vectors, *constants)
        values = out.tolist()
        for i in np.flatnonzero(status):
            values[i] = at(float(points[i]))
        return values
    return _Batched(at, compute)


def _twoBodyRecoil(E,A,Q,elastic):
 """``(offset, slope)`` of the recoil ``offset - slope*mu``, mu the neutron's cosine in the centre of mass."""
 boost=Boost(E,A)
 if elastic:half=boost.elastic(A);return half,half
 return boost.partner(Q,NEUTRON_REST_ENERGY)


def _elasticCutoff(recoil,A):
 """The incident energy whose head-on elastic recoil is ``recoil``."""
 m=NEUTRON_REST_ENERGY;b=2*m-recoil
 return recoil*(1+A)**2*m/A/(b+np.sqrt(b*b+2*recoil*(1+A)**2*m/A))


@_reused
def _twoBodyDamage(form,grid,A,Q,Z,ed,elastic):
 """Two-body recoil damage on normalized angular panels.

 Split at the displacement threshold and recoil decades, double Gaussian
 orders to .001 eV + 1e-8 relative agreement, then refine incident-energy
 interpolation at three interior probes to .01 eV + 1e-5 relative error.
 These are sampled convergence criteria, with explicit resource limits.
 """
 from functools import lru_cache
 grid=np.asarray(grid,dtype=float)
 key=_jointKey('twoBody',grid,id(form),A,Q,Z,ed,elastic)
 kept=_jointRecall(key)
 if kept is not None:return kept
 models=_jointModels()
 if models:
  values=_twoBodyDamageJoint(form,grid,A,Q,Z,ed,elastic,models)
  _jointKeep(key,models,values)
  return values[:,0]
 kink=_recoilKink(Z,A,Z,A);edge=_recoilThreshold(ed,Z,A,Z,A);scale=_damageScale(ed);rt8=_relTol(1e-8);rt5=_relTol(1e-5)
 angular=getattr(form,'angular',None);isotropic=angular is None or type(angular).__name__=='Isotropic2d'
 if isotropic:energies=np.array([grid[0]]);tables=None;flat=False
 else:energies,tables,flat=_tables(angular)
 gauss={n:_gaussRule(n) for n in (8,16,32,64)}
 data=[]
 for t in tables or []:
  x=np.asarray(t.xs);p=np.asarray(t.pdf if hasattr(t,'pdf') else t.ys);hist=_isFlat(t)
  norm=integral(x,p,HISTOGRAM if hist else LINLIN)
  if not norm>0:raise ValueError('angular damage requires a positive density mass')
  data.append((x,p,hist,norm))
 cutoff=_elasticCutoff(edge,A) if elastic else 0.
 threshold=(A+1)/A*max(-Q,0.)
 @lru_cache(maxsize=30000)
 def at(E):
  if E<cutoff or E<threshold:return 0.
  offset,slope=_twoBodyRecoil(E,A,Q,elastic)
  if slope==0:return float(lindhard(offset,Z,A,Z,A,ed))
  last=min(1.,(offset-edge)/slope)
  if last<=-1:return 0.
  j=int(np.clip(np.searchsorted(energies,E,side='right')-1,0,len(energies)-1));k=min(j+1,len(energies)-1)
  f=float(np.clip((E-energies[j])/(energies[k]-energies[j]),0,1)) if k!=j and not flat else 0.
  rcuts=np.r_[_decades(edge),kink];mcuts=(offset-rcuts)/slope;mcuts=mcuts[(mcuts>-1)&(mcuts<last)]
  value=0.
  for idx,weight in ((j,1-f),(k,f)):
   if weight==0:continue
   if isotropic:x=np.array([-1.,1.]);p=np.array([.5,.5]);hist=False;norm=1.
   else:x,p,hist,norm=data[idx]
   cuts=np.unique(np.r_[-1.,x[(x>-1)&(x<last)],mcuts,last])
   previous=None
   for n in (8,16,32,64):
    u,w=gauss[n]
    integral=_twoBodyChunk(cuts,u,w,x,p,offset,slope,(Z,A,Z,A),ed,hist)/norm
    if previous is not None and abs(integral-previous)<=.001*scale+rt8*abs(integral):break
    previous=integral
   else:raise ValueError('two-body damage angular quadrature did not converge')
   value+=weight*integral
  return value
 at=_twoBodyBatch(at,data if not isotropic else [(np.array([-1.,1.]),np.array([.5,.5]),False,1.)],energies,flat,A,Q,elastic,
                  cutoff,threshold,edge,np.r_[_decades(edge),kink],(Z,A,Z,A),ed,[scale],[rt8])
 lo,hi=float(grid.min()),float(grid.max())
 if hi==lo:return np.full(len(grid),at(lo))
 nodes=np.unique(np.r_[lo,hi,energies[(energies>lo)&(energies<hi)],_geometric(lo,hi,step=2.),cutoff,threshold,_openingEnergy(Q,A)]);nodes=nodes[(nodes>=lo)&(nodes<=hi)]
 for start in (cutoff,threshold):
  if lo<start<=hi:nodes=np.unique(np.r_[nodes,np.nextafter(start,-np.inf)])
 values=_evaluateAll(at,nodes)
 for _ in range(30):
  additions={}
  _evaluateAll(at,[float(a+(b-a)*fraction) for a,b in zip(nodes[:-1],nodes[1:]) for fraction in (.25,.5,.75)])
  for a,b,va,vb in zip(nodes[:-1],nodes[1:],values[:-1],values[1:]):
   for fraction in (.25,.5,.75):
    e=float(a+(b-a)*fraction)
    if not a<e<b:continue
    v=at(e)
    if abs(v-(va+(vb-va)*fraction))>.01*scale+rt5*abs(v):additions[e]=v
  if not additions:return _onGrid(nodes,values,grid)
  if len(nodes)+len(additions)>20000:raise ValueError('two-body damage interpolation exceeds resource cap')
  known=dict(zip(nodes,values));known.update(additions);nodes=np.array(sorted(known));values=np.array([known[e] for e in nodes])
 raise ValueError('two-body damage interpolation did not converge')


@_reused
def _twoBodyDamageJoint(form,grid,A,Q,Z,ed,elastic,models):
 """:func:`_twoBodyDamage` for MT444 and the models at once, ``(len(grid), 3)``.

 One quadrature: the cuts are the union of the three (MT444's ``ed``, each
 model's step and kink), the angular range starts at the lowest threshold, each
 component converges to its own tolerance (MT444's, and for N_d the scaled
 absolute and DISPLACEMENT_RTOL relative), and the incident-energy refinement
 adds a node where any component asks for it. MT444 is then within its
 tolerance of the separate quadrature, not bit for bit.
 """
 from functools import lru_cache
 partition=(Z,A,Z,A)
 thresholds=[_thresholdOf(float(ed),*map(float,partition))]+[_thresholdOf(float(m_.ed),*map(float,partition)) for m_ in models]
 kinks=[_thresholdOf(2.*float(m_.ed)/0.8,*map(float,partition)) for m_ in models]
 edLow=min(thresholds)
 scales=np.array([1. if ed>0 else 1e-5]+[0.8/(2.*m_.ed) for m_ in models]+[1.]*(2-len(models)))
 rel8=np.array([1e-8]+[max(1e-8,DISPLACEMENT_RTOL)]*2);rel5=np.array([1e-5]+[max(1e-5,DISPLACEMENT_RTOL)]*2)
 angular=getattr(form,'angular',None);isotropic=angular is None or type(angular).__name__=='Isotropic2d'
 if isotropic:energies=np.array([grid[0]]);tables=None;flat=False
 else:energies,tables,flat=_tables(angular)
 gauss={n:_gaussRule(n) for n in (8,16,32,64)}
 data=[]
 for t in tables or []:
  x=np.asarray(t.xs);p=np.asarray(t.pdf if hasattr(t,'pdf') else t.ys);hist=_isFlat(t)
  norm=integral(x,p,HISTOGRAM if hist else LINLIN)
  if not norm>0:raise ValueError('angular damage requires a positive density mass')
  data.append((x,p,hist,norm))
 cutoff=_elasticCutoff(edLow,A) if elastic else 0.
 threshold=(A+1)/A*max(-Q,0.)
 zero=np.zeros(3)
 @lru_cache(maxsize=30000)
 def at(E):
  if E<cutoff or E<threshold:return zero
  offset,slope=_twoBodyRecoil(E,A,Q,elastic)
  if slope==0:return _jointValues(np.array([offset]),partition,ed,models)[:,0]
  last=min(1.,(offset-edLow)/slope)
  if last<=-1:return zero
  j=int(np.clip(np.searchsorted(energies,E,side='right')-1,0,len(energies)-1));k=min(j+1,len(energies)-1)
  f=float(np.clip((E-energies[j])/(energies[k]-energies[j]),0,1)) if k!=j and not flat else 0.
  rcuts=np.r_[_decades(edLow),thresholds,kinks];mcuts=(offset-rcuts)/slope;mcuts=mcuts[(mcuts>-1)&(mcuts<last)]
  value=np.zeros(3)
  for idx,weight in ((j,1-f),(k,f)):
   if weight==0:continue
   if isotropic:x=np.array([-1.,1.]);p=np.array([.5,.5]);hist=False;norm=1.
   else:x,p,hist,norm=data[idx]
   cuts=np.unique(np.r_[-1.,x[(x>-1)&(x<last)],mcuts,last])
   previous=None
   for n in (8,16,32,64):
    u,w=gauss[n]
    integral=_twoBodyChunkJoint(cuts,u,w,x,p,offset,slope,partition,ed,hist,models)/norm
    if previous is not None and np.all(np.abs(integral-previous)<=.001*scales+rel8*np.abs(integral)):break
    previous=integral
   else:raise ValueError('two-body damage angular quadrature did not converge')
   value=value+weight*integral
  return value
 at=_twoBodyBatch(at,data if not isotropic else [(np.array([-1.,1.]),np.array([.5,.5]),False,1.)],energies,flat,A,Q,elastic,
                  cutoff,threshold,edLow,np.r_[_decades(edLow),thresholds,kinks],partition,ed,
                  scales,rel8,models)
 lo,hi=float(grid.min()),float(grid.max())
 if hi==lo:return np.tile(at(lo),(len(grid),1))
 nodes=np.unique(np.r_[lo,hi,energies[(energies>lo)&(energies<hi)],_geometric(lo,hi,step=2.),cutoff,threshold,_openingEnergy(Q,A)]);nodes=nodes[(nodes>=lo)&(nodes<=hi)]
 for start in (cutoff,threshold):
  if lo<start<=hi:nodes=np.unique(np.r_[nodes,np.nextafter(start,-np.inf)])
 values=np.array(_evaluateAllRows(at,nodes))
 for _ in range(30):
  additions={}
  _evaluateAllRows(at,[float(a+(b-a)*fraction) for a,b in zip(nodes[:-1],nodes[1:]) for fraction in (.25,.5,.75)])
  for a,b,va,vb in zip(nodes[:-1],nodes[1:],values[:-1],values[1:]):
   for fraction in (.25,.5,.75):
    e=float(a+(b-a)*fraction)
    if not a<e<b:continue
    v=at(e)
    if np.any(np.abs(v-(va+(vb-va)*fraction))>.01*scales+rel5*np.abs(v)):additions[e]=v
  if not additions:return _onGrid(nodes,values,grid)
  if len(nodes)+len(additions)>20000:raise ValueError('two-body damage interpolation exceeds resource cap')
  known=dict(zip(nodes,values));known.update(additions);nodes=np.array(sorted(known));values=np.array([known[e] for e in nodes])
 raise ValueError('two-body damage interpolation did not converge')


def _geometric(lo, hi, step=1.1):
    lo = max(float(lo), 1.0e-5)
    n = int(np.ceil(np.log(hi / lo) / np.log(step))) + 1
    return lo * step ** np.arange(n)


def _emissionDamage(form, grid, A, Z, ed):
    """``tabdam``: the recoil of the target from one isotropic emission in the lab, per outgoing table."""
    from kika.nuclear_data import model as m

    if isinstance(form, m.DistributionMixture):
        out = np.zeros(len(grid))
        for term in form.weighted:
            weight = (np.asarray(term.weight.evaluate(grid), dtype=float)
                      if term.weight is not None else 1.0)
            out = out + weight * _emissionDamage(term.functional, grid, A, Z, ed)
        return out
    if isinstance(form, m.Uncorrelated):
        spectrum = form.energy
    elif isinstance(form, m.EnergyAngularMC):
        spectrum = form.energy
    elif isinstance(form, m.KalbachMann):
        spectrum = form.f
    else:
        return np.zeros(len(grid))
    if spectrum is None or isinstance(spectrum, (m.LevelEnergy, m.DiscretePhotonEnergy,
                                                 m.NBodyPhaseSpace)):
        return np.zeros(len(grid))
    if isinstance(spectrum, (m.SimpleMaxwellianFission, m.Evaporation)):
        return _analyticEmissionDamage(spectrum, grid, A, Z, ed)
    return _tabulatedEmissionDamage(spectrum, grid, A, Z, ed)


def _emissionChunk(cuts,g,w,mu,wm,x,p,low,width,oldwidth,law,edge,ed,partition,hist,lab):
    """One chunk of :func:`_tabulatedEmissionDamage`'s quadrature: the panels between
    ``cuts`` (outgoing energies; Gauss nodes ``g``/``w`` in sqrt(E')) and, unless
    ``lab``, the recoil angle (nodes ``mu``/``wm``), each recoil through
    :func:`lindhard` with ``partition = (Zr, Ar, Zl, Al)``; ``edge`` is the recoil energy of ``ed``. The native kernel does
    it operation for operation; :func:`_emissionChunkNumpy` is the definition."""
    if _heating_native is None:
        return _emissionChunkNumpy(cuts,g,w,mu,wm,x,p,low,width,oldwidth,law,edge,ed,partition,hist,lab)
    noRecoil=partition[0]==0
    el,fl=(1.,1.) if noRecoil else (float(c) for c in _lindhardConstants(*partition))
    # The kernel reads C-contiguous doubles; a model table's xs can be a strided
    # view (every ENDF-decoded MF6 recoil spectrum: Fe-56 B-VIII.1 refused).
    cuts,g,w,mu,wm,x,p=(np.ascontiguousarray(a,dtype=float) for a in (cuts,g,w,mu,wm,x,p))
    return _heating_native.emission_chunk(cuts,g,w,mu,wm,x,p,float(low),float(width),float(oldwidth),
        *law,float(edge),el,fl,float(ed),bool(hist),bool(lab),noRecoil,
        *_nativeModel())


def _emissionChunkNumpy(cuts,g,w,mu,wm,x,p,low,width,oldwidth,law,edge,ed,partition,hist,lab):
    aa=np.sqrt(cuts[:-1]);bb=np.sqrt(cuts[1:]);half=(bb-aa)/2
    v=(aa[:,None]+bb[:,None])/2+half[:,None]*g;ep=v*v
    source=x[0]+(ep-low)*oldwidth/width
    density=evaluate(x, p, HISTOGRAM if hist else LINLIN, source, outside="hold")
    if lab:
        # In the laboratory frame the particle energy is angle independent.
        angular=lindhard(ep,*partition,ed)
    else:
        centre,spread=_lawAt(law,ep)
        last=np.clip(np.divide(centre-_lawEdge(law,edge),spread,out=np.ones_like(ep),where=spread>0),-1.,1.)
        angle=(last[...,None]-1)/2+(last[...,None]+1)/2*mu
        recoil=_lawEnergy(np.maximum(0.,centre[...,None]-spread[...,None]*angle),law[5])
        angular=np.sum(wm*lindhard(recoil,*partition,ed),axis=-1)*(last+1)/4
    return float(np.sum(w*half[:,None]*2*v*density*oldwidth/width*angular))


@_reused
def _tabulatedEmissionDamage(spectrum,grid,A,Z,ed,*,particle=None):
    """Controlled tabulated recoil or particle damage with actual incident energy.

    The isotropic single-emission recoil approximation is retained. Gaussian
    orders double after splitting displacement-threshold crossings. Successive
    orders must agree to .01 eV + 1e-5 relative; three interior interpolation
    probes must agree to .05 eV + 1e-4 relative. These allocate a fraction of
    the 1 eV + 1e-3 validation budget, with explicit resource caps. The sampled
    convergence criterion is not a uniform mathematical error certificate.
    """
    from functools import lru_cache
    grid=np.asarray(grid,dtype=float)
    if not len(grid):return np.empty(0)
    key=_jointKey('tabulatedEmission',grid,id(spectrum),A,Z,ed,particle)
    kept=_jointRecall(key)
    if kept is not None:return kept
    models=_jointModels()
    if models:
        values=_tabulatedEmissionDamageJoint(spectrum,grid,A,Z,ed,particle,models)
        _jointKeep(key,models,values)
        return values[:,0]
    # ``particle`` is (Z, mass ratio, spectrum in the centre of mass); without it, the target's recoil.
    recoilZ,recoilA,cm=(Z,A,None) if particle is None else particle
    mass=NEUTRON_REST_ENERGY*(1. if particle is None else recoilA)
    kink=_recoilKink(recoilZ,recoilA,Z,A);edge=_recoilThreshold(ed,recoilZ,recoilA,Z,A);scale=_damageScale(ed)
    rt5,rt4=_relTol(1e-5),_relTol(1e-4)
    energies,tables,flat=_tables(spectrum)
    if any(getattr(t,'numberOfDiscrete',0) for t in tables):
        raise NotImplementedError('tabulated neutron recoil with discrete outgoing lines')
    prepared=[]
    for t in tables:
        x=np.asarray(t.xs,dtype=float);p=np.asarray(t.pdf if hasattr(t,'pdf') else t.ys,dtype=float)
        hist=_isFlat(t);width=x[-1]-x[0]
        norm=integral(x,p,HISTOGRAM if hist else LINLIN)
        if not width>0 or not norm>0:raise ValueError('tabulated recoil spectrum requires positive width and mass')
        prepared.append((x,p/norm,hist,width))
    gauss={n:_gaussRule(n) for n in (8,16,32,64,128)}
    lab=particle is not None and not cm
    @lru_cache(maxsize=30000)
    def at(E):
        j=int(np.clip(np.searchsorted(energies,E,side='right')-1,0,len(tables)-1));k=min(j+1,len(tables)-1)
        f=float(np.clip((E-energies[j])/(energies[k]-energies[j]),0.,1.)) if j!=k and not flat else 0.
        low=(1-f)*prepared[j][0][0]+f*prepared[k][0][0]
        width=(1-f)*prepared[j][3]+f*prepared[k][3]
        law=_emissionLaw(E,A,mass,cm)
        previous=None
        for order in (8,16,32,64):
            g,w=gauss[order];mu,wm=gauss[order*2];value=0.
            for i,weight in ((j,1-f),(k,f)):
                if weight==0:continue
                x,p,hist,oldwidth=prepared[i]
                mapped=low+(x-x[0])*width/oldwidth
                cuts=np.unique(np.r_[mapped,[c for r in [edge,*kink] for c in _lawCuts(law,r)]])
                cuts=cuts[(cuts>=mapped[0])&(cuts<=mapped[-1])]
                for start in range(0,len(cuts)-1,256):
                    stop=min(start+256,len(cuts)-1)
                    value+=weight*_emissionChunk(cuts[start:stop+1],g,w,mu,wm,x,p,low,width,oldwidth,law,edge,ed,
                                                 (recoilZ,recoilA,Z,A),bool(hist),lab)
            if previous is not None and abs(value-previous)<=.01*scale+rt5*abs(value):return value
            previous=value
        raise ValueError('tabulated recoil damage quadrature did not converge')
    at=_emissionBatch(at,prepared,energies,flat,A,mass,cm,[edge,*kink],(recoilZ,recoilA,Z,A),ed,
                      [edge],[scale],[rt5])
    lo=float(grid.min());hi=float(grid.max())
    if lo==hi:return np.full(len(grid),at(lo))
    nodes=np.unique(np.r_[lo,hi,energies[(energies>lo)&(energies<hi)],_geometric(lo,hi,step=4.)]);nodes=nodes[(nodes>=lo)&(nodes<=hi)]
    if flat:
        left=np.nextafter(energies[1:],-np.inf);nodes=np.unique(np.r_[nodes,left[(left>lo)&(left<hi)]])
    values=_evaluateAll(at,nodes)
    for iteration in range(30):
        additions={}
        _evaluateAll(at,[float(a+(b-a)*f) for a,b in zip(nodes[:-1],nodes[1:]) for f in (.25,.5,.75)])
        for a,b,va,vb in zip(nodes[:-1],nodes[1:],values[:-1],values[1:]):
            for f in (.25,.5,.75):
                E=float(a+(b-a)*f)
                if not a<E<b:continue
                value=at(E)
                if abs(value-(va+(vb-va)*f))>.05*scale+rt4*abs(value):additions[E]=value
        if not additions:return _onGrid(nodes,values,grid)
        if len(nodes)+len(additions)>20000:raise ValueError('tabulated recoil damage interpolation exceeds resource cap')
        known=dict(zip(nodes,values));known.update(additions);nodes=np.array(sorted(known));values=np.array([known[E] for E in nodes])
    raise ValueError('tabulated recoil damage interpolation did not converge')


@_reused
def _tabulatedEmissionDamageJoint(spectrum,grid,A,Z,ed,particle,models):
    """:func:`_tabulatedEmissionDamage` for MT444 and the models at once, ``(len(grid), 3)``:
    the outgoing-energy cuts of all three thresholds and kinks, the angular range from
    the lowest threshold, each component to its own tolerance."""
    from functools import lru_cache
    recoilZ,recoilA,cm=(Z,A,None) if particle is None else particle
    mass=NEUTRON_REST_ENERGY*(1. if particle is None else recoilA)
    partition=(recoilZ,recoilA,Z,A)
    if recoilZ==0:
        thresholds=[ed];kinks=[]
    else:
        thresholds=[_thresholdOf(float(ed),*map(float,partition))]+[_thresholdOf(float(m_.ed),*map(float,partition)) for m_ in models]
        kinks=[_thresholdOf(2.*float(m_.ed)/0.8,*map(float,partition)) for m_ in models]
    edLow=min(thresholds)
    scales=np.array([1. if ed>0 else 1e-5]+[0.8/(2.*m_.ed) for m_ in models]+[1.]*(2-len(models)))
    rel5=np.array([1e-5]+[max(1e-5,DISPLACEMENT_RTOL)]*2);rel4=np.array([1e-4]+[max(1e-4,DISPLACEMENT_RTOL)]*2)
    energies,tables,flat=_tables(spectrum)
    if any(getattr(t,'numberOfDiscrete',0) for t in tables):
        raise NotImplementedError('tabulated neutron recoil with discrete outgoing lines')
    prepared=[]
    for t in tables:
        x=np.asarray(t.xs,dtype=float);p=np.asarray(t.pdf if hasattr(t,'pdf') else t.ys,dtype=float)
        hist=_isFlat(t);width=x[-1]-x[0]
        norm=integral(x,p,HISTOGRAM if hist else LINLIN)
        if not width>0 or not norm>0:raise ValueError('tabulated recoil spectrum requires positive width and mass')
        prepared.append((x,p/norm,hist,width))
    gauss={n:_gaussRule(n) for n in (8,16,32,64,128)}
    lab=particle is not None and not cm
    @lru_cache(maxsize=30000)
    def at(E):
        j=int(np.clip(np.searchsorted(energies,E,side='right')-1,0,len(tables)-1));k=min(j+1,len(tables)-1)
        f=float(np.clip((E-energies[j])/(energies[k]-energies[j]),0.,1.)) if j!=k and not flat else 0.
        low=(1-f)*prepared[j][0][0]+f*prepared[k][0][0]
        width=(1-f)*prepared[j][3]+f*prepared[k][3]
        law=_emissionLaw(E,A,mass,cm)
        previous=None
        for order in (8,16,32,64):
            g,w=gauss[order];mu,wm=gauss[order*2];value=np.zeros(3)
            for i,weight in ((j,1-f),(k,f)):
                if weight==0:continue
                x,p,hist,oldwidth=prepared[i]
                mapped=low+(x-x[0])*width/oldwidth
                cuts=np.unique(np.r_[mapped,[c for r in [*thresholds,*kinks] for c in _lawCuts(law,r)]])
                cuts=cuts[(cuts>=mapped[0])&(cuts<=mapped[-1])]
                for start in range(0,len(cuts)-1,256):
                    stop=min(start+256,len(cuts)-1)
                    value=value+weight*_emissionChunkJoint(cuts[start:stop+1],g,w,mu,wm,x,p,low,width,oldwidth,law,
                                                           thresholds,ed,partition,bool(hist),lab,models)
            if previous is not None and np.all(np.abs(value-previous)<=.01*scales+rel5*np.abs(value)):return value
            previous=value
        raise ValueError('tabulated recoil damage quadrature did not converge')
    at=_emissionBatch(at,prepared,energies,flat,A,mass,cm,[*thresholds,*kinks],partition,ed,
                      thresholds,scales,rel5,models)
    lo=float(grid.min());hi=float(grid.max())
    if lo==hi:return np.tile(at(lo),(len(grid),1))
    nodes=np.unique(np.r_[lo,hi,energies[(energies>lo)&(energies<hi)],_geometric(lo,hi,step=4.)]);nodes=nodes[(nodes>=lo)&(nodes<=hi)]
    if flat:
        left=np.nextafter(energies[1:],-np.inf);nodes=np.unique(np.r_[nodes,left[(left>lo)&(left<hi)]])
    values=np.array(_evaluateAllRows(at,nodes))
    for iteration in range(30):
        additions={}
        _evaluateAllRows(at,[float(a+(b-a)*f) for a,b in zip(nodes[:-1],nodes[1:]) for f in (.25,.5,.75)])
        for a,b,va,vb in zip(nodes[:-1],nodes[1:],values[:-1],values[1:]):
            for f in (.25,.5,.75):
                E=float(a+(b-a)*f)
                if not a<E<b:continue
                value=at(E)
                if np.any(np.abs(value-(va+(vb-va)*f))>.05*scales+rel4*np.abs(value)):additions[E]=value
        if not additions:return _onGrid(nodes,values,grid)
        if len(nodes)+len(additions)>20000:raise ValueError('tabulated recoil damage interpolation exceeds resource cap')
        known=dict(zip(nodes,values));known.update(additions);nodes=np.array(sorted(known));values=np.array([known[E] for E in nodes])
    raise ValueError('tabulated recoil damage interpolation did not converge')


def _analyticEmissionDamage(spectrum, grid, A, Z, ed):
    """Integrate LF7/9 directly, retaining the parameter interpolation law.

    A display grid at parameter knots loses logarithmic incident dependence.
    Gaussian orders are doubled on sqrt(E'/theta), splitting the displacement
    threshold in angle. Incident interpolation is checked at three interior
    points; this is a sampled error criterion, with explicit resource caps.
    """
    from functools import lru_cache
    key = _jointKey('analyticEmission', np.asarray(grid, dtype=float), id(spectrum), A, Z, ed)
    kept = _jointRecall(key)
    if kept is not None:
        return kept
    models = _jointModels()
    if models:
        values = _analyticEmissionDamageJoint(spectrum, grid, A, Z, ed, models)
        _jointKeep(key, models, values)
        return values[:, 0]
    gauss = {n: _gaussRule(n) for n in (16, 32, 64, 128)}
    kink = _recoilKink(Z, A, Z, A); edge = _recoilThreshold(ed, Z, A, Z, A); scale = _damageScale(ed)
    rt7, rt5 = _relTol(1e-7), _relTol(1e-5)
    @lru_cache(maxsize=30000)
    def at(E):
        theta = float(spectrum.theta.evaluate(E, outOfRange="hold"))
        top = float(spectrum.upperBound(E))
        if top <= 0:
            return 0.0
        if not theta > 0 or not np.isfinite(top):
            raise ValueError("analytic damage requires positive theta and finite support")
        vmax = np.sqrt(top / theta)
        law = _emissionLaw(E, A, NEUTRON_REST_ENERGY)
        cuts = np.unique(np.r_[0., vmax, 1., 2., 4., 8.,
            [np.sqrt(c / theta) for r in [edge, *kink] for c in _lawCuts(law, r)]])
        cuts = cuts[(cuts >= 0) & (cuts <= vmax)]
        previous = None
        for order in (16, 32, 64, 128):
            nodes, weights = gauss[order]
            half = np.diff(cuts) / 2
            v = ((cuts[:-1] + cuts[1:])[:, None] / 2 + half[:, None] * nodes).ravel()
            w = (half[:, None] * weights).ravel()
            ep = theta * v * v
            centre, spread = _lawAt(law, ep)
            last = np.clip((centre - _lawEdge(law, edge)) / np.maximum(spread, 1e-300), -1., 1.)
            mu = (last[:, None] - 1) / 2 + (last[:, None] + 1) / 2 * nodes
            recoil = _lawEnergy(np.maximum(0., centre[:, None] - spread[:, None] * mu), law[5])
            angular = np.sum(weights * lindhard(recoil, Z, A, Z, A, ed), axis=1) * (last + 1) / 4
            density = spectrum.evaluate(E, ep) * (2 * theta * v)
            mass = float(np.sum(w * density))
            value = float(np.sum(w * density * angular))
            if (previous is not None and abs(mass - 1) <= 1e-9
                    and abs(value - previous) <= .01 * scale + rt7 * abs(value)):
                return value
            previous = value
        raise ValueError("analytic emission damage quadrature did not converge")
    active = np.array([spectrum.upperBound(float(E)) > 0 for E in grid])
    output = np.zeros(len(grid))
    if not np.any(active):
        return output
    validGrid = np.asarray(grid)[active]
    lo, hi = float(np.min(validGrid)), float(np.max(validGrid))
    if lo == hi:
        output[active] = at(lo)
        return output
    parameters = spectrum.incidentEnergies()
    nodes = np.unique(np.r_[lo, hi, parameters[(parameters > lo) & (parameters < hi)],
                             _geometric(lo, hi, step=4.)])
    nodes = nodes[(nodes >= lo) & (nodes <= hi)]
    values = np.array([at(float(E)) for E in nodes])
    for iteration in range(30):
        additions = {}
        for a, b, va, vb in zip(nodes[:-1], nodes[1:], values[:-1], values[1:]):
            for f in (.25, .5, .75):
                E = float(a + (b - a) * f)
                value = at(E)
                if abs(value - (va + (vb - va) * f)) > .05 * scale + rt5 * abs(value):
                    additions[E] = value
        if not additions:
            output[active] = evaluate(nodes, values, LINLIN, validGrid, outside="hold")
            return output
        if len(nodes) + len(additions) > 20000:
            raise ValueError("analytic emission damage interpolation exceeds capacity")
        known = dict(zip(nodes, values)); known.update(additions)
        nodes = np.array(sorted(known)); values = np.array([known[E] for E in nodes])
    raise ValueError("analytic emission damage interpolation did not converge")


def _analyticEmissionDamageJoint(spectrum, grid, A, Z, ed, models):
    """:func:`_analyticEmissionDamage` for MT444 and the models at once, ``(len(grid), 3)``."""
    from functools import lru_cache
    partition = (Z, A, Z, A)
    thresholds = [_thresholdOf(float(ed_), *map(float, partition)) for ed_ in (ed, *(m_.ed for m_ in models))]
    kinks = [_thresholdOf(2. * float(m_.ed) / 0.8, *map(float, partition)) for m_ in models]
    edLow = min(thresholds)
    scales = np.array([1. if ed > 0 else 1e-5] + [0.8 / (2. * m_.ed) for m_ in models] + [1.] * (2 - len(models)))
    rel7 = np.array([1e-7] + [max(1e-7, DISPLACEMENT_RTOL)] * 2)
    rel5 = np.array([1e-5] + [max(1e-5, DISPLACEMENT_RTOL)] * 2)
    gauss = {n: _gaussRule(n) for n in (16, 32, 64, 128)}
    zero = np.zeros(3)

    @lru_cache(maxsize=30000)
    def at(E):
        theta = float(spectrum.theta.evaluate(E, outOfRange="hold"))
        top = float(spectrum.upperBound(E))
        if top <= 0:
            return zero
        if not theta > 0 or not np.isfinite(top):
            raise ValueError("analytic damage requires positive theta and finite support")
        vmax = np.sqrt(top / theta)
        law = _emissionLaw(E, A, NEUTRON_REST_ENERGY)
        cuts = np.unique(np.r_[0., vmax, 1., 2., 4., 8.,
            [np.sqrt(c / theta) for r in [*thresholds, *kinks] for c in _lawCuts(law, r)]])
        cuts = cuts[(cuts >= 0) & (cuts <= vmax)]
        previous = None
        for order in (16, 32, 64, 128):
            nodes, weights = gauss[order]
            half = np.diff(cuts) / 2
            v = ((cuts[:-1] + cuts[1:])[:, None] / 2 + half[:, None] * nodes).ravel()
            w = (half[:, None] * weights).ravel()
            ep = theta * v * v
            centre, spread = _lawAt(law, ep)
            angular = np.zeros((3, len(ep)))
            start = np.full(len(ep), -1.)
            for r in sorted(set(thresholds), reverse=True):
                stop = np.clip((centre - _lawEdge(law, r)) / np.maximum(spread, 1e-300), -1., 1.)
                stop = np.where(stop > start, stop, start)
                mu = (start[:, None] + stop[:, None]) / 2 + (stop[:, None] - start[:, None]) / 2 * nodes
                recoil = _lawEnergy(np.maximum(0., centre[:, None] - spread[:, None] * mu), law[5])
                joint = _jointValues(recoil, partition, ed, models)
                for c in range(3):
                    angular[c] += np.sum(weights * joint[c], axis=1) * (stop - start) / 4
                start = stop
            density = spectrum.evaluate(E, ep) * (2 * theta * v)
            mass = float(np.sum(w * density))
            value = np.array([float(np.sum(w * density * angular[c])) for c in range(3)])
            if (previous is not None and abs(mass - 1) <= 1e-9
                    and np.all(np.abs(value - previous) <= .01 * scales + rel7 * np.abs(value))):
                return value
            previous = value
        raise ValueError("analytic emission damage quadrature did not converge")
    active = np.array([spectrum.upperBound(float(E)) > 0 for E in grid])
    output = np.zeros((len(grid), 3))
    if not np.any(active):
        return output
    validGrid = np.asarray(grid)[active]
    lo, hi = float(np.min(validGrid)), float(np.max(validGrid))
    if lo == hi:
        output[active] = at(lo)
        return output
    parameters = spectrum.incidentEnergies()
    nodes = np.unique(np.r_[lo, hi, parameters[(parameters > lo) & (parameters < hi)],
                             _geometric(lo, hi, step=4.)])
    nodes = nodes[(nodes >= lo) & (nodes <= hi)]
    values = np.array([at(float(E)) for E in nodes])
    for iteration in range(30):
        additions = {}
        for a, b, va, vb in zip(nodes[:-1], nodes[1:], values[:-1], values[1:]):
            for f in (.25, .5, .75):
                E = float(a + (b - a) * f)
                value = at(E)
                if np.any(np.abs(value - (va + (vb - va) * f)) > .05 * scales + rel5 * np.abs(value)):
                    additions[E] = value
        if not additions:
            for c in range(3):
                output[active, c] = evaluate(nodes, values[:, c], LINLIN, validGrid, outside="hold")
            return output
        if len(nodes) + len(additions) > 20000:
            raise ValueError("analytic emission damage interpolation exceeds capacity")
        known = dict(zip(nodes, values)); known.update(additions)
        nodes = np.array(sorted(known)); values = np.array([known[E] for E in nodes])
    raise ValueError("analytic emission damage interpolation did not converge")


def _yieldNodes(product) -> np.ndarray:
    """The energies at which the product's multiplicity is given."""
    multiplicity = getattr(product, "multiplicity", None)
    function = None if multiplicity is None else multiplicity.forms.get(MONTE_CARLO) or multiplicity.form
    parts = getattr(function, "function1ds", None) or getattr(function, "regions", None) or [function]
    nodes = [np.asarray(part.xs, dtype=float) for part in parts if getattr(part, "xs", None) is not None]
    return np.concatenate(nodes) if nodes else np.zeros(0)


def _photonSpectra(form, grid, rate) -> list:
    """The :class:`PhotonSpectrum` parts of one photon product's distribution, ``rate`` its multiplicity."""
    from kika.nuclear_data import model as m

    if isinstance(form, m.DistributionMixture):
        return [part for term in form.weighted for part in _photonSpectra(
            term.functional, grid, rate if term.weight is None
            else rate * np.asarray(term.weight.evaluate(grid), dtype=float))]
    if isinstance(form.energy, m.DiscretePhotonEnergy):
        return [PhotonSpectrum(rate, None, np.asarray(form.energy.outgoingEnergy(grid), dtype=float))]
    energies, tables, flat = _tables(form.energy)
    return [PhotonSpectrum(rate, energies, [_ruleOf(table, 2) for table in tables], flat)]


def _captureDamage(photons, grid, A, Z, ed, Q, *, lit=None, onSum=()):
    """Capture damage: one recoil with the neutron's momentum and those of the photons, added as vectors.

    ``lit`` says where ``photons`` are given; elsewhere those of ``onSum`` count, ``(product, form, factor)`` with the
    factor on their yield, and where that is 0 one photon takes all the energy available.
    """
    boost = Boost(grid, A)
    rest = float(np.max(boost.masses - Q))
    whole = boost.twoBody(Q, 0.0)[1]
    if not photons:
        lit = np.zeros(len(grid), dtype=bool)
    if onSum:
        lit = lit | (onSum[0][2] > 0)
    key = _jointKey("capture", grid, tuple(id(form) for _, form, *_ in [*photons, *onSum]), A, Z, ed, rest)
    kept = _jointRecall(key)
    if kept is not None:
        return kept
    models, partition = _jointModels(), (Z, A + 1.0, Z, A)
    active = _DISPLACEMENTS.get()
    counted = [active] if active is not None else list(models)
    thresholds = [_thresholdOf(float(e), *map(float, partition)) for e in
                  ([ed] if ed else []) + [e for model in counted for e in (model.ed, 2.5 * model.ed)]]
    given = [(product, form, _yield(product, grid)) for product, form in photons]
    given += [(product, form, _yield(product, grid) * factor) for product, form, factor in onSum]
    spectra = [part for _, form, rate in given for part in _photonSpectra(form, grid, rate)]
    highest = [np.max(whole)] + [np.max(part.rules) if part.energies is None else max(np.max(x) for x, _ in part.rules)
                                 for part in spectra]
    number = np.ceil(np.max(sum((part.rate for part in spectra), np.ones(1))))
    recoil = MovingRecoil((lambda T: lindhard(T, *partition, ed)) if active is not None
                          else (lambda T: _jointValues(T, partition, ed, models)),
                          rest, number * max(highest) + float(np.max(boost.P)), thresholds)
    if lit is not None and not np.any(lit):
        values = recoil(boost.P, whole)
    else:
        nodes = np.concatenate([_yieldNodes(product) for product, _, _ in given]
                               + [part.energies for part in spectra if part.energies is not None])
        relative = _relTol(1e-4) * np.ones(1) if active is not None else np.r_[1e-4, np.full(2, DISPLACEMENT_RTOL)]
        scales = [_damageScale(ed)] if active is not None else (
            [_damageScale(ed)] + [0.8 / (2.0 * model.ed) for model in models] + [1.0] * (2 - len(models)))
        values = cascadeDamage(grid, boost.P, spectra, recoil, nodes, absolute=CAPTURE_DAMAGE_ERROR * np.array(scales), relative=relative)
        if lit is not None:
            values = np.where(lit, values, recoil(boost.P, whole))
    if models:
        _jointKeep(key, models, values.T)
    return values[0]


def _absorptionDamage(mt, grid, A, Z, ed, Q):
    """``capdam`` for a reaction that emits a charged particle and no neutron.

    The continuum of a charged-level range (649, 699, 749, 799, 849) emits its own
    particle; HEATR takes all five as protons (``capdam``: ``zx = ax = 1`` above MT107).
    """
    zx, ax = 1.0, 1.0
    if mt in (104, 699):
        ax = 2.0
    elif mt in (105, 749):
        ax = 3.0
    elif mt in (106, 799):
        zx, ax = 2.0, 3.0
    elif mt in (107, 849):
        zx, ax = 2.0, 4.0
    ec = 1.029e6 * zx * Z / (ax ** (1 / 3) + A ** (1 / 3))
    boost = Boost(grid, A)
    ea = boost.available + Q
    offset, slope = boost.partner(np.minimum(ea, ec) - boost.available, ax * NEUTRON_REST_ENERGY)
    u, wu = _GL4
    er = np.maximum(offset[:, None] - slope[:, None] * u, 0.0)
    d = np.sum(wu * lindhard(er, Z - zx, A + 1.0 - ax, Z, A, ed), axis=1) / 2.0
    return np.where(ea >= 0.0, d, 0.0)


# ----------------------------------------------------------------------
# Charged particles and recoils, from the evaluation
# ----------------------------------------------------------------------

def _massRatio(pid, pops):
    from kika._constants import NEUTRON_MASS_AMU

    light = {"H1": "p", "H2": "d", "H3": "t", "He3": "h", "He4": "a"}
    if pid in light:
        return PARTICLE_MASS_RATIO[light[pid]]
    if pops is not None and pid in pops:
        mass = getattr(pops[pid], "mass", None)
        if mass is not None and getattr(mass, "value", None) is not None:
            return float(mass.convertedTo("amu").value) / NEUTRON_MASS_AMU
    from kika.nuclear_data.model import zaFromPid

    return float(zaFromPid(pid) % 1000) * 0.99167


#: The light charged particles; any other non-neutron, non-photon product is a residual.
_LIGHT_PARTICLES = ("H1", "H2", "H3", "He3", "He4")

#: id(form) -> (weak reference to the form, {context key: (table, error)}).
_HEAVY_TABULATIONS: Dict[int, tuple] = {}


def _tabulateHeavy(form, context):
    """``tabulateDistribution(form, context)`` once per evaluated form and context.

    A charged particle's tabulation depends on its evaluated law and the reaction,
    not on the temperature or the energy grid, and the heating of every
    temperature asks for it again: U-235's take ~46 s each time. The table is
    read, never changed, by the moments and the damage. A failure is kept too and
    raised again, so each temperature's notes are the same. The entry goes with
    the form (model forms are compared by value, so the key is their identity).
    """
    from kika.processing.tabulation import tabulateDistribution

    if getattr(form, "label", None) == MONTE_CARLO:
        return form
    key = (context.awr, context.zaTarget, context.mt, context.Q, context.pid, context.zaEmitted,
           context.options)
    entry = _HEAVY_TABULATIONS.get(id(form))
    if entry is None or entry[0]() is not form:
        formId = id(form)

        def forget(reference, formId=formId):
            if _HEAVY_TABULATIONS.get(formId, (None,))[0] is reference:
                del _HEAVY_TABULATIONS[formId]

        entry = _HEAVY_TABULATIONS[formId] = (weakref.ref(form, forget), {})
    tables = entry[1]
    if key in tables and hasattr(tables[key], "result"):
        tables[key] = tables[key].result()                    # started on the prefetch pool
    if key not in tables:
        try:
            tables[key] = (tabulateDistribution(form, context), None)
        except (TypeError, ValueError, NotImplementedError) as exc:
            # A copy carries no traceback: the frames would keep the form alive.
            tables[key] = (None, copy.copy(exc))
    tabulated, error = tables[key]
    if error is not None:
        raise copy.copy(error)
    return tabulated


def _tabulateJob(job):
    """``(tabulated, error)`` of one ``(form, context)``, in a worker process."""
    from kika.processing.tabulation import tabulateDistribution

    form, context = job
    try:
        return tabulateDistribution(form, context), None
    except (TypeError, ValueError, NotImplementedError) as exc:
        return None, exc


def _heavyJobs(suite, evaluation, mts, A, zaTarget):
    """The ``(form, context)`` pairs :func:`_heavyProducts` and :func:`_independentParticles`
    will tabulate, as they build them: each reaction's charged particles and recoils, and
    the neutrons of one that has some."""
    from kika.nuclear_data.model import Isotropic2d, zaFromPid
    from kika.nuclear_data.model.endf_conversion import reactionQI
    from kika.processing.tabulation import TabulationContext
    from .heating_ledger import statedProducts

    jobs = []
    for reaction in suite.reactions:
        mt = reaction.ENDF_MT
        if mt is None or mt in FISSION_MTS or mt not in mts or mt in (2, 102) or 51 <= mt <= 90:
            continue
        source = evaluation.findReactionByENDF_MT(mt)
        if source is None:
            continue
        Q = float(reactionQI(source, evaluation) or 0.0)
        level = _levelParticle(mt)
        charged, neutrons = [], []
        for product in statedProducts(reaction, source):
            forms = product.distribution.forms if product.distribution is not None else {}
            form = forms.get("eval") or (next(iter(forms.values())) if forms else None)
            if form is None or isinstance(form, Isotropic2d) or product.multiplicity is None or MONTE_CARLO in forms:
                continue
            if product.pid == "n":
                neutrons.append((form, TabulationContext(awr=A, zaTarget=zaTarget, mt=mt, Q=Q, pid="n",
                                                         zaEmitted=1, fileSix=_statedInMF6(evaluation, mt))))
            elif product.pid != "photon":
                charged.append((form, TabulationContext(awr=A, zaTarget=zaTarget, mt=mt, Q=Q, pid=product.pid,
                                                        zaEmitted=zaFromPid(product.pid))))
        jobs += charged + (neutrons if charged else [])
    return jobs


def _prefetchHeavy(jobs, workers):
    """Fill :func:`_tabulateHeavy`'s cache for ``jobs`` on ``workers`` processes: each table is
    the one the sequential call would make (the same function on the same form), and the
    tabulation is pure Python, which threads would not run at once."""
    missing = []
    for form, context in jobs:
        key = (context.awr, context.zaTarget, context.mt, context.Q, context.pid, context.zaEmitted,
               context.options)
        entry = _HEAVY_TABULATIONS.get(id(form))
        if entry is None or entry[0]() is not form or key not in entry[1]:
            missing.append((form, context, key))
    pool = _PREFETCH.get()
    if pool is not None:
        # The processing's pool: the jobs start now and are collected when asked for.
        results = [pool.submit(_tabulateJob, (form, context)) for form, context, _ in missing]
    elif workers < 2 or len(missing) < 4:
        return
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(workers, len(missing))) as local:
            results = list(local.map(_tabulateJob, [(form, context) for form, context, _ in missing]))
    for (form, _context, key), result in zip(missing, results):
        entry = _HEAVY_TABULATIONS.get(id(form))
        if entry is None or entry[0]() is not form:
            formId = id(form)

            def forget(reference, formId=formId):
                if _HEAVY_TABULATIONS.get(formId, (None,))[0] is reference:
                    del _HEAVY_TABULATIONS[formId]

            entry = _HEAVY_TABULATIONS[formId] = (weakref.ref(form, forget), {})
        entry[1].setdefault(key, result)


def _heavyProducts(reaction, evaluation, grid, A, Z, zaTarget, ed, notes, damageOnly=False):
    """``(deposit, damage)`` of a reaction's charged particles and recoils.

    What HEATR takes from an MF6 section's ``izap > 1`` subsections: each
    particle's mean lab energy and its own Lindhard damage. ``None`` when the
    evaluation states none of them with a distribution.
    """
    from kika.nuclear_data.model import AngularTwoBody, Isotropic2d, zaFromPid
    from kika.processing.tabulation import TabulationContext, tabulateDistribution

    source = evaluation.findReactionByENDF_MT(reaction.ENDF_MT) if evaluation is not None else None
    if source is None:
        return None
    from kika.nuclear_data.model.endf_conversion import reactionQI
    from .heating_ledger import labEnergy, momentsOf, statedProducts
    Q = float(reactionQI(source, evaluation) or 0.0)
    boost = Boost(grid, A)
    deposit = np.zeros(len(grid))
    damage = np.zeros(len(grid))
    found = False
    light, residual, twoBody, neutrons = [], False, False, []
    level = _levelParticle(reaction.ENDF_MT)
    for product in statedProducts(reaction, source):
        if product.pid == "n" and product.distribution is not None and product.multiplicity is not None:
            neutrons.append(product)
        ownLevel = level is not None and product.pid == level
        if product.pid in ("n", "photon") or (product.distribution is None and not ownLevel):
            continue
        forms = product.distribution.forms if product.distribution is not None else {}
        form = forms.get("eval") or (next(iter(forms.values())) if forms else None)
        multiplicity = product.multiplicity.form if product.multiplicity is not None else None
        if ownLevel and multiplicity is None:
            # MF4 states a level's particle by its angle alone: one of it, two bodies
            # (HEATR's disbar). Left out, the level fell to capdam's proton below the
            # Coulomb barrier (O-16 MT800-848, all of MT444 at 5 MeV).
            multiplicity = _UNIT_YIELD
        if form is None and ownLevel:
            form = Isotropic2d()
        if form is None or multiplicity is None:
            continue
        za = zaFromPid(product.pid)
        context = TabulationContext(awr=A, zaTarget=zaTarget, mt=reaction.ENDF_MT, Q=Q,
                                    pid=product.pid, zaEmitted=za)
        if ownLevel and isinstance(form, Isotropic2d):
            tabulated = _isotropicLevel(product.pid, A, Q)
        else:
            try:
                tabulated = _tabulateHeavy(form, context)
            except (TypeError, ValueError, NotImplementedError) as exc:
                notes.append(f"MT{reaction.ENDF_MT} {product.pid}: {type(form).__name__} not "
                             f"tabulated for the heating ({exc}); left out")
                continue
        if tabulated is None:
            if isinstance(form, AngularTwoBody) and product.pid not in _LIGHT_PARTICLES:
                twoBody = True                  # LAW=4: the partner's recoil, by momentum
            continue
        awp = _massRatio(product.pid, evaluation.PoPs)
        k = _Kinematics(A=A, Q=Q, awp=awp)
        y = np.asarray(multiplicity.evaluate(grid), dtype=float)
        if not damageOnly:
            # The displacement passes need the damage alone; the deposit is MT444's pass's.
            try:
                mass = awp * NEUTRON_REST_ENERGY
                deposit = deposit + labEnergy([(y, mass, momentsOf(tabulated, boost, mass, Q, unitBase=True))],
                                              boost)
            except (ValueError, NotImplementedError) as exc:
                notes.append(f"MT{reaction.ENDF_MT} {product.pid}: no mean energy ({exc}); left out")
                continue
        found = True
        if product.pid in _LIGHT_PARTICLES:
            light.append((awp, tabulated, k, y, za // 1000))
        else:
            residual = True
        active=y!=0
        if np.any(active):
            damage[active]+=y[active]*_particleDamage(tabulated,grid[active],k,za//1000,awp,Z,A,ed)
    if light and not residual:
        # The section lists the light particles and not the residual: HEATR's
        # one-particle recoil from the heaviest of them (hinit: "does not give
        # recoil za=..., one-particle recoil approx. used"; getsix, irec > 0).
        # Without it only the particle's own damage is left, 100-300 times
        # smaller (ENDF/B-VIII.1 Ni-60 MT649: MT444 14-32 % below HEATR's at
        # 10-20 MeV). A residual of Z <= 2 is itself a light particle. A
        # residual stated as a two-body recoil (LAW=4) is the same momentum
        # balance, exact for a level: HEATR's sixbar backs up to the partner
        # (irec = j6 - 1). Without it a charged level kept only the particle's
        # damage (Ni-58 MT600-609, MT444 20 % below HEATR's at 5 MeV).
        # With more than one particle emitted (MT22, 28, 24, ...), the residual takes
        # the momentum of all of them, drawn independently: against the cascades that
        # ENDF/B-VIII.1 does state, closer than HEATR's recoil from the one particle
        # (O-16 MT22 1.04-1.06 against 1.13-1.15).
        independent = _independentParticles(light, neutrons, grid, A, Z, zaTarget, reaction.ENDF_MT, Q,
                                            _statedInMF6(evaluation, reaction.ENDF_MT), notes) if not twoBody else None
        if independent is not None:
            particles, zr, ar = independent
            if zr >= 3:
                try:
                    damage = damage + _independentRecoilDamage(particles, grid, A, Z, zr, ar, ed, Q)
                except NotImplementedError as exc:
                    notes.append(f"MT{reaction.ENDF_MT}: no independent recoil ({exc}); "
                                 f"one-particle recoil instead")
                else:
                    notes.append(f"damage of MT{reaction.ENDF_MT}: residual not given; its recoil from the "
                                 f"momenta of all {sum(int(round(np.max(y))) for _, _, y in particles)} "
                                 f"particles, independent")
                    return (deposit, damage) if found else None
        awp, tabulated, k, y, zp = max(light, key=lambda item: item[0])
        zr, ar = Z - zp, A + 1.0 - awp
        if zr >= 3:
            try:
                recoil = _recoilDamage(tabulated, grid, k, zr, ar, Z, A, ed)
            except NotImplementedError as exc:
                notes.append(f"MT{reaction.ENDF_MT}: no residual recoil ({exc}); left out")
            else:
                # One residual per reaction, whatever the particle's yield: HEATR's
                # sixbar sets the recoil's yield to 1 (irec > 0: pe = 1). With y the
                # (n,2p) residual counted twice (Ni-58 MT111, MT444 +2.5 % at 20 MeV).
                damage = damage + np.where(y > 0, recoil, 0.0)
                notes.append(f"damage of MT{reaction.ENDF_MT}: " + (
                    "two-body residual (LAW=4): its recoil from the particle's angular law" if twoBody
                    else "two-body level: the residual's recoil from the particle's angular law "
                         "(NJOY HEATR's disbar)" if level is not None
                    else "residual not given; NJOY HEATR's one-particle recoil"))
    return (deposit, damage) if found else None


class _UnitYield:
    """The yield of one: what an MF4 level states for its particle without saying it."""

    @staticmethod
    def evaluate(grid):
        return np.ones(len(np.atleast_1d(grid)))


_UNIT_YIELD = _UnitYield()

#: The particle of each charged-level range (ENDF-6 MT600-848); the continuum of
#: each (649, 699, ...) is not a level.
_LEVEL_RANGES = ((600, "H1"), (650, "H2"), (700, "H3"), (750, "He3"), (800, "He4"))


def _levelParticle(mt):
    """The light particle a discrete charged-level MT emits, else ``None``."""
    for first, pid in _LEVEL_RANGES:
        if first <= mt <= first + 48:
            return pid
    return None


@functools.lru_cache(maxsize=1024)
def _isotropicLevel(pid, A, Q):
    """A level's particle isotropic in the centre of mass, its energy from Q."""
    from kika.nuclear_data import model as m
    from kika.processing.tabulation import levelEnergy
    from kika.processing.tabulation.distribution import LIGHT_PARTICLE_AWP

    return m.Uncorrelated(angular=m.Isotropic2d(), energy=levelEnergy(Q, A, LIGHT_PARTICLE_AWP[pid]),
                          productFrame=m.Frame.centerOfMass)


def _levelDamage(mt, grid, A, Z, ed, Q):
    """A charged level stated by MF3 alone: two bodies, isotropic in the centre of mass
    (HEATR's disbar without MF4), the particle's damage and the residual's."""
    pid = _levelParticle(mt)
    form = _isotropicLevel(pid, A, Q)
    awp = PARTICLE_MASS_RATIO[{"H1": "p", "H2": "d", "H3": "t", "He3": "h", "He4": "a"}[pid]]
    zp = 2 if pid in ("He3", "He4") else 1
    k = _Kinematics(A=A, Q=Q, awp=awp)
    return (_particleDamage(form, grid, k, zp, awp, Z, A, ed)
            + _recoilDamage(form, grid, k, Z - zp, A + 1.0 - awp, Z, A, ed))


def _independentParticles(light, neutrons, grid, A, Z, zaTarget, mt, Q, fileSix, notes):
    """``(particles, zr, ar)`` for :func:`_independentRecoilDamage`, or ``None`` when the
    section emits one particle (its recoil is then exact) or a yield is not a whole number."""
    from kika.processing.tabulation import TabulationContext

    particles = [(tabulated, awp, y) for awp, tabulated, _, y, _ in light]
    for product in neutrons:
        forms = product.distribution.forms
        form = forms.get("eval") or (next(iter(forms.values())) if forms else None)
        if form is None:
            return None
        context = TabulationContext(awr=A, zaTarget=zaTarget, mt=mt, Q=Q, pid="n", zaEmitted=1, fileSix=fileSix)
        try:
            tabulated = _tabulateHeavy(form, context)
        except (TypeError, ValueError, NotImplementedError) as exc:
            notes.append(f"MT{mt} n: {type(form).__name__} not tabulated for the recoil ({exc})")
            return None
        if tabulated is None:
            return None
        particles.append((tabulated, 1.0, np.asarray(product.multiplicity.form.evaluate(grid), dtype=float)))
    counts = [y[y > 0] for _, _, y in particles]
    if any(np.any(np.abs(c - np.round(c)) > 1e-6) for c in counts):
        return None
    if sum(int(round(np.max(c))) if len(c) else 0 for c in counts) < 2:
        return None
    mass = sum(awp * int(round(np.max(c))) for (_, awp, _), c in zip(particles, counts) if len(c))
    charge = sum(zp * int(round(np.max(y))) for awp, _, _, y, zp in light)
    return particles, Z - charge, A + 1.0 - mass


def _neutronResidualDamage(mt, neutrons, grid, A, Z, ed, Q, notes=None):
    """The residual's damage in a section that states its neutrons and not the residual.

    ``neutrons`` holds ``(product, Monte Carlo form)``. With whole yields the residual
    ``(Z, A+1−n)`` recoils from the momenta of all ``n`` neutrons, each on its own
    energy-angle law (:func:`_independentRecoilDamage`): for one neutron (MT91) the exact
    recoil, HEATR's one-particle recoil for an MF6 neutron (``hinit``, ``getsix`` with
    ``irec > 0``) taken over the angle instead of at its mean cosine. With a yield that
    is not whole, HEATR's one-particle recoil: the first neutron, the residual of mass A,
    one per reaction. HEATR's ``tabdam`` -- one isotropic lab emission, mass A, kika's rule
    before -- only when the form has no lab momenta.

    Against HEATR itself (NJOY 2016.78 rebuilt without the generated recoil of one MT,
    ENDF/B-VIII.1 Ni-60), HEATR's MT91 is 32.4 % of MT444 at 14 MeV; its rule
    emulated on kika's tables gives 32.4 %, the exact recoil 31.0 % (the mean cosine,
    Jensen), ``tabdam`` 34.4 %. Against the residual Fe-56 states, the exact MT91 is
    −17 % at 20 MeV: that residual is a neutron isotropic in the centre of mass (⟨E_R⟩
    537 keV; the neutron's own law gives 419, isotropic 515), not the evaluation's own
    neutron.
    """
    particles = [(form, 1.0, _yield(product, grid)) for product, form in neutrons]
    counts = [y[y > 0] for _, _, y in particles]
    n = sum(int(round(np.max(c))) for c in counts if len(c))
    whole = all(not np.any(np.abs(c - np.round(c)) > 1e-6) for c in counts)
    if whole and n >= 1:
        how, ar = (f"residual not given; its recoil from the momenta of all {n} neutrons, independent"
                   if n > 1 else "residual not given; its recoil from the neutron's energy-angle law"), A + 1.0 - n
    else:
        form, _, y = particles[0]
        particles = [(form, 1.0, np.where(y > 0, 1.0, 0.0))]
        how, ar = "neutron yield not whole; NJOY HEATR's one-particle recoil (mass A)", A
    try:
        damage = _independentRecoilDamage(particles, grid, A, Z, Z, ar, ed, Q)
    except NotImplementedError as exc:
        if notes is not None:
            notes.append(f"damage of MT{mt}: no residual recoil ({exc}); NJOY HEATR's tabdam instead")
        return _emissionDamage(neutrons[0][1], grid, A, Z, ed)
    if notes is not None:
        notes.append(f"damage of MT{mt}: {how}")
    return damage


@_reused
def _particleDamage(form, grid, k, zp, ap, Z, A, ed):
    """``⟨df(E'_lab)⟩`` of a particle ``(zp, ap)`` in the lattice; a centre-of-mass spectrum goes to the lab
    over the angle that comes with it."""
    from kika.nuclear_data import model as m

    if isinstance(form, m.DistributionMixture):
        out = np.zeros(len(grid))
        for term in form.weighted:
            weight = (np.asarray(term.weight.evaluate(grid), dtype=float)
                      if term.weight is not None else 1.0)
            out = out + weight * _particleDamage(term.functional, grid, k, zp, ap, Z, A, ed)
        return out
    spectrum = form.f if isinstance(form, m.KalbachMann) else getattr(form, "energy", None)
    if spectrum is None or isinstance(spectrum, (m.LevelEnergy, m.DiscretePhotonEnergy,
                                                 m.NBodyPhaseSpace)):
        from .heating_ledger import labEnergy, momentsOf
        boost, mass = Boost(grid, k.A), k.awp * NEUTRON_REST_ENERGY
        return lindhard(labEnergy([(1.0, mass, momentsOf(form, boost, mass, k.Q))], boost), zp, ap, Z, A, ed)
    frame = getattr(form, "productFrame", None)
    cm = str(getattr(frame, "value", frame)) in ("centerOfMass", "Frame.centerOfMass")
    angular = _angularDamage(form, grid, k, zp, ap, Z, A, ed) if cm else 0.0
    if isinstance(spectrum,m.XYs2d):
        return angular + _tabulatedEmissionDamage(spectrum,grid,A,Z,ed,particle=(zp,ap,cm))
    energies, tables, flat = _tables(spectrum)
    u, wu = _GL8

    def labDamage(e, E):
        if not cm:
            return lindhard(e, zp, ap, Z, A, ed)
        centre, spread = _lawAt(_emissionLaw(E, k.A, k.awp * NEUTRON_REST_ENERGY, True), e)
        lab = centre[..., None] + spread[..., None] * u
        return np.sum(wu * lindhard(lab, zp, ap, Z, A, ed), axis=-1) / 2.0

    values = [_expect(t, lambda e, E=E: labDamage(e, E)) for E, t in zip(energies, tables)]
    return angular + _onGrid(energies, values, grid, flat)


#: The angular rule of an isotropic emission: Gauss-Legendre on [-1, 1], weights summing to 1.
_ISOTROPIC_MU = (_gaussRule(16)[0], _gaussRule(16)[1] / 2.0)


@_reused
def _angularDamage(form, grid, k, zp, ap, Z, A, ed):
    """What the centre-of-mass angle of ``form`` adds to the damage of a particle that leaves isotropically."""
    from kika.nuclear_data import model as m

    if isinstance(form, m.Uncorrelated) and (form.angular is None or isinstance(form.angular, m.Isotropic2d)):
        return np.zeros(len(grid))
    even, evenWeights = _ISOTROPIC_MU
    energies = _incidentNodes(form)
    values = []
    for n, E in enumerate(energies):
        emitted, mu, weights = _emissionRule(form, n, E)
        law = _emissionLaw(E, k.A, k.awp * NEUTRON_REST_ENERGY, True)
        centre, spread = _lawAt(law, emitted)
        each, back = np.unique(emitted, return_inverse=True)
        c, s = _lawAt(law, each)
        isotropic = lindhard(c[:, None] + s[:, None] * even, zp, ap, Z, A, ed) @ evenWeights
        values.append(np.dot(weights, lindhard(centre + spread * mu, zp, ap, Z, A, ed) - isotropic[back]))
    return _onGrid(energies, values, grid, _tables(getattr(form, "f", None) or form.energy)[2])


def _ruleOf(table, split=1):
    """``(nodes, weights)`` with ``Σ w g(x) = ∫ g p dx``, normalised: lines first, then the
    continuum by 4-point Gauss on each panel cut in ``split`` (``split=1`` is :func:`_expect`'s)."""
    x = np.asarray(table.xs, dtype=float)
    p = np.asarray(table.pdf if hasattr(table, "pdf") else table.ys, dtype=float)
    nd = int(getattr(table, "numberOfDiscrete", 0) or 0)
    nodes, weights = [x[:nd]], [p[:nd]]
    cx, cp = x[nd:], p[nd:]
    if len(cx) > 1:
        width = cx[1:] - cx[:-1]
        cuts = np.linspace(0.0, 1.0, split + 1)
        a = (cx[:-1, None] + width[:, None] * cuts[None, :-1]).ravel()
        b = (cx[:-1, None] + width[:, None] * cuts[None, 1:]).ravel()
        lo = np.repeat(cx[:-1], split)
        start = np.repeat(cp[:-1], split)
        slope = np.repeat(np.where(width > 0, (cp[1:] - cp[:-1]) / np.where(width > 0, width, 1.0), 0.0), split)
        u, wu = _GL4
        half, mid = 0.5 * (b - a), 0.5 * (b + a)
        pts = mid[:, None] + half[:, None] * u[None, :]
        if _isFlat(table):
            dens = np.broadcast_to(start[:, None], pts.shape)
        else:
            dens = start[:, None] + slope[:, None] * (pts - lo[:, None])
        keep = b > a
        nodes.append(pts[keep].ravel())
        weights.append((half[:, None] * wu[None, :] * dens)[keep].ravel())
    nodes, weights = np.concatenate(nodes), np.concatenate(weights)
    total = weights.sum()
    return nodes, (weights / total if total > 0 else weights)


def _mixedRule(tables, rules, at):
    """The rule of the distribution interpolated lin-lin (as a mixture) between ``tables``' nodes at ``at``."""
    nodes = np.array([float(t.outerDomainValue) for t in tables])
    if at <= nodes[0] or len(nodes) == 1:
        return rules[0]
    if at >= nodes[-1]:
        return rules[-1]
    i = int(np.searchsorted(nodes, at, side="right") - 1)
    f = (at - nodes[i]) / (nodes[i + 1] - nodes[i])
    (x0, w0), (x1, w1) = rules[i], rules[i + 1]
    return np.concatenate([x0, x1]), np.concatenate([(1.0 - f) * w0, f * w1])


#: Sub-panels per panel of the recoil quadrature, in E' and in μ: the recoil goes as
#: √E' near E' = 0, and a two-point μ table is one panel; one 4-point Gauss panel
#: integrates either to ~1e-3 only.
_RECOIL_SPLIT = 8

#: Ratio between the incident energies at which a level's two-body recoil is computed.
_LEVEL_STEP = 1.02

#: Sub-panels per angular panel of a level's two-body recoil.
_LEVEL_SPLIT = 64


def _recoilDamage(form, grid, k, zr, ar, Z, A, ed):
    """``⟨df(E_R)⟩`` of the residual ``(zr, ar)`` recoiling from one emission of a particle.

    HEATR's one-particle recoil for an MF6 section that lists the particle but not the
    residual (``hinit``, ``getsix`` with ``irec > 0``): momentum conservation with the
    particle's own energy-angle distribution (:func:`_recoilRows`). For a single emitted
    particle it is the exact recoil.
    The damage is computed at the incident energies of the particle's tables and read
    lin-lin between them, as HEATR's ``sixbar`` does.
    """
    from kika.nuclear_data import model as m

    if isinstance(form, m.DistributionMixture):
        out = np.zeros(len(grid))
        for term in form.weighted:
            weight = (np.asarray(term.weight.evaluate(grid), dtype=float)
                      if term.weight is not None else 1.0)
            out = out + weight * _recoilDamage(term.functional, grid, k, zr, ar, Z, A, ed)
        return out
    return _jointly(_recoilDamageAt, form, grid, k, zr, ar, Z, A, ed)


@_reused
def _recoilDamageAt(form, grid, k, zr, ar, Z, A, ed, models=()):
    """:func:`_recoilDamage` of one law: a column, or MT444's and the ``models``'."""
    from kika.nuclear_data import model as m

    components = 3 if models else 1
    frame = getattr(form, "productFrame", None)
    cm = str(getattr(frame, "value", frame)) in ("centerOfMass", "Frame.centerOfMass")
    mp, M = k.awp, ar

    def damageAt(E, e, mus, weights):
        """``Σ_μ w df(E_R(E, e, μ))`` for outgoing energies ``e`` (n,) and a rule in μ: a row per component."""
        return _recoilRows(E, e, mus, weights, cm, M, mp, A, zr, Z, ed, k.Q, models)

    def summed(w, rows):
        return np.array([w @ row for row in rows])

    if isinstance(form, m.EnergyAngularMC):
        energies, tables, flat = _tables(form.energy)

        def valueAt(job):
            E, t, mus = job
            rules = [_ruleOf(u, _RECOIL_SPLIT) for u in mus.function1ds]
            nodes = np.asarray(t.xs, dtype=float)
            nd = int(getattr(t, "numberOfDiscrete", 0) or 0)
            e, w = _ruleOf(t, _RECOIL_SPLIT)
            value = np.zeros(components)
            for j in range(nd):                               # lines: their own angular table
                value += w[j] * damageAt(E, e[j:j + 1], *rules[j])[:, 0]
            ec, wc, cont = e[nd:], w[nd:], nodes[nd:]
            if len(cont) == 1 and len(ec):
                value += summed(wc, damageAt(E, ec, *rules[nd]))
            elif len(ec):
                # P(mu|E') lin-lin between the tabulated E': the mixture of its two neighbours.
                interval = np.clip(np.searchsorted(cont, ec, side="right") - 1, 0, len(cont) - 2)
                for i in np.unique(interval):
                    inside = interval == i
                    lo, hi = cont[i], cont[i + 1]
                    f = np.clip((ec[inside] - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros(inside.sum())
                    left = damageAt(E, ec[inside], *rules[nd + i])
                    right = damageAt(E, ec[inside], *rules[nd + i + 1])
                    value += summed(wc[inside], (1.0 - f) * left + f * right)
            return value

        values = _threadMap(valueAt, zip(energies, tables, form.energyAngular.function2ds))
        return _onGrid(energies, values, grid, flat)
    if isinstance(form, m.KalbachMann):
        energies, tables, flat = _tables(form.f)
        rs = list(m.toEndfTab2(form.r)[0])
        As = list(m.toEndfTab2(form.a)[0])
        mu, wmu = _gaussRule(32)

        def valueAt(job):
            E, t, r, a = job
            e, w = _ruleOf(t, _RECOIL_SPLIT)
            rr = evaluate(r.xs, r.ys, LINLIN, e, outside="hold")[:, None]
            aa = evaluate(a.xs, a.ys, LINLIN, e, outside="hold")[:, None]
            safe = np.where(np.abs(aa) > 1e-6, aa, 1.0)
            norm = np.where(np.abs(aa) > 1e-6, safe / (2.0 * np.sinh(safe)), 0.5)
            p = norm * (np.cosh(aa * mu) + rr * np.sinh(aa * mu)) * wmu
            return summed(w, damageAt(E, e, mu, p))

        values = _threadMap(valueAt, zip(energies, tables, rs, As))
        return _onGrid(energies, values, grid, flat)
    if isinstance(form, m.Uncorrelated):
        spectrum = form.energy
        if spectrum is None or isinstance(spectrum, (m.DiscretePhotonEnergy, m.NBodyPhaseSpace)):
            return np.zeros((len(grid), components))
        angular = getattr(form, "angular", None)
        if angular is None or isinstance(angular, m.Isotropic2d):
            angularTables = angularRules = None
        else:
            _, angularTables, _ = _tables(angular)
            angularRules = [_ruleOf(u, _RECOIL_SPLIT) for u in angularTables]
        if isinstance(spectrum, m.LevelEnergy):
            # A level: two bodies, the residual's centre-of-mass momentum the particle's.
            # One outgoing energy per incident energy, so the damage is read on a fine
            # geometric mesh and the angular tables' energies, not on those alone.
            lo, hi = float(np.min(grid)), float(np.max(grid))
            threshold = float(spectrum.threshold)
            nodes = [_geometric(max(lo, threshold, 1e-5), hi, step=_LEVEL_STEP), [lo, hi]]
            if angularTables is not None:
                nodes.append([float(t.outerDomainValue) for t in angularTables])
            if lo < threshold < hi:
                nodes.append([np.nextafter(threshold, -np.inf), threshold, _openingEnergy(k.Q, A)])
            energies = np.unique(np.concatenate(nodes))
            energies = energies[(energies >= lo) & (energies <= hi)]
            if angularTables is not None:
                # One outgoing energy: the angle alone carries the quadrature, and the
                # damage steps at E_R = ed inside it.
                angularRules = [_ruleOf(u, _LEVEL_SPLIT) for u in angularTables]
            else:
                cuts = np.linspace(-1.0, 1.0, _LEVEL_SPLIT + 1)
                u, wu = _GL4
                half = 0.5 * np.diff(cuts)
                isotropic = (((cuts[:-1] + cuts[1:]) / 2)[:, None] + half[:, None] * u).ravel(),                     (half[:, None] * wu / 2.0 * np.ones_like(u)).ravel()
            def levelAt(E):
                if E < threshold:
                    return np.zeros(components)
                e = float(Boost(E, A).twoBody(k.Q, mp * NEUTRON_REST_ENERGY)[0])
                x, wx = (isotropic if angularTables is None
                         else _mixedRule(angularTables, angularRules, float(E)))
                return damageAt(E, np.array([e]), x, wx)[:, 0]

            return _onGrid(energies, _threadMap(levelAt, energies), grid)
        energies, tables, flat = _tables(spectrum)

        def tableAt(job):
            E, t = job
            x, wx = (_ISOTROPIC_MU if angularTables is None
                     else _mixedRule(angularTables, angularRules, float(E)))
            e, w = _ruleOf(t, _RECOIL_SPLIT)
            return summed(w, damageAt(E, e, x, wx))

        return _onGrid(energies, _threadMap(tableAt, zip(energies, tables)), grid, flat)
    raise NotImplementedError(f"one-particle recoil of a {type(form).__name__}")


#: Bins per axis of a momentum distribution (p_z, p_⊥) in the independent recoil:
#: each bin keeps its weight and centroid, so the first moments are exact and the
#: second lose ~(1/bins)²/12 of the spread.
_MOMENTUM_BINS = 24

#: Pairs times azimuths per block of :func:`_addMomenta`, to bound its memory.
_MOMENTUM_BLOCK = 1 << 21

#: Midpoints in the relative azimuth of two independent momenta, on [0, π]: the
#: integrand is smooth and periodic, where the midpoint rule converges fastest.
_AZIMUTH_NODES = 16


def _incidentNodes(form):
    """The incident energies of a Monte Carlo form's tables."""
    from kika.nuclear_data import model as m

    if isinstance(form, m.DistributionMixture):
        return np.unique(np.concatenate([_incidentNodes(t.functional) for t in form.weighted]))
    if isinstance(form, m.EnergyAngularMC):
        return _tables(form.energy)[0]
    if isinstance(form, m.KalbachMann):
        return _tables(form.f)[0]
    if isinstance(form, m.Uncorrelated) and form.energy is not None and \
            not isinstance(form.energy, (m.LevelEnergy, m.DiscretePhotonEnergy, m.NBodyPhaseSpace)):
        return _tables(form.energy)[0]
    raise NotImplementedError(f"independent recoil of a {type(form).__name__}")


def _emissionRule(form, i, E, cache=None):
    """``(E', μ, w)`` of incident table ``i`` of a Monte Carlo form, in its own frame.

    ``cache``, a dict for the length of one computation, keeps the rules that depend on the
    table alone (correlated and Kalbach-Mann laws): every incident energy between two tables
    asks for both. The arrays are read, never changed."""
    from kika.nuclear_data import model as m

    if cache is not None and isinstance(form, (m.EnergyAngularMC, m.KalbachMann)):
        key = (id(form), i)
        if key not in cache:
            cache[key] = (form, _emissionRule(form, i, E))     # the form kept alive with its key
        return cache[key][1]
    if isinstance(form, m.EnergyAngularMC):
        _, tables, _ = _tables(form.energy)
        t, angular = tables[i], form.energyAngular.function2ds[i]
        rules = [_ruleOf(u, 2) for u in angular.function1ds]
        nodes = np.asarray(t.xs, dtype=float)
        nd = int(getattr(t, "numberOfDiscrete", 0) or 0)
        e, w = _ruleOf(t, 2)
        parts = [(np.full(len(rules[j][0]), e[j]), rules[j][0], w[j] * rules[j][1]) for j in range(nd)]
        ec, wc, cont = e[nd:], w[nd:], nodes[nd:]
        if len(cont) == 1:
            parts += [(np.full(len(rules[nd][0]), a), rules[nd][0], b * rules[nd][1]) for a, b in zip(ec, wc)]
        elif len(ec):
            # P(μ|E') lin-lin between the tabulated E': the mixture of its two neighbours.
            k = np.clip(np.searchsorted(cont, ec, side="right") - 1, 0, len(cont) - 2)
            for a, b, j in zip(ec, wc, k):
                lo, hi = cont[j], cont[j + 1]
                f = min(max((a - lo) / (hi - lo), 0.0), 1.0) if hi > lo else 0.0
                for g, (x, wx) in ((1.0 - f, rules[nd + j]), (f, rules[nd + j + 1])):
                    if g > 0:
                        parts.append((np.full(len(x), a), x, b * g * wx))
        return tuple(np.concatenate(c) for c in zip(*parts))
    if isinstance(form, m.KalbachMann):
        _, tables, _ = _tables(form.f)
        r, a = list(m.toEndfTab2(form.r)[0])[i], list(m.toEndfTab2(form.a)[0])[i]
        mu, wmu = _gaussRule(32)
        e, w = _ruleOf(tables[i], 2)
        rr = evaluate(r.xs, r.ys, LINLIN, e, outside="hold")[:, None]
        aa = evaluate(a.xs, a.ys, LINLIN, e, outside="hold")[:, None]
        safe = np.where(np.abs(aa) > 1e-6, aa, 1.0)
        norm = np.where(np.abs(aa) > 1e-6, safe / (2.0 * np.sinh(safe)), 0.5)
        p = norm * (np.cosh(aa * mu) + rr * np.sinh(aa * mu)) * wmu
        return np.repeat(e, len(mu)), np.tile(mu, len(e)), (w[:, None] * p).ravel()
    if isinstance(form, m.Uncorrelated):
        _, tables, _ = _tables(form.energy)
        angular = getattr(form, "angular", None)
        if angular is None or isinstance(angular, m.Isotropic2d):
            x, wx = _ISOTROPIC_MU
        else:
            _, at, _ = _tables(angular)
            x, wx = _mixedRule(at, [_ruleOf(u, 2) for u in at], float(E))
        e, w = _ruleOf(tables[i], 2)
        return np.repeat(e, len(x)), np.tile(x, len(e)), (w[:, None] * wx[None, :]).ravel()
    raise NotImplementedError(f"independent recoil of a {type(form).__name__}")


def _labMomenta(form, E, awp, A, cache=None):
    """``(p_z, p_⊥, w)`` of a particle at incident energy ``E``, in the lab.

    Momenta in eV/c, ``z`` along the beam; the weights sum to 1. Between two incident tables the distribution is their
    lin-lin mixture, as the damage is read between them everywhere else.
    """
    from kika.nuclear_data import model as m

    if isinstance(form, m.DistributionMixture):
        weights = [t.weight for t in form.weighted if t.weight is not None]
        if weights:
            # Outside its weights' domain (O-17 MT16 below 4.39 MeV, where its
            # cross section is zero) a mixture is read at the nearest end, as
            # a single law is read at its first or last table.
            E = min(max(E, min(float(w.domainMin) for w in weights)),
                    max(float(w.domainMax) for w in weights))
        parts = []
        for term in form.weighted:
            g = float(np.asarray(term.weight.evaluate([E]), dtype=float)[0]) if term.weight is not None else 1.0
            if g > 0:
                pz, pp, w = _labMomenta(term.functional, E, awp, A, cache)
                parts.append((pz, pp, g * w))
        pz, pp, w = (np.concatenate(c) for c in zip(*parts))
        return pz, pp, w / w.sum()
    nodes = _incidentNodes(form)
    if E <= nodes[0] or len(nodes) == 1:
        mix = [(0, 1.0)]
    elif E >= nodes[-1]:
        mix = [(len(nodes) - 1, 1.0)]
    else:
        i = int(np.searchsorted(nodes, E, side="right") - 1)
        f = (E - nodes[i]) / (nodes[i + 1] - nodes[i])
        mix = [(i, 1.0 - f), (i + 1, f)]
    parts = []
    for i, g in mix:
        if g > 0:
            e, mu, w = _emissionRule(form, i, E, cache)
            total = w.sum()
            if total > 0:
                parts.append((e, mu, g * w / total))
    if not parts:
        # Tables of zeros (Ra-225 ENDF/B-VIII.1: a spectrum stated null at its
        # threshold): the nearest table that emits, as the ends are read.
        for i in sorted(range(len(nodes)), key=lambda j: abs(nodes[j] - E)):
            e, mu, w = _emissionRule(form, i, E, cache)
            if w.sum() > 0:
                parts.append((e, mu, w / w.sum()))
                break
        else:
            raise ValueError("a law whose every incident table is zero emits nothing")
    e, mu, w = (np.concatenate(c) for c in zip(*parts))
    mu = np.clip(mu, -1.0, 1.0)
    mass, e = awp * NEUTRON_REST_ENERGY, np.clip(e, 0.0, None)
    p = np.sqrt(e * (e + 2.0 * mass))
    pz, pp = p * mu, p * np.sqrt(1.0 - mu * mu)
    frame = getattr(form, "productFrame", None)
    if str(getattr(frame, "value", frame)) in ("centerOfMass", "Frame.centerOfMass"):
        boost = Boost(E, A)
        pz = pz + boost.coshLess1 * pz + boost.sinh * (e + mass)
    return pz, pp, w / w.sum()


class _MomentumBins:
    """A momentum distribution on a fixed :data:`_MOMENTUM_BINS`² mesh in ``(p_z, p_⊥)``.

    Each bin keeps its weight, centroid and second moments: ``E_R`` is quadratic in
    the momentum, so with them ``⟨E_R⟩`` is exact, and only the curvature of the
    damage within a bin is lost.
    """

    def __init__(self, zlo, zhi, plo, phi):
        n = _MOMENTUM_BINS
        self.edges = (zlo, max(zhi - zlo, 1e-300), plo, max(phi - plo, 1e-300))
        self.sums = np.zeros((5, n * n))                     # w, w p_z, w p_⊥, w p_z², w p_⊥²

    def add(self, pz, pp, w, vz=0.0):
        """Points of weight ``w``, each carrying a variance ``vz`` in ``p_z`` from before."""
        n = _MOMENTUM_BINS
        zlo, zw, plo, pw = self.edges
        i = np.clip(((pz - zlo) / zw * n).astype(np.int64), 0, n - 1)
        k = np.clip(((pp - plo) / pw * n).astype(np.int64), 0, n - 1)
        cell = i * n + k
        for row, values in enumerate((w, w * pz, w * pp, w * (pz * pz + vz), w * pp * pp)):
            self.sums[row] += np.bincount(cell, weights=values, minlength=n * n)

    def moments(self):
        """``(p̄_z, p̄_⊥, w, var p_z, ⟨p_⊥²⟩)`` of the occupied bins."""
        w, z, p, zz, pp = self.sums
        live = w > 0
        w = w[live]
        z, p = z[live] / w, p[live] / w
        return z, p, w, np.clip(zz[live] / w - z * z, 0.0, None), pp[live] / w


def _binMomenta(pz, pp, w):
    """Lab momenta ``(p_z, p_⊥, w)`` as :meth:`_MomentumBins.moments`."""
    keep = w > 0
    pz, pp, w = pz[keep], pp[keep], w[keep]
    if len(w) <= _MOMENTUM_BINS:
        return pz, pp, w, np.zeros(len(w)), pp * pp
    bins = _MomentumBins(pz.min(), pz.max(), pp.min(), pp.max())
    if _heating_native is not None:
        zlo, zw, plo, pw = bins.edges
        raw = _heating_native.points_bin(*(np.ascontiguousarray(v, dtype=float) for v in (pz, pp, w)),
                                         float(zlo), float(zw), float(plo), float(pw), int(_MOMENTUM_BINS))
        bins.sums = np.frombuffer(raw, dtype=float).reshape(5, -1).copy()
    else:
        bins.add(pz, pp, w)
    return bins.moments()


def _damageRows(er, partition, ed, models):
    """The damage of the pass in hand, or MT444's and the models', at recoil energies ``er``: a row each."""
    if models:
        return _jointValues(er, partition, ed, models)
    return lindhard(er, *partition, ed)[None]


def _recoilRows(E, e, mus, weights, cm, M, mp, A, zr, Z, ed, Q=0.0, models=()):
    """``Σ_k weights[., k] df(E_R(E, e_i, mu_k))`` for each outgoing energy ``e_i`` of a particle of ``mp`` neutron
    masses: one row, or MT444's and the ``models``'.

    The residual, ``M`` neutron masses less ``Q``, takes the neutron's momentum less the
    particle's. ``weights`` is one rule shared by every ``e`` or one row per ``e``.
    """
    e = np.ascontiguousarray(e, dtype=float)
    mus = np.ascontiguousarray(mus, dtype=float)
    weights = np.ascontiguousarray(weights, dtype=float)
    boost, mass, rest = Boost(E, A), mp * NEUTRON_REST_ENERGY, M * NEUTRON_REST_ENERGY - Q
    gamma, sinh = (1.0 + boost.coshLess1, boost.sinh) if cm else (1.0, 0.0)
    if _heating_native is not None and len(e):
        noRecoil = zr == 0
        el, fl = (1.0, 1.0) if noRecoil else (float(c) for c in _lindhardConstants(zr, M, Z, A))
        raw = _heating_native.recoil_rows(e, mus, weights.ravel(), float(boost.P), float(gamma), float(sinh),
                                          float(mass), float(rest), el, fl, float(ed), noRecoil, bool(models),
                                          *_packedModels(models or None))
        return np.frombuffer(raw, dtype=float).reshape(-1, len(e)).copy()
    square = (e * (e + 2.0 * mass))[:, None]
    pz = (boost.P - sinh * (e + mass))[:, None] - (gamma * np.sqrt(square)) * mus
    er = kineticOf(pz * pz + square * (1.0 - mus * mus), rest)
    rule = weights if weights.ndim == 2 else weights[None, :]
    return np.array([np.sum(row * rule, axis=1) for row in _damageRows(er, (zr, M, Z, A), ed, models)])


def _momentaDamage(a, b, P, rest, ar, zr, Z, A, ed, damage, models=()):
    """``_addMomenta(a, b, last=damage)`` of :func:`_independentRecoilDamage`, natively
    when the kernel is built: the same points in the same order, each block's np.sum."""
    if _heating_native is None:
        return _addMomenta(a, b, last=damage)
    (az, ap, aw, avz, ap2), (bz, bp, bw, bvz, bp2) = a, b
    vectors = [np.ascontiguousarray(v, dtype=float) for v in (az, avz, ap, ap2, aw, bz, bvz, bp, bp2, bw)]
    cos = np.cos((np.arange(_AZIMUTH_NODES) + 0.5) * np.pi / _AZIMUTH_NODES)
    rows = max(1, _MOMENTUM_BLOCK // (len(bz) * _AZIMUTH_NODES))
    noRecoil = zr == 0
    el, fl = (1.0, 1.0) if noRecoil else (float(c) for c in _lindhardConstants(zr, ar, Z, A))
    return np.array(_heating_native.momenta_damage(*vectors, cos, float(P), float(rest), el, fl, float(ed), int(rows),
                                                   noRecoil, bool(models), *_packedModels(models or None)))


def _addMomenta(a, b, last=None):
    """The distribution of the sum of two independent, azimuthally symmetric momenta, binned.

    ``p_⊥² = ⟨a_⊥²⟩ + ⟨b_⊥²⟩ + 2 a̅_⊥ b̅_⊥ cos φ`` over the relative azimuth φ: its mean
    over φ and the bins' spreads is exact, as are those of ``p_z = a_z + b_z``. With
    ``last(p_z, var p_z, p_⊥², w)``, the sum of ``last`` over the points, not binned:
    the final sum's bins would put the damage at each bin's mean recoil."""
    (az, ap, aw, avz, ap2), (bz, bp, bw, bvz, bp2) = a, b
    cos = np.cos((np.arange(_AZIMUTH_NODES) + 0.5) * np.pi / _AZIMUTH_NODES)
    top = np.sqrt(ap2.max()) + np.sqrt(bp2.max())
    bins = _MomentumBins(az.min() + bz.min(), az.max() + bz.max(), 0.0, top) if last is None else None
    total = 0.0
    rows = max(1, _MOMENTUM_BLOCK // (len(bz) * _AZIMUTH_NODES))
    if last is None and _heating_native is not None:
        vectors = [np.ascontiguousarray(v, dtype=float) for v in (az, avz, ap, ap2, aw, bz, bvz, bp, bp2, bw)]
        zlo, zw, plo, pw = bins.edges
        raw = _heating_native.momenta_bin(*vectors, cos, float(zlo), float(zw), float(plo), float(pw),
                                          int(_MOMENTUM_BINS), int(rows))
        bins.sums = np.frombuffer(raw, dtype=float).reshape(5, -1).copy()
        return bins.moments()
    for s in range(0, len(az), rows):
        z = (az[s:s + rows, None] + bz[None, :]).ravel()
        vz = (avz[s:s + rows, None] + bvz[None, :]).ravel()
        w = (aw[s:s + rows, None] * bw[None, :]).ravel() / _AZIMUTH_NODES
        ab = 2.0 * (ap[s:s + rows, None] * bp[None, :]).ravel()
        sq = (ap2[s:s + rows, None] + bp2[None, :]).ravel()
        perp2 = np.clip(sq[:, None] + ab[:, None] * cos[None, :], 0.0, None).ravel()
        z, vz, w = (np.repeat(x, _AZIMUTH_NODES) for x in (z, vz, w))
        if last is not None:
            total += last(z, vz, perp2, w)
        else:
            bins.add(z, np.sqrt(perp2), w, vz)
    return total if last is not None else bins.moments()


def _independentRecoilDamage(particles, grid, A, Z, zr, ar, ed, Q=0.0):
    """``⟨df(E_R)⟩`` of the residual ``(zr, ar)`` of a multi-particle emission, its
    momentum the balance of all the particles, each drawn independently.

    ``particles`` holds ``(form, awp, yields)``: a Monte Carlo form, the mass ratio,
    and the yield on ``grid`` (a whole number above the threshold). With ``p_in``
    the neutron's momentum, the residual (``ar`` neutron masses less ``Q``) has ``p_in − Σ p_i``; each ``p_i`` follows the
    particle's own energy-angle law in the lab, the azimuths independent. The
    evaluation states each particle's law and not their correlation, which the
    cascade does carry, so this is a model: measured against the residuals
    ENDF/B-VIII.1 does state (TALYS, GNASH cascades), it is closer than one
    particle's recoil in all six MT28 sections measured and equal in MT22 of
    medium-mass targets, where the alpha carries the momentum. The damage is computed at the particles'
    incident energies and read lin-lin between them.
    """
    lo, hi = float(np.min(grid)), float(np.max(grid))
    # The first and last energies that emit: a law can start below the threshold its masses give, where the yield is 0.
    emitting = [grid[np.flatnonzero(y > 0)[[0, -1]]] for _, _, y in particles if np.any(y > 0)]
    nodes = np.unique(np.concatenate([_incidentNodes(form) for form, _, _ in particles] + emitting + [[lo, hi]]))
    nodes = nodes[(nodes >= lo) & (nodes <= hi)]
    # A yield read between the grid's points around a threshold is a fraction.
    yields = [evaluate(grid, y, LINLIN, nodes, outside="hold") for _, _, y in particles]
    counts = tuple(tuple(int(round(float(y))) for y in row) for row in zip(*yields))
    return _jointly(_independentRecoilAt, tuple(form for form, _, _ in particles), grid, tuple(awp for _, awp, _ in particles),
                    tuple(map(float, nodes)), counts, A, Z, zr, ar, ed, Q)


@_reused
def _independentRecoilAt(forms, grid, ratios, nodes, counts, A, Z, zr, ar, ed, Q, models=()):
    """:func:`_independentRecoilDamage` at its ``nodes``, where each particle's number is ``counts``, read on ``grid``:
    a column, or MT444's and the ``models``'."""
    rules, rest = {}, ar * NEUTRON_REST_ENERGY - Q

    def nodeAt(job):
        E, counts = job
        if any(c <= 0 for c in counts):
            return np.zeros(3 if models else 1)              # below a threshold
        P = Boost(E, A).P

        def damage(qz, vz, qp2, w, P=P):
            er = kineticOf((P - qz) * (P - qz) + vz + qp2, rest)
            return np.array([np.sum(w * row) for row in _damageRows(er, (zr, ar, Z, A), ed, models)])

        if sum(counts) == 1:
            # One particle: the recoil of each point of its law, nothing binned.
            (form, awp), = (p for p, c in zip(zip(forms, ratios), counts) if c)
            qz, qp, w = _labMomenta(form, float(E), awp, A, rules)
            return damage(qz, 0.0, qp * qp, w)
        # Two neutrons of one law have the same distribution: binned once, added twice.
        momenta = []
        for form, awp, count in zip(forms, ratios, counts):
            if count:
                momenta += [_binMomenta(*_labMomenta(form, float(E), awp, A, rules))] * count
        total = momenta[0]
        for one in momenta[1:-1]:
            total = _addMomenta(total, one)
        return _momentaDamage(total, momenta[-1], P, rest, ar, zr, Z, A, ed, damage, models)

    values = np.array(_threadMap(nodeAt, zip(nodes, counts)), dtype=float)
    return _onGrid(np.array(nodes), values, grid)


# ----------------------------------------------------------------------
# The whole suite
# ----------------------------------------------------------------------

def _twoBodyCapture(photons, evaluation, boost, A, Q):
    """Heat of the recoil of a capture whose one photon the evaluation gives in the centre of mass (MF6 LAW=2), and
    that photon's law; None for any other capture."""
    from kika.nuclear_data import model as m
    from .heating_ledger import _cosineOnGrid

    source = evaluation.findReactionByENDF_MT(102) if evaluation is not None else None
    if source is None or len(photons) != 1:
        return None
    original = next((p for p in source.outputChannel.products if p.pid == "photon"), None)
    forms = getattr(getattr(original, "distribution", None), "forms", {})
    evaluated = forms.get("eval") or (next(iter(forms.values())) if forms else None)
    if not (isinstance(evaluated, m.AngularTwoBody) or (
            isinstance(evaluated, m.Uncorrelated) and isinstance(evaluated.energy, m.PrimaryGamma)
            and evaluated.productFrame == m.Frame.centerOfMass)):
        return None
    product, form = photons[0]
    if not isinstance(form, m.Uncorrelated):
        raise ValueError("two-body capture photon has no uncorrelated line distribution")
    law = m.Uncorrelated(angular=form.angular, energy=m.LevelEnergy(threshold=0.0, massRatio=1.0),
                         productFrame=m.Frame.centerOfMass)
    T, slope = boost.partner(Q, 0.0)
    return _yield(product, boost.E) * (T - slope * _cosineOnGrid(form.angular, boost.E)), law


def _statedInMF6(evaluation, mt) -> bool:
    """The evaluation states this reaction's products in MF6 (its ENDF provenance says so)."""
    if evaluation is None:
        return False
    source = evaluation.findReactionByENDF_MT(mt)
    fields = getattr(getattr(source, "provenance", None), "headerFields", None) or {}
    return bool(fields.get("mf6"))


def _photonsOfCapture(suite, boost, Q, own, lit):
    """What a capture without photons of its own emits (``own`` is the sum of its squared energies where ``lit``).

    ``(squares, onSum, notes)``: elsewhere, the photons of MT3 with the factor on their yields that gives them all the
    energy of the capture (``onSum``, products as :func:`_captureDamage` takes them) or, without any, a single one.
    """
    from .heating_ledger import momentsOf

    notes = ["MT102: one recoil from the neutron's momentum and those of the photons, in independent directions"]
    if np.all(lit):
        return own, [], notes
    onSum = [(product, _distribution(product)) for reaction in getattr(suite, "sums", ()) if reaction.ENDF_MT == 3
             for product in reaction.outputChannel.products if product.pid == "photon"]
    onSum = [(product, form) for product, form in onSum if form is not None]
    energy, squares = np.zeros(len(boost.E)), np.zeros(len(boost.E))
    for product, form in onSum:
        number, photon = _yield(product, boost.E), momentsOf(form, boost, 0.0, 0.0)
        energy, squares = energy + number * photon.energy, squares + number * photon.square
    factor = np.divide(boost.E + Q, energy, out=np.zeros(len(energy)), where=~lit & (energy > 0))
    if np.any(factor):
        notes.append("MT102: where its photons are stated on MT3, it emits photons with their spectrum and all the energy "
                     "of the capture")
    if np.any(~lit & (factor == 0)):
        notes.append("MT102: where no photon is stated, its recoil is that of a single one, the largest it can have")
    squares = np.where(lit, own, np.where(factor > 0, factor * squares, boost.twoBody(Q, 0.0)[1] ** 2))
    return squares, [(product, form, factor) for product, form in onSum] if np.any(factor) else [], notes


def _generatedMF6Recoil(evaluation, mt, form, grid, k):
    """HEATR's one-particle diagnostic when MF6 omits the residual.

    Product identity/law provenance selects this branch; both energy moments
    come from the canonical processed law. The generated residual has mass A,
    even for multiple neutron emission: this is HEATR's stated approximation.
    """
    from kika.nuclear_data import model as m
    source = evaluation.findReactionByENDF_MT(mt) if evaluation is not None else None
    fields = getattr(getattr(source,"provenance",None),"headerFields",None) or {}
    records = (fields.get("mf6") or {}).get("products",[])
    neutrons = [r for r in records if r.get("zap")==1]
    if (len(neutrons)!=1 or neutrons[0].get("law")!=1
            or any(r.get("zap") not in (0,1) for r in records)):
        return None
    if (not isinstance(form,(m.EnergyAngularMC,m.KalbachMann))
            or form.productFrame!=m.Frame.centerOfMass):
        return None
    lab = _unitBaseCMMean(form,grid,k)
    if lab is None:return None
    energy = form.f if isinstance(form,m.KalbachMann) else form.energy
    cm = _unitBaseSpectrumMean(energy,grid,1)
    recoil = grid/(k.A+1)+(k.A+1)/k.A*cm-lab
    if np.any(recoil < -(.001+1e-10*grid)):
        raise ValueError("generated MF6 recoil energy is negative")
    return np.maximum(recoil,0.)


def _kinematicUpperOf(mt, grid, A, Q, Qbal, emitted, neutronYield, carried,
                      deposit, heavy, mf6, lr, twoBodyCapture, photons, lit=None):
    """HEATR nheat/gheat MT443 diagnostic, in eV per collision.

    The historical high limit is a diagnostic approximation, not a certified
    physical bound. MF6 capture uses its generated photon recoil; other MF6
    paths require explicit recoil energy.
    """
    if mt == 2:
        return carried
    if mf6:
        if mt == 102 and photons:
            # nheat generates the residual subsection when MF6 capture only
            # states photons: its hmax is the sum of independent photon
            # momentum kicks (hgam102 supplies the explicit primary case).
            return carried
        if heavy is not None:
            return heavy[0]
        if 51 <= mt <= 90:
            return grid + Q - emitted
        return None
    if mt == 102:
        if photons:
            # gheat replaces the single-photon kick of nheat with the
            # independent kicks of the stated gamma cascade.
            available = Q + A * grid / (A + 1)
            return np.where(lit, carried,
                            grid / (A + 1) + available * available / (2 * NEUTRON_REST_ENERGY * (A + 1)))
        available = Q + A * grid / (A + 1)
        return grid / (A + 1) + available * available / (2 * NEUTRON_REST_ENERGY * (A + 1))
    if 51 <= mt <= 90:
        return grid + (Qbal if lr not in (0, 31) else Q) - emitted
    mean = np.divide(emitted, neutronYield, out=np.zeros_like(grid), where=neutronYield > 0)
    if mt == 91:
        return grid + Qbal - mean if lr not in (0, 31) else (grid + mean) / (A + 1)
    if mt == 16 and A >= 10:
        return np.minimum(deposit, (grid + mean) / (A - 1))
    if mt == 17 and A >= 10:
        return np.minimum(deposit, (grid + 2 * mean) / (A - 2))
    return deposit


# ----------------------------------------------------------------------
# Elastic scattering on a free gas
# ----------------------------------------------------------------------

#: Half-width of the free-gas window, in the target's most probable speed.
_GAS_WIDTH = 6.0

#: ``(panel width, Gauss points)`` of the free-gas integral, widths in the same unit; a wider panel is cut.
_GAS_RULES = ((0.02, 2), (0.15, 4), (0.5, 6))


def _gasNodes(xs, sigma, factor):
    """``(first, x, weight, weighted factor)``: the Gauss nodes of the panels of ``xs`` no wider than the widest
    rule, those of panel ``i`` from ``first[i]``; a wider panel has none and is cut where it is used."""
    width = np.diff(xs)
    rule = np.searchsorted(np.array([h for h, _ in _GAS_RULES]) * (1 + 1e-12), width)
    counts = np.array([n for _, n in _GAS_RULES] + [0])[rule]
    counts[width <= 0] = 0
    first = np.concatenate([[0], np.cumsum(counts)])
    x, weight, weighted = (np.empty(first[-1]) for _ in range(3))
    for k, (_, order) in enumerate(_GAS_RULES):
        panel = np.flatnonzero((rule == k) & (width > 0))
        t, w = _gaussRule(order)
        half = 0.5 * width[panel, None]
        at = xs[panel, None] + half * (1.0 + t)
        f = (at * at - xs[panel, None] ** 2) / (xs[panel + 1, None] ** 2 - xs[panel, None] ** 2)
        s = sigma[panel, None] + (sigma[panel + 1] - sigma[panel])[:, None] * f
        c = factor[panel, None] + (factor[panel + 1] - factor[panel])[:, None] * f
        where = first[panel, None] + np.arange(order)
        x[where], weight[where] = at, half * w * at * at * s
        weighted[where] = weight[where] * c
    return first.astype(float), x, weight, weighted


def _gasElasticHeat(grid, xs, sigma, factor, A, kT):
    """Mean energy (eV) an elastic collision leaves in a free gas at ``kT``, per incident energy.

    ``xs`` is the relative speed of the 0 K points in units of the gas's most probable
    speed, ``sigma`` lin-lin in energy between them and ``factor`` one less the mean
    cosine there. See :func:`_gasElasticHeatNumpy`.
    """
    if _heating_native is None:
        return _gasElasticHeatNumpy(grid, xs, sigma, factor, A, kT)
    widest, order = _GAS_RULES[-1]
    vectors = [np.ascontiguousarray(v, dtype=float) for v in (
        xs, sigma, factor, *_gasNodes(xs, sigma, factor), *_gaussRule(order))]
    pieces = np.array_split(np.ascontiguousarray(grid, dtype=float), max(1, 4 * _energyThreads.get()))

    def heat(piece):
        out = np.empty(len(piece))
        _heating_native.gas_elastic_heat(piece, out, *vectors, float(A), float(kT), _GAS_WIDTH, widest)
        return out
    return np.concatenate(_threadMap(heat, pieces))


def _gasElasticHeatNumpy(grid, xs, sigma, factor, A, kT):
    """The definition: with x, y the relative and the neutron's speed, over the gas's velocities,

    ``⟨E - E'⟩ = 2 kT/(A+1)² ∫ x² σ f {(A+1)[x y (e⁻ + e⁺) - (e⁻ - e⁺)/2] - A x² (e⁻ - e⁺)} dx``
    over ``∫ x² σ (e⁻ - e⁺) dx``, ``e∓ = exp(-(x ∓ y)²)``.
    """
    out = np.empty(len(grid))
    for k, E in enumerate(grid):
        y = np.sqrt(A * E / kT)
        lo, hi = max(y - _GAS_WIDTH, 0.0), y + _GAS_WIDTH
        inside = xs[np.searchsorted(xs, lo, side="right"):np.searchsorted(xs, hi)]
        edges = np.concatenate([[lo], inside, [hi]])
        a, b = edges[:-1], edges[1:]
        pieces = np.maximum(np.ceil((b - a) / _GAS_RULES[-1][0]), 1).astype(int)
        start = np.repeat(a, pieces)
        step = np.repeat((b - a) / pieces, pieces)
        start = start + step * (np.arange(len(start)) - np.repeat(np.cumsum(pieces) - pieces, pieces))
        rate = left = 0.0
        floor = 0.0
        for width, order in _GAS_RULES:
            use = (step > floor) & (step <= width * (1 + 1e-12))
            floor = width * (1 + 1e-12)
            nodes, weights = _gaussRule(order)
            half = 0.5 * step[use, None]
            x = start[use, None] + half * (1.0 + nodes)
            s, f = (evaluate(xs * xs, v, LINLIN, x * x, outside="hold") for v in (sigma, factor))
            down, up = np.exp(-(x - y) ** 2), np.exp(-(x + y) ** 2)
            w = half * weights * x * x * s
            rate += float(np.sum(w * (down - up)))
            left += float(np.sum(w * f * ((A + 1.0) * (x * y * (down + up) - 0.5 * (down - up))
                                          - A * x * x * (down - up))))
        out[k] = 2.0 * kT / (A + 1.0) ** 2 * left / rate if rate > 0 else 0.0
    return out


def _elasticHeat(grid, rest, form, A, elastic, temperature, thnmax):
    """Elastic heat per collision on a free gas at ``temperature`` (K), the target at rest above ``thnmax``.

    ``rest`` is the heat on a target at rest, ``elastic`` the 0 K cross section
    ``(energies, barns)`` the Doppler broadening starts from. The gas is Newtonian,
    times the relativistic over the Newtonian recoil at each incident energy.
    """
    from kika._constants import BOLTZMANN_CONSTANT
    from .heating_ledger import _cosineOnGrid

    kT = 1e6 * BOLTZMANN_CONSTANT * float(temperature)
    energies, sigma = (np.asarray(v, dtype=float) for v in elastic)
    if type(form.angular).__name__ != "Isotropic2d":
        # The mean cosine is linear between its own tables, which the cross section's points may straddle.
        extra = np.setdiff1d([e for e in _tables(form.angular)[0] if energies[0] < e < energies[-1]], energies)
        at = np.searchsorted(energies, extra)
        between = evaluate(energies, sigma, LINLIN, extra, outside="hold")
        energies, sigma = np.insert(energies, at, extra), np.insert(sigma, at, between)
    moving = grid <= (np.inf if thnmax is None else float(thnmax))
    out = np.array(rest, dtype=float)
    E = grid[moving]
    heat = _gasElasticHeat(E, np.sqrt(A * energies / kT), sigma, 1.0 - _cosineOnGrid(form.angular, energies), A, kT)
    out[moving] = heat * Boost(E, A).elastic(A) * (A + 1.0) ** 2 / (2.0 * A * E)
    return out


def fissionPhotonEnergy(suite, grid, *, awr: float) -> Dict[int, np.ndarray]:
    """Prompt-photon energy per fission (eV) that a processed suite's tables carry.

    Fission's own photons are stated once, on MT18 (as a reaction or as the sum of
    its chances) or else on each chance; this gives ``{18: E}`` in the first case,
    ``{mt: E}`` per chance in the second, ``{}`` when fission states none (Pu-238 of
    ENDF/B-VIII.1). Photons on MT3 are not in it, nor are the delayed ones.
    """
    from .heating_ledger import momentsOf

    grid = np.asarray(grid, dtype=float)
    boost = Boost(grid, float(awr))
    fissions = [r for c in (suite.reactions, getattr(suite, "fissionComponents", ()),
                            getattr(suite, "sums", ()))
                for r in c if r.ENDF_MT in FISSION_MTS]
    found: Dict[int, np.ndarray] = {}
    for reaction in sorted(fissions, key=lambda r: r.ENDF_MT != 18):
        energy, stated = np.zeros(len(grid)), False
        for product in reaction.outputChannel.products:
            if product.pid != "photon":
                continue
            provenance = getattr(product, "provenance", None)
            mode = (getattr(provenance, "attributes", None) or {}).get("emission_mode", "prompt")
            form = _distribution(product) if mode == "prompt" else None
            if form is not None:
                energy = energy + _yield(product, grid) * momentsOf(form, boost, 0.0, 0.0).energy
                stated = True
        if stated:
            found[reaction.ENDF_MT] = energy
            if reaction.ENDF_MT == 18:
                break
    return found


def fissionRelease(suite):
    """The MF1/458 energy release of a suite, or ``None``."""
    for container in (suite.reactions, getattr(suite, "sums", ()), getattr(suite, "fissionComponents", ())):
        for reaction in container:
            data = getattr(reaction.outputChannel, "fissionFragmentData", None)
            if reaction.ENDF_MT in FISSION_MTS and data is not None and data.fissionEnergyReleases:
                return data.fissionEnergyReleases[0]
    return None


def _fissionCross(sigma, grid):
    """The fission cross section, MT18 or the sum of its chances; ``None`` without fission."""
    if 18 in sigma:
        return np.asarray(sigma[18], dtype=float)
    chances = [np.asarray(sigma[mt], dtype=float) for mt in FISSION_MTS if mt in sigma]
    return np.sum(chances, axis=0) if chances else None


def _statedFissionPhotons(suite, grid, sigma, cross, A):
    """Prompt-photon energy per fission (eV) stated on MT18 or on its chances."""
    energies = fissionPhotonEnergy(suite, grid, awr=A)
    if 18 in energies:
        return energies[18]
    term = sum((np.asarray(sigma[mt]) * energy for mt, energy in energies.items() if mt in sigma), np.zeros(len(grid)))
    return np.divide(term, cross, out=np.zeros(len(grid)), where=cross > 0)


def heatingOf(suite, grid, sigma: Dict[int, np.ndarray], *, workers: Optional[int] = None,
              kept: Optional[dict] = None, **options) -> HeatingResult:
    """Compute KERMA and damage with the damage quadratures on ``workers`` threads.

    ``workers`` is the processing's own count; when not given, ``KIKA_WORKERS``
    or ``min(cpus, 8)`` (``kika.processing.workers``);
    1 keeps every energy on this thread. The result does not depend on it.

    Parameters
    ----------
    suite
        The processed suite: exclusive reactions with their Monte Carlo product
        distributions.
    grid
        Incident energies in eV.
    sigma
        Mapping from MT to each reaction's cross section in barn on *grid*, at the
        processing temperature.
    workers
        Threads for the damage quadratures over incident energies. The count is
        also given to the tabulation of the evaluated suite's charged particles
        and recoils (when *evaluation* is passed), which runs on that many
        processes if it is 2 or more and at least 4 tabulations are missing. None
        is ``KIKA_WORKERS`` when set, else the number of cores, at most 8. 1 uses
        this thread only.
    kept
        A dict, empty in the first call, that keeps what does not depend on the cross
        sections: pass it again for another temperature or grid of the same suite,
        which must not change in between. None keeps nothing.
    **options
        Passed to the computation: ``awr`` (target mass ratio) and ``Z`` (atomic
        number), both required; ``qm`` (MT to ground-state Q in eV, default each
        reaction's Q); ``breakups`` (MT to MF3's LR flag, how the residual breaks up,
        default the flags of *evaluation*'s tape; one read from GNDS has none, so
        they are asked for); ``ed`` (threshold displacement energy in eV, default the
        element's, see :func:`displacementEnergy`; without one, or with 0, the
        damage energy has no threshold and there is no NRT count); ``qa`` (MT to a scalar Q in eV
        replacing the balance Q); ``qbar`` (MT to a model ``Function1d`` of Q in
        eV, covering the whole grid, replacing the balance Q); ``evaluation``
        (the evaluated suite, for charged particles and recoils); ``zaTarget``;
        ``report``; ``kinematic`` (also compute the MT443 arrays, default False);
        ``displacements`` (also compute NRT and arc-dpa displacements, default
        False); ``elastic`` (the 0 K elastic cross section, energies in eV and
        barns) and ``temperature`` (kelvin), which put the heat of the elastic
        on a free gas, up to ``thnmax`` in eV when it is given. Without them the
        target is at rest.

    Returns
    -------
    HeatingResult
        KERMA and damage factors in eV·b on *grid*. The KERMA arrays exclude
        fission, whose own are ``fissionKerma`` and ``fissionKermaLocal``. ``damage`` and the per-reaction damage include the recoil damage
        of fission (one emission from the prompt-neutron spectrum).

    Raises
    ------
    ValueError
        If a reaction has both ``qa`` and ``qbar``, an auxiliary Q names an absent
        reaction, or a scalar ``qa`` is not finite.
    TypeError
        If a ``qbar`` is not a model ``Function1d``.
    ArithmeticError
        If the heating or the damage of a reaction is not a finite number.
    NotImplementedError
        If an auxiliary fission Q is given and the suite has no fission-release
        data.
    """
    from kika.processing.workers import pool_default, resolve
    count = resolve(workers, pool_default())
    token, keeping = _energyThreads.set(count), _KEPT.set(kept)
    try:
        result = _heatingOf(suite, grid, sigma, **options)
        _requireFinite(result, sigma)
        return result
    finally:
        _energyThreads.reset(token)
        _KEPT.reset(keeping)


def _requireFinite(result, sigma):
    """Raise if a total is not finite, naming the reactions whose share of it is not."""
    grid = result.grid
    bad = ~(np.isfinite(result.kerma) & np.isfinite(result.kermaLocal) & np.isfinite(result.damage))
    if not np.any(bad):
        return
    guilty = sorted(mt for mt, parts in result.perReaction.items()
                    if mt in sigma and any(p is not None and not np.all(np.isfinite(np.where(np.asarray(sigma[mt]) > 0.0, p, 0.0)))
                                           for p in parts))
    raise ArithmeticError(f"the heating or the damage is not a finite number between {grid[bad][0]:.6g} and "
                          f"{grid[bad][-1]:.6g} eV" + (f" (MT{', MT'.join(map(str, guilty))})" if guilty else ""))


def _taggedBreakups(evaluation) -> Dict[int, int]:
    """``{MT: LR}`` of the reactions of an ENDF tape; ``ValueError`` for a suite that did not come from one."""
    from kika.nuclear_data import model as m

    reactions = [reaction for container in ("reactions", "sums", "fissionComponents")
                 for reaction in getattr(evaluation, container, ()) if reaction.ENDF_MT is not None]
    if isinstance(evaluation, m.ReactionSuite) and reactions and not any(
            isinstance(reaction.provenance, m.EndfProvenance) for reaction in reactions):
        raise ValueError("the evaluation carries no LR flags, since it was not read from an ENDF tape: give them as "
                         "breakups=kika.endf.model_adapter.derive.reactions.reactionBreakups(evaluation)")
    flags: Dict[int, int] = {}
    for reaction in reactions:
        flags.setdefault(int(reaction.ENDF_MT), int(getattr(getattr(reaction, "provenance", None), "lr", 0) or 0))
    return {mt: lr for mt, lr in flags.items() if lr}


def _heatingOf(suite, grid, sigma: Dict[int, np.ndarray], *, awr: float, Z: int,
              qm: Optional[Dict[int, float]] = None, breakups: Optional[Dict[int, int]] = None, ed: Optional[float] = None,
              qa: Optional[Dict[int, float]] = None, qbar: Optional[Dict[int, object]] = None,
              evaluation=None, zaTarget: Optional[int] = None,
              report=None, kinematic: bool = False, displacements: bool = False,
              elastic: Optional[tuple] = None, temperature: float = 0.0,
              thnmax: Optional[float] = None) -> HeatingResult:
    """KERMA (local and not) and damage of a processed suite on ``grid``.

    ``suite`` is the processed suite (:func:`kika.hdf5.processing.processSuite`
    builds it): exclusive reactions with their Monte Carlo product
    distributions. ``sigma[mt]`` is each reaction's cross section on ``grid``
    at the temperature. ``qm[mt]`` is the evaluation's ground-state Q (ENDF
    QM; default the reaction's Q). ``ed`` defaults to the element's.
    ``evaluation`` is the evaluated suite the processed one came from: its
    charged particles and recoils (which the processed suite, like OpenMC's
    files, does not keep) give MT5's deposit and the damage of every reaction
    that states them, as HEATR takes them from MF6.
    Scalar ``qa`` replaces the ground-state balance Q on HEATR's supported
    non-fission paths, without changing evaluated kinematics. ``qbar`` maps MTs
    to model Function1d objects. It replaces the balance Q and the Q used by
    the absorption/capture recoil fallback; evaluated outgoing distributions
    and the two-body threshold remain unchanged, as HEATR disbar actually
    initialises that threshold before reading qbar. Tables must cover the whole
    requested grid. Capture with explicit photons and MT5 explicit
    deposition keep their evaluated recoil/deposit convention.
    ``displacements=True`` adds the NRT and arc-dpa displacements
    (:attr:`HeatingResult.displacements`): one more pass of the damage quadratures
    per model, so only the outputs that carry them ask for them.
    ``kinematic=True`` computes the additional MT443 diagnostic arrays.
    They are omitted by default, saving time and memory for normal heating.
    ``elastic``, ``temperature`` and ``thnmax`` put the elastic heat on a free gas
    (:func:`_elasticHeat`).
    For fission with MF1/458, that release retains authority as in HEATR;
    auxiliary fission Q is accepted and reported but does not replace its
    released-energy components. Missing release information raises explicitly.
    """
    grid = np.asarray(grid, dtype=float)
    A = float(awr)
    given = ed is not None
    ed = float(ed) if given else (displacementEnergy(Z) or 0.0)
    if not (np.isfinite(ed) and ed >= 0):
        raise ValueError("ed is a threshold displacement energy in eV, 0 or above")
    qm = qm or {}
    breakups = _taggedBreakups(evaluation) if breakups is None else breakups
    qa, qbar = dict(qa or {}), dict(qbar or {})
    if set(qa) & set(qbar):
        raise ValueError("a reaction cannot have both scalar qa and tabulated qbar")
    physical = list(suite.reactions) + list(getattr(suite, "fissionComponents", ()))
    fissionSources = physical + [r for r in getattr(suite, "sums", ()) if r.ENDF_MT == 18]
    known = {r.ENDF_MT for r in fissionSources}
    if (set(qa) | set(qbar)) - known:
        raise ValueError("auxiliary Q names an absent reaction")
    auxiliaryFissions = (set(qa) | set(qbar)) & set(FISSION_MTS)
    if auxiliaryFissions:
        releases = [release for r in fissionSources if r.ENDF_MT in FISSION_MTS
                    for release in getattr(getattr(r.outputChannel, "fissionFragmentData", None),
                                           "fissionEnergyReleases", ())]
        if not any(release.promptProductKE is not None and release.promptGammaEnergy is not None
                   for release in releases):
            raise NotImplementedError("fission auxiliary Q requires fission-release processing")
    from kika.nuclear_data import model as m
    for mt, value in qa.items():
        if not np.isscalar(value) or not np.isfinite(float(value)):
            raise ValueError(f"MT{mt} scalar qa must be finite")
    for mt, value in qbar.items():
        if not isinstance(value, m.Function1d):
            raise TypeError(f"MT{mt} qbar must be a model Function1d")
        _qAt(value, grid)
    # MT444's pass always computes the models jointly, so it is the same whether or not
    # their displacements are asked for, and keeps them for their own passes when they are.
    jointModels = tuple(displacementModels(Z, ed).values())
    jointTokens = (_JOINT.set(jointModels), _JOINT_STORE.set({} if displacements else None)) if jointModels else None
    produced = _PRODUCED.set(_producedPhotons(suite, evaluation, grid, sigma))
    try:
        return _heatingBody(suite, grid, sigma, A, Z, ed, qm, breakups, qa, qbar, evaluation, zaTarget,
                            report, kinematic, displacements, auxiliaryFissions, given,
                            (elastic, temperature, thnmax) if elastic is not None and temperature else None, temperature)
    finally:
        _PRODUCED.reset(produced)
        if jointTokens is not None:
            _JOINT.reset(jointTokens[0]); _JOINT_STORE.reset(jointTokens[1])


#: ``(highest Z, E_d of a neighbour in eV, energy in eV above which that E_d moves MT444 by under 1 %)``, on 23 evaluations.
_UNLISTED = ((2, 19, 4e2), (10, 69, 5.5e3), (18, 20, 2.5e3), (36, 19, 5e3), (54, 22, 1.2e4), (86, 34, 2.2e4),
             (np.inf, 44, 3.4e4))


def _thresholdNote(Z, ed, given) -> str:
    if given:
        return f"damage: E_d = {ed:g} eV, given" if ed else "damage: no threshold, as asked; no NRT displacements"
    if ed:
        return (f"damage: E_d = {ed:g} +- {DISPLACEMENT_ENERGIES[int(Z)][1]:g} eV for Z = {int(Z)} "
                "(Konobeyev et al. 2017)")
    near, above = next((near, above) for top, near, above in _UNLISTED if Z <= top)
    return (f"damage: no threshold, since Konobeyev et al. (2017) give no E_d for Z = {int(Z)}; "
            "no NRT displacements. MT444 is all the damage energy and does not compare at low energies with one that has a "
            f"threshold: in a sample of 23 evaluations of the elements without E_d, a threshold of {near} eV (the highest "
            f"of a neighbour of this one) changes it by under 1 % above {above / 1e3:g} keV, a higher one from a higher "
            "energy, and below it MT444 can be several times that with the threshold, and up to 1e5 times at some hundred eV")


#: The reactions an evaluation may state photons for on their sum, the smallest sums first.
SUM_MEMBERS = {16: tuple(range(875, 892)), 4: tuple(range(50, 92)),
               **{mt: tuple(range(first, first + 50)) for mt, first in zip(range(103, 108), range(600, 850, 50))},
               3: tuple(range(4, 200)) + tuple(range(600, 892))}


def _lumpMembers(lumps, broken) -> Dict[int, tuple]:
    """The members of each sum, smallest first; those of a break-up without a cross section are its levels."""
    found = {mt: members for mt, members in SUM_MEMBERS.items() if mt in lumps}
    return {**{mt: tuple(level for level, lr in broken.items() if lr == mt) for mt in lumps if mt not in found}, **found}


def _shareLumps(lumps, membersOf, sigma, heats, free, defect, photonEnergy):
    """Takes the photons stated on a sum out of its members that close by balance, in place.

    What the members with a direct sum do not leave to their photons (their defect) is
    those photons' first; the rest is shared as one fraction of the ``free`` energy of the others.
    """
    taken = {mt: photonEnergy[mt] > 0 for mt in heats}
    for lump, members in membersOf.items():
        here = lumps[lump] > 0
        inside = [mt for mt in heats if mt in members]
        rest, room = sigma[lump] * lumps[lump], np.zeros(len(here))
        for mt in inside:
            open_ = here & ~taken[mt]
            if mt in free:
                room += np.where(open_, sigma[mt] * free[mt], 0.0)
            else:
                rest = rest - np.where(open_, sigma[mt] * np.clip(defect.get(mt, 0.0), 0.0, None), 0.0)
        share = np.clip(np.divide(rest, room, out=np.zeros(len(here)), where=room > 0), 0.0, 1.0)
        for mt in inside:
            open_ = here & ~taken[mt]
            if mt in free:
                given = np.where(open_, share * free[mt], 0.0)
                heats[mt] = heats[mt] - given
                defect[mt] = defect[mt] + given
            taken[mt] = taken[mt] | here


def _uncovered(lumps, membersOf, sigma, defect, photonEnergy) -> Dict[int, np.ndarray]:
    """``{sum: eV-barn}`` that the photons stated on each sum do not cover of what the products of its members leave out.

    What an inner sum lacks is asked of the sums that contain it. Call it after :func:`_shareLumps`.
    """
    short: Dict[int, np.ndarray] = {}
    # MF1/458, not the products, says what a fission with its own photons gives.
    taken = {mt: (photonEnergy[mt] > 0) & (mt == 18) for mt in photonEnergy if mt not in lumps}
    for lump, members in membersOf.items():
        here = lumps[lump] > 0
        left = -sigma[lump] * lumps[lump]
        for mt in [mt for mt in taken if mt in members and mt in defect]:
            left = left + np.where(here & ~taken[mt], sigma[mt] * np.clip(defect[mt], 0.0, None), 0.0)
            taken[mt] = taken[mt] | here
        for inner in [mt for mt in short if mt in members]:
            left = left + np.where(here, short[inner], 0.0)
            short[inner] = np.where(here, 0.0, short[inner])
        short[lump] = np.where(here, np.clip(left, 0.0, None), 0.0)
    return short


def _named(mts) -> str:
    """``MT16, 51-90, 91`` for a list of MTs."""
    runs: List[List[int]] = []
    for mt in sorted(mts):
        if runs and mt == runs[-1][1] + 1:
            runs[-1][1] = mt
        else:
            runs.append([mt, mt])
    return "MT" + ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)


def _ledgerNotes(ways, reasons, photonless, lost, sigma, grid) -> List[str]:
    out = []
    momentum = [mt for mt, way in ways.items() if way == "momentum" and np.any(sigma[mt] > 0)]
    if momentum:
        out.append(f"{_named(momentum)}: the evaluation does not state the residual; its recoil is the momentum of what "
                   "is emitted, each particle leaving symmetrically from what emits it, in no given order (up to 2.2e-3 "
                   "of the heat from any order, on 56 evaluations up to 20 MeV with two to four massive particles)")
        above = [mt for mt in momentum if np.any(sigma[mt][grid > 2.0e7] > 0)]
        if above:
            out.append(f"{_named(above)}: that recoil is also used above 20 MeV, where its error was not measured")
    for why, mts in reasons.items():
        out.append(f"{_named(mts)}: {why}; the heat is the energy balance")
    if lost:
        out.append(f"{_named(lost)}: a neutron leaves and none of its distributions could be used; "
                   "all the energy of the reaction is counted as heat, which is too much")
    if photonless:
        out.append(f"{_named(photonless)}: the evaluation gives no photons, and the other products carry less than the "
                   "energy of the reaction; the rest is in MT901, not in MT301")
    return out


def _breakupQOf(mt, lr, QM, Q, zaTarget, evaluation, photons, A) -> Optional[float]:
    """:func:`breakupQ` from the yields at the energies they are given at, the same whatever the grid."""
    from kika.nuclear_data.model import zaFromPid

    from .breakup_q import breakupQ
    from .heating_ledger import momentsOf

    def given(product):
        nodes = np.unique(_yieldNodes(product))
        form = product.multiplicity.form if product.multiplicity is not None else None
        return nodes if len(nodes) or form is None else np.array([float(form.domainMax)])

    source = evaluation.findReactionByENDF_MT(mt) if evaluation is not None and lr and zaTarget else None
    if source is None:
        return None
    yields: Dict[int, float] = {}
    for product in source.outputChannel.products:
        nodes = given(product)
        if product.pid in ("n",) + _LIGHT_PARTICLES and len(nodes):
            za = zaFromPid(product.pid)
            yields[za] = yields.get(za, 0.0) + float(np.max(_tabulatedYield(product, nodes)))
    energy = 0.0
    for product, form in photons:
        nodes = given(product)
        if len(nodes):
            energy += float(np.max(_tabulatedYield(product, nodes) * momentsOf(form, Boost(nodes, A), 0.0, Q).energy))
    return breakupQ(mt, lr, QM, Q, zaTarget, yields, energy)


def _captureNote(missing, whole, sigma, kerma, grid, onSum) -> List[str]:
    """What a capture's own photons and those of MT3 leave of its energy ``whole``, where that is over 1e-3 of it."""
    left = np.where(sigma > 0, missing, 0.0)
    here = np.flatnonzero(left > 1e-3 * whole)
    if not len(here):
        return []
    share = np.divide(sigma * left, kerma, out=np.zeros(len(grid)), where=kerma > 0)
    worst = int(np.argmax(share))
    given = "the photons on MT3 do not reach the energy of the reactions that state none" if onSum else "no photons are given"
    return [f"MT102: {given}; {np.max(left) / 1e6:.3g} MeV per capture at most, between {grid[here[0]]:g} and "
            f"{grid[here[-1]]:g} eV, are in MT901 and not in MT301 (up to {share[worst]:.3g} times the MT301 there, at "
            f"{grid[worst]:g} eV), and no photon transport receives them"]


def _uncoveredNotes(short, local, grid) -> List[str]:
    out = []
    for lump, left in sorted(short.items()):
        share = np.divide(left, local, out=np.zeros(len(grid)), where=local > 0)
        here = np.flatnonzero(share > 1e-3)
        if len(here):
            worst = int(np.argmax(share))
            out.append(f"MT{lump}: its photons do not reach the energy that the products of its reactions leave "
                       f"to them, between {grid[here[0]]:g} and {grid[here[-1]]:g} eV; the rest (up to "
                       f"{share[worst]:.2g} of MT901, at {grid[worst]:g} eV) is in MT901 and not in MT301, and no photon "
                       "transport receives it")
    return out


def _closureNotes(gross, local, moved, short, charged, left, heats, lumps, sigma, defect, photonEnergy, grid) -> List[str]:
    """Where the stated products carry over 1 % of MT901 more, or less, than the reactions have, and which section does it."""
    def where(gap):
        share = np.divide(gap, local, out=np.zeros(len(grid)), where=local > 0)
        here = np.flatnonzero(share > 1e-2)
        if not len(here):
            return None
        at = int(np.argmax(share))
        return at, (f"in part of the range between {grid[here[0]]:g} and {grid[here[-1]]:g} eV (up to {share[at]:.2g} of "
                    f"MT901, at {grid[at]:g} eV, mostly ")

    out = []
    if (over := where(gross - local)) is not None:
        at, text = over
        parts = {mt: -float(sigma[mt][at] * defect[mt][at]) for mt in heats if mt in defect}
        whose = max(parts, key=parts.get, default=None)
        source = f"MT{whose}"
        if lumps and (whose is None or parts[whose] < 0.5 * (gross[at] - local[at])):
            whose = max(lumps, key=lambda mt: sigma[mt][at] * lumps[mt][at])
            source = f"the photons stated on MT{whose}"
            if whose == 3 and 102 in photonEnergy and photonEnergy[102][at] > 0:
                source += ", while MT102 states photons of its own"
        out.append(f"the evaluation gives the products more energy than the reactions have, {text}{source}); "
                   "MT901 leaves the excess out")
    lower = np.flatnonzero(local < moved * (1.0 - 1e-3))
    if len(lower):
        out.append(f"MT901 is below MT301 in part of the range between {grid[lower[0]]:g} and {grid[lower[-1]]:g} eV: the "
                   "evaluation gives the neutrons more energy than the reactions have")
    if (under := where(short)) is not None:
        at, text = under
        whose = max(left, key=lambda mt: sigma[mt][at] * left[mt][at])
        out.append(f"the evaluation gives the products less energy than the reactions have, {text}MT{whose}); the rest is "
                   "in MT901 and not in MT301, and no transport receives it")
    times = np.divide(charged, moved, out=np.zeros(len(grid)), where=moved > 0)
    worst = int(np.argmax(times)) if len(grid) else 0
    if len(grid) and times[worst] > 1e-2:
        here = np.flatnonzero(times > 1e-2)
        whose = max((mt for mt in left if _emitsCharged(mt)), key=lambda mt: sigma[mt][worst] * left[mt][worst])
        out.append(f"MT301 can be too low, in part of the range between {grid[here[0]]:g} and {grid[here[-1]]:g} eV: reactions "
                   "that emit charged particles have energy that no stated product carries, and the file does not say "
                   f"whose it is (up to {times[worst]:.2g} times MT301, at {grid[worst]:g} eV, mostly MT{whose})")
    return out


def _balanceNotes(ways, heats, sigma, photonEnergy, defect, excitable, kerma, grid) -> List[str]:
    """The heat of the reactions with charged particles of which the evaluation gives neither these nor any photon."""
    parts = {mt: np.where((sigma[mt] > 0) & (photonEnergy[mt] == 0) & (defect[mt] == 0), sigma[mt] * heats[mt], 0.0)
             for mt, way in ways.items() if way == "balance" and _emitsCharged(mt) and excitable.get(mt, True)}
    parts = {mt: part for mt, part in parts.items() if np.any(part > 0)}
    share = np.divide(sum(parts.values(), np.zeros(len(grid))), kerma, out=np.zeros(len(grid)), where=kerma > 0)
    if not np.any(share > 1e-3):
        return []
    at = int(np.argmax(share))
    return [f"{_named(parts)}: the evaluation gives neither the energy of the charged particle nor photons, so all the "
            "energy available is heat in MT301, which is at most that: what the residual nucleus keeps and emits as "
            f"photons is not known. These reactions are {share[at]:.2g} of MT301 at {grid[at]:g} eV, mostly "
            f"MT{max(parts, key=lambda mt: parts[mt][at])}, and MT301 cannot be too high by more than that because of them"]


def _darkLevelNotes(photonless, sigma, photonEnergy, defect, local, grid) -> List[str]:
    """The inelastic levels without photons in an evaluation that states those of other levels."""
    dark = [mt for mt in photonless if 51 <= mt <= 90]
    if not dark or not any(51 <= mt <= 90 and np.any(energy > 0) for mt, energy in photonEnergy.items()):
        return []
    parts = {mt: np.where(sigma[mt] > 0, sigma[mt] * defect[mt], 0.0) for mt in dark}
    share = np.divide(sum(parts.values()), local, out=np.zeros(len(grid)), where=local > 0)
    at = int(np.argmax(share))
    return [f"{_named(dark)}: levels without photons, while other levels have theirs (an isomer, a level that decays by "
            f"electrons, or an omission; the evaluation does not say which). MT901 counts their energy as released at "
            f"once: {share[at]:.2g} of it at {grid[at]:g} eV, mostly MT{max(parts, key=lambda mt: parts[mt][at])}"]


def _emitsCharged(mt) -> bool:
    from .heating_ledger import _emittedBy

    return mt != 102 and not 51 <= mt <= 91 and set(_emittedBy(mt, 0) or (0,)) != {1}


def _darkProduction(photons, moments, section) -> np.ndarray:
    """Photon energy (eV-barn) that MF13 states where the reaction has no cross section to give it."""
    produced = _PRODUCED.get()
    return sum((np.where(section > 0, 0.0, produced[id(product)][0]) * photon.energy
                for (product, _), photon in zip(photons, moments) if id(product) in produced), np.zeros(len(section)))


def _darkNotes(dark, local, grid) -> List[str]:
    out = []
    for mt, lost in sorted(dark.items()):
        here = grid[lost > 1e-6 * np.maximum(local, 0.0)]
        if len(here):
            worst = int(np.argmax(lost))
            out.append(f"MT{mt}: MF13 states photons between {here[0]:g} and {here[-1]:g} eV, where its cross section is zero; "
                       f"they are in no heat (up to {lost[worst]:.2g} eV-barn at {grid[worst]:g} eV, where MT901 is "
                       f"{local[worst]:.3g})")
    return out


def _productionNotes(suite, temperature) -> List[str]:
    """That the production of MF13 is not broadened, with the bound that the test of the 44 evaluations with MF13 checks."""
    given = {r.ENDF_MT for r in [*suite.reactions, *getattr(suite, "fissionComponents", ()), *getattr(suite, "sums", ()),
                                 *getattr(suite, "orphanProducts", ())]
             if r.outputChannel is not None and any(id(p) in _PRODUCED.get() for p in r.outputChannel.products)}
    if not given or not temperature:
        return []
    bound = ("broadening it would move MT301 by less than 2e-4, away from the energies where the "
             "evaluation starts or stops giving these photons" if temperature <= 3000.0 else
             "what broadening it would move is only known up to 3000 K")
    return [f"the photons of {', '.join(f'MT{mt}' for mt in sorted(given))} are the production that the evaluation gives (MF13), "
            f"not broadened at {temperature:g} K: {bound}"]


def _breakupNotes(found) -> List[str]:
    if not found:
        return []
    return ["QM leaves out the breakup of the residual that LR and the products state; the energy balance takes the Q of "
            "what is emitted, with the masses of AME2020: "
            + ", ".join(f"MT{mt} {stated / 1e6:.6g} -> {used / 1e6:.6g} MeV" for mt, (stated, used) in sorted(found.items()))]


def _negativeHeat(heats, sigma, grid) -> List[str]:
    low = {mt: float(np.min(np.where(np.asarray(sigma[mt]) > 0, heat, 0.0))) for mt, heat in heats.items() if mt != 2}
    below = [mt for mt, heat in low.items() if heat < -1e-6 * grid[-1]]
    if not below:
        return []
    return [f"{_named(below)}: the energies the evaluation gives leave a negative heat in part of the range "
            f"(down to {min(low.values()) / 1e6:.3g} MeV per reaction); it is kept"]


def _heatingBody(suite, grid, sigma, A, Z, ed, qm, breakups, qa, qbar, evaluation, zaTarget, report, kinematic,
                 displacements, auxiliaryFissions, edGiven, gas=None, temperature=0.0):
    """The body of :func:`_heatingOf` (its arguments checked and prepared there)."""
    from kika.nuclear_data import model as m

    from .heating_cosines import CosineCheck
    from .heating_grid import HEATING_TOLERANCE
    from .heating_ledger import labEnergy, ledgerOf, momentsOf, residualMassNumber
    boost = Boost(grid, A)
    defect: Dict[int, np.ndarray] = {}
    perReaction: Dict[int, tuple] = {}
    photonEnergy: Dict[int, np.ndarray] = {}
    kinematicUpper: Dict[int, np.ndarray] = {}
    kerma = np.zeros(len(grid))
    local = np.zeros(len(grid))
    #: The energy of every product that is stated, and of what they leave out: MT901 where none exceeds its reaction.
    gross = np.zeros(len(grid))
    damage = np.zeros(len(grid))
    damages: Dict[int, np.ndarray] = {}
    #: Per reaction: the energy left behind and, where it closes by balance, the part photons can take.
    heats: Dict[int, np.ndarray] = {}
    free: Dict[int, np.ndarray] = {}
    ways: Dict[int, str] = {}
    reasons: Dict[str, List[int]] = {}
    lost: List[int] = []
    excitable: Dict[int, bool] = {}
    broken: Dict[int, int] = {}
    breakupQs: Dict[int, tuple] = {}
    dark: Dict[int, np.ndarray] = {}
    captured = None
    cosines, gasHeat = CosineCheck(grid, _KEPT.get()), 0.0
    #: (mt, sigma, live, damage function, shared key) of every damage term.
    passes: List[tuple] = []
    notes: List[str] = ["heating by kika (energy of the products left behind, on the Monte Carlo tables)",
                        _thresholdNote(Z, ed, edGiven)]
    approximated: Dict[str, List[int]] = {}
    for mt in sorted(auxiliaryFissions):
        notes.append(f"MT{mt}: auxiliary fission Q accepted; MF1/458 retains authority for released energy, as NJOY HEATR")
    if evaluation is not None:
        _prefetchHeavy(_heavyJobs(suite, evaluation, set(sigma), A, zaTarget or 1000 * Z), _energyThreads.get())
    for reaction in suite.reactions:
        mt = reaction.ENDF_MT
        if mt is None or mt in FISSION_MTS or mt not in sigma:
            continue
        s = np.asarray(sigma[mt], dtype=float)
        # The elastic has none: some isomeric targets state the isomer's energy (ENDF/B-VIII.1 I-132m1).
        Q = 0.0 if mt == 2 else float(reaction.outputChannel.Q.value or 0.0)
        Qbal = Q if mt == 2 else float(qm.get(mt, Q))
        Qkin = qbar.get(mt, Q)
        if mt in qbar:
            Qbal = _qAt(Qkin, grid)
        elif mt in qa:
            if mt <= 100 or _statedInMF6(evaluation, mt):
                Qbal = float(qa[mt])
            else:
                notes.append(f"MT{mt}: scalar qa does not change this absorption balance, as NJOY HEATR")
        if mt in qa or mt in qbar:
            notes.append(f"MT{mt}: user auxiliary Q ({'qbar' if mt in qbar else 'qa'})")
        # HEATR disbar initialises its threshold from evaluated Q before
        # qbar is read at each energy. Auxiliary heating Q does not rewrite
        # the processed Monte Carlo neutron distribution.
        k = _Kinematics(A=A, Q=Q)
        neutrons, photons = [], []
        for product in reaction.outputChannel.products:
            if product.pid not in ("n", "photon"):
                continue
            form = _distribution(product)
            if form is None:
                continue
            (neutrons if product.pid == "n" else photons).append((product, form))
        fileSix = _statedInMF6(evaluation, mt)
        neutronMoments = [(_yield(p, grid), NEUTRON_REST_ENERGY,
                           momentsOf(f, boost, NEUTRON_REST_ENERGY, Q, unitBase=fileSix)) for p, f in neutrons]
        photonMoments = [(_yield(p, grid), 0.0, momentsOf(f, boost, 0.0, Q)) for p, f in photons]
        neutronYield = sum((y for y, _, _ in neutronMoments), np.zeros(len(grid)))
        emitted = labEnergy(neutronMoments, boost)
        gammas = sum((y * photon.energy for y, _, photon in photonMoments), np.zeros(len(grid)))
        moments = [photon for _, _, photon in photonMoments]
        dark[mt] = _darkProduction(photons, moments, s)
        QM = 0.0 if mt == 2 else float(qm.get(mt, Q))
        breakup = _breakupQOf(mt, breakups.get(mt, 0), QM, Q, zaTarget, evaluation, photons, A)
        if breakup is not None:
            breakupQs[mt], QM = (QM, breakup), breakup
            if mt not in qa and mt not in qbar:
                Qbal = QM
        deposit = grid + Qbal - emitted
        heavy = (_heavyProducts(reaction, evaluation, grid, A, Z, zaTarget or 1000 * Z, ed, notes)
                 if evaluation is not None and mt not in (2, 102) and not 51 <= mt <= 90 else None)
        if mt == 5:
            # HEATR closes no energy balance on MT5 (ebal6 = 0, heatr.f90:1446-1461):
            # it deposits what the charged particles and recoils carry.
            if heavy is None:
                notes.append("MT5: no charged particles or recoils with distributions; "
                             "its deposit is left at zero, as NJOY HEATR leaves it")
            # ``deposit`` is with the photons in, as everywhere else.
            deposit = (heavy[0] if heavy is not None else np.zeros(len(grid))) + gammas
        twoBodyCapture = photonLaw = None
        carried = deposit - gammas
        lit = gammas > 0
        if mt == 102:
            kicks = sum((y * photon.square for y, _, photon in photonMoments), np.zeros(len(grid)))
            kicks, onSum, said = _photonsOfCapture(suite, boost, Qbal, kicks, lit)
            captureDamage = functools.partial(_captureDamage, photons, grid, A, Z, ed, _qAt(Qkin, grid), lit=lit, onSum=onSum)
            carried = kineticOf(boost.P ** 2 + kicks, boost.masses - Qbal)
            notes += said
            twoBodyCapture = _twoBodyCapture(photons, evaluation, boost, A, Qbal)
            if twoBodyCapture is not None:
                carried, photonLaw = twoBodyCapture
                twoBodyCapture = carried
                notes.append("MT102: one photon given in the centre of mass; the recoil of two bodies")
        if mt == 102:
            captured = carried, grid + Qbal
            free[mt] = np.where(lit, 0.0, grid + Qbal - carried)
            defect[mt] = grid + Qbal - gammas - carried - free[mt]
        elif mt != 5:
            ledger = ledgerOf(reaction, evaluation, boost, A=A, zaTarget=zaTarget or 1000 * Z, Q=Q, Qbal=QM,
                              neutrons=neutronMoments, photons=photonMoments, lr=breakups.get(mt, 0))
            defect[mt], ways[mt] = ledger.defect, ledger.way
            if not neutrons and m.impliedMultiplicity(mt, "n") and np.any(s > 0):
                lost.append(mt)
            notes += ledger.notes
            lr = breakups.get(mt, 0)
            left = residualMassNumber(mt, lr, zaTarget or 1000 * Z + round(A * 1.00866))
            excitable[mt] = left is None or left > 5  # no lighter nucleus has a bound excited state
            carried = ledger.deposit + (Qbal - QM)
            source = evaluation.findReactionByENDF_MT(mt) if evaluation is not None else None
            if ledger.way == "two-body" and neutrons and source is not None:
                stated = next((p.distribution.forms.get("eval") for p in source.outputChannel.products
                               if p.pid == "n" and p.distribution is not None), None)
                cosines.add(mt, np.asarray(s), boost.partner(Q, NEUTRON_REST_ENERGY)[1],
                            getattr(stated, "angular", None), getattr(neutrons[0][1], "angular", None))
            if ledger.free is not None:
                free[mt] = np.where(gammas > 0, 0.0, ledger.free)
                if lr:
                    broken[mt] = lr
            if ledger.way == "balance":
                reasons.setdefault(ledger.why, []).append(mt)
            if mt == 2 and gas is not None and neutrons:
                atRest = carried
                carried = _elasticHeat(grid, carried, neutrons[0][1], A, *gas)
                notes.append(f"MT2: heat on a free gas at {gas[1]:g} K with the 0 K cross section"
                             + (f", at rest above {gas[2]:g} eV" if gas[2] is not None and np.isfinite(gas[2]) else "")
                             + "; negative where the gas gives energy to the neutron")
                gasHeat = s * (carried - atRest)
        live = s > 0
        heats[mt] = carried + (free[mt] if mt == 102 else 0.0)
        # damage: MT444 now, and again under each displacement model below
        def reactionDamage(mt=mt, Q=Q, Qkin=Qkin, neutrons=neutrons, photons=photons,
                           photonLaw=photonLaw, heavy=heavy,
                           reaction=reaction):
            if mt == 2 or (51 <= mt <= 90 and neutrons):
                return _twoBodyDamage(neutrons[0][1], grid, A, Q, Z, ed, elastic=(mt == 2)) if neutrons \
                    else np.zeros(len(grid))
            if mt == 102:
                if photonLaw is not None:
                    return _yield(photons[0][0], grid) * _recoilDamage(photonLaw, grid, _Kinematics(A, Q, 0.0),
                                                                       Z, A + 1.0, Z, A, ed)
                return captureDamage()
            if heavy is not None:
                if _DISPLACEMENTS.get() is None:
                    return heavy[1]
                again = _heavyProducts(reaction, evaluation, grid, A, Z, zaTarget or 1000 * Z, ed, [], damageOnly=True)
                return again[1] if again is not None else np.zeros(len(grid))
            if neutrons:
                return _neutronResidualDamage(mt, neutrons, grid, A, Z, ed, Q,
                                              notes if _DISPLACEMENTS.get() is None else None)
            if _levelParticle(mt) is not None:
                return _levelDamage(mt, grid, A, Z, ed, Q)
            if mt > 102:
                return _absorptionDamage(mt, grid, A, Z, ed, _qAt(Qkin, grid))
            return np.zeros(len(grid))
        if mt > 102 and heavy is None and not neutrons and _levelParticle(mt) is None:
            approximated.setdefault("absorption", []).append(mt)
        d = reactionDamage()
        passes.append((mt, s, live, reactionDamage, None))
        damage += np.where(live, s * d, 0.0)
        damages[mt] = d
        photonEnergy[mt] = gammas
        if kinematic:
            fields = getattr(getattr(reaction, "provenance", None), "headerFields", None) or {}
            mf6 = _statedInMF6(evaluation, mt) or bool(fields.get("mf6"))
            lr = breakups.get(mt, 0)
            upper = _kinematicUpperOf(mt, grid, A, _qAt(Qkin, grid), Qbal, emitted,
                neutronYield, carried, deposit, heavy, mf6, lr, twoBodyCapture, photons, lit)
            if upper is None and mf6 and len(neutrons)==1:
                upper = _generatedMF6Recoil(evaluation,mt,neutrons[0][1],grid,k)
                if upper is not None:
                    notes.append(f"MT{mt}: MT443 uses NJOY HEATR's generated one-particle MF6 recoil approximation")
            if upper is not None:
                kinematicUpper[mt] = upper
    # Fission's damage: HEATR's conbar gives a fission the recoil of one
    # emission from its prompt-neutron spectrum (tabdam, one neutron, not ν̄;
    # the fragments are not followed): U-235 at thermal, ~6.9 keV per fission.
    # MT444 keeps it -- unlike the KERMA, whose fission part comes from MF1/458.
    chances = [r for r in getattr(suite, "fissionComponents", ()) if r.ENDF_MT in FISSION_MTS]
    if not chances:
        chances = [r for r in suite.reactions if r.ENDF_MT in FISSION_MTS and r.ENDF_MT != 18]
    fissions = chances or [r for r in suite.reactions if r.ENDF_MT == 18]
    aggregate = next((r for r in getattr(suite, "sums", ()) if r.ENDF_MT == 18), None)
    commonPrompt = (next(((p, _distribution(p)) for p in aggregate.outputChannel.products
                         if p.pid == "n" and _distribution(p) is not None), None)
                    if aggregate is not None else None)
    fissionDamage = {}
    for reaction in fissions:
        mt = reaction.ENDF_MT
        if mt not in sigma:
            continue
        prompt = next(((p, _distribution(p)) for p in reaction.outputChannel.products
                       if p.pid == "n" and _distribution(p) is not None), None)
        if prompt is None and commonPrompt is not None:
            prompt = commonPrompt
            notes.append(f"MT{mt}: fission damage uses the common MT18 prompt spectrum")
        if prompt is None:
            continue
        approximated.setdefault("fission", []).append(mt)
        s = np.asarray(sigma[mt], dtype=float)
        key = id(prompt[1])
        if key not in fissionDamage:
            fissionDamage[key] = _emissionDamage(prompt[1], grid, A, Z, ed)
        d = fissionDamage[key]
        passes.append((mt, s, s > 0, lambda form=prompt[1]: _emissionDamage(form, grid, A, Z, ed), key))
        damage += np.where(s > 0, s * d, 0.0)
        perReaction[mt] = (np.zeros(len(grid)), np.zeros(len(grid)), d)
    notes += [f"damage of {', '.join(f'MT{mt}' for mt in mts)}, as NJOY HEATR: {HEATR_APPROXIMATIONS[kind]}"
              for kind, mts in approximated.items()]
    # Photons stated on a sum (MF13 on MT3, MT4, 103-107), or on a reaction without a
    # cross section, whose own is that of the photons. A summed MT18's are fission's
    # (fissionPhotonEnergy).
    lumps: Dict[int, np.ndarray] = {}
    crossOf = {mt: np.asarray(sigma[mt], dtype=float) for mt in heats}
    orphans = list(getattr(suite, "orphanProducts", None) or ())
    for reaction in [*getattr(suite, "sums", ()), *orphans]:
        mt = reaction.ENDF_MT
        if mt is None or mt in FISSION_MTS:
            continue
        photons = [(p, _distribution(p)) for p in reaction.outputChannel.products
                   if p.pid == "photon"]
        photons = [(p, f) for p, f in photons if f is not None]
        if not photons:
            continue
        s = _sectionOn(suite, evaluation, reaction, grid, sigma)
        crossOf[mt] = s
        moments = [momentsOf(form, boost, 0.0, 0.0) for _, form in photons]
        gammas = sum(_yield(product, grid) * photon.energy for (product, _), photon in zip(photons, moments))
        dark[mt] = _darkProduction(photons, moments, s)
        gross += np.where(s > 0, s * gammas, 0.0)
        photonEnergy[mt] = lumps[mt] = gammas
        defect[mt] = -gammas
        notes.append(f"MT{mt}: {len(photons)} photons stated on the sum")
    membersOf = _lumpMembers(lumps, broken)
    release, fissionKerma, fissionLocal = fissionRelease(suite), None, None
    sigmaF = _fissionCross(sigma, grid)
    withoutHeat = None
    if release is None and sigmaF is not None and np.any(sigmaF > 0):
        withoutHeat = float(grid[max(int(np.argmax(sigmaF > 0)) - 1, 0)])
        notes.append(f"fission from {withoutHeat:g} eV without MF1/458: its heat is not known, and "
                     + ("MT301 and MT901 are not given" if withoutHeat < 2.0e7 else
                        "it is missing from MT301 and MT901 there"))
    if release is None or sigmaF is None:
        _shareLumps(lumps, membersOf, crossOf, heats, free, defect, photonEnergy)
        uncovered = _uncovered(lumps, membersOf, crossOf, defect, photonEnergy)
    else:
        from .fission_energy import evaluate

        fragments, prompt = evaluate(release.promptProductKE, grid), evaluate(release.promptGammaEnergy, grid)
        stated = _statedFissionPhotons(suite, grid, sigma, sigmaF, A)
        defect[18] = prompt - stated
        _shareLumps(lumps, membersOf, {**crossOf, 18: sigmaF}, joined := {18: fragments, **heats}, free, defect,
                    {**photonEnergy, 18: stated})
        heats.update((mt, joined[mt]) for mt in heats)
        uncovered = _uncovered(lumps, membersOf, {**crossOf, 18: sigmaF}, defect, {**photonEnergy, 18: stated})
        inSum = (stated == 0) & (lumps.get(3, np.zeros(len(grid))) > 0)
        fissionKerma = np.where(sigmaF > 0, sigmaF * fragments, 0.0)
        fissionLocal = fissionKerma + np.where(sigmaF > 0, sigmaF * prompt, 0.0)
    unlit, missing = {}, np.zeros(len(grid))
    if captured is not None:
        missing, heats[102] = heats[102] - captured[0], captured[0]
        defect[102] = defect[102] + missing
    if fissionLocal is not None:
        gross += np.where((sigmaF > 0) & ~inSum, sigmaF * (fragments + prompt), 0.0) + np.where(inSum, fissionKerma, 0.0)
    left, short, charged = {}, np.zeros(len(grid)), np.zeros(len(grid))
    for mt in heats:
        if mt in (2, 5):
            continue
        alone = np.ones(len(grid), dtype=bool)
        for lump, members in membersOf.items():
            if mt in members:
                alone &= lumps[lump] == 0
        dim = photonEnergy[mt] == 0
        left[mt] = np.where(alone, np.clip(defect.get(mt, 0.0), 0.0, None), 0.0)
        if mt == 102:
            left[mt] = np.where(dim, missing, left[mt])
        else:
            unlit[mt] = alone & dim
    photonless = tuple(mt for mt in unlit if np.all(unlit[mt]) and excitable.get(mt, True) and np.any(
        (np.asarray(sigma[mt]) > 0) & (np.abs(defect[mt]) > 1e-3 * grid)))
    for mt, carried in heats.items():
        s = np.asarray(sigma[mt], dtype=float)
        everything = carried + photonEnergy[mt] + defect.get(mt, 0.0)
        kerma += np.where(s > 0, s * carried, 0.0)
        local += np.where(s > 0, s * everything, 0.0)
        gross += np.where(s > 0, s * (carried + photonEnergy[mt] + left.get(mt, 0.0)), 0.0)
        if mt in left:
            short += np.where((s > 0) & ((mt != 102) | (photonEnergy[mt] > 0)), s * left[mt], 0.0)
            if _emitsCharged(mt):
                charged += np.where(s > 0, s * left[mt], 0.0)
        perReaction[mt] = (carried, everything, damages[mt])
    for lump, members in membersOf.items():
        if not any(mt in members or breakups.get(mt) == lump for mt in heats) and (sigmaF is None or 18 not in members):
            perReaction[lump] = (np.zeros(len(grid)), lumps[lump], np.zeros(len(grid)))
            local += np.where(crossOf[lump] > 0, crossOf[lump] * lumps[lump], 0.0)
    gross += sum(uncovered.values(), np.zeros(len(grid)))
    whole = local + (0.0 if fissionLocal is None else fissionLocal)
    notes += (_uncoveredNotes(uncovered, whole, grid) + _productionNotes(suite, temperature)
              + _darkNotes(dark, whole, grid))
    notes += _ledgerNotes(ways, reasons, photonless, lost, {mt: np.asarray(sigma[mt]) for mt in ways}, grid)
    if captured is not None:
        notes += _captureNote(missing, captured[1], np.asarray(sigma[102]),
                              kerma + (0.0 if fissionKerma is None else fissionKerma), grid, 3 in lumps)
    notes += _breakupNotes(breakupQs) + _negativeHeat(heats, sigma, grid)
    notes += _darkLevelNotes(photonless, {mt: np.asarray(sigma[mt], dtype=float) for mt in photonless}, photonEnergy,
                             defect, whole, grid)
    notes += _balanceNotes(ways, heats, {mt: np.asarray(sigma[mt], dtype=float) for mt in ways}, photonEnergy, defect,
                           excitable, kerma + (0.0 if fissionKerma is None else fissionKerma), grid)
    if withoutHeat is None:
        notes += _closureNotes(gross, whole, kerma + (0.0 if fissionKerma is None else fissionKerma), short,
                               charged, left, heats, lumps, crossOf, defect, photonEnergy, grid)
    notes += cosines.notes(kerma - gasHeat + (0.0 if fissionKerma is None else fissionKerma), HEATING_TOLERANCE)
    if fissionKerma is not None:
        ways[18] = "release"
        notes.append("fission: MT301 has the kinetic energy of the fragments (EFR of MF1/458) and MT901 adds the prompt "
                     "photons (EGP); the delayed betas and photons (EB, EGD) are in neither")
    # Displacements: the same damage terms, with each model's N_d(T_d) for each
    # recoil in place of T_d (NRT always; arc-dpa where Nordlund's constants exist).
    wanted = displacements
    displacements: Dict[str, np.ndarray] = {}
    displacementsPerReaction: Dict[str, Dict[int, np.ndarray]] = {}
    models = displacementModels(Z, ed) if wanted else {}

    def displacementPass(model):
        _DISPLACEMENTS.set(model)
        total, per, shared = np.zeros(len(grid)), {}, {}
        for mt, s, live, function, key in passes:
            if key is None:
                n = function()
            else:
                if key not in shared:
                    shared[key] = function()
                n = shared[key]
            per[mt] = n
            total += np.where(live, s * n, 0.0)
        return total, per

    # One pass per model, in a copy of this context (the energy threads already
    # share the work; side-by-side passes measured no faster).
    for name, model in models.items():
        total, per = contextvars.copy_context().run(displacementPass, model)
        displacements[name], displacementsPerReaction[name] = total, per
    if models:
        notes.append("displacements: " + "; ".join(
            f"{name} with E_d = {m_.ed:g} eV" + (f", b = {m_.b:g}, c = {m_.c:g} (Nordlund et al. 2018)"
                                                 if m_.mode == 2 else "") for name, m_ in models.items()))
    if wanted and int(Z) not in ARC_DPA:
        notes.append(f"no arc-dpa: Nordlund et al. 2018 give its constants for Fe, Ni, Cu, Pd, Pt "
                     f"and W only, not Z = {int(Z)}")
    if report is not None:
        for note in notes:
            report.warn(note)
    return HeatingResult(grid=grid, kerma=kerma, kermaLocal=local, damage=damage, notes=notes,
                         perReaction=perReaction, photonEnergy=photonEnergy, kinematicUpper=kinematicUpper,
                         photonCross={mt: crossOf[mt] for mt in lumps},
                         fissionKerma=fissionKerma, fissionKermaLocal=fissionLocal,
                         fissionWithoutHeat=withoutHeat,
                         displacements=displacements, displacementsPerReaction=displacementsPerReaction,
                         defect=defect, ways=ways, photonless=photonless, uncovered=uncovered, ed=ed or None)
