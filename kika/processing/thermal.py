"""Thermal incoherent inelastic scattering tables from S(alpha, beta).

The tables of the ``incoherent_inelastic`` group of an OpenMC
thermal file: from the model's ``IncoherentInelastic``
law at one temperature, the inelastic cross section on THERMR's incident
grid, refined, and, at each incident energy, the outgoing-energy table with its pdf and
cdf and 32 to 256 equiprobable cosines at each outgoing energy -- the "continuous"
representation (ACER ``iwt = 2``) the official libraries carry. The method is
documented in the manual (``methods/processing/thermal-scattering-tables``).

- **THERMR** (``thermr.f90`` ``calcem``/``sigl``/``sig``/``terpq``) runs in C
  (``kika/processing/_thermal_native.c``, derived from NJOY2016: see ``NOTICE``),
  step by step for S(alpha, beta): the quadratic interpolation of ln S, the
  liquid (diffusion) branch, the short-collision-time tail, the adaptive
  outgoing-energy and cosine grids. The outgoing energies are not rounded, and no panel of them
  is left whole because its area is small. Below the first alpha a crystal is read with its
  Debye-Waller integral; that reading is not THERMR's. Where THERMR
  stops with "no legal solution" for a cosine bin, the kernel takes the panel end.
- **ACER** (``aceth.f90`` ``acesix``, ``iwt = 2``) is the merge of every
  interval whose accumulated area is below 1e-6 into the next, except that both
  sides of a step of the density stay, and the
  normalisation to pdf and cdf; the cosines of the first and last outgoing
  points are copied from their neighbours.
- **OpenMC** (``thermal.py`` ``from_ace``): cosines sorted, and a 0 eV point with
  isotropic cosines when the cdf does not start at zero.

**Incident grid.** THERMR's fixed 118 energies (``EGRID``) are kept up to the upper energy
of the law, which is itself the last node (THERMR stops at the one of the 118 before it), and a
node is added half way between two of them wherever a transport code would misread the table that belongs
there: sigma lin-lin, or the spectrum of either neighbour moved with the incident energy as OpenMC moves
it (``_misses``). The free gas gets the same rule.

The cross section is THERMR's integral at each incident energy. THERMR also
writes it, Lagrange-interpolated, on the principal nuclide's PENDF grid, and
ACER reads it back from there; that round trip is not repeated here.

**Free gas** (THERMR ``iinc = 1``, :func:`freeGasTables`): adaptive calcem integration
and a consistent PDF/CDF on the closed-form free-gas S(alpha, beta) of a nucleus of mass ratio
``awr``, normalised to a free cross section of 1 b, over THERMR's fixed
45-point beta grid. As THERMR does, the cross section is not the kernel's
integral but the nuclide's elastic cross section at the temperature (BROADR's
MT2, which THERMR copies to the inelastic MT), read lin-lin at the incident
energies as ACER reads it. It is checked against a reference that is independent
of this code.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from kika.algebra import cumulative_integral, evaluate, interval_integrals

__all__ = ["ThermalInelasticOptions", "EGRID", "FREE_GAS_BETA", "inelasticTables",
           "freeGasTables", "thermalInputs", "freeGasInputs"]

#: THERMR's incident-energy grid (``thermr.f90:1587-1608``), eV.
EGRID = np.array([
    1.e-5, 1.78e-5, 2.5e-5, 3.5e-5, 5.0e-5, 7.0e-5, 1.e-4, 1.26e-4, 1.6e-4, 2.0e-4, .000253,
    .000297, .000350, .00042, .000506, .000615, .00075, .00087, .001012, .00123, .0015, .0018,
    .00203, .002277, .0026, .003, .0035, .004048, .0045, .005, .0056, .006325, .0072, .0081,
    .009108, .01, .01063, .0115, .012397, .0133, .01417, .015, .016192, .0182, .0199, .020493,
    .0215, .0228, .0253, .028, .030613, .0338, .0365, .0395, .042757, .0465, .050, .056925,
    .0625, .069, .075, .081972, .09, .096, .1035, .111573, .120, .128, .1355, .145728, .160,
    .172, .184437, .20, .2277, .2510392, .2705304, .2907501, .3011332, .3206421, .3576813,
    .39, .4170351, .45, .5032575, .56, .625, .70, .78, .86, .95, 1.05, 1.16, 1.28, 1.42, 1.55,
    1.70, 1.855, 2.02, 2.18, 2.36, 2.59, 2.855, 3.12, 3.42, 3.75, 4.07, 4.46, 4.90, 5.35,
    5.85, 6.40, 7.00, 7.65, 8.40, 9.15, 9.85, 10.00])

#: THERMR's fixed beta grid for the free gas (``thermr.f90:1863-1907``): the
#: outgoing-energy panels start at E +- beta kT, then refine adaptively.
FREE_GAS_BETA = np.array([
    0.0, 0.1, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0,
    65.0, 70.0, 75.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0, 200.0, 250.0, 300.0, 350.0,
    400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1250.0, 1500.0, 1750.0, 2000.0, 2250.0,
    2500.0, 2750.0, 3000.0, 3500.0])

#: NJOY's Boltzmann constant (``phys.f90``) and THERMR's kT0.
BOLTZMANN_EV = 8.617333262e-5
KT0 = 0.0253
#: ln S at or under this is S = 0 (THERMR's ``sabflg``).
SABFLG = -225.0
#: Share of the cross section that the values an S = 0 may stand for can add.
ZERO_BOUND = 1e-4


@dataclass(frozen=True)
class ThermalInelasticOptions:
    """THERMR's ``tol`` and ``iinc`` as OpenMC's ``make_ace_thermal`` passes them.

    ``iinc`` is THERMR's inelastic option: 2 the evaluation's S(alpha, beta),
    1 the free gas of the principal nuclide (:func:`freeGasTables`; there is
    no scattering law to read, so the input is the nuclide's neutron tape).

    Attributes
    ----------
    tol : float
        Relative tolerance of the adaptive outgoing-energy and cosine grids, a
        fraction. Default 0.001.
    iinc : int
        2 reads the evaluation's S(alpha, beta) (:func:`inelasticTables`); 1 is the
        free gas (:func:`freeGasTables`). Each function refuses the other value.
    emax : float or None
        Not used by :func:`freeGasTables`, which takes its own ``emax``.
        :func:`inelasticTables` refuses any value but None: the S(alpha, beta)
        path takes the evaluation's upper energy.
    capacity : int
        Most outgoing points one incident energy may have. Default 50000.
    workers : int or None
        Threads for the incident energies, which are independent (the tables do
        not depend on it). None is ``KIKA_WORKERS`` when set, else the number of
        cores, at most 8; 1 uses this thread only.
    """

    tol: float = 0.001
    iinc: int = 2
    #: Reserved; must be ``None``. :func:`inelasticTables` refuses any other value
    #: (the S(alpha, beta) path takes the evaluation's B(4)), and
    #: :func:`freeGasTables` takes its upper energy from its own ``emax`` argument.
    emax: Optional[float] = None
    #: Outgoing points one incident energy may have.
    capacity: int = 50000
    #: Threads for the incident energies (``calcem`` releases the GIL; each
    #: energy is independent, so the tables do not depend on it). ``None``:
    #: up to 8, bounded by the machine.
    workers: Optional[int] = None


@dataclass
class _Inputs:
    alpha: np.ndarray
    beta: np.ndarray
    sab: np.ndarray          # ln S, alpha fastest: sab[ib*na + ia]
    az: float
    sb: float
    sb2: float
    az2: float
    teff: float
    teff2: float
    lat: int
    lasym: int
    cliq: float
    emax: float
    tev: float
    iinc: int = 2
    zeros: Optional["_Zeros"] = None
    lam: float = 0.0         # of 1 - exp(-lam alpha), the integral of a crystal's S over beta; 0 without a Debye-Waller factor


@dataclass
class _Zeros:
    """What each S = 0 of the table was read as; *cut* are the positive values under ln S = SABFLG, among them."""
    values: int
    shortTime: int
    cut: int


def _native():
    from kika._native import FIX
    try:
        from . import _thermal_native
    except ModuleNotFoundError as exc:
        if exc.name != __package__ + "._thermal_native":
            raise
        raise ImportError("kika's compiled thermal-scattering extension is missing, and "
                          "thermal processing has no Python version. " + FIX) from exc
    if getattr(_thermal_native, "API_VERSION", 0) != 6:
        raise ImportError("kika's compiled thermal-scattering extension is out of date. " + FIX)
    return _thermal_native


def _valueAt(function, x: float) -> float:
    return float(np.asarray(function.evaluate([x]), dtype=float)[0])


def _massRatio(atom) -> float:
    from kika._constants import NEUTRON_MASS_AMU

    return float(atom.mass.convertedTo("amu").value) / NEUTRON_MASS_AMU


def _logS(S, beta, emax: float, lasym: int):
    """``(ln S, counts of the zeros)``; ``beta`` and the top energy ``emax`` in units of kT.

    A zero stands for some S no larger than the smallest value s of the table. Where the
    energy lost, |beta| kT, has ``emax * exp(|beta|/2) * s <= ZERO_BOUND`` it cannot matter
    and reads as s. Beyond, it can, and it stays at SABFLG, where the kernel takes the
    short-collision-time law.
    """
    live = S > np.exp(SABFLG)
    if not live.any():
        raise ValueError("S(alpha, beta) has no value above zero at this temperature")
    lnS = np.full(S.shape, SABFLG)
    lnS[live] = np.log(S[live])
    smallest = float(lnS[live].min())
    lost = np.maximum(-beta, 0.0) if lasym else np.abs(beta)
    value = ~live & (lost <= 2 * (np.log(ZERO_BOUND / emax) - smallest))[:, None]
    lnS[value] = smallest
    return lnS, _Zeros(int(value.sum()), int((~live & ~value).sum()), int(((S > 0) & ~live).sum()))


def thermalInputs(law, temperature: float, awr: Optional[float] = None, debyeWaller: Optional[float] = None) -> _Inputs:
    """THERMR's inputs at one tabulated temperature (``calcem``, ``thermr.f90:1655-1964``).

    ``awr`` overrides the principal atom's mass ratio (ENDF B(3), exactly as the
    tape states it; the model keeps it as a mass in amu).

    Parameters
    ----------
    law
        A model ``IncoherentInelastic`` whose principal atom has a tabulated
        S(alpha, beta, T) kernel (``Gridded3d``). Other atoms may be
        short-collision-time approximations (at most one).
    temperature
        Temperature in K. It must match a tabulated temperature within 0.2 %;
        there is no interpolation in temperature.
    awr
        Mass ratio of the principal atom. None takes it from the law's mass.
    debyeWaller
        W'(T) of the evaluation's incoherent elastic law, in 1/eV
        (:meth:`~kika.nuclear_data.model.IncoherentElastic.debyeWaller`). With it, S below the
        first alpha is its row there times (1 - exp(-lam alpha)) / (1 - exp(-lam alpha_1)); None
        reads it as THERMR does, liquids included.

    Returns
    -------
    _Inputs
        The inputs of the calculation, with attributes ``alpha`` and ``beta``
        (grids), ``sab`` (ln S as a flat array, beta-major with alpha fastest,
        -225 where S = 0 is left to the short-collision-time law), ``az`` (mass
        ratio), ``sb`` (bound cross section of the principal atom in b), ``az2``, ``sb2`` and ``teff2`` (the secondary atom,
        zero if none), ``teff`` (effective kT in eV), ``tev`` (kT in eV), ``emax``
        (upper incident energy of the law, in eV), ``lat``, ``lasym`` and ``cliq``
        (THERMR's flags and liquid-branch constant, 0 with *debyeWaller*), ``iinc`` (2), ``zeros``
        (how many S = 0 were read as a value and how many were not) and ``lam``.

    Raises
    ------
    ValueError
        If the principal atom's kernel is not a tabulated S(alpha, beta, T), the
        temperature is not tabulated or has no S above zero, or there is more than
        one secondary short-collision-time atom, or *debyeWaller* is not positive.
    """
    from kika.nuclear_data import model as m

    if debyeWaller is not None and not debyeWaller > 0:
        raise ValueError(f"the Debye-Waller factor W'(T) is positive, got {debyeWaller}")

    atom = law.principal
    kernel = atom.selfScatteringKernel.kernel
    if not isinstance(kernel, m.Gridded3d):
        raise ValueError(f"the principal atom's kernel is a {type(kernel).__name__}, not a "
                         f"tabulated S(alpha, beta, T)")
    temperatures = np.asarray(kernel.grids[0].values, dtype=float)
    beta = np.asarray(kernel.grids[1].values, dtype=float)
    alpha = np.asarray(kernel.grids[2].values, dtype=float)
    nearest = np.abs(temperatures - temperature).argmin()
    if abs(temperatures[nearest] - temperature) > temperature / 500.0:
        raise ValueError(f"S(alpha, beta) is not tabulated at {temperature} K (THERMR does not "
                         f"interpolate in temperature); it is at {temperatures.tolist()}")
    values = np.asarray(kernel.values, dtype=float).reshape(len(temperatures), len(beta), len(alpha))
    S = values[nearest]
    lasym = 0 if atom.selfScatteringKernel.symmetric in (None, True) else 1
    lat = 1 if law.calculatedAtThermal else 0
    tev, emax = float(temperature) * BOLTZMANN_EV, float(atom.e_max.convertedTo("eV").value)
    lnS, zeros = _logS(S, beta * (KT0 / tev if lat else 1.0), emax / tev, lasym)
    sab = np.ascontiguousarray(lnS, dtype=float).ravel()       # [ib, ia], alpha fastest
    az = float(awr) if awr is not None else _massRatio(atom)
    sb = float(atom.boundAtomCrossSection.convertedTo("b").value)
    teff = _valueAt(atom.T_effective, temperature) * BOLTZMANN_EV if atom.T_effective is not None \
        else temperature * BOLTZMANN_EV
    sb2 = az2 = 0.0
    teff2 = 0.0
    for other in law.scatteringAtoms:
        if other is atom:
            continue
        if isinstance(other.selfScatteringKernel.kernel, m.SCTApproximation):
            if sb2:
                raise ValueError("THERMR allows two SCT atoms at most")
            az2 = _massRatio(other)
            sb2 = float(other.boundAtomCrossSection.convertedTo("b").value) \
                * max(int(other.numberPerMolecule), 1) / max(int(atom.numberPerMolecule), 1)
            teff2 = (_valueAt(other.T_effective, temperature) * BOLTZMANN_EV
                     if other.T_effective is not None else temperature * BOLTZMANN_EV)
    na = len(alpha)
    cliq = 0.0
    lam = az * (KT0 if lat else tev) * debyeWaller if debyeWaller is not None else 0.0
    if lam == 0 and lnS[0, 0] > lnS[0, 1]:
        cliq = (lnS[0, 0] - lnS[1, 0]) * alpha[0] / beta[1] ** 2
    return _Inputs(alpha=alpha, beta=beta, sab=sab, az=az, sb=sb, sb2=sb2, az2=az2, teff=teff,
                   teff2=teff2, lat=lat, lasym=lasym, cliq=cliq,
                   emax=emax, tev=tev, zeros=zeros, lam=lam)


def freeGasInputs(awr: float, temperature: float, emax: float) -> _Inputs:
    """THERMR's inputs for the free gas (``calcem`` label 200, ``thermr.f90:1858-1910``).

    ``awr`` is the nuclide's mass ratio as its tape states it (THERMR reads it
    from the PENDF); the bound cross section is ``((awr+1)/awr)**2``, a free
    one of 1 b; no alpha table, ``lat = lasym = 0``. Above 3000 K THERMR
    rescales the incident grid (``break``); that is not ported, so it is refused.

    Parameters
    ----------
    awr
        Mass ratio of the nuclide, positive.
    temperature
        Temperature in K, above 0 and at most 3000.
    emax
        Upper incident energy in eV, positive.

    Returns
    -------
    _Inputs
        The inputs as for :func:`thermalInputs`, with ``iinc`` 1, the fixed beta
        grid, ``sb = ((awr + 1) / awr) ** 2`` and ``tev = teff`` in eV.

    Raises
    ------
    ValueError
        If *awr* is not positive, *temperature* is outside (0, 3000] K or *emax* is
        not positive.
    """
    if not awr > 0:
        raise ValueError(f"the free gas needs a mass ratio > 0, got {awr}")
    if not 0 < temperature <= 3000.0:
        raise ValueError(f"free gas at {temperature} K: kelvin in (0, 3000]; above 3000 K THERMR "
                         f"rescales its incident grid, which kika does not port")
    if not emax > 0:
        raise ValueError(f"emax is an energy in eV > 0, got {emax}")
    az = float(awr)
    # calcem dimensions an alpha table it never reads for iinc=1; three nodes
    # satisfy the kernel's size check.
    alpha = np.array([1.0, 2.0, 3.0])
    beta = FREE_GAS_BETA.copy()
    sab = np.full(len(alpha) * len(beta), SABFLG)
    tev = float(temperature) * BOLTZMANN_EV
    return _Inputs(alpha=alpha, beta=beta, sab=sab, az=az, sb=((az + 1) / az) ** 2, sb2=0.0,
                   az2=0.0, teff=tev, teff2=0.0, lat=0, lasym=0, cliq=0.0, emax=float(emax),
                   tev=tev, iinc=1)


def _calcem(inputs: _Inputs, enow: float, options: ThermalInelasticOptions, cosines: int):
    nl = cosines + 1
    xs = np.zeros(options.capacity)
    ys = np.zeros(options.capacity * (nl + 2))
    n, xsi = _native().calcem(
        enow, inputs.tev, KT0, inputs.az, inputs.sb, inputs.sb2, inputs.az2, inputs.teff,
        inputs.teff2, inputs.cliq, inputs.lat, inputs.lasym, nl, options.tol,
        len(inputs.alpha), len(inputs.beta), options.capacity,
        inputs.alpha, inputs.beta, inputs.sab, xs, ys, inputs.iinc, inputs.lam)
    return xs[:n].copy(), ys[:n * (nl + 2)].reshape(n, nl + 2).copy(), xsi


def _aceTables(x, y, xsi, nang):
    """THERMR's ``tpend`` then ACER's ``acesix`` with ``iwt = 2`` on one incident energy:
    ``(E', pdf, cdf, cosines)``, from :func:`_calcem`'s ``(x, y, xsi)``.

    ``tpend`` writes the density as σ(E→E')/σ(E) to 7 figures (6 below 1e-9) -- so ACER's
    1e-6 merge threshold is on a unit area, not in barns -- and it and the cosines through NJOY's
    11-column ENDF writer (``endf.f90`` ``a11``). ACER then merges the intervals under the
    threshold and takes each point's cosines from the first THERMR point at or above it
    (``aceth.f90``:432-443). Two things are not theirs: the outgoing energies are not rounded, and
    where the merged points are a step of the density the one before it stays. The native kernel does both without the GIL; the Python loop it
    reproduces bit for bit is kept in ``tests/test_thermal.py``.
    """
    y = np.ascontiguousarray(y, dtype=float)
    bx, by, bf, bc = _native().ace_energy(np.ascontiguousarray(x, dtype=float), y.reshape(-1),
                                          float(xsi), int(nang))
    ex, density, area = (np.frombuffer(b).copy() for b in (bx, by, bf))
    cos = np.frombuffer(bc).reshape(-1, nang).copy()
    area = np.cumsum(area)
    total = area[-1] if len(area) else 0.0
    return ex, density / total, area / total, cos


def _linlin(table, x: float) -> float:
    E, sigma = table
    if not E[0] <= x <= E[-1]:
        raise ValueError(f"the elastic cross section does not reach {x} eV "
                         f"(it spans {E[0]}-{E[-1]} eV)")
    return float(evaluate(E, sigma, 2, x))


def _discreteTables(cos, ex):
    """One table of equiprobable lines per row of ``cos`` at its ``ex``, sharing one read-only pdf and cdf."""
    from kika.nuclear_data import model as m

    values = np.sort(np.asarray(cos, dtype=float), axis=1)
    n = values.shape[1]
    pdf, cdf = np.full(n, 1.0 / n), np.arange(1, n + 1) / n
    pdf.setflags(write=False)
    cdf.setflags(write=False)
    return [m.Xs_pdf_cdf1d(xs=row, pdf=pdf, cdf=cdf, interpolation=m.Interpolation.flat,
                           numberOfDiscrete=n, outerDomainValue=float(outer))
            for row, outer in zip(values, ex)]


def inelasticTables(law, temperature: float, *, nmix: int = 1, awr: Optional[float] = None, debyeWaller: Optional[float] = None,
                    options: ThermalInelasticOptions = ThermalInelasticOptions(), report=None):
    """``(cross section, EnergyAngularMC, energy_max)`` at ``temperature`` (K).

    The cross section is per molecule as OpenMC stores it (THERMR's per
    principal atom, divided by ``nmix`` as ACER divides it).

    Parameters
    ----------
    law
        A model ``IncoherentInelastic``; see :func:`thermalInputs`.
    temperature
        Temperature in K, one the law tabulates.
    nmix
        Divisor of the cross section: the atoms whose scattering the law holds
        per principal one.
    awr
        Overrides the principal atom's mass ratio. None takes the law's.
    debyeWaller
        W'(T) in 1/eV of the evaluation's incoherent elastic law at *temperature*, None if it
        has none. It sets how S is read below the first alpha; see :func:`thermalInputs`.
    options : ThermalInelasticOptions
        ``iinc`` must be 2 and ``emax`` None. Default options: ``tol=0.001``,
        ``capacity=50000``.
    report
        An object with a ``warn(str)`` method that receives a line describing the
        method used. None records nothing.

    Returns
    -------
    tuple
        ``(cross section, EnergyAngularMC, energy_max)``: an ``XYs1d`` of the
        inelastic cross section in b (per atom) against incident energy in eV;
        the model form holding the outgoing-energy tables and 32, 64, 128 or 256
        equiprobable cosines at each outgoing energy for every incident energy;
        and the highest incident energy in eV. The incident energies are
        THERMR's fixed grid below the law's upper energy (a grid energy within
        1e-5 eV of it is left out), that energy, and nodes added where a transport
        code would misread the cross section or the spectrum between two of them.

    Raises
    ------
    ValueError
        If ``options.iinc`` is not 2, ``options.emax`` is not None,
        :func:`thermalInputs` refuses the law or temperature, or the table misses
        its tolerances with 256 cosines or at the least step between incident energies.
    ImportError
        If the compiled thermal extension is missing or out of date (there is no
        Python version).
    """
    if options.iinc != 2:
        raise ValueError(f"inelasticTables reads an S(alpha, beta) law (iinc=2); iinc="
                         f"{options.iinc} is freeGasTables")
    if options.emax is not None:
        raise ValueError("emax overrides only the free gas; S(alpha, beta) takes the "
                         "evaluation's B(4)")
    inputs = thermalInputs(law, temperature, awr, debyeWaller)
    zeros = inputs.zeros
    if report is not None and (zeros.values or zeros.shortTime):
        report.warn(f"S = 0 at {temperature:g} K: {zeros.values} nodes where no value under the smallest of the table "
                    f"adds {ZERO_BOUND:g} of the cross section, read as that value; {zeros.shortTime} where it could, "
                    f"left to the short-collision-time law. {zeros.cut} of them are positive values with "
                    f"ln S <= {SABFLG:g}, counted as zero")
    below = _belowTheAlphaGrid(inputs)
    if report is not None and below[1] > 0.01:
        report.warn(f"the alpha grid of the evaluation starts at {inputs.alpha[0]:g}: at {temperature:g} K, under {below[0]:.3g} eV "
                    f"every neutron that keeps its energy scatters below it, and S is extrapolated there"
                    f"{' with the Debye-Waller factor of the elastic law' if inputs.lam else ''}. That is "
                    f"{100 * below[1]:.0f} % of a Maxwellian flux at that temperature")
    return _tables(inputs, temperature, nmix, options, report, None)


def _belowTheAlphaGrid(q: _Inputs):
    """The energy where backscattering at E' = E reaches the first alpha of the table, and the Maxwellian flux under it."""
    energy = float(q.alpha[0]) * q.az * (KT0 if q.lat == 1 else q.tev) / 4
    x = energy / q.tev
    return energy, -math.expm1(-x) - x * math.exp(-x)


#: Above this estimate of the error of a free-gas spectrum's cdf, a resonance of the nuclide is not negligible.
RESONANCE_TOL = 1e-2


def _resonanceError(awr, temperature, elastic, energies):
    """The most that taking the 0 K *elastic* constant can cost any cumulative of the free gas at each energy: half the
    mean of ``|σ(relative energy)/<σ> - 1|`` over the target velocities a neutron meets."""
    scale = temperature * BOLTZMANN_EV / awr
    y, t = np.sqrt(np.asarray(energies) / scale)[:, None], np.linspace(-5.0, 5.0, 201)
    r = np.maximum(y + t, 0.0)
    weight = r * r * (np.exp(-t * t) - np.exp(-np.minimum((y + r) ** 2, 700.0)))
    value = evaluate(*elastic, 2, r * r * scale, outside="hold") * weight
    return np.abs(value / value.sum(1, keepdims=True) - weight / weight.sum(1, keepdims=True)).sum(1) / 2


def _resonantRanges(awr, temperature, elastic, emax):
    """``[(low, high, largest estimate)]``, in eV: where :func:`_resonanceError` is above ``RESONANCE_TOL``."""
    scale = temperature * BOLTZMANN_EV / awr
    first, last = np.sqrt(max(EGRID[0], elastic[0][0]) / scale), np.sqrt(emax / scale)
    energies = np.linspace(first, last, int(2 * (last - first)) + 2) ** 2 * scale
    error = _resonanceError(awr, temperature, elastic, energies)
    over = np.flatnonzero(error > RESONANCE_TOL)
    return [(energies[run[0]], energies[run[-1]], error[run].max())
            for run in np.split(over, np.flatnonzero(np.diff(over) > 1) + 1) if len(run)]


def freeGasTables(awr: float, temperature: float, elastic, *, elastic0K=None, emax: float = 10.0, nmix: int = 1,
                  options: ThermalInelasticOptions = ThermalInelasticOptions(iinc=1), report=None):
    """Free-gas law with singularity-free angular integration: ``(cross section, EnergyAngularMC, energy_max)`` at ``temperature``.

    ``awr`` is the nuclide's mass ratio; ``elastic`` its elastic cross section
    at ``temperature`` as ``(E, sigma)`` arrays in eV and b (BROADR's MT2,
    which THERMR writes as the inelastic cross section); ``emax`` is THERMR's
    card-4 ``emax`` in eV. The distributions do not depend on ``elastic``: they are those of a
    nucleus that scatters with the same cross section at every relative energy, and beside a
    resonance they are wrong. ``elastic0K`` finds where.

    Parameters
    ----------
    awr
        Mass ratio of the nuclide, positive.
    temperature
        Temperature in K, above 0 and at most 3000.
    elastic
        ``(E, sigma)``: energies in eV (one-dimensional, non-decreasing, at least
        two) and elastic cross sections in b. It must cover every incident energy
        used. Read lin-lin, it becomes the returned cross section.
    elastic0K
        ``(E, sigma)`` at 0 K, lin-lin. With it, *report* names the ranges of energy where a
        resonance can move the cdf of the outgoing energy by more than ``RESONANCE_TOL``;
        without it, *report* says that they were not looked for.
    emax
        Upper limit of the incident energies in eV, positive. They are those of THERMR's
        fixed grid below it (9.85 eV is the last by default), plus the nodes added between
        them. ``options.emax`` is not read.
    nmix
        Divisor of the cross section.
    options : ThermalInelasticOptions
        ``iinc`` must be 1; the default sets it.
    report
        As in :func:`inelasticTables`.

    Returns
    -------
    tuple
        ``(cross section, EnergyAngularMC, energy_max)`` as in
        :func:`inelasticTables`; the cross section is *elastic* divided by *nmix*.

    Raises
    ------
    ValueError
        If ``options.iinc`` is not 1, *elastic* is malformed or does not reach an
        incident energy, or *awr*, *temperature* or *emax* is out of range.
    ImportError
        If the compiled thermal extension is missing or out of date.
    """
    if options.iinc != 1:
        raise ValueError(f"freeGasTables is THERMR's iinc=1; the options say iinc={options.iinc}")
    E, sigma = (np.asarray(v, dtype=float) for v in elastic)
    if E.ndim != 1 or E.shape != sigma.shape or len(E) < 2 or np.any(np.diff(E) < 0):
        raise ValueError("elastic is (E, sigma): two 1-d arrays of equal length, E ascending")
    inputs = freeGasInputs(awr, temperature, emax)
    if report is not None:
        if elastic0K is None:
            report.warn(f"free gas at {temperature:g} K: no elastic at 0 K, so the energies where a resonance spoils the "
                        f"spectra were not looked for")
        elif ranges := _resonantRanges(awr, temperature, elastic0K, emax):
            report.warn(f"free gas at {temperature:g} K: beside a resonance the spectra are not those of the nuclide, because the law "
                        f"takes a constant cross section. Error of the cdf up to: "
                        + ", ".join(f"{error:.2g} at {low:.3g}-{high:.3g} eV" for low, high, error in ranges))
    return _tables(inputs, temperature, nmix, options, report, (E, sigma))


#: Between two incident energies, half way: sigma read lin-lin to SIGMA_TOL (relative), and either neighbour's
#: spectrum, moved as OpenMC moves it, to SPECTRUM_TOL in the cdf and ANGLE_TOL in its P1, P2 and P3 accumulated up to
#: every outgoing energy. An interval narrower than LEAST_STEP (relative) is not halved again.
SIGMA_TOL = 1e-3
SPECTRUM_TOL = 8e-3
ANGLE_TOL = 4e-3
LEAST_STEP = 1e-4
#: Equiprobable cosines the kernel computes, and how many of them a table may store: the first number that keeps the P2 and
#: P3 accumulated up to every outgoing energy within COSINE_TOL of the density's, at every incident energy.
COSINES = ((64, (32, 64)), (256, (128, 256)))
COSINE_TOL = 2e-3


def _entry(kernel, enow, inputs, nmix, elastic):
    """One incident energy's tables, as ACER and OpenMC leave them, with P1, P2 and P3 at each outgoing energy."""
    x, y, xsi = kernel
    cosines = y.shape[1] - 3
    if inputs.iinc==1:
        # ACER skips small CDF increments and joins the last nonzero PDF to
        # a distant zero. That tail no longer integrates to its stored CDF
        # and can corrupt the second moment despite a small KS difference.
        # The corrected free-gas grid already controls density interpolation.
        ex=np.asarray(x,dtype=float)
        density=np.asarray(y[:,0],dtype=float)
        cumulative=cumulative_integral(ex,density,2)
        norm=float(cumulative[-1])
        if not norm>0 or np.any(density<0):raise ValueError("invalid free-gas density")
        pdf=density/norm;cdf=cumulative/norm
        cos=np.clip(y[:,1:],-1.,1.)
    else:
        ex, pdf, cdf, cos = _aceTables(x, y, xsi, cosines + 2)
    legendre = np.column_stack([cos[:, :cosines].mean(axis=1), cos[:, cosines:]])
    cos = cos[:, :cosines]
    if len(cdf) and cdf[0] > 0.0:
        ex, pdf, cdf = np.insert(ex, 0, 0.0), np.insert(pdf, 0, 0.0), np.insert(cdf, 0, 0.0)
        dmu = 2.0 / cosines
        cos = np.vstack([np.linspace(-1 + dmu / 2, 1 - dmu / 2, cosines), cos])
        legendre = np.vstack([np.zeros(3), legendre])
    if elastic is None:
        sigma = xsi / nmix
    else:
        # ACER's gety1 on THERMR's MT221, the PENDF elastic: lin-lin at the
        # incident energy as THERMR left it (enow, before the ACE rounding).
        sigma = _linlin(elastic, enow) / nmix
    return dict(enow=enow, ex=ex, pdf=pdf, cdf=cdf, cos=cos, sigma=sigma, legendre=legendre,
                running=_running(cdf, legendre))


def _running(cdf, values):
    """The columns of *values* integrated over the spectrum up to each outgoing energy."""
    return np.column_stack([cumulative_integral(cdf, column, 2) for column in values.T])


def _store(entry, count):
    """The entry with *count* cosines, what P1, P2 and P3 become with them, and by how much at most they move."""
    cos = entry["cos"].reshape(len(entry["ex"]), count, -1).mean(axis=2)
    p2, p3 = ((3 * cos * cos - 1) / 2).mean(1), ((5 * cos * cos - 3) * cos / 2).mean(1)
    stored = _running(entry["cdf"], np.column_stack([entry["legendre"][:, 0], p2, p3]))
    return dict(entry, cos=cos, stored=stored, missed=float(np.abs(stored - entry["running"]).max()))


def _misses(left, right, middle):
    """Whether reading between *left* and *right* misses the exact *middle*, half way."""
    if middle["sigma"] > 0 and abs((left["sigma"] + right["sigma"]) / 2 / middle["sigma"] - 1) > SIGMA_TOL:
        return True
    e, at = middle["enow"], middle["ex"]
    for near in (left, right):
        # OpenMC's ContinuousInelasticAE samples the closer table and moves E' with the incident energy.
        en = near["enow"]
        cdf = _cdfAt(near, np.where(at < e - en / 2, at / (2 * e / en - 1), at + en - e))
        if np.abs(cdf - middle["cdf"]).max() > SPECTRUM_TOL:
            return True
        for moments in (near["running"], near["stored"]):
            if any(np.abs(evaluate(near["cdf"], column, 2, cdf) - exact).max() > ANGLE_TOL
                   for column, exact in zip(moments.T, middle["running"].T)):
                return True
    return False


def _cdfAt(entry, q):
    """The cdf of a table's lin-lin density at *q*."""
    x, pdf, cdf = entry["ex"], entry["pdf"], entry["cdf"]
    q = np.clip(q, x[0], x[-1])
    k = np.clip(np.searchsorted(x, q, "right") - 1, 0, len(x) - 2)
    return np.clip(cdf[k] + interval_integrals(x, pdf, 2, x[k], q), cdf[k], cdf[k + 1])


def _refine(entries, compute):
    """The entries with a node added half way wherever :func:`_misses` asks for it.

    Returns them with the intervals that still miss at the least step.
    """
    entries, stuck = list(entries), []
    todo = list(zip(entries, entries[1:]))
    while todo:
        trials = [(a, b, float(f"{(a['enow'] + b['enow']) / 2:.7e}")) for a, b in todo]
        todo = []
        for (a, b, _), middle in zip(trials, compute([e for *_, e in trials])):
            if not _misses(a, b, middle):
                continue
            if b["enow"] - a["enow"] < LEAST_STEP * a["enow"]:
                stuck.append((a["enow"], b["enow"]))
                continue
            entries.append(middle)
            todo += [(a, middle), (middle, b)]
    return sorted(entries, key=lambda entry: entry["enow"]), stuck


def _incident(energies, compute, temperature):
    """The entries of a table: *energies* refined, with the first number of COSINES that holds COSINE_TOL at all of them."""
    for computed, counts in COSINES:
        known = {}

        def at(points, count):
            new = [e for e in points if e not in known]
            known.update(zip(new, compute(new, computed)))
            return [_store(known[e], count) for e in points]

        for count in counts:
            entries, stuck = at(energies, count), []
            if max(entry["missed"] for entry in entries) <= COSINE_TOL:
                entries, stuck = _refine(entries, lambda points: at(points, count))
            missed, e = max((entry["missed"], entry["enow"]) for entry in entries)
            if missed > COSINE_TOL:
                continue
            if stuck:
                raise ValueError(f"at {temperature:g} K, the tables at {stuck[0][0]:.8g} and {stuck[0][1]:.8g} eV are closer than "
                                 f"the least step (relative {LEAST_STEP:g}) and reading between them still misses the tolerance")
            return entries
    raise ValueError(f"at {temperature:g} K, {count} equiprobable cosines leave {missed:.1e} in the second or third "
                     f"angular moment at {e:.6g} eV; the limit is {COSINE_TOL:g}")


def _tables(inputs: _Inputs, temperature, nmix, options, report, elastic):
    from kika.nuclear_data import model as m

    energies = []
    for e in EGRID:
        enow = _native().sigfig(float(e), 8, 0)
        if enow > inputs.emax or abs(enow - inputs.emax) < 1e-5:
            break
        energies.append(enow)
    if inputs.iinc == 2:
        energies.append(_native().sigfig(inputs.emax, 8, 0))
    from kika.processing.workers import pool_default, resolve
    workers = resolve(options.workers, pool_default())

    def compute(points, cosines):
        def one(e):
            return _entry(_calcem(inputs, e, options, cosines), e, inputs, nmix, elastic)

        # calcem and the ACE thinning release the GIL: each thread takes whole energies.
        if workers > 1 and len(points) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(one, points))
        return [one(e) for e in points]

    entries = _incident(energies, compute, temperature)
    xs, spectra, angular, stored = [], [], [], []
    for entry in entries:
        # ACE stores the incident energies to 12 significant figures (1PE20.11):
        # sigfig's bias (1 + 1e-13) does not survive it, and 10 eV reads back 10.
        # ACE stores them in MeV to 12 significant figures (1PE20.11) and OpenMC
        # multiplies by 1e6 on read: 4.9 eV reads back 4.8999999999999995.
        eout = float(f"{entry['enow'] * 1e-6:.11e}") * 1e6
        stored.append(eout)
        spectra.append(m.Xs_pdf_cdf1d(xs=entry["ex"], pdf=entry["pdf"], cdf=entry["cdf"],
                                      interpolation=m.Interpolation.linlin, outerDomainValue=eout))
        angular.append(m.XYs2d(function1ds=_discreteTables(entry["cos"], entry["ex"]), outerDomainValue=eout))
        xs.append(entry["sigma"])
    energies = stored
    form = m.EnergyAngularMC(energy=m.XYs2d(function1ds=spectra),
                             energyAngular=m.XYs3d(function2ds=angular))
    if report is not None:
        kind = "free gas" if inputs.iinc == 1 else "incoherent inelastic"
        method=("singularity-free angular integration and consistent PDF/CDF" if inputs.iinc==1 else
                "NJOY THERMR's calcem and ACER's iwt=2 (translated) on THERMR's incident grid, refined")
        report.warn(f"{kind} at {temperature:g} K by kika ({method}, {len(energies)} incident energies, "
                    f"{entries[0]['cos'].shape[1]} cosines, the fewest that keep the angular moments to {COSINE_TOL:g})")
    return m.XYs1d(xs=np.asarray(stored), ys=np.asarray(xs)), form, float(stored[-1])
