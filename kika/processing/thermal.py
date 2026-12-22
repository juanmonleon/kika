"""Thermal incoherent inelastic scattering tables from S(alpha, beta).

The tables of the ``incoherent_inelastic`` group of an OpenMC
thermal file: from the model's ``IncoherentInelastic``
law at one temperature, the inelastic cross section on THERMR's fixed incident
grid and, at each incident energy, the outgoing-energy table with its pdf and
cdf and 32 to 256 equiprobable cosines at each outgoing energy -- the "continuous"
representation (ACER ``iwt = 2``) the official libraries carry. The method is
documented in the manual (``methods/processing/thermal-scattering-tables``).

- **THERMR** (``thermr.f90`` ``calcem``/``sigl``/``sig``/``terpq``) runs in C
  (``kika/processing/_thermal_native.c``, derived from NJOY2016: see ``NOTICE``),
  step by step for S(alpha, beta): the quadratic interpolation of ln S, the
  liquid (diffusion) branch, the short-collision-time tail, the adaptive
  outgoing-energy and cosine grids with their ``sigfig`` roundings. Where THERMR
  stops with "no legal solution" for a cosine bin, the kernel takes the panel end.
- **ACER** (``aceth.f90`` ``acesix``, ``iwt = 2``) is the merge of every
  interval whose accumulated area is below 1e-6 b into the next, and the
  normalisation to pdf and cdf; the cosines of the first and last outgoing
  points are copied from their neighbours.
- **OpenMC** (``thermal.py`` ``from_ace``): cosines sorted, and a 0 eV point with
  isotropic cosines when the cdf does not start at zero.

**Incident grid.** THERMR's fixed 118 energies (``EGRID``) are kept up to the upper energy
of the law, which is itself the last node (THERMR stops at the one of the 118 before it), and a
node is added at an interval's geometric midpoint wherever sigma read lin-lin there misses
the exact value by more than 1e-3, or the neighbours' mixed moments miss <E'> by 1e-2
(relative) or <mu> by 1e-2 (absolute) (``_refine``). On the fixed grid sigma was up to
3-4 % off between nodes, and OpenMC samples the closer table's spectrum. The S(alpha, beta)
tables get it; the free gas keeps THERMR's grid.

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

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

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
    if getattr(_thermal_native, "API_VERSION", 0) != 4:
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


def thermalInputs(law, temperature: float, awr: Optional[float] = None) -> _Inputs:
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

    Returns
    -------
    _Inputs
        The inputs of the calculation, with attributes ``alpha`` and ``beta``
        (grids), ``sab`` (ln S as a flat array, beta-major with alpha fastest,
        -225 where S = 0 is left to the short-collision-time law), ``az`` (mass
        ratio), ``sb`` (bound cross section of the principal atom in b), ``az2``, ``sb2`` and ``teff2`` (the secondary atom,
        zero if none), ``teff`` (effective kT in eV), ``tev`` (kT in eV), ``emax``
        (upper incident energy of the law, in eV), ``lat``, ``lasym`` and ``cliq``
        (THERMR's flags and liquid-branch constant), ``iinc`` (2) and ``zeros``
        (how many S = 0 were read as a value and how many were not).

    Raises
    ------
    ValueError
        If the principal atom's kernel is not a tabulated S(alpha, beta, T), the
        temperature is not tabulated or has no S above zero, or there is more than
        one secondary short-collision-time atom.
    """
    from kika.nuclear_data import model as m

    atom = law.principal
    kernel = atom.selfScatteringKernel.kernel
    if not isinstance(kernel, m.Gridded3d):
        raise ValueError(f"the principal atom's kernel is a {type(kernel).__name__}, not a "
                         f"tabulated S(alpha, beta, T)")
    temperatures = np.asarray(kernel.grids[0].values, dtype=float)
    beta = np.asarray(kernel.grids[1].values, dtype=float)
    alpha = np.asarray(kernel.grids[2].values, dtype=float)
    match = np.flatnonzero(np.abs(temperatures - temperature) <= temperature / 500.0)
    if not match.size:
        raise ValueError(f"S(alpha, beta) is not tabulated at {temperature} K (THERMR does not "
                         f"interpolate in temperature); it is at {temperatures.tolist()}")
    values = np.asarray(kernel.values, dtype=float).reshape(len(temperatures), len(beta), len(alpha))
    S = values[match[0]]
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
    if lnS[0, 0] > lnS[0, 1]:
        cliq = (lnS[0, 0] - lnS[1, 0]) * alpha[0] / beta[1] ** 2
    return _Inputs(alpha=alpha, beta=beta, sab=sab, az=az, sb=sb, sb2=sb2, az2=az2, teff=teff,
                   teff2=teff2, lat=lat, lasym=lasym, cliq=cliq,
                   emax=emax, tev=tev, zeros=zeros)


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
        inputs.alpha, inputs.beta, inputs.sab, xs, ys, inputs.iinc)
    return xs[:n].copy(), ys[:n * (nl + 2)].reshape(n, nl + 2).copy(), xsi


def _aceTables(x, y, xsi, nang):
    """THERMR's ``tpend`` then ACER's ``acesix`` with ``iwt = 2`` on one incident energy:
    ``(E', pdf, cdf, cosines)``, from :func:`_calcem`'s ``(x, y, xsi)``.

    ``tpend`` writes the density as σ(E→E')/σ(E) to 7 figures (6 below 1e-9) -- so ACER's
    1e-6 merge threshold is on a unit area, not in barns -- and every number through NJOY's
    11-column ENDF writer (``endf.f90`` ``a11``): two outgoing energies that differ beyond
    the 7th figure read back equal, and ACER skips the second. ACER then thins the points to
    equal areas and takes each one's cosines from the first THERMR point at or above it
    (``aceth.f90``:432-443). The native kernel does both without the GIL; the Python loop it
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
    i = int(np.searchsorted(E, x, side="right")) - 1
    i = min(max(i, 0), len(E) - 2)
    if E[i + 1] == E[i]:
        return float(sigma[i + 1])
    return float(sigma[i] + (sigma[i + 1] - sigma[i]) * (x - E[i]) / (E[i + 1] - E[i]))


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


def inelasticTables(law, temperature: float, *, nmix: int = 1, awr: Optional[float] = None,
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
        Divisor of the cross section (number of principal atoms per molecule).
    awr
        Overrides the principal atom's mass ratio. None takes the law's.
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
        inelastic cross section in b (per molecule) against incident energy in eV;
        the model form holding the outgoing-energy tables and 32, 64, 128 or 256
        equiprobable cosines at each outgoing energy for every incident energy;
        and the highest incident energy in eV. The incident energies are
        THERMR's fixed grid below the law's upper energy (a grid energy within
        1e-5 eV of it or above it is left out), plus nodes added where
        the cross section read lin-lin misses by more than 1e-3 (relative) or the
        mean outgoing energy by 1e-2 (relative) or mean cosine by 1e-2 (absolute).

    Raises
    ------
    ValueError
        If ``options.iinc`` is not 2, ``options.emax`` is not None, or
        :func:`thermalInputs` refuses the law or temperature.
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
    inputs = thermalInputs(law, temperature, awr)
    zeros = inputs.zeros
    if report is not None and (zeros.values or zeros.shortTime):
        report.warn(f"S = 0 at {temperature:g} K: {zeros.values} nodes where no value under the smallest of the table "
                    f"adds {ZERO_BOUND:g} of the cross section, read as that value; {zeros.shortTime} where it could, "
                    f"left to the short-collision-time law. {zeros.cut} of them are positive values with "
                    f"ln S <= {SABFLG:g}, counted as zero")
    return _tables(inputs, temperature, nmix, options, report, None)


def freeGasTables(awr: float, temperature: float, elastic, *, emax: float = 10.0, nmix: int = 1,
                  options: ThermalInelasticOptions = ThermalInelasticOptions(iinc=1), report=None):
    """Free-gas law with singularity-free angular integration: ``(cross section, EnergyAngularMC, energy_max)`` at ``temperature``.

    ``awr`` is the nuclide's mass ratio; ``elastic`` its elastic cross section
    at ``temperature`` as ``(E, sigma)`` arrays in eV and b (BROADR's MT2,
    which THERMR writes as the inelastic cross section); ``emax`` is THERMR's
    card-4 ``emax`` in eV. The distributions do not depend on ``elastic``.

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
    emax
        Highest incident energy in eV, positive. The incident energies are
        THERMR's fixed grid below it (no refinement). ``options.emax`` is not read.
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
    return _tables(inputs, temperature, nmix, options, report, (E, sigma))


#: The incident grid's targets: between two incident energies, sigma read lin-lin and
#: the two tables' moments mixed lin-lin must agree with the exact table at the geometric
#: midpoint -- sigma to SIGMA_TOL relative, <E'> to MOMENT_TOL relative and <mu> to MOMENT_TOL
#: absolute -- or the midpoint becomes a node. At most REFINE_DEPTH halvings of an interval.
SIGMA_TOL = 1e-3
MOMENT_TOL = 1e-2
REFINE_DEPTH = 8
#: Equiprobable cosines the kernel computes, and how many of them a table may store: the first number that keeps the P2 and
#: P3 accumulated up to every outgoing energy within COSINE_TOL of the density's, at every incident energy.
COSINES = ((64, (32, 64)), (256, (128, 256)))
COSINE_TOL = 2e-3


def _entry(kernel, enow, inputs, nmix, elastic):
    """One incident energy's tables, as ACER and OpenMC leave them, with their moments."""
    x, y, xsi = kernel
    cosines = y.shape[1] - 3
    if inputs.iinc==1:
        # ACER skips small CDF increments and joins the last nonzero PDF to
        # a distant zero. That tail no longer integrates to its stored CDF
        # and can corrupt the second moment despite a small KS difference.
        # The corrected free-gas grid already controls density interpolation.
        ex=np.asarray(x,dtype=float)
        density=np.asarray(y[:,0],dtype=float)
        areas=np.diff(ex)*(density[:-1]+density[1:])/2
        cumulative=np.r_[0.,np.cumsum(areas)]
        norm=float(cumulative[-1])
        if not norm>0 or np.any(density<0):raise ValueError("invalid free-gas density")
        pdf=density/norm;cdf=cumulative/norm
        cos=np.clip(y[:,1:],-1.,1.)
    else:
        ex, pdf, cdf, cos = _aceTables(x, y, xsi, cosines + 2)
    means, higher, cos = cos[:, :cosines].mean(axis=1), cos[:, cosines:], cos[:, :cosines]
    if len(cdf) and cdf[0] > 0.0:
        ex, pdf, cdf = np.insert(ex, 0, 0.0), np.insert(pdf, 0, 0.0), np.insert(cdf, 0, 0.0)
        dmu = 2.0 / cosines
        cos = np.vstack([np.linspace(-1 + dmu / 2, 1 - dmu / 2, cosines), cos])
        means, higher = np.insert(means, 0, 0.0), np.vstack([np.zeros(2), higher])
    if elastic is None:
        sigma = xsi / nmix
    else:
        # ACER's gety1 on THERMR's MT221, the PENDF elastic: lin-lin at the
        # incident energy as THERMR left it (enow, before the ACE rounding).
        sigma = _linlin(elastic, enow) / nmix
    area = float(np.sum(np.diff(ex) * (pdf[:-1] + pdf[1:]) / 2))
    trapz = lambda f: float(np.sum(np.diff(ex) * (f[:-1] + f[1:]) / 2)) / area  # noqa: E731
    moments = (trapz(ex * pdf), trapz(means * pdf)) if area > 0 else (0.0, 0.0)
    return dict(enow=enow, ex=ex, pdf=pdf, cdf=cdf, cos=cos, sigma=sigma, moments=moments, higher=higher)


def _joined(cos, count):
    """*count* equiprobable cosines, the means of the neighbours in *cos*."""
    return cos.reshape(len(cos), count, -1).mean(axis=2)


def _cosineError(entry, cos):
    """The largest error of P2 and P3, accumulated up to an outgoing energy, when *cos* stand for the density in mu."""
    error = np.column_stack([((3 * cos * cos - 1) / 2).mean(1), ((5 * cos * cos - 3) * cos / 2).mean(1)]) - entry["higher"]
    return float(np.abs(np.cumsum(np.diff(entry["cdf"])[:, None] * (error[1:] + error[:-1]) / 2, axis=0)).max())


def _fewestCosines(tables, temperature):
    """The entries ``tables(computed)`` gives, with the first number of COSINES that holds COSINE_TOL at all of them."""
    for computed, counts in COSINES:
        entries = tables(computed)
        for count in counts:
            stored = [_joined(entry["cos"], count) for entry in entries]
            error, worst = max((_cosineError(entry, cos), entry["enow"]) for entry, cos in zip(entries, stored))
            if error <= COSINE_TOL:
                return [dict(entry, cos=cos) for entry, cos in zip(entries, stored)]
    raise ValueError(f"at {temperature:g} K, {count} equiprobable cosines leave {error:.1e} in the second or third "
                     f"angular moment at {worst:.6g} eV; the limit is {COSINE_TOL:g}")


def _misses(left, right, middle):
    """Whether the lin-lin reading between ``left`` and ``right`` misses the exact ``middle``."""
    f = (middle["enow"] - left["enow"]) / (right["enow"] - left["enow"])
    mix = lambda a, b: (1 - f) * a + f * b  # noqa: E731
    sigma = middle["sigma"]
    if sigma > 0 and abs(mix(left["sigma"], right["sigma"]) / sigma - 1) > SIGMA_TOL:
        return True
    (e0, u0), (e1, u1), (em, um) = left["moments"], right["moments"], middle["moments"]
    if em > 0 and abs(mix(e0, e1) / em - 1) > MOMENT_TOL:
        return True
    return abs(mix(u0, u1) - um) > MOMENT_TOL


def _refine(entries, compute):
    """THERMR's incident energies with a node added wherever :func:`_misses` says so.

    THERMR's fixed grid (EGRID) leaves sigma read lin-lin up to 3-4 % off between its nodes
    (H in ZrH at the 0.137 eV optical phonon, every law near 1e-5 eV), and OpenMC takes the
    closer table's spectrum, not a mix. Every THERMR node is
    kept; a midpoint that the neighbours already describe is not stored.
    """
    entries = list(entries)
    todo = list(range(len(entries) - 1))
    for _ in range(REFINE_DEPTH):
        trials = []
        for i in todo:
            a, b = entries[i]["enow"], entries[i + 1]["enow"]
            e = _native().sigfig(float(np.sqrt(a * b)), 8, 0)
            if a < e < b:
                trials.append((a, e))
        if not trials:
            break
        found = compute([e for _, e in trials])
        position = {entry["enow"]: k for k, entry in enumerate(entries)}
        added = []
        for (a, _), middle in zip(trials, found):
            k = position[a]
            if _misses(entries[k], entries[k + 1], middle):
                added.append(middle)
        if not added:
            break
        entries = sorted(entries + added, key=lambda entry: entry["enow"])
        new = {entry["enow"] for entry in added}
        todo = [k for k in range(len(entries) - 1)
                if entries[k]["enow"] in new or entries[k + 1]["enow"] in new]
    return entries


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

    def tables(cosines):
        entries = compute(energies, cosines)
        # The S(alpha, beta) tables get the incident nodes their interpolation needs; the
        # free gas keeps THERMR's grid, its sigma being the nuclide's elastic read lin-lin.
        return _refine(entries, lambda points: compute(points, cosines)) if inputs.iinc == 2 else entries

    entries = _fewestCosines(tables, temperature)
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
                "NJOY THERMR's calcem and ACER's iwt=2 (translated) on THERMR's incident grid refined until sigma reads "
                f"lin-lin to {SIGMA_TOL:g}")
        report.warn(f"{kind} at {temperature:g} K by kika ({method}, {len(energies)} incident energies, "
                    f"{entries[0]['cos'].shape[1]} cosines, the fewest that keep the angular moments to {COSINE_TOL:g})")
    return m.XYs1d(xs=np.asarray(stored), ys=np.asarray(xs)), form, float(stored[-1])
