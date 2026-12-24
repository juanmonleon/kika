"""Kalbach's systematics for the slope ``a`` of a Kalbach-Mann distribution.

ENDF-6 §6.2.3.2 (Kalbach, Phys. Rev. C 37, 2350, 1988): when an evaluator gives
only the pre-compound fraction ``r`` (``NA = 1``, every Kalbach-Mann record of
ENDF/B-VIII.1), the slope is computed from the reaction's masses and energies.
This is ``openmc.data.kalbach_slope`` (``kalbach_mann.py:155-247``; see ``NOTICE``), ported
with its two approximations kept so the tables agree with OpenMC's: channel
energies use mass numbers, not masses, and natural carbon is C-12.

**An incident photon** (``zaProjectile = 0``) takes Chadwick, Young and Chiba's
extension (ENDF-6 §6.2.3.2, Eq. 6.5): the neutron's slope with the photon's
energy put where the neutron's goes (compound = target + neutron), times
``sqrt(E_gamma / 2 m_n) min(4, max(1, 9.3 / sqrt(E_b,cm)))``, energies and the
neutron's mass in MeV. Its angular shape is not Kalbach's either (Eq. 6.6,
:class:`.boosted.KalbachLaw`).
"""
from __future__ import annotations

import numpy as np

from .joint import MARGIN

__all__ = ["kalbachSlope", "histogramSlopes", "meanCosine", "separationEnergy"]

#: ENDF-6 Appendix H, Table 3: break-up energies of the light particles, MeV.
_BREAKUP = {1: 0.0, 1001: 0.0, 1002: 2.224566, 1003: 8.481798, 2003: 7.718043, 2004: 28.29566}
_M = {1: 1.0, 1001: 1.0, 1002: 1.0, 2004: 0.0}
_m = {1: 0.5, 1001: 1.0, 1002: 1.0, 1003: 1.0, 2003: 1.0, 2004: 2.0}


def _zan(za):
    z, a = divmod(int(za), 1000)
    return z, a, a - z


def separationEnergy(compound, nucleus, particle) -> float:
    """Eq. 4 of Kalbach 1988, MeV. Arguments are ZA numbers.

    Parameters
    ----------
    compound, nucleus
        ZA (``1000 Z + A``) of the compound nucleus and of the nucleus that is
        separated from it.
    particle
        ZA of the emitted light particle: 1 or 1001 (neutron or proton, as the
        break-up table has them), 1002, 1003, 2003 or 2004.

    Returns
    -------
    float
        The separation energy in MeV.

    Raises
    ------
    KeyError
        If *particle* has no break-up energy in the table.
    """
    Zc, Ac, Nc = _zan(compound)
    Za, Aa, Na = _zan(nucleus)
    return (15.68 * (Ac - Aa)
            - 28.07 * ((Nc - Zc) ** 2 / Ac - (Na - Za) ** 2 / Aa)
            - 18.56 * (Ac ** (2. / 3.) - Aa ** (2. / 3.))
            + 33.22 * ((Nc - Zc) ** 2 / Ac ** (4. / 3.) - (Na - Za) ** 2 / Aa ** (4. / 3.))
            - 0.717 * (Zc ** 2 / Ac ** (1. / 3.) - Za ** 2 / Aa ** (1. / 3.))
            + 1.211 * (Zc ** 2 / Ac - Za ** 2 / Aa)
            - _BREAKUP[int(particle)])


def kalbachSlope(energyIncident, energyEmitted, zaEmitted, zaTarget, zaProjectile=1):
    """The slope at incident energy (lab, eV) and emitted energy (CM, eV); vectorised in the latter.

    ``zaProjectile`` is 1 (a neutron) or 0 (a photon, ENDF-6 Eq. 6.5).

    Parameters
    ----------
    energyIncident
        Incident energy in the laboratory frame, in eV.
    energyEmitted
        Emitted-particle energy in the centre-of-mass frame, in eV: a scalar or an
        array.
    zaEmitted
        ZA (``1000 Z + A``) of the emitted particle. Natural carbon (6000) is taken
        as C-12.
    zaTarget
        ZA of the target (6000 is C-12).
    zaProjectile
        1 for a neutron, 0 for a photon.

    Returns
    -------
    float or numpy.ndarray
        The slope ``a`` (dimensionless), in the shape of *energyEmitted*.

    Raises
    ------
    NotImplementedError
        If *zaProjectile* is neither 0 nor 1, or *zaEmitted* is not a light particle of
        the systematics.
    """
    if zaProjectile == 0:
        from kika._constants import NEUTRON_MASS_MEV

        eb = np.asarray(energyEmitted, dtype=float) / 1.0e6
        with np.errstate(divide="ignore"):
            boost = np.where(eb > 0.0, np.minimum(4.0, np.maximum(1.0, 9.3 / np.sqrt(np.where(eb > 0.0, eb, 1.0)))),
                             4.0)
        return (kalbachSlope(energyIncident, energyEmitted, zaEmitted, zaTarget, 1)
                * np.sqrt(float(energyIncident) / 1.0e6 / (2.0 * NEUTRON_MASS_MEV)) * boost)
    if zaProjectile != 1:
        raise NotImplementedError("Kalbach's slope systematics here are for an incident neutron or photon")
    if int(zaEmitted) not in _m:
        raise NotImplementedError(f"Kalbach's slope systematics give no slope for an emitted particle of ZA={zaEmitted}")
    zaEmitted = 6012 if zaEmitted == 6000 else int(zaEmitted)
    zaTarget = 6012 if zaTarget == 6000 else int(zaTarget)
    compound = zaTarget + zaProjectile
    residual = compound - zaEmitted
    _, At, _ = _zan(zaTarget)
    _, Ap, _ = _zan(zaProjectile)
    _, Ar, _ = _zan(residual)
    _, Ab, _ = _zan(zaEmitted)
    epsilonA = energyIncident * At / (At + Ap) / 1.0e6
    epsilonB = np.asarray(energyEmitted, dtype=float) * (Ar + Ab) / (Ar * 1.0e6)
    sA = separationEnergy(compound, zaTarget, zaProjectile)
    sB = separationEnergy(compound, residual, zaEmitted)
    M, m = _M[zaProjectile], _m[zaEmitted]
    eA = epsilonA + sA
    eB = epsilonB + sB
    r1, r3 = min(eA, 130.0), min(eA, 41.0)
    x1, x3 = r1 * eB / eA, r3 * eB / eA
    return 0.04 * x1 + 1.8e-6 * x1 ** 3 + 6.7e-7 * M * m * x3 ** 4


def photonSlopeParameters(energyIncident, zaEmitted, zaTarget) -> np.ndarray:
    """``(k, s, c1, c3, c4, factor)`` of an incident photon's :func:`kalbachSlope` at one energy.

    The slope is ``(c1 b + c3 b^3 + c4 b^4) factor min(4, max(1, 9.3 / sqrt(e)))``, with ``b = k e + s`` the energy
    of the outgoing channel, MeV, and ``e`` the emitted energy.
    """
    from kika._constants import NEUTRON_MASS_MEV

    if int(zaEmitted) not in _m:
        raise NotImplementedError(f"Kalbach's slope systematics give no slope for an emitted particle of ZA={zaEmitted}")
    zaEmitted, zaTarget = (6012 if za == 6000 else int(za) for za in (zaEmitted, zaTarget))
    compound = zaTarget + 1
    residual = compound - zaEmitted
    At, Ar, Ab = _zan(zaTarget)[1], _zan(residual)[1], _zan(zaEmitted)[1]
    eA = energyIncident * At / (At + 1) / 1.0e6 + separationEnergy(compound, zaTarget, 1)
    r1, r3 = min(eA, 130.0) / eA, min(eA, 41.0) / eA
    return np.array([(Ar + Ab) / (Ar * 1.0e6), separationEnergy(compound, residual, zaEmitted), 0.04 * r1, 1.8e-6 * r1 ** 3,
                     6.7e-7 * _M[1] * _m[zaEmitted] * r3 ** 4, np.sqrt(energyIncident / 1.0e6 / (2.0 * NEUTRON_MASS_MEV))])


def meanCosine(a):
    """``coth(a) - 1/a``, the mean cosine of a Kalbach density over its ``r``."""
    a = np.asarray(a, dtype=float)
    small = np.abs(a) < 1.0e-2
    big = np.where(small, 1.0, a)
    return np.where(small, a / 3.0 - a ** 3 / 45.0, 1.0 / np.tanh(big) - 1.0 / big)


def _slopeOfMeanCosine(value, a):
    """The slope whose :func:`meanCosine` is *value*, by Newton's method from *a*."""
    for _ in range(50):
        small = np.abs(a) < 1.0e-2
        big = np.where(small, 1.0, a)
        step = (meanCosine(a) - value) / np.where(small, 1.0 / 3.0 - a ** 2 / 15.0,
                                                   1.0 / big ** 2 - 1.0 / np.sinh(big) ** 2)
        a = a - step
        if np.all(np.abs(step) <= 1.0e-10 * np.maximum(np.abs(a), 1.0)):
            return a
    raise ValueError("the slope of a mean cosine did not converge")


#: Four points a quarter of an interval, two of Gauss each; and the cosines where cumulatives are compared.
_GAUSS = (np.arange(4)[:, None] + (1.0 + np.array([-1.0, 1.0]) / np.sqrt(3.0)) / 2.0) / 4.0
_COSINES = np.linspace(-1.0, 1.0, 41)


def _cumulativeCosine(a, r):
    """The integral of the Kalbach density from -1 to every one of ``_COSINES`` (last axis)."""
    a = np.where(np.abs(a) < 1.0e-6, 1.0e-6, a)[..., None]
    r = np.asarray(r, dtype=float)[..., None]
    return (np.sinh(a * _COSINES) + np.sinh(a) + r * (np.cosh(a * _COSINES) - np.cosh(a))) / (2.0 * np.sinh(a))


def histogramSlopes(x, probability, r, slope, tolerance: float, maxPoints: int):
    """One slope for every interval of a histogram in the emitted energy, and the intervals it needs.

    A reader of a histogram uses one slope over the whole interval. It is the
    one that gives the interval's mean cosine, and an interval is cut only in a
    table whose joint cumulative in energy and cosine is still farther than
    *tolerance* from that of the slope as a function of the energy.

    Parameters
    ----------
    x : numpy.ndarray
        Edges of the intervals, eV, increasing.
    probability, r : numpy.ndarray
        Probability and pre-compound fraction of every interval.
    slope : callable
        The slope at an array of emitted energies.
    tolerance : float
        Largest distance between the joint cumulatives, over the whole probability.
    maxPoints : int
        Largest number of edges.

    Returns
    -------
    tuple of numpy.ndarray
        ``(edges, interval, a)``: the edges, the interval of *x* each new one is in,
        and its slope.

    Raises
    ------
    ValueError
        If *maxPoints* edges do not reach the tolerance.
    """
    parts, whole = np.ones(len(x) - 1, dtype=int), float(np.sum(probability))
    while True:
        interval = np.repeat(np.arange(len(parts)), parts)
        within = np.arange(len(interval)) - np.repeat(np.cumsum(parts) - parts, parts)
        width = np.diff(x)[interval] / parts[interval]
        low = x[interval] + width * within
        stated = slope(low[:, None, None] + width[:, None, None] * _GAUSS)
        a = _slopeOfMeanCosine(meanCosine(stated).mean(axis=(1, 2)), stated.mean(axis=(1, 2)))
        edges = np.append(low, x[-1])
        p = probability[interval] / parts[interval]
        if not whole > 0:
            return edges, interval, a
        fraction = r[interval]
        true = _cumulativeCosine(stated, fraction[:, None, None]).mean(axis=2) / 4.0
        made = np.cumsum(_cumulativeCosine(a, fraction)[:, None] / 4.0 - true, axis=1) * p[:, None, None]
        before = np.vstack([np.zeros(len(_COSINES)), np.cumsum(made[:, -1], axis=0)[:-1]])
        if np.max(np.abs(before[:, None] + made)) <= MARGIN * tolerance * whole:
            return edges, interval, a
        local = np.zeros(len(parts))
        np.maximum.at(local, interval, np.max(np.abs(made), axis=(1, 2)))
        parts = np.where(local >= 0.5 * local.max(), 2 * parts, parts)
        if parts.sum() >= maxPoints:
            raise ValueError(f"{maxPoints} outgoing energies do not keep the joint distribution of energy and "
                             f"cosine within {tolerance:.1e}")
