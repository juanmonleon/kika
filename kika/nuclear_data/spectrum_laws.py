"""The parametrised energy spectra of ENDF-6 §5.1.1 / GNDS §18.3, as formulae.

Five laws are stated by a few energy-dependent parameters instead of a table.
Their *shapes* and the integrals that normalise them live here, once, so that
the ENDF reader (``kika.endf.classes.mf5.analytic``) and the model's §18.3
nodes (``kika.nuclear_data.model.energy_spectra``) evaluate the same
spectrum with the same arithmetic. It knows nothing of formats or units:
energies are plain floats in whatever unit the caller keeps consistent (eV
everywhere in kika). The numbers ``LF`` are those of ENDF-6 File 5.

These are physics (the evaporation, Watt and Madland-Nix fission-spectrum
models), so they live in the calculation layer and not in :mod:`kika.algebra`,
which holds only the mathematics of tabulated functions.

=====================  ====  ===================================================
law                    LF    unnormalised shape of E'
=====================  ====  ===================================================
simple Maxwellian      7     ``sqrt(E') exp(-E'/theta)``
evaporation            9     ``E' exp(-E'/theta)``
Watt                   11    ``exp(-E'/a) sinh(sqrt(b E'))``
Madland-Nix            12    normalised by construction, see :func:`madland_nix`
general evaporation    5     a table ``g(E'/theta)``; integrated by the table
=====================  ====  ===================================================

The first three are normalised over ``[0, E - U]`` by the closed forms below
(ENDF-6 §5.1.1.2-5). Madland-Nix is the exception: it has no ``U`` and is
normalised over ``[0, inf)`` analytically (§5.1.1.6), which is why truncating
it at ``E - U`` -- the rule of the other laws -- would be wrong. At a thermal
incident energy that bound is 0.0253 eV, and the spectrum would vanish.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

__all__ = [
    "maxwellian", "maxwellian_integral", "evaporation", "evaporation_integral",
    "watt", "watt_integral", "madland_nix", "madland_nix_mean",
    "madland_nix_upper",
]


def maxwellian(e_out, theta: float) -> np.ndarray:
    """LF=7 shape, ``sqrt(E') exp(-E'/theta)``, not normalised.

    Parameters
    ----------
    e_out : array_like
        Outgoing energies ``E'``, in the unit of *theta* (eV in kika).
    theta
        The temperature parameter, in the unit of *e_out*. The result is zero for
        ``theta <= 0``.

    Returns
    -------
    numpy.ndarray
        The shape at each of *e_out*, as a float array of the same shape.
    """
    e_out = np.asarray(e_out, dtype=float)
    if theta <= 0.0:
        return np.zeros(e_out.shape)
    return np.sqrt(e_out) * np.exp(-e_out / theta)


def maxwellian_integral(hi: float, theta: float) -> float:
    """``int_0^hi`` of :func:`maxwellian`, in closed form.

    The value is ``theta^1.5 [sqrt(pi)/2 erf(sqrt(y)) - sqrt(y) e^-y]`` with
    ``y = hi/theta``.

    Parameters
    ----------
    hi
        Upper limit of the integral, in the unit of *theta*.
    theta
        The temperature parameter of the shape.

    Returns
    -------
    float
        The integral, in the unit of *theta* to the power 1.5. It is 0.0 when
        ``theta <= 0`` or ``hi <= 0``.
    """
    if theta <= 0.0 or hi <= 0.0:
        return 0.0
    y = hi / theta
    return theta ** 1.5 * (0.5 * math.sqrt(math.pi) * math.erf(math.sqrt(y))
                           - math.sqrt(y) * math.exp(-y))


def evaporation(e_out, theta: float) -> np.ndarray:
    """LF=9 shape, ``E' exp(-E'/theta)``, not normalised.

    Parameters
    ----------
    e_out : array_like
        Outgoing energies ``E'``, in the unit of *theta* (eV in kika).
    theta
        The temperature parameter, in the unit of *e_out*. The result is zero for
        ``theta <= 0``.

    Returns
    -------
    numpy.ndarray
        The shape at each of *e_out*, as a float array of the same shape.
    """
    e_out = np.asarray(e_out, dtype=float)
    if theta <= 0.0:
        return np.zeros(e_out.shape)
    return e_out * np.exp(-e_out / theta)


def evaporation_integral(hi: float, theta: float) -> float:
    """``int_0^hi`` of :func:`evaporation`, in closed form.

    The value is ``theta^2 [1 - e^-y (1 + y)]`` with ``y = hi/theta``.

    Parameters
    ----------
    hi
        Upper limit of the integral, in the unit of *theta*.
    theta
        The temperature parameter of the shape.

    Returns
    -------
    float
        The integral, in the unit of *theta* squared. It is 0.0 when ``theta <= 0``
        or ``hi <= 0``.
    """
    if theta <= 0.0 or hi <= 0.0:
        return 0.0
    y = hi / theta
    return theta * theta * (1.0 - math.exp(-y) * (1.0 + y))


def watt(e_out, a: float, b: float) -> np.ndarray:
    """LF=11 shape, ``exp(-E'/a) sinh(sqrt(b E'))``, not normalised.

    Parameters
    ----------
    e_out : array_like
        Outgoing energies ``E'``, in the unit of *a* (eV in kika).
    a
        The energy parameter of the exponential, in the unit of *e_out*.
    b
        The parameter inside the hyperbolic sine, in the inverse unit of *e_out*.
        The result is zero for ``a <= 0`` or ``b < 0``.

    Returns
    -------
    numpy.ndarray
        The shape at each of *e_out*, as a float array of the same shape.
    """
    e_out = np.asarray(e_out, dtype=float)
    if a <= 0.0 or b < 0.0:
        return np.zeros(e_out.shape)
    return np.exp(-e_out / a) * np.sinh(np.sqrt(b * e_out))


def watt_integral(hi: float, a: float, b: float) -> float:
    """``int_0^hi`` of :func:`watt`, by the closed form of ENDF-6 §5.1.1.5.

    Parameters
    ----------
    hi
        Upper limit of the integral, in the unit of *a*.
    a, b
        The parameters of the shape (*a* an energy, *b* its inverse).

    Returns
    -------
    float
        The integral, in the unit of *a* (the shape itself is dimensionless).
        It is 0.0 when ``a <= 0``, ``b < 0`` or ``hi <= 0``.
    """
    if a <= 0.0 or b < 0.0 or hi <= 0.0:
        return 0.0
    root = math.sqrt(a * b / 4.0)
    y = math.sqrt(hi / a)
    return (0.5 * math.sqrt(math.pi * b * a ** 3 / 4.0)
            * math.exp(a * b / 4.0)
            * (math.erf(y - root) + math.erf(y + root))
            - a * math.exp(-hi / a) * math.sinh(math.sqrt(b * hi)))


def _madland_nix_one(e_out: np.ndarray, ef: float, tm: float) -> np.ndarray:
    """One fragment's term ``g(E', E_F)`` of §5.1.1.6.

    ``g = [u2^1.5 E1(u2) - u1^1.5 E1(u1) + gamma(3/2, u2) - gamma(3/2, u1)]
    / (3 sqrt(E_F T_M))`` with ``u1,2 = (sqrt(E') -/+ sqrt(E_F))^2 / T_M``,
    ``E1`` the exponential integral and ``gamma`` the *lower* incomplete gamma
    function. Closed, so no quadrature: the docstring that kept LF=12
    undecoded ("needs a numerical double integral") was wrong about that.

    ``u1 = 0`` at ``E' = E_F`` makes ``u1^1.5 E1(u1)`` a ``0 * inf``; its limit
    is 0 and it is taken here rather than left to produce a NaN.
    """
    root_e = np.sqrt(e_out)
    root_f = math.sqrt(ef)
    u1 = (root_e - root_f) ** 2 / tm
    u2 = (root_e + root_f) ** 2 / tm
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        t1 = np.where(u1 > 0.0, u1 ** 1.5 * special.exp1(np.where(u1 > 0.0, u1, 1.0)), 0.0)
        t2 = np.where(u2 > 0.0, u2 ** 1.5 * special.exp1(np.where(u2 > 0.0, u2, 1.0)), 0.0)
    gamma32 = special.gamma(1.5)
    # From the side where the difference keeps its digits.
    lower = gamma32 * np.where(u1 > 1.5, special.gammaincc(1.5, u1) - special.gammaincc(1.5, u2),
                               special.gammainc(1.5, u2) - special.gammainc(1.5, u1))
    return (t2 - t1 + lower) / (3.0 * np.sqrt(ef * tm))


def madland_nix(e_out, efl: float, efh: float, tm: float) -> np.ndarray:
    """LF=12, the Madland-Nix spectrum: normalised to 1 over ``[0, inf)``.

    ``f(E') = [g(E', EFL) + g(E', EFH)] / 2``: the light and the heavy
    fragment, each a triangular distribution of temperatures up to ``T_M``.

    Parameters
    ----------
    e_out : array_like
        Outgoing energies ``E'``, in the unit of *efl*. Negative values give zero.
    efl, efh
        The average kinetic energy per nucleon of the light and the heavy fragment
        (``EFL`` and ``EFH`` of ENDF-6), in the unit of *e_out*.
    tm
        The maximum temperature ``T_M``, in the unit of *e_out*: a number, or an array
        that broadcasts with *e_out*. The result is zero everywhere when any of *tm*,
        *efl* or *efh* is not positive.

    Returns
    -------
    numpy.ndarray
        The density at each of *e_out*, in the inverse unit of *e_out*, as a float
        array of the same shape.
    """
    e_out = np.asarray(e_out, dtype=float)
    if np.any(np.asarray(tm) <= 0.0) or efl <= 0.0 or efh <= 0.0:
        return np.zeros(e_out.shape)
    clipped = np.maximum(e_out, 0.0)
    value = 0.5 * (_madland_nix_one(clipped, efl, tm) + _madland_nix_one(clipped, efh, tm))
    return np.where(e_out >= 0.0, value, 0.0)


def madland_nix_mean(efl: float, efh: float, tm: float) -> float:
    """``<E'>`` of :func:`madland_nix`: ``(EFL + EFH)/2 + 4/3 T_M``.

    The closed form of the first moment. It does not use the density, so it
    serves as a check on it.

    Parameters
    ----------
    efl, efh, tm
        As in :func:`madland_nix`.

    Returns
    -------
    float
        The mean outgoing energy, in the unit of the arguments. No argument is
        validated: the formula is applied as written.
    """
    return 0.5 * (efl + efh) + 4.0 * tm / 3.0


def madland_nix_upper(efh: float, tm: float, decades: float = 30.0) -> float:
    """An outgoing energy past which :func:`madland_nix` is negligible.

    The tail falls like ``exp(-u1)`` with ``u1 = (sqrt(E') - sqrt(EFH))^2/T_M``,
    so ``u1 = decades * ln 10`` puts the density ~``10**-decades`` below its
    peak scale. Only a grid choice: the law has no upper bound of its own.

    Parameters
    ----------
    efh, tm
        As in :func:`madland_nix`.
    decades
        How many powers of ten the tail has fallen by at the returned energy.

    Returns
    -------
    float
        The energy ``(sqrt(efh) + sqrt(decades ln(10) tm))^2``, in the unit of
        *efh*.
    """
    return (math.sqrt(efh) + math.sqrt(decades * math.log(10.0) * tm)) ** 2
