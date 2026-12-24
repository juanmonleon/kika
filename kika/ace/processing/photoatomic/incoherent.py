"""The energy an incoherent collision deposits when the electron it strikes is bound and moving.

The collision is the one transport codes sample: the angle of a free electron weighted by
the incoherent scattering function; a subshell and a momentum p_z with density
N_i J_i(p_z) E'/E, over the momenta that leave the photon at least the subshell's binding
energy below E (impulse approximation, with the acceptance of ``compton_doppler`` of
OpenMC 0.16.0); then the relaxation of the vacancy. The mean is integrated.
"""
from __future__ import annotations

import numpy as np

from kika.algebra import LINLIN, evaluate

__all__ = ["bindingShift"]

#: The momentum of an electron, in units of m_e c, per atomic unit of momentum (CODATA 2022).
FINE_STRUCTURE = 7.2973525643e-3
_ANGLES = np.polynomial.legendre.leggauss(64)
#: Two-point Gauss-Legendre on [0, 1]; each point has weight 1/2.
_PAIR = 0.5 + np.array([-0.5, 0.5]) / np.sqrt(3.0)


def _energyRatio(k, turn, momenta):
    """E'/E of a photon of energy k m_e c² turned by 1 − μ = ``turn`` off an electron of ``momenta`` (atomic units)."""
    p = momenta * FINE_STRUCTURE
    f, square = 1.0 + k * turn, p * p
    root = np.sqrt((k * turn) ** 2 + 2.0 * f * turn - square * turn * (2.0 - turn))
    return (f - square * (1.0 - turn) + p * root) / (f * f - square)


def _shift(energy, restEnergy, scattering, shells, xray, momenta, density):
    k = energy / restEnergy
    # Even steps of ln(E/E'), so that forward angles are resolved at high energies.
    f = np.exp(0.5 * np.log1p(2.0 * k) * (1.0 + _ANGLES[0]))
    turn = (f - 1.0) / k
    weight = _ANGLES[1] * (f + 1.0 / f - turn * (2.0 - turn)) / f * scattering(energy, turn)

    left, width = momenta[:-1], np.diff(momenta)
    ratio = _energyRatio(k, turn[:, None, None], left[:, None] + width[:, None] * _PAIR)
    norm, kept, rays = np.zeros((3, turn.size))
    rows = np.arange(turn.size)
    for shell, line, j in zip(shells, xray, density):
        loss = shell.bindingEnergy
        if energy <= loss:
            continue
        top = energy - loss
        last = (top * k * turn - loss) / np.sqrt(2.0 * energy * top * turn + loss ** 2) / FINE_STRUCTURE
        whole = np.clip(np.searchsorted(momenta, last, side="right") - 1, 0, width.size)
        q = j * ratio
        running = np.zeros((2, turn.size, width.size + 1))
        np.cumsum(q.sum(axis=2), axis=1, out=running[0, :, 1:])
        np.cumsum((q * ratio).sum(axis=2), axis=1, out=running[1, :, 1:])
        each, twice = running[:, rows, whole]
        part = np.minimum(whole, width.size - 1)
        open_ = np.clip(last - left[part], 0.0, None) * (whole < width.size)
        at = left[part][:, None] + open_[:, None] * _PAIR
        r = _energyRatio(k, turn[:, None], at)
        q = 0.25 * shell.electrons * open_[:, None] * evaluate(shell.pz, shell.pdf, LINLIN, np.abs(at), "hold") * r
        each, twice = each + q.sum(axis=1), twice + (q * r).sum(axis=1)
        norm += each
        kept += twice
        rays += each * line
    live = (norm > 0.0) & (weight > 0.0)
    if not live.any():
        return np.nan
    norm, seen = norm[live], weight[live]
    bound = (seen * (kept[live] + rays[live] / energy) / norm).sum() / seen.sum()
    return (weight / f).sum() / weight.sum() - bound


def bindingShift(energies, restEnergy, scattering, shells, xray) -> np.ndarray:
    """What binding and motion add to the fraction of E a collision deposits, at each of ``energies``.

    Parameters
    ----------
    energies : numpy.ndarray
        Photon energies in eV, positive.
    restEnergy : float
        The rest energy of the electron in eV.
    scattering : callable
        ``scattering(energy, turn)`` is the incoherent scattering function at 1 − μ = ``turn``.
    shells : list of ComptonShell
        The Compton shells, all on one momentum grid.
    xray : list of float
        The mean energy, in eV, of the x-rays that follow a vacancy in each shell.

    Returns
    -------
    numpy.ndarray
        The deposit per collision less that of a free electron at rest, over E. NaN where
        no electron can be struck.
    """
    half = shells[0].pz
    momenta = np.concatenate((-half[:0:-1], half))
    at = momenta[:-1, None] + np.diff(momenta)[:, None] * _PAIR
    # A profile is normalised on p_z ≥ 0 (a half) and each point has half the panel (a half).
    density = [0.25 * s.electrons * np.diff(momenta)[:, None] * evaluate(s.pz, s.pdf, LINLIN, np.abs(at), "hold")
               for s in shells]
    return np.array([_shift(e, restEnergy, scattering, shells, xray, momenta, density) for e in energies])
