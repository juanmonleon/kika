"""Two-body kinematics beyond a level law: primary capture photons and light residuals.

After a capture that emits one photon, the photon's energy in the laboratory and the
residual's follow from relativistic kinematics (ENDF-6 §6.3.2). A photon line has one constant
and the slope ``A/(A+1)``, and an incident-energy law for the residual is linear, so the
photon is exact at low energy only and the residual gets a table.
"""
from __future__ import annotations

import copy

import numpy as np

from kika._constants import NEUTRON_MASS_MEV

__all__ = ["lessRecoil", "primaryPhotonError", "captureResidual", "captureResidualError",
           "mirrored"]

_NEUTRON = NEUTRON_MASS_MEV * 1.0e6
#: Relative error of a chord between two incident energies of the residual's energy.
_CHORD = 1.0e-3
#: Half width of the residual's table relative to its energy: one energy, stated as a density.
_HALF_WIDTH = 1.0e-6


def _m():
    from kika.nuclear_data import model

    return model


def lessRecoil(binding: float, awr: float) -> float:
    """A primary photon's energy at zero incident energy (eV), from the binding energy (eV)."""
    q = float(binding)
    return q - q * q / (2.0 * (float(awr) + 1.0) * _NEUTRON)


def _capture(E, photon: float, awr: float):
    """``(k, T, gamma, beta)``: the photon's and the residual's centre-of-mass energies (eV) and the boost."""
    E = np.asarray(E, dtype=float)
    M = float(awr) * _NEUTRON
    s = (M + _NEUTRON) ** 2 + 2.0 * M * E
    residual = np.sqrt((M + _NEUTRON) ** 2 - 2.0 * photon * (M + _NEUTRON))
    k = (s - residual * residual) / (2.0 * np.sqrt(s))
    T = k * k / (np.sqrt(k * k + residual * residual) + residual)
    total = E + _NEUTRON + M
    return k, T, total / np.sqrt(s), np.sqrt(E * (E + 2.0 * _NEUTRON)) / total


def primaryPhotonError(photon: float, awr: float, energies) -> tuple:
    """``(largest relative error, incident energy, Doppler half width there)`` of a primary line.

    The line is ``photon + A/(A+1) E``; the reference is the mean laboratory energy of a
    photon emitted isotropically in the centre of mass.
    """
    E = np.atleast_1d(np.asarray(energies, dtype=float))
    k, _, gamma, beta = _capture(E, photon, awr)
    error = np.abs((photon + float(awr) / (float(awr) + 1.0) * E) / (gamma * k) - 1.0)
    i = int(np.argmax(error))
    return float(error[i]), float(E[i]), float(beta[i])


def captureResidual(photon: float, awr: float, lo: float, hi: float):
    """The centre-of-mass energy of a capture's residual as tables at incident energies from ``lo`` to ``hi``.

    Each table is one energy; the incident energies are those a transport code needs to
    interpolate it linearly to ``1e-3``.
    """
    from kika.algebra import refine

    m = _m()

    def energy(E, owner=None):
        return _capture(E, photon, awr)[1]

    ends = np.array([float(lo), float(hi)])
    nodes = refine(ends, energy(ends), energy, lambda actual, chord: np.abs(chord / actual - 1.0) / _CHORD)
    tables = []
    for E, T in zip(nodes.x, nodes.y):
        a, b = T * (1.0 - _HALF_WIDTH), T * (1.0 + _HALF_WIDTH)
        p = 1.0 / (b - a)
        tables.append(m.Xs_pdf_cdf1d(xs=np.array([a, b]), pdf=np.array([p, p]), cdf=np.array([0.0, 1.0]),
                                     interpolation=m.Interpolation.flat, outerDomainValue=float(E)))
    return m.XYs2d(function1ds=tables, label="MonteCarlo")


def captureResidualError(photon: float, awr: float, awp: float, E: float) -> float:
    """Relative error of the residual's mean laboratory energy at ``E`` (eV) as a transport code reads it.

    Transport codes take a centre-of-mass energy to the laboratory without relativity.
    """
    A, M = float(awr), (float(awr) + 1.0) * _NEUTRON
    _, T, gamma, _ = _capture(E, photon, awr)
    rest = np.sqrt(M * M - 2.0 * photon * M)
    exact = gamma * T + (gamma - 1.0) * rest
    return float(abs((T + float(awp) * E / (A + 1.0) ** 2) / exact - 1.0))


def mirrored(angular):
    """``P(mu|E)`` of the other body of a two-body reaction: ``mu -> -mu``."""
    m = _m()
    if angular is None or isinstance(angular, m.Isotropic2d):
        return angular

    def flip(f):
        g = copy.copy(f)
        if isinstance(f, m.Legendre):
            g.coefficients = np.array(f.coefficients, dtype=float)
            g.coefficients[1::2] *= -1.0
        elif isinstance(f, m.Regions1d):
            g.function1ds = [flip(r) for r in reversed(list(f.function1ds))]
        else:
            x, y = np.asarray(f.xs, dtype=float), np.asarray(f.ys, dtype=float)
            g.xs = -x[::-1]
            g.ys = np.append(y[-2::-1], y[-1]) if f.interpolation == m.Interpolation.flat else y[::-1].copy()
        return g

    from .incident import mapFunction2d

    return mapFunction2d(angular, lambda f, k: flip(f))
