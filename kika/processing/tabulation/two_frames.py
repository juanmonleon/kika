"""Laws of the centre of mass written as joint tables in the laboratory.

ENDF-6 gives the energies of File 5 in the laboratory, and File 4 may still state the
cosine of the same neutrons in the centre of mass. A transport code has one frame for
both, so the pair becomes a joint table in the laboratory: the stated energy and, at each
one, the laboratory cosine of an emission isotropic in the centre of mass. The N-body phase
space, whole in the centre of mass, has a joint table too where another product of its
reaction is stated in the laboratory.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .incident import betweenEnergies
from .joint import servedCosines
from .tables import TabulationOptions, pdfTable, refine

__all__ = ["PhaseSpace", "TwoFrames", "tabulateJoint"]

#: The laboratory cosines of the joint density, closer towards 1, where slow neutrons go.
COSINES = 1.0 - 2.0 * np.linspace(1.0, 0.0, 97) ** 4
#: Outgoing energies added, in units of that of a neutron at rest in the centre of mass.
_AROUND = np.concatenate([1.0 - np.geomspace(1e-3, 0.98, 24), 1.0 + np.geomspace(1e-3, 30.0, 32)])
#: Part of its peak below which the density of the energy may miss ``rtol``.
SPECTRUM_FLOOR = 1e-3
#: The parts of ``rtol`` of the cosine table of a node, of the nodes of one incident energy and of the tables
#: between two: what a reader makes of the three together stays under the half.
COSINE_SHARE, NODE_SHARE, INCIDENT_PART = 0.12, 0.36, 0.7
#: Where two joint cumulatives are compared: square roots of the fraction of the largest energy.
_FRACTIONS = np.linspace(0.0, 1.0, 257)


def _m():
    from kika.nuclear_data import model

    return model


class TwoFrames:
    """A parametrised ``P(E'|E)`` in the laboratory whose cosine is isotropic in the centre of mass.

    ``awr`` is the mass of the target in neutron masses.
    """

    cosines = COSINES

    def __init__(self, law, awr: float):
        self.law, self.awr = law, awr
        self.incidentEnergies, self.spectrum = law.incidentEnergies, law.evaluate

    def _speed(self, energy: float) -> float:
        """The square root of the energy a neutron at rest in the centre of mass has."""
        return np.sqrt(energy) / (self.awr + 1.0)

    def seeds(self, energy: float, count: int):
        return self.law.outgoingGrid(energy, count)

    def around(self, energy: float):
        return self._speed(energy) ** 2 * _AROUND

    def density(self, energy: float, eOut):
        """The density of the laboratory cosine (columns) at laboratory energies (rows), and the share that can occur.

        The centre-of-mass cosine is ``(s mu - V) / sqrt(s^2 + V^2 - 2 V s mu)``: its derivative
        is the density, and part of [-1, 1] is out of reach.
        """
        speed = self._speed(energy)
        s = np.sqrt(np.maximum(eOut, 1e-12 * speed ** 2))[:, None]
        root = np.sqrt(np.maximum(s * s + speed ** 2 - 2.0 * speed * s * COSINES, 1e-30 * speed ** 2))
        density = s * s * np.abs(s - speed * COSINES) / (2.0 * root ** 3)
        slow = s[:, 0] < speed
        share = np.where(slow, (1.0 - np.sqrt(np.maximum(1.0 - (s[:, 0] / speed) ** 2, 0.0))) / 2.0, 1.0)
        return density, share

    def cumulative(self, energy: float, eOut, mu):
        """The cumulative at the laboratory cosines ``mu``, for each outgoing energy."""
        speed = self._speed(energy)
        s = np.sqrt(np.maximum(eOut, 1e-300))[..., None]
        cm = (s * mu - speed) / np.sqrt(np.maximum(s * s + speed ** 2 - 2.0 * speed * s * mu, 1e-300))
        top = -np.sqrt(np.maximum(1.0 - (s / speed) ** 2, 0.0))
        slow = s < speed
        whole = np.where(slow, 2.0 * (top + 1.0), 2.0)
        value = np.where(slow & (mu > s / speed), 2.0 * (top + 1.0) - (cm + 1.0), cm + 1.0)
        return value / np.where(whole > 0, whole, 1.0)


class PhaseSpace:
    """The N-body phase space in the laboratory, ENDF-6 eq. 6.25, between two incident energies (eV).

    ``number`` bodies of total mass ``total``, a product of mass ``awp`` and a target of mass
    ``awr``, in neutron masses, in a reaction of ``Q`` eV.
    """

    cosines = np.union1d(np.linspace(-1.0, 1.0, 193), COSINES)

    def __init__(self, number: int, total: float, awp: float, awr: float, Q: float, low: float, high: float):
        self.power, self.awr, self.Q = 1.5 * number - 4.0, awr, Q
        self.part, self.star = (total - awp) / total, awp / (awr + 1.0) ** 2
        self.low, self.high = low, high

    def incidentEnergies(self):
        return np.array([self.low, self.high])

    def _limits(self, energy: float):
        """``(E*, E_max)``: the energy of the product at rest in the centre of mass, and its largest one there."""
        top = self.part * (self.awr / (self.awr + 1.0) * energy + self.Q)
        if not top > 0:
            raise ValueError(f"no phase space at {energy:g} eV, below the threshold")
        return self.star * energy, top

    def seeds(self, energy: float, count: int):
        star, top = np.sqrt(self._limits(energy))
        return np.union1d(np.linspace(0.0, star + top, count) ** 2, [(star - top) ** 2, star ** 2])

    def around(self, energy: float):
        return np.empty(0)

    def _bracket(self, energy: float, eOut):
        """``(E_max - E* - E', 2 sqrt(E* E'))``: what is left of the largest energy is linear in the cosine."""
        star, top = self._limits(energy)
        eOut = np.asarray(eOut, dtype=float)
        return top - star - eOut, 2.0 * np.sqrt(star * np.maximum(eOut, 0.0))

    def spectrum(self, energy: float, eOut):
        from math import gamma

        c, b = self._bracket(energy, eOut)
        p, top = self.power, self._limits(energy)[1]
        above, below = (np.maximum(v, 0.0) ** (p + 1.0) for v in (c + b, c - b))
        small = b <= 1e-6 * top
        inside = np.where(small, 2.0 * np.maximum(c, 0.0) ** p, (above - below) / ((p + 1.0) * np.where(small, 1.0, b)))
        norm = 2.0 * gamma(1.5) * gamma(p + 1.0) / gamma(p + 2.5) * top ** (p + 1.5)
        return np.sqrt(np.maximum(eOut, 0.0)) * inside / norm

    def density(self, energy: float, eOut):
        c, b = self._bracket(energy, eOut)
        left = np.maximum(c[:, None] + b[:, None] * self.cosines, 0.0) ** self.power
        closed = ~np.any(left > 0, axis=1)
        left[closed, -1] = 1.0
        return left, np.ones(len(c))

    def cumulative(self, energy: float, eOut, mu):
        c, b = (v[..., None] for v in self._bracket(energy, eOut))
        p = self.power + 1.0
        top, whole = self._limits(energy)[1], np.maximum(c + b, 0.0) ** p
        low = np.maximum(c - b, 0.0) ** p
        flat = (b <= 1e-6 * top) | (whole <= low)
        value = (np.maximum(c + b * mu, 0.0) ** p - low) / np.where(flat, 1.0, whole - low)
        return np.where(flat, (1.0 + mu) / 2.0, value)


def _jointDensity(law, energy: float, eOut):
    from kika.algebra import integration_weights
    from kika.algebra.laws import LINLIN

    density, share = law.density(energy, eOut)
    whole = density @ integration_weights(law.cosines, LINLIN)
    return law.spectrum(energy, eOut)[:, None] * density / whole[:, None], share


def tabulateJoint(law, options: TabulationOptions):
    """``(EnergyAngularMC, share)`` of a law whose joint density in the laboratory is known.

    Parameters
    ----------
    law : TwoFrames or PhaseSpace
        The law, with its density in the laboratory.
    options : TabulationOptions
        Half of ``rtol`` bounds the joint cumulative, at each incident energy and
        between two of them.

    Returns
    -------
    tuple
        The tables, in the laboratory, and the largest share of centre-of-mass cosines, over the
        spectrum of one incident energy, that no emission reaches: they are left out and the
        rest normalised.

    Raises
    ------
    ValueError
        If the law has no outgoing energy at one of its incident energies, or
        ``options.maxPoints`` outgoing energies do not keep the joint distribution.
    """
    from kika.algebra import integral, thin_common_grid
    from kika.algebra.laws import LINLIN

    m = _m()
    grid, mu = _FRACTIONS ** 2, law.cosines

    def state(energy):
        energy = float(energy)
        seeds = law.seeds(energy, options.energySeeds)
        if seeds.size < 2:
            raise ValueError(f"no outgoing energy at {energy:g} eV, below the threshold of the law")
        x = seeds[-1] * grid
        density, share = _jointDensity(law, energy, x)
        cells = (density[1:, 1:] + density[:-1, 1:] + density[1:, :-1] + density[:-1, :-1]) / 4.0
        joint = np.cumsum(np.cumsum(cells * np.diff(x)[:, None] * np.diff(mu), axis=0), axis=1)
        p = law.spectrum(energy, x)
        out = 1.0 - integral(x, p * share, LINLIN) / integral(x, p, LINLIN)
        return SimpleNamespace(outerDomainValue=energy, seeds=seeds,
                               joint=joint / joint[-1, -1], out=float(out))

    def misses(a, b, middle):
        r = (middle.outerDomainValue - a.outerDomainValue) / (b.outerDomainValue - a.outerDomainValue)
        return float(np.max(np.abs((1.0 - r) * a.joint + r * b.joint - middle.joint)))

    states = betweenEnergies(state, [state(E) for E in law.incidentEnergies()],
                             replace(options, rtol=INCIDENT_PART * options.rtol), misses=misses)
    tight = replace(options, atol=options.rtol * SPECTRUM_FLOOR)
    slopes = np.vstack([np.zeros(len(mu)), np.cumsum(np.diff(mu)[:, None] * (
        np.eye(len(mu))[1:] + np.eye(len(mu))[:-1]) / 2.0, axis=0)]).T
    spectra, angular = [], []
    for at in states:
        energy = at.outerDomainValue
        x = refine(lambda e: law.spectrum(energy, e), at.seeds, tight)[0]
        around = law.around(energy)
        x = np.union1d(x, around[around < x[-1]])
        x, density, shapes = servedCosines(x, _jointDensity(law, energy, x)[0], slopes,
                                           NODE_SHARE * options.rtol, options.maxPoints)
        spectra.append(pdfTable(x, density @ slopes[:, -1], options=options, outer=energy)[0])
        cosines = []
        for eOut, shape in zip(x, shapes):
            shape = shape if shape.any() else np.full(len(mu), 0.5)
            kept = thin_common_grid(mu, shape[None, :], rtol=0.0,
                                    atol=COSINE_SHARE * options.rtol * float(shape.max()))
            cosines.append(pdfTable(mu[kept], shape[kept], options=options, outer=eOut)[0])
        angular.append(m.XYs2d(function1ds=cosines, outerDomainValue=energy))
    return m.EnergyAngularMC(energy=m.XYs2d(function1ds=spectra), energyAngular=m.XYs3d(function2ds=angular),
                             label="MonteCarlo", productFrame=m.Frame.lab), max(at.out for at in states)
