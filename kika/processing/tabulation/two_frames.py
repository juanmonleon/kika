"""An energy stated in the laboratory with a cosine stated in the centre of mass.

ENDF-6 gives the energies of File 5 in the laboratory, and File 4 may still state the
cosine of the same neutrons in the centre of mass. A transport code has one frame for
both, so the pair becomes a joint table in the laboratory: the stated energy and, at each
one, the laboratory cosine of an emission isotropic in the centre of mass.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .incident import betweenEnergies
from .joint import servedCosines
from .tables import TabulationOptions, pdfTable, refine

__all__ = ["tabulateTwoFrames"]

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


def _cosineDensity(eOut, speed: float):
    """The density of the laboratory cosine (columns) at laboratory energies (rows), and the share that can occur.

    ``speed`` is the square root of the energy a neutron at rest in the centre of mass has. The
    centre-of-mass cosine is ``(s mu - V) / sqrt(s^2 + V^2 - 2 V s mu)``: its derivative is the density,
    and part of [-1, 1] is out of reach.
    """
    s = np.sqrt(np.maximum(eOut, 1e-12 * speed ** 2))[:, None]
    root = np.sqrt(np.maximum(s * s + speed ** 2 - 2.0 * speed * s * COSINES, 1e-30 * speed ** 2))
    density = s * s * np.abs(s - speed * COSINES) / (2.0 * root ** 3)
    slow = s[:, 0] < speed
    share = np.where(slow, (1.0 - np.sqrt(np.maximum(1.0 - (s[:, 0] / speed) ** 2, 0.0))) / 2.0, 1.0)
    return density, share


def _jointDensity(law, energy: float, speed: float, eOut):
    from kika.algebra import integration_weights
    from kika.algebra.laws import LINLIN

    density, share = _cosineDensity(eOut, speed)
    whole = density @ integration_weights(COSINES, LINLIN)
    return law.evaluate(energy, eOut)[:, None] * density / whole[:, None], share


def tabulateTwoFrames(law, awr: float, options: TabulationOptions):
    """``(EnergyAngularMC, share)`` of a laboratory energy law whose cosine is isotropic in the centre of mass.

    Parameters
    ----------
    law
        A parametrised ``P(E'|E)`` in the laboratory.
    awr : float
        Mass of the target in neutron masses.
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
    grid = _FRACTIONS ** 2

    def state(energy):
        energy = float(energy)
        seeds = law.outgoingGrid(energy, options.energySeeds)
        if seeds.size < 2:
            raise ValueError(f"no outgoing energy at {energy:g} eV, below the threshold of the law")
        speed = np.sqrt(energy) / (awr + 1.0)
        x = seeds[-1] * grid
        density, share = _jointDensity(law, energy, speed, x)
        cells = (density[1:, 1:] + density[:-1, 1:] + density[1:, :-1] + density[:-1, :-1]) / 4.0
        joint = np.cumsum(np.cumsum(cells * np.diff(x)[:, None] * np.diff(COSINES), axis=0), axis=1)
        p = law.evaluate(energy, x)
        out = 1.0 - integral(x, p * share, LINLIN) / integral(x, p, LINLIN)
        return SimpleNamespace(outerDomainValue=energy, seeds=seeds, speed=speed,
                               joint=joint / joint[-1, -1], out=float(out))

    def misses(a, b, middle):
        r = (middle.outerDomainValue - a.outerDomainValue) / (b.outerDomainValue - a.outerDomainValue)
        return float(np.max(np.abs((1.0 - r) * a.joint + r * b.joint - middle.joint)))

    states = betweenEnergies(state, [state(E) for E in law.incidentEnergies()],
                             replace(options, rtol=INCIDENT_PART * options.rtol), misses=misses)
    tight = replace(options, atol=options.rtol * SPECTRUM_FLOOR)
    slopes = np.vstack([np.zeros(len(COSINES)), np.cumsum(np.diff(COSINES)[:, None] * (
        np.eye(len(COSINES))[1:] + np.eye(len(COSINES))[:-1]) / 2.0, axis=0)]).T
    spectra, angular = [], []
    for at in states:
        energy = at.outerDomainValue
        x = refine(lambda e: law.evaluate(energy, e), at.seeds, tight)[0]
        around = at.speed ** 2 * _AROUND
        x = np.union1d(x, around[around < x[-1]])
        x, density, shapes = servedCosines(x, _jointDensity(law, energy, at.speed, x)[0], slopes,
                                           NODE_SHARE * options.rtol, options.maxPoints)
        spectra.append(pdfTable(x, density @ slopes[:, -1], options=options, outer=energy)[0])
        cosines = []
        for eOut, shape in zip(x, shapes):
            shape = shape if shape.any() else np.full(len(COSINES), 0.5)
            kept = thin_common_grid(COSINES, shape[None, :], rtol=0.0,
                                    atol=COSINE_SHARE * options.rtol * float(shape.max()))
            cosines.append(pdfTable(COSINES[kept], shape[kept], options=options, outer=eOut)[0])
        angular.append(m.XYs2d(function1ds=cosines, outerDomainValue=energy))
    return m.EnergyAngularMC(energy=m.XYs2d(function1ds=spectra), energyAngular=m.XYs3d(function2ds=angular),
                             label="MonteCarlo", productFrame=m.Frame.lab), max(at.out for at in states)
