"""Outgoing-energy distributions P(E'|E) → what a Monte Carlo library stores.

=====================================  =========================================
evaluated form                         processed form
=====================================  =========================================
table per incident energy (MF5 LF=1,   the same points, normalised, with the
MF6 LAW=1 NA=0, MF15)                  cumulative (``xs_pdf_cdf1d``), the discrete
                                       lines first (:mod:`.photon_lines`); between
                                       energies, :mod:`.incident`
Maxwell (LF=7), evaporation (LF=9),    kept: OpenMC samples them analytically
Watt (LF=11)                           (``maxwell``, ``evaporation``, ``watt``)
general evaporation (LF=5),            tabulated on an adaptive grid in E' at the
Madland-Nix (LF=12)                    parameters' incident energies, and for
                                       LF=12 between them (OpenMC's C++ samples
                                       neither)
discreteGamma / primaryGamma           :class:`DiscretePhotonEnergy` (ACE law 2,
                                       LP = 0 / 2)
NBodyPhaseSpace                        kept (``nbody``)
=====================================  =========================================

A ``weightedFunctionals`` is split by :mod:`.distribution` into a mixture,
one term per functional.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence, Tuple

import numpy as np

from .angular import _linlinXY
from .incident import betweenEnergies, forUnitBase, mapFunction2d
from .photon_lines import commonLines
from .tables import TabulationOptions, pdfTable, refine

__all__ = ["tabulateEnergy"]

#: Part of its peak below which the density of a Madland-Nix spectrum may miss ``rtol``.
SPECTRUM_FLOOR = 5e-9
#: Shares of ``rtol`` for the chord and, at that floor, for the absolute term; the normalisation takes the rest.
SPECTRUM_SHARES = (0.9, 0.04)


def _m():
    from kika.nuclear_data import model

    return model


def _tableAt(function, options, clipped):
    x, y, histogram = _linlinXY(function)
    table, wasClipped = pdfTable(x, y, histogram=histogram, options=options, outer=function.outerDomainValue,
                                 what=f"P(E'|E={function.outerDomainValue:g} eV)")
    clipped[0] += wasClipped
    return table


def _histogramLaw(law) -> bool:
    """A general evaporation whose g(x) is one histogram (flat) table."""
    m = _m()
    g = getattr(law, "g", None)
    return (isinstance(law, m.GeneralEvaporation) and isinstance(g, m.XYs1d)
            and getattr(g, "interpolation", None) == m.Interpolation.flat)


def _tabulateLaw(law, options: TabulationOptions, incident: Optional[Sequence[float]] = None):
    """A parametrised spectrum → an XYs2d of xs_pdf_cdf1d on adaptive outgoing grids."""
    m = _m()
    energies = law.incidentEnergies() if incident is None else np.asarray(incident, dtype=float)
    if isinstance(law, m.MadlandNix):
        relative, absolute = (share * options.rtol for share in SPECTRUM_SHARES)
        tight = replace(options, rtol=relative, atol=absolute * SPECTRUM_FLOOR)

        def tableAt(energy):
            top = law.outgoingGrid(float(energy), 3)[-1]
            # the density starts as sqrt(E'): equal ratios down to where it is under the absolute term
            low = tight.atol ** 2
            count = int(np.ceil(-np.log(low) / np.sqrt(32.0 * relative)))
            x, y = refine(lambda e: law.evaluate(float(energy), e),
                          np.append(0.0, top * np.geomspace(low, 1.0, count)), tight)
            return pdfTable(x, y, options=options, outer=energy, what=f"MadlandNix at {energy:g} eV")[0]

        return m.XYs2d(function1ds=betweenEnergies(tableAt, [tableAt(E) for E in energies], options),
                       label="MonteCarlo")
    tables = []
    for energy in energies:
        seeds = law.outgoingGrid(float(energy), options.energySeeds)
        if seeds.size < 2:
            # Below the law's support: a spectrum concentrated at E' = 0.
            seeds = np.array([0.0, max(float(energy) * 1e-9, 1e-11)])
            table, _ = pdfTable(seeds, [1.0, 1.0], histogram=True, options=options, outer=energy)
            tables.append(table)
            continue
        if _histogramLaw(law):
            # g(x) is a histogram (LF=5 with INT=1: delayed-neutron spectra):
            # P(E'|E) = g(E'/theta)/theta is itself a histogram on theta*x_i,
            # written exactly as one. A lin-lin refinement of its steps never
            # converges (ACER also writes these as histograms).
            mids = 0.5 * (seeds[:-1] + seeds[1:])
            y = np.append(law.evaluate(float(energy), mids), 0.0)
            table, _ = pdfTable(seeds, y, histogram=True, options=options, outer=energy,
                                what=f"{type(law).__name__} at {energy:g} eV")
            tables.append(table)
            continue
        x, y = refine(lambda e: law.evaluate(float(energy), e), seeds, options)
        table, _ = pdfTable(x, y, options=options, outer=energy, what=f"{type(law).__name__} at {energy:g} eV")
        tables.append(table)
    return m.XYs2d(function1ds=tables, label="MonteCarlo")


def tabulateEnergy(form, options: TabulationOptions = TabulationOptions(), *, awr: float = None,
                   lines=None, cartesian: bool = True, what: str = "P(E'|E)") -> Tuple[object, int]:
    """``P(E'|E)`` → ``(processed form, number of tables clipped)``.

    Parameters
    ----------
    form
        The evaluated outgoing-energy law: a tabulated ``XYs2d`` or ``Regions2d``
        (energies in eV), a Maxwell, evaporation or Watt law (kept), a general
        evaporation or Madland-Nix law (tabulated), a discrete or primary photon, an
        N-body phase space or an already processed ``LevelEnergy`` or
        ``DiscretePhotonEnergy`` (kept).
    options : TabulationOptions
        Default ``TabulationOptions()``.
    awr
        Target mass ratio. Required for a primary photon (ValueError otherwise);
        a discrete photon without it gets 0.
    lines : PhotonLines or None
        Which line each leading point of a table is. None means none.
    cartesian
        An INT=2 between incident energies interpolates at a fixed outgoing energy;
        False reads it by unit base.
    what
        Name of the law, used in error messages.

    Returns
    -------
    tuple
        ``(processed form, clipped)``: the form to store and the number of tables
        that had negative densities set to zero (0 for the forms that are kept or
        tabulated from a law).

    Raises
    ------
    ValueError
        If a primary photon has no *awr*, a table cannot be made (see
        :func:`normalisedTable` and :func:`refine`), or the law between incident
        energies has no tabulation (:mod:`.incident`).
    TypeError
        If the energy distribution is of a type with no tabulation.
    """
    m = _m()
    clipped = [0]
    if isinstance(form, (m.XYs2d, m.Regions2d)):
        if lines is None:
            tables = mapFunction2d(form, lambda f, k: _tableAt(f, options, clipped))
        else:
            common, clipped[0] = commonLines(form, lines, options)
            tables = mapFunction2d(form, lambda f, k: common[k])
        return forUnitBase(tables, options, cartesian=cartesian, what=what), clipped[0]
    if isinstance(form, (m.SimpleMaxwellianFission, m.Evaporation, m.Watt)):
        return form, 0
    if isinstance(form, (m.GeneralEvaporation, m.MadlandNix)):
        return _tabulateLaw(form, options), 0
    if isinstance(form, m.DiscreteGamma):
        return m.DiscretePhotonEnergy(primaryFlag=0, energy=float(form.value),
                                      atomicWeightRatio=float(awr or 0.0)), 0
    if isinstance(form, m.PrimaryGamma):
        if awr is None:
            raise ValueError("a primary photon needs the atomic weight ratio")
        return m.DiscretePhotonEnergy(primaryFlag=2, energy=float(form.value),
                                      atomicWeightRatio=float(awr)), 0
    if isinstance(form, (m.NBodyPhaseSpace, m.LevelEnergy, m.DiscretePhotonEnergy)):
        return form, 0
    raise TypeError(f"no tabulation for an energy distribution of type {type(form).__name__}")
