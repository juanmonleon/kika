"""ACER-like tabulation: evaluated distributions → Monte Carlo tables.

What a continuous-energy transport code samples is not what an evaluation
states. ACER (NJOY) turns Legendre series, laws and correlated forms into
tables in mu and E' with their cumulative; this package does the same on the
model, so any processed writer can use it -- the OpenMC HDF5 writer today, an
ACE writer if one comes. The format packages only serialise its output.

The forms it produces are GNDS's ``MonteCarlo_cdf`` ones (``xs_pdf_cdf1d``,
``energyAngularMC``, the Monte Carlo ``KalbachMann``) plus the two processed
laws with no GNDS node (``LevelEnergy``,
``DiscretePhotonEnergy``), filed under the
``MonteCarlo`` label.

A density that is negative somewhere is replaced by its positive part, normalised;
the conversion report says where and how much (:attr:`TabulationOptions.negative`).
"""
from .tables import NEGATIVE_POLICIES, TabulationOptions, normalisedTable, pdfTable, refine
from .angular import legendreDensity, muTable, tabulateAngular
from .energy import tabulateEnergy
from .incident import mapFunction2d
from .photon_lines import PhotonLines, lineLaws
from .kalbach import kalbachSlope, separationEnergy
from .correlated import tabulateAngularEnergy, tabulateEnergyAngular, tabulateKalbachMann
from .distribution import (MONTE_CARLO_LABEL, TabulationContext, isLevelMT, levelEnergy,
                           tabulateDistribution)

__all__ = ["TabulationOptions", "NEGATIVE_POLICIES", "refine", "normalisedTable", "pdfTable",
           "legendreDensity", "muTable", "tabulateAngular", "mapFunction2d", "tabulateEnergy",
           "kalbachSlope", "separationEnergy", "tabulateKalbachMann", "tabulateEnergyAngular",
           "tabulateAngularEnergy", "TabulationContext", "tabulateDistribution", "isLevelMT",
           "levelEnergy", "MONTE_CARLO_LABEL", "PhotonLines", "lineLaws"]
