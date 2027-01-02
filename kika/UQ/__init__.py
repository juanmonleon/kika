"""
Uncertainty Quantification (UQ) module for KIKA.

This module provides tools for uncertainty propagation and analysis
in Monte Carlo neutron transport calculations.
"""

from .fastTMC import fastTMC, fastTMC_batch, create_summary_table
from .sandwich import (
    sandwich_uncertainty_propagation,
    UncertaintyResult,
    UncertaintyContribution,
    filter_reactions_by_nuclide,
    filter_reactions_by_type
)
from .alignment import (
    AlignmentError, AlignmentReport, AlignmentResult, MissingCovarianceError,
    ParameterIndex, ParameterKey, PreparedCovariance, align_sensitivity_covariance,
    prepare_covariance,
)
from .similarity import (
    ReactionSimilarity, SimilarityResult, ZeroSimilarityVarianceError, similarity_ck,
)
from .convergence import convergence_analysis
from .normality import normality_tests, histogram_data, qq_plot_data
from .tmc_table import TMCColumn, TMCReport, TMCTable, read_tmc_table, suggest_pairs

__all__ = [
    'fastTMC',
    'fastTMC_batch',
    'create_summary_table',
    'sandwich_uncertainty_propagation',
    'UncertaintyResult',
    'UncertaintyContribution',
    'filter_reactions_by_nuclide',
    'filter_reactions_by_type',
    'AlignmentError', 'MissingCovarianceError', 'AlignmentReport', 'AlignmentResult',
    'ParameterKey', 'ParameterIndex', 'PreparedCovariance',
    'align_sensitivity_covariance', 'prepare_covariance',
    'ReactionSimilarity', 'SimilarityResult', 'ZeroSimilarityVarianceError', 'similarity_ck',
    'convergence_analysis',
    'normality_tests',
    'histogram_data',
    'qq_plot_data',
    'TMCColumn', 'TMCReport', 'TMCTable', 'read_tmc_table', 'suggest_pairs',
]
