"""
Nuclear data processing: the steps NJOY performs, on kika's model.

Each module cites the NJOY routine it follows; code translated from NJOY2016 is
listed in ``NOTICE``.

Format-independent processing. Most steps take the canonical types from
``kika.nuclear_data`` (and the model); some take plain arrays or file paths.  Each submodule implements one processing step:

- ``resonances``      — resonance reconstruction on the model (MF2 → pointwise σ);
  its end-to-end entry for an ENDF-6 tape is ``kika.endf.reconstruct_endf``
- ``njoy_reconstruct`` — the same through NJOY RECONR, chosen explicitly
"""

from .resonances import (
    ENGINE_VERSION,
    REJECTION_CATEGORIES,
    ReconstructionConvergenceError,
    ReconstructionOptions,
    UnsupportedResonanceError,
    native_available,
)
from .njoy_reconstruct import (
    NjoyReconstructError,
    njoy_reconstruct,
    njoy_reconstruct_stream,
)
from .multigroup import (
    WeightingFunction,
    compute_rebin_operator,
    collapse_covariance,
    relative_to_absolute,
    absolute_to_relative,
)
from .group_averaging import resonance_group_average, resonance_window_average
from .derived_covariance import resolve_derived_covariance
from .njoy_pendf_cache import (
    DEFAULT_PENDF_CACHE_DIR,
    NjoyNotFoundError,
    attach_pendf,
    find_njoy_executable,
    pointwise_cross_sections,
    pointwise_cross_sections_from_suite,
    suite_reconstruction_cached,
    mf33_needs_pendf,
    get_or_create_pendf,
    read_pendf_mf3_sections,
)

__all__ = [
    "ReconstructionOptions",
    "UnsupportedResonanceError",
    "ReconstructionConvergenceError",
    "REJECTION_CATEGORIES",
    "ENGINE_VERSION",
    "native_available",
    "njoy_reconstruct",
    "njoy_reconstruct_stream",
    "NjoyReconstructError",
    "WeightingFunction",
    "compute_rebin_operator",
    "collapse_covariance",
    "relative_to_absolute",
    "absolute_to_relative",
    "resonance_group_average",
    "resonance_window_average",
    "resolve_derived_covariance",
    "DEFAULT_PENDF_CACHE_DIR",
    "mf33_needs_pendf",
    "get_or_create_pendf",
    "read_pendf_mf3_sections",
    "NjoyNotFoundError",
    "attach_pendf",
    "find_njoy_executable",
    "pointwise_cross_sections",
    "pointwise_cross_sections_from_suite",
    "suite_reconstruction_cached",
]
