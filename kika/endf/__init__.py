"""Evaluated nuclear data in ENDF-6 format: reading, downloading and processing.

A tape is read whole (:func:`~kika.endf.read_endf`) or one MF at a time, on
demand (:func:`~kika.endf.open_endf`), and files can be downloaded from the IAEA
Nuclear Data Service into a local cache. Energies are in eV and cross sections
in barns, as the format writes them; the readings of angular distributions and
cross sections in :mod:`kika.endf.dcs` follow the same units.
"""
from .read_endf import (
    read_endf,
    read_mt451,
    read_mf2,
    read_mf3_mt,
    read_mf4_mt,
    read_mf7_mt,
)
from .lazy import LazyFiles, TapeChangedError, open_endf
from .classes.mf7.scatterer import ThermalScatterer, thermal_scatterer
from . import dcs
from .photoatomic import form_factors, photoatomic_cross_sections, photoatomic_summary
from .checks import check_covariance_library, check_covariances
from .inventory import TapeInventory, tape_inventory
from .reconstruction import EndfReconstruction, ReconstructedTable, reconstruct_endf
from .process import (PROCESSING_REJECTION_CATEGORIES, EndfProcessing, ProcessingOutputError, ProcessingPlan,
                      StageReport, dosimetry_ace, inspect_endf_processing, photonuclear_ace, process_endf,
                      process_gnds)
from .from_pendf import process_pendf
from kika.ace.processing.photoatomic.process import PhotoatomicProcessing, process_photoatomic
from .remote import (
    fetch_endf,
    download_endf,
    list_available_libraries,
    get_cache_info,
    clear_cache,
    ENDFRemoteError,
    IsotopeNotFoundError,
    LibraryNotFoundError,
    NetworkError,
    CacheError,
    ChecksumMismatchError,
)

__all__ = [
    # Differential cross sections from MF4 + MF3 (angular reconstruction, the
    # elastic frame transform, and the three readings of sigma(E))
    "dcs",
    # Photo-atomic data (MF23/MF27/MF28) as plain arrays
    "photoatomic_summary",
    "photoatomic_cross_sections",
    "form_factors",
    # Layer-1 checks of the covariance files as written
    "check_covariances",
    "check_covariance_library",
    # The sections of a tape from its MT451 directory, without parsing it
    "tape_inventory",
    "TapeInventory",
    # Resonance reconstruction with kika's engine (MF2 -> pointwise sigma, PENDF)
    "reconstruct_endf",
    "EndfReconstruction",
    "ReconstructedTable",
    # Staged processing: reconstruction, Doppler, URR tables (NJOY RECONR/BROADR/PURR)
    "process_endf",
    "dosimetry_ace",
    "photonuclear_ace",
    "process_photoatomic",
    "PhotoatomicProcessing",
    "process_gnds",
    "process_pendf",
    "inspect_endf_processing",
    "ProcessingPlan",
    "EndfProcessing",
    "StageReport",
    "PROCESSING_REJECTION_CATEGORIES",
    "ProcessingOutputError",
    # Local file reading
    "read_endf",
    "open_endf",
    "LazyFiles",
    "TapeChangedError",
    "read_mt451",
    "read_mf2",
    "read_mf3_mt",
    "read_mf4_mt",
    "read_mf7_mt",
    # Thermal scattering identity
    "ThermalScatterer",
    "thermal_scatterer",
    # Remote download
    "fetch_endf",
    "download_endf",
    "list_available_libraries",
    "get_cache_info",
    "clear_cache",
    # Exceptions
    "ENDFRemoteError",
    "IsotopeNotFoundError",
    "LibraryNotFoundError",
    "NetworkError",
    "CacheError",
    "ChecksumMismatchError",
]
