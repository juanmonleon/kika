kika.processing
===============

kika's own processing of an evaluation: resonance reconstruction, Doppler
broadening (its own page), unresolved-resonance probability tables, heating,
thermal scattering tables, and the tabulation of secondary distributions for
Monte Carlo. The one-call entry point for any evaluation is :func:`kika.process`; the
staged entry point for an ENDF-6 tape is :func:`kika.endf.process_endf`.

The one call
------------

:func:`kika.process` is documented with the other doors, in :doc:`/api_reference/model`.

.. autoclass:: kika._process.Processing
   :members: write, report_document

.. autoclass:: kika._process.ProcessingRouteError

.. autoclass:: kika.endf.processing_report.ProcessingReport
   :members: to_text, to_html, to_dict, to_json, save

.. automodule:: kika.processing
   :members:
   :exclude-members: ReconstructionOptions, UnsupportedResonanceError, ReconstructionConvergenceError, REJECTION_CATEGORIES, ENGINE_VERSION, native_available, resonance_group_average, resonance_window_average, njoy_reconstruct, njoy_reconstruct_stream, NjoyReconstructError, DEFAULT_PENDF_CACHE_DIR, mf33_needs_pendf, get_or_create_pendf, read_pendf_mf3_sections, NjoyNotFoundError, attach_pendf, find_njoy_executable

Resonance reconstruction
------------------------

The resonance-reconstruction API has its own page,
:doc:`processing-resonances`.

Unresolved-resonance probability tables
---------------------------------------

.. automodule:: kika.processing.resonances.probability_tables
   :members:

Tolerances of the processing chain
----------------------------------

NJOY's thermal rule and the shares of a heated table's tolerance; the method is
in the processing-chain page of the manual.

.. autofunction:: kika.processing.tolerances.thermalFactor

.. autofunction:: kika.processing.tolerances.heatedShares

Heating and damage
------------------

.. automodule:: kika.processing.heating
   :members:

Thermal scattering tables
-------------------------

.. automodule:: kika.processing.thermal
   :members:

Tabulation of secondary distributions
-------------------------------------

.. automodule:: kika.processing.tabulation
   :members:

Width-fluctuation integrals
---------------------------

.. automodule:: kika.processing.resonances.fluctuations
   :members: width_products

Group averages of reconstructed resonances
------------------------------------------

.. automodule:: kika.processing.group_averaging
   :members: resonance_group_average, resonance_window_average

Group averages
--------------

.. automodule:: kika.processing.groups
   :members:

.. autoclass:: kika.endf.group_averages.GroupAverages
   :members:

Covariance of the resonance parameters
--------------------------------------

.. automodule:: kika.endf.resonance_covariance
   :members: CovarianceState, CovarianceRegion, ResonanceCovariance, ResonanceContribution

Covariances given on energy intervals
-------------------------------------

These are what :meth:`kika.endf.EndfProcessing.interval_covariance` returns.

.. automodule:: kika.processing.covariances
   :members: IntervalCovariance, IntervalContribution, IntervalState, PairState
   :exclude-members: Stated, SpectrumCovariance, SpectrumContribution, SpectrumRange
   :imported-members:

.. autoclass:: kika.processing.covariances.Stated
   :no-members:

Every covariance of a nuclide
-----------------------------

.. automodule:: kika.endf.nuclide_covariance
   :members: NuclideCovariance, NuclideContribution
   :inherited-members:

.. automodule:: kika.endf.nuclide_pair_covariance
   :members: NuclidePairCovariance, NuclidePairContribution

.. automodule:: kika.endf.nuclide_report
   :members: NuclideReport

Covariance of the cross sections, resonance parameters included
---------------------------------------------------------------

.. automodule:: kika.endf.cross_section_covariance
   :members: CombinedCovariance, CombinedContribution
   :inherited-members:

Covariance of the Legendre coefficients
---------------------------------------

.. automodule:: kika.endf.angular_covariance
   :members: AngularCovariance, AngularContribution
   :inherited-members:

Covariance of the spectra
-------------------------

These are what :meth:`kika.endf.EndfProcessing.spectrum_covariance` returns.

.. autoclass:: kika.processing.covariances.SpectrumCovariance
   :members:

.. autoclass:: kika.processing.covariances.SpectrumContribution
   :members:

.. autoclass:: kika.processing.covariances.SpectrumRange
   :members:

Reconstruction and PENDF through NJOY
-------------------------------------

.. automodule:: kika.processing.njoy_reconstruct
   :members: njoy_reconstruct, njoy_reconstruct_stream, NjoyReconstructError, NjoyDecimalLocaleReconstructError

.. automodule:: kika.processing.njoy_pendf_cache
   :members: get_or_create_pendf, mf33_needs_pendf, read_pendf_mf3_sections, find_njoy_executable, attach_pendf, pointwise_cross_sections, pointwise_cross_sections_from_suite, NjoyNotFoundError

Photo-atomic tables
-------------------

.. automodule:: kika.ace.processing.photoatomic
   :members: photoatomicData, photoatomicTable, PhotoatomicData, PhotoatomicNotes, comptonShells, ComptonShell, bmmProfiles, unionGrid, refinedGrid
   :exclude-members: PhotoatomicProcessing, process_photoatomic, ELECTRON_REST_ENERGY

.. automodule:: kika.ace.processing.photoatomic.tables
   :members: LOGLOG_RTOL, ELECTRON_REST_ENERGY
   :no-index:

.. automodule:: kika.ace.processing.photoatomic.compton
   :no-members:

.. automodule:: kika.ace.processing.photoatomic.electrons
   :members: electronBlocks

.. autoclass:: kika._process.PhotoatomicProcessing
   :no-members:
