Resonance reconstruction
========================

.. automodule:: kika.processing.resonances
   :members: NeutronContext, PreparedResonances, prepare_resonances, ReconstructionOptions, ReconstructionResult, tabulate_resonances, ReactionKey, SuiteReconstructionResult, reconstruct_suite, attach_reconstruction, native_available, UnsupportedResonanceError, ReconstructionConvergenceError
   :imported-members:

Derivatives with respect to the parameters
-----------------------------------------

.. autofunction:: kika.processing.resonances.prepare_resolved_derivatives

.. autofunction:: kika.processing.resonances.prepare_unresolved_derivatives

.. autoclass:: kika.processing.resonances.ResolvedDerivatives
   :members:

.. autoclass:: kika.processing.resonances.UnresolvedDerivatives
   :members:

.. autoclass:: kika.processing.resonances.ResonanceParameter

.. autoclass:: kika.processing.resonances.AverageParameter

.. autoclass:: kika.processing.resonances.DerivativeCheck

.. autoexception:: kika.processing.resonances.DerivativeCheckError

From an ENDF tape
-----------------

.. automodule:: kika.endf.reconstruction
   :members: reconstruct_endf, EndfReconstruction, ReconstructedTable, context_from_endf
