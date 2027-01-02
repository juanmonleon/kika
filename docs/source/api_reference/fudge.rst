kika.fudge
==========

Running FUDGE, the processing code of Lawrence Livermore National Laboratory, and keeping its files.
FUDGE is not a dependency of kika: it runs in the Python that has it.

.. currentmodule:: kika.fudge

.. autofunction:: find_fudge

.. autofunction:: process_with_fudge

.. autofunction:: reconstruct_with_fudge

.. autofunction:: check_source

.. autoclass:: FudgeInstall

.. autoclass:: FudgeResult

.. autoexception:: FudgeError

.. autoexception:: FudgeCancelled

.. autoexception:: FudgeFileExists

.. py:data:: GNDS_VERSIONS

   The versions of the GNDS format that FUDGE writes.
