kika.frendy
===========

Running FRENDY, the processing code of the Japan Atomic Energy Agency, and keeping its files.
FRENDY is not a dependency of kika: it is a program of its own, installed apart.

.. currentmodule:: kika.frendy

.. autofunction:: find_frendy

.. autofunction:: process_with_frendy

.. autofunction:: reconstruct_with_frendy

.. autofunction:: check_source

.. autoclass:: FrendyInstall

.. autoclass:: FrendyResult

.. autoexception:: FrendyError

.. autoexception:: FrendyCancelled

.. autoexception:: FrendyFileExists

.. py:data:: GROUP_FORMATS

   The formats of the multigroup files (``gendf`` and ``matxs``), and the ending of each.
