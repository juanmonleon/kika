kika.tsl
========

Thermal scattering libraries in five formats (ENDF-6 NSUB=12, GNDS, ACE,
OpenMC HDF5, G4NDL): an index of what a folder holds, the reading of one
material, and running NJOY THERMR.

.. automodule:: kika.tsl
   :members:

Running THERMR
--------------

.. automodule:: kika.tsl.thermr
   :members:

Between ACE, OpenMC HDF5 and G4NDL
----------------------------------

.. automodule:: kika.tsl.tables
   :members: table_suite, write_g4ndl_suite

Writing ACE thermal tables
--------------------------

.. automodule:: kika.tsl.ace_writer
   :members: write_ace_thermal, write_thermal_suite
