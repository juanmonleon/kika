License
=======

**BSD 3-Clause License**

KIKA is licensed under the BSD 3-Clause License.

The full text of the license can be found in the `LICENSE` file in the root directory of the project.

Copyright (c) 2025, Juan Antonio Monleon de la Lluvia

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

Third-party code
----------------

Most of kika's code is its own. Some modules are translated or copied from other
programs, all under permissive licences:

- **NJOY2016** (Los Alamos National Laboratory, BSD 3-Clause): the thermal-scattering
  kernel (THERMR and ACER's thermal tables) and parts of PURR, RECONR, HEATR and GROUPR.
- **FUDGE** (Lawrence Livermore National Laboratory, BSD 3-Clause): the MF 32
  resonance-parameter covariance conversion between ENDF-6 and GNDS, and the decay-path
  rules of the decay sublibrary.
- **OpenMC** (MIT): the name tables and the thermal ACE reader of the HDF5 writer, the
  fission energy release steps and Kalbach's slope systematics.
- **mcnptools** (Los Alamos National Laboratory, BSD 3-Clause): the MCTAL reader.

Beyond these, kika implements methods these programs also implement (resonance
reconstruction, Doppler broadening, probability tables, heating) in code of its own, and
cites the routine it follows in each module and on each methods page. The ``NOTICE`` file
at the root of the repository, shipped with every wheel and reproduced below, names each
derived file, the routines it comes from, and the notice its licence requires.

.. literalinclude:: ../../NOTICE
   :language: text
