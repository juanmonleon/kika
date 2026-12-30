"""G4NDL — the neutron data format Geant4's ParticleHP models read.

G4NDL is one more door into and out of the common model, like ENDF, ACE and
GNDS: a library directory (``Elastic/CrossSection``, ``Elastic/FS``, ...) of
per-isotope token streams, optionally zlib-compressed as ``<name>.z``. Geant4
itself is **not** a dependency of kika, not even an optional one. The contract
the reader follows is the consumer's source, Geant4 v11.4.3
``source/processes/hadronic/models/particle_hp``.

Four processes are read and written: the elastic, the inelastic, the capture
and the fission (the level schemes below excepted).

* Elastic: ``Elastic/CrossSection`` and ``Elastic/FS`` (MT2).
* Inelastic: ``Inelastic/CrossSection`` and the 36 channel directories
  ``Inelastic/F01`` to ``F36`` (``kika.g4ndl.inelastic_decode`` says what of
  them reaches the model). The residual level schemes ``Inelastic/Gammas`` are
  read (:meth:`~kika.g4ndl.G4NDLLibrary.gammas`) but ``kika.write`` does not
  write them; only :func:`patch_isotope` writes them, from its ``gammas``
  argument.
* Capture: ``Capture/CrossSection`` with its final state, ``Capture/FSMF6`` or
  ``Capture/FS`` (MT102, ``kika.g4ndl.capture``).
* Fission: ``Fission/CrossSection``, ``Fission/FS``, the chances ``Fission/FC``
  to ``LC`` and the fragment yields ``Fission/FF`` (MT18, MT19-21 and 38; the
  grammar is in ``kika.g4ndl.fission``, the model in
  ``kika.g4ndl.fission_model``).

The entry points are ``kika.read(root, format="g4ndl", target=...)``,
``kika.write(suite, root, format="g4ndl")``, :func:`patch_isotope` (or
:func:`patch_elastic`) to replace one isotope in a copy of a whole library, and
:func:`write_overlay` with :func:`apply_overlay` to keep many realisations of one
isotope as its files only and switch a working copy between them. A
library that also holds ``ThermalScattering`` is read *partially*, and the
conversion report says so.

Like :mod:`kika.gnds`, nothing here imports ``kika.nuclear_data.model`` at
module scope: ``import kika.g4ndl`` does not import the model.
"""

from kika.g4ndl.exceptions import (
    G4NDLError, G4NDLFormatError, G4NDLUnsupportedError, IsotopeNotFoundError,
)
from kika.g4ndl.library import G4NDLLibrary, open
from kika.g4ndl.names import IsotopeKey
from kika.g4ndl.overlay import (OverlayResult, applied_overlay, apply_overlay,
                                prepare_workspace, reset_workspace, write_overlay)
from kika.g4ndl.patch import PatchResult, patch_elastic, patch_isotope
from kika.g4ndl.tables import (
    angularBulk, angularMTs, crossSections, fissionSummary, inelasticTotal, isotopeSummary,
)

__all__ = ["G4NDLError", "G4NDLFormatError", "G4NDLLibrary", "G4NDLUnsupportedError",
           "IsotopeKey", "IsotopeNotFoundError", "OverlayResult", "PatchResult", "angularBulk",
           "angularMTs", "applied_overlay", "apply_overlay", "crossSections", "fissionSummary",
           "inelasticTotal", "isotopeSummary", "open", "patch_elastic", "patch_isotope",
           "prepare_workspace", "process_g4ndl", "reset_workspace", "write_overlay"]


def process_g4ndl(path, plan=None, progress=None):
    """Broaden an isotope of a G4NDL library from its 0 K cross sections, stage by stage.

    The stages, the progress calls and the outputs are those of :func:`kika.endf.process_endf`:
    ``write_ace``, ``write_hdf5``, ``write_pendf``. G4NDL holds no resonance
    parameters, so the 0 K cross sections are taken as they are and there are no
    probability tables for the unresolved range.

    Parameters
    ----------
    path
        ``<G4NDL library>/<isotope>``, for example ``"G4NDL4.7/Fe56"``.
    plan
        What to compute. None is a default :class:`~kika.endf.ProcessingPlan`.
    progress
        Called as ``progress(stage, fraction)``.

    Returns
    -------
    kika.endf.EndfProcessing
        The stage reports and the results. ``origin`` says what the library does not
        hold and the outputs therefore lack.

    Raises
    ------
    IsotopeNotFoundError
        If the library does not hold the isotope.
    G4NDLUnsupportedError
        If it is a natural element, which is not one nucleus to broaden, or holds
        a distribution kika does not write.
    """
    from kika.g4ndl.endf_tape import process_g4ndl as run
    return run(path, plan, progress)
