"""A GNDS-read suite with the ENDF bookkeeping the G4NDL encoders write from."""
from __future__ import annotations

import tempfile
from pathlib import Path

__all__ = ["isGndsRead", "asEndfRead"]

#: What a G4NDL final state or cross section is made from.
_FILES = (1, 3, 4, 5, 6, 12, 13, 14, 15)


#: What the tape's report says of the tape alone: none of it reaches a G4NDL file.
_TAPE_ONLY = ("tape identification record", "MF1/4", "MF2/", "MF12 LO=2 is rebuilt from PoPs")


def isGndsRead(suite) -> bool:
    return getattr(getattr(suite, "provenance", None), "sourceFormat", None) == "gnds"


def asEndfRead(suite, report):
    """*suite* through an ENDF-6 tape, with its own reconstructed cross sections.

    G4NDL's final states are ENDF's MF4-6 and MF12-15 (the photons have no other
    route), so GNDS takes the path ENDF does. Every distribution is rounded to
    an ENDF field on the way. The caller's suite is not changed.
    """
    import kika
    from kika.endf.writers.assemble import writeEndfTape
    from kika.g4ndl.decode import RECONSTRUCTED_LABEL
    from kika.g4ndl.encode import unplacedPhotons
    from kika.nuclear_data.model import EVAL_LABEL

    with tempfile.TemporaryDirectory() as folder:
        tape = Path(folder) / "suite.endf"
        onTheTape = writeEndfTape(suite, tape, files=_FILES)
        out = kika.read(tape, format="endf", covariances=False)
    # What the evaluated MF3 of its resonance range is, the encoders ask of these.
    out.resonances = suite.resonances
    unplaced = tuple(f"MT{o.ENDF_MT}:" for o in unplacedPhotons(out))
    for kind in ("losses", "approximations", "unsupported", "warnings"):
        getattr(report, kind).extend(
            message for message in getattr(onTheTape, kind)
            if not any(text in message for text in _TAPE_ONLY)
            and not (unplaced and message.startswith(unplaced) and "MF13" in message)
            and message not in getattr(report, kind))
    mine = {}
    for reaction in [*suite.sums, *suite.reactions]:
        mine[reaction.ENDF_MT] = getattr(reaction.crossSection, "forms", None) or {}
    reconstructed = any(RECONSTRUCTED_LABEL in forms for forms in mine.values())
    for reaction in [*out.sums, *out.reactions]:
        forms = mine.get(reaction.ENDF_MT, {})
        # FUDGE writes a reconstructed form only where the resonances reach; elsewhere the
        # recon style inherits the evaluated one it derives from (GNDS styles).
        form = forms.get(RECONSTRUCTED_LABEL, forms.get(EVAL_LABEL) if reconstructed else None)
        if form is not None:
            reaction.crossSection.forms[RECONSTRUCTED_LABEL] = form
    return out, report
