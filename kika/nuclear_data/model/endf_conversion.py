"""FUDGE's ``ENDFconversionFlags``: what a GNDS file says about getting back to ENDF.

GNDS states the physics and not ENDF's bookkeeping, so FUDGE, which writes
most of the GNDS in circulation (556 of the 558 neutron evaluations carry this
node), leaves itself notes for the few things it cannot derive on the way back:
the ``QI`` of a continuum reaction whose GNDS ``Q`` is the ground-state one, the
MAT of an isomer, a product that goes to MF6 rather than MF4/MF5. Each note is a
``flags`` string attached to an ``href`` into the suite.

Modelled rather than dropped because the ENDF writer needs it, and typed
rather than kept as XML. It lives in the suite's ``applicationData``,
as it does in the file, under FUDGE's institution label.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = ["ENDF_CONVERSION_INSTITUTION", "EndfConversionFlags", "EndfTapeData", "parseFlags",
           "LR_PRODUCTS", "OMIT_FLAG", "QI_FLAGGED_MTS", "isOmitted", "isomerLevel", "levelSeries",
           "reactionHref", "reactionQI", "MF32MT151_KEY", "MF7_KEY", "PHOTONS_VERBATIM_KEY",
           "matFromRule", "matFromTable"]

#: The ``institution`` label FUDGE files the node under.
ENDF_CONVERSION_INSTITUTION = "LLNL"

#: Where the decoder of the suite keeps an MF32 section's text, on the
#: provenance every parameter covariance of that section shares.
MF32MT151_KEY = "mf32mt151"

#: Where the decoder keeps the photon sections the model does not carry, on the
#: suite's provenance: ``{"MF/MT": [lines]}``.
PHOTONS_VERBATIM_KEY = "photonsVerbatim"

#: Where each reaction of a thermal scattering suite keeps its ENDF bookkeeping, on its provenance.
MF7_KEY = "mf7"

#: FUDGE's flag on a crossSectionSum with no MF3 section (``toENDF6/sums.py``).
OMIT_FLAG = "omit"

#: The MTs whose GNDS ``Q`` is the ground-state Q (ENDF's QM) and whose QI is a
#: ``QI=`` flag: every continuum and MT103-107. Measured on the 558 neutron files
#: of NNDC's ENDF/B-VIII.1 GNDS (2026-10-16): every reaction with one of these
#: MTs carries the flag, whether or not QI equals QM (2 041 of 2 041), and no
#: other MT does.
QI_FLAGGED_MTS = frozenset({91, 103, 104, 105, 106, 107, 649, 699, 749, 799, 849, 891})


#: The light particles each LR flag of MF3 says the residual breaks up into (ENDF-6 Appendix B.2);
#: 31, 39 and 40 name none.
LR_PRODUCTS = {
    22: {"He4": 1}, 23: {"He4": 3}, 24: {"n": 1, "He4": 1},
    25: {"n": 2, "He4": 1}, 28: {"H1": 1}, 29: {"He4": 2},
    30: {"n": 1, "He4": 2}, 32: {"H2": 1}, 33: {"H3": 1}, 34: {"He3": 1},
    35: {"H2": 1, "He4": 2}, 36: {"H3": 1, "He4": 2},
}

#: First MT of each discrete-level series → the ejectile's ZA. The last MT of a
#: series (91, 649, 699, 749, 799, 849, 891) is its continuum and has no level.
_SERIES = {50: 1, 600: 1001, 650: 1002, 700: 1003, 750: 2003, 800: 2004, 875: 2}
_CONTINUUM = {91, 649, 699, 749, 799, 849, 891}


def levelSeries(mt: int, targetLevel: int = 0) -> Optional[Tuple[int, int, int]]:
    """``(series start, ejectile ZA, level index)`` for a discrete-level MT, else ``None``.

    *targetLevel* is an isomeric target's level (:func:`isomerLevel`): MT51 onwards count the
    target's other levels, so the levels below it take MT51..MT(50+targetLevel).
    """
    if mt in _CONTINUUM:
        return None
    for start, ejectile in _SERIES.items():
        end = 91 if start == 50 else 891 if start == 875 else start + 49
        if start <= mt < end:
            level = mt - start
            if start == 50 and 0 < level <= targetLevel:
                level -= 1
            return start, ejectile, level
    return None


def isomerLevel(suite) -> int:
    """The target's level when it is an excited one and the projectile a neutron, else 0."""
    if (getattr(suite, "projectile", None) or "n") != "n" or getattr(suite, "PoPs", None) is None:
        return 0
    target = suite.PoPs.get(getattr(suite, "target", None))
    return int(getattr(target, "nuclearLevel", 0) or 0)


def reactionHref(reaction) -> str:
    """The xPath FUDGE's ``ENDFconversionFlags`` use to name *reaction*."""
    from .reactions import CrossSectionSum

    if isinstance(reaction, CrossSectionSum):
        container = "sums/crossSectionSums/crossSectionSum"
    else:
        container = "reactions/reaction"
    return f"/reactionSuite/{container}[@label='{reaction.label}']"


def reactionQI(reaction, suite) -> Optional[float]:
    """The reaction's QI: the Q of the state it leaves the residual in.

    What kinematics, thresholds and a Monte Carlo library's ``Q_value`` need.
    A GNDS ``Q`` is that QI except where FUDGE's convention makes it the
    ground-state Q (:data:`QI_FLAGGED_MTS`: Fe-56 MT91 has ``Q`` 0 and QI
    -2.334 MeV), and there the ``QI=`` flag holds it. ``None`` when the
    reaction states no Q.
    """
    flags = EndfConversionFlags.of(suite) if suite is not None else None
    if flags:
        stated = flags.qiFor(reactionHref(reaction))
        if stated is not None:
            return stated
    q = getattr(getattr(reaction, "outputChannel", None), "Q", None)
    value = getattr(q, "value", None)
    return None if value is None else float(value)


def isOmitted(reaction, suite) -> bool:
    """Whether the suite's flags say *reaction* has no MF3 section (:data:`OMIT_FLAG`)."""
    flags = EndfConversionFlags.of(suite) if suite is not None else None
    return bool(flags) and OMIT_FLAG in flags.flagsFor(reactionHref(reaction))


def parseFlags(text: str) -> Dict[str, Optional[str]]:
    """``"QI=-4999990.0,MF6"`` → ``{"QI": "-4999990.0", "MF6": None}``."""
    flags: Dict[str, Optional[str]] = {}
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        key, sep, value = item.partition("=")
        flags[key.strip()] = value.strip() if sep else None
    return flags


@dataclass
class EndfConversionFlags:
    """The ``(href, flags)`` pairs of one ``ENDFconversionFlags``, in file order."""

    conversions: List[Tuple[str, str]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.conversions)

    def qiFor(self, reactionHref: str) -> Optional[float]:
        """The ``QI=`` flag stated for a reaction's ``outputChannel/Q``, else ``None``."""
        value = self.flagsFor(reactionHref + "/outputChannel/Q").get("QI")
        return None if value is None else float(value)

    def flagsFor(self, href: str) -> Dict[str, Optional[str]]:
        """Every flag stated for *href*, merged; empty when there are none."""
        merged: Dict[str, Optional[str]] = {}
        for target, flags in self.conversions:
            if target == href:
                merged.update(parseFlags(flags))
        return merged

    @staticmethod
    def of(suite) -> Optional["EndfConversionFlags"]:
        """The suite's flags, when its ``applicationData`` holds them."""
        for entry in getattr(getattr(suite, "applicationData", None), "entries", ()):
            if isinstance(entry, EndfConversionFlags):
                return entry
        return None


@dataclass
class EndfTapeData:
    """The tape's values GNDS has no node for, kept by kika's GNDS writer for the way back.

    ``nodes`` maps a provenance path (:func:`~kika.endf.model_adapter.derive.provenanceNodes`)
    to the provenance fields to state there; the other three are read where they are used.
    """

    nodes: Dict[str, Dict[str, object]] = field(default_factory=dict)
    mf32: Dict[str, object] = field(default_factory=dict)
    kinematics: Dict[str, object] = field(default_factory=dict)
    background: Dict[str, object] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.nodes or self.mf32 or self.kinematics or self.background)

    @staticmethod
    def of(suite) -> Optional["EndfTapeData"]:
        """The suite's tape data, when its ``applicationData`` holds them."""
        for entry in getattr(getattr(suite, "applicationData", None), "entries", ()):
            if isinstance(entry, EndfTapeData):
                return entry
        return None


#: The neutron's MAT: 100 Z + 25 with Z = 0, ENDF-6's rule for a lightest isotope, and
#: the one ENDF/B-VIII.1's n-000_n_001 carries. The table has no entry for it.
NEUTRON_MAT = 25


def matFromTable(suite) -> Optional[int]:
    """The ENDF MAT of the target from ENDF-6's assignment table, or ``None``.

    The ground state's MAT, or the isomer table's when the target is an excited
    level (an ``_e<n>`` id, or a metastable alias of one).
    """
    from kika._constants import ZAID_TO_ENDF_MAT, ZAID_TO_ENDF_MAT_ISOMER
    from kika.nuclear_data.model.pops import zaFromPid

    target = str(getattr(suite, "target", "") or "")
    if target == "n":
        return NEUTRON_MAT
    particle = suite.PoPs.get(target) if getattr(suite, "PoPs", None) is not None else None
    target = str(getattr(particle, "id", None) or target)
    try:
        za = zaFromPid(target)
    except ValueError:
        return None
    suffix = target.split("_e", 1)[1] if "_e" in target else ""
    if suffix.isdigit() and int(suffix) > 0:
        return ZAID_TO_ENDF_MAT_ISOMER.get(za) or ZAID_TO_ENDF_MAT.get(za)
    return ZAID_TO_ENDF_MAT.get(za)


def matFromRule(suite) -> Optional[int]:
    """ENDF-6's numbering from the element's other isotopes: 3 per mass unit, below Z = 99."""
    from kika._constants import ZAID_TO_ENDF_MAT
    from kika.nuclear_data.model.pops import zaFromPid

    target = str(getattr(suite, "target", "") or "")
    try:
        z, a = divmod(zaFromPid(target), 1000)
    except ValueError:
        return None
    if z >= 99 or not a or "_" in target:
        return None
    mats = {mat + 3 * (a - za % 1000) for za, mat in ZAID_TO_ENDF_MAT.items()
            if za // 1000 == z and za % 1000}
    return mats.pop() if len(mats) == 1 else None
