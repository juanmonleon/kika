"""A minimal GNDS §12 ``PoPs`` — just enough particle data for the model.

The full properties-of-particles database is its own document (NEA, 2016b) and
its own project. ``reactionSuite`` *requires* a ``PoPs`` child, so this has to
exist; what the model actually needs from it is the projectile, the target, the
reaction products, and their masses and spins.

Masses go through :func:`~kika.nuclear_data.model.units.check_mass_unit`, which
enforces the §3.5 prohibition on writing a mass in eV. That is the one place in
the model where the rule bites, and it bites here on purpose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Dict, Iterator, List, Optional, Union

from ..._constants import (ATOMIC_NUMBER_TO_SYMBOL, ENDF_MAT_TO_ZAID, SYMBOL_TO_ATOMIC_NUMBER, ZAID_TO_ENDF_MAT,
                           ZAID_TO_ENDF_MAT_ISOMER)
from .quantities import PhysicalQuantity
from .units import check_mass_unit

__all__ = ["Particle", "Nuclide", "Unorthodox", "Lepton", "MetaStable", "PoPs", "pidFromMAT", "pidFromZA",
           "zaFromPid"]


@dataclass
class Particle:
    """A particle with an id and, optionally, a mass and a spin."""

    id: str
    mass: Optional[PhysicalQuantity] = None
    spin: Optional[PhysicalQuantity] = None
    parity: Optional[int] = None
    charge: Optional[int] = None
    #: §12's ``halflife``, which GNDS writes **two ways**: a ``<double>`` with a
    #: time unit, or a ``<string value="stable">``. Both are representable here
    #: — a :class:`~kika.nuclear_data.model.quantities.PhysicalQuantity` for the
    #: first, the literal string for the second — because collapsing "stable"
    #: onto infinity would lose the difference between an evaluator saying a
    #: nuclide does not decay and one saying its halflife is unmeasurably long.
    #:
    #: It is modelled because the schema **requires** it on every ``baryon`` and
    #: ``gaugeBoson``: a PoPs written without it does not validate, and this is
    #: the one §12 property whose absence a writer cannot report its way out of.
    halflife: Optional[Union[PhysicalQuantity, str]] = None
    #: §12 ``decayData``: the electromagnetic decay of an excited level (ENDF
    #: MF12 LO=2). See :mod:`~kika.nuclear_data.model.decay`.
    decayData: Optional[object] = None

    def __post_init__(self) -> None:
        if self.mass is not None:
            check_mass_unit(self.mass.unit)


@dataclass
class Nuclide(Particle):
    """A nuclide, which additionally knows its Z and A."""

    Z: Optional[int] = None
    A: Optional[int] = None
    nuclearLevel: int = 0
    #: §12 ``nucleus/energy``: the level's excitation energy, in eV. ``None`` is
    #: "not stated"; a ground state reads as 0 eV from GNDS.
    energy: Optional[PhysicalQuantity] = None
    #: Where GNDS states ``decayData``: on the ``nuclide`` (a level's gamma
    #: cascade) or on its ``nucleus`` (the decay sublibrary, as FUDGE
    #: writes it). Both are §12; the flag keeps a file's choice through a read
    #: and a write.
    decayDataOnNucleus: bool = False
    #: §18.4 ``fissionFragmentData`` on the nuclide: the fission product
    #: yields of a fission yield sublibrary evaluation.
    fissionFragmentData: Optional[object] = None
    #: The mass was not stated: it is the ground state's plus the excitation
    #: energy, as FUDGE reads an excited level's mass. Set for a metastable
    #: level a file names in ``aliases`` (the target of an isomer evaluation);
    #: the GNDS writer leaves it out, as the file did.
    massDerived: bool = False

    @property
    def ZA(self) -> Optional[int]:
        """``1000*Z + A`` — ENDF's identifier, derived rather than stored."""
        if self.Z is None or self.A is None:
            return None
        return 1000 * self.Z + self.A


@dataclass
class Unorthodox(Particle):
    """§12 ``unorthodox``: a particle that is none of the others.

    The target of a thermal-scattering evaluation is one: a molecule or a
    lattice, named by the evaluation, whose mass is MF1/451's AWR and which has
    no Z/A pair (ENDF writes a pseudo-ZA, MAT + 100). FUDGE gives it the same
    node. The schema admits only ``mass``, ``charge`` and ``decayData`` on it,
    so the spin, parity and halflife the base class carries are never written.
    """

    gndsNodeName = "unorthodox"


@dataclass
class Lepton(Particle):
    """§12 ``lepton``: the electron and the positron of a photo- or electro-atomic suite.

    A basic particle with the one attribute PoPs_LeptonType adds, its
    ``generation`` (``"electronic"``), which the schema requires.
    """

    generation: str = "electronic"
    gndsNodeName = "lepton"


@dataclass
class MetaStable:
    """§12 ``aliases/metaStable``: ``Am242_m1`` names the level ``Am242_e2``.

    ENDF counts isomers (LISO, RFS) where GNDS counts levels; this alias is the
    bridge FUDGE writes.
    """

    id: str
    pid: str
    metaStableIndex: int


@dataclass
class Alias:
    """§12 ``aliases/alias``: another name for a particle (``a`` for ``he4`` in NNDC's files)."""

    id: str
    pid: str
    metaStableIndex: ClassVar[int] = 0


@dataclass
class PoPs:
    """§12. The particle database for one evaluation.

    Inside a ``reactionSuite`` it is the evaluation's particles. Standing alone
    it is a whole file -- a decay sublibrary evaluation is one -- and then it
    carries its own ``styles`` and, when it was read from ENDF, the
    ``provenance`` the ENDF writer needs to give the tape back.

    ``suite.PoPs`` of a :class:`~kika.nuclear_data.model.suite.ReactionSuite` is
    one. :func:`kika.read` returns a standalone one for an ENDF decay, fission-yield
    or atomic-relaxation tape and for a GNDS file whose root is ``PoPs``. It is
    also built by hand and filled with ``add``.

    ``pops["Fe56"]`` returns the particle with that id, following a metastable
    alias when the id is one (``KeyError`` when there is none), ``pid in pops``
    tests for it, and iterating gives the particle ids.

    Attributes
    ----------
    particles : dict
        Particle id (``"n"``, ``"Fe56"``, ``"Fe56_e1"``...) to its
        ``Particle``.
    name, version : str or None
        The database's name and version, when the file states them.
    aliases : dict
        Alias id (``"Am242_m1"``) to the ``MetaStable`` that names the level
        (``"Am242_e2"``) it stands for.
    chemicalElements : dict
        Element symbol to the ``ChemicalElement`` that carries data of its own
        (the atomic-relaxation sublibrary). The isotopes and nuclides of an element
        stay in ``particles``.
    styles : list
        The styles of a standalone file.
    provenance
        What the ENDF writer needs to give the tape back, when the object was read
        from ENDF; None otherwise.
    report
        The conversion report of the read that built a standalone PoPs; None when
        it was not built by a read.
    """

    particles: Dict[str, Particle] = field(default_factory=dict)
    name: Optional[str] = None
    version: Optional[str] = None
    aliases: Dict[str, Union[MetaStable, Alias]] = field(default_factory=dict)
    #: §12 ``chemicalElements`` that carry data of their own: the atomic
    #: relaxation sublibrary (:class:`~kika.nuclear_data.model.photoatomic.ChemicalElement`),
    #: by symbol. The isotopes and nuclides of an element stay in ``particles``.
    chemicalElements: Dict[str, object] = field(default_factory=dict)
    styles: List[object] = field(default_factory=list)
    provenance: Optional[object] = None
    #: The conversion report of the read that built a standalone PoPs.
    report: Optional[object] = None

    def __len__(self) -> int:
        return len(self.particles)

    def __iter__(self) -> Iterator[str]:
        return iter(self.particles)

    def __bool__(self) -> bool:
        # A declared slot is *present* even when empty; only `len()` speaks to
        # content. Without this, `if suite.styles:` reads an evaluation that
        # models styles and has none yet as one that does not model them.
        return True

    def __contains__(self, pid: str) -> bool:
        return pid in self.particles or (pid in self.aliases and self.aliases[pid].pid in self.particles)

    def __getitem__(self, pid: str) -> Particle:
        """The particle ``pid`` names, through a metastable alias when it is one.

        An isomer's evaluation names its target by the alias (``Al26_m1``) and
        PoPs states the level (``Al26_e1``); without following it, the 23
        metastable targets of ENDF/B-VIII.1-GNDS had no target at all.
        """
        try:
            return self.particles[pid]
        except KeyError:
            alias = self.aliases.get(pid)
            if alias is not None and alias.pid in self.particles:
                return self.particles[alias.pid]
            raise KeyError(f"no particle {pid!r} in PoPs; have {sorted(self.particles)}") from None

    def get(self, pid: Optional[str], default: Optional[Particle] = None) -> Optional[Particle]:
        """``self[pid]`` (through a metastable alias), or ``default``."""
        return self[pid] if pid is not None and pid in self else default

    def add(self, particle: Particle) -> None:
        self.particles[particle.id] = particle

    def __repr__(self) -> str:
        return f"PoPs(n={len(self.particles)}, {sorted(self.particles)})"


# ---------------------------------------------------------------------------
# ENDF's ZA, and the §12 id it names
# ---------------------------------------------------------------------------

#: ``ZA`` values that are not nuclides. ENDF spends the same field on them, and
#: §12 gives them names of their own rather than a Z/A pair: a photon is a
#: gauge boson and a neutron is a baryon, and neither has an element symbol.
_SPECIAL_ZA = {0: "photon", 1: "n", 11: "e-"}
_SPECIAL_PID = {pid: za for za, pid in _SPECIAL_ZA.items()}


def pidFromZA(za: int, lip: int = 0) -> str:
    """ENDF's ``ZA`` (and ``LIP``) → the GNDS particle id that names it.

    ``0 → "photon"``, ``1 → "n"``, ``1001 → "H1"``, ``26056 → "Fe56"``. This is
    the spelling every distributed GNDS file uses and the one
    :mod:`kika.gnds.decode` reads back, so it is what makes a suite decoded from
    a tape and the same suite decoded from XML name the same particle.

    **The ``_e`` suffix is only for nuclides, and that is not fussiness.**
    ENDF's ``LIP`` is the excited-state number for a heavy product — Li-6's
    MT52 recoil is ``Li6_e2`` — but for a photon or a neutron it is a *line
    index* instead: ENDF/B-VIII.1's U-235 MT18 lists forty products with
    ``ZAP=0, LIP=1..40`` and fourteen with ``ZAP=1, LIP=1..14``, all of them
    deferring their distribution to MF15 and MF5. Spelling those ``photon_e37``
    would invent a state nobody declared. They are excluded here by ``za <
    1000``, and separately by the MF6 adapter, which does not give a product to
    a law that defers.

    ``lip`` is a *label* either way. The number itself is kept verbatim in the
    ENDF provenance, so nothing about the round trip depends on this function.
    """
    za = int(za)
    if za in _SPECIAL_ZA:
        return _SPECIAL_ZA[za]

    z, a = divmod(za, 1000)
    symbol = ATOMIC_NUMBER_TO_SYMBOL.get(z)
    if symbol is None:
        # Not a refusal: a ZA outside the table is still a thing the file
        # names, and losing it would be worse than spelling it oddly. The
        # caller's report is where this gets said out loud.
        return f"ZA{za}"

    # A=0 is ENDF's natural-element ZA (26000 is natural iron). GNDS spells it
    # with the symbol alone; there is no A to write.
    pid = f"{symbol}{a}" if a else symbol
    return f"{pid}_e{int(lip)}" if lip and za >= 1000 else pid


def pidFromMAT(mat: int) -> Optional[str]:
    """The PoPs id of the target ENDF-6's MAT table gives *mat*, or ``None`` when it names none."""
    za = ENDF_MAT_TO_ZAID.get(int(mat))
    if za is None:
        return None
    if ZAID_TO_ENDF_MAT.get(za) == int(mat):
        return pidFromZA(za)
    if ZAID_TO_ENDF_MAT_ISOMER.get(za) == int(mat):
        return f"{pidFromZA(za)}_m1"
    return None


def zaFromPid(pid: str) -> int:
    """The inverse of :func:`pidFromZA`, ignoring any ``_e`` suffix.

    Returns ``ZA`` alone: the excited-state number is *not* recovered, because
    an encoder that needs ``LIP`` reads it from the provenance where it was
    kept, and inferring it here would give two sources for one field. A
    metastable alias's ``_m`` suffix (``Cd115_m1``, the target of a G4NDL
    metastable isotope) names the same nuclide and is ignored too.
    """
    name = pid.split("_e")[0].split("_m")[0]
    if name in _SPECIAL_PID:
        return _SPECIAL_PID[name]
    if name.startswith("ZA") and name[2:].isdigit():
        return int(name[2:])

    symbol = name.rstrip("0123456789")
    digits = name[len(symbol):]
    z = SYMBOL_TO_ATOMIC_NUMBER.get(symbol)
    if z is None:
        raise ValueError(
            f"{pid!r} is not a particle id this can spell as an ENDF ZA: "
            f"{symbol!r} is not an element symbol, and it is neither "
            f"{sorted(_SPECIAL_PID)} nor a ZA<n> fallback from pidFromZA"
        )
    return 1000 * z + (int(digits) if digits else 0)
