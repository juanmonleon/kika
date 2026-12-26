"""ENDF → :class:`~kika.nuclear_data.model.suite.ReactionSuite`.

**Why this lives under ``kika/endf/``.** It imports both the format classes and
the model, so it has to live on one side or the other, and the arrow points from
format to calculation: ``kika.endf`` may import ``kika.nuclear_data``, never the
reverse. Putting the adapter in the model would recreate exactly the inverted
dependency that was once straightened out.

**Only an allow-listed module outside this package may import it**, and only
from inside a function (``ALLOWED_IMPORTERS`` in
``tests/test_nothing_imports_the_adapter.py``). Never ``kika/endf/__init__.py``,
never ``read_endf``. A module-level import from either would put the model on the
``read_endf`` critical path and change what ``import kika`` costs for the
cluster and the app — and ``kika.endf.model_adapter`` is deliberately absent
from kika-app's PyInstaller ``hiddenimports``, so a lazy import from an
app-reachable path would break the frozen build.
:mod:`kika.endf.model_adapter.tests.test_nothing_imports_the_adapter` enforces it.

The decode is deliberately *lossless in the format's own terms*: every field the
ENDF section carries is either mapped to a model node or kept in
:class:`~kika.nuclear_data.model.provenance.EndfProvenance`, so
:mod:`~kika.endf.model_adapter.encode` can rebuild the section without
recomputing anything.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from kika.nuclear_data.model import (
    EVAL_LABEL,
    AngularTwoBody,
    Axes,
    ConversionReport,
    CrossSection,
    Distribution,
    EndfProvenance,
    Evaluated,
    Frame,
    Nuclide,
    OutputChannel,
    Particle,
    PhysicalQuantity,
    PoPs,
    Q,
    RangeQuantity,
    Isotropic2d,
    MetaStable,
    Reaction,
    ReactionId,
    ReactionSuite,
    Regions1d,
    Uncorrelated,
    Unspecified,
    XYs2d,
    crossSectionAxes,
    pidFromZA,
)

from .mf1_header import libraryFromNlib, versionFromHeader
from kika._constants import NEUTRON_MASS_AMU
from .resonances import decodeMF2MT151

#: Where the tape identification record is kept, on the suite's provenance.
TAPE_ID_KEY = "tpid"

__all__ = ["decodeMF3MT", "decodeMF1MT451", "decodeReactionSuite"]

#: MF numbers this decoder converts into the model (the photon files, MF12-15,
#: are handled beside them). Everything else the tape carries -- parsed or
#: not -- is declared unsupported by the report rather than silently skipped.
SUPPORTED_MF = (1, 2, 3, 4, 5, 6, 7, 31, 32, 33, 34, 35, 40)

#: Of those, the ones whose content belongs to the ``covarianceSuite``
#: (§25.1.1) rather than to the ``reactionSuite``. Kept as a set of its own
#: because MF5 broke the rule the redirect loop used to assume — that
#: "supported and not one of 1, 2, 3, 4" meant "covariance". MF5 is neither:
#: it is reactionSuite content, and since the MF5 adapter landed it is decoded
#: like the four. MF6 is the second of the same kind and is decoded the same
#: way, one product at a time rather than one section.
COVARIANCE_MF = (31, 32, 33, 34, 35, 40)

#: The photon production files. Decoded by :mod:`.photons`, which
#: declares per MT what it keeps verbatim instead.
PHOTON_MF = (12, 13, 14, 15)

#: The radioactive-production files of a reaction. Decoded by
#: :mod:`.productions` into ``suite.productions``, which declares per state what
#: it keeps as text instead.
ACTIVATION_MF = (8, 9, 10)


def _za(section) -> int:
    """ZA, **rounded** rather than truncated.

    ``parse_number`` now converts an ENDF float with one correctly rounded
    decimal conversion, so Th-232's ``9.023200+4`` reads exactly 90232; before
    that fix it read ``90231.99999999999``, and ``int()`` on that named Ac-231.
    Rounding stays because a ZA is an integer whatever float a file writes.
    See :func:`kika.nuclear_data.model.provenance._asEndfInt`.
    """
    value = getattr(section, "zaid", None)
    if value is None:
        value = getattr(section, "_za", None)
    return int(round(float(value))) if value is not None else 0


def decodeMF3MT(mf3mt, report: Optional[ConversionReport] = None) -> Tuple[Reaction, ConversionReport]:
    """One MF3/MT section → a :class:`Reaction` with an ``eval``-labelled form.

    The cross section becomes a ``regions1d`` built from the file's own
    ``(NBT, INT)`` pairs, which is the honest representation: a table with three
    interpolation laws has three regions, not one "dominant" law with the rest
    hidden in a metadata dict.

    ``QI`` becomes the output channel's ``Q``; ``QM`` and ``LR`` go to
    provenance. See :class:`EndfProvenance` for why.
    """
    report = report if report is not None else ConversionReport()

    energies = np.asarray(mf3mt.energies, dtype=float)
    values = np.asarray(mf3mt.cross_sections, dtype=float)
    regions = [(int(nbt), int(code)) for nbt, code in mf3mt.energy_interpolation]

    blank = np.flatnonzero((energies == 0) & (values == 0) & (np.maximum.accumulate(energies) > 0))
    if blank.size:
        # A (0, 0) pair after a positive energy is no point: a line that ends early,
        # its blank fields read as zeros (JEFF-4.0 MT102 of Mo-100 and Ru-101, NP one
        # too large; Nd-143 and Sm-152, two; Cs-134, a short line inside the record and
        # its 200 MeV point after it). Dropped and declared; every stated value is kept.
        report.approximated(
            f"MT{mf3mt.number}: MF3 declares NP={energies.size} and {blank.size} of its pairs "
            f"are (0, 0) after a positive energy, at positions {[int(i) + 1 for i in blank]}; "
            f"those are blank fields, not points, and are not read as points",
            unaffectedScopes=("cross-sections",))
        keep = np.ones(energies.size, dtype=bool)
        keep[blank] = False
        energies, values = energies[keep], values[keep]
        removedBefore = np.cumsum(~keep)
        regions = [(int(nbt) - int(removedBefore[min(int(nbt), keep.size) - 1]), code) for nbt, code in regions]
        regions = [r for i, r in enumerate(regions) if i == 0 or r[0] > regions[i - 1][0]]

    if not regions and energies.size:
        regions = [(int(energies.size), 2)]
        report.approximated(
            f"MT{mf3mt.number}: MF3 carried no interpolation regions; assumed a "
            f"single lin-lin region over all {energies.size} points"
        )

    axes = crossSectionAxes()
    crossSection = CrossSection()
    crossSection[EVAL_LABEL] = Regions1d.fromEndfRegions(
        energies, values, regions, axes=axes, label=EVAL_LABEL
    )

    provenance = EndfProvenance(
        mat=getattr(mf3mt, "_mat", None),
        awr=mf3mt.atomic_weight_ratio,
        za=_za(mf3mt),
        qm=mf3mt.q_mass_difference,
        lr=mf3mt.breakup_flag,
        interpolationRegions=regions,
    )

    channel = OutputChannel(Q=Q(value=_qi(mf3mt, report), unit="eV"))

    reaction = Reaction(
        id=ReactionId(label=f"MT{mf3mt.number}", ENDF_MT=int(mf3mt.number)),
        crossSection=crossSection,
        outputChannel=channel,
        provenance=provenance,
    )
    return reaction, report


def _qi(mf3mt, report: ConversionReport) -> Optional[float]:
    value = mf3mt.q_reaction
    if value is None:
        report.lost(f"MT{mf3mt.number}: MF3 carried no QI, so the reaction Q is unknown")
        return None
    return float(value)


def _neutron() -> Particle:
    """The projectile as FUDGE's PoPs states it, with kika's neutron mass.

    The mass is :data:`~kika._constants.NEUTRON_MASS_AMU`, not FUDGE's
    1.00866491574: the target's mass above is AWR times this constant and
    MF1/451's AWR is derived back as their ratio, so any other value would
    move AWR on a round trip. The halflife is FUDGE's 881.5 s, because §12
    requires one on a ``baryon``.
    """
    return Particle(id="n", mass=PhysicalQuantity(value=NEUTRON_MASS_AMU, unit="amu"),
                    spin=PhysicalQuantity(value=0.5, unit="hbar"), parity=1, charge=0,
                    halflife=PhysicalQuantity(value=881.5, unit="s"))


def _projectile(headerProvenance) -> Tuple[str, Optional[Particle]]:
    """``(pid, particle)`` of the projectile, from MF1/451's NSUB = 10·IPART + ITYPE.

    The first version wrote ``"n"`` on every suite, so an alpha-incident tape
    (NSUB 20040) decoded as a neutron one and its AWI and NSUB could not be
    derived back. IPART is the projectile's ZA (ENDF-102 §1.1): 1 is the
    neutron, 0 the photon, 1001…2004 the light ions. A light ion's mass is
    AWI neutron masses, as the target's is AWR, so the header round trips
    through GNDS. Anything else -- electrons (IPART 11) and a header with no
    NSUB -- stays the neutron the sublibraries kika decodes assume.
    """
    fields = getattr(headerProvenance, "headerFields", None) or {}
    nsub = fields.get("nsub")
    ipart = int(nsub) // 10 if nsub not in (None, "") else 1
    if ipart == 1 or headerProvenance is None:
        return "n", _neutron()
    if ipart == 0:
        return "photon", Particle(id="photon", mass=PhysicalQuantity(value=0.0, unit="amu"),
                                  spin=PhysicalQuantity(value=1.0, unit="hbar"),
                                  parity=1, charge=0)
    if ipart < 1000:
        return "n", _neutron()
    awi = fields.get("awi")
    # AWI of a light ion is its nuclear mass; PoPs carries the atomic one.
    from .light_masses import atomicFromRatio

    mass = (PhysicalQuantity(value=atomicFromRatio(ipart, awi), unit="amu")
            if awi else None)
    pid = pidFromZA(ipart)
    return pid, Nuclide(id=pid, Z=ipart // 1000, A=ipart % 1000, mass=mass)


def decodeMF1MT451(mt451, report: Optional[ConversionReport] = None):
    """MF1/451 → ``(PoPs, Evaluated style, EndfProvenance)``.

    The whole 451 header goes to provenance verbatim. Most of it is ENDF
    bookkeeping with no GNDS counterpart (``NLIB``, ``NMOD``, ``LDRV``, ...) and
    the encoder has to write it back unchanged.
    """
    report = report if report is not None else ConversionReport()

    fields = {
        name: getattr(mt451, attr, None)
        for name, attr in (
            ("lrp", "_lrp"), ("lfi", "_lfi"), ("nlib", "_nlib"), ("nmod", "_nmod"),
            ("elis", "_elis"), ("sta", "_sta"), ("lis", "_lis"), ("liso", "_liso"),
            ("nfor", "_nfor"), ("awi", "_awi"), ("emax", "_emax"), ("lrel", "_lrel"),
            ("nsub", "_nsub"), ("nver", "_nver"), ("ldrv", "_ldrv"),
            # TEMP is physics rather than bookkeeping, but MF1/451 is the only
            # place ENDF states the target temperature and the encoder has to
            # write it back, so it travels with the rest of the header.
            ("temp", "_temp"),
        )
    }
    # Read through the **public properties**, not through guessed private names.
    # The first version of this guessed `_laboratory`, `_authors`, `_eval_date`
    # and four more from the property names; the real fields are `_alab`,
    # `_auth`, `_edate`, `_ref`, `_ddate`, `_rdate`, `_zsymam`. `getattr(..., None)`
    # meant every one silently returned "", so every reactionSuite decoded
    # had an empty evaluationInfo and an empty `evaluation`. Nothing
    # caught it until the façade was compared against the body it replaced.
    evaluationInfo = {
        name: getattr(mt451, name, None) or ""
        for name in ("laboratory", "authors", "eval_date", "reference",
                     "dist_date", "revision_date", "material_id")
    }

    # The NWD descriptive records and the NXC directory. Neither is physics and
    # neither is parsed into anything else -- `evaluationInfo` covers the seven
    # fields of the first two text records and nothing covers the remaining
    # ~600 lines of an evaluator's comment block -- so an encoder that does not
    # keep them can only approximate the section. `_text_lines` is the whole
    # section's raw lines, header included, so the text starts at index 4; the
    # ID columns are dropped because they are regenerated on the way out.
    nwd = int(getattr(mt451, "_nwd", 0) or 0)
    rawLines = getattr(mt451, "_text_lines", None) or []
    descriptiveText = [line[:66] for line in rawLines[4:4 + nwd]]
    if nwd and len(descriptiveText) < nwd:
        report.warn(
            f"MF1/451 declares NWD={nwd} descriptive records but only "
            f"{len(descriptiveText)} were kept, so it cannot be written back "
            f"as it was read"
        )

    provenance = EndfProvenance(
        mat=getattr(mt451, "_mat", None),
        awr=getattr(mt451, "atomic_weight_ratio", None),
        za=_za(mt451),
        headerFields=fields,
        evaluationInfo=evaluationInfo,
        descriptiveText=descriptiveText,
        directory=[tuple(entry) for entry in getattr(mt451, "_directory", None) or []],
    )

    za = _za(mt451)
    pops = PoPs()
    if za == 1:
        # n + n: the target is the neutron, a baryon; a Nuclide with Z = 0 has no element to go in
        pops.add(_neutron())
    elif za:
        # AWR is the target's mass in neutron masses; PoPs states it in amu.
        # FUDGE fills the mass the same way, and it is what lets MF1/451 be
        # derived again from a GNDS file this suite is written to.
        awr = getattr(mt451, "atomic_weight_ratio", None)
        mass = (PhysicalQuantity(value=float(awr) * NEUTRON_MASS_AMU, unit="amu")
                if awr else None)
        # STA=1 is spelled as FUDGE spells it, the literal "unstable": the flag
        # is the evaluator's, not a decay fact, and this is how it survives GNDS.
        halflife = "unstable" if getattr(mt451, "_sta", None) else None
        # The target's level energy is ELIS, 0 for a ground state. FUDGE's
        # toENDF6 reads it (`target.energy[0]`) and stops without it, so a
        # GNDS file kika writes from a tape could not be written back to ENDF
        # by FUDGE (found by the FUDGE oracle, test_fudge_in_the_loop).
        # LIS too: a metastable target (ENDF/B-VIII.1 Re-186m1, LIS=4) is
        # that level, and MF1/451's LIS/ELIS/LISO are derived back from it.
        elis = getattr(mt451, "_elis", None)
        lis, liso = int(getattr(mt451, "_lis", 0) or 0), int(getattr(mt451, "_liso", 0) or 0)
        # An isomer's target is its level, named in GNDS by the metastable alias (Cd115_m1 -> Cd115_e1)
        pops.add(Nuclide(id=pidFromZA(za, lis), Z=za // 1000, A=za % 1000, mass=mass,
                         halflife=halflife, nuclearLevel=lis,
                         energy=PhysicalQuantity(value=float(elis or 0.0), unit="eV")))
        if lis and liso:
            alias = f"{pidFromZA(za)}_m{liso}"
            pops.aliases[alias] = MetaStable(id=alias, pid=pidFromZA(za, lis), metaStableIndex=liso)

    style = Evaluated(
        label=EVAL_LABEL,
        # FUDGE's spelling, so a GNDS file kika writes says what one FUDGE
        # writes: the NLIB name ("JEFF") and "NVER.LREL.NMOD". The bare numbers
        # this used to write lost LREL and NMOD, and no other reader knew them.
        library=libraryFromNlib(fields.get("nlib")),
        version=versionFromHeader(fields.get("nver"), fields.get("lrel"), fields.get("nmod")),
        date=gndsDate(evaluationInfo.get("eval_date"), report),
    )
    # The same block, as GNDS carries it: FUDGE writes the NWD records into the
    # evaluated style's `documentation/endfCompatible`, one line per record, and
    # reads them back from there on the way to ENDF. Without this an ENDF->GNDS
    # conversion writes an empty <documentation/> and the comment block is gone
    # from the file. Trailing blanks are dropped because the writer pads every
    # record back to 66 columns, so the round trip stays byte-identical.
    if descriptiveText:
        from kika.nuclear_data.model.documentation import (Documentation,
                                                           DocumentationText)
        style.documentation = Documentation(endfCompatible=DocumentationText(
            text="\n".join(line.rstrip() for line in descriptiveText)))
    return pops, style, provenance, report



def _isomerInResonancePoPs(suite) -> None:
    """An isomeric target's level, not its ground state, in the resonance formalisms' PoPs."""
    target = suite.PoPs.get(suite.target)
    level = int(getattr(target, "nuclearLevel", 0) or 0)
    if not level:
        return
    formalisms = [region.formalism for region in suite.resonances.resolved]
    formalisms.append(getattr(suite.resonances.unresolved, "tabulatedWidths", None))
    ground = pidFromZA(target.ZA)
    for formalism in formalisms:
        pops = getattr(formalism, "PoPs", None)
        particle = pops.particles.pop(ground, None) if pops is not None else None
        if particle is not None:
            particle.id, particle.nuclearLevel = target.id, level
            pops.add(particle)


def _levelPair(suite, mt: int, known) -> list:
    """The ejectile and residual a level MT names, when no file gave the reaction products."""
    from kika.nuclear_data.model.endf_conversion import isomerLevel, levelSeries
    from kika.nuclear_data.model.pops import Nuclide, zaFromPid

    series = levelSeries(int(mt), isomerLevel(suite))
    if series is None or series[1] == 2:
        return []
    _, ejectile, level = series
    residual = suite.PoPs.get(suite.target).ZA + zaFromPid(suite.projectile) - ejectile
    pair = [(pidFromZA(ejectile), ejectile, 0), (pidFromZA(residual, level), residual, level)]
    stated = {zaFromPid(pid) for pid in known}
    pair = [entry for entry in pair if entry[1] not in stated]
    for pid, za, lfs in pair:
        if suite.PoPs.particles.get(pid) is None:
            suite.PoPs.add(Nuclide(id=pid, Z=za // 1000, A=za % 1000, nuclearLevel=lfs))
    return [pid for pid, _, _ in pair]


def _summationMTs(present) -> set:
    """Which of *present* are §21.1 ``crossSectionSums`` rather than reactions.

    **A summation MT is one the file states *and* gives the partials of.** MT1
    is always one, because MT2 is always there. MT103 is one in an evaluation
    that also writes MT600-649 and an ordinary reaction in one that does not --
    the same MT number, two different things, decided by what the file carries
    beside it. ENDF-6 does not mark them, so this is derived rather than read.

    Why it matters, and it is not tidiness: §21 exists because a redundant
    quantity has no independent content. Perturbing MT1 and MT2 as if they were
    two reactions double-counts the elastic; re-deriving MT1 after MT2 moves is
    the correct operation and it needs somewhere to look up "what is MT1 a sum
    of". ``reactionByENDF_MT`` searches both containers, so nothing that asks
    for an MT by number notices the move.

    The rules are :data:`kika._constants.MF3_SUM_RULES`, shared with
    :mod:`kika.endf.writers.redundant`, which rebuilds these same sections after
    an edit. One table, so the two cannot disagree about what MT4 is made of.
    """
    from kika.endf.writers.redundant import resolve_sum_components

    available = set(int(mt) for mt in present)
    return {mt for mt in available if resolve_sum_components(mt, available)}

def _targetSpinFromMF2(suite, provenance) -> None:
    """MF2's SPI as the target's spin in the suite's PoPs.

    FUDGE puts it there (``micro_fe56.gnds.xml``: the top-level ``fe56``
    nucleus has its spin, besides the formalism's own PoPs), and it is where
    the resonance reconstruction of a GNDS file looks: without it, a GNDS file
    kika wrote from a tape could not be processed (``context-missing``).

    An R-Matrix Limited range (LRF=7) has no SPI: its CONT record holds 0
    there, and the target's spin is the elastic pair's (Cl-35 B-VIII.1: 0 in
    the range, 3/2 on the pair). So RML speaks through the pair, not the range.

    Only an unambiguous spin is moved: one isotope (NIS=1) and every range
    stating the same one. A natural element with several isotopes has no
    single target spin, and is left as the file is.
    """
    fields = getattr(provenance, "headerFields", None) or {}
    if len(fields.get("isotopes") or []) != 1:
        return
    spins = {float(r["spi"]) for r in fields.get("regions") or []
             if r.get("spi") is not None and (r.get("lru"), r.get("lrf")) != (1, 7)}
    from .resonances import _elasticTargetSpin
    spins |= {s for s in (_elasticTargetSpin(r.formalism) for r in suite.resonances.resolved) if s is not None}
    target = suite.PoPs.get(suite.target)
    if len(spins) != 1 or target is None or target.spin is not None:
        return
    target.spin = PhysicalQuantity(value=spins.pop(), unit="hbar")


def _groundStateQOfContinua(suite) -> None:
    """A continuum's (and MT103-107's) Q as GNDS states it: QM, with its QI flagged.

    The residual of these reactions is in no particular level, so the channel's
    Q is the ground state's, MF3's QM; their QI is the threshold's bookkeeping,
    which FUDGE keeps as a ``QI=`` flag on every one of them in all 558 of
    NNDC's ENDF/B-VIII.1 files (:data:`QI_FLAGGED_MTS`). Read as kika used to,
    the model of a tape and the model of NNDC's GNDS of it disagreed on what
    the same Q meant (Fe-56 MT91: QI -2.334 MeV against 0), and kika's own GNDS
    lost the evaluator's QM where it differs from its levels' (MT649, 400 eV).
    The tape's QI stays in ``headerFields["qi"]``, where the MF3 encoder
    reads it, so the round trip does not move.
    """
    from kika.nuclear_data.model.endf_conversion import (QI_FLAGGED_MTS, EndfConversionFlags,
                                                         reactionHref)

    flags = EndfConversionFlags.of(suite)
    for reaction in suite.reactions:
        provenance = reaction.provenance
        q = getattr(getattr(reaction, "outputChannel", None), "Q", None)
        if (reaction.ENDF_MT is None or int(reaction.ENDF_MT) not in QI_FLAGGED_MTS
                or getattr(provenance, "sourceFormat", None) != "endf"
                or getattr(provenance, "qm", None) is None or getattr(q, "value", None) is None):
            continue
        qi = float(q.value)
        if flags is None:
            flags = EndfConversionFlags()
            suite.applicationData.entries.append(flags)
        if qi != float(provenance.qm):
            # Where the derivation states it too: only a QI the Q is not.
            provenance.headerFields = dict(provenance.headerFields or {}, qi=qi)
        flags.conversions.append((reactionHref(reaction) + "/outputChannel/Q", f"QI={qi!r}"))
        q.value = float(provenance.qm)


def _captureResidual(suite, formalism, reaction, neutronMass: float) -> None:
    """A capture pair's particles where GNDS keeps them: the photon as ejectile and
    the compound nucleus, with the pair's MB, in the formalism's PoPs.

    ENDF lists no residual among a capture's products when MF6 states only the
    photons, so the pair matching by products finds none. The compound nucleus is
    the target plus one neutron by definition. Its spin and parity stay unstated:
    ENDF writes them 0 for a capture residual.
    """
    from kika.nuclear_data.model.pops import Nuclide, PoPs, pidFromZA

    target = suite.PoPs.get(suite.target)
    if not isinstance(target, Nuclide) or target.ZA is None or target.nuclearLevel:
        return
    pid = pidFromZA(target.ZA + 1)
    if reaction.ejectile is None:
        reaction.ejectile = "photon"
    if formalism.PoPs is None:
        formalism.PoPs = PoPs(name="resolved resonances")
    if formalism.PoPs.particles.get(pid) is None:
        formalism.PoPs.add(Nuclide(
            id=pid, Z=target.Z, A=target.A + 1,
            mass=PhysicalQuantity(value=float(reaction.kinematics.particleB.massRatio) * neutronMass,
                                  unit="amu")))


def _fissionQOfTheTape(suite) -> None:
    """A fission channel's Q is MF1/458's EFR+ENP+EGP, as NNDC's GNDS states it; MF3's QI is a ``QI=`` flag."""
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags, reactionHref

    flags = EndfConversionFlags.of(suite)
    for container in (suite.reactions, suite.sums, suite.fissionComponents):
        for reaction in container:
            provenance = reaction.provenance
            q = getattr(getattr(reaction, "outputChannel", None), "Q", None)
            prompt = _promptFissionRelease(reaction)
            if (prompt is None or getattr(provenance, "sourceFormat", None) != "endf"
                    or getattr(provenance, "qm", None) is None or getattr(q, "value", None) is None):
                continue
            qi = float(q.value)
            if flags is None:
                flags = EndfConversionFlags()
                suite.applicationData.entries.append(flags)
            provenance.headerFields = dict(provenance.headerFields or {}, qi=qi)
            flags.conversions.append((reactionHref(reaction) + "/outputChannel/Q", f"QI={qi!r}"))
            q.value = prompt


def _promptFissionRelease(reaction):
    """MF1/458's EFR+ENP+EGP at 1e-5 eV, where NNDC's GNDS (FUDGE) takes them; or ``None``."""
    data = getattr(getattr(reaction, "outputChannel", None), "fissionFragmentData", None)
    releases = list(getattr(data, "fissionEnergyReleases", None) or [])
    if not releases:
        return None
    terms = [getattr(releases[0], name, None)
             for name in ("promptProductKE", "promptNeutronKE", "promptGammaEnergy")]
    if any(term is None for term in terms):
        return None
    return float(sum(float(term.evaluate(1e-5)) for term in terms))


def _pairParticlesFromMF2(suite) -> None:
    """What an RML pair (LRF=7) states of its two particles, where a GNDS
    file keeps it: the ejectile on the ``resonanceReaction``, each particle's
    mass, spin and parity in the formalism's own PoPs (§19.3.1).

    Read from ENDF, a pair carries all of it in its ``kinematics``, which is
    ENDF-only and is not written to GNDS. Read back, the RML preparation
    rebuilds the pair from the PoPs, the formalism's before the suite's, and
    the ejectile, as from NNDC's files (``ejectile="H1"``, S35's ``3/2+``).
    Without them kika could not process its own GNDS of Cl-35 ("native RML
    particle Cl35 lacks ..."), and with the suite's masses alone its (n,p) came
    1.6e-3 off: MA is the proton's nuclear mass, 0.99862 neutrons, and the
    suite's H1 is the atom's.

    The two particles are the linked reaction's products, matched by nuclear
    charge, so an excited residual keeps its own level (``S35_e1``) and the
    ground state's spin is never the level's. A particle the formalism's PoPs
    already has (the target) only gets what it does not state; the neutron is
    the suite's. An ambiguous match, or two pairs of a range disagreeing on a
    particle, leave it as the file is.
    """
    from kika.nuclear_data.model.pops import Nuclide, PoPs
    from kika.nuclear_data.model.resonances import RMatrix

    def nuclearCharge(pid):
        particle = suite.PoPs.particles.get(pid)
        if isinstance(particle, Nuclide):
            return particle.Z
        return getattr(particle, "charge", None)

    neutron = suite.PoPs.particles.get(suite.projectile)
    if neutron is None or neutron.mass is None:
        return
    neutronMass = neutron.mass.convertedTo("amu").value
    for region in suite.resonances.resolved:
        formalism = region.formalism
        if not isinstance(formalism, RMatrix):
            continue
        stated = {}
        for channelReaction in formalism.resonanceReactions:
            kinematics = channelReaction.kinematics
            if kinematics is not None and channelReaction.reactionMT == 102:
                _captureResidual(suite, formalism, channelReaction, neutronMass)
                continue
            if kinematics is None or kinematics.effective or channelReaction.reactionMT is None:
                continue
            reactions = [r for r in suite.reactions if r.ENDF_MT == channelReaction.reactionMT]
            if len(reactions) != 1:
                continue
            products = [p.pid for p in reactions[0].outputChannel.products if p.pid != "photon"]
            target = getattr(suite.PoPs.get(suite.target), "id", suite.target)
            if channelReaction.reactionMT == 2 and target not in products:
                # kika's elastic lists the neutron alone; the residual is the target.
                products.append(target)
            products += _levelPair(suite, channelReaction.reactionMT, products)
            pair = []
            for particle in (kinematics.particleA, kinematics.particleB):
                match = [pid for pid in products if nuclearCharge(pid) == particle.charge]
                pair.append(match[0] if len(match) == 1 else None)
            if channelReaction.reactionMT == 2:
                # Elastic is the projectile and the target by definition; some tapes
                # write ZB=0 for a neutral pair (Cu-63), which no charge matches.
                pair = [suite.projectile, target]
            if None in pair or pair[0] == pair[1]:
                continue
            if channelReaction.ejectile is None:
                channelReaction.ejectile = pair[0]
            for pid, particle in zip(pair, (kinematics.particleA, kinematics.particleB)):
                stated.setdefault(pid, set()).add(
                    (float(particle.massRatio), float(particle.spin), int(particle.parity)))
        for pid, values in stated.items():
            known = suite.PoPs.particles.get(pid)
            if pid == suite.projectile or len(values) != 1 or not isinstance(known, Nuclide):
                continue
            ((massRatio, spin, parity),) = values
            if formalism.PoPs is None:
                formalism.PoPs = PoPs(name="resolved resonances")
            local = formalism.PoPs.particles.get(pid)
            if local is None:
                formalism.PoPs.add(Nuclide(
                    id=pid, Z=known.Z, A=known.A, nuclearLevel=known.nuclearLevel,
                    mass=PhysicalQuantity(value=massRatio * neutronMass, unit="amu"),
                    spin=PhysicalQuantity(value=spin, unit="hbar"), parity=parity))
                continue
            if local.mass is None:
                local.mass = PhysicalQuantity(value=massRatio * neutronMass, unit="amu")
            if local.spin is None:
                local.spin = PhysicalQuantity(value=spin, unit="hbar")
            if local.parity is None:
                local.parity = parity


def decodeReactionSuite(endf, report: Optional[ConversionReport] = None):
    """A parsed ``ENDF`` object → a :class:`ReactionSuite`, plus the report.

    MF1 (451, the nu-bars, 458 and 460), MF2-7 and the photon files MF12-15
    are read. The covariances are
    **not** part of a ``reactionSuite``: §25.1.1 makes ``covarianceSuite`` a
    root node in its own right, linked through ``externalFiles``, so
    MF31/33/34/35 go through
    :func:`~kika.endf.model_adapter.covariances.decodeCovarianceSuite` instead.
    Every MF present in the file that neither decoder reads is **declared**
    unsupported, which is the whole reason the report exists.
    """
    report = report if report is not None else ConversionReport()

    pops, style, headerProvenance = PoPs(), None, None
    mf1 = endf.mf.get(1) if hasattr(endf, "mf") else None
    if mf1 is not None and 451 in getattr(mf1, "mt", {}):
        pops, style, headerProvenance, report = decodeMF1MT451(mf1.mt[451], report)
    else:
        report.lost("no MF1/451: the evaluation has no header, so no PoPs and no style")

    target = next(iter(pops.aliases), None) or next(iter(pops.particles), "unknown")
    projectile, particle = _projectile(headerProvenance)
    suite = ReactionSuite(
        evaluation=(headerProvenance.evaluationInfo.get("material_id", "") if headerProvenance else ""),
        projectile=projectile,
        target=target,
        projectileFrame=Frame.lab,
    )
    # The projectile, after the target is named from the header's nuclide. An
    # ENDF tape states it only through NSUB, but a GNDS file has to: FUDGE's
    # toENDF6 looks up `PoPs[projectile]`, and a suite without it cannot be
    # written back to ENDF by anyone but kika. The neutron goes in
    # on every suite, as before: products name it even when it is not incident.
    if headerProvenance is not None:
        if "n" not in pops.particles:
            pops.add(_neutron())
        if particle is not None and projectile not in pops.particles:
            pops.add(particle)
    suite.PoPs = pops
    if style is not None:
        suite.styles.add(style)
    suite.provenance = headerProvenance
    # The tape's first line, verbatim, for writeEndfTape. A tape
    # is a container of materials and its label belongs to no one of them, so
    # it can only live beside the header, in the provenance.
    tapeId = getattr(endf, "tape_id", None)
    if headerProvenance is not None and tapeId is not None:
        headerProvenance.headerFields[TAPE_ID_KEY] = tapeId

    mf3 = endf.mf.get(3) if hasattr(endf, "mf") else None
    if mf3 is not None:
        present = sorted(getattr(mf3, "mt", {}))
        redundant = _summationMTs(present)
        for mt in present:
            reaction, report = decodeMF3MT(mf3.mt[mt], report)
            if mt in redundant:
                from kika.nuclear_data.model import CrossSectionSum, Summands, Add
                from kika.endf.writers.redundant import resolve_sum_components
                parts = resolve_sum_components(mt, set(present))
                links = []
                for part in parts:
                    container = "sums/crossSectionSums/crossSectionSum" if part in redundant else "reactions/reaction"
                    links.append(Add(f"/reactionSuite/{container}[@label='MT{part}']/crossSection"))
                reaction = CrossSectionSum(id=reaction.id, crossSection=reaction.crossSection,
                    outputChannel=reaction.outputChannel, provenance=reaction.provenance,
                    summands=Summands(links))
                suite.sums.append(reaction)
            else:
                suite.reactions.append(reaction)
    elif 7 in getattr(endf, "mf", {}):
        # A TSL tape (NSUB=12) has no MF3 by construction: its cross sections
        # are the scattering law, which MF7 states.
        from .thermal_scattering import attachThermalScattering

        report = attachThermalScattering(suite, endf, report)
    elif 23 in getattr(endf, "mf", {}):
        # A photo-atomic (NSUB=3) or electro-atomic (NSUB=113) tape: its cross
        # sections are MF23, and an atomic interaction has no MF3.
        from .photoatomic import attachPhotoatomic

        report = attachPhotoatomic(suite, endf, report)
    else:
        report.lost("no MF3: the evaluation carries no cross sections")

    # After MF3, and it has to be: the nu-bars hang off the fission reaction,
    # which does not exist until MF3/MT18 has been decoded.
    if mf1 is not None:
        from .fission_energy import attachFissionEnergyRelease
        from .multiplicity import attachNubar

        report = attachNubar(suite, mf1, report)
        # After the nu-bars, and it has to be: MF1/455 creates the channel's
        # fissionFragmentData, and MF1/458 adds to it.
        report = attachFissionEnergyRelease(suite, mf1, report)

    mf2 = endf.mf.get(2) if hasattr(endf, "mf") else None
    if mf2 is not None and 151 in getattr(mf2, "mt", {}):
        # The provenance is **kept**, not discarded. `encodeMF2MT151` needs it —
        # QX, LRX, LAD and the particle-pair columns have no model node — and
        # dropping it here left a suite whose resonances could be read and not
        # written. See `Resonances.provenance`.
        resonances, resonanceProvenance, report = decodeMF2MT151(mf2.mt[151], report)
        resonances.provenance = resonanceProvenance
        from .resonances import MF2_TAPE_KEY, mf2TapeOnly
        tapeOnly = mf2TapeOnly(mf2.mt[151], getattr(suite.provenance, "awr", None))
        if tapeOnly:
            resonanceProvenance.headerFields[MF2_TAPE_KEY] = tapeOnly
        suite.resonances = resonances
        _isomerInResonancePoPs(suite)
        _targetSpinFromMF2(suite, resonanceProvenance)
        from kika.nuclear_data.model.resonances import RMatrix
        for region in resonances.resolved:
            if isinstance(region.formalism, RMatrix):
                for channelReaction in region.formalism.resonanceReactions:
                    if channelReaction.reactionMT is None:continue
                    for container in ('reactions','sums'):
                        matching=[r for r in getattr(suite,container) if r.ENDF_MT==channelReaction.reactionMT]
                        if len(matching)==1:
                            channelReaction.href=f"/reactionSuite/{container}/{'reaction' if container=='reactions' else 'crossSectionSum'}[@label='{matching[0].label}']"
                            break

    mf4 = endf.mf.get(4) if hasattr(endf, "mf") else None
    if mf4 is not None:
        for mt in sorted(getattr(mf4, "mt", {})):
            report = _attachAngularDistribution(suite, mf4.mt[mt], mt, report)

    # After MF4, and it has to be: an MT that states both is **one**
    # `uncorrelated` in GNDS, not two forms, and this pass rewrites what that
    # one left rather than appending beside it.
    mf5 = endf.mf.get(5) if hasattr(endf, "mf") else None
    if mf5 is not None:
        for mt in sorted(getattr(mf5, "mt", {})):
            report = _attachEnergyDistribution(suite, mf5.mt[mt], mt, report)
    _sayWhenFamiliesStayEmpty(suite, report)

    # After MF5, and it has to be: an MT that states MF6 with a negative LAW
    # also states MF4 or MF5, and the deferring product must not overwrite the
    # `uncorrelated` those two passes built.
    mf6 = endf.mf.get(6) if hasattr(endf, "mf") else None
    if mf6 is not None:
        for mt in sorted(getattr(mf6, "mt", {})):
            report = _attachEnergyAngleDistributions(suite, mf6.mt[mt], mt, report)

    present = set(getattr(endf, "mf", {}))
    for mf in sorted(present - set(SUPPORTED_MF) - set(PHOTON_MF) - set(ACTIVATION_MF)):
        report.unsupportedNode(
            f"MF{mf} is present in the file and this decoder does not convert "
            f"it; it is absent from this reactionSuite",
            # A covariance file (MF40: activation covariances) changes no cross
            # section MF3/MF2 states; any other MF it does not convert might.
            unaffectedScopes=("cross-sections",) if 30 <= mf <= 40 else (),
        )
    for mf in sorted((present & set(SUPPORTED_MF)) & set(COVARIANCE_MF)):
        report.unsupportedNode(
            f"MF{mf} is present and parsed; it is a covariance file, so it "
            f"belongs to the covarianceSuite (§25.1.1) and not to this "
            f"reactionSuite. Call decodeCovarianceSuite for it.",
            # Uncertainties, not values: no cross section depends on them.
            unaffectedScopes=("cross-sections",),
        )

    # MF5 is decoded above, one section at a time. What stays here is the part
    # that is *not* about this reactionSuite: `report_gaps` names the laws the
    # *reader* kept as bytes -- LF=12 and anything a future revision adds --
    # and declaring MF5 supported without saying which laws only pass through
    # would turn a silent skip into a silent false claim of coverage.
    #
    # This list is narrower than it used to be, and `decodeMF5MT` covers the
    # difference. Since the reader learned LF=5/7/9/11 those laws are decoded
    # and so are *not* gaps here, while the model still has no node for them --
    # so the section-level decode states that loss itself rather than leaning
    # on this pass, which would now stay quiet about it.
    #
    # Note what is deliberately absent: no message sends the user to
    # `decodeCovarianceSuite` for MF5, which is what the old `- {1,2,3,4}` set
    # did and was simply false.
    if mf5 is not None:
        for mt in sorted(getattr(mf5, "mt", {})):
            for gap in getattr(mf5.mt[mt], "report_gaps", list)():
                report.unsupportedNode(gap)

    # MF6 needs the same `report_gaps` pass as MF5, and it is worth reading
    # even though every MF6 law *is* parsed: a product whose LAW is -14 or -15
    # defers its distribution to MF14 or MF15, and those have no parser — so
    # the section can be read in full and still not have the distribution in
    # hand. `_attachEnergyAngleDistributions` says the same thing from the
    # model's side, per product; this says it from the file's.
    if mf6 is not None:
        for mt in sorted(getattr(mf6, "mt", {})):
            for gap in getattr(mf6.mt[mt], "report_gaps", list)():
                report.unsupportedNode(gap)

    # QM and LR as GNDS states them: the excited residual and its decay
    # (`residuals.py`). After MF6, which may already have given the residual a
    # product of its own.
    from .residuals import attachResiduals
    report = attachResiduals(suite, report)

    # An RML pair's particles into PoPs and its ejectile, once every product
    # and residual of the reactions it names exists.
    if suite.resonances is not None:
        _pairParticlesFromMF2(suite)

    # The photons, after the residuals: a discrete level's photons are the
    # decay of the excited residual and go into the channel `attachResiduals`
    # just built.
    from .photons import attachPhotons
    report = attachPhotons(suite, endf, report)

    # MF8-10, after every reaction exists: an MF9 state's cross section is a
    # reference to its reaction's.
    from .productions import attachProductions
    report = attachProductions(suite, endf, report)

    # Last of the reaction passes, which all read the outputChannel Q as QI.
    _groundStateQOfContinua(suite)
    _fissionQOfTheTape(suite)

    if style is not None:
        report = _attachEvaluatedDomain(suite, style, headerProvenance, report)

    # Both ways to the same object: the tuple is unchanged, and the
    # attribute is the one that survives `suite, _ = ...`. §11.4.
    suite.report = report
    return suite, report


def _attachEvaluatedDomain(suite: ReactionSuite, style: Evaluated,
                           provenance: Optional[EndfProvenance],
                           report: ConversionReport) -> ConversionReport:
    """The ``evaluated`` style's ``temperature`` and ``projectileEnergyDomain``.

    ``RS_EvaluatedType`` makes both mandatory and the ENDF path was giving
    neither, so every GNDS file kika wrote from a tape failed validation on its
    fourth line. Both numbers are already read -- MF1/451 states the target
    temperature in TEMP and the upper limit in EMAX -- they were simply never
    put on the style.

    **This is not only about validity.** ``kika/gnds/encode.py``'s
    ``_SuiteWriter.domain`` reads the domain off this style to fill the
    ``domainMin``/``domainMax`` that ``xData_constant1d`` requires on every Q
    and multiplicity, and with no style to read it fell back to ENDF's
    assumed 1e-5 eV to 20 MeV. For a 150 MeV evaluation that is a *false*
    statement in the file, not a missing one.

    Called after the reactions because the lower bound is not in the header:
    ENDF has no EMIN, so it comes off the MF3 grid the file actually carries.
    Nothing is invented -- a suite with no cross sections keeps ``None`` and the
    writer's existing warning stays the truth.
    """
    header = provenance.headerFields if provenance is not None else {}

    temperature = header.get("temp")
    if temperature is not None:
        style.temperature = PhysicalQuantity(value=float(temperature), unit="K")

    maximum = header.get("emax")
    minima = [getattr(reaction.crossSection[label], "domainMin", None)
              for reaction in suite.reactions
              for label in reaction.crossSection]
    minima = [value for value in minima if value is not None and value == value]
    if maximum is None or not minima:
        report.warn(
            "MF1/451 gave no EMAX or the evaluation carries no cross section "
            "grid, so the evaluated style has no projectileEnergyDomain and "
            "the constant1d nodes fall back to the range ENDF assumes"
        )
        return report
    style.projectileEnergyDomain = RangeQuantity(
        min=float(min(minima)), max=float(maximum), unit="eV"
    )
    return report


def _attachAngularDistribution(suite: ReactionSuite, mf4mt, mt: int,
                               report: ConversionReport) -> ConversionReport:
    """Hang one MF4 section on the product of its reaction that MT names.

    That is the neutron except for MT600-849, whose MF4 is the outgoing p, d,
    t, He-3 or alpha (:func:`~.angular.mf4Ejectile`).

    GNDS puts a distribution on a *product* of an output channel, not on the
    reaction — which is why an MF4 section with no MF3 counterpart has nowhere
    to go, and is reported rather than dropped into an invented reaction.
    """
    from .angular import decodeMF4MT, mf4Ejectile

    # `findReaction...`, not `reactionByENDF_MT`: the strict one raises, so the
    # branch below was unreachable when this was written. It never fired because
    # every MF4/MT on the tapes tested has an MF3/MT, which is exactly the sort
    # of thing that stays hidden until the one tape where it is not true.
    reaction = suite.findReactionByENDF_MT(mt)
    if reaction is None:
        report.lost(
            f"MF4/MT{mt} has no MF3/MT{mt} to hang from; GNDS attaches a "
            f"distribution to a product of a reaction, and there is no reaction"
        )
        return report

    distribution, provenance, report = decodeMF4MT(mf4mt, report)
    if distribution is None:
        return report

    channel = reaction.outputChannel
    channel.genre = "twoBody"
    # `ensureProduct`, not a fresh `Product`: MF1's nu-bar may already have put
    # a neutron on this channel, and §17.2.1 gives one product one multiplicity
    # *and* one distribution. Appending here produced two neutrons on the
    # fission channel of every fissile tape -- see `OutputChannel.ensureProduct`.
    product = channel.ensureProduct(mf4Ejectile(mt))
    product.provenance = provenance
    if product.distribution is None:
        product.distribution = Distribution()
    product.distribution[EVAL_LABEL] = distribution
    return report


def _sayWhenFamiliesStayEmpty(suite, report: ConversionReport) -> None:
    """MF1/455's families with no spectrum after MF5: say why, once.

    The per-family split of the delayed nu-bar is MF5/455's subsection weights.
    In all 146 evaluations with an MF5/455 in ENDF/B-VIII.0/VIII.1, JEFF-4.0 and
    JENDL-5 it is there with NK = NNF and `attachDelayedSpectra` places it; the
    families stay empty only when the file has no MF5/455 at all (or a
    mismatch that function has already reported as a loss). Nothing of the
    file is missing from the model then, so this is a warning, not a loss.
    """
    from .multiplicity import DELAYED_NUBAR_LABEL

    reaction = suite.findReactionByENDF_MT(18)
    data = getattr(getattr(reaction, "outputChannel", None), "fissionFragmentData", None)
    families = list(getattr(data, "delayedNeutrons", None) or ())
    if not families or any(f.product is not None and f.product.distribution is not None
                           for f in families):
        return
    report.warn(
        f"MF1/455: the {len(families)} precursor families have their decay "
        f"rates and no spectrum or multiplicity of their own -- the per-family "
        f"split is MF5/455's subsection weights, and none was placed on them "
        f"(no MF5/455 in this file, or one reported above). The aggregate "
        f"delayed nu-bar is on the '{DELAYED_NUBAR_LABEL}' multiplicitySum"
    )


def _attachEnergyDistribution(suite: ReactionSuite, mf5mt, mt: int,
                              report: ConversionReport) -> ConversionReport:
    """Hang one MF5 section on the neutron product of its reaction.

    **MF4 and MF5 are one node, not two.** §18.3's ``uncorrelated`` is the
    evaluation stating P(mu|E) and P(E'|E) separately, which is exactly what a
    tape carrying both files does, so this pass *rewrites* what
    :func:`_attachAngularDistribution` left rather than appending beside it.
    Three shapes come out of that, and the third is the commonest in the
    library by two orders of magnitude:

    ==============  ==============  ====================================
    MF4             MF5             result
    ==============  ==============  ====================================
    yes             no              ``angularTwoBody`` — untouched here
    yes             yes             ``uncorrelated``, both halves stated
    no              yes             ``uncorrelated``, angular **inferred**
    ==============  ==============  ====================================

    **The third row is an inference, it is reported as one, and it fires on cut
    tapes only.** Measured 2026-08-24 over ENDF/B-VIII.1's 595 MF5 sections:
    **zero** of the 487 modellable ones lack an MF4 sibling. So the row is a
    rule for trimmed and partial tapes — the committed ``micro_pfns_tape`` is
    one, its cut having dropped Cf-252's real MF4/MT18 — and not a description
    of the library. Where it does fire, ENDF says nothing about angle: §5
    leaves the emission isotropic in the lab by convention, and the GNDS
    distribution agrees (126 095 ``isotropic2d`` against 406 ``XYs2d`` in the
    ``uncorrelated/angular`` position). Agreeing with a convention is still not
    reading a number, so it goes to ``report.approximations``: a loss is
    visible, an approximation looks like data.
    """
    from .energy import decodeMF5MT

    # Decode **before** looking for a reaction. The two questions are
    # independent — "can kika model this law?" and "is there a product to hang
    # it on?" — and asking them the other way round made an unmodellable
    # MT455 come back as "there is no MF3/MT455" with no word about the law,
    # which is a true sentence that leaves the reader with the wrong idea.
    if mt == 455:
        # Not a weighted sum: one spectrum per precursor family, and its home
        # is §18.4's delayedNeutrons on the fission channel.
        from .fission_energy import attachDelayedSpectra

        placed, report = attachDelayedSpectra(suite, mf5mt, report)
        if placed:
            return report

    energy, provenance, report = decodeMF5MT(mf5mt, report)

    reaction = suite.findReactionByENDF_MT(mt)
    if reaction is None:
        # MT455 lands here only when `attachDelayedSpectra` found no MF1/455
        # families to put its spectra on (a cut tape, or an evaluation with
        # MF5/455 and no MF1/455): the delayed spectrum has no cross section,
        # so no MF3 and no reaction. Declared rather than dropped.
        report.lost(
            f"MF5/MT{mt} has no MF3/MT{mt} to hang from; GNDS attaches a "
            f"distribution to a product of a reaction, and there is no "
            f"reaction. For MT455 the home is §18.4's delayedNeutrons, which "
            f"MF1/455 builds and this evaluation does not carry. The section "
            f"is absent from this reactionSuite and from anything written back "
            f"from it"
        )
        return report

    channel = reaction.outputChannel
    standing = channel.products.byPid("n")
    if energy is None and not standing:
        # A law with no model node, on a channel that has no neutron product
        # either — nothing read MF4 and no nu-bar built one. The provenance
        # would have nowhere to live but a **hollow** product: a `<product>`
        # with no multiplicity and no distribution, which §17.2.1 does not
        # admit and which would trade one declared loss for an invalid node.
        # So the section is declared instead, and it is not written back.
        report.lost(
            f"MF5/MT{mt} states only laws kika does not model and its reaction "
            f"has no neutron product to carry the section's provenance; it is "
            f"absent from this reactionSuite and from anything written back "
            f"from it. A product holding neither a multiplicity nor a "
            f"distribution is not a place to put it"
        )
        return report

    product = channel.ensureProduct("n")

    # One product, one provenance. MF4's fields are flat in `headerFields` and
    # MF5's live under its own key, so neither file overwrites the other and
    # `encodeMF4MT` keeps reading exactly what it wrote.
    existing = getattr(product, "provenance", None)
    if existing is not None and getattr(existing, "sourceFormat", None) == "endf":
        existing.headerFields["mf5"] = provenance.headerFields["mf5"]
    else:
        product.provenance = provenance

    if energy is None:
        # NK>1, or a law with no model node, on a product that exists anyway.
        # The provenance carries the whole section, so the tape still comes
        # back; the reactionSuite gains no distribution, and `decodeMF5MT` has
        # already said why.
        return report

    if product.distribution is None:
        product.distribution = Distribution()
    existingForm = product.distribution.get(EVAL_LABEL)

    angular, frame = _angularHalf(existingForm, mt, report)
    if angular is None:
        return report

    product.distribution[EVAL_LABEL] = Uncorrelated(
        angular=angular, energy=energy, productFrame=frame
    )
    # Not two-body: `twoBody` says the kinematics fix E' from mu, and a section
    # that tabulates P(E'|E) independently is the statement that they do not.
    channel.genre = "NBody"
    return report



def _attachEnergyAngleDistributions(suite: ReactionSuite, mf6mt, mt: int,
                                    report: ConversionReport) -> ConversionReport:
    """Hang one MF6 section on the products of its reaction, creating them.

    **This is the pass that makes an output channel more than a neutron.** MF4
    and MF5 describe the one secondary their files are about, so both passes
    reach for ``ensureProduct('n')``; MF6 names every product the reaction has
    — C-12's MT5 lists twenty-one, and a Fe-56 section a hundred and two — and
    each carries its own yield and its own law.

    The provenance goes on the **reaction**, under an ``"mf6"`` key beside
    MF3's flat fields, because MF6 is one section per MT the way MF3 is. Each
    of its per-product records names the pid it produced, and that is what
    :func:`~kika.endf.model_adapter.energy_angle.encodeMF6MT` looks the form up
    by on the way out.
    """
    from .energy_angle import decodeMF6MT

    # Decode before looking for a reaction, for the reason
    # `_attachEnergyDistribution` gives: "can kika model these laws?" and "is
    # there a channel to hang them on?" are independent questions, and asking
    # them the other way round hides the first behind the second.
    entries, provenance, report = decodeMF6MT(mf6mt, report)

    reaction = suite.findReactionByENDF_MT(mt)
    if reaction is None:
        report.lost(
            f"MF6/MT{mt} has no MF3/MT{mt} to hang from; GNDS attaches a "
            f"distribution to a product of a reaction, and there is no "
            f"reaction. The section is absent from this reactionSuite and "
            f"from anything written back from it"
        )
        return report

    # One reaction, one provenance. MF3's fields are flat in `headerFields`
    # and MF6's live under their own key, so neither file decides the other's
    # -- the same rule MF4 and MF5 follow on a product.
    existing = getattr(reaction, "provenance", None)
    if existing is not None and getattr(existing, "sourceFormat", None) == "endf":
        existing.headerFields["mf6"] = provenance.headerFields["mf6"]
    else:
        reaction.provenance = provenance

    channel = reaction.outputChannel
    channel.genre = _channelGenre(mf6mt, mt)

    for label, pid, multiplicity, distribution in entries:
        # `ensureProduct` matches on the label, which is what lets two
        # subsections of one section name the same particle and still get two
        # nodes -- and what lets MF6's neutron on a fission channel be the
        # product MF1's nu-bar already put there, since both are labelled 'n'.
        product = channel.ensureProduct(pid, label)
        _attachMultiplicity(product, multiplicity, label, mt, report)
        if distribution is None:
            continue
        # LAW=0 states no distribution; it does not state that there is none.
        # On a fission channel MF4/MF5 got here first (ENDF/B-VIII.1 U-235:
        # JP=11, a LAW=0 neutron, and the prompt spectrum in MF5/MT18), and
        # replacing their `uncorrelated` with an `unspecified` threw the PFNS
        # away. The distributed GNDS
        # file keeps the MF5 spectrum on that neutron, and so does this. The
        # MF6 section still comes back whole: LAW=0 is re-encoded from the
        # provenance with no body, whatever form the product carries.
        existing = (product.distribution.get(EVAL_LABEL)
                    if product.distribution is not None else None)
        if isinstance(distribution, Unspecified) and existing is not None:
            report.warn(
                f"MT{mt}: MF6 gives product {label!r} LAW=0 (no distribution) "
                f"and MF4/MF5 already gave it one; the {type(existing).__name__} "
                f"from those files is kept, as the distributed GNDS does")
            continue
        if product.distribution is None:
            product.distribution = Distribution()
        product.distribution[EVAL_LABEL] = distribution

    _addProductsToPoPs(suite, provenance.headerFields["mf6"]["products"])
    _flagMF6(suite, reaction, provenance.headerFields["mf6"])
    _totalLineMultiplicity(suite, reaction, mf6mt, provenance.headerFields["mf6"])
    return report


def _totalLineMultiplicity(suite, reaction, mf6mt, fields) -> None:
    """The yield of a photon subsection split into lines, as the reaction's
    total gamma multiplicity -- FUDGE's ``multiplicitySum`` for MF6 photons.

    Each line carries ``P·y``, so without it ``y`` is only the sum of the
    pieces, which differs from the file's in the seventh digit wherever the
    evaluator's probabilities do not add to exactly one. A reaction whose MF12
    already gave it a total keeps that one.
    """
    from kika.nuclear_data.model import multiplicityAxes
    from kika.nuclear_data.model.sums import Add, MultiplicitySum

    from .derive.reactions import reactionHref
    from .energy_angle import _multiplicityOf
    from .photon_lines import lineSpectrumLabels, LINES_KEY

    mt = reaction.ENDF_MT
    split = [r for r in fields.get("products") or []
             if (r.get("law_fields") or {}).get(LINES_KEY)]
    if len(split) != 1 or suite.sums.multiplicitySums.byENDF_MT(mt) is not None:
        return
    (record,) = split
    product = mf6mt.products[record["index"]]
    total = MultiplicitySum(label=f"{reaction.label} total gamma multiplicity",
                            multiplicity=_multiplicityOf(product, multiplicityAxes()),
                            ENDF_MT=int(mt))
    base = reactionHref(reaction) + "/outputChannel/products/product"
    for label in lineSpectrumLabels(record):
        total.summands.append(Add(href=f"{base}[@label='{label}']/multiplicity"))
    suite.sums.multiplicitySums.append(total)


def _flagMF6(suite, reaction, fields) -> None:
    """FUDGE's ``ENDFconversionFlags`` ``MF6`` on the products of an MF6 section.

    What NNDC's GNDS carries (U-235: ``MF6`` on the neutron of every level
    reaction) and what FUDGE's ENDF->GNDS writes, for the reason it exists: a
    two-body reaction or a photon continuum stated in MF6 would otherwise go
    back to MF4 or MF15 by the form rule, which is not the file kika read.
    Writing FUDGE's flag is the precedent of ``MF13,ESk=``, not
    a hint of kika's own. A section with a deferring subsection (LAW<0,
    the P(nu) records of a JP>0 fission section) is not flagged: the model has
    no node for those, so MF6 could not be derived back from it anyway.
    """
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags

    from .derive.reactions import reactionHref

    records = fields.get("products") or []
    if any(int(r["law"]) < 0 for r in records) or int(fields.get("jp", 0) or 0):
        return
    flags = EndfConversionFlags.of(suite)
    if flags is None:
        flags = EndfConversionFlags()
        suite.applicationData.entries.append(flags)
    from .photon_lines import lineSpectrumLabels

    base = reactionHref(reaction) + "/outputChannel/products/product"
    for record in records:
        # A photon subsection split into lines is several products, and
        # FUDGE flags each of them.
        for label in lineSpectrumLabels(record):
            flags.conversions.append((f"{base}[@label='{label}']", "MF6"))


def _addProductsToPoPs(suite, records) -> None:
    """Every particle MF6 names, in PoPs with the mass AWP states.

    MF6 gives each product's mass as AWP in neutron masses, and the model has
    one place for a mass: PoPs. Without this an ENDF-decoded suite lost every
    product mass but the target's, so a GNDS file written from it had none --
    FUDGE's has them all -- and MF6 could not be derived back (its AWP had no
    source). The target's mass is AWR neutron masses by the same rule.
    """
    from kika._constants import NEUTRON_MASS_AMU
    from kika.nuclear_data.model import Particle

    pops = getattr(suite, "PoPs", None)
    if pops is None:
        return
    for record in records:
        pid = record.get("pid")
        if pid is None or pid in pops.particles or pid == "n":
            continue
        if pid == "photon":
            pops.add(Particle(id="photon", mass=PhysicalQuantity(value=0.0, unit="amu"),
                              spin=PhysicalQuantity(value=1.0, unit="hbar"),
                              parity=1, charge=0, halflife="stable"))
            continue
        za = int(round(float(record["zap"])))
        if za < 1000:
            continue
        # Atomic in PoPs, as FUDGE and the distributed files have it: AWP of a
        # hydrogen or helium isotope is a nuclear mass (light_masses.py).
        from .light_masses import atomicFromRatio

        pops.add(Nuclide(id=pid, Z=za // 1000, A=za % 1000,
                         nuclearLevel=int(record.get("lip", 0) or 0),
                         mass=PhysicalQuantity(value=atomicFromRatio(za, record["awp"]),
                                               unit="amu")))


def _attachMultiplicity(product, multiplicity, pid: str, mt: int,
                        report: ConversionReport) -> None:
    """MF6's ``y(E)`` on a product, unless another file already answered.

    **The only collision is MT18's neutron, and MF1 wins it.** ``attachNubar``
    puts the prompt nu-bar there from MF1/456, and MF6's ``y(E)`` for the same
    product is a different quantity: ENDF/B-VIII.1's U-235 states 0.0158 at
    thermal for the ``LAW=0`` subsection's share against a nu-bar of 2.414, and
    the distributed GNDS file carries the 2.414. Overwriting would put the
    share where §17.3 promises the multiplicity, which no schema can catch.
    """
    if getattr(product, "multiplicity", None) is None:
        product.multiplicity = multiplicity
        return
    report.warn(
        f"MT{mt}: product {pid!r} already carries a multiplicity from another "
        f"file — MF1's nu-bar is the only case — so MF6's y(E) for it is not "
        f"written to the model. The two are different quantities and the "
        f"nu-bar is the one §17.3 asks for. MF6's yield is kept in the "
        f"provenance and comes back on the tape unchanged"
    )


_MONTHS = {name: number for number, name in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT",
     "NOV", "DEC"), start=1)}


def gndsDate(edate: Optional[str], report: Optional[ConversionReport] = None
             ) -> Optional[str]:
    """MF1/451's EDATE as the ``xs:date`` GNDS requires on a style.

    ENDF writes the evaluation date as free text, by convention ``EVAL-SEP13``,
    and the libraries vary it (JEFF-4.0's Fe-56 ``AUG-2018``, ENDF/B-VIII.1's
    Fe-56 ``Eval-Oct22``). ``RS_EvaluatedType`` makes ``date`` a required
    ``DateAttribute``, so the text as read was a schema error on every file
    kika wrote from a tape. FUDGE's ENDF->GNDS (``getENDFDate``) keeps the
    month and year and sets the day to 01, a two-digit year below 50 being
    20xx; this does the same, for the spellings above and an ISO date as is.
    Text with no month and year in it gives ``None``: FUDGE then writes
    *today*, which would be kika inventing a date, so the attribute is left
    absent and the report says why. The text itself is not lost, it stays in
    the provenance and goes back to MF1/451 unchanged.
    """
    import re

    text = (edate or "").strip()
    if not text:
        return None
    iso = re.fullmatch(r"(\d{4})-?(\d{2})-?(\d{2})", text)
    if iso:
        return "-".join(iso.groups())
    found = re.search(r"([A-Za-z]{3})[-\s.]*(\d{4}|\d{2})\s*$", text)
    if found and found.group(1).upper() in _MONTHS:
        year = int(found.group(2))
        if year < 100:
            year += 2000 if year < 50 else 1900
        return f"{year:04d}-{_MONTHS[found.group(1).upper()]:02d}-01"
    if report is not None:
        # A missing date changes no physics: W-182/184/186 and Gd-155/157
        # were refused reconstruction on their EDATE text alone.
        report.lost(f"MF1/451 EDATE {text!r} names no month and year, so the "
                    f"evaluated style has no date (GNDS requires one)",
                    unaffectedScopes=("cross-sections",))
    return None


def _channelGenre(mf6mt, mt: int) -> str:
    """§17.1.1's ``genre``, from the laws the section actually states.

    ``twoBody`` says the kinematics fix E' from mu, which is true exactly when
    every product is a two-body one — LAW=2 (angle given), LAW=3 (isotropic) or
    LAW=4 (the recoil of one of those). Anything that tabulates an outgoing
    energy is ``NBody``.

    MT5 is neither, and GNDS has a third word for it: it is the sum of every
    channel the evaluation did not give an MT of its own, so its products are
    not the products of one reaction. That is what the distributed files write.
    """
    if mt == 5:
        return "sumOfRemainingOutputChannels"
    laws = {product.law for product in mf6mt.products}
    return "twoBody" if laws and laws <= {2, 3, 4} else "NBody"


def _angularHalf(existingForm, mt: int, report: ConversionReport):
    """The ``angular`` child of the ``uncorrelated``, and the product frame."""
    if existingForm is None:
        report.approximated(
            f"MT{mt}: the tape states MF5 and no MF4, so the angular half of "
            f"§18.3's uncorrelated is not read but inferred — ENDF-6 §5 leaves "
            f"the emission isotropic in the lab when MF4 is absent, and "
            f"gnds.xsd makes the angular child mandatory. Written as "
            f"isotropic2d, which is what 126 095 of the library's 126 501 "
            f"uncorrelated nodes carry; it is still a convention and not a "
            f"number the evaluator wrote. Nothing is written back to ENDF for "
            f"it — no MF4/MT{mt} section is created — so only a GNDS file "
            f"carries it. Zero of ENDF/B-VIII.1's 487 modellable MF5 sections "
            f"lack an MF4 sibling (measured 2026-08-24), so this is a trimmed "
            f"or partial tape"
        )
        return Isotropic2d(productFrame=Frame.lab), Frame.lab

    if isinstance(existingForm, Isotropic2d):
        return existingForm, existingForm.productFrame

    if isinstance(existingForm, AngularTwoBody):
        angular = existingForm.angular
        if isinstance(angular, (XYs2d, Isotropic2d)):
            return angular, existingForm.productFrame
        report.unsupportedNode(
            f"MT{mt}: MF4 gave a {type(angular).__name__} and §18.3's "
            f"uncorrelated/angular admits only isotropic2d, XYs2d, forward or "
            f"recoil — no regions2d. That is an LTT=3 section on an MT that "
            f"also states MF5. The angularTwoBody is kept as it was and the "
            f"MF5 energy distribution is absent from this reactionSuite"
        )
        return None, None

    report.unsupportedNode(
        f"MT{mt}: MF5 arrived on a product already carrying a "
        f"{type(existingForm).__name__}, which is not a shape MF4 produces; "
        f"the energy distribution is absent from this reactionSuite"
    )
    return None, None
