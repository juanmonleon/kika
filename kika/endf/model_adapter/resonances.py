"""MF2/151 → :class:`~kika.nuclear_data.model.resonances.Resonances`.

**Split by formalism, which is the whole point.** ENDF writes every resolved
formalism into the same six columns and lets LRF decide what they mean: under
SLBW and MLBW they are ``GT, GN, GG, GF``, under Reich-Moore ``GN, GG, GFA,
GFB``. kika's flat ``ResonanceRecord`` keeps them as ``c3..c6`` and documents
the table, which is honest but leaves every consumer to re-derive the meaning.
GNDS §19 gives each formalism its own node with the names that formalism
actually uses, and that is what this decoder produces: a ``BreitWigner`` with
named widths, an ``RMatrix`` with widths that belong to *channels*, a
``TabulatedWidths`` for the unresolved region.

**The l-dependent scattering radius.** MF2/151's APL used to be
dropped outright — on the committed Fe-56 slice, AP is 0.5444 overall but
0.5002 for L=1 (ENDF units, 10^-12 cm), which moves elastic by a median 2% and up to 42% locally.
``EnergyRange.scattering_radius_for_l`` already resolves it against the LRF (the
same field is QX under LRF=1/2 and must never be read as a radius), so this
decoder asks it rather than reading C2, and a test asserts the L=1 value
survives into ``SpinGroup.scatteringRadius``.

The encoder reads physical values from the model. Provenance preserves record
layout and redundant format conventions; it does not override edited physical
fields. Unsupported representations are reported or rejected explicitly.
"""
from __future__ import annotations

from typing import List, Optional

from kika._constants import NEUTRON_MASS_AMU
from dataclasses import replace

import numpy as np

from kika.nuclear_data.model import (
    BreitWigner,
    EndfProvenance,
    BreitWignerApproximation,
    ConversionReport,
    Nuclide,
    PhysicalQuantity,
    PoPs,
    Resonances,
    ResolvedRegion,
    ScatteringRadius,
    MODEL_RADIUS_UNIT,
    radiusFromEndf,
    radiusToEndf,
    UnresolvedRegion,
)
from kika.nuclear_data.model.resonances import (
    CompetitiveChannel, RadiusPolicy, ChannelParticle, ChannelKinematics, ComplexChannelFunction, ExternalRMatrix,
    Channel,
    RMatrix,
    RMatrixSpinGroup,
    Resonance,
    ResonanceParameters,
    ResonanceReaction,
    SpinGroup,
    TabulatedWidths,
    UnresolvedChannel,
    UnresolvedSpinGroup,
)

__all__ = ["decodeMF2MT151", "encodeMF2MT151", "LRF_TO_APPROXIMATION",
           "PARTICLE_PAIR_FIELDS"]

#: ENDF LRF → the GNDS ``BreitWigner`` approximation (§19.3.6). LRF=3 and LRF=7
#: are not Breit-Wigner at all and become an ``RMatrix``.
#: Where the resonance provenance keeps the MF2/151 values a GNDS range cannot hold.
MF2_TAPE_KEY = "mf2Tape"

LRF_TO_APPROXIMATION = {
    1: BreitWignerApproximation.singleLevel,
    2: BreitWignerApproximation.multiLevel,
}

#: ENDF LRF=7's KRM → the R-matrix approximation GNDS names.
KRM_TO_APPROXIMATION = {
    1: "SingleLevelBreitWigner",
    2: "MultiLevelBreitWigner",
    3: "ReichMoore",
    4: "FullRMatrix",
}


def decodeMF2MT151(mf2mt151, report: Optional[ConversionReport] = None, *, competitiveChannels=None):
    """One MF2/151 section → ``(Resonances, EndfProvenance, report)``.

    Every isotope's every energy range becomes a region. A file with more than
    one isotope gets one flat list of regions and a warning, because GNDS puts
    each isotope in its own ``reactionSuite`` and this decoder produces one.

    The provenance's ``headerFields['regions']`` is a list parallel to the
    decoded regions, holding the per-range ENDF bookkeeping GNDS has no node
    for — ``lrf``, ``nlsc``, ``abn``, and the range's own ``spi``/``ap``. It is
    what lets the ``ResonanceParameters`` façade rebuild its
    ``metadata`` without re-reading the section, and what lets
    ``encodeMF2MT151`` write the section back.

    **Every range appears in that list, including LRU=0 and the formalisms the
    model cannot hold.** A ``kind`` key says which is which, and a consumer that
    walks it in step with ``resonances.resolved`` must skip ``radiusOnly``:
    those ranges contribute a scattering radius and no region. They used to
    be dropped before the append, so an isotope's second range silently became
    its first.
    """
    report = report if report is not None else ConversionReport()
    resonances = Resonances()
    regions: List[dict] = []

    isotopes = list(getattr(mf2mt151, "isotopes", []) or [])
    if len(isotopes) > 1:
        report.unsupportedNode(
            f"MF2/151 carries {len(isotopes)} isotopes; GNDS gives each its own "
            f"reactionSuite, so their resonance regions are merged into one list "
            f"here and the per-isotope abundances are not represented"
        )

    for index, isotope in enumerate(isotopes):
        for rangeIndex, energyRange in enumerate(isotope.energy_ranges):
            _decodeRange(energyRange, resonances, report, regions, isotope, index)
            if energyRange.lru == 1 and energyRange.lrf in LRF_TO_APPROXIMATION and competitiveChannels:
                for group in resonances.resolved[-1].formalism.resonanceParameters.spinGroups:
                    descriptor = competitiveChannels.get((index, rangeIndex, group.L))
                    if descriptor is not None:
                        original = group.competitiveChannel
                        if original is None or original.Q != descriptor.Q or descriptor.reactionMT != 51:
                            raise ValueError("competitive supplement disagrees with ENDF QX/LRX")
                        group.competitiveChannel = replace(descriptor, inEvaluatedBackground=True)

    if not resonances.resolved and resonances.unresolved is None and not any(r.get('kind')=='radiusOnly' for r in regions):
        report.lost("MF2/151 yielded no resonance region")

    provenance = EndfProvenance(
        mat=getattr(mf2mt151, "_mat", None),
        awr=getattr(mf2mt151, "atomic_weight_ratio", None),
        za=(int(round(float(mf2mt151.zaid))) if mf2mt151.zaid is not None else None),
        headerFields={
            "nis": getattr(mf2mt151, "_nis", None),
            # Per isotope, in file order. ``lfw`` is what picks URR case A from
            # case B and lives on the isotope record, not on the range, so a
            # range alone cannot say which case it is.
            "isotopes": [
                {
                    "za": getattr(isotope, "za", None),
                    "abn": getattr(isotope, "abn", None),
                    "lfw": getattr(isotope, "lfw", None),
                    "ner": len(isotope.energy_ranges),
                }
                for isotope in isotopes
            ],
            "regions": regions,
        },
    )
    return resonances, provenance, report


def mf2TapeOnly(mf2mt151, awr) -> dict:
    """The MF2/151 values GNDS has no place for, where the tape states them; ``{}`` if none.

    ``awr``: the HEAD's AWR when it is not MF1's *awr*. ``lfw``: an isotope's LFW
    when no LRU=2 range carries it. Per LRF=3 range, by its index among the
    resolved ranges: ``ajUnsigned`` when AJ is not signed where L and J fix the
    channel spin; ``awri`` by L when the l-blocks state different AWRIs; ``ties``
    by L, ``[E, [AJ, ...]]``, where rows of one energy are not in AJ order.
    """
    out, lfw, ranges = {}, {}, {}
    head = getattr(mf2mt151, "atomic_weight_ratio", None)
    if head is not None and awr is not None and float(head) != float(awr):
        out["awr"] = float(head)
    resolved = 0
    for index, isotope in enumerate(getattr(mf2mt151, "isotopes", None) or []):
        if int(isotope.lfw or 0) and not any(r.lru == 2 for r in isotope.energy_ranges):
            lfw[index] = int(isotope.lfw)
        for energyRange in isotope.energy_ranges:
            if energyRange.lru != 1:
                continue
            resolved += 1
            if energyRange.lrf != 3:
                continue
            entry = _reichMooreTapeOnly(energyRange.parameters)
            if entry:
                ranges[resolved - 1] = entry
    if lfw:
        out["lfw"] = lfw
    if ranges:
        out["ranges"] = ranges
    return out


def _reichMooreTapeOnly(parameters) -> dict:
    spin = float(parameters.spi or 0)
    low, high = abs(spin - 0.5), spin + 0.5
    entry, ties = {}, {}
    blocks = parameters.l_values
    if len({float(b.awri) for b in blocks}) > 1:
        entry["awri"] = {int(b.l): float(b.awri) for b in blocks}
    for block in blocks:
        l = int(block.l)
        rows = [(float(r.energy), float(r.spin)) for r in block.resonances]
        if spin and any(aj > 0 and _entranceSpinAllowed(l, low, aj)
                        and not _entranceSpinAllowed(l, high, aj) for _, aj in rows):
            entry["ajUnsigned"] = True
        start = 0
        while start < len(rows):
            end = start
            while end + 1 < len(rows) and rows[end + 1][0] == rows[start][0]:
                end += 1
            order = [aj for _, aj in rows[start:end + 1]]
            if order != sorted(order):
                ties.setdefault(l, []).append([rows[start][0], order])
            start = end + 1
    if ties:
        entry["ties"] = ties
    return entry


def _rangeFields(energyRange, isotope, isotopeIndex: int) -> dict:
    parameters = energyRange.parameters
    return {
        "lru": energyRange.lru,
        "lrf": energyRange.lrf,
        "nro": energyRange.nro,
        "naps": energyRange.naps,
        "el": energyRange.el,
        "eh": energyRange.eh,
        "spi": getattr(parameters, "spi", None),
        "ap": getattr(parameters, "ap", None),
        "nls": getattr(parameters, "nls", None),
        "nlsc": getattr(parameters, "nlsc", None),
        "abn": getattr(isotope, "abn", None),
        "isotope_index": isotopeIndex,
        #: LAD says whether MF4 can be computed from these parameters. Parsed
        #: and carried — Th-232 is the tape to hand that sets it.
        "lad": getattr(parameters, "lad", None),
    }


def _elasticTargetSpin(formalism) -> Optional[float]:
    """The target's spin as an RML elastic pair states it (IB), else ``None``."""
    for pair in getattr(formalism, "resonanceReactions", None) or []:
        if getattr(pair, "reactionMT", None) == 2 and getattr(pair, "kinematics", None) is not None:
            return float(pair.kinematics.particleB.spin)
    return None


def _rangeAwri(parameters) -> Optional[float]:
    """The AWRI of a range's first block that declares one, else ``None``.

    The same rule as :func:`kika.endf.reconstruction.context_from_endf`, so the
    mass the formalism's PoPs states is the one the ENDF route reconstructs with.
    """
    for block in getattr(parameters, "l_values", None) or []:
        if getattr(block, "awri", None):
            return float(block.awri)
    return None


def _targetPoPs(spi, za, awri=None) -> Optional[PoPs]:
    """The target nuclide, its spin and its mass, as the formalism's own
    ``PoPs`` (§19.3.1).

    **Why the formalism and not the suite.** ENDF writes SPI on every energy
    *range*, and reconstruction needs it: the statistical factor is
    ``g_J = (2J+1) / (2(2I+1))``, so a wrong I is a wrong cross section rather
    than a wrong label. GNDS's home for it is a local ``PoPs`` on the resonance
    formalism, and this is not inferred — the shipped ENDF/B-VIII.1 GNDS
    distribution writes exactly that for Fe-56::

        <RMatrix label="eval" approximation="ReichMoore" ...>
          <PoPs name="resolved resonances" version="1.0" format="2.0">
            ... <nucleus id="fe56" index="0">
                  <spin><fraction label="eval" value="0" unit="hbar"/></spin>

    Keeping it per range also keeps a file whose ranges disagree representable,
    which a single suite-level spin would not.

    **The duplication with provenance is deliberate and one-directional.**
    ``headerFields['regions'][i]['spi']`` still holds SPI and is still what
    ``encodeMF2MT151`` writes, so this addition cannot move a byte of any
    round trip. The model copy is what a *calculation* reads, because a
    reconstructor that has to open an ENDF provenance to find a spin is not
    format-agnostic. If the two ever need to disagree, provenance is the file
    and the model is the physics — but nothing edits either today.

    **The mass is MF2's AWRI, not MF1's AWR**, as FUDGE writes it: in
    ``micro_fe56.gnds.xml`` the top-level ``Fe56`` has 55.93494 amu (MF1's AWR)
    and the formalism's ``Fe56`` 55.93501 amu (MF2's AWRI). The resonance
    parameters were fitted with AWRI, and NJOY and the ENDF route reconstruct
    with it; stating it here lets the GNDS route do the same.
    """
    if spi is None and awri is None:
        return None

    identifier = None
    if za is not None:
        try:
            from kika._utils import zaid_to_symbol
            identifier = zaid_to_symbol(int(round(float(za))))
        except Exception:
            identifier = None
    if identifier is None:
        identifier = "target"

    pops = PoPs(name="resolved resonances")
    zNumber, aNumber = None, None
    if za is not None:
        zaInt = int(round(float(za)))
        zNumber, aNumber = divmod(zaInt, 1000)
    pops.add(Nuclide(
        id=identifier,
        Z=zNumber,
        A=aNumber,
        spin=PhysicalQuantity(float(spi), "hbar") if spi is not None else None,
        mass=(PhysicalQuantity(awri * NEUTRON_MASS_AMU, "amu") if awri is not None else None),
    ))
    return pops


def _decodeRange(energyRange, resonances: Resonances, report: ConversionReport,
                 regions: Optional[List[dict]] = None, isotope=None,
                 isotopeIndex: int = 0) -> None:
    lru, lrf = energyRange.lru, energyRange.lrf
    parameters = energyRange.parameters
    fields = _rangeFields(energyRange, isotope, isotopeIndex)

    if energyRange.nro == 1 and energyRange.ap_e is not None and lru != 2:
        # An energy-dependent radius is a property of the evaluation, not of one
        # region, and ENDF gives no per-l version of it — so it wins over the
        # constant, and that precedence is stated here rather than left implicit.
        # Not for the URR: its table is the URR's own and lands on its
        # ``radiusPolicy`` below. Copying it here gave Au-197's resolved range,
        # and the GNDS top-level radius, the URR's AP(E).
        resonances.scatteringRadius = ScatteringRadius(
            constant=radiusFromEndf(getattr(parameters, "ap", None)),
            energies=np.asarray(energyRange.ap_e.energies, dtype=float),
            values=radiusFromEndf(
                np.asarray(energyRange.ap_e.ap_values, dtype=float)),
            interpolation=list(energyRange.ap_e.interpolation),
            unit=MODEL_RADIUS_UNIT,
        )
    elif resonances.scatteringRadius is None and getattr(parameters, "ap", None) is not None:
        resonances.scatteringRadius = ScatteringRadius(
            constant=radiusFromEndf(parameters.ap), unit=MODEL_RADIUS_UNIT)

    if energyRange.nro == 1 and energyRange.ap_e is not None:
        # Kept for *every* kind of range, not only resolved ones: NRO=1 is a
        # property of the range record and an unresolved range may carry it.
        fields["radius_table"] = (
            np.asarray(energyRange.ap_e.energies, dtype=float),
            np.asarray(energyRange.ap_e.ap_values, dtype=float),
            list(energyRange.ap_e.interpolation),
        )

    def keep(kind: str) -> None:
        if regions is not None:
            regions.append({**fields, "kind": kind})

    if lru == 0:
        # A scattering-radius-only range carries no resonances; the radius above
        # is the whole of its content. It still has to be recorded, or the file
        # cannot be written back with the same number of ranges.
        radius = resonances.scatteringRadius
        if radius is not None and not radius.isEnergyDependent and radius.domainMin is None:
            # FUDGE's constant1d keeps EL-EH too (Li-7: 1e-5 to 1e5 eV, not the evaluation's 2e7)
            radius.domainMin, radius.domainMax = float(energyRange.el), float(energyRange.eh)
        keep("radiusOnly")
        return

    if lru == 2:
        if resonances.unresolved is not None:
            report.unsupportedNode("MF2/151 has multiple URR ranges; the model cannot represent the additional range")
            keep("unsupported")
            return
        tabulated = _decodeUnresolved(parameters, report, fields)
        if tabulated is not None:
            tabulated.radiusPolicy = _unresolvedRadiusPolicy(energyRange, parameters, report)
        if tabulated is not None and tabulated.PoPs is None:
            tabulated.PoPs = _targetPoPs(
                fields.get("spi"),
                getattr(isotope, "za", None) if isotope is not None else None,
                _rangeAwri(parameters),
            )
        resonances.unresolved = UnresolvedRegion(
            domainMin=energyRange.el,
            domainMax=energyRange.eh,
            tabulatedWidths=tabulated,
        )
        keep("unresolved")
        return

    if lru != 1:
        report.unsupportedNode(f"MF2/151 LRU={lru} is not 0, 1 or 2; the range is dropped")
        keep("unsupported")
        return

    if lrf in LRF_TO_APPROXIMATION:
        formalism = _decodeBreitWigner(parameters, lrf, report, fields)
    elif lrf == 3:
        formalism = _decodeReichMoore(parameters, report, fields)
    elif lrf == 7:
        formalism = _decodeRMatrixLimited(parameters, report, fields)
    else:
        from kika.endf.parsers.parse_mf2 import ADLER_ADLER_REFUSAL

        named = (f"{ADLER_ADLER_REFUSAL}, so" if lrf == 4 else
                 f"LRF={lrf} in a resolved range is not one of 1, 2, 3, 7;")
        report.unsupportedNode(
            f"MF2/151 {named} the range is present in the file and absent from "
            f"the model, and the ranges after it were not read"
        )
        keep("unsupported")
        return

    if formalism is None:
        keep("unsupported")
        return

    # NAPS belongs to physics as well as round-trip provenance. BW's model
    # flag selects the mass-derived channel radius for P/S; AP still sets phase.
    if lrf in (*LRF_TO_APPROXIMATION, 3):
        formalism.calculateChannelRadius = (energyRange.naps == 0)
        formalism.radiusPolicy = RadiusPolicy(
            channelMode=("mass" if energyRange.naps == 0 else
                         "constant" if energyRange.naps == 2 else "phase"),
            channelRadius=radiusFromEndf(parameters.ap) if energyRange.naps == 2 else None,
        )

    # Additive: the encoder still writes SPI from provenance, so this cannot
    # move a byte. It is what makes the range self-sufficient for a calculation.
    # An RML range has no SPI: its CONT holds 0 there and the target's spin is
    # particle b of the elastic pair (Cl-35 B-VIII.1: 0 against 3/2). The
    # preparation reads this PoPs, so a 0 here is a wrong g_J, not a label.
    spi = fields.get("spi") if lrf != 7 else _elasticTargetSpin(formalism)
    if getattr(formalism, "PoPs", None) is None:
        formalism.PoPs = _targetPoPs(
            spi,
            getattr(isotope, "za", None) if isotope is not None else None,
            # RML has no AWRI: its masses are the particle pairs'.
            _rangeAwri(parameters) if lrf != 7 else None,
        )

    resonances.resolved.append(ResolvedRegion(
        domainMin=energyRange.el,
        domainMax=energyRange.eh,
        formalism=formalism,
        scatteringRadius=(ScatteringRadius(
            energies=np.asarray(energyRange.ap_e.energies, dtype=float),
            values=radiusFromEndf(np.asarray(energyRange.ap_e.ap_values, dtype=float)),
            interpolation=list(energyRange.ap_e.interpolation), unit=MODEL_RADIUS_UNIT)
            if energyRange.nro == 1 and energyRange.ap_e is not None else None),
    ))
    keep("resolved")


# ---------------------------------------------------------------------------
# Resolved: Breit-Wigner (LRF=1, 2) and Reich-Moore (LRF=3)
# ---------------------------------------------------------------------------

def _lBlockFields(parameters) -> List[dict]:
    """Per l-block bookkeeping: what the block header carries and the model does not.

    ``lrx`` is a flag and is bookkeeping under every LRF. ``qx`` is the C2 field
    read as a Q value, which is what it means under LRF=1/2 only — under LRF=3
    the same field is APL, a radius, and it lives on the model's channels
    instead. Keeping the raw value here as well would give the encoder two
    sources for one field and let a caller's edit to the model be silently
    ignored, so it deliberately does not.
    """
    return [
        {"l": block.l, "lrx": block.lrx, "qx": block.apl_or_qx,
         "num_resonances": block.num_resonances}
        for block in parameters.l_values
    ]


def _spinGroups(parameters, widthsFromFlat) -> List[SpinGroup]:
    groups: List[SpinGroup] = []
    for block in parameters.l_values:
        groups.append(SpinGroup(
            L=block.l,
            resonances=[widthsFromFlat(r) for r in block.resonances],
            # Under LRF=1/2 the block's C2 field is QX, a Q value, and there is
            # no per-l radius in the file at all — so this is None by the
            # formalism, not by a comparison that happened to come out equal.
            scatteringRadius=None,
            atomicWeightRatio=block.awri,
            competitiveChannel=(CompetitiveChannel(Q=block.apl_or_qx, reactionMT=51,
                inEvaluatedBackground=True) if block.lrx else None),
        ))
    return groups


def _decodeBreitWigner(parameters, lrf: int, report: ConversionReport,
                       fields: Optional[dict] = None) -> Optional[BreitWigner]:
    """LRF=1/2. ``c3..c6`` are ``GT, GN, GG, GF``, which is what ``fromFlat`` assumes."""
    from kika.endf.classes.mf2.mf2mt151 import ResolvedResonanceRange

    if not isinstance(parameters, ResolvedResonanceRange):
        report.lost(f"MF2/151 LRF={lrf} range has no resolved parameters")
        return None

    for block in parameters.l_values:
        # Under LRF=1/2 the C2/L2 fields are QX and LRX, the competitive
        # reaction's Q value and its flag — not a radius. GNDS carries the
        # competitive channel's Q on the reaction, which this decoder does not
        # build, so the loss is declared rather than quietly absorbed. The
        # values are carried in provenance, so the section can still be
        # written back; the *model* is what has no home for them.
        if block.lrx or block.apl_or_qx:
            report.warn(
                f"MF2/151 LRF={lrf} L={block.l}: QX={block.apl_or_qx} LRX="
                f"{block.lrx} describe a competitive neutron channel; Q and MT51 "
                f"are modeled but ENDF supplies no exit L; processing takes the "
                f"elastic L unless a competitiveChannels supplement states it"
            )

    if fields is not None:
        fields["l_blocks"] = _lBlockFields(parameters)

    groups = _spinGroups(
        parameters,
        lambda r: Resonance.fromFlat(r.energy, r.spin, r.c3, r.c4, r.c5, r.c6),
    )
    return BreitWigner(
        approximation=LRF_TO_APPROXIMATION[lrf],
        resonanceParameters=ResonanceParameters(spinGroups=groups),
        scatteringRadius=radiusFromEndf(parameters.ap),
        radiusUnit=MODEL_RADIUS_UNIT,
    )


def _decodeReichMoore(parameters, report: ConversionReport,
                      fields: Optional[dict] = None) -> Optional[RMatrix]:
    """LRF=3. The four columns are ``GN, GG, GFA, GFB`` — *two* fission widths.

    This is the case ``c3..c6`` cannot name and the reason the model splits by
    formalism at all. Reich-Moore is an R-matrix approximation, so it becomes an
    :class:`RMatrix` whose widths belong to named channels, one spin group per
    l-block.
    """
    from kika.endf.classes.mf2.mf2mt151 import ResolvedResonanceRange

    if not isinstance(parameters, ResolvedResonanceRange):
        report.lost("MF2/151 LRF=3 range has no resolved parameters")
        return None

    reactions = [
        ResonanceReaction(label="elastic", ejectile="n", reactionMT=2),
        ResonanceReaction(label="capture", ejectile="photon", eliminated=True, reactionMT=102),
        ResonanceReaction(label="fissionA", reactionMT=18),
        ResonanceReaction(label="fissionB", reactionMT=18),
    ]
    channelLabels = ("neutron", "capture", "fissionA", "fissionB")

    if fields is not None:
        fields["l_blocks"] = _lBlockFields(parameters)

    spinGroups: List[RMatrixSpinGroup] = []
    for block in parameters.l_values:
        # ENDF's APL is per l-block; §19.3.4's per-channel scatteringRadius is
        # the closest GNDS home, so every channel of this spin group carries it.
        #
        # `None` means **the file wrote 0 in the APL field**, which is ENDF's
        # way of saying "this l uses the range's AP". It does *not* mean "the
        # radius came out equal to AP". Those are different statements and the
        # first draft of this decoder conflated them, comparing the *resolved*
        # radius against AP and storing None whenever they matched — so on
        # U-235, Th-232 and Pu-241, which all write APL == AP explicitly, an
        # encoder would put 0.0 where the file has 9.686000-1. Three of the six
        # tapes to hand, and byte identity lost on all three.
        # The zero test is on the **file's** number, before the conversion:
        # multiplying first would work today and would make the sentinel depend
        # on a scale factor, which is one refactor away from being wrong.
        perL = radiusFromEndf(block.apl_or_qx) if block.apl_or_qx else None
        channels = [
            # columnIndex is the channel's column of the GNDS width table, where
            # column 0 is the energy (§19.3.5): one-based, as every distributed
            # file numbers it and as the GNDS reader and writer take it.
            Channel(label=label, resonanceReaction=reactions[i].label, L=block.l,
                    columnIndex=i + 1, scatteringRadius=perL,
                    radiusUnit=MODEL_RADIUS_UNIT)
            for i, label in enumerate(channelLabels)
        ]
        spinGroups.append(RMatrixSpinGroup(
            label=f"L{block.l}",
            channels=channels,
            energies=[r.energy for r in block.resonances],
            # ENDF's LRF=3 groups by l and writes AJ per resonance, so the J
            # belongs to the record and not to the group.
            spins=[r.spin for r in block.resonances],
            widths=[[r.c3, r.c4, r.c5, r.c6] for r in block.resonances],
            atomicWeightRatio=block.awri,
        ))

    return RMatrix(
        approximation="ReichMoore",
        boundaryCondition="EliminateShiftFunction",
        angularLCount=parameters.nlsc,
        supportsAngularReconstruction=bool(getattr(parameters, "lad", 0)),
        resonanceReactions=reactions,
        spinGroups=spinGroups,
        scatteringRadius=radiusFromEndf(parameters.ap),
        radiusUnit=MODEL_RADIUS_UNIT,
    )


#: The twelve columns of an LRF=7 particle-pair record, in file order. Ten of
#: them used to have no home: only ``mt`` and ``q`` reached the model, as a
#: ``ResonanceReaction`` label and Q value.
#:
#: They stay in provenance rather than becoming ``PoPs`` particles, and the
#: reason is that the inverse is ambiguous: ``MA = 0.0`` for the capture pair
#: and a negative ``IB`` are ENDF *encoding conventions*, not masses and spins,
#: so reconstructing these columns from PoPs would guess — and a guess inside
#: the encoder is exactly what the byte-identity gate cannot tolerate.
PARTICLE_PAIR_FIELDS = ("ma", "mb", "za", "zb", "ia", "ib",
                        "q", "pnt", "shf", "mt", "pa", "pb")


def _channelFunction(x, y, interpolation):
    from kika.nuclear_data.model.functions import Regions1d
    from kika.nuclear_data.model.axes import Axes, Axis
    return Regions1d.fromEndfRegions(x, y, interpolation,
        axes=Axes([Axis(1,'energy_in','eV'),Axis(0,'channel_function','')]))


def _normalizeRMLExtras(source, target, report):
    from kika.endf.classes.mf2.mf2mt151 import (
        NoBackgroundRMatrix, TabulatedBackgroundRMatrix,
        SammyBackgroundRMatrix, FrohnerBackgroundRMatrix)
    for background in source.background:
        if not 1 <= background.lch <= len(target.channels):
            report.unsupportedNode('RML background refers to an absent channel')
            continue
        channel = target.channels[background.lch-1]
        if isinstance(background, NoBackgroundRMatrix):
            continue
        if isinstance(background, TabulatedBackgroundRMatrix):
            channel.tabulatedBackground = ComplexChannelFunction(
                _channelFunction(background.rbr_energies,background.rbr_values,background.rbr_interp),
                _channelFunction(background.rbi_energies,background.rbi_values,background.rbi_interp))
            continue
        terms = [('singularityEnergyBelow',background.ed,'eV'),
                 ('singularityEnergyAbove',background.eu,'eV'),
                 ('constantExternalR',background.r0,'')]
        if isinstance(background, SammyBackgroundRMatrix):
            kind = 'SAMMY'
            terms += [('linearExternalR',background.r1,'1/eV'),
                      ('quadraticExternalR',background.r2,'1/eV**2'),
                      ('constantLogarithmicCoefficient',background.s0,''),
                      ('linearLogarithmicCoefficient',background.s1,'1/eV')]
        elif isinstance(background, FrohnerBackgroundRMatrix):
            kind = 'Froehner'
            terms += [('poleStrength',background.s0,''),('averageRadiationWidth',background.ga,'eV')]
        else:
            report.unsupportedNode(f'Unknown RML background {type(background).__name__}')
            continue
        channel.externalRMatrix = ExternalRMatrix(kind,[PhysicalQuantity(value,unit,label=label)
            for label,value,unit in terms])
    target.phaseShiftMode = source.kps
    if source.phase_shifts:
        if len(source.phase_shifts)!=len(target.channels):raise ValueError('KPS channel count disagrees')
        for ch,phase in zip(target.channels,source.phase_shifts):
            ch.phaseShiftMode = int(phase is not None)
            if phase is not None:
                ch.additionalPhaseShift = ComplexChannelFunction(
                    _channelFunction(phase.psr_energies,phase.psr_values,phase.psr_interp),
                    _channelFunction(phase.psi_energies,phase.psi_values,phase.psi_interp))
    if source.phase_shift is not None:
        phase = source.phase_shift
        target.additionalPhaseShift = ComplexChannelFunction(
            _channelFunction(phase.psr_energies,phase.psr_values,phase.psr_interp),
            _channelFunction(phase.psi_energies,phase.psi_values,phase.psi_interp))


def _decodeRMatrixLimited(parameters, report: ConversionReport,
                          fields: Optional[dict] = None) -> Optional[RMatrix]:
    """LRF=7. Already channel-shaped in the file, so the mapping is direct."""
    from kika.endf.classes.mf2.mf2mt151 import RMatrixLimited

    if not isinstance(parameters, RMatrixLimited):
        report.lost("MF2/151 LRF=7 range has no R-matrix-limited parameters")
        return None

    reactions = []
    for pair in parameters.particle_pairs:
        def particle(mass,charge,spin,parity):
            # ENDF encodes parity in the sign of nonzero spin; PA/PB apply
            # only to zero spin. Keep the original encoding in provenance.
            return ChannelParticle(mass,charge,abs(spin),int(np.sign(spin)) if spin else int(parity or 1))
        pnt = {-1:'unity',0:'automatic',1:'calculate'}.get(pair.pnt)
        shf = {-1:'zero',0:'zero',1:'calculate',2:'brune'}.get(pair.shf)
        if pnt is None or shf is None:
            report.unsupportedNode(f"RML pair MT{pair.mt} has unknown PNT/SHF")
        label = f'MT{pair.mt}'
        if any(r.label == label for r in reactions):
            label += f'-pair{len(reactions)+1}'
        reactions.append(ResonanceReaction(label=label, Q=pair.q,
            reactionMT=pair.mt, eliminated=parameters.krm == 3 and pair.mt == 102,
            kinematics=ChannelKinematics(particle(pair.ma,pair.za,pair.ia,pair.pa),
                particle(pair.mb,pair.zb,pair.ib,pair.pb),pnt,shf,
                effective=pair.mt in (18,19,102))))

    spinGroups: List[RMatrixSpinGroup] = []
    groupFields: List[dict] = []
    for index, group in enumerate(parameters.spin_groups):
        channels = [
            Channel(
                label=f"channel{i + 1}",
                # IPP is one-based into the particle-pair list.
                resonanceReaction=(
                    reactions[channel.ipp - 1].label
                    if 0 < channel.ipp <= len(reactions) else f"pair{channel.ipp}"
                ),
                L=channel.l,
                channelSpin=channel.sch,
                # One-based: column 0 of the GNDS width table is the energy.
                columnIndex=i + 1,
                # APT is the true channel radius and APE the effective one; the
                # file writes both and they differ. Stored raw, never collapsed
                # to None on a zero — a channel radius of 0.0 is what some
                # evaluations write and it has to come back out that way.
                scatteringRadius=radiusFromEndf(channel.apt),
                hardSphereRadius=radiusFromEndf(channel.ape),
                radiusUnit=MODEL_RADIUS_UNIT,
                boundaryConditionValue=channel.bnd,
            )
            for i, channel in enumerate(group.channels)
        ]
        spinGroups.append(RMatrixSpinGroup(
            label=f"J{group.aj}-{index}",
            spin=abs(group.aj),
            parity=int(np.sign(group.aj)) if group.aj else int(group.pj or 1),
            channels=channels,
            energies=[r.er for r in group.resonances],
            widths=[list(r.widths) for r in group.resonances],
        ))
        _normalizeRMLExtras(group,spinGroups[-1],report)

        # Encoding/order is retained for byte-exact round trips; the physical
        # background and phase functions now live on model channels/groups.
        perGroup = {"kbk": group.kbk, "kps": group.kps, "pj": group.pj, "aj":group.aj}
        if group.kbk:
            perGroup["background"] = list(group.background)
        if group.kps:
            perGroup["phase_shift"] = group.phase_shift
        groupFields.append(perGroup)

    if fields is not None:
        fields["particle_pairs"] = [
            {name: getattr(pair, name) for name in PARTICLE_PAIR_FIELDS}
            for pair in parameters.particle_pairs
        ]
        fields["spin_groups"] = groupFields
        # KRM is recoverable by inverting KRM_TO_APPROXIMATION, but only while
        # that mapping stays injective. Carrying the number is cheaper than
        # depending on that.
        fields["krm"] = parameters.krm

    if parameters.ifg:
        report.warn(
            "MF2/151 LRF=7 has IFG=1, so the widths are reduced-width amplitudes "
            "in eV^1/2 rather than widths in eV; they are stored as written and "
            "RMatrix.reducedWidthAmplitudes says so"
        )

    return RMatrix(
        approximation=KRM_TO_APPROXIMATION.get(parameters.krm),
        resonanceReactions=reactions,
        spinGroups=spinGroups,
        reducedWidthAmplitudes=bool(parameters.ifg),
        relativisticKinematics=bool(parameters.krl),
    )


# Unresolved (LRU=2)
# ---------------------------------------------------------------------------

def _unresolvedRadiusPolicy(energyRange, parameters, report: ConversionReport):
    """NAPS and NRO of an LRU=2 range → the URR's :class:`RadiusPolicy`.

    NAPS=0 computes the channel radius for P/S from the mass, NAPS=1 uses the
    scattering radius; the phase radius is AP(E) under NRO=1 and AP otherwise
    (ENDF-102 §2.2.1, which states NRO/NAPS for the range, not for LRU=1 only).
    NAPS=2 is defined for resolved ranges; on a URR it is kept and reported.
    """
    naps = energyRange.naps
    if naps not in (0, 1, 2):
        report.unsupportedNode(f"MF2/151 URR NAPS={naps} is not 0, 1 or 2")
        return None
    if naps == 2:
        report.warn("MF2/151 URR declares NAPS=2, which ENDF-102 defines for resolved ranges")
    table = None
    if energyRange.nro == 1 and energyRange.ap_e is not None:
        table = ScatteringRadius(
            energies=np.asarray(energyRange.ap_e.energies, dtype=float),
            values=radiusFromEndf(np.asarray(energyRange.ap_e.ap_values, dtype=float)),
            interpolation=list(energyRange.ap_e.interpolation), unit=MODEL_RADIUS_UNIT)
    return RadiusPolicy(
        channelMode={0: "mass", 1: "phase", 2: "constant"}[naps],
        channelRadius=radiusFromEndf(parameters.ap) if naps == 2 and parameters is not None else None,
        phaseRadius=table)


def _channel(label: str, value, degreesOfFreedom: float = 1.0) -> UnresolvedChannel:
    """One average width, constant (case A) or tabulated (cases B and C)."""
    if isinstance(value, np.ndarray) or isinstance(value, (list, tuple)):
        return UnresolvedChannel(label=label, degreesOfFreedom=degreesOfFreedom,
                                 widths=np.asarray(value, dtype=float))
    return UnresolvedChannel(label=label, degreesOfFreedom=degreesOfFreedom,
                             constantWidth=float(value))


def _decodeUnresolved(parameters, report: ConversionReport,
                      fields: Optional[dict] = None) -> Optional[TabulatedWidths]:
    from kika.endf.classes.mf2.mf2mt151 import (UnresolvedCaseA, UnresolvedCaseB,
                                                UnresolvedCaseC)

    if parameters is None:
        report.lost("MF2/151 unresolved range has no parameters")
        return None

    spinGroups: List[UnresolvedSpinGroup] = []
    stateFields: List[dict] = []
    energyGrid = None
    case = None

    if isinstance(parameters, UnresolvedCaseA):
        case = "A"
        for block in parameters.l_values:
            for state in block.j_states:
                spinGroups.append(UnresolvedSpinGroup(
                    L=block.l, J=state.aj, levelSpacing=np.asarray([state.d], dtype=float),
                    atomicWeightRatio=block.awri,
                    channels=[
                        _channel("neutron", state.gn0, state.amun),
                        # Cases A and B state no AMUG: the capture width does
                        # not fluctuate, which the model spells as zero degrees
                        # of freedom (case C writes AMUG=0 for the same thing,
                        # and FUDGE converts A/B to 0). Leaving the 1.0 default
                        # turned a fixed width into a Porter-Thomas one.
                        _channel("capture", state.gg, 0.0),
                    ],
                ))
                stateFields.append({"l": block.l, "j": state.aj})

    elif isinstance(parameters, UnresolvedCaseB):
        from kika.nuclear_data.model.enums import ENDF_INT_TO_INTERPOLATION
        case = "B"
        energyGrid = np.asarray(parameters.energies, dtype=float)
        for block in parameters.l_values:
            for state in block.j_states:
                channels = [
                    _channel("neutron", state.gn0, state.amun),
                    _channel("capture", state.gg, 0.0),  # no AMUG in case B either
                ]
                if state.gf:
                    channels.append(_channel("fission", state.gf, float(state.muf)))
                spinGroups.append(UnresolvedSpinGroup(
                    L=block.l, J=state.aj, levelSpacing=np.asarray([state.d], dtype=float),
                    atomicWeightRatio=block.awri, channels=channels,
                    crossSectionInterpolation=ENDF_INT_TO_INTERPOLATION[2],
                ))
                # MUF rides on the fission channel's degreesOfFreedom, and when
                # GF is falsy that channel is never built — so the value had
                # nowhere to go. Case B is untested by any tape to hand, which
                # is exactly why the loss has to be closed rather than argued
                # about from the corpus.
                stateFields.append({"l": block.l, "j": state.aj, "muf": state.muf,
                                    "gf": list(state.gf)})

    elif isinstance(parameters, UnresolvedCaseC):
        case = "C"
        for block in parameters.l_values:
            for state in block.j_states:
                points = state.energy_points
                grid = np.array([p.es for p in points], dtype=float)
                # ``energyGrid`` is one grid for the whole region, so a file
                # whose J-states disagree loses all but the last. The three URR
                # tapes to hand all share one grid, so this is latent rather
                # than observed — recorded per state so the encoder does not
                # depend on that staying true.
                energyGrid = grid
                spinGroups.append(UnresolvedSpinGroup(
                    L=block.l, J=state.aj,
                    levelSpacing=np.array([p.d for p in points], dtype=float),
                    atomicWeightRatio=block.awri,
                    channels=[
                        _channel("neutron", [p.gn0 for p in points], state.amun),
                        _channel("capture", [p.gg for p in points], state.amug),
                        _channel("fission", [p.gf for p in points], state.amuf),
                        _channel("competitive", [p.gx for p in points], state.amux),
                    ],
                ))
                spinGroups[-1].levelSpacingEnergies = grid.copy()
                from kika.nuclear_data.model.enums import ENDF_INT_TO_INTERPOLATION
                spinGroups[-1].crossSectionInterpolation = ENDF_INT_TO_INTERPOLATION.get(state.int_code)
                if spinGroups[-1].crossSectionInterpolation is None:
                    report.unsupportedNode(f"URR unknown cross-section interpolation INT={state.int_code}")
                for channel in spinGroups[-1].channels:
                    channel.energies = grid.copy()
                # INT varies across the corpus — 2 on U-235 and Th-232, 5 on
                # Pu-241 — so it is not a constant that can be assumed on the
                # way out.
                stateFields.append({"l": block.l, "j": state.aj,
                                    "int_code": state.int_code,
                                    "energy_grid": grid})
    else:
        report.unsupportedNode(
            f"MF2/151 unresolved parameters of type {type(parameters).__name__} "
            f"are not one of ENDF's cases A, B or C"
        )
        return None

    if fields is not None:
        fields["urr_case"] = case
        fields["lssf"] = parameters.lssf
        fields["j_states"] = stateFields

    if case == 'C' and spinGroups:
        grids = [g.levelSpacingEnergies for g in spinGroups]
        if not all(np.array_equal(grids[0],g) for g in grids):
            energyGrid = None

    return TabulatedWidths(
        spinGroups=spinGroups,
        energyGrid=energyGrid,
        scatteringRadius=radiusFromEndf(parameters.ap),
        radiusUnit=MODEL_RADIUS_UNIT,
        selfShieldingOnly=bool(parameters.lssf),
    )


# ---------------------------------------------------------------------------
# Encode: model + provenance → MF2MT151
# ---------------------------------------------------------------------------

def encodeMF2MT151(resonances: Resonances, provenance, report=None):
    """``(Resonances, EndfProvenance)`` → an ``MF2MT151``, ready to be written.

    **This is a tree rebuild, not a record writer, and that is the whole design.**
    ``MF2MT151.__str__`` already emits every formalism's record layout and
    reproduces its source tape byte for byte (``test_mf2_writes_back_what_it_read``,
    and it took two fixes — NPP and LAD — to become true). Emitting records here
    as well would be a second implementation of the same layouts, which is what
    A2 avoided deliberately for MF33/MF34 and what MF32
    should reuse rather than write again.

    **Physics comes from the model, bookkeeping from provenance**, and nothing
    is read from both. That rule is what makes an edit effective: change a
    channel radius on the model and this writes the changed value, because the
    raw APL is deliberately *not* also kept in provenance. The inverse rule
    applies to fields the model has no node for — QX, LRX, LAD, the twelve
    particle-pair columns — which come only from provenance and are written back
    unchanged.

    Raises ``ValueError`` rather than guessing when a range cannot be rebuilt.
    A structurally valid MF2 section with invented parameters is worse than no
    section, because it carries an authority it has not earned.
    """
    from kika.endf.classes.mf2.mf2mt151 import (EnergyDependentScatteringRadius,
                                                EnergyRange, Isotope, MF2MT151,
                                                ScatteringRadiusOnly)

    report = report if report is not None else ConversionReport()
    header = getattr(provenance, "headerFields", None) or {}
    regions = header.get("regions")
    if regions is None:
        raise ValueError(
            "this provenance carries no 'regions' entry, so it did not come from "
            "decodeMF2MT151 and there is nothing to rebuild an MF2/151 from"
        )

    resolved = iter(resonances.resolved)
    ranges: dict = {}

    for fields in regions:
        fields = dict(fields)  # encode updates physical fields without mutating provenance
        kind = fields["kind"]
        if kind == "unsupported":
            from kika.endf.parsers.parse_mf2 import ADLER_ADLER_REFUSAL

            why = (f" {ADLER_ADLER_REFUSAL}."
                   if fields.get("lru") == 1 and fields.get("lrf") == 4 else "")
            raise ValueError(
                f"MF2/151 range LRU={fields['lru']} LRF={fields['lrf']} was not "
                f"decoded into the model, so it cannot be written back.{why} The "
                f"section can only be re-emitted by the parser that read it."
            )

        if kind == "radiusOnly":
            parameters = ScatteringRadiusOnly(spi=fields["spi"], ap=fields["ap"])
        elif kind == "unresolved":
            if resonances.unresolved is None:
                raise ValueError(
                    "provenance records an unresolved range and the model holds "
                    "no unresolved region"
                )
            parameters = _encodeUnresolved(resonances.unresolved, fields)
            policy = getattr(resonances.unresolved.tabulatedWidths, "radiusPolicy", None)
            if policy is not None:
                # The model decides, as for BW: an edited policy or AP(E) has to
                # reach the file, and a removed table must not come back from
                # provenance.
                modes = {"mass": 0, "phase": 1, "constant": 2}
                if policy.channelMode not in modes:
                    raise ValueError(f"unknown URR radius policy {policy.channelMode!r}")
                fields["naps"] = modes[policy.channelMode]
                table = policy.phaseRadius
                if table is not None and table.isEnergyDependent:
                    fields["nro"] = 1
                    fields["radius_table"] = (np.asarray(table.energies, dtype=float),
                                              radiusToEndf(np.asarray(table.values, dtype=float)),
                                              list(table.interpolation))
                else:
                    fields["nro"] = 0
                    fields.pop("radius_table", None)
        else:
            region = next(resolved, None)
            if region is None:
                raise ValueError(
                    f"provenance records more resolved ranges than the model has "
                    f"regions ({len(resonances.resolved)})"
                )
            if (isinstance(region.formalism, RMatrix) and fields["lrf"] == 3
                    and not any(group.spins for group in region.formalism.spinGroups)):
                ordinal = resonances.resolved.index(region)
                parameters = _encodeReichMooreSpinGroups(
                    resonances, region, fields,
                    ((header.get(MF2_TAPE_KEY) or {}).get("ranges") or {}).get(ordinal))
            else:
                parameters = _encodeResolved(region.formalism, fields, report)
            if isinstance(region.formalism, BreitWigner) or fields["lrf"] == 3:
                bw = region.formalism
                policy = bw.radiusPolicy
                if policy is not None:
                    modes = {"mass": 0, "phase": 1, "constant": 2}
                    if policy.channelMode not in modes:
                        raise ValueError("unknown BW radius policy")
                    fields["naps"] = modes[policy.channelMode]
                localRadius = (policy.phaseRadius if policy is not None and policy.phaseRadius is not None
                               else region.scatteringRadius)
                if localRadius is not None and localRadius.isEnergyDependent:
                    fields["nro"] = 1
                    fields["radius_table"] = (localRadius.energies, radiusToEndf(np.asarray(localRadius.values)),
                                               localRadius.interpolation)
                if policy is not None and policy.channelMode == "constant":
                    parameters.ap = radiusToEndf(policy.channelRadius)
                elif localRadius is not None and not localRadius.isEnergyDependent:
                    parameters.ap = radiusToEndf(localRadius.constant)
                elif bw.scatteringRadius is not None:
                    parameters.ap = radiusToEndf(bw.scatteringRadius)

        apE = None
        if "radius_table" in fields:
            energies, values, interpolation = fields["radius_table"]
            apE = EnergyDependentScatteringRadius(
                interpolation=[tuple(pair) for pair in interpolation],
                energies=list(energies), ap_values=list(values),
            )

        ranges.setdefault(fields["isotope_index"], []).append(EnergyRange(
            el=fields["el"], eh=fields["eh"], lru=fields["lru"], lrf=fields["lrf"],
            nro=fields["nro"], naps=fields["naps"], parameters=parameters, ap_e=apE,
        ))

    tape = header.get(MF2_TAPE_KEY) or {}
    section = MF2MT151(number=151)
    section._za = provenance.za
    section._awr = tape.get("awr", provenance.awr)
    section._mat = provenance.mat
    section._nis = header.get("nis")
    section._isotopes = [
        Isotope(za=isotope["za"], abn=isotope["abn"],
                lfw=(tape.get("lfw") or {}).get(index, isotope["lfw"]),
                num_energy_ranges=isotope["ner"],
                energy_ranges=ranges.get(index, []))
        for index, isotope in enumerate(header.get("isotopes", []))
    ]
    return section


def _encodeResolved(formalism, fields: dict, report: ConversionReport):
    """One resolved range: ``BreitWigner``/``RMatrix`` + its fields → ENDF parameters."""
    from kika.endf.classes.mf2.mf2mt151 import (LValueBlock, ResolvedResonanceRange,
                                                Resonance as EndfResonance)
    if isinstance(formalism,RMatrix) and formalism.boundaryCondition=='Brune':
        raise ValueError('ENDF cannot preserve Brune alternative resonance parameters')
    if isinstance(formalism,RMatrix) and any(ch.phaseAbsorptionReaction is not None
            for group in formalism.spinGroups for ch in group.channels):
        raise ValueError('ENDF cannot preserve phase absorption reaction ownership')

    if fields["lrf"] == 7:
        return _encodeRMatrixLimited(formalism, fields)

    if formalism is None:
        raise ValueError(f"MF2/151 LRF={fields['lrf']} range has no formalism to write")

    groups = (formalism.resonanceParameters.spinGroups
              if isinstance(formalism, BreitWigner) else formalism.spinGroups)
    blocks = fields.get("l_blocks") or []
    if len(blocks) != len(groups):
        raise ValueError(
            f"MF2/151 LRF={fields['lrf']}: {len(groups)} spin groups on the model "
            f"and {len(blocks)} l-block records in provenance"
        )

    lValues = []
    for group, block in zip(groups, blocks):
        if isinstance(formalism, BreitWigner):
            # LRF=1/2: C2 is QX, a Q value the model has no node for, so it is
            # written back from provenance exactly as it was read.
            c2 = group.competitiveChannel.Q if group.competitiveChannel is not None else block["qx"]
            records = [EndfResonance(*resonance.toFlat()) for resonance in group.resonances]
            l = group.L
        else:
            # LRF=3: C2 is APL, which *is* on the model — so a caller who
            # changed the radius gets the changed radius written. ``None``
            # means the file wrote 0 and 0 is what goes back.
            # Back to ENDF's units on the way out. The file-level AP does not
            # need this -- it is written from `fields["ap"]`, which is ENDF's
            # own number kept verbatim -- but APL lives on the model and
            # nowhere else, which is what makes a caller's edit effective.
            c2 = group.channels[0].scatteringRadius if group.channels else None
            c2 = radiusToEndf(c2) if c2 is not None else 0.0
            if formalism.reducedWidthAmplitudes:
                raise ValueError('LRF3 requires physical widths; normalize amplitudes before encoding')
            byReaction = {channel.resonanceReaction: i for i, channel in enumerate(group.channels)}
            if len(byReaction) != len(group.channels):
                raise ValueError('LRF3 cannot encode duplicate reaction channels')
            identifiers = ('elastic', 'capture', 'fissionA', 'fissionB')
            if any(label not in byReaction for label in identifiers):
                raise ValueError('LRF3 encoding requires its four normalized reaction identities')
            positions = [byReaction[label] for label in identifiers]
            if len(group.spins) != len(group.energies) or len(group.widths) != len(group.energies):
                raise ValueError('LRF3 encoding requires complete per-row J and width tables')
            records = [
                EndfResonance(energy=energy, spin=spin,
                              **{f'c{i+3}': widths[position] for i, position in enumerate(positions)})
                for energy, spin, widths in zip(group.energies, group.spins, group.widths)
            ]
            l = group.channels[0].L if group.channels else None

        awri = group.atomicWeightRatio
        if awri is None:
            awri = fields.get("awri")
        lValues.append(LValueBlock(
            awri=awri if awri is not None else formalismAtomicWeightRatio(formalism), l=l,
            num_resonances=block["num_resonances"],
            apl_or_qx=c2, lrx=(1 if isinstance(formalism, BreitWigner) and group.competitiveChannel is not None
                              else block["lrx"]), resonances=records,
        ))

    return ResolvedResonanceRange(
        spi=fields["spi"], ap=fields["ap"], nls=fields["nls"],
        nlsc=fields["nlsc"] if getattr(formalism,'angularLCount',None) is None else formalism.angularLCount,
        lad=fields["lad"], l_values=lValues,
    )


def _reichMooreRole(reaction) -> Optional[str]:
    mt = reaction.reactionMT
    if mt == 2 or (mt is None and reaction.label == "elastic"):
        return "neutron"
    if mt == 102 or (mt is None and reaction.label == "capture"):
        return "capture"
    if mt in (18, 19) or (mt is None and reaction.label in ("fission", "fissionA", "fissionB")):
        return "fission"
    return None


def _channelRadius(holder) -> Optional[float]:
    """The one radius a Reich-Moore channel or reaction states, in fm, or ``None``."""
    radii = {r for r in (holder.hardSphereRadius, holder.scatteringRadius) if r is not None}
    if len(radii) > 1:
        raise ValueError(f"{holder.label!r} states a scattering radius and a different "
                         f"hard-sphere radius; LRF=3 has one radius per l")
    if radii and getattr(holder, "radiusUnit", None) not in (None, MODEL_RADIUS_UNIT):
        raise ValueError(f"{holder.label!r} states its radius in {holder.radiusUnit!r}")
    return radii.pop() if radii else None


def _entranceSpinAllowed(l, s, j) -> bool:
    return abs(l - s) <= j <= l + s and float(j - abs(l - s)).is_integer()


def _signedJ(l, j, channelSpin, targetSpin) -> float:
    """ENDF's AJ for total spin *j* entered with *channelSpin*: negative for the
    lower channel spin (FUDGE's rule), checked against the reading every
    reconstructor applies to AJ, so the sign cannot pick the other channel."""
    low, high = abs(targetSpin - 0.5), targetSpin + 0.5

    def read(aj):
        s = low if aj < 0 else high
        if not _entranceSpinAllowed(l, s, j):
            s = high if aj < 0 else low
        return s

    for aj in ((-j, j) if channelSpin < targetSpin else (j, -j)):
        if (aj != 0 or j == 0) and read(aj) == channelSpin:
            return float(aj) + 0.0
    raise ValueError(f"L={l} J={j:g} with channel spin {channelSpin:g} cannot be "
                     f"stated by the sign of AJ")


def tapeAJ(l, j, channelSpin, targetSpin, unsigned: bool) -> float:
    """:func:`_signedJ`, or plain *j* on an *unsigned* tape where only one channel spin gives it."""
    aj = _signedJ(l, j, channelSpin, targetSpin)
    if aj < 0 and unsigned and not (_entranceSpinAllowed(l, abs(targetSpin - 0.5), -aj)
                                    and _entranceSpinAllowed(l, targetSpin + 0.5, -aj)):
        return -aj
    return aj


def reichMooreLBlocks(formalism, rangeRadius: float, targetSpin: float,
                      atomicWeightRatio: Optional[float], explicitAPL: bool = False,
                      tape: Optional[dict] = None) -> List[dict]:
    """A Reich-Moore ``RMatrix`` grouped by (L, J, channel spin), as GNDS holds
    it → LRF=3's l-blocks: ``{"l", "awri", "apl", "rows"}``, one per L in
    ascending order.

    ``apl`` is the radius the l's entrance channel states, in fm, even when it
    is *rangeRadius*; else *rangeRadius* under FUDGE's ``explicitAPL``; else
    ``None`` (APL 0). A
    row is ``(E, AJ, GN, GG, GFA, GFB)``, sorted on ``(E, AJ)`` within its L;
    rows equal in both keep the spin group's table order, where FUDGE's tuple
    sort reorders them by width (U-233 at 3627.428 eV). Raises ``ValueError``
    naming the first thing LRF=3 cannot state. *tape* is the range's entry of
    :func:`mf2TapeOnly`, which puts back what the tape states and GNDS does not.
    """
    if formalism.approximation != "ReichMoore":
        raise ValueError(f"approximation {formalism.approximation!r} is not ReichMoore")
    if formalism.boundaryCondition not in (None, "EliminateShiftFunction"):
        raise ValueError(f"boundary condition {formalism.boundaryCondition!r}")
    if formalism.reducedWidthAmplitudes:
        raise ValueError("the widths are reduced-width amplitudes")
    if formalism.relativisticKinematics:
        raise ValueError("relativistic kinematics")
    policy = formalism.radiusPolicy
    if policy is not None and (policy.channelMode == "constant" or policy.phaseRadius is not None):
        raise ValueError("a radius policy with its own channel or phase radius")
    reactions = {r.label: r for r in formalism.resonanceReactions}
    roles = {label: _reichMooreRole(r) for label, r in reactions.items()}
    for label, role in roles.items():
        if role is None:
            raise ValueError(f"resonance reaction {label!r} is not elastic, capture or "
                             f"fission (that is LRF=7)")
        reaction = reactions[label]
        if reaction.kinematics is not None or reaction.eliminated != (role == "capture"):
            raise ValueError(f"resonance reaction {label!r} is not one LRF=3 implies")
    elasticRadius = next((_channelRadius(r) for r in reactions.values()
                          if roles[r.label] == "neutron"), None)

    byL: dict = {}
    for group in formalism.spinGroups:
        if group.spins:
            raise ValueError(f"spin group {group.label!r} states J per resonance")
        if group.spin is None:
            raise ValueError(f"spin group {group.label!r} states no J")
        kinds = [roles.get(channel.resonanceReaction) for channel in group.channels]
        if kinds.count("neutron") != 1 or kinds.count("capture") != 1 \
                or kinds.count("fission") > 2 or len(kinds) != 2 + kinds.count("fission"):
            raise ValueError(f"spin group {group.label!r} has channels {kinds}, not one "
                             f"neutron, one capture and up to two fission")
        for channel in group.channels:
            if (channel.externalRMatrix is not None or channel.tabulatedBackground is not None
                    or channel.additionalPhaseShift is not None or channel.phaseShiftMode
                    or channel.boundaryConditionValue not in (None, 0.0)):
                raise ValueError(f"channel {channel.label!r} of {group.label!r} carries "
                                 f"a term LRF=3 has no field for")
        entrance = group.channels[kinds.index("neutron")]
        l = entrance.L
        if entrance.channelSpin is None:
            raise ValueError(f"spin group {group.label!r} states no entrance channel spin")
        own = _channelRadius(entrance)
        if own is not None:
            apl = own
        elif elasticRadius is not None and elasticRadius != rangeRadius:
            apl = elasticRadius
        else:
            apl = rangeRadius if explicitAPL else None
        awri = group.atomicWeightRatio if group.atomicWeightRatio is not None else atomicWeightRatio
        if awri is None:
            raise ValueError("no target mass to write AWRI from")
        block = byL.setdefault(l, {"l": l, "awri": awri, "apl": apl, "rows": []})
        if (block["apl"], block["awri"]) != (apl, awri):
            raise ValueError(f"the spin groups of L={l} disagree on the radius or AWRI; "
                             f"LRF=3 states one per l")
        aj = tapeAJ(l, float(group.spin), float(entrance.channelSpin), targetSpin,
                    bool((tape or {}).get("ajUnsigned")))
        neutron, capture = kinds.index("neutron"), kinds.index("capture")
        fission = [k for k, kind in enumerate(kinds) if kind == "fission"]
        for energy, widths in zip(group.energies, group.widths):
            gf = [widths[k] for k in fission] + [0.0] * (2 - len(fission))
            block["rows"].append((energy, aj, widths[neutron], widths[capture], *gf))
    for block in byL.values():
        block["rows"].sort(key=lambda row: row[:2])
        _restoreTapeOrder(block, (tape or {}).get("ties", {}).get(block["l"], ()))
        block["awri"] = (tape or {}).get("awri", {}).get(block["l"], block["awri"])
    return [byL[l] for l in sorted(byL)]


def _restoreTapeOrder(block, ties) -> None:
    """Rows of one energy in the AJ order the tape states (:func:`mf2TapeOnly`'s ``ties``)."""
    rows = block["rows"]
    for energy, order in ties:
        at = [k for k, row in enumerate(rows) if row[0] == energy]
        if len(at) != len(order) or at != list(range(at[0], at[0] + len(at))):
            continue
        pending = [rows[k] for k in at]
        placed = []
        for aj in order:
            match = next((row for row in pending if row[1] == aj), None)
            if match is None:
                break
            pending.remove(match)
            placed.append(match)
        else:
            rows[at[0]:at[0] + len(at)] = placed


_URR_ROLE_BY_MT = {2: "neutron", 102: "capture", 18: "fission"}
_URR_ROLES = {"neutron": "neutron", "elastic": "neutron", "capture": "capture",
              "fission": "fission", "competitive": "competitive"}


def unresolvedChannelRoles(widths) -> dict:
    """Each URR width label → its ENDF column (neutron, capture, fission, competitive).

    A label a ``resonanceReaction`` carries goes by that reaction's MT, as FUDGE
    matches them; the competitive width, which no reaction carries, by its label.
    """
    roles = {}
    for reaction in widths.resonanceReactions:
        mt = getattr(reaction, "reactionMT", None)
        role = _URR_ROLE_BY_MT.get(mt) if mt is not None else _URR_ROLES.get(reaction.label)
        if role is None:
            raise ValueError(f"the unresolved resonanceReaction {reaction.label!r} is not "
                             f"elastic, capture or fission, which LRU=2 has columns for")
        roles[reaction.label] = role
    for group in widths.spinGroups:
        for channel in group.channels:
            if channel.label not in roles:
                if channel.label not in _URR_ROLES:
                    raise ValueError(f"the unresolved width {channel.label!r} names no "
                                     f"reaction LRU=2 has a column for")
                roles[channel.label] = _URR_ROLES[channel.label]
    for group in widths.spinGroups:
        columns = [roles[c.label] for c in group.channels]
        if len(set(columns)) != len(columns):
            raise ValueError(f"L={group.L} J={group.J:g} has two widths for one ENDF column")
    return roles


def formalismAtomicWeightRatio(formalism, neutronMass: Optional[float] = None) -> Optional[float]:
    """AWRI: the range's target mass over *neutronMass*, the file's own neutron in amu."""
    pops = getattr(formalism, "PoPs", None)
    particles = list(pops.particles.values()) if pops is not None else []
    mass = particles[0].mass if len(particles) == 1 else None
    if mass is None or mass.unit != "amu":
        return None
    return float(mass.value) / (NEUTRON_MASS_AMU if neutronMass is None else neutronMass)


def resolvedRangeRadius(resonances, region):
    """The radius a resolved range's AP states, in fm, as the encoder picks it:
    the region's, else the formalism's, else the evaluation's."""
    for radius in (region.scatteringRadius, region.formalism.scatteringRadius,
                   resonances.scatteringRadius):
        if radius is None:
            continue
        if isinstance(radius, ScatteringRadius):
            if radius.isEnergyDependent or radius.constant is None:
                return None
            return float(radius.constant)
        return float(radius)
    return None


def _encodeReichMooreSpinGroups(resonances, region, fields: dict, tape=None):
    """LRF=3 from a Reich-Moore range grouped by (L, J, channel spin)."""
    from kika.endf.classes.mf2.mf2mt151 import (LValueBlock, ResolvedResonanceRange,
                                                Resonance as EndfResonance)

    formalism = region.formalism
    radius = resolvedRangeRadius(resonances, region)
    if radius is None:
        raise ValueError("MF2/151 LRF=3: the range states no constant radius for AP")
    awri = fields.get("awri")
    blocks = reichMooreLBlocks(formalism, radius, float(fields["spi"]),
                               awri if awri is not None else formalismAtomicWeightRatio(formalism),
                               explicitAPL=bool(fields.get("explicit_apl")), tape=tape)
    lValues = [
        LValueBlock(awri=block["awri"], l=block["l"], num_resonances=len(block["rows"]),
                    apl_or_qx=0.0 if block["apl"] is None else radiusToEndf(block["apl"]),
                    lrx=0,
                    resonances=[EndfResonance(energy=e, spin=aj, c3=gn, c4=gg, c5=gfa, c6=gfb)
                                for e, aj, gn, gg, gfa, gfb in block["rows"]])
        for block in blocks
    ]
    return ResolvedResonanceRange(
        spi=fields["spi"], ap=fields["ap"], nls=len(lValues),
        nlsc=formalism.angularLCount if formalism.angularLCount is not None else fields["nlsc"],
        lad=fields["lad"], l_values=lValues)


def _encodeRMLExtras(group, perGroup):
    from kika.endf.classes.mf2.mf2mt151 import (
        NoBackgroundRMatrix, TabulatedBackgroundRMatrix, SammyBackgroundRMatrix,
        FrohnerBackgroundRMatrix, TabulatedPhaseShift)
    from kika.nuclear_data.model.enums import INTERPOLATION_TO_ENDF_INT
    def table(function):
        if hasattr(function,'toEndfRegions'):
            return function.toEndfRegions()
        return function.xs,function.ys,[(len(function.xs),INTERPOLATION_TO_ENDF_INT[function.interpolation])]
    normalized = {}
    for lch,channel in enumerate(group.channels,1):
        external = channel.externalRMatrix
        tabulated = channel.tabulatedBackground
        if external is not None and tabulated is not None:
            raise ValueError('A channel cannot have both tabulated and parametrized external R-matrix')
        if tabulated is not None:
            x,y,interp = table(tabulated.real)
            ix,iy,iinterp = table(tabulated.imaginary)
            normalized[lch] = TabulatedBackgroundRMatrix(lch,list(interp),list(x),list(y),list(iinterp),list(ix),list(iy))
        elif external is not None:
            def term(label, unit=''):
                quantity = external.term(label)
                return 0. if quantity is None else quantity.convertedTo(unit).value
            common = (lch,term('singularityEnergyBelow','eV'),term('singularityEnergyAbove','eV'),term('constantExternalR'))
            if external.type == 'SAMMY':
                normalized[lch] = SammyBackgroundRMatrix(*common,term('linearExternalR','1/eV'),
                    term('quadraticExternalR','1/eV**2'),term('constantLogarithmicCoefficient'),term('linearLogarithmicCoefficient','1/eV'))
            else:
                normalized[lch] = FrohnerBackgroundRMatrix(*common,term('poleStrength'),term('averageRadiationWidth','eV'))
    backgrounds=[]
    for original in perGroup.get('background',[]):
        if original.lch in normalized:
            backgrounds.append(normalized.pop(original.lch))
        elif isinstance(original,NoBackgroundRMatrix):
            backgrounds.append(original)
    backgrounds.extend(normalized.values())
    phase=None
    if group.additionalPhaseShift is not None:
        x,y,interp = table(group.additionalPhaseShift.real)
        ix,iy,iinterp = table(group.additionalPhaseShift.imaginary)
        phase=TabulatedPhaseShift(list(interp),list(x),list(y),list(iinterp),list(ix),list(iy))
    mode=perGroup.get('kps',0) if group.phaseShiftMode is None else group.phaseShiftMode
    if any(ch.additionalPhaseShift is not None or ch.phaseShiftMode for ch in group.channels):mode=1
    return backgrounds,mode,phase


def _encodeRMatrixLimited(formalism: RMatrix, fields: dict):
    """LRF=7. Ten of the twelve particle-pair columns come from provenance."""
    from kika.endf.classes.mf2.mf2mt151 import (RMatrixLimited, RML_Channel,
                                                RML_ParticlePair, RML_Resonance,
                                                RML_SpinGroup, TabulatedPhaseShift)

    def phase_record(function):
        from kika.nuclear_data.model.enums import INTERPOLATION_TO_ENDF_INT
        def table(curve):
            if hasattr(curve,'toEndfRegions'):return curve.toEndfRegions()
            return curve.xs,curve.ys,[(len(curve.xs),INTERPOLATION_TO_ENDF_INT[curve.interpolation])]
        x,y,interp=table(function.real);ix,iy,iinterp=table(function.imaginary)
        return TabulatedPhaseShift(list(interp),list(x),list(y),list(iinterp),list(ix),list(iy))
    pairs = fields.get("particle_pairs")
    if pairs is None:
        raise ValueError(
            "MF2/151 LRF=7: provenance has no particle-pair columns. Ten of the "
            "twelve are ENDF encoding conventions (MA = 0 for a capture pair, a "
            "negative IB) and cannot be reconstructed from the model's PoPs "
            "without guessing, so the section is not written."
        )

    if len(pairs) != len(formalism.resonanceReactions):
        raise ValueError('RML particle-pair count differs from model reaction count')
    normalized_pairs = []
    for reaction,source_pair in zip(formalism.resonanceReactions,pairs):
        pair = dict(source_pair)
        if reaction.Q is not None:
            pair['q'] = reaction.Q
        if reaction.reactionMT is not None:
            pair['mt'] = reaction.reactionMT
        kinematics = reaction.kinematics
        if kinematics is not None:
            for suffix,particle in (('a',kinematics.particleA),('b',kinematics.particleB)):
                pair['m'+suffix] = particle.massRatio
                pair['z'+suffix] = particle.charge
                old_spin = pair['i'+suffix]
                old_parity = int(np.sign(old_spin)) if old_spin else int(pair['p'+suffix] or 1)
                if abs(old_spin) != particle.spin or old_parity != particle.parity:
                    pair['i'+suffix] = particle.spin*particle.parity
                    if particle.spin == 0:
                        pair['p'+suffix] = particle.parity
            pair['pnt'] = {'unity':-1,'automatic':0,'calculate':1}[kinematics.penetrability]
            shift = {'zero':0,'calculate':1,'brune':2}[kinematics.shift]
            pair['shf'] = pair['shf'] if shift == 0 and pair['shf'] == -1 else shift
        normalized_pairs.append(pair)

    # IPP is one-based into the pair list; the model stores the reaction *label*
    # instead, so the index comes back by lookup rather than being stored twice.
    order = {reaction.label: index + 1
             for index, reaction in enumerate(formalism.resonanceReactions)}

    spinGroups = []
    for group, perGroup in zip(formalism.spinGroups, fields["spin_groups"]):
        backgrounds, phaseMode, phaseFunction = _encodeRMLExtras(group,perGroup)
        original_spin=perGroup.get('aj',group.spin)
        original_parity=int(np.sign(original_spin)) if original_spin else int(perGroup['pj'] or 1)
        spin_unchanged=(group.spin == abs(original_spin) and group.parity == original_parity)
        encoded_spin=original_spin if spin_unchanged else group.spin*group.parity
        encoded_parity=perGroup['pj'] if spin_unchanged else group.parity if group.spin == 0 else 0
        channels = []
        derivedRadii = perGroup.get("radii")
        derivedBnd = perGroup.get("bnd")
        for index, channel in enumerate(group.channels):
            ipp = order.get(channel.resonanceReaction)
            if ipp is None:
                raise ValueError(
                    f"channel {channel.label!r} names resonance reaction "
                    f"{channel.resonanceReaction!r}, which is not one of "
                    f"{sorted(order)}; IPP cannot be resolved"
                )
            ape, apt = (derivedRadii[index] if derivedRadii is not None
                        else (channel.hardSphereRadius, channel.scatteringRadius))
            channels.append(RML_Channel(
                ipp=ipp, l=channel.L, sch=channel.channelSpin,
                bnd=(derivedBnd[index] if derivedBnd is not None
                     else channel.boundaryConditionValue if channel.boundaryConditionValue is not None
                     else formalism.boundaryConditionValue),
                ape=radiusToEndf(ape),
                apt=radiusToEndf(apt),
            ))

        for ch in group.channels:
            if ch.phaseShiftMode not in (None,0,1) or (ch.phaseShiftMode==1 and ch.additionalPhaseShift is None) or (ch.phaseShiftMode==0 and ch.additionalPhaseShift is not None):
                raise ValueError("invalid per-channel LPS declaration")
        spinGroups.append(RML_SpinGroup(
            aj=encoded_spin, pj=encoded_parity,
            kbk=len(backgrounds), kps=phaseMode,
            channels=channels,
            resonances=[RML_Resonance(er=energy, widths=list(widths))
                        for energy, widths in zip(group.energies, group.widths)],
            # Rebuild typed channel functions, retaining ENDF channel ownership.
            background=backgrounds,
            phase_shift=phaseFunction,
            phase_shifts=[None if ch.additionalPhaseShift is None else phase_record(ch.additionalPhaseShift)
                for ch in group.channels] if phaseMode else [],
        ))

    return RMatrixLimited(
        ifg=int(formalism.reducedWidthAmplitudes),
        krm=fields["krm"],
        krl=int(formalism.relativisticKinematics),
        spi=fields["spi"], ap=fields["ap"],
        particle_pairs=[RML_ParticlePair(**pair) for pair in normalized_pairs],
        spin_groups=spinGroups,
    )


def _encodeUnresolved(unresolved: UnresolvedRegion, fields: dict):
    """LRU=2, one of ENDF's three cases. The case is recorded, never re-derived."""
    from kika.endf.classes.mf2.mf2mt151 import (URR_EnergyPoint, URR_JState_CaseA,
                                                URR_JState_CaseB, URR_JState_CaseC,
                                                URR_LValue_CaseA, URR_LValue_CaseB,
                                                URR_LValue_CaseC, UnresolvedCaseA,
                                                UnresolvedCaseB, UnresolvedCaseC)

    widths = unresolved.tabulatedWidths
    if widths is not None:
        for group in widths.spinGroups:
            parameterGrid=group.levelSpacingEnergies if group.levelSpacingEnergies is not None else widths.energyGrid
            if group.crossSectionEnergies is not None and not np.array_equal(group.crossSectionEnergies,parameterGrid):
                raise ValueError('ENDF URR requires a common parameter/sigma grid; independent sigma nodes need explicit resampling')
    if widths is not None and any(c.neutronWidthConvention!='reduced' for g in widths.spinGroups for c in g.channels):
        raise ValueError('ENDF URR requires reduced GN0; physical neutron widths must be converted explicitly')
    if widths is not None and (widths.potentialScatteringInterpolation is not None
                              or widths.potentialScatteringEnergies is not None):
        raise ValueError('ENDF cannot represent an independent URR potential-scattering interpolation policy')
    case = fields.get("urr_case")
    if case=='A' and any(g.crossSectionInterpolation is not None for g in widths.spinGroups):
        raise ValueError('ENDF Case A has no sigma interpolation policy; explicit conversion to an energy-dependent case is required')
    states = fields.get("j_states") or []
    if case is None:
        raise ValueError("provenance does not record which URR case this range is")
    if len(states) != len(widths.spinGroups):
        raise ValueError(
            f"URR case {case}: {len(widths.spinGroups)} spin groups on the model "
            f"and {len(states)} J-state records in provenance"
        )

    roles = unresolvedChannelRoles(widths)
    awri = fields.get("awri")
    awri = awri if awri is not None else formalismAtomicWeightRatio(widths)
    #: (L, awri) → the J-state records of that l-block, in file order.
    blocks: dict = {}
    for group, state in zip(widths.spinGroups, states):
        entry = blocks.setdefault(group.L, {
            "awri": group.atomicWeightRatio if group.atomicWeightRatio is not None else awri,
            "states": []})
        channels = {roles[channel.label]: channel for channel in group.channels}
        if case == "C":
            grid = np.asarray(group.levelSpacingEnergies if group.levelSpacingEnergies is not None
                              else widths.energyGrid, dtype=float)
            for role in ("competitive", "neutron", "capture", "fission"):
                if role not in channels:
                    channels[role] = UnresolvedChannel(label=role, degreesOfFreedom=0.0,
                                                       widths=np.zeros(grid.size),
                                                       energies=grid)
        entry["states"].append((group, state, channels))

    # Beside an AP(E) table and no radius of the range's own, AP is 0, as the tapes write it.
    ap = 0.0 if widths.scatteringRadius is None else radiusToEndf(widths.scatteringRadius)
    common = dict(spi=fields["spi"], ap=ap, lssf=int(widths.selfShieldingOnly),
                  nls=fields["nls"])

    if case == "A":
        return UnresolvedCaseA(l_values=[
            URR_LValue_CaseA(awri=block["awri"], l=l, j_states=[
                URR_JState_CaseA(
                    d=float(np.asarray(group.levelSpacing)[0]), aj=group.J,
                    amun=channels["neutron"].degreesOfFreedom,
                    gn0=channels["neutron"].constantWidth,
                    gg=channels["capture"].constantWidth,
                )
                for group, _, channels in block["states"]
            ])
            for l, block in blocks.items()
        ], **common)

    if case == "B":
        from kika.nuclear_data.model.enums import Interpolation
        if any(g.crossSectionInterpolation not in (None,Interpolation.linlin) for g in widths.spinGroups):
            raise ValueError('URR case B requires lin-lin cross-section interpolation')
        if any(c.label == 'fission' and not float(c.degreesOfFreedom).is_integer()
               for g in widths.spinGroups for c in g.channels):
            raise ValueError('URR case B cannot encode fractional fission degrees of freedom as MUF')
        return UnresolvedCaseB(
            ne=int(np.asarray(widths.energyGrid).size),
            energies=list(np.asarray(widths.energyGrid, dtype=float)),
            l_values=[
                URR_LValue_CaseB(awri=block["awri"], l=l, j_states=[
                    URR_JState_CaseB(
                        d=float(np.asarray(group.levelSpacing)[0]), aj=group.J,
                        amun=channels["neutron"].degreesOfFreedom,
                        gn0=channels["neutron"].constantWidth,
                        gg=channels["capture"].constantWidth,
                        # MUF has nowhere to live on the model when GF is falsy,
                        # because the fission channel is then never built.
                        muf=(state['muf'] if 'fission' not in channels else int(channels['fission'].degreesOfFreedom)),
                        gf=(list(state['gf']) if 'fission' not in channels else list(channels['fission'].widths)),
                    )
                    for group, state, channels in block["states"]
                ])
                for l, block in blocks.items()
            ], **common)

    if case == "C":
        from kika.nuclear_data.model.enums import INTERPOLATION_TO_ENDF_INT
        for group in widths.spinGroups:
            grid=group.levelSpacingEnergies if group.levelSpacingEnergies is not None else widths.energyGrid
            if grid is None or len(grid) != len(group.levelSpacing):
                raise ValueError('URR case C spacing and energy grid sizes differ')
            for channel in group.channels:
                channel_grid=channel.energies if channel.energies is not None else widths.energyGrid
                if channel.widths is None or len(channel.widths) != len(grid) or not np.array_equal(channel_grid,grid):
                    raise ValueError('URR case C channels must share their J-state grid; no implicit resampling')
        return UnresolvedCaseC(l_values=[
            URR_LValue_CaseC(awri=block["awri"], l=l, j_states=[
                URR_JState_CaseC(
                    aj=group.J,
                    # INT varies across the corpus (2 on U-235 and Th-232, 5 on
                    # Pu-241), so it is read back and never assumed.
                    int_code=(state["int_code"] if group.crossSectionInterpolation is None
                              else INTERPOLATION_TO_ENDF_INT[group.crossSectionInterpolation]),
                    amux=channels["competitive"].degreesOfFreedom,
                    amun=channels["neutron"].degreesOfFreedom,
                    amug=channels["capture"].degreesOfFreedom,
                    amuf=channels["fission"].degreesOfFreedom,
                    energy_points=[
                        URR_EnergyPoint(es=es, d=d, gx=gx, gn0=gn0, gg=gg, gf=gf)
                        for es, d, gx, gn0, gg, gf in zip(
                            np.asarray(group.levelSpacingEnergies if group.levelSpacingEnergies is not None
                                       else widths.energyGrid, dtype=float),
                            np.asarray(group.levelSpacing, dtype=float),
                            np.asarray(channels["competitive"].widths, dtype=float),
                            np.asarray(channels["neutron"].widths, dtype=float),
                            np.asarray(channels["capture"].widths, dtype=float),
                            np.asarray(channels["fission"].widths, dtype=float),
                        )
                    ],
                )
                for group, state, channels in block["states"]
            ])
            for l, block in blocks.items()
        ], **common)

    raise ValueError(f"URR case {case!r} is not one of ENDF's A, B or C")
