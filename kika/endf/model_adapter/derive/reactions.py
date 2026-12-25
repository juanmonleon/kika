"""MF3's bookkeeping — QM, QI, LR and the interpolation regions — from the model.

FUDGE's rules (``toENDF6/reactions/base.py:105-158``,
``toENDF6/reactionData/crossSection.py:30-61``), stated in the model's terms:

- **QI** is the output channel's ``Q``, unless the file's
  ``ENDFconversionFlags`` give a ``QI=`` for it. FUDGE writes that flag on a
  continuum reaction (MT91, MT649…), whose GNDS ``Q`` is the *ground-state* Q.
- **QM** is, in that flagged case, the ``Q`` itself. Otherwise, when the
  residual is a level that decays, ``QI`` plus the decay's ``Q`` — the
  representation GNDS gives an excited residual. MT4 with a ground-state
  target is 0 (``crossSection.py:44``). Anything else has QM = QI.
- **LR** is 0 unless the residual breaks up into light particles, in which case
  the products of that decay are looked up in ENDF-102's LR table.

The interpolation regions are the ``regions1d``'s own, which is what the MF3
encoder rebuilds anyway when it has none kept; deriving them here makes them
inspectable and comparable by the oracle.
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

from . import DERIVED, DerivationContext, register

__all__ = ["LR_PRODUCTS", "reactionHref", "deriveReaction", "reactionBreakups", "reactionQValues"]

#: ENDF-102's LR flags, by the light particles the residual breaks up into
#: (``endf_endl.endfLRtoC_ProductLists``). 39 and 40 are not allowed in ENDF-6.
LR_PRODUCTS = {
    22: {"He4": 1}, 23: {"He4": 3}, 24: {"n": 1, "He4": 1},
    25: {"n": 2, "He4": 1}, 28: {"H1": 1}, 29: {"He4": 2},
    30: {"n": 1, "He4": 2}, 32: {"H2": 1}, 33: {"H3": 1}, 34: {"He3": 1},
    35: {"H2": 1, "He4": 2}, 36: {"H3": 1, "He4": 2},
}
_LIGHT = {"n", "H1", "H2", "H3", "He3", "He4"}


# The model's: kika.hdf5 and kika.processing name a reaction's flags too.
from kika.nuclear_data.model.endf_conversion import isomerLevel, reactionHref  # noqa: E402


def _count(product) -> int:
    form = getattr(getattr(product, "multiplicity", None), "form", None)
    value = getattr(form, "constant", getattr(form, "value", None))
    try:
        return max(1, int(round(float(value))))
    except (TypeError, ValueError):
        return 1


def _decayingResidual(reaction):
    """The product whose own output channel is a decay, or ``None``."""
    for product in reaction.outputChannel.products:
        if product.pid != "photon" and getattr(product, "outputChannel", None) is not None:
            return product
    return None


def _lr(residual, label: str, report) -> int:
    """LR from what *residual* decays into: 0 for a gamma cascade.

    FUDGE's rule (``toENDF6/reactions/base.py:120-150``), on the layout both it
    and ``residuals.py`` write: one product per light particle, then the nucleus
    left over, last. A breakup whose products all carry distributions is LR=1
    (MF6 has them). Otherwise the light particles are matched against ENDF-102's
    table **by multiplicity**, the leftover nucleus excluded.

    Two departures from FUDGE, both where it is wrong rather than different:
    it counts *entries*, so a light product with multiplicity 2 counts once and
    LR=29/30/36 with a leftover come back as 22/24/33; and it takes the last
    entry as the leftover always, which is what its Be-8 and B-10 kludges patch.
    Here the last entry is the leftover when it is a nucleus, or a light particle
    already listed (Be-8 → α + α under LR=22: ``He4``, ``He4__a``). A breakup
    with no LR in the table is refused; FUDGE writes 0.
    """
    channel = residual.outputChannel
    base = residual.pid.split("_")[0]
    entries = [p for p in channel.products if p.pid not in (base, "photon")]
    if not entries:
        return 0
    from kika.nuclear_data.model import Unspecified

    def specified(product):
        forms = list(product.distribution.values()) if product.distribution is not None else []
        return any(not isinstance(form, Unspecified) for form in forms)

    withDistributions = sum(specified(p) for p in entries)
    if withDistributions:
        if withDistributions != len(entries):
            raise ValueError(
                f"{label}: the residual {residual.pid} breaks up into products only "
                f"some of which carry a distribution, so MF3's LR is neither 1 nor "
                f"a breakup of ENDF-102's table"
            )
        return 1

    last = entries[-1]
    leftover = last.pid not in _LIGHT or any(p.pid == last.pid for p in entries[:-1])
    # A light last entry that matches no LR is the leftover after all, as FUDGE
    # always takes it: B-VIII.1 Li-7 MT52-82, (Li7_eN -> H3 + He4), is LR=33,
    # and without an LR its QM was lost and the heating took QI (-13 MeV).
    for leftover in (leftover, True) if not leftover else (leftover,):
        light = Counter()
        heavy = []
        for product in entries[:-1] if leftover else entries:
            if product.pid in _LIGHT:
                light[product.pid] += _count(product)
            else:
                heavy.append(product.pid)
        if not heavy:
            for lr, products in LR_PRODUCTS.items():
                if dict(light) == products:
                    return lr
    raise ValueError(
        f"{label}: the residual {residual.pid} breaks up into {dict(light)}"
        f"{' + ' + str(heavy) if heavy else ''}, which is no LR of ENDF-102's "
        f"table, so MF3's LR cannot be written"
    )


#: A series' continuum MT → the range of its discrete levels.
_CONTINUUM_SERIES = {91: range(50, 91), 649: range(600, 649), 699: range(650, 699),
                     749: range(700, 749), 799: range(750, 799), 849: range(800, 849),
                     891: range(875, 891)}


def _continuum(reaction, mt: int, qi, context: DerivationContext, report):
    """QM and LR of a continuum reaction, from the discrete levels of its series.

    QM is the Q to the residual's ground state, a property of the channel and
    not of the level, so every level of the series states the same one: it is
    read off the lowest level whose decaying residual carries it. LR is the
    breakup the series' levels share, when they all share one. Evaluations do
    not always agree with themselves here — JEFF-4.0 Fe-56 gives MT649 a QM
    400 eV from MT601's — so the report says where the number came from: a
    note when every level states the same QM (to the seven digits ENDF writes
    each term with), which is then the channel's QM exactly; an approximation
    when they differ, since taking the lowest level is then a choice.
    """
    levels = []
    for sibling in context.suite.reactions:
        smt = sibling.ENDF_MT
        if smt is None or int(smt) not in _CONTINUUM_SERIES[mt]:
            continue
        residual = _decayingResidual(sibling)
        sqi = _q(getattr(sibling.outputChannel.Q, "value", None))
        if residual is None or sqi is None:
            if int(smt) == min(_CONTINUUM_SERIES[mt]) and sqi is not None:
                levels.append((int(smt), sqi, 0, abs(sqi)))
            continue
        decayQ = _q(getattr(residual.outputChannel.Q, "value", None))
        if decayQ is None:
            continue
        try:
            lr = _lr(residual, sibling.label, report)
        except ValueError:
            lr = None
        levels.append((int(smt), sqi + decayQ, lr, max(abs(sqi), abs(decayQ))))
    if not levels:
        report.approximated(
            f"MT{mt}: a continuum reaction with no discrete level of its series "
            f"in the suite and no QI flag, so QM is written equal to QI"
        )
        return qi, 0
    levels.sort()
    source, qm, _, _ = levels[0]
    breakups = {lr for _, _, lr, _ in levels if lr}
    lr = breakups.pop() if len(breakups) == 1 else 0
    shared = f"; LR={lr}, the breakup its levels share" if lr else ""
    # Each QM is a sum of terms ENDF writes to seven significant digits.
    agree = all(abs(q - qm) <= 1e-6 * max(scale, levels[0][3], 1.0) for _, q, _, scale in levels)
    if agree:
        report.warn(
            f"MT{mt}: QM of the continuum is the ground-state Q that every level of "
            f"its series states (MT{source}-MT{levels[-1][0]}){shared}"
        )
    else:
        report.approximated(
            f"MT{mt}: QM of the continuum taken from MT{source}, the lowest level of "
            f"its series, whose levels do not all state the same ground-state Q"
            + shared
        )
    return qm, lr


def _nonNeutrinoEnergy(reaction) -> Optional[float]:
    """MF1/458's ER (the energy release less the neutrinos) at thermal, or ``None``."""
    from kika.nuclear_data.model import Polynomial1d

    data = getattr(getattr(reaction, "outputChannel", None), "fissionFragmentData", None)
    releases = list(getattr(data, "fissionEnergyReleases", None) or [])
    if not releases:
        return None
    term = getattr(releases[0], "nonNeutrinoEnergy", None)
    if not isinstance(term, Polynomial1d) or not len(term.coefficients):
        return None
    return float(term.coefficients[0])


def _levelEnergy(suite, residual) -> Optional[float]:
    """The PoPs energy of an excited residual level, or ``None``."""
    particle = suite.PoPs.particles.get(residual.pid) if suite.PoPs is not None else None
    if particle is None or not getattr(particle, "nuclearLevel", 0):
        return None
    energy = getattr(particle, "energy", None)
    return float(energy.value) if energy is not None else None


def _q(value) -> Optional[float]:
    return None if value is None else float(value)


def _qValues(reaction, mt: int, context: DerivationContext, report):
    """``(Q, QI, QM, LR)`` of MF3's header, from the model alone."""
    from kika.nuclear_data.model import CrossSectionSum
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags

    q = _q(getattr(reaction.outputChannel.Q, "value", None))

    flags = EndfConversionFlags.of(context.suite)
    stated = flags.flagsFor(reactionHref(reaction) + "/outputChannel/Q") if flags else {}

    lr = 0
    residual = None if isinstance(reaction, CrossSectionSum) else _decayingResidual(reaction)
    if "QI" in stated and stated["QI"] is not None:
        qi, qm = float(stated["QI"]), q
        if residual is not None:
            try:
                lr = _lr(residual, reaction.label, report)
            except ValueError as error:
                report.approximated(f"{error}; LR=0 is written")
    else:
        qi = q
        if residual is not None:
            decayQ = _q(getattr(residual.outputChannel.Q, "value", None))
            lr = _lr(residual, reaction.label, report)
            # FUDGE's rule (toENDF6/reactions/base.py): a breakup's QM is QI plus
            # the decay's Q, a gamma cascade's is QI plus the level's energy in
            # PoPs. They differ where the evaluation's MF12 ES and its MF3
            # QM - QI do (NNDC's Fe-56 MT802: decay Q 1006270.0, level 1006270.1).
            level = _levelEnergy(context.suite, residual) if lr == 0 else None
            shift = level if level is not None else decayQ
            qm = None if qi is None or shift is None else qi + shift
        elif mt == 4 and context.suite.projectile == "n" and not isomerLevel(context.suite):
            qm = 0.0
        elif mt in _CONTINUUM_SERIES and not isinstance(reaction, CrossSectionSum):
            qm, lr = _continuum(reaction, mt, qi, context, report)
        else:
            qm = qi

    # A fission reaction's MF3 QM and QI are the energy release less the
    # neutrinos, MF1/458's ER at thermal: FUDGE's rule
    # (toENDF6/reactionData/crossSection.py:65-69) and what the libraries
    # write (ENDF/B-VIII.1 U-235: 1.94077e8 eV, where GNDS's Q is 1.812389e8).
    # A QI flag on a fission Q is the tape's MF3 QM = QI (kika's GNDS); FUDGE ignores it.
    released = _nonNeutrinoEnergy(reaction)
    if released is not None:
        qi = qm = float(stated["QI"]) if stated.get("QI") is not None else released
    return q, qi, qm, lr


def reactionQValues(suite, report=None) -> dict:
    """``{MT: (QI, QM)}`` of every reaction and sum of *suite*: MF3's two Q values.

    The heating's energy balance needs QM, its kinematics and a Monte Carlo
    library's ``Q_value`` QI, and a suite read from GNDS has no MF3 header to
    read them from. A reaction that carries ENDF provenance (read from a tape)
    gives the tape's numbers, as HEATR reads them; any other gives what
    :func:`deriveReaction` would write, which is the header of the tape kika
    writes from that suite. So the heating of a GNDS evaluation is HEATR's on
    kika's ENDF of it, and the two routes agree when the GNDS is lossless.
    """
    return {mt: (qi, qm) for mt, (qi, qm, _) in _headers(suite, report).items()}


def reactionBreakups(suite) -> dict:
    """``{MT: LR}`` of the reactions of *suite* whose residual breaks up: MF3's flag, read or derived."""
    return {mt: lr for mt, (_, _, lr) in _headers(suite).items() if lr}


def _headers(suite, report=None) -> dict:
    """``{MT: (QI, QM, LR)}``, the tape's where the reaction carries them."""
    from kika.nuclear_data.model import ConversionReport
    from kika.nuclear_data.model.endf_conversion import reactionQI
    from . import hasEndfProvenance

    report = report if report is not None else ConversionReport()
    context = DerivationContext(suite=suite)
    if hasEndfProvenance(suite):
        context.za, context.awr = suite.provenance.za, suite.provenance.awr
    table = {}
    for container in (suite.reactions, getattr(suite, "sums", ()), getattr(suite, "fissionComponents", ())):
        for reaction in container:
            if reaction.ENDF_MT is None or int(reaction.ENDF_MT) in table:
                continue
            mt = int(reaction.ENDF_MT)
            provenance = reaction.provenance
            if hasEndfProvenance(reaction) and getattr(provenance, "qm", None) is not None:
                qi = (getattr(provenance, "headerFields", None) or {}).get("qi", reactionQI(reaction, suite))
                table[mt] = (None if qi is None else float(qi), float(provenance.qm),
                             int(getattr(provenance, "lr", 0) or 0))
                continue
            try:
                _, qi, qm, lr = _qValues(reaction, mt, context, report)
            except ValueError:
                continue
            table[mt] = (qi, qm, int(lr or 0))
    return table


def _backgroundJoins(reaction, context: DerivationContext) -> dict:
    """FUDGE's ``mergeWithNextRegion``/``deletePoint`` on each background region of a resonancesWithBackground."""
    from kika.nuclear_data.model import EVAL_LABEL, ResonancesWithBackground

    if EVAL_LABEL not in reaction.crossSection:
        return {}
    form = reaction.crossSection[EVAL_LABEL]
    if not isinstance(form, ResonancesWithBackground) or not context.conversionFlags:
        return {}
    owners = [reactionHref(reaction)]
    if any(reaction is r for r in context.suite.fissionComponents):
        owners.append(f"/reactionSuite/fissionComponents/fissionComponent[@label='{reaction.label}']")
    joins = {}
    for owner in owners:
        base = f"{owner}/crossSection/resonancesWithBackground[@label='{EVAL_LABEL}']/background"
        for region in ("resolvedRegion", "unresolvedRegion", "fastRegion"):
            text = context.conversionFlags.get(f"{base}/{region}")
            if text:
                joins[region] = text
    return joins


def _regionsAsFudgeWrites(form) -> list:
    """A regions1d's (NBT, INT) over ``toEndfRegions``' points, as FUDGE's Regions1d.toENDF6Data
    writes them: a jump between two regions of one law is one region. Translated from
    FUDGE (see ``NOTICE``)."""
    pairs, count, lastY, lastLaw = [], 0, None, None
    for region in form.function1ds:
        law, n = region.endfInterpolationCode, len(region)
        if lastY is not None:
            if region.ys[0] == lastY:
                n -= 1
            elif lastY == 0 and law in (4, 5):
                pairs[-1] = (pairs[-1][0] + 1, pairs[-1][1])
            elif law == lastLaw:
                pairs.pop()
        count += n
        pairs.append((count, law))
        lastY, lastLaw = region.ys[-1], law
    return pairs


def deriveReaction(reaction, path, context: DerivationContext, report):
    """MF3's provenance for one reaction or cross-section sum."""
    from kika.nuclear_data.model import CrossSectionSum, EVAL_LABEL, EndfProvenance

    if reaction.ENDF_MT is None:
        return None
    mt = int(reaction.ENDF_MT)
    q, qi, qm, lr = _qValues(reaction, mt, context, report)

    # An orphan product (MF13 photons on a sum or on an MT with no MF3, N-14's
    # MT28/32) has no MF3 section of its own: no LR and no MF3 regions, as one
    # read from the tape carries none.
    orphan = any(reaction is o for o in context.suite.orphanProducts)
    regions = []
    if orphan:
        lr = None
    elif EVAL_LABEL in reaction.crossSection and hasattr(reaction.crossSection[EVAL_LABEL], "toEndfRegions"):
        form = reaction.crossSection[EVAL_LABEL]
        regions = (_regionsAsFudgeWrites(form) if hasattr(form, "function1ds")
                   else form.toEndfRegions()[2])

    header = {"qi": qi} if qi != q else {}
    joins = _backgroundJoins(reaction, context)
    if joins:
        header["backgroundJoins"] = joins
    # A reaction whose distributions only MF6 states carries the MF6
    # block on its own provenance, as one read from ENDF does.
    from . import sectionSelected
    from .energy_angle import goesToMF6, mf6Fields

    # A tape that holds only some sections (a PENDF) has no MF6 or MF12-15 to
    # derive, and their approximations would be reported for nothing.
    def wants(mf):
        return context.files is None or sectionSelected(mf, mt, context.files)

    inMF6 = False
    if wants(6) and (not isinstance(reaction, CrossSectionSum) or reaction.outputChannel is not None) \
            and getattr(reaction, "outputChannel", None) is not None \
            and goesToMF6(reaction, context):
        fields = mf6Fields(reaction, context, report)
        if fields is not None:
            header["mf6"] = fields
            inMF6 = True
    # Its photons' MF12-15, from the model (a level's cascade from PoPs).
    if not isinstance(reaction, CrossSectionSum) and any(wants(mf) for mf in (12, 13, 14, 15)):
        from .photons import photonFields

        path = (f"/reactionSuite/orphanProducts/orphanProduct[@label='{reaction.label}']"
                if orphan else reactionHref(reaction))
        header.update(photonFields(reaction, context, report, path, inMF6=inMF6))
    return EndfProvenance(sourceFormat=DERIVED, mat=context.mat, za=context.za,
                          awr=context.awr, qm=qm, lr=lr,
                          interpolationRegions=[tuple(pair) for pair in regions],
                          headerFields=header)


def _isReaction(node) -> bool:
    from kika.nuclear_data.model import Reaction

    # A production (MF8-10) has its own deriver, `derive.productions`.
    return (isinstance(node, Reaction)
            and getattr(getattr(node, "outputChannel", None), "genre", None) != "production")


register("reactions", _isReaction, deriveReaction)
