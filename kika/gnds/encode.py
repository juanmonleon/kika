"""The model → GNDS XML. The other direction, and the harder rule.

Reading a file kika only half-understands is fine: the parts it does understand
are right, and the report says what the rest was. **Writing one is not.** A file
that comes out of here is indistinguishable from an evaluation, and anything
missing from it is not "unread" — it is *asserted absent*. The design rule
is written for exactly that asymmetry: *"the writer emits only
what kika owns and declares the gaps in the returned ConversionReport. A
structurally valid, physically incomplete reactionSuite is worse than none,
because it carries authority it has not earned."*

Three consequences, all of them visible in the code below:

**Nothing is invented to fill a hole.** A product whose §18 law kika does not
read comes out with an *empty* ``<distribution/>``, not with an
``<unspecified/>``. The two would look identical to a schema and mean opposite
things — ``unspecified`` is the evaluator stating that no distribution is given,
and writing it where kika merely failed to read one would forge a statement
nobody made. The empty element does not validate, which is the point: the file
announces its own incompleteness to any validator, and
:func:`writeReactionSuite`'s report names every product it happened to.

**Nothing is recomputed.** A ``crossSectionSum``'s values are written as the
evaluation stated them, not as the sum of its summands; a
``resonancesWithBackground``'s background regions are written as three curves,
not reconstructed and flattened into one.

**Byte identity with FUDGE is not a goal and is not achievable.** FUDGE writes
``1e-5`` where Python's shortest round-tripping repr is ``1e-05``, and its
indentation and attribute order are its own. What *is* guaranteed is that every
number written here reads back as the identical double — :func:`_number` uses
``repr``, which is the shortest string that round-trips — so
``read → write → read`` is a fixed point on the numbers, and
``write → read → write`` is a fixed point on the tree. Those are the gates.

**The covarianceSuite is a separate document**, per §25.1.1, and
:func:`writeCovarianceSuite` produces it. ``kika.write`` emits both and links
them, because a ``reactionSuite`` whose ``externalFiles`` names a file that was
never written is worse than one with no ``externalFiles`` at all.
"""
from __future__ import annotations

import hashlib
import math
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np

from kika._records import join_float_reprs
from kika.nuclear_data.model import (AngularEnergy, AngularTwoBody,
                                     AverageParameterCovariance, Background,
                                     Branching1d, Branching3d,
                                     BreitWigner, ConversionReport,
                                     Constant1d, CovarianceMatrix,
                                     CrossSectionSum, DiscreteGamma,
                                     EnergyAngular, Evaluated, Evaporation,
                                     Heated, MonteCarlo_cdf,
                                     FissionEnergyRelease, GeneralEvaporation,
                                     Isotropic2d, MadlandNix,
                                     SimpleMaxwellianFission, Watt,
                                     WeightedFunctionals,
                                     KalbachMann, Legendre, Mixed,
                                     NBodyPhaseSpace,
                                     Nuclide, ParameterCovariance,
                                     Polynomial1d, PrimaryGamma,
                                     GndsProvenance, Reference,
                                     Regions1d, Regions2d,
                                     ResonancesWithBackground, RMatrix,
                                     ShortRangeSelfScalingVariance, Sum,
                                     ThermalNeutronScatteringLaw,
                                     ThermalNeutronScatteringLaw1d,
                                     Uncorrelated, Unspecified,
                                     UnspecifiedMultiplicity, XYs1d,
                                     XYs2d, XYs3d, Xs_pdf_cdf1d,
                                     EnergyAngularMC)

from .nodes import writes
from .primitives import formatFraction
from .styles import writeStyles
from .version import ACCEPTED, DEFAULT_WRITE_FORMAT, UnsupportedGndsVersion

__all__ = ["writeReactionSuite", "writeCovarianceSuite", "chooseFormat",
           "serialise"]

#: §14.1.1's children, in the order ``ReactionSuiteType`` declares them. XML
#: Schema sequences are ordered, so a writer that emits ``sums`` before
#: ``reactions`` produces a file no validator accepts and every reader still
#: reads — the worst kind of defect, invisible until somebody else's tool.
SUITE_ORDER = ("externalFiles", "styles", "PoPs", "resonances", "reactions",
               "orphanProducts", "sums", "fissionComponents", "productions",
               "incompleteReactions", "applicationData")

#: model container → (wrapper node, child node). The five §14.1.1 reaction lists.
REACTION_LISTS = (
    ("reactions", "reactions", "reaction"),
    ("orphanProducts", "orphanProducts", "orphanProduct"),
    ("fissionComponents", "fissionComponents", "fissionComponent"),
    ("productions", "productions", "production"),
    ("incompleteReactions", "incompleteReactions", "reaction"),
)


def _number(value) -> str:
    """One float, as the shortest string that reads back identically.

    ``repr`` on a Python float is guaranteed to round-trip, which is the
    property the gates rest on. It is *not* FUDGE's spelling — FUDGE writes
    ``1e-5`` where this writes ``1e-05`` — and that difference is why byte
    identity with the distribution is explicitly not a goal.
    """
    return repr(float(value))


def _numbers(values) -> str:
    flat = np.asarray(values).ravel()
    if flat.dtype.kind in "biuf":
        floats = flat.astype(float).tolist()
        text = join_float_reprs(floats) if join_float_reprs is not None else None
        return text if text is not None else " ".join(map(repr, floats))
    return " ".join(_number(v) for v in flat)


def _set(element: ET.Element, **attributes) -> ET.Element:
    """Set the attributes that are not ``None``, in the order given."""
    for name, value in attributes.items():
        if value is not None:
            element.attrib[name] = value
    return element


def _boolean(value: bool) -> Optional[str]:
    """``true`` or nothing. GNDS omits a false flag rather than writing it."""
    return "true" if value else None


def chooseFormat(suite, requested: Optional[str] = None) -> str:
    """Which ``format`` this file declares.

    The decision, in order:

    1. ``requested`` wins, and is refused if it is not one this library reads —
       writing a version kika could not read back is a trap for its own user.
    2. A suite that **came from GNDS** keeps the version it came from. A
       round trip that silently upgraded 2.0 to 2.1 would make every diff
       against the source file start with a changed root attribute.
    3. Anything else — an ENDF- or ACE-sourced suite, which carries a
       ``provenance`` from that format and no GNDS origin — gets
       :data:`~kika.gnds.version.DEFAULT_WRITE_FORMAT`, today **2.0**, because
       that is what every tool in the field currently emits and reads. Flip it
       when the libraries move; the model has been 2.1 all along and this is a
       statement about what to hand somebody else, not about what kika is.
    """
    if requested is not None:
        if requested not in ACCEPTED:
            raise UnsupportedGndsVersion(
                f"kika can write GNDS {' and '.join(ACCEPTED)}, not {requested!r}. "
                f"Writing a version this library could not read back would be a "
                f"trap for whoever opens the file next."
            )
        return requested
    provenance = getattr(suite, "provenance", None)
    if isinstance(provenance, GndsProvenance) and provenance.formatVersion in ACCEPTED:
        return provenance.formatVersion
    return DEFAULT_WRITE_FORMAT


# ---------------------------------------------------------------------------
# functionals
# ---------------------------------------------------------------------------

def _axes(parent: ET.Element, axes) -> None:
    if axes is None:
        return
    element = ET.SubElement(parent, "axes")
    if getattr(axes, "href", None):
        element.attrib["href"] = axes.href
        return
    for axis in axes:
        _set(ET.SubElement(element, "axis"), index=str(axis.index),
             label=axis.label or "", unit=axis.unit or "")


def _values(parent: ET.Element, numbers, label: Optional[str] = None) -> ET.Element:
    element = ET.SubElement(parent, "values")
    if label is not None:
        element.attrib["label"] = label
    element.text = _numbers(numbers)
    return element


def _interpolation(element: ET.Element, form) -> None:
    """Write ``interpolation`` only when it is not the default.

    §6.1.1's default is lin-lin and most of the library omits the attribute, so
    writing it everywhere would put a changed line on almost every functional in
    a diff against the source without changing what the file says.
    """
    interpolation = getattr(form, "interpolation", None)
    if interpolation is not None and str(interpolation) != "lin-lin":
        element.attrib["interpolation"] = str(interpolation)


@writes("function1d", "XYs1d", "regions1d", "constant1d", "Legendre",
        "polynomial1d", "xs_pdf_cdf1d")
@writes("function2d", "XYs2d", "regions2d")
@writes("function3d", "XYs3d")
def _function(parent: ET.Element, form, report: ConversionReport,
              where: str, nested: bool = False,
              parentAxes=None, index: Optional[int] = None,
              splitSteps: bool = True) -> Optional[ET.Element]:
    """One functional → its node, or ``None`` plus a report entry.

    ``nested`` is what makes the difference between the schema's
    ``xData_XYs1d_primary`` — the top of a container, which **must** carry
    ``axes`` — and ``xData_XYs1d``, a child inside ``function1ds``, which must
    **not**: §5.1.1 has a child inherit its parent's axes and the schema
    forbids it from repeating them. The reader shares one ``Axes`` object
    between a container and its children, so writing them again would produce a
    file that is invalid and that says nothing new.

    ``index`` is the second half of the same idea, for attributes rather than
    for ``axes``: it is the ordinal this form has **inside a regions
    container**, and ``None`` everywhere else. See :func:`_writeCommon` for why
    the two positions cannot both write the same attributes.
    """
    if isinstance(form, XYs1d):
        pieces = _stepPieces(form, report)
        if len(pieces) > 1 and index is None:
            # A step inside one table, written as the regions1d FUDGE writes for
            # it: one region per side. Under a regions container the caller
            # flattens the pieces instead, since a region cannot hold regions.
            element = ET.SubElement(parent, "regions1d")
            _writeCommon(element, form, nested, index)
            _axesUnlessNested(element, form, report, where, nested, parentAxes)
            _stepRegions(ET.SubElement(element, "function1ds"), form, pieces, 0)
            return element
        element = ET.SubElement(parent, "XYs1d")
        _writeCommon(element, form, nested, index)
        _interpolation(element, form)
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        _values(element, pieces[0])
        return element
    if isinstance(form, Regions1d):
        # A region set of one is not a region set: `function1ds_inRegions`
        # (`gnds.xsd:2143-2147`) puts `minOccurs="2"` on its children, so the
        # node the schema wants here is the single `XYs1d` itself. kika's ENDF
        # cross sections are `Regions1d` whatever the tape's NR says --
        # `decodeMF3MT` keeps one shape so there is one inverse -- and MT1, MT2
        # and MT102 of the Fe-56 micro-tape are all NR=1.
        #
        # Done here and not in the model on purpose: changing what
        # `CrossSection[...]` *is* would reach the flat-path parity tests and
        # the processing code, for a question that is only about how GNDS
        # spells it. The model keeps one shape; the writer spells it the way
        # the schema reads it. Inert on the three committed GNDS fixtures --
        # none holds a single-region container, because none could and validate.
        if len(form.function1ds) == 1:
            only = form.function1ds[0]
            collapsed = _function(parent, only, report, where, nested, parentAxes, index)
            if collapsed is not None and not nested:
                # The primary's `label` and `axes` describe the curve, not the
                # wrapper, so they survive the collapse.
                _set(collapsed, label=getattr(form, "label", None))
                if collapsed.find("axes") is None and form.axes is not None:
                    # First child, wherever `_axes` appends it: both `XYs1d`
                    # and `regions1d` open their sequence with `axes`.
                    _axes(collapsed, form.axes)
                    axes = collapsed.find("axes")
                    collapsed.remove(axes)
                    collapsed.insert(0, axes)
            return collapsed
        element = ET.SubElement(parent, "regions1d")
        _writeCommon(element, form, nested, index)
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        container = ET.SubElement(element, "function1ds")
        position = 0
        for child in form.function1ds:
            pieces = _stepPieces(child, report) if isinstance(child, XYs1d) else []
            if len(pieces) > 1:
                position = _stepRegions(container, child, pieces, position)
                continue
            _function(container, child, report, where, nested=True,
                      parentAxes=form.axes, index=position)
            position += 1
        return element
    if isinstance(form, Constant1d):
        element = ET.SubElement(parent, "constant1d")
        _writeCommon(element, form, nested, index)
        # `form.constant`, not `form.value`: the model spells the number
        # `constant` (functions/simple.py:27), and this line asked for a `value`
        # no Constant1d has ever had -- so writing a constant1d as a *functional*
        # raised AttributeError. Unreachable through the committed fixtures,
        # none of which carries a constant1d cross section, and found by
        # test_nodes' behavioural writer check: it builds a minimal instance of
        # every class the registry keys on and asserts the tag that comes out.
        element.attrib["value"] = _number(form.constant)
        _set(element,
             domainMin=None if form.domainMin is None else _number(form.domainMin),
             domainMax=None if form.domainMax is None else _number(form.domainMax))
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        return element
    if isinstance(form, Legendre):
        element = ET.SubElement(parent, "Legendre")
        _writeCommon(element, form, nested, index)
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        _values(element, form.coefficients)
        return element
    if isinstance(form, Xs_pdf_cdf1d):
        # FUDGE's spelling (xData/xs_pdf_cdf.py): `interpolation` only when it
        # is not lin-lin, and xs, pdf, cdf each a <values>. FUDGE refuses any
        # other attribute, so the discrete lines a table may open with
        # (`numberOfDiscrete`) go to KIKA::processed (kika/gnds/processed.py).
        element = ET.SubElement(parent, "xs_pdf_cdf1d")
        _writeCommon(element, form, nested, index)
        _interpolation(element, form)
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        for name in ("xs", "pdf", "cdf"):
            _values(ET.SubElement(element, name), getattr(form, name))
        return element
    if isinstance(form, Polynomial1d):
        element = ET.SubElement(parent, "polynomial1d")
        _writeCommon(element, form, nested, index)
        # Required by `xData_polynomial_1d_primary` (xData.xsd:570-571). Not
        # written until 2026-10-08, so every LNU=1 nu-bar kika wrote was a
        # polynomial1d the schema rejects; nothing read one back, and no
        # committed fixture carries one.
        _set(element, domainMin=_number(form.domainMin),
             domainMax=_number(form.domainMax))
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        _values(element, form.coefficients)
        _functionUncertainty(element, form, report, where)
        return element
    if isinstance(form, XYs2d):
        element = ET.SubElement(parent, "XYs2d")
        _writeCommon(element, form, nested, index)
        _interpolation(element, form)
        qualifier = getattr(form, "interpolationQualifier", None)
        if qualifier is not None:
            # §3.4.5 spells it `unitBase`; FUDGE and all 558 distributed files
            # write `unitbase`. The reader accepts both; the writer emits the
            # one the field actually uses, so a file kika writes opens in FUDGE.
            element.attrib["interpolationQualifier"] = (
                "unitbase" if str(qualifier) == "unitBase" else str(qualifier)
            )
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        container = ET.SubElement(element, "function1ds")
        for child in form.function1ds:
            _function(container, child, report, where, nested=True,
                      parentAxes=form.axes)
        steps = _dropRepeatedOuter(container)
        if steps and (nested or not splitSteps):
            return _openSteps(element, container, steps, report, where)
        if steps:
            return _stepRegions2d(parent, element, container, steps)
        return element
    if isinstance(form, XYs3d):
        element = ET.SubElement(parent, "XYs3d")
        _writeCommon(element, form, nested, index)
        _interpolation(element, form)
        qualifier = getattr(form, "interpolationQualifier", None)
        if qualifier is not None:
            element.attrib["interpolationQualifier"] = (
                "unitbase" if str(qualifier) == "unitBase" else str(qualifier)
            )
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        container = ET.SubElement(element, "function2ds")
        for child in form.function2ds:
            # No `index`: `function2ds` (`gnds.xsd:2253`) is a choice of
            # `xData_XYs2d`/`xData_regions_2d`, and both put `use="required"` on
            # `outerDomainValue` and have no `index` attribute at all. That is
            # the opposite of `function2ds_inRegions`, whose children are
            # indexed and carry no outer value -- the same split `_writeCommon`
            # already handles one floor down.
            _function(container, child, report, where, nested=True,
                      parentAxes=form.axes)
        steps = _dropRepeatedOuter(container)
        if steps:
            return _openSteps(element, container, steps, report, where)
        return element
    if isinstance(form, Regions2d):
        element = ET.SubElement(parent, "regions2d")
        _writeCommon(element, form, nested, index)
        _axesUnlessNested(element, form, report, where, nested, parentAxes)
        container = ET.SubElement(element, "function2ds")
        for position, child in enumerate(form.function2ds):
            _function(container, child, report, where, nested=True,
                      parentAxes=form.axes, index=position)
        return element

    report.unsupportedNode(
        f"{where}: kika's writer has no serialisation for a "
        f"{type(form).__name__}; the node is absent from the file"
    )
    return None


from kika.nuclear_data.model import impliedMultiplicity as _impliedCount  # noqa: E402


def _stated(multiplicity) -> bool:
    return multiplicity is not None and bool(list(multiplicity.items()))


def _crossSectionDomain(reaction):
    """The reaction's evaluated cross-section domain, or ``None``."""
    try:
        form = reaction.crossSection["eval"]
        return float(form.domainMin), float(form.domainMax)
    except (KeyError, AttributeError, TypeError, ValueError):
        return None


#: FUDGE's ``fissionGenre`` by MT (``ENDF_ITYPE_0.py``).
_FISSION_GENRE = {18: "total", 19: "firstChance", 20: "secondChance",
                  21: "thirdChance", 38: "fourthChance"}


def _twoBodyLabel(product) -> Optional[str]:
    """The label of *product*'s own ``angularTwoBody`` (not a recoil), or ``None``.

    A bare ``Isotropic2d`` counts: the writer spells it as an isotropic
    ``angularTwoBody`` (an MF4 with LTT=0, Fe-56's alphas in MT800-818).
    """
    forms = [] if product.distribution is None else list(product.distribution.items())
    for label, form in forms:
        if (isinstance(form, AngularTwoBody) and not form.isRecoil) or isinstance(form, Isotropic2d):
            return label or "eval"
    return None


def _unspecifiedOnly(product) -> bool:
    # A product with no form is the empty <distribution/> the writer declares, not this.
    forms = [] if product.distribution is None else list(product.distribution.values())
    return bool(forms) and all(isinstance(form, Unspecified) for form in forms)


def _recoilNode(distribution: ET.Element, label: str, href: str) -> None:
    node = ET.SubElement(distribution, "angularTwoBody")
    _set(node, label=label, productFrame="centerOfMass")
    _set(ET.SubElement(node, "recoil"), href=href)


def _residualPid(suite, mt: int, ejectile) -> Optional[str]:
    """The residual of two-body MT *mt*: the target for MT2, else the series' level."""
    from kika.nuclear_data.model.endf_conversion import isomerLevel, levelSeries
    from kika.nuclear_data.model.pops import pidFromZA, zaFromPid

    target = getattr(suite, "target", None)
    if mt == 2:
        particle = suite.PoPs.get(target) if suite.PoPs is not None else None
        return (getattr(particle, "id", target)
                if ejectile.pid == (getattr(suite, "projectile", None) or "n") else None)
    series = levelSeries(mt, isomerLevel(suite))
    try:
        targetZA = zaFromPid(target)
        projectileZA = zaFromPid(getattr(suite, "projectile", None) or "n")
        ejectileZA = zaFromPid(ejectile.pid)
    except (TypeError, ValueError):
        return None
    if series is None or ejectileZA != series[1] or not targetZA:
        return None
    return pidFromZA(targetZA + projectileZA - ejectileZA, series[2])


#: The letters of ``EMITTED_BY_MT``.
_LETTER_ZA = {"n": 1, "p": 1001, "d": 1002, "t": 1003, "h": 2003, "a": 2004}
_CONTINUUM_LETTERS = {91: "n", 649: "p", 699: "d", 749: "t", 799: "h", 849: "a", 891: "nn"}


def _constantMultiplicity(product: ET.Element, count: int, low: float, high: float) -> None:
    constant = ET.SubElement(ET.SubElement(product, "multiplicity"), "constant1d")
    _set(constant, label="eval", value=str(count), domainMin=_number(low), domainMax=_number(high))
    axes = ET.SubElement(constant, "axes")
    _set(ET.SubElement(axes, "axis"), index="1", label="energy_in", unit="eV")
    _set(ET.SubElement(axes, "axis"), index="0", label="multiplicity", unit="")


def levelEnergies(suite) -> dict:
    """``{pid: eV}`` of the levels the suite's reactions leave: their Q below the ground state's."""
    from kika.nuclear_data.model.endf_conversion import isomerLevel, levelSeries, reactionQI
    from kika.nuclear_data.model.pops import pidFromZA, zaFromPid

    try:
        compound = zaFromPid(suite.target) + zaFromPid(suite.projectile or "n")
    except (TypeError, ValueError):
        return {}
    target = getattr(suite.PoPs.get(suite.target), "energy", None)
    ground = {50: 0.0 if target is None else float(target.value)}
    levels = []
    for reaction in suite.reactions:
        mt = reaction.ENDF_MT
        series = levelSeries(mt, isomerLevel(suite)) if mt is not None else None
        q = None if series is None else reactionQI(reaction, suite)
        if q is None:
            continue
        start, ejectile, level = series
        if level:
            levels.append((start, pidFromZA(compound - ejectile, level), q, reaction.provenance))
        elif start != 50:
            ground[start] = q
    out = {}
    for start, pid, q, provenance in levels:
        base = ground.get(start)
        if base is None and not getattr(provenance, "lr", 0):
            base = getattr(provenance, "qm", None)
        if base is not None and base > q:
            out.setdefault(pid, float(f"{base - q:.10g}"))
    return out


def _endfGenre(mt: Optional[int]) -> Optional[str]:
    """FUDGE's ``genre`` for an ENDF MT that states none (``ENDF_ITYPE_0_Misc``):
    the two-body MTs (elastic, the discrete inelastic levels 50-90 and the
    charged-particle levels 600-848) are ``twoBody``, MT5 is the sum of the rest,
    and everything else — capture included — is ``NBody``."""
    if mt is None:
        return None
    if mt == 5:
        return "sumOfRemainingOutputChannels"
    if mt == 2 or 50 <= mt <= 90 or any(
            first <= mt <= first + 48 for first in (600, 650, 700, 750, 800)):
        return "twoBody"
    return "NBody"


#: Edge points :func:`_stepPieces` dropped, per report, declared once per file.
_EDGE_POINTS_DROPPED = {}


def _stepPieces(form, report: Optional[ConversionReport] = None) -> list:
    """An ``XYs1d``'s points as the strictly increasing runs GNDS can hold.

    ENDF writes a step as the same x twice inside one interpolation range (the
    Fe-56 micro-tape's MT2 at its resonance boundary, Au-197's MT2 at 2 keV),
    and kika's model keeps the table as read. GNDS cannot: FUDGE's reader
    rejects a non-increasing ``XYs1d`` (``XYs1d.py:2188``). FUDGE's ENDF→GNDS
    (``getTAB1Regions``) drops a point repeated with the same y and splits at
    one repeated with a different y, so each side of the step is its own region
    and the pair survives as the last point of one and the first of the next.
    Same rule here, so the file states the function the model holds.

    A step **at either end** of the table leaves a one-point run there: the
    value on the far side of the domain edge, as in Fe-56 MT16's photon
    multiplicity, which starts ``(11398910, 0), (11398910, 0.0121)``. FUDGE
    drops that point and so does this; the function on its domain is unchanged.

    Returns interleaved ``[x0, y0, x1, y1, ...]`` arrays, one per run, and the
    table unchanged when it is not a step: x going *down*, or a one-point run
    in the middle (a value stated three times), which no reader takes either.
    """
    xs, ys = np.asarray(form.xs, dtype=float), np.asarray(form.ys, dtype=float)
    if xs.size < 2 or not np.any(xs[1:] <= xs[:-1]):
        return [form.interleaved()]
    keep = np.ones(xs.size, dtype=bool)
    keep[1:] = ~((xs[1:] == xs[:-1]) & (ys[1:] == ys[:-1]))
    xs, ys = xs[keep], ys[keep]
    if np.any(xs[1:] < xs[:-1]):
        return [form.interleaved()]
    bounds = np.r_[0, np.flatnonzero(xs[1:] == xs[:-1]) + 1, xs.size]
    dropped = 0
    if bounds.size > 2 and bounds[1] - bounds[0] == 1:
        bounds = bounds[1:]
        dropped += 1
    if bounds.size > 2 and bounds[-1] - bounds[-2] == 1:
        bounds = bounds[:-1]
        dropped += 1
    if np.any(np.diff(bounds) < 2):
        return [form.interleaved()]
    if dropped and report is not None:
        _EDGE_POINTS_DROPPED[id(report)] = _EDGE_POINTS_DROPPED.get(id(report), 0) + dropped
    pieces = []
    for low, high in zip(bounds[:-1], bounds[1:]):
        piece = np.empty(2 * (high - low), dtype=float)
        piece[0::2], piece[1::2] = xs[low:high], ys[low:high]
        pieces.append(piece)
    return pieces


def _dropRepeatedOuter(container: ET.Element) -> List[int]:
    """Drop a child that repeats the previous one's ``outerDomainValue`` and
    says exactly the same thing.

    JEFF-4.0 Fe-56 MF4/MT2 states the 3.905 MeV distribution twice, identical,
    and kika's model keeps both as read. FUDGE's reader refuses an outer value
    that does not increase (``multiD_XYs.py:393``), and its ENDF→GNDS drops the
    repeat; nothing is lost by doing the same, since the two are the same
    serialised node. A repeat that *differs* is a step: it is left in place and
    its position returned, for the caller to split or open there.
    """
    previous = None
    steps = []
    for child in list(container):
        outer = child.attrib.get("outerDomainValue")
        if previous is not None and outer is not None                 and outer == previous.attrib.get("outerDomainValue"):
            if ET.tostring(child) == ET.tostring(previous):
                container.remove(child)
                continue
            steps.append(list(container).index(child))
        previous = child
    return steps


def _justBelow(value: float) -> float:
    """One unit less in the eleventh digit, where NNDC's files open a step (ENDF holds ten)."""
    if not value:
        return 1e-5
    below = value - 1e-12 * abs(value)
    return float(f"{value - 10.0 ** (math.floor(math.log10(abs(below))) - 10):.10e}")


def _openSteps(element: ET.Element, container: ET.Element, steps: List[int],
               report: ConversionReport, where: str) -> ET.Element:
    """Steps in the outer axis with their low side just below, as FUDGE writes them where it
    reads neither regions nor a repeated outer value (inside an ``XYs3d``, Kalbach-Mann)."""
    children = list(container)
    for position in reversed(steps):
        value = float(children[position].get("outerDomainValue"))
        low = children[position - 1] if value else children[position]
        low.set("outerDomainValue", _number(_justBelow(value)))
    report.approximated(f"{where}: a step in the energy is opened by one unit in the eleventh digit",
                        routine=True)
    return element


def _repointForms(root: ET.Element) -> None:
    """Give each ``reference`` to a cross section the tag its target was written with:
    a step turns a model ``XYs1d`` into ``regions1d``."""
    tags = {}
    for wrapper, child in (("reactions", "reaction"), ("sums/crossSectionSums", "crossSectionSum"),
                           ("fissionComponents", "fissionComponent"),
                           ("productions", "production"), ("orphanProducts", "orphanProduct")):
        for node in root.iterfind(f"{wrapper}/{child}"):
            owner = f"/reactionSuite/{wrapper}/{child}[@label='{node.get('label')}']/crossSection"
            for form in node.iterfind("crossSection/*"):
                tags[owner, form.get("label")] = form.tag
    for node in root.iter("reference"):
        match = re.fullmatch(r"(.*/crossSection)/\w+\[@label='([^']*)'\]", node.get("href") or "")
        tag = match and tags.get(match.groups())
        if tag:
            node.set("href", f"{match[1]}/{tag}[@label='{match[2]}']")


def _stepRegions2d(parent: ET.Element, element: ET.Element, container: ET.Element,
                   steps: List[int]) -> ET.Element:
    """An ``XYs2d`` with a step in its outer axis → the ``regions2d`` FUDGE writes.

    One region per side of each step, the two sharing the outer value (U-238
    B-VIII.1 MF5/MT18 steps at 20 MeV). The wrapper takes the attributes and the
    axes; each region keeps the interpolation and gets its index.
    """
    shape = ("interpolation", "interpolationQualifier")
    regions = ET.Element("regions2d", {k: v for k, v in element.attrib.items()
                                       if k not in shape})
    axes = element.find("axes")
    if axes is not None:
        regions.append(axes)
    function2ds = ET.SubElement(regions, "function2ds")
    children = list(container)
    for position, (low, high) in enumerate(zip([0, *steps], [*steps, len(children)])):
        region = ET.SubElement(function2ds, "XYs2d", {"index": str(position)})
        region.attrib.update({k: v for k, v in element.attrib.items() if k in shape})
        function1ds = ET.SubElement(region, "function1ds")
        function1ds.extend(children[low:high])
    where = list(parent).index(element)
    parent.remove(element)
    parent.insert(where, regions)
    return regions


def _hasDecreasingXYs1d(element: ET.Element) -> bool:
    """Whether any ``XYs1d`` under ``element`` has an x that does not increase."""
    for node in element.iter("XYs1d"):
        values = node.find("values")
        if values is None or not values.text:
            continue
        xs = np.array(values.text.split()[0::2], dtype=float)
        if np.any(xs[1:] <= xs[:-1]):
            return True
    return False


def _stepRegions(container: ET.Element, form, pieces, position: int) -> int:
    """Write ``pieces`` as consecutive indexed regions; returns the next index."""
    for piece in pieces:
        node = ET.SubElement(container, "XYs1d")
        node.attrib["index"] = str(position)
        _interpolation(node, form)
        _values(node, piece)
        position += 1
    return position


#: The §18.3 parametrised spectra: model class → GNDS tag, and the parameter
#: wrappers each carries, in schema order.
_SPECTRUM_TAGS = {
    Evaporation: "evaporation", GeneralEvaporation: "generalEvaporation",
    SimpleMaxwellianFission: "simpleMaxwellianFission", Watt: "Watt",
    MadlandNix: "MadlandNix", WeightedFunctionals: "weightedFunctionals",
}
_SPECTRUM_PARAMETERS = {
    Evaporation: ("theta",), GeneralEvaporation: ("theta", "g"),
    SimpleMaxwellianFission: ("theta",), Watt: ("a", "b"), MadlandNix: ("T_M",),
}

#: The parameters whose wrapper is still ``XYs1dWrapperType``, one ``XYs1d``;
#: ``theta`` and ``g`` take a ``regions1d`` too (``OneDFunctionWrapperType``).
_ONE_XYS1D_PARAMETERS = frozenset({"a", "b", "T_M"})


def _functionUncertainty(element: ET.Element, form, report: ConversionReport,
                         where: str) -> None:
    """§7's ``uncertainty`` child of a functional, when it holds a function.

    ``xData_uncertainty`` (xData.xsd:685) is a choice of a primary ``XYs1d`` or
    ``polynomial1d``, a ``covariance`` or a ``listOfCovariances``. Only the
    first two are written from here: MF1/458's per-coefficient uncertainties
    are the one case the model fills, and FUDGE writes them as a bare
    ``<uncertainty><polynomial1d/></uncertainty>``. A covariance back-link is
    stated from the covarianceSuite's side (§25.2.3), which is the end kika
    writes.
    """
    uncertainty = getattr(form, "uncertainty", None)
    standard = getattr(uncertainty, "standard", None)
    if standard is None:
        return
    if not isinstance(standard, (XYs1d, Polynomial1d)):
        report.unsupportedNode(
            f"{where}: an uncertainty held as a {type(standard).__name__}; "
            f"xData_uncertainty admits XYs1d or polynomial1d, so it is not written"
        )
        return
    _function(ET.SubElement(element, "uncertainty"), standard, report, where)


def _axesUnlessNested(element: ET.Element, form, report: ConversionReport,
                      where: str, nested: bool, parentAxes) -> None:
    """Write ``axes`` at the top of a container and never on a child.

    The reader hands a container's ``Axes`` **object** to each of its children,
    so ``child.axes is parent.axes`` is how inheritance is spelled in the model
    and is silent here. Separate plain axes with identical fields inherit too.
    Differing child axes have no schema slot and are reported rather than written
    into a position that would make the file invalid. Grid-valued axes retain the
    identity rule so array comparisons cannot silently discard a distinct grid.
    """
    if not nested:
        _axes(element, form.axes)
        return
    own = getattr(form, "axes", None)
    # Numerically generated regions can own separate but identical plain Axes.
    # Their values inherit without loss; object identity is not physics.
    from kika.nuclear_data.model import Axis, Axes
    equivalent = (isinstance(own, Axes) and isinstance(parentAxes, Axes)
                  and own.href == parentAxes.href
                  and all(type(a) is Axis for a in (*own.axes, *parentAxes.axes))
                  and own.axes == parentAxes.axes)
    if own is not None and own is not parentAxes and not equivalent:
        report.lost(
            f"{where}: a nested {type(form).__name__} carries axes of its own, "
            f"which §5.1.1 has no slot for on a child; they are not written"
        )


def _writeCommon(element: ET.Element, form, nested: bool = False,
                 index: Optional[int] = None) -> None:
    """``label``, ``index`` and ``outerDomainValue`` — **one** of the three, and
    which one is decided by where the node sits, not by what the model holds.

    This used to write all three whenever the model carried them, which is a
    statement the schema does not allow anyone to make. ``gnds.xsd:2109-2245``
    gives a functional three distinct types by position, and they are mutually
    exclusive:

    ============================  ====================  ==================
    position                      type                  attribute
    ============================  ====================  ==================
    top of a container            ``xData_*_primary``   ``label``
    child of a regions container  ``xData_*_inRegions`` ``index`` (required)
    child of an ``XYs2d``         ``xData_XYs1d``, …    ``outerDomainValue``
    ============================  ====================  ==================

    Writing an ``index`` on the Legendre children of an ``XYs2d`` is what made
    3 960 of the 3 999 errors that the missing MF4 ``axes`` was hiding — the
    schema rejects the attribute outright there, and the whole subtree was
    unreachable so nothing said so.

    The ordinal is passed in rather than read off ``form.index``: the two
    ``XYs2d`` a LTT=3 ``Regions2d`` holds have no ``index`` in the model at all,
    and ``Regions1d.fromEndfRegions`` skips empty regions while its counter
    keeps going, so a model index can have a hole in it. §6.4's ``index`` *is*
    the position, and taking it from :func:`enumerate` is the only spelling that
    cannot disagree with the file.
    """
    if index is not None:
        element.attrib["index"] = str(index)
        return
    if nested:
        outer = getattr(form, "outerDomainValue", None)
        _set(element,
             outerDomainValue=None if outer is None else _number(outer))
        return
    _set(element, label=getattr(form, "label", None))


# ---------------------------------------------------------------------------
# the suite
# ---------------------------------------------------------------------------

class _SuiteWriter:
    """One write of one ``reactionSuite``."""

    def __init__(self, suite, report: ConversionReport) -> None:
        self.suite = suite
        self.report = report
        from kika.nuclear_data.model.resonance_background import plan

        self.backgroundPlan = plan(suite)
        self.conversionFlags: List[Tuple[str, str]] = []
        self._backgroundDeclared = False
        self._productsFromTheMT = []
        self._processed = any(isinstance(style, (Heated, MonteCarlo_cdf))
                              for style in getattr(suite, "styles", None) or ())

    def write(self, format: str) -> ET.Element:
        root = ET.Element("reactionSuite")
        _set(root,
             projectile=self.suite.projectile,
             target=self.suite.target,
             evaluation=self.suite.evaluation,
             format=format,
             projectileFrame=str(self.suite.projectileFrame),
             interaction=self.suite.interaction)

        # Emitted in SUITE_ORDER, not in whatever order is convenient here:
        # `ReactionSuiteType` is an xs:sequence, so `sums` after `productions`
        # is a file every reader still reads and no validator accepts.
        lists = {attribute: (wrapper, child)
                 for attribute, wrapper, child in REACTION_LISTS}
        for name in SUITE_ORDER:
            if name == "externalFiles" and len(self.suite.externalFiles):
                self.externalFiles(root)
            elif name == "styles":
                self.styles(root)
            elif name == "PoPs":
                self.pops(root)
            elif name == "resonances" and self.suite.resonances is not None:
                self.resonances(root)
            elif name == "sums":
                self.sums(root)
            elif name in lists:
                container = getattr(self.suite, name)
                if not len(container):
                    continue
                wrapper, child = lists[name]
                element = ET.SubElement(root, wrapper)
                for reaction in container:
                    self.reaction(element, reaction, child)
        self.completePops(root)
        _repointForms(root)
        self.declareWhatIsMissing()
        return root

    @property
    def domain(self) -> Tuple[str, str]:
        """The evaluation's energy domain, for the ``constant1d`` nodes that
        must declare one.

        ``xData_constant1d`` makes ``domainMin`` and ``domainMax`` **required**,
        and kika's ``Q`` and ``Multiplicity`` hold a number without one. The
        domain written is the ``evaluated`` style's ``projectileEnergyDomain``,
        which is where FUDGE takes it from and what it means — the constant
        holds over the evaluation. It is read off the model, never guessed: a
        suite with no evaluated style falls back to the widest range ENDF admits
        and the report says so once.
        """
        for style in self.suite.styles:
            if isinstance(style, Evaluated) and style.projectileEnergyDomain:
                return (_number(style.projectileEnergyDomain.min),
                        _number(style.projectileEnergyDomain.max))
        if not self._warnedAboutDomain:
            self._warnedAboutDomain = True
            self.report.warn(
                "no evaluated style carries a projectileEnergyDomain, so the "
                "constant1d nodes for Q and multiplicity declare 1e-5 to 20 MeV "
                "— the range ENDF assumes — rather than this evaluation's own"
            )
        return "1e-05", "20000000.0"

    # -- externalFiles / styles / PoPs -------------------------------------

    def externalFiles(self, root: ET.Element) -> None:
        container = ET.SubElement(root, "externalFiles")
        for entry in self.suite.externalFiles:
            _set(ET.SubElement(container, "externalFile"),
                 label=entry.label, path=entry.path,
                 checksum=entry.checksum, algorithm=entry.algorithm)

    def styles(self, root: ET.Element) -> None:
        writeStyles(root, self.suite.styles, _number)

    def pops(self, root: ET.Element) -> None:
        from .encode_pops import writePoPs
        writePoPs(root, self.suite.PoPs, self.report)

    def completePops(self, root: ET.Element) -> None:
        """Level energies and the particles only the written products name, into ``PoPs``."""
        from dataclasses import replace

        from kika.nuclear_data.model import Nuclide, Particle, PhysicalQuantity
        from kika.nuclear_data.model.pops import zaFromPid
        from .encode_pops import writePoPs

        written = root.find("PoPs")
        if written is None:
            return
        known = self.suite.PoPs
        added = {}
        for product in root.iter("product"):
            pid = product.get("pid")
            if pid in added or known.get(pid) is not None:
                continue
            try:
                za = zaFromPid(pid)
            except ValueError:
                continue
            if za > 1000:
                added[pid] = Nuclide(id=pid, Z=za // 1000, A=za % 1000,
                                     nuclearLevel=int(pid.partition("_e")[2] or 0))
        energies = levelEnergies(self.suite)
        particles = {}
        if known.get("photon") is None and any(p.get("pid") == "photon"
                                               for p in root.iter("product")):
            added["photon"] = Particle(id="photon", mass=PhysicalQuantity(0.0, "amu"),
                                       spin=PhysicalQuantity(1.0, "hbar"), parity=1, charge=0,
                                       halflife="stable")
        for pid, particle in {**known.particles, **added}.items():
            if isinstance(particle, Nuclide) and particle.energy is None:
                value = energies.get(pid) if particle.nuclearLevel else 0.0
                if value is not None:
                    particle = replace(particle, energy=PhysicalQuantity(value, "eV"))
            particles[pid] = particle
        holder = ET.Element("holder")
        where = list(root).index(written)
        root.remove(written)
        root.insert(where, writePoPs(holder, replace(known, particles=particles), self.report))
        if self._productsFromTheMT:
            self.report.warn(f"MT{sorted(set(self._productsFromTheMT))}: the particles and the "
                             f"residual the MT defines are named, with no distribution "
                             f"(unspecified): the evaluation gives none", routine=True)

    # -- reactions ---------------------------------------------------------

    def reaction(self, parent: ET.Element, reaction, tag: str) -> None:
        element = ET.SubElement(parent, tag)
        # FUDGE's spelling when the model has none: an ENDF decode does not set
        # it, and FUDGE tells a fission reaction from any other by this
        # attribute alone (`Reaction.isFission`), which its resonance
        # reconstruction asks of every fission channel's link.
        _set(element, label=reaction.label,
             ENDF_MT=None if reaction.ENDF_MT is None else str(reaction.ENDF_MT),
             fissionGenre=None if tag == "orphanProduct" else (
                 reaction.id.fissionGenre or _FISSION_GENRE.get(reaction.ENDF_MT)))
        # ReactionType's sequence puts doubleDifferentialCrossSection *before*
        # crossSection (gnds.xsd:888-896).
        from .thermal_scattering import writeDoubleDifferentialCrossSection
        writeDoubleDifferentialCrossSection(
            element, getattr(reaction, "doubleDifferentialCrossSection", None),
            self.report, f"{reaction.label!r}")
        # An orphan's own σ is MF13's σγ, to which the resonances add nothing.
        self.crossSection(element, reaction.crossSection,
                          f"{reaction.label!r}", reaction.ENDF_MT,
                          None if parent.tag == "orphanProducts" else
                          f"/reactionSuite/{parent.tag}/{tag}[@label='{reaction.label}']")
        self.outputChannel(element, reaction.outputChannel,
                           f"{reaction.label!r}", reaction.ENDF_MT,
                           _crossSectionDomain(reaction))

    @writes("crossSectionForm", "resonancesWithBackground", "reference",
            "thermalNeutronScatteringLaw1d")
    def crossSection(self, parent: ET.Element, crossSection, where: str,
                     mt: Optional[int] = None, owner: Optional[str] = None) -> None:
        element = ET.SubElement(parent, "crossSection")
        for label, form in crossSection.items():
            if label == "eval" and owner is not None and self.backgroundPlan is not None:
                form = self.withResonances(form, label, mt, owner)
            if isinstance(form, ResonancesWithBackground):
                self.resonancesWithBackground(element, form, label, where)
            elif isinstance(form, Reference):
                _set(ET.SubElement(element, "reference"),
                     label=label, href=form.href)
            elif isinstance(form, ThermalNeutronScatteringLaw1d):
                _set(ET.SubElement(element, "thermalNeutronScatteringLaw1d"),
                     label=label, href=form.href)
            else:
                _function(element, form, self.report,
                          f"{where} crossSection[{label!r}]")

    def withResonances(self, form, label: str, mt: Optional[int], owner: str):
        """An ENDF-decoded MF3 table as FUDGE writes it, when the resonances add to it."""
        from kika.nuclear_data.model.resonance_background import wrap

        wrapped = wrap(self.backgroundPlan, mt, form, label)
        if wrapped is None:
            return form
        form, flags = wrapped
        base = f"{owner}/crossSection/resonancesWithBackground[@label='{label}']/background"
        self.conversionFlags.extend((f"{base}/{name}", text) for name, text in flags.items())
        if not self._backgroundDeclared:
            self._backgroundDeclared = True
            self.report.warn("cross sections the resonances add to are written as "
                             "resonancesWithBackground over the MF3 background, as FUDGE writes "
                             "them; the model keeps MF3 as a table", routine=True)
        return form

    def resonancesWithBackground(self, parent: ET.Element, form, label: str,
                                 where: str) -> None:
        element = ET.SubElement(parent, "resonancesWithBackground")
        element.attrib["label"] = label
        _set(ET.SubElement(element, "resonances"),
             href=form.resonanceRegionHref)
        background = ET.SubElement(element, "background")
        regions = form.background.regions if form.background is not None else {}
        for name, region in regions.items():
            if region is None:
                continue
            _function(ET.SubElement(background, name), region, self.report,
                      f"{where} background/{name}")

    def outputChannel(self, parent: ET.Element, channel, where: str,
                      mt: Optional[int] = None, domain=None) -> None:
        """``mt`` and ``domain`` are the reaction's, and only a reaction's own
        channel gets them: they fill what ENDF leaves to the MT (the genre, the
        count of outgoing neutrons), which says nothing about a decay channel."""
        element = ET.SubElement(parent, "outputChannel")
        genre = channel.genre
        if genre is None:
            # Required by gnds.xsd and by FUDGE's reader (`outputChannel.py:121`
            # raises on None). The ENDF decoder sets it only from the laws a
            # section states, so a reaction with no MF4/MF5/MF6 (a capture with
            # MF12 photons, a level with MF3 alone) had none. The file gets
            # FUDGE's ENDF->GNDS rule, by MT; the model keeps None.
            genre = _endfGenre(mt)
            if genre is not None:
                self.report.warn(
                    f"{where}: the model states no outputChannel genre; written "
                    f"{genre!r}, FUDGE's rule for MT{mt}", routine=True)
        _set(element, genre=genre, process=channel.process)
        self.Q(element, channel.Q, where, unstated=0.0 if parent.tag == "orphanProduct" else None)
        products = ET.SubElement(element, "products")
        written = []
        for product in channel.products:
            before = len(products)
            self.product(products, product, where, mt, domain)
            written.append((product, products[before] if len(products) > before else None))
        if mt is not None:
            self.twoBodyRecoil(products, channel, written, where, mt, domain)
            if parent.tag == "reaction" and not self._processed:
                self.unstatedProducts(products, mt, domain, parent.get("label"))
        if not len(products):
            element.remove(products)
        if channel.fissionFragmentData is not None:
            self.fissionFragmentData(element, channel.fissionFragmentData, where)

    def twoBodyRecoil(self, products: ET.Element, channel, written, where: str,
                      mt: int, domain) -> None:
        """The residual's recoil in a two-body reaction, which ENDF leaves implicit.

        ENDF states the ejectile's angular distribution and nothing about the
        residual. FUDGE's ENDF->GNDS writes the residual as a product whose
        ``angularTwoBody`` is a ``recoil`` of the ejectile's (NNDC's Fe-56 MT51 and
        MT600), and its resonance reconstruction reads the elastic pair off MT2's
        products. So the writer gives a residual the model has as ``unspecified``
        that recoil, and adds the residual when the model has none (the target in
        MT2, the ground state of a series). The model is left as decoded. A
        processed suite gets MT2's only, which ``processed.py`` undoes on reading.
        """
        if (channel.genre or _endfGenre(mt)) != "twoBody":
            return
        if self._processed and (mt != 2 or len(list(channel.products)) != 1):
            # processed._oneTwoBodyNeutron is the one recoil it knows to undo.
            return
        ejectiles = [(p, e) for p, e in written
                     if p.pid != "photon" and _twoBodyLabel(p) is not None]
        if len(ejectiles) != 1 or ejectiles[0][1] is None:
            return
        ejectile, ejectileElement = ejectiles[0]
        label = _twoBodyLabel(ejectile)
        href = (f"../../../../product[@label='{ejectile.label or ejectile.pid}']"
                f"/distribution/angularTwoBody[@label='{label}']")
        others = [(p, e) for p, e in written if p is not ejectile and p.pid != "photon"]
        if others:
            residual, element = others[0]
            if len(others) != 1 or element is None or not _unspecifiedOnly(residual):
                return
            distribution = element.find("distribution")
            for child in list(distribution):
                distribution.remove(child)
            _recoilNode(distribution, label, href)
            self.report.warn(f"{where}: the residual's unspecified distribution is "
                             f"written as the ejectile's recoil, as FUDGE writes it",
                             routine=True)
            return
        pid = _residualPid(self.suite, mt, ejectile)
        if pid is None:
            return
        if domain is None:
            domain = tuple(float(v) for v in self.domain)
        element = ET.Element("product")
        products.insert(list(products).index(ejectileElement) + 1, element)
        _set(element, pid=pid, label=pid)
        _constantMultiplicity(element, 1, *domain)
        _recoilNode(ET.SubElement(element, "distribution"), label, href)
        self.report.warn(f"{where}: the residual's recoil is written as a product, "
                         f"as FUDGE writes it; the model has none", routine=True)

    def unstatedProducts(self, products: ET.Element, mt: int, domain, label: str) -> None:
        """The particles the MT emits and their residual, which ENDF leaves to the MT when
        no file gives them a distribution. GNDS names them, ``unspecified``, as FUDGE does,
        with its ``implicitProduct`` flag to keep them out of MF6 on the way back."""
        from kika.nuclear_data.model.endf_conversion import (EMITTED_BY_MT, isomerLevel,
                                                             levelSeries)
        from kika.nuclear_data.model.pops import pidFromZA, zaFromPid

        letters = _CONTINUUM_LETTERS.get(mt, EMITTED_BY_MT.get(mt))
        series = levelSeries(mt, isomerLevel(self.suite))
        if letters is None and series is None:
            return
        emitted = {}
        for letter in letters or ():
            emitted[_LETTER_ZA[letter]] = emitted.get(_LETTER_ZA[letter], 0) + 1
        if letters is None:
            emitted = {1: 2} if series[1] == 2 else {series[1]: 1}
        stated = set()
        for product in products:
            try:
                stated.add(zaFromPid(product.get("pid")))
            except ValueError:
                return
        try:
            residualZA = (zaFromPid(self.suite.target) + zaFromPid(self.suite.projectile or "n")
                          - sum(za * count for za, count in emitted.items()))
        except (TypeError, ValueError):
            return
        missing = {za: count for za, count in emitted.items() if za not in stated}
        brokenUp = stated - set(emitted) - {0, residualZA}
        if residualZA > 1 and residualZA not in stated and not brokenUp:
            missing[residualZA] = missing.get(residualZA, 0) + 1
        at = next((i for i, product in enumerate(products) if product.get("pid") == "photon"),
                  len(products))
        low, high = domain or tuple(float(v) for v in self.domain)
        for offset, (za, count) in enumerate(missing.items()):
            pid = pidFromZA(za, series[2] if series and za == residualZA else 0)
            element = ET.Element("product")
            products.insert(at + offset, element)
            _set(element, pid=pid, label=pid)
            _constantMultiplicity(element, count, low, high)
            _set(ET.SubElement(ET.SubElement(element, "distribution"), "unspecified"),
                 label="eval", productFrame="lab")
            self.conversionFlags.append((
                f"/reactionSuite/reactions/reaction[@label='{label}']/outputChannel/products/"
                f"product[@label='{pid}']", "implicitProduct"))
        if missing:
            self._productsFromTheMT.append(mt)

    def fissionFragmentData(self, parent: ET.Element, data, where: str) -> None:
        """§18.4, ``gnds.xsd:1296-1335``: delayed neutrons and the energy release.

        A sequence, not a choice, so there is no form to dispatch on: each of
        the three lists is written when the model holds anything in it. The
        nine terms of a ``fissionEnergyRelease`` are *all* required by the
        schema; a term the model lacks is written as an empty element and
        reported, the judgement an empty ``<distribution/>`` gets -- the file
        announces it is incomplete rather than asserting a zero.

        A term is ``polynomial1d`` or ``XYs1d`` (``gridded1d`` is processed
        data). A ``regions1d`` of one region is spelled as its ``XYs1d`` by
        :func:`_function`; one of several has no place in this schema and is
        reported -- no ENDF/B-VIII.1 MF1/458 table has more than one region.
        """
        here = f"{where} fissionFragmentData"
        element = ET.SubElement(parent, "fissionFragmentData")

        if len(data.delayedNeutrons):
            from dataclasses import replace

            from kika.nuclear_data.model import (Distribution, Multiplicity, Product, Unspecified,
                                                 UnspecifiedMultiplicity)

            families = ET.SubElement(element, "delayedNeutrons")
            # MF1/455 alone gives the rates and no split: FUDGE's file says unspecified too.
            undivided = all(f.product is None or (f.product.multiplicity is None
                                                  and f.product.distribution is None)
                            for f in data.delayedNeutrons)
            if undivided:
                self.report.warn(f"{here}: the source gives the delayed families' rates and not "
                                 f"their yields or spectra, which are written unspecified")
            for family in data.delayedNeutrons:
                node = ET.SubElement(families, "delayedNeutron")
                _set(node, label=family.label)
                rate = ET.SubElement(node, "rate")
                if family.rate is None:
                    self.report.lost(f"{here}: delayedNeutron {family.label!r} has no rate")
                else:
                    _set(ET.SubElement(rate, "double"), label="eval",
                         value=_number(family.rate.value), unit=family.rate.unit)
                product = family.product
                if product is None:
                    product = Product(pid="n", label="n")
                if undivided:
                    product = replace(product, multiplicity=Multiplicity(UnspecifiedMultiplicity("eval")),
                                      distribution=Distribution({"eval": Unspecified()}))
                self.product(node, product, f"{here} delayedNeutron {family.label!r}")

        if data.fissionEnergyReleases:
            releases = ET.SubElement(element, "fissionEnergyReleases")
            for release in data.fissionEnergyReleases:
                node = ET.SubElement(releases, "fissionEnergyRelease")
                _set(node, label=release.label)
                for name in FissionEnergyRelease.TERMS:
                    term = ET.SubElement(node, name)
                    form = getattr(release, name)
                    if form is None:
                        self.report.lost(
                            f"{here}: {name} is absent from the model, so "
                            f"<{name}> is empty and the file does not validate"
                        )
                        continue
                    if isinstance(form, Regions1d) and len(form.function1ds) > 1:
                        self.report.unsupportedNode(
                            f"{here}: {name} is a regions1d of "
                            f"{len(form.function1ds)} regions, and "
                            f"FissionEnergyReleaseSubformType admits polynomial1d "
                            f"or XYs1d only; <{name}> is empty"
                        )
                        continue
                    _function(term, form, self.report, f"{here} {name}")

        from .fission_yields import writeProductYields
        writeProductYields(element, data.productYields, self.report)

    def Q(self, parent: ET.Element, q, where: str, unstated: Optional[float] = None) -> None:
        """*unstated* stands for a Q the source lacks (0 for an orphan product, as FUDGE)."""
        element = ET.SubElement(parent, "Q")
        value = q.value if q.isKnown else unstated
        if value is None:
            self.report.lost(
                f"{where}: the output channel's Q is not known, so the <Q> node "
                f"is empty; §17.1.1 requires a value in it"
            )
            return
        constant = ET.SubElement(element, "constant1d")
        # The Q's own domain when it has one. It has one whenever it was read
        # from GNDS, and for a threshold reaction it *is* the threshold: H-2's
        # (n,2n) Q is stated over 3.339e6..1.5e8 and used to come back out over
        # the evaluation's whole range, which says something the file does not.
        # The style's domain is the fallback for a Q assembled from ENDF, where
        # there is no GNDS domain to preserve.
        domainMin, domainMax = self.domain
        if q.domainMin is not None and q.domainMax is not None:
            domainMin, domainMax = _number(q.domainMin), _number(q.domainMax)
        _set(constant, label=q.label or "eval", value=_number(value),
             domainMin=domainMin, domainMax=domainMax)
        axes = ET.SubElement(constant, "axes")
        _set(ET.SubElement(axes, "axis"), index="1", label="energy_in", unit="eV")
        _set(ET.SubElement(axes, "axis"), index="0", label="Q", unit=q.unit or "eV")

    def product(self, parent: ET.Element, product, where: str,
                mt: Optional[int] = None, domain=None) -> None:
        element = ET.SubElement(parent, "product")
        _set(element, pid=product.pid, label=product.label or product.pid)
        here = f"{where} product {product.pid!r}"
        if _stated(product.multiplicity):
            self.multiplicity(element, product.multiplicity, here)
        else:
            self.unstatedMultiplicity(element, product, here, mt, domain)
        self.distribution(element, product.distribution,
                          f"{where} product {product.pid!r}")
        if product.outputChannel is not None:
            self.outputChannel(element, product.outputChannel,
                               f"{where} product {product.pid!r}")

    def unstatedMultiplicity(self, parent: ET.Element, product, where: str,
                             mt: Optional[int], domain) -> None:
        """D20b: a product the model gives no multiplicity, in the two cases
        where the file can still say something true.

        * **The MT fixes the count.** ENDF writes no multiplicity for the
          neutron an MF4 or MF5 section describes, because the reaction says
          how many there are: one for MT2 and the levels, two for (n,2n), and
          so on (ENDF-6 Appendix B). FUDGE writes that count as a
          ``constant1d`` over the reaction's domain, and so does this. That is
          the MT's statement, not one made on the evaluator's behalf.
        * **Nothing is stated about the product at all**: its distribution is
          ``unspecified``. That is the photon kika puts in the decay channel of
          an excited residual (LR=0), whose lines the evaluation gives on the
          reaction's own photon product instead. ``unspecified`` is then the
          accurate word for its multiplicity too.

        Anything else is written ``unspecified`` and reported, the doctrine of
        :meth:`multiplicity`.
        """
        count = _impliedCount(mt, product.pid)
        if count is not None and domain is None:
            # A resonance-region cross section (`resonancesWithBackground`)
            # states no domain of its own; MT2's is the evaluation's.
            domain = tuple(float(v) for v in self.domain)
        if count is not None:
            element = ET.SubElement(parent, "multiplicity")
            constant = ET.SubElement(element, "constant1d")
            _set(constant, label="eval", value=str(count),
                 domainMin=_number(domain[0]), domainMax=_number(domain[1]))
            axes = ET.SubElement(constant, "axes")
            _set(ET.SubElement(axes, "axis"), index="1", label="energy_in", unit="eV")
            _set(ET.SubElement(axes, "axis"), index="0", label="multiplicity", unit="")
            self.report.warn(
                f"{where}: no multiplicity in the model; written {count}, the "
                f"number MT{mt} emits", routine=True)
            return
        forms = () if product.distribution is None else list(product.distribution.items())
        if forms and all(isinstance(form, Unspecified) for _, form in forms):
            element = ET.SubElement(parent, "multiplicity")
            _set(ET.SubElement(element, "unspecified"), label="eval")
            return
        self.multiplicity(parent, product.multiplicity, where)

    @writes("multiplicityForm", "constant1d", "reference", "branching1d",
            "unspecified")
    def multiplicity(self, parent: ET.Element, multiplicity, where: str) -> None:
        """§17.3: every form, or ``unspecified`` when kika has none.

        The four functionals go out through :func:`_function` — ``constant1d``
        included. It used to have a branch of its own that rebuilt the node from
        a float and filled ``domainMin``/``domainMax`` from :attr:`domain`, the
        ``evaluated`` style's ``projectileEnergyDomain``. That is what widened
        every threshold multiplicity, and deleting the branch is the fix: a
        :class:`Constant1d` carries its own domain and ``_function`` writes it.

        The other three are attributes and nothing else, so they are written
        here rather than delegated. They used to be not written at all
        and the node came out empty — invalid, in 17 749 places across the
        distribution, for a reason that was never a decision.

        A multiplicity kika could not read is written ``unspecified``: an empty
        ``<multiplicity/>`` does not validate (``MultiplicityType``,
        ``gnds.xsd:1626``, requires a child), and ``unspecified`` states no number
        on the evaluator's behalf either.
        """
        element = ET.SubElement(parent, "multiplicity")
        if multiplicity is None:
            self.report.lost(f"{where}: no multiplicity, so <multiplicity> is unspecified")
            _set(ET.SubElement(element, "unspecified"), label="eval")
            return
        forms = list(multiplicity.items())
        if not forms:
            self.report.lost(
                f"{where}: the multiplicity held no form kika could read, so "
                f"<multiplicity> is unspecified rather than filled with a 1"
            )
            _set(ET.SubElement(element, "unspecified"), label="eval")
            return
        # Every form with its own label, the way `distribution` and
        # `crossSection` are written. §17.3's choice is maxOccurs="unbounded",
        # so a realisation sits beside the evaluation here exactly as it does
        # there -- which is the point of `Multiplicity` becoming a `Component`:
        # writing only `multiplicity.form` would have written a nu-bar
        # realisation *instead of* the evaluation it was drawn from.
        for label, form in forms:
            label = label or getattr(form, "label", None)
            if isinstance(form, Reference):
                _set(ET.SubElement(element, "reference"), label=label,
                     href=form.href)
            elif isinstance(form, Branching1d):
                _set(ET.SubElement(element, "branching1d"), label=label)
            elif isinstance(form, UnspecifiedMultiplicity):
                _set(ET.SubElement(element, "unspecified"), label=label)
            else:
                node = _function(element, form, self.report, where)
                # A form under a suite needs its label, and FUDGE's reader
                # refuses one without (`suites.py:121`). The delayed-neutron
                # multiplicities MF1/455 decodes carry none; they are the
                # evaluation, so they get the label the Q and rate get.
                if node is not None and "label" not in node.attrib:
                    node.attrib["label"] = label or "eval"

    @writes("distributionForm", "angularTwoBody", "unspecified", "branching3d",
            "thermalNeutronScatteringLaw", "coherentPhotonScattering",
            "incoherentPhotonScattering")
    def distribution(self, parent: ET.Element, distribution, where: str) -> None:
        """§18. **An empty ``<distribution/>`` is deliberate and is reported.**

        The alternative — writing ``<unspecified/>`` — would produce a file that
        validates and lies: ``unspecified`` is the *evaluator* saying no
        distribution is given, and kika would be saying it on their behalf about
        a law it simply cannot read yet. The empty element fails validation,
        which is the file telling the next tool the truth.
        """
        element = ET.SubElement(parent, "distribution")
        forms = () if distribution is None else distribution.items()
        for label, form in forms:
            written = len(element)
            self._distributionForm(element, form, label, where)
            for node in list(element)[written:]:
                if _hasDecreasingXYs1d(node):
                    # MF6 LAW=1 with ND>0 is the case met: the first ND outgoing
                    # points are discrete lines, in decreasing energy, and the
                    # model holds them as points of the spectrum (the decoder
                    # reports that loss). No GNDS reader takes a decreasing
                    # XYs1d, FUDGE included (`XYs1d.py:2188`), so the form is
                    # not written and the product is counted as incomplete.
                    element.remove(node)
                    self.report.unsupportedNode(
                        f"{where}: the {label!r} distribution holds an XYs1d "
                        f"whose x decreases (discrete lines carried as spectrum "
                        f"points); not written, since no GNDS reader takes it"
                    )
        if len(element) == 0:
            # Counted on the **element**, not on the model dict. A product
            # whose only form is one this writer cannot serialise leaves the
            # element childless too, and counting the dict missed it — so the
            # file came out invalid without the "does not validate" sentence
            # that `declareWhatIsMissing` is there to put in the report.
            self.incompleteProducts.append(where)

    def _distributionForm(self, element: ET.Element, form, label: str,
                          where: str) -> None:
        if isinstance(form, Uncorrelated):
            self.uncorrelated(element, form, label, where)
        elif isinstance(form, EnergyAngular):
            self.energyAngular(element, form, label, where)
        elif isinstance(form, AngularEnergy):
            self.angularEnergy(element, form, label, where)
        elif isinstance(form, KalbachMann):
            self.kalbachMann(element, form, label, where)
        elif isinstance(form, EnergyAngularMC):
            self.energyAngularMC(element, form, label, where)
        elif isinstance(form, AngularTwoBody):
            self.angularTwoBody(element, form, label, where)
        elif isinstance(form, Isotropic2d):
            # A bare Isotropic2d is what `kika/endf/model_adapter/
            # angular.py:146` returns for every MF4 with LTT=0, so this is
            # the majority shape of an ENDF-sourced angular distribution and
            # not an edge case. It used to be written as <isotropic2d>
            # directly under <distribution>, which is wrong three ways:
            # `DistributionType` (gnds.xsd:1647-1662) has no such child,
            # `DistributionIsotropic2dType` (:1693) has no attributes at all
            # so `label` and `productFrame` were invalid on it, and kika's
            # own reader (decode.py's readDistribution) drops the node into
            # the report. An isotropic MF4 lost its distribution between
            # kika's two halves.
            #
            # The fix is here and not in the reader: adding a reader would
            # encode a node the schema does not have. What an LTT=0 MF4 *is*
            # in GNDS is a two-body angular distribution that happens to be
            # isotropic, and `readAngularTwoBody` already reads that back.
            twoBody = ET.SubElement(element, "angularTwoBody")
            _set(twoBody, label=label, productFrame=str(form.productFrame))
            ET.SubElement(twoBody, "isotropic2d")
        elif isinstance(form, Branching3d):
            # Before Unspecified, because both are attribute-only nodes and
            # a reader that saw them in the other order would be relying on
            # the two classes being unrelated rather than on the order.
            _set(ET.SubElement(element, "branching3d"), label=label,
                 productFrame=str(form.productFrame))
        elif isinstance(form, Unspecified):
            _set(ET.SubElement(element, "unspecified"), label=label,
                 productFrame=str(form.productFrame))
        elif isinstance(form, ThermalNeutronScatteringLaw):
            _set(ET.SubElement(element, "thermalNeutronScatteringLaw"),
                 label=label, href=form.href)
        elif type(form).__name__ in ("CoherentPhotonScatteringLink", "IncoherentPhotonScatteringLink"):
            _set(ET.SubElement(element, form.gndsNodeName), label=label, href=form.href)
        else:
            self.report.unsupportedNode(
                f"{where}: kika's writer has no serialisation for a "
                f"{type(form).__name__} distribution"
            )

    def _distributionAE(self, parent: ET.Element, form, label: str, tag: str,
                        where: str) -> None:
        """§18.4 and §18.5, and **the one child or none**.

        ``DistributionAEType`` (``gnds.xsd:1797-1803``) is the type of both, an
        ``xs:sequence`` of one ``XYs3d``, so a node whose function kika could
        not read is not a partial one but an invalid one — the same judgement
        :meth:`uncorrelated` makes about its two halves, made in the same place
        and for the same reason.

        ``nested=False`` on the child: it is the *primary* of its container
        (``xData_XYs3d_primary``), so it carries its own ``axes``, which
        ``:2260`` makes a required child rather than an optional one.

        **The tag is the caller's**, never ``type(form).__name__`` lower-cased
        or anything else derived here: the element name is the only thing in a
        written file that says which variable is outermost, so it comes from
        the ``isinstance`` branch that already decided, not from a rule that
        could quietly start agreeing with the wrong class.

        **A known way this writes an invalid file, and it is not a defect
        here.** ``xData_XYs3d_primary`` declares no ``interpolation`` attribute
        where every 2-d type does. If a real node
        states a non-lin-lin law on its outermost axis, the round trip writes
        it back and the file fails validation — which is correct: dropping the
        attribute would validate by discarding what the evaluation said.
        """
        if not form.isComplete:
            self.report.unsupportedNode(
                f"{where}: an <{tag}> whose XYs3d kika could not read; "
                f"gnds.xsd:1798-1800 requires the child, so the node is not "
                f"written at all"
            )
            return
        element = ET.SubElement(parent, tag)
        _set(element, label=label, productFrame=str(form.productFrame))
        _function(element, form.xys3d, self.report, where)

    @writes("distributionForm", "energyAngular")
    def energyAngular(self, parent: ET.Element, form, label: str,
                      where: str) -> None:
        """§18.4: the outgoing energy outermost."""
        self._distributionAE(parent, form, label, "energyAngular", where)

    @writes("distributionForm", "angularEnergy")
    def angularEnergy(self, parent: ET.Element, form, label: str,
                      where: str) -> None:
        """§18.5: the angle outermost, and the same complexType.

        Separate from the method above for the reason
        :class:`~kika.nuclear_data.model.distributions.AngularEnergy` gives:
        emitting one where the other belongs produces a file that **validates
        and states the wrong physics**, so the two names are reached by two
        ``isinstance`` branches and never by a parameter a caller could get
        backwards.
        """
        self._distributionAE(parent, form, label, "angularEnergy", where)

    @writes("distributionForm", "KalbachMann")
    def kalbachMann(self, parent: ET.Element, form, label: str,
                    where: str) -> None:
        """§18.6, in the schema's order and with ``a`` only if it is there.

        ``gnds.xsd:1806-1811`` is an ``xs:sequence``, so ``f`` before ``r``
        before ``a`` is not a style choice — a file that swapped them would not
        validate. Each child is an ``XYs2dWrapperType`` (``:2204``): a wrapper
        element carrying **no attributes**, with the primary ``XYs2d`` inside
        it. Hence ``nested=False`` on the inner call, the same as §18.4's:
        ``xData_XYs2d_primary`` (``:2195``) makes ``axes`` a required first
        child, so the function writes its own.

        **``a`` is emitted only when present, and that is a measurement rather
        than caution.** The census puts it at **0 of 3 730** across the
        distribution, so writing an empty ``<a>`` on every node would add a
        node no evaluation has ever carried to 3 730 places.

        ``f`` and ``r`` are required, so a node missing either is invalid and
        not partial — the same judgement :meth:`uncorrelated` makes about its
        two halves and :meth:`_distributionAE` about its one child.
        """
        if not form.isComplete:
            self.report.unsupportedNode(
                f"{where}: a <KalbachMann> without both <f> and <r>; "
                f"gnds.xsd:1808-1809 requires them, so the node is not written "
                f"at all"
            )
            return
        element = ET.SubElement(parent, "KalbachMann")
        _set(element, label=label, productFrame=str(form.productFrame))
        for name in ("f", "r", "a"):
            function = getattr(form, name)
            if function is None:
                continue
            written = _function(ET.SubElement(element, name), function, self.report,
                                where, splitSteps=False)
            if name != "f" and written is not None and \
                    written.attrib.get("interpolationQualifier") == "unitbase":
                # FUDGE's spelling for r and a (primitives.KALBACH_UNSCALED).
                written.attrib["interpolationQualifier"] = "unitbase-unscaled"

    @writes("distributionForm", "energyAngularMC")
    def energyAngularMC(self, parent: ET.Element, form, label: str,
                        where: str) -> None:
        """§18's Monte Carlo ``energyAngularMC``: P(E′|E) then P(mu|E,E′).

        ``EnergyAngularMCType`` is a sequence of both, ``<energy>`` (an
        ``XYs2d`` of ``xs_pdf_cdf1d``) and ``<energyAngular>`` (an ``XYs3d``),
        FUDGE's ``energyAngularMC.py`` spelling. Both or neither, as for
        ``uncorrelated``.
        """
        if not form.isComplete:
            self.report.unsupportedNode(
                f"{where}: an <energyAngularMC> with one half; the schema "
                f"requires both, so neither is written")
            return
        element = ET.SubElement(parent, "energyAngularMC")
        _set(element, label=label, productFrame=str(form.productFrame))
        _function(ET.SubElement(element, "energy"), form.energy, self.report, where)
        _function(ET.SubElement(element, "energyAngular"), form.energyAngular,
                  self.report, where)

    @writes("distributionForm", "uncorrelated")
    @writes("uncorrelatedAngularForm", "isotropic2d")
    def uncorrelated(self, parent: ET.Element, form, label: str,
                     where: str) -> None:
        """§18.3, and **both halves or neither**.

        ``DistributionUncorrelatedType`` (``gnds.xsd:1676-1682``) is an
        ``xs:sequence`` of ``<angular>`` and ``<energy>``, so a node with one
        of them is not a partial statement — it is an invalid one. When kika
        read only one half, the honest output is the same empty
        ``<distribution/>`` an unread law gets: it fails validation and says so,
        instead of shipping a node whose missing child a reader would have to
        guess at.
        """
        if not form.isComplete:
            missing = "angular" if form.angular is None else "energy"
            self.report.unsupportedNode(
                f"{where}: an <uncorrelated> whose <{missing}> form kika could "
                f"not read; gnds.xsd:1677-1680 requires both children, so the "
                f"half that was read is not written either"
            )
            return
        element = ET.SubElement(parent, "uncorrelated")
        _set(element, label=label, productFrame=str(form.productFrame))
        angular = ET.SubElement(element, "angular")
        if isinstance(form.angular, Isotropic2d):
            ET.SubElement(angular, "isotropic2d")
        else:
            _function(angular, form.angular, self.report, where)
        self._uncorrelatedEnergy(element, form.energy, where)

    @writes("uncorrelatedEnergyForm", "discreteGamma", "primaryGamma",
            "NBodyPhaseSpace", "evaporation", "generalEvaporation",
            "simpleMaxwellianFission", "Watt", "MadlandNix",
            "weightedFunctionals")
    def _uncorrelatedEnergy(self, parent: ET.Element, form,
                            where: str) -> None:
        """``uncorrelated/energy``: the four non-functional forms, by hand.

        None of the three gamma/phase-space nodes is a functional — no
        ``function1ds``, no interpolation — so they do not go through
        :func:`_function`, and their ``<axes>`` is a *required* child rather
        than the inheritable one §5.1.1 lets a nested functional drop.
        """
        element = ET.SubElement(parent, "energy")
        if isinstance(form, PrimaryGamma):
            gamma = ET.SubElement(element, "primaryGamma")
            _set(gamma, value=_number(form.value),
                 domainMin=_number(form.domainMin),
                 domainMax=_number(form.domainMax),
                 finalState=form.finalState)
            self._gammaAxes(gamma, form.axes, where, "primaryGamma")
            return
        if isinstance(form, DiscreteGamma):
            gamma = ET.SubElement(element, "discreteGamma")
            _set(gamma, value=_number(form.value),
                 domainMin=_number(form.domainMin),
                 domainMax=_number(form.domainMax))
            self._gammaAxes(gamma, form.axes, where, "discreteGamma")
            return
        if isinstance(form, NBodyPhaseSpace):
            phaseSpace = ET.SubElement(element, "NBodyPhaseSpace")
            _set(phaseSpace, numberOfProducts=str(form.numberOfProducts))
            if form.mass is not None:
                _set(ET.SubElement(phaseSpace, "mass"),
                     value=_number(form.mass.value), unit=form.mass.unit)
            return
        if isinstance(form, tuple(_SPECTRUM_TAGS)):
            self._analyticSpectrum(element, form, where)
            return
        _function(element, form, self.report, where)

    def _analyticSpectrum(self, parent: ET.Element, form, where: str) -> None:
        """§18.3's parametrised spectra, ``gnds.xsd:1714-1770``.

        Each is an ``xs:sequence``: the ``U`` (or ``EFL``/``EFH``) as a
        ``PhysicalQuantity``, then each parameter wrapped in its own element
        around one function -- the wrapper the model drops, put back. Watt's
        ``a``/``b`` and Madland-Nix's ``T_M`` hold one ``XYs1d``, so one held as
        a ``regions1d`` of several regions is written and reported.
        """
        tag = _SPECTRUM_TAGS[type(form)]
        element = ET.SubElement(parent, tag)
        here = f"{where} {tag}"
        if isinstance(form, WeightedFunctionals):
            for index, term in enumerate(form.weighted):
                weighted = ET.SubElement(element, "weighted")
                _set(weighted, index=str(index))
                if term.weight is not None:
                    _function(weighted, term.weight, self.report, here)
                functional = term.functional
                if isinstance(functional, tuple(_SPECTRUM_TAGS)):
                    self._analyticSpectrum(weighted, functional, here)
                elif functional is not None:
                    _function(weighted, functional, self.report, here)
            return
        if isinstance(form, MadlandNix):
            for name in ("EFL", "EFH"):
                quantity = getattr(form, name)
                if quantity is not None:
                    _set(ET.SubElement(element, name),
                         value=_number(quantity.value), unit=quantity.unit or "eV")
        elif form.U is not None:
            _set(ET.SubElement(element, "U"),
                 value=_number(form.U.value), unit=form.U.unit or "eV")
        for name in _SPECTRUM_PARAMETERS[type(form)]:
            table = getattr(form, name)
            wrapper = ET.SubElement(element, name)
            if table is None:
                self.report.lost(f"{here}: no {name}, so <{name}> is empty")
                continue
            if (name in _ONE_XYS1D_PARAMETERS and isinstance(table, Regions1d)
                    and len(table.function1ds) > 1):
                self.report.unsupportedNode(
                    f"{here}: {name} has {len(table.function1ds)} interpolation "
                    f"regions and XYs1dWrapperType holds one XYs1d; written as a "
                    f"regions1d the schema rejects"
                )
            _function(wrapper, table, self.report, here)

    def _gammaAxes(self, parent: ET.Element, axes, where: str,
                   tag: str) -> None:
        """``<axes>`` is a *required* child of both gamma nodes.

        Unlike a nested functional's, which §5.1.1 lets it inherit and
        the schema then forbids it from repeating, this one has nothing
        to inherit from: the gamma sits inside ``<energy>``, which is a
        wrapper and not a container. Absent, it is a validation error,
        so it is reported rather than quietly skipped.
        """
        if axes is None:
            self.report.lost(
                f"{where}: a <{tag}> with no axes; gnds.xsd:1777/1786 "
                f"require the child, so the node written is invalid"
            )
            return
        _axes(parent, axes)

    @writes("angularTwoBodyForm", "isotropic2d", "recoil")
    def angularTwoBody(self, parent: ET.Element, form, label: str,
                       where: str) -> None:
        element = ET.SubElement(parent, "angularTwoBody")
        _set(element, label=label, productFrame=str(form.productFrame))
        if form.isRecoil:
            _set(ET.SubElement(element, "recoil"), href=form.recoilHref)
            return
        if isinstance(form.angular, Isotropic2d):
            ET.SubElement(element, "isotropic2d")
            return
        if form.angular is not None:
            _function(element, form.angular, self.report, where)

    # -- sums --------------------------------------------------------------

    def sums(self, root: ET.Element) -> None:
        crossSectionSums = [s for s in self.suite.sums]
        multiplicitySums = list(self.suite.sums.multiplicitySums)
        if not crossSectionSums and not multiplicitySums:
            return
        container = ET.SubElement(root, "sums")
        if crossSectionSums:
            element = ET.SubElement(container, "crossSectionSums")
            for entry in crossSectionSums:
                self.crossSectionSum(element, entry)
        if multiplicitySums:
            element = ET.SubElement(container, "multiplicitySums")
            for entry in multiplicitySums:
                self.multiplicitySum(element, entry)

    def crossSectionSum(self, parent: ET.Element, entry) -> None:
        element = ET.SubElement(parent, "crossSectionSum")
        _set(element, label=entry.label,
             ENDF_MT=None if entry.ENDF_MT is None else str(entry.ENDF_MT))
        summands = ET.SubElement(element, "summands")
        if isinstance(entry, CrossSectionSum):
            for add in entry.summands:
                _set(ET.SubElement(summands, "add"), href=add.href)
        else:
            # A `Sums` filled by the ENDF adapter holds plain `Reaction`s: ENDF
            # states MT1 and MT4 as ordinary sections and says nowhere what they
            # sum. An empty `<summands/>` is what that is, and it is reported
            # rather than filled with a guess at the partials.
            self.report.lost(
                f"crossSectionSum {entry.label!r} has no summands: it came from "
                f"a format that states the total without saying what it is the "
                f"total of, and kika does not infer the list"
            )
        self.Q(element, entry.outputChannel.Q, f"sum {entry.label!r}")
        self.crossSection(element, entry.crossSection, f"sum {entry.label!r}", entry.ENDF_MT,
                          f"/reactionSuite/sums/crossSectionSums/crossSectionSum[@label='{entry.label}']")

    def multiplicitySum(self, parent: ET.Element, entry) -> None:
        from kika.nuclear_data.model.endf_conversion import reactionHref

        element = ET.SubElement(parent, "multiplicitySum")
        _set(element, label=entry.label,
             ENDF_MT=None if entry.ENDF_MT is None else str(entry.ENDF_MT))
        summands = ET.SubElement(element, "summands")
        for add in entry.summands:
            _set(ET.SubElement(summands, "add"), href=add.href)
        if not len(summands) and entry.ENDF_MT == 455:
            # MF1/455 with no split: FUDGE links its one unspecified family.
            for reaction in self.suite.reactions:
                data = reaction.outputChannel.fissionFragmentData
                for family in getattr(data, "delayedNeutrons", None) or ():
                    _set(ET.SubElement(summands, "add"), href=(
                        f"{reactionHref(reaction)}/outputChannel/fissionFragmentData/"
                        f"delayedNeutrons/delayedNeutron[@label='{family.label}']"
                        f"/product/multiplicity"))
        self.multiplicity(element, entry.multiplicity,
                          f"multiplicitySum {entry.label!r}")

    # -- resonances --------------------------------------------------------

    def resonances(self, root: ET.Element) -> None:
        from .encode_resonances import writeResonances

        hrefs = {}
        for reaction in self.suite.reactions:
            mt = getattr(reaction, "ENDF_MT", None)
            if mt is not None and mt not in hrefs:
                hrefs[mt] = f"/reactionSuite/reactions/reaction[@label='{reaction.label}']"
        # MT18 is a sum when the fission chances are tabulated, and the URR's fission width is its
        for entry in self.suite.sums:
            mt = getattr(entry, "ENDF_MT", None)
            if mt is not None and mt not in hrefs and hasattr(entry, "crossSection"):
                hrefs[mt] = f"/reactionSuite/sums/crossSectionSums/crossSectionSum[@label='{entry.label}']"
        writeResonances(root, self.suite.resonances, self.report, self.domain, hrefs)

    # -- the declaration ---------------------------------------------------

    incompleteProducts: List[str]
    _warnedAboutDomain: bool

    def declareWhatIsMissing(self) -> None:
        if not self.incompleteProducts:
            return
        self.report.unsupportedNode(
            f"{len(self.incompleteProducts)} products were written with an "
            f"empty <distribution/> because kika does not read their §18 law. "
            f"**This file does not validate against the GNDS schema, and that is "
            f"deliberate**: writing an <unspecified/> in their place would make "
            f"it valid by asserting, on the evaluator's behalf, that no "
            f"distribution was given. The first few are "
            f"{self.incompleteProducts[:3]}"
        )


def writeReactionSuite(suite, format: Optional[str] = None,
                       report: Optional[ConversionReport] = None, *,
                       resonance_extensions: bool = False, tapeData=None
                       ) -> Tuple[ET.ElementTree, ConversionReport]:
    """§14.1.1 ``reactionSuite`` → an ``ElementTree``, plus what was not written.

    Read the report. It is the only thing that distinguishes a file kika wrote
    completely from one it wrote with holes, and the holes are invisible in the
    XML — an empty ``<distribution/>`` looks like a formatting accident.

    ``resonance_extensions=True`` preserves complex KPS, tabulated LBK and
    the URR's cross-section INT in a versioned KIKA institution under
    applicationData. This requires a KIKA-
    aware consumer and reports that requirement; it is not standard §19 data.
    ``tapeData`` (an ``EndfTapeData``) goes in the same institution; without it the
    suite's own, when it was read from a GNDS file kika wrote, is written again.
    """
    report = report if report is not None else ConversionReport()
    from kika.nuclear_data.model.endf_conversion import EndfTapeData
    tape = tapeData if tapeData is not None else EndfTapeData.of(suite)
    saved=[]
    if resonance_extensions:
        from .resonance_extensions import extract
        suite,saved=extract(suite)
    from . import processed

    from . import fission_chances, fission_production, gas_production
    fission = fission_chances.lower(suite)
    gas = gas_production.lower(suite)
    fissionProduction = fission_production.lower(suite)
    try:
        lowered = processed.lower(suite)
    except BaseException:
        fission_production.restore(fissionProduction, suite)
        gas_production.restore(gas, suite)
        fission_chances.restore(fission, suite)
        raise
    from .encode_resonances import AWRI_KEPT, KINEMATICS_KEPT
    KINEMATICS_KEPT[id(report)] = _keptKinematics(suite, tape)
    AWRI_KEPT[id(report)] = _keptAwri(tape)
    try:
        writer = _SuiteWriter(suite, report)
        writer.incompleteProducts = []
        writer._warnedAboutDomain = False
        root = writer.write(chooseFormat(suite, format))
    finally:
        processed.restore(lowered, suite)
        fission_production.restore(fissionProduction, suite)
        gas_production.restore(gas, suite)
        fission_chances.restore(fission, suite)
        KINEMATICS_KEPT.pop(id(report), None)
        AWRI_KEPT.pop(id(report), None)
    processed.write(root, lowered, report, _function)
    if saved or tape:
        from .resonance_extensions import write
        write(root,saved,report,tape)
    from .endf_conversion import writeConversionFlags
    writeConversionFlags(root, suite, writer.conversionFlags)
    dropped = _EDGE_POINTS_DROPPED.pop(id(report), 0)
    if dropped:
        report.approximated(
            f"{dropped} table point(s) at a step on the edge of their domain were "
            f"dropped, as FUDGE does: GNDS holds no point beyond the domain, and "
            f"the function on the domain is unchanged", routine=True)
    return ET.ElementTree(root), report


def _keptAwri(tape) -> set:
    """The l-block AWRIs the tape data's MF2 entry states."""
    kept = set()
    for fields in (tape.nodes.values() if tape else ()):
        entry = (fields.get("headerFields") or {}).get("mf2Tape") or {}
        for rangeEntry in (entry.get("ranges") or {}).values():
            kept.update(float(v) for v in (rangeEntry.get("awri") or {}).values())
    return kept


def _keptKinematics(suite, tape) -> set:
    if not tape or not tape.kinematics or suite.resonances is None:
        return set()
    return {id(reaction) for index, region in enumerate(suite.resonances.resolved)
            for reaction in getattr(region.formalism, "resonanceReactions", None) or ()
            if f"{index}/{reaction.label}" in tape.kinematics}


# ---------------------------------------------------------------------------
# covarianceSuite
# ---------------------------------------------------------------------------

def writeCovarianceSuite(covarianceSuite, format: str,
                         report: Optional[ConversionReport] = None
                         ) -> Tuple[ET.ElementTree, ConversionReport]:
    """§25.1.1 ``covarianceSuite`` → its own document.

    Matrices are written **uncompressed and lower-triangular** where they are
    symmetric, which is the storage FUDGE uses for the majority of them and the
    one whose semantics need no reconstruction. ``compression="flattened"`` and
    ``"diagonal"`` are read (33 and 1 875 arrays in the library) and not written:
    a writer that chose a compression would have to decide when a matrix is
    "sparse enough", and getting that wrong costs file size and nothing else,
    while getting the *encoding* wrong costs correctness.

    §25.3's ``parameterCovariances`` are written too, and the container is a
    **sequence**: all the ``parameterCovariance`` nodes, then all the
    ``averageParameterCovariance`` ones, whatever order the model list had.
    """
    report = report if report is not None else ConversionReport()
    root = ET.Element("covarianceSuite")
    _set(root,
         projectile=covarianceSuite.projectile,
         target=covarianceSuite.target,
         evaluation=covarianceSuite.evaluation,
         interaction=covarianceSuite.interaction or "nuclear",
         format=format)

    if covarianceSuite.externalFiles:
        container = ET.SubElement(root, "externalFiles")
        for entry in covarianceSuite.externalFiles:
            _set(ET.SubElement(container, "externalFile"),
                 label=entry.label, path=entry.path,
                 checksum=entry.checksum, algorithm=entry.algorithm)

    # §25.1.1's sequence: externalFiles, then styles, then the sections. The
    # styles element is mandatory, and a suite decoded from ENDF has none — so
    # one is synthesised from the evaluation name rather than the element being
    # omitted, and the report says which happened.
    if covarianceSuite.styles is not None and len(covarianceSuite.styles):
        writeStyles(root, covarianceSuite.styles, _number, targetInfo=False)
    else:
        from kika.nuclear_data.model import (Evaluated, PhysicalQuantity,
                                             RangeQuantity, Styles)

        synthetic = Styles()
        synthetic.add(Evaluated(
            label="eval", library=covarianceSuite.evaluation or "unknown",
            version="", date="1970-01-01",
            temperature=PhysicalQuantity(value=0.0, unit="K"),
            projectileEnergyDomain=RangeQuantity(min=1e-5, max=2e7, unit="eV"),
        ))
        writeStyles(root, synthetic, _number, targetInfo=False)
        report.approximated(
            "the covarianceSuite carried no styles and §25.1.1 requires one, so "
            "an `evaluated` style was synthesised: label 'eval', temperature "
            "0 K, domain 1e-5 to 20 MeV and a placeholder date. **Nothing in "
            "the source said any of that** — it is the minimum the schema "
            "accepts, and a reader of the written file cannot tell it from a "
            "style the evaluator wrote"
        )

    if covarianceSuite.covarianceSections:
        container = ET.SubElement(root, "covarianceSections")
        for section in covarianceSuite.covarianceSections:
            _covarianceSection(container, section, report)
    if covarianceSuite.parameterCovariances:
        _parameterCovariances(root, covarianceSuite.parameterCovariances,
                              report)
    _qualifyReactionSuiteLinks(root, covarianceSuite.externalFiles)
    unlabelled = _UNLABELLED_FORMS.pop(id(report), 0)
    if unlabelled:
        report.approximated(
            f"{unlabelled} covariance form(s) carried no label and §25 requires one "
            f"on all four covariance forms, so they are written as "
            f"{SYNTHESISED_STYLE_LABEL!r}, the style label synthesised for a suite "
            f"that has no styles. The source said nothing about which style they "
            f"belong to")
    return ET.ElementTree(root), report


#: The ``externalFile`` label a covarianceSuite gives its reactionSuite.
REACTIONS_LABEL = "reactions"


def _qualifyReactionSuiteLinks(root: ET.Element, externalFiles) -> None:
    """Point every ``/reactionSuite`` href at the reactionSuite's file (§25.1.1)."""
    # The model's hrefs resolve in the in-memory reactionSuite; once written, that
    # suite is another document and only `$reactions#` reaches it.
    if REACTIONS_LABEL not in {entry.label for entry in externalFiles or ()}:
        return
    for element in root.iter():
        href = element.attrib.get("href")
        if href and href.startswith("/reactionSuite"):
            element.attrib["href"] = f"${REACTIONS_LABEL}#{href}"


def _statesNoInterval(form) -> bool:
    """Whether *form* is a matrix over a single energy (Ni-59 JEFF-4.0 MT17's LB=8)."""
    if isinstance(form, Mixed):
        return all(_statesNoInterval(component) for component in form.components)
    matrix = getattr(form, "matrix", None)
    matrix = getattr(matrix, "matrix", matrix)
    return matrix is not None and np.size(matrix) == 0


def _covarianceSection(parent: ET.Element, section, report) -> None:
    if _statesNoInterval(section.form):
        report.lost(f"section {section.label!r} covers no energy interval; it is not written")
        return
    element = ET.SubElement(parent, "covarianceSection")
    _set(element, label=section.label, crossTerm=_boolean(section.crossTerm))
    _dataLink(element, "rowData", section.rowData)
    _dataLink(element, "columnData", section.columnData)
    _covarianceForm(element, section.form, report, f"section {section.label!r}")


def _mfmt(link) -> Optional[str]:
    """``ENDF_MFMT`` in **the spelling §25.2.3 defines**, whatever the model holds.

    p. 363 defines it as a comma-separated pair, and all 270 covariance files in
    ENDF/B-VIII.1-GNDS agree — ``"33,2"``. kika's *ENDF* adapter writes
    ``"33/2"``, and nine parse sites across ``kika/cov`` and ``kika/sampling``
    split on that slash, two of them in the deployed thesis pipeline. So the
    divergence is not fixed at the source, where it would move a number the
    thesis depends on; it is fixed **here**, at the one place that hands the
    string to somebody else's tool. A GNDS file kika writes says ``33,2``
    whichever reader filled the model.

    ``DataLink.ENDF_MF``/``ENDF_MT`` already read both spellings, which is why
    this is a re-render and not a string substitution: a value that parses as
    neither is passed through untouched rather than mangled.
    """
    if link.ENDF_MF is not None and link.ENDF_MT is not None:
        return f"{link.ENDF_MF},{link.ENDF_MT}"
    return link.ENDF_MFMT


def _dataLink(parent: ET.Element, tag: str, link) -> None:
    if link is None:
        return
    element = ET.SubElement(parent, tag)
    _set(element, href=link.href, ENDF_MFMT=_mfmt(link),
         dimension=None if link.dimension is None else str(link.dimension))
    if len(link.slices):
        container = ET.SubElement(element, "slices")
        for entry in link.slices:
            _set(ET.SubElement(container, "slice"),
                 dimension=str(entry.dimension),
                 domainValue=(None if entry.domainValue is None
                              else _number(entry.domainValue)),
                 domainMin=(None if entry.domainMin is None
                            else _number(entry.domainMin)),
                 domainMax=(None if entry.domainMax is None
                            else _number(entry.domainMax)),
                 domainUnit=entry.domainUnit or None)


#: The style label ``writeCovarianceSuite`` synthesises for a suite that has
#: none. It is also what :func:`_formLabel` falls back to, and the two are the
#: same constant on purpose rather than by coincidence: the suites that arrive
#: without styles are exactly the suites whose forms arrive without labels —
#: both are things ENDF has no concept of — so the label the fallback invents is
#: always the label of a style the same call has just written.
SYNTHESISED_STYLE_LABEL = "eval"


#: Covariance forms :func:`_formLabel` labelled, per report, declared once per file.
_UNLABELLED_FORMS = {}


def _formLabel(form, report, where: str) -> str:
    """``label`` for a §25 form, and **all four of them require one.**

    ``covariances.xsd`` marks it ``use="required"`` on ``covarianceMatrix``
    (:118), ``shortRangeSelfScalingVariance`` (:126), ``mixed`` (:135) and
    ``sum`` (:143), and the ENDF adapter sets it on none of them —
    ``covariances.py:113`` builds every gridded matrix without one, because in
    ENDF a covariance belongs to a file and a section, not to a *style*. So a
    covariance sibling written from a tape was invalid once per matrix, which is
    what ``test_the_endf_decoded_covariance_sibling_is_pinned`` measures.

    The value is not invented out of nothing: in GNDS a form's label names the
    style it belongs to, and the only suites reaching this branch are the ones
    ``writeCovarianceSuite`` has just given a synthesised ``evaluated`` style
    called :data:`SYNTHESISED_STYLE_LABEL`. It is still reported — the source
    said nothing about which style any of this belongs to, and a reader of the
    written file cannot tell the synthesis from an evaluator's choice.
    """
    label = getattr(form, "label", None)
    if label is not None:
        return label
    _UNLABELLED_FORMS[id(report)] = _UNLABELLED_FORMS.get(id(report), 0) + 1
    return SYNTHESISED_STYLE_LABEL


@writes("covarianceForm", "covarianceMatrix", "mixed", "sum",
        "shortRangeSelfScalingVariance")
def _covarianceForm(parent: ET.Element, form, report, where: str) -> None:
    if form is None:
        report.lost(f"{where} has no covariance form and is written empty")
        return
    if isinstance(form, CovarianceMatrix):
        _covarianceMatrix(parent, "covarianceMatrix", form, report, where)
    elif isinstance(form, ShortRangeSelfScalingVariance):
        # The one form that is not itself a matrix: the model nests the gridded
        # data as `.matrix`, deliberately, so that nothing can add a short-range
        # term to its siblings by taking it for a CovarianceMatrix. So the
        # writer has to unwrap it again — passing the outer object here asked it
        # for an `isRelative` it has never had.
        if form.matrix is None:
            report.lost(
                f"{where} holds a shortRangeSelfScalingVariance with no matrix, "
                f"and it is written as nothing at all"
            )
            return
        element = _covarianceMatrix(parent, "shortRangeSelfScalingVariance",
                                    form.matrix, report, where)
        if element is not None:
            # Its own label overwrites the wrapped matrix's, which is the right
            # way round: `covariances.xsd:126` requires the attribute on *this*
            # element, and the matrix inside it is not a node of its own here.
            _set(element, label=_formLabel(form, report, where),
                 dependenceOnProcessedGroupWidth=
                 form.dependenceOnProcessedGroupWidth)
    elif isinstance(form, Mixed):
        element = ET.SubElement(parent, "mixed")
        _set(element, label=_formLabel(form, report, where))
        for component in form.components:
            if _statesNoInterval(component):
                report.lost(f"{where}: a {type(component).__name__} over the single energy the "
                            f"evaluation gives covers no interval; it is not written")
                continue
            _covarianceForm(element, component, report, where)
    elif isinstance(form, Sum):
        element = ET.SubElement(parent, "sum")
        _set(element, label=_formLabel(form, report, where),
             domainMin=None if form.domainMin is None else _number(form.domainMin),
             domainMax=None if form.domainMax is None else _number(form.domainMax),
             domainUnit=form.domainUnit or None)
        for summand in form.summands:
            _set(ET.SubElement(element, "summand"), href=summand.href,
                 ENDF_MFMT=summand.ENDF_MFMT,
                 coefficient=_number(summand.coefficient))
    else:
        report.unsupportedNode(
            f"{where}: kika's writer has no serialisation for a "
            f"{type(form).__name__} covariance form"
        )


def _covarianceMatrix(parent: ET.Element, tag: str, form, report,
                      where: str) -> Optional[ET.Element]:
    from .covariance_frames import gndsFrame

    element = ET.SubElement(parent, tag)
    _set(element, label=_formLabel(form, report, where),
         type="relative" if form.isRelative else "absolute",
         productFrame=gndsFrame(form.productFrame))
    gridded = ET.SubElement(element, "gridded2d")
    axes = ET.SubElement(gridded, "axes")
    # §25.2.2: 2 is the row grid, 1 the column grid, 0 the matrix. Every
    # `grid` precedes every `axis` (xData.xsd GridAxesType), as NNDC writes them.
    bare = []
    for index, values, label in ((2, form.rowGrid, "row_energy_bounds"),
                                 (1, form.columnGrid, "column_energy_bounds")):
        if values is None:
            bare.append((index, label))
            continue
        grid = ET.SubElement(axes, "grid")
        _set(grid, index=str(index), label=label, unit="eV", style="boundaries")
        _values(grid, values)
    for index, label in bare:
        _set(ET.SubElement(axes, "axis"), index=str(index), label=label, unit="eV")
    _set(ET.SubElement(axes, "axis"), index="0", label="matrix_elements", unit="")

    _array(gridded, form.matrix)
    return element


def _array(parent: ET.Element, matrix) -> ET.Element:
    """§25's ``array``, on its own — uncompressed, lower-triangular if symmetric.

    Its own function because §25.3.2's ``parameterCovarianceMatrix`` holds an
    ``array`` **directly** (``covariances.xsd:170-186``), where §25.2.2's
    ``covarianceMatrix`` wraps one in a ``gridded2d``. Writing the parameter
    matrix by calling :func:`_covarianceMatrix` and ignoring the grids would
    emit that ``gridded2d`` and its ``axes`` as well, and the schema admits
    neither there — the same shape of defect as an ``<isotropic2d>`` written straight under
    ``<distribution>``, a node written into a file
    that no reader of the standard takes back. A parameter covariance has no
    grid to put in an ``axes`` either: row 47 is *a neutron width*, and what
    says so is the ``parameterLink`` list, not an energy boundary.
    """
    matrix = np.asarray(matrix)
    array = ET.SubElement(parent, "array")
    array.attrib["shape"] = f"{matrix.shape[0]},{matrix.shape[1]}"
    symmetric = (matrix.shape[0] == matrix.shape[1]
                 and np.array_equal(matrix, matrix.T))
    if symmetric:
        array.attrib["symmetry"] = "lower"
        _values(array, np.concatenate(
            [matrix[i, :i + 1] for i in range(matrix.shape[0])]
        ))
    else:
        _values(array, matrix)
    return array


# ---------------------------------------------------------------------------
# §25.3 parameter covariances
# ---------------------------------------------------------------------------

@writes("parameterCovarianceForm", "parameterCovariance",
        "averageParameterCovariance")
def _parameterCovariances(parent: ET.Element, covariances, report) -> None:
    """§25.3's container — and it is an ``xs:sequence``, not a bag.

    ``covariances.xsd:27-34`` gives ``<parameterCovariances>`` a sequence of two
    unbounded refs: **every** ``parameterCovariance`` first, then every
    ``averageParameterCovariance``. The model keeps both kinds in one list in
    the order the file had them, which for Tm-171 happens to be that order
    already — so writing them as they come would validate on the one fixture
    that has both and fail on a file that interleaved them. The two passes below
    are what makes that not depend on the input.

    The container is dropped again when nothing could be written into it. An
    empty ``<parameterCovariances/>`` is schema-valid, and that is the problem:
    it says the evaluation has no parameter covariances, which is a different
    statement from "kika could not write the ones it read".
    """
    container = ET.SubElement(parent, "parameterCovariances")
    for covariance in covariances:
        if isinstance(covariance, ParameterCovariance):
            _parameterCovariance(container, covariance, report)
    for covariance in covariances:
        if isinstance(covariance, AverageParameterCovariance):
            _averageParameterCovariance(container, covariance, report)
    for covariance in covariances:
        if not isinstance(covariance, (ParameterCovariance,
                                       AverageParameterCovariance)):
            report.unsupportedNode(
                f"parameterCovariances holds a "
                f"{type(covariance).__name__}, which is neither of §25.3's two "
                f"nodes and is not written"
            )
    if len(container) == 0:
        parent.remove(container)


def _parameterCovariance(parent: ET.Element, covariance, report) -> None:
    """§25.3.1. ``rowData`` then the matrix — and **no ``columnData``**.

    The model carries a ``columnData`` and an ``isCrossTerm`` built off it, the
    reader fills it if a file has one, and ``covariances.xsd:160-168`` does not
    admit it: a ``parameterCovariance`` is ``rowData`` plus
    ``parameterCovarianceMatrix``, full stop. So a cross-term parameter
    covariance is a thing the model can hold and this format cannot say, and the
    honest write is to report the link rather than emit an attribute that makes
    the file invalid. ``averageParameterCovariance``, three functions down, is
    the one of the two that *does* take a ``columnData``.
    """
    where = f"parameterCovariance {covariance.label!r}"
    form = covariance.form
    if form is None:
        report.lost(
            f"{where} holds no parameterCovarianceMatrix, which §25.3.1 makes "
            f"mandatory, so the whole covariance is left out of the file"
        )
        return
    if not getattr(form, "parameters", None):
        # `_readParameterCovarianceMatrix` drops the links, deliberately, when
        # they do not account for every row -- and `<parameters>` needs at least
        # one `parameterLink` to be a valid element. A matrix written with its
        # rows unnamed would be a block of numbers with no statement anywhere of
        # what row 47 is, which is the very thing the reader refused to assert.
        report.lost(
            f"{where} has a matrix and no parameterLinks, so nothing in the "
            f"file could say what its rows are; §25.3.2 requires at least one "
            f"link and the covariance is left out rather than written unnamed"
        )
        return

    element = ET.SubElement(parent, "parameterCovariance")
    _set(element, label=covariance.label)
    if covariance.rowData is None:
        report.lost(
            f"{where} has no rowData and §25.3.1 requires one; the covariance "
            f"is written without it and **the file does not validate**"
        )
    _dataLink(element, "rowData", covariance.rowData)
    if covariance.columnData is not None:
        report.lost(
            f"{where} is a cross term -- its columnData points at "
            f"{covariance.columnData.href!r} -- and §25.3.1 has nowhere to put "
            f"that. The matrix is written; the file no longer says the two "
            f"axes are about different parameters"
        )
    _parameterCovarianceMatrix(element, form, report, where)


def _parameterCovarianceMatrix(parent: ET.Element, form, report,
                               where: str) -> ET.Element:
    """§25.3.2. The links, then the bare array.

    **``matrixStartIndex`` is written exactly as the model holds it.**
    ``covariances/covariances.py:_readParameterCovarianceMatrix`` documents why
    it is already zero-based — Si-32's ``scatteringRadius`` at 0 and its 18
    ``resonanceParameters`` at 1 fill a 19x19 matrix only if row 1 is the
    second row — and the reader records the number unchanged. Adding one here
    to "convert back to one-based" would move every link by a row and no test
    of counts would notice, because the counts would still sum to the order.
    """
    element = ET.SubElement(parent, "parameterCovarianceMatrix")
    # §25.3.2 requires `label` exactly as §25.2.2 does, and
    # `kika/endf/model_adapter/parameter_covariances.py` sets it exactly as
    # rarely -- never. Same hole, same fallback, one function.
    _set(element, label=_formLabel(form, report, where),
         type="relative" if form.isRelative else "absolute")

    container = ET.SubElement(element, "parameters")
    named = 0
    for link in form.parameters:
        _set(ET.SubElement(container, "parameterLink"),
             label=link.label, href=link.href,
             nParameters=str(link.nParameters),
             matrixStartIndex=str(link.matrixStartIndex))
        named += len(link.parameterNames)
    if named:
        # `ParameterLink.parameterNames` is what makes `rowLabels()` able to say
        # "the neutron width of resonance 12" rather than "row 47", and it comes
        # from ENDF's MF32 slot order. §25.3.2's `parameterLink` has label, href,
        # nParameters and matrixStartIndex and nothing else, so the names go
        # nowhere: a GNDS reader recovers them by following the href into the
        # reactionSuite's resonance table, which is where GNDS keeps them.
        report.lost(
            f"{where}: {named} parameter names are dropped -- §25.3.2's "
            f"parameterLink has no attribute for them, and a reader of the "
            f"written file gets them by following the href into the "
            f"reactionSuite instead"
        )

    _array(element, form.matrix)
    return element


def _averageParameterCovariance(parent: ET.Element, covariance, report) -> None:
    """§25.3. A URR average parameter — an ordinary gridded matrix about it.

    The one of §25.3's two nodes whose form is a §25.2.2 ``covarianceMatrix``,
    ``gridded2d`` and all: its rows are energy bins of one unresolved-region
    average, not individual resonance parameters. So this reuses
    :func:`_covarianceMatrix` where :func:`_parameterCovariance` must not.

    Only the GNDS reader ever builds one — ``parameter_covariances.py:449-454``
    turns ENDF's LRU=2 into a relative :class:`ParameterCovariance` instead — so
    Tm-171's ten are the only witnesses there are.
    """
    where = f"averageParameterCovariance {covariance.label!r}"
    form = covariance.form
    if form is None:
        report.lost(
            f"{where} holds no covarianceMatrix, which §25.3 makes mandatory, "
            f"so the whole covariance is left out of the file"
        )
        return
    if not isinstance(form, CovarianceMatrix):
        report.unsupportedNode(
            f"{where} holds a {type(form).__name__}; §25.3 admits only a "
            f"covarianceMatrix there, and the covariance is not written"
        )
        return

    element = ET.SubElement(parent, "averageParameterCovariance")
    _set(element, label=covariance.label,
         crossTerm=_boolean(covariance.crossTerm))
    if covariance.rowData is None:
        report.lost(
            f"{where} has no rowData and §25.3 requires one; the covariance is "
            f"written without it and **the file does not validate**"
        )
    _dataLink(element, "rowData", covariance.rowData)
    _dataLink(element, "columnData", covariance.columnData)
    _covarianceMatrix(element, "covarianceMatrix", form, report, where)


# ---------------------------------------------------------------------------
# serialisation
# ---------------------------------------------------------------------------

def serialise(tree: ET.ElementTree) -> bytes:
    """One tree → the bytes of a file, indented the way the library indents."""
    ET.indent(tree, space="  ")
    from io import StringIO

    # What tree.write(encoding="UTF-8") gives, without its TextIOWrapper encoding each of a
    # file's million fragments on its own.
    buffer = StringIO()
    tree.write(buffer, encoding="unicode")
    return ("<?xml version='1.0' encoding='UTF-8'?>\n" + buffer.getvalue()).encode(
        "utf-8", "xmlcharrefreplace")


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()
