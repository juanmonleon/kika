"""MF31, MF33, MF34, MF35 → :class:`~kika.nuclear_data.model.covariances.CovarianceSuite`.

**The mapping that matters, and the one this module exists to get right.**
§25.2.5-6 give a ``rowData``/``columnData`` an optional ``slices``, and a slice
takes a ``dimension`` plus a ``domainValue``. An MF34 covariance is between two
*Legendre coefficients* ``a_l`` of an angular distribution — and in GNDS the
angular distribution is one function of order and energy, so a covariance about
order 1 is that function **sliced at order 1**, not a covariance of some separate
quantity called "order 1".

Modelling it the other way — a `reaction` per Legendre order — would produce a
structurally valid file that says something false about what the data is, and
nothing downstream would notice until someone tried to read it back into an
angular distribution. So the row and column links are built through
:meth:`DataLink.forLegendreOrder`, and a test asserts the ``domainValue`` is the
order.

MF33 is the simpler case: a covariance between two cross sections, which are
already whole quantities, so the links carry no slices. **MF31 is MF33's records
pointed somewhere else**: §31.1 makes the MT452/455/456 formats "directly
analogous to those of File 33", so the matrices arrive by the same route, but a
nu-bar covariance is about a multiplicity and the three MTs live on three
different nodes — see :mod:`kika.endf.model_adapter.multiplicity`.

**MF35 is the same idea one step further**, and is why this module is worth
having rather than three bespoke containers. An MF35 band is a covariance about
an *energy* distribution restricted to a range of incident energy — the same
object sliced a different way, so it is built through
:meth:`DataLink.forIncidentEnergyBand` and needs no new container. The bands of
one section have different orders (84, 641, 641, 641, 641 on ENDF/B-VIII.1
U-235), which is exactly what a suite of independent sections expresses and
what any single-matrix container gets wrong silently.

**What is not converted here.** kika's ``kika/cov`` package holds 14 000 lines of
COVERX/COVFIL/BOXER/GENDF I/O. None of it is rewritten or replaced: it stays as
a set of format encoders on the same footing as ENDF and ACE. This module reads
the *decoded* ``CrossSectionCovariance`` and ``LegendreCovariance`` objects that
package already produces and re-expresses them in the model's vocabulary.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from kika.nuclear_data.model import (
    ConversionReport,
    CovarianceMatrix,
    CovarianceSection,
    CovarianceSuite,
    DataLink,
    EndfProvenance,
    Mixed,
    ShortRangeSelfScalingVariance,
    Sum,
)

from .parameter_covariances import MF32MT151_KEY, decodeMF32MT, encodeMF32MT

__all__ = ["decodeMF31MT", "decodeMF32MT", "decodeMF33MT", "decodeMF34MT",
           "decodeMF35MT", "decodeMF40MT", "decodeCovarianceSuite",
           "encodeMF31MT", "encodeMF32MT", "encodeMF33MT", "encodeMF34MT",
           "encodeMF35MT", "encodeMF40MT", "reactionHref", "productionHref",
           "angularDistributionHref", "energyDistributionHref", "nubarShims"]

#: Where an MF40 section's state and subsection header travel in its provenance.
MF40_KEY = "mf40"


def reactionHref(mt: int) -> str:
    """xPath into a ``reactionSuite`` for the cross section of one MT.

    §25.2.3's ``href``. The path follows the labels this library's decoder
    assigns (``MT2``), which is a kika convention rather than a GNDS-mandated
    one — GNDS only requires that the xPath resolve inside the companion
    ``reactionSuite``.
    """
    container = "sums/crossSectionSums/crossSectionSum" if 851 <= mt <= 870 else "reactions/reaction"
    return f"/reactionSuite/{container}[@label='MT{mt}']/crossSection"


def productionHref(mt: int, pid: str) -> str:
    """xPath into a ``reactionSuite`` for the cross section of one production (an MF10 state).

    The label is the one :mod:`.productions` gives the node, ``MT<mt> <pid>``.
    """
    from .productions import productionLabel

    return f"/reactionSuite/productions/production[@label='{productionLabel(mt, pid)}']/crossSection"


def fissionProductionHref() -> str:
    """xPath to the cross section of the fission production an MF10/MT18 ``IZAP=-1`` state is."""
    return "/reactionSuite/productions/production[@label='MT18']/crossSection"


def angularDistributionHref(mt: int) -> str:
    """xPath to the angular distribution an MF34 covariance is about.

    The product MF4 put it on: the neutron, or for MT600-849 the outgoing
    charged particle (:func:`~.angular.mf4Ejectile`).
    """
    from .angular import mf4Ejectile

    return (
        f"/reactionSuite/reactions/reaction[@label='MT{mt}']"
        f"/outputChannel/products/product[@label='{mf4Ejectile(mt)}']/distribution"
    )


def energyDistributionHref(mt: int) -> str:
    """xPath to the energy distribution an MF35 covariance is about.

    The same node as :func:`angularDistributionHref`, and deliberately so: in
    GNDS one ``distribution`` holds the outgoing product's full dependence on
    angle *and* energy. MF34 and MF35 are covariances about the same object,
    distinguished by which of its dimensions they slice — order for MF34,
    incident energy for MF35 — not by pointing at different objects.
    """
    return (
        f"/reactionSuite/reactions/reaction[@label='MT{mt}']"
        f"/outputChannel/products/product[@label='n']/distribution"
    )


#: Which dimension of an angular distribution the Legendre order indexes.
#: The distribution is P(mu|E): dimension 2 is incident energy, dimension 1 is
#: the angular variable the Legendre expansion represents.
LEGENDRE_DIMENSION = 1

#: Which dimension of an energy distribution the MF35 band restricts.
#: The distribution is chi(E'|E): dimension 2 is incident energy, the same
#: convention as above, and dimension 1 is the outgoing energy the LB=7 matrix
#: is gridded on.
INCIDENT_ENERGY_DIMENSION = 2


def _matrixForm(matrix, grid, isRelative: bool,
                productFrame: Optional[str] = None) -> CovarianceMatrix:
    grid = np.asarray(grid, dtype=float) if grid is not None else None
    return CovarianceMatrix(
        matrix=np.asarray(matrix, dtype=float),
        rowGrid=grid,
        columnGrid=grid,
        isRelative=bool(isRelative),
        productFrame=productFrame,
    )


def _sectionProvenance(section, ltt: Optional[int] = None) -> EndfProvenance:
    """ZA, AWR, MAT — and MF34's LTT — off an MF33 or MF34 section header.

    None of the four has a GNDS counterpart: §25.2.2 identifies a covariance by
    its ``href``, not by a material header. They are kept so the encoder writes
    the header the file had rather than one it defaulted.
    """
    return EndfProvenance(
        mat=getattr(section, "_mat", None),
        awr=getattr(section, "_awr", None),
        za=getattr(section, "_za", None),
        headerFields={} if ltt is None else {"ltt": int(ltt)},
    )


def _keepsComponents(ni_records) -> bool:
    """Whether a block's records have to stay apart: LB=8/9, or absolute beside relative.

    Both depend on the grid the block is finally used on (an LB=8/9 variance
    scales with the group width, and σ̄ divides the absolute part on that
    grid), so collapsing them on the block's own grid fixes a result that
    belongs to the consumer. Any other block is a sum of matrices, which
    projects the same collapsed or not.
    """
    from kika.endf.classes.mf33 import mixesAbsoluteAndRelative

    return bool({int(r.lb) for r in ni_records} & {8, 9}) or mixesAbsoluteAndRelative(ni_records)


def _leavesEnergiesOut(ni_records) -> bool:
    """Whether there are energies between two records that neither covers: one matrix would state a zero there."""
    grids = [r.energies or r.row_energies or r.e_table_k for r in ni_records]
    spans = sorted((float(g[0]), float(g[-1])) for g in grids if len(g))
    reached = np.maximum.accumulate([high for _, high in spans]) if spans else ()
    return any(low > high for (low, _), high in zip(spans[1:], reached))


def _recordForm(record):
    """One NI sub-subsection as the §25 form GNDS gives it: a matrix, or a short-range variance for LB=8/9."""
    from kika.endf.classes.mf33.mf33 import MF33MT

    lb = int(record.lb)
    if lb in (8, 9):
        grid = np.asarray(record.e_table_k, dtype=float)
        values = np.asarray(record.f_table_k, dtype=float)[: len(grid) - 1]
        inner = CovarianceMatrix(matrix=np.diag(values), rowGrid=grid, columnGrid=grid,
                                 isRelative=False, arrayStorage="diagonal")
        return ShortRangeSelfScalingVariance(
            matrix=inner, dependenceOnProcessedGroupWidth="direct" if lb == 9 else "inverse")
    if lb in (0, 1, 2):
        matrix, rows = MF33MT._decode_lb012_matrix(record)
        columns, storage = rows, ("diagonal" if lb in (0, 1) else "symmetric")
    elif lb in (3, 4):
        matrix, rows, columns = MF33MT._decode_lb34_matrix(record)
        storage = "full"
    elif lb == 5:
        matrix, rows = MF33MT._decode_lb5_matrix(record)
        columns, storage = rows, ("symmetric" if int(record.ls or 0) == 1 else "full")
    elif lb == 6:
        matrix, rows, columns = MF33MT._decode_lb6_matrix(record)
        storage = "full"
    else:
        raise ValueError(f"NI sub-subsection with LB={lb} has no §25 form")
    return CovarianceMatrix(matrix=np.asarray(matrix, dtype=float),
                            rowGrid=np.asarray(rows, dtype=float),
                            columnGrid=np.asarray(columns, dtype=float),
                            isRelative=lb != 0, arrayStorage=storage)


def _componentsForm(ni_records):
    """A block's NI records kept apart, as a ``mixed`` of their forms (FUDGE's reading of the same records)."""
    from .mf33_structure import _mixed

    forms = [_recordForm(r) for r in ni_records]
    return forms[0] if len(forms) == 1 else _mixed(forms)


def decodeMF33MT(mf33mt, report: Optional[ConversionReport] = None,
                 xsSections: Optional[dict] = None):
    """One MF33/MT section → a list of :class:`CovarianceSection`.

    One section per (row MT, column MT) block the file carries, including the
    cross-MT blocks — those are what make a covariance *suite* rather than a
    list of variances, and dropping them is the classic way to lose half the
    information while everything still looks fine.

    ``xsSections`` (MT → reconstructed σ(E)) is read only by a block that mixes
    absolute and relative components (LB=0/8/9 with LB=1-6); such a block
    raises :class:`~kika.endf.classes.mf33.MF33NeedsCrossSections` without it.
    :func:`decodeCovarianceSuite` supplies it on its own
    (:func:`~kika.processing.pointwise_cross_sections`).

    NC LTY=0 is retained as a ``Sum`` of references, including each stated
    energy range, rather than flattened with a resolver that ignores ranges.
    MTL-only membership belongs to the companion reactionSuite's cross-section
    sums; use ``decodeCovarianceSuite(..., reactionSuite=...)`` to retain it.
    """
    report = report if report is not None else ConversionReport()
    if any(sub.nc_records for sub in mf33mt.subsections):
        from .mf33_structure import decodeSums
        return decodeSums(mf33mt, report, xsSections)
    from dataclasses import replace

    own = int(mf33mt._mat or 0)
    kept = [sub for sub in mf33mt.subsections
            if int(sub.mat1 or 0) in (0, own) and (_keepsComponents(sub.ni_records) or (
                int(sub.mt1) == int(mf33mt.number) and _leavesEnergiesOut(sub.ni_records)))]
    rest = [sub for sub in mf33mt.subsections if not any(sub is k for k in kept)]
    covmat = replace(mf33mt, _subsections=rest, _nl=len(rest)).to_xs_covmat(mf3_sections=xsSections)

    # `CrossSectionCovariance` has no `mt_metadata`, so unlike MF34 the section
    # header does not survive the trip through `kika/cov` at all: ZA reaches the
    # isotope tags and AWR and MAT reach nothing. Read them off the section.
    provenance = _sectionProvenance(mf33mt)

    sections = []
    for index, matrix in enumerate(covmat.matrices):
        rowMT = int(covmat.reaction_rows[index])
        colMT = int(covmat.reaction_cols[index])
        if covmat.isotope_cols[index] != covmat.isotope_rows[index]:
            continue  # read on its own grids by _crossMaterialSections below
        grid = covmat.energy_grids[index] if index < len(covmat.energy_grids) else None

        sections.append(CovarianceSection(
            label=f"MF33-MT{rowMT}" + (f"-MT{colMT}" if colMT != rowMT else ""),
            rowData=DataLink(href=reactionHref(rowMT), ENDF_MFMT=f"33/{rowMT}"),
            columnData=(
                DataLink(href=reactionHref(colMT), ENDF_MFMT=f"33/{colMT}")
                if colMT != rowMT else None
            ),
            form=_matrixForm(matrix, grid, covmat.is_relative[index]),
            provenance=provenance,
        ))
    for sub in kept:
        rowMT, colMT = int(mf33mt.number), int(sub.mt1)
        sections.append(CovarianceSection(
            label=f"MF33-MT{rowMT}" + (f"-MT{colMT}" if colMT != rowMT else ""),
            rowData=DataLink(href=reactionHref(rowMT), ENDF_MFMT=f"33/{rowMT}"),
            columnData=(DataLink(href=reactionHref(colMT), ENDF_MFMT=f"33/{colMT}")
                        if colMT != rowMT else None),
            form=_componentsForm(sub.ni_records),
            provenance=provenance,
        ))
    order = {int(sub.mt1): i for i, sub in enumerate(mf33mt.subsections)}
    sections.sort(key=lambda s: order.get(s.columnData.ENDF_MT
                                          if s.columnData is not None else int(mf33mt.number), 0))

    sections += _crossMaterialSections(mf33mt, 33, provenance, report)
    if not sections:
        report.lost(f"MF33/MT{mf33mt.number}: no covariance blocks decoded")
    return sections, report


def otherEvaluationPid(mat1: int) -> Optional[str]:
    """The PoPs id of the target ENDF-6's MAT table gives *mat1*, or ``None`` when it names none."""
    from kika._constants import ENDF_MAT_TO_ZAID, ZAID_TO_ENDF_MAT, ZAID_TO_ENDF_MAT_ISOMER
    from kika.nuclear_data.model.pops import pidFromZA

    za = ENDF_MAT_TO_ZAID.get(int(mat1))
    if za is None:
        return None
    if ZAID_TO_ENDF_MAT.get(za) == int(mat1):
        return pidFromZA(za)
    if ZAID_TO_ENDF_MAT_ISOMER.get(za) == int(mat1):
        return f"{pidFromZA(za)}_m1"
    return None


def _crossMaterialForm(sub) -> Optional[CovarianceMatrix]:
    """A block with another material on the grids its one LB=5 or LB=6 record states, else ``None``."""
    from kika.endf.classes.mf33.mf33 import MF33MT

    if sub.nc_records or len(sub.ni_records) != 1:
        return None
    record = sub.ni_records[0]
    lb = int(record.lb)
    if lb == 6:
        matrix, rows, columns = MF33MT._decode_lb6_matrix(record)
        storage, linked = "full", False
    elif lb == 5:
        matrix, rows = MF33MT._decode_lb5_matrix(record)
        columns = rows
        storage, linked = ("symmetric" if int(record.ls or 0) == 1 else "full"), True
    else:
        return None
    return CovarianceMatrix(matrix=np.asarray(matrix, dtype=float),
                            rowGrid=np.asarray(rows, dtype=float),
                            columnGrid=np.asarray(columns, dtype=float),
                            isRelative=True, arrayStorage=storage, columnGridIsRowGrid=linked)


def _crossMaterialSections(section, mf: int, provenance, report):
    """The blocks of *section* with another material, each column linked into that material's file.

    The column's href is ``$<pid>#`` plus the path kika gives the reaction in
    its own files; :func:`crossMaterialExternalFiles` names the file.
    """
    mt = int(section.number)
    own = int(getattr(section, "_mat", None) or 0)
    sections = []
    for sub in section.subsections:
        mat1 = int(sub.mat1 or 0)
        if mat1 in (0, own):
            continue
        colMT = int(sub.mt1)
        pid = otherEvaluationPid(mat1)
        form = _crossMaterialForm(sub) if pid is not None else None
        if form is None:
            why = ("ENDF-6's MAT table names no target for it" if pid is None
                   else "only a block of one LB=5 or LB=6 record is read")
            report.lost(f"MF{mf}/MT{mt}: block with MT{colMT} of external MAT1={mat1} "
                        f"is not read: {why}")
            continue
        sections.append(CovarianceSection(
            label=f"MF{mf}-MT{mt}-{pid}-MT{colMT}",
            rowData=DataLink(href=reactionHref(mt), ENDF_MFMT=f"{mf}/{mt}"),
            columnData=DataLink(href=f"${pid}#{reactionHref(colMT)}", ENDF_MFMT=f"{mf}/{colMT}"),
            form=form,
            provenance=provenance,
        ))
    return sections


def crossMaterialPath(pid: str) -> str:
    """``../n-092_U_238.endf.gnds.xml``: NNDC's file name, beside the reactionSuite the suite links."""
    from kika._constants import ATOMIC_NUMBER_TO_SYMBOL
    from kika.nuclear_data.model.pops import zaFromPid

    z, a = divmod(zaFromPid(pid), 1000)
    isomer = "m1" if pid.endswith("_m1") else ""
    return f"../n-{z:03d}_{ATOMIC_NUMBER_TO_SYMBOL[z]}_{a:03d}{isomer}.endf.gnds.xml"


def crossMaterialExternalFiles(suite, report, paths: Optional[dict] = None) -> None:
    """One ``externalFile`` per other evaluation the suite's links point into and it does not name yet.

    *paths* maps a label (the target's PoPs id) to the path to write; a label
    it does not map gets :func:`crossMaterialPath`, and the report says so.
    """
    from kika.nuclear_data.model import ExternalFile

    stated = {entry.label for entry in suite.externalFiles}
    labels = []
    for section in suite.covarianceSections:
        for link in (section.rowData, section.columnData):
            label = getattr(link, "otherEvaluation", None) if link is not None else None
            if label is not None and label not in stated and label not in labels:
                labels.append(label)
    named = []
    for label in labels:
        path = (paths or {}).get(label)
        if path is None:
            path = crossMaterialPath(label)
            named.append(f"{label} -> {path}")
        suite.externalFiles.append(ExternalFile(label=label, path=path))
    if named:
        report.warn(
            f"covariances with other materials name those materials' files by kika's "
            f"rule, since ENDF-6 states only MAT1: NNDC's file name, in the directory "
            f"of this evaluation's reactionSuite ({', '.join(named)}); pass "
            f"external_files= to kika.write to name them yourself")


class _NubarShim:
    """``(energies, values)`` of one nu-bar, in the shape a stated sum wants.

    MF31/452 is an **NC-type** sub-subsection on every evaluation checked: the
    total nu-bar covariance is not stored, it is declared to be the sum of MT455
    and MT456 (ENDF/B-VIII.1 U-235 writes exactly ``LTY=0`` with ``c=1`` for
    both). Resolving that sum needs more than the two child matrices — the
    children are *relative* covariances, so combining them requires the values
    they are relative to.

    ``MF33MT.to_xs_covmat`` does the algebra and accepts
    either an ``MF3MT`` or anything exposing ``energies``/``values``. For MF33
    the values are cross sections; for MF31 they are nu-bars. Passing the
    nu-bars is what makes the total's variance right instead of merely
    plausible — a straight sum of the two relative matrices would weight prompt
    and delayed equally, when delayed is under one per cent of the total.
    """

    __slots__ = ("energies", "values")

    def __init__(self, energies, values):
        self.energies = np.asarray(energies, dtype=float)
        self.values = np.asarray(values, dtype=float)

    @classmethod
    def fromMF1(cls, section) -> Optional["_NubarShim"]:
        """``None`` for an LNU=1 polynomial, which has no tabulated values."""
        energies = getattr(section, "energies", None)
        values = getattr(section, "nubar_values", None)
        if not energies or not values:
            return None
        return cls(energies, values)


def nubarShims(mf1) -> dict:
    """``{MT: _NubarShim}`` for whichever of MT452/455/456 a parsed MF1 carries."""
    from .multiplicity import NUBAR_MT

    shims = {}
    for mt in NUBAR_MT:
        section = getattr(mf1, "mt", {}).get(mt) if mf1 is not None else None
        if section is None:
            continue
        shim = _NubarShim.fromMF1(section)
        if shim is not None:
            shims[mt] = shim
    return shims


def decodeMF31MT(mf31mt, report: Optional[ConversionReport] = None,
                 separatePrompt: bool = True, siblingSections=None,
                 nubarValues=None):
    """One MF31/MT section → a list of :class:`CovarianceSection`.

    Structurally this is :func:`decodeMF33MT`: §31.1 says the MT452/455/456
    formats *"are directly analogous to those of File 33"* and kika's parser
    already reads MF31 with the MF33 record machinery, so the matrices arrive by
    the same route. What differs is the **href**, and only the href — a nu-bar
    covariance is about a multiplicity, not about a cross section, and the three
    MTs land on three different nodes. See
    :func:`~kika.endf.model_adapter.multiplicity.nubarHref`.

    An NC-type section (MF31/452 declared as the sum of MT455 and MT456) keeps
    the declaration as a ``Sum``, as MF33 does (:func:`~.mf33_structure.decodeSums`);
    a consumer resolves it with the nu-bars. ``siblingSections`` and
    ``nubarValues`` serve only an NC section with another material's blocks,
    which is still resolved here.
    """
    from .multiplicity import nubarHref

    report = report if report is not None else ConversionReport()
    mt = int(getattr(mf31mt, "number", 0))
    own = int(getattr(mf31mt, "_mat", None) or 0)
    subsections = getattr(mf31mt, "_subsections", [])
    if (any(sub.nc_records for sub in subsections)
            and all(int(sub.mat1 or 0) in (0, own) for sub in subsections)):
        from .mf33_structure import decodeSums
        return decodeSums(mf31mt, report, nubarValues, mf=31, separatePrompt=separatePrompt)
    covmat = mf31mt.to_xs_covmat(
        sibling_sections=siblingSections, mf3_sections=nubarValues
    )
    provenance = _sectionProvenance(mf31mt)
    derived = any(
        nc.lty == 0
        for subsection in getattr(mf31mt, "_subsections", [])
        for nc in getattr(subsection, "nc_records", [])
    )
    if derived:
        # Not physics, and not recoverable from a matrix: the file said "this
        # covariance IS the sum of MT455 and MT456" rather than storing it, and
        # the encoder has to be able to say that it is writing back something
        # the file never wrote explicitly.
        provenance.headerFields["wasDerived"] = True

    sections = []
    for index, matrix in enumerate(covmat.matrices):
        rowMT = int(covmat.reaction_rows[index])
        colMT = int(covmat.reaction_cols[index])
        grid = covmat.energy_grids[index] if index < len(covmat.energy_grids) else None

        sections.append(CovarianceSection(
            label=f"MF31-MT{rowMT}" + (f"-MT{colMT}" if colMT != rowMT else ""),
            rowData=DataLink(href=nubarHref(rowMT, separatePrompt),
                             ENDF_MFMT=f"31/{rowMT}"),
            columnData=(
                DataLink(href=nubarHref(colMT, separatePrompt),
                         ENDF_MFMT=f"31/{colMT}")
                if colMT != rowMT else None
            ),
            form=_matrixForm(matrix, grid, covmat.is_relative[index]),
            provenance=provenance,
        ))

    if not sections:
        if derived and siblingSections is None:
            report.lost(
                f"MF31/MT{mt}: the covariance is NC-type (LTY=0) — the file "
                f"declares it as a sum of other MTs rather than storing it — "
                f"and no sibling sections were passed, so it could not be "
                f"resolved"
            )
        else:
            report.lost(f"MF31/MT{mt}: no covariance blocks decoded")
    return sections, report


def decodeMF34MT(mf34mt, report: Optional[ConversionReport] = None, mf4Data=None):
    """One MF34/MT section → :class:`CovarianceSection` per Legendre-order block.

    Each block becomes a section whose row and column links are **sliced at the
    Legendre order** they are about (§25.2.5-6). See the module docstring for
    why that is the correct shape and what the plausible wrong one would cost.
    """
    report = report if report is not None else ConversionReport()
    covmat = mf34mt.to_ang_covmat(mf4_data=mf4Data)

    # LTT as well as ZA/AWR/MAT: §34.1 makes it the difference between a section
    # whose blocks start at a_0 and one that starts at a_1, and `to_mf34` would
    # otherwise infer it from whether an L=0 pair is present. The inference is
    # right, and preferring the file's own value means a round trip does not
    # depend on it staying right — the same argument `encodeMF3MT` makes for the
    # (NBT, INT) pairs.
    provenance = _sectionProvenance(mf34mt, ltt=getattr(mf34mt, "_ltt", None))

    sections = []
    for index, matrix in enumerate(covmat.matrices):
        rowMT = int(covmat.reaction_rows[index])
        colMT = int(covmat.reaction_cols[index])
        rowOrder = int(covmat.l_rows[index])
        colOrder = int(covmat.l_cols[index])
        grid = covmat.energy_grids[index] if index < len(covmat.energy_grids) else None

        sections.append(CovarianceSection(
            label=f"MF34-MT{rowMT}-L{rowOrder}"
                  + (f"-MT{colMT}-L{colOrder}" if (colMT, colOrder) != (rowMT, rowOrder) else ""),
            rowData=DataLink.forLegendreOrder(
                angularDistributionHref(rowMT), rowOrder,
                ENDF_MFMT=f"34/{rowMT}", dimension=LEGENDRE_DIMENSION,
            ),
            columnData=DataLink.forLegendreOrder(
                angularDistributionHref(colMT), colOrder,
                ENDF_MFMT=f"34/{colMT}", dimension=LEGENDRE_DIMENSION,
            ),
            form=_matrixForm(matrix, grid, covmat.is_relative[index],
                             productFrame=covmat.frame[index]),
            provenance=provenance,
        ))

    if not sections:
        report.lost(f"MF34/MT{mf34mt.number}: no Legendre covariance blocks decoded")
    return sections, report


def decodeMF35MT(mf35mt, report: Optional[ConversionReport] = None):
    """One MF35/MT section → one :class:`CovarianceSection` per band.

    **No cross-band blocks exist**, so the result is block-diagonal by
    construction and there is deliberately nothing here that concatenates the
    bands into a single matrix. Their orders differ — 84, 641, 641, 641, 641 on
    ENDF/B-VIII.1 U-235 — so a container that assembled every block at one
    dimension would produce a malformed matrix silently. That is also why MF35
    does not go through ``kika/cov``'s ``CrossSectionCovariance`` the way MF33
    does; the decode is direct.

    **The matrix is absolute and stays absolute.** LB=7 holds the covariance of
    group-integrated probabilities, which are already dimensionless and already
    sum to one. There is no absolute/relative conversion here and no MF5 needed
    to do one — unlike MF34, which needs its MF4 to convert. The measured
    evidence for that reading, and the row-sum test that pins it, are in
    :mod:`kika.endf.classes.mf35.mf35`.
    """
    report = report if report is not None else ConversionReport()
    mt = int(getattr(mf35mt, "number", 0))
    provenance = _sectionProvenance(mf35mt)

    sections = []
    for index, band in enumerate(getattr(mf35mt, "subsections", [])):
        link = DataLink.forIncidentEnergyBand(
            energyDistributionHref(mt), band.e1, band.e2,
            ENDF_MFMT=f"35/{mt}", dimension=INCIDENT_ENERGY_DIMENSION,
        )
        sections.append(CovarianceSection(
            label=f"MF35-MT{mt}-band{index}",
            rowData=link,
            columnData=None,
            form=_matrixForm(band.matrix(), band.energy_grid(), isRelative=False),
            provenance=provenance,
        ))

    if not sections:
        report.lost(f"MF35/MT{mt}: no covariance bands decoded")
    return sections, report


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------
#
# **These are projections back onto `kika/cov`, not record writers**, and the
# reason is structural rather than a shortcut. The decoders above read through
# `to_xs_covmat()` / `to_ang_covmat()`, which have already collapsed the file's
# NC/NI subsection structure -- LB type, derived-versus-explicit -- into dense
# matrices on a grid. `CovarianceMatrix` keeps the matrix, the grids, the frame
# and whether it is relative, and that is all there is to keep. **The LB
# structure is not recoverable from the model**, so the honest thing is to hand
# the policy back to the code that already owns it: `to_mf34` chooses LB=5 on
# the diagonal and LB=6 off it, `create_mf33_from_covariance` its equivalent.
# Reimplementing that choice here would make it two policies that agree until
# they don't -- which is exactly how "ACE stores no reaction Q values" came to
# be written in three places while the values sat parsed.
#
# The consequence for testing is stated where it matters, in
# `tests/test_covariance_round_trip.py`: the gate is a numerical **fixed point**,
# not the byte identity MF3, MF4 and MF1 are held to.

def _endfMT(link) -> int:
    """The MT an ``ENDF_MFMT`` names — ``"34/2"`` and ``"34,2"`` → 2.

    Goes through :attr:`DataLink.ENDF_MT` rather than splitting the string, so
    a suite that arrived through the **GNDS** reader — where §25.2.3's comma is
    the only spelling — encodes to ENDF as readily as one this adapter built
    itself.
    """
    mt = None if link is None else link.ENDF_MT
    if mt is None:
        raise ValueError(
            f"a covariance link whose ENDF_MFMT is "
            f"{getattr(link, 'ENDF_MFMT', None)!r} names no MT and cannot be "
            f"written to ENDF"
        )
    return mt


def _legendreOrder(link) -> int:
    """The Legendre order a link is sliced at (§25.2.5-6)."""
    for entry in link.slices.slices:
        if entry.domainValue is not None:
            return int(entry.domainValue)
    raise ValueError(
        f"the link to {link.href!r} carries no slice, so the Legendre order it "
        f"is about is unknown; MF34 cannot be written from it"
    )


def _covarianceSections(source, mf: int, mt: int):
    """The sections of *source* that belong to one MF and row MT.

    Selects on the ``(MF, MT)`` pair rather than on a ``"33/"`` string prefix.
    The prefix version silently selected **nothing** from a GNDS-decoded suite,
    whose ``ENDF_MFMT`` is ``"33,2"`` — and returning an empty list is the one
    failure mode a caller does not notice.
    """
    sections = getattr(source, "covarianceSections", source)
    selected = [
        section for section in sections
        if section.rowData is not None
        and (section.rowData.ENDF_MF, section.rowData.ENDF_MT) == (mf, mt)
    ]
    if not selected:
        raise ValueError(f"no MF{mf} covariance sections for MT{mt}")
    return selected


def _faithfulMF34(sections, mt: int, report, mat):
    """MF34 written section by section, FUDGE's layout
    (``toENDF6/covariances/covarianceSuite.py``): LTT=3 when an order-0 row is
    given and 1 otherwise, one subsection (NMT1=1, MAT1=0, MT1=MT) with NL/NL1
    the distinct row/column orders, and per (L, L1) a CONT with LCT from the
    frame and NI = the components, each written by :func:`_niRecord`."""
    from kika.endf.classes.mf34.mf34 import (MF34MT, Subsection, SubSubsection,
                                             SubSubsectionRecord)
    from kika.gnds.covariance_frames import lctOf

    provenance = sections[0].provenance
    rows, cols, blocks = [], [], []
    for covariance in sections:
        column = covariance.columnData if covariance.columnData is not None else covariance.rowData
        l, l1 = _legendreOrder(covariance.rowData), _legendreOrder(column)
        rows.append(l)
        cols.append(l1)
        components = (covariance.form.components if isinstance(covariance.form, Mixed)
                      else [covariance.form])
        lct = lctOf(getattr(components[0], "productFrame", None))
        records = []
        for component in components:
            one = _niRecord(component, mt, report)
            if one is None:
                continue
            record = SubSubsectionRecord()
            for name in ("ls", "lb", "nt", "ne", "lt", "np", "energies", "matrix",
                         "e_table_k", "f_table_k", "row_energies", "col_energies",
                         "rect_matrix"):
                if hasattr(record, name):
                    setattr(record, name, getattr(one, name, None))
            records.append(record)
        blocks.append(SubSubsection(l=l, l1=l1, lct=lct, ni=len(records), records=records))
    ltt = 3 if 0 in rows else 1
    sub = Subsection(mt1=mt, nl=len(set(rows)), nl1=len(set(cols)), mat1=0,
                     sub_subsections=blocks)
    return MF34MT(number=mt, _za=float(provenance.za), _awr=float(provenance.awr),
                  _ltt=ltt, _nmt1=1,
                  _mat=int(mat if mat is not None else getattr(provenance, "mat", 0) or 0),
                  _subsections=[sub])


def encodeMF34MT(source, mt: int, mat: Optional[int] = None,
                 report: Optional[ConversionReport] = None):
    """A :class:`CovarianceSuite` → an ``MF34MT`` for one MT.

    Rebuilds the :class:`~kika.cov.legendre_covariance.LegendreCovariance` the
    decoder read through and lets :meth:`LegendreCovariance.to_mf34` write the
    records. Everything comes from the model — the Legendre orders from the row
    and column **slices**, which is where §25.2.5-6 put them, and the header
    from the provenance the decoder kept.
    """
    from kika.cov.legendre_covariance import LegendreCovariance

    report = report if report is not None else ConversionReport()
    sections = _covarianceSections(source, 34, mt)
    if _faithful(sections):
        return _faithfulMF34(sections, mt, report, mat), report

    covmat = LegendreCovariance()
    isotope = None
    for section in sections:
        provenance = section.provenance
        za = int(getattr(provenance, "za", None) or 0)
        isotope = isotope if isotope is not None else za
        form = section.form

        covmat.isotope_rows.append(za)
        covmat.reaction_rows.append(_endfMT(section.rowData))
        covmat.l_rows.append(_legendreOrder(section.rowData))
        covmat.isotope_cols.append(za)
        # A GNDS self-covariance states ENDF_MFMT on the row only (§25.2.3):
        # its column is the same reaction, sliced at its own Legendre order.
        column = section.columnData if section.columnData is not None else section.rowData
        covmat.reaction_cols.append(_endfMT(column) if column.ENDF_MT is not None
                                    else _endfMT(section.rowData))
        covmat.l_cols.append(_legendreOrder(column))
        covmat.matrices.append(np.asarray(form.matrix, dtype=float))
        covmat.energy_grids.append([float(e) for e in form.rowGrid])
        covmat.is_relative.append(bool(form.isRelative))
        covmat.frame.append(form.productFrame)

    provenance = sections[0].provenance
    covmat.mt_metadata[(isotope, mt)] = {
        "za": getattr(provenance, "za", None),
        "awr": getattr(provenance, "awr", None),
        "mat": getattr(provenance, "mat", None),
        "ltt": (getattr(provenance, "headerFields", None) or {}).get("ltt"),
    }

    section = covmat.to_mf34(isotope, mt, mat=mat)
    report.approximated(
        f"MF34/MT{mt}: written through kika/cov, so NI>1 sub-subsections are "
        f"collapsed to one LB=5/LB=6 record on the stored grid. The numbers are "
        f"preserved; the file's original per-record split is not.",
        routine=True,
    )
    return section, report


def _warnCovariancesOfUnstatedReactions(mf33, reactionSuite, retained, report) -> None:
    """MTs a covariance block is about, as section or as MT1 of this material, with no cross section."""
    stated = {int(r.ENDF_MT) for container in (reactionSuite.reactions, reactionSuite.sums,
                                               reactionSuite.fissionComponents,
                                               reactionSuite.incompleteReactions)
              for r in container if r.ENDF_MT is not None}
    own = None
    named = set()
    for mt, section in getattr(mf33, "mt", {}).items():
        if mt in retained:
            continue
        own = int(getattr(section, "_mat", 0) or 0)
        named.add(int(mt))
        named.update(int(sub.mt1) for sub in (getattr(section, "subsections", None) or ())
                     if int(getattr(sub, "mat1", 0) or 0) in (0, own))
    for mt in sorted(named - stated - set(retained)):
        if not any(loss.startswith(f"MF33/MT{mt}:") for loss in report.losses):
            report.warn(f"MF33/MT{mt}: the evaluation gives no cross section for MT{mt}, so the "
                        f"covariances with it are about a reaction it does not state; the GNDS "
                        f"file names that reaction, and holds no reaction by that name")


def _faithful(sections) -> bool:
    """Whether to write each component as its own record, not collapsed."""
    return any(not isinstance(s.form, CovarianceMatrix) or not s.form.isRelative
               or getattr(s.provenance, "sourceFormat", None) == "derived"
               for s in sections)


def _niRecord(form, mt: int, report):
    """One NI sub-subsection for a §25 matrix form, with FUDGE's LB rule.

    ``toENDF6/covariances/base.py`` and ``shortRangeSelfScalingVariance.py``:
    a diagonal array is LB=1 (LB=0 when absolute), a symmetric one LB=5 LS=1,
    a full square one LB=5 LS=0, a rectangular one LB=6; the short-range
    self-scaling variance is LB=8 (LB=9 when it scales directly with the group
    width). The array's storage is ``CovarianceMatrix.arrayStorage``, as GNDS
    stated it; without it, the matrix's own shape decides.
    """
    from kika.endf.classes.mf33.mf33 import NISubSubsectionRecord

    if isinstance(form, ShortRangeSelfScalingVariance):
        inner = form.matrix
        grid = [float(v) for v in inner.rowGrid]
        values = [float(v) for v in np.diagonal(np.asarray(inner.matrix, dtype=float))] + [0.0]
        lb = 9 if (form.dependenceOnProcessedGroupWidth or "") == "direct" else 8
        return NISubSubsectionRecord(lb=lb, lt=0, ls=0, nt=2 * len(grid), np=len(grid),
                                     ne=len(grid), e_table_k=grid, f_table_k=values)
    matrix = np.asarray(form.matrix, dtype=float)
    rows = [float(v) for v in form.rowGrid]
    cols = [float(v) for v in form.columnGrid] if form.columnGrid is not None else rows
    storage = getattr(form, "arrayStorage", None)
    square = matrix.shape[0] == matrix.shape[1] and rows == cols
    diagonal = square and not (matrix - np.diag(np.diagonal(matrix))).any()
    if not form.isRelative:
        if not diagonal:
            report.lost(f"MT{mt}: an absolute covariance with off-diagonal terms has no LB in "
                        f"ENDF-6 (LB=0 is diagonal, LB=5 and 6 are relative); it is not written")
            return None
        storage = "diagonal"
    if storage is None:
        storage = ("diagonal" if diagonal
                   else "symmetric" if rows == cols and np.array_equal(matrix, matrix.T)
                   else "full")
    if storage == "diagonal":
        values = [float(v) for v in np.diagonal(matrix)] + [0.0]
        return NISubSubsectionRecord(lb=1 if form.isRelative else 0, lt=0, ls=0,
                                     nt=2 * len(rows), np=len(rows), ne=len(rows),
                                     e_table_k=rows, f_table_k=values)
    linked = getattr(form, "columnGridIsRowGrid", None)
    if rows != cols or (linked is False and storage == "full"):
        flat = [float(v) for v in matrix.reshape(-1)]
        return NISubSubsectionRecord(lb=6, ls=0, nt=len(rows) + len(cols) + len(flat),
                                     ne=len(rows), row_energies=rows, col_energies=cols,
                                     rect_matrix=flat)
    n = matrix.shape[0]
    if storage == "symmetric":
        upper = [float(matrix[i, j]) for i in range(n) for j in range(i, n)]
        return NISubSubsectionRecord(lb=5, ls=1, nt=len(rows) + len(upper), ne=len(rows),
                                     energies=rows, matrix=upper)
    flat = [float(v) for v in matrix.reshape(-1)]
    return NISubSubsectionRecord(lb=5, ls=0, nt=len(rows) + len(flat), ne=len(rows),
                                 energies=rows, matrix=flat)


def _ncRecord(form):
    """An NC sub-subsection (LTY=0) for a §25 ``sum``: FUDGE's ``summed.py``."""
    from kika.endf.classes.mf33.mf33 import NCSubSubsection

    mts = [float(int(str(s.ENDF_MFMT).split(",")[1])) for s in form.summands]
    return NCSubSubsection(lty=0, e1=float(form.domainMin or 0.0),
                           e2=float(form.domainMax or 0.0), nci=len(mts),
                           ci=[float(s.coefficient) for s in form.summands], xmti=mts)


def _otherMaterial(link) -> int:
    """MAT1: 0 for this material, else the MAT of the evaluation a link points into.

    A GNDS cross-material covariance names the other evaluation by its external
    file's label (``$Li6#/reactionSuite/...``), which is the target's id; its
    MAT is ENDF-6's table entry, as FUDGE looks it up
    (``toENDF6/covariances/covarianceSuite.py``).
    """
    import re

    from kika._constants import ZAID_TO_ENDF_MAT, ZAID_TO_ENDF_MAT_ISOMER
    from kika.nuclear_data.model.pops import zaFromPid

    label = getattr(link, "otherEvaluation", None)
    if label is None:
        return 0
    try:
        za = zaFromPid(label)
    except ValueError:
        return 0
    table = ZAID_TO_ENDF_MAT_ISOMER if re.search(r"_m\d+$", label) else ZAID_TO_ENDF_MAT
    return int(table.get(za, 0))


def _faithfulSection(sections, mf: int, mt: int, za, awr, mat, report):
    """MF31/MF33 written component by component: NI per matrix, NC per sum."""
    from kika.endf.classes.mf33.mf33 import MF33MT, Subsection

    section = MF33MT(number=mt, _za=float(za), _awr=float(awr), _mat=int(mat or 0), _mf=mf)
    for covariance in sections:
        colMT = (_endfMT(covariance.columnData) if covariance.columnData is not None else mt)
        components = (covariance.form.components if isinstance(covariance.form, Mixed)
                      else [covariance.form])
        sub = Subsection(xmf1=0.0, xlfs1=0.0, mat1=_otherMaterial(covariance.columnData),
                         mt1=colMT)
        for component in components:
            if isinstance(component, Sum):
                sub.nc_records.append(_ncRecord(component))
            else:
                record = _niRecord(component, mt, report)
                if record is not None:
                    sub.ni_records.append(record)
        sub.nc, sub.ni = len(sub.nc_records), len(sub.ni_records)
        section._subsections.append(sub)
    section._nl = len(section._subsections)
    return section


def encodeMF33MT(source, mt: int, mat: Optional[int] = None,
                 report: Optional[ConversionReport] = None):
    """A :class:`CovarianceSuite` → an ``MF33MT`` for one MT.

    One subsection per (row MT, column MT) block, each built by
    :func:`~kika.endf.writers.mf33_writer.create_mf33_from_covariance` so the
    LB=5/LB=6 record layout has exactly one implementation.
    """
    from kika.endf.writers.mf33_writer import create_mf33_from_covariance

    report = report if report is not None else ConversionReport()
    sections = _covarianceSections(source, 33, mt)
    provenance = sections[0].provenance

    za = getattr(provenance, "za", None)
    awr = getattr(provenance, "awr", None)
    if za is None or awr is None:
        raise ValueError(
            f"MF33/MT{mt} carries no ZA/AWR, so the section header would be "
            f"invented. Decode from ENDF, where the header comes from the file."
        )
    resolvedMat = mat if mat is not None else getattr(provenance, "mat", None)
    if _faithful(sections):
        return _faithfulSection(sections, 33, mt, za, awr, resolvedMat, report), report

    built, external = None, []
    for section in sections:
        form = section.form
        colMT = _endfMT(section.columnData) if section.columnData is not None else mt
        if section.columnData is not None and section.columnData.otherEvaluation is not None:
            block = _crossMaterialSubsection(section, mt, report)
            if block is not None:
                external.append(block)
            continue
        one = create_mf33_from_covariance(
            cov_matrix=np.asarray(form.matrix, dtype=float),
            energy_grid_ev=np.asarray(form.rowGrid, dtype=float),
            za=float(za), awr=float(awr), mat=int(resolvedMat or 0),
            mt=mt, mt1=colMT,
            lb=5 if colMT == mt else 6,
            col_energy_grid_ev=(
                None if colMT == mt else np.asarray(form.columnGrid, dtype=float)
            ),
        )
        if built is None:
            built = one
        else:
            built.add_subsection(one.subsections[0])

    if built is None:
        from kika.endf.classes.mf33.mf33 import MF33MT
        built = MF33MT(number=mt, _za=float(za), _awr=float(awr), _mat=int(resolvedMat or 0), _mf=33)
    for sub in external:
        built.add_subsection(sub)
    built._nl = len(built.subsections)
    return built, report


def _crossMaterialSubsection(section, mt: int, report):
    """The subsection of a block with another material: MAT1 from its file's label, one NI record."""
    from kika.endf.classes.mf33.mf33 import Subsection

    sub = Subsection(xmf1=0.0, xlfs1=0.0, mat1=_otherMaterial(section.columnData),
                     mt1=_endfMT(section.columnData))
    record = _niRecord(section.form, mt, report)
    if record is None:
        return None
    sub.ni_records.append(record)
    sub.nc, sub.ni = 0, 1
    return sub


def encodeMF31MT(source, mt: int, mat: Optional[int] = None,
                 report: Optional[ConversionReport] = None):
    """A :class:`CovarianceSuite` → an ``MF31MT`` for one nu-bar MT.

    The records are MF33's — §31.1 again — so this goes through the same writer
    and then **stamps the section as MF31**. That stamp is load-bearing in two
    places: ``kika.endf.writers._section_writer`` places the section by
    ``section._mf``, and ``MF33MT.__str__`` reads it for columns 71-72. The
    second of those only started reading it when this function was written; it
    used to write the literal ``33``, which would have put MF33 identifiers on
    every line of a section sitting in the MF31 block.
    """
    from kika.endf.writers.mf33_writer import create_mf33_from_covariance

    report = report if report is not None else ConversionReport()
    sections = _covarianceSections(source, 31, mt)
    provenance = sections[0].provenance

    za = getattr(provenance, "za", None)
    awr = getattr(provenance, "awr", None)
    if za is None or awr is None:
        raise ValueError(
            f"MF31/MT{mt} carries no ZA/AWR, so the section header would be "
            f"invented. Decode from ENDF, where the header comes from the file."
        )
    resolvedMat = mat if mat is not None else getattr(provenance, "mat", None)
    if _faithful(sections):
        return _faithfulSection(sections, 31, mt, za, awr, resolvedMat, report), report

    built = None
    for section in sections:
        form = section.form
        colMT = _endfMT(section.columnData) if section.columnData is not None else mt
        one = create_mf33_from_covariance(
            cov_matrix=np.asarray(form.matrix, dtype=float),
            energy_grid_ev=np.asarray(form.rowGrid, dtype=float),
            za=float(za), awr=float(awr), mat=int(resolvedMat or 0),
            mt=mt, mt1=colMT,
            lb=5 if colMT == mt else 6,
            col_energy_grid_ev=(
                None if colMT == mt else np.asarray(form.columnGrid, dtype=float)
            ),
        )
        if built is None:
            built = one
        else:
            built.add_subsection(one.subsections[0])

    built._nl = len(built.subsections)
    built._mf = 31
    if any(
        (getattr(s.provenance, "headerFields", None) or {}).get("wasDerived")
        for s in sections
    ):
        report.approximated(
            f"MF31/MT{mt}: the file stated this covariance as an NC-type sum "
            f"(LTY=0) and it is written back as an explicit LB=5 matrix. The "
            f"numbers are the resolved sum; the declaration that it *is* a sum "
            f"is not recoverable from the model"
        )
    return built, report


def encodeMF35MT(source, mt: int, mat: Optional[int] = None,
                 report: Optional[ConversionReport] = None):
    """A :class:`CovarianceSuite` → an ``MF35MT`` for one MT.

    **The one encoder here that is a record writer rather than a projection.**
    MF33, MF34 and MF31 go back out through ``kika/cov``, because their decoders
    came in that way and the LB structure they collapsed is not recoverable from
    the model. MF35 never had a ``kika/cov`` path at all — ``decodeMF35MT`` reads
    ``MF35SubSection.matrix()`` directly — so there is no policy to hand back,
    and inventing one would mean a second place that decides what MF35 looks
    like. Only LS=1, LB=7 exists in MF35, so there is nothing to choose anyway.

    The sections are written in **band order**, sorted on the incident-energy
    slice rather than taken in list order: §25.2 gives a suite no ordering, and
    the bands of an MF35 file are contiguous by construction, so a suite whose
    sections were built or filtered out of order would otherwise produce a file
    whose bands jump around.

    The gate is a numerical fixed point rather than byte identity, as for the
    other encoders and for the same reason: ``MF35SubSection`` keeps the LIST
    body it was read from so a *parsed* section round-trips character for
    character, but a section rebuilt from the model has no such body and its
    numbers are re-formatted from the matrix.
    """
    from kika.endf.classes.mf35.mf35 import MF35MT, MF35SubSection

    report = report if report is not None else ConversionReport()
    sections = _covarianceSections(source, 35, mt)

    provenance = sections[0].provenance
    za = getattr(provenance, "za", None)
    awr = getattr(provenance, "awr", None)
    if za is None or awr is None:
        raise ValueError(
            f"MF35/MT{mt} carries no ZA/AWR, so the section header would be "
            f"invented. Decode from ENDF, where the header comes from the file."
        )
    resolvedMat = mat if mat is not None else getattr(provenance, "mat", None)

    def bandKey(section):
        band = section.rowData.incidentEnergyBand
        if band is None:
            raise ValueError(
                f"an MF35/MT{mt} section carries no incident-energy slice, so "
                f"the band it describes is unknown; see "
                f"DataLink.forIncidentEnergyBand"
            )
        return (float(band[0]), float(band[1]))

    subsections = []
    for section in sorted(sections, key=bandKey):
        form = section.form
        e1, e2 = bandKey(section)
        matrix = np.asarray(form.matrix, dtype=float)
        grid = np.asarray(form.rowGrid, dtype=float)

        if form.isRelative:
            report.approximated(
                f"MF35/MT{mt} band {e1:g}-{e2:g} eV is marked relative, but "
                f"LB=7 is an absolute covariance of group-integrated "
                f"probabilities and is written as one"
            )
        if not np.allclose(matrix, matrix.T):
            report.lost(
                f"MF35/MT{mt} band {e1:g}-{e2:g} eV is not symmetric; LB=7 "
                f"stores the upper triangle only, so the lower half is dropped"
            )

        order = matrix.shape[0]
        triangle = np.concatenate(
            [matrix[row, row:] for row in range(order)]
        ) if order else np.zeros(0)
        ne = int(grid.size)

        subsections.append(MF35SubSection(
            e1=e1, e2=e2, ls=1, lb=7,
            nt=MF35SubSection.expected_nt(ne), ne=ne,
            boundaries=[float(x) for x in grid],
            upper_triangle=[float(x) for x in triangle],
        ))

    built = MF35MT(
        number=mt, _za=float(za), _awr=float(awr), _nk=len(subsections),
        _mat=int(resolvedMat or 0), _mf=35, subsections=subsections,
    )
    return built, report


def decodeMF40MT(mf40mt, report: Optional[ConversionReport] = None,
                 izapOf: Optional[dict] = None, mf10mt=None):
    """One MF40/MT section → a list of :class:`CovarianceSection`, one per (state, subsection).

    MF40 is MF33 one level down: a block list per final state of MF10. Each
    subsection is read by the MF33 code, and each block is named by its two
    productions, ``MT<mt> <pid>`` with ``pid`` from the state's ``IZAP`` and
    ``LFS``. *izapOf* maps ``(MT, LFS)`` to ``IZAP`` over the whole MF40 file,
    so that a block whose column is another state can name it; a block of a state
    with itself needs no look-up, which matters for MT5, where one ``(MT, LFS)``
    names several products. The state's
    QM, QI, IZAP and LFS, the subsection's XMF1 and XLFS1, and the section's LIS
    go to provenance, so the encoder writes the records the file had.

    A block of a state with itself that sums absolute and relative components
    is made relative with that state's MF10 cross section (*mf10mt*), as MF33
    uses MF3, and the components are merged as the MF33 decoder merges them. A
    block that cannot be read is reported and skipped: one against another
    material, one stated by NC sub-subsections, a mixed one between two states,
    and one whose column ``(MT1, XLFS1)`` names more than one product (MT5).
    A block stated by one record keeps how it was stored, so it is written back
    as it was read.
    """
    from kika.endf.classes.mf33 import mixesAbsoluteAndRelative
    from kika.endf.classes.mf33.mf33 import MF33MT
    from kika.nuclear_data.model.pops import pidFromZA

    from .productions import IZAP_FISSION, _isIncompleteFission

    report = report if report is not None else ConversionReport()
    mt = int(mf40mt.number)
    mat = int(getattr(mf40mt, "_mat", None) or 0)
    izapOf = {key: set(values) for key, values in (izapOf or {}).items()}
    for s in mf40mt.states:
        izapOf.setdefault((mt, int(s.lfs)), set()).add(int(s.izap))
    sections = []
    for state in mf40mt.states:
        lfs = int(state.lfs)
        fission = mf10mt is not None and _isIncompleteFission(mf10mt, 10, mt)
        if int(state.izap) <= 0 and not (fission and int(state.izap) == IZAP_FISSION):
            report.lost(f"MF40/MT{mt} LFS={lfs}: IZAP={int(state.izap)} is not a nuclide, so the "
                        f"state has no production in the model to be the covariance of; not read")
            continue
        rowHref = (fissionProductionHref() if int(state.izap) == IZAP_FISSION
                   else productionHref(mt, pidFromZA(int(state.izap), lfs)))
        if mf10mt is not None and mf10mt.get_state(int(state.izap), lfs) is None:
            report.warn(f"MF40/MT{mt} LFS={lfs}: MF10/MT{mt} has no state IZAP={int(state.izap)} "
                        f"LFS={lfs} (it states LFS {sorted(int(s.lfs) for s in mf10mt.states)}), so this "
                        f"covariance is about a production the evaluation does not give")
        for sub in state.subsections:
            mt1, lfs1 = int(sub.mt1), int(round(float(sub.xlfs1)))
            where = f"MF40/MT{mt} LFS={lfs} with MT{mt1} LFS={lfs1}"
            if int(sub.mat1 or 0) not in (0, mat):
                report.lost(f"{where}: a block with MAT1={int(sub.mat1)}, another material, "
                            f"cannot be linked from this evaluation")
                continue
            if sub.nc_records:
                report.lost(f"{where}: NC sub-subsections are not read for MF40")
                continue
            same = (mt1, lfs1) == (mt, lfs)
            xs = None
            if mixesAbsoluteAndRelative(sub.ni_records):
                production = (mf10mt.get_state(int(state.izap), lfs) if mf10mt is not None and same else None)
                if production is None:
                    report.lost(f"{where}: the block sums absolute and relative components and "
                                f"{'the state has no MF10 table' if same else 'is between two states'}; not read")
                    continue
                from types import SimpleNamespace
                xs = {mt: SimpleNamespace(energies=production.x, values=production.y,
                                          energy_interpolation=production.interp)}
                report.warn(f"{where}: absolute components were made relative with the state's "
                            f"MF10 cross section and merged with the relative ones")
            columnIzap = int(state.izap) if same else next(iter(izapOf.get((mt1, lfs1), ())), None)
            if not same and len(izapOf.get((mt1, lfs1), ())) != 1:
                report.lost(f"{where}: the column's state is not one product of MF40, so it cannot be named")
                continue
            view = MF33MT(number=mt, _za=mf40mt._za, _awr=mf40mt._awr, _mtl=0, _nl=1, _mat=mat, _mf=40)
            view._subsections = [sub]
            covmat = view.to_xs_covmat(mf3_sections=xs)
            if not covmat.matrices:
                report.lost(f"{where}: no covariance block decoded")
                continue
            grid = covmat.energy_grids[0] if covmat.energy_grids else None
            header = {"qm": float(state.qm), "qi": float(state.qi), "izap": int(state.izap),
                      "lfs": lfs, "xmf1": float(sub.xmf1), "xlfs1": float(sub.xlfs1),
                      "lis": int(getattr(mf40mt, "_lis", None) or 0)}
            sections.append(CovarianceSection(
                label=f"MF40-MT{mt}-LFS{lfs}" + ("" if same else f"-MT{mt1}-LFS{lfs1}"),
                rowData=DataLink(href=rowHref, ENDF_MFMT=f"40/{mt}"),
                columnData=(None if same else DataLink(
                    href=(fissionProductionHref() if columnIzap == IZAP_FISSION
                          else productionHref(mt1, pidFromZA(columnIzap, lfs1))),
                    ENDF_MFMT=f"40/{mt1}")),
                form=_storedAs(_matrixForm(covmat.matrices[0], grid, covmat.is_relative[0]),
                               sub.ni_records),
                provenance=EndfProvenance(mat=mat, awr=mf40mt._awr, za=mf40mt._za,
                                          headerFields={MF40_KEY: header}),
            ))
    if not sections:
        report.lost(f"MF40/MT{mt}: no covariance blocks decoded")
    return sections, report


def _storedAs(form, ni_records):
    """*form* with the array storage of its one NI record (LB=0/1 diagonal, LB=5 by LS), so it writes back as read."""
    if len(ni_records) == 1:
        record = ni_records[0]
        lb, ls = int(record.lb), int(getattr(record, "ls", 0) or 0)
        form.arrayStorage = {0: "diagonal", 1: "diagonal", 5: "symmetric" if ls == 1 else "full"}.get(lb)
        form.columnGridIsRowGrid = lb != 6
    return form


def _derivedMF40Header(suite, section, mt: int) -> Optional[dict]:
    """An MF40 state and subsection header from the production a section links (a suite read
    from GNDS): QM, QI, IZAP and LFS as the MF10 state is written, XMF1 = 10."""
    import re

    from .productions import _classify

    def state(link):
        match = re.search(r"/reactionSuite/productions/production\[@label='([^']+)'\]",
                          getattr(link, "href", "") or "")
        if match is None:
            return None
        node = next((r for r in suite.productions if r.label == match.group(1)), None)
        return None if node is None else _classify(suite, node, ConversionReport())

    row = state(section.rowData)
    column = row if section.columnData is None else state(section.columnData)
    if row is None or column is None:
        return None
    lis = int((getattr(suite.provenance, "headerFields", None) or {}).get("lis") or 0)
    return {"qm": row.qm, "qi": row.qi, "izap": row.izap, "lfs": row.lfs,
            "xmf1": 10.0, "xlfs1": float(column.lfs), "lis": int(row.fields.get("lis", lis))}


def _withDerivedHeaders(sections, suite, mt: int):
    """*sections*, those without an MF40 header copied with one derived from *suite*."""
    import copy

    out = []
    for section in sections:
        if (getattr(section.provenance, "headerFields", None) or {}).get(MF40_KEY) is None:
            header = _derivedMF40Header(suite, section, mt)
            if header is not None:
                suiteProvenance = suite.provenance
                section = copy.copy(section)
                section.provenance = EndfProvenance(
                    mat=getattr(suiteProvenance, "mat", None),
                    awr=getattr(suiteProvenance, "awr", None),
                    za=getattr(suiteProvenance, "za", None), headerFields={MF40_KEY: header})
        out.append(section)
    return out


def encodeMF40MT(source, mt: int, mat: Optional[int] = None,
                 report: Optional[ConversionReport] = None, suite=None):
    """A :class:`CovarianceSuite` → an ``MF40MT`` for one MT, or ``None`` when the header is not known.

    One state per final state the sections name, in the order they come; one
    subsection per section, its record built by the MF33 rule for an NI
    sub-subsection. The state and subsection headers come from the provenance
    :func:`decodeMF40MT` keeps; for a section without it (read from GNDS), from the
    production it links in *suite*. A section with neither is not written, and the
    report says so.
    """
    from kika.endf.classes.mf33.mf33 import Subsection
    from kika.endf.classes.mf40.mf40 import MF40MT, MF40State

    report = report if report is not None else ConversionReport()
    sections = _covarianceSections(source, 40, mt)
    if suite is not None:
        sections = _withDerivedHeaders(sections, suite, mt)
    headers = [getattr(s.provenance, "headerFields", {}).get(MF40_KEY) for s in sections]
    if any(h is None for h in headers) or any(not isinstance(s.form, CovarianceMatrix) for s in sections):
        report.unsupportedNode(
            f"MF40/MT{mt} has no ENDF state header (QM, QI, IZAP, LFS) or holds a form other than "
            f"one matrix, so it is absent from the written tape")
        return None, report
    provenance = sections[0].provenance
    states = {}
    for section, header in zip(sections, headers):
        key = (header["izap"], header["lfs"])
        state = states.get(key)
        if state is None:
            state = states[key] = MF40State(qm=header["qm"], qi=header["qi"], izap=header["izap"],
                                            lfs=header["lfs"], nl=0, subsections=[])
        colMT = _endfMT(section.columnData) if section.columnData is not None else mt
        sub = Subsection(xmf1=header["xmf1"], xlfs1=header["xlfs1"], mat1=0, mt1=colMT)
        record = _niRecord(section.form, mt, report)
        if record is None:
            continue
        sub.ni_records.append(record)
        sub.nc, sub.ni = 0, 1
        state.subsections.append(sub)
        state.nl = len(state.subsections)
    resolvedMat = mat if mat is not None else getattr(provenance, "mat", None)
    built = MF40MT(number=mt, _za=provenance.za, _awr=provenance.awr, _lis=headers[0]["lis"],
                   _ns=len(states), _mat=int(resolvedMat or 0), states=list(states.values()))
    return built, report


def decodeCovarianceSuite(endf, report: Optional[ConversionReport] = None,
                          evaluation: Optional[str] = None,
                          target: Optional[str] = None,
                          checks: bool = True, reactionSuite=None):
    """Every covariance file in a parsed ENDF → one :class:`CovarianceSuite`.

    ``reactionSuite`` is the optional companion model. MF33's MTL membership
    is represented there as native crossSectionSums; without it membership
    cannot be linked and is reported as a loss. The public reader supplies it.

    MF31, MF33, MF34, MF35 and MF40 become ``covarianceSections``; **MF32 becomes
    ``parameterCovariances``**, and the two lists are separate because §25.3 is
    a separate subsection of the standard — a matrix whose rows are resonance
    parameters is not interchangeable with one whose rows are bins of an energy
    grid. See :mod:`kika.endf.model_adapter.parameter_covariances`.

    §25.1.1 makes the suite a **root node in its own right**, linked to the
    ``reactionSuite`` through ``externalFiles`` rather than nested inside it.
    Building it separately here keeps that separation honest from the start,
    even though kika hangs the result off ``ReactionSuite.covarianceSuite`` for
    convenience.

    **``target`` comes from the caller and there is nowhere else it could come
    from.** §25.1.1 makes it a required attribute of the root, and ENDF has no
    such string anywhere in MF31-MF35: the nuclide name is derived from MF1/451's
    ZA through PoPs, which is work ``decodeReactionSuite`` has already done
    (``decode.py:235``). Re-deriving it here would give the two documents of one
    pair two independent chances to disagree about what evaluation they are, so
    the reaction suite stays the authority and this is handed its answer —
    exactly the arrangement ``evaluation`` has had since it was added, and for
    the same reason. A caller who has no reaction suite (the samplers at
    ``sampling/endf_perturbation.py:663`` and ``sampling/mf35_sampling.py:177``)
    passes neither and gets a suite that cannot be written as valid GNDS, which
    is honest: nothing said what it was about.

    **``checks`` runs layer 1 of the covariance checks**
    (:func:`kika.endf.check_covariances`) on the tape, because this is the last
    point where the MF31/33/34 sections are still as written: the model keeps
    the assembled matrix, not the LB/LS records it came from. Each section's
    findings land on its ``provenance.covarianceFindings``, and the whole report
    -- including what belongs to no decoded section, such as an MT the parser
    dropped -- on ``suite.covarianceChecks``. They are findings about the file,
    not losses of the conversion, so they stay out of *report*; a check that
    cannot run at all is the one thing that goes there.
    """
    report = report if report is not None else ConversionReport()
    if target is None:
        # Announced where the absence happens, not where it bites. Without this
        # the caller finds out from `xmllint` three steps later and in another
        # session -- and the two callers that hit it (the samplers) never write
        # GNDS at all, so for them the line is information rather than a fault.
        report.warn(
            "decodeCovarianceSuite was called without a target, so the "
            "covarianceSuite says nothing about which nuclide it is about. "
            "§25.1.1 makes `target` a required attribute of the root, so this "
            "suite **cannot be written as valid GNDS**. ENDF has no target "
            "string anywhere -- it is derived from MF1/451's ZA through PoPs by "
            "decodeReactionSuite -- so the value has to come from the caller, "
            "which is what `kika.read` does"
        )
    suite = CovarianceSuite(evaluation=evaluation, projectile="n",
                            target=target, interaction="nuclear")

    mf1 = endf.mf.get(1) if hasattr(endf, "mf") else None

    mf31 = endf.mf.get(31) if hasattr(endf, "mf") else None
    if mf31 is not None:
        # The whole MF31 file is the sibling set: §31.1's NC-type MT452 is
        # declared as the sum of MT455 and MT456, both of which are sections of
        # this same file. `to_xs_covmat` resolves that only when handed them.
        siblings = {mt: mf31.mt[mt] for mt in getattr(mf31, "mt", {})}
        values = nubarShims(mf1)
        separatePrompt = 456 in getattr(mf1, "mt", {}) if mf1 is not None else False
        if not values and mf1 is None:
            report.warn(
                "MF31 is present but MF1 is not, so the nu-bar values a "
                "relative covariance is relative to are unavailable and an "
                "NC-type total cannot be weighted correctly"
            )
        for mt in sorted(siblings):
            sections, report = decodeMF31MT(
                mf31.mt[mt], report, separatePrompt=separatePrompt,
                siblingSections=siblings, nubarValues=values,
            )
            suite.covarianceSections.extend(sections)

    mf33 = endf.mf.get(33) if hasattr(endf, "mf") else None
    if mf33 is not None:
        retained = set()
        if reactionSuite is not None:
            from .mf33_structure import attachCovarianceSums, attachLumps
            retained = attachLumps(endf, reactionSuite, report)
            attachCovarianceSums(endf, reactionSuite, report)
        if reactionSuite is not None:
            _warnCovariancesOfUnstatedReactions(mf33, reactionSuite, retained, report)
        for mt in sorted(getattr(mf33, "mt", {})):
            if mt in retained:
                continue  # represented by the companion lump's summands, not a member matrix
            sections, report = decodeMF33MT(mf33.mt[mt], report)
            suite.covarianceSections.extend(sections)

    mf34 = endf.mf.get(34) if hasattr(endf, "mf") else None
    if mf34 is not None:
        mf4 = endf.mf.get(4) if hasattr(endf, "mf") else None
        for mt in sorted(getattr(mf34, "mt", {})):
            mf4Section = getattr(mf4, "mt", {}).get(mt) if mf4 is not None else None
            if mf4Section is None:
                report.warn(
                    f"MF34/MT{mt} has no matching MF4 section, so any relative "
                    f"covariance cannot be converted to absolute"
                )
            sections, report = decodeMF34MT(mf34.mt[mt], report, mf4Data=mf4Section)
            suite.covarianceSections.extend(sections)

    mf35 = endf.mf.get(35) if hasattr(endf, "mf") else None
    if mf35 is not None:
        for mt in sorted(getattr(mf35, "mt", {})):
            sections, report = decodeMF35MT(mf35.mt[mt], report)
            suite.covarianceSections.extend(sections)

    mf40 = endf.mf.get(40) if hasattr(endf, "mf") else None
    if mf40 is not None:
        izapOf = {}
        for mt, section in getattr(mf40, "mt", {}).items():
            for s in section.states:
                izapOf.setdefault((int(mt), int(s.lfs)), set()).add(int(s.izap))
        mf10, mf9 = endf.mf.get(10), endf.mf.get(9)
        for mt in sorted(getattr(mf40, "mt", {})):
            if not any(mt in getattr(mf, "mt", {}) for mf in (mf10, mf9) if mf is not None):
                report.warn(f"MF40/MT{mt}: the evaluation has no MF9 or MF10 section for MT{mt}, so "
                            f"this covariance is about a production it does not give; GNDS cannot "
                            f"link it, and a tape written back from GNDS does not hold it")
            sections, report = decodeMF40MT(mf40.mt[mt], report, izapOf=izapOf,
                                            mf10mt=getattr(mf10, "mt", {}).get(mt) if mf10 is not None else None)
            suite.covarianceSections.extend(sections)

    mf32 = endf.mf.get(32) if hasattr(endf, "mf") else None
    if mf32 is not None:
        for mt in sorted(getattr(mf32, "mt", {})):
            parameterCovariances, report = decodeMF32MT(mf32.mt[mt], report)
            # The section's text, for `encodeMF32MT`: MF32 restates File 2's
            # layout and the model keeps only the matrix, so the way back
            # writes into the records it came from. One list, shared by every
            # covariance of the section through their one provenance.
            if parameterCovariances:
                text = str(mf32.mt[mt]).split("\n")[:-1]   # without SEND
                for covariance in parameterCovariances:
                    covariance.provenance.headerFields[MF32MT151_KEY] = text
            suite.parameterCovariances.extend(parameterCovariances)

    if (mf31 is None and mf33 is None and mf34 is None and mf35 is None
            and mf40 is None and not suite.parameterCovariances):
        report.lost(
            "no MF31, MF32, MF33, MF34, MF35 or MF40: this evaluation carries no "
            "covariances"
        )

    crossMaterialExternalFiles(suite, report)
    from .mf33_structure import bindSumLinks
    bindSumLinks(suite, report)
    if reactionSuite is not None:
        from .mf33_structure import bindReactionLinks
        bindReactionLinks(suite, reactionSuite)
    suite.covarianceChecks = _attachLayer1(endf, suite, report) if checks else None

    # Both ways to the same object: the tuple is unchanged, and the
    # attribute is the one that survives `suite, _ = ...`. §11.4.
    suite.report = report
    return suite, report


def _attachLayer1(endf, suite, report: ConversionReport, xsSections=None):
    """Layer-1 findings onto the provenance of the section each one is about.

    Sections decoded from one ENDF section share one provenance object, so a
    finding is attached once per (MF, MT), keyed by the row's ``ENDF_MFMT``.
    """
    from kika.endf.checks import check_covariances

    try:
        # Only the files whose findings are attached below: MF32's decode and
        # eigenvalues would cost every suite decode for nothing.
        layer1 = check_covariances(
            endf, mf=(31, 33, 34), xs_sections=xsSections if xsSections is not None
            else getattr(endf, "pendf", None))
    except Exception as exc:  # noqa: BLE001 - the decode stands without them
        report.warn(f"the layer-1 covariance checks could not run: "
                    f"{type(exc).__name__}: {exc}")
        return None
    byKey = {}
    for finding in layer1:
        byKey.setdefault((finding.location.mf, finding.location.mt), []).append(finding)
    done = set()
    for section in suite.covarianceSections:
        provenance = section.provenance
        mfmt = getattr(section.rowData, "ENDF_MFMT", None) if section.rowData else None
        if provenance is None or id(provenance) in done or not mfmt:
            continue
        mf, _, mt = str(mfmt).partition("/")
        if int(mf) not in (31, 33, 34):
            continue
        done.add(id(provenance))
        provenance.covarianceFindings = tuple(byKey.get((int(mf), int(mt)), ()))
    return layer1
