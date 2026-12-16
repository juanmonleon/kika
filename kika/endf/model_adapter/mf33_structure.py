"""MF33's declared groups and covariance sums, without inventing member matrices."""
from __future__ import annotations

from dataclasses import replace


def _mixed(components):
    from kika.nuclear_data.model import Mixed

    # GNDS components are addressable by label within their parent.
    for index, component in enumerate(components):
        component.label = str(index)
    return Mixed(components=components, label="eval")


def decodeSums(section, report, xsSections, mf=33, separatePrompt=True):
    """Keep every NC LTY=0 range as a reference form, alongside any explicit NI.

    *mf* 31 reads MF31 the same way (§31.1): *xsSections* are then the nu-bars.
    """
    from kika.nuclear_data.model import CovarianceSection, DataLink, Mixed, Sum, Summand
    from .covariances import (_crossMaterialSections, decodeMF31MT, decodeMF33MT, reactionHref,
                              _sectionProvenance)
    from .multiplicity import nubarHref

    def explicitForms(subsection):
        alone = replace(section, _subsections=[subsection], _nl=1)
        if mf == 31:
            return decodeMF31MT(alone, report, separatePrompt=separatePrompt,
                                nubarValues=xsSections)[0]
        return decodeMF33MT(alone, report, xsSections=xsSections)[0]

    def href(mt):
        return nubarHref(mt, separatePrompt) if mf == 31 else reactionHref(mt)

    provenance = _sectionProvenance(section)
    output = []
    for sub in section.subsections:
        if sub.mat1 not in (0, section._mat):
            continue  # _crossMaterialSections, below
        forms = []
        if sub.ni_records:
            for s in explicitForms(replace(sub, nc=0, nc_records=[])):
                forms.extend(s.form.components if isinstance(s.form, Mixed) else [s.form])
        for nc in sub.nc_records:
            if nc.lty != 0:
                report.lost(f"MF{mf}/MT{section.number}: NC LTY={nc.lty} ratio to a standard "
                            "has no model form; its explicit NI components are retained")
                continue
            if len(nc.ci) != len(nc.xmti):
                raise ValueError(f"MF{mf}/MT{section.number}: unequal NC coefficients and targets")
            wrong = [t for t in nc.xmti if float(t) != int(t)]
            if wrong:
                report.lost(f"MF{mf}/MT{section.number}: the NC sum over {nc.e1:g}-{nc.e2:g} eV names "
                            f"MT {wrong[0]:g}, which is no MT; that sum is not read")
                continue
            terms = []
            for coefficient, target in zip(nc.ci, nc.xmti):
                mt = int(target)
                terms.append(Summand(
                    href=f"/covarianceSuite/covarianceSections/covarianceSection[@label='MF{mf}-MT{mt}']",
                    coefficient=float(coefficient), ENDF_MFMT=f"{mf},{mt}"))
            forms.append(Sum(summands=terms, label="eval", domainMin=nc.e1,
                             domainMax=nc.e2, domainUnit="eV"))
        if not forms:
            continue
        mt, other = int(section.number), int(sub.mt1)
        label = f"MF{mf}-MT{mt}" + (f"-MT{other}" if other != mt else "")
        # A single GNDS form can retain disjoint rules for the same block.
        previous = next((s for s in output if s.label == label), None)
        if previous is not None:
            components = previous.form.components if isinstance(previous.form, Mixed) else [previous.form]
            previous.form = _mixed(components + forms)
            continue
        output.append(CovarianceSection(label=label,
            rowData=DataLink(href(mt), ENDF_MFMT=f"{mf}/{mt}"),
            columnData=DataLink(href(other), ENDF_MFMT=f"{mf}/{other}") if other != mt else None,
            form=forms[0] if len(forms) == 1 else _mixed(forms),
            provenance=provenance))
    if mf == 33:
        # decodeMF31MT sends only own-material sections here
        output += _crossMaterialSections(section, 33, provenance, report)
    return output, report


def attachLumps(endf, suite, report):
    """Represent MTL membership in the companion reactionSuite's native sums."""
    from kika.algebra import add
    from kika.algebra.laws import interval_laws
    from kika.nuclear_data.model import (Add, CrossSection, CrossSectionSum, OutputChannel,
        Q, ReactionId, Summands, XYs1d, crossSectionAxes)
    from kika.nuclear_data.model.endf_conversion import reactionHref

    mf33 = endf.mf.get(33)
    if mf33 is None:
        return set()
    byMT = {r.ENDF_MT:r for r in list(suite.reactions)+list(suite.sums)}
    groups = {}
    for mt, section in mf33.mt.items():
        if section._mtl:
            if section.subsections:
                report.lost(f"MF33/MT{mt}: lumped member also carries subsections; inconsistent membership")
                continue
            groups.setdefault(int(section._mtl), []).append(mt)
    retained = set()
    mf3 = endf.mf.get(3)
    for lump, members in sorted(groups.items()):
        if not 851 <= lump <= 870 or lump not in mf33.mt:
            report.lost(f"MF33 group MT{lump}: invalid or absent lump section")
            continue
        if any(mt not in byMT for mt in members) or mf3 is None:
            report.lost(f"MF33 group MT{lump}: missing member cross sections; membership cannot be linked")
            continue
        links=[Add(reactionHref(byMT[mt])+"/crossSection") for mt in members]
        if lump in byMT:
            previous=byMT[lump]
            if not isinstance(previous,CrossSectionSum) or list(previous.summands)!=links:
                raise ValueError(f"MF33 group MT{lump}: conflicts with an existing quantity")
            retained.update(members)
            continue
        tables=[]
        for mt in members:
            s=mf3.mt.get(mt)
            if s is None:
                break
            # Preserve each member's interpolation and threshold steps through algebra.add.
            laws=interval_laws(len(s.energies),s.energy_interpolation)
            tables.append((s.energies,s.cross_sections,laws))
        if len(tables) != len(members):
            report.lost(f"MF33 group MT{lump}: missing MF3 member; no partial sum was created")
            continue
        x,y=add(tables)
        if any(any(law > 2 for law in laws) for _,_,laws in tables):
            from kika.algebra.arithmetic import LINEARIZATION_TOLERANCE
            report.approximated(f"MF33 group MT{lump}: nonlinear MF3 member curves "
                                f"linearized to {LINEARIZATION_TOLERANCE:g} for the nominal sum; "
                                "original members and covariance declarations are unchanged")
        cross=CrossSection(); cross["eval"]=XYs1d(x,y,label="eval",axes=crossSectionAxes())
        # The tape states no Q for a lump; FUDGE's rule is the members' largest QM.
        qm=max(float(mf3.mt[mt].q_mass_difference) for mt in members)
        node=CrossSectionSum(id=ReactionId(label=f"MT{lump}",ENDF_MT=lump),
            crossSection=cross, outputChannel=OutputChannel(Q=Q(value=qm,unit="eV")),
            summands=Summands(links))
        suite.sums.append(node)
        retained.update(members)
    return retained


def attachCovarianceSums(endf, suite, report):
    """A crossSectionSum flagged ``omit`` for a summed MT with MF33 and no MF3 (Fe-56 MT103)."""
    from kika._constants import MF3_SUM_RULES, mf3SumComponents
    from kika.algebra import add
    from kika.algebra.laws import interval_laws
    from kika.nuclear_data.model import (Add, CrossSection, CrossSectionSum, OutputChannel,
        Q, ReactionId, Summands, XYs1d, crossSectionAxes)
    from kika.nuclear_data.model.endf_conversion import OMIT_FLAG, EndfConversionFlags, reactionHref

    mf3, mf33 = endf.mf.get(3), endf.mf.get(33)
    if mf3 is None or mf33 is None:
        return
    byMT = {r.ENDF_MT: r for r in list(suite.reactions) + list(suite.sums)}
    present = set(byMT)
    for mt in sorted(getattr(mf33, "mt", {})):
        if mt in byMT or mt not in MF3_SUM_RULES or mf33.mt[mt]._mtl:
            continue
        parts = [part for part in mf3SumComponents(mt, present) if part in mf3.mt]
        if not parts:
            report.lost(f"MF33/MT{mt}: no MF3 for it or for any reaction it sums, "
                        f"so its covariance links to no cross section")
            continue
        tables = []
        for part in parts:
            s = mf3.mt[part]
            tables.append((s.energies, s.cross_sections, interval_laws(len(s.energies), s.energy_interpolation)))
        x, y = add(tables)
        if any(any(law > 2 for law in laws) for _, _, laws in tables):
            from kika.algebra.arithmetic import LINEARIZATION_TOLERANCE
            report.approximated(f"MF33/MT{mt}: nonlinear MF3 curves of the reactions it sums "
                                f"linearized to {LINEARIZATION_TOLERANCE:g} for its cross section")
        qs = [byMT[part].outputChannel.Q.value for part in parts
              if byMT[part].outputChannel is not None and byMT[part].outputChannel.Q is not None]
        cross = CrossSection(); cross["eval"] = XYs1d(x, y, label="eval", axes=crossSectionAxes())
        node = CrossSectionSum(id=ReactionId(label=f"MT{mt}", ENDF_MT=mt), crossSection=cross,
            outputChannel=OutputChannel(Q=Q(value=float(max(qs)) if qs else 0.0, unit="eV")),
            summands=Summands([Add(reactionHref(byMT[part]) + "/crossSection") for part in parts]))
        suite.sums.append(node)
        flags = EndfConversionFlags.of(suite)
        if flags is None:
            flags = EndfConversionFlags()
            suite.applicationData.entries.append(flags)
        flags.conversions.append((reactionHref(node), OMIT_FLAG))


def bindReactionLinks(covariances, reactions):
    """Point rows and columns to the actual sum/reaction containers, not guessed MTs."""
    from kika.nuclear_data.model.endf_conversion import reactionHref
    byMT={r.ENDF_MT:r for r in list(reactions.reactions)+list(reactions.sums)}
    for section in covariances.covarianceSections:
        for link in (section.rowData,section.columnData):
            if (link is not None and link.ENDF_MF==33 and link.ENDF_MT in byMT
                    and not link.href.startswith("$")):
                link.href=reactionHref(byMT[link.ENDF_MT])+"/crossSection"


def bindSumLinks(covariances, report):
    """GNDS sum terms point at covariance forms, including mixed and derived forms."""
    from kika.nuclear_data.model import CovarianceMatrix, Mixed, Sum
    selfs={(s.rowData.ENDF_MF,s.rowData.ENDF_MT):s for s in covariances.covarianceSections
           if s.rowData is not None and s.rowData.ENDF_MF in (31,33) and s.columnData is None}
    tags={CovarianceMatrix:"covarianceMatrix",Mixed:"mixed",Sum:"sum"}
    for section in covariances.covarianceSections:
        if section.rowData is None or section.rowData.ENDF_MF not in (31,33):
            continue
        mf=section.rowData.ENDF_MF
        forms=section.form.components if isinstance(section.form,Mixed) else [section.form]
        for form in forms:
            if not isinstance(form,Sum):
                continue
            for term in form.summands:
                mt=int(term.ENDF_MFMT.split(",")[1])
                target=selfs.get((mf,mt))
                if target is None:
                    report.warn(f"{section.label}: NC target MF{mf}/MT{mt} has no self covariance form; reference retained unresolved")
                    continue
                target.form.label=target.form.label or "eval"
                tag=tags[type(target.form)]
                term.href=(f"/covarianceSuite/covarianceSections/covarianceSection[@label='{target.label}']"
                           f"/{tag}[@label='{target.form.label}']")
