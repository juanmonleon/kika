"""The processed thermal tables of any format, in the one shape every writer takes.

ACE, OpenMC HDF5 and G4NDL hold the same tables (:mod:`kika.tsl.processed`). The writers of
the three take a suite with OpenMC's forms under ``heated_<T>`` styles, which is what
:func:`kika.hdf5.thermal_processing.processThermal` builds and an OpenMC file reads as;
:func:`table_suite` puts an ACE table or a G4NDL material in that shape.

What each format counts by differs. ACE and OpenMC give the cross section per atom that
scatters in the table; G4NDL per principal atom, because Geant4 applies it to that element
alone. They are the same but for the tables of whole molecules (benzene, SiO2, BeO):
G4NDL 4.7.1's ``si28_sio2_alpha`` is three times ACER's.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .processed import (BraggTable, IncoherentElasticTable, OutgoingTable, ProcessedTemperature,
                        ProcessedTSL)

__all__ = ["G4NDL_TABLES", "table_suite", "ace_table_name", "g4ndl_table_name", "g4ndl_stems",
           "write_g4ndl_suite"]

#: The G4NDL files of each table, all those Geant4 11.2 has a name for: one per isotope of the
#: principal element. OpenMC has no table for the single crystals of SiO2.
G4NDL_TABLES = {
    "c_Al27": ("al_metal",), "c_Al_in_Al2O3": ("al_al2o3_singlecrystal",), "c_Be": ("be_metal",),
    "c_Be_in_BeO": ("be_beo",), "c_C6H6": ("h_benzen",), "c_C_in_SiC": ("c_sic",), "c_Ca_in_CaH2": ("ca_cah2",),
    "c_D_in_D2O": ("d_heavy_water",), "c_Fe56": ("fe_metal",), "c_Graphite": ("graphite",),
    "c_Graphite_10p": ("graphite_10p",), "c_Graphite_30p": ("graphite_30p",), "c_H_in_C5O2H8": ("h_c5o2h8",),
    "c_H_in_CH2": ("h_polyethylene",), "c_H_in_CH4_liquid": ("h_l_ch4",), "c_H_in_CH4_solid": ("h_s_ch4",),
    "c_H_in_CaH2": ("h_cah2",), "c_H_in_H2O": ("h_water",), "c_H_in_H2O_solid": ("h_ice",),
    "c_H_in_Mesitylene": ("h_mesitylene_phaseII",), "c_H_in_Toluene": ("h_toluene",), "c_H_in_YH2": ("h_yh2",),
    "c_H_in_ZrH": ("h_zrh",), "c_Mg24": ("mg24_magnesium", "mg25_magnesium", "mg26_magnesium"),
    "c_N_in_UN": ("n_un",), "c_O_in_Al2O3": ("o_al2o3_singlecrystal",), "c_O_in_BeO": ("o_beo",),
    "c_O_in_D2O": ("o_heavy_water",), "c_O_in_H2O_solid": ("o_ice",), "c_O_in_UO2": ("o_uo2",),
    "c_Si28_in_SiO2_singlecrystal": ("si28_sio2_singlecrystal",),
    "c_Si29_in_SiO2_singlecrystal": ("si29_sio2_singlecrystal",),
    "c_Si30_in_SiO2_singlecrystal": ("si30_sio2_singlecrystal",),
    "c_SiO2_alpha": ("si28_sio2_alpha", "si29_sio2_alpha", "si30_sio2_alpha"),
    "c_SiO2_beta": ("si28_sio2_beta", "si29_sio2_beta", "si30_sio2_beta"),
    "c_Si_in_SiC": ("si28_sic", "si29_sic", "si30_sic"), "c_U_in_UN": ("u235_un", "u238_un"),
    "c_U_in_UO2": ("u235_uo2", "u238_uo2"), "c_Y_in_YH2": ("y_yh2",),
    "c_Zr_in_ZrH": ("zr90_zrh", "zr91_zrh", "zr92_zrh", "zr94_zrh", "zr96_zrh"),
    "c_ortho_D": ("d_ortho_d2",), "c_ortho_H": ("h_ortho_h2",), "c_para_D": ("d_para_d2",),
    "c_para_H": ("h_para_h2",),
}


def _word(text: str) -> str:
    return re.sub(r"\W+", "_", text).strip("_")


# --------------------------------------------------------------------------- names

def ace_table_name(stem: str, title: str = "") -> str:
    """OpenMC's name for the ACE table *stem* (``hh2o``, ``lwtr``), else ``c_`` and what the table calls itself."""
    from kika.hdf5.thermal_names import THERMAL_DATA, table_of_ace_name

    known = table_of_ace_name(stem)
    first = title.split()[0] if title.split() else ""
    if known is None and first in THERMAL_DATA:
        known = first
    if known is None:
        normal = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace("_in_", "in"))
        wanted = normal(title.split(" - ")[0])
        known = next((t for t in THERMAL_DATA if normal(t[2:]) == wanted), None)
    return known or (_word(first) if re.fullmatch(r"c_\w+", first) else f"c_{_word(stem)}")


def g4ndl_table_name(stem: str) -> str:
    """OpenMC's name for a G4NDL material: ``h_water`` is ``c_H_in_H2O``."""
    from .g4ndl import g4ndl_thermal_naming

    known = next((table for table, stems in G4NDL_TABLES.items() if stem in stems), None)
    if known is not None:
        return known
    _, principal, compound, variant = g4ndl_thermal_naming(stem)
    return _word("_".join(["c", *([principal, "in"] if principal else []), compound, *([variant] if variant else [])]))


def g4ndl_stems(table: str) -> Tuple[str, ...]:
    """The G4NDL files a table is written as; for one Geant4 has no name for, ``h_koh`` from ``c_H_in_KOH``."""
    return G4NDL_TABLES.get(table) or (_word(re.sub(r"^c_", "", table).replace("_in_", "_")).lower(),)


def _massRatio(nuclide: str) -> Optional[float]:
    """The mass of a nuclide, or of a natural element, in neutron masses."""
    from kika._constants import ATOMIC_MASS, NATURAL_ABUNDANCE, NEUTRON_MASS_AMU, SYMBOL_TO_ATOMIC_NUMBER

    match = re.fullmatch(r"([A-Z][a-z]?)(\d*)", nuclide)
    if match is None or match.group(1) not in SYMBOL_TO_ATOMIC_NUMBER:
        return None
    za = 1000 * SYMBOL_TO_ATOMIC_NUMBER[match.group(1)] + int(match.group(2) or 0)
    if za % 1000:
        return ATOMIC_MASS[za] / NEUTRON_MASS_AMU if za in ATOMIC_MASS else None
    parts = NATURAL_ABUNDANCE.get(za)
    return parts and sum(ATOMIC_MASS[a] * w for a, w in parts.items()) / sum(parts.values()) / NEUTRON_MASS_AMU


# --------------------------------------------------------------------------- tables to forms

def _equiprobable(cosines, outer: float):
    from kika.nuclear_data import model as m

    mu = np.sort(np.asarray(cosines, dtype=float))
    p = np.full(mu.size, 1.0 / mu.size)
    return m.Xs_pdf_cdf1d(xs=mu, pdf=p, cdf=np.cumsum(p), interpolation=m.Interpolation.flat,
                          numberOfDiscrete=mu.size, outerDomainValue=float(outer))


def _inelasticForm(table: OutgoingTable, normalise: bool):
    """The outgoing neutron as OpenMC's reader of ACE gives it (``ThermalScattering.from_ace``)."""
    from kika.nuclear_data import model as m

    if table.kind != "continuous":
        return m.IncoherentInelasticDiscreteMC(energyOut=np.array(table.energies), muOut=np.array(table.cosines),
                                               skewed=table.kind == "skewed")
    spectra, angular = [], []
    for incident, e, p, c, mu in zip(table.incident, table.energies, table.pdf, table.cdf, table.cosines):
        rows = [_equiprobable(row, x) for row, x in zip(mu, e)]
        if normalise and (area := np.trapezoid(p, e)) > 0:
            p = p / area
        if c[0] > 0.0:  # ACER leaves out the zero at E' = 0
            e, p, c = np.insert(e, 0, 0.0), np.insert(p, 0, 0.0), np.insert(c, 0, 0.0)
            width = 2.0 / len(mu[0])
            rows.insert(0, _equiprobable(np.arange(len(mu[0])) * width - 1 + width / 2, 0.0))
        spectra.append(m.Xs_pdf_cdf1d(xs=e, pdf=p, cdf=c, interpolation=m.Interpolation.linlin,
                                      outerDomainValue=float(incident)))
        angular.append(m.XYs2d(function1ds=rows, outerDomainValue=float(incident)))
    return m.EnergyAngularMC(energy=m.XYs2d(function1ds=spectra), energyAngular=m.XYs3d(function2ds=angular))


def _incoherentForms(table: IncoherentElasticTable, atoms: int):
    """The cross section and the cosines on one grid, which OpenMC and ACE need: the two grids together."""
    from kika.nuclear_data import model as m

    if table.exact:
        return (m.IncoherentElasticXS(boundCrossSection=table.bound_xs, debyeWaller=table.debye_waller),
                m.IncoherentElasticMC(debyeWaller=table.debye_waller))
    if table.cosines is None:
        raise ValueError("the incoherent elastic has no cosines, which the outgoing neutron is sampled from")
    e, nodes = np.asarray(table.energies, dtype=float), np.asarray(table.cosine_energies, dtype=float)
    grid = np.union1d(e, nodes[(nodes >= e[0]) & (nodes <= e[-1])])
    cosines = np.column_stack([np.interp(grid, nodes, column) for column in np.asarray(table.cosines, dtype=float).T])
    return (m.XYs1d(xs=grid, ys=np.interp(grid, e, table.xs) / atoms),
            m.IncoherentElasticDiscreteMC(muOut=cosines))


def _elasticForms(block: ProcessedTemperature, atoms: int):
    from kika.nuclear_data import model as m

    coherent = incoherent = None
    if block.coherent is not None:
        coherent = (m.CoherentElasticXS(braggEdges=np.asarray(block.coherent.edges, dtype=float),
                                        structureFactors=np.asarray(block.coherent.s, dtype=float) / atoms),
                    m.CoherentElasticMC())
    if block.incoherent is not None:
        incoherent = _incoherentForms(block.incoherent, atoms)
    if coherent and incoherent:
        return (m.SumOfFunctions(functions=[coherent[0], incoherent[0]]),
                m.MixedElasticMC(coherent=coherent[1], incoherent=incoherent[1]))
    return coherent or incoherent


def _tableOf(data: ProcessedTSL, report):
    """``(name, nuclides, mass ratio, atoms the source counts by)`` of the table."""
    from kika.hdf5.ace_thermal import nuclidesFromPairs
    from kika.hdf5.thermal_names import THERMAL_DATA
    from .g4ndl import g4ndl_thermal_naming

    if data.format != "g4ndl":
        name = ace_table_name(str(data.details.get("zaid") or ""), data.title or "")
        nuclides = nuclidesFromPairs([(za, 0.0) for za in data.details.get("izaw") or ()])
        awr, atoms = data.awr, 1
    else:
        name = g4ndl_table_name(data.title)
        principal = g4ndl_thermal_naming(data.title)[1]
        known = THERMAL_DATA.get(name)
        nuclides = nuclidesFromPairs([(za, 0.0) for za in known.zaids]) if known else [
            principal if principal[-1:].isdigit() else f"{principal}0"]
        awr, atoms = _massRatio(principal), known.nmix if known else 1
        if awr is None:
            raise ValueError(f"kika has no mass for {principal!r}, the principal atom of {data.title}")
        report.warn(f"G4NDL does not state the mass of the atom: {awr:.6g} neutron masses, of {principal}, is kika's")
        if atoms > 1:
            report.warn(f"G4NDL gives the cross sections per atom of {principal}; they are divided by {atoms}, the "
                        f"atoms of {name}, as ACE and OpenMC give them")
    if name not in THERMAL_DATA:
        report.warn(f"{name} is not a name of OpenMC's thermal tables; a material uses it as it is written")
    return name, nuclides, awr, atoms


def _checkUnchanged(suite, data: ProcessedTSL) -> None:
    """Refuse a suite whose cross sections are no longer those of the tables it was read from."""
    from .processed import heated_label

    for index, block in enumerate(data.temperatures):
        for reaction in suite.reactions:
            form = reaction.crossSection.forms.get(heated_label(index))
            table = {"incoherent-inelastic": block.inelastic_xs,
                     "incoherent-elastic": block.incoherent and block.incoherent.xs}.get(reaction.id.label)
            if table is not None and hasattr(form, "ys") and not np.array_equal(form.ys, table):
                raise ValueError(f"the {reaction.id.label} cross section was changed after reading it: its outgoing "
                                 f"neutrons no longer go with it")


def table_suite(suite, report=None):
    """A processed thermal *suite* with OpenMC's forms, which every writer takes.

    One read from an ACE table or from G4NDL is built from the tables it came with; one that
    has the forms already is returned as it is.

    Raises
    ------
    ValueError
        If the suite is an evaluation (process it with :func:`kika.process`), or its cross
        sections were changed after reading it.
    """
    from kika.hdf5.names import EVAL_LABEL, heatedLabel, temperatureName
    from kika.hdf5.processing import aceKT
    from kika.hdf5.writer import isProcessed
    from kika.nuclear_data import model as m

    if not isinstance(suite.provenance, m.ThermalTablesProvenance):
        if not isProcessed(suite):
            raise ValueError("a thermal scattering law is processed at its temperatures first: "
                             "kika.process(path).write(directory, format)")
        return suite
    data = suite.provenance.tables
    _checkUnchanged(suite, data)
    report = report if report is not None else m.ConversionReport()
    name, nuclides, awr, atoms = _tableOf(data, report)
    out = m.ReactionSuite(evaluation=suite.evaluation, projectile="n", target=name,
                          interaction="thermalNeutronScatteringLaw")
    out.PoPs.add(m.Particle(id="n"))
    out.styles.add(m.Evaluated(label=EVAL_LABEL))
    reactions = {}
    for block in data.temperatures:
        table = block.outgoing()
        if table is None or block.inelastic_xs is None:
            raise ValueError(f"no inelastic scattering with its outgoing neutrons at {block.temperature:g} K")
        single = len(data.temperatures) == 1 and data.details.get("kt")
        kT = float(data.details["kt"]) * 1e6 if single else aceKT(block.temperature)
        label = heatedLabel(temperatureName(kT))
        if label in out.styles.labels:
            raise ValueError(f"two temperatures of {name} round to {temperatureName(kT)}, by which OpenMC names them")
        out.styles.add(m.Heated(label=label, derivedFrom=EVAL_LABEL,
                                temperature=m.PhysicalQuantity(value=kT, unit="eV/k")))
        inelastic = (m.XYs1d(xs=np.asarray(block.inelastic_energies, dtype=float),
                             ys=np.asarray(block.inelastic_xs, dtype=float) / atoms),
                     _inelasticForm(table, normalise=data.format == "g4ndl"))
        for kind, mt, forms in (("elastic", 2, _elasticForms(block, atoms)), ("inelastic", 4, inelastic)):
            if forms is None:
                continue
            if kind not in reactions:
                channel = m.OutputChannel(process=f"thermalNeutronScatteringLaw {kind}")
                channel.products.products.append(m.Product(pid="n", label="n", distribution=m.Distribution()))
                reactions[kind] = m.Reaction(id=m.ReactionId(label=kind, ENDF_MT=mt), outputChannel=channel)
            reactions[kind].crossSection[label] = forms[0]
            reactions[kind].outputChannel.products[0].distribution[label] = forms[1]
    for kind in ("elastic", "inelastic"):
        if kind in reactions:
            out.reactions.append(reactions[kind])
    out.provenance = m.Hdf5Provenance(sourceFormat=suite.provenance.sourceFormat, attributes={
        "atomic_weight_ratio": float(awr), "energy_max": float(data.emax), "nuclides": nuclides})
    out.report = suite.report
    return out


# --------------------------------------------------------------------------- forms to G4NDL

def atomsPerTable(suite) -> int:
    """The scattering atoms the table's cross sections are averaged over."""
    from kika.hdf5.thermal_names import THERMAL_DATA

    entry = THERMAL_DATA.get(suite.target)
    attributes = getattr(suite.provenance, "attributes", None) or {}
    return int(attributes.get("atoms_per_table") or (entry.nmix if entry is not None else 1))


def _trapezoid_error(energies, pdf, cdf) -> float:
    """The largest difference between *cdf* and the one the trapezoids of *pdf* give."""
    area = np.concatenate([[0.0], np.cumsum(np.diff(energies) * (pdf[1:] + pdf[:-1]) / 2)])
    return float(np.abs(area / area[-1] - cdf).max()) if area[-1] > 0.0 else 0.0


def write_g4ndl_suite(suite, root, *, overwrite: bool = False, report=None) -> List[Path]:
    """``kika.write(thermal suite, root, format="g4ndl")``: ``ThermalScattering`` files at every temperature.

    *suite* is processed: :func:`kika.hdf5.thermal_processing.processThermal`'s, or one read from
    an ACE table or an OpenMC file. The files take the name Geant4 has for the table, one for each
    isotope of its element (``u235_uo2`` and ``u238_uo2``). Cross sections are given per principal
    atom. An incoherent elastic stated by its bound cross section and Debye-Waller integral is
    tabulated as :func:`kika.tsl.ace_writer.incoherent_elastic_table` does.

    Raises
    ------
    kika.g4ndl.exceptions.G4NDLUnsupportedError
        If the outgoing energies are discrete lines, which Geant4 does not read.
    FileExistsError
        If the files are there and *overwrite* is not set.
    """
    from kika.nuclear_data import model as m

    from .ace_writer import processed_temperature, suite_temperatures
    from .g4ndl import write_g4ndl_thermal

    report = report if report is not None else m.ConversionReport()
    suite = table_suite(suite, report)
    atoms, blocks = atomsPerTable(suite), []
    for temperature in suite_temperatures(suite):
        block = processed_temperature(suite, temperature, nmix=atoms, leading=True)
        block.inelastic_xs = block.inelastic_xs * atoms
        if block.incoherent is not None:
            block.incoherent.xs = block.incoherent.xs * atoms
        if block.coherent is not None:
            block.coherent = BraggTable(edges=block.coherent.edges, s=block.coherent.s * atoms)
        # ACER's arithmetic leaves a few -1e-27 per eV where a spectrum starts; Geant4 is given the 0 they stand for.
        table = block.outgoing()
        if table.pdf is not None:
            table.pdf = [np.where((p < 0.0) & (p > -1e-12 * p.max()), 0.0, p) for p in table.pdf]
        blocks.append(block)
    data = ProcessedTSL(format="kika", name=suite.target, awr=None, temperatures=blocks,
                        emax=max(float(b.inelastic_energies[-1]) for b in blocks))
    stems = g4ndl_stems(suite.target)
    written = [path for stem in stems for path in write_g4ndl_thermal(data, root, stem, overwrite=overwrite)]
    moved = max((_trapezoid_error(e, p, c) for b in blocks if (t := b.outgoing()) is not None and t.cdf is not None
                 for e, p, c in zip(t.energies, t.pdf, t.cdf)), default=0.0)
    if moved > 1e-3:
        report.approximated(f"G4NDL holds no cumulative distribution of the outgoing energies: the one Geant4 integrates "
                            f"from the density differs by up to {moved:.2g}")
    if atoms > 1:
        report.warn(f"the cross sections are multiplied by {atoms}, the atoms of {suite.target}: Geant4 applies them "
                    f"to its principal atom alone")
    if suite.target not in G4NDL_TABLES:
        report.warn(f"Geant4 has no name for this material: a simulation reads {stems[0]} once "
                    f"G4ParticleHPThermalScatteringNames::AddThermalElement names it")
    return written
