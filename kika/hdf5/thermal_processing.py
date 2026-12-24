"""A thermal scattering evaluation → the processed suite the thermal encoder writes.

As OpenMC's ``ThermalScattering.from_njoy`` builds its official files
(``thermal.py:966-1038``, ``njoy.py:595-760``), without NJOY:

- the **inelastic** part from the scattering law
  (:func:`kika.processing.thermal.inelasticTables`): continuous outgoing
  energies with 32 to 256 equiprobable cosines (ACER ``iwt=2``), on THERMR's incident
  grid with the nodes its reading needs, at each temperature the evaluation tabulates;
- the **elastic** part from the evaluation (``use_endf_data``): σ_b and W'(T)
  of MF7/MT2 for an incoherent one (``IncoherentElasticXS``), the Bragg
  edges and the cumulative structure factors at the temperature for a
  coherent one, both for a mixed one.

A table name of OpenMC's registry (``kika.hdf5.thermal_names``) brings the nuclides
the table applies to; any other name needs them from the caller. The atoms a table
is per come from the scattering law.

With ``ThermalInelasticOptions(iinc=1)`` the table is THERMR's **free gas** of
a nuclide instead (:func:`kika.processing.thermal.freeGasTables`): the input is
the nuclide's neutron tape, the cross section its elastic broadened by kika to
each temperature (as THERMR copies BROADR's MT2), no elastic part, and the
name is the caller's (it is not in OpenMC's registry).
"""
from __future__ import annotations

import re
from typing import List

import numpy as np

from .exceptions import HDF5FormatError
from .names import EVAL_LABEL, heatedLabel, temperatureName

__all__ = ["processThermal"]


def _m():
    from kika.nuclear_data import model

    return model


def _law(suite, kind):
    m = _m()
    for reaction in suite.reactions:
        ddcs = reaction.doubleDifferentialCrossSection
        if ddcs is None:
            continue
        for form in ddcs.forms.values():
            if isinstance(form, kind):
                return form
    return None


def _evaluationTemperatures(suite) -> List[float]:
    m = _m()
    law = _law(suite, m.IncoherentInelastic)
    if law is None:
        raise HDF5FormatError("the thermal evaluation has no incoherent inelastic law")
    kernel = law.principal.selfScatteringKernel.kernel
    grid = kernel.grids[0]
    from kika.nuclear_data.model.units import conversion_factor

    return [float(t) * conversion_factor(grid.unit or "K", "K") for t in grid.values]


def processThermal(thermal, neutron=None, *, name: str, nuclides=None, temperatures=None,
                   useEndfData: bool = True, report=None, options=None, workers=None):
    """The processed thermal suite of the evaluation at ``thermal`` (path).

    The incoherent inelastic tables are kika's (``kika.processing.thermal.inelasticTables``,
    THERMR + ACER); the elastic comes from the evaluation, as
    OpenMC's ``from_njoy`` takes it with ``use_endf_data``: incoherent from
    σ_b and the Debye-Waller integral, coherent from the Bragg edges and the
    cumulative structure factors at the temperature. The suite is returned and
    nothing is written to disk.

    Parameters
    ----------
    thermal
        Path of the thermal scattering evaluation (ENDF or GNDS). With
        ``options.iinc == 1`` (free gas) it is instead the neutron tape of the
        nuclide.
    neutron
        Path of the principal nuclide's neutron tape. Its atomic weight ratio is
        the table's header AWR, as ACER takes it (graphite 11.89365, where the
        scattering law's B(3) is 11.898). Without it the header carries B(3). Not
        used for free gas.
    name
        The table's name. One of OpenMC's thermal registry (``c_H_in_H2O``)
        brings its nuclides; any other needs *nuclides*, except for free gas.
    nuclides
        The nuclides the table applies to (``["Zr90"]``, ``["C0", "C12", "C13"]``),
        which no section of the evaluation states. ``None`` takes the registry's
        for *name*. Not used for free gas.
    temperatures
        Temperatures in K. By default every temperature the evaluation defines (one whose
        coherent elastic list does not match the Bragg edges is left out with a warning);
        for free gas they are required. Each is named and valued as
        :func:`kika.hdf5.processing.aceKT` gives (kT in eV).
    useEndfData
        Accepted and not read. Outside free gas the elastic part always comes
        from the evaluation; for free gas there is none.
    report
        A ``ConversionReport`` to fill; ``None`` makes a new one. It is set as the
        result's ``report``.
    options
        A ``ThermalInelasticOptions``; ``None`` is its default. ``iinc=1`` selects
        the free-gas table (THERMR ``iinc=1`` and ACER) of the nuclide on the
        neutron tape, with the cross section its elastic broadened by kika to each
        temperature and no elastic part; its ``emax`` (default 10 eV) is the upper
        energy of the table.
    workers
        Threads for the incident energies, replacing ``options.workers`` when
        given; as for :func:`kika.hdf5.processing.processSuite`. The tables do not
        depend on it.

    Returns
    -------
    ReactionSuite
        Interaction ``thermalNeutronScatteringLaw``, with an ``elastic`` (MT2) and
        an ``inelastic`` (MT4) reaction and a ``heated_<T>`` style per temperature.
        Only ``inelastic`` is present for free gas, and when the evaluation has
        neither a coherent nor an incoherent elastic law.

    Raises
    ------
    HDF5FormatError
        If ``name`` is not in the registry and no *nuclides* are given (not free
        gas), or one is not a nuclide name; the evaluation declares
        MF7/MT2 but its elastic law was not decoded; it has no incoherent inelastic
        law; a coherent elastic is not tabulated at a requested temperature; for
        free gas, no temperatures are given; or a tape has no MF1/MT451.
    """
    m = _m()
    import dataclasses

    import kika
    from kika.processing.thermal import ThermalInelasticOptions, inelasticTables
    from .ace_thermal import nuclidesFromPairs
    from .processing import aceKT
    from .thermal_names import THERMAL_DATA

    report = report if report is not None else m.ConversionReport()
    if workers is not None:
        options = dataclasses.replace(options or ThermalInelasticOptions(), workers=workers)
    if options is not None and options.iinc == 1:
        return _processFreeGas(thermal, name=name, temperatures=temperatures, report=report,
                               options=options)
    if nuclides is not None:
        nuclides = [nuclides] if isinstance(nuclides, str) else list(nuclides)
        bad = [n for n in nuclides if not re.fullmatch(r"[A-Z][a-z]?\d+", str(n))]
        if bad or not nuclides:
            raise HDF5FormatError(f"nuclides= takes names such as 'H1' or 'C0'; got {bad or nuclides}")
    elif name in THERMAL_DATA:
        nuclides = nuclidesFromPairs([(z, 0.0) for z in THERMAL_DATA[name].zaids])
    else:
        raise HDF5FormatError(f"{name!r} is not in OpenMC's thermal registry, and the evaluation does not say "
                              f"which nuclides its table applies to: pass them as nuclides=['H1', ...]")
    tsl = kika.read(str(thermal), covariances=False)
    # The low-level ENDF reader can report a malformed MT2 and continue with
    # MT4. A valid inelastic kernel must not hide the missing elastic physics.
    if (_declaresElastic(thermal) and _law(tsl, m.CoherentElastic) is None
            and _law(tsl, m.IncoherentElastic) is None):
        raise HDF5FormatError("the evaluation declares MF7/MT2 but its elastic law "
                              "was not decoded; refusing an incomplete thermal file")
    inelastic = _law(tsl, m.IncoherentInelastic)
    if inelastic is None:
        issues = getattr(getattr(tsl, "report", None), "unsupported", [])
        detail = "; decoder: " + "; ".join(issues[:3]) if issues else ""
        raise HDF5FormatError("the thermal evaluation has no incoherent inelastic law" + detail)
    atoms = _atomsPerTable(inelastic)
    temps = [float(t) for t in (temperatures or _evaluationTemperatures(tsl))]
    if not temperatures:
        undefined = _undefinedElasticTemperatures(tsl)
        for T in undefined:
            report.warn(f"{T:g} K is not processed: the coherent elastic list of that temperature "
                        f"has {undefined[T][0]} values for {undefined[T][1]} Bragg edges")
        temps = [T for T in temps if T not in undefined]
    awr = _principalAwr(tsl, inelastic)
    incoherent = _law(tsl, m.IncoherentElastic)
    # The table's AWR is ACER's: the principal nuclide's, read from its neutron
    # tape (graphite 11.89365, Zr 89.1324), where the scattering law's B(3)
    # differs (11.898, 90.436). THERMR computes with B(3).
    headerAwr = _tapeAwr(neutron) if neutron is not None else awr
    suite = m.ReactionSuite(evaluation=tsl.evaluation or "", projectile="n", target=name,
                            interaction="thermalNeutronScatteringLaw")
    suite.PoPs.add(m.Particle(id="n"))
    suite.styles.add(m.Evaluated(label=EVAL_LABEL))
    reactions = {}
    energyMax = None
    for T in temps:
        kT = aceKT(T)
        label = heatedLabel(temperatureName(kT))
        suite.styles.add(m.Heated(label=label, derivedFrom=EVAL_LABEL,
                                  temperature=m.PhysicalQuantity(value=kT, unit="eV/k")))
        inXs, inDist, energyMaxT = inelasticTables(inelastic, T, nmix=atoms, awr=awr, report=report,
                                                   debyeWaller=incoherent.debyeWaller(T) if incoherent else None,
                                                   options=options or ThermalInelasticOptions())
        elXs, elDist = _evaluatedElastic(tsl, T, report, atoms)
        for kind, mt, xs, dist in (("elastic", 2, elXs, elDist), ("inelastic", 4, inXs, inDist)):
            if xs is None:
                continue
            reaction = reactions.get(kind)
            if reaction is None:
                product = m.Product(pid="n", label="n", distribution=m.Distribution())
                channel = m.OutputChannel(process=f"thermalNeutronScatteringLaw {kind}")
                channel.products.products.append(product)
                reaction = reactions[kind] = m.Reaction(id=m.ReactionId(label=kind, ENDF_MT=mt),
                                                        outputChannel=channel)
            reaction.crossSection[label] = xs
            reaction.outputChannel.products[0].distribution[label] = dist
        if energyMax is None:
            energyMax = energyMaxT
    for kind in ("elastic", "inelastic"):
        if kind in reactions:
            suite.reactions.append(reactions[kind])
    suite.provenance = m.Hdf5Provenance(attributes={
        # The ACE header's AWR, written with six decimals (ACER's f12.6).
        "atomic_weight_ratio": round(float(headerAwr), 6), "energy_max": float(energyMax),
        "nuclides": nuclides, "atoms_per_table": atoms})
    report.warn("thermal inelastic by kika (NJOY THERMR's calcem and ACER's iwt=2, translated); "
                "elastic from the evaluation (use_endf_data)")
    suite.report = report
    return suite


def _processFreeGas(path, *, name: str, temperatures, report, options):
    """THERMR ``iinc=1`` + ACER for the nuclide on the neutron tape ``path``."""
    m = _m()
    from kika.endf.process import ProcessingPlan, process_endf
    from kika.processing.thermal import freeGasTables
    from .ace_thermal import nuclidesFromPairs
    from .processing import aceKT

    if not temperatures:
        raise HDF5FormatError("a free-gas table needs its temperatures: there is no scattering "
                              "law on a neutron tape to take them from")
    temps = [float(t) for t in temperatures]
    awr = _tapeAwr(path)
    za = _tapeZa(path)
    processed = process_endf(str(path), ProcessingPlan(temperatures=tuple(temps), urr=False,
                                                       workers=options.workers))
    emax = options.emax if options.emax is not None else 10.0
    suite = m.ReactionSuite(evaluation="", projectile="n", target=name,
                            interaction="thermalNeutronScatteringLaw")
    suite.PoPs.add(m.Particle(id="n"))
    suite.styles.add(m.Evaluated(label=EVAL_LABEL))
    product = m.Product(pid="n", label="n", distribution=m.Distribution())
    channel = m.OutputChannel(process="thermalNeutronScatteringLaw inelastic")
    channel.products.products.append(product)
    reaction = m.Reaction(id=m.ReactionId(label="inelastic", ENDF_MT=4), outputChannel=channel)
    energyMax = None
    for T in temps:
        kT = aceKT(T)
        label = heatedLabel(temperatureName(kT))
        suite.styles.add(m.Heated(label=label, derivedFrom=EVAL_LABEL,
                                  temperature=m.PhysicalQuantity(value=kT, unit="eV/k")))
        xs, dist, energyMaxT = freeGasTables(awr, T, processed.cross_sections(T)[2], elastic0K=processed.cross_sections()[2],
                                             emax=emax, options=options, report=report)
        reaction.crossSection[label] = xs
        product.distribution[label] = dist
        if energyMax is None:
            energyMax = energyMaxT
    suite.reactions.append(reaction)
    suite.provenance = m.Hdf5Provenance(attributes={
        "atomic_weight_ratio": round(float(awr), 6), "energy_max": float(energyMax),
        "nuclides": nuclidesFromPairs([(za, 0.0)])})
    report.warn("thermal free gas by kika (analytic free-gas law, corrected singularity and tails, consistent PDF/CDF; cross section the elastic "
                "broadened by kika)")
    suite.report = report
    return suite


def _tapeZa(path) -> int:
    """MF1/MT451's ZA (the HEAD record's C1) of an ENDF tape."""
    import re

    with open(path, errors="replace") as handle:
        for line in handle:
            if len(line) >= 75 and line[70:72].strip() == "1" and line[72:75].strip() == "451":
                field = line[0:11].strip()
                match = re.fullmatch(r"([+-]?[\d.]+)([+-]\d+)", field)
                return int(round(float(f"{match.group(1)}e{match.group(2)}") if match else float(field)))
    raise HDF5FormatError(f"no MF1/MT451 in {path}")


def _tapeAwr(path) -> float:
    """MF1/MT451's AWR (the HEAD record's C2) of an ENDF tape."""
    import re

    with open(path, errors="replace") as handle:
        for line in handle:
            if len(line) >= 75 and line[70:72].strip() == "1" and line[72:75].strip() == "451":
                field = line[11:22].strip()
                match = re.fullmatch(r"([+-]?[\d.]+)([+-]\d+)", field)
                return float(f"{match.group(1)}e{match.group(2)}") if match else float(field)
    raise HDF5FormatError(f"no MF1/MT451 in {path}")


def _atomsPerTable(law) -> int:
    """Atoms whose scattering S(α, β) holds per principal atom: its own and those of the SCT secondaries."""
    m = _m()
    principal = law.principal
    held = principal.numberPerMolecule + sum(
        a.numberPerMolecule for a in law.scatteringAtoms
        if a is not principal and isinstance(a.selfScatteringKernel.kernel, m.SCTApproximation))
    atoms, rest = divmod(held, principal.numberPerMolecule)
    if rest:
        raise HDF5FormatError(f"{held} scattering atoms for {principal.numberPerMolecule} principal ones: "
                              f"the table has no whole number of atoms")
    return int(atoms)


def _principalAwr(tsl, law) -> float:
    """The principal atom's mass ratio as the tape states it (B(3)), else its mass."""
    from kika._constants import NEUTRON_MASS_AMU

    fields = getattr(getattr(tsl, "provenance", None), "headerFields", None) or {}
    for key in ("mf7", "MF7"):
        block = fields.get(key)
        if isinstance(block, dict) and block.get("b"):
            return float(block["b"][2])
    return float(law.principal.mass.convertedTo("amu").value) / NEUTRON_MASS_AMU


def inelasticEmax(tsl) -> float:
    m = _m()
    return float(_law(tsl, m.IncoherentInelastic).principal.e_max.convertedTo("eV").value)


def _undefinedElasticTemperatures(suite) -> dict:
    """``{T: (values, edges)}`` of the coherent elastic lists that do not match the Bragg grid of their tape."""
    from kika.endf.model_adapter.thermal_scattering import MF7_KEY

    found = {}
    for reaction in suite.reactions:
        header = getattr(reaction.provenance, "headerFields", None) or {}
        book = header.get(MF7_KEY, {})
        for _, T, _, row in book.get("short", ()):
            found[float(T)] = (len(row), book["decoded"][1])
    return found


def _braggTable(coherent, T: float, emax: float, nmix: int = 1):
    """The evaluation's Bragg edges up to ``emax`` (eV) where S(E, T) grows, and the cumulative factors per atom."""
    law = coherent.S_table.grids[1].interpolation
    if law is not _m().Interpolation.flat:
        raise HDF5FormatError(f"the coherent elastic S(E) is interpolated {law.value}; a Bragg table needs the histogram")
    edges = np.asarray(coherent.braggEdges(), dtype=float)
    cumulative = np.asarray(coherent.cumulativeS(T), dtype=float)
    keep = (np.diff(cumulative, prepend=0.0) > 0) & (edges <= emax)
    return edges[keep], cumulative[keep] / nmix


def _incoherentBound(tsl, incoherent, report) -> float:
    """The bound cross section of the incoherent elastic for one principal atom, in b.

    MF7/MT2 gives SB for the M0 principal atoms of the molecule. An SB that is already the bound cross section
    of one atom in the same tape's MF7/MT4 is taken as it is.
    """
    m = _m()
    declared = float(incoherent.boundAtomCrossSection.convertedTo("b").value)
    principal = _law(tsl, m.IncoherentInelastic).principal
    count = int(principal.numberPerMolecule)
    if count == 1:
        return declared
    perAtom = float(principal.boundAtomCrossSection.convertedTo("b").value)
    if _law(tsl, m.CoherentElastic) is None and abs(declared / perAtom - 1) <= 0.05:
        report.warn(f"the bound cross section of the incoherent elastic, {declared:g} b, is that of one atom and not "
                    f"of the {count} of the molecule (MF7/MT4 gives {perAtom:g} b per atom): taken as it is")
        return declared
    return declared / count


def _evaluatedElastic(tsl, T: float, report, nmix: int = 1):
    """The evaluation's elastic at ``T`` as processed forms: ``(xs, distribution)`` or Nones."""
    m = _m()
    coherent = _law(tsl, m.CoherentElastic)
    incoherent = _law(tsl, m.IncoherentElastic)
    inc = coh = None
    if incoherent is not None:
        W = incoherent.debyeWaller(float(T))
        sigma = _incoherentBound(tsl, incoherent, report)
        inc = (m.IncoherentElasticXS(boundCrossSection=sigma, debyeWaller=W),
               m.IncoherentElasticMC(debyeWaller=W))
    if coherent is not None:
        match = [t for t in coherent.temperatures if abs(t - T) < 0.05]
        if not match:
            raise HDF5FormatError(f"the coherent elastic is not tabulated at {T} K")
        edges, factors = _braggTable(coherent, match[0], inelasticEmax(tsl), nmix)
        coh = (m.CoherentElasticXS(braggEdges=edges, structureFactors=factors),
               m.CoherentElasticMC())
    if coh and inc:
        return (m.SumOfFunctions(functions=[coh[0], inc[0]]),
                m.MixedElasticMC(coherent=coh[1], incoherent=inc[1]))
    return coh or inc or (None, None)


def _declaresElastic(path) -> bool:
    """Presence of MF7/MT2 in an ENDF source, only as a completeness guard.

    Numerical values still come exclusively from the model. GNDS sources
    have no ENDF directory and are not scanned as ENDF records.
    """
    with open(path, errors="replace") as handle:
        first = handle.readline()
        if first.lstrip("\ufeff \t\r\n").startswith("<"):
            return False
        for line in handle:
            if (len(line) >= 75 and line[70:72].strip() == "7"
                    and line[72:75].strip() == "2"):
                return True
    return False


def _matOf(path) -> int:
    with open(path, errors="replace") as handle:
        for line in handle:
            if len(line) >= 75 and line[70:72].strip() == "1" and line[72:75].strip() == "451":
                return int(line[66:70])
    raise HDF5FormatError(f"no MF1/MT451 in {path}")
