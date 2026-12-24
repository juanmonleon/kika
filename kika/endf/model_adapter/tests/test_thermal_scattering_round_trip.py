"""MF7 into the model and back.

A TSL tape used to decode to an empty ``nuclear`` suite that said MF7 was not
covered. Now it is a ``thermalNeutronScatteringLaw`` suite whose reactions hold
the law in ``doubleDifferentialCrossSection``, and the gates are the usual two:

1. **Untouched means byte for byte**, per MF7 section, on the four committed
   TSL micro-tapes. Between them they cover LTHR = 1, 2 and 3, MT4 with a
   free-gas secondary, MT451, and both libraries' column widths.
2. **Changed means written and read back as the model said**: a scaled kernel,
   a new bound cross section, a new Debye-Waller integral.

Plus what is refused by name: LLN = 1 and alpha grids that differ between betas.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.model_adapter.tape_only import tapeOnlyData
from kika.endf.model_adapter.thermal_scattering import LLN_REFUSAL
from kika.endf.read_endf import read_endf
from kika.endf.writers.assemble import encodeTapeSections, writeEndfTape
from kika.nuclear_data.model import (TNSL_INTERACTION, CoherentElastic,
                                     FreeGasApproximation, Gridded3d,
                                     IncoherentElastic, IncoherentInelastic,
                                     PhysicalQuantity,
                                     ThermalNeutronScatteringLaw,
                                     ThermalNeutronScatteringLaw1d)

_DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
_TAPES = ("sch4", "un_elastic", "bemetal_elastic", "jeff_be_elastic")

#: ENDF's eleven-column float keeps six or seven significant digits.
RTOL = 1e-5


def _load(name):
    endf = read_endf(str(_DATA / f"micro_tsl_{name}.endf"))
    suite, report = decodeReactionSuite(endf)
    return endf, suite, report


def _form(suite, kind):
    for reaction in suite.reactions:
        form = reaction.doubleDifferentialCrossSection["eval"]
        if isinstance(form, kind):
            return reaction, form
    raise LookupError(kind.__name__)


def _mf7(suite):
    sections, report, _mat = encodeTapeSections(suite)
    return {mt: section for mf, mt, section in sections if mf == 7}, report


def _throughGnds(suite, tmp_path):
    import kika
    kika.write(suite, tmp_path / "tsl.xml", format="gnds")
    return kika.read(tmp_path / "tsl.xml")


@pytest.fixture(params=_TAPES)
def tape(request):
    return request.param


def test_a_tsl_tape_is_a_tsl_suite(tape):
    _endf, suite, report = _load(tape)
    assert suite.interaction == TNSL_INTERACTION
    assert not any("MF7" in u for u in report.unsupported)
    assert not any("no MF3" in l for l in report.losses), "a TSL tape has no MF3 by construction"
    for reaction in suite.reactions:
        form = reaction.doubleDifferentialCrossSection["eval"]
        link = reaction.crossSection["eval"]
        assert isinstance(link, ThermalNeutronScatteringLaw1d)
        assert link.href.endswith(f"{form.gndsNodeName}[@label='eval']")
        distribution = reaction.outputChannel.products[0].distribution["eval"]
        assert isinstance(distribution, ThermalNeutronScatteringLaw)
        assert distribution.href == link.href


def test_every_mf7_section_comes_back_byte_for_byte(tape):
    endf, suite, _report = _load(tape)
    written, report = _mf7(suite)
    assert sorted(written) == sorted(endf.mf[7].mt)
    for mt, section in written.items():
        assert str(section) == str(endf.mf[7].mt[mt]), f"MF7/MT{mt}"
    assert not report.losses


def test_lthr3_is_two_reactions_on_mt2(tmp_path):
    _endf, suite, _report = _load("un_elastic")
    assert [(r.label, r.ENDF_MT) for r in suite.reactions] == [
        ("coherent-elastic", 2), ("incoherent-elastic", 2)]


def test_the_s_table_is_a_staircase_on_the_bragg_edges():
    endf, suite, _report = _load("bemetal_elastic")
    _reaction, form = _form(suite, CoherentElastic)
    temperature, energy = form.S_table.grids
    flat = endf.mf[7].mt[2].coherent.table
    assert energy.interpolation.value == "flat"
    np.testing.assert_array_equal(energy.values, flat.x)
    np.testing.assert_array_equal(temperature.values, flat.temperatures)
    np.testing.assert_array_equal(form.S_table.values, flat.values)
    assert form.S_table.dependentAxis.unit == "eV*b"


def test_mt4_reads_the_b_array_into_atoms():
    endf, suite, _report = _load("sch4")
    _reaction, form = _form(suite, IncoherentInelastic)
    b = endf.mf[7].mt[4].b
    principal = form.principal
    assert principal.primaryScatterer and principal.numberPerMolecule == round(b[5])
    awr = b[2]
    assert principal.boundAtomCrossSection.value == pytest.approx(
        b[0] / b[5] * ((awr + 1) / awr) ** 2, rel=1e-15)
    assert isinstance(principal.selfScatteringKernel.kernel, Gridded3d)
    assert principal.selfScatteringKernel.symmetric is True   # LASYM = 0
    assert principal.T_effective is not None
    (secondary,) = [a for a in form.scatteringAtoms if a is not principal]
    assert isinstance(secondary.selfScatteringKernel.kernel, FreeGasApproximation)
    assert secondary.T_effective is None, "a free-gas atom carries no Teff"


def test_the_kernel_is_transposed_to_temperature_beta_alpha():
    endf, suite, _report = _load("sch4")
    _reaction, form = _form(suite, IncoherentInelastic)
    kernel = form.principal.selfScatteringKernel.kernel
    mt4 = endf.mf[7].mt[4]
    for j in (0, 17, len(mt4.blocks) - 1):
        np.testing.assert_array_equal(kernel.values[0, j, :], mt4.blocks[j].table.values[0])


def test_a_scaled_kernel_is_the_one_written():
    _endf, suite, _report = _load("sch4")
    _reaction, form = _form(suite, IncoherentInelastic)
    kernel = form.principal.selfScatteringKernel.kernel
    kernel.values = kernel.values * 1.5
    written, _report = _mf7(suite)
    reread = written[4]
    got = np.asarray([[blk.table.values[t] for blk in reread.blocks]
                      for t in range(len(reread.blocks[0].table.temperatures))])
    np.testing.assert_allclose(got, kernel.values, rtol=RTOL)


def test_a_new_bound_cross_section_recomputes_the_b_array():
    endf, suite, _report = _load("sch4")
    _reaction, form = _form(suite, IncoherentInelastic)
    old = form.principal.boundAtomCrossSection
    form.principal.boundAtomCrossSection = PhysicalQuantity(old.value * 1.1, old.unit)
    written, report = _mf7(suite)
    b = written[4].b
    assert b[0] == pytest.approx(endf.mf[7].mt[4].b[0] * 1.1, rel=1e-12)
    assert b[4] == endf.mf[7].mt[4].b[4], "B(5) has no model node and is kept"
    assert any("B array is recomputed" in a for a in report.approximations)


def test_the_b_array_awr_is_the_mass_over_the_files_own_neutron():
    """FUDGE's files state the neutron as 1.00866491574 amu; kika's constant moves AWR by 2e-10."""
    endf, suite, _report = _load("sch4")
    _reaction, form = _form(suite, IncoherentInelastic)
    neutron = 1.00866491574
    suite.PoPs.particles.get("n").mass = PhysicalQuantity(neutron, "amu")
    b = endf.mf[7].mt[4].b
    secondary = next(a for a in form.scatteringAtoms if a is not form.principal)
    form.principal.mass = PhysicalQuantity(b[2] * neutron, "amu")
    secondary.mass = PhysicalQuantity(b[8] * neutron, "amu")
    written, _report = _mf7(suite)
    assert written[4].b[2] == pytest.approx(b[2], rel=1e-14)
    assert written[4].b[8] == pytest.approx(b[8], rel=1e-14)


def test_a_new_debye_waller_integral_is_written():
    _endf, suite, _report = _load("un_elastic")
    _reaction, form = _form(suite, IncoherentElastic)
    form.DebyeWallerIntegral.ys = form.DebyeWallerIntegral.ys * 0.9
    written, _report = _mf7(suite)
    np.testing.assert_allclose(written[2].incoherent.w, form.DebyeWallerIntegral.ys, rtol=RTOL)


def test_the_model_fixed_point_through_a_whole_tape(tape, tmp_path):
    _endf, suite, _report = _load(tape)
    out = tmp_path / "written.endf"
    writeEndfTape(suite, out)
    again, report = decodeReactionSuite(read_endf(str(out)))
    assert [r.label for r in again.reactions] == [r.label for r in suite.reactions]
    for left, right in zip(suite.reactions, again.reactions):
        a = left.doubleDifferentialCrossSection["eval"]
        b = right.doubleDifferentialCrossSection["eval"]
        assert type(a) is type(b)
        if isinstance(a, CoherentElastic):
            np.testing.assert_array_equal(a.S_table.values, b.S_table.values)
        elif isinstance(a, IncoherentInelastic):
            np.testing.assert_array_equal(a.principal.selfScatteringKernel.kernel.values,
                                          b.principal.selfScatteringKernel.kernel.values)
            assert [x.pid for x in a.scatteringAtoms] == [x.pid for x in b.scatteringAtoms]


def test_a_bragg_list_of_another_length_leaves_out_its_temperature_only(tmp_path):
    from kika.endf.parsers.parse_mf7 import parse_mf7_mt
    from kika.hdf5.thermal_processing import _undefinedElasticTemperatures

    endf = read_endf(str(_DATA / "micro_tsl_bemetal_elastic.endf"))
    table = endf.mf[7].mt[2].coherent.table
    table.values[1] = table.values[1][:-1]
    source = str(endf.mf[7].mt[2])
    endf.mf[7].mt[2] = parse_mf7_mt(source.splitlines()[:-1], 2)
    assert str(endf.mf[7].mt[2]) == source
    with pytest.raises(ValueError, match="grid of"):
        endf.mf[7].mt[2].coherent.cross_section([1.0], table.temperatures[1])

    suite, report = decodeReactionSuite(endf)
    form = next(f for r in suite.reactions for f in r.doubleDifferentialCrossSection.forms.values()
                if isinstance(f, CoherentElastic))
    left = [T for i, T in enumerate(table.temperatures) if i != 1]
    assert form.temperatures.tolist() == left
    assert np.array_equal(form.cumulativeS(left[1]), table.values[2])
    assert any("lists" in w and "Bragg edges" in w for w in report.warnings)
    assert _undefinedElasticTemperatures(suite) == {table.temperatures[1]: (len(table.x) - 1, len(table.x))}
    assert any("MF7/MT2: the lists at" in line for line in tapeOnlyData(suite))
    written, _ = _mf7(suite)
    assert str(written[2]) == source
    assert str(_mf7(_throughGnds(suite, tmp_path))[0][2]) == source


def _logarithmic_tape():
    endf = read_endf(str(_DATA / "micro_tsl_sch4.endf"))
    section = endf.mf[7].mt[4]
    section._lln = 1
    section.beta_interp = [(n, 2) for n, _ in section.beta_interp]
    for block in section.blocks:
        block.table.interp = [(n, 3) for n, _ in block.table.interp]
        block.table.li = [2 for _ in block.table.li]
        block.table.values = np.log(np.maximum(block.table.values, 1e-20)).tolist()
    return endf


def test_lln1_preserves_nodes_and_transforms_interpolation_on_physical_s():
    endf = _logarithmic_tape()
    suite, report = decodeReactionSuite(endf)
    assert not any("LLN=1" in u for u in report.unsupported)
    form = next(f for r in suite.reactions for f in r.doubleDifferentialCrossSection.forms.values()
                if isinstance(f, IncoherentInelastic))
    kernel = form.principal.selfScatteringKernel.kernel
    expected = np.asarray([b.table.values for b in endf.mf[7].mt[4].blocks]).transpose(1,0,2)
    np.testing.assert_allclose(kernel.values, np.exp(expected), rtol=2e-15)
    assert str(kernel.grids[2].interpolation) == 'log-log'
    assert str(kernel.grids[1].interpolation) == 'log-lin'
    written, _ = _mf7(suite)
    assert written[4].lln == 0
    np.testing.assert_allclose(np.asarray([b.table.values for b in written[4].blocks]).transpose(1,0,2),
                               kernel.values, rtol=2e-15)
    assert written[4].blocks[0].table.interp[0][1] == 5
    assert written[4].beta_interp[0][1] == 4


def test_lln1_with_untransformed_laws_is_read_as_laws_of_s_and_written_back(tmp_path):
    endf = _logarithmic_tape()
    section = endf.mf[7].mt[4]
    section.beta_interp = [(n, 4) for n, _ in section.beta_interp]
    for block in section.blocks:
        block.table.interp = [(n, 4) for n, _ in block.table.interp]
    section.blocks[0].table.values[0][:2] = [-999.0, -1234.567]
    source = str(section)
    suite, report = decodeReactionSuite(endf)
    assert any("INT=4" in w and "2 values are S = 0, 1 of them" in w for w in report.warnings)
    _, form = _form(suite, IncoherentInelastic)
    kernel = form.principal.selfScatteringKernel.kernel
    assert kernel.values[0, 0, :2].tolist() == [0.0, 0.0]
    assert any("1 values of ln(S)" in line for line in tapeOnlyData(suite))
    assert str(kernel.grids[2].interpolation) == str(kernel.grids[1].interpolation) == "log-lin"
    written, _ = _mf7(suite)
    assert str(written[4]) == source
    assert str(_mf7(_throughGnds(suite, tmp_path))[0][4]) == source


def test_lln1_refuses_unrepresentable_interpolation_instead_of_guessing():
    endf = _logarithmic_tape()
    endf.mf[7].mt[4].blocks[0].table.interp = [(len(endf.mf[7].mt[4].blocks[0].table.x), 4)]
    for block in endf.mf[7].mt[4].blocks[1:]:
        block.table.interp = endf.mf[7].mt[4].blocks[0].table.interp.copy()
    suite, report = decodeReactionSuite(endf)
    assert any("LLN=1" in u and "interpolation" in u for u in report.unsupported)
    assert [r.ENDF_MT for r in suite.reactions] == [2]


def test_lln1_refuses_underflow_instead_of_losing_logarithmic_data():
    endf = _logarithmic_tape()
    endf.mf[7].mt[4].blocks[0].table.values[0][0] = -1000.
    _, report = decodeReactionSuite(endf)
    assert any("LLN=1" in u and "range" in u for u in report.unsupported)


def test_alpha_grids_that_differ_between_betas_are_refused():
    endf = read_endf(str(_DATA / "micro_tsl_sch4.endf"))
    block = endf.mf[7].mt[4].blocks[3]
    block.table = copy.deepcopy(block.table)
    block.table.x = [x * 1.01 for x in block.table.x]
    _suite, report = decodeReactionSuite(endf)
    assert any("differ between beta" in u for u in report.unsupported)


def test_thermal_processing_refuses_a_declared_but_missing_elastic_law(monkeypatch):
    from types import SimpleNamespace
    import kika
    from kika.hdf5.thermal_processing import processThermal
    from kika.hdf5.exceptions import HDF5FormatError
    _, suite, _ = _load("sch4")
    partial = SimpleNamespace(reactions=[r for r in suite.reactions if r.ENDF_MT != 2])
    monkeypatch.setattr(kika, "read", lambda *args, **kwargs: partial)
    with pytest.raises(HDF5FormatError, match="incomplete thermal"):
        processThermal(_DATA / "micro_tsl_sch4.endf", name="c_H_in_CH4_solid")



@pytest.mark.parametrize("mixed", [False, True])
def test_the_bragg_table_is_the_evaluation_s_up_to_the_top_energy(monkeypatch, mixed):
    from types import SimpleNamespace as NS
    from kika.nuclear_data import model as m
    import kika.hdf5.thermal_processing as processing
    edges=np.array([.01,.1,.2,.3,5.,6.]);factors=np.array([0.,1.,1.,1.+1e-9,2.,3.])
    grid=NS(interpolation=m.Interpolation.flat)
    coherent=NS(temperatures=[300.],braggEdges=lambda:edges,cumulativeS=lambda T:factors,S_table=NS(grids=[None,grid]))
    incoherent=NS(debyeWaller=lambda T:2.,boundAtomCrossSection=NS(convertedTo=lambda u:NS(value=4.)))
    inelastic=NS(principal=NS(numberPerMolecule=1))
    laws={m.CoherentElastic:coherent,m.IncoherentElastic:incoherent if mixed else None,m.IncoherentInelastic:inelastic}
    monkeypatch.setattr(processing,"_law",lambda suite,cls:laws[cls])
    monkeypatch.setattr(processing,"inelasticEmax",lambda suite:5.)
    xs,distribution=processing._evaluatedElastic(NS(),300.,m.ConversionReport(),nmix=2)
    assert isinstance(distribution,m.MixedElasticMC if mixed else m.CoherentElasticMC)
    table=xs.functions[0] if mixed else xs
    assert np.array_equal(table.braggEdges,edges[[1,3,4]])
    assert np.array_equal(table.structureFactors,factors[[1,3,4]]/2)
    grid.interpolation=m.Interpolation.linlin
    with pytest.raises(processing.HDF5FormatError,match="needs the histogram"):
        processing._evaluatedElastic(NS(),300.,m.ConversionReport(),nmix=2)


@pytest.mark.parametrize("declared, expected, told", [(163.627, 81.8135, False), (3.00898 / 1.53361 * 81.8135, 80.26, False),
                                                      (81.744, 81.744, True)])
def test_the_incoherent_elastic_is_given_for_one_atom(declared, expected, told):
    from types import SimpleNamespace as NS
    from kika.hdf5.thermal_processing import _evaluatedElastic
    from kika.nuclear_data import model as m
    _, suite, _ = _load("sch4")
    forms = [f for r in suite.reactions for f in r.doubleDifferentialCrossSection.forms.values()]
    principal = next(f for f in forms if isinstance(f, m.IncoherentInelastic)).principal
    principal.numberPerMolecule = 2
    principal.boundAtomCrossSection = m.PhysicalQuantity(81.8135, "b")
    next(f for f in forms if isinstance(f, m.IncoherentElastic)).boundAtomCrossSection = m.PhysicalQuantity(declared, "b")
    report = m.ConversionReport()
    xs, _ = _evaluatedElastic(suite, 22.0, report)
    assert xs.boundCrossSection == pytest.approx(expected, rel=1e-4)
    assert any("that of one atom" in w for w in report.warnings) is told


def test_lln1_distinguishes_invalid_log_ordinate_domain_from_valid_unsupported_law():
    invalid = _logarithmic_tape()
    section = invalid.mf[7].mt[4]
    for block in section.blocks:
        block.table.interp = [(len(block.table.x), 4)]
    _, report = decodeReactionSuite(invalid)
    assert any("source interpolation domain is invalid" in message for message in report.unsupported)
    for block in section.blocks:
        block.table.values = np.ones_like(block.table.values).tolist()
    _, report = decodeReactionSuite(invalid)
    assert any("exactly as a GNDS" in message for message in report.unsupported)
    assert not any("domain is invalid" in message for message in report.unsupported)
