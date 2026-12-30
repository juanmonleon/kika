"""Processed thermal tables between ACE, OpenMC's HDF5 and G4NDL, and the processing from GNDS."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

import kika
from kika.hdf5.thermal_names import THERMAL_DATA
from kika.nuclear_data import model as m
from kika.tsl import read_tsl
from kika.tsl.g4ndl import write_g4ndl_thermal
from kika.tsl.processed import (BraggTable, IncoherentElasticTable, OutgoingTable, ProcessedTemperature, ProcessedTSL)
from kika.tsl.tables import G4NDL_TABLES, table_suite

DATA = Path(kika.__file__).parent
GRAPHITE, H2O, ZRH = (DATA / "hdf5" / "tests" / "data" / f"{n}.h5" for n in ("c_Graphite", "c_H_in_H2O", "c_H_in_ZrH"))
CH4 = DATA / "endf" / "tests" / "data" / "micro_tsl_sch4.endf"


def _datasets(path):
    with h5py.File(path) as f:
        out = {}
        f.visititems(lambda name, node: out.update({name: node[()]}) if isinstance(node, h5py.Dataset) else None)
        return out


def _same(a, b, rtol):
    a, b = _datasets(a), _datasets(b)
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_allclose(b[name], a[name], rtol=rtol, atol=1e-30, err_msg=name)


def _converted(source, folder, fmt, **options):
    entry, = kika.convert([source], folder, format=fmt, **options).files
    assert entry["error"] is None, entry["error"]
    return Path(entry["target"]["output"]), entry


def _g4ndl(root, name, sigma_points=7, fs_points=3, temperatures=(296.0,)):
    """A G4NDL material as those Geant4 distributes: σ on a finer grid than the outgoing neutrons."""
    blocks = []
    for t in temperatures:
        fine, coarse = np.geomspace(1e-5, 4.0, sigma_points), np.geomspace(1e-5, 4.0, fs_points)
        e = np.linspace(0.0, 1.0, 5)
        p = np.array([0.0, 1.2, 1.4, 1.4, 0.0])
        mu = np.tile(np.linspace(-0.875, 0.875, 8), (5, 1))
        table = OutgoingTable(kind="continuous", incident=coarse, energies=[e] * fs_points, pdf=[p] * fs_points,
                              cosines=[mu] * fs_points)
        block = ProcessedTemperature(temperature=t, outgoing_kind="continuous", inelastic_energies=fine,
                                     inelastic_xs=30.0 + 6.0 * np.sin(np.arange(sigma_points)))
        block._outgoing = table
        blocks.append(block)
    write_g4ndl_thermal(ProcessedTSL(format="kika", name=name, awr=None, temperatures=blocks, emax=4.0), root, name)
    return Path(root) / "ThermalScattering" / name


@pytest.mark.parametrize("source", [GRAPHITE, H2O], ids=lambda p: p.stem)
def test_a_table_comes_back_from_ace_as_openmc_has_it(tmp_path, source):
    ace, _ = _converted(source, tmp_path / "a", "ace")
    back, entry = _converted(ace, tmp_path / "h", "hdf5")
    assert back.name == source.name
    _same(source, back, 2e-9)
    assert not any(entry["stages"][s]["lost"] for s in entry["stages"] if entry["stages"][s])


def test_the_forms_of_an_ace_table_are_those_openmc_reads_from_it(tmp_path):
    """``thermalForms`` transcribes ``openmc.data.ThermalScattering.from_ace``: a second way to the same numbers."""
    from kika.hdf5.ace_thermal import readAceTable, thermalForms
    ace, _ = _converted(GRAPHITE, tmp_path, "ace")
    suite, forms = table_suite(kika.read(ace)), thermalForms(readAceTable(ace))
    inelastic = next(r for r in suite.reactions if r.ENDF_MT == 4)
    (label, form), = inelastic.outputChannel.products[0].distribution.forms.items()
    np.testing.assert_allclose(inelastic.crossSection[label].ys, forms[0].ys, rtol=1e-12)
    assert len(form.energy.function1ds) == len(forms[1].energy.function1ds) == 4
    for mine, theirs in zip(form.energy.function1ds, forms[1].energy.function1ds):
        for part in ("xs", "pdf", "cdf"):
            np.testing.assert_allclose(getattr(mine, part), getattr(theirs, part), rtol=1e-12)


def test_an_exact_incoherent_elastic_is_tabulated_for_ace(tmp_path):
    """OpenMC's file states σ_b and the Debye-Waller integral; ACE has σ(E) and equiprobable cosines."""
    ace, _ = _converted(ZRH, tmp_path / "a", "ace")
    back, _ = _converted(ace, tmp_path / "h", "hdf5")
    stated, table = _datasets(ZRH), _datasets(back)
    bound, w = stated["c_H_in_ZrH/1000K/elastic/xs"][0], stated["c_H_in_ZrH/1000K/elastic/distribution/debye_waller"]
    e, xs = table["c_H_in_ZrH/1000K/elastic/xs"]
    np.testing.assert_allclose(xs, bound / 2 * -np.expm1(-4 * e * w) / (2 * e * w), rtol=1e-6)


def test_the_cross_section_of_g4ndl_is_per_principal_atom(tmp_path):
    """OpenMC and ACE share it among the scattering atoms: six C and six H of benzene, one of each two."""
    assert THERMAL_DATA["c_C6H6"].nmix == 2
    source = _g4ndl(tmp_path / "g", "h_benzen")
    hdf5, _ = _converted(source, tmp_path / "h", "hdf5")
    stated = read_tsl(tmp_path / "g", member="h_benzen").processed.temperatures[0]
    np.testing.assert_allclose(_datasets(hdf5)["c_C6H6/296K/inelastic/xs"][1], stated.inelastic_xs / 2, rtol=1e-7)
    again, entry = _converted(hdf5, tmp_path / "b", "g4ndl")
    assert again.name == "h_benzen"
    back = read_tsl(tmp_path / "b", member="h_benzen").processed.temperatures[0]
    np.testing.assert_allclose(back.inelastic_energies, stated.inelastic_energies, rtol=1e-7)
    np.testing.assert_allclose(back.inelastic_xs, stated.inelastic_xs, rtol=1e-6)
    np.testing.assert_allclose(back.outgoing().pdf[0], np.array([0, 1.2, 1.4, 1.4, 0]), rtol=1e-6)


def test_ace_takes_the_cross_section_at_the_incident_energies_and_says_so(tmp_path):
    source = _g4ndl(tmp_path / "g", "h_zrh")
    ace, entry = _converted(source, tmp_path / "a", "ace")
    table = kika.read(ace).provenance.tables.temperatures[0]
    stated = read_tsl(tmp_path / "g", member="h_zrh").processed.temperatures[0]
    assert len(table.inelastic_xs) == 3
    np.testing.assert_allclose(table.inelastic_xs, stated.inelastic_xs[[0, 3, 6]], rtol=1e-6)
    assert "fewer than the source has" in str(entry["stages"])


def test_an_element_is_written_for_each_isotope_geant4_asks_for(tmp_path):
    hdf5, _ = _converted(_g4ndl(tmp_path / "g", "u235_uo2"), tmp_path / "h", "hdf5")
    assert hdf5.name == "c_U_in_UO2.h5"
    kika.write(kika.read(hdf5), tmp_path / "b", format="g4ndl")
    folder = tmp_path / "b" / "ThermalScattering" / "Inelastic" / "FS"
    assert sorted(p.name for p in folder.iterdir()) == ["u235_uo2.z", "u238_uo2.z"]
    stems = [stem for names in G4NDL_TABLES.values() for stem in names]
    assert len(stems) == len(set(stems))


def test_every_temperature_goes_and_one_can_be_chosen(tmp_path):
    source = _g4ndl(tmp_path / "g", "h_zrh", temperatures=(296.0, 400.0))
    hdf5, _ = _converted(source, tmp_path / "h", "hdf5")
    with h5py.File(hdf5) as f:
        assert sorted(f["c_H_in_ZrH/kTs"]) == ["296K", "400K"]
    plan, = kika.conversion_plan([source], "ace")
    assert plan["temperatures"] == [296.0, 400.0]
    ace, _ = _converted(source, tmp_path / "a", "ace", temperatures=400.0)
    assert kika.read(ace).provenance.tables.temperatures[0].temperature == pytest.approx(400.0, abs=0.1)


def test_cross_sections_changed_after_reading_are_not_written_as_the_old_ones(tmp_path):
    ace, _ = _converted(GRAPHITE, tmp_path, "ace")
    suite = kika.read(ace)
    form = next(iter(next(r for r in suite.reactions if r.ENDF_MT == 4).crossSection.forms.values()))
    form.ys = np.asarray(form.ys) * 1.1
    with pytest.raises(ValueError):
        kika.write(suite, tmp_path / "x.h5", format="hdf5")


def test_g4ndl_says_when_its_density_does_not_give_the_cumulative(tmp_path):
    """The fixture keeps 12 outgoing energies of each table, so the trapezoids are 9 % off."""
    _, entry = _converted(GRAPHITE, tmp_path, "g4ndl")
    assert "no cumulative distribution" in str(entry["stages"])


def test_processing_a_gnds_law_gives_what_its_tape_gives(tmp_path, monkeypatch):
    from kika.processing import thermal
    # Tables with no incident energy added, which take seconds: what is compared is where the numbers come from.
    for tolerance in ("SIGMA_TOL", "SPECTRUM_TOL", "ANGLE_TOL", "COSINE_TOL"):
        monkeypatch.setattr(thermal, tolerance, 1e3)
    gnds, files = tmp_path / "ch4.gnds.xml", []
    kika.convert(CH4, gnds)
    for k, source in enumerate((CH4, gnds)):
        run = kika.process(source, name="c_H_in_CH4_solid")
        assert run.stages[0].status == "done", run.stages[0]
        files.append(run.write(tmp_path / str(k), ["ace", "hdf5", "g4ndl"]))
    a, b = files
    assert [p.name for p in a] == [p.name for p in b]
    assert a[0].read_text().splitlines()[2:] == b[0].read_text().splitlines()[2:]
    _same(a[1], b[1], 0)
    assert any(p.name == "h_s_ch4.z" for p in a)


def test_the_data_checks_of_a_report_read_gnds_as_gnds(tmp_path):
    """They took it for a tape, and every report from GNDS said that MF1/MT451 was missing."""
    from kika.endf.processing_report import _evaluation_check
    gnds = tmp_path / "ch4.gnds.xml"
    kika.convert(CH4, gnds)
    status, _, items = _evaluation_check(gnds)
    assert not [i for i in items if i.startswith("Defect")] and any("GNDS translation" in i for i in items)
