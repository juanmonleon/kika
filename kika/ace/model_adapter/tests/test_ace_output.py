"""Processing → ACE: ``EndfProcessing.write_ace``, ``kika.write(format="ace")`` and the xsdir line.

A table of kika's processing is one temperature of the processed suite the
OpenMC writer takes, written by ``encodeAce`` with ACER's conventions and read
back in strict mode before it replaces a file.
"""
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import kika
from kika.ace import read_ace
from kika.endf import PROCESSING_REJECTION_CATEGORIES, ProcessingOutputError, ProcessingPlan, process_endf

TAPE = Path(__file__).resolve().parents[3] / "endf/tests/data/micro_fe56_structural.endf"
TEMPERATURES = (293.6, 900.0)


@pytest.fixture(scope="module")
def run():
    return process_endf(TAPE, ProcessingPlan(temperatures=TEMPERATURES, workers=1))


@pytest.fixture(scope="module")
def written(run, tmp_path_factory):
    directory = tmp_path_factory.mktemp("ace")
    return directory, run.write_ace(directory)


def test_one_table_per_temperature_named_by_zaid_and_suffix(written):
    directory, paths = written
    assert [p.name for p in paths] == ["26056.02c", "26056.09c"]
    for path, T in zip(paths, TEMPERATURES):
        ace = read_ace(str(path), strict=True)
        assert ace.header.zaid == 26056
        assert ace.header.temperature == pytest.approx(T * 8.617333262e-11, rel=1e-6)
        assert ace.header.matid == 2631
        assert [int(m) for m in ace.reaction_mt_data.incident_neutron] == [102, 444]


def test_the_xsdir_names_each_table_once(written, run):
    directory, paths = written
    lines = (directory / "xsdir").read_text().splitlines()
    assert [line.split()[0] for line in lines] == ["26056.02c", "26056.09c"]
    assert lines[0].split()[2] == "26056.02c"
    with pytest.raises(ProcessingOutputError) as caught:
        run.write_ace(directory, temperatures=900.0)
    assert caught.value.category == "ace-table-exists"
    run.write_ace(directory, temperatures=900.0, replace=True)
    assert len((directory / "xsdir").read_text().splitlines()) == 2


def test_the_write_stage_reports_the_tables(written, run):
    write = [s for s in run.stages if s.stage == "write" and s.status == "done"][0]
    assert write.details["format"] == "ace"
    assert [Path(p).name for p in write.details["files"]] == ["26056.02c", "26056.09c"]
    tabulated = run._processed[1]
    said = [*tabulated.losses, *tabulated.approximations, *tabulated.warnings]
    assert said and set(write.details["notes"]) >= set(said)
    check = next(c for c in run.report_document().to_dict()["checks"] if c["id"] == "notes" and c["stage"] == "write")
    assert set(check["items"]) >= set(said)


def test_a_temperature_not_broadened_is_refused(run, tmp_path):
    with pytest.raises(ProcessingOutputError) as caught:
        run.write_ace(tmp_path, temperatures=600.0)
    assert caught.value.category == "ace-temperature-not-processed"


def test_an_extension_names_one_table(run, tmp_path):
    with pytest.raises(ProcessingOutputError):
        run.write_ace(tmp_path, extension=".80c")
    (path,) = run.write_ace(tmp_path, temperatures=293.6, extension=".80c")
    assert path.name == "26056.80c"


def test_ace_needs_a_broadened_temperature(tmp_path):
    result = process_endf(TAPE, ProcessingPlan(temperatures=()))
    with pytest.raises(ProcessingOutputError) as caught:
        result.write_ace(tmp_path)
    assert caught.value.category == "ace-needs-temperature"
    assert set(PROCESSING_REJECTION_CATEGORIES) >= {"ace-needs-temperature", "ace-temperature-not-processed",
                                                   "ace-table-exists", "ace-failed"}


def test_the_door_writes_a_read_table_back_as_it_was(written, tmp_path):
    """ACE → model → ACE through kika.read/kika.write: the same table, header date aside."""
    _, paths = written
    suite = kika.read(str(paths[0]))
    kika.write(suite, tmp_path / "again.02c", format="ace")
    first = paths[0].read_text().splitlines()
    again = (tmp_path / "again.02c").read_text().splitlines()
    assert first[1:] == again[1:]
    assert first[0][:40] == again[0][:40]


def test_the_door_refuses_an_evaluation(tmp_path):
    from kika.ace.model_adapter import AceEncodeError

    suite = kika.read(str(TAPE))
    with pytest.raises(AceEncodeError, match="ace-needs-processed-suite"):
        kika.write(suite, tmp_path / "x.02c", format="ace")


def test_add_xsdir_entry_keeps_the_rest_and_refuses_a_repeat(tmp_path):
    from kika.ace.xsdir import XsdirEntryExists, add_xsdir_entry

    path = tmp_path / "xsdir"
    path.write_text("datapath=/data\natomic weight ratios\n 1001 0.999167\ndirectory\n"
                    "1001.80c 0.999167 h1 0 1 1 100 0 0 2.530E-08 +\n ptable\n")
    add_xsdir_entry(path, "8016.02c 15.857510 8016.02c 0 1 1 9 0 0 2.530E-08")
    with pytest.raises(XsdirEntryExists):
        add_xsdir_entry(path, "8016.02c 15.857510 other 0 1 1 9 0 0 2.530E-08")
    add_xsdir_entry(path, "8016.02c 15.857510 other 0 1 1 9 0 0 2.530E-08", replace=True)
    assert path.read_text().splitlines() == [
        "datapath=/data", "atomic weight ratios", " 1001 0.999167", "directory",
        "1001.80c 0.999167 h1 0 1 1 100 0 0 2.530E-08 +", " ptable",
        "8016.02c 15.857510 other 0 1 1 9 0 0 2.530E-08"]


@pytest.mark.parametrize("interpolation", ["linlin", "flat"])
def test_a_photon_cosine_table_is_cut_into_32_equiprobable_bins(interpolation):
    """ANDP holds isotropic or equiprobable bins only; each bin carries 1/32 of the table."""
    from kika.ace.model_adapter.encode import _equiprobableEdges
    from kika.nuclear_data.model import Interpolation

    mu = np.linspace(-1.0, 1.0, 9)
    pdf = 0.5 + 0.4 * mu
    flat = interpolation == "flat"
    table = NS(xs=mu, pdf=pdf, interpolation=Interpolation.flat if flat else Interpolation.linlin)
    edges = _equiprobableEdges(table)
    assert edges.size == 33 and edges[0] == -1.0 and edges[-1] == 1.0

    def cdf(x):
        if flat:
            i = np.clip(np.searchsorted(mu, x, side="right") - 1, 0, 7)
            mass = np.concatenate([[0.0], np.cumsum(pdf[:-1] * np.diff(mu))])
            return (mass[i] + pdf[i] * (x - mu[i])) / mass[-1]
        return (0.5 * (x + 1.0) + 0.2 * (x * x - 1.0))     # exact for 0.5 + 0.4 mu

    np.testing.assert_allclose(np.diff([cdf(x) for x in edges]), 1.0 / 32, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bins, form", [(32, "equiprobable"), (16, "tabulated")])
def test_only_32_bins_of_equal_probability_are_written_as_equiprobable(bins, form):
    """The record has room for 33 cosines and no count."""
    from kika.ace.model_adapter.encode import _angularRecord
    from kika.nuclear_data import model as m

    mu = np.cos(np.linspace(np.pi, 0.0, bins + 1))
    pdf = np.append(1.0 / (bins * np.diff(mu)), 0.0)
    tables = [m.Xs_pdf_cdf1d(xs=mu, pdf=pdf, cdf=np.linspace(0.0, 1.0, bins + 1), interpolation=m.Interpolation.flat,
                             outerDomainValue=E) for E in (1.0e6, 2.0e7)]
    assert _angularRecord(m.XYs2d(function1ds=tables), 2).energy_forms == [form, form]


def test_an_isomer_takes_lanls_zaid():
    """Am-242m1: LISO 1 → 95642 (A + 300 + 100 m), as MCNP and OpenMC read it."""
    from kika.hdf5.processing import metastableIndex
    from kika.nuclear_data.model import EndfProvenance
    from kika.nuclear_data.model.pops import MetaStable, PoPs

    endf = NS(provenance=EndfProvenance(headerFields={"liso": 1}), PoPs=PoPs(), target="Am242")
    assert metastableIndex(endf) == 1
    pops = PoPs()
    pops.aliases["Am242_m1"] = MetaStable(id="Am242_m1", pid="Am242_e2", metaStableIndex=1)
    assert metastableIndex(NS(provenance=None, PoPs=pops, target="Am242_e2")) == 1
    assert metastableIndex(NS(provenance=None, PoPs=PoPs(), target="Am242")) == 0


def test_a_photon_keeps_the_file_it_was_stated_in():
    """MF6 photons are MFTYPE 16, MF13 13 (a production cross section), MF12 12."""
    from kika.hdf5.processing import _photonFile

    assert _photonFile(NS(provenance=None), {"label": "photon"}) == 16
    assert _photonFile(NS(provenance=NS(headerFields={"mf13": {}})), None) == 13
    assert _photonFile(NS(provenance=NS(headerFields={"mf12": {}})), None) == 12
    assert _photonFile(NS(provenance=None), None) == 16


@pytest.mark.parametrize("step", [2.0e7, 3.905e6, 4.5e7, 1.0e7])
def test_a_step_in_the_incident_energy_is_two_energies_in_the_files_twelve_digits(step):
    from kika.ace.model_adapter.encode import _angularRecord
    from kika.nuclear_data import model as m
    from kika.processing.tabulation import tabulateAngular

    left, right = (m.XYs2d(function1ds=[m.Legendre(coefficients=[1.0, a], outerDomainValue=e) for a, e in pairs])
                   for pairs in ([(0.1, 1.0e5), (0.2, step)], [(0.4, step), (0.3, 2 * step)]))
    angular, _ = tabulateAngular(m.Regions2d(function2ds=[left, right]))
    steps = {}
    record = _angularRecord(angular, 2, steps=steps)
    written = [float(f"{e:.11E}") for e in record._energies]
    assert written[1] < written[2] == step * 1e-6
    assert written[2] - written[1] <= 1.001e-11 * written[2]
    assert steps == {step: 1}


def test_an_incident_energy_a_table_states_twice_stays_twice():
    from kika.ace.model_adapter.encode import _distinctMeV

    energies, steps = _distinctMeV([1.0e6, 2.0e7, 2.0e7, 3.0e7])
    assert energies.tolist() == [1.0, 20.0, 20.0, 30.0] and not steps


@pytest.mark.parametrize("parts, written", [
    ((-1e-12, 0.0), ("19.9999999999", "20")),                     # a reaction that starts with a step
    ((0.0, 1e-12), ("20", "20.0000000001")),                      # a step inside a table
    ((-1e-12, 0.0, 1e-12), ("19.9999999999", "20", "20.0000000001")),
    ((-5e-12, -1e-12, 0.0), ("19.9999999998", "19.9999999999", "20")),
    ((0.0, 1e-12, 5e-12), ("20", "20.0000000001", "20.0000000002")),
    ((-5e-12, 0.0), ("19.9999999999", "20")),                     # twelve digits hold them
    ((0.0, 0.0), ("20", "20")),                                   # one energy stated twice
])
def test_energies_of_the_grid_equal_in_twelve_digits_are_written_apart(parts, written):
    from decimal import Decimal

    from kika.ace.model_adapter.encode import _apartMeV

    energies, apart, moved = _apartMeV([1.0e6, *(2.0e7 * (1.0 + p) for p in parts), 3.0e7])
    assert [Decimal(f"{e:.11E}") for e in energies] == [1, *map(Decimal, written), 30]
    assert len(apart) == (parts not in [(-5e-12, 0.0), (0.0, 0.0)])
    assert moved <= 1.0e-11


@pytest.mark.parametrize("bodies", [3, 4, 5])
def test_law_66_carries_the_phase_space_in_xi(bodies):
    from scipy.special import betainc

    from kika._constants import NEUTRON_MASS_AMU
    from kika.ace.model_adapter.encode import _law
    from kika.nuclear_data import model as m

    form = m.Uncorrelated(angular=m.Isotropic2d(), energy=m.NBodyPhaseSpace(bodies, m.PhysicalQuantity(3.0 * NEUTRON_MASS_AMU, "amu")))
    law = _law(form, None, {}, "here")
    b = 1.5 * bodies - 3.0
    shape = lambda x: np.sqrt(x) * (1.0 - x) ** (b - 1.0) * 2.0 / np.sqrt(np.pi) * math.gamma(b + 1.5) / math.gamma(b)
    x = np.linspace(0.0, 1.0, 20001)
    assert (law.npsx, law.ap, law.intt, law.xi_grid[0], law.xi_grid[-1], law.cdf[-1]) == (bodies, 3.0, 2, 0.0, 1.0, 1.0)
    assert np.all(np.abs(np.interp(x, law.xi_grid, law.pdf) - shape(x)) <= 1e-3 * (shape(x) + shape(x).max()))
    assert law.cdf == pytest.approx(betainc(1.5, b, law.xi_grid), abs=1e-3)
    assert len(_law(form, 66, {"laws": [66]}, "a table that had the two words alone").xi_grid) == 0


def test_a_constant_number_of_neutrons_is_a_whole_one_or_is_refused():
    from kika.ace.model_adapter.encode import AceEncodeError, _constantYield
    from kika.nuclear_data import model as m

    def constants(n):
        return m.Constant1d(constant=n, domainMin_=1.0, domainMax_=2.0), m.Polynomial1d(
            coefficients=[n], domainMin_=1.0, domainMax_=2.0)

    assert [_constantYield(form, 16) for form in constants(2.0)] == [2, 2]
    for form in constants(0.5):
        with pytest.raises(AceEncodeError, match="not an integer"):
            _constantYield(form, 16)


def test_a_yield_writes_an_energy_of_the_grid_as_the_grid_does():
    from kika.ace.model_adapter.encode import _apartMeV, _Encoder

    opens = 12345678.901234567                                     # the number nearest to its twelve digits is the one below it
    faces = [opens * (1.0 - 1.0e-12), opens, opens * (1.0 + 1.0e-12)]
    encoder = object.__new__(_Encoder)
    encoder.unionGrid = np.array([1.0e6, *faces, 2.0e7])
    encoder.gridMeV = _apartMeV(encoder.unionGrid)[0]
    assert np.array_equal(encoder.mev(faces[1:] + [3.0e6, 2.0e7]), [*encoder.gridMeV[2:4], 3.0, 20.0])
    assert len({f"{e:.11E}" for e in encoder.gridMeV}) == 5


def _photonTotal(grid, x, y, bounds=(), schemes=()):
    """GPD of one photon with the yield ``(x, y)`` on a cross section of 2 b."""
    from kika.ace.model_adapter.encode import _apartMeV, _Encoder

    encoder = object.__new__(_Encoder)
    encoder.unionGrid, encoder.gridMeV = grid, _apartMeV(grid)[0]
    encoder.xs = lambda node, what: NS(xs=grid, ys=np.full(len(grid), 2.0))
    entry = NS(mftype=16, mtmult=102, energies=encoder.mev(np.array(x)), yields=np.array(y), interpolation_bounds=bounds, interpolation_schemes=schemes)
    return encoder.photonTotal({102001: entry}, {102: (None, None)}, grid)


def test_the_total_photon_production_is_the_sum_of_what_is_written():
    """A node 1e-12 above the start of a yield is written 1e-11 above it, and the yield that a reader finds there is ten times larger."""
    total = _photonTotal(np.array([1.0e3, 1.0e4, 1.0e4 * (1.0 + 1.0e-12), 2.0e4]), [1.0e4, 2.0e4], [0.0, 1.0])
    assert total == pytest.approx([0.0, 0.0, 2.0e-11, 2.0], rel=1.0e-3)


def test_the_total_photon_production_reads_an_energy_with_the_digits_of_the_file():
    """1.4e-9 (relative) above the start of a steep yield, the digits that the file drops are 3e-4 of it."""
    start, node = 2.0e7, 2.0e7 * (1.0 + 1.234567e-9)
    total = _photonTotal(np.array([start, node, 2.0e7 * (1.0 + 1.0e-8)]), [start, 2.0e7 * (1.0 + 1.0e-8)], [0.0, 1.0])
    assert total[1] == pytest.approx(2.0 * (float(f"{node / 1.0e6:.11E}") - 20.0) / 2.0e-7, rel=1.0e-6)


def test_the_total_photon_production_reads_a_yield_by_its_own_law():
    x = np.array([1.0e3, 1.0e4, 1.0e5])
    assert _photonTotal(x, x[[0, 2]], [1.0, 4.0], (2,), (5,)) == pytest.approx([2.0, 4.0, 8.0])
    assert _photonTotal(x, x[[0, 2]], [1.0, 4.0], (2,), (1,)) == pytest.approx([2.0, 2.0, 8.0])
