"""OpenMC's photon file of an element, written from the photo-atomic and relaxation evaluations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import kika
from kika.ace.processing.photoatomic import bmmProfiles, linearProfile, photoatomicData
from kika.hdf5 import records as R
from kika.hdf5.contract import checkPhotonFile, checkPhotonTree
from kika.hdf5.photon_encode import _bremsstrahlung, _electronData, encodePhoton, writePhoton

TAPES = Path(__file__).resolve().parents[2] / "endf" / "tests" / "data"


@pytest.fixture(scope="module")
def data():
    return photoatomicData(kika.read(str(TAPES / "b81_h_photoatomic.endf")),
                           kika.read(str(TAPES / "b81_h_relaxation.endf")))


@pytest.fixture
def tree(data):
    return encodePhoton(data)


def test_the_file_is_written_indexed_and_keeps_the_contract(data, tmp_path):
    path = writePhoton(data, tmp_path)
    assert path.name == "H.h5" and checkPhotonFile(path) == []
    index = (tmp_path / "cross_sections.xml").read_text()
    assert 'materials="H"' in index and 'type="photon"' in index
    assert not list(tmp_path.glob(".*"))


def test_the_cross_sections_are_those_of_the_ace_table(data, tree):
    h = tree["H"]
    assert np.array_equal(h["energy"].data, data.energies)
    assert np.array_equal(h["incoherent/xs"].data, data.incoherent)
    parts = h["pair_production_electron/xs"].data + h["pair_production_nuclear/xs"].data
    assert np.array_equal(parts, data.pairElectron + data.pairNuclear)
    x2, integral = h["coherent/integrated_scattering_factor"].data
    assert np.array_equal(x2, h["coherent/scattering_factor"].data[0] ** 2) and integral[0] == 0.0


def test_the_compton_profiles_are_on_the_momenta_openmc_shares(data, tree):
    pz, J = tree["H/compton_profiles/pz"].data, tree["H/compton_profiles/J"].data
    published, _, values = bmmProfiles(1)
    assert np.array_equal(pz, published) and np.array_equal(J, [linearProfile(pz, v) for v in values])
    assert data.comptonShells[0].pz.size == 157


def test_a_subshell_starts_on_the_upper_side_of_its_edge(tree):
    h = tree["H"]
    xs, energy = h["subshells/K/xs"], h["energy"].data
    first = int(R.attr(xs, "threshold_idx"))
    assert first + xs.data.size == energy.size and xs.data[0] > 0.0
    assert energy[first] == energy[first - 1] == R.attr(h["subshells/K"], "binding_energy")


def test_the_bremsstrahlung_goes_through_the_tabulated_values():
    table = _electronData()
    at = np.isin(table["electron_energy"], [1.0e3, 1.0e6, 1.0e9])
    written = _bremsstrahlung(26)
    picked = np.searchsorted(np.log(written["electron_energy"].data), np.log(table["electron_energy"][at]) - 1e-9)
    exact = np.isclose(written["electron_energy"].data[picked], table["electron_energy"][at], rtol=1e-12)
    assert exact.sum() >= 2
    np.testing.assert_allclose(written["dcs"].data[picked[exact]], table["dcs_1e5"][25][at][exact] * 1e-8, rtol=1e-12)


def test_the_density_effect_shells_hold_every_electron():
    table = _electronData()
    held = np.add.reduceat(np.abs(table["shell_electrons"]), np.r_[0, table["shell_end"][:-1]])
    np.testing.assert_allclose(held, np.arange(1, 101), atol=1e-6)


def test_the_mean_excitation_energy_grows_with_the_atomic_number_among_the_actinides():
    perZ = _electronData()["mean_excitation_energy"][88:] / np.arange(89, 101)
    assert np.all((perZ > 9.0) & (perZ < 10.5))


@pytest.mark.parametrize("path, change, said", [
    ("subshells/K/xs", lambda v: np.where(np.arange(v.size) == 3, 1.0, v), "0 or 1 b"),
    ("compton_profiles/J", lambda v: np.where(np.arange(v.shape[1]) == v.shape[1] - 1, v[:, -2:-1], v), "tail"),
    ("compton_profiles/binding_energy", lambda v: v + 1.0, "no subshell"),
    ("coherent/xs", lambda v: v[1:], "one finite value"),
    ("bremsstrahlung/num_electrons", lambda v: v + 1.0, "density effect"),
])
def test_what_openmc_would_misread_is_named(tree, path, change, said):
    node = tree["H"][path]
    node.data = change(node.data)
    assert any(said in line for line in checkPhotonTree(tree))
