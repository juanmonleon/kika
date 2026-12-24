"""Photonuclear tables: the photon's kinematics, its Kalbach systematics, and tables of ENDF/B-VIII.1.

The first tests need no data. The last ones read the ENDF/B-VIII.1 photonuclear
sublibrary (NNDC, ``gammas-version.VIII.1``) where it is on disk, and are skipped
elsewhere.
"""

import numpy as np
import pytest

from kika.processing.heating import NEUTRON_REST_ENERGY, _cmToLab, _Kinematics
from kika.ace.processing.photonuclear.tables import nuclearRestEnergy, photonTwoBodyEnergy
from kika._nuclear_data import nuclear_data
from kika.processing.tabulation.kalbach import kalbachSlope

LIBRARY = nuclear_data("photonuclear", "endfb81", "gammas-version.VIII.1")


def _tape(name):
    path = LIBRARY / name if LIBRARY else None
    if path is None or not path.exists():
        pytest.skip(f"{name} is not on disk")
    return path


# --- no data ---------------------------------------------------------------

def test_photon_kalbach_slope_is_the_neutron_one_times_eq_6_5():
    """a_gamma = a_n(E_gamma) sqrt(E_gamma / 2 m_n) min(4, max(1, 9.3/sqrt(E_b))), MeV; 4 at E_b = 0."""
    E, eb = 20e6, np.array([0.0, 1e6, 5e6, 12e6])
    factor = np.sqrt(20.0 / (2 * 939.56542052)) * np.array([4.0, 4.0, 4.0, 9.3 / np.sqrt(12.0)])
    assert np.allclose(kalbachSlope(E, eb, 1, 26056, 0) / kalbachSlope(E, eb, 1, 26056, 1), factor,
                       rtol=1e-14, atol=0)


def test_ame_q_of_helium_3_break_up():
    """He-3 -> p + d and -> n + p + p from AME2020: -5.4935 and -7.7180 MeV."""
    he3, p, d, n = (nuclearRestEnergy(za) for za in (2003, 1001, 1002, 1))
    assert (he3 - p - d) / 1e6 == pytest.approx(-5.49348, abs=2e-5)
    assert (he3 - n - 2 * p) / 1e6 == pytest.approx(-7.71804, abs=2e-5)


@pytest.mark.parametrize("E", [6e6, 30e6, 140e6])
def test_two_body_photon_energy_conserves_energy_and_momentum(E):
    """gamma + He-3 -> p + d: T_p + T_d = sqrt(s) - m_p - m_d, equal momenta, in the centre of mass."""
    M, mp, md = nuclearRestEnergy(2003), nuclearRestEnergy(1001), nuclearRestEnergy(1002)
    Q = M - mp - md
    tp = photonTwoBodyEnergy(np.array([E]), targetMass=M, emittedMass=mp, Q=Q)[0]
    td = photonTwoBodyEnergy(np.array([E]), targetMass=M, emittedMass=md, Q=Q)[0]
    root = np.sqrt(M * M + 2 * E * M)
    assert tp + td == pytest.approx(root - mp - md, rel=1e-12)
    assert tp * (tp + 2 * mp) == pytest.approx(td * (td + 2 * md), rel=1e-10)


def test_photon_boost_is_the_centre_of_mass_velocity():
    """With a photon the centre of mass moves at beta = E/(E + M c^2), not at a neutron's speed."""
    k = _Kinematics(A=206.0, Q=0.0, awp=1.0, photon=True)
    E = np.array([30e6])
    beta = 30e6 / (30e6 + 206.0 * NEUTRON_REST_ENERGY)
    assert k.boost(E)[0] == pytest.approx(0.5 * NEUTRON_REST_ENERGY * beta * beta, rel=1e-14)
    assert _cmToLab(E, np.array([1e6]), np.array([0.0]), k)[0] == pytest.approx(1e6 + k.boost(E)[0])


# --- ENDF/B-VIII.1 ----------------------------------------------------------

@pytest.fixture
def heated(monkeypatch):
    """A table with its numbers and no distributions, which take most of the time."""
    import kika
    from kika.ace.model_adapter import encode
    from kika.ace.processing.photonuclear import photonuclearTable, tables
    from kika.processing.tabulation import distribution

    monkeypatch.setattr(distribution, "tabulateBoostedLaw", lambda law, context: object())
    monkeypatch.setattr(tables, "_alike", lambda forms: forms)
    monkeypatch.setattr(encode, "_chain", lambda *a, **k: ([], []))
    for name in ("_angularOf", "_angularRecord", "_frameOf"):
        monkeypatch.setattr(encode, name, lambda *a, **k: 0)
    return lambda name: photonuclearTable(kika.read(str(_tape(name))))


def _numbers(table):
    """The heating numbers of the particles, each on the whole grid."""
    out = {p.particle: np.zeros(table.energies.size) for p in table.particles}
    for p in table.particles:
        out[p.particle][p.heating_first_index - 1:] = p.heating
    return out


def test_deuteron_photodisintegration_heats_by_the_exact_balance(heated):
    """H-2 (gamma, n) p: the energies of the two particles, the whole heating, are E + Q to 1e-3."""
    t = heated("g-001_H_002.endf")
    assert t.mt_numbers == [50] and [p.particle for p in t.particles] == ["n", "H1"]
    Q = t.reaction(50).q_value
    # the tape opens the reaction at -Q, 1.3 keV below the energy that also moves the centre of mass
    use = t.energies > -Q * (1.0 - Q / (2.0 * nuclearRestEnergy(1002))) * (1.0 + 1.0e-6)
    assert np.sum(~use) < 10 and np.allclose(t.heating[use], t.energies[use] + Q, rtol=1e-6)


def test_a_stated_sum_away_from_its_parts_is_reported(heated):
    """MT3 of Be-9 is 0.45 % below its partials at 20 MeV; that of H-2 is its only partial."""
    told = [w for w in heated("g-004_Be_009.endf").report.warnings if "that of its parts" in w]
    assert len(told) == 1 and told[0].startswith("MT3: ") and "up to 0.0045 of itself" in told[0] and "at 20 MeV" in told[0]
    assert not any("that of its parts" in w for w in heated("g-001_H_002.endf").report.warnings)


def test_elastic_scattering_is_refused(heated, monkeypatch):
    """No evaluation at hand has it: the only reaction of H-2 stands for it."""
    from kika.ace.processing.photonuclear import tables

    monkeypatch.setattr(tables, "ELASTIC", 50)
    with pytest.raises(NotImplementedError, match="elastic"):
        heated("g-001_H_002.endf")


def test_lumped_two_body_takes_the_channel_q(heated):
    """He-3 MT 5 states Q = 0; its deuteron (p + d channel) gets what -5.49 MeV leaves.

    In the laboratory <E_d> = T*_d + E_c + 2 sqrt(E_c T*_d) <mu_cm>, so it lies within
    2 sqrt(E_c T*_d) of T*_d + E_c, T*_d the exact centre-of-mass energy at Q(p + d).
    """
    t = heated("g-002_He_003.endf")
    d = t.particle("H2")
    E = t.energies
    i = int(np.searchsorted(E, 6e6))
    sigma = t.reaction(5).on_grid(E.size)
    heat = d.heating[i - d.heating_first_index + 1] * t.total[i]
    mean = heat / sigma[i]                                      # y_d = 1 at 6 MeV
    M, mp, md = nuclearRestEnergy(2003), nuclearRestEnergy(1001), nuclearRestEnergy(1002)
    cm = photonTwoBodyEnergy(E[i:i + 1], targetMass=M, emittedMass=md, Q=M - mp - md)[0]
    ec = _Kinematics(A=M / NEUTRON_REST_ENERGY, Q=0.0, awp=md / NEUTRON_REST_ENERGY, photon=True).boost(E[i])
    assert abs(mean - (cm + ec)) <= 2.0 * np.sqrt(ec * cm) * (1.0 + 1e-6)
    assert mean < E[i] + (M - mp - md)


def test_productions_read_lin_lin_are_yield_times_cross_section(heated):
    """He-3 MT 5: between two energies of the table each production is y sigma of the tape to 1e-3."""
    import kika

    suite = kika.read(str(_tape("g-002_He_003.endf")))
    t = heated("g-002_He_003.endf")
    reaction = suite.findReactionByENDF_MT(5)
    sigma = reaction.crossSection[list(reaction.crossSection)[0]]
    q = 0.5 * (t.energies[1:] + t.energies[:-1])
    tape = np.array([float(sigma.evaluate(e)) for e in q])
    assert t.energies.size > 100
    for particle in t.particles:
        y = particle.reactions[0].yield_
        expected = np.interp(q, y.energies, y.values) * tape
        read = np.interp(q, t.energies[particle.production_first_index - 1:], particle.production, left=0.0)
        assert np.allclose(read, expected, rtol=1.0e-3, atol=1.0e-12 * expected.max())


def test_a_particle_nothing_distributes_leaves_its_energy_at_the_collision(heated):
    """W-180 states no photon for its capture, the only reaction at 5 MeV, no alpha for MT 22 and 107, and no
    residual for MT 16: the first two heat by E + Q less the neutrons, the last by its recoil."""
    t = heated("g-074_W_180.endf")
    assert t.heating[0] == pytest.approx(t.energies[0], rel=1e-12)
    lost = " ".join(t.report.losses)
    assert "MT[102]: the evaluation gives no distribution for photon" in lost
    assert "MT[22, 107]: the evaluation gives no distribution for He4" in lost
    assert "MT[16, 17, 50" in " ".join(t.report.approximations)


def test_the_heat_read_lin_lin_is_the_one_of_the_evaluation(heated, monkeypatch):
    """O-16: number times total, between the energies, for each particle and for what is left when all are followed."""
    from kika.ace.processing.photonuclear.tables import _Builder

    kept, heatedGrid = {}, _Builder.heatedGrid
    monkeypatch.setattr(_Builder, "heatedGrid", lambda self, sources, entries, grid: kept.update(
        at=lambda energies: self.heat(sources, entries, energies)) or heatedGrid(self, sources, entries, grid))
    t = heated("g-008_O_016.endf")
    numbers, E = _numbers(t), t.energies
    q = np.unique(E[:-1] + np.diff(E) * np.array([[0.11], [0.37], [0.62], [0.9]]))
    there = kept["at"](q)
    wanted = {pid: heat for pid, (_, heat) in there["particles"].items() if pid in numbers}
    numbers["rest"], wanted["rest"] = t.heating - sum(numbers.values()), there["local"]
    assert len(wanted) > 4
    for name, heat in wanted.items():
        read = np.interp(q, E, numbers[name]) * np.interp(q, E, t.total)
        assert np.all(np.abs(read - heat) <= 1.3e-3 * heat + 1.0e-9 * t.heating.max() * t.total.max()), name


def test_the_nuclei_of_mt_5_without_energy_do_not_heat_and_are_reported(heated):
    """Fe-56 gives the nuclei of MT 5, its only reaction, no distribution: only the particles heat."""
    t = heated("g-026_Fe_056.endf")
    assert t.mt_numbers == [5]
    assert np.allclose(t.heating, sum(_numbers(t).values()), rtol=1e-12, atol=0)
    said = [w for w in t.report.warnings if w.startswith("MT5: the evaluation gives its residual nuclei no energy")]
    assert len(said) == 1 and "at 17 MeV" in said[0] and "(1 % of the heat, 5.5 % of what stays" in said[0]


def test_fission_neutrons_include_the_delayed_ones():
    """U-235 MT 18: the neutron yield is nu_p + nu_d and the law chain has the prompt law and one per family."""
    import kika
    from kika.ace.processing.photonuclear import photonuclearTable

    path = _tape("g-092_U_235.endf")
    suite = kika.read(str(path))
    t = photonuclearTable(suite)
    entry = next(r for r in t.particle("n").reactions if r.mt == 18)
    data = suite.findReactionByENDF_MT(18).outputChannel.fissionFragmentData
    assert len(entry.laws) == 1 + len(data.delayedNeutrons)
    prompt = suite.findReactionByENDF_MT(18).outputChannel.products[0].multiplicity
    form = prompt[list(prompt)[0]]
    delayed = sum(f.product.multiplicity[list(f.product.multiplicity)[0]].evaluate(1e7)
                  for f in data.delayedNeutrons)
    y = np.interp(1e7, entry.yield_.energies, entry.yield_.values)
    assert y == pytest.approx(float(form.evaluate(1e7)) + delayed, rel=1e-6)


def test_delayed_neutrons_without_a_spectrum_are_counted_with_the_prompt_ones():
    """Pu-238 states nu_d and no delayed spectrum: the yield is the total nu of MT 452."""
    import kika
    from kika.ace.processing.photonuclear import photonuclearTable

    suite = kika.read(str(_tape("g-094_Pu_238.endf")))
    t = photonuclearTable(suite)
    entry = next(r for r in t.particle("n").reactions if r.mt == 18)
    stated = suite.sums.multiplicitySums.byENDF_MT(452).multiplicity
    form = stated[list(stated)[0]]
    E = np.array([7e6, 1e7, 1.5e7])
    assert np.interp(E, entry.yield_.energies, entry.yield_.values) == pytest.approx(
        [float(form.evaluate(e)) for e in E], rel=1e-5)
    assert any("with the prompt spectrum" in x for x in t.report.approximations)


def test_photonuclear_ace_writes_a_table_that_reads_back(tmp_path):
    import kika
    from kika.ace import read_ace
    from kika.ace.classes.photonuclear import PhotonuclearAce

    path = kika.endf.photonuclear_ace(_tape("g-002_He_003.endf"), tmp_path)
    table = read_ace(str(path), strict=True)
    assert isinstance(table, PhotonuclearAce) and path.name == "2003.01u"
    assert (tmp_path / "xsdir").read_text().startswith("2003.01u")
    assert [p.particle for p in table.particles] == ["n", "H1", "H2"]


def test_a_reaction_is_listed_once_per_particle_and_lines_are_law_4():
    """N-14 states MF 12 lines as separate photons of one reaction: one entry each, law 4."""
    import collections

    import kika
    from kika.ace.processing.photonuclear import photonuclearTable

    t = photonuclearTable(kika.read(str(_tape("g-007_N_014.endf"))))
    for p in t.particles:
        assert not [mt for mt, n in collections.Counter(p.mt_numbers).items() if n > 1], p.particle
    laws = {int(law.law) for r in t.particle("photon").reactions for law in r.laws}
    assert 2 not in laws and laws <= {4, 7, 9, 33, 44, 61}
