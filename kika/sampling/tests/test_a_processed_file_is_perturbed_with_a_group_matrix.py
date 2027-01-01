"""``perturbProcessed``: ACE and OpenMC HDF5 files with a COVFIL, COVERX or BOXER matrix."""
import shutil
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

import kika
from kika.ace import read_ace
from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.hdf5.library import registerFile
from kika.sampling.processed_perturbation import _Grid, _choose, inspectProcessed, perturbProcessed
from kika.sampling.run_log import RunCancelled, RunLog

H5 = Path(__file__).resolve().parents[2] / "hdf5" / "tests" / "data" / "Fe56.h5"
U235 = H5.with_name("U235.h5")
EDGES = [1.0e-5, 1.0, 1.0e5, 1.0e6, 5.0e6, 2.0e7]
NEAR = np.exp(-np.abs(np.subtract.outer(range(5), range(5))))
DEVIATION = {2: 0.05, 51: 0.1, 102: 0.2, 103: 0.15}

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def matrix(deviation=DEVIATION, za=26056, relative=True):
    out = CrossSectionCovariance(num_groups=5, energy_grid=list(EDGES))
    for mt, sd in deviation.items():
        out.add_matrix(za, mt, za, mt, sd * sd * NEAR * (1.0 + 0.01 * (mt % 7)), is_relative=relative)
    return out


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("processed")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind in ("covfil", "coverx", "boxer"):
            getattr(matrix(), f"to_{kind}")(folder / f"fe56.{kind}")
    kika.write(kika.read(H5), folder / "26056.02c", format="ace", temperatures=293.6)
    return folder


def factors(run, sample=0):
    return {c.mt: np.asarray(v) for c, v in run.samples[sample]["set"].factors.items()}


@pytest.mark.parametrize("kind", ["covfil", "coverx", "boxer"])
def test_each_matrix_format_moves_an_hdf5_file(files, tmp_path, kind):
    run = perturbProcessed(H5, files / f"fe56.{kind}", nSamples=2, seed=1, outputDir=tmp_path)
    assert sorted(factors(run)) == [2, 51, 102, 103]
    assert (tmp_path / "report.html").is_file() and (tmp_path / "factors.parquet").is_file()
    assert run.log.verdict() == "RUN OK"
    for number, path in enumerate(run.paths("hdf5")):
        kika.read(path)
        with h5py.File(H5) as old, h5py.File(path) as new:
            old, new = old["Fe56"], new["Fe56"]
            for label in ("0K", "294K", "600K"):
                grid = old[f"energy/{label}"][()]
                group = np.searchsorted(EDGES, grid * (1 + 1e-7), side="right") - 1
                group[grid == EDGES[-1]] = 4  # the last boundary closes the last group
                for mt in (2, 51, 102, 600):
                    name = f"reactions/reaction_{mt:03d}/{label}/xs"
                    if name not in old:
                        continue
                    at = group[old[name].attrs["threshold_idx"]:]
                    drawn = factors(run, number)[103 if mt == 600 else mt]
                    want = np.where(at < 5, drawn[np.minimum(at, 4)], 1.0)
                    np.testing.assert_allclose(new[name][()], old[name][()] * want, rtol=1e-12)
                assert np.array_equal(new[f"energy/{label}"][()], grid)
            # The sum moves by what its partial moved; what is not perturbed stays.
            sums = [new[f"reactions/reaction_{mt}/294K/xs"][()] - old[f"reactions/reaction_{mt}/294K/xs"][()]
                    for mt in (103, 600)]
            np.testing.assert_allclose(sums[0], sums[1], atol=1e-12)
            for mt in ("016", "091", "301", "444"):
                name = f"reactions/reaction_{mt}/294K/xs"
                assert np.array_equal(new[name][()], old[name][()])


def test_ace_takes_the_factors_of_hdf5_and_of_the_older_sampler(files, tmp_path, monkeypatch):
    from kika.sampling import core
    from kika.sampling.ace_perturbation import perturb_ACE_files

    # The older sampler keeps the signs that the decomposition returns; so does this run, to compare.
    monkeypatch.setattr(core, "_stable_factor", lambda basis, spectrum: basis * np.sqrt(spectrum))
    source = files / "26056.02c"
    run = perturbProcessed(source, files / "fe56.covfil", nSamples=2, seed=1, outputDir=tmp_path / "new")
    other = perturbProcessed(H5, files / "fe56.covfil", nSamples=2, seed=1)
    for mt, drawn in factors(run, 1).items():
        np.testing.assert_allclose(drawn, factors(other, 1)[mt], rtol=1e-6)
    perturb_ACE_files(str(source), str(files / "fe56.covfil"), [], 2, output_dir=str(tmp_path / "old"),
                      seed=1, verbose=False)
    for number, path in enumerate(run.paths("ace")):
        (older,) = (tmp_path / "old" / "ace").glob(f"*/26056/{number + 1:04d}/*.02c")
        new, old = read_ace(str(path)), read_ace(str(older))
        for mt in (1, 2, 16, 51, 91, 101, 102, 600):
            # The older sampler takes the points on the first and last boundaries as outside.
            inside = ~np.isin(new.cross_section.reaction[mt].energies, [1.0e-11, 20.0])
            np.testing.assert_allclose(np.asarray(new.cross_section.reaction[mt].xs_values)[inside],
                                       np.asarray(old.cross_section.reaction[mt].xs_values)[inside],
                                       rtol=1e-5, atol=1e-12)
        assert Path(f"{path}.xsdir").read_text().split()[:3] == ["26056.02c", "55.454430", "26056.02c"]


def test_a_seed_gives_the_same_samples_from_every_matrix_format(files):
    runs = [perturbProcessed(H5, files / f"fe56.{kind}", nSamples=4, seed=1)
            for kind in ("covfil", "coverx", "boxer")]
    for other in runs[1:]:
        for number in range(4):
            for mt, drawn in factors(runs[0], number).items():
                np.testing.assert_allclose(factors(other, number)[mt], drawn, rtol=1e-4)


def test_rounding_does_not_turn_the_draw():
    """Equal eigenvalues, and components of equal size: what the decomposition leaves open."""
    from kika.sampling.core import prepare_blocks

    size, rng = 15, np.random.default_rng(0)
    covariance = np.zeros((size, size))
    for i, sd in enumerate((0.3, 0.3, 0.1)):
        covariance[5 * i:5 * i + 5, 5 * i:5 * i + 5] = sd * sd * NEAR
    covariance[-1] = covariance[:, -1] = 0.0

    def factor(matrix):
        (block,) = prepare_blocks([("a", matrix)], stable=True, psd_method="none", verbose=False)
        return block.factor

    exact = factor(covariance)
    np.testing.assert_allclose(exact @ exact.T, covariance, atol=1e-15)
    assert not exact[-1].any()
    for _ in range(20):
        noise = rng.normal(size=(size, size)) * 1e-9 * (covariance != 0.0)
        np.testing.assert_allclose(factor(covariance + (noise + noise.T) / 2), exact, atol=1e-5)


def test_only_the_reactions_and_energies_asked_for(files):
    run = perturbProcessed(H5, files / "fe56.covfil", [102], 2, energyRanges=[(2.0, 10.0)])
    drawn = factors(run)
    assert list(drawn) == [102]
    assert drawn[102][1] != 1.0 and np.array_equal(np.delete(drawn[102], 1), np.ones(4))
    with pytest.raises(ValueError, match="MT16"):
        perturbProcessed(H5, files / "fe56.covfil", [16, 102])
    run = perturbProcessed(H5, files / "fe56.covfil", [16, 102], onMissing="skip")
    assert list(factors(run)) == [102] and any("MT16" in n for n in run.notes)
    with pytest.raises(ValueError, match="nothing to perturb"):
        perturbProcessed(H5, files / "fe56.covfil", [16], onMissing="skip")


def test_a_sum_moves_its_partials_unless_one_has_its_own():
    present = {2, 4, 51, 52, 102}
    assert _choose({4: True, 102: True}, present, None).targets == {4: [51, 52], 102: [102]}
    choice = _choose({1: True, 4: True, 51: True, 102: True}, present, None)
    assert choice.targets == {51: [51], 102: [102]} and len(choice.notes) == 2
    assert _choose({4: True, 51: True}, present, [4]).targets == {51: [51]}
    # MT4 is not in the file (an OpenMC or ACE table need not hold it): its levels are.
    assert _choose({4: True}, {2, 51, 52}, None).targets == {4: [51, 52]}
    # No variance under it leaves the sum's own covariance in use.
    assert _choose({4: True, 51: False}, present, None).targets == {4: [51, 52]}
    assert _choose({4: True}, present, [51]).missing == [51]


def test_what_a_sum_holds_beyond_its_partials_stays():
    grid = _Grid("", [1.0, 2.0, 3.0], {1: (0, [10.0, 10.0, 10.0]), 2: (0, [4.0, 4.0, 4.0]),
                                       102: (1, [1.0, 2.0])})
    new = grid.perturbed({102: np.array([1.5, 2.0])}, np.array([1.0, 3.0, 4.0]))
    np.testing.assert_allclose(new[102], [1.5, 4.0])
    np.testing.assert_allclose(new[1], [10.0, 10.5, 12.0])


def test_probability_tables_that_hold_cross_sections_move(tmp_path):
    source = tmp_path / "U235.h5"
    shutil.copyfile(U235, source)
    source.chmod(0o644)
    with h5py.File(source, "r+") as handle:
        handle["U235/urr/294K"].attrs["multiply_smooth"] = np.int64(0)
    matrix({2: 0.05, 102: 0.2}, za=92235).to_covfil(tmp_path / "u.covfil")
    run = perturbProcessed(source, tmp_path / "u.covfil", outputDir=tmp_path / "out")
    drawn = factors(run)
    with h5py.File(source) as old, h5py.File(run.paths("hdf5")[0]) as new:
        energy = old["U235/urr/294K/energy"][()]
        group = np.searchsorted(EDGES, energy, side="right") - 1
        old, new = old["U235/urr/294K/table"][()], new["U235/urr/294K/table"][()]
    np.testing.assert_allclose(new[:, 2], old[:, 2] * drawn[2][group][:, None])
    np.testing.assert_allclose(new[:, 4], old[:, 4] * drawn[102][group][:, None])
    np.testing.assert_allclose(new[:, 1] - old[:, 1], (new - old)[:, 2:5].sum(axis=1), atol=1e-9)
    assert np.array_equal(new[:, [0, 3, 5]], old[:, [0, 3, 5]])
    # As the library ships it the table multiplies the cross section, and stays.
    run = perturbProcessed(U235, tmp_path / "u.covfil", outputDir=tmp_path / "smooth")
    with h5py.File(U235) as old, h5py.File(run.paths("hdf5")[0]) as new:
        assert np.array_equal(old["U235/urr/294K/table"][()], new["U235/urr/294K/table"][()])


def test_a_library_index_for_every_sample(files, tmp_path):
    shutil.copyfile(files / "26056.02c", tmp_path / "26056.02c")
    (tmp_path / "xsdir").write_text("atomic weight ratios\n\ndirectory\n"
                                    "26056.02c 55.454 old 0 1 1 10 0 0 2.530E-08\n"
                                    "1001.02c 0.9992 h1 0 1 1 10 0 0 2.530E-08\n")
    shared = tmp_path / "index"
    run = perturbProcessed(tmp_path / "26056.02c", files / "fe56.covfil", nSamples=2,
                           outputDir=tmp_path / "fe", baseIndex=tmp_path / "xsdir", indexDir=shared)
    target = run.samples[1]["files"]["xsdir"]
    assert target == shared / "xsdir_0001"
    entries = [line.split() for line in target.read_text().splitlines()[3:]]
    assert [e[0] for e in entries] == ["1001.02c", "26056.02c"]
    assert (shared / entries[1][2]).resolve() == run.paths("ace")[1].resolve()
    library = tmp_path / "cross_sections.xml"
    from kika.hdf5.library import CrossSectionsXml

    index = CrossSectionsXml(depletionChain=None)
    index.entries += [registerFile(H5), registerFile(U235)]
    index.write(library)
    first = perturbProcessed(H5, files / "fe56.covfil", outputDir=tmp_path / "h", baseIndex=library,
                             indexDir=shared)
    matrix(za=92235).to_covfil(tmp_path / "u.covfil")
    perturbProcessed(U235, tmp_path / "u.covfil", outputDir=tmp_path / "u", baseIndex=library,
                     indexDir=shared, continueIndex=True)
    text = first.samples[0]["files"]["hdf5"]["cross_sections"].read_text()
    assert "../h/0000/hdf5/Fe56.h5" in text and "../u/0000/hdf5/U235.h5" in text


def test_a_rehearsal_writes_no_sample_and_a_stop_is_recorded(files, tmp_path):
    run = perturbProcessed(H5, files / "fe56.covfil", nSamples=2, dryRun=True, outputDir=tmp_path / "dry")
    assert not run.paths("hdf5") and not (tmp_path / "dry" / "0000").exists()
    assert run.files["factors"].is_file()

    class Stopped(RunLog):
        def event(self, kind, message, **kwargs):
            out = super().event(kind, message, **kwargs)
            if kind == "emitted":
                raise RunCancelled("enough")
            return out

    log = Stopped()
    with pytest.raises(RunCancelled):
        perturbProcessed(H5, files / "fe56.covfil", nSamples=3, outputDir=tmp_path / "stop", runLog=log)
    assert log.events[-1].kind == "cancelled" and (tmp_path / "stop" / "report.html").is_file()


def test_the_plan_of_a_run_gives_the_same_samples(files, tmp_path):
    wild = matrix()
    wild.matrices[2] = wild.matrices[2].copy()
    wild.matrices[2][0, 0] = 2500.0
    wild.to_covfil(tmp_path / "wild.covfil")
    first = perturbProcessed(H5, tmp_path / "wild.covfil", outputDir=tmp_path / "a")
    assert first.conditioning[0]["changed"]
    again = perturbProcessed(H5, tmp_path / "wild.covfil", conditioningPlan=first.files["conditioning-plan"])
    for mt, drawn in factors(first).items():
        np.testing.assert_allclose(drawn, factors(again)[mt])


def test_what_cannot_be_perturbed_says_why(files, tmp_path):
    with pytest.raises(ValueError, match="group covariance"):
        perturbProcessed(H5, H5)
    with pytest.raises(ValueError, match="states no covariance"):
        perturbProcessed(U235, files / "fe56.covfil")
    with pytest.raises(ValueError, match="not incident-neutron"):
        perturbProcessed(H5.with_name("c_Graphite.h5"), files / "fe56.covfil")
    with pytest.raises(ValueError, match="not an ACE or OpenMC"):
        perturbProcessed(files / "fe56.covfil", files / "fe56.covfil")


def test_inspect_offers_what_a_run_takes(files):
    found = inspectProcessed(files / "26056.02c", files / "fe56.boxer")
    assert (found["format"], found["covarianceFormat"], found["groups"]) == ("ace", "BOXER", 5)
    assert {r["mt"]: r["partials"] for r in found["reactions"]} == {2: [], 51: [], 102: [], 103: [600]}
    assert "reactions" not in inspectProcessed(H5)


def test_a_covariance_no_positive_pair_has_takes_the_lowest_possible(tmp_path):
    from kika.sampling.core import LogDomainError

    sd = np.array([1.68, 1.24])
    block = np.diag([sd[0] ** 2, sd[1] ** 2, 0.01, 0.01, 0.01])

    def covfil(between, name):
        block[0, 1] = block[1, 0] = between
        out = CrossSectionCovariance(num_groups=5, energy_grid=list(EDGES))
        out.add_matrix(26056, 102, 26056, 102, block.copy(), is_relative=True)
        out.to_covfil(tmp_path / name)
        return tmp_path / name

    source = covfil(-2.0, "below.covfil")
    run = perturbProcessed(H5, source, nSamples=8, seed=1, dryRun=True, outputDir=tmp_path / "a")
    drawn = np.log([factors(run, n)[102][:2] for n in range(8)])
    assert np.corrcoef(drawn.T)[0, 1] == pytest.approx(-1.0, abs=1e-6)
    assert any("relative covariance -2 taken as" in e.message for e in run.log)
    again = perturbProcessed(H5, source, nSamples=8, seed=1, dryRun=True,
                             conditioningPlan=tmp_path / "a" / "conditioning_plan.json")
    np.testing.assert_array_equal(factors(run, 3)[102], factors(again, 3)[102])

    with pytest.raises(LogDomainError):  # a correlation of -1.2 is a fault of the matrix
        perturbProcessed(H5, covfil(-2.5, "beyond.covfil"), nSamples=2, seed=1, dryRun=True)
