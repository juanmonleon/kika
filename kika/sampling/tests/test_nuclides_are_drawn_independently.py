"""``independentNuclides``: samples of several nuclides that go into one calculation."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import kika
from kika.sampling.core import prepare_blocks, realise_blocks
from kika.sampling.model_perturbation import _nuclideStream, nuclideStream, perturbFromModel
from kika.sampling.processed_perturbation import _streamOf
from kika.sampling.tests.test_a_processed_file_is_perturbed_with_a_group_matrix import (
    H5, files)  # noqa: F401  (a fixture)

ENDF = Path(kika.__file__).parent / "endf" / "tests" / "data" / "micro_fe56_xs_and_angular.endf"
GNDS = Path(kika.__file__).parent / "gnds" / "tests" / "data" / "n-001_H_002.endf.gnds.xml"
N = 256


def draw(method, seed, stream):
    blocks = prepare_blocks([("a", np.diag([0.04, 0.02, 0.01])), ("b", np.diag([0.03, 0.01]))],
                            space="linear", returns="deltas")
    samples, _ = realise_blocks(blocks, N, sampling_method=method, seed=seed, stream=stream)
    return np.hstack([samples["a"], samples["b"]])


def between(a, b):
    k = a.shape[1]
    return np.corrcoef(a.T, b.T)[:k, k:]


@pytest.mark.parametrize("method", ["sobol", "lhs", "random"])
def test_two_streams_of_one_seed_are_independent(method):
    rms = np.sqrt(np.mean([between(draw(method, s, 260560), draw(method, s, 922350)) ** 2
                           for s in range(20)]))
    assert rms == pytest.approx(N ** -0.5, rel=0.25)


def test_a_seed_of_its_own_is_not_enough_under_sobol():
    """Why the replicas are put in another order; if this fails, that is not needed."""
    rms = np.sqrt(np.mean([np.diag(between(draw("sobol", s, None), draw("sobol", s + 1000, None))) ** 2
                           for s in range(20)]))
    assert rms > 0.4


def test_a_stream_keeps_the_points_of_a_sobol_sequence():
    drawn = draw("sobol", 3, 7)
    assert np.array_equal(drawn, draw("sobol", 3, 7))
    # As many points in each of 16 intervals of equal probability, in every direction.
    from scipy.stats import norm
    for column in drawn.T:
        cells = np.floor(norm.cdf(column / np.sqrt(np.mean(column ** 2))) * 16).astype(int)
        assert np.ptp(np.bincount(np.clip(cells, 0, 15), minlength=16)) <= 2


def factors(run):
    return [{str(k): np.asarray(v) for k, v in s["set"].factors.items()} for s in run.samples]


def same(a, b):
    return all(x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
               for x, y in zip(a, b))


@pytest.mark.filterwarnings("ignore")
def test_a_run_says_so_and_repeats(tmp_path):
    def run(independent, out=None):
        return perturbFromModel(ENDF, {33: None}, 4, seed=1, independentNuclides=independent,
                                outputDir=out, dryRun=True, onMissing="skip",
                                resonanceRegion="evaluated")
    plain, own = run(False), run(True, tmp_path)
    assert same(factors(own), factors(run(True))) and not same(factors(own), factors(plain))
    assert '"independentNuclides": true' in (tmp_path / "run_metadata.json").read_text()
    assert "independent of each other" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_a_processed_file_too(files):  # noqa: F811
    from kika.sampling.processed_perturbation import perturbProcessed

    runs = [perturbProcessed(H5, files / "fe56.covfil", nSamples=4, seed=1,
                             independentNuclides=flag) for flag in (False, True, True)]
    plain, own, again = map(factors, runs)
    assert same(own, again) and not same(own, plain)


def test_the_nuclide_is_the_same_whatever_the_file():
    def suite(target, z, a):
        return SimpleNamespace(target=target, PoPs={target: SimpleNamespace(Z=z, A=a)})

    assert _nuclideStream(kika.read(GNDS)) == nuclideStream(1002)
    isomer = nuclideStream(95242, 1)
    assert _nuclideStream(suite("Am242_m1", 95, 242)) == isomer
    assert _nuclideStream(suite("Am242_e2", 95, 242)) == isomer
    assert _streamOf(SimpleNamespace(za=95642)) == isomer
    assert _streamOf(SimpleNamespace(za=72678)) == nuclideStream(72178, 2)
    assert _streamOf(SimpleNamespace(za=47510)) == nuclideStream(47110, 1)
    assert _streamOf(SimpleNamespace(za=95242, metastable=1)) == isomer
    assert isomer != nuclideStream(95242)
    with pytest.raises(ValueError, match="independentNuclides"):
        _nuclideStream(SimpleNamespace(target="x", PoPs={}))
