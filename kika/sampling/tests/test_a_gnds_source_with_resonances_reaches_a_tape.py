"""A GNDS source with resonances is perturbed to a tape when its MF2 can be derived.

The tape a GNDS source is written to needs MF2: without it MF3 in the
resonance region is only the background. MF2 is now derived from a
provenance-free model (Reich-Moore, Breit-Wigner, R-Matrix Limited and the
unresolved range), so the refusal is the deriver's own verdict: a range it
cannot state refuses, with its reason; a declared approximation (LAD) does not.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest

import kika
from kika.endf import read_endf
from kika.sampling.model_perturbation import _resonanceRefusal, perturbFromModel

perturbFromModel = partial(perturbFromModel, corrections="stated")

DATA = Path(__file__).resolve().parents[2] / "endf" / "tests" / "data"
BY_FILE = {33: None, 34: {"mt": [2], "index": [1, 2, 3]}}


def _viaGnds(name, tmp_path):
    path = tmp_path / f"{name}.gnds.xml"
    kika.write(kika.read(str(DATA / name)), str(path), format="gnds")
    return path


@pytest.mark.parametrize("name", ["micro_mn55_mf2.endf", "micro_ne20_covcheck.endf"])
def test_a_range_the_deriver_writes_is_not_refused(name, tmp_path):
    suite = kika.read(str(_viaGnds(name, tmp_path)))
    assert suite.resonances.resolved
    assert _resonanceRefusal(suite, 2525) is None


def test_a_range_the_deriver_cannot_write_is_refused_with_its_reason(tmp_path):
    from kika.nuclear_data.model.resonances import RadiusPolicy

    suite = kika.read(str(_viaGnds("micro_ne20_covcheck.endf", tmp_path)))
    formalism = suite.resonances.resolved[0].formalism
    formalism.radiusPolicy = RadiusPolicy(channelMode="constant", channelRadius=4.0)
    why = _resonanceRefusal(suite, 1025)
    assert why is not None and "NAPS=2" in why


def test_a_gnds_source_with_resonances_is_written_as_a_tape(tmp_path):
    gnds = _viaGnds("micro_fe56_xs_and_angular.endf", tmp_path)
    run = perturbFromModel(str(gnds), BY_FILE, 1, seed=5, outputDir=tmp_path / "out",
                           formats=("endf-tape",))
    tape = run.samples[0]["files"]["endf-tape"]
    assert 2 in read_endf(str(tape), mf_numbers=[2]).mf


def test_its_cross_sections_move_as_the_tapes_do(tmp_path):
    """The background under the resonances is MF3: both routes perturb it alike."""
    source = str(DATA / "micro_fe56_xs_and_angular.endf")
    gnds = _viaGnds("micro_fe56_xs_and_angular.endf", tmp_path)
    runs = [perturbFromModel(path, BY_FILE, 1, seed=5, outputDir=tmp_path / name,
                             formats=("endf-tape",), resonanceRegion="evaluated")
            for name, path in (("tape", source), ("gnds", str(gnds)))]
    tapes = [read_endf(str(run.samples[0]["files"]["endf-tape"]), mf_numbers=[3]) for run in runs]
    for mt in (1, 2, 102):
        assert str(tapes[0].mf[3].mt[mt]) == str(tapes[1].mf[3].mt[mt]), mt


def _bothRoutes(tmp_path, mode):
    source = str(DATA / "micro_fe56_xs_and_angular.endf")
    gnds = _viaGnds("micro_fe56_xs_and_angular.endf", tmp_path)
    return [perturbFromModel(path, {33: [2]}, 1, seed=5, outputDir=tmp_path / f"{name}-{mode}",
                             formats=("endf-tape",), resonanceRegion=mode)
            for name, path in (("tape", source), ("gnds", str(gnds)))]


def _metadata(run):
    import json

    tape = Path(run.samples[0]["files"]["endf-tape"])
    return json.loads((tape.parents[1] / "run_metadata.json").read_text(encoding="utf-8"))


def test_a_gnds_source_is_reconstructed_as_the_tape_is(tmp_path):
    """Same perturbed MF3, but for the energy GNDS does not repeat (862047.8 eV, a value on the line)."""
    import numpy as np

    runs = _bothRoutes(tmp_path, "reconstructed")
    assert [_metadata(run)["resonanceRegion"]["reconstructed"] for run in runs] == [True, True]
    tapes = [read_endf(str(run.samples[0]["files"]["endf-tape"]), mf_numbers=[3]) for run in runs]
    for mt in (1, 2, 102):
        (xa, ya), (xb, yb) = [(np.asarray(t.mf[3].mt[mt].energies, float),
                               np.asarray(t.mf[3].mt[mt].cross_sections, float)) for t in tapes]
        assert set(xa) ^ set(xb) <= {862047.8}, mt
        common = np.isin(xa, xb)
        assert np.array_equal(ya[common], yb[np.isin(xb, xa)]), mt


def test_evaluated_mode_warns_for_a_gnds_source_as_for_the_tape(tmp_path):
    runs = _bothRoutes(tmp_path, "evaluated")
    for run in runs:
        assert any(n.startswith("resonanceRegion='evaluated' on a tape with a resonance region")
                   for n in run.notes)
        log = (Path(run.samples[0]["files"]["endf-tape"]).parents[1] / "run.log.jsonl").read_text(
            encoding="utf-8")
        assert '"resonance_background_only"' in log


def test_a_gnds_source_whose_resonances_cannot_reach_mf2_is_refused(tmp_path):
    """Two J of one L with different channel radii: LRF=3 has one radius per l."""
    suite = kika.read(str(_viaGnds("micro_fe56_xs_and_angular.endf", tmp_path)))
    entrance = next(c for g in suite.resonances.resolved[0].formalism.spinGroups
                    for c in g.channels if c.label == "neutron" and c.L == 1)
    entrance.scatteringRadius = 6.0
    path = tmp_path / "two-radii-of-one-l.gnds.xml"
    kika.write(suite, str(path), format="gnds")
    with pytest.raises(ValueError, match="the spin groups of L=1 disagree on the radius"):
        perturbFromModel(str(path), {33: [2]}, 1, seed=5, outputDir=tmp_path / "out",
                         formats=("gnds",))
