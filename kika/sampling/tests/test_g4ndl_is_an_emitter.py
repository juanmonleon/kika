"""``formats=("g4ndl",)``: each elastic realisation written as the nuclide's files for a base.

A sample's files, read back with ``kika.read(format="g4ndl")`` (directly, or
from a working copy of the base they were applied to), carry the realisation
the model held: the 0 K cross section of the reconstructed tape times the MF33
factors, and the MF4 Legendre series times the MF34 factors. A working copy
takes each sample in turn, also after an apply that was cut short, and gives
the base back; the base itself is left as it was.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import kika
import kika.g4ndl.overlay as overlay_module
from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.model_adapter.multiplicity import nubarNode
from kika.nuclear_data.model import Legendre, Regions2d, XYs2d
from kika.g4ndl import (applied_overlay, apply_overlay, prepare_workspace, reset_workspace,
                        write_overlay)
from kika.g4ndl.overlay import STATE_DIR
from kika.sampling.cross_section_sums import Remainder
from kika.sampling.joint_blocks import ComponentKey
from kika.sampling.mf4_positivity import legendre_minimum
from kika.sampling.model_perturbation import (G4NDLOptions, _g4ndlScope, _sumStatements,
                                              _zeroVarianceNotes, perturbFromModel)
from kika.sampling.run_log import RunLog

perturbFromModel = partial(perturbFromModel, corrections="stated")

ROOT = Path(__file__).resolve().parents[2]
TAPE = ROOT / "endf" / "tests" / "data" / "micro_fe56_xs_and_angular.endf"
BASE = ROOT / "g4ndl" / "tests" / "data" / "JEFF-4.0"
REQUEST = {33: [2], 34: [2]}
ELASTIC = ("Elastic/CrossSection/26_56_Iron.z", "Elastic/FS/26_56_Iron.z")


def _state(root: Path):
    return {p.relative_to(root).as_posix(): (p.stat().st_size, os.stat(p).st_mode,
                                             hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*")) if p.is_file()}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _legendre(form):
    """``[(E, coefficients)]`` of a two-body angular form's Legendre series."""
    def leaves(node):
        if isinstance(node, Regions2d):
            return [leaf for child in node.function2ds for leaf in leaves(child)]
        return [node] if isinstance(node, XYs2d) else []
    out = [(f.outerDomainValue, f.coefficients) for leaf in leaves(form.angular)
           for f in leaf.function1ds if isinstance(f, Legendre)]
    assert out
    return out


def _neutron(suite):
    return suite.reactions[2].outputChannel.products.byPid("n")[0]


def _reference(run):
    """The run's own LRP=2 base tape, with every sample's set applied to it."""
    metadata = json.loads(run.files["metadata"].read_text(encoding="utf-8"))
    assert metadata["resonanceRegion"]["reconstructed"]
    endf = read_endf(metadata["resonanceRegion"]["base"])
    suite, _ = decodeReactionSuite(endf)
    lumped, remainders = _sumStatements(suite, endf, None, RunLog())
    for sample in run.samples:
        sample["set"].applyToSuite(suite, multiplicityResolver=nubarNode,
                                   lumped=lumped, remainders=remainders)
    return suite


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    folder = tmp_path_factory.mktemp("base") / "JEFF-4.0"
    shutil.copytree(BASE, folder)
    return folder


@pytest.fixture(scope="module")
def before(base):
    return _state(base)


@pytest.fixture(scope="module")
def run(tmp_path_factory, base, before):
    out = tmp_path_factory.mktemp("g4ndl")
    return perturbFromModel(TAPE, REQUEST, 2, seed=20261128, outputDir=out,
                            formats=("g4ndl",), g4ndl=G4NDLOptions(str(base)))


@pytest.fixture(scope="module")
def reference(run):
    return _reference(run)


def _tree(root: Path):
    """``_state`` of *root* without the working copy's own ``.kika`` folder."""
    return {rel: v for rel, v in _state(root).items() if not rel.startswith(STATE_DIR + "/")}


@pytest.fixture(scope="module")
def plainBase(tmp_path_factory, base, reference):
    """The base with Fe-56's evaluated elastic files added as plain text."""
    folder = tmp_path_factory.mktemp("plain") / "JEFF-4.0"
    shutil.copytree(base, folder)
    staged = write_overlay(base, reference, tmp_path_factory.mktemp("stage") / "o",
                           processes=("elastic",), compressed=False,
                           crossSectionLabel="eval", angularLabel="eval")
    for rel in staged.files:
        shutil.copyfile(staged.output / rel, folder / rel)
    return folder


def test_paths_lists_one_overlay_per_sample(run):
    assert [p.relative_to(run.outputDir).as_posix() for p in run.paths("g4ndl")] == [
        "0000/g4ndl", "0001/g4ndl"]
    assert all(s["files"]["g4ndl"]["manifest"].is_file() for s in run.samples)
    assert all(s["files"]["g4ndl"]["report"] == "clean" for s in run.samples)
    for overlay in run.paths("g4ndl"):
        assert set(_state(overlay)) == set(ELASTIC) | {"kika_manifest.json"}


def test_the_cross_section_read_back_is_the_realisation(run, reference):
    for sample, overlay in zip(run.samples, run.paths("g4ndl")):
        back = kika.read(str(overlay), format="g4ndl", target="Fe56")
        written = back.reactions[2].crossSection["recon"]
        x, y, _ = reference.reactions[2].crossSection[sample["label"]].toEndfRegions()
        assert np.array_equal(written.xs, x)
        np.testing.assert_allclose(written.ys, y, rtol=1e-6, atol=0)
        ex, ey, _ = reference.reactions[2].crossSection["eval"].toEndfRegions()
        assert np.max(np.abs(written.ys / np.interp(written.xs, ex, ey) - 1)) > 1e-3


def test_the_angular_distribution_read_back_is_the_realisation(run, reference):
    for sample, overlay in zip(run.samples, run.paths("g4ndl")):
        back = kika.read(str(overlay), format="g4ndl", target="Fe56")
        written = _legendre(_neutron(back).distribution["eval"])
        model = _legendre(_neutron(reference).distribution[sample["label"]])
        evaluated = _legendre(_neutron(reference).distribution["eval"])
        assert [e for e, _ in written] == [e for e, _ in model]
        for (_, a), (_, b) in zip(written, model):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-12)
        assert any(not np.allclose(a, b, rtol=1e-6) for (_, a), (_, b) in zip(written, evaluated))


def test_a_workspace_takes_each_sample_in_turn_and_gives_the_base_back(run, base, tmp_path):
    root = prepare_workspace(base, tmp_path / "work")
    original = _tree(root)
    first, second = run.paths("g4ndl")
    apply_overlay(root, first)
    assert _tree(root) == {**original, **{rel: v for rel, v in _state(first).items()
                                         if rel in ELASTIC}}
    back = kika.read(str(root), format="g4ndl", target="Fe56")
    alone = kika.read(str(first), format="g4ndl", target="Fe56")
    assert np.array_equal(back.reactions[2].crossSection["recon"].ys,
                          alone.reactions[2].crossSection["recon"].ys)
    apply_overlay(root, second)
    fresh = prepare_workspace(base, tmp_path / "fresh")
    apply_overlay(fresh, second)
    assert _tree(root) == _tree(fresh)
    assert applied_overlay(root)["overlay"] == str(second) and applied_overlay(root)["complete"]
    reset_workspace(root)
    assert _tree(root) == original and applied_overlay(root) is None


def test_an_apply_cut_short_is_undone_by_the_next(run, base, tmp_path, monkeypatch):
    first, second = run.paths("g4ndl")
    root = prepare_workspace(base, tmp_path / "work")
    apply_overlay(root, first)
    real, calls = overlay_module._copyAtomically, []

    def dies(source, target):
        calls.append(target)
        if len(calls) == 2:
            raise KeyboardInterrupt("killed")
        real(source, target)

    monkeypatch.setattr(overlay_module, "_copyAtomically", dies)
    with pytest.raises(KeyboardInterrupt):
        apply_overlay(root, second)
    monkeypatch.setattr(overlay_module, "_copyAtomically", real)
    assert not applied_overlay(root)["complete"]
    apply_overlay(root, second)
    fresh = prepare_workspace(base, tmp_path / "fresh")
    apply_overlay(fresh, second)
    assert _tree(root) == _tree(fresh)


def test_the_other_variant_is_removed_and_put_back(base, plainBase, tmp_path):
    before = _state(plainBase)
    run = perturbFromModel(TAPE, REQUEST, 1, seed=3, outputDir=tmp_path / "run",
                           formats=("g4ndl",), g4ndl=G4NDLOptions(str(plainBase), compressed=True))
    (overlay,) = run.paths("g4ndl")
    manifest = json.loads((overlay / "kika_manifest.json").read_text(encoding="utf-8"))
    assert {(f["path"], f["replaces"]) for f in manifest["files"]} == {
        (rel, rel[:-2]) for rel in ELASTIC}
    root = prepare_workspace(plainBase, tmp_path / "work")
    original = _tree(root)
    apply_overlay(root, overlay)
    for rel in ELASTIC:
        assert (root / rel).is_file() and not (root / rel[:-2]).exists()
    reset_workspace(root)
    assert _tree(root) == original
    assert _state(plainBase) == before


def test_a_working_copy_of_another_base_is_refused(base, plainBase, tmp_path):
    run = perturbFromModel(TAPE, REQUEST, 1, seed=3, outputDir=tmp_path / "run",
                           formats=("g4ndl",), g4ndl=G4NDLOptions(str(plainBase), compressed=True))
    (overlay,) = run.paths("g4ndl")
    with pytest.raises(ValueError, match="is missing"):
        apply_overlay(prepare_workspace(base, tmp_path / "other"), overlay)
    edited = prepare_workspace(plainBase, tmp_path / "edited")
    (edited / ELASTIC[0][:-2]).write_text("not the base's file\n", encoding="ascii")
    with pytest.raises(ValueError, match="is not the file"):
        apply_overlay(edited, overlay)


def test_two_applies_on_one_working_copy_are_kept_apart(run, base, tmp_path):
    root = prepare_workspace(base, tmp_path / "work")
    with overlay_module._Lock(root):
        with pytest.raises(RuntimeError, match="another process"):
            apply_overlay(root, run.paths("g4ndl")[0])
    apply_overlay(root, run.paths("g4ndl")[0])


def test_a_sample_reports_the_bytes_of_its_overlay(run):
    for sample, overlay in zip(run.samples, run.paths("g4ndl")):
        written = sum((overlay / rel).stat().st_size
                      for rel in (*ELASTIC, "kika_manifest.json"))
        assert sample["files"]["g4ndl"]["bytes"] == written
    sizes = [e.payload["bytes"] for e in run.log.events
             if e.kind == "emitted" and e.subject == "g4ndl"]
    assert sizes == [s["files"]["g4ndl"]["bytes"] for s in run.samples]


def test_the_base_library_is_untouched(run, base, before):
    assert _state(base) == before


def test_a_rerun_replaces_its_own_overlays(run, base):
    again = perturbFromModel(TAPE, REQUEST, 1, seed=20261128, outputDir=run.outputDir,
                             formats=("g4ndl",), g4ndl=G4NDLOptions(str(base)))
    assert again.paths("g4ndl") == run.paths("g4ndl")[:1]


def test_an_angular_only_run_writes_the_reconstructed_cross_section(tmp_path, base):
    out = perturbFromModel(TAPE, {34: [2]}, 1, seed=7, outputDir=tmp_path,
                           formats=("g4ndl",), g4ndl=G4NDLOptions(str(base)))
    reference = _reference(out)
    back = kika.read(str(out.paths("g4ndl")[0]), format="g4ndl", target="Fe56")
    x, y, _ = reference.reactions[2].crossSection["eval"].toEndfRegions()
    assert np.array_equal(back.reactions[2].crossSection["recon"].xs, x)
    np.testing.assert_allclose(back.reactions[2].crossSection["recon"].ys, y, rtol=1e-6, atol=0)
    label = out.samples[0]["label"]
    assert label not in reference.reactions[2].crossSection.keys()
    for (_, a), (_, b) in zip(_legendre(_neutron(back).distribution["eval"]),
                              _legendre(_neutron(reference).distribution[label])):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-12)


def test_what_g4ndl_cannot_carry_is_refused_before_anything_is_written(tmp_path, base):
    with pytest.raises(ValueError, match="no G4NDLOptions"):
        perturbFromModel(TAPE, REQUEST, 1, formats=("g4ndl",))
    with pytest.raises(ValueError, match="not a directory"):
        perturbFromModel(TAPE, REQUEST, 1, formats=("g4ndl",),
                         g4ndl=G4NDLOptions(str(tmp_path / "nowhere")))
    with pytest.raises(ValueError, match="resonanceRegion='reconstructed'"):
        perturbFromModel(TAPE, REQUEST, 1, outputDir=tmp_path / "evaluated",
                         formats=("g4ndl",), g4ndl=G4NDLOptions(str(base)),
                         resonanceRegion="evaluated")
    other = ROOT / "endf" / "tests" / "data" / "micro_fe56_mf33.endf"
    with pytest.raises(ValueError, match="nothing this request draws reaches it"):
        perturbFromModel(other, {33: None}, 1, outputDir=tmp_path / "other",
                         formats=("g4ndl",), g4ndl=G4NDLOptions(str(base)))
    assert not (tmp_path / "evaluated" / "0000").exists()
    assert not (tmp_path / "other" / "0000").exists()


ZA = 82208
MT1, MT2, MT4 = (ComponentKey(ZA, 33, mt) for mt in (1, 2, 4))
REMAINDER = {2: (Remainder(total=1, minus=(4, 16, 102), lo=1.5e6, hi=2.0e7),)}


def _blocks(*components, zero=()):
    diagonal = np.concatenate([np.zeros(3) if c in zero else np.full(3, 0.01)
                               for c in components])
    key = ("MF33",)
    return [(key, np.diag(diagonal))], {key: {"components": list(components), "stride": 3}}


def test_a_remainder_drawn_without_its_total_is_named():
    blocks, index = _blocks(MT2, zero=(MT2,))
    (note,) = _zeroVarianceNotes(blocks, index, REMAINDER)
    assert "zero variance in every bin" in note and "MT1 minus MT4" in note
    assert "Add MT1" in note


def test_a_remainder_drawn_with_its_total_is_not_a_finding():
    blocks, index = _blocks(MT1, MT2, MT4, zero=(MT2,))
    assert _zeroVarianceNotes(blocks, index, REMAINDER) == []


def test_a_quantity_with_no_stated_uncertainty_is_named():
    blocks, index = _blocks(MT2, MT4, zero=(MT4,))
    (note,) = _zeroVarianceNotes(blocks, index, {})
    assert note.startswith(MT4.describe()) and "stays as evaluated" in note


def test_g4ndl_takes_mt2_as_a_remainder_and_says_what_it_does_not_write():
    _, index = _blocks(MT1, MT2, MT4)
    note = _g4ndlScope(index, REMAINDER)
    assert "MF33/MT1, MF33/MT4" in note and "do not reach the library" in note
    _, index = _blocks(MT1, MT4)
    assert "MF33/MT1" in _g4ndlScope(index, REMAINDER)
    _, index = _blocks(MT2)
    assert _g4ndlScope(index, REMAINDER) is None
    _, index = _blocks(MT4)
    with pytest.raises(ValueError, match="nothing this request draws reaches it"):
        _g4ndlScope(index, REMAINDER)


@pytest.mark.tape
def test_pb208_jeff40_three_realisations(tmp_path, pb208_jeff40_tape, g4ndl_jeff40_library):
    """Pb-208 of JEFF-4.0 for the JEFF-4.0 G4NDL library, put on one working copy in turn.

    Its MF34 states relative covariances far below -1 at the high orders, so the
    angular distribution is drawn in linear space, and some series go negative in
    mu: what is read back is non-negative everywhere.
    """
    base = Path(g4ndl_jeff40_library)
    elastic = [p.relative_to(base).as_posix() for sub in ("Elastic/CrossSection", "Elastic/FS")
               for p in (base / sub).glob("82_208_Lead*")]
    assert elastic
    before = {rel: _sha(base / rel) for rel in elastic}
    run = perturbFromModel(pb208_jeff40_tape, REQUEST, 3, seed=20261128,
                           outputDir=tmp_path / "run", formats=("g4ndl",),
                           g4ndl=G4NDLOptions(str(base)), space={33: "log", 34: "linear"})
    reference = _reference(run)
    root = prepare_workspace(base, tmp_path / "work")
    for sample, overlay in zip(run.samples, run.paths("g4ndl")):
        apply_overlay(root, overlay)
        back = kika.read(str(root), format="g4ndl", target="Pb208")
        x, y, _ = reference.reactions[2].crossSection[sample["label"]].toEndfRegions()
        assert np.array_equal(back.reactions[2].crossSection["recon"].xs, x)
        np.testing.assert_allclose(back.reactions[2].crossSection["recon"].ys, y,
                                   rtol=1e-6, atol=0)
        written = _legendre(_neutron(back).distribution["eval"])
        model = _legendre(_neutron(reference).distribution[sample["label"]])
        assert [e for e, _ in written] == [e for e, _ in model]
        for (_, a), (_, b) in zip(written, model):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-12)
        assert min(legendre_minimum(a)[0] for _, a in written) >= 0.0
    reset_workspace(root)
    assert {rel: _sha(root / rel) for rel in elastic} == before
    assert {rel: _sha(base / rel) for rel in elastic} == before


@pytest.mark.tape
def test_pb208_b81_elastic_moves_as_the_remainder_of_the_total(
        tmp_path, t3_pb208_b81_tape, g4ndl_jeff40_library):
    """ENDF/B-VIII.1 Pb-208 states MF33 MT2 only as MT1 - MT4 - MT16 - MT102 above 1.5 MeV."""
    alone = perturbFromModel(t3_pb208_b81_tape, {33: [2]}, 1, seed=1, dryRun=True)
    assert any("MF33/MT2" in n and "zero variance" in n and "Add MT1" in n for n in alone.notes)

    run = perturbFromModel(t3_pb208_b81_tape, {33: [1, 2, 4, 16, 102], 34: [2]}, 2,
                           seed=20261128, outputDir=tmp_path, formats=("g4ndl",),
                           g4ndl=G4NDLOptions(str(g4ndl_jeff40_library)))
    assert any("elastic channel only" in n and "MF33/MT1" in n for n in run.notes)
    assert not any("MF33/MT2" in n and "zero variance" in n for n in run.notes)
    reference = _reference(run)
    evaluated = reference.reactions[2].crossSection["eval"]
    for sample, overlay in zip(run.samples, run.paths("g4ndl")):
        back = kika.read(str(overlay), format="g4ndl", target="Pb208")
        written = back.reactions[2].crossSection["recon"]
        x, y, _ = reference.reactions[2].crossSection[sample["label"]].toEndfRegions()
        assert np.array_equal(written.xs, x)
        np.testing.assert_allclose(written.ys, y, rtol=1e-6, atol=0)
        ratio = written.ys / evaluated.evaluate(written.xs)
        assert np.allclose(ratio[written.xs < 1.5e6], 1.0, rtol=1e-6)
        assert np.max(np.abs(ratio[written.xs > 2e6] - 1)) > 1e-2
        for (_, a), (_, b) in zip(_legendre(_neutron(back).distribution["eval"]),
                                  _legendre(_neutron(reference).distribution[sample["label"]])):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-12)
