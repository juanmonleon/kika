"""The adapters must stay off every critical path but their own.

``kika.endf.model_adapter`` and ``kika.ace.model_adapter`` each import the whole
GNDS model. If anything in ``kika.endf``/``kika.ace`` imports *them* at module
scope, then ``read_endf`` and ``read_ace`` — which the cluster pipeline, the
desktop app and every notebook call — start building the model on every parse,
and ``import kika`` gets slower for everyone to no purpose.

There is a second, sharper reason, and it has bitten before. A lazy import from
an app-reachable code path is invisible to PyInstaller's modulegraph, so a
package missing from kika-app's ``hiddenimports`` raises ``ModuleNotFoundError``
in the frozen binary and nowhere else — dev, tests and CI all green. That is the
exact failure nine other modules were found in. When the flat classes
became façades, ``kika.endf.model_adapter`` and ``kika.nuclear_data.model`` were
still absent from that list, and the desktop app would have broken the first
time it read a cross section. They are in the spec now; keep them there.

So this file is no longer "nothing imports the adapter" — it is "only these
modules do", which is a scoreboard rather than a prohibition. The allowlist has
**two halves with opposite futures**: the four flat-class façades, which empty
when the classes go in 1.0, and the front door `kika/_read.py`, which is the
library's public entry onto the model and stays forever. They are kept as
separate sets so that neither is mistaken for the other.

It lives under the ENDF adapter's tests and covers both adapters, rather than
being copied into each: one place to add the third adapter to.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
ADAPTERS = ("kika.endf.model_adapter", "kika.ace.model_adapter")

#: The only modules allowed to import an adapter, and why.
#:
#: **The façades added these, and it is a real cost rather than a formality.** The
#: flat classes are façades over the model now, so their ``from_endf`` reaches
#: the adapter — inside the method, never at module scope, so ``read_endf`` is
#: still untouched and the dormancy test below still holds.
#:
#: What it does cost is the frozen build. ``kika.endf.model_adapter`` and
#: ``kika.nuclear_data.model`` were absent from kika-app's PyInstaller
#: ``hiddenimports``, and modulegraph cannot see a function-scope import — so
#: the first version of the façade would have raised ``ModuleNotFoundError``
#: the first time the desktop app read a cross section, with dev, tests and CI
#: all green. They are in the spec now. **Adding a module here means checking
#: that spec.**
FACADE_IMPORTERS = {
    "kika/nuclear_data/cross_section.py",
    "kika/nuclear_data/angular_distribution.py",
    "kika/nuclear_data/resonance_parameters.py",
    "kika/nuclear_data/nuclide_info.py",
}

#: Modules that import an adapter **and are meant to, permanently**.
#:
#: Kept apart from ``FACADE_IMPORTERS`` because the two have opposite futures.
#: That list is a deprecation scoreboard that empties at 1.0; this one is the
#: library's public entry point and empties never. Merging them would mean that
#: when the flat classes go, whoever deletes the last façade entry finds the list
#: still non-empty and has to work out why.
#:
#: **The front door was added on 2026-08-10.** ``kika/_read.py`` is
#: ``kika.read`` — the one door onto the model — so importing the adapters is its
#: entire job. It does so *inside* ``_readEndf``/``_readAce`` rather than at
#: module scope, which is what keeps ``import kika`` from waking the model.
#:
#: **The frozen build was checked, and needs nothing.** A function-scope import
#: is invisible to PyInstaller's modulegraph, so the rule stands: adding an entry
#: here means checking kika-app's ``kika-api.spec``. Checked on 2026-08-10 —
#: ``kika.nuclear_data.model``, ``kika.endf.model_adapter`` and
#: ``kika.ace.model_adapter`` are already in ``hiddenimports`` (spec lines
#: 143-146) since the façades, and **kika-app calls no ``kika.read``** (zero grep
#: hits), so no spec change was owed. If the app ever does call it, ``kika._read``
#: has to go in that list — it is reached through ``kika.__getattr__``, which
#: modulegraph cannot see either.
#:
#: **The PFNS sampling work (2026-08-10) added the second.**
#: ``kika/sampling/mf35_sampling.py`` reads MF35 into a ``CovarianceSuite``,
#: because the library's format-agnostic covariance object is the GNDS one and
#: a PFNS-specific container would have been the fourth. The import is inside
#: ``build_pfns_covariance``, so ``import kika.sampling`` — which the cluster
#: pipeline does on every run — still does not wake the model.
#:
#: **The frozen build was checked and needs nothing.** kika-app imports
#: ``kika.sampling.{mf31_sampling, utils, ace_perturbation,
#: ace_perturbation_separate, endf_perturbation, nubar_perturbation}`` and none
#: of the PFNS modules (grep, 2026-08-10), so no path in the app reaches this
#: import. If the app ever calls ``perturb_pfns_files``, ``kika-api.spec``'s
#: ``hiddenimports`` is where that has to be recorded.
#:
#: **The sampling migration (2026-08-11) added the third.**
#: ``kika/sampling/endf_perturbation.py`` reads MF34 into a ``CovarianceSuite``
#: in ``load_mf34_suite``, for the same reason the PFNS entry above does: the
#: library's format-agnostic covariance object is the GNDS one, and the
#: alternative was keeping ``LegendreCovariance`` on the sampling path forever.
#: The import is inside the function, so ``import kika.sampling`` still does not
#: wake the model.
#:
#: **The frozen build was checked, and this one is a live app path** — unlike the
#: PFNS entry. kika-api's ``routers/sampling.py`` imports ``perturb_ENDF_files``
#: at module scope and calls it, so the adapter really is reached in the frozen
#: binary. It needs no spec change *only* because ``kika.endf.model_adapter``
#: and ``kika.nuclear_data.model`` are already in ``kika-api.spec``'s
#: ``hiddenimports`` since the façades (spec lines 143-146). Verified 2026-08-11 —
#: if those entries are ever removed, this endpoint breaks in the frozen build
#: and nowhere else.
#:
#: **The reconstruction move (2026-08-12) added the fourth; it left with the legacy
#: reconstructor on 2026-10-08.**
#: ``kika/endf/processing/reconstruct.py`` was the ENDF adapter for resonance
#: reconstruction: MF2/151 in, ``MF3MT`` out. The physics moved onto the model,
#: so the middle of that sandwich is now ``decodeMF2MT151`` — which makes this
#: module an ENDF↔model boundary, and that is exactly what the adapter is for.
#: The alternative was to keep converting through the flat
#: ``ResonanceParameters``, whose ``c3..c6`` cannot hold an LRF=7 spin group,
#: and that is the defect the move exists to fix.
#:
#: The imports are inside ``reconstruct()``, so ``import kika.endf.processing``
#: — which kika-app does, for ``detect_resonance_bounds`` — still does not wake
#: the model. **The frozen build was checked and needs nothing:**
#: ``kika.endf.model_adapter`` and ``kika.nuclear_data.model`` have been in
#: ``kika-api.spec``'s ``hiddenimports`` since the façades (spec lines 143-146),
#: and no path in kika-app reaches this function — the app reconstructs with
#: NJOY, through ``kika.processing.njoy_reconstruct``.
#: **§2.8 (2026-08-20) added the fifth.** ``kika/endf/writers/assemble.py`` is
#: the whole-file model → ENDF-6 writer: a ``ReactionSuite`` in, a tape out. It
#: is the mirror of ``kika/_read.py``'s ENDF half and importing the adapter is
#: its entire job, so it belongs in this half of the list rather than the
#: façade half. Every import is inside a function, so
#: ``import kika.endf.writers`` — which kika-app does, for ``section_ops`` and
#: ``update_directory`` — still does not wake the model.
#:
#: **The frozen build was checked and needs nothing, and the reason is not the
#: one the entries above give.** kika-app reaches no path in this module (grep
#: for ``kika.endf.writers.assemble``, ``writeEndfTape`` and ``kika.write``:
#: zero hits, 2026-08-20), which is what makes it safe — *not* the adapter
#: being in ``kika-api.spec``'s ``hiddenimports``, because as of 2026-08-20 it
#: is **not**: the four model/adapter entries are commented out and parked
#: there deliberately, since the commit the app pins predates them. If the app
#: ever calls this writer, restoring those four is a precondition, and the
#: comment block at ``kika-api.spec:128-153`` is where that is written down.
#: **The model-side perturbation work (2026-08-29) added the fifth.**
#: ``kika/sampling/mf33_sampling.py`` decodes MF33 and MF31 into a
#: ``CovarianceSuite`` in ``loadCrossSectionBlocks``, which is the model-side
#: source the MF33/MF31 draw was missing -- the same reason as the MF35 and MF34
#: entries above, one file later: the library's format-agnostic covariance object
#: is the GNDS one. The import is inside the function, so ``import
#: kika.sampling`` -- which the cluster pipeline does on every run -- still does
#: not wake the model.
#:
#: **The frozen build was checked and needs nothing.** kika-api reaches
#: ``mf33_sampling`` transitively (``routers/sampling.py`` -> ``pendf_perturbation``),
#: but it calls **none** of the functions added there -- zero grep hits for
#: ``loadCrossSectionBlocks`` / ``load_mf33_blocks`` / ``build_mf31_blocks`` in
#: kika-app on 2026-08-29 -- and the two modules the import pulls in have been in
#: ``kika-api.spec``'s ``hiddenimports`` since the façades (spec lines 162-165)
#: regardless. That stays true when the call sites do move: the same two entries
#: cover it.
#:
#: **The joint MF33xMF34 sampler (2026-08-24) added the sixth.**
#: ``kika/sampling/joint_mf33_mf34.py`` assembles the ``(sigma, a_1..a_L)``
#: covariance of the Fe-56 deliverable's ``_a0cross`` tape as ONE block, and it
#: reads the shape half through ``decodeCovarianceSuite`` for the same reason
#: ``mf35_sampling.py`` above does: the library's format-agnostic covariance
#: object is the GNDS one. The import is inside the function, so
#: ``import kika.sampling`` still does not wake the model.
#:
#: **The frozen build was checked and needs nothing**, on ``assemble.py``'s
#: grounds and not on the adapter being in the spec: kika-app reaches no path in
#: this module. ``kika-api`` imports six ``kika.sampling`` modules by name --
#: ``utils``, ``ace_perturbation``, ``endf_perturbation``,
#: ``ace_perturbation_separate``, ``nubar_perturbation`` and ``mf31_sampling``
#: -- and this is not one of them (grep for ``joint_mf33_mf34``: zero hits,
#: 2026-08-24). It is a thesis-pipeline module, not an app path.
PERMANENT_IMPORTERS = {
    "kika/_read.py",
    # ``kika.write``, the other half of the front door: since 2026-10-14
    # ``format="ace"`` encodes the model with the ACE adapter's
    # ``writeAceSuite``, imported inside ``write`` so that ``import kika`` does
    # not wake the model. Frozen build: ``kika.ace.model_adapter`` (in
    # kika-api.spec's hiddenimports) imports ``.encode`` at module scope.
    "kika/_write.py",
    "kika/sampling/mf35_sampling.py",
    "kika/sampling/endf_perturbation.py",
    "kika/sampling/mf33_sampling.py",
    # MF31 from a model suite reads its nu-bar back through `encodeMF1MT452`
    # and siblings; the adapter package imports `.multiplicity` itself.
    "kika/sampling/mf31_sampling.py",
    # The model-side pipeline. It is on this list for the same reason the three
    # sampling modules above are -- a driver that perturbs the model has to
    # decode a tape into it and encode sections back out -- and it costs the
    # frozen build nothing new: `kika.endf.model_adapter` and
    # `kika.nuclear_data.model` are already in kika-api.spec's hiddenimports
    # (lines 198-200), and the desktop app does not call this module at all.
    "kika/sampling/model_perturbation.py",
    # `run.angular_covariance()` tells the form of the records of File 34 as the
    # adapter does when it puts them into the model. Imported inside the function.
    # Frozen build: `kika.endf.model_adapter`, in kika-api.spec's hiddenimports,
    # imports `.covariances` itself.
    "kika/endf/angular_covariance.py",
    # A COVFIL, COVERX or BOXER matrix becomes the covariance sections of a suite in the
    # form that the adapter gives to MF33 (`_matrixForm`). Imported inside the function.
    # Frozen build: as above, and the module itself is in that list.
    "kika/sampling/processed_perturbation.py",
    # The elastic adjustment's tape: it patches MF3/MT1-2 and MF4/MT2 of the
    # adjusted model into the source tape, as `_emitEndfDelta` above does, so it
    # decodes the tape and encodes those sections with the adapter. Frozen build:
    # the app does not call it, and `kika.endf.model_adapter` is in
    # kika-api.spec's hiddenimports.
    "kika/endf/writers/elastic_adjustment.py",
    "kika/sampling/joint_mf33_mf34.py",
    "kika/endf/writers/assemble.py",
    # The ENDF door for a decay or fission-yield evaluation, which
    # is a PoPs and not a reactionSuite; `kika.write` reaches it as it reaches
    # `assemble`. Frozen build: kika-api.spec needs
    # `kika.endf.model_adapter.decay_sublibrary` and `.fission_yields` in its
    # hiddenimports.
    "kika/endf/writers/sublibrary.py",
    # The PENDF of processed data, which `kika.write` reaches as it reaches
    # `assemble`: it takes the number of a library (NLIB) from the adapter, so that
    # the two writers of MF1/451 share one table. Frozen build: the adapter package
    # imports `.mf1_header` itself, and `kika.endf.writers.pointwise` is in
    # kika-api.spec's hiddenimports.
    "kika/endf/writers/pointwise.py",
    # The ENDF door for a PENDF processed with its evaluation: it decodes both tapes
    # into the model, as `kika/endf/reconstruction.py` decodes one. Imported inside the
    # functions, so `import kika.endf` does not wake the model. Frozen build:
    # `kika.endf.model_adapter` is in kika-api.spec's hiddenimports, and `kika/endf/__init__.py`
    # imports this module at module scope.
    "kika/endf/from_pendf.py",
    # G4NDL's photon bodies are ENDF's MF12-15 field for field, and they go
    # into the model through the ENDF photon adapter on
    # purpose: one path for photons into the model, not two. Imported inside the
    # functions that decode or encode a final state, so parsing G4NDL does not
    # wake the model. Frozen build: `kika.g4ndl.photons` and
    # `kika.endf.model_adapter.photons` go in kika-api.spec's hiddenimports
    # (kika-app/docs/PHOTONS_DECAY_PLAN.md).
    "kika/g4ndl/photons.py",
    # The photon quantities of `kika.plotting` (2026-10-10). A photon line is
    # read from the model (`kika.nuclear_data.photon_production`), which is
    # format-free, so an ENDF tape handed to `plottable(..., "photon_production")`
    # has to be decoded into it first, once, and cached on the tape. Imported
    # inside `_endf_photon_suite`, so `import kika.plotting` does not wake the
    # model. Frozen build: the app reads photons through kika-api's own decode
    # (`kika.endf.model_adapter` is in kika-api.spec's hiddenimports) and only
    # the generated scripts reach this path, outside the frozen binary.
    "kika/plotting/quantities.py",
    # Layer 1 for MF32 (2026-10-06). Its rows are resonance parameters, and the
    # only reader of the §32 layouts is `decodeMF32MT`; a second one inside the
    # checks is what the plan rules out. The import is inside `check_mf32`, so
    # `import kika.endf` -- which imports the checks -- still does not wake the
    # model. Frozen build: `kika.endf.model_adapter` is in kika-api.spec's
    # hiddenimports (line 276), and the app's only route into the checks, the
    # pre-flight's `_attachLayer1`, asks for MF31/33/34 and never reaches MF32.
    "kika/endf/checks/mf32.py",
    # The ENDF door into kika's own resonance reconstruction (2026-10-10), the
    # engine the desktop app and its generated scripts use instead of NJOY. A
    # tape has to be decoded into the model before the format-free engine can
    # run, exactly as `kika/_read.py` does. Imported inside `reconstruct_endf`,
    # so `import kika.endf` does not wake the model. Frozen build: kika-api
    # calls this module, so `kika.endf.reconstruction`, `kika.endf.model_adapter`,
    # `kika.processing.resonances.*` and `_rm_native` must be in kika-api.spec's
    # hiddenimports (the app's session for this change owns that list).
    "kika/endf/reconstruction.py",
    # Staged processing (2026-10-12), the `reconstruction.py` door carried on to
    # Doppler, URR tables, heating and the HDF5/PENDF/GNDS writers. It decodes
    # the whole tape into the model for the HDF5 writer (`_full_suite`) and one
    # broadened MF3 back for each heated tape (`_write_heated_material`). Both
    # imports are inside methods, so `import kika.endf` does not wake the model.
    # Frozen build: kika-api runs it through `kika_processing_worker`;
    # `kika.endf.model_adapter` is in kika-api.spec's hiddenimports, and
    # `.residuals`, `kika.hdf5.processing` and `kika.hdf5.writer` were added
    # there with this entry.
    "kika/endf/process.py",
    # Three modules behind `process.py`, which imports them inside its methods: the
    # group averages, what Files 31, 33 and 40 state, and the ranges of File 32.
    "kika/endf/group_averages.py",
    "kika/endf/interval_statements.py",
    "kika/endf/resonance_covariance.py",
    # The HDF5 writer's processing (`processSuite`) reads what only the ENDF
    # adapter derives: the QM and LR of MF3 (`reactionQValues`,
    # `reactionBreakups`), the photons of MF13 (`photonProductions`) and which
    # level an MT names (`levelSeries`).
    # Copying them would be a second definition. Imported inside the functions
    # that need them. Frozen build: as above.
    "kika/hdf5/processing.py",
    # The G4NDL inelastic writer (2026-10-13): an MF6 photon whose lines
    # the ENDF decoder split into products goes back to one product with its
    # lines first, as G4NDL tables them, through `mergedLineSpectra` -- the
    # same bookkeeping, and the same reason, as `kika/hdf5/processing.py`
    # above. Imported inside the function that encodes a final state. Frozen
    # build: `photon_lines` is a static import of `model_adapter.energy_angle`,
    # so `kika.endf.model_adapter` in kika-api.spec's hiddenimports carries it.
    "kika/g4ndl/inelastic_encode.py",
    # The G4NDL capture writer (2026-10-20): MT102's photons go back to one MF6
    # product through `mergedLineSpectra`, as in the inelastic writer above.
    # Same import site and frozen build.
    "kika/g4ndl/capture.py",
    # The target mass the G4NDL writers share (2026-12-16): PoPs' atomic mass through
    # `_massAmu`, imported inside the function. Same frozen build.
    "kika/g4ndl/_linear.py",
    # The photonuclear ACE tables (2026-10-20): a product's angular and
    # correlated records are the ACE encoder's (`_angularRecord`,
    # `_correlatedRecord`, `_frameOf`), not a second copy of them. Imported
    # inside the functions that build a particle's block. Frozen build:
    # `kika.ace.model_adapter`, in kika-api.spec's hiddenimports, imports
    # `.encode` at module scope.
    "kika/ace/processing/photonuclear/tables.py",
    # The ENDF door of a thermal-scattering evaluation (2026-10-11): an MF7
    # tape becomes a model suite exactly as `kika/_read.py` makes one, inside
    # `read_tsl`. Frozen build: `kika.tsl.read` and `kika.endf.model_adapter`
    # are both in kika-api.spec's hiddenimports.
    "kika/tsl/read.py",
}

ALLOWED_IMPORTERS = FACADE_IMPORTERS | PERMANENT_IMPORTERS


def _importers(adapter: str, root: Path | None = None) -> list[str]:
    """Every **shipped** module under kika/ that imports ``adapter``.

    Adapter packages are skipped for the obvious reason. Test packages are
    skipped for a stated one: both harms this ratchet guards against are harms to
    *shipped* code — ``read_endf`` building the model on every parse, and a
    function-scope import PyInstaller cannot see. A test module is on neither the
    pipeline's path nor the frozen build's, and a test that checks the adapter has
    to import the adapter. Scanning them would make the ratchet fire on its own
    coverage, and the usual fix for that is to delete the coverage.
    """
    root = root if root is not None else REPO_ROOT
    found: list[str] = []
    for path in sorted((root / "kika").rglob("*.py")):
        relative = path.relative_to(root)
        if "model_adapter" in relative.parts or "tests" in relative.parts:
            continue
        # ``ALLOWED_IMPORTERS`` spells its paths with forward slashes, so the
        # entries have to as well: ``str(WindowsPath)`` uses backslashes and
        # every comparison against the allowlist would be a miss, which reads
        # as "nothing imports the adapter" rather than as a broken test.
        posix = relative.as_posix()
        # Python source is UTF-8 by definition (PEP 3120); ``read_text`` without
        # it uses the locale encoding, which on Windows is cp1252 and raises a
        # SyntaxError on the first non-Latin-1 identifier in the tree.
        tree = ast.parse(
            path.read_text(encoding="utf-8", errors="replace"), filename=str(path)
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if _resolves_to(node, relative, adapter):
                    found.append(f"{posix}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(adapter):
                        found.append(f"{posix}:{node.lineno}")
    return found


def _resolves_to(node: ast.ImportFrom, relative: Path, adapter: str) -> bool:
    """Does this ``from ... import`` name the adapter, absolute *or* relative?

    **Relative imports used to slip through**, and that is not hypothetical:
    ``from ..endf.model_adapter import decodeCovarianceSuite`` inside
    ``kika/sampling/`` has ``node.module == "endf.model_adapter"``, which does
    not start with ``kika.endf.model_adapter``, so the ratchet said nothing. A
    module could evade the allowlist by spelling its import differently, which
    is exactly the sort of accident this file exists to prevent. Found while
    adding the PFNS entry above; the import there is absolute now *and* on the
    list, but the hole is closed here so the next one cannot choose.
    """
    module = node.module or ""
    if node.level == 0:
        return module.startswith(adapter)
    # `relative` is like kika/sampling/mf35_sampling.py; level 1 is its own
    # package, level 2 the parent, and so on.
    package = relative.parts[:-1]
    base = package[: len(package) - (node.level - 1)]
    resolved = ".".join([*base, module]) if module else ".".join(base)
    return resolved.startswith(adapter)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_only_the_facades_and_the_front_door_import_the_adapter(adapter):
    unexpected = [
        entry for entry in _importers(adapter)
        if entry.rsplit(":", 1)[0] not in ALLOWED_IMPORTERS
    ]
    assert not unexpected, (
        f"{adapter} is imported by a module that is neither one of the four flat "
        f"classes nor the front door:\n  " + "\n  ".join(unexpected)
        + "\n\nIt pulls in the whole GNDS model. Code that wants the model should "
          "ask the adapter for it directly, not reach it through kika.nuclear_data. "
          "There is one public entry point onto the model and it is kika.read; a "
          "second one is almost certainly a mistake. If it really is not, add it "
          "to PERMANENT_IMPORTERS *and* to kika-app/kika-api.spec's hiddenimports "
          "-- a function-scope import is invisible to PyInstaller."
    )


def test_the_allowlist_has_no_stale_entries():
    """A module that stopped importing the adapter must leave the list.

    Same shape as ``test_layering.py``'s ratchet: the list is a scoreboard for a
    deprecation, and it should only ever shrink. When the flat classes go in 1.0
    it empties and this file goes back to asserting *nothing* imports them.
    """
    importing = {
        entry.rsplit(":", 1)[0]
        for adapter in ADAPTERS for entry in _importers(adapter)
    }
    stale = sorted(ALLOWED_IMPORTERS - importing)
    assert not stale, (
        f"these no longer import an adapter and should be removed from "
        f"ALLOWED_IMPORTERS: {stale}"
    )


#: Built by concatenation rather than `textwrap.dedent` on an f-string: `body`
#: is multi-line, so its second line lands at column 0 and dedent then finds a
#: common prefix of "" and strips nothing, leaving the template's own lines
#: indented. The failure is an IndentationError in the subprocess, which reads
#: like the test being wrong about imports.
_LEAK_CHECK = """
leaked = sorted(
    m for m in sys.modules
    if m.startswith("kika.nuclear_data.model")
    or m.startswith("kika.endf.model_adapter")
    or m.startswith("kika.ace.model_adapter")
)
assert not leaked, "the model was built: " + ", ".join(leaked)
print("clean")
"""


def _leakCheck(body: str) -> str:
    return "import sys\n" + body + "\n" + _LEAK_CHECK


def _runClean(body: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", _leakCheck(body)],
        capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip() == "clean"


def test_reading_an_endf_file_does_not_build_the_model(micro_tape):
    """The runtime half: parsing a tape must not wake the model."""
    _runClean(
        "from kika.endf.read_endf import read_endf\n"
        f"read_endf({str(micro_tape)!r})"
    )


@pytest.mark.tape
def test_reading_an_ace_file_does_not_build_the_model(fe56_ace):
    """The same, for ACE. ``tape``-marked: no ACE fixture is committed."""
    _runClean(
        "from kika.ace import read_ace\n"
        f"read_ace({str(fe56_ace)!r})"
    )


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_the_check_would_notice_an_importer(tmp_path, adapter):
    """A ratchet nobody has seen fail is not a ratchet."""
    fake = tmp_path / "kika" / "endf"
    fake.mkdir(parents=True)
    (fake / "innocent.py").write_text("import numpy\n")
    (fake / "guilty.py").write_text(f"from {adapter}.decode import somethingOrOther\n")

    found = _importers(adapter, root=tmp_path)
    assert found == ["kika/endf/guilty.py:1"]
    assert found[0].rsplit(":", 1)[0] not in ALLOWED_IMPORTERS
