"""Perturb on the model, write to whichever format is asked for.

:func:`perturbFromModel` reads a tape once, assembles whatever covariance the
request names (cross sections, angular distributions, multiplicities, fission
spectra, in any combination), decides from the file which of them have to be
drawn together, draws, puts each realisation on the model nodes it belongs to,
and writes it in the formats asked for.

Not everything it draws is a factor. MF35's bands are the absolute covariance of
group-integrated probabilities, so they are drawn linearly as deltas while the
other three files are drawn as factors (in log space by default). One request
may carry both: the draw is split by what each covariance states, not by what
the caller asked for.

Conditioning is a pre-flight (:mod:`kika.cov.conditioning`), not an automatic
fix. By default the run inspects its own blocks and applies the pre-flight's
recommendation, which repairs definiteness and nothing else; a caller can hand in
an edited plan, or ``False`` to draw the blocks as stated. The plan goes in the
run directory next to the realisations. ``psdMethod`` defaults to ``"none"``
because the repairs have been made and named before the draw.

Every stage is a timed event with its numbers on a ``RunLog``, written as
``run.log.jsonl`` with ``report.html`` built from it, also when the run fails or
is stopped. ``dryRun=True`` does everything but write the samples. Every
realisation goes to one ``factors.parquet``, with its index in the table's own
metadata.

The emitters declare what they cannot carry. ``endf-delta`` re-encodes only the
sections a realisation touched and patches them into the tape that was read, so
everything else survives verbatim (the MF1/MT451 directory is rebuilt). ``endf-tape`` and ``gnds`` write the whole
model, which can hold less than the tape: whatever the decoder kept only as
declared bytes (MF1/460, MF8-10) and the covariance a realisation does not
restate. ``g4ndl`` writes the elastic channel alone, from the 0 K reconstructed
cross section, as the nuclide's files for a base G4NDL library; what the draw
moves in other reactions stays on the model, with a warning.
"""
from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from kika._covariance_forms import local_sections
from kika.cov.conditioning import block_key_text
from kika.sampling.errors import LogDomainError
from kika.sampling.joint_blocks import (assembleRequest, collectEntries,
                                        componentDomains, describeRequest)
from kika.sampling.model_blocks import mf34_frames
from kika.sampling.perturbation_set import PerturbationSet

__all__ = ["perturbFromModel", "RunResult", "EMITTERS", "TAPE_EMITTERS", "AceOptions",
           "HDF5Options", "G4NDLOptions"]

#: The formats a realisation can be written as, and what each one is for.
#:
#: ``"endf-delta"``
#:     Re-encode only the sections the realisation touched and patch them into
#:     the source tape. The fidelity option: every section the realisation did
#:     not touch, modelled or not, survives byte for byte, because it is never
#:     re-rendered; only the MF1/MT451 directory is rebuilt. This is what a
#:     propagation run wants.
#: ``"endf-tape"``
#:     ``kika.write(..., format='endf')``: the whole tape assembled from the
#:     model, under the realisation's label with a fall back to ``eval`` for
#:     everything the draw did not cover. Says in its report what the model
#:     could not carry.
#: ``"gnds"``
#:     ``kika.write(..., format='gnds')``: a ``reactionSuite`` carrying **both**
#:     forms -- the evaluated one and the realisation, each under its own label,
#:     as the GNDS writer does with a multi-form container. The covariance is
#:     not rewritten: a realisation does not restate the matrix it came from.
#: ``"ace"``
#:     One ACE (and its xsdir line) per temperature, under ``NNNN/ace/``. With
#:     ``AceOptions(engine="njoy")``, NJOY runs on the realisation's ENDF tape and
#:     its own input, listing and output go under ``NNNN/njoy/`` (with
#:     ``keepNjoyFiles=False`` they go to a temporary folder that is deleted, and
#:     ``njoy/`` stays empty); the tape is the ``endf-delta`` of the sample if
#:     that emitter ran, else the ``endf-tape``. If neither was asked for, one is
#:     produced on demand: the ``endf-delta`` when the source is a tape, otherwise
#:     the ``endf-tape`` written from the model. With ``engine="kika"`` kika writes the ACE from the model and no
#:     tape is needed. Needs an :class:`AceOptions`. A dry run validates the
#:     options and runs nothing; with ``engine="njoy"`` and no NJOY executable
#:     the engine becomes ``"kika"`` and the run records a warning.
#: ``"hdf5"``
#:     OpenMC's HDF5 (:mod:`kika.hdf5`), one ``<nuclide>.h5`` per sample under
#:     ``NNNN/hdf5/`` with every temperature asked for, and -- when a base
#:     library is named -- ``NNNN/cross_sections.xml``, an overlay sending the
#:     nuclide to the sample's file and everything else to the base library.
#:     The realisation is multiplied at 0 K and broadened to each temperature
#:     by kika, with the sample's own KERMA and damage. The
#:     URR probability tables are computed **once**, on the unperturbed
#:     evaluation, and shared: their shapes are not perturbed; the sample's
#:     MF33 reaches them (factors on its smooth cross sections, LSSF=1; band
#:     cross sections scaled by it in processSuite, LSSF=0). Needs an
#:     :class:`HDF5Options`.
#: ``"g4ndl"``
#:     The nuclide's elastic files of the realisation (``Elastic/CrossSection``
#:     and ``Elastic/FS``) under ``NNNN/g4ndl/``, laid out as in a library, with
#:     a ``kika_manifest.json`` that names the base G4NDL library and the hashes
#:     of the base files they replace (:func:`kika.g4ndl.write_overlay`).
#:     Geant4 reads them from a working copy of the base, made once per
#:     concurrent job (:func:`kika.g4ndl.prepare_workspace`) and switched to a
#:     sample by :func:`kika.g4ndl.apply_overlay`. The
#:     cross section is the 0 K pointwise one (Geant4 broadens it itself), so a
#:     tape with a resonance region is always reconstructed for this emitter,
#:     also when the request moves no cross section; with
#:     ``resonanceRegion="evaluated"`` such a tape is refused. The angular
#:     distribution is the realisation's MF4 Legendre series. Only the elastic
#:     is written. A draw that also moves other reactions is accepted with a
#:     warning: when MF33 states MT2 only as a total minus its other partials
#:     (ENDF/B-VIII.1 Pb-208 above 1.5 MeV), drawing them is how MT2 moves.
#:     A draw that reaches MT2 neither directly nor as such a remainder is
#:     refused. Needs a :class:`G4NDLOptions`.
EMITTERS = ("endf-delta", "endf-tape", "gnds", "ace", "hdf5", "g4ndl")

#: The emitters that need nothing beyond the run itself -- every one but
#: ``"ace"``, which needs an :class:`AceOptions` (and NJOY unless its engine is
#: ``"kika"``), ``"hdf5"``, which needs an :class:`HDF5Options`, and
#: ``"g4ndl"``, which needs a :class:`G4NDLOptions`.
TAPE_EMITTERS = ("endf-delta", "endf-tape", "gnds")


@dataclass(frozen=True)
class HDF5Options:
    """What the ``"hdf5"`` emitter needs beyond the perturbation.

    Pass it as the ``hdf5`` argument of :func:`perturbFromModel` when ``"hdf5"`` is
    among ``formats``; it does nothing otherwise. Each sample is written as one
    OpenMC HDF5 file holding every temperature.

    Attributes
    ----------
    temperatures : tuple of float
        Temperatures in K, all stored in each sample's file. Must not be empty.
    baseLibrary : str or None
        The ``cross_sections.xml`` of a base library, or the directory that holds
        it. When given, each sample also gets a ``cross_sections.xml`` that sends
        the sample's nuclide to its new file and every other material to the base
        library. ``None`` writes no such index.
    omit : tuple of str
        Pieces to leave out of the file: any of ``"urr"``, ``"kerma"`` and
        ``"damage"``. ``"urr"`` also skips the probability tables that the samples
        share. Each piece left out is recorded as lost in the conversion report,
        whose summary (counts per kind, as a string) is on
        ``samples[i]["files"]["hdf5"]["report"]``.
    thnmax : float or None
        Upper energy of the Doppler broadening in eV, above which the 0 K cross
        sections are used; ``None`` broadens the whole range of the evaluation.
    thinning : float or None
        Relative tolerance every temperature's cross sections are stated to; see
        :func:`kika.hdf5.processing.processSuite`. ``None`` keeps the full union
        grid.
    """

    temperatures: Tuple[float, ...] = (293.6,)
    baseLibrary: Optional[str] = None
    omit: Tuple[str, ...] = ()
    thnmax: Optional[float] = None
    thinning: Optional[float] = 1.0e-3

    def validate(self) -> None:
        """Check the options and raise on the first one that cannot be used.

        Raises
        ------
        ValueError
            If ``temperatures`` is empty, ``omit`` names a piece other than
            ``"urr"``, ``"kerma"`` or ``"damage"``, or ``baseLibrary`` is given and
            does not exist.
        """
        if not self.temperatures:
            raise ValueError("HDF5Options needs at least one temperature")
        unknown = set(self.omit) - {"urr", "kerma", "damage"}
        if unknown:
            raise ValueError(f"HDF5Options.omit names {sorted(unknown)}; the pieces that can "
                             f"be omitted are urr, kerma and damage")
        if self.baseLibrary is not None and not Path(self.baseLibrary).exists():
            raise ValueError(f"HDF5Options.baseLibrary {self.baseLibrary} does not exist")


@dataclass(frozen=True)
class G4NDLOptions:
    """What the ``"g4ndl"`` emitter needs beyond the perturbation.

    Pass it as the ``g4ndl`` argument of :func:`perturbFromModel` when ``"g4ndl"``
    is among ``formats``; it does nothing otherwise.

    Attributes
    ----------
    baseLibrary : str
        The G4NDL root the samples are for (what ``G4NEUTRONHPDATA`` points at).
        Read only: kika never writes into it.
    compressed : bool or None
        ``True`` writes ``.z``, ``False`` plain text, ``None`` the variant the base
        uses for the nuclide (``.z`` when the base does not have it).
    header : str or None
        The ``G4NDL <label>`` header of the two files: ``"keep"`` (default) writes
        back the provenance's (an ENDF source has none), ``None`` writes none, any
        other one-token string writes that label.
    """

    baseLibrary: str
    compressed: Optional[bool] = None
    header: Optional[str] = "keep"

    def validate(self) -> None:
        """Check the options and raise on the first one that cannot be used.

        Raises
        ------
        ValueError
            If ``baseLibrary`` is not a directory.
        """
        if not Path(self.baseLibrary).is_dir():
            raise ValueError(f"G4NDLOptions.baseLibrary {self.baseLibrary} is not a directory")


@dataclass(frozen=True)
class AceOptions:
    """What producing ACE needs beyond the perturbation itself.

    Pass it as the ``ace`` argument of :func:`perturbFromModel`. It is validated
    whenever ``"ace"`` is among ``formats`` (a dry run included), and ACE files are
    written only by a run with an ``outputDir`` that is not a dry run. Without
    ``"ace"`` in ``formats`` only ``njoyExe`` is read, as the executable for the
    resonance reconstruction.

    Parameters
    ----------
    temperatures
        Temperatures in K, one ACE per value; a single number is taken as a
        one-element tuple. Must not be empty. With ``engine="njoy"``, the NJOY
        runner reads a value below 1.0 as MeV.
    njoyExe
        Path to the NJOY executable. When ``None`` it is taken at construction from
        ``$NJOY_EXECUTABLE``, else ``njoy`` on PATH
        (:func:`~kika.processing.njoy_pendf_cache.find_njoy_executable` makes the
        same lookup), and stays ``None`` if neither exists. Only ``engine="njoy"``
        uses it for the ACE. :func:`perturbFromModel` does not refuse a missing
        executable: it switches the ACE of every sample to ``engine="kika"`` and
        records a warning. ``validate`` alone raises.
    libraryName
        For the ACE title and the library digit of the suffix: ``'jeff40'``,
        ``'endfb81'``, see ``kika._constants.NDLIBRARY_TO_SUFFIX``. Used by
        ``engine="njoy"`` only.
    extensions
        One ACE extension per temperature (``'02c'``, ``'06c'`` ...), as many as
        ``temperatures``. When given, the ACE is ``<ZAID>.<ext>`` and its xsdir
        line is in ``<ZAID>.<ext>.xsdir`` beside it. When ``None``, the name comes
        from the temperature (with ``engine="njoy"`` also from the library and the
        sample number) and every temperature must be within 1 K of one that has an
        ACE suffix, or the run is refused.
    njoyVersion
        The version string that the title of the NJOY deck carries; kika does not
        check it against the executable. ``engine="njoy"`` only.
    keepNjoyFiles
        Keep NJOY's input, output and listing in the sample's ``njoy/`` folder.
        When ``False`` they are written to a temporary folder and deleted. On by
        default: an ACE that came out wrong is diagnosed from the listing.
        ``engine="njoy"`` only.
    fullAceListing
        Let the second ACER pass print the whole table into the listing
        (``iprint=1``), which makes the listing far larger. Off by default. The
        consistency checks are printed either way, and the ACE and xsdir files
        are the same. ``engine="njoy"`` only.
    engine
        ``"njoy"`` (the default): each sample's ENDF tape goes through NJOY. When
        the resonance region was reconstructed, NJOY starts from the perturbed
        PENDF. ``"kika"``: each realisation is processed by kika from its 0 K forms
        (multiplied at 0 K, then broadened) and written by
        :func:`kika.ace.model_adapter.encodeAce`, the processing
        :meth:`kika.endf.EndfProcessing.write_ace` uses; NJOY is not run for the
        ACE. The URR probability tables are computed once, on the unperturbed
        evaluation, and shared by every sample: their shapes are not perturbed,
        and the sample's MF33 reaches their cross sections. A table without
        ``extensions`` is ``<ZAID>.<suffix of its temperature>``. ``libraryName``,
        ``njoyVersion``, ``keepNjoyFiles``, ``fullAceListing`` and ``njoyExe`` do
        not apply to it. Any other string is refused by ``validate``.
    omit, thnmax, thinning
        ``engine="kika"`` only. Pieces left out of the table (``"urr"``,
        ``"kerma"``, ``"damage"``), the upper energy of the Doppler broadening in
        eV (or ``"njoy"``, derived from the evaluation's first threshold), and the
        relative tolerance of the stated cross sections (``None`` keeps the full
        union grid), as :class:`HDF5Options` takes them.
    """

    temperatures: Tuple[float, ...] = ()
    njoyExe: Optional[str] = None
    libraryName: str = "endfb81"
    extensions: Optional[Tuple[str, ...]] = None
    njoyVersion: str = "NJOY 2016.78"
    keepNjoyFiles: bool = True
    fullAceListing: bool = False
    engine: str = "njoy"
    omit: Tuple[str, ...] = ()
    thnmax: Optional[float] = None
    thinning: Optional[float] = 1.0e-3

    def __post_init__(self) -> None:
        import os

        temperatures = tuple(float(t) for t in (
            (self.temperatures,) if isinstance(self.temperatures, (int, float))
            else self.temperatures))
        object.__setattr__(self, "temperatures", temperatures)
        if self.extensions is not None:
            object.__setattr__(self, "extensions", tuple(str(e) for e in self.extensions))
        if self.njoyExe is None:
            import shutil
            from kika.processing.njoy_pendf_cache import NJOY_ENV_VAR

            object.__setattr__(self, "njoyExe",
                               os.environ.get(NJOY_ENV_VAR) or shutil.which("njoy"))

    def validate(self) -> None:
        """Check the options and raise on the first one that cannot be used.

        ``perturbFromModel`` calls it before anything is drawn.

        Raises
        ------
        ValueError
            If there is no temperature; ``extensions`` is given and has a different
            length from ``temperatures``; ``engine`` is neither ``"njoy"`` nor
            ``"kika"``; with ``engine="kika"``, ``omit`` names a piece other than
            ``"urr"``, ``"kerma"`` or ``"damage"``, or ``extensions`` is ``None`` and
            a temperature is not within 1 K of one that has an ACE suffix; with
            ``engine="njoy"``, ``njoyExe`` is ``None`` (no executable was given or
            found).
        FileNotFoundError
            With ``engine="njoy"``, if ``njoyExe`` is not an existing file.
        """
        if not self.temperatures:
            raise ValueError("AceOptions needs at least one temperature")
        if self.extensions is not None and len(self.extensions) != len(self.temperatures):
            raise ValueError(
                f"{len(self.extensions)} extension(s) for {len(self.temperatures)} "
                f"temperature(s): give one per temperature, or none")
        if self.engine not in ("njoy", "kika"):
            raise ValueError(f"AceOptions.engine is 'njoy' or 'kika', not {self.engine!r}")
        if self.engine == "kika":
            HDF5Options(temperatures=self.temperatures, omit=tuple(self.omit)).validate()
            if self.extensions is None:
                from kika._utils import ace_temperature_suffix

                for temperature in self.temperatures:
                    ace_temperature_suffix(temperature)
            return
        if not self.njoyExe:
            raise ValueError(
                "no NJOY executable: pass AceOptions(njoyExe=...), set the "
                "NJOY_EXECUTABLE environment variable, or put njoy on PATH")
        if not Path(self.njoyExe).is_file():
            raise FileNotFoundError(f"NJOY executable not found: {self.njoyExe}")

    def to_dict(self) -> Dict[str, Any]:
        """The fields as a plain dict, with tuples as lists.

        The run metadata (``run_metadata.json``) records this dict.

        Returns
        -------
        dict
            One key per field. ``extensions`` is ``None`` when it is ``None`` or empty.
        """
        return {"temperatures": list(self.temperatures), "njoyExe": self.njoyExe,
                "libraryName": self.libraryName,
                "extensions": list(self.extensions) if self.extensions else None,
                "njoyVersion": self.njoyVersion, "keepNjoyFiles": self.keepNjoyFiles,
                "fullAceListing": self.fullAceListing, "engine": self.engine,
                "omit": list(self.omit), "thnmax": self.thnmax, "thinning": self.thinning}


@dataclass
class RunResult:
    """What a run produced, and what it decided on the way.

    :func:`perturbFromModel` returns one; a caller does not build it. A dry run, and
    a run without ``outputDir``, write no sample files, and ``samples`` is still
    filled (each ``"files"`` is empty).

    Attributes
    ----------
    label : str
        The ``labelPrefix`` of the run. Sample *i* is labelled ``<label>-NNNN``
        (*i* from 0, four digits).
    outputDir : pathlib.Path or None
        The run directory, ``None`` when none was given.
    samples : list of dict
        One dict per realisation, in sample order, with the keys ``"label"``,
        ``"set"`` (the realisation's ``PerturbationSet``: the factors or deltas it
        applied, per component and bin), ``"files"``, ``"applied"`` and ``"ace"``.
        ``"files"`` maps an emitter name to what it wrote in this sample's
        ``NNNN/`` folder: a path for ``"endf-delta"``, ``"endf-tape"`` and
        ``"gnds"``; a list of the ACE paths that were written for ``"ace"`` (a
        temperature that failed has no path, and the key is absent when all
        failed); a dict with ``"h5"`` (path), ``"cross_sections"`` (path, present
        only with a ``baseLibrary``) and ``"report"`` (the summary string of the
        conversion report) for ``"hdf5"``; a dict with ``"overlay"`` (the
        sample's nuclide files), ``"manifest"`` (its ``kika_manifest.json``) and
        ``"report"`` (the summary string of the conversion report) for
        ``"g4ndl"``; and a path for ``"perturbation-set"``
        when ``writeSets`` was on. An ``"ace"`` run
        with ``engine="njoy"`` also puts the ENDF tape it fed to NJOY here, under
        ``"endf-delta"`` or ``"endf-tape"``, even when that emitter was not asked
        for. ``"files"`` is empty without files. ``"applied"`` maps every component
        the applier moved, including the ones the request did not name (a sum
        re-derived, a partial that took a sum's block), to its diagnostics.
        ``"ace"`` has one record per temperature, with the keys ``"temperature"``,
        ``"extension"``, ``"returncode"``, ``"ace"``, ``"xsdir"`` and
        ``"listing"``; it is empty unless ``"ace"`` was written.
    index : dict
        One entry per drawn block, keyed by the block key. Each value is a dict
        that holds, among other things, the block's ``"dimension"``, ``"stride"``,
        ``"components"`` (the ``(ZA, MF, MT, index)`` of each row group),
        ``"union"`` and ``"quantities"``.
    grouping : str
        The ``grouping`` the run used, ``"mf"`` or ``"stated"``.
    description : str
        Text saying how many independent draws the blocks make, then one line per
        draw with its components and dimension.
    diagnostics : dict
        The draw's record for each block, keyed like ``index``: ``rank``,
        ``n_null``, the realised covariance error, the seed and the space, among
        others. A fission-spectrum block adds how many deltas were clamped and
        the null threshold used.
    notes : list of str
        What is true of every sample and no output file states. Read them: a run
        with ``crossSectionSums=False`` that perturbs a summed cross section and
        its partials writes a tape whose total is not the sum of its parts, and
        only a note says so. A note is added the first time a sample raises it.
    conditioningPlan : kika.cov.conditioning.ConditioningPlan or None
        The plan the run applied: the pre-flight's recommendation (mode
        ``"auto"``) or the plan handed in (mode ``"explicit"``). ``None`` with
        ``conditioningPlan=False``, where the blocks are drawn as stated.
    conditioning : tuple of dict
        One record per step of the plan that was run on the assembled blocks
        (the block, the remedy, whether it changed anything and why it was chosen).
        Empty with ``conditioningPlan=False``.
    conditioningMode : str
        ``"auto"``, ``"explicit"`` or ``"none"`` (``conditioningPlan=False``).
    report : kika.cov.conditioning.ConditioningReport or None
        The pre-flight report of an ``"auto"`` run, so that its findings can be read
        without inspecting the blocks again. ``None`` in the other modes. It is not
        the ``report.html`` page.
    sectionFindings : tuple
        What the checks of the covariance sections found in the ENDF sections the
        run perturbs, as written. Empty for a GNDS source.
    attribution : tuple of dict
        Each pre-flight finding that blocks or distorts, traced to the pair of
        components and the section findings that explain it.
    log : RunLog
        The run's ``RunLog``: every stage, timed, with its numbers. It is written
        as ``run.log.jsonl``, with ``report.html`` built from it.
    dryRun : bool
        Whether the run was a dry run.
    request : dict
        The request as the run drew it, in the MF/MT spelling (a dict keyed by MF
        number when it was given as one). Named sums were expanded; with
        ``onMissing="skip"`` unstated selections were dropped; an MF34 selection
        with no orders was rewritten to orders 1 and up, and one for which the
        file states only L=0 was removed. When MF33 is also asked for the same
        MT, the rewritten MF34 selection also carries the cross terms between
        the cross section and the shape orders.
    sourceFormat : str
        ``"endf"`` or ``"gnds"``, the format of the source.
    aceOptions : AceOptions or None
        The options the ACE was made with, ``None`` when ``"ace"`` was not in
        ``formats``. When the run switched to ``engine="kika"`` because NJOY was
        missing, this holds the switched options.
    files : dict
        The run-level files, each a ``pathlib.Path``, present once written (and
        only with an ``outputDir``): ``"factors"`` (``factors.parquet``, with
        ``writeFactors`` on), ``"conditioning-plan"`` (``conditioning_plan.json``,
        present when a plan was applied), ``"log"`` (``run.log.jsonl``),
        ``"report"`` (``report.html``) and ``"metadata"`` (``run_metadata.json``).
        The per-sample files are on the entries of ``samples``.
    spectrumMoments : dict
        For a run that perturbs a fission spectrum, ``{mt: {band: record}}``: what
        each band states for the mean outgoing energy ``<E'>`` and the tail
        fractions, with independent values where kika has them. It is reported, not
        a gate, and changes nothing that is drawn. Empty otherwise.
    """

    label: str
    outputDir: Optional[Path]
    samples: List[Dict[str, Any]] = field(default_factory=list)
    index: Dict[Hashable, Dict[str, Any]] = field(default_factory=dict)
    grouping: str = "mf"
    description: str = ""
    diagnostics: Dict[Hashable, Dict[str, Any]] = field(default_factory=dict)
    #: Things true of every sample that no output file states. Read them: a run
    #: that perturbs a summed cross section and its partials writes a tape whose
    #: total is not the sum of its parts, and only this says so.
    notes: List[str] = field(default_factory=list)
    #: The conditioning plan the run applied, and one record per step
    #: :func:`~kika.cov.conditioning.apply_plan` actually ran on the assembled
    #: blocks. Both are empty with ``conditioningPlan=False``, where the blocks
    #: were drawn exactly as the file states them, under ``psdMethod``.
    conditioningPlan: Any = None
    conditioning: Tuple[Dict[str, Any], ...] = ()
    #: How the plan came to be: ``"auto"`` (the pre-flight's recommendation,
    #: the default), ``"explicit"`` (handed in) or ``"none"`` (``False``).
    conditioningMode: str = "none"
    #: The :class:`~kika.cov.conditioning.ConditioningReport` an ``auto`` run
    #: made, so a caller can read the findings without re-inspecting.
    report: Any = None
    #: Layer 1: what :func:`kika.endf.check_covariances` found in the ENDF
    #: sections this run perturbs, as written (empty for a GNDS source), and
    #: each pre-flight finding traced to the pair of components and the
    #: layer-1 findings that explain it (:mod:`kika.sampling.section_checks`).
    sectionFindings: Tuple[Any, ...] = ()
    attribution: Tuple[Dict[str, Any], ...] = ()
    #: The run's :class:`~kika.sampling.run_log.RunLog`: every stage, timed,
    #: with its numbers. Written beside the samples as ``run.log.jsonl``, with
    #: ``report.html`` built from it.
    log: Any = None
    dryRun: bool = False
    #: The request in its MF/MT spelling, whatever spelling it was given in.
    request: Any = None
    sourceFormat: str = "endf"
    aceOptions: Any = None
    #: Run-level files: the factors table and its index, the plan, the
    #: metadata, the log. Per-sample files are on each entry of ``samples``.
    files: Dict[str, Path] = field(default_factory=dict)
    #: For a run that perturbs a fission spectrum: what each MF35 band states
    #: for ``<E'>`` and the tail fractions, against independent knowledge where
    #: kika has some. ``{mt: {band: record}}``;
    #: :func:`kika.sampling.pfns_moments.statedSpectrumMoments`. Reported, not
    #: a gate, and it changes nothing that is drawn.
    spectrumMoments: Dict[int, Dict[Any, Dict[str, Any]]] = field(
        default_factory=dict)

    @property
    def nSamples(self) -> int:
        """The number of realisations in ``samples``."""
        return len(self.samples)

    def paths(self, emitter: str) -> List[Path]:
        """Every file one emitter wrote, in sample order.

        For ``"ace"`` that is every ACE written, sample by sample and temperature
        by temperature. A temperature whose ACE failed has no entry, so the list is
        not aligned with ``samples`` (see :meth:`aceFailures`). For ``"hdf5"`` it is
        each sample's ``.h5`` file; the overlay ``cross_sections.xml`` and the
        report summary stay on ``samples[i]["files"]["hdf5"]``. For ``"g4ndl"`` it
        is each sample's overlay directory (:func:`kika.g4ndl.apply_overlay`).

        Parameters
        ----------
        emitter
            A key of the ``"files"`` dict of the entries of ``samples``: one of
            ``"endf-delta"``, ``"endf-tape"``, ``"gnds"``, ``"ace"``, ``"hdf5"``,
            ``"g4ndl"``, or
            ``"perturbation-set"`` (the per-sample JSON that ``writeSets`` asks for).

        Returns
        -------
        list of pathlib.Path
            Empty when no sample has files of that emitter: it was not asked for,
            the run was a dry run, or it had no ``outputDir``. An unknown name
            gives an empty list too.
        """
        out: List[Path] = []
        for sample in self.samples:
            value = sample["files"].get(emitter)
            if value is None:
                continue
            if isinstance(value, dict):
                value = value["h5"] if "h5" in value else value["overlay"]
            out.extend(value if isinstance(value, list) else [value])
        return out

    def aceFailures(self) -> List[Tuple[int, float, Optional[int]]]:
        """The ACE runs that failed, as ``(sample, temperature, return code)``.

        *sample* is the index in ``samples``, *temperature* the value of
        ``AceOptions.temperatures`` (kelvin, as given). A run fails when its return
        code is not 0 or it produced no ACE. The return code is NJOY's exit code
        with ``engine="njoy"`` (-1 when the runner reported none) and 1 with
        ``engine="kika"``, where the error text is in
        ``samples[i]["ace"][j]["listing"]``.

        Returns
        -------
        list of tuple
            One ``(int, float, int)`` per failed run; empty when none failed.
        """
        return [(number, record["temperature"], record["returncode"])
                for number, sample in enumerate(self.samples)
                for record in sample.get("ace", ())
                if record["returncode"] != 0 or not record["ace"]]


def _mtRanges(mts) -> str:
    """``[51, 52, 53, 91]`` as ``MT51-53, 91``: a note names forty partials."""
    mts = sorted(int(mt) for mt in mts)
    runs, start = [], None
    for index, mt in enumerate(mts):
        if start is None:
            start = mt
        if index + 1 == len(mts) or mts[index + 1] != mt + 1:
            runs.append(f"{start}" if start == mt else f"{start}-{mt}")
            start = None
    return "MT" + ", ".join(runs)


def _redundancyNote(suite, pset, applied=None,
                    crossSectionSums: bool = True,
                    sumBlocks: str = "undecomposed",
                    sumPartials=None) -> Optional[str]:
    """What this realisation did to MF3's sums -- or failed to do.

    With *crossSectionSums* on, the applier holds the sum rules
    (:mod:`kika.sampling.cross_section_sums`) and this says what that cost: the
    sums it re-derived, the partials that rode a sum's block (an undecomposed
    sum's, or with ``sumBlocks="fill"`` any sum's), a sum whose own block was
    discarded because the file decomposes it, and any re-derived sum that went
    negative -- which
    only an evaluation whose total sits below its own parts can produce.
    Re-deriving moves numbers the request did not name, so it is said, not
    done quietly.

    With it off, each named MT is scaled by its own block and nothing else, and
    this names every sum left stating a total that is not the sum of its parts:
    one perturbed beside its partials, and -- the case the first version of this
    note missed -- one whose partial moved while the sum itself was not named.
    """
    applied = applied or {}
    if crossSectionSums:
        rebuilt = sorted(c.mt for c, info in applied.items()
                         if "rederived_from" in info)
        if not rebuilt and not any("factor_from" in info or "remainder_of" in info
                                   for info in applied.values()):
            return None
        riders: Dict[int, List[int]] = {}
        lumps: Dict[int, List[int]] = {}
        for component, info in applied.items():
            if "factor_from" in info:
                (lumps if info.get("lumped") else riders).setdefault(
                    int(info["factor_from"]), []).append(component.mt)
        remainderOf = {c.mt: info["remainder_of"] for c, info in applied.items()
                       if "remainder_of" in info}
        discarded = sorted(c.mt for c, info in applied.items()
                           if info.get("own_block") == "discarded")
        negative = sorted(c.mt for c, info in applied.items()
                          if info.get("n_negative") and "remainder_of" not in info)
        negativeRemainders = sorted(c.mt for c, info in applied.items()
                                    if info.get("n_negative")
                                    and "remainder_of" in info)
        parts = [f"MF3 sums re-derived from their moved partials: "
                 f"{_mtRanges(rebuilt)}"]
        for total in sorted(riders):
            if total in (sumPartials or {}):
                parts.append(f"MT{total}'s block moved {_mtRanges(riders[total])} by one "
                             f"common factor (sumPartials)")
                continue
            parts.append(f"MT{total}'s block moved its unperturbed partials "
                         f"{_mtRanges(riders[total])} by one common factor"
                         + (" (sumBlocks='fill': an assumption, the file "
                            "states no covariance for them)"
                            if sumBlocks == "fill" else ""))
        for lump in sorted(lumps):
            parts.append(f"the lumped MT{lump}'s block moved its members "
                         f"{_mtRanges(lumps[lump])} by one common factor (MTL)")
        for partial in sorted(remainderOf):
            parts.append(f"MT{partial} took MT{remainderOf[partial]}'s move "
                         f"less the others' (MF33 states it as the remainder)")
        if negativeRemainders:
            parts.append(f"{_mtRanges(negativeRemainders)} went NEGATIVE as a "
                         f"remainder: the total moved down more than the others "
                         f"left room for, and the realisation is not usable as "
                         f"written")
        virtual = sorted(c.mt for c, info in applied.items() if info.get("virtual"))
        if virtual:
            parts.append(f"{_mtRanges(virtual)} carry a covariance but no MF3 section of "
                         f"their own; their blocks went to their partials")
        if discarded:
            parts.append(f"{_mtRanges(discarded)}: own block discarded, partials "
                         f"under it carry blocks of their own, and partials govern")
        if negative:
            parts.append(f"{_mtRanges(negative)} went NEGATIVE after re-deriving, "
                         f"where no partial is: "
                         f"the evaluation states that sum below its own partials, "
                         f"and the realisation is not usable as written")
        return "; ".join(parts)

    from kika.sampling.cross_section_sums import _leavesUnder, sumTree

    sums = {int(r.ENDF_MT) for r in getattr(suite, "sums", ())
            if getattr(r, "ENDF_MT", None) is not None}
    if not sums:
        return None
    present = sums | {int(r.ENDF_MT) for r in getattr(suite, "reactions", ())
                      if getattr(r, "ENDF_MT", None) is not None}
    children, _parent = sumTree(present, sums)
    moved = {c.mt for c in pset.components()
             if c.mf == 33 or (c.mf == 34 and c.index == 0)}
    stale = sorted(total for total in sums
                   if total in moved
                   or any(leaf in moved for leaf in _leavesUnder(total, children)))
    if not stale:
        return None
    return (
        f"{_mtRanges(stale)} are summed cross sections and this realisation moves "
        f"them or their partials ({_mtRanges(moved)}) with crossSectionSums=False: "
        f"each named "
        f"MT is scaled by its own block, so the tape states totals that are NOT "
        f"the sum of their parts. NJOY's RECONR rebuilds MT1 and MT4 from the "
        f"partials and discards what the tape states, so a block put on a sum "
        f"alone does not reach the ACE either"
    )


def _sumRuleNote(applied) -> Optional[str]:
    """Whether this realisation rebuilt a nu-bar from the sum rule, and what it cost.

    Rebuilding the redundant member repairs whatever the *input* evaluation was
    off by, and that moves the central value by something the perturbation never
    asked for. The rule is right and the repair is unavoidable; what is not
    acceptable is it being invisible, so the size of it goes in the run's own
    account of itself.
    """
    for component, info in applied.items():
        if not info.get("derived_from_sum_rule"):
            continue
        residual = info.get("baseline_residual") or {}
        size = residual.get("max_bin_rel")
        return (
            f"MT{component.mt} was rebuilt from the sum rule on "
            f"{info.get('n_points')} points, from MT{info.get('contributors')}: "
            f"its own factor block is discarded, which is the convention "
            f"perturb_nubar_family states. Rebuilding also repairs the input "
            f"file's own residual"
            + (f", which was {size:.2e} at worst per bin" if size is not None
               else " (not measurable on this family)")
        )
    return None


def _droppedStepsNote(applied) -> Optional[str]:
    """Whether ``maxOutgoingPoints`` cost this realisation some of its steps.

    A dropped step is a group whose factor was **not** written: the tape then
    says less than the draw did, in the groups with the smallest steps. The
    legacy driver warns for the same reason -- a silent cap reads as "the
    factor was applied everywhere".
    """
    dropped = {component: int(info.get("total_steps_dropped", 0))
               for component, info in applied.items() if component.mf == 35}
    total = sum(dropped.values())
    if not total:
        return None
    return (
        f"MF35: {total} factor step(s) were dropped to respect "
        f"maxOutgoingPoints, in band(s) "
        f"{sorted(c.index for c, n in dropped.items() if n)}; the written "
        f"spectrum is not the one that was sampled in those groups"
    )


#: Said once per run when it perturbs a fission spectrum. The legacy driver
#: writes ``"mf35_unchanged": True`` in its summary and its parquet metadata,
#: and the run metadata here carries the same flag.
MF35_UNCHANGED_NOTE = (
    "MF35 is not perturbed alongside the spectrum: each output carries the "
    "evaluation's original covariance beside a spectrum that has moved "
    "(mf35_unchanged)")


def _tabulatedAngularNote(applied) -> Optional[str]:
    """What perturbing a tabulated f(mu) did that the tape does not show.

    Two things, both measured per realisation by ``applyTabulatedFactors``:
    nodes where the perturbed table went negative (repaired by moving the
    perturbed orders), and how far the
    lin-lin integral of the table moved -- the correction integrates to zero
    in the continuum but not between nodes, and a coarse cosine grid is where
    that stops being small.

    The text is the same for every sample, so the run records it once; the
    numbers are per realisation and live in its diagnostics under ``tables``.
    A second note is raised the first time any realisation goes negative.
    """
    tabulated = sorted({c.mt for c, info in applied.items()
                        if c.mf == 34 and info.get("tables")})
    if not tabulated:
        return None
    negative = sorted({c.mt for c, info in applied.items()
                       if c.mf == 34 and (info.get("tables") or {}).get("n_negative_nodes")})
    repaired = sorted({c.mt for c, info in applied.items()
                       if c.mf == 34 and (info.get("tables") or {}).get("n_repaired")})
    note = (f"MF4/MT{tabulated} tabulated and perturbed as a table: the correction "
            f"is added on the evaluator's own cosine nodes and the lin-lin "
            f"integral is not renormalised (per-realisation numbers under "
            f"'tables')")
    if repaired:
        note += (f". Some realisations of MT{repaired} went negative and were "
                 f"repaired by moving the perturbed orders")
    elif negative:
        note += (f". Some realisations of MT{negative} go negative at some "
                 f"node and are left as computed")
    return note


def _positivityCounts(applied) -> Dict[str, Dict[str, Any]]:
    """Per MF4 reaction, what the positivity repair did to this realisation (for the run log)."""
    counts: Dict[str, Dict[str, Any]] = {}
    for component, info in applied.items():
        if component.mf != 34 or f"MT{component.mt}" in counts:
            continue
        legendre, tables = info.get("legendre"), info.get("tables")
        entry = {}
        if legendre and legendre["n_negative_series"]:
            entry["legendre"] = {key: legendre[key] for key in (
                "n_series", "n_repaired", "n_unrepaired", "min_sum",
                "max_coefficient_change", "energy_range")}
        if tables and tables.get("n_negative_nodes"):
            entry["tables"] = {"n_negative_nodes": tables["n_negative_nodes"],
                               "n_repaired": tables["n_repaired"]}
        if entry:
            counts[f"MT{component.mt}"] = entry
    return counts


def _legendreMts(applied, key: str) -> List[int]:
    return sorted({c.mt for c, info in applied.items()
                   if c.mf == 34 and (info.get("legendre") or {}).get(key)})


def _legendrePositivityNote(applied) -> Optional[str]:
    """Said when a realisation's Legendre series went negative somewhere in mu and was projected back.

    The text is the same for every sample, so the run records it once; the
    numbers are per realisation, in its diagnostics under ``legendre`` and in
    the ``applied`` event under ``positivity``.
    """
    repaired = _legendreMts(applied, "n_repaired")
    if not repaired:
        return None
    return (f"MF4/{_mtRanges(repaired)}: some realisations went negative in mu at some "
            f"incident energies and were projected to the nearest non-negative series, "
            f"moving only the perturbed orders (per-realisation numbers under 'legendre')")


def _legendreNegativeNote(applied) -> Optional[str]:
    """Said when a negative Legendre series could not be projected back."""
    unrepaired = _legendreMts(applied, "n_unrepaired")
    if not unrepaired:
        return None
    return (f"MF4/{_mtRanges(unrepaired)}: some series stay negative: the projection "
            f"found no non-negative series moving only the perturbed orders "
            f"(per-realisation numbers under 'legendre')")


def _spectrumNote(applied) -> Optional[str]:
    """How much of the spectrum an MF35 realisation did *not* perturb.

    An MF5 table and its MF35 grid do not have to cover the same range, and on
    real evaluations they do not: ENDF/B-VIII.1's tables start at ``E'=0`` where
    MF35 starts at 1e-5, and Cf-252's top group runs past the end of some
    tables. The mass outside the bands' groups is left where it is and then
    carried by the renormalisation scalar, so it moves *with* the spectrum and
    is never perturbed in its own right.

    That is the right thing to do -- there is no covariance for it -- and it is
    invisible in the output tape, which is exactly what this list is for. A run
    whose bands cover 99.99 % of the spectrum and one whose bands cover 80 % of
    it write files that look alike and mean different things.
    """
    worst = 0.0
    bands = []
    for component, info in applied.items():
        if component.mf != 35:
            continue
        bands.append(component.index)
        worst = max(worst, float(info.get("max_frac_mass_outside_bands", 0.0)))
    if not bands:
        return None
    return (
        f"MF35/MT{sorted({c.mt for c in applied if c.mf == 35})}: band(s) "
        f"{sorted(bands)} perturb the spectrum only where their groups reach "
        f"it. At worst {worst:.2e} of an incident node's integral falls outside "
        f"them; that mass is not perturbed, it is only carried by the "
        f"renormalisation that puts the integral back where it was"
    )


def _pointBandNote(applied) -> Optional[str]:
    """Every MF35 band stated at a point, named, once per run.

    ``E1 == E2`` is a covariance at one incident energy. The run perturbs the
    MF5 node at exactly that energy and nothing around it -- no extension by
    default, because the file states none -- and this is where that narrowing
    is said, rather than left to a reader who sees a band in the request and a
    spectrum that moved at one node.
    """
    notes = [f"MF35/MT{component.mt} band {component.index}: {info['note']}"
             for component, info in sorted(applied.items(),
                                           key=lambda item: (item[0].mt,
                                                             item[0].index))
             if component.mf == 35 and info.get("band_kind") == "point"]
    return "; ".join(notes) if notes else None


def _touchedFiles(pset: PerturbationSet, alsoChanged=()) -> Dict[int, List[int]]:
    """Which ENDF files a realisation changed, and which MTs of each.

    The mapping is from the *model node* back to ENDF, and it is not the MF the
    covariance came from: MF34's Legendre order 0 is the magnitude, it lands on
    the cross section, and therefore it changes **MF3**. Getting this wrong
    writes a tape whose MF3 is perturbed and whose MF1 directory says it is not.

    *alsoChanged* is the components the **applier** moved that the request did
    not name: the nu-bar the sum rule derives, and MF3's -- a partial riding a
    sum's block, and every sum re-derived from its moved partials
    (:mod:`kika.sampling.cross_section_sums`). It has to be here rather than
    inferred from the request, because a realisation that perturbs MT455 and
    MT456 also rewrites MT452, and one that perturbs MT51 rewrites MT4 and MT1,
    and a delta that wrote only what was asked for would leave the tape stating
    a total that is not the sum of the parts it just changed. That was the first thing this emitter got
    wrong, and it looked right: two files written, both perturbed, and the third
    silently stale.
    """
    touched: Dict[int, set] = {}
    seen = set()
    for component in list(pset.components()) + list(alsoChanged):
        if component in seen:
            continue
        seen.add(component)
        if component.mf == 33 or (component.mf == 34 and component.index == 0):
            touched.setdefault(3, set()).add(component.mt)
        elif component.mf == 34:
            touched.setdefault(4, set()).add(component.mt)
        elif component.mf == 31:
            touched.setdefault(1, set()).add(component.mt)
        elif component.mf == 35:
            # Every band of one MT rewrites the same MF5 section, so the set
            # collapses them to one entry -- which is what a delta emitter
            # needs, because re-encoding that section four times would write
            # the same file four times and call it a fidelity guarantee.
            touched.setdefault(5, set()).add(component.mt)
    return {mf: sorted(mts) for mf, mts in sorted(touched.items())}


def _emitEndfDelta(suite, endfObj, sourcePath, pset, outPath, report,
                   alsoChanged=()) -> Path:
    """Re-encode the touched sections and patch them into the source tape.

    Everything not re-encoded is copied through as bytes, which is what keeps a
    perturbed tape comparable to the one it came from -- and what makes ``cmp``
    between two samples show exactly the perturbation and nothing else.

    The unit of replacement is the **MT**, not the MF. Replacing the whole MF
    re-encoded every sibling section the realisation never touched -- MF5/MT455
    beside a perturbed MT18 came back with the same values but new sequence
    numbers, zero-filled SEND records and, on B-VIII.1 U-233, its ZA spelt
    ``9.223300+4`` instead of ``92233.0000``. The pattern is the legacy
    writers' (``_write_perturbed_pfns_endf``): a fresh ``ENDFWriter`` per MT,
    because it snapshots the file at construction and a reused one would
    splice the second section into the pre-first text and drop the first; no
    directory update per MT; one rebuild at the end, once the line counts have
    settled.
    """
    import shutil
    from kika.endf.model_adapter import encodeMF3MT, encodeMF4MT, encodeMF5MT
    from kika.endf.model_adapter.multiplicity import (encodeMF1MT452,
                                                      encodeMF1MT455,
                                                      encodeMF1MT456)
    from kika.endf.writers.endf_writer import ENDFWriter
    from kika.endf.writers.update_directory import update_mf1_directory
    from kika.nuclear_data.model import EVAL_LABEL

    _MF1_ENCODERS = {452: encodeMF1MT452, 455: encodeMF1MT455,
                     456: encodeMF1MT456}

    if sourcePath is None:
        raise ValueError(
            "endf-delta patches the tape it read, so it needs the path of that "
            "tape. Pass a path rather than a parsed object, or ask for "
            "endf-tape, which builds the file from the model"
        )

    touched = _touchedFiles(pset, alsoChanged)
    if not touched:
        raise ValueError("this realisation touches nothing; there is no delta")

    outPath = Path(outPath)
    encodedSections = []
    for mf, mts in touched.items():
        if endfObj.get_file(mf) is None:
            raise ValueError(
                f"the realisation perturbs MF{mf} and the tape has no MF{mf}")
        for mt in mts:
            if mf == 3 and suite.findReactionByENDF_MT(mt) is None:
                # A block on a sum the tape states only through its partials
                # (B-VIII.1 Fe-56: MF33/MT103 over MF3/MT600-649). The applier
                # sent it to the partials, which are written; it would have
                # raised had the MT been missing outright.
                continue
            if mf == 3:
                encoded, _report = encodeMF3MT(suite.reactionByENDF_MT(mt),
                                               label=pset.label, report=report)
            elif mf == 4:
                reaction = suite.reactionByENDF_MT(mt)
                product, _angular = PerturbationSet._angularOf(reaction, mt)
                form = product.distribution.get(pset.label) or \
                    product.distribution[EVAL_LABEL]
                encoded, _report = encodeMF4MT(form, product.provenance, mt,
                                               report)
            elif mf == 5:
                # The MF5 encoder needs the provenance decodeMF5MT produced --
                # NK, LF, U, p(E) and the verbatim records of every law kika
                # does not model are not recoverable from the node -- and that
                # provenance lives on the product, beside MF4's. So this asks
                # the same product the applier perturbed rather than looking
                # the section up again: what gets written is what was moved.
                reaction = suite.reactionByENDF_MT(mt)
                product, _energy = PerturbationSet._energyOf(reaction, mt)
                form = product.distribution.get(pset.label) or                     product.distribution[EVAL_LABEL]
                encoded, _report = encodeMF5MT(form.energy, product.provenance,
                                               mt, report)
            elif mf == 1:
                # The MF1 encoders take the *suite* and find the node with
                # `nubarNode` -- the same lookup the applier perturbed through,
                # so what they write is what was perturbed -- and `label=` picks
                # the realisation's form from the container, falling back to
                # `eval` for a member this draw did not touch. Before
                # `Multiplicity` was a `Component` there was no label to pass and
                # the realisation had to displace the evaluated form; passing it
                # is what replaces that.
                encoded, _report = _MF1_ENCODERS[mt](suite, None, report,
                                                     label=pset.label)
            else:
                raise NotImplementedError(
                    f"no delta encoder for MF{mf}")
            encodedSections.append((mf, mt, encoded))

    source = _tape(sourcePath)
    if source.inMemory:
        outPath.write_bytes(_deltaBytes(source, encodedSections, outPath))
        return outPath
    shutil.copyfile(sourcePath, outPath)
    for mf, mt, encoded in encodedSections:
        writer = ENDFWriter(str(outPath))
        if not writer.replace_mt_section(encoded, mf_number=mf,
                                         output_filepath=str(outPath),
                                         update_directory=False):
            raise RuntimeError(f"writing MF{mf}/MT{mt} of {outPath} failed")
    update_mf1_directory(str(outPath))
    return outPath


class _Tape:
    """A tape read once, as each of the file-based splice steps would read it.

    A sample used to cost the tape's size in reads and writes several times
    over: a copy, then per section a fresh ``ENDFWriter`` (one read, one write),
    the directory rebuild (another of each), and for ACE two MF3 splices and an
    LRP edit with a directory rebuild each. Each of those steps is a pure
    function of the text it reads, so the run holds the text and composes them
    in memory, writing every file once -- and the bytes are the ones the chain
    of files produced, because each step is reproduced with the reading
    convention it had: ``ENDFWriter``'s text-mode read (universal newlines),
    the directory's ``newline=''`` read, and ``resonance_region``'s
    ``splitlines``. Those agree on an ASCII tape free of the other characters
    ``str.splitlines`` breaks at, and they need not otherwise -- nor do the
    locale and UTF-8 codecs the steps used -- so any other tape goes the old way
    (``inMemory`` is false).
    """

    _OTHER_BREAKS = (b"\x0b", b"\x0c", b"\x1c", b"\x1d", b"\x1e")

    def __init__(self, raw: bytes):
        self.raw = raw
        self.inMemory = raw.isascii() and not any(c in raw for c in self._OTHER_BREAKS)
        if not self.inMemory:
            return
        self.text = raw.decode("ascii")
        firstLine = self.text.split("\n", 1)[0]
        # kika.endf.utils.line_ending: whatever ends the first line.
        self.newline = "\r\n" if firstLine.endswith("\r") and "\n" in self.text else "\n"
        #: ``ENDFWriter``: text-mode ``readlines`` (universal newlines).
        universal = self.text.replace("\r\n", "\n").replace("\r", "\n")
        parts = universal.split("\n")
        self.textLines = [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
        #: ``resonance_region._readLines``: no terminators.
        self.plainLines = self.text.splitlines()
        self._textIds = None

    @property
    def textIds(self):
        """``parse_endf_id`` of every one of :attr:`textLines`, computed once."""
        if self._textIds is None:
            from kika._records import parse_endf_ids

            self._textIds = parse_endf_ids(self.textLines)
        return self._textIds


#: Per process: ``(path, mtime, size) -> _Tape`` for the tapes every sample of
#: a run starts from (the source, the original tape and RECONR's PENDF).
_TAPES: Dict[Tuple[str, int, int], _Tape] = {}
#: Per process: the original tape's LRP, read once.
_LRPS: Dict[Tuple[str, int, int], int] = {}


def _tapeKey(path) -> Tuple[str, int, int]:
    stat = Path(path).stat()
    return (str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size)


def _tape(path) -> _Tape:
    key = _tapeKey(path)
    if key not in _TAPES:
        if len(_TAPES) >= 4:
            _TAPES.clear()
        _TAPES[key] = _Tape(Path(path).read_bytes())
    return _TAPES[key]


def _deltaBytes(source: _Tape, encodedSections, outPath: Path) -> bytes:
    """What the copy, the per-MT ``replace_mt_section`` and the directory wrote."""
    from kika.endf.utils import NonMonotonicTable, parse_endf_id
    from kika.endf.writers.endf_writer import ENDFWriter
    from kika.endf.writers.update_directory import rebuild_mf1_directory_lines

    if not encodedSections:
        # The copy, read back by the directory rebuild with newline=''.
        lines, ids = source.text.splitlines(keepends=True), None
    else:
        lines, ids = source.textLines, source.textIds
        for mf, mt, encoded in encodedSections:
            writer = ENDFWriter.from_lines(lines, source.newline, str(outPath), ids=ids)
            try:
                replacement = writer.mt_replacement(encoded, mf)
            except NonMonotonicTable:
                raise  # as replace_mt_section does
            except Exception as error:
                raise RuntimeError(f"writing MF{mf}/MT{mt} of {outPath} failed: {error}") from error
            if replacement is None:
                raise RuntimeError(f"writing MF{mf}/MT{mt} of {outPath} failed")
            start, end, section = replacement
            lines = lines[:start] + section + lines[end + 1:]
            ids = ids[:start] + [parse_endf_id(line) for line in section] + ids[end + 1:]
        # Written with newline=<the tape's>, read back with newline=''. An id
        # is the same either way once the record reaches column 75, the
        # terminator being past what parse_endf_id reads; a shorter line is
        # parsed again, since its length -- terminator included -- decides it.
        lines = [line[:-1] + source.newline if line.endswith("\n") else line
                 for line in lines]
        ids = [old if len(line) >= 75 + len(source.newline) else parse_endf_id(line)
               for old, line in zip(ids, lines)]
    rebuilt = rebuild_mf1_directory_lines(lines, ids=ids)
    if rebuilt is None:
        return source.raw if not encodedSections else "".join(lines).encode("ascii")
    return "".join(rebuilt).encode("ascii")


def _splicedText(targetLines, newline: str, donorLines, donor) -> str:
    """``resonance_region.spliceMF3``'s file, from lines already in memory."""
    from kika.endf.writers.update_directory import rebuild_mf1_directory_lines
    from kika.sampling.resonance_region import splicedMF3Lines

    written = newline.join(splicedMF3Lines(targetLines, donorLines, donor)) + newline
    rebuilt = rebuild_mf1_directory_lines(written.splitlines(keepends=True))
    return written if rebuilt is None else "".join(rebuilt)


def _emitWholeFile(suite, pset, outPath, fmt, mat=None) -> Path:
    from kika import write as kikaWrite

    outPath = Path(outPath)
    if fmt == "endf-tape":
        kikaWrite(suite, str(outPath), format="endf", mat=mat, label=pset.label)
    else:
        kikaWrite(suite, str(outPath), format="gnds")
    return outPath


def _njoyInputs(deltaTape: Path, originalSource: Path, pendf: Path,
                workDir: Path) -> Tuple[Path, Path]:
    """``(endf, pendf)`` NJOY needs for a sample of a reconstructed tape.

    The perturbed PENDF is RECONR's with the sample's MF3; the ENDF is the
    sample's tape with the *original* MF3 and LRP back, so that PURR reads the
    background and the unresolved parameters it expects. See
    :mod:`kika.sampling.resonance_region`.
    """
    from kika.endf import read_endf
    from kika.sampling.resonance_region import _lrp, setLRP, spliceMF3, withLRP

    workDir.mkdir(parents=True, exist_ok=True)
    samplePendf = workDir / "perturbed.pendf"
    njoyEndf = workDir / "njoy-input.endf"
    lrpKey = _tapeKey(originalSource)
    if lrpKey not in _LRPS:
        _LRPS[lrpKey] = _lrp(read_endf(str(originalSource), mf_numbers=[1])) or 1
    lrp = _LRPS[lrpKey]

    delta = _Tape(Path(deltaTape).read_bytes())
    original, pendfTape = _tape(originalSource), _tape(pendf)
    if not (delta.inMemory and original.inMemory and pendfTape.inMemory):
        spliceMF3(pendf, deltaTape, samplePendf)
        spliceMF3(deltaTape, originalSource, njoyEndf)
        setLRP(njoyEndf, lrp)
        return njoyEndf, samplePendf

    samplePendf.write_bytes(_splicedText(pendfTape.plainLines, pendfTape.newline,
                                         delta.plainLines, deltaTape).encode("ascii"))
    spliced = _Tape(_splicedText(delta.plainLines, delta.newline, original.plainLines,
                                 originalSource).encode("ascii"))
    # setLRP: read back with splitlines, written with the first line's ending.
    njoyEndf.write_bytes((spliced.newline.join(withLRP(spliced.plainLines, lrp, njoyEndf))
                          + spliced.newline).encode("ascii"))
    return njoyEndf, samplePendf


def _emitAce(endfPath: Path, sampleDir: Path, options: AceOptions, log,
             sample: int, pendfPath: Optional[Path] = None) -> List[Dict[str, Any]]:
    """NJOY on one sample's tape, once per temperature. Records, never raises.

    A failed NJOY run is an ``error`` event naming the sample and the
    temperature, with NJOY's listing kept for the reader; the run goes on to
    the next sample, because one bad ACE out of a thousand is something to
    report, not something to lose the other 999 over.
    """
    import shutil
    import tempfile

    from kika.njoy.run_njoy import run_njoy, run_njoy_with_pendf

    aceDir = sampleDir / "ace"
    njoyDir = sampleDir / "njoy"
    aceDir.mkdir(parents=True, exist_ok=True)
    njoyDir.mkdir(parents=True, exist_ok=True)
    produced: List[Dict[str, Any]] = []
    for at, temperature in enumerate(options.temperatures):
        extension = options.extensions[at] if options.extensions else None
        record: Dict[str, Any] = {"temperature": temperature, "extension": extension,
                                  "returncode": None, "ace": None, "xsdir": None,
                                  "listing": None}
        with log.timed("emitted", f"ace at {temperature:g} K", subject="ace",
                       sample=sample, temperature=temperature) as info:
            with tempfile.TemporaryDirectory(prefix="njoy_", dir=sampleDir) as scratch:
                common = dict(
                    temperature=temperature, library_name=options.libraryName,
                    output_dir=scratch, njoy_version=options.njoyVersion,
                    additional_suffix=f"{sample:04d}" if extension is None else None,
                    extension=extension, ace_dir=aceDir, xsdir_dir=aceDir,
                    njoy_files_dir=njoyDir if options.keepNjoyFiles else Path(scratch),
                    acer_iprint=1 if options.fullAceListing else 0,
                )
                if pendfPath is None:
                    result = run_njoy(njoy_exe=options.njoyExe, endf_path=endfPath,
                                      **common)
                else:
                    # A reconstructed tape: RECONR has run, on the evaluation,
                    # and the sample's cross sections are in the PENDF.
                    result = run_njoy_with_pendf(options.njoyExe, endfPath,
                                                 pendfPath, **common)
            record["returncode"] = int(result.get("returncode", -1))
            record["ace"] = result.get("ace_file")
            record["xsdir"] = result.get("xsdir_file")
            record["listing"] = result.get("njoy_listing") or result.get("njoy_output")
            info["returncode"] = record["returncode"]
            if record["ace"]:
                info["path"] = str(record["ace"])
                info["bytes"] = Path(record["ace"]).stat().st_size
        if record["returncode"] != 0 or not record["ace"]:
            log.error(f"NJOY failed at {temperature:g} K (return code "
                      f"{record['returncode']}); listing: {record['listing']}",
                      subject="ace", sample=sample, temperature=temperature,
                      returncode=record["returncode"], listing=record["listing"])
        produced.append(record)
    return produced


def _emitAceKika(suite, pset, sampleDir: Path, ctx, log, sample: int) -> List[Dict[str, Any]]:
    """One realisation processed by kika and written as ACE, once per temperature.

    Records in :func:`_emitAce`'s shape (``returncode`` 0, or 1 with the error
    in ``listing``); like it, never raises: one failed sample is reported, not
    allowed to lose the others.
    """
    from kika.ace.model_adapter import encodeAce
    from kika.ace.writers.write_ace import write_ace_checked
    from kika.ace.xsdir import xsdir_line_for, write_xsdir_line
    from kika.hdf5.processing import ACE_PARTICLES, processSuite
    from kika.nuclear_data.model.conversion import ConversionReport

    options = ctx.ace
    aceDir = sampleDir / "ace"
    aceDir.mkdir(parents=True, exist_ok=True)
    shared = ctx.acePieces or {}
    report = ConversionReport()
    produced: List[Dict[str, Any]] = []
    processed, failure = None, None
    try:
        with log.timed("note", f"processed by kika at {list(options.temperatures)} K",
                       subject="ace", sample=sample):
            processed = processSuite(suite, temperatures=list(options.temperatures), report=report,
                                     label=pset.label, urrTables=shared.get("urr"),
                                     omit=tuple(options.omit), thnmax=options.thnmax,
                                     thinning=options.thinning, workers=1, particles=ACE_PARTICLES)
    except Exception as error:  # noqa: BLE001 -- recorded per temperature below
        failure = f"processing: {type(error).__name__}: {error}"
    for at, temperature in enumerate(options.temperatures):
        extension = options.extensions[at] if options.extensions else None
        record: Dict[str, Any] = {"temperature": temperature, "extension": extension,
                                  "returncode": None, "ace": None, "xsdir": None,
                                  "listing": None}
        with log.timed("emitted", f"ace at {temperature:g} K (kika)", subject="ace",
                       sample=sample, temperature=temperature) as info:
            try:
                if failure is not None:
                    raise RuntimeError(failure)
                ext = None if extension is None else (
                    extension if extension.startswith(".") else f".{extension}")
                ace, _ = encodeAce(processed, temperature, extension=ext, report=report)
                name = f"{ace.header.zaid}{ace.header.extension}"
                path = aceDir / name
                write_ace_checked(ace, path)
                xsdir = aceDir / f"{name}.xsdir"
                write_xsdir_line(str(xsdir), xsdir_line_for(ace, name))
                record.update(returncode=0, ace=str(path), xsdir=str(xsdir))
                info["path"] = str(path)
                info["bytes"] = path.stat().st_size
            except Exception as error:  # noqa: BLE001
                record.update(returncode=1, listing=f"{type(error).__name__}: {error}")
            info["returncode"] = record["returncode"]
        if record["returncode"] != 0:
            log.error(f"kika ACE failed at {temperature:g} K: {record['listing']}",
                      subject="ace", sample=sample, temperature=temperature)
        produced.append(record)
    return produced


def _resonanceRefusal(suite, mat) -> Optional[str]:
    """Why MF2/151 cannot be derived from a GNDS suite's resonances, or ``None``.

    The ENDF writer's own deriver decides, on a scratch context: a range it
    writes is a range a tape from this source has, and the loss it reports is
    the reason. Approximations it declares (LAD, NLSC) do not refuse.
    """
    from kika.endf.model_adapter.derive import DerivationContext
    from kika.endf.model_adapter.derive.resonances import deriveResonances
    from kika.endf.model_adapter.derive.suite import deriveSuite
    from kika.nuclear_data.model import ConversionReport
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags

    resonances = getattr(suite, "resonances", None)
    provenance = getattr(resonances, "provenance", None)
    if resonances is None or getattr(provenance, "sourceFormat", None) == "endf" or not (
            resonances.resolved or resonances.unresolved is not None):
        return None
    context = DerivationContext(suite=suite, mat=mat)
    flags = EndfConversionFlags.of(suite)
    if flags:
        context.conversionFlags.update(dict(flags.conversions))
    report = ConversionReport()
    try:
        deriveSuite(suite, "/reactionSuite", context, report)
    except ValueError as why:
        return f"no MF1 header can be derived ({why})"
    derived = deriveResonances(resonances, "/reactionSuite/resonances", context, report)
    lost = [message for message in report.losses if message.startswith("MF2")]
    if derived is None or lost:
        return "; ".join(lost) or "no MF2/151 could be derived"
    return None


def _modelResonanceRanges(suite) -> List[Tuple[int, float, float]]:
    """``[(LRU, EL, EH), ...]`` of the suite's resolved and unresolved regions, as MF2 states them."""
    resonances = getattr(suite, "resonances", None)
    if resonances is None:
        return []
    ranges = [(1, float(r.domainMin), float(r.domainMax)) for r in (resonances.resolved or ())]
    unresolved = resonances.unresolved
    if unresolved is not None:
        ranges.append((2, float(unresolved.domainMin), float(unresolved.domainMax)))
    return ranges


def _tapeOfGndsSource(suite, sourcePath, mat, log):
    """``(path, endfObj)`` of the ENDF tape written from a GNDS source: its MF3 background and MF2 resonances."""
    import hashlib

    from kika import write as kikaWrite
    from kika.endf import read_endf
    from kika.processing.njoy_pendf_cache import DEFAULT_PENDF_CACHE_DIR

    why = _resonanceRefusal(suite, mat)
    if why is not None:
        raise ValueError(
            f"resonanceRegion='reconstructed' reconstructs a GNDS source from the ENDF tape "
            f"written from it, and this source's resonances cannot be written to MF2: {why}. "
            f"Pass resonanceRegion='evaluated' to perturb the background as stated")
    from kika import __version__

    key = hashlib.sha256(Path(sourcePath).read_bytes() + f"{__version__}/{mat}".encode()).hexdigest()[:16]
    tape = DEFAULT_PENDF_CACHE_DIR / "from_gnds" / f"{Path(sourcePath).stem}-{key}.endf"
    if not tape.is_file():
        tape.parent.mkdir(parents=True, exist_ok=True)
        kikaWrite(suite, str(tape), format="endf", mat=mat)
    log.note(f"the resonance region is reconstructed from {tape.name}, the ENDF tape written "
             f"from this GNDS source", subject="MF2", code="tape_from_gnds", tape=str(tape))
    return tape, read_endf(str(tape))


def _matOf(suite) -> Optional[int]:
    """The ENDF MAT of the suite's target, from the library's own table.

    An ENDF-decoded suite carries its MAT in the provenance and the writer
    reads it there. A GNDS-decoded one has none -- MAT is not a GNDS concept
    -- so the tape has to be stamped with the standard assignment for the
    target: ``kika._constants.ZAID_TO_ENDF_MAT``, the ground state, or the
    isomer table when the PoPs id carries an ``_e<n>`` suffix. Refusing and
    asking the user for a number the library already knows would be a poor
    default.
    """
    from kika._constants import ZAID_TO_ENDF_MAT, ZAID_TO_ENDF_MAT_ISOMER
    from kika.sampling.model_blocks import covariance_za

    za = covariance_za(suite, None)
    if not za:
        return None
    target = str(getattr(suite, "target", "") or "")
    if "_e" in target and target.split("_e", 1)[1].isdigit() \
            and int(target.split("_e", 1)[1]) > 0:
        return ZAID_TO_ENDF_MAT_ISOMER.get(za) or ZAID_TO_ENDF_MAT.get(za)
    return ZAID_TO_ENDF_MAT.get(za)


def _blockLabel(key, meta) -> str:
    """``MF34: MT2 L=1, L=2, L=3 (ZA 26056)`` -- what a log line calls a block.

    The block key is a tuple of :class:`ComponentKey` tuples and reads as
    exactly that; a subject a person scans down a column needs to be short,
    and the same in the report and the timeline.
    """
    components = list(meta["components"])
    mfs = sorted({c.mf for c in components})
    zas = sorted({c.za for c in components})
    parts = []
    for c in components:
        tail = ""
        if c.mf == 34:
            tail = f" L={c.index}"
        elif c.mf == 35:
            tail = f" band={c.index}"
        parts.append(f"MT{c.mt}{tail}")
    head = "+".join(f"MF{mf}" for mf in mfs)
    body = ", ".join(parts[:6]) + (f", ... ({len(parts)} components)" if len(parts) > 6 else "")
    za = f" (ZA {', '.join(str(z) for z in zas)})" if zas else ""
    return f"{head}: {body}{za}"


def _describeRequestForPeople(request) -> str:
    from kika.sampling.joint_blocks import QUANTITY_OF_MF, Selection

    bits = []
    for mf, value in (request.items() if isinstance(request, Mapping) else ()):
        name = QUANTITY_OF_MF.get(int(mf), f"MF{mf}")
        if value is None or value is True:
            bits.append(f"{name}: every reaction stated")
            continue
        sel = value if isinstance(value, Selection) else None
        mt = sel.mt if sel else (value.get("mt") if isinstance(value, dict) else value)
        index = sel.index if sel else (value.get("index") if isinstance(value, dict) else None)
        what = "every reaction" if mt is None else \
            ", ".join(f"MT{m}" for m in (mt if isinstance(mt, (list, tuple)) else [mt]))
        if index is not None:
            coordinate = "orders" if int(mf) == 34 else "bands" if int(mf) == 35 else "index"
            values = index if isinstance(index, (list, tuple)) else [index]
            what += f" {coordinate} {', '.join(str(v) for v in values)}"
        bits.append(f"{name}: {what}")
    return "; ".join(bits) if bits else str(request)


def _missingReactions(request, entries) -> Dict[int, List[int]]:
    """``{mf: [mt, ...]}`` -- reactions the request named that no entry covers.

    Only explicit ``mt`` selections can be missing: ``mt=None`` means "every
    reaction this file states", which cannot name one that is not there.
    """
    from kika.sampling.joint_blocks import _asSelections

    present: Dict[int, set] = {}
    for rowKey, colKey, *_rest in entries:
        present.setdefault(rowKey.mf, set()).add(int(rowKey.mt))
        present.setdefault(colKey.mf, set()).add(int(colKey.mt))

    missing: Dict[int, List[int]] = {}
    for selection in _asSelections(request):
        if selection.mt is None:
            continue
        wanted = (selection.mt if isinstance(selection.mt, (list, tuple, set))
                  else [selection.mt])
        absent = sorted({int(mt) for mt in wanted} - present.get(selection.mf, set()))
        if absent:
            missing[selection.mf] = absent
    return missing


def _dropUnstatedReactions(suite, entries, onMissing, skipped, log, lumped=None):
    """The entries whose cross section the evaluation states; refuse or note the rest.

    Only reachable with ``covarianceSource``: a covariance from another file
    can state a reaction (MT16, say) the evaluation has neither as a section
    nor through partials, so its factor has nothing to move. ``onMissing``
    decides, as it does for a reaction the request names and the covariance
    lacks.
    """
    from kika.sampling.cross_section_sums import suiteSumLayout, unstatedClaims

    claimed = {int(key.mt) for rowKey, colKey, *_rest in entries
               for key in (rowKey, colKey) if key.mf == 33}
    if not claimed:
        return entries
    present, _sums = suiteSumLayout(suite)
    # A lump (MTL) is stated through its members, which its block moves.
    claimed -= {mtl for mtl, members in (lumped or {}).items()
                if any(member in present for member in members)}
    unstated = set(unstatedClaims(claimed, present))
    if not unstated:
        return entries
    names = ", ".join(f"MT{mt}" for mt in sorted(unstated))
    if onMissing == "raise":
        raise ValueError(
            f"{names}: the covariance states {'it' if len(unstated) == 1 else 'them'} "
            f"and the evaluation does not -- no section and no partials -- so a "
            f"factor would have nothing to move. Pass onMissing='skip' to "
            f"perturb the rest and record the omission")
    kept = [entry for entry in entries
            if not any(key.mf == 33 and int(key.mt) in unstated
                       for key in entry[:2])]
    if not kept:
        raise ValueError(
            f"every cross-section block the request reaches is for a reaction "
            f"the evaluation does not state ({names}), so nothing is left to "
            f"perturb")
    note = (f"{names}: stated by the covariance and not by the evaluation, so "
            f"not perturbed")
    skipped.append(note)
    log.warning(note, subject="MF33", reactions=sorted(unstated),
                code="not_in_evaluation")
    return kept


def _statedCrossSectionMTs(covariances) -> set:
    """The MTs MF33 states a covariance for (a diagonal section), unassembled.

    Read off the links, without building a matrix: :func:`_expandNamedSums`
    needs it before the request is assembled, and assembling ``{33: None}``
    just to ask the question costs what the run costs.
    """
    from kika.sampling.model_blocks import _endf_mt, _is_endf_mf, _states_only_sums

    stated = set()
    for section in local_sections(covariances):
        row = section.rowData
        col = section.columnData if section.columnData is not None else row
        # NC LTY=0 alone states the MT through others: a derived sum or a remainder.
        if _states_only_sums(getattr(section, "form", None)):
            continue
        if _is_endf_mf(row, 33) and _endf_mt(row) == _endf_mt(col):
            stated.add(int(_endf_mt(row)))
    return stated


def _sumStatements(suite, endfObj, covarianceSource, log):
    """``(lumped, remainders)`` the covariance tape's MF33 states, logged.

    Read off the parsed ENDF (or the separate covariance tape, when there is
    one: the statements belong to whichever file holds the covariance). A GNDS
    source and a group matrix carry neither, and get neither.
    """
    from kika.sampling.cross_section_sums import readSumStatements, suiteSumLayout

    tape = endfObj
    if covarianceSource is not None:
        if _isGroupMatrix(covarianceSource):
            return {}, {}
        from kika.endf import read_endf

        tape = read_endf(str(covarianceSource), mf_numbers=[33])
    if tape is None or not getattr(suite, "sums", None):
        return {}, {}
    present, sums = suiteSumLayout(suite)
    remainders, lumped, notes = readSumStatements(tape, present, sums)
    for note in notes:
        log.warning(note, subject="MF33", code="sum_statement")
    for mtl, members in lumped.items():
        log.note(f"MT{mtl} is a lumped covariance (MTL) for {_mtRanges(members)}: "
                 f"its block moves them", subject=f"MF33/MT{mtl}",
                 code="lumped_covariance")
    for partial, statements in remainders.items():
        for statement in statements:
            log.note(f"MT{partial}'s covariance is stated as MT{statement.total} "
                     f"minus {_mtRanges(statement.minus)} over "
                     f"[{statement.lo:.4g}, {statement.hi:.4g}] eV: it takes the "
                     f"difference", subject=f"MF33/MT{partial}",
                     code="remainder_covariance")
    return lumped, remainders


def _requestSumPartials(suite, covariances, request, sumPartials, onMissing, log,
                        lumped=None):
    """The request with the sums of *sumPartials* in it, and what each of them moves.

    Returns ``(request, partials, notes)``, *partials* as
    :func:`~kika.sampling.cross_section_sums.resolveSumPartials` gives it. A partial given
    to a sum is taken out of the request: its own covariance is not drawn.
    """
    from kika.sampling.cross_section_sums import resolveSumPartials, suiteSumLayout
    from kika.sampling.joint_blocks import Selection, _asSelections

    if not sumPartials:
        return request, {}, []
    selections = _asSelections(request)
    if not any(s.mf == 33 for s in selections):
        raise ValueError("sumPartials says which cross sections a sum's covariance moves, and "
                         "the request names no cross section")
    stated = _statedCrossSectionMTs(covariances)
    present, sums = suiteSumLayout(suite)
    partials, problems = resolveSumPartials(sumPartials, stated, present, sums, lumped)
    if problems and onMissing == "raise":
        raise ValueError("; ".join(problems) + ". Drop them from sumPartials, or pass "
                         "onMissing='skip' to perturb the rest and record the omission")
    notes = [f"{problem}; not done" for problem in problems]
    for note in notes:
        log.warning(note, subject="MF33", code="sum_partials")
    rebuilt = {}
    for selection in selections:
        if selection.mf == 33 and selection.mt is not None:
            wanted = {int(mt) for mt in (
                selection.mt if isinstance(selection.mt, (list, tuple, set)) else [selection.mt])}
            for mtl in set(partials) & set(lumped or {}):
                # Asking for a member of a lump is asking for the lump's covariance.
                more = {mt for mt in wanted & set(lumped[mtl]) if mt in present
                        and mt not in stated and not any(mt in p for p in partials.values())}
                partials[mtl] = tuple(sorted({*partials[mtl], *more}))
            wanted |= set(partials)
            wanted -= {mt for mts in partials.values() for mt in mts}
            if not wanted:
                raise ValueError("nothing to perturb. " + ". ".join(problems))
            selection = Selection(mf=33, mt=sorted(wanted), index=selection.index,
                                  relative=selection.relative)
        rebuilt[selection.mf] = selection
    return rebuilt, partials, notes


def _expandNamedSums(suite, covariances, request, log, lumped=None,
                     remainders=None, partials=None):
    """A named sum the file decomposes means the sections that decompose it.

    Asking for MT4 on a tape that states covariances for MT51 and MT52 is
    asking to perturb inelastic scattering, and the file says that is done
    through MT51 and MT52: they are added to the request,
    the sum stays in it (its block is then discarded, or carried to the rest
    with ``sumBlocks="fill"``), and the run says so. A sum whose covariance is
    only *derived* -- B-VIII.1 U-235's MT1, stated as the sum of its channels
    -- has no block of its own to keep, so it is replaced by them rather than
    refused as "not stated". A sum nothing under which carries a covariance is
    left alone: its own block is what perturbs it.

    Two more statements the file can make, read the same way. A partial whose
    covariance is a lump's (MTL) is asked for through the lump, which moves
    every member. A partial whose covariance is a total minus the others
    (:class:`~kika.sampling.cross_section_sums.Remainder`) is asked for through
    that total and those others.

    A sum in *partials* (:func:`_requestSumPartials`) is left as it is named.

    Returns ``(request, notes)``; *request* unchanged when nothing applies.
    """
    from kika.sampling.cross_section_sums import suiteSumLayout, sumMembers
    from kika.sampling.joint_blocks import Selection, _asSelections

    if not isinstance(request, Mapping) or not getattr(suite, "sums", None):
        return request, []
    selections = _asSelections(request)
    named = [s for s in selections if s.mf == 33 and s.mt is not None]
    if not named:
        return request, []
    stated = _statedCrossSectionMTs(covariances)
    present, sums = suiteSumLayout(suite)
    members = sumMembers(present, sums, claims=stated)
    lumpOf = {member: mtl for mtl, ms in (lumped or {}).items() if mtl in stated
              for member in ms}
    reachable = stated | set(lumpOf)

    notes: List[str] = []
    rebuilt = {}
    for selection in selections:
        if selection not in named:
            rebuilt[selection.mf] = selection
            continue
        wanted = (list(selection.mt) if isinstance(selection.mt, (list, tuple, set))
                  else [selection.mt])
        out = [int(mt) for mt in wanted]
        for mt in [int(mt) for mt in wanted]:
            if mt in (partials or {}):
                continue
            if mt in lumpOf and mt not in stated:
                out.remove(mt)
                out.append(lumpOf[mt])
                note = (f"MT{mt} was asked for and its covariance is the lumped "
                        f"MT{lumpOf[mt]}'s (MTL); it is perturbed through it, "
                        f"which moves every member of the lump")
                notes.append(note)
                log.note(note, subject=f"MF33/MT{mt}")
                continue
            if mt in (remainders or {}) and mt not in stated:
                sources = set()
                for statement in remainders[mt]:
                    sources.add(statement.total)
                    sources.update(m for m in statement.minus if m in reachable)
                sources = {lumpOf.get(m, m) for m in sources}
                out.remove(mt)
                out.extend(m for m in sources if m not in out)
                note = (f"MT{mt} was asked for and its covariance is stated as "
                        f"a total minus the others; it is perturbed through "
                        f"{_mtRanges(sources)}, and takes the difference")
                notes.append(note)
                log.note(note, subject=f"MF33/MT{mt}")
                continue
            covered = sorted({lumpOf.get(m, m)
                              for m in members.get(mt, ()) if m in reachable})
            if not covered:
                continue
            added = [m for m in covered if m not in out]
            out.extend(added)
            if mt not in stated:
                out.remove(mt)
                note = (f"MT{mt} was asked for and states no covariance of its "
                        f"own here; it is perturbed through the sections under "
                        f"it that do ({_mtRanges(covered)}) and re-derived")
            elif added:
                note = (f"MT{mt} was asked for, and the file decomposes it: "
                        f"{_mtRanges(added)} under it carry covariances of "
                        f"their own and were added to the request")
            else:
                continue
            notes.append(note)
            log.note(note, subject=f"MF33/MT{mt}", added=sorted(added))
        rebuilt[selection.mf] = Selection(mf=33, mt=sorted(set(out)),
                                          index=selection.index,
                                          relative=selection.relative)
    if not notes:
        return request, []
    return rebuilt, notes


def _screenSumBlocks(suite, request, entries, onMissing: str, mode: str, log,
                     lumped=None, remainders=None, partials=None):
    """Drop the sums' blocks this run has no use for, before the draw.

    A sum's own block is never applied to the sum (it has to equal its parts).
    Where the file decomposes the sum -- something under it carries a
    covariance of its own -- the block is *discarded*, in every mode but
    ``"fill"``. Where it does not, the block moves the partials
    (``"undecomposed"``, the default, and ``"fill"``) or, under ``"never"``,
    has nowhere to go: refused if the request named the sum and
    ``onMissing="raise"``, dropped with a warning otherwise. See
    :mod:`kika.sampling.cross_section_sums`.

    A decomposed sum MF33 states a partial under it as the remainder of
    (:class:`~kika.sampling.cross_section_sums.Remainder`) is *anchored*: its
    block is drawn, because the remainder is made of it. Lumped reactions
    (MT851...) count as claims on their members.

    The block of a sum in *partials* is drawn and moves what is named there; the blocks
    that leaves with nothing to move are dropped.

    Taken out here rather than drawn and thrown away, so the draw, the factors
    table and ``run_metadata.json`` all hold exactly what reaches the tape --
    dropping a component from a joint normal draw is marginalising it, which
    leaves the others' joint law as stated.

    Returns ``(entries, record, notes)``.
    """
    from kika.sampling.cross_section_sums import (claimsReplacedBy, screenSumClaims,
                                                  sumLeaves, suiteSumLayout)
    from kika.sampling.joint_blocks import _asSelections

    partials = partials or {}
    record: Dict[str, Any] = {"mode": mode, "discarded": {}, "undecomposed": {},
                              "dropped": {}, "anchored": {},
                              "lumped": {str(k): list(v)
                                         for k, v in (lumped or {}).items()},
                              "remainders": {
                                  str(k): [[r.total, list(r.minus), r.lo, r.hi]
                                           for r in rs]
                                  for k, rs in (remainders or {}).items()}}
    claimKeys: Dict[int, set] = {}
    for rowKey, colKey, *_rest in entries:
        for key in (rowKey, colKey):
            if key.mf == 33 or (key.mf == 34 and key.index == 0):
                claimKeys.setdefault(int(key.mt), set()).add(key)
    if not claimKeys or not getattr(suite, "sums", None):
        return entries, record, []
    present, sums = suiteSumLayout(suite)
    notes: List[str] = []
    drop = set()
    if partials:
        unread = [total for total in partials if total not in claimKeys]
        if unread:
            raise ValueError(f"MT{', MT'.join(map(str, unread))}: sumPartials names it, and its "
                             f"covariance cannot be drawn in this request")
        record["partials"] = {str(total): list(mts) for total, mts in partials.items()}
        replaced = claimsReplacedBy(partials, claimKeys, present, sums, lumped)
        every = sumLeaves(present, sums, claims=claimKeys)
        for total, mts in partials.items():
            own = [mt for mt, by in replaced.items() if by == total]
            left = [mt for mt in every.get(total, ()) if mt not in mts]
            note = (f"MT{total}'s covariance moves {_mtRanges(mts)} by one common factor, as "
                    f"asked (sumPartials)")
            if own:
                note += f", in place of the covariances {_mtRanges(own)} have"
            if own or left:
                note += (f". This is an assumption: the file does not say how the uncertainty "
                         f"of MT{total} is shared")
            notes.append(note)
            (log.warning if own or left else log.note)(
                note, subject=f"MF33/MT{total}", partials=list(mts), code="sum_partials")
        for mt in replaced:
            drop |= claimKeys.pop(mt)
    screen = screenSumClaims(claimKeys, present, sums, lumped=lumped,
                             remainders=remainders, partials=partials)

    for total, partials in screen.anchored.items():
        record["anchored"][str(total)] = list(partials)
        note = (f"MT{total}'s own covariance is drawn although the file "
                f"decomposes it: MF33 states {_mtRanges(partials)} as MT{total} "
                f"minus the rest, so MT{total}'s uncertainty reaches the tape "
                f"through {'it' if len(partials) == 1 else 'them'}")
        notes.append(note)
        log.note(note, subject=f"MF33/MT{total}", partials=list(partials),
                 code="sum_block")
    if mode != "fill":
        for total, own in screen.discarded.items():
            drop |= claimKeys[total]
            record["discarded"][str(total)] = list(own)
            note = (f"MT{total}'s own covariance was not drawn: the file "
                    f"decomposes it ({_mtRanges(own)} under it carry their own), "
                    f"so it is perturbed through them and re-derived; partials "
                    f"under it with no covariance stay as evaluated")
            notes.append(note)
            log.note(note, subject=f"MF33/MT{total}", partials=list(own),
                     code="sum_block")

    if mode == "never":
        named = set()
        for selection in _asSelections(request):
            if selection.mf in (33, 34) and selection.mt is not None:
                wanted = (selection.mt if isinstance(selection.mt, (list, tuple, set))
                          else [selection.mt])
                named.update(int(mt) for mt in wanted)
        refused = {total: leaves for total, leaves in screen.undecomposed.items()
                   if total in named}
        if refused and onMissing == "raise":
            raise ValueError(
                "; ".join(f"MT{total} over {_mtRanges(leaves)}"
                          for total, leaves in refused.items())
                + ": the request names the sum, nothing under it carries a "
                  "covariance of its own, and sumBlocks='never' uses no sum's "
                  "block. Applied to the sum alone it would leave the sum "
                  "unequal to its parts (and NJOY rebuilds MT1 and MT4 from "
                  "the parts anyway). Use sumBlocks='undecomposed' to move its "
                  "partials by it")
        for total, leaves in screen.undecomposed.items():
            drop |= claimKeys[total]
            record["dropped"][str(total)] = list(leaves)
            note = (f"MT{total}'s covariance was not drawn: nothing under it "
                    f"({_mtRanges(leaves)}) carries a covariance of its own and "
                    f"sumBlocks='never', so MT{total} and its partials are left "
                    f"as evaluated")
            notes.append(note)
            log.warning(note, subject=f"MF33/MT{total}", partials=list(leaves),
                        code="sum_block")
    else:
        for total, leaves in screen.undecomposed.items():
            record["undecomposed"][str(total)] = list(leaves)

    kept = [entry for entry in entries
            if entry[0] not in drop and entry[1] not in drop]
    if not kept:
        raise ValueError(
            "every block this request reaches belongs to a summed cross "
            "section this run does not use, so nothing is left to perturb: "
            + " ".join(notes))
    return kept, record, notes


def _splitBySemantics(blocks, index):
    """``(factorBlocks, deltaBlocks)`` -- what multiplies, and what is added.

    **Two draws and not one, because ``space`` is a property of the covariance
    and not of the run.** MF31, MF33 and MF34 state relative covariances, so
    their blocks are drawn in log space and come back as factors that stay
    positive. MF35's bands are the absolute covariance of group probabilities
    that sum to one, where ``C.1 ~ 0`` -- so a *linear* draw satisfies the
    normalisation constraint to within the drift the file itself carries, and a
    log draw of it would be arithmetic on the wrong object.
    ``mf35_sampling.SAMPLING_SPACE`` states that as a constant so it cannot be
    "fixed" back to log by analogy with nu-bar.

    A block is homogeneous by construction -- MF35 is never merged with another
    file, see ``joint_blocks.PER_SECTION_MF`` -- and that is checked rather than
    assumed, because a mixed block would be drawn under one of the two
    conventions and be wrong under the other with nothing to show for it.
    """
    from kika.sampling.perturbation_set import SEMANTICS, SEMANTICS_OF_MF

    factorBlocks, deltaBlocks = [], []
    for key, matrix in blocks:
        semantics = {SEMANTICS_OF_MF.get(component.mf, SEMANTICS[0])
                     for component in index[key]["components"]}
        if len(semantics) > 1:
            raise ValueError(
                f"block {key} holds components of {sorted(semantics)}: one "
                f"matrix cannot be drawn as factors and as absolute deltas at "
                f"once. MF35 is assembled per section for this reason, so a "
                f"mixed block means the grouping stopped honouring it"
            )
        if semantics == {SEMANTICS[1]}:
            deltaBlocks.append((key, matrix))
        else:
            factorBlocks.append((key, matrix))
    return factorBlocks, deltaBlocks


#: The two spaces a relative block can be drawn in. Stated here so a caller
#: that gets it wrong is told what the choices are.
SPACES = ("log", "linear")

#: nu-bar and cross sections: positive, so never drawn in linear space.
LOG_ONLY_MFS = (31, 33)


def _refuseLinear(mf: int) -> None:
    from kika.sampling.core import require_log_space

    require_log_space("linear", f"MF{mf}")


def resolveSpaces(blocks, index, space):
    """``{blockKey: space}`` -- which space each block is drawn in.

    *space* is either one name for the whole run (as it has always been) or a
    mapping that says it per quantity, keyed by MF number or by the model's own
    vocabulary::

        space="log"
        space={33: "log", 34: "linear"}
        space={"crossSection": "log", "angularDistribution": "linear"}

    **Why per quantity is a real distinction and not a preference.** A relative
    covariance of a cross section is a covariance of a positive magnitude, and
    a log draw is what keeps a drawn factor positive: a cross section scaled by
    a negative number is not an evaluation. A Legendre coefficient is not a
    magnitude -- it is signed, and an evaluation that states a_1 near zero
    states an uncertainty that straddles zero -- so a log draw of it cannot
    represent what the file says, and a linear draw can. ``"linear"`` is
    therefore refused for the quantities of :data:`LOG_ONLY_MFS`.

    A block that carries components of two quantities is drawn once. If they
    ask for the same space it is that one; if not it is ``"mixed"``, and each
    row is drawn in its own quantity's space (:func:`toDrawSpace`). Such a
    block is what a request for MF33 *and* MF34 assembles when the file states
    the sigma <-> a_l cross term: before 2026-10-14 the whole block took
    the space of its first MF, so ``{33: "log", 34: "linear"}`` drew the a_l in
    log.
    """
    from kika.sampling.joint_blocks import MF_OF_QUANTITY

    if isinstance(space, str):
        if space not in SPACES:
            raise ValueError(f"space must be one of {SPACES}, got {space!r}")
        if space == "linear":
            for key, _matrix in blocks:
                for component in index[key]["components"]:
                    if component.mf in LOG_ONLY_MFS:
                        _refuseLinear(component.mf)
        return {key: space for key, _matrix in blocks}

    byMf: Dict[int, str] = {}
    for name, value in dict(space).items():
        mf = MF_OF_QUANTITY.get(name) if isinstance(name, str) else int(name)
        if mf is None:
            raise ValueError(
                f"space key {name!r} is neither an MF number nor one of "
                f"{sorted(MF_OF_QUANTITY)}")
        if value not in SPACES:
            raise ValueError(
                f"space for MF{mf} must be one of {SPACES}, got {value!r}")
        if value == "linear" and mf in LOG_ONLY_MFS:
            _refuseLinear(mf)
        byMf[mf] = value

    resolved: Dict[Hashable, str] = {}
    for key, _matrix in blocks:
        wanted = {byMf.get(component.mf, "log")
                  for component in index[key]["components"]}
        resolved[key] = wanted.pop() if len(wanted) == 1 else "mixed"
    return resolved


def logRows(meta, space) -> np.ndarray:
    """One boolean per row of a block: drawn in log space (True) or linear.

    *meta* is the block's entry of the request index, *space* the run's
    ``space`` argument; a quantity the mapping does not name is drawn in log,
    as :func:`resolveSpaces` has it.
    """
    from kika.sampling.joint_blocks import MF_OF_QUANTITY

    if isinstance(space, str):
        byMf = None
    else:
        byMf = {(MF_OF_QUANTITY[name] if isinstance(name, str) else int(name)): value
                for name, value in dict(space).items()}
    stride = int(meta["stride"])
    rows = []
    for component in meta["components"]:
        wanted = space if byMf is None else byMf.get(component.mf, "log")
        rows += [wanted == "log"] * stride
    return np.asarray(rows, dtype=bool)


def toDrawSpace(matrix, meta, space) -> np.ndarray:
    """The covariance of what is drawn: ``log1p`` on the log x log part only.

    A relative Σ drawn in log space is the covariance of ln f, ``log1p(Σ)``,
    and a factor comes out as ``f = exp(y - M_ii/2)`` so that E[f] = 1. In a
    **mixed** block the linear rows are drawn as ``f = 1 + y`` and their
    blocks are left as stated -- **the cross block included**, untransformed.
    That is exact in second moments: by Stein's lemma, for jointly normal
    (y_s, y_a), Cov(exp(y_s - d/2), y_a) = E[exp(y_s - d/2)] Cov(y_s, y_a) =
    Cov(y_s, y_a), since the mean factor is one.
    """
    matrix = np.asarray(matrix, dtype=float)
    mask = logRows(meta, space)
    if mask.all():
        with np.errstate(invalid="ignore", divide="ignore"):  # -1 or below: settled by `_condition`
            return np.log1p(matrix)
    out = matrix.copy()
    inLog = np.ix_(mask, mask)
    out[inLog] = np.log1p(matrix[inLog])
    return out


def _drawEverything(blocks, index, nSamples, *, seed, space, decompositionMethod,
                    samplingMethod, psdMethod, nullTol, logger,
                    statedBlocks=None, inDrawSpace=False, stream=None,
                    stable=False):
    """Draw every block, each under the convention its covariance states.

    *inDrawSpace* says the relative blocks drawn in log space are already
    ``log1p(Σ)`` -- the run conditions them in the space they are drawn in, as
    the format pipeline does -- so they go to
    :func:`~kika.sampling.core.draw_prepared_samples` rather than through a
    second ``log1p``.

    Returns the merged ``(samples, diagnostics)``, keyed exactly as a single
    call would have keyed them.

    **Every block of the run is realised in one call**, whatever space or
    convention it was decomposed under: the groups are prepared separately
    (:func:`~kika.sampling.core.prepare_blocks`) and drawn together
    (:func:`~kika.sampling.core.realise_blocks`). Under Sobol that is one
    sequence whose columns are dealt to the blocks, which is what keeps blocks
    the file leaves independent independent -- separately drawn Sobol
    sequences paired by replica are not (ν̄ and χ
    of one run came out correlated that way). Under ``random``/``lhs`` block
    *i* of the whole run keeps the seed ``seed + i * BLOCK_SEED_STRIDE``, the
    ladder the earlier, one-call-per-group version continued by hand. A run
    whose blocks all go to one group draws exactly what
    :func:`~kika.sampling.core.draw_samples` draws for them.

    **The absolute (MF35) blocks are drawn as the shipped PFNS pipeline draws
    them**, because that is what makes the two paths one operation:

    * truncated to the retained rank at ``mf35_sampling.NULL_TOL`` when the
      caller left *nullTol* at ``None``. ``None`` means "every direction" for a
      relative block and is harmless there; for a band of group probabilities
      it puts ~1e-10 of decomposition debris on groups holding ~1e-17 of the
      spectrum, which the applier divides into a ×1e+7 ratio. An explicit
      *nullTol* still wins, and the value used is recorded either way;
    * clamped at ``SIGMA_CLAMP`` of each group's **stated** σ --
      :func:`~kika.sampling.mf35_sampling.clamp_to_stated_sigma`, the same code
      the legacy draw runs. *statedBlocks* (``{key: matrix}``, before any
      conditioning) is what "stated" means; without it the blocks as drawn are
      used, which is right only when nothing conditioned them;
    * and reported per band with the legacy run summary's numbers
      (:func:`~kika.sampling.mf35_sampling.band_draw_report`).
    """
    from kika.sampling.core import prepare_blocks, realise_blocks

    factorBlocks, deltaBlocks = _splitBySemantics(blocks, index)

    # The relative blocks may not all want the same space, so they are
    # decomposed in runs of one space each, in the order SPACES gives; the
    # absolute (MF35) blocks come last. That order is the block order of the
    # realisation, so it is what the random/lhs seed ladder counts.
    spaces = resolveSpaces(factorBlocks, index, space)
    prepared = []
    for wanted in SPACES:
        group = [(key, matrix) for key, matrix in factorBlocks
                 if spaces[key] == wanted]
        if not group:
            continue
        if wanted == "log" and not inDrawSpace:
            # What draw_samples does before draw_prepared_samples: a relative Σ
            # is drawn as ln f with covariance log1p(Σ).
            group = [(key, np.log1p(np.asarray(matrix, dtype=float)))
                     for key, matrix in group]
        prepared += prepare_blocks(
            group, space=wanted, returns="factors",
            decomposition_method=decompositionMethod, psd_method=psdMethod,
            null_tol=nullTol, stable=stable, verbose=False, logger=logger)
    # A mixed block is decomposed as a linear one -- its matrix is already
    # the covariance of what is drawn, see toDrawSpace -- and its log rows are
    # exponentiated once the realisation is in.
    mixed = [(key, np.asarray(matrix, dtype=float) if inDrawSpace
              else toDrawSpace(matrix, index[key], space))
             for key, matrix in factorBlocks if spaces[key] == "mixed"]
    if mixed:
        prepared += prepare_blocks(
            mixed, space="linear", returns="factors",
            decomposition_method=decompositionMethod, psd_method=psdMethod,
            null_tol=nullTol, stable=stable, verbose=False, logger=logger)

    if deltaBlocks:
        from kika.sampling.mf35_sampling import (NULL_TOL, SAMPLING_SPACE,
                                                 SIGMA_CLAMP, band_draw_report,
                                                 clamp_to_stated_sigma)

        deltaNullTol = NULL_TOL if nullTol is None else nullTol
        prepared += prepare_blocks(
            deltaBlocks, space=SAMPLING_SPACE, returns="deltas",
            decomposition_method=decompositionMethod, psd_method=psdMethod,
            null_tol=deltaNullTol, stable=stable, verbose=False, logger=logger)

    samples, diagnostics = realise_blocks(
        prepared, nSamples, sampling_method=samplingMethod, seed=seed, stream=stream)
    for key, matrix in mixed:
        mask = logRows(index[key], space)
        drawn = np.array(samples[key], dtype=float)
        drawn[:, mask] = np.exp(drawn[:, mask] - 1.0 - 0.5 * np.diag(matrix)[mask])
        samples[key] = drawn.astype(samples[key].dtype, copy=False)
        diagnostics[key]["space"] = "mixed"
        diagnostics[key]["log_rows"] = int(mask.sum())

    if deltaBlocks:
        stated = dict(statedBlocks) if statedBlocks is not None else {}
        stated = {key: stated.get(key, matrix) for key, matrix in deltaBlocks}
        deltas = {key: samples[key] for key in stated}
        clamp_to_stated_sigma(deltas, stated, diagnostics, sigma_clamp=SIGMA_CLAMP)
        samples.update(deltas)
        for key, matrix in stated.items():
            diagnostics[key]["null_tol"] = deltaNullTol
            diagnostics[key].update(band_draw_report(deltas[key], matrix,
                                                     null_tol=deltaNullTol))

    return samples, diagnostics


def _readCovarianceFrom(path, expectedZaid, log, suite=None, own=None, endfObj=None):
    """The covariance suite of a *second* file, to perturb the first with.

    A group matrix (COVFIL, COVERX, BOXER) takes the place of the covariance of the cross
    sections alone, and *own*, the evaluation's, gives the rest: see
    :func:`~kika.sampling.processed_perturbation.groupCovarianceSuite`. A tape takes the
    place of all of it.

    Normally an evaluation states its own covariance and this does not happen.
    It exists for the case where the covariance a user has for a nuclide lives
    in a different file from the evaluation they want to perturb -- an MF33 or
    MF34 tape produced separately, or an evaluation whose covariance was
    published apart from it.

    **It is not the recommended way and the run says so.** The two files are
    two statements about the same nuclide made by possibly different people at
    possibly different times, and nothing in either says they belong together;
    the grids are reconciled because the applier works off the covariance's own
    bin edges, but whether the uncertainty *describes* this evaluation is a
    judgement no code can make. What can be checked is checked: a covariance
    for another nuclide is refused outright.
    """
    from kika.endf import read_endf
    from kika.endf.model_adapter import decodeCovarianceSuite

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"covariance file not found: {path}")
    if suite is not None and _isGroupMatrix(path):
        return _readGroupMatrixFor(path, suite, own, endfObj, log), None

    with log.timed("read", "read the covariance from a separate file",
                   subject=path.name) as info:
        covObj = read_endf(str(path))
        covariances, covReport = decodeCovarianceSuite(covObj)
        info["covarianceDecode"] = covReport.summary()

    theirs = getattr(covObj, "zaid", None)
    if theirs is not None and expectedZaid is not None and int(theirs) != int(expectedZaid):
        raise ValueError(
            f"{path.name} states covariance for ZAID {theirs}, and the "
            f"evaluation being perturbed is ZAID {expectedZaid}. Perturbing "
            f"one nuclide with another nuclide's uncertainty is not something "
            f"this will do quietly")

    log.warning(
        f"covariance taken from {path.name} and not from the evaluation "
        f"itself. Nothing in either file states that they belong together, so "
        f"the uncertainty applied here is the one you asserted, not one the "
        f"evaluation declares",
        subject=path.name, code="covariance_from_another_file")
    return covariances, covReport


def _isGroupMatrix(path) -> bool:
    """Whether *path* is a COVFIL, COVERX or BOXER file."""
    from kika import identify
    from kika._read import UnknownFormatError
    from kika.sampling.processed_perturbation import GROUP_FORMATS

    try:
        return Path(path).is_file() and identify(path) in GROUP_FORMATS
    except UnknownFormatError:
        return False


def _readGroupMatrixFor(path, suite, own, endfObj, log):
    """The evaluation's covariances with the cross sections' taken from a group matrix."""
    from kika.sampling.cross_section_sums import suiteSumLayout
    from kika.sampling.processed_perturbation import groupCovarianceSuite

    path = Path(path)
    stream = _nuclideStream(suite, endfObj)
    with log.timed("read", "read the covariance from a group matrix",
                   subject=path.name) as info:
        covariances, found = groupCovarianceSuite(
            path, stream // 10, suiteSumLayout(suite)[0], own, isomer=stream % 10)
        info.update(covarianceFormat=found["format"], groups=found["groups"],
                    energyRange=list(found["energyRange"]), reactions=found["reactions"])
    log.warning(
        f"the covariance of the cross sections is taken from {path.name} "
        f"({found['format']}, {found['groups']} groups) and not from the evaluation: one "
        f"factor per group of that matrix. Nothing in either file states that they belong "
        f"together", subject=path.name, code="covariance_from_another_file")
    if found["leftOut"]:
        log.note(f"MT{', MT'.join(str(mt) for mt in found['leftOut'])} of {path.name} "
                 f"{'is' if len(found['leftOut']) == 1 else 'are'} not perturbed: not a cross "
                 f"section of the evaluation", subject=path.name, code="not_in_evaluation")
    if found["warning"]:
        log.warning(found["warning"], subject=path.name, code="isomer_covariance")
    return covariances


def _crossSectionStarts(suite, mts, background: bool) -> Dict[int, float]:
    """Where (eV) each reaction opens, for those closed at the first energy of the file.

    With *background* the resonance region is not in the cross section, whose zeros say
    nothing: where the table starts is what counts.
    """
    from kika.nuclear_data.model import EVAL_LABEL

    firsts: Dict[int, float] = {}
    lowest = float("inf")
    for container in (suite.reactions, suite.sums):
        for reaction in container:
            mt = getattr(reaction, "ENDF_MT", None)
            section = getattr(reaction, "crossSection", None)
            if mt is None or section is None or EVAL_LABEL not in section:
                continue
            form = section[EVAL_LABEL]
            pieces = getattr(form, "function1ds", None) or [form]
            if not all(hasattr(piece, "xs") for piece in pieces):
                continue  # resonances plus a background: it has no threshold
            xs = np.concatenate([np.asarray(piece.xs, dtype=float) for piece in pieces])
            ys = np.concatenate([np.asarray(piece.ys, dtype=float) for piece in pieces])
            if not xs.size:
                continue
            lowest = min(lowest, float(xs[0]))
            above = np.flatnonzero(ys > 0.0)
            if background:
                firsts[int(mt)] = float(xs[0])
            elif above.size:
                # A table that opens with a zero opens at that zero, not at the next point.
                firsts[int(mt)] = float(xs[max(int(above[0]) - 1, 0)])
    return {mt: firsts[mt] for mt in mts if firsts.get(mt, lowest) > lowest}


#: What ``perturbFromModel(resonanceRegion=...)`` accepts.
RESONANCE_REGION_MODES = ("reconstructed", "evaluated")


def _centralValuesForConversion(endfObj, sourcePath, mfs, pendfSource):
    """``{mf: {mt: section}}``: what an absolute MF31/MF33 section is relative to.

    MF33 is a covariance of the cross section itself, resonances included, so
    its central value is the full σ(E). A tape whose MF3 already is that (no
    resonance region, or the LRP=2 base the reconstructed route writes) gives
    it directly. One whose MF3 is only a background (LRP=1 with resonance
    ranges, i.e. ``resonanceRegion="evaluated"``) gives it through the run's
    reconstruction engine at its tolerance: the one the ``reconstructed`` route and
    the decoder's mixed-block conversion use, so a block converts to the same
    relative matrix whichever route is taken. A summation reaction absent from
    MF3 is the sum of its partials (``cross_section_or_sum``).

    MF31's central value is ν̄ from MF1, read the way the file-level sampler
    reads it. A GNDS source carries no ENDF tape, so it offers neither.
    """
    if endfObj is None:
        return {}
    central = {}
    if 33 in mfs:
        from kika.endf.classes.mf33.mf33 import cross_section_or_sum
        from kika.sampling.resonance_region import needsReconstruction

        if needsReconstruction(endfObj):
            pendfSource.attach(endfObj, sourcePath)
            xs = endfObj.pendf
        else:
            mf3 = endfObj.get_file(3) if hasattr(endfObj, "get_file") else None
            xs = dict(getattr(mf3, "sections", None) or {})
        central[33] = {mt: cross_section_or_sum(xs, mt) for mt in _mtsOfCovariances(endfObj, 33)}
    if 31 in mfs:
        from kika.sampling.mf31_sampling import _nubar_central_values

        mf1 = endfObj.get_file(1) if hasattr(endfObj, "get_file") else None
        central[31] = _nubar_central_values(mf1) if mf1 is not None else {}
    return central


def _mtsOfCovariances(endfObj, mf):
    """Every MT a covariance file of *endfObj* names, on either side of a block."""
    covFile = endfObj.get_file(mf) if hasattr(endfObj, "get_file") else None
    mts = set()
    for mt, section in (getattr(covFile, "sections", None) or {}).items():
        mts.add(int(mt))
        for sub in getattr(section, "subsections", ()) or ():
            mt1 = getattr(sub, "mt1", None)
            if mt1 is not None:
                mts.add(int(mt1))
    return sorted(mts)


def _collapseComponentForms(covariances, endfObj, sourcePath, pendfSource, log):
    """*covariances* with each multi-component MF31/MF33 section summed on its own grid (the samplers take one matrix).

    Returns ``(covariances, leftOut)``, *leftOut* being ``{mf: {mt: why}}`` of the reactions whose own section needs a
    central value and has none.
    """
    import dataclasses

    from kika.sampling.mf33_sampling import collapseComponentForms, needsCollapse
    from kika.sampling.model_blocks import _endf_mt, _is_endf_mf

    sections = list(getattr(covariances, "covarianceSections", covariances) or [])
    pending = [s for s in sections
               if any(_is_endf_mf(s.rowData, m) for m in (31, 33)) and needsCollapse(s.form)]
    if not pending:
        return covariances, {}

    def mixed(form):
        comps = [c for c in (getattr(form, "components", None) or [form])
                 if getattr(c, "summands", None) is None]
        kinds = {bool(getattr(c, "isRelative", False)) and not hasattr(c, "dependenceOnProcessedGroupWidth")
                 for c in comps}
        return len(kinds) > 1

    mfs = sorted({m for s in pending for m in (31, 33) if _is_endf_mf(s.rowData, m)})
    central = (_centralValuesForConversion(endfObj, sourcePath, mfs, pendfSource)
               if any(mixed(s.form) for s in pending) else {})
    collapsed, unresolved = collapseComponentForms(sections, central)
    if unresolved:
        log.warning(f"{len(unresolved)} covariance section(s) sum absolute and relative parts "
                    f"and no central value was found to divide by; not drawn: {', '.join(unresolved)}",
                    subject="absolute sections", sections=list(unresolved))
    leftOut: Dict[int, Dict[int, str]] = {}
    for s in pending:
        if str(getattr(s, "label", "?")) in unresolved and (s.columnData is None or _endf_mt(s.columnData) == _endf_mt(s.rowData)):
            mf, mt = next(m for m in (31, 33) if _is_endf_mf(s.rowData, m)), _endf_mt(s.rowData)
            absent = mf in central and central[mf].get(mt) is None and not 851 <= mt <= 870
            what = "cross section" if mf == 33 else "neutrons per fission"
            leftOut.setdefault(mf, {})[mt] = (
                f"the evaluation gives the covariance and no {what}, which is a defect of the evaluation" if absent else
                f"the covariance adds absolute and relative parts, and there is no {what} to add them with")
    if dataclasses.is_dataclass(covariances):
        return dataclasses.replace(covariances, covarianceSections=collapsed), leftOut
    return collapsed, leftOut


def _leftOutSentences(leftOut, request, *, named=False):
    """What *request* asks for and ``_collapseComponentForms`` left out, one sentence per reason; only what it names by its MT if *named*."""
    from kika.sampling.joint_blocks import _asSelections
    from kika.sampling.model_blocks import _selection

    byReason: Dict[Tuple[int, str], List[int]] = {}
    for selection in _asSelections(request):
        asked = _selection(selection.mt)
        for mt, why in sorted(leftOut.get(selection.mf, {}).items()):
            if mt in asked if asked is not None else not named:
                byReason.setdefault((selection.mf, why), []).append(mt)
    return [f"{', '.join(f'MT{mt}' for mt in mts)}: {why}" for (_, why), mts in byReason.items()]


def _relativiseAbsoluteSections(covariances, request, endfObj, sourcePath, *,
                                grouping, onMissing, pendfSource,
                                skipped, log):
    """*covariances* with its requested absolute MF31/MF33 sections made relative.

    The appliers multiply, so a block is drawn as a relative covariance. An
    absolute section ``C_abs`` (barns², or ν̄²) is restated as
    ``C_abs[i, j] / (σ̄_i σ̄_j)``, each side lifted onto the grid its component
    is assembled on and divided by its central value averaged over those bins
    (:func:`kika.sampling.mf33_sampling.relativiseOnAssemblyGrids`). For a
    cross-section-only request, laid out on one union grid, that is the matrix
    the file-level sampler converts to.

    A side whose central value cannot be found raises under
    ``onMissing="raise"``; under ``"skip"`` the section is left out and a note
    says so. Bins where σ̄ is below the inert floor get zero relative
    covariance, and a note counts them.

    Returns ``(covariances, notes)``.
    """
    import dataclasses

    from kika.sampling.joint_blocks import (CROSS_SECTION_MF, _asSelections,
                                            _crossSectionKey, collectEntries,
                                            requestIndex)
    from kika.sampling.mf33_sampling import relativiseOnAssemblyGrids
    from kika.sampling.model_blocks import _cross_section_entries, _selection

    selections = _asSelections(request)
    wanted = [sel for sel in selections
              if sel.mf in CROSS_SECTION_MF and sel.relative is True]
    if not wanted or not any(
            _cross_section_entries(covariances, mf=sel.mf, mt=sel.mt, relative=False)
            for sel in wanted):
        return covariances, []

    mfs = sorted({sel.mf for sel in wanted})
    mts = {}
    for sel in wanted:
        chosen = _selection(sel.mt)
        if sel.mf not in mts:
            mts[sel.mf] = chosen
        elif mts[sel.mf] is None or chosen is None:
            mts[sel.mf] = None
        else:
            mts[sel.mf] = frozenset(mts[sel.mf]) | chosen

    # The grids the blocks will be assembled on, with the absolute sections in:
    # the conversion divides by σ̄ binned on exactly those bins.
    widened = [dataclasses.replace(sel, relative=None)
               if (sel.mf in CROSS_SECTION_MF and sel.relative is True) else sel
               for sel in selections]
    index = requestIndex(collectEntries(covariances, widened), grouping=grouping)
    grids = {key: grid for meta in index.values()
             for key, grid in meta["grids"].items()}

    def gridOf(za, mf, mt):
        return np.asarray(grids[_crossSectionKey((za, mt), mf)], dtype=float)

    central = _centralValuesForConversion(endfObj, sourcePath, mfs, pendfSource)
    sections, converted, unresolved, inertBins = relativiseOnAssemblyGrids(
        covariances, central, gridOf, mfs=tuple(mfs), mts=mts)

    notes = []
    if unresolved:
        why = ("this source is GNDS and carries no ENDF tape to take a central "
               "value from" if endfObj is None else
               "the evaluation states no central value (MF3 or MF1) for the "
               "reaction, nor the partials of a sum")
        message = (f"{len(unresolved)} absolute covariance section(s) cannot be "
                   f"made relative, because {why}: {', '.join(unresolved)}")
        if onMissing == "raise":
            raise ValueError(
                message + ". Drop them from the request, or pass "
                "onMissing='skip' to perturb the rest and record the omission")
        note = message + "; they were not drawn"
        skipped.append(note)
        log.warning(note, subject="absolute sections", sections=list(unresolved))
    if converted:
        note = (f"{len(converted)} absolute covariance section(s) made relative, "
                f"divided by the central value averaged over each "
                f"bin: {', '.join(converted)}")
        notes.append(note)
        log.event("request", note, subject="absolute sections",
                  sections=list(converted))
    for label, count in inertBins.items():
        note = (f"{label}: {count} bin(s) state an absolute variance where the "
                f"central value is below the inert floor, so the relative "
                f"covariance there is zero and nothing is perturbed")
        notes.append(note)
        log.note(note, subject="absolute sections")

    if dataclasses.is_dataclass(covariances):
        covariances = dataclasses.replace(covariances, covarianceSections=sections)
    else:
        covariances = sections
    return covariances, notes


_ENGINE_NAME = {"kika": "kika", "njoy": "NJOY RECONR", "fudge": "FUDGE", "frendy": "FRENDY"}


class _PendfSource:
    """σ(E) at 0 K for this run, by the engine asked for, once per tape.

    Another program that is missing or fails is replaced by kika for the whole run,
    with a warning: the reconstruction happens before the draw, so every sample of
    the ensemble sees one engine.
    """

    def __init__(self, engine: str, njoyExe, tolerance: float, log, program=None):
        self.engine, self.njoyExe, self.tolerance, self.log = engine, njoyExe, tolerance, log
        self.program = program
        self.used: Optional[str] = None
        self._paths: Dict[str, Path] = {}

    def path(self, source) -> Path:
        from kika.sampling.resonance_region import reconstructPendf
        from kika.sampling.run_log import RunCancelled

        key = str(Path(source).resolve())
        if key in self._paths:
            return self._paths[key]
        engine = self.used or self.engine
        if engine != "kika":
            name = engine.upper()
            try:
                pendf = reconstructPendf(source, engine=engine, tolerance=self.tolerance,
                                         njoyExe=self.njoyExe, program=self.program,
                                         cancelled=self.log.cancelled)
            except RunCancelled:
                raise
            except Exception as failure:
                if self.log.cancelled():
                    raise RunCancelled(f"stopped while {name} reconstructed {Path(source).name}") from failure
                self.log.warning(
                    f"{name} could not reconstruct {Path(source).name} "
                    f"({type(failure).__name__}: {_firstLine(failure)}); kika "
                    f"reconstructed it instead, for the whole run",
                    subject="reconstruction", code=f"{engine}_fallback",
                    exception=type(failure).__name__)
                engine = "kika"
            else:
                self.used = engine
                self._paths[key] = pendf
                return pendf
        pendf = reconstructPendf(source, engine="kika", tolerance=self.tolerance)
        self.used = "kika"
        self._paths[key] = pendf
        return pendf

    def attach(self, endfObj, source) -> None:
        """Set ``endfObj.pendf`` from this run's engine, unless the caller already did."""
        if getattr(endfObj, "pendf", None) or source is None:
            return
        from kika.processing.njoy_pendf_cache import read_pendf_mf3_sections

        endfObj.pendf = read_pendf_mf3_sections(self.path(source))


def _firstLine(failure) -> str:
    text = str(failure).strip().splitlines()
    return text[0] if text else ""


def _mixesAbsoluteAndRelative(endfObj) -> bool:
    """True when some MF33 block of the tape sums absolute and relative parts."""
    from kika.endf.classes.mf33 import mixesAbsoluteAndRelative

    mf33 = endfObj.get_file(33) if hasattr(endfObj, "get_file") else None
    sections = getattr(mf33, "mt", None) or getattr(mf33, "sections", None) or {}
    return any(mixesAbsoluteAndRelative(getattr(sub, "ni_records", None) or [])
               for section in sections.values()
               for sub in getattr(section, "subsections", ()) or ())


def _reconstructResonanceRegion(sourcePath: Path, endfObj, pendfSource: "_PendfSource",
                                tolerance: float, log):
    """``(suite, endfObj, basePath, pendfPath)`` for a tape whose MF3 is a background.

    See :mod:`kika.sampling.resonance_region`. The reconstruction runs once per
    tape, engine and tolerance (cached by the bytes of the tape); the LRP=2 base
    tape is cached
    beside its PENDF, so a second run -- and every worker process, which
    re-reads the base -- costs a parse and nothing else.
    """
    from kika.endf import read_endf
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.sampling.resonance_region import reconstructedBase, resonanceRanges

    ranges = resonanceRanges(endfObj)
    with log.timed("reconstructed",
                   f"resonance region reconstructed at 0 K, tolerance {tolerance:g}",
                   subject=sourcePath.name) as info:
        pendf = pendfSource.path(sourcePath)
        info["engine"] = pendfSource.used
        base = pendf.with_name(pendf.stem + ".lrp2.endf")
        if not base.is_file():
            reconstructedBase(sourcePath, pendf, base)
        baseObj = read_endf(str(base))
        suite, _report = decodeReactionSuite(baseObj)
        info.update(pendf=str(pendf), base=str(base),
                    ranges=[list(r) for r in ranges])
    return suite, baseObj, base, pendf


def _nuclideName(target=None, zsymam=None) -> Optional[str]:
    """``Fe-56`` from a GNDS target (``Fe56``) or an ENDF ZSYMAM (``26-Fe- 56``)."""
    import re

    if zsymam:
        match = re.match(r"\s*\d+\s*-\s*([A-Za-z]+)\s*-\s*(\d+)\s*([A-Za-z]*)", zsymam)
        if match:
            return f"{match[1].capitalize()}-{int(match[2])}{match[3].lower()}"
    if target:
        match = re.fullmatch(r"([A-Za-z]+)(\d+)(.*)", str(target))
        if match:
            return f"{match[1]}-{match[2]}{match[3]}"
        return str(target)
    return None


def nuclideStream(za: int, isomer: int = 0) -> int:
    """The stream of a nuclide for :func:`~kika.sampling.core.realise_blocks`."""
    return 10 * int(za) + int(isomer)


def _nuclideStream(suite, endfObj=None) -> int:
    """:func:`nuclideStream` of a suite's target. A nuclear level (``_e2``) counts as
    the first isomer, which is what the ACE and HDF5 files of it say."""
    import re

    nuclide = suite.PoPs.get(suite.target)
    z = getattr(nuclide, "Z", None)
    if z is None:
        # A tape without the MF1 that names its nuclide.
        za = getattr(endfObj, "zaid", None)
        if za:
            return nuclideStream(int(za))
        raise ValueError(f"independentNuclides needs the Z and A of the target, and "
                         f"{suite.target!r} states none")
    isomer = re.search(r"_([em])(\d+)$", str(suite.target))
    level = 0 if isomer is None else int(isomer[2]) if isomer[1] == "m" else min(int(isomer[2]), 1)
    return nuclideStream(1000 * int(z) + int(getattr(nuclide, "A", None) or 0), level)


def _evaluationInfo(endfObj, path) -> Dict[str, Any]:
    """File, nuclide, ZA, MAT and library of an ENDF tape, for the run's report."""
    from kika.endf.reconstruction_report import _library, evaluation_summary

    try:
        summary = evaluation_summary(endfObj, path)
    except Exception:
        return {"file": Path(path).name, "path": str(path)}
    return {"file": summary.get("file"), "path": summary.get("path"),
            "sha256": summary.get("sha256"), "za": summary.get("za"),
            "mat": summary.get("mat"),
            "library": _library(summary) if summary.get("library") else None,
            "nuclide": _nuclideName(zsymam=summary.get("zsymam"))}


def _readSource(source, log, covarianceSource=None, pendfSource=None):
    """*source* as ``(suite, covariances, endfObj, path, format, report)``.

    An ENDF tape is parsed once and decoded twice -- the model and the
    covariance suite -- and the parsed object is kept because ``endf-delta``
    patches it. A GNDS file goes through :func:`kika.read`, which follows the
    ``externalFile`` link to the covariance sibling; there is no tape to patch,
    so ``endf-delta`` is refused for it with the reason.

    *covarianceSource* replaces the covariance half of that with a second
    tape's, leaving the model to come from *source*. See
    :func:`_readCovarianceFrom` for why it is not the recommended path.
    """
    from kika.endf.model_adapter import decodeCovarianceSuite, decodeReactionSuite

    if not isinstance(source, (str, Path)):
        # An already parsed ENDF object, as before.
        endfObj, path = source, None
        with log.timed("read", "decoded a parsed ENDF object") as info:
            covariances, covReport = decodeCovarianceSuite(endfObj)
            suite, suiteReport = decodeReactionSuite(endfObj)
            info["covarianceDecode"] = covReport.summary()
            info["suiteDecode"] = suiteReport.summary()
        if covarianceSource is not None:
            covariances, covReport = _readCovarianceFrom(
                covarianceSource, getattr(endfObj, "zaid", None), log,
                suite, covariances, endfObj)
        return suite, covariances, endfObj, None, "endf", (covReport, suiteReport)

    from kika._read import sniff_format

    path = Path(source)
    fmt = sniff_format(path)
    if fmt == "gnds":
        import kika

        with log.timed("read", "read as gnds", subject=path.name) as info:
            suite = kika.read(str(path), format="gnds")
            covariances = getattr(suite, "covarianceSuite", None)
            info["decode"] = suite.report.summary()
            info["format"] = "gnds"
            info["evaluation"] = {"file": path.name, "path": str(path),
                                  "nuclide": _nuclideName(getattr(suite, "target", None))}
        if covarianceSource is not None:
            # A GNDS source carries no ZAID to compare against, so the check
            # that the two files are about the same nuclide cannot run here.
            covariances, _covReport = _readCovarianceFrom(
                covarianceSource, None, log, suite, covariances)
            return suite, covariances, None, path, "gnds", (suite.report, suite.report)
        if covariances is None or not getattr(covariances, "covarianceSections", None):
            raise ValueError(
                f"{path.name} brought no covarianceSuite: a GNDS evaluation "
                f"states its covariances in a sibling file named by "
                f"<externalFiles>, and either the link is absent or the file is "
                f"not beside it. The decode report says which: "
                f"{suite.report.summary()}"
            )
        return suite, covariances, None, path, "gnds", (suite.report, suite.report)
    if fmt != "endf":
        raise ValueError(
            f"{path.name} is {fmt!r}; a perturbation source is an ENDF tape or "
            f"a GNDS reactionSuite with its covariance sibling")

    from kika.endf import read_endf

    with log.timed("read", "read as endf", subject=path.name) as info:
        endfObj = read_endf(str(path))
        if pendfSource is not None:
            from kika.sampling.resonance_region import needsReconstruction

            if needsReconstruction(endfObj) and _mixesAbsoluteAndRelative(endfObj):
                pendfSource.attach(endfObj, path)
        covariances, covReport = decodeCovarianceSuite(endfObj)
        suite, suiteReport = decodeReactionSuite(endfObj)
        info["covarianceDecode"] = covReport.summary()
        info["suiteDecode"] = suiteReport.summary()
        info["format"] = "endf"
        info["evaluation"] = _evaluationInfo(endfObj, path)
    if covarianceSource is not None:
        covariances, covReport = _readCovarianceFrom(
            covarianceSource, getattr(endfObj, "zaid", None), log,
            suite, covariances, endfObj)
    return suite, covariances, endfObj, path, "endf", (covReport, suiteReport)


#: The repairs an absolute (MF35) block may receive. ``clip`` preserves the
#: eigenvectors, so it keeps **1** in the near-null space and ``C·1 ≈ 0`` with
#: it -- measured to *improve* the residual (4.2e-6 -> 3.0e-6 on Cf-252). A
#: congruence (``clip_rescale``, ``cap``) maps 1 to D·1 and took it to 2.2e-3;
#: Higham degraded it ~40x. The masks and rescales drop or move rows, which
#: breaks the sum on the retained subspace.
SUM_RULE_SAFE_REMEDIES = ("none", "clip", "restore_sum_rule")


def _refuseSumRuleBreakingRepairs(blocks, index, plan) -> None:
    """Raise if *plan* would leave a spectrum band without its sum rule.

    A band of group probabilities carries ``C·1 ≈ 0`` because the probabilities
    sum to one, and that is what lets a linear draw preserve the spectrum's
    normalisation. A repair that breaks it does not fail: the projection in
    ``pfns_ratio_rule`` absorbs the drift and the run completes, with a
    covariance the file never stated. The automatic plan already chooses
    ``clip`` for these blocks; this is for a plan a human edited. An entry
    repair is taken if ``restore_sum_rule`` comes after it, and that step is
    refused on a relative block, which has no such rule.
    """
    from kika.cov.conditioning import _entry_steps_first

    _factorBlocks, deltaBlocks = _splitBySemantics(blocks, index)
    absolute = {block_key_text(key) for key, _matrix in deltaBlocks}
    restored = [step for step in plan.steps if step.remedy == "restore_sum_rule"]
    relative = [step for step in restored if block_key_text(step.key) not in absolute]
    if relative:
        raise ValueError(
            "the conditioning plan restores the sum rule of "
            + ", ".join(sorted({block_key_text(step.key) for step in relative}))
            + ", which is not a fission-spectrum (MF35) band and has none")
    first = _entry_steps_first(plan).steps
    if any(step not in first for step in restored):
        raise ValueError("the conditioning plan restores a sum rule after projecting the "
                         "block; put restore_sum_rule ahead of the projection")
    bad = []
    for key in absolute:
        steps = plan.steps_for(key)
        last = max((i for i, step in enumerate(steps)
                    if step.remedy == "restore_sum_rule"), default=-1)
        bad += [step for i, step in enumerate(steps)
                if step.remedy not in SUM_RULE_SAFE_REMEDIES
                and not (i < last and step.remedy in ("zero_rows", "zero_regions"))]
    if bad:
        raise ValueError(
            "the conditioning plan repairs a fission-spectrum (MF35) band with "
            + ", ".join(sorted({step.remedy for step in bad}))
            + f" on {len(bad)} block(s). An MF35 band carries a sum rule "
            "(C·1 ≈ 0, because the group probabilities sum to one) and only "
            f"{', '.join(SUM_RULE_SAFE_REMEDIES)} keep it; anything else "
            "draws a covariance the file does not state and the projection "
            "hides it. Use 'clip' for these blocks.")


def _sumRuleReference(statedBlocks, index, plan):
    """The stated blocks, with the entry repairs of *plan* made in the spectrum bands.

    The draw of a band is clamped and judged against its marginals, which a repair
    of its entries moves on purpose and a projection does not.
    """
    from kika.cov.conditioning import _entry_steps_first, apply_plan

    if plan is None:
        return statedBlocks
    _factorBlocks, deltaBlocks = _splitBySemantics(list(statedBlocks.items()), index)
    keys = {block_key_text(key) for key, _matrix in deltaBlocks}
    steps = tuple(step for step in _entry_steps_first(plan).steps
                  if block_key_text(step.key) in keys)
    repaired, _applied = apply_plan(deltaBlocks, dataclasses.replace(plan, steps=steps))
    return {**statedBlocks, **dict(repaired)}


def _pinRemovedRows(samples, index, plan) -> None:
    """Make the factors of the rows a plan sets to zero exactly 1, in place.

    A zero row comes out of the decomposition with rounding of the other rows in it.
    """
    from kika.cov.entry_repairs import rows_of

    factorKeys = {block_key_text(key): key for key in samples
                  if index[key]["components"][0].mf != 35}
    for step in (plan.steps if plan is not None else ()):
        key = factorKeys.get(block_key_text(step.key))
        if step.remedy == "zero_rows" and key is not None:
            samples[key][:, rows_of(step.parameters["rows"])] = 1.0


def _asPlan(conditioningPlan):
    """A :class:`~kika.cov.conditioning.ConditioningPlan`, a dict of one or the path of its JSON."""
    import os

    from kika.cov.conditioning import ConditioningPlan

    if isinstance(conditioningPlan, ConditioningPlan):
        return conditioningPlan
    if isinstance(conditioningPlan, Mapping):
        return ConditioningPlan.from_dict(conditioningPlan)
    if isinstance(conditioningPlan, (str, os.PathLike)):
        return ConditioningPlan.read(conditioningPlan)
    raise TypeError(
        f"conditioningPlan is None (inspect and apply the recommendation), "
        f"False (touch nothing), a ConditioningPlan, a dict of one or the path "
        f"of its JSON, got {type(conditioningPlan).__name__}")


def _componentText(component) -> str:
    if component.mf == 34:
        return f"MT{component.mt} L={component.index}"
    if component.mf == 35:
        return f"MT{component.mt} band={component.index}"
    return f"MT{component.mt}"


def _rowPlace(row, meta) -> str:
    """``MF33 MT102, 582-590 keV``: the component and incident-energy bin of a block row."""
    component = meta["components"][row // meta["stride"]]
    at = row % meta["stride"]
    grid = meta["grids"][component]
    where = f"MF{component.mf} {_componentText(component)}"
    if at + 1 < len(grid):
        where += f", {_energyText(grid[at])} to {_energyText(grid[at + 1])}"
    return where


def _energyText(energy) -> str:
    energy = float(energy)
    for unit, scale in (("MeV", 1e6), ("keV", 1e3)):
        if abs(energy) >= scale:
            return f"{energy / scale:.4g} {unit}"
    return f"{energy:.4g} eV"


def _logDomainFailures(blocks, index, stated, labels) -> List[Dict[str, Any]]:
    """The blocks a log-normal draw cannot take, with the entries that stop it.

    A block drawn in log space is ``log1p(Σ)``, which has no value where the
    relative covariance Σ is -1 or below. One item per such block: where its
    most negative entry is, how many there are, and the reactions involved.
    """
    out = []
    for key, drawn in blocks:
        if key not in stated:
            continue
        sigma = np.asarray(stated[key], dtype=float)
        bad = ~np.isfinite(np.asarray(drawn, dtype=float)) & (sigma <= -1.0)
        bad = np.triu(bad | bad.T)
        if not bad.any():
            continue
        rows, cols = np.nonzero(bad)
        worst = int(np.argmin(sigma[rows, cols]))
        meta = index[key]
        components = meta["components"]
        involved = sorted({components[r // meta["stride"]] for r in np.concatenate([rows, cols])},
                          key=lambda c: (c.mf, c.mt, c.index or 0))
        value = float(sigma[rows[worst], cols[worst]])
        text = (f"{_rowPlace(rows[worst], meta)} x {_rowPlace(cols[worst], meta)}: "
                f"relative covariance {value:.4g}"
                + (f", and {len(rows) - 1} more entr{'y' if len(rows) == 2 else 'ies'} "
                   f"at -1 or below in this block" if len(rows) > 1 else "")
                + ". A log-normal draw takes ln(1 + C), which needs C above -1")
        text_key = block_key_text(key)
        out.append({"block": text_key, "subject": (labels or {}).get(text_key, text_key),
                    "text": text, "worst": value, "count": int(len(rows)),
                    "reactions": sorted({int(c.mt) for c in involved}),
                    "mfs": sorted({int(c.mf) for c in involved})})
    return out


def _refusalMessage(report, traced, outOfLog, planWritten) -> str:
    message = ("the pre-flight says these blocks cannot be sampled as they stand "
               f"and no automatic repair applies: {report.summary()}. ")
    if traced:
        message += f"Traced to the file: {'; '.join(traced[:4])}. "
    if outOfLog:
        message += _outOfLogAdvice(outOfLog)
    if planWritten:
        message += ("The plan recommended for the blocks that can be repaired is saved as "
                    "conditioning_plan.json, with the blocking findings in its notes: edit it "
                    "or the request, and pass it back as conditioningPlan")
    else:
        message += ("kika.cov.conditioning.inspect_blocks gives the findings, and its "
                    "recommended_plan() a plan to edit and pass as conditioningPlan")
    return message


def _boundedText(finding, meta, stated) -> str:
    """What was done with the entries of a ``log_domain`` finding, naming the bins."""
    e = finding.evidence
    i, j, n = e["row"], e["column"], e["n_below"]
    sd = [f"{100.0 * np.sqrt(np.asarray(stated)[r, r]):.3g} %" for r in (i, j)]
    return (f"{_rowPlace(i, meta)} x {_rowPlace(j, meta)}: relative covariance "
            f"{e['lowest_stated']:.4g} taken as {e['lowest_possible']:.3g}, the lowest that two "
            f"positive factors with these uncertainties ({sd[0]} and {sd[1]}) can have"
            + (f"; {n - 1} more entr{'y' if n == 2 else 'ies'} of this block likewise"
               if n > 1 else ""))


def _withValues(blocks, report):
    """*blocks* with the entries of their ``log_domain`` findings as ``bounded_log`` sets them."""
    from kika.cov.entry_repairs import bounded_log

    below = {block_key_text(b.key) for b in report.blocks
             if any(f.check == "log_domain" for f in b.findings)}
    return [(key, np.where(np.isfinite(matrix), matrix, bounded_log(matrix)[0])
             if block_key_text(key) in below else matrix) for key, matrix in blocks]


def _boundedEntries(finding, meta, stated) -> List[Dict[str, Any]]:
    """The entries of a ``log_domain`` finding for the report: bins, uncertainties and values."""
    return [{"bins": [_rowPlace(i, meta), _rowPlace(j, meta)],
             "sd": [float(np.sqrt(np.asarray(stated)[r, r])) for r in (i, j)],
             "stated": was, "taken": now} for i, j, was, now in finding.evidence["pairs"]]


def _logOutOfLog(outOfLog, log) -> None:
    for item in outOfLog:
        log.event("inspected", item["text"], subject=item["subject"],
                  block=item["block"], level="warning", check="finiteness",
                  severity="blocks", code="log_domain",
                  reactions=item["reactions"], mfs=item["mfs"],
                  worst=item["worst"], count=item["count"])


def _outOfLogAdvice(outOfLog) -> str:
    message = "".join(item["text"] + ". " for item in outOfLog[:3])
    mfs = {mf for item in outOfLog for mf in item["mfs"]}
    mts = sorted({mt for item in outOfLog for mt in item["reactions"]})
    message += ("Draw MF34 in linear space (space={34: 'linear'}), or leave "
                if 34 in mfs else "Leave ")
    message += f"{', '.join(f'MT{mt}' for mt in mts)} out of the request"
    if 33 in mfs:
        message += (", and any sum over it too (naming MT1 adds the partials that "
                    "carry a covariance)")
    return message + ". "


def _refuseOutOfLog(blocks, index, stated, labels, log) -> None:
    """Refuse a log-space block with a relative covariance of -1 or below."""
    outOfLog = _logDomainFailures(blocks, index, stated, labels)
    if not outOfLog:
        return
    with log.timed("inspected", "log-space blocks"):
        _logOutOfLog(outOfLog, log)
        raise LogDomainError(_outOfLogAdvice(outOfLog).strip())


def _condition(blocks, index, conditioningPlan, log, labels=None, sectionFindings=(),
               stated=None, outputDir=None):
    """Stage 2 and 3 of the pre-flight, as the pipeline runs them.

    ``None`` (the default) inspects the assembled blocks and applies
    :meth:`~kika.cov.conditioning.ConditioningReport.recommended_plan`, which
    projects an indefinite block onto the PSD cone and does nothing else, with a
    name and a reason in the run directory: ``clip_rescale``, which keeps the stated
    variances, and ``clip`` for a fission spectrum, which has a sum rule to keep. ``False`` touches nothing: the blocks are
    drawn as the file states them, which is what an equivalence gate wants.
    An entry of -1 or below in a log-space block has no logarithm: ``None`` gives
    it the lowest value its two uncertainties allow if the block is of cross
    sections or nu-bar, and ``False`` refuses it. A block with Legendre
    coefficients is refused, because it can be drawn linearly. A
    :class:`~kika.cov.conditioning.ConditioningPlan` (or a dict of one, or the
    path of its JSON) is applied as given.

    A refusal in ``auto`` mode still writes the recommended plan to *outputDir*,
    so that the run that needs a plan most is the one that leaves one.

    *sectionFindings* are the layer-1 findings of the requested sections
    (:func:`kika.sampling.section_checks.relevantFindings`). They are shown
    whatever the mode -- warnings and defects one by one, notes counted -- and
    in ``auto`` mode each pre-flight finding that blocks or distorts is traced
    to them. They change nothing that is decided here.

    *stated* maps the key of a block handed over as ``log1p(Σ)`` to Σ as the
    file states it, so the pre-flight can tell a correlation above 1 the file
    states from one the log transform makes.

    Returns ``(blocks, plan, report, applied, mode, attribution)``.
    """
    from kika.cov.conditioning import _entry_steps_first, apply_plan, inspect_blocks
    from kika.sampling.joint_blocks import rowFamilies
    from kika.sampling.section_checks import attribute

    _logSectionFindings(sectionFindings, log)
    if conditioningPlan is False:
        _refuseOutOfLog(blocks, index, stated or {}, labels, log)
        log.event("inspected", "conditioning skipped by request "
                  "(conditioningPlan=False): blocks drawn as stated", mode="none")
        return blocks, None, None, (), "none", ()

    attribution = ()
    spectra = [key for key, _matrix in _splitBySemantics(blocks, index)[1]]

    report = None
    mode = "explicit"
    if conditioningPlan is None:
        mode = "auto"
        families = rowFamilies(index)
        with log.timed("inspected", f"pre-flight on {len(blocks)} block(s)") as info:
            # `predict=False`: the recommendation only needs the spectrum, and
            # measuring three remedies on every block is the interactive
            # pre-flight's job, not the pipeline's.
            report = inspect_blocks(
                blocks, families=families, predict=False, stated=stated,
                bound_log={key: all(c.mf in LOG_ONLY_MFS for c in index[key]["components"])
                           for key, _matrix in blocks})
            info["summary"] = report.summary()
            info["samplable"] = report.samplable
            info["faithful"] = report.faithful
        labels = labels or {}
        for block in report.blocks:
            for finding in block.findings:
                text = block_key_text(block.key)
                said = finding.summary if finding.check != "log_domain" else _boundedText(
                    finding, index[block.key], stated[block.key])
                log.event("inspected", f"{finding.check}: {said}",
                          subject=labels.get(text, text), block=text,
                          level="warning" if finding.severity != "note" else "info",
                          check=finding.check, severity=finding.severity,
                          **({"entries": _boundedEntries(finding, index[block.key],
                                                         stated[block.key])}
                             if finding.check == "log_domain" else {}),
                          **{k: v for k, v in finding.evidence.items()
                             if isinstance(v, (int, float, str, bool))})
        attribution = attribute(_withValues(blocks, report), index, report, sectionFindings)
        for item in attribution:
            log.event("inspected", item["text"], subject=labels.get(item["block"], item["block"]),
                      block=item["block"], level="warning", check=item["check"],
                      severity=item["severity"], layer1=len(item["layer1"]))
        if not report.samplable:
            stopped = {block_key_text(b.key) for b in report.blocks
                       if any(f.check == "finiteness" for f in b.findings)}
            outOfLog = [item for item in _logDomainFailures(blocks, index, stated or {}, labels)
                        if item["block"] in stopped]
            _logOutOfLog(outOfLog, log)
            planWritten = False
            if outputDir is not None:
                folder = Path(outputDir)
                folder.mkdir(parents=True, exist_ok=True)
                report.recommended_plan(sum_rule_blocks=spectra).write(folder / "conditioning_plan.json")
                log.event("written", "the plan recommended for the blocks that can be "
                          "repaired", subject="conditioning_plan.json", mode="auto",
                          refused=True)
                planWritten = True
            traced = [item["text"] for item in attribution if item["severity"] == "blocks"]
            raise ValueError(_refusalMessage(report, traced, outOfLog, planWritten))
        conditioningPlan = report.recommended_plan(sum_rule_blocks=spectra)
    else:
        conditioningPlan = _asPlan(conditioningPlan)
        # A projection would read an entry with no logarithm as zero, so it has
        # to be settled by the steps ahead of the first one.
        settled = apply_plan(blocks, _entry_steps_first(conditioningPlan))[0]
        logKeys = {block_key_text(key) for key in stated or {}}
        linear = {block_key_text(step.key) for step in conditioningPlan.steps
                  if step.remedy == "bounded_log"} - logKeys
        if linear:
            raise ValueError("the conditioning plan bounds the logarithm of "
                             + ", ".join(sorted(linear))
                             + ", which is not drawn in log space")
        _refuseOutOfLog(settled, index, stated or {}, labels, log)

    _refuseSumRuleBreakingRepairs(blocks, index, conditioningPlan)

    with log.timed("conditioned", f"applied {len(conditioningPlan.steps)} step(s)",
                   mode=mode) as info:
        blocks, applied = apply_plan(blocks, conditioningPlan)
        info["changed"] = sum(1 for record in applied if record["changed"])
    labels = labels or {}
    for record in applied:
        log.event("conditioned",
                  f"{record['remedy']}" + (" (no change)" if not record["changed"] else ""),
                  subject=labels.get(record["block"], record["block"]),
                  block=record["block"], remedy=record["remedy"],
                  changed=record["changed"], reason=record["reason"],
                  n_rows_removed=record["n_rows_removed"],
                  stated_diagonal_max_relative_change=record.get(
                      "stated_diagonal_max_relative_change"),
                  frobenius_relative_change=record.get("frobenius_relative_change"))
    return blocks, conditioningPlan, report, tuple(applied), mode, attribution


def _logSectionFindings(findings, log) -> None:
    """Layer 1 in the run log: faults one by one, notes as a count per check."""
    notes: Dict[str, int] = {}
    for finding in findings:
        if finding.level == "note":
            notes[finding.check] = notes.get(finding.check, 0) + 1
            continue
        log.event("inspected", f"layer 1: {finding.check}: {finding.summary}",
                  subject=str(finding.location), level="warning", layer=1,
                  check=finding.check, severity=finding.level)
    for check, n in sorted(notes.items()):
        log.event("inspected", f"layer 1: {n} note(s) {check}", subject="layer 1",
                  level="info", layer=1, check=check, severity="note", n=n)


def _refuseNonPositiveFactors(samples, index) -> None:
    """No cross section or nu-bar is ever scaled by a factor at or below zero."""
    for key, drawn in samples.items():
        stride = int(index[key]["stride"])
        for position, component in enumerate(index[key]["components"]):
            if component.mf not in LOG_ONLY_MFS:
                continue
            rows = np.asarray(drawn)[:, position * stride:(position + 1) * stride]
            if not np.all(rows > 0.0):
                raise ValueError(
                    f"{component.describe()}: {int(np.sum(~(rows > 0.0)))} drawn "
                    f"factor(s) are not positive (lowest {np.nanmin(rows):.4g}), and "
                    f"the perturbed value would not be either. Nothing was written")


def _checkRealisation(pset: PerturbationSet, log, sample: int) -> None:
    """What a dry run is for: say whether the realisation is one anybody can use.

    Factors under a multiplicative block must be finite and positive -- a
    log-space draw guarantees it and a linear one (MF34 only) does not -- and
    every block must be finite. The sum rule and the spectrum normalisation are checked
    where they are applied; their notes reach the log through ``notes``.

    This applies to MF34 as much as to MF33, and that is deliberate even though
    a Legendre coefficient is signed and may legitimately change sign. A
    *factor* at or below zero is not a coefficient changing sign: it is the
    draw scaling it the wrong way, which is what a relative covariance stated
    on that coefficient does not describe. Drawing angular distributions
    linearly (which is the right space for a signed quantity) makes this
    warning more likely, not less useful.
    """
    from kika.sampling.perturbation_set import SEMANTICS

    for component in pset.components():
        values = np.asarray(pset.factors[component], dtype=float)
        finite = bool(np.all(np.isfinite(values)))
        multiplicative = pset.semanticsOf(component) == SEMANTICS[0]
        positive = bool(np.all(values > 0.0)) if multiplicative else True
        payload = dict(n=int(values.size),
                       min=float(values.min()) if values.size else float("nan"),
                       max=float(values.max()) if values.size else float("nan"),
                       mean=float(values.mean()) if values.size else float("nan"),
                       semantics=pset.semanticsOf(component))
        if not finite:
            log.error("non-finite value(s) in the realisation",
                      subject=component.describe(), sample=sample, **payload)
        elif not positive:
            log.warning("a multiplicative factor <= 0: the linear draw crossed "
                        "zero; draw in log space or condition the block",
                        subject=component.describe(), sample=sample,
                        code="factor_not_positive", **payload)
        else:
            log.event("checked", "finite" + (", positive" if multiplicative else ""),
                      subject=component.describe(), sample=sample, **payload)


@dataclass(frozen=True)
class _SampleContext:
    """What every sample needs and no sample changes.

    One object so that the serial loop and a worker process are handed the
    same thing, and so that what crosses the process boundary is small and
    named: the suite is **not** in here -- a worker re-reads the tape itself
    -- and neither is the log, which each side keeps for itself.
    """

    sourcePath: Optional[Path]
    sourceFormat: str
    index: Any
    labelPrefix: str
    seed: int
    space: str
    grouping: str
    formats: Tuple[str, ...]
    outputDir: Optional[Path]
    stem: str
    mat: Optional[int]
    ace: Optional[AceOptions]
    writeSets: bool
    emitTapes: bool
    #: MF35 only: cap on one outgoing table, ``None`` for none -- the legacy
    #: default, since NJOY took a ×1.57-grown Cf-252 table without complaint.
    maxOutgoingPoints: Optional[int] = None
    #: MF3's sum rules on the realisation; see ``perturbFromModel``.
    crossSectionSums: bool = True
    #: What a sum's own block does; see ``perturbFromModel``.
    sumBlocks: str = "undecomposed"
    #: MF33's lumped reactions and remainder statements, read once.
    lumped: Optional[Dict[int, Tuple[int, ...]]] = None
    remainders: Optional[Dict[int, Tuple[Any, ...]]] = None
    #: What the blocks of some sums were asked to move; see ``perturbFromModel``.
    sumPartials: Optional[Dict[int, Tuple[int, ...]]] = None
    #: The tape as given, when ``sourcePath`` is its reconstructed base; and
    #: RECONR's PENDF, which ACE is made from. ``None`` both when the tape
    #: needed no reconstruction.
    originalSourcePath: Optional[Path] = None
    pendfPath: Optional[Path] = None
    #: The ENDF tape the resonance region was reconstructed from (for a GNDS source, the one written from it).
    resonanceTape: Optional[Path] = None
    #: ``"hdf5"`` only: the options, and the NJOY pieces computed once.
    hdf5: Optional[HDF5Options] = None
    hdf5Pieces: Optional[Any] = None
    g4ndl: Optional[G4NDLOptions] = None
    #: ``"ace"`` with ``engine="kika"``: what every sample shares (the URR tables).
    acePieces: Optional[Any] = None


def _emitHdf5(suite, pset, sampleDir: Path, ctx, log, number: int) -> Dict[str, Path]:
    """One sample as OpenMC HDF5, plus its overlay index. See :data:`EMITTERS`."""
    from kika.hdf5.library import overlay
    from kika.hdf5.writer import writeSuite

    options = ctx.hdf5
    folder = sampleDir / "hdf5"
    shared = ctx.hdf5Pieces or {}
    report = writeSuite(suite, folder, temperatures=list(options.temperatures),
                        label=pset.label, urrTables=shared.get("urr"), omit=tuple(options.omit),
                        thnmax=options.thnmax, thinning=options.thinning, workers=1)
    files = {"h5": next(folder.glob("*.h5"))}
    if options.baseLibrary is not None:
        name = files["h5"].stem
        files["cross_sections"] = sampleDir / "cross_sections.xml"
        overlay(options.baseLibrary, {name: files["h5"]}, files["cross_sections"])
    files["report"] = report.summary()
    return files


def _emitG4ndl(suite, pset, sampleDir: Path, ctx) -> Dict[str, Any]:
    """One sample as the nuclide's elastic files for the base library. See :data:`EMITTERS`."""
    from kika.g4ndl.decode import ELASTIC_MT
    from kika.g4ndl.overlay import write_overlay
    from kika.nuclear_data.model import EVAL_LABEL

    options = ctx.g4ndl
    elastic = suite.reactions[ELASTIC_MT]
    neutron = elastic.outputChannel.products.byPid("n")[0]
    crossSection = pset.label if pset.label in elastic.crossSection.keys() else EVAL_LABEL
    angular = pset.label if pset.label in neutron.distribution.keys() else EVAL_LABEL
    result = write_overlay(options.baseLibrary, suite, sampleDir / "g4ndl",
                           processes=("elastic",), compressed=options.compressed,
                           overwrite=True, crossSectionLabel=crossSection,
                           angularLabel=angular, header=options.header)
    return {"overlay": result.output, "manifest": result.manifest,
            "report": result.report.summary(),
            "bytes": sum(p.stat().st_size for p in result.output.rglob("*") if p.is_file())}


def _g4ndlScope(index, remainders) -> Optional[str]:
    """What ``"g4ndl"`` will not write, as a note; raises when nothing reaches MT2.

    MT2 moves when it is drawn, or when MF33 states it as a remainder of a total
    that is drawn (the applier then takes the difference).
    """
    drawn = {(int(c.mf), int(c.mt)) for meta in index.values() for c in meta["components"]}
    totals = {(33, statement.total) for statement in remainders.get(2, ())}
    if not any(mt == 2 for _mf, mt in drawn) and not (totals & drawn):
        raise ValueError(
            "the g4ndl emitter writes the elastic channel only, and nothing this request "
            "draws reaches it: ask for MF33 or MF34 of MT2, or drop 'g4ndl'")
    others = sorted(key for key in drawn if key[1] != 2)
    if not others:
        return None
    return ("the g4ndl emitter writes the elastic channel only: "
            + ", ".join(f"MF{mf}/MT{mt}" for mf, mt in others)
            + " are drawn and moved on the model (MT2 may be their remainder), "
              "and their own changes do not reach the library")


def _zeroVarianceNotes(blocks, index, remainders) -> List[str]:
    """A note per requested component whose stated variance is zero in every bin."""
    drawn = {(int(c.mf), int(c.mt)) for meta in index.values() for c in meta["components"]}
    notes = []
    for key, matrix in blocks:
        meta = index[key]
        diagonal = np.diag(np.asarray(matrix, dtype=float))
        stride = meta["stride"]
        for i, component in enumerate(meta["components"]):
            if np.any(diagonal[i * stride:(i + 1) * stride] != 0):
                continue
            statements = remainders.get(int(component.mt), ()) if component.mf == 33 else ()
            if statements and all((33, s.total) in drawn for s in statements):
                continue
            note = f"{component.describe()} has zero variance in every bin: "
            if statements:
                note += "MF33 states it only as " + "; ".join(
                    f"MT{s.total} minus {_mtRanges(s.minus)} over [{s.lo:.4g}, {s.hi:.4g}] eV"
                    for s in statements) + (
                    ", so it moves only when that total is drawn too. Add "
                    + ", ".join(f"MT{t}" for t in sorted({s.total for s in statements}))
                    + " and the reactions it is the sum of to the request")
            else:
                note += "the evaluation states no uncertainty for it, and it stays as evaluated"
            notes.append(note)
    return notes


def _hdf5Pieces(options, suite, tape, log, computed=None):
    """What every sample shares, computed once on the unperturbed
    evaluation: ``{"urr": {kelvin: tables}}``. *computed* is another emitter's
    pieces, reused when they were made with the same temperatures, ceiling and
    thinning."""
    unresolved = suite.resonances is not None and suite.resonances.unresolved is not None
    if "urr" in options.omit or not unresolved:
        return None
    key = (tuple(float(t) for t in options.temperatures), options.thnmax, options.thinning)
    if computed is not None and computed.get("key") == key:
        return computed
    from kika.hdf5.processing import urrTablesFor

    context = None
    if tape is not None:
        from kika.endf.read_endf import read_endf
        from kika.endf.reconstruction import context_from_endf

        context, _ = context_from_endf(read_endf(str(tape), mf_numbers=[1, 2]), suite)
    with log.timed("note", "URR probability tables for the hdf5 and ace emitters (unperturbed, "
                   "reconstructed and broadened as each sample is)", subject="hdf5"):
        tables = urrTablesFor(suite, list(options.temperatures), context=context,
                              thnmax=options.thnmax, thinning=options.thinning)
    return {"urr": tables, "key": key}


def _processSample(number: int, drawn: Mapping[Hashable, np.ndarray],
                   ctx: _SampleContext, suite, endfObj, log) -> Dict[str, Any]:
    """One realisation, start to finish: build, apply, check, emit, forget.

    This is the unit of work that parallelises. It runs on whichever suite it
    is given -- the run's own in the serial case, a worker's private copy in
    the parallel one -- and records into whichever log it is given; the notes
    it produces are **returned**, not logged, because whether a note is new
    is a fact about the run and only the parent knows it.
    """
    from kika.endf.model_adapter.multiplicity import nubarNode
    from kika.nuclear_data.model.conversion import ConversionReport

    label = f"{ctx.labelPrefix}-{number:04d}"
    pset = PerturbationSet.fromDraw(
        dict(drawn), ctx.index, label=label,
        provenance={"seed": ctx.seed, "sample": number, "space": ctx.space,
                    "grouping": ctx.grouping,
                    "source": str(ctx.originalSourcePath or ctx.sourcePath or ""),
                    "sourceFormat": ctx.sourceFormat})
    with log.timed("applied", f"{label} on the model", sample=number) as info:
        applied = pset.applyToSuite(suite, multiplicityResolver=nubarNode,
                                    maxOutgoingPoints=ctx.maxOutgoingPoints,
                                    crossSectionSums=ctx.crossSectionSums,
                                    sumBlocks=ctx.sumBlocks,
                                    lumped=ctx.lumped,
                                    remainders=ctx.remainders,
                                    sumPartials=ctx.sumPartials)
        info["components"] = [c.describe() for c in applied]
        positivity = _positivityCounts(applied)
        if positivity:
            info["positivity"] = positivity
        # MF34 stated in another frame than MF4: what the conversion did, per
        # reaction, including the nodes at threshold it had to leave alone.
        frames = {f"MT{c.mt}": d["frame"] for c, d in applied.items()
                  if isinstance(d, dict) and "frame" in d}
        if frames:
            info["frames"] = frames
    _checkRealisation(pset, log, number)

    files: Dict[str, Any] = {}
    aceProduced: List[Dict[str, Any]] = []
    conversion = ConversionReport()
    if ctx.emitTapes:
        sampleDir = ctx.outputDir / f"{number:04d}"
        sampleDir.mkdir(parents=True, exist_ok=True)
        # ACE needs an ENDF tape on disk. The delta is the faithful one
        # when there is a tape to patch; otherwise the whole tape from the
        # model. Either is written on demand if it was not asked for.
        tapeFormats = [fmt for fmt in ctx.formats if fmt not in ("ace", "hdf5", "g4ndl")]
        njoyAce = "ace" in ctx.formats and ctx.ace.engine == "njoy"
        if njoyAce and not any(
                fmt in tapeFormats for fmt in ("endf-delta", "endf-tape")):
            tapeFormats.append("endf-delta" if ctx.sourceFormat == "endf"
                               else "endf-tape")
        for fmt in tapeFormats:
            with log.timed("emitted", f"{fmt}", subject=fmt, sample=number) as info:
                if fmt == "endf-delta":
                    files[fmt] = _emitEndfDelta(
                        suite, endfObj, ctx.sourcePath, pset,
                        sampleDir / f"{ctx.stem}_{number:04d}.endf", conversion,
                        alsoChanged=tuple(applied))
                elif fmt == "endf-tape":
                    files[fmt] = _emitWholeFile(
                        suite, pset, sampleDir / f"{ctx.stem}_{number:04d}.tape.endf",
                        fmt, mat=ctx.mat)
                else:
                    files[fmt] = _emitWholeFile(
                        suite, pset, sampleDir / f"{ctx.stem}_{number:04d}.gnds.xml",
                        fmt)
                info["path"] = str(files[fmt])
                info["bytes"] = files[fmt].stat().st_size
        if "ace" in ctx.formats and not njoyAce:
            aceProduced = _emitAceKika(suite, pset, sampleDir, ctx, log, number)
            good = [r["ace"] for r in aceProduced if r["ace"] and r["returncode"] == 0]
            if good:
                files["ace"] = [Path(p) for p in good]
        elif "ace" in ctx.formats:
            tape = files.get("endf-delta") or files["endf-tape"]
            if ctx.pendfPath is not None:
                njoyEndf, samplePendf = _njoyInputs(
                    Path(tape), Path(ctx.resonanceTape or ctx.originalSourcePath), Path(ctx.pendfPath),
                    sampleDir / "njoy-input")
                aceProduced = _emitAce(njoyEndf, sampleDir, ctx.ace, log, number,
                                       pendfPath=samplePendf)
            else:
                aceProduced = _emitAce(tape, sampleDir, ctx.ace, log, number)
            good = [r["ace"] for r in aceProduced if r["ace"] and r["returncode"] == 0]
            if good:
                files["ace"] = [Path(p) for p in good]
        if "hdf5" in ctx.formats:
            with log.timed("emitted", "hdf5", subject="hdf5", sample=number) as info:
                files["hdf5"] = _emitHdf5(suite, pset, sampleDir, ctx, log, number)
                info["path"] = str(files["hdf5"]["h5"])
                info["bytes"] = files["hdf5"]["h5"].stat().st_size
        if "g4ndl" in ctx.formats:
            with log.timed("emitted", "g4ndl", subject="g4ndl", sample=number) as info:
                files["g4ndl"] = _emitG4ndl(suite, pset, sampleDir, ctx)
                info["path"] = str(files["g4ndl"]["overlay"])
                info["bytes"] = files["g4ndl"]["bytes"]
        if ctx.writeSets:
            files["perturbation-set"] = pset.write(
                sampleDir / "perturbation.json")

    notes = [(code, note) for code, note in (
        ("sums_rederived", _redundancyNote(suite, pset, applied, ctx.crossSectionSums,
                                           ctx.sumBlocks, ctx.sumPartials)),
        ("sum_rule", _sumRuleNote(applied)),
        ("spectrum_coverage", _spectrumNote(applied)),
        ("dropped_steps", _droppedStepsNote(applied)),
        ("point_band", _pointBandNote(applied)),
        ("tabulated_angular", _tabulatedAngularNote(applied)),
        ("legendre_positivity", _legendrePositivityNote(applied)),
        ("legendre_negative", _legendreNegativeNote(applied)))
        if note is not None]
    _forget(suite, pset, applied)
    return {"sample": number, "label": label, "set": pset, "files": files,
            "applied": applied, "ace": aceProduced, "notes": notes}


def _recordSample(result: RunResult, out: Dict[str, Any], log) -> None:
    """Put one processed sample on the result, and its notes on the run.

    A note is recorded the first time any sample raises it, as a fact of the
    run and not of that sample: the same note from every other sample is the
    same fact. It is a warning when it can change a result (a rebuilt
    multiplicity, dropped spectrum steps, anything gone negative).
    """
    number = out["sample"]
    for code, note in out["notes"]:
        if note not in result.notes:
            result.notes.append(note)
            if code in _WARNING_NOTES or "negative" in note:
                log.warning(note, code=code, firstSample=number)
            else:
                log.note(note, code=code, firstSample=number)
    result.samples.append({"label": out["label"], "set": out["set"],
                           "files": out["files"], "applied": out["applied"],
                           "ace": out["ace"]})


_WARNING_NOTES = frozenset({"sum_rule", "dropped_steps"})

#: What a worker process holds between samples: its own suite, read once.
_WORKER: Dict[str, Any] = {}


def _initWorker(context: _SampleContext, stop=None) -> None:
    """``Pool`` initializer: read the source once per worker process.

    The suite is mutable state -- a realisation is a labelled form put on it
    and taken off again -- so it cannot be shared between processes, and it
    is too large to pickle per sample. Each worker therefore decodes the tape
    itself, once, and works its samples on that copy. The draw is not
    repeated: workers receive their factors from the parent. Once the event
    *stop* is set, they take no more samples.
    """
    from kika.sampling.run_log import RunLog

    suite, _covariances, endfObj, _path, _fmt, _reports = _readSource(
        context.sourcePath, RunLog())
    _WORKER.update(context=context, suite=suite, endfObj=endfObj, stop=stop)


def _workerSample(task: Tuple[int, Mapping[Hashable, np.ndarray]]) -> Dict[str, Any]:
    """One sample in a worker: records into its own log, never raises.

    The events go back with the result so the parent can put them in the
    run's log, timestamps and all; an exception goes back as text, because
    a traceback that dies inside ``Pool`` names nothing.
    """
    import traceback

    from kika.sampling.run_log import RunLog

    number, drawn = task
    if _WORKER["stop"] is not None and _WORKER["stop"].is_set():
        return {"sample": number, "skipped": True}
    log = RunLog()
    try:
        out = _processSample(number, drawn, _WORKER["context"],
                             _WORKER["suite"], _WORKER["endfObj"], log)
    except Exception:
        out = {"sample": number, "error": traceback.format_exc()}
    out["events"] = log.to_dicts()
    return out


def _kikaVersion() -> str:
    try:
        from kika import __version__
    except ImportError:  # pragma: no cover
        return ""
    return str(__version__)


def _recordsItsEnd(run):
    """Record how *run* ended (error or stop) and write its log and report.

    A run that raises still leaves ``run.log.jsonl`` and ``report.html`` in its
    output folder, so a failed run explains itself. Nothing is recorded for a
    call refused before its ``started`` event: that is a caller error.
    """
    import functools

    @functools.wraps(run)
    def wrapper(*args, **kwargs):
        from kika.sampling.run_log import RunCancelled, RunLog

        log = kwargs.get("runLog")
        if log is None:
            log = RunLog(logger=kwargs.pop("logger", None),
                         label=kwargs.get("labelPrefix", "realization"))
            kwargs["runLog"] = log
        try:
            return run(*args, **kwargs)
        except BaseException as failure:
            if not log.of("started"):
                raise
            if isinstance(failure, (RunCancelled, KeyboardInterrupt)):
                done = len({e.sample for e in log.of("emitted")})
                log.event("cancelled", str(failure) or "stopped on request",
                          stage=log.stage, samplesWritten=done)
            elif not (log.events and log.events[-1].kind == "error"):
                log.error(f"{type(failure).__name__}: {failure}",
                          stage=log.stage or "read", exception=type(failure).__name__)
            outputDir = kwargs.get("outputDir")
            if outputDir is not None:
                try:
                    log.write(outputDir)
                except Exception:  # pragma: no cover - the original failure matters more
                    pass
            raise
    return wrapper


@_recordsItsEnd
def perturbFromModel(source, request, nSamples: int = 1, *, seed: int = 0,
                     independentNuclides: bool = False, outputDir=None, formats: Sequence[str] = ("endf-delta",),
                     grouping: str = "mf", space: str = "log",
                     labelPrefix: str = "realization",
                     decompositionMethod: str = "svd",
                     samplingMethod: str = "sobol",
                     psdMethod: str = "none",
                     conditioningPlan=None, mat: Optional[int] = None,
                     nullTol: Optional[float] = None,
                     dryRun: bool = False,
                     writeFactors: bool = True,
                     writeSets: bool = False,
                     ace: Optional[AceOptions] = None,
                     hdf5: Optional[HDF5Options] = None,
                     g4ndl: Optional[G4NDLOptions] = None,
                     nWorkers: int = 1,
                     covarianceSource=None,
                     onMissing: str = "raise",
                     maxOutgoingPoints: Optional[int] = None,
                     crossSectionSums: bool = True,
                     sumBlocks: str = "undecomposed",
                     sumPartials: Optional[Mapping[int, Optional[Sequence[int]]]] = None,
                     resonanceRegion: str = "reconstructed",
                     reconstructionTolerance: float = 0.001,
                     reconstructionEngine: str = "kika",
                     njoyExe=None, reconstructionProgram=None,
                     runLog=None, logger=None) -> RunResult:
    """Draw *nSamples* realisations of *request* and write each one out.

    The run reads *source* once and assembles the covariance blocks the request
    names. It conditions the blocks (see *conditioningPlan*), draws every block
    in one pass, and puts each realisation on the model nodes it belongs to. For
    MF31 (multiplicities), MF33 (cross sections) and MF34 (Legendre coefficients
    of the angular distribution, where order 0 is the magnitude and lands on the
    cross section) a drawn relative factor multiplies the evaluated value on its
    incident-energy bin (energies in eV). MF35 (fission-spectrum bands) is
    absolute: its deltas are added to the group probabilities. Each realisation is
    then written in every emitter of *formats*.

    A run with an *outputDir* writes this layout (``NNNN`` is the sample number
    from 0, four digits; ``<stem>`` is the file stem of the source, or
    ``perturbed`` for a parsed object)::

        <outputDir>/NNNN/<stem>_NNNN.endf          endf-delta
        <outputDir>/NNNN/<stem>_NNNN.tape.endf     endf-tape
        <outputDir>/NNNN/<stem>_NNNN.gnds.xml      gnds
        <outputDir>/NNNN/ace/  and  NNNN/njoy/     ace
        <outputDir>/NNNN/njoy-input/               ace through NJOY, after a
                                                   reconstruction (its inputs)
        <outputDir>/NNNN/hdf5/<nuclide>.h5         hdf5
        <outputDir>/NNNN/cross_sections.xml        hdf5 with a base library
        <outputDir>/NNNN/g4ndl/                    g4ndl (the nuclide's files)
        <outputDir>/NNNN/perturbation.json         with writeSets
        <outputDir>/factors.parquet                with writeFactors
        <outputDir>/conditioning_plan.json         unless conditioningPlan=False
        <outputDir>/run.log.jsonl, report.html, run_metadata.json

    The run does not empty *outputDir*: it creates it when missing, overwrites the
    files above that already exist and leaves every other file where it is. A
    dry run and a run without *outputDir* write no sample folders.
    ``report.html`` is the run's own account, built from the log: what was read,
    asked for, repaired, drawn and written, with every warning and error.

    What goes wrong is refused or recorded, depending on where. *formats*, *ace*,
    *hdf5*, *g4ndl*, *nWorkers*, *space*, *onMissing*, *resonanceRegion* and
    *reconstructionEngine* are checked first: a bad one raises before the log
    starts, and leaves no log. Every other failure is after the ``started`` event
    (*sumBlocks*, *grouping*, *decompositionMethod*, *samplingMethod*,
    *psdMethod* and *conditioningPlan* are checked there): it is recorded as an error event, ``run.log.jsonl`` and
    ``report.html`` are written to *outputDir* (the metadata is not), and the
    exception is raised again.
    These are recorded and do not raise: a quantity skipped under
    ``onMissing="skip"``, an ACE run that fails (an error event, and the run goes
    on to the next sample and temperature; see :meth:`RunResult.aceFailures`), a
    fall back from NJOY to kika, and every fact in ``RunResult.notes``.
    A perturbed angular distribution with f(mu) < 0 anywhere in [-1, 1] is
    moved to the nearest non-negative one through its perturbed orders
    (:func:`~kika.sampling.mf4_positivity.project_mf4_to_positive`, or
    :func:`~kika.sampling.mf4_positivity.repair_tabulated_positivity` for a
    table), and the run says so in a warning.

    Parameters
    ----------
    source
        A path to an ENDF tape, a path to a GNDS ``reactionSuite`` whose
        covariance sibling sits beside it, or an already parsed ENDF object.
        ``endf-delta``, the resonance reconstruction and ``nWorkers`` above 1 need
        a path to a tape, because they read or patch that file. A GNDS source is
        written to ``endf-tape`` and to an NJOY ``ace`` through the ENDF
        bookkeeping derived from the model, unless it has resolved or unresolved
        resonance parameters that were not decoded from an ENDF tape: those are
        not written to MF2, and a tape whose MF3 there is only the background
        would result, so the run refuses (when files are written).
    request
        What to perturb, in either of two spellings, which may be mixed in one
        request (``joint_blocks.normaliseRequest`` resolves them). By covariance
        file: ``{33: None, 34: [2]}`` for "every cross section the file states,
        and MT2's angular distribution", ``{35: None}`` for every band of the
        fission spectrum, ``{35: {"index": [0, 1]}}`` for the two lowest. By
        quantity (``"multiplicity"``, ``"crossSection"``,
        ``"angularDistribution"``, ``"energyDistribution"``), naming reactions by
        MT or by label: ``{"crossSection": None, "angularDistribution":
        {"reaction": "MT2", "order": [1, 2, 3]}}``. Naming one quantity twice is
        refused. An absolute MF31 or MF33 section of the request is made relative
        first, by dividing by the central value averaged over each bin; a bin where
        that value is below the inert floor gets zero relative covariance. An
        absolute MF34 section is not converted: it is left out, with a warning.
    nSamples, seed
        The number of realisations and the base seed. With ``samplingMethod="sobol"``
        one sequence seeded with *seed* serves every block, each block taking its
        own columns of it. With the other two methods, block *i* is seeded with
        ``seed + i * 1009``.
    independentNuclides
        ``True`` when the samples of several nuclides are to be used together, sample
        *i* of one with sample *i* of the others. Each call then draws from *seed* and
        its nuclide, so nuclides do not move together and the result does not depend
        on the order of the calls. With ``False`` (default), the same seed gives
        nuclides whose samples are correlated; with ``samplingMethod="sobol"`` so do
        different seeds. It changes the samples that a seed gives.
    outputDir
        The run directory, created when missing (see the layout above). ``None``
        (default) writes nothing: the realisations are applied and checked, and
        ``samples`` is filled without files.
    formats
        The emitters to write, any of ``"endf-delta"``, ``"endf-tape"``,
        ``"gnds"``, ``"ace"``, ``"hdf5"`` and ``"g4ndl"`` (the strings of
        ``EMITTERS``); an
        unknown name is refused. ``"endf-delta"`` (the default) re-encodes only the
        sections the realisation changed and patches them into the source tape;
        every other section is copied byte for byte, and the MF1/MT451 directory
        is rebuilt. It needs a tape path, and a GNDS source is refused (when files
        are written). ``"endf-tape"`` writes the whole tape from the model, which
        can hold less than the source tape. ``"gnds"`` writes a ``reactionSuite``
        that carries the evaluated form and the realisation, each under its own
        label; the covariance is not rewritten. ``"ace"`` needs *ace*,
        ``"hdf5"`` needs *hdf5* and ``"g4ndl"`` needs *g4ndl*. ACE through NJOY feeds NJOY the ``endf-delta`` if
        that emitter ran, else the ``endf-tape``; when neither was asked for, it
        writes ``endf-delta`` for a tape source and ``endf-tape`` for a GNDS one.
        Nothing is written without an *outputDir* or in a dry run, but the names and
        options are still checked.
    grouping
        How the requested components are split into blocks that are drawn
        independently. ``"mf"`` (default) draws one block per MF, merging two MFs
        only where a section states a covariance across them; MF35 gives one
        block per band either way. ``"stated"`` makes a block of every set of
        components that the file connects by a stated covariance, so MT4 and MT16
        with no cross block between them are drawn independently. The two give
        the same distribution and different realisations for the same seed.
        Anything else is refused.
    space
        ``"log"`` (the default) or ``"linear"``, for the whole run; ``"linear"`` is
        refused for MF31 and MF33, whose factors must stay positive. Or a **mapping
        stating it per quantity**, keyed by MF number or by the model's
        vocabulary::

            space={33: "log", 34: "linear"}
            space={"crossSection": "log", "angularDistribution": "linear"}

        A quantity the mapping does not name is drawn in log space. With
        ``"log"`` the factor is ``f = exp(y - d/2)``, with ``y`` normal of
        covariance ``log1p(Σ)`` (Σ the relative covariance) and ``d`` the diagonal
        of that matrix, so ``E[f] = 1`` and ``Cov(f) = Σ``. With ``"linear"`` the
        factor is ``f = 1 + y`` with ``y`` normal of covariance Σ. A block that
        holds rows of two quantities is drawn once, each row in its own quantity's
        space.

        The distinction is physical and not a preference. A cross section is a
        positive magnitude, so a log draw is what keeps its factor positive. A
        Legendre coefficient is signed, so an evaluation that states one near
        zero states an uncertainty straddling zero, which a log draw cannot
        represent and a linear one can.

        **It does not reach MF35** either way: a band's covariance is absolute
        and its rows sum to zero, so those blocks are drawn linearly as absolute
        deltas whatever this says. Each delta is clipped to 5 stated standard
        deviations of its own group.
    labelPrefix
        The prefix of the sample labels (``<labelPrefix>-NNNN``, the label under
        which each realisation is held in the model while it is written) and the
        label of the run log.
    decompositionMethod, samplingMethod
        How each block is decomposed and sampled. *decompositionMethod* is
        ``"svd"`` or ``"eigen"`` (any case; ``"cholesky"`` is refused).
        *samplingMethod* is ``"sobol"`` (scrambled), ``"lhs"`` or ``"random"``
        (any case). Other strings are refused when the draw starts.
    psdMethod
        The repair the draw itself may make to a matrix before it is
        decomposed: ``"none"`` (default), ``"auto"``, ``"higham"``, ``"clip"`` or
        ``"clip_rescale"``. The default is ``"none"`` because the repairs a matrix
        needs are decided before the draw (*conditioningPlan*) and recorded, so
        that the run can say which projection it used.
    conditioningPlan
        ``None`` (default): inspect the assembled blocks and apply the
        pre-flight's recommendation: a ``clip`` step for each block whose
        definiteness is distorted and a ``none`` step for the others. In a block of
        cross sections or nu-bar, a relative covariance of -1 or below, which no pair
        of positive factors has, first takes the lowest value its two uncertainties
        allow (``bounded_log``), with a warning in the log; the plan is written to the run directory
        as ``conditioning_plan.json`` as if a human had handed it in. When the
        pre-flight refuses a block no repair can make drawable, the run raises
        ``ValueError`` naming the entries that stop it, and still writes the
        recommended plan for the other blocks, with the refusal in its notes.
        ``False``: touch nothing and draw the blocks as stated; no plan is
        written. A :class:`~kika.cov.conditioning.ConditioningPlan`, a dict of one
        (:meth:`~kika.cov.conditioning.ConditioningPlan.to_dict`) or the path of
        its JSON, such as the ``conditioning_plan.json`` of an earlier run: apply
        exactly that. With either, a log-space block with a relative covariance of -1 or below is
        drawn only if the plan settles it (``bounded_log``, ``zero_rows``,
        ``zero_regions`` or ``mask_inert``) ahead of any projection.
        The mode taken is on ``RunResult.conditioningMode``.
        Anything else raises ``TypeError``, after the covariance blocks are
        assembled.
    mat
        The material number that the ``endf-tape`` records are stamped with.
        ``None`` takes the MAT of the source tape; a GNDS source has none, so the
        standard assignment for the target, from the library's own MAT table, is
        used and the log says so. ``endf-delta`` keeps the source tape's records
        and ignores it.
    nullTol
        Directions of a block whose singular value is at or below
        ``nullTol`` times the largest are left out of the draw. ``None`` retains
        every direction (a null one then carries a vanishing amplitude) for the
        relative blocks (MF31, MF33, MF34). **MF35 bands are the exception:**
        ``None`` there means 1e-10, which keeps decomposition residue off groups
        that hold a negligible part of the spectrum. A number given here applies
        to every block.
    dryRun
        Do everything but write the samples: read, assemble, inspect, condition,
        draw, put every realisation on the model and check it, and record it
        all in the log. With an *outputDir* the run-level files still go out
        (the log, the report, the metadata, the plan and the factors table), so
        that a dry run does what a full run will do, minus the files that take
        the time.
    writeFactors
        Write every realisation's drawn values to **one** ``factors.parquet`` (one
        row per sample, component and bin: a factor, or a delta for MF35), its
        index in the file's metadata. On by default; needs an *outputDir*.
    writeSets
        Also write each realisation's ``PerturbationSet`` as
        ``NNNN/perturbation.json``, when files are written. Off by default, since
        the factors table holds the same values.
    ace
        An :class:`AceOptions`, required when ``"ace"`` is among *formats*:
        validated before anything is drawn, dry run included. With
        ``engine="njoy"`` and no NJOY executable (``AceOptions.njoyExe`` is
        ``None`` or not a file) the ACE of every sample is made by kika instead
        (``engine="kika"``), and a warning says so. Without ``"ace"`` in
        *formats* only its ``njoyExe`` is read.
    hdf5
        An :class:`HDF5Options`, required when ``"hdf5"`` is among *formats*:
        validated before anything is drawn, dry run included. It is ignored
        otherwise.
    g4ndl
        A :class:`G4NDLOptions`, required when ``"g4ndl"`` is among *formats*:
        validated before anything is drawn, dry run included. It is ignored
        otherwise.
    nWorkers
        Worker processes for the per-sample stage (apply, emit, NJOY). ``1``
        (the default) does everything in this process; a smaller number is
        refused. Above 1, the read, the pre-flight and the **draw still happen
        once, here**, so the factors table is the same whatever the count; the
        samples are then handed to a ``multiprocessing.Pool`` whose workers each
        re-read the source tape once and write whole samples, and their log
        events come back into the run's log in sample order. This needs a path as
        *source*: a parsed object is refused when the run goes parallel (more than
        one sample, an *outputDir*, no dry run). Otherwise *nWorkers* is ignored,
        with a note. With ``"ace"`` among the formats, one NJOY run per worker is
        what fills them.
    covarianceSource
        A second file to take the covariance from, leaving the model to
        come from *source*. ``None`` (the default) is the normal case: an
        evaluation states its own covariance.

        A COVFIL, COVERX or BOXER matrix gives the covariance of the cross
        sections, with one factor per group of that matrix, and the evaluation
        gives the others. It is how the samples have the same groups as the
        matrix and the sensitivities of a sandwich-formula calculation. The
        nuclide has to be in the matrix. With *conditioningPlan* ``None`` the
        variances that group averaging inflates are first brought back and the
        deviations limited to 300 %, as in
        :func:`~kika.sampling.processed_perturbation.perturbProcessed`.
        Above the last group nothing is perturbed.

        An ENDF tape gives every covariance. Use it only when the
        uncertainty you have lives in a different file from the evaluation you
        want to perturb. The run records a warning, because nothing in either
        file says the two belong together. A missing file is refused, and so is a
        covariance for a different nuclide; that comparison is not made when
        *source* is a GNDS file, which carries no ZA to compare with. The MF33
        sum statements (see *crossSectionSums*) are read from this tape, when
        *crossSectionSums* is on and the model has sums.
    onMissing
        What to do when the request names a quantity this evaluation does not
        state. ``"raise"`` (the default) refuses a selection that matches
        nothing, and a cross-section covariance (MF33) asked for by MT that the
        evaluation does not state. This is right for a request written against a
        known file: asking for something that is not there is a mistake. Some MTs
        of an MF other than 33 that are asked for beside others that are stated
        are not refused in either mode: they are left out and recorded as a
        warning, a note and an entry in ``run_metadata.json``. The same mode
        governs an absolute MF31 or MF33 section whose central value is not
        found, and a reaction that a ``covarianceSource`` states and the
        evaluation does not.

        ``"skip"`` drops those selections and perturbs the rest. It is for a
        request written against **many** files ("cross sections and angular
        distributions", over a directory where only some evaluations state
        MF34). It is never quiet: every dropped selection is a warning in the
        log, a line in ``RunResult.notes`` and an entry in ``run_metadata.json``.
        A request where *nothing* matches still raises, because that is a run
        with no perturbation in it. Any other string is refused.
    maxOutgoingPoints
        MF35 only: the most points one perturbed outgoing table may hold.
        ``None`` (default) for no cap. When it bites, the smallest factor steps
        are dropped first (their factors are not written), and the run records
        how many as a warning.
    crossSectionSums
        Hold MF3's sum rules on every realisation (the default): a partial with
        its own block is perturbed by it, and every sum with a moved partial is
        re-derived as ``S + sum (p' - p)`` over the partials under it, so the
        sum moves by exactly what its parts moved. A sum's own block is never
        applied to the sum; what it does instead is *sumBlocks*. ``False`` scales
        each named MT by its own block and nothing else, and the run notes the
        sums it left stating a total that is not the sum of its parts.

        MF33 can state a section's covariance through other sections (NC-type,
        LTY=0). Such a statement adds no matrix of its own: next to an ordinary
        matrix, only the matrix is drawn. With the sum rules on and an ENDF
        source, the run reads three kinds of statement. A sum whose coefficients
        are all +1 is a derived sum: it is re-derived from its partials, and
        asking for it asks for the sections that decompose it. A partial stated as
        a total minus the others, over the energy range the section gives, is
        moved by the total's move minus the others', so that the total,
        re-derived, is the total's. A lumped reaction (MT851 to MT870) moves its
        members by its block. A request that names such a partial, or a member of
        a lump, is served through the section that carries the covariance, and a
        note says so. A statement that fits none of these is not applied, and a
        warning names it.
    sumBlocks
        What a summed cross section's own covariance block does, with
        *crossSectionSums* on (it does nothing otherwise; any other string than
        the three below is refused). ``"undecomposed"`` (the default): where
        nothing under the sum carries a covariance of its own, the sum's block
        moves all its partials by the same factor; where the file decomposes it,
        the block is discarded and the partials without a covariance stay as
        evaluated. ``"fill"`` also carries the block to those (an assumption the
        file does not make, named in every realisation's notes). ``"never"`` uses
        no sum's block at all: a sum under which no section carries a covariance
        is then refused if the request names it and ``onMissing="raise"``, and
        dropped with a warning otherwise. Whatever the mode, a request naming a sum the
        file decomposes is a request for the sections that decompose it, which the
        run adds.
    sumPartials
        Which partials a sum's covariance moves, when it is to be another choice than that
        of *sumBlocks*: ``{4: None}`` moves every level of MT4 by the covariance of MT4, in
        place of the covariances the levels have, and ``{4: [51, 52]}`` moves those two by
        it. The other partials keep their own covariance, if the request reaches it, and
        stay as evaluated otherwise. All the partials named for one sum take the same
        factor. The file does not say how the uncertainty of a sum is shared among its
        partials, so this is an assumption of the caller, and the run notes it. The sum is
        added to the request and the partials are taken out of it; a lumped reaction
        (MT851 to MT870) is accepted as a sum of its members. It needs *crossSectionSums*
        and is refused with ``sumBlocks="never"``. A sum without a covariance, or a partial
        that is not its own, is refused, or left out with a warning with
        ``onMissing="skip"``.
    resonanceRegion
        ``"reconstructed"`` (the default): on an ENDF tape with LRP=1 whose MF2
        states a resolved or unresolved range, MF3 there is only a background
        that the resonance cross section is added to, and a factor on it would
        perturb almost nothing. The region is then reconstructed once, at 0 K, by
        *reconstructionEngine*, the model is decoded from the tape with that MF3
        and LRP=2, and the ENDF outputs carry the reconstructed MF3 (MF2 is kept).
        An ACE made with NJOY is made from the perturbed PENDF. This applies only
        when the request moves cross sections: MF33, or MF34 with order 0 named
        or with no orders named (that is checked before the L=0 order is dropped
        from the latter), and then needs a path as *source* (a parsed object is
        refused). NJOY is looked for
        in *njoyExe*, else ``AceOptions.njoyExe``, else ``$NJOY_EXECUTABLE``, else
        ``njoy`` on PATH. ``"evaluated"`` perturbs MF3 as the tape states it,
        background and all, and says so in a warning; it exists for tapes that
        cannot be reconstructed, such as ones sliced to a few sections. Any other
        string is refused. A GNDS source with resolved or unresolved regions is
        treated the same way, through the ENDF tape written from it; one whose
        resonances cannot be written to MF2 is refused in ``"reconstructed"``
        mode. Nothing is reconstructed for a source without such a range, or for
        a request that moves no cross section.
    reconstructionTolerance
        The fractional tolerance of the 0 K reconstruction; 0.001 by default.
    reconstructionEngine
        Who rebuilds σ(E) at 0 K wherever the run needs it (the resonance
        region, and absolute MF33 sections made relative): ``"kika"`` (the
        default), ``"njoy"``, ``"fudge"`` or ``"frendy"``. A program that is missing
        or fails is replaced by kika for the whole run, with a warning. It is not who
        writes the ACE, which is ``AceOptions.engine``. A failed NJOY ACE run does not fall
        back to kika: it is recorded for that sample and temperature.
    njoyExe
        The NJOY executable for the reconstruction, used when
        ``reconstructionEngine="njoy"``. ``None``: ``AceOptions.njoyExe`` when
        *ace* is given, else the lookup in *resonanceRegion*. It does not choose
        the executable of the ACE runs, which is ``AceOptions.njoyExe``.
    reconstructionProgram
        The FUDGE or FRENDY of the reconstruction: a ``FudgeInstall`` or
        ``FrendyInstall``, or what ``kika.fudge.find_fudge`` takes (a Python that has
        FUDGE) or ``kika.frendy.find_frendy`` (its program). ``None``: FUDGE in the
        Python that runs kika, or FRENDY on PATH. Not read with the other engines.
    runLog, logger
        A ``RunLog`` to record into, or ``None`` to make one. *logger* is a
        ``logging.Logger`` (or anything with ``info``, ``warning`` and ``error``)
        to forward every event to as a line; it is used only when *runLog* is
        ``None``. A ``RunCancelled`` raised while the run records an event (or a
        ``KeyboardInterrupt``) ends the run: the log gets a ``cancelled`` event
        (not an error), its files are written, and the exception is raised again.

    Returns
    -------
    RunResult
        With one entry per sample carrying its label, its ``PerturbationSet``,
        the files written and the applier's diagnostics; the run's ``RunLog``;
        and the pre-flight report when the run made one. ``files`` holds the
        run-level files.

    Raises
    ------
    ValueError
        If *formats* names an unknown emitter, or lacks the *ace*, *hdf5* or
        *g4ndl* options it needs, or those options fail their ``validate``;
        ``"g4ndl"`` is asked for a request whose draw does not reach MT2, or with ``resonanceRegion="evaluated"`` on a tape that
        states a resonance region; *nWorkers* is
        below 1; *space* is ``"linear"`` for MF31 or MF33; *space*, *onMissing*,
        *resonanceRegion*, *reconstructionEngine*,
        *sumBlocks*, *decompositionMethod*, *samplingMethod*
        or *psdMethod* is not one of its allowed values; the request names a
        quantity twice, has a key that is neither an MF number nor a quantity, or
        matches nothing the evaluation states; the source is neither an ENDF
        tape nor a GNDS ``reactionSuite``, or the GNDS file has no covariance
        sibling; ``endf-delta`` is asked for a GNDS source, or a GNDS source whose
        resonances cannot be derived to MF2 for ``endf-tape`` or an NJOY ``ace``
        (both only when files are written); a path is needed and *source*
        is a parsed object (``endf-delta``, the resonance reconstruction,
        ``nWorkers`` above 1 in a run that goes parallel);
        *covarianceSource* is missing or is another nuclide's; the pre-flight
        finds blocks that cannot be sampled and no automatic repair applies; a
        block drawn in log space states a relative covariance of -1 or below,
        whatever *conditioningPlan* is (unless it masks those rows); a
        *conditioningPlan* repairs a fission-spectrum band with a remedy other
        than ``"none"`` or ``"clip"``, or its file is not a plan's JSON; an ACE temperature has no extension and
        is not within 1 K of one that has an ACE suffix; or an absolute section
        has no central value under ``onMissing="raise"``.
    TypeError
        If *conditioningPlan* is not ``None``, ``False``, a ``ConditioningPlan``,
        a dict or a path.
    FileNotFoundError
        If *conditioningPlan* is a path that does not exist.
    RuntimeError
        If a sample fails in a worker process (the message carries the worker's
        traceback), or patching a section into an ``endf-delta`` tape fails.
    """
    from kika.sampling.joint_blocks import normaliseRequest
    from kika.sampling.perturbation_set import writeFactorsTable
    from kika.sampling.run_log import RunLog

    unknown = [fmt for fmt in formats if fmt not in EMITTERS]
    if unknown:
        raise ValueError(f"unknown emitter(s) {unknown}; known: {list(EMITTERS)}")
    aceFallback = None
    if "ace" in formats:
        if ace is None:
            raise ValueError(
                "formats includes 'ace' and no AceOptions were given: NJOY, "
                "the temperatures and the library have to be named")
        if ace.engine == "njoy" and not (ace.njoyExe and Path(ace.njoyExe).is_file()):
            aceFallback = ace.njoyExe or "no NJOY_EXECUTABLE and no njoy on PATH"
            ace = dataclasses.replace(ace, engine="kika")
        ace.validate()
    if "hdf5" in formats:
        if hdf5 is None:
            raise ValueError("formats includes 'hdf5' and no HDF5Options were given: the "
                             "temperatures have to be named")
        hdf5.validate()
    if "g4ndl" in formats:
        if g4ndl is None:
            raise ValueError("formats includes 'g4ndl' and no G4NDLOptions were given: the "
                             "base library has to be named")
        g4ndl.validate()
    nWorkers = int(nWorkers)
    if nWorkers < 1:
        raise ValueError(f"nWorkers must be at least 1, got {nWorkers}")
    # Checked before the tape is read: a misspelled space is a typo in a
    # keyword, and finding out after a 30-second parse helps nobody.
    resolveSpaces((), {}, space)
    if onMissing not in ("raise", "skip"):
        raise ValueError(
            f"onMissing must be 'raise' or 'skip', got {onMissing!r}")
    if resonanceRegion not in RESONANCE_REGION_MODES:
        raise ValueError(f"resonanceRegion must be one of {RESONANCE_REGION_MODES}, "
                         f"got {resonanceRegion!r}")
    from kika.sampling.resonance_region import RECONSTRUCTION_ENGINES

    if reconstructionEngine not in RECONSTRUCTION_ENGINES:
        raise ValueError(f"reconstructionEngine must be one of {RECONSTRUCTION_ENGINES}, "
                         f"got {reconstructionEngine!r}")

    log = runLog if runLog is not None else RunLog(logger=logger, label=labelPrefix)
    log.event("started", f"perturbFromModel: {nSamples} sample(s), seed {seed}",
              nSamples=nSamples, seed=seed, independentNuclides=bool(independentNuclides),
              space=space, grouping=grouping,
              decompositionMethod=decompositionMethod,
              samplingMethod=samplingMethod, psdMethod=psdMethod,
              dryRun=dryRun, formats=list(formats), nWorkers=nWorkers,
              crossSectionSums=crossSectionSums, sumBlocks=sumBlocks,
              sumPartials=({str(total): None if mts is None else [int(mt) for mt in mts]
                            for total, mts in sumPartials.items()} if sumPartials else None),
              resonanceRegion=resonanceRegion,
              reconstructionTolerance=reconstructionTolerance,
              reconstructionEngine=reconstructionEngine,
              source=str(source) if isinstance(source, (str, Path)) else "<parsed>",
              covarianceSource=(str(covarianceSource)
                                if covarianceSource is not None else None),
              outputDir=str(outputDir) if outputDir is not None else None,
              ace=ace.to_dict() if ace is not None else None,
              kikaVersion=_kikaVersion())

    if aceFallback is not None:
        log.warning(f"NJOY not found ({aceFallback}): ACE is written by kika, for "
                    f"every sample", subject="ace", code="njoy_fallback")
    pendfSource = _PendfSource(reconstructionEngine,
                               njoyExe or (ace.njoyExe if ace is not None else None),
                               reconstructionTolerance, log, reconstructionProgram)
    suite, covariances, endfObj, sourcePath, sourceFormat, reports = \
        _readSource(source, log, covarianceSource, pendfSource)
    covReport, suiteReport = reports
    groupMatrix = covarianceSource is not None and _isGroupMatrix(covarianceSource)

    originalSourcePath = resonanceTape = sourcePath
    pendfPath = None
    resonanceRecord: Dict[str, Any] = {"mode": resonanceRegion, "reconstructed": False}
    resonanceNotes: List[str] = []

    if (sourceFormat == "gnds" and "endf-delta" in formats
            and outputDir is not None and not dryRun):
        raise ValueError(
            "endf-delta patches the ENDF tape it read, and a GNDS source has "
            "none. Ask for endf-tape, gnds or ace"
        )
    if sourceFormat == "gnds":
        needsTape = [f for f in formats if f == "endf-tape"
                     or (f == "ace" and ace is not None and ace.engine == "njoy")]
        if needsTape and not dryRun and outputDir is not None:
            why = _resonanceRefusal(suite, mat if mat is not None else _matOf(suite))
            if why is not None:
                raise ValueError(
                    f"{needsTape} need an ENDF tape written from the model, and "
                    f"this GNDS source's resonances cannot be written to MF2: {why}. "
                    f"Without them the tape's MF3 in the resonance region is only "
                    f"the background, so this source can be perturbed to 'gnds' only."
                )
        if mat is None:
            mat = _matOf(suite)
            if mat is not None and needsTape:
                log.note(f"MAT {mat} taken from the library's table for "
                         f"{getattr(suite, 'target', '?')}; the GNDS source states none",
                         mat=mat, code="mat_from_table")

    from kika.sampling.cross_section_sums import checkSumBlockMode

    checkSumBlockMode(sumBlocks)
    if sumPartials and (not crossSectionSums or sumBlocks == "never"):
        raise ValueError("sumPartials has a sum's covariance move its partials, which "
                         + ("crossSectionSums=False" if not crossSectionSums
                            else "sumBlocks='never'") + " rules out")
    original = request
    request = normaliseRequest(request, suite)
    if space == "linear":
        for mf in LOG_ONLY_MFS:
            if mf in request:
                _refuseLinear(mf)
    from kika.sampling.resonance_region import needsReconstruction, resonanceRanges

    from kika.sampling.joint_blocks import _asSelections

    # Only a request that moves a cross section needs it: MF33, or MF34's
    # L=0 magnitude. A spectrum- or nu-bar-only run leaves MF3 alone.
    movesCrossSections = any(
        sel.mf == 33 or (sel.mf == 34 and (sel.index is None or 0 in (
            sel.index if isinstance(sel.index, (list, tuple, set)) else [sel.index])))
        for sel in _asSelections(request)) or "g4ndl" in formats
    ranges = []
    if (movesCrossSections and sourceFormat == "endf" and endfObj is not None
            and needsReconstruction(endfObj)):
        ranges = resonanceRanges(endfObj)
    elif movesCrossSections and sourceFormat == "gnds":
        ranges = _modelResonanceRanges(suite)
    if ranges:
        span = (f"{min(r[1] for r in ranges):.4g}-{max(r[2] for r in ranges):.4g} eV")
        resonanceRecord["ranges"] = [list(r) for r in ranges]
        if resonanceRegion == "reconstructed":
            if sourcePath is None:
                raise ValueError(
                    "this tape states a resonance region (MF2, LRP=1), where MF3 "
                    "is only a background, and reconstructing it needs to "
                    "read the tape from a path. Pass the path rather than a "
                    "parsed object, or resonanceRegion='evaluated' to perturb "
                    "the background as stated")
            if sourceFormat == "gnds":
                resonanceTape, endfObj = _tapeOfGndsSource(
                    suite, sourcePath, mat if mat is not None else _matOf(suite), log)
            suite, endfObj, sourcePath, pendfPath = _reconstructResonanceRegion(
                resonanceTape, endfObj, pendfSource, reconstructionTolerance, log)
            resonanceRecord.update(reconstructed=True, pendf=str(pendfPath),
                                   base=str(sourcePath),
                                   tolerance=reconstructionTolerance,
                                   engine=pendfSource.used)
            resonanceNotes.append(
                f"the resonance region ({span}) was reconstructed by "
                f"{_ENGINE_NAME[pendfSource.used]} "
                f"at 0 K (tolerance {reconstructionTolerance:g}) and the "
                f"perturbation applied to the cross sections, not to MF3's "
                f"background: the ENDF outputs carry the reconstructed MF3 with "
                f"LRP=2 (MF2 kept for information and for the unresolved "
                f"self-shielding), and ACE is made from the perturbed PENDF")
        else:
            if "g4ndl" in formats:
                raise ValueError(
                    f"the g4ndl emitter writes the 0 K pointwise cross section, and this "
                    f"source states a resonance region ({span}) where MF3 is only a "
                    f"background. Use resonanceRegion='reconstructed'")
            note = (f"resonanceRegion='evaluated' on a tape with a resonance "
                    f"region ({span}): MF3 there is only the background the "
                    f"resonances are added to, so this realisation barely "
                    f"perturbs those energies")
            resonanceNotes.append(note)
            log.warning(note, subject="MF2", code="resonance_background_only")
    log.stage = "request"
    covariances, withoutQuantity = _collapseComponentForms(covariances, endfObj, sourcePath, pendfSource, log)
    expansionNotes: List[str] = []
    lumped, remainders, partials = {}, {}, {}
    if crossSectionSums:
        lumped, remainders = _sumStatements(suite, endfObj, covarianceSource, log)
        request, partials, partialNotes = _requestSumPartials(
            suite, covariances, request, sumPartials, onMissing, log, lumped)
        request, expansionNotes = _expandNamedSums(
            suite, covariances, request, log, lumped, remainders, partials)
        expansionNotes = partialNotes + expansionNotes
    from kika.sampling.joint_blocks import QUANTITY_OF_MF

    skipped: List[str] = list(expansionNotes)
    if onMissing == "raise":
        without = _leftOutSentences(withoutQuantity, request, named=True)
        if without:
            raise ValueError(". ".join(without) + ". Drop them from the request, or pass onMissing='skip' to perturb "
                             "the rest and record the omission")
    without = _leftOutSentences(withoutQuantity, request)
    for text in without:
        skipped.append(f"{text}; not perturbed")
        log.warning(skipped[-1], subject="covariance", code="no_central_value")
    if onMissing == "skip":
        from kika.sampling.joint_blocks import pruneRequest

        kept, dropped = pruneRequest(covariances, request)
        if not kept:
            if without:
                raise ValueError(f"nothing to perturb. {'. '.join(without)}")
            raise ValueError(
                f"none of the requested quantities is stated by this "
                f"evaluation, so there is nothing to perturb. Asked for: "
                f"{_describeRequestForPeople(request)}")
        for selection, reason in dropped:
            note = (f"{QUANTITY_OF_MF.get(selection.mf, f'MF{selection.mf}')} "
                    f"was asked for and is not stated by this evaluation, so it "
                    f"was not perturbed ({reason})")
            skipped.append(note)
            log.warning(note, subject=f"MF{selection.mf}")
        if dropped:
            request = {selection.mf: selection for selection in kept}
    from kika.sampling.joint_blocks import resolveMagnitudeOrder

    request, magnitudeNotes = resolveMagnitudeOrder(covariances, request)
    for note in magnitudeNotes:
        skipped.append(note)
        log.warning(note, subject="MF34")
    covariances, conversionNotes = _relativiseAbsoluteSections(
        covariances, request, endfObj, resonanceTape, grouping=grouping,
        onMissing=onMissing, pendfSource=pendfSource,
        skipped=skipped, log=log)
    from kika.sampling.joint_blocks import absoluteSectionsLeftOut

    leftOut = absoluteSectionsLeftOut(covariances, request)
    if leftOut:
        note = (f"{len(leftOut)} absolute covariance section(s) not drawn -- "
                f"the appliers multiply, and an absolute MF34 section is not "
                f"made relative: {', '.join(leftOut)}")
        skipped.append(note)
        log.warning(note, subject="absolute sections", sections=leftOut)
    log.event("request", _describeRequestForPeople(request),
              request={str(k): _jsonableRequest(v) for k, v in request.items()}
              if isinstance(request, Mapping) else str(request),
              asGiven=_jsonableRequest(original), onMissing=onMissing,
              skipped=list(skipped))

    with log.timed("assembled", "assembled the covariance blocks") as info:
        entries = collectEntries(covariances, request)
        missing = _missingReactions(request, entries)
        if onMissing == "raise" and missing.get(33):
            absent = missing[33]
            raise ValueError(
                f"MT{', MT'.join(str(mt) for mt in absent)}: asked for, and this "
                f"evaluation states no cross-section covariance for "
                f"{'it' if len(absent) == 1 else 'them'}. A covariance perturbs "
                f"only the cross section it was stated for, so no other block -- "
                f"a sum's included -- stands in. Drop "
                f"{'it' if len(absent) == 1 else 'them'} from the request, or "
                f"pass onMissing='skip' to perturb the rest and record the "
                f"omission")
        entries = _dropUnstatedReactions(suite, entries, onMissing, skipped, log,
                                         lumped)
        sumRecord: Dict[str, Any] = {"mode": sumBlocks}
        if crossSectionSums:
            entries, sumRecord, sumNotes = _screenSumBlocks(
                suite, request, entries, onMissing, sumBlocks, log,
                lumped, remainders, partials)
            skipped.extend(sumNotes)
        domains = componentDomains(covariances, request)
        blocks, index = assembleRequest(entries, grouping=grouping,
                                        domains=domains,
                                        frames=mf34_frames(covariances))
        description = describeRequest(entries, grouping=grouping)
        info["groups"] = len(blocks)
        info["description"] = description
    for note in _zeroVarianceNotes(blocks, index, remainders):
        skipped.append(note)
        log.warning(note, subject="covariance", code="zero_variance")
    if "g4ndl" in formats:
        note = _g4ndlScope(index, remainders)
        if note is not None:
            skipped.append(note)
            log.warning(note, subject="g4ndl", code="g4ndl_elastic_only")

    # A request may name reactions this evaluation does not state. Naming some
    # that exist and some that do not is the case that used to pass in silence:
    # `collectEntries` only refuses when a selection matches *nothing*, so a
    # request for MT2 and MT16 against a file with only MT2 perturbed one of
    # them and said so nowhere. What was asked for and not found is recorded
    # here, whatever `onMissing` says, because a partial match is not a failure
    # and is still something the ensemble's own metadata has to carry.
    for mf, absent in missing.items():
        absent = [mt for mt in absent if mt not in withoutQuantity.get(mf, {})]
        if not absent:
            continue
        note = (f"{QUANTITY_OF_MF.get(mf, f'MF{mf}')}: MT"
                f"{', MT'.join(str(mt) for mt in absent)} "
                f"{'was' if len(absent) == 1 else 'were'} asked for and "
                f"{'is' if len(absent) == 1 else 'are'} not stated by this "
                f"evaluation, so {'it' if len(absent) == 1 else 'they'} "
                f"{'was' if len(absent) == 1 else 'were'} not perturbed")
        skipped.append(note)
        log.warning(note, subject=f"MF{mf}", reactions=list(absent))
    labels = {block_key_text(key): _blockLabel(key, meta)
              for key, meta in index.items()}
    for key, meta in index.items():
        log.event("assembled", f"{meta['dimension']}x{meta['dimension']}, "
                  f"{len(meta['components'])} component(s), union={meta['union']}",
                  subject=labels[block_key_text(key)], block=block_key_text(key),
                  dimension=meta["dimension"],
                  stride=meta["stride"], union=meta["union"],
                  quantities=list(meta["quantities"]),
                  components=[c.describe() for c in meta["components"]])

    from kika.sampling.section_checks import relevantFindings, sectionFindings

    layer1 = relevantFindings(sectionFindings(covariances), index)
    statedBlocks = {key: matrix for key, matrix in blocks}
    # A relative block drawn in log space is conditioned and decomposed as
    # log1p(Σ), the covariance of ln f -- the matrix the draw actually samples,
    # and the space the format pipeline conditions in (multigroup_draw).
    factorBlocks, _deltaBlocks = _splitBySemantics(blocks, index)
    logKeys = {key for key, wanted in resolveSpaces(factorBlocks, index, space).items()
               if wanted in ("log", "mixed")}
    blocks = [(key, toDrawSpace(matrix, index[key], space) if key in logKeys
               else matrix) for key, matrix in blocks]
    logStated = {key: statedBlocks[key] for key in logKeys}
    groupKeys = [key for key, meta in index.items() if groupMatrix
                 and all(c.mf == 33 for c in meta["components"])]
    groupSteps, groupRecords = [], []
    if conditioningPlan is None:
        from kika.sampling.processed_perturbation import _groupRepairs

        for key in groupKeys:
            starts = _crossSectionStarts(
                suite, {c.mt for c in index[key]["components"]},
                background=bool(ranges) and not resonanceRecord["reconstructed"])
            repaired, records, steps = _groupRepairs(
                key, logStated[key], index, starts, 3.0, log, labels)
            blocks = [(k, repaired if k == key else m) for k, m in blocks]
            logStated[key] = np.expm1(repaired)
            groupSteps += steps
            groupRecords += records
    blocks, plan, report, conditioningApplied, conditioningMode, attribution = _condition(
        blocks, index, conditioningPlan, log, labels, layer1,
        stated=logStated, outputDir=outputDir)
    if groupSteps:
        plan = dataclasses.replace(plan, steps=tuple(groupSteps) + tuple(plan.steps))
        conditioningApplied = tuple(groupRecords) + tuple(conditioningApplied)

    with log.timed("drawn", f"drew {nSamples} sample(s) of {len(blocks)} block(s)"):
        samples, drawDiagnostics = _drawEverything(
            blocks, index, nSamples, seed=seed, space=space,
            decompositionMethod=decompositionMethod,
            samplingMethod=samplingMethod, psdMethod=psdMethod, nullTol=nullTol,
            logger=None, statedBlocks=_sumRuleReference(statedBlocks, index, plan),
            inDrawSpace=True,
            stream=_nuclideStream(suite, endfObj) if independentNuclides else None,
            # One matrix comes in several formats, rounded differently in each.
            stable=groupMatrix)
        _pinRemovedRows(samples, index, plan)
        for key, matrix in blocks:
            if key in groupKeys:
                # A group with no variance comes out of the decomposition with rounding in it.
                samples[key][:, np.diag(matrix) == 0.0] = 1.0
        _refuseNonPositiveFactors(samples, index)
    for key, diag in drawDiagnostics.items():
        log.event("drawn", f"rank {diag['rank']} of {diag['n']}, "
                  f"{diag['n_null']} null direction(s)",
                  subject=labels[block_key_text(key)], block=block_key_text(key),
                  **{k: v for k, v in diag.items()
                     if isinstance(v, (int, float, str, bool))})

    outputDir = Path(outputDir) if outputDir is not None else None
    if outputDir is not None:
        outputDir.mkdir(parents=True, exist_ok=True)

    result = RunResult(label=labelPrefix, outputDir=outputDir, index=index,
                       grouping=grouping, description=description,
                       diagnostics=drawDiagnostics,
                       conditioningPlan=plan,
                       conditioning=tuple(conditioningApplied),
                       conditioningMode=conditioningMode,
                       report=report, log=log, dryRun=dryRun,
                       sectionFindings=layer1, attribution=attribution,
                       request=request, sourceFormat=sourceFormat,
                       aceOptions=ace if "ace" in formats else None,
                       # A skipped quantity is true of every sample and stated
                       # by no output file, which is exactly what notes are for.
                       notes=list(resonanceNotes) + list(conversionNotes)
                       + list(skipped))
    orphanNote = _orphanPhotonNote(suite, index)
    if orphanNote is not None:
        result.notes.append(orphanNote)
        log.note(orphanNote)
    if _perturbsASpectrum(index):
        result.notes.append(MF35_UNCHANGED_NOTE)
        log.note(MF35_UNCHANGED_NOTE)
        result.spectrumMoments = _statedSpectrumMoments(
            suite, index, statedBlocks, samples, log, result.notes)

    stem = (originalSourcePath.stem if originalSourcePath is not None
            else "perturbed")
    if stem.endswith(".gnds"):
        stem = stem[:-5]
    emitTapes = outputDir is not None and not dryRun
    hdf5Pieces = (_hdf5Pieces(hdf5, suite, originalSourcePath or sourcePath, log)
                  if ("hdf5" in formats and emitTapes) else None)
    acePieces = (_hdf5Pieces(ace, suite, originalSourcePath or sourcePath, log, hdf5Pieces)
                 if ("ace" in formats and emitTapes and ace.engine == "kika") else None)
    context = _SampleContext(
        sourcePath=sourcePath, sourceFormat=sourceFormat, index=index,
        labelPrefix=labelPrefix, seed=seed, space=space, grouping=grouping,
        formats=tuple(formats), outputDir=outputDir, stem=stem, mat=mat,
        ace=ace if "ace" in formats else None, writeSets=writeSets,
        emitTapes=emitTapes, maxOutgoingPoints=maxOutgoingPoints,
        crossSectionSums=crossSectionSums, sumBlocks=sumBlocks,
        lumped=lumped, remainders=remainders, sumPartials=partials,
        originalSourcePath=originalSourcePath, pendfPath=pendfPath, resonanceTape=resonanceTape,
        hdf5=hdf5 if "hdf5" in formats else None,
        g4ndl=g4ndl if "g4ndl" in formats else None,
        hdf5Pieces=hdf5Pieces, acePieces=acePieces)

    parallel = nWorkers > 1 and nSamples > 1 and emitTapes
    if nWorkers > 1 and not parallel:
        log.note(f"nWorkers={nWorkers} not used: "
                 + ("a dry run writes no tapes, so there is nothing worth a "
                    "process" if not emitTapes else "one sample is one process"),
                 nWorkers=nWorkers, code="workers")
    if parallel:
        if sourcePath is None:
            raise ValueError(
                "nWorkers > 1 needs a path as source: each worker process "
                "re-reads the tape itself, and a parsed object cannot be handed "
                "to it. Pass the path, or nWorkers=1")
        from multiprocessing import Event, Pool

        from kika.sampling.run_log import RunCancelled

        workers = min(nWorkers, nSamples)
        log.note(f"{nSamples} sample(s) over {workers} worker process(es); the "
                 f"draw was made once here, each worker re-reads "
                 f"{sourcePath.name} once and writes whole samples",
                 nWorkers=workers, code="workers")
        tasks = [(number, {key: samples[key][number] for key in samples})
                 for number in range(nSamples)]
        started = time.perf_counter()
        stop, failure = Event(), None
        with Pool(processes=workers, initializer=_initWorker,
                  initargs=(context, stop)) as pool:
            # In sample order and as they come, so that the log tells how the run goes. One
            # that is stopped, or fails, lets the samples in hand finish: none is left half written.
            for out in pool.imap(_workerSample, tasks, chunksize=1):
                if out.get("skipped"):
                    continue
                try:
                    log.absorb(out.pop("events"))
                    if "error" in out:
                        raise RuntimeError(
                            f"sample {out['sample']} failed in a worker "
                            f"process:\n{out['error']}")
                    _recordSample(result, out, log)
                except (RunCancelled, RuntimeError) as ended:
                    failure = failure or ended
                    stop.set()
        if failure is not None:
            raise failure
        log.event("applied", f"{nSamples} sample(s) on {workers} worker(s), "
                  f"start-up and tapes included",
                  seconds=time.perf_counter() - started, nWorkers=workers)
    else:
        for number in range(nSamples):
            drawn = {key: samples[key][number] for key in samples}
            out = _processSample(number, drawn, context, suite, endfObj, log)
            _recordSample(result, out, log)

    if outputDir is not None:
        if writeFactors and result.samples:
            with log.timed("written", "factors table", subject="factors.parquet") as info:
                table, _same = writeFactorsTable(
                    [sample["set"] for sample in result.samples], outputDir)
                result.files["factors"] = table
                info["bytes"] = table.stat().st_size
        if plan is not None:
            planPath = plan.write(outputDir / "conditioning_plan.json")
            result.files["conditioning-plan"] = planPath
            log.event("written", "conditioning plan", subject=planPath.name,
                      mode=conditioningMode)
    log.event("finished",
              f"{'dry run' if dryRun else 'run'} complete: {nSamples} sample(s)"
              + (f", {len(log.problems())} warning(s)" if log.problems() else ""),
              seconds=log.elapsed, dryRun=dryRun,
              nProblems=len(log.problems()))
    if outputDir is not None:
        result.files["log"] = outputDir / "run.log.jsonl"
        result.files["report"] = outputDir / "report.html"
        result.files["metadata"] = outputDir / "run_metadata.json"
        _writeRunMetadata(result, outputDir, covReport, suiteReport, sourcePath,
                          original, seed, space, psdMethod, nWorkers=nWorkers,
                          independentNuclides=independentNuclides,
                          crossSectionSums=crossSectionSums, sumBlocks=sumRecord,
                          resonanceRegion=resonanceRecord)
        log.write(outputDir)
    return result


def _statedSpectrumMoments(suite, index, statedBlocks, samples, log,
                           notes) -> Dict[int, Dict[Any, Dict[str, Any]]]:
    """The stated <E'> of every MF35 reaction of the run, logged and returned.

    The library's MF35 is drawn as stated, whatever it says; this is where the
    run says *what* it says for the mean outgoing energy, so that a JEFF-4.0
    U-235 ensemble carrying a 2.00 % sigma(<E'>) is not read as one carrying
    the 0.45 % of the standards evaluation. Built from the **stated** blocks
    (before conditioning) and the evaluated node, once per run.

    A failure here is a warning and not an abort: the report is about the
    library, and losing a production run to it would invert the priorities.
    """
    from kika.sampling.pfns_moments import (statedMomentsNote,
                                            statedSpectrumMoments)

    zeros = {key: np.zeros(int(meta["dimension"])) for key, meta in index.items()}
    pset = PerturbationSet.fromDraw(zeros, index, label="c10")
    byReaction: Dict[Tuple[int, int], Dict[str, Dict[Any, Any]]] = {}
    for key, meta in index.items():
        components = [pset._asComponentKey(c, key) for c in meta["components"]]
        if len(components) != 1 or components[0].mf != 35:
            continue
        component = components[0]
        entry = byReaction.setdefault((component.za, component.mt), {
            "bands": {}, "grids": {}, "matrices": {}, "drawn": {}})
        entry["bands"][component.index] = pset.outerDomains[component]
        entry["grids"][component.index] = pset.binEdges[component]
        entry["matrices"][component.index] = statedBlocks[key]
        if key in samples:
            entry["drawn"][component.index] = np.asarray(samples[key], dtype=float)

    out: Dict[int, Dict[Any, Dict[str, Any]]] = {}
    for (za, mt), entry in byReaction.items():
        try:
            _product, form = PerturbationSet._energyOf(
                suite.reactionByENDF_MT(mt), mt)
            moments = statedSpectrumMoments(
                form, entry["bands"], entry["grids"], entry["matrices"],
                za=za, drawn=entry["drawn"])
        except Exception as error:   # noqa: BLE001 -- a report, never an abort
            log.warning(f"C10 not computed for MF35/MT{mt}: {error}",
                        subject=f"MF35/MT{mt}")
            continue
        out[int(mt)] = moments
        for band, record in moments.items():
            if record.get("probe") is None:
                continue
            log.event("checked",
                      f"C10 band {band}: sigma(<E'>) stated "
                      f"{100 * record['sigma(meanEnergy)_stated_rel']:.3g} % "
                      f"at E = {record['probe']:.4g} eV",
                      subject=f"MF35/MT{mt}",
                      **{k: v for k, v in record.items()
                         if isinstance(v, (int, float, str, bool))})
        note = statedMomentsNote(mt, moments)
        if note is not None and note not in notes:
            notes.append(note)
            log.note(note)
    return out


def _jsonableMoments(moments) -> Dict[str, Any]:
    """``spectrumMoments`` with string keys, for ``run_metadata.json``."""
    return {str(mt): {str(band): dict(record) for band, record in bands.items()}
            for mt, bands in moments.items()}


def _orphanPhotonNote(suite, index) -> Optional[str]:
    """Said once per run: the photons of a sum stay put.

    MT3/MT4/MT103-107 photons are ``orphanProducts`` of the sum.
    A realisation that moves MF3 does not move their multiplicities -- that
    would need a rule for how a partial's change reaches the sum's photons, and
    nothing asks for one until there is UQ of gamma heating. MF13 production on
    a sum whose σ moved is re-multiplied by the new σ, which is a
    consequence of σ, not a perturbation of the photons.
    """
    orphans = sorted({int(o.ENDF_MT) for o in getattr(suite, "orphanProducts", ())
                      if o.ENDF_MT is not None})
    if not orphans or not any(component.mf == 3 for meta in index.values()
                              for component in meta["components"]):
        return None
    return (f"photon multiplicities of the sums MT{orphans} (orphanProducts) are "
            f"written as evaluated: they do not follow a perturbed MF3; "
            f"MF13 production on a moved sum is re-multiplied by its new σ")


def _perturbsASpectrum(index) -> bool:
    """Whether any block of *index* is a fission-spectrum (MF35) band."""
    return any(component.mf == 35
               for meta in index.values() for component in meta["components"])


def _jsonableRequest(value):
    from kika.sampling.joint_blocks import Selection

    if isinstance(value, Selection):
        out = {"mf": value.mf, "mt": _jsonableRequest(value.mt),
               "index": _jsonableRequest(value.index), "relative": value.relative}
        if value.magnitudeMts:
            out["magnitudeMts"] = list(value.magnitudeMts)
        return out
    if isinstance(value, Mapping):
        return {str(k): _jsonableRequest(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonableRequest(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _forget(suite, pset: PerturbationSet, applied=()) -> None:
    """Drop a realisation's forms once it has been written.

    The labelled form is what replaces the per-sample ``deepcopy``; leaving it in
    place would put the whole ensemble in memory one form at a time, which is the
    cost the copy was rejected for. Removing it is not a cleanup detail -- it is
    the other half of that decision.

    *applied* is what the applier reported, which is a superset of what the
    request named: the nu-bar the sum rule **derives** is rewritten without ever
    having been asked for, so forgetting only the requested components would
    leave it on the suite and every later sample would derive its total from the
    previous sample's parts.
    """
    from kika.nuclear_data.model import EVAL_LABEL

    from kika.endf.model_adapter.multiplicity import NUBAR_MT, nubarNode

    for component in applied:
        if component.mf != 31:
            continue
        node = nubarNode(suite, component.mt)
        if node is not None:
            node.forms.pop(pset.label, None)

    # The applier also rewrites cross sections the request did not name -- a
    # partial riding a sum's block, a sum re-derived from its parts -- and they
    # carry the label exactly as the named ones do.
    moved = set(pset.reactions()) | {component.mt for component in applied
                                     if component.mf in (33, 34)}
    for mt in sorted(moved):
        if mt in NUBAR_MT:
            continue
        reaction = suite.findReactionByENDF_MT(mt)
        if reaction is None:
            continue
        reaction.crossSection.forms.pop(pset.label, None)
        channel = getattr(reaction, "outputChannel", None)
        for product in (getattr(channel, "products", None) or ()):
            distribution = getattr(product, "distribution", None)
            if distribution is not None and hasattr(distribution, "forms"):
                distribution.forms.pop(pset.label, None)
        assert EVAL_LABEL in reaction.crossSection, (
            "the evaluated form was removed with the realisation")


def _layer1Counts(findings) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for finding in findings:
        key = f"{finding.level}:{finding.check}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _writeRunMetadata(result: RunResult, outputDir: Path, covReport, suiteReport,
                      sourcePath, request, seed: int, space: str,
                      psdMethod: str = "none", nWorkers: int = 1,
                      crossSectionSums: bool = True,
                      sumBlocks: Optional[Mapping[str, Any]] = None,
                      independentNuclides: bool = False,
                      resonanceRegion: Optional[Mapping[str, Any]] = None) -> Path:
    """The run's own account of itself, beside the samples.

    Deliberately includes the grouping description in full: "these quantities
    were drawn independently" is a claim about the evaluation, and it is the one
    thing about a mixed run that cannot be recovered from the output files.

    The conditioning record is here for the same reason. ``psd_method`` says
    what the *draw* was allowed to do to a matrix on its own; ``conditioning``
    says what was done to it beforehand, step by step, with the reason each
    step was chosen. Under the design in ``kika/cov/conditioning.py`` the
    first should be ``"none"`` and the second should be the whole story.
    """
    path = outputDir / "run_metadata.json"
    payload = {
        "source": str(sourcePath or ""),
        "request": {str(key): value for key, value in request.items()} if isinstance(
            request, Mapping) else str(request),
        "seed": seed,
        "independentNuclides": bool(independentNuclides),
        "space": space,
        "grouping": result.grouping,
        "crossSectionSums": crossSectionSums,
        # Which sums' blocks were not drawn, and why: "discarded" (partials
        # under it carry their own) or "unreachable" (none does). Keyed by MT.
        "sumBlocks": dict(sumBlocks or {}),
        # Whether MF3 was perturbed as reconstructed cross sections (RECONR)
        # or as the tape states it; see perturbFromModel(resonanceRegion=).
        "resonanceRegion": dict(resonanceRegion or {}),
        "nSamples": result.nSamples,
        "groups": result.description,
        "blocks": [
            {"key": str(key), "dimension": meta["dimension"],
             "union": meta["union"], "quantities": meta["quantities"],
             "components": [list(component) for component in meta["components"]]}
            for key, meta in result.index.items()
        ],
        "notes": list(result.notes),
        **({"mf35_unchanged": True} if _perturbsASpectrum(result.index) else {}),
        # What MF35 states for <E'>, beside the ensemble drawn
        # from it. Reported, not a gate.
        **({"mf35StatedMoments": _jsonableMoments(result.spectrumMoments)}
           if result.spectrumMoments else {}),
        "dryRun": result.dryRun,
        "nWorkers": nWorkers,
        "sourceFormat": result.sourceFormat,
        "requestNormalised": {str(key): _jsonableRequest(value)
                              for key, value in result.request.items()}
        if isinstance(result.request, Mapping) else str(result.request),
        "psd_method": psdMethod,
        "conditioning": {
            "mode": result.conditioningMode,
            "plan": ("conditioning_plan.json" if result.conditioningPlan is not None
                     else None),
            "applied": [dict(record) for record in result.conditioning],
            "preflight": result.report.summary() if result.report is not None else None,
        },
        "layer1": {
            "counts": _layer1Counts(result.sectionFindings),
            "faults": [str(f) for f in result.sectionFindings if f.level != "note"],
            "attribution": [dict(item) for item in result.attribution],
        },
        "files": {name: path.name for name, path in result.files.items()},
        "ace": ({"options": result.aceOptions.to_dict(),
                 "failures": [{"sample": s, "temperature": t, "returncode": rc}
                              for s, t, rc in result.aceFailures()]}
                if result.aceOptions is not None else None),
        "log": result.log.summary() if result.log is not None else None,
        "covarianceDecode": covReport.summary() if covReport is not None else "",
        "suiteDecode": suiteReport.summary() if suiteReport is not None else "",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
