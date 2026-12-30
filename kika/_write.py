"""``kika.write()`` — one door out, symmetric with :mod:`kika._read`.

    >>> report = kika.write(evaluation, "Fe56.gnds.xml")
    >>> report.summary()

The same shape as the door in: one function, the format chosen at the threshold,
one object type going through. What comes back is not the file — it is the
:class:`~kika.nuclear_data.model.conversion.ConversionReport`, because the file
cannot tell you what is missing from it and the report can.

**GNDS and ENDF-6.** ``format="endf"`` assembles a whole tape from the model
(``kika/endf/writers/assemble.py``) and is a different thing from
``kika/endf/writers/endf_writer.py``, which is a *patch-in-place* editor: that one rewrites the sections it is given inside a tape it already
read, and cannot produce a tape it was not handed. This door can, which is what
makes a GNDS file convertible to ENDF at all.

**What it cannot carry, it says.** A model read from ENDF carries MF1-7,
MF12-15 and MF31-35 (MF32 from the section the decoder kept); MF6 has every
law but LAW=5, and MF1/460 is written back from the records the decoder kept;
what the decoder kept only as declared bytes (MF8-10) is absent — so a model that never held something writes a tape without
it, and the returned report names each one. A model that came from GNDS has
no ENDF bookkeeping: it is derived from the model (``model_adapter/derive``),
MF2 included when the resonances hold the scattering radius alone, and what
cannot be derived -- resolved and unresolved parameters, which need QX, LRX,
LAD and the particle-pair columns -- is named as well. The gate the writer
was built against is a fixed point *inside the model* — read, write, read again,
compare — and not byte identity against the tape it came from; §2.8 says why,
and says what that gate cannot see.

**Two files, not one.** §25.1.1 makes ``covarianceSuite`` a root node in its own
right. A suite with covariances is therefore written as a pair — the evaluation,
and a sibling under ``Covariances/`` — with the ``externalFile`` entry and its
SHA-1 written to match what was actually put on disk. A ``reactionSuite`` naming
a file that does not exist is worse than one naming none, because the first is a
broken link and the second is an honest absence.

**Where this is not for.** The thesis pipeline perturbs ENDF tapes and scores
ENDF tapes; nothing here is on that path. This exists so that a model built or
modified in kika can leave in a format somebody else's code reads — a
perturbation run's ``realization`` forms, for instance.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

__all__ = ["write"]

#: Formats the door can write.
WRITE_FORMATS = ("gnds", "endf", "g4ndl", "hdf5", "ace", "pendf")

#: Where a covariance sibling goes, relative to the evaluation. The layout the
#: ENDF/B-VIII.1 GNDS distribution uses, so a pair kika writes sits where a
#: reader of that distribution already looks.
COVARIANCE_SUBDIRECTORY = "Covariances"


def write(suite, path, format: str = "gnds", gnds: Optional[str] = None,
          mat: Optional[int] = None, tapeId: Optional[str] = None,
          label: Optional[str] = None, compressed: bool = False, *,
          resonance_extensions: bool = False, temperatures=None,
          external_files: Optional[dict] = None, **options):
    """Write a reaction suite out, and say what did not go with it.

    The GNDS file is written to *path*, creating its parent directories and
    replacing a file that is already there. The ``externalFiles`` links of the
    suite and of its covariance suite are put back as they were after a GNDS write.

    Parameters
    ----------
    suite
        The evaluation: a :class:`~kika.nuclear_data.model.suite.ReactionSuite`
        or, for a decay or fission-yield evaluation, a ``PoPs`` or a
        ``fissionFragmentData`` (see *format*). Its ``covarianceSuite``, if it has
        one, is written beside it as the separate document §25.1.1 requires.
    path
        Where the ``reactionSuite`` goes. The covariance sibling is derived from
        it: ``Covariances/<name>-covar.xml`` beside it, with ``.xml`` taken out of
        ``<name>``.
    format
        ``'gnds'``, ``'endf'``, ``'g4ndl'``, ``'hdf5'``, ``'ace'`` or ``'pendf'``, in any case.
        ENDF writes **one** file: §25.1.1's
        split into two documents is GNDS's, and an ENDF tape states the
        covariances in the same material. A ``PoPs`` is written as ``'endf'`` or
        ``'gnds'``, and a ``fissionFragmentData`` as ``'gnds'`` (``'hdf5'`` and
        ``'ace'`` leave both to their own writers). G4NDL
        writes what the suite holds
        into the library directory ``path``: the elastic channel (MT2) as
        ``Elastic/CrossSection/<name>`` and ``Elastic/FS/<name>``, and the
        inelastic channels as ``Inelastic/CrossSection/<name>`` and
        ``Inelastic/Fxx/<name>`` (``kika.g4ndl.encode.writeSuite``), and a processed
        thermal scattering suite as ``ThermalScattering`` files (``kika.tsl.tables.write_g4ndl_suite``); to
        replace one isotope in a copy of a whole library use
        :func:`kika.g4ndl.patch_isotope`.
    gnds
        ``'2.0'`` or ``'2.1'``, forcing the declared version. The default
        mirrors what the suite was read from, and is ``'2.0'`` for a suite with
        no GNDS origin (``kika.gnds.encode.chooseFormat`` decides). Ignored by
        the ENDF path.
    mat
        ENDF and PENDF. The material number every record is stamped with. The
        default is the one the suite's provenance recorded; a suite that never
        came from an ENDF tape has none, and is **refused**: kika does not
        stamp a guessed number. A PENDF takes ENDF-6's own table for it.
    tapeId
        ENDF only. The 66 text columns of the tape identification record.
        By default the tape identification the suite was read with (``read_endf``
        keeps it), else a generic label.
    label
        ENDF only. Which §9.1 style label to write out of each multi-form
        container; the default is ``'eval'``. Naming a ``realization`` label
        (§9.3) writes the drawn sample, not the evaluation it was drawn
        from, falling back to ``'eval'`` for anything that carries no form under
        it. GNDS needs no such parameter — it writes every form, with its label.
        For G4NDL it is the style of the elastic angular distribution (default
        ``'eval'``; the inelastic distributions are always ``'eval'``); the
        cross sections written are always the ``'recon'`` ones
        (``kika.g4ndl.encode.encodeElastic``).
    compressed
        G4NDL only: write ``<name>.z`` (zlib, what Geant4 distributes) instead
        of plain text.
    temperatures
        HDF5 only: the temperatures to write, in kelvin (or OpenMC group names
        such as ``"294K"``). ``path`` is then a directory: the nuclide's
        ``<name>.h5`` goes in it and ``cross_sections.xml`` beside it indexes
        it. A suite read from an OpenMC file is written as it is; an
        evaluation is reconstructed, broadened to each temperature and
        tabulated first (``kika.hdf5.writer.writeSuite``, which takes the
        remaining ``options``).
        ACE: the one temperature of the table (kelvin, or a name such as
        ``"294K"``), needed when the suite has several. ``path`` is the table
        file. The suite must be processed -- read from an ACE or OpenMC file,
        or :func:`kika.hdf5.processing.processSuite`'s; an evaluation is
        refused (process it with :func:`kika.endf.process_endf` and
        :meth:`~kika.endf.EndfProcessing.write_ace`). The remaining
        ``options`` (``zaid``, ``awr``, ``extension``) reach
        :func:`kika.ace.model_adapter.encodeAce`.
        PENDF: the temperatures to write, one material each; all by default. The
        suite must hold processed cross sections, as for ACE; an evaluation is
        processed (:func:`kika.process`).
    resonance_extensions
        GNDS only. Preserve KPS, tabulated resonance backgrounds and the
        URR's cross-section INT in the versioned KIKA applicationData
        institution. Other consumers require
        support for this institution before reconstructing the resonances.
    external_files
        GNDS only. Target id (``"U238"``) → the path the covariance file names
        for that material's evaluation, for covariances with another material.
        A material it does not map keeps the path the suite carries; one decoded
        from ENDF gets kika's rule, which the reader's report states.
    **options
        Keyword options of the HDF5 writer (``format='hdf5'``) or of the ACE
        encoder (``format='ace'``: ``zaid``, ``awr``, ``extension``). Any option
        with another format is refused.

    Returns
    -------
    ~kika.nuclear_data.model.conversion.ConversionReport
        **Read it.** A partial model writes a partial file, and the file itself
        cannot say so: a product whose §18 law kika does not read comes out with
        an empty ``<distribution/>``, which looks like nothing at all. The report
        names each one, and says that such a file does not validate — which is
        deliberate, because the alternative is asserting on the evaluator's
        behalf that no distribution was given. A GNDS write of a suite read from
        ENDF also lists, as losses, the records the reader kept only to write the
        tape back (P(nu), LFC=1's thermal values...). ``print(report)`` shows it
        all, grouped by kind.

    Raises
    ------
    ValueError
        If *format* is not one of the six above; if *resonance_extensions* is set
        for a format other than ``'gnds'``; if *temperatures* or any option is
        given for a format other than ``'hdf5'``, ``'ace'`` or ``'pendf'``; if a
        ``fissionFragmentData`` is written as ``'endf'`` or ``'g4ndl'``; or if a
        ``PoPs`` is written as ``'g4ndl'``. ``'hdf5'`` and ``'ace'`` return
        before those two checks and leave the object to their writers.
    """
    format = format.lower()
    if format not in WRITE_FORMATS:
        raise ValueError(
            f"format must be one of {WRITE_FORMATS}, got {format!r}"
        )
    if resonance_extensions and format != 'gnds':
        raise ValueError('resonance_extensions is a GNDS-only option')
    if external_files and format != 'gnds':
        raise ValueError('external_files is a GNDS-only option')
    if format == "ace":
        from kika.ace.model_adapter.encode import writeAceSuite

        return _declareTapeOnly(suite, writeAceSuite(
            suite, Path(os.fspath(path)), temperature=temperatures, **options), "the ACE table")
    if format == "pendf":
        from kika.endf.writers.pointwise import writeProcessedPendf

        return _declareTapeOnly(suite, writeProcessedPendf(
            suite, Path(os.fspath(path)), temperatures, mat=mat, **options), "the PENDF")
    if (temperatures is not None or options) and format != "hdf5":
        raise ValueError("temperatures= and the processing options are for format='hdf5'")
    if format == "hdf5":
        from kika.hdf5.writer import writeSuite

        return _declareTapeOnly(suite, writeSuite(
            suite, Path(os.fspath(path)), temperatures=temperatures, **options), "the HDF5 library")
    from kika.nuclear_data.model import FissionFragmentData, PoPs
    if isinstance(suite, FissionFragmentData):
        # Fission product yields alone: FUDGE's neutron-induced
        # yield file, root fissionFragmentData. GNDS only.
        if format != "gnds":
            raise ValueError("a fissionFragmentData alone is written as GNDS; write the PoPs "
                             "that carries it to get the ENDF tape")
        from kika.gnds.encode import serialise
        from kika.gnds.fission_yields import writeFissionFragmentDataDocument
        tree, report = writeFissionFragmentDataDocument(suite)
        target = Path(os.fspath(path))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(serialise(tree))
        return report
    if isinstance(suite, PoPs):
        # A decay evaluation: an ENDF decay sublibrary tape, or
        # a GNDS file whose root is PoPs.
        return _writePoPs(suite, Path(os.fspath(path)), format, mat=mat, tapeId=tapeId)
    if format == "g4ndl" and suite.interaction == "thermalNeutronScatteringLaw":
        from kika.nuclear_data.model import ConversionReport
        from kika.tsl.tables import write_g4ndl_suite

        report = ConversionReport()
        write_g4ndl_suite(suite, Path(os.fspath(path)), overwrite=True, report=report)
        return report
    if format == "g4ndl":
        # Imported here for the reason `_writeGnds` gives.
        from kika.g4ndl.encode import writeSuite

        return _declareTapeOnly(suite, writeSuite(
            suite, Path(os.fspath(path)), compressed=compressed, angularLabel=label or "eval"),
            "the G4NDL files")
    if format == "endf":
        # Imported here, not at module scope, for the reason `_writeGnds` gives
        # and one more: the assembler reaches `kika.endf.model_adapter`, and
        # `test_nothing_imports_the_adapter` is the rule that keeps the model
        # off `read_endf`'s critical path.
        from kika.endf.writers.assemble import writeEndfTape

        return writeEndfTape(suite, Path(os.fspath(path)), mat=mat,
                             tapeId=tapeId, label=label)
    return _writeGnds(suite, Path(os.fspath(path)), gnds, resonance_extensions,
                      external_files)


def _writePoPs(pops, path: Path, format: str, mat=None, tapeId=None):
    if format == "endf":
        from kika.endf.writers.sublibrary import writeSublibraryTape
        return writeSublibraryTape(pops, path, mat=mat, tapeId=tapeId)
    if format != "gnds":
        raise ValueError(f"a decay evaluation (PoPs) is written as 'endf' or 'gnds', "
                         f"not {format!r}")
    from kika.gnds.decay import writePoPsDocument
    from kika.gnds.encode import serialise

    tree, report = writePoPsDocument(pops)
    if getattr(getattr(pops, "provenance", None), "sourceFormat", None) == "endf":
        from kika.endf.model_adapter.tape_only import decayTapeOnlyData
        for sentence in decayTapeOnlyData(pops):
            report.lost(sentence)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialise(tree))
    return report


def _writeGnds(suite, path: Path, gnds: Optional[str], resonance_extensions=False,
               external_files=None):
    # Imported here, not at module scope: importing the encoder imports the
    # model, and `import kika` must not wake it. Same reason as `_read`.
    from kika.gnds.encode import (chooseFormat, serialise, sha1,
                                  writeCovarianceSuite, writeReactionSuite)
    from kika.nuclear_data.model import ConversionReport, ExternalFile

    from functools import partial
    from kika.endf.model_adapter.tape_block import collect

    report = ConversionReport()
    format = chooseFormat(suite, gnds)
    tapeData = collect(suite)
    writeReactionSuite = partial(writeReactionSuite, resonance_extensions=resonance_extensions,
                                 tapeData=tapeData)

    # Both links below are rewritten on the caller's own objects, so they are
    # put back before returning. **Writing a file must not edit the model you
    # were handed**: without this, `kika.write(suite, a)` followed by
    # `kika.write(suite, b)` leaves the suite naming b, and a user who wrote a
    # copy out for inspection finds their evaluation quietly changed.
    originalExternalFiles = list(suite.externalFiles.files)
    originalBackLinks = (list(suite.covarianceSuite.externalFiles)
                         if suite.covarianceSuite is not None else None)
    try:
        report = _writeLinkedPair(suite, path, format, report,
                                  writeReactionSuite, writeCovarianceSuite,
                                  serialise, sha1, ExternalFile, external_files)
    finally:
        suite.externalFiles.files = originalExternalFiles
        if originalBackLinks is not None:
            suite.covarianceSuite.externalFiles = originalBackLinks
    return _declareTapeOnly(suite, report, "the GNDS file", tapeData)


def _declareTapeOnly(suite, report, written: str, kept=None):
    """*report* with what a suite read from ENDF holds only to write the tape back."""
    if (report is not None
            and getattr(getattr(suite, "provenance", None), "sourceFormat", None) == "endf"):
        from kika.endf.model_adapter.tape_only import tapeOnlyData
        for sentence in tapeOnlyData(suite, written, kept):
            report.lost(sentence, unaffectedScopes=("cross-sections",))
    return report


def _fudgeParameterLayout(suite, report):
    """The resolved-range parameter covariance in FUDGE's layout, and its flags, or ``(None, [])``."""
    from kika.gnds.encode_resonances import resonanceTables
    from kika.gnds.parameter_layout import fudgeParameterCovariances
    from kika.nuclear_data.model import ConversionReport

    if suite.resonances is None or not getattr(suite.covarianceSuite, "parameterCovariances", None):
        return None, [], []
    tables = resonanceTables(suite.resonances, ConversionReport())
    return fudgeParameterCovariances(suite, tables, report)


def _withChannelRadii(suite, channels):
    """State the range's radius on *channels* that state none, for one write; returns the undo.

    The radii an L-dependent scattering-radius uncertainty links must exist in
    the reactionSuite; the value is the one those channels already use."""
    if not channels:
        return None
    radius = suite.resonances.scatteringRadius
    before = [(c, c.scatteringRadius, c.hardSphereRadius, c.radiusUnit) for c in channels]
    for channel in channels:
        if channel.scatteringRadius is None:
            channel.scatteringRadius, channel.radiusUnit = float(radius.constant), radius.unit or "fm"
        if channel.hardSphereRadius is None:
            channel.hardSphereRadius = channel.scatteringRadius

    def undo():
        for channel, scattering, hardSphere, unit in before:
            channel.scatteringRadius, channel.hardSphereRadius, channel.radiusUnit = (
                scattering, hardSphere, unit)
    return undo


def _withFlags(suite, flags):
    """Add *flags* to the suite's ENDFconversionFlags for one write; returns the undo."""
    if not flags:
        return None
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags

    existing = EndfConversionFlags.of(suite)
    if existing is not None:
        before = list(existing.conversions)
        existing.conversions.extend(flags)

        def undo():
            existing.conversions[:] = before
        return undo
    entry = EndfConversionFlags(list(flags))
    suite.applicationData.entries.append(entry)

    def undo():
        suite.applicationData.entries.remove(entry)
    return undo


def _writeLinkedPair(suite, path, format, report, writeReactionSuite,
                     writeCovarianceSuite, serialise, sha1, ExternalFile,
                     externalPaths=None):
    from kika.gnds import fission_chances, fission_production, gas_production

    # Lowered before the covariance file is written, so its hrefs name GNDS's layout too.
    fission = fission_chances.lower(suite)
    gas = gas_production.lower(suite)
    fissionProduction = fission_production.lower(suite)
    try:
        return _writeLoweredPair(suite, path, format, report, writeReactionSuite,
                                 writeCovarianceSuite, serialise, sha1, ExternalFile,
                                 externalPaths)
    finally:
        fission_production.restore(fissionProduction, suite)
        gas_production.restore(gas, suite)
        fission_chances.restore(fission, suite)


def _writeLoweredPair(suite, path, format, report, writeReactionSuite,
                      writeCovarianceSuite, serialise, sha1, ExternalFile,
                      externalPaths=None):
    from kika.gnds import covariance_frames

    covariancePath = None
    flags, radii = [], []
    if suite.covarianceSuite is not None:
        covariancePath = (
            path.parent / COVARIANCE_SUBDIRECTORY
            / f"{path.name.replace('.xml', '')}-covar.xml"
        )
        # **The back-link is rewritten too.** Every `rowData` href in a
        # covariance file is `$reactions#/…`, and `$reactions` resolves through
        # that file's *own* `externalFiles`. Carrying over the entry the suite
        # was read with names the file kika read, not the one it is about to
        # write, and the pair comes out with all its cross-section links dead —
        # found by reading the written pair back, not by inspection.
        #
        # No checksum: the reactionSuite names the covariance file's digest, so
        # a digest in the other direction cannot exist. The distribution's own
        # covariance files carry none for the same reason.
        suite.covarianceSuite.externalFiles = [
            (ExternalFile(label=entry.label, path=externalPaths[entry.label])
             if entry.label in (externalPaths or {}) else entry)
            for entry in suite.covarianceSuite.externalFiles
            if entry.label != "reactions"
        ] + [ExternalFile(label="reactions", path=f"../{path.name}")]
        layout, flags, radii = _fudgeParameterLayout(suite, report)
        original = suite.covarianceSuite.parameterCovariances
        if layout is not None:
            suite.covarianceSuite.parameterCovariances = layout
        frameFlags, unstate = covariance_frames.state(suite)
        flags = [*(flags or ()), *frameFlags]
        try:
            tree, report = writeCovarianceSuite(suite.covarianceSuite, format, report)
        finally:
            suite.covarianceSuite.parameterCovariances = original
            unstate()
        payload = serialise(tree)

        # The externalFile is rewritten to match what was *actually written*,
        # digest included. Carrying the digest the suite was read with would
        # name a file whose contents kika has just changed, and the next reader
        # would report a checksum failure kika caused.
        relative = f"{COVARIANCE_SUBDIRECTORY}/{covariancePath.name}"
        suite.externalFiles.files = [
            entry for entry in suite.externalFiles.files
            if entry.label != "covariances"
        ] + [ExternalFile(label="covariances", path=relative,
                          checksum=sha1(payload), algorithm="sha1")]

    added = _withFlags(suite, flags) if covariancePath is not None else None
    stated = _withChannelRadii(suite, radii) if covariancePath is not None else None
    try:
        tree, report = writeReactionSuite(suite, format, report)
    finally:
        if added is not None:
            added()
        if stated is not None:
            stated()
    text = serialise(tree)
    path.parent.mkdir(parents=True, exist_ok=True)
    if covariancePath is not None:
        covariancePath.parent.mkdir(parents=True, exist_ok=True)
        covariancePath.write_bytes(payload)
    path.write_bytes(text)

    if covariancePath is not None:
        report.warn(
            f"the covariances were written as a separate document, "
            f"{covariancePath.name}, which §25.1.1 requires; the evaluation's "
            f"externalFile entry and its SHA-1 were rewritten to match it",
            routine=True,
        )
    return report
