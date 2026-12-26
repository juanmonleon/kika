"""``kika.read()`` — one door into the GNDS model, whatever the file is.

**The decision this file implements (2026-08-10).** A user should not have to
pick a format module, learn a format-shaped object and then learn a second one
for the next file. The format is a *door*, not a namespace to live in:

    >>> ev = kika.read("Fe56.endf")      # or an ACE file, or a GNDS XML file
    >>> ev.reactions[102].crossSection
    >>> E, xs = ev.cross_section(102)

The format is sniffed at the threshold and one object type comes out — a
:class:`~kika.nuclear_data.model.suite.ReactionSuite`, GNDS-shaped and
GNDS-named. The GNDS reader **registers a door here** rather than becoming a
third top-level ``read_*`` name; :func:`kika.gnds.decode.readReactionSuite` is
still the low road, as ``read_endf`` and ``read_ace`` are.

**The low road stays first-class.** ``read_endf`` and ``read_ace`` are not
deprecated and are not going away. Two reasons, both concrete. The model does not
cover everything the file says — MF8-10, MF6 LAW=5, MF1/460, the MF6 P(nu)
subsections — so a user who needs those needs the file itself; and evaluators legitimately work in ENDF's own terms — the Fe-56 chi2
work reads MF33/MF34 structure directly and should keep doing so. What this door
adds is a *default*, not a monopoly.

**Not for the pipeline.** Decoding into the model costs roughly 2.5x a bare parse
(see ``kika/nuclear_data/__init__.py``), and the full Fe-56 tape already takes
minutes to read. The cluster pipeline and the reconstruction hot path keep using
``read_endf``. Nobody should "modernise" them onto this.

**Why this module is at the top level, and why its name starts with an
underscore.** It imports both format packages and the model, so it is a
format-layer *consumer* and sits above all of them; ``kika/tests/test_layering.py``
guards ``kika/processing`` and ``kika/nuclear_data`` against importing formats,
this file is in neither, and the arrow it follows (formats -> model) is the
permitted one.

The underscore is not a style preference. Naming it ``kika/read.py`` makes the
submodule ``kika.read`` collide with the function ``kika.read``, and the import
system wins: ``from .read import read`` binds the *module* onto the package as a
side effect, so the first attribute access returns the function and every one
after it returns the module. That was observed, not theorised. The module is
private and the only public name is the function.

**It is imported lazily.** ``kika/__init__.py`` resolves ``read`` through a PEP
562 ``__getattr__``, because importing this module imports the model, and
``kika.nuclear_data.model`` must stay dormant on a plain ``import kika`` — the
cluster, the app and every notebook pay for anything that is not.
``kika/nuclear_data/model/tests/test_dormancy.py`` is the test of that fact.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple, Union

__all__ = ["read", "sniff_format", "UnknownFormatError"]

#: Formats the door can open. All four are served. ``g4ndl`` is the odd one:
#: a G4NDL library is a *directory* of per-isotope files, so it is opened with
#: ``target=`` naming the isotope; its elastic, inelastic, capture and fission
#: processes are read.
#:
#: Measured on this machine, warm cache, nothing else running: ENDF/B-VIII.1's
#: Fe-56 through this door costs **2.85 s as GNDS** (18.8 MB, and that includes
#: following the externalFile and reading its 7 covariance sections) against
#: **5.97 s as ENDF-6** (25.6 MB, MF1/2/3/4/33; the figure predates MF6 and
#: MF12-15 being read, so today's cost is higher). Neither is
#: the six minutes the JEFF host tape costs; that tape is larger and carries MF34.
FORMATS = ("endf", "ace", "gnds", "g4ndl", "hdf5")

#: MF numbers whose content belongs to the covarianceSuite rather than the
#: reactionSuite (GNDS §25.1.1). Kept here because the door has to know which
#: redirect notices it has already acted on. See :func:`_dropRedirectsWeActedOn`.
#:
#: MF35 joined the list when the PFNS work taught `decodeCovarianceSuite` to
#: read it, and MF31 was already here before the nu-bar work taught it the same.
#: Without the entry the door would leave the redirect notice standing with
#: nothing replacing it -- telling the user to call `decodeCovarianceSuite` for
#: a file it had, in fact, just decoded. MF40 joined with the activation covariances.
COVARIANCE_MF = (31, 32, 33, 34, 35, 40)


class UnknownFormatError(ValueError):
    """The file matched none of the formats kika can open.

    :func:`~kika.sniff_format` raises it for a file whose content is not ENDF, ACE,
    GNDS XML or OpenMC HDF5, and for a directory that is not the root of a G4NDL
    library. :func:`~kika.read` raises it when no ``format`` is given and the sniff
    fails. It is a ``ValueError``, and its message says what was tried.
    """


# ----------------------------------------------------------------------
# Sniffing
# ----------------------------------------------------------------------

def _headLines(path, count: int = 6):
    """The first few lines, decoded leniently.

    ``errors="replace"`` on purpose: a binary file must reach the sniffer and be
    *rejected*, not raise ``UnicodeDecodeError`` from inside it, because the
    error a user needs to see is "this is not a format kika reads".
    """
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return [handle.readline().rstrip("\n") for _ in range(count)]


def _looksLikeEndf(lines) -> bool:
    """ENDF-6 records carry MAT/MF/MT in columns 67-75 of every line.

    Two matching lines are required rather than one. A single line of some other
    format can have digits in those columns by coincidence; two consecutive ones
    with MF and MT both in range is not a coincidence.
    """
    matched = 0
    for line in lines:
        if len(line) < 75:
            continue
        try:
            int(line[66:70])            # MAT
            mf = int(line[70:72])
            mt = int(line[72:75])
        except ValueError:
            continue
        if 0 <= mf <= 99 and 0 <= mt <= 999:
            matched += 1
    return matched >= 2


def _looksLikeAce(lines) -> bool:
    """A type-1 ACE header is ``ZAID AWR TEMP DATE``, e.g. ``26056.02c 55.45 ...``.

    **Known limitation, stated rather than guessed at:** the ACE 2.0 header
    begins with a version token instead, and kika has no 2.0 file to test
    against. Such a file falls through to :class:`UnknownFormatError`, whose
    message says what was tried — which is the honest outcome. Pass
    ``format="ace"`` to force it.
    """
    if not lines or not lines[0].strip():
        return False
    fields = lines[0].split()
    if len(fields) < 3:
        return False
    zaid = fields[0]
    if "." not in zaid:
        return False
    za, _, suffix = zaid.partition(".")
    if not za.isdigit() or not suffix[:-1].isdigit() or not suffix[-1:].isalpha():
        return False
    try:
        float(fields[1])                # atomic weight ratio
        float(fields[2])                # temperature, MeV
    except ValueError:
        return False
    return True


def _looksLikeAceThermal(lines) -> bool:
    """An ACE thermal table names itself, not a ZA: ``h-h2o.80t``, ``grph.72t``."""
    from kika.tsl.ace import looks_like_ace_thermal
    return looks_like_ace_thermal(lines)


def _looksLikeGnds(lines) -> bool:
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        return stripped.startswith("<?xml") or stripped.startswith("<reactionSuite")
    return False


def _looksLikeHdf5(path) -> bool:
    """The HDF5 signature in the first eight bytes, and an OpenMC ``filetype``.

    Binary, so it is checked before the text sniffers read the file as lines.
    Only OpenMC's data files are a format kika reads; another HDF5 file is
    reported as unknown rather than half-opened (the ``filetype``
    attribute is what tells them apart).
    """
    from kika.hdf5.api import HDF5_SIGNATURE, filetype

    with open(path, "rb") as handle:
        if handle.read(8) != HDF5_SIGNATURE:
            return False

    try:
        return filetype(path).startswith("data_")
    except Exception:                                          # noqa: BLE001
        return False


def sniff_format(path) -> str:
    """Which of ``FORMATS`` this file is, decided on **content**.

    Extensions are not consulted. In this field they are unreliable to the point
    of being misleading — ``.dat``, ``.txt``, ``.endf``, no extension at all, and
    ACE files named after their ZAID are all routine.

    A directory is ``"g4ndl"`` when it is a G4NDL library root (it holds
    ``Elastic/CrossSection`` and ``Elastic/FS``) or the ``ThermalScattering``
    folder of one. A file is read only for its first lines: an HDF5 file is
    ``"hdf5"`` only if it is an OpenMC data file; XML opening with ``<?xml`` or
    ``<reactionSuite`` is ``"gnds"``; a first line ``ZAID AWR TEMP ...`` (or the
    name of a thermal table) is ``"ace"``; MAT, MF and MT in columns 67-75 of two
    of the first six lines is ``"endf"``. The check is in that order.

    Parameters
    ----------
    path
        A file, or a G4NDL directory.

    Returns
    -------
    str
        ``"endf"``, ``"ace"``, ``"gnds"``, ``"g4ndl"`` or ``"hdf5"``.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    UnknownFormatError
        If the file or directory matches none of the formats. It is a
        ``ValueError`` and its message says what was tried.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    if os.path.isdir(path):
        # A G4NDL library is the one format that is a directory. Recognised by
        # the two subdirectories the elastic reader needs, as the index is.
        # Its ThermalScattering folder (Coherent/Incoherent/Inelastic) is one too.
        from kika.tsl.g4ndl import g4ndl_thermal_root
        if os.path.basename(os.path.normpath(path)) == "ThermalScattering" and g4ndl_thermal_root(path):
            return "g4ndl"
        if all(os.path.isdir(os.path.join(path, "Elastic", sub))
               for sub in ("CrossSection", "FS")):
            return "g4ndl"
        raise UnknownFormatError(
            f"{path} is a directory without Elastic/CrossSection and Elastic/FS, "
            f"so it is not a G4NDL library root (the IAEA tarballs nest one, "
            f"e.g. JEFF-4.0/JEFF-4.0); every other format is a file")
    if _looksLikeHdf5(path):
        return "hdf5"
    lines = _headLines(path)
    if _looksLikeGnds(lines):
        return "gnds"
    if _looksLikeAce(lines) or _looksLikeAceThermal(lines):
        return "ace"
    if _looksLikeEndf(lines):
        return "endf"
    raise UnknownFormatError(
        f"{path} is not an ENDF tape (no MAT/MF/MT in columns 67-75), not a "
        f"type-1 ACE file (first line is not 'ZAID AWR TEMP DATE'), not GNDS "
        f"XML and not an OpenMC HDF5 data file. If you know what it is, pass "
        f"format= explicitly."
    )


# ----------------------------------------------------------------------
# The door
# ----------------------------------------------------------------------

def read(path, format: Optional[str] = None, covariances: bool = True,
         target=None, *, covarianceChecks: bool = True):
    """Read any supported file into one GNDS-shaped object, whatever its format.

    Parameters
    ----------
    path
        The file. Its format is detected from content unless ``format`` is given.
    format
        ``'endf'``, ``'ace'``, ``'gnds'``, ``'g4ndl'`` or ``'hdf5'`` (OpenMC's
        HDF5 data, ``kika.hdf5``), forcing the choice. Matched without regard
        to case.
        Use it for a file whose header is malformed, or an ACE 2.0 file the
        sniffer cannot place.
    covariances
        When true, the covariances are decoded onto ``suite.covarianceSuite``.
        For ENDF that means MF31/33/34 off the same tape; for GNDS it means
        **following the ``externalFile`` link to the sibling file and reading
        it**, which is a second file on disk and may not be there — its absence
        is a report entry, never an error. Ignored for ACE, which carries none.

        GNDS §25.1.1 makes the covariance suite a root node in its own right;
        kika hangs it off the evaluation for convenience and the writer emits it
        separately.
    target
        **G4NDL only, and required there**: which isotope of the library to
        read — ``"Fe56"``, ``"Am242m1"``, ``26056``, ``(26, 56)``. A G4NDL
        library is a directory holding hundreds of isotopes, and the lookup is
        exact: kika does not substitute the natural element or a neighbour the
        way Geant4 does. The elastic (MT2), inelastic, capture (MT102) and
        fission (MT18) processes are read, the cross sections under the
        ``recon`` style — ``suite.cross_section(2, form="recon")`` — and the
        report lists anything left unread.
    covarianceChecks
        ENDF only. False leaves out kika's checks of the matrices, which the samplers
        read on ``suite.covarianceSuite.covarianceChecks``: they take minutes on an
        evaluation with a large joint matrix (ENDF/B-VIII.1 O-16). The data are the same.

    Returns
    -------
    ReactionSuite, ~kika.nuclear_data.model.pops.PoPs, fissionFragmentData or PhotoatomicAce
        By what the file holds. A **PoPs** for an ENDF decay (NSUB=4),
        fission-yield (NSUB=5 or 11) or atomic-relaxation (NSUB=6) sublibrary
        tape, and for a GNDS file whose root is ``PoPs``; for a decay
        evaluation its one nuclide carries ``halflife`` and ``decayData``. A
        ``fissionFragmentData`` for a GNDS file with that root. A
        ``PhotoatomicAce`` for a photo-atomic ACE table (``.84p``, ``.14p``...),
        which the model has no suite for yet. A
        :class:`~kika.nuclear_data.model.suite.ReactionSuite` for everything
        else.
        With ``suite.report`` set — what the decode lost, approximated or could
        not represent. Check it. A partial decode is still possible (of MF6,
        every law but LAW=5 reaches the model) and the report is the only thing
        that says so.

    Raises
    ------
    ValueError
        If *format* is not one of the five above, or *target* is given for a
        format other than ``"g4ndl"``, or is missing for it.
    FileNotFoundError
        If *path* does not exist and *format* is None.
    UnknownFormatError
        If *format* is None and the content matches none of the formats (see
        :func:`sniff_format`). It is a ``ValueError``.
    """
    if format is None:
        format = sniff_format(path)
    format = format.lower()
    if format not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}, got {format!r}")
    if (format == "g4ndl") != (target is not None):
        raise ValueError(
            "target= names the isotope of a G4NDL library and is required for it"
            if format == "g4ndl" else
            f"target= is only for a G4NDL library; format {format!r} holds "
            f"one evaluation per file")

    if format == "g4ndl":
        return _readG4ndl(path, target)
    if format == "hdf5":
        from kika.hdf5.api import read as readHdf5

        # Processed data: no covariances to follow.
        return readHdf5(path)
    if format == "gnds":
        return _readGnds(path, covariances=covariances)
    if format == "ace":
        return _readAce(path)
    return _readEndf(path, covariances=covariances, checks=covarianceChecks)


def _readEndf(path, covariances: bool, checks: bool = True):
    # Imported here, not at module scope: this is what wakes the model, and it
    # must not happen until somebody actually calls read().
    from kika.endf.model_adapter.covariances import decodeCovarianceSuite
    from kika.endf.model_adapter.decode import decodeReactionSuite
    from kika.endf.read_endf import read_endf

    # No mf_numbers filter. Restricting the parse would be faster, but
    # decodeReactionSuite declares "unsupported" by looking at which MFs are
    # *present* in the parsed object — so filtering the parse would quietly
    # shrink the report, and the report is the reason this door is trustworthy.
    endf = read_endf(str(path))
    mt451 = getattr(endf, "mf", {}).get(1)
    mt451 = getattr(mt451, "mt", {}).get(451) if mt451 is not None else None
    if getattr(mt451, "_nsub", None) in (4, 5, 11):
        # A radioactive decay (NSUB=4) or fission yield (NSUB=5,
        # 11) evaluation: one nuclide and how it decays or what its
        # fission leaves, which GNDS writes as a standalone PoPs.
        from kika.endf.model_adapter.decay_sublibrary import (
            decodeDecaySublibrary, decodeFissionYieldSublibrary)
        decode = decodeDecaySublibrary if mt451._nsub == 4 else decodeFissionYieldSublibrary
        pops, report = decode(endf, sourcePath=path)
        _noteUnparsedMFs(path, endf, report)
        pops.report = report
        return pops
    if getattr(mt451, "_nsub", None) == 6:
        # An atomic relaxation evaluation (MF28): the element's subshells and
        # how a vacancy in each is filled, which GNDS writes as a standalone PoPs.
        from kika.endf.model_adapter.photoatomic import decodeRelaxationSublibrary, keepMF1Spelling
        pops, report = decodeRelaxationSublibrary(endf, sourcePath=path)
        keepMF1Spelling(pops.provenance, pops.styles, path)
        _noteUnparsedMFs(path, endf, report)
        pops.report = report
        return pops
    suite, report = decodeReactionSuite(endf)
    if getattr(mt451, "_nsub", None) in (3, 113):
        # A photo-atomic or electro-atomic tape: keep how it spells its numbers
        # (the B-VIII.1 sublibraries are not canonical), so it writes back as read.
        from kika.endf.model_adapter.decay_sublibrary import _keepTapeConventions
        from kika.endf.model_adapter.photoatomic import keepMF1Spelling, keepPhotoatomicSpelling
        keepPhotoatomicSpelling(suite, path)
        if suite.provenance is not None:
            _keepTapeConventions(suite.provenance, mt451, path)
            keepMF1Spelling(suite.provenance, suite.styles, path)

    decoded = ()
    if covariances:
        present = tuple(mf for mf in COVARIANCE_MF if mf in getattr(endf, "mf", {}))
        if present:
            suite.covarianceSuite, report = decodeCovarianceSuite(
                endf, report, evaluation=suite.evaluation,
                target=suite.target,
                reactionSuite=suite,
                checks=checks,
            )
            decoded = present

    _noteUnparsedMFs(path, endf, report)
    _dropRedirectsWeActedOn(report, decoded)
    suite.report = report
    return suite


def _readGnds(path, covariances: bool):
    """The GNDS door. One file in, and optionally the sibling it names.

    **The covariance suite is a second file**, which is the one way this door
    differs from the ENDF one. §14.1.1's ``externalFiles`` gives its relative
    path and its SHA-1; the reader resolves the path against *this* file's
    directory and checks the digest. Every failure along the way — the sibling
    missing, the digest not matching, the file turning out not to be a
    ``covarianceSuite`` — is an entry in the report and not an exception,
    because a user handed one half of a pair is in a normal situation and their
    cross sections are still perfectly readable.

    The two documents are handed to each other: the covariance reader gets this
    file back under the label *its own* ``externalFiles`` uses for it, so the
    ``$reactions#…`` hrefs on every ``rowData`` resolve. Without that, reading
    the pair together would produce exactly the report a covariance file read
    alone produces, and the "which cross section is this about" link would be
    lost with both files in hand.
    """
    from kika.gnds.covariances import readCovarianceSuite
    from kika.gnds.decode import readReactionSuite
    from kika.gnds.xpath import Document, readExternalFiles

    document = Document.parse(path)
    if document.root.tag == "fissionFragmentData":
        # FUDGE's neutron-induced fission yields.
        from kika.gnds.fission_yields import readFissionFragmentDataDocument
        data, _ = readFissionFragmentDataDocument(document)
        return data
    if document.root.tag == "PoPs":
        # A decay evaluation: a standalone PoPs, no reactionSuite.
        from kika.gnds.decay import readPoPsDocument
        pops, _ = readPoPsDocument(document)
        return pops
    suite, report = readReactionSuite(document)
    if covariances:
        _attachGndsCovariances(document, suite, report,
                               readCovarianceSuite, Document, readExternalFiles)
    suite.report = report
    return suite


def _attachGndsCovariances(document, suite, report,
                           readCovarianceSuite, Document, readExternalFiles):
    for entry in suite.externalFiles:
        resolved = None
        if document.path is not None:
            resolved = (document.path.parent / entry.path).resolve()
        if resolved is None or not resolved.is_file():
            report.lost(
                f"externalFile {entry.label!r} names {entry.path}, which is not "
                f"beside {getattr(document.path, 'name', 'this file')}; its "
                f"covariances were not read"
            )
            continue

        sibling = Document.parse(resolved)
        if sibling.root.tag != "covarianceSuite":
            report.warn(
                f"externalFile {entry.label!r} is a <{sibling.root.tag}>, not a "
                f"<covarianceSuite>; it was not read"
            )
            continue

        # The label the *sibling* uses for this file, so its own hrefs resolve.
        back = {
            other.label: document
            for other in readExternalFiles(sibling.root)
            if document.path is not None
            and (resolved.parent / other.path).resolve() == document.path.resolve()
        }
        suite.covarianceSuite, _ = readCovarianceSuite(sibling, back, report)
        from kika.gnds import (covariance_frames, fission_chances, fission_production,
                               gas_production)
        covariance_frames.restore(suite)
        fission_chances.raiseCovarianceLinks(suite)
        gas_production.raiseCovarianceLinks(suite)
        fission_production.raiseCovarianceLinks(suite)
        return


def _readG4ndl(path, target):
    from kika.g4ndl import open as openLibrary
    from kika.tsl.g4ndl import g4ndl_thermal_root, list_g4ndl_thermal

    # A thermal material (``h_water``) of the ThermalScattering folder: a TSL
    # suite at every temperature the folder holds.
    thermal = g4ndl_thermal_root(path)
    if thermal is not None and isinstance(target, str) and target in list_g4ndl_thermal(thermal):
        from kika.tsl.g4ndl import read_g4ndl_thermal
        from kika.tsl.processed import processed_suite
        suite, _report = processed_suite(read_g4ndl_thermal(thermal, target))
        return suite

    # No covariances to follow: nominal G4NDL carries none.
    return openLibrary(path).read(target)


def _readAce(path):
    from kika.ace.model_adapter.decode import decodeAce
    from kika.ace.parsers.parse_ace import read_ace

    if _looksLikeAceThermal(_headLines(path, 1)):
        # A thermal table (``.NNt``): S(alpha,beta) processed by ACER, a TSL suite.
        from kika.tsl.ace import read_ace_thermal
        from kika.tsl.processed import processed_suite
        suite, _report = processed_suite(read_ace_thermal(path))
        return suite

    ace = read_ace(str(path))
    from kika.ace.classes.photoatomic import PhotoatomicAce
    if isinstance(ace, PhotoatomicAce):
        # Photon interaction data has no home in the ReactionSuite yet (GNDS
        # would put it in a photo-atomic suite of its own), and decodeAce
        # reads neutron blocks. Handing back the decoded table is honest;
        # forcing it into a suite would not be.
        return ace
    suite, report = decodeAce(ace)
    suite.report = report
    return suite


def _noteUnreadSections(lines, endf, report) -> None:
    """Report each section on the tape whose parser refused it; until here it is only logged."""
    onTape = {line[70:75] for line in lines if line[72:75].strip() not in ("", "0")}
    for key in sorted(onTape):
        if not (key[:2].strip().isdigit() and key[2:].strip().isdigit()):
            continue
        mf, mt = int(key[:2]), int(key[2:])
        parsed = getattr(endf, "mf", {}).get(mf)
        said = f"MF{mf}/MT{mt} is on the tape and could not be read"
        if parsed is None or mt in parsed.mt or any(said in loss for loss in report.losses):
            continue
        why = (getattr(parsed, "parse_errors", None) or {}).get(mt)
        report.lost(f"{said}{f' ({why})' if why else ''}; nothing in this suite reflects it",
                    unaffectedScopes=("cross-sections",) if mf not in (2, 3) else ())


def _noteUnparsedMFs(path, endf, report) -> None:
    """Record MFs the *tape* carries that no parser touched.

    Without this the report is silent about them, and silence reads as "nothing
    was lost". ``endf.mf`` holds only the MFs that had a registered parser —
    ``parse_endf.py`` computes ``skipped_mfs`` and drops it into a log line
    nobody reads — so the question "did this tape have an MF12?" cannot be
    answered from the parsed object at all. The tape is rescanned here with the
    same helper the parser uses, so the two can never disagree.
    """
    try:
        from kika.endf.parsers.parse_endf import _scan_available_mf
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
        onTape = set(_scan_available_mf(lines))
    except Exception as exc:                                  # noqa: BLE001
        report.warn(f"could not rescan {path} for unparsed MF sections: {exc}")
        return
    _noteUnreadSections(lines, endf, report)
    for mf in sorted(onTape - set(getattr(endf, "mf", {}))):
        # MF2 and MF3 have parsers whatever else is on the tape, so an unread
        # MF is never one that states a cross section kika reconstructs.
        report.unsupportedNode(
            f"MF{mf} is on the tape and kika has no parser for it; it was never "
            f"read, so nothing in this suite reflects it",
            unaffectedScopes=("cross-sections",) if mf not in (2, 3) else ())


def _dropRedirectsWeActedOn(report, decodedCovarianceMFs) -> None:
    """Remove the "call decodeCovarianceSuite for it" notices we then obeyed.

    ``decodeReactionSuite`` files each covariance MF under ``unsupported`` with a
    note saying it belongs to the covarianceSuite instead (see
    ``kika/endf/model_adapter/decode.py``, the ``present & SUPPORTED_MF`` loop).
    That is correct for a bare ``decodeReactionSuite`` call. It is *false* by the
    time this door returns, because the door has decoded them and hung the result
    on ``suite.covarianceSuite``.

    Leaving them would make ``report.isClean`` false — and the repr shout
    "3 unsupported" — for every ordinary covariance tape, which is precisely how
    a report trains its reader to ignore it. Only the notices for MFs actually
    decoded are dropped; a tape read with ``covariances=False`` keeps all of them.
    """
    if not decodedCovarianceMFs:
        return
    prefixes = tuple(f"MF{mf} is present and parsed;" for mf in decodedCovarianceMFs)
    report.unsupported[:] = [
        entry for entry in report.unsupported if not entry.startswith(prefixes)
    ]
    report.scopeExclusions[:] = [
        entry for entry in report.scopeExclusions if not entry["message"].startswith(prefixes)
    ]
