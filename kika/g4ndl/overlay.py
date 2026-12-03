"""One isotope's files as a set to apply to a working copy of a G4NDL library.

Geant4 reads every neutron file under the one ``G4NEUTRONHPDATA`` root, so a
realisation of one isotope has to sit inside a whole library to be used. Making
a whole library per realisation costs a copy (or one hard link per file, and
NTFS allows 1024 links per file) each time. Here a realisation is only the
isotope's files plus a manifest (:func:`write_overlay`), and a working copy of
the base, made once per concurrent Geant4 job (:func:`prepare_workspace`), is
switched from one realisation to the next by :func:`apply_overlay`.

:func:`apply_overlay` depends on the working copy and the overlay only, not on
what was applied before or whether that finished. The first time it touches a
file it keeps the copy's own version under ``.kika/pristine``; every call puts
those back before applying, writes through a temporary file and
``os.replace`` (so a copy made of links to the base cannot write through to
it), and refuses a copy whose files are not the ones the overlay's base had.
A lock file held during the call keeps two calls on one copy apart, and the
operating system releases it if the process dies. Geant4 itself must still get
one working copy per concurrent job: a copy switched while a job reads it
gives that job a mixture.
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import stat
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from kika.g4ndl.library import PROCESSES, G4NDLLibrary
from kika.g4ndl.patch import (MANIFEST_NAME, _encode, _inside, _kikaVersion, _plan, _readBack,
                              _sha256, _sourceOf)

__all__ = ["OverlayResult", "write_overlay", "prepare_workspace", "apply_overlay",
           "reset_workspace", "applied_overlay"]

STATE_DIR = ".kika"
_PRISTINE = "pristine"
_STATE = "state.json"
_LOCK = "lock"
_TOOL = "kika.g4ndl.write_overlay"


@dataclass
class OverlayResult:
    """What :func:`write_overlay` produced.

    Attributes
    ----------
    output : pathlib.Path
        The overlay directory, absolute.
    target : str
        The isotope, as ``str`` of its key (``"Pb208"``).
    files : dict of str to str or None
        Each file written, relative to a library root with ``/`` separators,
        mapped to the base file it replaces or ``None``.
    removed : list of str
        The base's files of the isotope that applying the overlay deletes: the
        other variant (``.z`` or plain) of a written file, and the files of
        channels the suite does not have.
    manifest : pathlib.Path
        The ``kika_manifest.json`` of the overlay.
    report : object
        The :class:`~kika.nuclear_data.model.conversion.ConversionReport` of the write.
    """

    output: Path
    target: str
    files: Dict[str, Optional[str]] = field(default_factory=dict)
    removed: List[str] = field(default_factory=list)
    manifest: Optional[Path] = None
    report: object = None


def write_overlay(base_library, suite, output, *, processes: Optional[Sequence[str]] = None,
                  compressed: Optional[bool] = None, overwrite: bool = False,
                  crossSectionLabel: Optional[str] = None, angularLabel: str = "eval",
                  targetMass: Optional[float] = None, header="keep") -> OverlayResult:
    """Write ``suite``'s files for ``base_library`` into ``output``, and nothing else.

    ``output`` gets the files :func:`~kika.g4ndl.patch_isotope` would write into a
    copy of the base (same names, variant and checks, read back before the
    overlay is kept) laid out as in a library, plus ``kika_manifest.json``: the
    base, and the SHA-256 of every file written, of every base file it replaces
    and of every base file it removes. :func:`apply_overlay` puts it on a
    working copy of that base.

    Parameters
    ----------
    base_library
        The G4NDL root the overlay is for. Read only.
    suite
        The isotope to write; its target names the files.
    output
        A new directory, or one this function wrote before when ``overwrite``.
        It must not be inside the base, nor the base inside it.
    processes, compressed, crossSectionLabel, angularLabel, targetMass, header
        As in :func:`~kika.g4ndl.patch_isotope`.
    overwrite
        Replace an earlier overlay at ``output`` (recognised by its manifest).

    Returns
    -------
    OverlayResult

    Raises
    ------
    ValueError
        If ``processes`` is empty or unknown, or ``output`` and the base overlap.
    FileExistsError
        If ``output`` exists and ``overwrite`` is false, or it is not an overlay.
    RuntimeError
        If the written files do not read back to what was encoded.
    """
    from kika.g4ndl.encode import suiteProcesses, writeSuite

    wanted = suiteProcesses(suite) if processes is None else list(processes)
    if not wanted or set(wanted) - set(PROCESSES):
        raise ValueError(f"processes must be a non-empty subset of {tuple(PROCESSES)}, "
                         f"got {wanted!r}")
    base = Path(base_library).resolve()
    output = Path(output).resolve()
    baseLib = G4NDLLibrary(base)
    if output == base or _inside(output, base) or _inside(base, output):
        raise ValueError(f"output {output} and base {base} must be separate trees")
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists; pass overwrite=True to replace an overlay")
        if _readManifest(output).get("tool") != _TOOL:
            raise FileExistsError(f"{output} exists and is not an overlay kika wrote")

    encoded = _encode(suite, wanted, crossSectionLabel=crossSectionLabel,
                      angularLabel=angularLabel, targetMass=targetMass, header=header)
    key, _located, compressed, elementName, skip, written = _plan(
        baseLib, base, suite, wanted, encoded, compressed)
    removed = sorted(p for p in skip if p not in written and (base / p).is_file())

    tmp = output.parent / f".{output.name}.kika-tmp-{uuid.uuid4().hex[:8]}"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = writeSuite(suite, tmp, processes=wanted, compressed=compressed,
                            crossSectionLabel=crossSectionLabel, angularLabel=angularLabel,
                            targetMass=targetMass, header=header, elementName=elementName)
        present = {p.relative_to(tmp).as_posix() for p in tmp.rglob("*") if p.is_file()}
        if present != set(written):
            raise RuntimeError(f"write_overlay wrote {sorted(present ^ set(written))[:5]} "
                               f"outside the planned files of {key}")
        diffs = _readBack(G4NDLLibrary(tmp), key, encoded)
        if diffs:
            raise RuntimeError(f"the overlay of {key} does not read back: {diffs[:5]}")
        fs = encoded.get("Elastic/FS")
        manifest = {
            "tool": _TOOL,
            "kika": _kikaVersion(),
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "base_library": str(base),
            "target": str(key),
            "processes": wanted,
            "compressed": bool(compressed),
            "crossSectionLabel": crossSectionLabel or "recon",
            "angularLabel": angularLabel,
            "targetMass": fs.targetMass if fs is not None else targetMass,
            "source": _sourceOf(suite),
            "files": [{"path": new, "sha256": _sha256(tmp / new), "replaces": old,
                       "replaces_sha256": _sha256(base / old) if old else None}
                      for new, old in written.items()],
            "removed": [{"path": rel, "sha256": _sha256(base / rel)} for rel in removed],
            "report": {"warnings": report.warnings, "losses": report.losses,
                       "approximations": report.approximations,
                       "unsupported": report.unsupported},
        }
        (tmp / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if output.exists():
            trash = output.parent / f".{output.name}.kika-old-{uuid.uuid4().hex[:8]}"
            os.replace(output, trash)
            os.replace(tmp, output)
            shutil.rmtree(trash)
        else:
            os.replace(tmp, output)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp)
        raise
    return OverlayResult(output=output, target=str(key), files=dict(written), removed=removed,
                         manifest=output / MANIFEST_NAME, report=report)


def prepare_workspace(base_library, root) -> Path:
    """Copy ``base_library`` to ``root``, a new directory, as a working copy for :func:`apply_overlay`.

    A plain copy (about 0.7 GB for JEFF-4.0), made once per concurrent Geant4
    job. Its files are made writable; the base is not touched.

    Raises
    ------
    FileExistsError
        If ``root`` exists.
    ValueError
        If ``root`` and the base overlap.
    """
    base = Path(base_library).resolve()
    root = Path(root).resolve()
    G4NDLLibrary(base)
    if root == base or _inside(root, base) or _inside(base, root):
        raise ValueError(f"workspace {root} and base {base} must be separate trees")
    if root.exists():
        raise FileExistsError(f"{root} exists")
    shutil.copytree(base, root, copy_function=shutil.copyfile)
    (root / STATE_DIR / _PRISTINE).mkdir(parents=True)
    _writeState(root, {"base_library": str(base), "pristine": {}, "applied": None})
    return root


def apply_overlay(root, overlay) -> dict:
    """Make the working copy ``root`` the base with ``overlay`` applied, whatever ``root`` held.

    First every file an earlier overlay touched is put back as the copy had it
    (kept under ``.kika/pristine`` the first time it was touched), so a call
    left unfinished by a killed process does no harm. Then the overlay's files
    are written (through a temporary file and ``os.replace``) and the base files
    it removes are deleted. Every file touched is checked against the SHA-256
    the overlay recorded for its base.

    Parameters
    ----------
    root
        A working copy of the overlay's base (:func:`prepare_workspace`, or any
        copy of the base: the ``.kika`` folder is made on first use).
    overlay
        A directory :func:`write_overlay` wrote.

    Returns
    -------
    dict
        The state recorded in ``root/.kika/state.json``: ``applied`` (the
        overlay's path and the SHA-256 of its manifest) and ``pristine``.

    Raises
    ------
    ValueError
        If ``overlay`` is not one, its files do not match its manifest, or a
        file of ``root`` it touches is not the one its base had.
    RuntimeError
        If another process is applying an overlay to ``root``.
    """
    root = Path(root).resolve()
    overlay = Path(overlay).resolve()
    manifest = _readManifest(overlay)
    if manifest.get("tool") != _TOOL:
        raise ValueError(f"{overlay} is not an overlay written by {_TOOL}")
    for entry in manifest["files"]:
        if _sha256(overlay / entry["path"]) != entry["sha256"]:
            raise ValueError(f"{overlay / entry['path']} is not the file its manifest records")
    expected: Dict[str, Optional[str]] = {}
    for entry in manifest["files"]:
        if entry["replaces"]:
            expected[entry["replaces"]] = entry["replaces_sha256"]
        expected.setdefault(entry["path"], None)
    for entry in manifest["removed"]:
        expected[entry["path"]] = entry["sha256"]

    with _Lock(root):
        state = _revert(root)
        for rel, sha in expected.items():
            if rel in state["pristine"]:
                if sha is not None and state["pristine"][rel] != sha:
                    raise ValueError(f"{root / rel} is not the file {overlay}'s base has")
                continue
            target = root / rel
            if target.is_file():
                current = _sha256(target)
                if sha is not None and current != sha:
                    raise ValueError(f"{target} is not the file {overlay}'s base has: "
                                     f"this working copy is not a copy of {manifest['base_library']}")
                keep = root / STATE_DIR / _PRISTINE / rel
                keep.parent.mkdir(parents=True, exist_ok=True)
                _copyAtomically(target, keep)
                state["pristine"][rel] = current
            else:
                if sha is not None:
                    raise ValueError(f"{target} is missing: this working copy is not a copy of "
                                     f"{manifest['base_library']}")
                state["pristine"][rel] = None
        state["applied"] = {"overlay": str(overlay), "manifest_sha256": _sha256(
            overlay / MANIFEST_NAME), "complete": False}
        _writeState(root, state)

        for entry in manifest["removed"]:
            _remove(root / entry["path"])
        for entry in manifest["files"]:
            if entry["replaces"] and entry["replaces"] != entry["path"]:
                _remove(root / entry["replaces"])
            _copyAtomically(overlay / entry["path"], root / entry["path"])
            if _sha256(root / entry["path"]) != entry["sha256"]:
                raise RuntimeError(f"{root / entry['path']} did not take the overlay's file")
        state["applied"]["complete"] = True
        _writeState(root, state)
    return state


def reset_workspace(root) -> dict:
    """Put back every file an overlay touched in ``root``, as the copy had it."""
    root = Path(root).resolve()
    with _Lock(root):
        return _revert(root)


def applied_overlay(root) -> Optional[dict]:
    """What ``root`` holds: ``{"overlay", "manifest_sha256", "complete"}``, or ``None`` for the base."""
    return _readState(Path(root).resolve()).get("applied")


def _readManifest(directory: Path) -> dict:
    path = directory / MANIFEST_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _readState(root: Path) -> dict:
    path = root / STATE_DIR / _STATE
    if not path.is_file():
        return {"pristine": {}, "applied": None}
    return json.loads(path.read_text(encoding="utf-8"))


def _writeState(root: Path, state: dict) -> None:
    folder = root / STATE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{_STATE}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, folder / _STATE)


def _revert(root: Path) -> dict:
    state = _readState(root)
    for rel, sha in state["pristine"].items():
        target = root / rel
        if sha is None:
            _remove(target)
        elif not (target.is_file() and _sha256(target) == sha):
            _copyAtomically(root / STATE_DIR / _PRISTINE / rel, target)
    state["applied"] = None
    _writeState(root, state)
    return state


def _remove(path: Path) -> None:
    if path.is_file():
        os.chmod(path, os.stat(path).st_mode | stat.S_IWRITE)
        os.remove(path)


def _copyAtomically(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    shutil.copyfile(source, tmp)
    if target.exists():
        os.chmod(target, os.stat(target).st_mode | stat.S_IWRITE)
    os.replace(tmp, target)


class _Lock:
    """An exclusive lock on ``root/.kika/lock``, released by the OS if the process dies."""

    def __init__(self, root: Path):
        self.path = root / STATE_DIR / _LOCK
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise RuntimeError(f"another process is applying an overlay to {self.path.parent.parent}")
        return self

    def __exit__(self, *exc):
        try:
            if sys.platform == "win32":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
        return False
