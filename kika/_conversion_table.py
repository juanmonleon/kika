"""``kika.conversion_table()`` -- what kika turns into what, stated once.

:func:`kika.conversion_plan` refuses with it and the KIKA app draws it, so a pair that starts to
work is changed here and nowhere else. ``kika/tests/test_conversion_table.py`` runs the pairs.
"""
from __future__ import annotations

from typing import List

__all__ = ["conversion_table"]

#: One order for the rows and the columns, so that a format meets itself on the diagonal.
NEUTRON_FORMATS = ("endf", "gnds", "pendf", "ace", "hdf5", "g4ndl", "covariance", "multigroup")
THERMAL_FORMATS = ("endf", "gnds", "ace", "hdf5", "g4ndl")

_NO_MAT = "The processed file does not hold what an ENDF-6 evaluation needs"
_NEEDS_EVALUATION = "Needs its evaluation too, for the angles and energies"
_NO_COVARIANCES = "The processed file does not hold the covariances of its evaluation"
_NO_TRANSFER = "For deterministic transport: kika averages the cross sections, not yet the scattering from group to group"
_ZERO_KELVIN = "G4NDL holds cross sections at 0 K, and Doppler broadening cannot be undone; start from the evaluation"
_NOT_A_SOURCE = "Group averages cannot be turned back into point data"
_ONLY_COVARIANCES = "Covariances alone, not the data they are of"
_PROCESSED = "The processed data, as they are"

_T, _GROUPS = ("temperature",), ("temperature", "groups", "flux")

#: ``(source, target): (how, note, what it asks for)``. A pair left out is ``unavailable``.
_NEUTRON = {
    ("endf", "gnds"): ("direct", "", ()),
    ("gnds", "endf"): ("direct", "", ()),
    **{(source, target): ("processed", "", _T) for source in ("endf", "gnds") for target in ("pendf", "ace", "hdf5")},
    **{(source, "g4ndl"): ("processed", "Reconstructed at 0 K", ()) for source in ("endf", "gnds")},
    **{(source, "covariance"): ("processed", "In energy groups", _GROUPS) for source in ("endf", "gnds")},
    **{(source, "gnds"): ("direct", _PROCESSED, ()) for source in ("pendf", "ace", "hdf5", "g4ndl")},
    **{("g4ndl", target): ("processed", "Broadened from 0 K", _T) for target in ("pendf", "ace", "hdf5")},
    **{(source, "pendf"): ("direct", "The cross sections only", ()) for source in ("ace", "hdf5")},
    ("ace", "hdf5"): ("direct", "At the temperature of the table", ()),
    ("hdf5", "ace"): ("direct", "At one of the temperatures in the file", _T),
    **{("pendf", target): ("processed", _NEEDS_EVALUATION, ("evaluation", *_T)) for target in ("ace", "hdf5")},
    ("pendf", "g4ndl"): ("processed", _NEEDS_EVALUATION, ("evaluation",)),
    **{(source, "multigroup"): ("planned", _NO_TRANSFER, ()) for source in ("endf", "gnds", "pendf", "ace", "hdf5", "g4ndl")},
}
_NEUTRON_REASONS = {
    **{(source, "endf"): _NO_MAT for source in ("ace", "hdf5", "g4ndl")},
    ("pendf", "endf"): "A PENDF is an ENDF-6 tape already, with its resonances reconstructed",
    **{(source, "g4ndl"): _ZERO_KELVIN for source in ("ace", "hdf5")},
    **{(source, "covariance"): _NO_COVARIANCES for source in ("pendf", "ace", "hdf5", "g4ndl")},
    **{("covariance", target): _ONLY_COVARIANCES for target in NEUTRON_FORMATS},
    **{("multigroup", target): _NOT_A_SOURCE for target in NEUTRON_FORMATS},
}
_THERMAL = {
    ("endf", "gnds"): ("direct", "", ()),
    ("gnds", "endf"): ("direct", "", ()),
    **{(source, target): ("processed", "", _T) for source in ("endf", "gnds") for target in ("ace", "hdf5", "g4ndl")},
    **{(source, "gnds"): ("direct", _PROCESSED, ()) for source in ("ace", "hdf5", "g4ndl")},
    **{("ace", target): ("direct", "At the temperature of the table", ()) for target in ("hdf5", "g4ndl")},
    **{(source, "ace"): ("direct", "At one of the temperatures in the file", _T) for source in ("hdf5", "g4ndl")},
    ("hdf5", "g4ndl"): ("direct", "At every temperature in the file", ()),
    ("g4ndl", "hdf5"): ("direct", "At every temperature in the file", ()),
}
_THERMAL_REASONS = {(source, "endf"): _NO_MAT for source in ("ace", "hdf5", "g4ndl")}

_KINDS = {"neutron": (NEUTRON_FORMATS, _NEUTRON, _NEUTRON_REASONS),
          "thermal": (THERMAL_FORMATS, _THERMAL, _THERMAL_REASONS)}


def conversion_table(kind: str = "neutron") -> List[dict]:
    """What kika turns each format into, and what it asks for.

    Parameters
    ----------
    kind
        ``"neutron"`` for incident-neutron evaluations, ``"thermal"`` for thermal
        scattering laws.

    Returns
    -------
    list of dict
        One entry per pair of different formats, by rows, with the formats of the rows and
        of the columns in the same order: ``source`` and ``target`` (``"endf"``, ``"gnds"``,
        ``"pendf"``, ``"ace"``, ``"hdf5"``, ``"g4ndl"``, ``"covariance"``, the matrices in energy
        groups, and ``"multigroup"``, a library for deterministic transport); ``how``;
        ``note``, one line about the pair, often empty; and ``asks``, what has to be
        chosen (``"temperature"``, ``"groups"``, ``"flux"``) or given (``"evaluation"``, the one
        a PENDF was made from). ``how`` is ``"direct"`` when
        :func:`kika.convert` rewrites the data as they are, ``"processed"`` when they are
        computed first (:func:`kika.process`, or :func:`kika.convert` for neutron G4NDL),
        ``"planned"`` when kika does not do it yet and ``"unavailable"`` when the source
        does not hold what the target needs.

    Raises
    ------
    ValueError
        If *kind* is neither of the two.
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be 'neutron' or 'thermal', got {kind!r}")
    formats = _KINDS[kind][0]
    return [_pair(kind, source, target) for source in formats for target in formats if source != target]


def _pair(kind: str, source: str, target: str) -> dict:
    _, pairs, reasons = _KINDS[kind]
    how, note, asks = pairs.get((source, target)) or ("unavailable", reasons.get((source, target), ""), ())
    return dict(source=source, target=target, how=how, note=note, asks=list(asks))
