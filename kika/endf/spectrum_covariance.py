"""The covariances of the energy spectra of a processing run (File 35)."""
from __future__ import annotations

import re
import warnings

import numpy as np

import kika
from kika.nuclear_data.model import CovarianceMatrix

from ..processing.covariances.spectra import SpectrumCovariance
from .group_averages import GroupAverages, ends_of

__all__ = ["spectrum_covariance"]


def spectrum_covariance(run, temperature: float) -> SpectrumCovariance:
    """What :meth:`~kika.endf.EndfProcessing.spectrum_covariance` gives."""
    found, notes = (_of_suite if run.source_format == "gnds" else _of_tape)(run)
    suite = run._shared_suite(category="covariance-failed")[0] if found else None
    sections = run.cross_sections(temperature) if found else {}
    stated = {}
    for mt, ranges in found.items():
        try:
            GroupAverages(suite, sections, [1.0, 2.0], kika.processing.groups.Weight.constant()).spectrum(mt)
            stated[mt] = _checked(ranges)
        except (KeyError, ValueError) as error:
            notes.append(f"MF35/MT{mt} is not given: {error}")
    return SpectrumCovariance(stated, lambda mt, edges, weight, bounds: GroupAverages(suite, sections, edges, weight).spectrum(mt, "n", bounds),
                              temperature, notes, ends_of(sections))


def _of_tape(run):
    """``{MT: [(low, high, bounds, matrix), ...]}`` of a tape, and what is not read."""
    from .read_endf import read_endf

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"MF\d+ not found")
        file = read_endf(str(run.reconstruction.path), mf_numbers=[1, 35]).mf.get(35)
    out, notes = {}, [f"MF35/MT{mt} cannot be read: {why}" for mt, why in (getattr(file, "parse_errors", None) or {}).items()]
    for mt, section in getattr(file, "mt", {}).items():
        odd = sorted({int(s.lb) for s in section.subsections} - {7})
        if odd:
            notes.append(f"MF35/MT{mt} is not given: LB={odd[0]}, where the format has only LB=7")
            continue
        out[int(mt)] = [(float(s.e1), float(s.e2), np.asarray(s.boundaries, dtype=float), np.asarray(s.matrix(), dtype=float)) for s in section.subsections]
    return out, notes


def _of_suite(run):
    """The same of an evaluation in GNDS. Its numbers are probabilities, as those of the tapes they come from."""
    covariances, out, notes = kika.read(str(run.reconstruction.path), format="gnds").covarianceSuite, {}, []
    for section in covariances.covarianceSections if covariances is not None else ():
        mf, mt = map(int, re.split("[/,]", str(section.rowData.ENDF_MFMT or "0,0")))
        if mf != 35:
            continue
        band, form = section.rowData.incidentEnergyBand, section.form
        if band is None or section.columnData is not None or not isinstance(form, CovarianceMatrix) or form.isRelative:
            notes.append(f"{section.label} is not given: only an absolute matrix for one range of incident energies is read")
            continue
        out.setdefault(mt, []).append((*map(float, band), np.asarray(form.rowGrid, dtype=float), np.asarray(form.matrix, dtype=float)))
    return out, notes


def _checked(ranges):
    ranges = sorted(ranges, key=lambda r: r[:2])
    for low, high, bounds, matrix in ranges:
        if not 0 <= low <= high or high == 0:
            raise ValueError(f"a range of incident energies from {low:g} to {high:g} eV")
        if bounds.size < 2 or np.any(np.diff(bounds) <= 0) or matrix.shape != (bounds.size - 1,) * 2:
            raise ValueError(f"the mesh of the range from {low:g} to {high:g} eV does not increase or is not that of its matrix")
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"the matrix of the range from {low:g} to {high:g} eV has entries that are not numbers")
    if any(after[0] < before[1] for before, after in zip(ranges, ranges[1:])):
        raise ValueError("two of its ranges of incident energies have energies in common")
    return ranges
