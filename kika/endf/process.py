"""Process an ENDF-6 neutron tape in stages: reconstruct, broaden, URR tables, heating.

The staged counterpart of :func:`kika.endf.reconstruct_endf`, for an
application that walks a user through what NJOY does to a neutron tape:

    from kika.endf import inspect_endf_processing, process_endf, ProcessingPlan
    inspect_endf_processing("n-079_Au_197.endf")        # MF1/MF2 only; what applies
    run = process_endf("n-079_Au_197.endf", ProcessingPlan(temperatures=(293.6, 600)))
    run.stages                                          # done / skipped / rejected, each
    run.cross_sections(600)                             # {MT: (E, sigma)} at 600 K
    run.probability_tables[600]["elastic"]              # URR bands
    run.group_averages("VITAMINJ175", Weight.slowing_down(), 600).cross_section(102).average
    run.cross_section_covariance(600).groups("VITAMINJ175", Weight.slowing_down()).relative_deviation(102)
    run.report_document().save("Au197.html")

Stages, in order, with the names ``progress(stage, fraction)`` receives:
``read``, ``decode``, ``reconstruct``, ``broaden:<T>`` (one per temperature,
``T`` formatted ``%g``; the temperatures run in parallel, so their calls
interleave), ``urr``, ``heating``; ``write`` from :meth:`EndfProcessing.write_pendf`.
``fraction`` is ``None`` when a stage starts and then a float in (0, 1].

Failure contract. ``read``, ``decode`` and ``reconstruct`` raise exactly as
``reconstruct_endf`` does (``UnsupportedResonanceError`` /
``ReconstructionConvergenceError``, ``category`` in
``kika.processing.REJECTION_CATEGORIES``): without the 0 K cross sections there
is nothing to show. The later stages raise only when a worker process dies
(a fault of the run, not of the material): a stage the material does
not admit is ``rejected`` with a category of
:data:`PROCESSING_REJECTION_CATEGORIES`, one that does not apply is
``skipped``, and every earlier result is kept. URR tables that miss their
statistical error (``urr-target-not-reached``), that a negative MF3
background makes impossible (``urr-negative-background``), or whose resonance part
goes below zero (``urr-negative-resonance``) reject the stage and stop
:meth:`EndfProcessing.write_pendf`, ``write_ace`` and ``write_hdf5``: no file
of the material goes out without them.

The pieces are kika's own and are the ones the OpenMC HDF5 writer uses
(:mod:`kika.hdf5.processing`): free-gas broadening over the whole range of the
evaluation (or up to ``thnmax``, with the 0 K values above it), and PURR's
probability tables.
Heating is MT301 (the photons carried away) and MT444 at every temperature,
when the plan asks for it (``heating=True``).

Outputs, each appending its own ``write`` stage: :meth:`EndfProcessing.write_pendf`
(one material per temperature, MF2/MT153 where there are URR tables, MT301 and
MT444 when the heating stage ran), :meth:`EndfProcessing.write_hdf5` (OpenMC),
:meth:`EndfProcessing.write_ace` (one continuous-energy table per temperature),
:meth:`EndfProcessing.write_dosimetry_ace` (``.NNy`` tables) and
:meth:`EndfProcessing.write_gnds` (eval, recon and one ``heated`` style per
temperature). A failed output raises
:class:`ProcessingOutputError` and leaves any existing file in place.
"""
from __future__ import annotations

import copy
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, field
from functools import partial
from numbers import Real
from pathlib import Path
from typing import Callable

import numpy as np

Progress = Callable[[str, "float | None"], None]


class ProcessingOutputError(ValueError):
    """An output of :class:`EndfProcessing` could not be written.

    A ``ValueError`` whose ``category`` is a key of
    ``PROCESSING_REJECTION_CATEGORIES`` (the dictionary of sentences in
    ``kika.endf.process``). The ``write_*`` methods also record the failure as
    a ``rejected`` write stage with the same category. With ``ace-table-exists``
    the table file has already replaced any file of that name: only the xsdir
    is unchanged, and the tables of earlier temperatures stay on disk.
    """

    def __init__(self, category, message):
        super().__init__(message)
        self.category = category

    def __reduce__(self):
        return (type(self), (self.category, str(self)))

#: Default temperature: room temperature as the official libraries state it.
DEFAULT_TEMPERATURES = (293.6,)

#: Every category a ``rejected`` or ``skipped`` stage of :func:`process_endf`
#: can carry, with a sentence for the user. The reconstruction's own categories
#: (raised, or on ``write``) are ``kika.processing.REJECTION_CATEGORIES``.
#: Stable names: a change here is an API change.
PROCESSING_REJECTION_CATEGORIES = {
    # broaden (rejected)
    "doppler-unsupported-target":
        "The target is bound or a mixture; free-gas Doppler broadening does not apply to it.",
    "doppler-incomplete-coverage":
        "Some reactions cannot be broadened as independent partial cross sections "
        "(their sums are not fully described by the file).",
    "doppler-domain-not-covered":
        "The 0 K cross sections do not span the evaluated energy range, so the broadening "
        "has no complete source.",
    "doppler-budget-exhausted":
        "Doppler broadening ran out of its point or memory budget for this material.",
    "doppler-verification-failed":
        "The broadened cross sections failed kika's accuracy check, so they are not shown.",
    "doppler-unsupported":
        "This material uses data the Doppler broadening does not support.",
    "doppler-failed":
        "Doppler broadening stopped with an internal error.",
    # urr (skipped / rejected)
    "urr-absent": "The file has no unresolved resonance range; there are no probability tables to compute.",
    "urr-no-temperature": "Probability tables are computed at the requested temperatures, and none was requested.",
    "urr-unsupported": "The unresolved resonance parameters use data the probability-table method does not support.",
    "urr-failed": "The probability tables stopped with an internal error.",
    "urr-target-not-reached":
        "The probability tables did not reach their statistical error with the most ladders kika "
        "draws, so no PENDF, ACE or HDF5 file is written for this material.",
    "urr-negative-resonance":
        "A resonance part of the probability tables went below zero, a numerical fault of kika, so no "
        "PENDF, ACE or HDF5 file is written for this material.",
    "urr-negative-background":
        "A negative smooth background in the evaluation's MF3 makes a band of the probability tables "
        "impossible (a partial cross section below zero or a total not above zero), so no PENDF, ACE "
        "or HDF5 file is written for this material.",
    # heating (skipped / rejected)
    "heating-unsupported":
        "The evaluation has a fission without MF1/458, which says the heat of its fragments: MT301 and MT901 "
        "are not given. The damage (MT444) is.",
    "heating-distribution":
        "A distribution of the evaluation cannot be tabulated, and the heating needs every one of them.",
    "heating-failed": "The heating (KERMA and damage) stopped with an internal error.",
    # covariance (skipped / rejected)
    "covariance-absent": "The evaluation has no covariance of its resonance parameters (File 32).",
    "covariance-failed": "The covariance of the resonance parameters could not be read, or its derivatives "
        "did not pass their checks, so it is not given.",
    # write (ProcessingOutputError)
    "hdf5-needs-temperature":
        "An OpenMC HDF5 file needs at least one broadened temperature; process with one or more "
        "temperatures and broadening on.",
    "hdf5-failed": "The OpenMC HDF5 file could not be written.",
    "ace-needs-temperature":
        "An ACE table is at one broadened temperature; process with one or more temperatures and "
        "broadening on.",
    "ace-temperature-not-processed": "A temperature asked for in the ACE output was not broadened in this run.",
    "ace-table-exists":
        "The xsdir in the output directory already names this table; pass replace=True to overwrite it.",
    "ace-failed": "The ACE table could not be written, or did not read back as it was written.",
    "pendf-temperature-not-processed":
        "A temperature asked for in the PENDF was not broadened in this run.",
    "pendf-failed": "The PENDF could not be written, or did not read back as it was written.",
    "groups-failed": "The distributions of the evaluation could not be read, and the group averages need them.",
    "gnds-failed": "The GNDS file could not be written, or did not read back as it was written.",
}

#: The Doppler engine's categories (``DopplerInputError.category``) gathered
#: into the user-facing ones above. Anything else is ``doppler-unsupported``
#: (an ``UnsupportedDopplerError``) or ``doppler-failed``.
_DOPPLER_GROUPS = {
    "bound-target": "doppler-unsupported-target",
    "bound-or-mixture-target": "doppler-unsupported-target",
    "unsupported-target": "doppler-unsupported-target",
    "incomplete-coverage": "doppler-incomplete-coverage",
    "aggregate-without-graph": "doppler-incomplete-coverage",
    "incomplete-total-graph": "doppler-incomplete-coverage",
    "duplicate-source-leaf": "doppler-incomplete-coverage",
    "ambiguous-reaction": "doppler-incomplete-coverage",
    "domain-not-covered": "doppler-domain-not-covered",
    "invalid-domain": "doppler-domain-not-covered",
    "resources": "doppler-budget-exhausted",
    "tabulation-budget-exhausted": "doppler-budget-exhausted",
    "unresolvable-grid": "doppler-budget-exhausted",
    "table-verification-failed": "doppler-verification-failed",
    "reference-verification-failed": "doppler-verification-failed",
    "sum-not-closed": "doppler-verification-failed",
    "source-sum-not-closed": "doppler-verification-failed",
}


#: What a file written under ``heating=False`` leaves out (its write stage's ``omitted``).
NO_HEATING_ACE = ("KERMA and damage (the plan asked for no heating): ESZ's heating numbers are 0 and "
                  "there is no MT444, so a heating tally reads zero")
NO_HEATING_HDF5 = ("KERMA and damage (the plan asked for no heating): no MT301, MT444 or MT901, "
                   "so a heating tally has nothing to read")
#: What a file of a material with fission and no MF1/458 leaves out.
NO_KERMA_ACE = "KERMA (a fission without MF1/458 gives no heat of fission): ESZ's heating numbers are 0"
NO_KERMA_HDF5 = "KERMA (a fission without MF1/458 gives no heat of fission): no MT301 or MT901"


def _has_kerma(processed):
    return any(r.ENDF_MT == 301 for r in processed.productions)


@dataclass(frozen=True)
class ProcessingPlan:
    """What :func:`process_endf` does: the options of each stage, as a frozen dataclass.

    The defaults are what a user who touches nothing should get: the
    reconstruction as :func:`~kika.endf.reconstruct_endf` runs it, room
    temperature, broadening over the whole range of the evaluation, URR tables, no
    heating stage, and the KERMA and damage that the ACE and HDF5 files carry.
    The constructor raises ``ValueError`` for a temperature that is not finite
    and positive, and for a ``thnmax`` that is not ``None`` or a number above 0.

    Attributes
    ----------
    temperatures : tuple of float
        Temperatures in K, each above 0; sorted and de-duplicated on
        construction. 0 K is the reconstruction and is always there, so ``()``
        stops after it. They are the temperatures of both the broadening and the
        URR tables. Default ``(293.6,)``.
    broaden : bool
        ``False`` skips the broadening and keeps ``temperatures`` for the URR
        tables alone (the tables do not depend on the broadened MF3). With no
        broadened temperature, the HDF5 and ACE outputs are refused.
    reconstruction
        The options of the 0 K reconstruction, a ``ReconstructionOptions``;
        ``None`` takes its defaults (relative tolerance 1e-3, absolute 1e-12 b)
        with a budget of 4 000 000 stored points.
    thnmax : float or None
        Top of the broadening in eV, for measuring what a ceiling costs; the 0 K
        values stand above it, and the broaden stage names and counts the
        reactions that keep them. ``None`` (the default) broadens the whole
        range of the evaluation, which is at 0 K everywhere.
    thinning : float or None
        Relative tolerance (a fraction) that each temperature's cross sections
        are stated to; default 1e-3. It is shared between the 0 K source, the
        Doppler table and the thinning, so that together they stay within it
        (``kika.processing.tolerances``), and it is five times tighter below
        0.4999 eV. ``None`` keeps every point of the union grid.
    urr : bool
        Compute the probability tables of the unresolved resonance range.
        Nothing is computed, and the stage is ``skipped``, when the evaluation
        has no unresolved range or ``temperatures`` is empty.
    urr_bins : int
        Probability bands per table. Default 20. The number of resonance
        ladders is not an option: at each energy they are drawn until the
        table's statistical error is 5e-3 (at least 16, at most 4096).
    heating : bool or None
        Where the KERMA (MT301) and damage (MT444) go. ``None`` (the default):
        only into the ACE and HDF5 files, computed when they are written.
        ``True``: the heating stage too, MT301 and MT444 at every temperature,
        0 K included, written into the PENDF. ``False``: nowhere; an ACE
        table's heating numbers are then 0 and the HDF5 file has no MT301,
        MT444 or MT901, which a heating tally needs. The ``omitted`` entry of
        each file's write stage says so.
    displacement_energy : float or None
        Threshold displacement energy of the damage in eV. ``None`` (the default)
        takes the element's from Konobeyev et al. (2017)
        (:func:`kika.processing.heating.displacementEnergy`). An element without one
        (oxygen, nitrogen, chlorine, the noble gases, Z above 92) gets a damage energy
        that counts every recoil and no NRT displacements; 0 asks for that.
    workers : int or None
        Count for every stage: the reconstruction's workers, the processes of
        the broadening and of the URR tables, the heating's threads. The
        verification physics of the reconstruction runs in parallel only when
        its work (energies times levels) reaches 1e9, on processes or threads
        according to the solver and the size of the work. ``None`` takes
        ``KIKA_WORKERS`` if set, else each stage's own default (the
        reconstruction up to four, the others up to eight). No result depends
        on it.
    """
    temperatures: tuple = DEFAULT_TEMPERATURES
    broaden: bool = True
    reconstruction: object = None
    thnmax: float | None = None
    thinning: float | None = 1.0e-3
    urr: bool = True
    urr_bins: int = 20
    heating: bool | None = None
    workers: int | None = None
    displacement_energy: float | None = None

    def __post_init__(self):
        temps = tuple(sorted({float(t) for t in self.temperatures}))
        if any(not np.isfinite(t) or t <= 0 for t in temps):
            raise ValueError("temperatures are kelvin > 0; 0 K is the reconstruction and always there")
        object.__setattr__(self, "temperatures", temps)
        if self.thnmax is not None:
            if isinstance(self.thnmax, (bool, np.bool_)) or not isinstance(self.thnmax, Real) or not self.thnmax > 0:
                raise ValueError("thnmax is an energy in eV > 0, or None for the whole range")
            object.__setattr__(self, "thnmax", float(self.thnmax))
        if self.displacement_energy is not None:
            ed = self.displacement_energy
            if isinstance(ed, (bool, np.bool_)) or not isinstance(ed, Real) or not (np.isfinite(ed) and ed >= 0):
                raise ValueError("displacement_energy is an energy in eV, 0 or above, or None for the element's")
            object.__setattr__(self, "displacement_energy", float(ed))


@dataclass
class StageReport:
    """One stage of a :func:`process_endf` run; plain types only.

    Found in :attr:`EndfProcessing.stages`, one per stage in order (a run that
    writes files appends one ``write`` stage per call).

    Attributes
    ----------
    stage : str
        ``read``, ``decode``, ``reconstruct``, ``broaden``, ``urr``,
        ``heating``, ``covariance`` or ``write``.
    status : str
        ``done``, ``skipped`` or ``rejected``.
    seconds : float or None
        Wall time of the stage in s; ``None`` for a stage that did not run.
    category : str or None
        On a ``skipped`` or ``rejected`` stage, and on a ``heating`` that gave
        MT444 without MT301 (``heating-unsupported``), a key of
        ``PROCESSING_REJECTION_CATEGORIES`` (the dictionary of sentences in
        ``kika.endf.process``). A rejected ``write`` stage of a PENDF can
        instead carry a category of ``kika.processing.REJECTION_CATEGORIES``
        (for example ``verification-failed``), when the 0 K material's
        reconstruction error is re-raised. ``None`` when a stage was simply not
        requested.
    summary : str
        One English line.
    details : dict
        Plain types, by stage as below.

    ``details`` by stage (every key optional; energies in eV, times in s):

    - ``read``: ``mat``, ``za``, ``library``, ``temperature_K`` (MF1's).
    - ``decode``: ``n_reactions``, ``context_source`` (where mass and spin came from).
    - ``reconstruct``: ``n_points`` (stored), ``n_resonances``, ``formalisms``
      (list of str), ``resolved_range_eV`` and ``unresolved_range_eV``
      (``[lo, hi]`` or ``None``), ``native_kernel``.
    - ``broaden``: ``temperatures`` (K, broadened), ``thnmax_eV``,
      ``n_points`` (``{T: union-grid points}``), ``zero_kelvin_above_thnmax``,
      ``thinning_check``, ``below_threshold_b``, ``sums_below_threshold``,
      ``zero_kelvin_openings`` (``{T: [energy_eV]}``: where the evaluation hands its reactions over to
      another, as to MT5 at 20 MeV, and the tables stay at 0 K a few Doppler widths around),
      ``verification``, ``short_steps``, and ``engine_category`` and ``error`` when rejected.
    - ``urr``: ``temperatures``, ``n_energies``, ``bins``, ``ladders``,
      ``range_eV``, ``ladders_drawn`` (``min``, ``median``, ``max``),
      ``recomputed_samples`` (``{T: n}``: the samples left below zero by the approximations
      of their sums, computed again with the exact line of every level),
      ``negative_samples`` (``{T: [{energy_eV, drawn, total, elastic, fission,
      capture}]}``: of the ``drawn`` ladder samples, those a negative MF3
      background takes below zero, total at or below; only energies with some),
      ``error`` when rejected.
    - ``heating``: ``temperatures`` (0 K included), ``mts``, ``local``,
      ``n_points``, ``added_points`` (``{T: n}``: the energies that MT301, MT901 and MT444 need between those of
      the cross sections to be lin-lin to 1e-3), ``steps_inside`` (``{T: [(energy_eV, error)]}``: the steps of the
      evaluation that two of them 1e-9 apart still hold), ``notes``, ``error`` when rejected.
    - ``covariance`` (once ``cross_section_covariance()`` or ``resonance_covariance()`` is called): ``regions``
      (one dict per range of File 32, with its limits and what its
      ``CovarianceRegion`` says, in plain types, and once something is asked for ``check``: the energies tried,
      the ``largest`` difference of the derivatives, the tests ``repeated``, the kinds ``unprobed`` and the parameters ``unseen``) and ``requests``
      (what was asked for, with the counts by reaction of values given, not given, all in File 33,
      not reliable and of negative variance, and ``notes``).
    - ``write`` (one stage per file written): ``format`` (``pendf``, ``hdf5``,
      ``ace``, ``gnds``), ``path``, ``temperatures`` written, ``files`` (ACE: the
      tables), ``omitted`` (what the format could not carry), ``notes`` (HDF5
      and ACE: what the tables approximate, move or leave out), ``error`` when
      rejected.
    """
    stage: str
    status: str
    seconds: float | None = None
    category: str | None = None
    summary: str = ""
    details: dict = field(default_factory=dict)


def _notes_of(*reports) -> list:
    """The messages of conversion reports, each once: what was lost, approximated or odd."""
    return list(dict.fromkeys(m for r in reports for m in (*r.losses, *r.approximations, *r.warnings)))


def _examined(ace) -> list:
    """What :func:`kika.ace.physics.examine` answers for a table just written, as plain data."""
    from kika.ace.physics import examine

    try:
        return [asdict(answer) | {"level": answer.level} for answer in examine(ace)]
    except Exception as error:  # noqa: BLE001 - the file is written and verified: a look at it must not lose it
        return [dict(id="numbers", checked=0, level="doubtful", issues=[dict(
            block="", where="", message=f"the values could not be examined ({type(error).__name__}: {error})")])]


def _today() -> str:
    from datetime import date

    return date.today().isoformat()


def _engine_category(error):
    from kika.processing.doppler import DopplerConvergenceError, UnsupportedDopplerError
    engine = getattr(error, "category", None)
    if engine in _DOPPLER_GROUPS:
        return _DOPPLER_GROUPS[engine], engine
    if isinstance(error, MemoryError):
        return "doppler-budget-exhausted", "memory"
    if isinstance(error, UnsupportedDopplerError):
        return "doppler-unsupported", engine
    if isinstance(error, DopplerConvergenceError):
        return "doppler-verification-failed", engine
    return "doppler-failed", engine


def _raise_run_fault(error):
    """Raise a dead worker pool: a fault of the caller's run, never a rejection of the material.

    Where processes are spawned (Windows, macOS) every worker imports the
    caller's main script again. A script that starts the run at module level,
    without the ``if __name__ == "__main__":`` guard, makes each worker start
    it too, and multiprocessing stops them: the parent only sees a broken pool.
    """
    from concurrent.futures.process import BrokenProcessPool
    if isinstance(error, BrokenProcessPool):
        raise RuntimeError(
            f"{error} A worker process stopped before doing any work. Where processes are "
            f"spawned (Windows, macOS) this is what happens when the calling script starts "
            f"the run without an `if __name__ == \"__main__\":` guard; add the guard, or "
            f"run in one process with ProcessingPlan(workers=1)") from error


def _ranges(evaluation):
    """``(resolved, unresolved)`` summaries of the MF2 ranges evaluation_summary lists."""
    rows = evaluation.get("resonance_ranges") or []
    rrr = [r for r in rows if r.get("lru") == 1]
    urr = [r for r in rows if r.get("lru") == 2]
    resolved = None
    if rrr:
        resolved = dict(formalisms=sorted({r["formalism"] for r in rrr}),
                        resonances=int(sum(r.get("resonances") or 0 for r in rrr)),
                        range_eV=[min(r["el_eV"] for r in rrr), max(r["eh_eV"] for r in rrr)])
    unresolved = None
    if urr:
        unresolved = dict(range_eV=[min(r["el_eV"] for r in urr), max(r["eh_eV"] for r in urr)],
                          case=urr[0].get("urr_case"), lssf=urr[0].get("lssf"))
    return resolved, unresolved


def _resonance_line(resolved, unresolved):
    parts = []
    if resolved:
        lo, hi = resolved["range_eV"]
        parts.append(f"{resolved['resonances']} resolved resonances ({', '.join(resolved['formalisms'])}), "
                     f"{lo:g}-{hi:g} eV")
    if unresolved:
        lo, hi = unresolved["range_eV"]
        parts.append(f"unresolved range {lo:g}-{hi:g} eV")
    return "; ".join(parts) or "no resonance parameters"


def inspect_endf_processing(path) -> dict:
    """What :func:`process_endf` can do with a tape, from MF1 and MF2 alone (seconds).

    The prediction is static: it looks at the flags and formalisms that the
    engine is known to refuse. A run can still be rejected on its budgets or
    verification.

    Parameters
    ----------
    path
        The ENDF-6 tape. Only MF1 and MF2 are read.

    Returns
    -------
    dict
        ``evaluation`` (MF1/451 identification: ``za``, ``mat``, ``zsymam``,
        ``awr``, ``library``, ``temperature_K``, ``lrp``, ``emax_eV``, ...);
        ``resonance_ranges`` (one dict per MF2 range: ``formalism``, ``el_eV``,
        ``eh_eV``, ``lru``, ``lrf``, ``resonances``, ...); ``resolved``
        (``formalisms``, ``resonances``, ``range_eV``) or ``None``;
        ``unresolved`` (``range_eV``, ``case``, ``lssf``) or ``None``;
        ``reactions`` (the MF3 MTs of the MF1 directory); and ``stages``, a
        dict with the keys ``reconstruct``, ``broaden``, ``urr`` and
        ``heating``, each holding ``applicable`` (bool),
        ``predicted_rejection`` (a category or ``None``) and ``reason``.
        Energies are in eV and temperatures in K. A tape with ``LRP = 2``, more
        than one isotope in MF2, or resolved parameters with ``LRF`` 4
        (Adler-Adler), 5 or 6, has ``reconstruct`` predicted as rejected and
        the other stages not applicable.
    """
    from kika.endf.read_endf import read_endf
    from .reconstruction_report import evaluation_summary
    path = Path(path)
    tape = read_endf(str(path), mf_numbers=[1, 2])
    evaluation = evaluation_summary(tape, path)
    ranges = evaluation.pop("resonance_ranges", [])
    resolved, unresolved = _ranges(dict(resonance_ranges=ranges))
    head = tape.mf[1].mt[451] if 1 in tape.mf and 451 in tape.mf[1].mt else None
    reactions = sorted({int(mt) for mf, mt, *_ in (getattr(head, "_directory", None) or []) if int(mf) == 3})
    mf2 = tape.mf[2].mt[151] if 2 in tape.mf and 151 in tape.mf[2].mt else None
    nis = len(getattr(mf2, "isotopes", []) or []) if mf2 is not None else 0

    reject, reason = None, _resonance_line(resolved, unresolved)
    if evaluation.get("lrp") == 2:
        reject, reason = "already-reconstructed", "LRP=2: MF3 already holds the resonance contribution"
    elif nis > 1:
        reject, reason = "unsupported-physics", f"{nis} isotopes in MF2; isotope mixtures are not implemented"
    elif any(r.get("lru") == 1 and r.get("lrf") in (4, 5, 6) for r in ranges):
        reject, reason = "unsupported-physics", "Adler-Adler / LRF=5,6 resolved parameters are not implemented"
    temperature = evaluation.get("temperature_K") or 0.0
    stages = dict(
        reconstruct=dict(applicable=True, predicted_rejection=reject, reason=reason),
        broaden=dict(applicable=reject is None, predicted_rejection=None,
                     reason=(f"the evaluation is at {temperature:g} K" if reject is None
                             else "needs the 0 K reconstruction")),
        urr=dict(applicable=unresolved is not None and reject is None,
                 predicted_rejection=None if unresolved is not None else "urr-absent",
                 reason=(_resonance_line(None, unresolved) if unresolved
                         else PROCESSING_REJECTION_CATEGORIES["urr-absent"])),
        heating=dict(applicable=reject is None, predicted_rejection=None,
                     reason=("MT301 (photons carried away) and MT444 at every temperature"
                             if reject is None else "needs the 0 K reconstruction")),
    )
    return dict(evaluation=evaluation, resonance_ranges=ranges, resolved=resolved,
                unresolved=unresolved, reactions=reactions, stages=stages)


def _contiguous(x):
    return np.ascontiguousarray(x, dtype=np.float64)


class EndfProcessing:
    """The result of :func:`process_endf` (or :func:`process_gnds`); not built by hand.

    Every array is float64; :meth:`to_dict` gives the result as plain types and
    arrays, which pickle, as do :attr:`stages`. The ``write_*`` methods produce
    the outputs and each appends a ``write`` stage to :attr:`stages`.

    Parameters
    ----------
    reconstruction
        The 0 K :class:`~kika.endf.EndfReconstruction`, kept unchanged in the
        attribute of the same name.
    plan : ProcessingPlan
        The plan the run followed.
    stages : list of StageReport
        One report per stage, in order.
    heated : dict
        ``{T: {MT: (E, sigma)}}`` of the broadened temperatures, in K, eV and b.
    thnmax : float or None
        Top of the broadening in eV (the 0 K values stand above it), or
        ``None`` when nothing was broadened.
    urr_tables : dict
        ``{T: ProbabilityTables}`` of the URR stage; empty when it did not run.
    broadened : dict, optional
        The raw broadened forms, kept so that ``write_hdf5`` and ``write_ace``
        do not broaden again.
    source_format : {"endf", "gnds"}
        What the evaluation was read from.
    """

    def __init__(self, reconstruction, plan, stages, heated, thnmax, urr_tables, *, broadened=None,
                 source_format="endf"):
        #: The :class:`~kika.endf.EndfReconstruction` (0 K), unchanged.
        self.reconstruction = reconstruction
        self.plan = plan
        #: One :class:`StageReport` per stage, in order.
        self.stages = stages
        self._heated = heated            # {T: {MT: (E, sigma)}}
        #: Top of the broadening, eV (0 K values above it), or ``None``.
        self.thnmax = thnmax
        self._urr = urr_tables           # {T: ProbabilityTables}
        self._cold = None
        # The raw broadened forms ({T: (forms by reaction label, ceiling)}), kept
        # for the outputs that rebuild from them (write_hdf5) instead of
        # broadening again.
        self._broadened = broadened or {}
        #: ``"endf"`` or ``"gnds"``: what the evaluation was read from.
        self.source_format = source_format
        #: What the run took from a PENDF (:func:`kika.endf.process_pendf`), or ``None``.
        self.pendf = None
        #: What the tape was made from, when it was not the user's: ``{path, name, format, notes}``.
        self.origin = None
        self.originFolder = None         # the temporary directory of that tape
        self._aside = {}                 # GNDS: containers set aside for the reconstruction
        self._heating = {}               # {T: {301: (E, h), 444: (E, d)}}, 0.0 for 0 K
        self._displacements = {}         # {T: {"nrt": (E, n), "arc-dpa": (E, n)}}
        self._processed = None           # (suite, report): every temperature tabulated for Monte Carlo
        self._decoded = None             # (the tape decoded whole, what its processings share), until _processed is made
        self._tapeOnly = {}              # what the decoded tape keeps only for the way back, by output
        self._covariance = None          # the ResonanceCovariance, once asked for

    def __getstate__(self):
        # The processed suite is a cache of write_ace/write_hdf5, rebuilt on demand:
        # it does not travel with the result.
        state = dict(self.__dict__)
        state["_processed"] = state["_decoded"] = state["_covariance"] = state["originFolder"] = None
        return state

    def _written(self, fmt, t0, path, error=None, summary="", **details):
        """Append this output's own ``write`` stage (several outputs, several stages)."""
        details = dict(format=fmt, path=str(Path(path)), **details)
        if error is None:
            self.stages.append(StageReport("write", "done", time.perf_counter() - t0, None, summary, details))
        else:
            details["error"] = "".join(traceback.format_exception_only(type(error), error)).strip()
            self.stages.append(StageReport("write", "rejected", time.perf_counter() - t0,
                                           getattr(error, "category", None), str(error), details))

    @property
    def temperatures(self) -> tuple:
        """The temperatures actually broadened, K (0 K not included)."""
        return tuple(sorted(self._heated))

    def stage(self, name) -> StageReport:
        """The first stage called *name* in :attr:`stages`.

        A run that wrote several files has several ``write`` stages; this
        returns the first.

        Parameters
        ----------
        name
            ``read``, ``decode``, ``reconstruct``, ``broaden``, ``urr``,
            ``heating``, ``covariance`` or ``write``.

        Returns
        -------
        StageReport

        Raises
        ------
        StopIteration
            If there is no such stage (no file written yet, for ``write``).
        """
        return next(s for s in self.stages if s.stage == name)

    def cross_sections(self, temperature=None) -> dict:
        """The cross sections of every reaction with an MT at one temperature.

        Parameters
        ----------
        temperature : float, optional
            Temperature in K. ``None`` or 0 is the 0 K reconstruction. Another
            value must match a broadened temperature of the run to a relative
            1e-9.

        Returns
        -------
        dict
            ``{MT: (E, sigma)}``, with float64 arrays, energies in eV and cross
            sections in b; the sums (MT1, 4, 103...) are among the keys. At 0 K
            a repeated energy is a real jump. At a broadened temperature the
            values are the broadened ones below ``thnmax`` and the 0 K ones
            above it, on that temperature's union grid, thinned as the plan
            says; each reaction starts at its threshold. The same dictionary
            is returned on every call, so do not modify it.

        Raises
        ------
        KeyError
            If *temperature* was not broadened in this run.
        """
        if not temperature:
            if self._cold is None:
                self._cold = {mt: (_contiguous(t.energies), _contiguous(t.values))
                              for mt, t in self.reconstruction.tables_by_mt().items()}
            return self._cold
        for T, tables in self._heated.items():
            if abs(T - float(temperature)) <= 1e-9 * T:
                return tables
        raise KeyError(f"{temperature} K was not broadened; broadened: {list(self.temperatures)}")

    @property
    def probability_tables(self) -> dict | None:
        """``{T: tables}`` (T in K) when the URR stage ran, else ``None``.

        Each ``tables`` is a dict: ``energies`` (NE,) in eV; ``cdf``, ``total``,
        ``elastic``, ``fission``, ``capture`` and ``heating`` as (NE, NB)
        float64 arrays; ``factors``, True when the band values multiply the
        smooth (dilute) cross sections and False when they are in b;
        ``interpolation`` (2 lin-lin, 5 log-log between energies); and
        ``inelastic`` and ``absorption``, the competing MTs (<= 0: none).
        """
        if not self._urr:
            return None
        from kika.nuclear_data.model.processed_forms import PROBABILITY_TABLE_ROWS
        out = {}
        for T, table in self._urr.items():
            entry = dict(energies=_contiguous(table.energies), factors=bool(table.multiplySmooth),
                         interpolation=int(table.interpolation), inelastic=int(table.inelastic),
                         absorption=int(table.absorption))
            for name in PROBABILITY_TABLE_ROWS:
                entry[name] = _contiguous(table.row(name))
            out[T] = entry
        return out

    @property
    def heating(self) -> dict | None:
        """``{T: {301: (E, h), 444: (E, d)}}`` when the heating stage ran, else ``None``.

        ``T`` in kelvin, ``0.0`` for the reconstruction. MT301 is the heating
        (KERMA times cross section) and MT444 the damage energy production,
        both eV·b on the temperature's MT1 grid and the energies it takes for them to be
        linear between points to 1e-3. MT301 is the energy of the charged
        particles and residuals: photons carried away, fission as ``sigma_f EFR`` from
        MF1/458. The HDF5 and ACE files carry the same MT301. The files of OpenMC's own
        tools count the delayed betas too, ``sigma_f (EFR + EB)``. A material with
        fission and no MF1/458 has no 301.
        """
        if not self._heating:
            return None
        return {T: dict(v) for T, v in self._heating.items()}

    @property
    def displacements(self) -> dict | None:
        """``{T: {"nrt": (E, n), "arc-dpa": (E, n)}}`` when the heating stage ran.

        ``Σ_r σ_r N_d,r`` in b·displacements on MT444's grid, fission included: NRT
        with the damage's threshold displacement energy, where the element has one, and arc-dpa (Nordlund et al. 2018) for Fe, Ni,
        Cu, Pd, Pt and W only, the elements its constants exist for. No ENDF MT
        holds them, so no file kika writes carries them
        (:class:`kika.processing.heating.DisplacementModel`).
        """
        if not self._displacements:
            return None
        return {T: dict(v) for T, v in self._displacements.items()}

    def group_averages(self, structure, weight, temperature=None):
        """The averages of the evaluation over a group structure, at one temperature.

        Another structure or weight costs its integrals alone: the reconstruction and
        the broadening of this run are used as they are.

        Parameters
        ----------
        structure : str or array_like
            A structure of ``kika.energy_grids.grids`` by its name
            (``"VITAMINJ175"``), or its bounds in eV, increasing.
        weight : ~kika.processing.groups.Weight
            The flux.
        temperature : float, optional
            Temperature in K, as in :meth:`cross_sections`; 0 is the reconstruction.
            It can be left out when the run has one broadened temperature, or none.

        Returns
        -------
        ~kika.endf.group_averages.GroupAverages
            Asked for a quantity, it integrates it: ``cross_section(mt)``, ``nu()``,
            ``spectrum(mt, particle)``, ``legendre(mt, orders)``. MT301 and MT444 are among
            the cross sections when the heating stage ran.

        Raises
        ------
        KeyError
            If *temperature* was not broadened in this run.
        ValueError
            If the structure is unknown or does not increase, or the run has several
            temperatures and none is given.
        TypeError
            If *weight* is not a :class:`~kika.processing.groups.Weight`.
        ProcessingOutputError
            If the distributions of the evaluation cannot be read (``groups-failed``).
        """
        from kika.endf.group_averages import GroupAverages, ends_of
        from kika.processing.groups.integrals import on_the_ends
        temperature = self._temperature(temperature)
        sections = dict(self.cross_sections(temperature))
        structure, rounded = on_the_ends(structure, ends_of(sections))
        for T, tables in self._heating.items():
            if abs(T - float(temperature)) <= 1e-9 * T:
                sections.update(tables)
        out = GroupAverages(self._shared_suite(category="groups-failed")[0], sections, structure, weight)
        out.rounded = rounded
        return out

    def _temperature(self, temperature):
        """The temperature asked for, or the only one of the run."""
        if temperature is None:
            if len(self.temperatures) > 1:
                raise ValueError(f"the run has several temperatures, {list(self.temperatures)} K: say which one")
            return next(iter(self.temperatures), 0.0)
        return float(temperature)

    def cross_section_covariance(self, temperature=None):
        """The covariance of the cross sections and of the neutrons per fission, at one temperature.

        It adds the covariances that the evaluation states (Files 31 and 33) and those that its
        resonance parameters give (File 32), which :meth:`resonance_covariance` gives alone.
        The cross sections are infinitely dilute.

        Parameters
        ----------
        temperature : float, optional
            Temperature in K, as in :meth:`cross_sections`; 0 is the reconstruction.
            It can be left out when the run has one broadened temperature, or none.

        Returns
        -------
        ~kika.endf.cross_section_covariance.CombinedCovariance
            Asked for groups (``groups(structure, weight)``) or for the energies of the evaluation
            (``intervals(quantity)``), it gives the covariances, the standard deviations and where
            there are none. Its ``quantities`` are empty if the evaluation has no covariances.

        Raises
        ------
        KeyError
            If *temperature* was not broadened in this run.
        ValueError
            If the run has several temperatures and none is given.
        ProcessingOutputError
            If File 2 or File 32 cannot be read whole (``covariance-failed``).
        """
        from .cross_section_covariance import cross_section_covariance
        return cross_section_covariance(self, self._temperature(temperature))

    def nuclide_covariance(self, temperature=None):
        """Every covariance that the evaluation gives of this nuclide, at one temperature, as one matrix.

        Its quantities are the cross sections and the neutrons per fission (Files 31, 32 and 33), the productions of
        radioactive nuclides (File 40), the Legendre coefficients of the angular distributions (File 34) and the spectrum
        of the prompt neutrons of fission (File 35), with the covariances between any two of them. Each block is computed when it is asked for.

        Parameters
        ----------
        temperature : float, optional
            Temperature in K, as in :meth:`cross_sections`; 0 is the reconstruction.
            It can be left out when the run has one broadened temperature, or none. Matrices at two
            temperatures come from the same data: they are not independent, and their covariance is not given.

        Returns
        -------
        ~kika.endf.nuclide_covariance.NuclideCovariance
            Asked for groups (``groups(structure, weight)``), it gives the averages of every quantity, the covariance
            between each two and whether the evaluation gives all of it.

        Raises
        ------
        KeyError
            If *temperature* was not broadened in this run.
        ValueError
            If the run has several temperatures and none is given.
        ProcessingOutputError
            If File 2 or File 32 cannot be read whole (``covariance-failed``).
        """
        from .nuclide_covariance import nuclide_covariance
        return nuclide_covariance(self, self._temperature(temperature))

    def write_multigroup(self, directory, structure, weight, *, temperatures=None, name=None, formats=("coverx",),
                         with_materials=(), progress: Progress | None = None) -> list:
        """Write the group averages of the cross sections and their covariance as files, for each temperature.

        ``<name>_<T>K.coverx``, ``.gendf`` or ``.boxer`` has the relative covariances, those of
        :meth:`cross_section_covariance` (Files 31, 32 and 33) between every two reactions, with the
        averages beside them. ``<name>_<T>K_averages.csv`` has the averages of every reaction and
        of the neutrons per fission. An evaluation without covariances gives the second alone.

        ``"covfil"`` adds tapes of their own for the covariances that ERRORR writes apart, each of its File alone:
        ``_mf34.gendf``, the average cosine of the elastic scattering in the laboratory (MT251); ``_mf35_<k>.gendf``, the
        fission spectrum of the k-th range of incident energies (``_mf35_mt<MT>_<k>.gendf``, that of another reaction);
        ``_mf40.gendf``, the productions of nuclides, with ``_mf40_2.gendf`` if a reaction has a second product. The page
        names what is in no tape and says how much the cross section and the neutrons that weigh an average add to its
        deviation, at the first temperature.

        A matrix file cannot say that a covariance is unknown: where the evaluation gives none it has a
        zero, and where it gives a part, that part. ``<name>_covariance.html``, one page for all
        the temperatures, shows what each reaction and pair of reactions has, and first of all what is wrong:
        energies without a covariance, and matrices that are not to be used. If there is any, a
        ``UserWarning`` names the reactions and the page. Each matrix file is read back and compared before
        it is put in place.

        Parameters
        ----------
        directory
            Where the files go; created if missing.
        structure : str or array_like
            As in :meth:`group_averages`.
        weight : ~kika.processing.groups.Weight
            The flux.
        temperatures : sequence of float, optional
            In K; every broadened temperature of the run without it, or 0 K when there is none.
        name : str, optional
            How the files are called; the nuclide without it.
        formats : str or sequence of str
            The matrix files: ``"coverx"`` (binary, for SCALE; single precision), ``"covfil"`` (the GENDF tape
            of NJOY's ERRORR, which COVR reads) and ``"boxer"`` (the text of COVR's library option).
        with_materials : sequence of EndfProcessing, optional
            The runs of other nuclides at the same temperatures. COVERX and BOXER files then have the
            matrices of all of them, and those that the evaluations state between every two (File 33).
            A COVFIL tape is of one material: it has those of this nuclide, and with the
            others only what its own evaluation states. What neither evaluation states is taken as
            independent, and is not in the files. With COVERX or BOXER, each of the others has a page of
            its own, ``<name>_with_<other>_covariance.html``.
        progress
            ``progress("write", fraction)``: ``None`` at the start, then floats up to 1.0.

        Returns
        -------
        list of pathlib.Path
            For each temperature the averages, the matrix in each format and the tapes of their own; last, the page.

        Raises
        ------
        ProcessingOutputError
            ``covariance-failed`` if File 2 or File 32 cannot be read whole, ``multigroup-failed``
            otherwise. No file is written.
        KeyError, ValueError, TypeError
            As in :meth:`group_averages`; and if a run of *with_materials* is of the same nuclide as another.
        """
        from .multigroup_output import write_multigroup
        return write_multigroup(self, directory, structure, weight, temperatures=temperatures, name=name, formats=formats, with_materials=with_materials,
                                progress=progress)

    def interval_covariance(self, temperature=None):
        """The covariances that the evaluation states on intervals of energy (Files 31, 33 and 40), at one temperature.

        For the cross sections and the neutrons per fission it is a part of the covariance, which
        :meth:`cross_section_covariance` gives whole: that of the resonance parameters (File 32) is
        not in it, and a note says so when the evaluation has one. Those of the productions of
        radioactive nuclides are only here. Each call reads the evaluation again.

        Parameters
        ----------
        temperature : float, optional
            Temperature in K, as in :meth:`cross_sections`; 0 is the reconstruction.
            It can be left out when the run has one broadened temperature, or none.

        Returns
        -------
        ~kika.processing.covariances.IntervalCovariance
            Asked for groups (``groups(structure, weight)``) or for the energies of the evaluation
            (``intervals(quantity)``), it gives the covariances, the standard deviations and where
            there are none. Its ``quantities`` are empty if the evaluation has none of these Files.

        Raises
        ------
        KeyError
            If *temperature* was not broadened in this run.
        ValueError
            If the run has several temperatures and none is given.
        """
        from .interval_covariance import interval_covariance
        return interval_covariance(self, self._temperature(temperature))

    def angular_covariance(self, temperature=None):
        """The covariance of the Legendre coefficients of the angular distributions (File 34), at one temperature.

        Parameters
        ----------
        temperature : float, optional
            In K, one of the run or 0; that of the run if it has only one. It is that of the
            cross sections that weigh the averages.

        Returns
        -------
        ~kika.endf.angular_covariance.AngularCovariance
            Asked for some groups (``groups(edges, weight)``) or for the energies of the evaluation
            (``intervals((2, 1))``, the first order of the elastic scattering), it gives the covariances, the
            standard deviations and where there are none. Its ``quantities`` are empty if the evaluation has no File 34.

        Raises
        ------
        KeyError
            If *temperature* was not broadened in the run.
        ValueError
            If the run has several temperatures and none is given.
        ProcessingOutputError
            If File 2 or File 32 cannot be read whole (``covariance-failed``).
        """
        from .angular_covariance import angular_covariance
        return angular_covariance(self, self._temperature(temperature))

    def spectrum_covariance(self, temperature=None):
        """The covariance of the spectra of the neutrons that leave a reaction (File 35, of fission), at one temperature.

        Parameters
        ----------
        temperature : float, optional
            In K, one of the run or 0; that of the run if it has only one. It is that of the
            cross sections that weigh the averages.

        Returns
        -------
        ~kika.processing.covariances.SpectrumCovariance
            Asked for some groups (``groups(bounds, weight)``) or for what the evaluation gives in each range of
            incident energies (``ranges()``), it gives the covariances of the probabilities, the standard deviations
            and where there are none. Its ``quantities`` are empty if the evaluation has no File 35.

        Raises
        ------
        KeyError
            If *temperature* was not broadened in the run.
        ValueError
            If the run has several temperatures and none is given.
        """
        from .spectrum_covariance import spectrum_covariance
        return spectrum_covariance(self, self._temperature(temperature))

    def resonance_covariance(self, *, workers=None):
        """What the covariance of the resonance parameters (File 32) gives to the cross sections of the run.

        It is a part of the covariance of the cross sections, which :meth:`cross_section_covariance`
        gives whole: File 33 is not added, and the ``file33`` of each region says where it is not
        zero. The cross sections are infinitely dilute. The first call reads the covariances of the
        evaluation and checks File 32; it adds a ``covariance`` stage to :attr:`stages`, which
        records every request.

        Parameters
        ----------
        workers : int, optional
            Threads; those of the plan without it. Later calls keep those of the first.

        Returns
        -------
        ~kika.endf.resonance_covariance.ResonanceCovariance
            Asked for groups (``groups(structure, weight, temperature)``) or energies
            (``at(energies, temperature)``), it gives the covariances, their reliability and
            where there are none. Its ``regions`` are empty if the evaluation has no File 32.

        Raises
        ------
        ProcessingOutputError
            If File 2 or File 32 cannot be read whole (``covariance-failed``).
        """
        if self._covariance is None:
            from .resonance_covariance import ResonanceCovariance, build_regions, ranges_of_tape, stage_details, tape_of_suite
            from ..processing.resonances.suite import suite_context, suite_resonances
            t0 = time.perf_counter()
            rec = self.reconstruction
            record = StageReport("covariance", "done", 0.0, None, "", dict(requests=[], regions=[]))
            self.stages[:] = [s for s in self.stages if s.stage != "covariance"] + [record]
            try:
                if self.source_format == "gnds":
                    import kika
                    tape = tape_of_suite(kika.read(str(rec.path), format="gnds"))
                else:
                    from .read_endf import read_endf
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=r"MF3[23] not found")
                        tape = read_endf(str(rec.path), mf_numbers=[1, 2, 32, 33])
                ranges, sections = ranges_of_tape(tape)
                context = rec.context
                if ranges:
                    context = context or suite_context(rec.suite)
                    regions = build_regions(suite_resonances(rec.suite, context), context, ranges, sections, self.cross_sections(0))
                else:
                    regions = []
            except Exception as error:  # noqa: BLE001 - the stage says why, and the rest of the run stands
                record.status, record.category, record.summary = "rejected", "covariance-failed", f"{type(error).__name__}: {error}"
                raise ProcessingOutputError("covariance-failed", str(error)) from error
            record.seconds, record.details["regions"] = time.perf_counter() - t0, stage_details(regions)
            if not regions:
                record.status, record.category = "skipped", "covariance-absent"
            self._covariance = ResonanceCovariance(self, regions, context, record, self.plan.workers if workers is None else workers)
        return self._covariance

    def write_pendf(self, path, *, progress: Progress | None = None, temperatures=None,
                    mat=None, workers=None):
        """Write the PENDF: one material per temperature, on one tape.

        Each material repeats the MAT with its own TEMP in MF1/451 and LRP=2,
        keeps MF2 and carries the MF3 of its temperature; a broadened one also
        carries MF2/MT153, the URR probability tables in the PURR layout, when
        the URR stage produced them at that temperature (written as factors,
        LSSF=1, with a zero heating row). When the heating stage ran, every
        material carries MF3/MT301 and MT444 (:attr:`heating`).

        From a GNDS evaluation the MF1/451 is derived from the model (as the
        GNDS to ENDF-6 writer does) and the MF2/151 states the scattering radius
        alone (one LRU=0 range up to the top of the resolved range), since the
        resonances are in MF3 and GNDS does not carry their ENDF bookkeeping
        (``pendfResonances``). The nu-bars, MF1/458 and the distributions are
        not on the PENDF.

        The 0 K material is that of ``EndfReconstruction.write_pendf``: verified
        against the resonance physics before and after the reload. Each
        broadened one is read back and compared with the table in memory, every
        point within half the reconstruction's tolerance (``rtol`` and ``atol``
        of the plan's ``reconstruction`` options), and its MT153 is parsed
        back. The destination is replaced only if every material passes.
        Each call appends its own ``write`` stage, ``rejected`` on a failure.

        Parameters
        ----------
        path
            The PENDF to write; its folder is created if missing.
        progress
            ``progress("write", fraction)``: ``None`` at the start, then a float
            in (0, 1] shared evenly between the materials.
        temperatures
            Temperatures in K of the materials; ``0`` is the reconstruction.
            ``None`` writes 0 K and every broadened temperature, in increasing
            order. A given list is sorted and de-duplicated.
        mat
            MAT of every material. ``None`` takes the evaluation's own.
        workers
            Workers of the 0 K material's verification, which runs in
            parallel only when its work (energies times levels) reaches 1e9,
            on processes or threads by solver and size. ``None`` takes the
            plan's ``workers``; 1 keeps it in this thread. No result depends
            on it.

        Returns
        -------
        pathlib.Path
            *path*.

        Raises
        ------
        ProcessingOutputError
            ``pendf-temperature-not-processed`` for a temperature that was not
            broadened (0 excepted); ``pendf-failed`` for an empty list of
            temperatures, a conversion that loses data, or a material that
            differs on reload.
        ~kika.processing.resonances.ReconstructionConvergenceError
            The reconstruction's own error, from the 0 K material.
        ~kika.processing.resonances.UnsupportedResonanceError
            Likewise.
        """
        import tempfile
        t0 = time.perf_counter()
        path = Path(path)
        report = progress or (lambda *_: None)
        report("write", None)
        if mat is None:
            mat = (self.reconstruction.evaluation or {}).get("mat")
        try:
            self._refuse_without_urr_tables()
            wanted = [0.0] + list(self.temperatures) if temperatures is None \
                else sorted({float(t) for t in temperatures})
            for T in wanted:
                if T and T not in self._heated:
                    raise ProcessingOutputError(
                        "pendf-temperature-not-processed",
                        f"{T:g} K was not broadened; broadened: {list(self.temperatures)}")
            if not wanted:
                raise ProcessingOutputError("pendf-failed", "no temperature to write")
            share = 1.0 / len(wanted)
            with tempfile.TemporaryDirectory(prefix="kika-pendf-", dir=path.parent if path.parent.exists() else None) as scratch:
                pieces, tables153, atField = [], [], {}
                for i, T in enumerate(wanted):
                    one = Path(scratch) / f"T{i}.pendf"
                    step = (lambda stage, f, i=i: report("write", (i + (f or 0.0)) * share))
                    if T == 0.0:
                        self.reconstruction.write_pendf(one, progress=step, mat=mat, workers=workers)
                    else:
                        has153, atField[T] = self._write_heated_material(one, T, mat)
                        tables153.append(has153)
                        step("write", 1.0)
                    if self._heating:
                        _insert_heating(one, self._heating[T], T)
                    pieces.append(one.read_text().rstrip("\n").split("\n"))
                lines = [pieces[0][0]]
                for body in pieces:
                    lines.extend(body[1:-1])      # drop each TPID and TEND, keep the MEND
                lines.append(pieces[0][-1])
                provisional = Path(scratch) / "tape.pendf"
                provisional.write_text("\n".join(lines) + "\n", newline="\n")
                path.parent.mkdir(parents=True, exist_ok=True)
                provisional.replace(path)
        except ProcessingOutputError as error:
            self._written("pendf", t0, path, error)
            raise
        except Exception as error:
            if getattr(error, "category", None) is None:
                error = ProcessingOutputError("pendf-failed", f"{type(error).__name__}: {error}")
                self._written("pendf", t0, path, error)
                raise error
            self._written("pendf", t0, path, error)
            raise
        report("write", 1.0)
        given = sorted(set().union(*self._heating.values())) if self._heating else []
        with153 = [T for T, has in zip([t for t in wanted if t], tables153) if has]
        summary = (f"PENDF with {len(wanted)} material{'s' if len(wanted) > 1 else ''} at "
                   f"{', '.join(f'{T:g}' for T in wanted)} K"
                   + (f"; URR tables (MT153) at {', '.join(f'{T:g}' for T in with153)} K" if with153 else "")
                   + (f"; heating ({', '.join(f'MT{mt}' for mt in given)}) in every material" if given else "")
                   + "; each material verified on reload")
        atField = {T: n for T, n in atField.items() if n}
        if atField:
            summary += (f" ({sum(atField.values())} points of a lone nudged step face compared at the "
                        f"energy the 11-column field writes: "
                        + ", ".join(f"{n} at {T:g} K" for T, n in atField.items()) + ")")
        endSteps = self._end_steps([T for T in wanted if T])
        if endSteps:
            summary += ("; a step at the domain's last energy, one ULP wide in memory, written as that "
                        "energy twice: " + _end_steps_text(endSteps))
        self._written("pendf", t0, path, summary=summary, temperatures=wanted, mt153=with153,
                      heating=given,
                      reload_at_field_energy=atField, domain_end_steps=endSteps)
        return path

    def _write_heated_material(self, path, T, mat=None) -> tuple[bool, int]:
        """One broadened material at ``T`` on its own tape, read back and checked.
        Returns whether it carries MF2/MT153 and how many points were compared at the field energy."""
        from kika.endf.read_endf import read_endf
        from kika.endf.model_adapter import decodeMF3MT
        from kika.endf.writers.assemble import DEFAULT_TAPE_ID, pendfFromModel, writeEndfTape
        from kika.endf.writers.update_directory import update_mf1_directory
        from kika.processing.resonances.grid import error_ratio
        from kika.endf.writers.assemble import _mf3Bearing
        rec = self.reconstruction
        suite = _heated_suite(rec, T, self._heated[T])
        files = pendfFromModel(suite)
        # A GNDS evaluation kept no tape identification record to write back;
        # the 0 K material states kika's, and the merged tape keeps that one.
        conversion = writeEndfTape(suite, path, mat=mat, label=HEATED_LABEL, files=files,
                                   tapeId=DEFAULT_TAPE_ID if files else None)
        if not conversion.isClean:
            raise ProcessingOutputError("pendf-failed", f"{T:g} K: the conversion lost data: {conversion}")
        from kika.endf.model_adapter.pendf import trimDescription
        trimDescription(path)  # NJOY's HEATR does not survive a long MF1 text
        has153 = T in (self._urr or {})
        if has153:
            ev = rec.evaluation or {}
            _insert_mt153(path, self._urr[T], T, za=ev.get("za"), awr=ev.get("awr"))
            update_mf1_directory(str(path), added_sections={(2, 153)})
        # Read back: TEMP, LRP and every MF3 against the table in memory.
        tape = read_endf(str(path), mf_numbers=[1, 3])
        head = tape.mf[1].mt[451]
        if abs(float(head._temp) - T) > 1e-6 * T or int(head._lrp) != 2:
            raise ProcessingOutputError("pendf-failed", f"{T:g} K: TEMP or LRP changed on reload")
        options = rec.result.options
        written = {r.ENDF_MT for r in _mf3Bearing(suite) if r.ENDF_MT is not None}
        atField = 0
        for mt, (x, y) in self._heated[T].items():
            if mt not in tape.mf[3].mt:
                if mt in written:
                    raise ProcessingOutputError("pendf-failed", f"{T:g} K: MT{mt} missing on reload")
                continue
            reaction, _ = decodeMF3MT(tape.mf[3].mt[mt])
            form = reaction.crossSection["eval"]
            xr, yr = _flat(form)
            keep = np.ones(len(x), bool)
            keep[1:] &= np.diff(x) > 1e-11 * x[1:]       # skip the two faces of a step
            keep[:-1] &= np.diff(x) > 1e-11 * x[:-1]
            back = np.interp(x[keep], xr, yr)
            lone, j = _lone_nudged_faces(x[keep], xr, x)
            back[lone] = yr[j[lone]]
            atField += int(lone.sum())
            ratio = error_ratio(back, y[keep], options)
            if ratio.size and float(np.max(ratio)) > 0.5:
                i = int(np.argmax(ratio))
                raise ProcessingOutputError(
                    "pendf-failed", f"{T:g} K MT{mt}: the reload differs at {x[keep][i]:.7g} eV "
                                    f"({back[i]:.7g} b vs {y[keep][i]:.7g} b)")
        if has153:
            _check_mt153(path, self._urr[T])
        return has153, atField

    def _end_steps(self, temperatures, heating=True):
        """``{T: [MT, ...]}`` of the tables (heating too, when written) that end in a step at the domain's last energy."""
        out = {}
        for T in temperatures:
            mts = _domain_end_steps(self._heated[T])
            if heating and self._heating:
                mts += _domain_end_steps({mt: v for mt, v in self._heating[T].items()})
            if mts:
                out[T] = sorted(mts)
        return out

    def _refuse_without_urr_tables(self):
        """The files that carry URR tables are not written when the tables missed their error or are impossible."""
        urr = next((s for s in self.stages if s.stage == "urr"), None)
        if urr is not None and urr.category in ("urr-target-not-reached", "urr-negative-background",
                                                "urr-negative-resonance"):
            raise ProcessingOutputError(urr.category, urr.summary)

    def _full_suite(self, progress=None, category="hdf5-failed"):
        """The whole tape decoded (distributions, photons, fission data), with
        the reconstruction attached as its 0 K forms. Read again here: the
        processing itself reads MF1-MF3 only."""
        from kika.endf.read_endf import read_endf
        from kika.endf.model_adapter import decodeReactionSuite
        if self.source_format == "gnds":
            # Read whole already; the reconstruction's own suite, copied, with
            # the containers it was reconstructed without.
            suite = copy.deepcopy(self.reconstruction.suite)
            for name, container in self._aside.items():
                setattr(suite, name, copy.deepcopy(container))
            for reaction in _entries_of(suite):
                reaction.crossSection.forms.pop(self.reconstruction.result.label, None)
            labels = [st.label for st in suite.styles if st.label == self.reconstruction.result.label]
            if labels:
                from kika.nuclear_data.model import Styles
                suite.styles = Styles([st for st in suite.styles if st.label not in labels])
            try:
                work, _ = _working_suite(self.reconstruction, suite)
            except ValueError as error:
                raise ProcessingOutputError(category, str(error)) from error
            return work
        try:
            suite, conversion = decodeReactionSuite(read_endf(str(self.reconstruction.path)))
        except Exception as error:
            raise ProcessingOutputError(category, f"the tape could not be read whole: {error}") from error
        suite.report = conversion
        if progress:
            progress("write", 0.1)
        try:
            work, _ = _working_suite(self.reconstruction, suite)
        except ValueError as error:
            raise ProcessingOutputError(category, str(error)) from error
        return work

    def _shared_suite(self, progress=None, category="hdf5-failed"):
        """``(suite, kept)``: :meth:`_full_suite`, read once for the heating and the outputs, and the ``kept`` of its processings."""
        if self._decoded is None:
            self._decoded = self._full_suite(progress, category=category), {}
        return self._decoded

    def _processed_suite(self, progress=None, category="ace-failed"):
        """``(suite, report, omit)``: every broadened temperature tabulated for Monte Carlo,
        light charged particles included, built once and shared by :meth:`write_ace`
        and :meth:`write_hdf5` (the slow part of both: distributions, KERMA, damage,
        gas production). The HDF5 file takes a copy without the charged particles,
        which is the suite :func:`kika.hdf5.processing.processSuite` makes for it
        without them (identical files, Au-197 and Ni-58 of ENDF/B-VIII.1)."""
        from kika.hdf5.processing import ACE_PARTICLES, processSuite
        from kika.nuclear_data.model import ConversionReport
        if self._processed is not None:
            return self._processed
        temps = list(self.temperatures)
        work, kept = self._shared_suite(progress, category=category)
        # The processed suite carries HDF5 provenance, so the decoded one is asked here.
        from kika.endf.model_adapter.tape_only import tapeOnlyData
        self._tapeOnly = {name: tapeOnlyData(work, name) for name in ("the HDF5 library", "the ACE tables")}
        resonances = work.resonances
        omit = ("urr",) if resonances is not None and resonances.unresolved is not None and not self._urr else ()
        if self.plan.heating is False:
            # Asked for no heating: the files go without it (the slowest part of writing them).
            omit += ("kerma", "damage")
        report = ConversionReport()
        try:
            suite = processSuite(
                work, temperatures=temps, report=report, urrTables=dict(self._urr) or None,
                broadened={T: self._broadened[T] for T in temps}, thnmax=self.plan.thnmax,
                context=self.reconstruction.context, thinning=self.plan.thinning,
                workers=self.plan.workers, omit=omit, particles=ACE_PARTICLES,
                ed=self.plan.displacement_energy, kept=kept)
        except Exception as error:
            raise ProcessingOutputError(category, f"{type(error).__name__}: {error}") from error
        self._processed, self._decoded = (suite, report, omit), None
        return self._processed

    def write_gnds(self, path, *, progress: Progress | None = None) -> Path:
        """Write the processed evaluation as GNDS, as FUDGE's ``processProtare`` does.

        The whole evaluation (``eval``), the 0 K reconstruction
        (``crossSectionReconstructed``, ``recon``) and one ``heated`` style per
        broadened temperature (``heated_000``, ``heated_001``... in increasing
        temperature, derived from ``recon``), each with its cross sections.
        The URR probability tables are **not** written: GNDS 2.0, the schema
        kika writes and validates, has no element for them (they are 2.1); the
        stage lists them under ``omitted``. Covariances are not written either.
        The file is read back and its styles and temperatures checked before it
        replaces ``path``. Each call appends its own ``write`` stage.

        Parameters
        ----------
        path
            The GNDS file to write; its folder is created if missing.
        progress
            ``progress("write", fraction)``: ``None`` at the start, then floats
            up to 1.0.

        Returns
        -------
        pathlib.Path
            *path*.

        Raises
        ------
        ProcessingOutputError
            ``gnds-failed``: the tape could not be read whole, the file could
            not be written, or its styles and temperatures did not read back.
        """
        import tempfile
        import kika
        t0 = time.perf_counter()
        path = Path(path)
        if progress:
            progress("write", None)
        temps = list(self.temperatures)
        labels = {T: f"heated_{i:03d}" for i, T in enumerate(temps)}
        omitted = []
        if self._urr:
            omitted.append("URR probability tables (GNDS 2.0 has no element for them)")
        try:
            suite = self._full_suite(progress, category="gnds-failed")
            if getattr(suite, "covarianceSuite", None) is not None:
                suite.covarianceSuite = None
                omitted.append("covariances")
            source = self.reconstruction.result.label
            for T in temps:
                _add_heated(suite, labels[T], T, self._heated[T], source)
            if progress:
                progress("write", 0.5)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="kika-gnds-", dir=path.parent) as scratch:
                provisional = Path(scratch) / path.name
                try:
                    report = kika.write(suite, provisional, format="gnds")
                    omitted += [m for m in report.losses if "kept only in the suite's ENDF provenance" in m]
                    back = kika.read(provisional, format="gnds", covariances=False)
                except Exception as error:
                    raise ProcessingOutputError("gnds-failed", f"{type(error).__name__}: {error}") from error
                styles = {st.label: st for st in back.styles}
                for T, label in labels.items():
                    style = styles.get(label)
                    if style is None or abs(float(style.temperature.value) - T) > 1e-9 * T:
                        raise ProcessingOutputError("gnds-failed", f"{label} at {T:g} K did not read back")
                if source not in styles:
                    raise ProcessingOutputError("gnds-failed", "the 0 K reconstruction did not read back")
                provisional.replace(path)
        except ProcessingOutputError as error:
            self._written("gnds", t0, path, error, temperatures=temps)
            raise
        if progress:
            progress("write", 1.0)
        summary = ("GNDS with eval, recon (0 K)"
                   + "".join(f", {labels[T]} ({T:g} K)" for T in temps)
                   + ("; omitted: " + "; ".join(omitted) if omitted else ""))
        endSteps = self._end_steps(temps, heating=False)
        if endSteps:
            summary += ("; a step at the domain's last energy kept as a one-ULP rise in the last region: "
                        + _end_steps_text(endSteps))
        self._written("gnds", t0, path, summary=summary, temperatures=[0.0] + temps,
                      styles=[source] + [labels[T] for T in temps], omitted=omitted,
                      domain_end_steps=endSteps)
        return path

    def write_hdf5(self, path, *, progress: Progress | None = None, index: bool = False) -> Path:
        """Write an OpenMC HDF5 neutron file (``data_neutron``) at ``path``.

        Every broadened temperature, on its own grid; the URR tables when the
        URR stage produced them; the distributions tabulated for Monte Carlo,
        KERMA (MT301/901), damage (MT444) and gas production, as
        :func:`kika.hdf5.processing.processSuite` builds them. The broadening
        and the URR tables are reused, not recomputed; the distributions and
        heating are computed here, since only this format needs them, and are
        the slow part. The file is read back and compared before it replaces
        ``path``. Each call appends its own ``write`` stage, whose ``omitted``
        lists what the file lacks (URR tables the URR stage did not produce;
        the heating, when the plan has ``heating=False``).

        Parameters
        ----------
        path
            The HDF5 file to write; its folder is created if missing.
        progress
            ``progress("write", fraction)``: ``None`` at the start, then floats
            up to 1.0.
        index
            Also write or update ``cross_sections.xml`` in the folder of *path*.

        Returns
        -------
        pathlib.Path
            *path*.

        Raises
        ------
        ProcessingOutputError
            ``hdf5-needs-temperature`` when nothing was broadened (OpenMC needs
            a temperature); ``hdf5-failed`` for any other failure.
        """
        from kika.hdf5.writer import writeSuite
        t0 = time.perf_counter()
        path = Path(path)
        if progress:
            progress("write", None)
        temps = list(self.temperatures)
        omitted = []
        try:
            self._refuse_without_urr_tables()
            if not temps or not self._broadened:
                raise ProcessingOutputError(
                    "hdf5-needs-temperature", PROCESSING_REJECTION_CATEGORIES["hdf5-needs-temperature"])
            processed, tabulated, omit = self._processed_suite(progress, category="hdf5-failed")
            omitted += self._tapeOnly.get("the HDF5 library", [])
            if "urr" in omit:
                omitted.append("URR probability tables (the URR stage did not produce them)")
            if "kerma" in omit:
                omitted.append(NO_HEATING_HDF5)
            elif not _has_kerma(processed):
                omitted.append(NO_KERMA_HDF5)
            try:
                written = writeSuite(_neutrons_and_photons(processed), path.parent, temperatures=temps,
                                     fileName=path.name, index=index)
            except Exception as error:
                raise ProcessingOutputError("hdf5-failed", f"{type(error).__name__}: {error}") from error
        except ProcessingOutputError as error:
            self._written("hdf5", t0, path, error, temperatures=temps)
            raise
        if progress:
            progress("write", 1.0)
        summary = (f"OpenMC HDF5 at {', '.join(f'{T:g}' for T in temps)} K"
                   + ("; with URR probability tables" if self._urr else "")
                   + ("; omitted: " + "; ".join(omitted) if omitted else ""))
        self._written("hdf5", t0, path, summary=summary, temperatures=temps, omitted=omitted,
                      gas=list(getattr(processed, "gasReplaced", None) or []), tables=dict(tabulated.tableChecks),
                      notes=_notes_of(tabulated, written))
        return path

    def write_ace(self, directory, *, temperatures=None, extension: str | None = None,
                  xsdir: bool = True, replace: bool = False,
                  progress: Progress | None = None) -> list:
        """Write one ACE table per broadened temperature into ``directory``.

        The same processed suite :meth:`write_hdf5` writes (the broadening and
        the URR tables of this run, the distributions tabulated for Monte
        Carlo, KERMA, damage and gas production), written by
        :func:`kika.ace.model_adapter.encodeAce` with ACER's conventions:
        ZAID ``1000 Z + A`` (an isomer ``+ 300 + 100 m``, as LANL names
        Am-242m1 95642), the suffix of the temperature (``.02c`` at 293.6 K),
        the legacy header, the KERMA with the photons carried away as ESZ's heating
        number. Each table is ``<ZAID><suffix>`` (``8016.02c``); it is read
        back in strict mode and compared word for word before it replaces a
        file. The numbers read back are then examined on their own
        (:func:`kika.ace.physics.examine`: no negative cross section or probability,
        a total equal to its parts, ...); what it finds is in the stage's
        ``physics`` and in the report, and does not stop the writing. The light
        charged particles are written (PTYPE, NTRO, IXS), as ACER writes them. Each call appends its own ``write`` stage, whose
        ``omitted`` lists what the tables leave out (URR tables the URR stage
        did not produce, the heating when the plan has ``heating=False``, and
        what the encoder does not support).

        A table file replaces any file of the same name; ``replace`` governs
        only the xsdir entry. Tables are written one temperature at a time, in
        increasing order, so a failure at one temperature leaves the earlier
        tables on disk.

        Parameters
        ----------
        directory
            Output folder, created if missing.
        temperatures
            Temperatures in K, a number or a sequence, chosen among the
            broadened ones to a relative 1e-9. ``None`` writes all of them.
        extension
            Suffix of the table in place of the one derived from the
            temperature (``.02c`` at 293.6 K); it names one table, so it
            needs a single temperature.
        xsdir
            Add the line of each table to ``directory/xsdir`` (the path of
            the table is relative to it); the file is created if missing.
        replace
            When a table name is already in the xsdir, ``False`` refuses and
            ``True`` replaces that entry. It does nothing when ``xsdir`` is
            false.
        progress
            ``progress("write", fraction)``: ``None`` at the start, then floats
            up to 1.0.

        Returns
        -------
        list of pathlib.Path
            The table files written, in increasing temperature.

        Raises
        ------
        ProcessingOutputError
            ``ace-needs-temperature`` when nothing was broadened;
            ``ace-temperature-not-processed`` for a requested temperature that
            was not; ``ace-table-exists`` when the xsdir names a table and
            ``replace`` is false (that table file has then been written, only
            the xsdir is unchanged, and the tables of earlier temperatures stay
            on disk); ``ace-failed`` for any other failure,
            including an ``extension`` with more than one temperature.
        """
        from kika.ace.model_adapter import encodeAce
        from kika.ace.writers.write_ace import write_ace_checked
        from kika.ace.xsdir import XsdirEntryExists, add_xsdir_entry, xsdir_line_for
        from kika.nuclear_data.model import ConversionReport

        t0 = time.perf_counter()
        directory = Path(directory)
        if progress:
            progress("write", None)
        temps = list(self.temperatures)
        written, omitted, physics = [], [], {}
        try:
            self._refuse_without_urr_tables()
            if not temps or not self._broadened:
                raise ProcessingOutputError(
                    "ace-needs-temperature", PROCESSING_REJECTION_CATEGORIES["ace-needs-temperature"])
            if temperatures is not None:
                wanted = [float(t) for t in np.atleast_1d(temperatures)]
                missing = [t for t in wanted if not any(abs(t - T) <= 1e-9 * T for T in temps)]
                if missing:
                    raise ProcessingOutputError(
                        "ace-temperature-not-processed",
                        f"{missing} K not broadened in this run; broadened: {temps}")
                temps = [T for T in temps if any(abs(t - T) <= 1e-9 * T for t in wanted)]
            if extension is not None and len(temps) != 1:
                raise ProcessingOutputError(
                    "ace-failed", f"extension={extension!r} names one table, and {len(temps)} "
                                  f"temperatures {temps} were asked for")
            processed, processing_report, omit = self._processed_suite(progress, category="ace-failed")
            omitted += self._tapeOnly.get("the ACE tables", [])
            if "urr" in omit:
                omitted.append("URR probability tables (the URR stage did not produce them)")
            if "kerma" in omit:
                omitted.append(NO_HEATING_ACE)
            elif not _has_kerma(processed):
                omitted.append(NO_KERMA_ACE)
            report = ConversionReport()
            directory.mkdir(parents=True, exist_ok=True)
            for i, T in enumerate(temps):
                try:
                    ace, _ = encodeAce(processed, T, extension=extension, report=report)
                    name = f"{ace.header.zaid}{ace.header.extension}"
                    target = directory / name
                    physics[name] = _examined(write_ace_checked(ace, target))
                except ProcessingOutputError:
                    raise
                except Exception as error:
                    raise ProcessingOutputError("ace-failed",
                                                f"{T:g} K: {type(error).__name__}: {error}") from error
                if xsdir:
                    try:
                        add_xsdir_entry(directory / "xsdir", xsdir_line_for(ace, name), replace=replace)
                    except XsdirEntryExists as error:
                        raise ProcessingOutputError("ace-table-exists", str(error)) from error
                written.append(target)
                if progress:
                    progress("write", (i + 1) / len(temps))
            omitted += list(processing_report.unsupported) + list(report.unsupported)
        except ProcessingOutputError as error:
            self._written("ace", t0, directory, error, temperatures=temps, files=[str(p) for p in written])
            raise
        summary = (f"ACE {', '.join(p.name for p in written)}"
                   + ("; with URR probability tables" if self._urr else "")
                   + ("; omitted: " + "; ".join(omitted) if omitted else ""))
        self._written("ace", t0, directory, summary=summary, temperatures=temps,
                      files=[str(p) for p in written], omitted=omitted,
                      gas=list(getattr(processed, "gasReplaced", None) or []), physics=physics,
                      tables=dict(processing_report.tableChecks), notes=_notes_of(processing_report, report))
        return written

    def write_dosimetry_ace(self, directory, *, temperatures=None, extension: str | None = None,
                            xsdir: bool = True, replace: bool = False,
                            progress: Progress | None = None) -> list:
        """Write one dosimetry ACE table (``.NNy``) per broadened temperature into ``directory``.

        Reaction cross sections only, each on its own grid, for reaction-rate
        tallies (:mod:`kika.ace.model_adapter.dosimetry` says which): every
        cross section with an MT as this run processed it at that temperature
        (MT 1 and the sums included), MT 301 and MT 444 when the heating stage
        ran, the gas production MT 203-207, and the MF 9 and MF 10 production
        cross sections numbered ``MT + 1000·(10 + LFS)`` as ACER numbers them.
        ZAID, suffix (``.02y`` at 293.6 K), header and xsdir follow
        :meth:`write_ace`; each table is read back in strict mode and compared
        word for word before it replaces a file.

        Each call appends its own ``write`` stage (``format`` ``ace``), whose
        ``omitted`` lists what each temperature's table dropped. As in
        :meth:`write_ace`, a table file replaces any file of the same name and
        ``replace`` governs only the xsdir entry.

        Parameters
        ----------
        directory, temperatures, extension, xsdir, replace, progress
            As in :meth:`write_ace`; the default suffix is that of the
            dosimetry table (``.02y`` at 293.6 K).

        Returns
        -------
        list of pathlib.Path
            The table files written, in increasing temperature.

        Raises
        ------
        ProcessingOutputError
            The categories of :meth:`write_ace`: ``ace-needs-temperature``
            (nothing was broadened), ``ace-temperature-not-processed``,
            ``ace-table-exists`` and ``ace-failed``.
        """
        import datetime

        from kika import __version__
        from kika._utils import ace_temperature_suffix
        from kika.ace.encoders.dosimetry import encode_dosimetry
        from kika.ace.model_adapter.dosimetry import dosimetryReactions
        from kika.ace.writers.write_ace import write_ace_checked
        from kika.ace.xsdir import XsdirEntryExists, add_xsdir_entry, xsdir_line_for
        from kika.hdf5.names import K_BOLTZMANN
        from kika.hdf5.processing import metastableIndex
        from kika.processing.productions import heated_productions

        t0 = time.perf_counter()
        directory = Path(directory)
        if progress:
            progress("write", None)
        temps = list(self.temperatures)
        written, omitted = [], []
        try:
            if not temps:
                raise ProcessingOutputError(
                    "ace-needs-temperature", PROCESSING_REJECTION_CATEGORIES["ace-needs-temperature"])
            if temperatures is not None:
                wanted = [float(t) for t in np.atleast_1d(temperatures)]
                missing = [t for t in wanted if not any(abs(t - T) <= 1e-9 * T for T in temps)]
                if missing:
                    raise ProcessingOutputError(
                        "ace-temperature-not-processed",
                        f"{missing} K not broadened in this run; broadened: {temps}")
                temps = [T for T in temps if any(abs(t - T) <= 1e-9 * T for t in wanted)]
            if extension is not None and len(temps) != 1:
                raise ProcessingOutputError(
                    "ace-failed", f"extension={extension!r} names one table, and {len(temps)} "
                                  f"temperatures {temps} were asked for")
            work = self._full_suite(progress, category="ace-failed")
            target_particle = work.PoPs[work.target] if work.target in work.PoPs else None
            if target_particle is None or getattr(target_particle, "Z", None) is None:
                raise ProcessingOutputError("ace-failed", "the suite states no Z and A for its target")
            za = 1000 * int(target_particle.Z) + int(target_particle.A)
            meta = metastableIndex(work)
            zaid = za + (300 + 100 * meta if meta else 0)
            attributes = getattr(self.reconstruction.suite.provenance, "attributes", None) or {}
            awr = attributes.get("atomic_weight_ratio")
            if awr is None:
                awr = (getattr(self.reconstruction.context, "atomic_weight_ratio", None)
                       or getattr(work.provenance, "awr", None))
            directory.mkdir(parents=True, exist_ok=True)
            heating = self.heating or {}
            for i, T in enumerate(temps):
                try:
                    tables = self.cross_sections(T)
                    reactions, dropped = dosimetryReactions(
                        work, tables, heated_productions(work, T, tables, thnmax=self.plan.thnmax,
                                                         thinning=self.plan.thinning), heating.get(T))
                    suffix = extension or ace_temperature_suffix(T) + "y"
                    comment = " ".join(x for x in (work.target, work.evaluation,
                                                   f"dosimetry (kika {__version__})") if x)
                    ace = encode_dosimetry(
                        reactions, zaid=zaid, extension=suffix, za=za, awr=float(awr),
                        temperature_mev=T * K_BOLTZMANN / 1.0e6, comment=comment,
                        date=datetime.date.today().strftime("%m/%d/%y"), matid=attributes.get("mat"))
                    name = f"{ace.header.zaid}{ace.header.extension}"
                    target = directory / name
                    write_ace_checked(ace, target)
                except ProcessingOutputError:
                    raise
                except Exception as error:
                    raise ProcessingOutputError("ace-failed",
                                                f"{T:g} K: {type(error).__name__}: {error}") from error
                omitted += [f"{T:g} K: {d}" for d in dropped]
                if xsdir:
                    try:
                        add_xsdir_entry(directory / "xsdir", xsdir_line_for(ace, name), replace=replace)
                    except XsdirEntryExists as error:
                        raise ProcessingOutputError("ace-table-exists", str(error)) from error
                written.append(target)
                if progress:
                    progress("write", (i + 1) / len(temps))
        except ProcessingOutputError as error:
            self._written("ace", t0, directory, error, temperatures=temps, files=[str(p) for p in written])
            raise
        summary = (f"dosimetry ACE {', '.join(p.name for p in written)}"
                   + ("; omitted: " + "; ".join(omitted) if omitted else ""))
        self._written("ace", t0, directory, summary=summary, temperatures=temps,
                      files=[str(p) for p in written], omitted=omitted)
        return written

    def report_document(self):
        """The processing report: did the run go well, and what exactly was done.

        Returns
        -------
        kika.endf.processing_report.ProcessingReport
            Built from the stages recorded so far, so ask for it after the
            files are written: each ``write_*`` call is one of the stages it
            reports. It offers ``to_text()``, ``to_html()``, ``to_dict()``,
            ``to_json()`` and ``save(path)``.
        """
        from .processing_report import ProcessingReport, build
        return ProcessingReport(build(self))

    def to_dict(self) -> dict:
        """Everything as plain types and float64 arrays (not lists): ``path``,
        ``plan``, ``evaluation``, ``stages``, ``thnmax_eV``, ``temperatures``,
        ``cross_sections`` (``{T: {MT: {"energies", "values"}}}``, 0.0 for 0 K)
        and ``probability_tables`` (as the property, or ``None``)."""
        plan = asdict(self.plan)
        plan["reconstruction"] = None if self.plan.reconstruction is None else repr(self.plan.reconstruction)
        temps = (0.0,) + self.temperatures
        return dict(
            path=str(self.reconstruction.path), plan=plan,
            evaluation=self.reconstruction.evaluation,
            stages=[asdict(s) for s in self.stages], thnmax_eV=self.thnmax, temperatures=list(temps),
            cross_sections={T: {mt: dict(energies=x, values=y)
                                for mt, (x, y) in self.cross_sections(T).items()} for T in temps},
            probability_tables=self.probability_tables)

    def __repr__(self):
        states = ", ".join(f"{s.stage}={s.status}" for s in self.stages)
        return f"<EndfProcessing {self.reconstruction.path.name}: {states}>"


def _neutrons_and_photons(processed):
    """A copy of a processed suite with only its neutron and photon products, the
    ones an OpenMC HDF5 file carries: the light charged particles ACE tabulates
    are added to a reaction's products and change nothing else."""
    suite = copy.deepcopy(processed)
    for name in ("reactions", "orphanProducts", "fissionComponents", "productions", "sums",
                 "incompleteReactions"):
        for reaction in getattr(suite, name, None) or []:
            channel = getattr(reaction, "outputChannel", None)
            if channel is None:
                continue
            products = channel.products.products
            products[:] = [p for p in products if p.pid in ("n", "photon")]
    return suite


def _heated_tables(work, label, broadened, hi, thinning):
    """``{MT: (E, sigma)}`` at one temperature: the broadened leaves below ``hi``,
    0 K above, on their union grid; the sums rebuilt from their leaves."""
    from kika.hdf5 import processing as hp
    from kika.processing.resonances.suite import _entries, _graph
    entries = {k: r for k, r in _entries(work).items() if label in r.crossSection.forms}
    graph, _ = _graph(entries, label)
    leaves = [k for k in entries if k not in graph]
    cold = {k: entries[k].crossSection[label] for k in leaves}
    # Each form's abscissae with a repeated energy (a step) nudged up as ACER
    # does, so the union keeps both sides of every step instead of a ramp.
    def knots(form):
        x, y = hp._flatten(form)
        return hp._strictly(x, y)[0]
    hot_grid = np.unique(np.concatenate([knots(broadened[k.label]) for k in leaves]))
    cold_grid = np.unique(np.concatenate([knots(f) for f in cold.values()]))
    # Off the grid, a threshold's first point is rounded to the 11-column field on writing and no longer reloads.
    firsts = np.array([hp._reactionRange(entries[k])[0] for k in leaves], dtype=float)
    grid = np.unique(np.concatenate([_on_field(hot_grid[hot_grid <= hi]), cold_grid[cold_grid > hi],
                                     firsts[(firsts > hot_grid[0]) & (firsts <= hi)]]))
    # Each reaction starts where the evaluation's MF3 starts (its threshold), with its
    # broadened value: a union-grid zero below it would put the first
    # energy under the kinematic threshold, which ACER flags. The leaves are
    # cut there before the sums are built, so the sums stay exact.
    values, starts = _heated_values(entries, graph, leaves, broadened, cold, grid, hi)
    faces = _threshold_faces(graph, leaves, values, starts, grid)
    if len(faces):
        grid = np.unique(np.concatenate([grid, faces]))
        values, starts = _heated_values(entries, graph, leaves, broadened, cold, grid, hi)
    mts = {k: entries[k].ENDF_MT for k in values if entries[k].ENDF_MT is not None}
    if thinning:
        thinned_grid, thinned = hp._thin(grid, {k: (values[k], starts[k]) for k in mts},
                                         hp.heatedTolerances(thinning)[1])
        grid = thinned_grid
        values = {k: v for k, (v, _) in thinned.items()}
        starts = {k: s for k, (_, s) in thinned.items()}
    grid = _contiguous(grid)
    return {mts[k]: (grid[starts[k]:], _contiguous(values[k][starts[k]:])) for k in mts}


def _on_field(grid):
    """Each node moved to its 11-column field energy, the nudged faces of a step kept: off the field,
    a node where a table crosses zero steeply reloads beyond the absolute floor."""
    from kika.processing.resonances.grid import _endf_field
    x = np.array(grid, dtype=float)
    close = np.diff(x) <= 2e-12 * x[1:]
    face = np.zeros(len(x), bool)
    face[1:] |= close
    face[:-1] |= close
    x[~face] = _endf_field(x[~face])
    return np.unique(x)


def _heated_values(entries, graph, leaves, broadened, cold, grid, hi):
    """``(values, starts)`` on ``grid``: each leaf zero below its first energy, each sum from its leaves."""
    from kika.hdf5 import processing as hp

    def start(key):
        first = hp._reactionRange(entries[key])[0]
        return min(int(np.searchsorted(grid, first * (1 - 1e-12), side="left")), len(grid) - 1)
    values, starts = {}, {}
    for k in leaves:
        values[k] = np.where(grid <= hi, hp._onGrid(broadened[k.label], grid), hp._onGrid(cold[k], grid))
        starts[k] = start(k)
        values[k][:starts[k]] = 0.0

    def total(key):
        if key not in values:
            values[key] = np.sum([total(c) for c in graph[key]], axis=0)
            starts[key] = min([start(key)] + [starts[c] for c in graph[key]])
        return values[key]
    for key in graph:
        total(key)
    return values, starts


def _threshold_faces(graph, leaves, values, starts, grid):
    """The 11-column field energy just below each leaf's first energy where a sum holding the leaf
    jumps there from a nonzero value, when the grid has no node between the two: the left face of
    the jump, written exactly. (A jump from zero is ``_zeros_on_field``'s.)"""
    from kika.processing.resonances.grid import field_neighbours

    def under(key):
        return {key} if key not in graph else set().union(*(under(c) for c in graph[key]))
    holders = {k: [s for s in graph if k in under(s)] for k in leaves}
    faces = set()
    for k in leaves:
        s = starts[k]
        if s == 0 or values[k][s] == 0 or not any(values[h][s - 1] != 0 for h in holders[k]):
            continue
        face = field_neighbours(np.nextafter(grid[s], -np.inf))[0]
        if face > grid[s - 1]:
            faces.add(face)
    return np.array(sorted(faces), dtype=float)


def _entries_of(suite):
    from kika.processing.resonances.suite import _entries
    return _entries(suite).values()


#: The label of the broadened forms a PENDF material is written from.
HEATED_LABEL = "heated"

#: ``write_pendf`` writes one material per broadened temperature, with MT153.
PENDF_TEMPERATURES_SUPPORTED = True


def _flat(form):
    """``(x, y)`` of a lin-lin form, the faces of a step kept as a repeated x."""
    from kika.hdf5 import processing as hp
    return hp._flatten(form)


def _steps_at_one_energy(x):
    """``x`` with each step face nudged up ~1e-12 for the union grid put back at the step's energy."""
    xs = np.array(x, dtype=float)
    nudged = np.flatnonzero(np.diff(xs) <= 2e-12 * xs[1:])
    # A one-ULP pair ending the grid is a step at the domain's end; joined, its right face is a one-point region.
    if len(xs) > 1 and xs[-1] == np.nextafter(xs[-2], np.inf):
        nudged = nudged[nudged != len(xs) - 2]
    xs[nudged + 1] = xs[nudged]
    return xs


def _short_steps(work, label, broadened):
    """``{MT: [E]}``: the leaves' steps whose right face ``_strictly`` moved short of 1e-12 or dropped."""
    from kika.hdf5 import processing as hp
    from kika.processing.resonances.suite import _entries, _graph
    entries = {k: r for k, r in _entries(work).items() if label in r.crossSection.forms}
    graph, _ = _graph(entries, label)
    out = {}
    for k, r in entries.items():
        if k in graph:
            continue
        steps = set(hp._shortSteps(hp._flatten(r.crossSection[label])[0]))
        steps.update(hp._shortSteps(hp._flatten(broadened[k.label])[0]))
        if steps:
            out[str(r.ENDF_MT if r.ENDF_MT is not None else k.label)] = sorted(steps)
    return out


def _domain_end_steps(tables):
    """The MTs whose table ends in a step held as a one-ULP rise, which :func:`_steps_at_one_energy` keeps."""
    return sorted(int(mt) for mt, (x, y) in tables.items()
                  if len(x) > 1 and x[-1] == np.nextafter(x[-2], np.inf)
                  and abs(y[-1] - y[-2]) > OWN_POINTS_RTOL * np.max(np.abs(y)))


def _end_steps_text(steps):
    return "; ".join(", ".join(f"MT{mt}" for mt in mts) + f" at {T:g} K" for T, mts in steps.items())


def _lone_nudged_faces(x, xr, table):
    """``(mask, j)``: step faces nudged to E(1+1e-12) whose partner at E ``table`` lacks;
    the 11-column field writes them at ``xr[j]`` = E, so they are compared there."""
    j = np.clip(np.searchsorted(xr, x, side="right") - 1, 0, len(xr) - 1)
    field = xr[j]
    gap = x - field
    return (gap >= 0.5e-12 * field) & (gap <= 2e-12 * field) & ~np.isin(field, table), j


def _heated_suite(rec, T, tables):
    """The reconstruction's (MF1-MF3) suite with a ``heated`` style at ``T``,
    each reaction on its own points (``ownPoints``)."""
    suite = copy.deepcopy(rec.suite)
    source = rec.result.label if rec.result.label in suite.styles.labels else "eval"
    return _add_heated(suite, HEATED_LABEL, T, tables, source, ownPoints=True)


#: ``ownPoints``: a point a reaction holds only because another reaction needs
#: it is dropped when the reaction, read lin-lin, reproduces it to this relative
#: tolerance -- far below the seven figures of an ENDF number, so nothing written
#: changes, while the table shrinks to its own grid.
OWN_POINTS_RTOL = 1.0e-9


def _zeros_on_field(x, y):
    """``x`` with each zero next to a nonzero value moved to the 11-column field energy between the two,
    when there is one: written there it reloads as zero, and nothing nonzero appears below a threshold."""
    from kika.processing.resonances.grid import field_neighbours
    x = np.array(x, dtype=float)
    for i in np.flatnonzero(y == 0):
        if i + 1 < len(x) and y[i + 1] != 0:
            moved = field_neighbours(x[i])[1]
            if moved < x[i + 1]:
                x[i] = moved
        elif i > 0 and y[i - 1] != 0:
            moved = field_neighbours(x[i])[0]
            if moved > x[i - 1]:
                x[i] = moved
    return x


def _add_heated(suite, label, T, tables, source, ownPoints=False):
    """Add a ``heated`` style ``label`` at ``T`` (derived from ``source``) and every
    reaction's broadened table under it, on the common union grid, steps
    restored as repeated energies (regions) so a writer keeps both faces.

    ``ownPoints`` keeps, for each reaction, only the points its own table needs
    (:data:`OWN_POINTS_RTOL`). On the union grid every reaction carries the
    knots of all the others -- ~9x the lines of BROADR's material for Fe-56 --
    and NJOY's ACER stops on such a tape."""
    from kika.algebra import thin_common_grid
    from kika.hdf5 import processing as hp
    from kika.nuclear_data.model import Heated, PhysicalQuantity
    grid = max((x for x, _ in tables.values()), key=len)
    for mt, (x, _) in tables.items():
        if x[0] < grid[0]:
            grid = x
    xs = _steps_at_one_energy(grid)
    # The date the style was made, which gnds.xsd requires on every derived
    # style (as `attach_broadening` dates its own).
    suite.styles.add(Heated(label, derivedFrom=source, date=_today(),
                            temperature=PhysicalQuantity(float(T), "K")))
    for reaction in list(suite.reactions) + list(suite.sums) + list(suite.fissionComponents):
        mt = reaction.ENDF_MT
        if mt is None or mt not in tables:
            continue
        x, y = tables[mt]
        full = np.zeros(len(grid))
        full[len(grid) - len(x):] = y
        if ownPoints:
            first = len(grid) - len(x)
            keep = thin_common_grid(xs, full[None, :], rtol=OWN_POINTS_RTOL, atol=0.0,
                                    keep=[first] if first > 0 else None)
            form = hp._pieces(_zeros_on_field(xs[keep], full[keep]), full[keep])
        else:
            form = hp._pieces(xs, full)
        form.label = label
        reaction.crossSection[label] = form
    return suite


def _mt153_values(table, T):
    """PURR's MF2/MT153 numbers for one temperature: the HEAD and LIST fields
    and the body, per energy E, then each band's probability (not cumulative),
    total, elastic, fission and capture rows (factors with LSSF=1, cross
    sections with LSSF=0) and a zero heating row."""
    from kika.processing.resonances.probability_tables import sigfig
    cdf = table.row("cdf")
    probability = np.diff(np.concatenate([np.zeros((cdf.shape[0], 1)), cdf], axis=1), axis=1)
    body = []
    for ie, E in enumerate(table.energies):
        body.append(sigfig(float(E), 7))
        for row in (probability[ie], table.row("total")[ie], table.row("elastic")[ie],
                    table.row("fission")[ie], table.row("capture")[ie]):
            body.extend(sigfig(float(v), 7) for v in row)
        body.extend([0.0] * table.bands)
    return body


def _insert_mt153(path, table, T, *, za, awr):
    """Put MF2/MT153 after MF2/MT151's SEND record, as PURR does."""
    from kika._records import format_endf_number
    lines = Path(path).read_text().rstrip("\n").split("\n")
    mat = int(lines[1][66:70])
    nbin, nunr = table.bands, len(table.energies)
    body = _mt153_values(table, T)

    def record(fields, seq):
        text = "".join(f if isinstance(f, str) else format_endf_number(f) for f in fields)
        return f"{text:<66}{mat:>4}{2:>2}{153:>3}{seq:>5}"

    def integer(n):
        return f"{int(n):>11}"
    new = [record([float(za), float(awr), integer(table.inelastic), integer(table.absorption),
                   integer(table.interpolation), integer(nbin)], 1),
           record([float(T), 0.0, integer(1 if table.multiplySmooth else 0), integer(0),
                   integer(len(body)), integer(nunr)], 2)]
    for i in range(0, len(body), 6):
        new.append(record([float(v) for v in body[i:i + 6]], len(new) + 1))
    new.append(f"{'':<66}{mat:>4}{2:>2}{0:>3}{99999:>5}")
    at = next(i for i, l in enumerate(lines)
              if l[70:72].strip() == "2" and l[72:75].strip() == "0" and l[66:70].strip() == str(mat))
    lines[at + 1:at + 1] = new[:-1] + [new[-1]]
    Path(path).write_text("\n".join(lines) + "\n", newline="\n")


def _check_mt153(path, table):
    """Parse MF2/MT153 back and compare it with the table, to seven digits."""
    from kika._records import parse_number as parse_endf_number
    lines = [l for l in Path(path).read_text().split("\n")
             if l[70:72].strip() == "2" and l[72:75].strip() == "153"]
    numbers = []
    for l in lines[2:]:
        for k in range(6):
            field = l[11 * k:11 * (k + 1)]
            if field.strip():
                numbers.append(parse_endf_number(field))
    expected = _mt153_values(table, 0.0)
    if len(numbers) != len(expected) or not np.allclose(numbers, expected, rtol=1e-6, atol=0.0):
        raise ProcessingOutputError("pendf-failed", "MF2/MT153 does not read back as written")


#: The heating sections HEATR adds to a PENDF with its default request and damage.
HEATING_MTS = (301, 444)


def _heating_section(mt, energies, values, za, awr, mat):
    """MF3/MT``mt`` text for one heating table, as HEATR writes it (QM = QI = 0)."""
    from kika.endf.model_adapter import encodeMF3MT
    from kika.hdf5 import processing as hp
    from kika.nuclear_data.model import CrossSection, EndfProvenance, OutputChannel, Q, Reaction, ReactionId
    form = hp._pieces(_steps_at_one_energy(energies), np.asarray(values, float))
    form.label = HEATED_LABEL
    reaction = Reaction(ReactionId(f"MT{mt}", ENDF_MT=mt), CrossSection({HEATED_LABEL: form}),
                        outputChannel=OutputChannel(Q=Q(value=0.0, unit="eV")),
                        provenance=EndfProvenance(mat=mat, awr=awr, za=za, qm=0.0, lr=0))
    section, _ = encodeMF3MT(reaction, mat, label=HEATED_LABEL, mergeRegions=True)
    return str(section).rstrip("\n").split("\n")


def _insert_heating(path, tables, T):
    """Put the MF3 heating sections of ``tables`` in the one-material tape at ``path``, in MT
    order, rebuild the MF1 directory, and check they read back."""
    from kika._records import parse_number, round_to_endf_field
    from kika.endf.read_endf import read_endf
    from kika.endf.writers.update_directory import update_mf1_directory
    lines = Path(path).read_text().rstrip("\n").split("\n")
    head = lines[1]
    mat = int(head[66:70])
    za, awr = int(round(parse_number(head[0:11]))), parse_number(head[11:22])
    for mt in sorted(tables):
        x, y = tables[mt]
        new = _heating_section(mt, x, y, za, awr, mat)
        mf3 = [i for i, l in enumerate(lines) if l[70:72].strip() == "3" and l[66:70].strip() == str(mat)]
        if not mf3:
            raise ProcessingOutputError("pendf-failed", f"{T:g} K: no MF3 to put MT{mt} in")
        # Before the first record of a higher MT, else before MF3's FEND (MT 0 and
        # the last MF3 line).
        at = next((i for i in mf3 if int(lines[i][72:75]) > mt), None)
        if at is None:
            at = mf3[-1]
        lines[at:at] = new
    Path(path).write_text("\n".join(lines) + "\n", newline="\n")
    if not update_mf1_directory(str(path), added_sections={(3, mt) for mt in tables}):
        raise ProcessingOutputError("pendf-failed", f"{T:g} K: the MF1 directory could not be rebuilt")
    tape = read_endf(str(path), mf_numbers=[3])
    for mt in sorted(tables):
        x, y = tables[mt]
        section = tape.mf[3].mt.get(mt)
        if section is None:
            raise ProcessingOutputError("pendf-failed", f"{T:g} K: MT{mt} missing on reload")
        back = np.asarray(section._cross_sections, float)
        # Exactly the fields as written: a fixed rtol refuses a field with a
        # two-digit exponent, which holds six digits (U-235's 0 K KERMA is
        # 5e12 eV*b at 1e-5 eV, rounded by up to 1.1e-6, as NJOY writes it).
        if len(back) != len(y) or not np.array_equal(back, round_to_endf_field(y)):
            raise ProcessingOutputError("pendf-failed", f"{T:g} K: MT{mt} does not read back as written")


def _on_grid(x, y, grid):
    """``y(x)`` read lin-lin on ``grid``, both faces of a step kept, zero below ``x[0]``."""
    from kika.hdf5 import processing as hp
    xs, ys = hp._strictly(np.asarray(x, float), np.asarray(y, float))
    return np.interp(grid, xs, ys, left=0.0, right=float(ys[-1]))


def _heating_grid(run, T):
    """``(grid, {MT: sigma on grid})`` at ``T``: the MT1 grid HEATR works on."""
    from kika.hdf5 import processing as hp
    tables = run.cross_sections(T)
    if T:
        # One union grid per temperature; each table is its tail from its threshold.
        grid = max((x for x, _ in tables.values()), key=len)
        sigma = {}
        for mt, (x, y) in tables.items():
            full = np.zeros(len(grid))
            full[len(grid) - len(x):] = y
            sigma[mt] = full
        return grid, sigma
    # 0 K: each reaction on its own compressed grid; read them all on MT1's.
    x1 = tables[1][0] if 1 in tables else np.unique(np.concatenate([x for x, _ in tables.values()]))
    grid, _ = hp._strictly(x1, np.zeros(len(x1)))
    return grid, {mt: _on_grid(x, y, grid) for mt, (x, y) in tables.items()}


#: Negative heating deeper than this fraction of the incident energy, per
#: collision, is material; shallower is the evaluation's rounding.
MATERIAL_NEGATIVE_HEATING = 1.0e-3


def _energyBalance(grid, sigma, result, kerma, upTo=2.0e7):
    """``{MT: {way, defect_share, energy_eV, photonless}}``: how each reaction's heat was had, and the largest
    energy its evaluation does not account for, over the heat there, up to ``upTo``."""
    here = (grid <= upTo) & (kerma > 0)
    table = {}
    for mt, defect in sorted(result.defect.items()):
        entry = dict(way=result.ways.get(mt, "photons of a sum" if mt in result.photonCross else "recoil"),
                     photonless=mt in result.photonless)
        if mt in sigma and np.any(here):
            share = np.where(here, sigma[mt] * defect / np.where(here, kerma, 1.0), 0.0)
            worst = int(np.argmax(np.abs(share)))
            entry.update(defect_share=float(share[worst]), energy_eV=float(grid[worst]))
        table[int(mt)] = entry
    if 5 in result.perReaction:  # its Q describes no single reaction: there is no defect to give
        table[5] = dict(way="stated" if np.any(result.perReaction[5][0]) else "nothing stated", photonless=False)
    return table


def _negative_heating(grid, kerma, sigma, result, gap=1.5, causes=2):
    """Where the KERMA is negative and which reactions make it so: one entry per
    region (negative energies closer than a factor ``gap`` belong together), with
    the energy of its lowest value per collision and the ``causes`` reactions
    whose own balance is most negative there (a reaction's KERMA per reaction
    times its cross section). Energies in eV, per collision in eV."""
    from kika._constants import MT_TO_REACTION
    total = sigma.get(1)
    if 2 in result.perReaction:
        # A slow neutron takes energy from the gas: the elastic's own negative heat is no defect.
        kerma = np.asarray(kerma) - np.minimum(result.perReaction[2][0], 0.0) * sigma[2]
    neg = np.flatnonzero(np.asarray(kerma) < 0)
    if total is None or not len(neg):
        return []
    name = lambda mt: f"MT{mt} {MT_TO_REACTION[mt]}" if mt in MT_TO_REACTION else f"MT{mt}"
    groups, start = [], 0
    for k in range(1, len(neg) + 1):
        if k == len(neg) or grid[neg[k]] > gap * grid[neg[k - 1]]:
            groups.append(neg[start:k])
            start = k
    out = []
    with np.errstate(divide="ignore", invalid="ignore"):
        per_collision = np.where(total > 0, np.asarray(kerma) / total, 0.0)
    for idx in groups:
        i = int(idx[np.argmin(per_collision[idx])])
        share = {mt: float(values[0][i] * sigma[mt][i] / total[i])
                 for mt, values in result.perReaction.items() if mt in sigma and total[i] > 0}
        parts = [(v, name(mt)) for mt, v in share.items()]
        worst = sorted(p for p in parts if p[0] < 0)[:causes]
        out.append(dict(from_eV=float(grid[idx[0]]), to_eV=float(grid[idx[-1]]), at_eV=float(grid[i]),
                        per_collision_eV=float(per_collision[i]), points=int(len(idx)),
                        material=bool(per_collision[i] < -MATERIAL_NEGATIVE_HEATING * grid[i]),
                        causes=[dict(what=w, per_collision_eV=v) for v, w in worst]))
    return out


def _heating(run, plan, report):
    """``(StageReport, {T: {301: (E, h), 444: (E, d)}})``; raises only a dead worker pool.

    The product distributions come from the OpenMC processing
    (:func:`kika.hdf5.processing.processSuite`, the slow part), reusing this
    run's broadening; the KERMA from :func:`kika.processing.heating.heatingOf`
    on each temperature's MT1 grid, with the energies lin-lin needs added."""
    from kika.hdf5 import processing as hp
    from kika.hdf5.exceptions import HDF5FormatError
    from kika.processing.heating_grid import heatingOnGrid
    from kika.processing.resonances import UnsupportedResonanceError
    from kika.processing.resonances.suite import _entries
    from kika.endf.model_adapter.derive.reactions import reactionBreakups, reactionQValues
    t0 = time.perf_counter()
    report("heating", None)
    temps = [0.0] + list(run.temperatures)
    details = dict(temperatures=temps, mts=list(HEATING_MTS), local=0)
    try:
        work, kept = run._shared_suite(category="heating-failed")
        out = hp.processSuite(work, temperatures=list(run.temperatures), thnmax=run.plan.thnmax,
                              context=run.reconstruction.context, thinning=plan.thinning,
                              workers=plan.workers, omit=("urr", "kerma", "damage"),
                              broadened={T: run._broadened[T] for T in run.temperatures}, kept=kept)
        report("heating", 0.5)
        target = work.PoPs[work.target]
        Z, A = (0, 1) if work.target == "n" else (int(target.Z), int(target.A))
        awr = float(out.provenance.attributes["atomic_weight_ratio"])
        # QM from the model when there is no MF3 header (a GNDS evaluation):
        # with Q in its place the balance of every level was off by its
        # excitation (Fe-56 by GNDS: KERMA x21 above MT51's threshold).
        qm = {mt: q for mt, (_, q) in reactionQValues(work).items() if q is not None}
        breakups = reactionBreakups(work)
        tables, notes, negative = {}, [], {}
        details["added_points"], details["steps_inside"] = {}, {}
        for i, T in enumerate(temps):
            grid, sigma = _heating_grid(run, T)
            before = len(grid)
            grid, sigma, result, steps = heatingOnGrid(
                out, grid, sigma, awr=awr, Z=Z, qm=qm, breakups=breakups, evaluation=work, zaTarget=1000 * Z + A,
                workers=plan.workers, displacements=True, ed=plan.displacement_energy, elastic=hp.elasticAtRest(work), temperature=T,
                thnmax=plan.thnmax, kept=kept)
            details["added_points"][f"{T:g}"], details["steps_inside"][f"{T:g}"] = len(grid) - before, steps
            kerma = result.kerma if result.fissionKerma is None else result.kerma + result.fissionKerma
            grid = _contiguous(grid)
            if i == 0:
                details["energy_balance"] = _energyBalance(grid, sigma, result, kerma)
            tables[T] = {444: (grid, _contiguous(result.damage))}
            if result.complete:
                tables[T] = {301: (grid, _contiguous(kerma)), **tables[T]}
            regions = _negative_heating(grid, kerma, sigma, result) if result.complete else None
            if regions:
                negative[f"{T:g}"] = regions
            run._displacements[T] = {name: (grid, _contiguous(v)) for name, v in result.displacements.items()}
            notes = result.notes
            report("heating", 0.5 + 0.5 * (i + 1) / len(temps))
    except Exception as error:
        _raise_run_fault(error)
        category = getattr(error, "category", None)
        if category not in PROCESSING_REJECTION_CATEGORIES or not str(category).startswith("heating"):
            category = ("heating-unsupported" if isinstance(error, UnsupportedResonanceError) else
                        "heating-distribution" if isinstance(error, HDF5FormatError) else "heating-failed")
        details["error"] = "".join(traceback.format_exception_only(type(error), error)).strip()
        return StageReport("heating", "rejected", time.perf_counter() - t0, category,
                           f"{PROCESSING_REJECTION_CATEGORIES[category]} ({error})", details), {}
    details["notes"] = list(notes)
    details["displacement_energy_eV"] = result.ed
    details["n_points"] = {T: int(len(t[444][0])) for T, t in tables.items()}
    if negative:
        details["negative"] = negative
    fissile = any(r.ENDF_MT in (18, 19) for r in _entries(work).values())
    models = sorted({name for v in run._displacements.values() for name in v})
    summary = (f"MT301 (KERMA) and MT444 (damage) at {', '.join(f'{T:g}' for T in temps)} K, "
               f"photons carried away" + ("; fission with the kinetic energy of its fragments (MF1/458)"
                                          if fissile else "")
               + (f"; displacements per atom ({', '.join(models)}) computed, which no ENDF or ACE "
                  f"section carries" if models else ""))
    category = None
    if not result.complete:
        category, details["mts"] = "heating-unsupported", [444]
        summary = (f"MT444 (damage) at {', '.join(f'{T:g}' for T in temps)} K, without MT301 (KERMA): "
                   f"{PROCESSING_REJECTION_CATEGORIES[category]}")
    return StageReport("heating", "done", time.perf_counter() - t0, category, summary, details), tables


def _working_suite(rec, suite=None):
    """A suite with the reconstruction as its 0 K forms, lin-lin, as the
    broadening reads them: a copy of the reconstruction's own (MF1-MF3) suite,
    which stays untouched so ``write_pendf`` still attaches and verifies the
    reconstruction itself, or ``suite``, a fresh decode of the whole tape for
    an output that needs the distributions too. Its orphan products (photons
    stated on a sum), productions (MF10) and GNDS's incomplete reactions carry
    no 0 K form; any other reaction must be one the reconstruction covered."""
    from kika.hdf5 import processing as hp
    work = copy.deepcopy(rec.suite) if suite is None else suite
    label = _add_zero_kelvin_forms(rec, work)
    notes = hp._m().ConversionReport()
    hp._linearised(work, notes)
    return work, label


def _add_zero_kelvin_forms(rec, work):
    """Add the reconstruction's forms and style to ``work`` as the engine gives them; returns their label."""
    from kika.nuclear_data.model import CrossSectionReconstructed
    from kika.processing.resonances.suite import _entries
    label = rec.result.label
    for key, reaction in _entries(work).items():
        if key not in rec.result.forms:
            if key.container in ("orphanProducts", "productions", "incompleteReactions"):
                continue
            raise ValueError(f"{key} is in the tape but not in the reconstruction")
        reaction.crossSection[label] = copy.deepcopy(rec.result.forms[key])
    work.styles.add(CrossSectionReconstructed(label, derivedFrom=rec.result.source_style,
                                              date=_today()))
    return label


def _broaden(rec, plan, report, given=None):
    """``(StageReport, {T: tables}, thnmax, work, raw)``; raises only a dead worker pool. ``work`` is
    the suite with its 0 K forms and ``raw`` the broadened forms
    (``{T: (forms, ceiling)}``), both ``None`` on a rejection. *given* is ``{T: forms}`` already
    broadened (a PENDF's), taken as they are."""
    from kika.hdf5 import processing as hp
    from kika.processing.doppler import UnsupportedDopplerError
    temps = plan.temperatures
    t0 = time.perf_counter()
    for T in temps:
        report(f"broaden:{T:g}", None)
    thnmax = None
    try:
        stated = rec.evaluation.get("temperature_K") or 0.0
        if stated:
            raise UnsupportedDopplerError(
                "mixed-source-temperature",
                f"the evaluation states its tables at {stated:g} K; its dosimetry table at that temperature or a "
                f"higher one: kika.endf.dosimetry_ace(path, directory, temperature=...)")
        work, label = _working_suite(rec)
        if hp.RECON_LABEL != label:
            raise RuntimeError(f"the reconstruction label {label!r} is not the broadening's {hp.RECON_LABEL!r}")
        given = given or {}
        missing = [T for T in temps if T not in given]
        broadened = hp._broadenAll(work, missing, hp._ceiling(work, plan.thnmax),
                                   hp.dopplerOptions(plan.thinning), plan.workers,
                                   progress=lambda i, f: report(f"broaden:{missing[i]:g}", float(f))) if missing else {}
        for T, forms in given.items():
            broadened[T] = forms, max(float(hp._flatten(form)[0][-1]) for form in forms.values())
        heated, shortened, thinned, below, short_sums = {}, {}, {}, {}, {}
        for T in temps:
            forms, hi = broadened[T]
            heated[T] = _heated_tables(work, label, forms, hi, plan.thinning)
            shortened[f"{T:g}"] = _short_steps(work, label, forms)
            below[f"{T:g}"] = _below_threshold(work, label, forms, heated[T])
            short_sums[f"{T:g}"] = _sums_below_threshold(work, label, forms, heated[T], hi, plan.thinning)
            if plan.thinning is not None:
                thinned[f"{T:g}"] = _thinning_check(work, label, forms, hi, heated[T], plan.thinning, T)
        thnmax = float(broadened[temps[0]][1])
        above = _kept_at_zero_kelvin(work, label, thnmax)
    except Exception as error:
        _raise_run_fault(error)
        category, engine = _engine_category(error)
        return StageReport("broaden", "rejected", time.perf_counter() - t0, category,
                           f"{PROCESSING_REJECTION_CATEGORIES[category]} ({error})",
                           dict(temperatures=list(temps), thnmax_eV=thnmax, engine_category=engine,
                                error="".join(traceback.format_exception_only(type(error), error)).strip())), \
            {}, thnmax, None, None
    points ={T: int(max(len(x) for x, _ in t.values())) for T, t in heated.items()}
    summary = ((f"broadened to {', '.join(f'{T:g}' for T in missing)} K up to {thnmax:g} eV; " if missing else "")
               + (f"{', '.join(f'{T:g}' for T in sorted(given))} K taken from the PENDF; " if given else "")
               + ", ".join(f"{n:,} points at {T:g} K" for T, n in points.items()))
    if above:
        summary += (f"; thnmax set: {len(above)} reactions keep their 0 K values above {thnmax:g} eV "
                    f"(MT {', '.join(str(mt) for mt in above)})")
    n_short = sum(len(e) for steps in shortened.values() for e in steps.values())
    if n_short:
        summary += (f"; {n_short} step right faces put short of the 1e-12 nudge, the next point "
                    f"being closer (short_steps)")
    # The broadening's own check, by MT: worst error on its reserved probes as a
    # share of its tolerance (1 is the tolerance; the engine refuses above it).
    from kika.processing.resonances.suite import _entries
    mt_of = {k.label: r.ENDF_MT for k, r in _entries(work).items()}
    verification = {f"{T:g}": {str(mt_of.get(label) or label): float(ratio)
                                for label, ratio in getattr(broadened[T][0], "verification", {}).items()}
                    for T in temps}
    return StageReport("broaden", "done", time.perf_counter() - t0, None, summary,
                       dict(temperatures=list(temps), given=sorted(given), thnmax_eV=thnmax, n_points=points,
                            zero_kelvin_above_thnmax=above, thinning_check=thinned, below_threshold_b=below,
                            sums_below_threshold=short_sums,
                            zero_kelvin_openings={f"{T:g}": list(getattr(broadened[T][0], "openings", ()))
                                                  for T in temps},
                            verification=verification, short_steps=shortened)), \
        heated, thnmax, work, broadened


def _thinning_check(work, label, forms, hi, tables, thinning, T):
    """:func:`kika.hdf5.processing._thinningCheck` on this stage's delivered tables, keyed by MT."""
    from kika.hdf5 import processing as hp
    from kika.processing.resonances.suite import _entries
    sources = {int(r.ENDF_MT): forms[k.label] for k, r in _entries(work).items() if k.label in forms}
    return hp._thinningCheck(sources, tables, hi, thinning, T)


def _below_threshold(work, label, forms, tables):
    """``{MT: b}``: the largest broadened value below the table's first energy, which is not delivered
    (each table starts where the evaluation's starts); only the nonzero ones."""
    from kika.hdf5 import processing as hp
    from kika.processing.resonances.suite import _entries
    out = {}
    for k, r in _entries(work).items():
        mt = int(r.ENDF_MT)
        if k.label not in forms or mt not in tables:
            continue
        x, y = (np.asarray(a, dtype=float) for a in hp._flatten(forms[k.label]))
        below = np.abs(y[x < tables[mt][0][0]])
        if below.size and below.max() > 0:
            out[str(mt)] = float(below.max())
    return out


def _sums_below_threshold(work, label, forms, tables, hi, thinning):
    """``{MT of a sum: {thresholds, missing_b, share, partial, energy_eV}}``: the thresholds under which
    the broadened values no partial delivers take the sum out of its tolerance, and the largest."""
    from kika.hdf5 import processing as hp
    from kika.processing.resonances.suite import _entries, _graph
    from kika.processing.tolerances import thermalFactor
    entries = {k: r for k, r in _entries(work).items() if label in r.crossSection.forms}
    graph, _ = _graph(entries, label)

    def under(key):
        return {key} if key not in graph else set().union(*(under(c) for c in graph[key]))
    first = {k: float(tables[int(entries[k].ENDF_MT)][0][0]) for k in entries
             if k not in graph and k.label in forms and entries[k].ENDF_MT is not None
             and int(entries[k].ENDF_MT) in tables}
    opening = np.array(sorted(set(first.values())))
    tail = {k: np.abs(hp._onGrid(forms[k.label], opening[opening <= at])) for k, at in first.items()}
    tolerance = (thinning or 1.0e-3) / thermalFactor(opening)
    out = {}
    for key in graph:
        mt = entries[key].ENDF_MT
        if mt is None or int(mt) not in tables:
            continue
        x, y = tables[int(mt)]
        leaves = [k for k in under(key) if k in first and x[0] < first[k] <= hi]
        rows = []
        for i in sorted({int(np.searchsorted(opening, first[k])) for k in leaves}):
            at = float(opening[i])
            tails = {k: float(tail[k][i]) for k in leaves if first[k] >= at}
            missing = sum(tails.values())
            true = missing + abs(float(y[np.searchsorted(x, at) - 1]))
            if missing > float(tolerance[i]) * true + hp.HEATED_FLOOR:
                rows.append((missing, missing / true, int(entries[max(tails, key=tails.get)].ENDF_MT), at))
        if rows:
            worst = max(rows)
            out[str(int(mt))] = dict(thresholds=len(rows), missing_b=worst[0], share=worst[1],
                                     partial=worst[2], energy_eV=worst[3])
    return out


def _kept_at_zero_kelvin(work, label, ceiling):
    """MTs of the reactions whose 0 K range goes past ``ceiling``: above it they stay at 0 K."""
    from kika.hdf5 import processing as hp
    from kika.processing.resonances.suite import _entries
    return sorted({int(r.ENDF_MT) for r in _entries(work).values()
                   if label in r.crossSection.forms and hp._reactionRange(r)[1] > ceiling})


def _urr(rec, plan, unresolved, report, work=None, broadened=None):
    """``(StageReport, {T: ProbabilityTables})``; raises only a dead worker pool. ``work`` and ``broadened``
    are the broadening stage's, ``None`` when it did not run."""
    if not plan.urr:
        return StageReport("urr", "skipped", summary="not requested"), {}
    if unresolved is None:
        return StageReport("urr", "skipped", category="urr-absent",
                           summary=PROCESSING_REJECTION_CATEGORIES["urr-absent"]), {}
    if not plan.temperatures:
        return StageReport("urr", "skipped", category="urr-no-temperature",
                           summary=PROCESSING_REJECTION_CATEGORIES["urr-no-temperature"]), {}
    from kika.hdf5.processing import urrTablesOf, urrTransportXS
    from kika.processing.resonances import UnsupportedResonanceError
    from kika.processing.resonances.probability_tables import (NegativeBackgroundError, NegativeResonanceError,
                                                               ProbabilityTableOptions)
    t0 = time.perf_counter()
    report("urr", None)
    options = ProbabilityTableOptions(bins=plan.urr_bins)
    details = dict(temperatures=list(plan.temperatures), bins=plan.urr_bins, ladders=options.ladders,
                   range_eV=unresolved["range_eV"])
    try:
        if work is None:
            work, _ = _working_suite(rec)
        tables = urrTablesOf(rec.suite, plan.temperatures, context=rec.context, workers=plan.workers,
                             options=options,
                             transportXS=urrTransportXS(work, broadened, plan.temperatures))
    except Exception as error:
        _raise_run_fault(error)
        category = ("urr-unsupported" if isinstance(error, UnsupportedResonanceError)
                    else "urr-negative-background" if isinstance(error, NegativeBackgroundError)
                    else "urr-negative-resonance" if isinstance(error, NegativeResonanceError) else "urr-failed")
        details["error"] = "".join(traceback.format_exception_only(type(error), error)).strip()
        return StageReport("urr", "rejected", time.perf_counter() - t0, category,
                           f"{PROCESSING_REJECTION_CATEGORIES[category]} ({error})", details), {}
    report("urr", 1.0)
    ne = len(next(iter(tables.values())).energies)
    details["n_energies"] = ne
    missed = {T: [float(e) for e, ok in zip(t.energies, t.statistics.converged) if not ok]
              for T, t in tables.items() if t.statistics.converged is not None}
    missed = {T: e for T, e in missed.items() if e}
    if missed:
        details["missed_eV"] = missed
        where = "; ".join(f"{T:g} K: {len(e)} of {ne} energies, first at {e[0]:g} eV" for T, e in missed.items())
        return StageReport("urr", "rejected", time.perf_counter() - t0, "urr-target-not-reached",
                           f"{PROCESSING_REJECTION_CATEGORIES['urr-target-not-reached']} Statistical error "
                           f"{options.errorTarget:.1%} not reached with {options.ladders} ladders ({where})",
                           details), {}
    drawn = np.concatenate([np.atleast_1d(np.asarray(t.statistics.ladders)) for t in tables.values()])
    details["ladders_drawn"] = dict(min=int(drawn.min()), median=float(np.median(drawn)), max=int(drawn.max()))
    lo, hi = unresolved["range_eV"]
    stopping = (f", drawn until the tables' statistical error reaches {options.errorTarget:.1%}"
                if options.errorTarget else "")
    negative = _negative_samples(tables, options.samples)
    if negative:
        details["negative_samples"] = negative
        n = sum(p[k] for points in negative.values() for p in points for k in ("elastic", "fission", "capture"))
        stopping += (f"; a negative MF3 background takes {n} sampled partial cross sections below zero, "
                     "used as the evaluation states them (no band is negative)")
    again = {T: int(np.sum(t.statistics.recomputedSamples)) for T, t in tables.items()}
    if any(again.values()):
        details["recomputed_samples"] = {float(T): n for T, n in again.items() if n}
        stopping += (f"; {sum(again.values())} samples between interfering levels were computed again with the exact "
                     "line of every level")
    return StageReport("urr", "done", time.perf_counter() - t0, None,
                       f"{plan.urr_bins} bands x {ne} energies ({lo:g}-{hi:g} eV) at "
                       f"{', '.join(f'{T:g}' for T in plan.temperatures)} K; "
                       f"{int(drawn.min())}-{int(drawn.max())} ladders per energy "
                       f"(median {np.median(drawn):g}){stopping}",
                       details), dict(tables)


def _negative_samples(tables, samples):
    """Per temperature, the energies where a negative MF3 background took ladder samples below zero."""
    out = {}
    for T, table in tables.items():
        st = table.statistics
        if st.negativeSamples is None:
            continue
        points = [dict(energy_eV=float(e), drawn=int(lad) * samples, total=int(n[0]), elastic=int(n[1]),
                       fission=int(n[2]), capture=int(n[3]))
                  for e, n, lad in zip(table.energies, np.asarray(st.negativeSamples),
                                       np.atleast_1d(st.ladders)) if n.any()]
        if points:
            out[float(T)] = points
    return out


def dosimetry_ace(path, directory, *, temperature: float | None = None, extension: str | None = None,
                  xsdir: bool = True, replace: bool = False) -> Path:
    """Write the dosimetry ACE table (``.NNy``) of an evaluation stated pointwise.

    For a tape with no resonance parameters to reconstruct (a dosimetry
    evaluation such as IRDFF-II, or a PENDF, ``LRP = 2``): every MF 3 cross
    section and every MF 9/10 production as the tape tabulates it, with its own
    interpolation laws, at the tape's own temperature, which is what ACER
    copies (:func:`kika.ace.model_adapter.dosimetry.pointwiseDosimetryReactions`).
    At a higher *temperature* each of those tables, the stated sums included, is
    broadened on its own from the tape's
    (:func:`kika.processing.productions.heated_table`): a dosimetry tape states a
    few reactions, and a sum of them is not its total. The tables of a natural
    element (A = 0) are broadened with the tape's mean mass, since the tape does
    not give its isotopes. A warning and the header comment then say how much the
    mass of its lightest or heaviest natural isotope would change them.
    A tape with resonance parameters is processed first:
    ``process_endf(path, ProcessingPlan(temperatures=...)).write_dosimetry_ace(...)``.

    The suffix is the temperature's (``.02y`` at 293.6 K, ``.01y`` at 0 K); a
    temperature with none needs ``extension``. The table is read back and compared
    word for word before it replaces a file of the same name.

    Parameters
    ----------
    path
        An ENDF-6 tape, with no resonance parameters or with ``LRP = 2``.
    directory
        Output folder, created if missing.
    temperature
        Kelvin, the tape's or higher. Default: the tape's. A tape stated at 0 K
        is taken to another by :func:`process_endf`.
    extension
        Suffix of the table, in place of the one derived from the temperature.
    xsdir
        Add the line of the table to ``directory/xsdir``, created if missing.
        The table file is written first.
    replace
        When the table name is already in the xsdir, ``False`` refuses and
        ``True`` replaces that entry. It does nothing when ``xsdir`` is false.

    Returns
    -------
    pathlib.Path
        The table file written, ``<ZAID><suffix>`` in *directory*.

    Raises
    ------
    ProcessingOutputError
        ``ace-failed`` for a tape with resonance parameters and ``LRP`` other
        than 2, a *temperature* below the tape's or, for a tape at 0 K, above
        it, a temperature with no suffix and no *extension*, or a failure
        after MF1 and MF2 are read; ``ace-table-exists`` when the xsdir names
        the table and *replace* is false (the table file has then been
        written, and only the xsdir is unchanged).
    FileNotFoundError
        If the tape is missing. A tape whose MF1 and MF2 cannot be read raises
        the reader's own exception, not ``ProcessingOutputError``.
    """
    import warnings

    out, _, notes = _pointwise_dosimetry(path, directory, temperature=temperature, extension=extension,
                                         xsdir=xsdir, replace=replace)
    for note in notes:
        warnings.warn(note, stacklevel=2)
    return out


def _pointwise_dosimetry(path, directory, *, temperature=None, extension=None, xsdir=True, replace=False):
    """``(path, omitted, notes)``: :func:`dosimetry_ace` with what the table leaves out and what to know of it."""
    import datetime

    from kika import __version__
    from kika._constants import ATOMIC_MASS, NATURAL_ABUNDANCE, NEUTRON_MASS_AMU
    from kika._utils import ace_temperature_suffix
    from kika.ace.encoders.dosimetry import encode_dosimetry
    from kika.ace.model_adapter.dosimetry import pointwiseDosimetryReactions
    from kika.ace.writers.write_ace import write_ace_checked
    from kika.ace.xsdir import XsdirEntryExists, add_xsdir_entry, xsdir_line_for
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.hdf5.names import K_BOLTZMANN
    from kika.hdf5.processing import metastableIndex
    from kika.processing.productions import heated_table, largest_change

    path, directory = Path(path), Path(directory)
    info = inspect_endf_processing(path)
    if info["evaluation"].get("lrp") != 2 and (info["resolved"] or info["unresolved"]):
        raise ProcessingOutputError(
            "ace-failed", f"{path.name} has resonance parameters; its dosimetry table needs them "
                          "reconstructed and broadened: process_endf(...).write_dosimetry_ace(...)")
    evaluation = info["evaluation"]
    stated = float(evaluation.get("temperature_K") or 0.0)
    T = stated if temperature is None or abs(temperature - stated) <= 1e-9 * stated else float(temperature)
    if T < stated:
        raise ProcessingOutputError("ace-failed", f"{path.name} states its tables at {stated:g} K: they cannot be "
                                                  f"taken to {T:g} K")
    if T > stated == 0.0:
        raise ProcessingOutputError("ace-failed", f"{path.name} states its tables at 0 K; its dosimetry table at "
                                                  f"{T:g} K: process_endf(...).write_dosimetry_ace(...)")
    try:
        suffix = extension or ace_temperature_suffix(T) + "y"
    except ValueError as error:
        raise ProcessingOutputError("ace-failed", f"{error}; pass extension=") from None
    try:
        suite, _ = decodeReactionSuite(read_endf(str(path)))
        target = suite.PoPs[suite.target] if suite.target in suite.PoPs else None
        za = 1000 * int(target.Z) + int(target.A)
        meta = metastableIndex(suite)
        awr = float(evaluation["awr"])
        isotopes = sorted(NATURAL_ABUNDANCE.get(za, ())) if za % 1000 == 0 else []
        changes, notes = {}, []

        def broadened(table, name):
            out = heated_table(table, awr=awr, source=stated, temperature=T, name=name)
            if len(isotopes) > 1:
                changes[name] = max(largest_change(out, heated_table(
                    table, awr=ATOMIC_MASS[isotope] / NEUTRON_MASS_AMU, source=stated, temperature=T, name=name))
                    for isotope in (isotopes[0], isotopes[-1]))
            return out

        reactions, omitted = pointwiseDosimetryReactions(suite, None if T == stated else broadened)
        comment = " ".join(x for x in (suite.target, suite.evaluation, f"dosimetry (kika {__version__})") if x)
        if changes:
            notes.append(
                f"{path.name}: {suite.target} is a natural element, broadened with its mean mass. The mass of its "
                f"lightest or heaviest natural isotope changes a table at some energy by up to: "
                + ", ".join(f"{name} {change:.1e}" for name, change in changes.items())
                + ". This is a sensitivity, not a bound of the error")
            comment = f"{suite.target} natural element; mass of one isotope: up to {max(changes.values()):.1e}. " + comment
        ace = encode_dosimetry(reactions, zaid=za + (300 + 100 * meta if meta else 0), extension=suffix, za=za,
                               awr=awr, temperature_mev=T * K_BOLTZMANN / 1.0e6,
                               comment=comment, date=datetime.date.today().strftime("%m/%d/%y"),
                               matid=evaluation.get("mat"))
        directory.mkdir(parents=True, exist_ok=True)
        name = f"{ace.header.zaid}{ace.header.extension}"
        out = directory / name
        write_ace_checked(ace, out)
    except ProcessingOutputError:
        raise
    except Exception as error:
        raise ProcessingOutputError("ace-failed", f"{type(error).__name__}: {error}") from error
    if xsdir:
        try:
            add_xsdir_entry(directory / "xsdir", xsdir_line_for(ace, name), replace=replace)
        except XsdirEntryExists as error:
            raise ProcessingOutputError("ace-table-exists", str(error)) from error
    return out, omitted, notes


def photonuclear_table(path, *, extension: str | None = None):
    """The photonuclear ACE table (``.NNu``) of an ENDF photonuclear evaluation,
    built and not written: an :class:`~kika.ace.classes.ace.Ace` whose ``report``
    says what the table leaves out or approximates. :func:`photonuclear_ace`
    writes it; :func:`kika.process` keeps it between processing and writing.

    Raises :class:`ProcessingOutputError` (``ace-failed``): not a photonuclear
    tape, resonance parameters, unreadable tape.
    """
    import datetime

    from kika import __version__
    from kika._utils import ace_temperature_suffix
    from kika.ace.encoders.photonuclear import encode_photonuclear
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.hdf5.processing import metastableIndex
    from kika.ace.processing.photonuclear import photonuclearTable

    path = Path(path)
    info = inspect_endf_processing(path)
    if info["resolved"] or info["unresolved"]:
        raise ProcessingOutputError("ace-failed", f"{path.name} has resonance parameters; a photonuclear "
                                                  f"evaluation states its cross sections pointwise")
    evaluation = info["evaluation"]
    try:
        suffix = extension or ace_temperature_suffix(0.0) + "u"
        suite, _ = decodeReactionSuite(read_endf(str(path)))
        if suite.projectile != "photon":
            raise ProcessingOutputError("ace-failed", f"{path.name} is not a photonuclear evaluation "
                                                      f"(projectile {suite.projectile!r})")
        table = photonuclearTable(suite)
        meta = metastableIndex(suite)
        target = suite.PoPs[suite.target]
        comment = " ".join(x for x in (suite.target, suite.evaluation, f"photonuclear (kika {__version__})") if x)
        ace = encode_photonuclear(table, zaid=table.za + (300 + 100 * meta if meta else 0), extension=suffix,
                                  awr=float(evaluation.get("awr") or table.awr), temperature_mev=0.0,
                                  comment=comment, date=datetime.date.today().strftime("%m/%d/%y"),
                                  matid=evaluation.get("mat"), z=int(target.Z), a=int(target.A))
        ace.report = table.report
    except ProcessingOutputError:
        raise
    except Exception as error:
        raise ProcessingOutputError("ace-failed", f"{type(error).__name__}: {error}") from error
    return ace


def write_checked_ace(ace, directory, *, xsdir: bool = True, replace: bool = False) -> Path:
    """Write a built ACE table as ``<ZAID><suffix>`` into ``directory``: read back
    and compared word for word before it replaces a file, its line added to
    ``directory/xsdir`` unless ``xsdir`` is false.

    Raises :class:`ProcessingOutputError`: ``ace-failed``, ``ace-table-exists``.
    """
    from kika.ace.writers.write_ace import write_ace_checked
    from kika.ace.xsdir import XsdirEntryExists, add_xsdir_entry, xsdir_line_for

    directory = Path(directory)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        name = f"{ace.header.zaid}{ace.header.extension}"
        out = directory / name
        write_ace_checked(ace, out)
    except Exception as error:
        raise ProcessingOutputError("ace-failed", f"{type(error).__name__}: {error}") from error
    if xsdir:
        try:
            add_xsdir_entry(directory / "xsdir", xsdir_line_for(ace, name), replace=replace)
        except XsdirEntryExists as error:
            raise ProcessingOutputError("ace-table-exists", str(error)) from error
    return out


def photonuclear_ace(path, directory, *, extension: str | None = None, xsdir: bool = True,
                     replace: bool = False) -> Path:
    """Write the photonuclear ACE table (``.NNu``) of an ENDF photonuclear evaluation (sublibrary ``g``).

    The tape's reactions, their sum, the heating number and, per emitted particle
    (n, γ, p, d, t, ³He, α), its production, yields, angles and energy laws, at
    0 K, as ``kika.ace.processing.photonuclear.photonuclearTable`` makes them
    (the method and its choices are there). The suffix is the 0 K one (``.01u``)
    unless ``extension`` is given. The table is read back and compared word for
    word before it replaces a file of the same name. What the table leaves out
    or approximates is the report of ``photonuclearTable``.

    Parameters
    ----------
    path
        An ENDF-6 photonuclear tape, with no resonance parameters.
    directory
        Output folder, created if missing.
    extension
        Suffix of the table, in place of ``.01u``.
    xsdir
        Add the line of the table to ``directory/xsdir``, created if missing.
        The table file is written first.
    replace
        When the table name is already in the xsdir, ``False`` refuses and
        ``True`` replaces that entry. It does nothing when ``xsdir`` is false.

    Returns
    -------
    pathlib.Path
        The table file written, ``<ZAID><suffix>`` in *directory*.

    Raises
    ------
    ProcessingOutputError
        ``ace-failed`` for a tape that is not photonuclear, one with resonance
        parameters, or a failure after MF1 and MF2 are read; ``ace-table-exists``
        when the xsdir names the table and *replace* is false (the table file
        has then been written, and only the xsdir is unchanged).
    FileNotFoundError
        If the tape is missing. A tape whose MF1 and MF2 cannot be read raises
        the reader's own exception, not ``ProcessingOutputError``.
    """
    return write_checked_ace(photonuclear_table(path, extension=extension), directory, xsdir=xsdir,
                             replace=replace)


def process_endf(path, plan: ProcessingPlan | None = None, progress: Progress | None = None) -> EndfProcessing:
    """Process an ENDF-6 neutron tape stage by stage, and keep every result in memory.

    The stages, in order, are ``read``, ``decode`` and ``reconstruct`` (the 0 K
    cross sections), ``broaden`` (free-gas Doppler broadening at each
    temperature of the plan), ``urr`` (probability tables of the unresolved
    range) and ``heating`` (MT301 and MT444, only when ``plan.heating`` is
    ``True``). Nothing is written: the PENDF, HDF5, ACE and GNDS files come from
    the ``write_*`` methods of the result.

    ``read``, ``decode`` and ``reconstruct`` raise: without the 0 K cross
    sections there is nothing to show. The later stages raise only when one of
    their worker processes dies, a fault of the run. A stage
    the material does not admit is recorded as ``rejected``, with a category of
    ``PROCESSING_REJECTION_CATEGORIES`` in ``kika.endf.process``; a stage
    that does not apply, or that the plan did not ask for, is ``skipped``; and
    the results of the earlier stages are kept either way. Read them from
    :attr:`EndfProcessing.stages`.

    Called from a daemonic process, which may not start children, the
    broadening and the URR tables run in this process; the threaded stages keep
    ``plan.workers``. The results do not depend on the number of workers.

    Parameters
    ----------
    path
        The ENDF-6 tape.
    plan
        What to do and with which options; ``None`` is ``ProcessingPlan()``:
        room temperature (293.6 K), broadening, URR tables, no heating stage.
    progress
        ``progress(stage, fraction)``, called with the stages ``read``,
        ``decode``, ``reconstruct``, ``broaden:<T>`` (one per temperature, with
        ``T`` formatted ``%g``; the temperatures run in parallel, so their
        calls interleave), ``urr`` and ``heating``. ``fraction`` is ``None``
        when a stage starts and then a float in (0, 1].

    Returns
    -------
    EndfProcessing
        The stage reports, the cross sections at 0 K and at each broadened
        temperature, the probability tables and the heating, with the methods
        that write the outputs.

    Raises
    ------
    ~kika.processing.resonances.UnsupportedResonanceError
        If the evaluation uses resonance data the reconstruction does not
        support, or a reaction leaves its products to a File 6 that is not on
        the tape (LR = 1); its ``category`` is in ``kika.processing.REJECTION_CATEGORIES``.
    ~kika.processing.resonances.ReconstructionConvergenceError
        If the reconstruction exhausts its point or iteration budget or fails
        its verification; same ``category`` convention.
    RuntimeError
        If a worker process of the broadening, URR or heating stage dies, or if
        called while a worker process is importing the caller's main script
        (start the run under ``if __name__ == "__main__":``, or use
        ``ProcessingPlan(workers=1)``).
    """
    from .reconstruction import reconstruct_endf
    plan, report = _start(plan, progress)
    rec = reconstruct_endf(path, options=plan.reconstruction, progress=report, workers=plan.workers)
    _require_products(rec)
    return _finish(rec, plan, report, "endf")


def _require_products(rec):
    """:func:`~kika.processing.gas_production.requireProducts` of a tape read up to MF3."""
    from kika.processing.gas_production import requireProducts
    from .read_endf import read_endf
    if any(getattr(r.provenance, "lr", None) == 1 for r in rec.suite.reactions):
        requireProducts(rec.suite, listed=set(getattr(read_endf(str(rec.path), mf_numbers=[6]).mf.get(6), "mt", ())))


def _start(plan, progress):
    """The plan and the progress callback. A daemonic process may not start
    children: its process pools stay in-process (:func:`kika.processing.workers.can_spawn`)."""
    import multiprocessing
    if getattr(multiprocessing.current_process(), "_inheriting", False):
        # A spawned worker is importing the caller's main script, and the
        # script starts a run at module level. Running it here would redo the
        # whole processing in every worker; stop at once, so the parent's pool
        # breaks and the parent raises saying why (_raise_run_fault).
        raise RuntimeError(
            "process_endf/process_gnds was called while a worker process was importing the "
            "main script: start the run under `if __name__ == \"__main__\":`, or use "
            "ProcessingPlan(workers=1)")
    plan = ProcessingPlan() if plan is None else plan
    report = (lambda stage, fraction: progress(stage, fraction)) if progress else (lambda *_: None)
    return plan, report


def _finish(rec, plan, report, source_format, decode_details=None, aside=None, pendf=None):
    """Every stage after the reconstruction, the same for ENDF, GNDS and a PENDF (*pendf*, its ``PendfSource``)."""
    ev = rec.evaluation or {}
    resolved, unresolved = _ranges(ev)
    stats = rec.report
    n_points = int(stats.get("stored_points") or 0)
    stages = [
        StageReport("read", "done", rec.timings.get("read"), None,
                    f"{ev.get('zsymam') or rec.suite.target}, MAT {ev.get('mat')}, "
                    f"{ev.get('library') or 'unknown library'}",
                    dict(mat=ev.get("mat"), za=ev.get("za"), library=ev.get("library"),
                         temperature_K=ev.get("temperature_K"))),
        StageReport("decode", "done", rec.timings.get("decode"), None,
                    f"{len(rec.result.forms)} reactions; mass and spin from {rec.context_source}"
                    + ("; the file's own reconstruction is ignored, kika reconstructs from the "
                       "evaluated resonances" if (decode_details or {}).get("source_reconstruction") else ""),
                    dict(n_reactions=len(rec.result.forms), context_source=rec.context_source,
                         **(decode_details or {}))),
        StageReport("reconstruct", "done", rec.timings.get("reconstruct"), None,
                    f"{_resonance_line(resolved, unresolved)}; {n_points:,} points at 0 K",
                    dict(n_points=n_points,
                         n_resonances=resolved["resonances"] if resolved else 0,
                         formalisms=resolved["formalisms"] if resolved else [],
                         resolved_range_eV=resolved["range_eV"] if resolved else None,
                         unresolved_range_eV=unresolved["range_eV"] if unresolved else None,
                         native_kernel=rec.native_kernel)),
    ]
    heated, thnmax, work, raw = {}, None, None, None
    if plan.temperatures and plan.broaden:
        stage, heated, thnmax, work, raw = _broaden(rec, plan, report, given=pendf.heated if pendf else None)
    else:
        stage = StageReport("broaden", "skipped", summary="not requested" + (
            "" if plan.temperatures else " (0 K only)"))
    stages.append(stage)
    stage, urr_tables = _urr(rec, plan, unresolved, report, work, raw)
    stages.append(stage)
    run = EndfProcessing(rec, plan, stages, heated, thnmax, urr_tables, broadened=raw,
                         source_format=source_format)
    run._aside = aside or {}
    run.pendf = pendf
    if not plan.heating:
        stages.append(StageReport("heating", "skipped", summary="not requested"))
    elif plan.temperatures and plan.broaden and not heated:
        stages.append(StageReport("heating", "skipped", summary="the broadening was rejected; "
                                  "heating needs every requested temperature"))
    else:
        stage, run._heating = _heating(run, plan, report)
        stages.append(stage)
    return run


def process_gnds(path, plan: ProcessingPlan | None = None, progress: Progress | None = None) -> EndfProcessing:
    """Process a GNDS neutron evaluation stage by stage: the same stages,
    contract and outputs as :func:`process_endf`, read from a
    ``reactionSuite`` instead of an ENDF tape.

    The 0 K cross sections are always kika's, reconstructed from the evaluated
    resonance parameters (``eval``). A ``crossSectionReconstructed`` (FUDGE's
    ``recon``) or any other processed style the file carries is set aside, and
    the ``decode`` stage says so (``details["source_reconstruction"]``): every
    later table then has kika's tolerance and verification, as from ENDF.
    A file with no resonance parameters takes its evaluated pointwise cross
    sections as they are. The MAT of the outputs is the one the evaluation's
    ``endfCompatible`` text states, when it does.

    Parameters
    ----------
    path
        The GNDS ``reactionSuite`` file. The covariance suite it names is read only when a
        covariance is asked of the run.
    plan
        As in :func:`process_endf`; ``None`` is ``ProcessingPlan()``.
    progress
        As in :func:`process_endf`.

    Returns
    -------
    EndfProcessing
        As :func:`process_endf` returns it, with ``source_format`` ``"gnds"``.

    Raises
    ------
    ~kika.processing.resonances.UnsupportedResonanceError
        With ``category`` ``context-missing`` if the file states no target mass
        or spin in PoPs, which the reconstruction needs; also the errors of
        the ``reconstruct`` stage of :func:`process_endf`.
    ~kika.processing.resonances.ReconstructionConvergenceError
        As in :func:`process_endf`.
    RuntimeError
        As in :func:`process_endf`.
    """
    plan, report = _start(plan, progress)
    rec, set_aside, aside = _reconstruct_gnds(path, options=plan.reconstruction, report=report,
                                              workers=plan.workers)
    details = dict(source_format="gnds")
    if set_aside:
        details["source_reconstruction"] = f"{', '.join(set_aside)} in the file, ignored"
    return _finish(rec, plan, report, "gnds", details, aside)


def _reconstruct_gnds(path, *, options=None, report=lambda *_: None, workers=None):
    """``(EndfReconstruction, the processed styles ignored, the containers set aside)`` of a GNDS file."""
    import kika
    from kika.processing.resonances import ENGINE_VERSION, ReconstructionOptions, native_available, reconstruct_suite
    from .reconstruction import DEFAULT_MAX_POINTS, EndfReconstruction
    path = Path(path)
    timings = {}
    t0 = time.perf_counter()
    report("read", None)
    suite = kika.read(str(path), format="gnds", covariances=False)
    timings["read"] = time.perf_counter() - t0
    report("read", 1.0)

    t0 = time.perf_counter()
    report("decode", None)
    set_aside = _set_aside_processed(suite)
    # Orphan products (photons stated on a sum, MT4/103-107) and productions
    # (MF10-like, under a reaction's MT) share another reaction's MT and carry
    # no resonance contribution: they sit out of the reconstruction, as an ENDF
    # tape's MF1-MF3 read never has them, and come back for the outputs that
    # carry them (write_hdf5, write_gnds). So do FUDGE's incomplete reactions:
    # a cross section with no products, which on the tape is an MF10 production
    # (B-VIII.1 W-182's MT18 above 58 MeV) or a stated gas production that the
    # computed one replaces (Li-7's MT203-207); 12 files refused to process.
    aside = {name: getattr(suite, name) for name in ("orphanProducts", "productions",
                                                      "incompleteReactions")}
    for name, container in aside.items():
        setattr(suite, name, type(container)())
    context, source = _context_from_model(suite)
    evaluation = _gnds_evaluation(suite, path)
    timings["decode"] = time.perf_counter() - t0
    report("decode", 1.0)

    t0 = time.perf_counter()
    report("reconstruct", None)
    options = ReconstructionOptions(max_points=DEFAULT_MAX_POINTS) if options is None else options
    try:
        result = reconstruct_suite(suite, context, options=options, workers=workers,
                                   progress=lambda f: report("reconstruct", f))
    except ValueError as error:
        if "NeutronContext" not in str(error):
            raise
        from kika.processing.resonances import UnsupportedResonanceError
        raise UnsupportedResonanceError(
            "the GNDS file states no target mass or spin in PoPs, which the resonance "
            "reconstruction needs", category="context-missing") from error
    timings["reconstruct"] = time.perf_counter() - t0
    rec = EndfReconstruction(path, suite, result, context, source, timings, ENGINE_VERSION,
                             evaluation=evaluation, native_kernel=native_available(),
                             workers=workers)
    return rec, set_aside, aside


def _set_aside_processed(suite):
    """Drop every style that is not evaluated (FUDGE's ``recon``, ``heated``...)
    and the cross-section forms under them; return their labels."""
    from kika.nuclear_data.model import Evaluated, Styles
    from kika.processing.resonances.suite import _entries
    kept = [st for st in suite.styles if isinstance(st, Evaluated)]
    dropped = [st.label for st in suite.styles if not isinstance(st, Evaluated)]
    if not dropped:
        return []
    for reaction in _entries(suite).values():
        for label in dropped:
            if label in reaction.crossSection.forms:
                del reaction.crossSection.forms[label]
    suite.styles = Styles(kept)
    return dropped


def _context_from_model(suite):
    """``(NeutronContext or None, source)``: the RML elastic pair when there is
    one, as for ENDF; otherwise ``None``, and the reconstruction takes the
    target's mass and spin from PoPs."""
    from kika.processing.resonances import NeutronContext
    resonances = suite.resonances
    if resonances is None or (not resonances.resolved and resonances.unresolved is None):
        return None, "no resonance physics"
    for region in resonances.resolved or []:
        for pair in getattr(region.formalism, "resonanceReactions", None) or []:
            if getattr(pair, "reactionMT", None) == 2 and getattr(pair, "kinematics", None) is not None:
                b = pair.kinematics.particleB
                return NeutronContext(b.massRatio, b.spin), "RML elastic pair"
    return None, "PoPs mass and spin"


def _gnds_evaluation(suite, path):
    """What ``evaluation_summary`` gives for an ENDF tape, from the model."""
    import re
    from kika.nuclear_data.model import Evaluated
    from .reconstruction_report import KRM_NAMES, file_sha256
    out = dict(file=Path(path).name, path=str(Path(path).resolve()), sha256=file_sha256(path),
               library=getattr(suite, "evaluation", None) or None)
    target = suite.PoPs[suite.target] if suite.target in suite.PoPs else None
    if target is not None and getattr(target, "Z", None) is not None:
        out["za"] = int(target.Z) * 1000 + int(target.A)
        out["zsymam"] = str(suite.target)
        try:
            if suite.projectile == "n":
                neutron = suite.PoPs[suite.projectile]
                out["awr"] = target.mass.convertedTo("amu").value / neutron.mass.convertedTo("amu").value
            else:
                # ENDF's AWR is the target's mass in neutron masses whatever the
                # projectile (a photon's mass is 0)
                from kika._constants import NEUTRON_MASS_AMU

                out["awr"] = target.mass.convertedTo("amu").value / NEUTRON_MASS_AMU
        except Exception:
            pass
    for st in suite.styles:
        if isinstance(st, Evaluated):
            temperature = getattr(st, "temperature", None)
            if temperature is not None and getattr(temperature, "value", None) is not None:
                out["temperature_K"] = float(temperature.value) if temperature.unit == "K" else None
            text = _endf_compatible_text(st)
            match = re.search(r"MATERIAL\s+(\d+)", text or "")
            if match:
                out["mat"] = int(match.group(1))
            break
    rows = []
    resonances = suite.resonances
    for region in (getattr(resonances, "resolved", None) or []) if resonances is not None else []:
        f = region.formalism
        if hasattr(f, "spinGroups"):
            name = {"ReichMoore": "Reich-Moore", "FullRMatrix": f"R-Matrix Limited ({KRM_NAMES[4]})"}.get(
                str(getattr(f, "approximation", "")), "R-Matrix")
            count = sum(len(g.energies) for g in f.spinGroups)
        else:
            approx = str(getattr(getattr(f, "approximation", None), "value", getattr(f, "approximation", "")))
            name = {"singleLevel": "SLBW", "multiLevel": "MLBW"}.get(approx, "Breit-Wigner")
            count = sum(len(g.resonances) for g in f.resonanceParameters.spinGroups)
        rows.append(dict(lru=1, lrf=None, nro=None, naps=None, formalism=name, el_eV=float(region.domainMin),
                         eh_eV=float(region.domainMax), resonances=int(count)))
    if resonances is not None and resonances.unresolved is not None:
        u = resonances.unresolved
        rows.append(dict(lru=2, lrf=None, nro=None, naps=None, formalism="unresolved", el_eV=float(u.domainMin),
                         eh_eV=float(u.domainMax), urr_case=None, lssf=None))
    out["resonance_ranges"] = rows
    return out


def _endf_compatible_text(style):
    documentation = getattr(style, "documentation", None)
    for name in ("endfCompatible", "body"):
        part = getattr(documentation, name, None)
        text = getattr(part, "text", part)
        if isinstance(text, str) and "MATERIAL" in text:
            return text
    return None
