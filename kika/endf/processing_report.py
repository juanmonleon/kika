"""The report of a processing run (:meth:`kika.endf.EndfProcessing.report_document`).

It answers three questions, in this order, for anyone who opens it:

1. **Did it go well?** One line at the top, the worst status of what kika did
   (every stage and every file written), and one sentence of what was obtained.
2. **What is there to know of the evaluation?** What kika found in the data it
   was given, apart from the verdict: an evaluation with a defect can be processed
   without a fault. Each finding says whether kika corrects it in the files or
   leaves it as the evaluation states it. A check's ``about`` says which of the
   two it belongs to, ``"run"`` or ``"evaluation"``.
3. **What exactly was done?** The checks of each stage, the findings behind any
   note or warning, the files written and how each was verified, the choices
   kika made for the user, and the steps in order. Tables of numbers sit folded
   under *Details*; the run's provenance and the meaning of every check close
   the page.

The rules it follows:

- A status says what the outcome means for the user, not how far a number is
  from another. **Failed**: a result not to use, or a file not written.
  **Warning**: something that can change a result and needs the user's
  judgement. **Note**: something in the evaluation that kika resolved in a
  fixed, documented way, with no effect on the output.
- Each check gives one number: its worst case against its limit.
- Plain words: no function or attribute names, MTs with their reaction names,
  energies in the unit a reader expects.
- Text, HTML and JSON come from the same data. The JSON keeps ``summary.status``
  and the flat ``checks`` list of the reconstruction report, which is what the
  app reads for its verdict, and ``processing_stages`` as the run recorded them.

The 0 K reconstruction is the reconstruction report's own: its checks, findings,
tables and wording (:mod:`kika.endf.reconstruction_report`) are reused here, under
the stages they belong to.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .reconstruction_report import (
    _CHECK as _RECON_CHECK, _CLASS, _CSS, _LABEL, _MARK, _RANK, _TEXT_MARK, _TOLERANCE_NOTE, FAIL, NOTE,
    PASS, SKIP, WARN, Check, _ascii, _badge, _conversion_scope, _count, _e, _energy, _g, _html_table,
    _jsonable, _library, _nuclide, _pct, _range_rows, _Raw, _reaction_rows, _rel, _s, _segment_rows,
    _SEGMENT_HEAD, _span, _steps, _technical_notes, _tolerance_text, _wrap,
)

SCHEMA = "kika-processing-report/1"

#: The stages a report lists, in order, with the title a reader sees.
STAGE_TITLES = {
    "read": "Reading the evaluation",
    "reconstruct": "Cross sections at 0 K",
    "broaden": "Doppler broadening",
    "urr": "Unresolved-range probability tables",
    "heating": "Heating and damage",
    "covariance": "Covariance from the resonance parameters",
    "write": "Files written",
}
#: Which of the reconstruction report's checks belong to which stage. Its PENDF
#: check is not used: the files written are checked under "Files written".
_RECON_STAGE = {"read": ("conversion", "parameters", "tables"),
                "reconstruct": ("tabulation", "source_sums", "negatives", "grid", "integrals")}

_FORMAT_NAMES = {"ace": "ACE", "hdf5": "OpenMC HDF5", "pendf": "PENDF", "gnds": "GNDS"}
_VERIFIED_BY = {
    "ace": "read back in strict mode and compared word for word",
    "pendf": "every material read back and compared with the tables, within half the tolerance",
    "hdf5": "read back and compared before replacing any file",
    "gnds": "read back; its styles and temperatures checked",
}

#: The checks this report adds to the reconstruction's (same layout: what it
#: compares, then what each outcome means).
CHECKS = (
    Check("stage", "The stage ran",
          "A stage the run asked for either completes or is refused with a reason. A refusal keeps "
          "every result of the stages before it.",
          {PASS: "The stage completed.",
           FAIL: "The stage could not run on this evaluation; the reason is given. Its results are "
                 "missing, and so is any file that needs them."}),
    Check("doppler", "Broadened tables meet their share of the tolerance",
          "Each temperature's table is built by an adaptive engine that compares it, at probes it did "
          "not use to build it, with the exact free-gas broadening of the 0 K cross sections. Its share "
          "is a twentieth of the stated tolerance: the 0 K source keeps half and the thinning of the "
          "grid the rest, so the three cannot add up beyond the tolerance the tables are stated to.",
          {PASS: "Every reaction at every temperature is within its share.",
           FAIL: "A table is outside its share; the engine refuses it rather than publish it."}),
    Check("pendf_source", "The PENDF against the evaluation",
          "The cross sections come from the PENDF and everything else from the evaluation, so the two "
          "must be of the same data. The nuclide and the reactions are compared, and above the resonances, "
          "where a PENDF repeats the evaluation, the integral of every cross section.",
          {PASS: "The same nuclide and reactions, and integrals within 1 %.",
           WARN: "Some integrals differ by more than 1 %: the PENDF is perturbed, or was made from another "
                 "evaluation. Its angles and energies are then those of an evaluation that is not its own."}),
    Check("urr_statistics", "Statistical error of the probability tables",
          "The tables average over random resonance ladders. Ladders are drawn until the statistical "
          "error of every band's share and of every self-shielding factor is below the target "
          "(0.5 %), with at least 16 and at most 4096 ladders per energy. The error is estimated by "
          "leaving one ladder out at a time (jackknife).",
          {PASS: "Every energy reached the target.",
           WARN: "Some energies stopped at the ladder limit before reaching the target. Their tables "
                 "are usable but less precise than the rest, by the amount shown."}),
    Check("urr_background", "MF3 backgrounds in the probability tables",
          "With absolute tables (LSSF=0) each sample adds the evaluation's smooth MF3 background to the "
          "resonance cross sections, with its sign. A negative background can take samples below zero; "
          "they are used as they are. If it makes a band impossible (a partial below zero, a total not "
          "above zero), the stage is refused and no file of the material is written.",
          {PASS: "No sampled cross section is below zero.",
           WARN: "A negative MF3 background takes some sampled cross sections below zero. No band is "
                 "negative, and the tables keep the evaluation's values; the background itself is "
                 "worth reporting to the evaluators."}),
    Check("heating_fission", "Heat of fission",
          "The heat of a fission is the kinetic energy of its fragments, which only MF1/MT458 states.",
          {PASS: "The evaluation states it, or the material does not fission.",
           WARN: "The evaluation has a fission and no MF1/MT458: no file carries KERMA (MT301, MT901), and an "
                 "ACE table's heating numbers are 0. The damage (MT444) does not need it and is given."}),
    Check("heating_sign", "Sign of the heating",
          "KERMA (MT301) is the energy left locally per reaction. A negative value means the "
          "evaluation gives the outgoing particles more energy than the reaction makes available.",
          {PASS: "No negative heating at any temperature.",
           NOTE: "Negative heating only at a few energies and by less than 0.1 % of the incident "
                 "energy: the evaluation's rounding of its own energy balance. Kept as computed.",
           WARN: "Negative heating deeper than 0.1 % of the incident energy, from the evaluation's own "
                 "energy balance: the reaction named gives its outgoing particles and photons more energy "
                 "than it makes available. It is kept as computed, as NJOY keeps it; energy-deposition "
                 "tallies there inherit it."}),
    Check("covariance_given", "Covariance from the resonance parameters",
          "The covariance of the resonance parameters (File 32) is taken to the cross sections with their exact "
          "derivatives. Where the evaluation does not let it be known (parameters with no counterpart in File 2, an "
          "uncertainty with no definite meaning, no covariance in the unresolved range), the result is not given: it is never "
          "a zero.",
          {PASS: "Every range and reaction with resonance parameters has one.",
           WARN: "Some ranges or reactions have none, for the reasons listed. The rest are given."}),
    Check("covariance_matrix", "The matrix of File 32",
          "A covariance has no negative variance, no correlation above one and no negative eigenvalue. kika uses the "
          "evaluation's matrix as it is, without repairing it.",
          {PASS: "Nothing wrong was found in the matrices used.",
           WARN: "A matrix breaks one of these rules. The results come from it and are not recommended; where a variance "
                 "is negative, its standard deviation is not defined."}),
    Check("covariance_file33", "What File 33 states in the same ranges",
          "In a resolved range the covariance of a cross section is the part of File 32 plus that of File 33. This stage "
          "looks at the first; run.cross_section_covariance() gives the sum, and run.resonance_covariance() the first alone. "
          "In an unresolved range the covariance is that of File 33, or that of File 32 where File 33 has none and the "
          "parameters give the cross section.",
          {PASS: "File 33 states no covariance in the resolved ranges of File 32: there is nothing to add.",
           NOTE: "File 33 states a covariance where listed: run.cross_section_covariance() adds it, run.resonance_covariance() "
                 "does not."}),
    Check("covariance_derivatives", "The derivatives of the resonance parameters are right",
          "Every number of the resonances is moved, the cross sections are reconstructed again and the change is compared with "
          "the derivatives, near every level. A difference over the limit is tested again with a third of the step, which divides "
          "the error of the test by 81 and not that of a derivative; over it again, nothing is given.",
          {PASS: "Every parameter was tested and passed.",
           NOTE: "All the tests made pass. Listed: those made twice, and the parameters that weigh too little to be tested."}),
    Check("covariance_order", "First order holds",
          "The covariance is linear in the parameters. The index of each value compares the uncertainty of the parameters "
          "that matter to it with what makes them non-linear; above 0.3 the value is given and marked as not reliable. "
          "An index below that is no guarantee.",
          {PASS: "Every value asked for is below 0.3.",
           NOTE: "Some values are above 0.3, or have no standard deviation because their variance is negative."}),
    Check("notes", "Decisions made while building the tables",
          "Building a table can decide things a user should know: shells joined or dropped, transitions "
          "with no energy, data the table approximates. Each is listed.",
          {PASS: "Nothing to report.",
           NOTE: "Listed; none stops the table from being used."}),
    Check("evaluation", "Data checks of the evaluation",
          "The evaluation's data (every file but the covariances) are checked against the format, "
          "mathematics and physics: the static checks of kika.check, which read the tape and nothing else, "
          "neither the results nor the files written. kika processes the evaluation either way. "
          "kika.check gives the full report.",
          {PASS: "No defect, warning or note.",
           NOTE: "Notes only: things true of the evaluation and worth knowing, none a fault.",
           WARN: "The evaluation has defects or warnings. They are listed by what kika does with them: "
                 "corrected in the files, or left as the evaluation states them."}),
    Check("covariance_quantity", "The cross section of every covariance",
          "A covariance needs the quantity it belongs to. For every reaction with a covariance in File 31 or 33, this "
          "looks for its neutrons per fission or its cross section in the evaluation, and for those of the terms of a "
          "covariance stated as a sum. A cross section that is left out because it is the sum of others is their sum.",
          {PASS: "None is missing.",
           WARN: "The evaluation gives the covariance of the reactions listed and not a cross section that it needs. This is "
                 "a defect of the evaluation. One without its own cross section has no covariance in groups and is left out "
                 "of a matrix of several reactions. One stated as a sum has none, in groups or in that matrix, at the energies "
                 "where the covariance of the missing reaction is not zero. The other reactions are not affected."}),
    Check("gas", "Gas production as the evaluation states it",
          "MT203-207 count the protons, deuterons, tritons, He-3 and alphas a collision makes. They "
          "are written as the sum over the evaluation's reactions, as NJOY's GASPR writes them. When "
          "the evaluation states its own, the two are compared.",
          {PASS: "The evaluation's own MT203-207 and the sum that replaces them agree within the "
                 "processing tolerance.",
           NOTE: "They differ by more than the processing tolerance and by less than 1 % of the "
                 "evaluation's peak: the two are the same within the evaluation's rounding.",
           WARN: "They differ by more than 1 % of the evaluation's peak: the evaluation's total holds "
                 "particles its reactions do not emit, or misses some they do. The files carry the sum, "
                 "as NJOY's do; a gas-production tally there differs from the evaluation's own total "
                 "where shown."}),
    Check("physics", "Values in the ACE file",
          "Once written, the table is read back and its numbers are examined on their own: every value finite, "
          "energies that ascend, no negative cross section or yield, a total equal to the sum of its "
          "reactions, no level excited below its threshold, a positive number of neutrons per fission, heating "
          "that is not negative, and every table of cosines, outgoing energies and unresolved-range cross "
          "sections a probability: nowhere negative, a cumulative that grows from 0 to 1 and is the integral "
          "of its density. An outgoing energy the reaction cannot give is not looked for here: the data checks "
          "look for it in the evaluation.",
          {PASS: "Nothing wrong was found.",
           WARN: "Some values can be used and are not physical, usually because the evaluation has them; each is "
                 "listed.",
           FAIL: "Some values cannot be used by a transport code. The file should not be used."}),
    Check("emission", "Tables of the emitted particles against the evaluation",
          "Every finished table of cosines and outgoing energies that approximates the evaluation is read "
          "again as a transport code reads it, at four positions of every interval that its construction "
          "did not use, and compared with the evaluation. The largest distance seen is given for each kind "
          "of table; it is not a bound between those positions.",
          {PASS: "Every table is within its tolerance where it was read.",
           FAIL: "A table is outside its tolerance; the file is refused."}),
    Check("output", "File written and read back",
          "Every file is written to a temporary place, read back and compared with what was meant to "
          "be written, and only then moved over the destination.",
          {PASS: "Written, read back and verified.",
           NOTE: "Written and verified. Some data this format cannot carry was left out, or the 0 K "
                 "material passed only where the 11-character ENDF field cannot do better (see the "
                 "reconstruction's PENDF check); each item is listed.",
           FAIL: "Not written; the reason is given. No existing file was replaced."}),
)
_CHECK = {c.id: c for c in CHECKS}

#: The checks that judge the data kika was given, and not what kika did with them.
_OF_THE_EVALUATION = frozenset((
    "evaluation", "covariance_quantity", "source_sums", "tables", "negatives", "parameters", "pendf_source",
    "urr_background", "heating_sign", "heating_fission", "gas", "covariance_matrix"))

#: Findings of the data checks that kika corrects when it writes an ACE or HDF5 table, and how.
_CORRECTED = {
    "legendre_negative": "An angular distribution that goes below zero (not a cross section): the tables of cosines "
                         "are its positive part, scaled so that its integral is 1.",
    "distribution_negative": "A distribution of cosines or energies that goes below zero: the tables are its positive "
                             "part, scaled so that its integral is 1.",
    "distribution_normalisation": "A distribution whose integral is not 1: the tables are scaled so that it is.",
    "xs_sum": "A total that is not the sum of its parts: the files have the sum.",
}

_HEADLINE = {PASS: ("Processed and verified", "pass"),
             NOTE: ("Processed and verified", "pass"),
             WARN: ("Processed, with warnings to review", "warn"),
             FAIL: ("Verification failed", "fail")}


# --------------------------------------------------------------------------- data

def build(run) -> dict:
    """The report's data, plain types only, from an :class:`~kika.endf.EndfProcessing`."""
    rd = run.reconstruction.report_document().to_dict()
    if run.origin is not None:
        rd["evaluation"].update(library=run.origin["format"], nlib=None, nver=None, lrel=None)
    plan = run.plan
    raw = [asdict(s) for s in run.stages]
    by_stage = {}
    for s in raw:
        by_stage.setdefault(s["stage"], []).append(s)
    recon_checks = {c["id"]: c for c in rd["checks"]}

    stages = []
    for sid, title in STAGE_TITLES.items():
        if sid == "write" or sid == "covariance" and sid not in by_stage:
            continue
        record = (by_stage.get(sid) or [None])[0]
        if sid == "read":
            record = dict(record or {}, seconds=sum((r or {}).get("seconds") or 0.0
                                                    for r in by_stage.get("read", []) + by_stage.get("decode", [])))
        stages.append(_stage(sid, title, record, run, rd, recon_checks))

    _add_evaluation_check(stages, rd["evaluation"].get("path"))
    _add_covariance_quantity_check(stages, run)
    pendf_notes = (recon_checks.get("pendf") or {}).get("items") or []
    stages, outputs, checks, summary = _finish(stages, by_stage.get("write", []), pendf_notes)
    summary["detail"] = _detail(rd, run, outputs, checks)
    ev = rd["evaluation"]
    data = dict(
        schema=SCHEMA, kind="neutron",
        generated_utc=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        header=dict(kind="Incident neutron", name=_nuclide(rd), mat=rd["material"].get("mat"),
                    library=_library(ev), file=ev.get("file"), path=ev.get("path"), sha256=ev.get("sha256")),
        material=rd["material"], evaluation=ev,
        software=dict(rd["software"], kika_revision=_revision()),
        plan=dict(temperatures=list(plan.temperatures), broaden=plan.broaden, thinning=plan.thinning,
                  thnmax=plan.thnmax, urr=plan.urr, urr_bins=plan.urr_bins,
                  heating=plan.heating, workers=plan.workers,
                  displacement_energy=plan.displacement_energy),
        temperatures=[float(t) for t in run.temperatures], thnmax_eV=run.thnmax,
        summary=summary, stages=stages, checks=checks, outputs=outputs,
        choices=_choices(run, rd, outputs), steps=_all_steps(run, rd, stages, outputs),
        urr=_urr_rows(run), doppler=_doppler_rows(run), heating=_heating_rows(run),
        reconstruction=rd, processing_stages=_jsonable(raw),
    )
    if run.origin is not None:
        _from_origin(data, run.origin)
    return _jsonable(data)


def _from_origin(data, origin):
    """The report names what the user gave, not the tape kika made of it to process it."""
    data["header"].update(file=origin["name"], path=origin["path"], sha256=None)
    data["evaluation"] = dict(data["evaluation"], file=origin["name"], path=origin["path"], sha256=None)
    data["choices"].insert(0, dict(
        topic="Source", choice=f"The 0 K cross sections of {origin['format']}, taken as they are.",
        why=" ".join(note[:1].upper() + note[1:] + "." for note in origin["notes"])))


#: The gas check: a difference below this share of the stated peak is the
#: processing's own tolerance, above the second one it is worth a warning.
GAS_TOLERANCE, GAS_MATERIAL = 1e-3, 1e-2
_GAS_NAMES = {203: "protons", 204: "deuterons", 205: "tritons", 206: "He-3", 207: "alphas"}


def _gas_check(writes):
    """The gas check, from the comparison the HDF5 or ACE write stage carries; ``None``
    when no table was tabulated or the evaluation states no MT203-207."""
    rows = next((list((w.get("details") or {}).get("gas") or []) for w in writes
                 if w.get("status") == "done" and "gas" in (w.get("details") or {})), None)
    if rows is None:
        return None
    if not rows:
        return None
    worst = max(r["fraction"] for r in rows)
    status = PASS if worst <= GAS_TOLERANCE else NOTE if worst <= GAS_MATERIAL else WARN
    items = [f"MT{r['mt']} ({_GAS_NAMES.get(r['mt'], 'gas')}): the evaluation's total and the sum differ by "
             f"up to {r['difference_b']:.2g} b at {r['at_eV']:.3g} eV, {100 * r['fraction']:.3g} % of the "
             f"evaluation's peak ({r['peak_b']:.3g} b)" for r in rows]
    mts = ", ".join(f"MT{r['mt']}" for r in rows)
    result = (f"The evaluation states {mts}; replaced by the sum over its reactions"
              + (", which agrees with it." if status == PASS else
                 f", which differs from it by up to {100 * worst:.3g} % of its peak."))
    return _check("gas", status, result, items if status != PASS else (), stage="write")


_TABLES = {"cosine": ("cosine tables of a Legendre series", "of the density"),
           "spectrum": ("Madland-Nix spectra", "of the density"),
           "joint": ("joint tables of energy and cosine", "of the probability"),
           "incident": ("intervals between incident energies", "of the probability")}


def _tables_check(writes):
    """The second look at the finished tables, from the HDF5 or ACE write stage; ``None`` when none was made."""
    found = next((w["details"]["tables"] for w in writes
                  if w.get("status") == "done" and (w.get("details") or {}).get("tables")), None)
    if not found:
        return None
    items = [f"{count} {_TABLES[kind][0]}: the largest distance is {100 * distance:.2g} % {_TABLES[kind][1]}"
             for kind, (count, distance) in sorted(found.items())]
    return _check("emission", PASS, "; ".join(items) + ".", stage="write")


def _notes_check(writes):
    """What the HDF5 and ACE write stages approximate, move or leave out; ``None`` when neither was written."""
    lists = [w["details"]["notes"] for w in writes if w.get("status") == "done" and "notes" in (w.get("details") or {})]
    if not lists:
        return None
    notes = list(dict.fromkeys(n for found in lists for n in found))
    return _check("notes", NOTE if notes else PASS, f"{len(notes)} decision(s) the processing reports." if notes
                  else "Built as the method describes; nothing to report.", notes, stage="write")


def _finish(stages, writes, pendf_notes=()):
    """Add the "Files written" stage and gather the checks and the verdict. *pendf_notes*: the
    0 K material's findings from the reconstruction's PENDF check."""
    outputs = [_output(s, pendf_notes) for s in writes]
    write_checks = [_check("output", o["status_check"], f"{o['name']}: {o['result']}", o["items"], stage="write")
                    for o in outputs]
    physics = _physics_check(writes)
    if physics is not None:
        write_checks.append(physics)
    gas = _gas_check(writes)
    if gas is not None:
        write_checks.append(gas)
    tables = _tables_check(writes)
    if tables is not None:
        write_checks.append(tables)
    notes = _notes_check(writes)
    if notes is not None:
        write_checks.append(notes)
    stages.append(dict(id="write", title=STAGE_TITLES["write"],
                       status="done" if outputs else "not requested",
                       state=("done" if all(o["written"] for o in outputs) else "rejected") if outputs
                       else "not requested",
                       seconds=sum(o["seconds"] or 0.0 for o in outputs) or None,
                       summary=_outputs_line(outputs), checks=write_checks))
    checks = [c for st in stages for c in st["checks"]]
    for c in checks:
        c["about"] = "evaluation" if c["id"] in _OF_THE_EVALUATION and c["status"] != FAIL else "run"
    status = _worst(c for c in checks if c["about"] == "run")
    incomplete = any(st["state"] == "rejected" for st in stages)
    headline = "Processing incomplete" if incomplete else _HEADLINE[status][0]
    counts = {lv: sum(1 for c in checks if c["status"] == lv) for lv in (FAIL, WARN, NOTE, PASS)}
    return stages, outputs, checks, dict(status=status, headline=headline, incomplete=incomplete, counts=counts,
                                         evaluation=_evaluation_summary(checks))


def _worst(checks):
    status = max((c["status"] for c in checks), key=_RANK.get, default=PASS)
    return PASS if status == SKIP else status


def _evaluation_summary(checks):
    """The verdict on the data kika was given, apart from the run's; ``None`` when nothing judged them."""
    found = [c for c in checks if c["about"] == "evaluation"]
    if not found:
        return None
    status = _worst(found)
    flagged = [c for c in found if c["status"] == WARN]
    if flagged:
        headline = "The evaluation has something to review"
        # The data checks say in a sentence what they found; the others are named.
        others = [c["title"][:1].lower() + c["title"][1:] for c in flagged if c["id"] != "evaluation"]
        detail = " ".join(["It is about the data you started from, and did not stop the processing.",
                           *(c["result"] for c in flagged if c["id"] == "evaluation"),
                           *([f"To look at: {'; '.join(others)}."] if others else [])])
    else:
        headline = "Nothing in the evaluation needs a review"
        detail = "Only notes, listed below." if status == NOTE else "No finding."
    return dict(status=status, headline=headline, detail=detail,
                counts={lv: sum(1 for c in found if c["status"] == lv) for lv in (FAIL, WARN, NOTE, PASS)})


def _tally(checks):
    """``1 warning, 2 notes``: the run's own checks, for the sentence under the verdict."""
    n = {lv: sum(1 for c in checks if c["about"] == "run" and c["status"] == lv) for lv in (FAIL, WARN, NOTE)}
    parts = [f"{n[FAIL]} failed" if n[FAIL] else "",
             f"{n[WARN]} warning{'s' if n[WARN] != 1 else ''}" if n[WARN] else "no warnings",
             f"{n[NOTE]} note{'s' if n[NOTE] != 1 else ''}" if n[NOTE] else ""]
    return ", ".join(p for p in parts if p).capitalize() + "."


def _physics_check(writes):
    """What the numbers of the ACE tables look like once written; ``None`` when no neutron table was."""
    from kika.ace.physics import BROKEN, QUESTIONS
    tables = {name: answers for w in writes if w.get("status") == "done"
              for name, answers in ((w.get("details") or {}).get("physics") or {}).items()}
    if not tables:
        return None
    wrong = [(name, a) for name, answers in tables.items() for a in answers if a["issues"]]
    if not wrong:
        asked = [k for k in QUESTIONS if any(a["id"] == k for answers in tables.values() for a in answers)]
        n = sum(a["checked"] for answers in tables.values() for a in answers if a["id"] == "probabilities")
        text = "; ".join(QUESTIONS[k][0] for k in asked)
        return _check("physics", PASS, f"{text[:1].upper()}{text[1:]}" + (f" ({n:,} tables)" if n else "") + ".",
                      stage="write")
    items = [f"{name}, {_place(i)}{i['message']}." for name, a in wrong for i in a["issues"]]
    broken = any(a["level"] == BROKEN for _, a in wrong)
    failed = list(dict.fromkeys(a["id"] for _, a in wrong))
    return _check("physics", FAIL if broken else WARN,
                  "Does not hold: " + "; ".join(QUESTIONS[k][0] for k in failed) + ".", items, stage="write")


def _place(issue):
    text = " ".join(x for x in (issue["block"], issue["where"]) if x)
    return f"{text}: " if text else ""


#: Stage titles of the routes other than the neutron one.
_GENERIC_TITLES = {"read": "Reading the evaluation", "thermal": "Thermal scattering tables",
                   "tables": "Building the table"}


def build_generic(proc) -> dict:
    """The report's data for a route of :func:`kika.process` other than the neutron one
    (thermal, photo-atomic, photonuclear, dosimetry): its stages, the notes its
    processing made, the files written, the choices and the steps."""
    from kika import __version__
    parts = proc._report_parts()
    raw = [asdict(s) for s in proc.stages]
    stages = []
    for s in raw:
        if s["stage"] == "write":
            continue
        checks = []
        if s["status"] == "rejected":
            checks.append(_check("stage", FAIL, s["summary"] or "Refused.", stage=s["stage"]))
        notes = list((s.get("details") or {}).get("notes") or [])
        if notes:
            checks.append(_check("notes", NOTE, f"{len(notes)} decision(s) the processing reports.", notes,
                                 stage=s["stage"]))
        elif s["status"] == "done":
            checks.append(_check("notes", PASS, "Built as the method describes; nothing to report.",
                                 stage=s["stage"]))
        stages.append(dict(id=s["stage"], title=_GENERIC_TITLES.get(s["stage"], s["stage"].capitalize()),
                           status=s["status"], state="rejected" if s["status"] == "rejected" else s["status"],
                           seconds=s["seconds"], summary=s["summary"] or "", checks=checks))
    _add_evaluation_check(stages, str(proc.source))
    stages, outputs, checks, summary = _finish(stages, [s for s in raw if s["stage"] == "write"])
    what = f"{parts.get('title', proc.kind)} evaluation {parts.get('what', proc.source.name)}"
    done = [o for o in outputs if o["written"]]
    files = (" Files written and read back: " + ", ".join(
        f"{o['name']} ({', '.join(Path(f).name for f in o['files'])})" for o in done) + ".") if done         else " No file written."
    summary["detail"] = f"{what}.{files} {_tally(checks)}"
    steps = list(parts.get("steps") or []) + ["Checked every stage (the checks above)."] + [
        f"Wrote {o['name']}: {', '.join(Path(f).name for f in o['files'])}; {o['verification']}." if o["written"]
        else f"Tried to write {o['name']}, which was refused." for o in outputs]
    data = dict(
        schema=SCHEMA, kind=proc.kind,
        generated_utc=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        header=dict(kind=parts.get("title", proc.kind), name=parts.get("what", proc.source.name), mat=None,
                    library=None, file=proc.source.name, path=str(proc.source), sha256=_sha256(proc.source)),
        software=dict(kika_version=__version__, kika_revision=_revision()),
        plan={}, summary=summary, stages=stages, checks=checks, outputs=outputs,
        choices=list(parts.get("choices") or []), steps=steps, urr=[], doppler=[], heating=[],
        reconstruction=None, processing_stages=_jsonable(raw))
    return _jsonable(data)


#: Data checks already run, by (path, size, mtime): a report is often built twice.
_EVALUATION_CHECKS = {}
#: Findings listed under the check (defects, then warnings, then notes); the rest are counted.
_EVALUATION_ITEMS = 60


#: What kika does with a finding of the data checks: the title and the sentence of each group.
_DISPOSITIONS = (
    ("Corrected in the ACE and HDF5 files", "The evaluation has these, and the ACE and HDF5 files do not."),
    ("Left as the evaluation states it", "kika does not change these data: a result that uses them inherits them."),
    ("Notes", "Worth knowing; none is a fault."),
)


def _evaluation_check(path):
    """``(status, result, items, groups)`` of the static data checks on *path*, or ``None``; *groups* is
    ``[(title, sentence, items)]``: the same items, by what kika does with each."""
    if not path or not os.path.isfile(path):
        return None
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _EVALUATION_CHECKS:
        from .checks.data import check_data
        from kika._check import _check_gnds, _is_gnds
        from .checks.findings import DEFECT, NOTE as C_NOTE, WARN as C_WARN
        from .checks.suites import described

        try:
            # A GNDS file is checked as the tape kika writes from it, as kika.check does.
            report = _check_gnds(Path(path), ("data",), None, False) if _is_gnds(Path(path)) else check_data(path)
        except Exception as error:  # noqa: BLE001 - a checker failure must not cost the processing report
            _EVALUATION_CHECKS[key] = (NOTE, f"The data checks could not run ({type(error).__name__}: {error}).", [], [])
            return _EVALUATION_CHECKS[key]
        n = {lv: sum(1 for f in report if f.level == lv) for lv in (DEFECT, C_WARN, C_NOTE)}
        status = WARN if n[DEFECT] or n[C_WARN] else NOTE if n[C_NOTE] else PASS
        parts = [f"{n[DEFECT]} defect{'s' if n[DEFECT] != 1 else ''}" if n[DEFECT] else "",
                 f"{n[C_WARN]} warning{'s' if n[C_WARN] != 1 else ''}" if n[C_WARN] else "",
                 f"{n[C_NOTE]} note{'s' if n[C_NOTE] != 1 else ''}" if n[C_NOTE] else ""]
        tally = ", ".join(p for p in parts if p)
        result = (f"The data checks found {tally} in the evaluation." if tally
                  else "The data checks found nothing in the evaluation.")
        # Every finding the tally counts is listed, so a reader can see what each one is.
        order = {DEFECT: 0, C_WARN: 1, C_NOTE: 2}
        worst = [f for f in report if f.level in order]
        worst.sort(key=lambda f: (order[f.level], f.location.mf or 0, f.location.mt or 0))
        word = {DEFECT: "Defect", C_WARN: "Warning", C_NOTE: "Note"}
        groups = [(title, what, []) for title, what in _DISPOSITIONS]
        items = []
        for f in worst[:_EVALUATION_ITEMS]:
            d = described(f.check)
            items.append(f"{word[f.level]}, {d.title if d else f.check} ({f.location}): {f.summary}")
            groups[0 if f.check in _CORRECTED else 2 if f.level == C_NOTE else 1][2].append(items[-1])
        if len(worst) > _EVALUATION_ITEMS:
            items.append(f"... and {len(worst) - _EVALUATION_ITEMS} more; kika.check gives them all.")
            groups[2][2].append(items[-1])
        how = [_CORRECTED[k] for k in _CORRECTED if any(f.check == k for f in worst[:_EVALUATION_ITEMS])]
        groups[0] = (groups[0][0], " ".join([groups[0][1], *how]), groups[0][2])
        n = {k: sum(1 for f in worst if f.level != C_NOTE and (f.check in _CORRECTED) == k) for k in (True, False)}
        if n[True] or n[False]:
            result += " Of the defects and warnings, " + " and ".join(
                t for t in (f"{n[True]} corrected in the ACE and HDF5 files" if n[True] else "",
                            f"{n[False]} left as the evaluation states {'it' if n[False] == 1 else 'them'}" if n[False] else "") if t) + "."
        _EVALUATION_CHECKS[key] = (status, result, items, [g for g in groups if g[2]])
    return _EVALUATION_CHECKS[key]


def _add_evaluation_check(stages, path):
    """The data checks' verdict, under the stage that read the evaluation."""
    found = _evaluation_check(path)
    if found is None:
        return
    status, result, items, groups = found
    stage = next((st for st in stages if st["id"] == "read"), stages[0] if stages else None)
    if stage is None:
        return
    stage["checks"].append(_check("evaluation", status, result, items, stage=stage["id"])
                           | dict(groups=[dict(title=t, what=w, items=i) for t, w, i in groups]))


def _covariance_quantity_check(run):
    """``(status, result, items)`` of the covariances of an evaluation against its cross sections, or ``None`` if it has none."""
    from .interval_covariance import reactions_with_a_covariance
    try:
        reactions = reactions_with_a_covariance(run)
    except Exception as error:  # noqa: BLE001 - as the data checks, it must not cost the report
        return NOTE, f"The covariances could not be read ({type(error).__name__}: {error}).", []
    if not reactions:
        return None
    missing = {mt: lacks for mt, lacks in sorted(reactions.items()) if lacks}
    if not missing:
        return PASS, f"Reactions with a covariance: {len(reactions)}. None lacks its cross section.", []
    return (WARN, f"Defect of the evaluation: {len(missing)} of the {len(reactions)} reactions with a covariance "
                  f"{'needs' if len(missing) == 1 else 'need'} a cross section that is not there.",
            [f"MT{mt}: the evaluation gives its covariance and no cross section." if lacks == [mt] else
             f"MT{mt}: its covariance is stated as a sum of other reactions, and there is no cross section of "
             f"{', '.join(f'MT{q}' for q in lacks)}." for mt, lacks in missing.items()])


def _add_covariance_quantity_check(stages, run):
    found, stage = _covariance_quantity_check(run), next((st for st in stages if st["id"] == "read"), None)
    if found and stage is not None:
        stage["checks"].append(_check("covariance_quantity", *found, stage="read"))


def _sha256(path):
    import hashlib
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _check(cid, status, result, items=(), *, stage, title=None):
    c = _CHECK.get(cid) or _RECON_CHECK[cid]
    return dict(id=cid, stage=stage, title=title or c.title, status=status, result=result, items=list(items))


def _stage(sid, title, record, run, rd, recon_checks):
    """One stage's view: its status, a plain sentence and its checks."""
    record = record or {}
    status = record.get("status") or "not requested"
    category = record.get("category")
    if status == "skipped" and category is None:
        status = "not requested"
    checks = [dict(recon_checks[c], stage=sid) for c in _RECON_STAGE.get(sid, ()) if c in recon_checks]
    if status == "rejected":
        checks.insert(0, _check("stage", FAIL, record.get("summary") or "Refused.", stage=sid))
    elif status == "done":
        checks += _stage_checks(sid, run, record)
    source = getattr(run, "pendf", None)
    if sid == "read" and source is not None:
        checks.append(_check("pendf_source", WARN if source.notes else PASS,
                             f"{source.path.name} and the evaluation "
                             + ("differ above the resonances." if source.notes else "agree."),
                             [n[:1].upper() + n[1:] + "." for n in source.notes], stage=sid))
    view = dict(id=sid, title=title, status=status, seconds=record.get("seconds"),
                summary=_stage_line(sid, record, run, rd), checks=checks,
                state="rejected" if status == "rejected" else status)
    if category and status != "done":
        from .process import PROCESSING_REJECTION_CATEGORIES
        view["reason"] = PROCESSING_REJECTION_CATEGORIES.get(category, category)
    return view


def _stage_checks(sid, run, record):
    if sid == "broaden":
        details = record.get("details", {})
        ratios = {T: r for T, r in (details.get("verification") or {}).items()
                  if float(T) not in [float(f"{g:g}") for g in details.get("given") or []]}
        if details.get("given") and not ratios:
            return []  # nothing was broadened: the tables are the PENDF's
        temps = _temps(list(ratios) or run.temperatures)
        worst = max((r for per in ratios.values() for r in per.values()), default=None)
        share = _doppler_share(run.plan)
        if worst is not None and worst > 1:
            return [_check("doppler", FAIL, f"Outside its share at {temps}.", stage=sid)]
        return [_check("doppler", PASS, f"Every reaction at {temps} is within its share "
                                        f"({_share(share)} of the tolerance)." if share else
                                        f"Every reaction at {temps} is within its tolerance.", stage=sid)]
    if sid == "urr":
        rows = _urr_rows(run)
        if not rows:
            return []
        missed = [(r["temperature_K"], e) for r in rows for e in r["missed_eV"]]
        worst = max(r["worst_error"] for r in rows)
        target = rows[0]["target"]
        n = sum(r["energies"] for r in rows)
        result = (f"{n} tables at {len(rows)} temperature{'s' if len(rows) > 1 else ''}; worst statistical "
                  f"error {_share(worst, 2)}" + (f" (target {_share(target, 1)})" if target else "") + ".")
        statistics = (_check("urr_statistics", WARN, result,
                             [f"{T:g} K, {_energy(e)}: stopped at the ladder limit before reaching the target."
                              for T, e in missed], stage=sid) if missed
                      else _check("urr_statistics", PASS, result, stage=sid))
        return [statistics, _urr_background_check(record, sid)]
    if sid == "heating":
        if record.get("category") == "heating-unsupported":
            return [_check("heating_fission", WARN, "KERMA (MT301) not given; damage (MT444) given.", stage=sid)]
        rows = _heating_rows(run)
        bad = [r for r in rows if r["negative_points"]]
        if not bad:
            return [_check("heating_sign", PASS, f"KERMA and damage at {_temps([r['temperature_K'] for r in rows])}: "
                                                 "no negative value.", stage=sid)]
        regions = record.get("details", {}).get("negative") or {}
        # One temperature tells the story (the evaluation's balance does not
        # depend on it): the first broadened one, else 0 K.
        key = next((k for k in regions if float(k) > 0), next(iter(regions), None))
        worst = min(r["minimum_per_collision_eV"] for r in bad if r.get("minimum_per_collision_eV") is not None)             if any(r.get("minimum_per_collision_eV") is not None for r in bad) else None
        found = regions.get(key, [])
        material = [g for g in found if g.get("material", True)]
        result = (f"Negative heating in {len(found) or 'some'} energy region{'s' if len(found) != 1 else ''}"
                  + (f", down to {_energy(worst)} per collision" if worst is not None else "")
                  + (f"; {len(found) - len(material)} of them below 0.1 % of the incident energy"
                     if found and len(material) < len(found) else "") + ".")
        items = []
        for g in sorted(found, key=lambda g: g["per_collision_eV"])[:6]:
            where = (f"at {_energy(g['from_eV'])}" if g["from_eV"] == g["to_eV"]
                     else f"{_energy(g['from_eV'])} to {_energy(g['to_eV'])}")
            cause = "; ".join(f"{c['what']} ({_energy(c['per_collision_eV'])} per collision)" for c in g["causes"])
            items.append(f"{where} ({float(key):g} K): down to {_energy(g['per_collision_eV'])} per collision"
                         + ("" if g["from_eV"] == g["to_eV"] else f" at {_energy(g['at_eV'])}")
                         + (f". Its reaction balance is negative: {cause}." if cause else ".")
                         + ("" if g.get("material", True) else " Below 0.1 % of the incident energy."))
        if not items:
            items = [f"{r['temperature_K']:g} K: {r['negative_points']:,} energies between "
                     f"{_energy(r['negative_from_eV'])} and {_energy(r['negative_to_eV'])}." for r in bad]
        return [_check("heating_sign", WARN if (material or not found) else NOTE, result, items, stage=sid)]
    if sid == "covariance":
        return _covariance_checks(record.get("details") or {}, sid)
    return []


_COVARIANCE_STATE = {"NOT_GIVEN": "not given", "FILE_33": "all in File 33"}


def _covariance_checks(details, sid):
    regions, requests = details.get("regions") or [], details.get("requests") or []
    where = lambda r: f"{_energy(r['low_eV'])} to {_energy(r['high_eV'])} ({'resolved' if r['resolved'] else 'unresolved'})"
    named = lambda mts: ", ".join(f"MT{mt}" for mt in mts)
    lost = [(r, [mt for mt, s in r["states"].items() if s == "NOT_GIVEN"]) for r in regions]
    missing = [f"{where(r)}: {named(mts)} not given. " + ("; ".join(r["reasons"]) + "." if r["reasons"] else "") for r, mts in lost if mts]
    out = [_check("covariance_given", WARN if missing else PASS,
                  f"Not given in {len(missing)} of {len(regions)} ranges of File 32." if missing
                  else "Given wherever File 32 should give one.", missing, stage=sid)]
    wrong = [f"{where(r)}: {reason}" for r in regions if not r["recommended"] and "GIVEN" in r["states"].values() for reason in r["reasons"]]
    out.append(_check("covariance_matrix", WARN if wrong else PASS,
                      "The evaluation's matrix is wrong and was used as it is." if wrong else "Nothing wrong in the matrices used.",
                      wrong, stage=sid))
    items, both = [], False
    for r in regions:
        stated = {kind: [mt for mt, s in r["file33"].items() if s == kind] for kind in ("nonzero", "short-range", "zero", "none", "unread")}
        items.append(f"{where(r)}: " + "; ".join(f"{text} for {named(stated[kind])}" for kind, text in (
            ("nonzero", "a covariance"), ("short-range", "a short-range variance only"), ("zero", "a covariance of zero"), ("none", "nothing"), ("unread", "what cannot be read")) if stated[kind]) + ".")
        both = both or r["resolved"] and bool(stated["nonzero"] or stated["short-range"] or stated["unread"])
    unused = sum("FILE_33" in r["states"].values() for r in regions)
    out.append(_check("covariance_file33", NOTE if both else PASS,
                      ("File 33 has a covariance of its own in a resolved range, or one that cannot be read. It is in the "
                       "sum of run.cross_section_covariance(), where it can be read, and not in run.resonance_covariance()." if both
                       else "Nothing to add to the resolved ranges.")
                      + (f" In {unused} unresolved range{'s' if unused != 1 else ''} File 33 holds it all and File 32 is not added."
                         if unused else ""), items, stage=sid))
    checked = [r for r in regions if r.get("check")]
    if checked:
        largest = max((r["check"]["largest"] or 0. for r in checked))
        items = [f"{where(r)}: the difference went over the limit in {len(r['check']['repeated'])} of the tests (the largest, "
                 f"{max(r['check']['repeated'].values()):.1e}) and passed with a third of the step." for r in checked if r["check"]["repeated"]]
        items += [f"{where(r)}: {r['check']['unseen']} parameters weigh too little for an error of 1 % in their derivative to show; "
                  f"the one that counts most changes a cross section by {100 * r['check']['unseen_effect']:.1g} % of the total when it moves by its own value (the energy of a resonance, by its width)."
                  for r in checked if r["check"]["unseen"]]
        items += [f"{where(r)}: no change of {', '.join(r['check']['unprobed'])} is large enough to be tested." for r in checked if r["check"]["unprobed"]]
        out.append(_check("covariance_derivatives", NOTE if items else PASS,
                          f"The derivatives are the change of the reconstruction to {largest:.1e} (limit, 5e-7).", items, stage=sid))
    if requests:
        above = [f"{q['asked']}, MT{mt}: " + " and ".join(
                     text for n, text in ((row["not_reliable"], f"{row['not_reliable']} of {row['given']} above 0.3"),
                                          (row["negative"], f"{row['negative']} with a negative variance")) if n) + "."
                 for q in requests for mt, row in q["reactions"].items() if row["not_reliable"] or row["negative"]]
        out.append(_check("covariance_order", NOTE if above else PASS,
                          "Some of the values asked for are not reliable." if above else "Every value asked for is below 0.3.",
                          above, stage=sid))
    notes = [f"{where(r)}: {n}" for r in regions for n in r["notes"]] + [n for q in requests for n in q["notes"]]
    out.append(_check("notes", NOTE if notes else PASS, f"{len(notes)} note{'s' if len(notes) != 1 else ''} on the covariance."
                      if notes else "Nothing more to report.", list(dict.fromkeys(notes)), stage=sid))
    return out


def _urr_background_check(record, sid):
    negative = (record.get("details") or {}).get("negative_samples") or {}
    points = sorted(((float(T), p) for T, per in negative.items() for p in per), key=lambda x: (x[0], x[1]["energy_eV"]))
    if not points:
        return _check("urr_background", PASS, "No sampled cross section is below zero.", stage=sid)
    worst = max(max(p["elastic"], p["fission"], p["capture"]) / p["drawn"] for _, p in points)
    result = (f"Sampled cross sections below zero at {len(points)} energy-temperature point"
              f"{'s' if len(points) != 1 else ''}, at most {_share(worst, 1)} of a point's samples.")
    items = [f"{T:g} K, {_energy(p['energy_eV'])}: of {p['drawn']:,} samples, "
             + ", ".join(f"{p[k]:,} {k}" for k in ("elastic", "fission", "capture", "total") if p[k])
             + " below zero." for T, p in points]
    return _check("urr_background", WARN, result, items, stage=sid)


def _share(fraction, digits=0):
    """``0.05`` -> ``5 %``, written as the rest of the report writes percentages."""
    return f"{100 * float(fraction):.{digits}f} %"


def _doppler_share(plan):
    if not plan.thinning:
        return None
    from kika.hdf5.processing import heatedTolerances
    return heatedTolerances(plan.thinning)[0] / float(plan.thinning)


def _urr_rows(run):
    rows = []
    for T, table in sorted((run._urr or {}).items()):
        st = getattr(table, "statistics", None)
        if st is None:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            shielding = np.where(np.abs(st.shielding) > 0, st.shieldingSigma / np.abs(st.shielding), 0.0)
        worst = float(np.nanmax([np.nanmax(shielding), np.nanmax(st.contributionSigma)]))
        converged = np.ones(len(table.energies), bool) if st.converged is None else np.asarray(st.converged, bool)
        ladders = np.asarray(st.ladders)
        rows.append(dict(temperature_K=float(T), energies=int(len(table.energies)), bands=int(table.bands),
                         ladders_min=int(ladders.min()), ladders_median=float(np.median(ladders)),
                         ladders_max=int(ladders.max()), reached=int(converged.sum()),
                         missed_eV=[float(e) for e, ok in zip(table.energies, converged) if not ok],
                         worst_error=worst, target=st.errorTarget))
    return rows


def _doppler_rows(run):
    stage = next((s for s in run.stages if s.stage == "broaden" and s.status == "done"), None)
    if stage is None:
        return []
    share = _doppler_share(run.plan)
    points = stage.details.get("n_points", {})
    return [dict(temperature_K=float(T), up_to_eV=run.thnmax,
                 points=int(points.get(T, points.get(str(T), 0)) or 0), share=share)
            for T in run.temperatures]


def _heating_rows(run):
    rows = []
    for T, tables in sorted((run._heating or {}).items()):
        if 301 not in tables:
            continue
        x, h = tables[301]
        neg = h < 0
        i = int(np.argmin(h)) if len(h) else 0
        per_collision = None
        if neg.any():
            # The same energy as a reader of HEATR's output sees it: per collision.
            try:
                xt, st = run.cross_sections(T or None)[1]
                total = float(np.interp(x[i], xt, st))
                per_collision = float(h[i]) / total if total > 0 else None
            except (KeyError, IndexError):
                per_collision = None
        rows.append(dict(temperature_K=float(T), points=int(len(x)), negative_points=int(neg.sum()),
                         minimum=float(h[i]) if neg.any() else None,
                         minimum_at_eV=float(x[i]) if neg.any() else None,
                         negative_from_eV=float(x[neg].min()) if neg.any() else None,
                         negative_to_eV=float(x[neg].max()) if neg.any() else None,
                         minimum_per_collision_eV=per_collision))
    return rows


def _output(record, pendf_notes=()):
    d = record.get("details") or {}
    fmt = d.get("format") or "file"
    files = d.get("files") or ([d["path"]] if d.get("path") else [])
    size = sum(os.path.getsize(f) for f in files if os.path.isfile(f)) or None
    omitted = list(d.get("omitted") or [])
    written = record.get("status") == "done"
    name = _FORMAT_NAMES.get(fmt, fmt)
    limits = list(pendf_notes) if written and fmt == "pendf" and 0.0 in (d.get("temperatures") or []) else []
    if written:
        status, result = (NOTE if omitted or limits else PASS), f"{_files_text(files)} {_VERIFIED_BY.get(fmt, 'verified')}."
    else:
        status, result = FAIL, f"not written: {record.get('summary') or 'refused'}."
    temps = [float(t) for t in d.get("temperatures") or []]
    # An ACE table is one temperature: the tables come in the order of the temperatures.
    per_file = ({str(f): [t] for f, t in zip(files, temps)} if fmt in ("ace", "dosimetry")
                and len(files) == len(temps) else {str(f): temps for f in files})
    return dict(format=fmt, name=name, files=[str(f) for f in files], directory=d.get("path"),
                temperatures=temps, file_temperatures=per_file, size_bytes=size,
                written=written, seconds=record.get("seconds"), verification=_VERIFIED_BY.get(fmt),
                omitted=omitted, error=d.get("error"), status_check=status, result=result,
                items=[f"Left out: {o}" for o in omitted] + [f"0 K: {x}" for x in limits])


def _file_temps(output, f):
    temps = output.get("file_temperatures", {}).get(str(f), output["temperatures"])
    return ", ".join(f"{t:g} K" for t in temps) or "-"


def _files_text(files):
    names = [Path(f).name for f in files]
    if not names:
        return "Written;"
    return (", ".join(names) if len(names) <= 3 else f"{len(names)} files") + ":"


def _outputs_line(outputs):
    if not outputs:
        return "No file was written in this run."
    done = [o for o in outputs if o["written"]]
    text = "; ".join(f"{o['name']} ({', '.join(Path(f).name for f in o['files'])})" for o in done)
    failed = [o["name"] for o in outputs if not o["written"]]
    return (f"Written and read back: {text}." if done else "") + (
        f" Not written: {', '.join(failed)}." if failed else "")


def _temps(values):
    values = [float(v) for v in values]
    return (", ".join(f"{v:g}" for v in values[:-1]) + f" and {values[-1]:g} K") if len(values) > 1 \
        else (f"{values[0]:g} K" if values else "-")


def _stage_line(sid, record, run, rd):
    """One plain sentence of what the stage produced, or why it did not run."""
    d = record.get("details") or {}
    status = record.get("status")
    if status in (None, "skipped") and not record.get("category"):
        if sid == "heating":
            # heating=None has no stage of its own and still puts KERMA and
            # damage in every ACE and HDF5 file; only heating=False leaves them out.
            if getattr(getattr(run, "plan", None), "heating", None) is None:
                return ("No stage of its own: the ACE and HDF5 files carry KERMA (MT301) "
                        "and damage (MT444), computed when they are written.")
            return "Not requested: the files carry no KERMA or damage."
        return "Not requested."
    if sid == "covariance" and status == "done":
        asked = [q["asked"] for q in d.get("requests") or []]
        n = len(d.get("regions") or [])
        return (f"{n} energy range{'s' if n != 1 else ''} with parameter covariances; "
                + (f"asked for: {', '.join(asked)}." if asked else "no values asked for."))
    if status in ("skipped", "rejected"):
        from .process import PROCESSING_REJECTION_CATEGORIES
        return PROCESSING_REJECTION_CATEGORIES.get(record.get("category"), record.get("summary") or "")
    if sid == "read":
        ev = rd["evaluation"]
        return (f"{_library(ev)} evaluation of {_nuclide(rd)} (MAT {_s(rd['material'].get('mat'))}), "
                f"{len(rd['reactions'])} reactions.")
    if sid == "reconstruct" and rd.get("pendf"):
        return f"Those of {rd['pendf']}; {_count(rd['points']['stored'])} points in all."
    if sid == "reconstruct":
        parts = []
        res = [r for r in rd["resonance_ranges"] if r["lru"] == 1]
        if res:
            n = sum(r.get("resonances") or 0 for r in res)
            parts.append(f"{n:,} resolved resonances ({', '.join(sorted({r['formalism'] for r in res}))}) "
                         f"up to {_energy(max(r['eh_eV'] for r in res))}")
        if any(r["lru"] == 2 for r in rd["resonance_ranges"]):
            urr = [r for r in rd["resonance_ranges"] if r["lru"] == 2]
            parts.append(f"unresolved range {_span(min(r['el_eV'] for r in urr), max(r['eh_eV'] for r in urr))}")
        parts.append(f"{_count(rd['points']['stored'])} points in all")
        return "; ".join(parts) + "."
    if sid == "broaden":
        points, given = d.get("n_points") or {}, d.get("given") or []
        made = [T for T in d.get("temperatures") or run.temperatures if T not in given]
        return ((f"{_temps(given)} taken from the PENDF, already broadened; " if given else "")
                + (f"To {_temps(made)}, up to {_energy(d.get('thnmax_eV'))}; " if made else "")
                + ", ".join(f"{_count(n)} points at {float(T):g} K" for T, n in points.items()) + "."
                + _openings_text(d.get("zero_kelvin_openings") or {})
                + _sums_text(d.get("sums_below_threshold") or {}))
    if sid == "urr":
        rows = _urr_rows(run)
        if rows:
            r = rows[0]
            return (f"{r['bands']} bands at {r['energies']} energies, at {_temps([x['temperature_K'] for x in rows])}; "
                    f"{r['ladders_median']:g} ladders per energy (median).")
    if sid == "heating":
        temps = d.get("temperatures") or []
        dpa = sorted({name for v in (run.displacements or {}).values() for name in v})
        given = "Damage energy (MT444), without KERMA (MT301)," if record.get("category") else \
            "KERMA (MT301) and damage energy (MT444)"
        return (f"{given} at {_temps(temps)}"
                + (f"; displacements per atom ({', '.join(dpa)})" if dpa else "") + ".")
    return record.get("summary") or ""


def _damage_choice(run):
    stage = next((s for s in run.stages if s.stage == "heating"), None)
    ed = (stage.details if stage is not None else {}).get("displacement_energy_eV")
    names = sorted({name for v in (run.displacements or {}).values() for name in v}, reverse=True)
    threshold = (f"damage energy of the recoils that reach the threshold displacement energy, {ed:g} eV" if ed else
                 "damage energy of every recoil, since the element has no tabulated threshold displacement energy"
                 if run.plan.displacement_energy is None else "damage energy of every recoil, as asked")
    return threshold + (f"; displacements per atom by {' and '.join(n.replace('nrt', 'NRT') for n in names)}."
                        if names else "; no displacements per atom.")


def _thresholds(n):
    return "1 threshold" if n == 1 else f"{n} thresholds"


def _openings_text(by_temperature):
    """The energies where the evaluation changes the reactions it states, around which the tables stay at 0 K."""
    energies = sorted({e for found in by_temperature.values() for e in found})
    if not energies:
        return ""
    return (f" At {' and '.join(_energy(e) for e in energies)} the evaluation replaces some reactions by another; "
            "within six Doppler widths of it the cross sections are those at 0 K, so that the change stays at "
            "one energy and the total has no gap.")


def _sums_text(by_temperature):
    """The sums that miss a partial's heated tail just below its threshold, each at its worst temperature."""
    worst = {}
    for T, sums in by_temperature.items():
        for mt, row in sums.items():
            if mt not in worst or row["missing_b"] > worst[mt][1]["missing_b"]:
                worst[mt] = T, row
    if not worst:
        return ""
    return (" Heating gives a threshold reaction a tail below its threshold, which no table holds. Just below "
            "some thresholds it takes these sums out of their tolerance: "
            + "; ".join(f"MT{mt} below {_thresholds(row['thresholds'])}, where it misses up to {row['missing_b']:.2g} b "
                        f"({_share(row['share'], 1)} of it), under MT{row['partial']} at "
                        f"{_energy(row['energy_eV'])} and {float(T):g} K"
                        for mt, (T, row) in sorted(worst.items(), key=lambda x: int(x[0]))) + ".")


def _detail(rd, run, outputs, checks):
    temps = run.temperatures
    what = f"{_nuclide(rd)} ({_library(rd['evaluation'])})" + (f" at {_temps(temps)}" if temps else " at 0 K")
    done = [o for o in outputs if o["written"]]
    files = (" Files written and read back: " + ", ".join(
        f"{o['name']} ({len(o['files'])} table{'s' if len(o['files']) > 1 else ''})" if o["format"] == "ace"
        else o["name"] for o in done) + ".") if done else " No file written."
    failed = [o["name"] for o in outputs if not o["written"]]
    if failed:
        files += f" Not written: {', '.join(failed)}."
    return f"{what}.{files} {_tally(checks)}"


def _choices(run, rd, outputs):
    """``[{topic, choice, why}]``: what kika decided for the user, for the stages that ran."""
    plan, out = run.plan, []
    ran = {s.stage for s in run.stages if s.status == "done"}
    temps = list(plan.temperatures)
    from .process import DEFAULT_TEMPERATURES
    out.append(dict(topic="Temperatures", choice=_temps(temps) if temps else "0 K only",
                    why="Room temperature, as the official libraries state it (293.6 K), unless others "
                        "were asked for." if tuple(temps) == DEFAULT_TEMPERATURES else "As asked for."))
    source = getattr(run, "pendf", None)
    given = sorted(source.heated) if source is not None else []
    if source is not None:
        cold = "0 K" if source.zeroKelvin else ""
        out.append(dict(
            topic="Source of the data",
            choice=f"The cross sections at {' and '.join(x for x in (cold, _temps(given) if given else '') if x)} of "
                   f"{source.path.name}; the angles, energies, photons and unresolved parameters of "
                   f"{rd['evaluation'].get('file')}."
                   + ("" if source.zeroKelvin else " The PENDF has no 0 K, which kika reconstructed from the evaluation "
                                                   "for the heating and the resonance scattering."),
            why="A PENDF only holds cross sections. The probability tables and the heating it may hold are not "
                "used: kika computes its own."))
    if given:
        out.append(dict(topic="Accuracy", choice="That of the PENDF: every point of its tables is kept.",
                        why="Thinning them again would add an error to the one they were made with."))
    tol = _tolerance_text(rd)
    if given:
        pass
    elif "broaden" in ran and plan.thinning:
        share = _doppler_share(plan)
        out.append(dict(
            topic="Accuracy",
            choice=f"Every final table within {_share(plan.thinning, 1)} of the cross section, five times "
                   f"tighter below 0.5 eV, from the evaluation to the file. Half of it goes to the 0 K "
                   f"reconstruction, {_share(share)} to the broadening, the rest to thinning the grid.",
            why="NJOY applies its tolerance once in each module, so its errors add up; kika splits one "
                "tolerance between the stages, so the tables are within the one stated."))
    else:
        out.append(dict(topic="Accuracy", choice=f"The 0 K tables within {tol}.",
                        why="Half of it is used to build the grid; the other half is left for rounding the "
                            "values when a file is written."))
    if "broaden" in ran and set(run.temperatures) - set(given):
        if run.plan.thnmax is None:
            out.append(dict(topic="Broadening range",
                            choice=f"The whole range of the evaluation, up to {_energy(run.thnmax)}.",
                            why="The evaluation is at 0 K over its whole range, and broadening changes it above "
                                "the resonances too, most at the reaction thresholds."))
        else:
            kept = (run.stage("broaden").details or {}).get("zero_kelvin_above_thnmax") or []
            out.append(dict(topic="Broadening range",
                            choice=f"Up to {_energy(run.thnmax)}, set in the plan; above it {len(kept)} reactions "
                                   "keep their 0 K cross sections.",
                            why="A ceiling set by hand, to measure what it costs; the 0 K values above it are "
                                "not the cross sections at the temperature."))
    if "urr" in ran:
        from kika.processing.resonances.probability_tables import ProbabilityTableOptions
        defaults = ProbabilityTableOptions()
        cap = defaults.ladders
        out.append(dict(topic="Probability tables",
                        choice=f"{plan.urr_bins} bands; at least {defaults.minimumLadders} ladders per energy, "
                               f"more until the statistical error is 0.5 % (at most {cap}); widths drawn from "
                               "the exact chi-square distribution.",
                        why="A fixed number of ladders leaves some materials far less precise than others, "
                            "and NJOY's 20-value width table biases the self-shielding."))
    if "heating" in ran:
        out.append(dict(topic="Heating",
                        choice="Photons carried away; " + _damage_choice(run),
                        why="The transport code deposits the photons where they end; the threshold displacement "
                            "energies are the averages of Konobeyev et al. (2017), and arc-dpa is added where its "
                            "constants exist (Fe, Ni, Cu, Pd, Pt, W)."))
    if "covariance" in ran:
        out.append(dict(topic="Covariance from the resonance parameters",
                        choice="First order, with the exact derivatives of the cross sections and the Doppler broadening; the "
                               "evaluation's matrix as it is; infinitely dilute.",
                        why="A matrix is not repaired silently, and a covariance that the evaluation leaves undefined is "
                            "not given."))
    if any(o["format"] == "ace" and o["written"] for o in outputs):
        out.append(dict(topic="ACE tables",
                        choice="Named ZAID plus the suffix of the temperature (.02c at 293.6 K), legacy "
                               "header, one xsdir line each.",
                        why="What MCNP and Serpent read, and the names NJOY's libraries use."))
    return out


def _all_steps(run, rd, stages, outputs):
    steps = [s for s in _steps(rd) if not s.startswith(("Checked the tables", "Wrote "))]
    st = {s["id"]: s for s in stages}
    given = sorted(run.pendf.heated) if getattr(run, "pendf", None) else []
    made = [T for T in run.temperatures if T not in given]
    if st["broaden"]["status"] == "done" and given:
        steps.append(f"Took the cross sections at {_temps(given)} from {run.pendf.path.name}, already broadened.")
    if st["broaden"]["status"] == "done" and made:
        steps.append(f"Broadened every reaction to {_temps(made)} with the free-gas model, up to {_energy(run.thnmax)}"
                     + ("." if given else ", and thinned each temperature's grid to the points the accuracy needs."))
    if st["urr"]["status"] == "done":
        steps.append(f"Computed the probability tables of the unresolved range at {_temps(run.temperatures)}.")
    if st["heating"]["status"] == "done":
        steps.append("Computed the heating (KERMA) and damage energy from the evaluation's outgoing "
                     "particles and their distributions, at every temperature and at 0 K.")
    if st.get("covariance", {}).get("status") == "done":
        steps.append("Took the covariance of the resonance parameters to the cross sections asked for.")
    steps.append("Checked every stage (the checks above).")
    for o in outputs:
        if o["written"]:
            steps.append(f"Wrote {o['name']}: {', '.join(Path(f).name for f in o['files'])}; {o['verification']}.")
        else:
            steps.append(f"Tried to write {o['name']}, which was refused.")
    return steps


def _revision():
    """The git commit of a kika run from a checkout, else ``None``."""
    import subprocess
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


# --------------------------------------------------------------------------- object

class ProcessingReport:
    """A processing report: did the run go well, and what exactly was done.

    Built with :meth:`~kika.endf.EndfProcessing.report_document`;
    the text, HTML and JSON forms all come from the same data. The data holds the
    verdict (``summary``: ``status``, ``headline``, ``incomplete``, ``counts``,
    ``detail``), the ``stages`` with their checks, the ``outputs`` written and how
    each was verified, the ``choices`` kika made, the ``steps`` in order and the
    run's provenance. Its ``schema`` is ``kika-processing-report/1``.

    Parameters
    ----------
    data : dict
        The report's data, plain types only, as ``build`` makes it from a run.
    """

    def __init__(self, data: dict):
        self._data = data

    def to_dict(self) -> dict:
        """The report's data as plain types: a deep copy that can be changed freely."""
        return json.loads(json.dumps(self._data))

    def to_json(self, **kwargs) -> str:
        """The report's data as a JSON string.

        Parameters
        ----------
        **kwargs
            Passed to ``json.dumps``; ``indent=1`` unless given.

        Returns
        -------
        str
            The JSON text, with ``summary.status`` and the flat ``checks`` list.
        """
        return json.dumps(self._data, **({"indent": 1} | kwargs))

    def to_text(self, **kwargs) -> str:
        """The report as plain ASCII text.

        Paragraphs wrap at 100 characters; table rows are not wrapped and can
        be longer.

        Parameters
        ----------
        **kwargs
            Ignored.

        Returns
        -------
        str
            The text, ending with a newline.
        """
        return _render_text(self._data)

    def to_html(self, **kwargs) -> str:
        """The report as a self-contained HTML page (a full document with its styles).

        Parameters
        ----------
        **kwargs
            Ignored.

        Returns
        -------
        str
            The HTML document.
        """
        return _render_html(self._data)

    def save(self, path):
        """Write the report to *path*, in the form its extension names.

        Parameters
        ----------
        path
            ``.html`` or ``.htm`` gives HTML, ``.json`` gives JSON and any other
            extension gives text; the extension is read in lower case. The file is
            written in UTF-8 and replaces an existing one; its folder must exist.

        Returns
        -------
        pathlib.Path
            *path*.
        """
        path = Path(path)
        suffix = path.suffix.lower()
        body = (self.to_html() if suffix in (".html", ".htm") else
                self.to_json() if suffix == ".json" else self.to_text())
        path.write_text(body, encoding="utf-8")
        return path

    def __repr__(self):
        s = self._data["summary"]
        return f"<ProcessingReport {self._data['header']['name']}: {s['headline'].lower()}>"

    def _repr_html_(self):
        return _render_html(self._data, fragment=True)


# --------------------------------------------------------------------------- shared pieces

_STATE_MARK = {"done": PASS, "rejected": FAIL, "skipped": SKIP, "not requested": SKIP}


def _stage_status(st):
    """The badge status of a stage: its worst check when it ran, those of the evaluation's own data aside."""
    if st["state"] == "rejected":
        return FAIL
    if st["status"] != "done":
        return SKIP
    return _worst(c for c in st["checks"] if c["about"] == "run")


def _title(d):
    h = d["header"]
    return h["name"] + (f"  MAT {h['mat']}" if h.get("mat") else "")


def _stage_short(st):
    short = {"read": "Read", "reconstruct": "0 K", "broaden": "Doppler", "urr": "URR tables",
             "heating": "Heating", "write": "Files", "thermal": "Thermal tables",
             "tables": "Table"}.get(st["id"], st["title"])
    if st["status"] == "not requested":
        return f"{short}: not requested"
    if st["status"] == "skipped":
        return f"{short}: not applicable"
    return short


def _detail_tables(d):
    """``[(title, head, rows, numeric)]`` for the folded details."""
    rd = d["reconstruction"]
    out = []
    if d["doppler"]:
        out.append(("Doppler broadening", ("Temperature", "Broadened up to", "Points", "Share of the tolerance"),
                    [(f"{r['temperature_K']:g} K", _energy(r["up_to_eV"]), _count(r["points"]),
                      _share(r["share"]) if r["share"] else "-") for r in d["doppler"]], (2, 3)))
    if d["urr"]:
        out.append(("Probability tables", ("Temperature", "Energies", "Bands", "Ladders (min–median–max)",
                                           "Reached the target", "Worst error"),
                    [(f"{r['temperature_K']:g} K", str(r["energies"]), str(r["bands"]),
                      f"{r['ladders_min']}–{r['ladders_median']:g}–{r['ladders_max']}",
                      f"{r['reached']} of {r['energies']}", _share(r["worst_error"], 2)) for r in d["urr"]],
                    (1, 2, 4, 5)))
    if d["heating"]:
        out.append(("Heating", ("Temperature", "Points", "Negative values"),
                    [(f"{r['temperature_K']:g} K", _count(r["points"]), _count(r["negative_points"]))
                     for r in d["heating"]], (1, 2)))
    times = [(st["title"], f"{st['seconds']:.1f} s") for st in d["stages"] if st.get("seconds")]
    if times:
        out.append(("Time per stage", ("Stage", "Time"), times, (1,)))
    if rd and rd["resonance_ranges"]:
        out.append(("Resonance ranges", ("Energy range", "Kind", "Model", "Content", "How it was used"),
                    [r[:5] for r in _range_rows(rd)], ()))
    if rd and rd["sums"]["graph"]:
        out.append(("Totals rebuilt from their parts", ("Total", "Sum of"),
                    [(g["name"], g["parts_text"]) for g in rd["sums"]["graph"]], ()))
    return out


def _reaction_split(rd):
    """The reaction rows worth a look (a quarter of the tolerance or more, or a remark) and the rest."""
    head, rows = _reaction_rows(rd)
    keep, rest = [], []
    for r, row in zip(rd["reactions"], rows):
        notable = (r["tabulation_verification_max"] or 0) >= 0.25 or (r.get("publication_verification_max") or 0) >= 0.25 \
            or bool(r["negatives"])
        (keep if notable else rest).append(row)
    return head, keep, rest


def _run_items(d):
    rd, sw = d["reconstruction"], d["software"]
    total = sum(st["seconds"] or 0.0 for st in d["stages"])
    version = sw["kika_version"] + (f" (commit {sw['kika_revision']})" if sw.get("kika_revision") else "")
    workers = d["plan"].get("workers")
    run = ("Run", [("Generated", d["generated_utc"].replace("T", " ").replace("+00:00", " UTC")),
                   ("kika", version), ("Total time", f"{total:.1f} s")])
    if rd is None:
        h = d["header"]
        return [("Evaluation", [("Kind", h["kind"]), ("File", _s(h.get("path") or h.get("file"))),
                                ("SHA-256", _s(h.get("sha256")))]), run]
    m, ev = rd["material"], rd["evaluation"]
    return [
        ("Material", [("Nuclide", f"{_nuclide(rd)} (ZA {_s(m.get('za'))}, MAT {_s(m.get('mat'))})"),
                      ("Target spin", _g(m.get("target_spin")))]),
        ("Evaluation", [("Library", _library(ev)), ("Laboratory", _s(ev.get("laboratory"))),
                        ("Date", _s(ev.get("evaluation_date"))), ("Authors", _s(ev.get("authors"))),
                        ("File", _s(ev.get("path") or ev.get("file"))), ("SHA-256", _s(ev.get("sha256")))]),
        ("Run", [("Generated", d["generated_utc"].replace("T", " ").replace("+00:00", " UTC")),
                 ("kika", version),
                 ("Compiled kernels", "used" if sw.get("native_kernel") else "not available: pure-Python "
                                                                             "fallback, same results, slower"),
                 ("Workers", "default" if workers is None else str(workers)),
                 ("Total time", f"{total:.1f} s")]),
    ]


def _legend(d):
    """The checks this report used, in order: the reconstruction's, then its own."""
    from .reconstruction_report import CHECKS as RECON
    used = {c["id"] for c in d["checks"]}
    return [c for c in RECON if c.id in used] + [c for c in CHECKS if c.id in used]


# --------------------------------------------------------------------------- text

def _verdict_mark(summary):
    """The mark beside the headline: a run with notes went as well as one without."""
    if summary["incomplete"]:
        return FAIL
    return PASS if summary["status"] == NOTE else summary["status"]


def _glance(d):
    """``(rows, total)``: each stage with what it did and how long it took, and the run's total."""
    rows = [(st["title"], _stage_status(st), st.get("summary") or "", st.get("seconds")) for st in d["stages"]]
    total = sum(s for *_, s in rows if s)
    return rows, total


def _seconds(s):
    if not s:
        return "-"
    return f"{s:.1f} s" if s < 60 else f"{int(s // 60)} min {s % 60:.0f} s"


def _render_text(d, width=100):
    out, s, rd = [], d["summary"], d["reconstruction"]
    bar = "=" * width
    out += [bar, f" kika processing report  -  {_title(d)}", bar, "",
            f" {_TEXT_MARK[_verdict_mark(s)]} {s['headline'].upper()}"]
    out += _wrap(s["detail"], width, "   ")
    ev = s["evaluation"]
    if ev and ev["status"] == WARN:
        out += ["", f" {_TEXT_MARK[WARN]} {ev['headline'].upper()}"] + _wrap(ev["detail"], width, "   ")

    def section(title):
        out.extend(["", f" {title.upper()}", " " + "-" * len(title)])

    def table(head, rows):
        if not rows:
            out.append("   (none)")
            return
        cells = [list(head)] + [[_ascii(c) for c in r] for r in rows]
        widths = [max(len(r[i]) for r in cells) for i in range(len(head))]
        fmt = lambda r: "   " + "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip()
        out.extend([fmt(cells[0]), "   " + "  ".join("-" * w for w in widths)] + [fmt(r) for r in cells[1:]])

    section("At a glance")
    glance, total = _glance(d)
    table(("", "Stage", "Time", "What was done"),
          [(_TEXT_MARK[status], title, _seconds(sec), summary) for title, status, summary, sec in glance]
          + [("", "Total", _seconds(total), "")])

    section("Files written")
    if d["outputs"]:
        folders = sorted({str(Path(f).parent) for o in d["outputs"] for f in o["files"]})
        table(("Format", "File", "Temperatures", "Size", "Status"),
              [(o["name"], Path(f).name, _file_temps(o, f),
                _size(os.path.getsize(f) if os.path.isfile(f) else None), "verified" if o["written"] else "not written")
               for o in d["outputs"] for f in (o["files"] or [o["directory"] or "-"])])
        for folder in folders:
            out += _wrap(f"In {folder}", width, "     ", first="   * ")
    else:
        out.append("   No file was written in this run.")

    def finding(c):
        out.append(f"   {_TEXT_MARK[c['status']]} {c['title']}")
        meaning = (_CHECK.get(c["id"]) or _RECON_CHECK[c["id"]]).levels.get(c["status"])
        if meaning:
            out.extend(_wrap(meaning, width, "          "))
        for title, what, items in _groups(c):
            if title:
                out.extend(["", f"        {title.upper()}"] + _wrap(what, width, "        "))
            for item in items:
                out.extend(_wrap(item, width, "          ", first="        - "))

    section("Checks")
    out += _wrap("What kika did, stage by stage.", width, "   ")
    for st in d["stages"]:
        own = [c for c in st["checks"] if c["about"] == "run"]
        if not own and st["status"] != "done":
            out.append(f"   {st['title']}: {st['summary']}")
            continue
        out.append(f"   {st['title']}" + (f"  ({st['seconds']:.1f} s)" if st.get("seconds") else ""))
        for c in own:
            out += _wrap(c["result"], width, "            ", first=f"     {_TEXT_MARK[c['status']]} {c['title']}: ")
    flagged = [c for c in d["checks"] if c["about"] == "run" and c["items"]]
    if flagged:
        section("Findings")
        for c in flagged:
            finding(c)

    judged = [c for c in d["checks"] if c["about"] == "evaluation"]
    if judged:
        section("The evaluation")
        out += _wrap(_ABOUT_THE_EVALUATION, width, "   ")
        for c in judged:
            out += _wrap(c["result"], width, "            ", first=f"     {_TEXT_MARK[c['status']]} {c['title']}: ")
        for c in judged:
            if c["items"]:
                out.append("")
                finding(c)

    section("Choices made for you")
    for c in d["choices"]:
        out += _wrap(f"{c['topic']}: {c['choice']}", width, "     ", first="   - ")
        out += _wrap(f"Why: {c['why']}", width, "     ", first="     ")

    section("What was done")
    for i, step in enumerate(d["steps"], 1):
        out += _wrap(step, width, "      ", first=f"   {i}. ")

    section("Details")
    for title, head, rows, _ in _detail_tables(d):
        out += ["", f"   {title}"]
        table(head, rows)
    if rd is not None:
        head, keep, rest = _reaction_split(rd)
        out += ["", "   Reactions at 0 K" + (f" ({len(rest)} more within a quarter of the tolerance not listed)"
                                             if rest and keep else "")]
        table(head, keep or rest)
        out += _wrap(_TOLERANCE_NOTE.format(tol=_tolerance_text(rd)), width, "     ", first="   * ")

    section("Run details")
    for heading, items in _run_items(d):
        out.append(f"   {heading}")
        k = max(len(a) for a, _ in items)
        out += [f"     {a.ljust(k)} : {_ascii(b)}" for a, b in items]

    section("About the checks")
    for c in _legend(d):
        out += ["", f"   {c.title}"]
        out += _wrap(c.what, width, "     ")
        for lv in (PASS, NOTE, WARN, FAIL, SKIP):
            if lv in c.levels:
                out += _wrap(c.levels[lv], width, "            ", first=f"     {_TEXT_MARK[lv]} ")
    out += ["", bar]
    return "\n".join(_ascii(line) for line in out) + "\n"


def _size(n):
    if n is None:
        return "-"
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.3g} {unit}"
        n /= 1000.0


# --------------------------------------------------------------------------- html

_EXTRA_CSS = """
.kika-report .strip{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 6px}
.kika-report .strip .badge{font-weight:600}
.kika-report table.checks tr.grp td{background:var(--panel);font-weight:700;font-size:13px;color:var(--muted);
text-transform:uppercase;letter-spacing:.04em}
.kika-report table.checks tr.grp td span{font-weight:400;text-transform:none;letter-spacing:0;margin-left:8px}
.kika-report .choices dt{font-weight:700;margin-top:10px}.kika-report .choices dd{margin:2px 0 0}
.kika-report .choices dd.why{color:var(--muted);font-size:14px}
.kika-report table.glance{margin:10px 0 4px}.kika-report table.glance td.nw{white-space:nowrap}
.kika-report .aside{border-left:3px solid var(--warn);padding:2px 14px;margin:14px 0 18px}
.kika-report .aside p{margin:4px 0}.kika-report .group h4{margin:16px 0 2px;font-size:15px}
.kika-report table.glance tr.total td{font-weight:700;border-top:2px solid var(--line)}
"""


_ABOUT_THE_EVALUATION = ("What kika found in the data it was given. It is apart from the verdict on the processing: an "
                         "evaluation can have a defect and be processed without a fault.")


def _groups(check):
    """``[(title, sentence, items)]`` of a check's cases; one group with no title unless the check has its own."""
    groups = check.get("groups")
    return [(g["title"], g["what"], g["items"]) for g in groups] if groups else [("", "", check["items"])]


def _check_row(c):
    # A check with cases links to them: the count alone says nothing about which.
    cases = (f' <a href="#kp-find-{c["id"]}">{len(c["items"])} case{"s" if len(c["items"]) != 1 else ""} '
             f'&rarr;</a>' if c["items"] else "")
    return (f'<tr><td>{_badge(c["status"])}</td><td><a class="ttl" href="#kp-check-{c["id"]}">'
            f'{_e(c["title"])}</a></td><td>{_e(c["result"])}{cases}</td></tr>')


def _checks_html(rows):
    return ('<div class="wrap"><table class="checks"><thead><tr><th>Status</th><th>Check</th><th>Result</th>'
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def _finding_html(check, anchor, meaning=None):
    """The cases behind one check, the first eight in view."""
    out = [f'<div class="group" id="{anchor}"><div class="ghead">{_badge(check["status"])}<span class="ttl">'
           f'{_e(check["title"])}</span><span class="muted">{len(check["items"])} case(s)</span></div>']
    if meaning:
        out.append(f'<p class="muted">{_e(meaning)}</p>')
    for title, what, items in _groups(check):
        if title:
            out.append(f'<h4>{_e(title)}</h4><p class="muted">{_e(what)}</p>')
        shown = items[:8]
        out.append('<ul class="items">' + "".join(f"<li>{_e(x)}</li>" for x in shown) + "</ul>")
        if len(items) > len(shown):
            out.append(f'<details><summary>Show the other {len(items) - len(shown)}</summary>'
                       '<ul class="items">' + "".join(f"<li>{_e(x)}</li>" for x in items[8:])
                       + "</ul></details>")
    out.append("</div>")
    return out


def _zero_kelvin_details_html(rd):
    """The folded tables of the 0 K reconstruction: its reactions, and the engine's energy intervals."""
    head, keep, rest = _reaction_split(rd)
    numeric = {i for i, h in enumerate(head) if h in ("MT", "Points", "Starts at", "Table error", "PENDF error",
                                                      "Integral error")}
    body = (f'<p class="muted">{_e(_TOLERANCE_NOTE.format(tol=_tolerance_text(rd)))}</p>'
            + (_html_table(head, keep, numeric=numeric) if keep else "")
            + (f"<details><summary>{'The other ' if keep else 'All '}{len(rest)} reactions, each within a "
               f"quarter of the tolerance</summary>{_html_table(head, rest, numeric=numeric, tall=True)}</details>"
               if rest else ""))
    return [f"<details><summary>Reactions at 0 K ({len(rd['reactions'])})</summary>{body}</details>",
            "<details><summary>Resonance engine: how the energy range was divided and refined</summary>"
            + _html_table(_SEGMENT_HEAD, _segment_rows(rd, False), numeric=(2, 3, 4, 5), nowrap=(0,))
            + ("".join(['<ul class="notes">'] + [f"<li><code>{_e(n)}</code></li>" for n in _technical_notes(rd)]
                       + ["</ul>"]) if _technical_notes(rd) else "") + "</details>"]


def _render_html(d, fragment=False):
    s, rd = d["summary"], d["reconstruction"]
    status = FAIL if s["incomplete"] else s["status"]
    css_class = _HEADLINE[status][1]
    h = d["header"]
    nuclide = h["name"]
    out = ['<div class="kika-report">',
           f'<p class="eyebrow">kika · processing report · {_e(h["kind"])}</p>',
           f'<h1>{_e(nuclide)}' + (f' <span class="muted">· MAT {_e(h["mat"])}</span>' if h.get("mat") else "")
           + "</h1>",
           f'<p class="sub">' + (f'{_e(h["library"])} · ' if h.get("library") else "") + f'{_e(h.get("file"))} · '
           f'kika {_e(d["software"]["kika_version"])} · '
           f'{_e(d["generated_utc"].replace("T", " ").replace("+00:00", " UTC"))}</p>',
           f'<div class="verdict {css_class}"><span class="mark">{_MARK[_verdict_mark(s)]}</span>'
           f'<div><p class="big">{_e(s["headline"])}</p><p>{_e(s["detail"])}</p></div></div>']
    ev = s["evaluation"]
    if ev and ev["status"] == WARN:
        out.append(f'<div class="aside"><p><strong>{_e(ev["headline"])}.</strong> {_e(ev["detail"])} '
                   '<a href="#kp-evaluation">What kika did with each &rarr;</a></p></div>')
    glance, total = _glance(d)
    out.append('<div class="wrap"><table class="glance"><thead><tr><th>Stage</th><th>What was done</th>'
               '<th class="num">Time</th></tr></thead><tbody>'
               + "".join(f'<tr><td class="nw">{_badge(status)} {_e(title)}</td><td>{_e(summary)}</td>'
                         f'<td class="num nw">{_e(_seconds(sec))}</td></tr>' for title, status, summary, sec in glance)
               + f'<tr class="total"><td colspan="2">Total</td><td class="num nw">{_e(_seconds(total))}</td></tr>'
               + "</tbody></table></div>")
    flagged = [c for c in d["checks"] if c["about"] == "run" and c["items"]]
    judged = [c for c in d["checks"] if c["about"] == "evaluation"]
    toc = [("files", "Files"), ("checks", "Checks")] + ([("findings", "Findings")] if flagged else []) + (
        [("evaluation", "The evaluation")] if judged else []) + [
        ("choices", "Choices made for you"), ("done", "What was done"),
        ("details", "Details"), ("run", "Run details"), ("about", "About the checks")]
    out.append('<nav class="toc">' + "".join(f'<a href="#kp-{a}">{_e(t)}</a>' for a, t in toc) + "</nav>")

    out.append('<h2 id="kp-files">Files written</h2>')
    if d["outputs"]:
        rows = [(o["name"], _Raw(f"<code>{_e(Path(f).name)}</code><br><span class=\"faint\">{_e(Path(f).parent)}</span>"),
                 _file_temps(o, f),
                 _size(os.path.getsize(f) if os.path.isfile(f) else None),
                 _Raw(_badge(o["status_check"]) + f' <span class="muted">{_e(o["verification"] or "")}</span>'
                      if o["written"] else _badge(FAIL) + f' <span class="muted">{_e(o["result"])}</span>'))
                for o in d["outputs"] for f in (o["files"] or [o["directory"] or "-"])]
        out.append(_html_table(("Format", "File", "Temperatures", "Size", "Verification"), rows,
                               numeric=(3,), nowrap=(0, 2)))
    else:
        out.append('<p class="muted">No file was written in this run.</p>')

    out.append('<h2 id="kp-checks">Checks</h2>')
    out.append('<p class="lead">What was verified of what kika did, stage by stage. Each check is explained under '
               '<a href="#kp-about">About the checks</a>.</p>')
    rows = []
    for st in d["stages"]:
        own = [c for c in st["checks"] if c["about"] == "run"]
        when = f"{st['seconds']:.1f} s" if st.get("seconds") else ""
        rows.append(f'<tr class="grp"><td colspan="3">{_e(st["title"])}<span>{_e(when)}</span></td></tr>')
        if not own:
            rows.append(f'<tr><td>{_badge(SKIP if st["status"] != "done" else PASS)}</td>'
                        f'<td colspan="2" class="muted">{_e(st["summary"])}</td></tr>')
        rows += [_check_row(c) for c in own]
    out.append(_checks_html(rows))

    def meaning(c):
        return (_CHECK.get(c["id"]) or _RECON_CHECK[c["id"]]).levels.get(c["status"])

    if flagged:
        out.append('<h2 id="kp-findings">Findings</h2>')
        out.append('<p class="lead">The cases behind each note, warning or failure, and what they mean.</p>')
        for c in flagged:
            out += _finding_html(c, f"kp-find-{c['id']}", meaning(c))

    if judged:
        out.append('<h2 id="kp-evaluation">The evaluation</h2>')
        out.append(f'<p class="lead">{_e(_ABOUT_THE_EVALUATION)}</p>')
        out.append(_checks_html([_check_row(c) for c in judged]))
        for c in judged:
            if c["items"]:
                out += _finding_html(c, f"kp-find-{c['id']}", meaning(c))

    out.append('<h2 id="kp-choices">Choices made for you</h2>')
    out.append('<p class="lead">What kika decided so that nobody has to write an input deck, and why.</p>')
    out.append('<dl class="choices">' + "".join(
        f'<dt>{_e(c["topic"])}</dt><dd>{_e(c["choice"])}</dd><dd class="why">{_e(c["why"])}</dd>'
        for c in d["choices"]) + "</dl>")

    out.append('<h2 id="kp-done">What was done</h2>')
    out.append('<ol class="steps">' + "".join(f"<li>{_e(x)}</li>" for x in d["steps"]) + "</ol>")

    out.append('<h2 id="kp-details">Details</h2>')
    out.append('<p class="lead">The numbers behind the checks, for whoever wants them.</p>')
    for title, head, rows, numeric in _detail_tables(d):
        out.append(f"<details><summary>{_e(title)}</summary>"
                   + _html_table(head, rows, numeric=numeric, nowrap=(0,)) + "</details>")
    if rd is not None:
        out += _zero_kelvin_details_html(rd)
        _, other = _conversion_scope(rd)
        if other:
            out.append(f"<details><summary>{len(other)} message(s) about parts of the file the 0 K reconstruction "
                       "does not use</summary><ul class=\"notes\">"
                       + "".join(f"<li>{_e(m)}</li>" for _, m in other) + "</ul></details>")

    out.append('<h2 id="kp-run">Run details</h2>')
    out.append('<div class="meta">' + "".join(
        f"<section><h3>{_e(h)}</h3><dl>" + "".join(
            f"<dt>{_e(a)}</dt><dd>{f'<code>{_e(b)}</code>' if a in ('SHA-256', 'File') else _e(b)}</dd>"
            for a, b in items) + "</dl></section>" for h, items in _run_items(d)) + "</div>")

    out.append('<h2 id="kp-about">About the checks</h2>')
    if rd is not None:
        out.append(f'<div class="tol"><strong>Tolerance.</strong> {_e(_TOLERANCE_NOTE.format(tol=_tolerance_text(rd)))}'
                   "</div>")
    for c in _legend(d):
        out.append(f'<div class="entry" id="kp-check-{c.id}"><div><h3>{_e(c.title)}</h3><p>{_e(c.what)}</p></div><ul>'
                   + "".join(f"<li>{_badge(lv)}<span>{_e(c.levels[lv])}</span></li>"
                             for lv in (PASS, NOTE, WARN, FAIL, SKIP) if lv in c.levels) + "</ul></div>")
    out.append("</div>")
    content = "<style>" + _CSS + _EXTRA_CSS + "</style>" + "\n".join(out)
    if fragment:
        return content
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="light dark">'
            f"<title>Processing of {_e(nuclide)}</title></head>"
            '<body style="margin:0;background:Canvas">' + content + "</body></html>")
