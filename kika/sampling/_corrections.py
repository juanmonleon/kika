"""Which defects of a covariance stop a run, and the plan that a choice about them makes."""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Hashable, List, Mapping, Optional, Tuple

import numpy as np

from kika.cov.conditioning import (CORRELATION_ROUNDOFF, DISTORTS, NOTE, ConditioningPlan,
                                   PlanStep, block_key_text, inspect_blocks)
from kika.cov.impact import Impact, measure_impact
from kika.sampling.diagnosis import FAMILIES, Correction, Diagnosis, apply_steps

PROPOSED, ALTERNATIVE, STATED = CHOICES = ("proposed", "alternative", "stated")

#: A correction that moves less than this does not stop a run.
_VARIANCE_MOVED = 0.01
_CORRELATION_MOVED = 0.01
#: Above this change of the sums of the partial reactions, a correction is not recommended.
_SUM_MOVED = 0.10

_PROJECTIONS = ("clip", "clip_rescale", "higham")
_ALWAYS_STOP = ("triangle_in_cross_block", "covariance_without_variance", "below_log_domain")
#: The causes that never stop a run, and what it does about them.
_DEFAULTS = {"rounding": STATED, "log_transform": PROPOSED}
#: The causes whose way out includes a projection, first the one that explains it best.
_PROJECTED = ("unexplained", "log_transform", "below_log_domain")

_EVERYTHING = "*"


def read_choices(corrections, blocks) -> Dict[str, str]:
    """``{family, block text or "*": choice}`` of the *corrections* argument of a run."""
    if corrections is None:
        return {}
    if isinstance(corrections, str):
        corrections = {_EVERYTHING: corrections}
    if not isinstance(corrections, Mapping):
        raise TypeError(f"corrections is one of {', '.join(map(repr, CHOICES))}, or a dict from "
                        f"a cause or a block to one of them, got {type(corrections).__name__}")
    known = {block_key_text(key) for key, _matrix in blocks}
    out = {}
    for name, choice in corrections.items():
        text = name if name == _EVERYTHING or name in FAMILIES else block_key_text(name)
        if text != _EVERYTHING and text not in FAMILIES and text not in known:
            raise ValueError(f"corrections names {text!r}, which is neither a cause "
                             f"({', '.join(FAMILIES)}) nor a block of this run "
                             f"({'; '.join(sorted(known))})")
        if choice not in CHOICES:
            raise ValueError(f"the correction for {text!r} is one of "
                             f"{', '.join(map(repr, CHOICES))}, got {choice!r}")
        out[text] = choice
    return out


def _alternative(diagnosis: Diagnosis) -> Optional[Correction]:
    return next((a for a in diagnosis.alternatives if a.appliable), None)


def option_of(diagnosis: Diagnosis, choice: str = PROPOSED) -> Optional[Correction]:
    """The correction a choice stands for, None if the diagnosis has none to apply."""
    if choice == STATED:
        return None
    if choice == PROPOSED and diagnosis.family != "unexplained":
        return diagnosis.correction
    return _alternative(diagnosis) or diagnosis.correction


def impossible(diagnosis: Diagnosis) -> bool:
    """Whether no covariance has these entries and no correction is known for them."""
    evidence = diagnosis.evidence
    return bool(evidence.get("n_not_finite") or evidence.get("n_negative_variances"))


def stops(diagnosis: Diagnosis) -> bool:
    """Whether a defect changes the draw enough to need a choice."""
    if diagnosis.family == "log_transform":
        return False
    if diagnosis.family in _ALWAYS_STOP or impossible(diagnosis):
        return True
    if (diagnosis.evidence.get("rho_max") or 0.0) > 1.0 + CORRELATION_ROUNDOFF:
        return True
    if diagnosis.family == "rounding":
        return False
    option = diagnosis.correction or _alternative(diagnosis)
    impact = option.impact if option is not None else None
    return impact is None or moves(impact)


def moves(impact: Impact) -> bool:
    """Whether a correction changes the draw enough to tell the user."""
    return bool(
        impact.n_rows_removed or impact.variance_change_max > _VARIANCE_MOVED
        or max(impact.correlation_change_max, impact.removed_correlation_max)
        > _CORRELATION_MOVED)


def worth_diagnosing(report, findings, index) -> List[str]:
    """The blocks with something the pre-flight or the file checks do not let pass."""
    out = []
    for block in report.blocks:
        meta = next(m for k, m in index.items() if block_key_text(k) == block_key_text(block.key))
        mts = {c.mt for c in meta["components"] if c.mf == 34}
        triangle = any(f.check == "ls1_in_cross_block" and f.level == "defect"
                       and f.location.mt in mts for f in findings or ())
        spectrum = any(c.mf == 35 for c in meta["components"])
        # A band that passes shows the zero row sums as a note.
        unnormalised = spectrum and not any(f.check == "sum_rule" for f in block.findings)
        if triangle or unnormalised or any(f.severity != NOTE for f in block.findings):
            out.append(block_key_text(block.key))
    return out


@dataclasses.dataclass(frozen=True)
class Decision:
    """What is done about one diagnosis: the choice, and whether the user made it."""

    diagnosis: Diagnosis
    choice: str
    by_user: bool
    pending: bool


def decide(diagnosis: Diagnosis, choices: Mapping[str, str]) -> Decision:
    """The choice for one diagnosis: the block's, the cause's, or the one for everything."""
    named = next((k for k in (diagnosis.block, diagnosis.family, _EVERYTHING) if k in choices),
                 None)
    if named is None:
        return Decision(diagnosis, _DEFAULTS.get(diagnosis.family, STATED), False,
                        stops(diagnosis))
    choice = choices[named]
    if choice == ALTERNATIVE and _alternative(diagnosis) is None:
        if named == diagnosis.family:
            raise ValueError(f"there is no alternative correction for {named!r} in "
                             f"{diagnosis.block}")
        choice = PROPOSED
    unavailable = (impossible(diagnosis)
                   or choice == STATED and diagnosis.family == "below_log_domain"
                   or choice == PROPOSED and diagnosis.family == "broken_sum_rule"
                   and diagnosis.correction is None)
    return Decision(diagnosis, choice, True, unavailable)


def as_proposed(decisions: List[Decision]) -> List[Decision]:
    """The decisions with the open ones, and the defaults next to them, as proposed."""
    if not any(d.pending for d in decisions):
        return decisions
    return [d if d.by_user and not d.pending else dataclasses.replace(d, choice=PROPOSED)
            for d in decisions]


@dataclasses.dataclass(frozen=True)
class BlockChoice:
    """The steps for one block, and what they do to the covariance the file states."""

    steps: Tuple[PlanStep, ...]
    impact: Optional[Impact]
    recommended: bool


def compose(key: Hashable, drawn: np.ndarray, stated: np.ndarray, meta, log: np.ndarray,
            decisions: List[Decision], weights=None, resolved_upper=None) -> BlockChoice:
    """The plan of one block: the entry corrections chosen, then a projection if it needs one.

    Parameters
    ----------
    drawn, stated : np.ndarray
        The block in the space it is drawn in, and as the file states it.
    log : np.ndarray of bool
        The rows drawn in log space.
    """
    text, steps = block_key_text(key), []
    log_domain = next((d for d in decisions if d.diagnosis.family == "below_log_domain"), None)
    for decision in decisions:
        option = option_of(decision.diagnosis, decision.choice)
        for step in option.steps if option is not None else ():
            same = any(s.remedy == step.remedy and s.parameters == step.parameters for s in steps)
            if step.remedy not in _PROJECTIONS and not same:
                owner = log_domain if step.remedy == "bounded_log" and log_domain else decision
                steps.append(dataclasses.replace(
                    step, key=text, family=owner.diagnosis.family,
                    chosen_by="user" if owner.by_user else "default"))
    corrected = apply_steps(drawn, steps)
    if not np.isfinite(corrected).all():
        return BlockChoice(tuple(steps), None, False)
    (last,) = inspect_blocks([(key, corrected)], predict=False).blocks
    if any(f.check == "definiteness" and f.severity == DISTORTS for f in last.findings):
        step = _projection(text, meta, decisions)
        corrected = apply_steps(corrected, [step])
        steps.append(step)
    if not steps:
        steps.append(PlanStep(key=text, remedy="none", reason="nothing left to correct"))
    both = np.outer(log, log)
    undrawn = np.where(both, np.expm1(corrected), corrected)
    return BlockChoice(tuple(steps), _impact(stated, undrawn, meta),
                       _recommended(stated, undrawn, meta, decisions, weights, resolved_upper))


def _projection(text: str, meta, decisions: List[Decision]) -> PlanStep:
    by_family = {d.diagnosis.family: d for d in decisions}
    others = [d for d in decisions if d.diagnosis.family != "rounding"]
    driver = next((by_family[f] for f in _PROJECTED if f in by_family), None)
    if driver is None:
        driver = next((d for d in others if d.choice == STATED), None)
    if driver is None:
        driver = by_family.get("rounding", decisions[0])
    keep = (driver.choice != STATED and driver.diagnosis.family != "rounding"
            and not any(c.mf == 35 for c in meta["components"]))
    return PlanStep(
        key=text, remedy="clip_rescale" if keep else "clip",
        reason=("what is left is not a covariance; projected keeping its variances" if keep
                else "the part no covariance can have is given no variance"),
        family=driver.diagnosis.family, chosen_by="user" if driver.by_user else "default")


def _impact(stated: np.ndarray, corrected: np.ndarray, meta) -> Optional[Impact]:
    from kika.sampling.model_perturbation import _rowPlace

    if not np.isfinite(stated).all():
        return None
    stride = int(meta["stride"])
    return measure_impact(
        stated, corrected, place=lambda row: _rowPlace(row, meta), removed=corrected == 0,
        components={c.describe(): slice(i * stride, i * stride + int(meta["widths"][c]))
                    for i, c in enumerate(meta["components"])})


def _recommended(stated, corrected, meta, decisions, weights, resolved_upper) -> bool:
    """Whether kika stands behind the plan it composes for a block."""
    if any(d.pending and (impossible(d.diagnosis) or option_of(d.diagnosis) is None)
           for d in decisions):
        return False
    families = {d.diagnosis.family for d in decisions}
    if "cross_terms_in_resolved_range" not in families:
        return "unexplained" not in families
    if weights is None or resolved_upper is None:
        return False
    changes = _sum_changes(stated, corrected, meta, weights, resolved_upper)
    return bool(changes) and max(changes) < _SUM_MOVED


def _sum_changes(stated, corrected, meta, weights, top) -> List[float]:
    """Relative changes in the sd of the sums over reactions, above the resolved range."""
    from kika._constants import MF3_SUM_ORDER, mf3SumComponents

    stride = int(meta["stride"])
    rows = {c.mt: slice(i * stride, i * stride + int(meta["widths"][c]))
            for i, c in enumerate(meta["components"]) if c.mf == 33}
    out = []
    for total in MF3_SUM_ORDER:
        terms = mf3SumComponents(total, set(rows) - {total})
        if len(terms) < 2:
            continue
        w = np.zeros(stated.shape[0])
        for component in meta["components"]:
            if component.mf == 33 and component.mt in terms and component in weights:
                grid = np.asarray(meta["grids"][component], dtype=float)
                w[rows[component.mt]] = np.where(grid[:-1] >= top, weights[component], 0.0)
        before, after = float(w @ stated @ w), float(w @ corrected @ w)
        if before > 0:
            out.append(abs(math.sqrt(max(after, 0.0) / before) - 1.0))
    return out


def fingerprint(matrix: np.ndarray, meta, space: str) -> Dict[str, Any]:
    """What tells a stated block apart from another with the same key, JSON-ready."""
    finite = np.nan_to_num(np.asarray(matrix, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "space": space, "order": int(finite.shape[0]),
        "bins": {c.describe(): [len(meta["grids"][c]) - 1, float(np.sum(meta["grids"][c]))]
                 for c in meta["components"]},
        "trace": float(np.trace(finite)), "norm": float(np.linalg.norm(finite))}


#: Two reconstructions of the same evaluation agree within their tolerance, not to the bit.
_SAME_BLOCK = 1e-3


def _differs(a: float, b: float) -> bool:
    return abs(a - b) > _SAME_BLOCK * max(abs(a), abs(b))


def check_fingerprints(plan: ConditioningPlan, present: Mapping[str, Dict[str, Any]]) -> List[str]:
    """Refuse a plan made for other blocks. Returns the blocks it says nothing about."""
    unresolved = [text for text in plan.blocks if text in present and not plan.steps_for(text)]
    if unresolved:
        raise ValueError(f"the conditioning plan has no correction for {'; '.join(unresolved)}: "
                         f"leave its reactions out of the request, or add a step for it")
    for text, here in present.items():
        there = plan.blocks.get(text)
        if there is None:
            continue
        if there["space"] != here["space"]:
            raise ValueError(f"the conditioning plan was made for {text} drawn in "
                             f"{there['space']} space, and this run draws it in {here['space']}")
        same = (there["order"] == here["order"] and set(there["bins"]) == set(here["bins"])
                and all(there["bins"][c][0] == n and not _differs(there["bins"][c][1], total)
                        for c, (n, total) in here["bins"].items())
                and not _differs(there["trace"], here["trace"])
                and not _differs(there["norm"], here["norm"]))
        if not same:
            raise ValueError(f"the conditioning plan was made for another covariance: {text} "
                             f"does not have the bins or the values it had then")
    return [text for text in present if text not in plan.blocks]


def refusal(pending: List[Decision], proposals: Mapping[str, BlockChoice], labels,
            folder: bool) -> str:
    """The message of a run that stops for a choice."""
    blocks = list(dict.fromkeys(d.diagnosis.block for d in pending))
    lines = [f"{len(blocks)} covariance block(s) cannot be drawn as the file states them, and "
             f"the way out is a choice:"]
    hopeless = []
    for text in blocks:
        lines.append(f"  {labels.get(text, text)}")
        for d in (p.diagnosis for p in pending if p.diagnosis.block == text):
            lines.append(f"    {d.family} ({FAMILIES[d.family]}): {d.summary}")
            if impossible(d):
                hopeless.append(labels.get(text, text))
        proposal = proposals.get(text)
        if proposal is not None and proposal.impact is not None:
            lines.append(f"    proposed{' (recommended)' if proposal.recommended else ''}: "
                         f"{', '.join(s.remedy for s in proposal.steps)} [{proposal.impact}]")
    if hopeless:
        lines.append(f"There is no correction for {'; '.join(dict.fromkeys(hopeless))}: leave its "
                     f"reactions out of the request.")
    lines.append("Choose with corrections='proposed', 'alternative' or 'stated', or with a dict "
                 "from a cause or a block to one of them.")
    if folder:
        lines.append("covariance_diagnosis.json has the evidence, and conditioning_plan.json the "
                     "corrections proposed: edit it and pass it back as conditioningPlan.")
    return "\n".join(lines)


def undiagnosed(block) -> Diagnosis:
    """A diagnosis without a cause, for a block the pre-flight refuses and nothing explains."""
    count = {f.check: 1 for f in block.blocking}
    return Diagnosis(
        block_key_text(block.key), "unexplained", "no cause",
        "; ".join(f.summary for f in block.blocking),
        {"n_not_finite": count.get("finiteness", 0),
         "n_negative_variances": count.get("negative_variance", 0)},
        None, (Correction("leave the reactions of this block out of the request"),))
