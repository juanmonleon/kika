"""Pre-flight for a covariance matrix: can it be sampled, and what would a repair cost?

The sampling pipelines repair a covariance on the way to a draw (clamp
variances, rescale threshold bins and outliers, cap, mask inert rows, project
onto the PSD cone). This module inspects matrices before the draw and changes
none of them that a caller keeps. :func:`inspect_blocks` answers three questions
for each block:

1. **Can it be sampled as it stands?** Non-finite entries, negative stated
   variances and correlations outside [-1, 1] (beyond rounding) say no.
2. **If it can, would a draw reproduce what the file states?** A negative
   eigenvalue, or a variance far above its neighbours, is repaired during
   sampling, and the draw then differs from the stated covariance.
3. **What would each PSD repair do to this matrix?**
   :func:`predict_psd_repairs` measures them (diagonal movement, Frobenius
   distance, spectrum, sum rule).

The result is a :class:`ConditioningReport`; a human turns it into a
:class:`ConditioningPlan`, and :func:`apply_plan` carries the plan out. A block
is a ``(key, matrix)`` pair with any hashable key. The optional *families* is a
label per row saying which rows are comparable (rows of one reaction, one band),
so that an outlier is judged among its own family.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from .decomposition import (
    _PSD_AUTO_THRESHOLD,
    cap_variance_congruence,
    clip_and_rescale,
    clip_projection,
    nearest_psd_higham,
    rescale_threshold_bins_congruence,
)
from .entry_repairs import bounded_log, restore_sum_rule, zero_regions, zero_rows

__all__ = [
    "BLOCKS",
    "DISTORTS",
    "NOTE",
    "Remedy",
    "Finding",
    "BlockReport",
    "ConditioningReport",
    "ConditioningPlan",
    "PlanStep",
    "apply_plan",
    "as_blocks",
    "block_key_text",
    "inert_row_mask",
    "inspect_matrix",
    "inspect_blocks",
    "negative_mass_by_family",
    "predict_psd_repairs",
    "APPLIABLE_REMEDIES",
    "INERT_VARIANCE_FLOOR",
    "DEFAULT_NULL_TOL",
    "DEFAULT_PSD_CANDIDATES",
    "OUTLIER_FACTOR",
    "PREDICT_HIGHAM_MAX_ORDER",
    "PREDICT_MAX_ORDER",
    "ROUNDOFF_RATIO",
    "SUM_RULE_TOL",
]

#: A draw either fails or returns something that is not a sample of anything.
BLOCKS = "blocks"
#: A draw succeeds, but not of the covariance that was handed in.
DISTORTS = "distorts"
#: True, worth knowing, implies no action.
NOTE = "note"

_SEVERITY_ORDER = {BLOCKS: 0, DISTORTS: 1, NOTE: 2}

#: Variance at or below this counts as "the evaluation states nothing here".
#: Matches ``_DIAG_FLOOR`` in :func:`kika.sampling.generators.generate_samples`.
INERT_VARIANCE_FLOOR = 1e-12

#: Eigenvalues at or below ``tol × λ_max`` are null directions. Matches
#: ``DEFAULT_NULL_TOL`` in :mod:`kika.sampling.core`.
DEFAULT_NULL_TOL = 1e-10

#: Variance above this multiple of its family median is an evaluator artefact
#: rather than heterogeneity. Matches ``flag_outlier_variance_bins``.
OUTLIER_FACTOR = 1000.0

#: A negativity ratio at or below ``order × this`` is the eigensolver, not the
#: evaluation, and ``definiteness`` does not fire on it.
#:
#: **Found by closing the loop, and it is not cosmetic.** Without a tolerance the
#: check fires on any ``λ_min < 0`` at all, so a matrix that has just been
#: projected onto the PSD cone still reports as not PSD — clip leaves its
#: clipped eigenvalues at zero and reconstruction puts round-off back on the
#: wrong side. Measured on the module's own fixtures: -2.3e-17 and +3.9e-18
#: after a clip that started from -1.4e-04. A pre-flight that cannot certify the
#: matrix its own recommendation produced is a pre-flight nobody can act on, and
#: ``apply_plan`` → ``inspect_blocks`` is exactly the loop a run has to close.
#:
#: Scaled by the order because the error in a symmetric eigendecomposition grows
#: with it. ``order × eps`` sits two orders above what the fixtures measure and
#: eleven below the smallest real indefiniteness seen on a file (-1.4e-04 on a
#: Cf-252 MF35 band, -1.3e-06 on the Fe-56 MF34 joint), so nothing an evaluation
#: actually states is anywhere near it.
ROUNDOFF_RATIO = float(np.finfo(np.float64).eps)

#: A correlation may exceed 1 by this much and still be the file's rounding
#: rather than a defect: six significant figures put the last digit of a
#: stated 1.0 at 1e-6, and the ratio of two rounded variances can move it by
#: a few of those. Above it the matrix says something an evaluator did not
#: mean, and the draw is refused. Measured: 2.1e-7 on U-235 JEFF-4.0 MF33, and
#: 1.19e-5 on Pu-240 ENDF/B-VII.1 MF35 -- 2.6x what six-figure rounding of
#: the three stored numbers allows, so the evaluator's own arithmetic rounded
#: too, on rows with σ ~ 1e-7. That tape was refused at 1e-5. 1e-4 sits 8x above
#: it and 10x below the coarsest defect it guards against: an INTG correlation
#: read back at NDIGIT=3 is wrong by 1e-3.
CORRELATION_ROUNDOFF = 1e-4

#: ``max|Σ_j C_ij| / max|C|`` below this means the block carries a sum rule.
#:
#: Calibrated, not guessed. The four Cf-252 MF35 bands come in at 2e-6 to 7e-6
#: — *not* at float64 epsilon, because ENDF writes six significant figures and
#: the identity can only hold to what was written. Everything with no sum rule
#: measures O(1) on the same statistic, since an n-term row sum of unrelated
#: entries does not cancel: 1.7 for Th-232 MF32, 1.9 for Fe-56 MF33, 1.6 for a
#: random low-rank matrix. Five orders of separation, so the threshold sits in
#: the middle and its exact value does not matter.
SUM_RULE_TOL = 1e-3

#: PSD repairs measured by default. All three, because the answer is not
#: predictable from the algorithms and the two cheap ones do not bracket the
#: third: on a Cf-252 MF35 band ``clip`` is the best of them on the sum rule
#: and the worst on the diagonal, ``clip_rescale`` is the reverse, and Higham
#: lands in the middle of both. A pre-flight that omitted it would recommend
#: from two points on a three-point trade-off.
DEFAULT_PSD_CANDIDATES = ("clip", "clip_rescale", "higham")

#: Iteration cap used when *predicting* what Higham would do; the applier's own
#: default is 1000 up to n = 2000 and 200 above. 200 rather than 1000 because
#: it is within 5% of the converged answer on a real band (stated-diagonal
#: movement 5.78e-3 against 5.52e-3) for 1/20th of the time — convergence takes
#: ~1900 iterations and
#: ~13 s where 200 costs ~0.6 s. Predictions made under the cap report
#: ``converged=False`` rather than passing the number off as the converged one.
_PREDICT_HIGHAM_MAX_ITER = 200

#: Blocks larger than this are not put through remedy prediction — three
#: eigendecompositions of a 4000x4000 is not a pre-flight cost. The finding is
#: still raised; only its remedies come back unmeasured, with a reason.
PREDICT_MAX_ORDER = 1500

#: Higham gets a far lower ceiling of its own. It is O(iterations x n^3) where
#: the others are one n^3, so the ~0.6 s it costs at n=122 becomes minutes by
#: n=1500 — measured 0.03 s at 50 iterations and 0.57 s at 200 on a 122x122.
#: Past this order it is reported as an option and not measured.
PREDICT_HIGHAM_MAX_ORDER = 250


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Remedy:
    """One available repair, and what it was measured to do to this matrix.

    ``effect`` is the outcome of running the repair on the matrix (not a
    description of the algorithm). Two matrices can rank the same remedies in
    opposite orders, so the module ranks none. A :class:`Finding` holds them.

    Attributes
    ----------
    name : str
        The repair: ``"clip"``, ``"clip_rescale"``, ``"higham"``, ``"none"``,
        or a remedy of another check (``"mask_inert"``,
        ``"rescale_to_family_median"``, ``"cap"``, ``"preserve"``,
        ``"assemble"``).
    parameters : dict
        Arguments the remedy would be applied with (for example ``null_tol``,
        ``floor``, or the ``indices`` and ``targets`` of a rescale).
    effect : dict
        For a PSD repair that was measured: ``predicted`` (True),
        ``stated_diagonal_max_relative_change`` (largest relative change of a
        stated variance), ``inert_rows_gaining_variance``,
        ``max_variance_added_to_an_inert_row``, ``n_inert_rows``,
        ``frobenius_relative_change``, ``min_eigenvalue_ratio``,
        ``sum_rule_residual_before`` and ``_after``, ``seconds`` and, for
        ``"higham"``, ``converged`` and ``iterations``. For one that was not,
        ``predicted`` is False and ``reason`` says why. Empty for remedies of
        the other checks.
    note : str
        What the remedy does and when it is wrong.
    """

    name: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    effect: Dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def describe(self) -> str:
        """One-line text of the remedy and its measured effect."""
        if self.effect.get("predicted") is False:
            return f"{self.name}(not measured: {self.effect.get('reason', 'no reason given')})"
        bits = []
        diagonal = self.effect.get("stated_diagonal_max_relative_change")
        if diagonal is not None:
            bits.append(f"stated σ² {'exact' if diagonal < 1e-12 else f'{diagonal:.1%}'}")
        added = self.effect.get("max_variance_added_to_an_inert_row")
        if added is not None and self.effect.get("n_inert_rows"):
            bits.append(
                f"{self.effect['n_inert_rows']} inert rows "
                + ("untouched" if added == 0.0 else f"gain ≤{added:.1e} σ²")
            )
        frobenius = self.effect.get("frobenius_relative_change")
        if frobenius is not None:
            bits.append(f"‖ΔC‖/‖C‖ {frobenius:.2e}")
        before = self.effect.get("sum_rule_residual_before")
        after = self.effect.get("sum_rule_residual_after")
        if after is not None:
            bits.append(f"C·1 {before:.1e}→{after:.1e}" if before is not None else f"C·1 {after:.1e}")
        if self.effect.get("converged") is False:
            bits.append(f"did NOT converge in {self.effect.get('iterations')} iter")
        seconds = self.effect.get("seconds")
        if seconds is not None:
            bits.append(f"{seconds * 1e3:.0f} ms")
        detail = ", ".join(bits)
        return f"{self.name}({detail})" if detail else self.name


@dataclass(frozen=True)
class Finding:
    """One thing that is true about a matrix, with its evidence and options.

    Attributes
    ----------
    check : str
        Name of the check: ``"finiteness"``, ``"negative_variance"``,
        ``"symmetry"``, ``"correlation_bound"``, ``"definiteness"``,
        ``"log_domain"``, ``"variance_outliers"``, ``"inert_rows"``, ``"rank"``, ``"sum_rule"`` or
        ``"cross_block"``. :func:`inspect_matrix` lists what each one tests.
    severity : str
        ``"blocks"`` (:data:`BLOCKS`), ``"distorts"`` (:data:`DISTORTS`) or
        ``"note"`` (:data:`NOTE`).
    summary : str
        One line with the numbers.
    evidence : dict
        The quantities behind the summary (counts, indices, ratios).
    remedies : tuple of Remedy
        The repairs available; empty when none is offered.
    """

    check: str
    severity: str
    summary: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    remedies: Tuple[Remedy, ...] = ()

    def __str__(self) -> str:
        line = f"[{self.severity}] {self.check}: {self.summary}"
        if self.remedies:
            line += "\n    options: " + "; ".join(r.describe() for r in self.remedies)
        return line


@dataclass(frozen=True)
class BlockReport:
    """Everything :func:`inspect_matrix` found in one block.

    Attributes
    ----------
    key : Hashable
        Key of the block.
    order : int
        Number of rows of the block.
    findings : tuple of Finding
        Ordered by severity (blocks, distorts, note), then in the order the
        checks run.
    """

    key: Hashable
    order: int
    findings: Tuple[Finding, ...]

    @property
    def blocking(self) -> Tuple[Finding, ...]:
        """The findings of severity ``"blocks"``."""
        return tuple(f for f in self.findings if f.severity == BLOCKS)

    @property
    def distorting(self) -> Tuple[Finding, ...]:
        """The findings of severity ``"distorts"``."""
        return tuple(f for f in self.findings if f.severity == DISTORTS)

    @property
    def samplable(self) -> bool:
        """True when a draw would run and mean something without any repair."""
        return not self.blocking

    @property
    def faithful(self) -> bool:
        """True when a draw would additionally reproduce the stated covariance."""
        return not self.blocking and not self.distorting

    def __str__(self) -> str:
        head = f"{self.key} ({self.order}x{self.order})"
        if not self.findings:
            return f"{head}: clean"
        body = "\n".join(f"  {line}" for f in self.findings for line in str(f).split("\n"))
        return f"{head}:\n{body}"


@dataclass(frozen=True)
class ConditioningReport:
    """The pre-flight for a whole set of blocks.

    *Samplable* and *faithful* are two different answers to "is the report ok",
    so the object has no truthiness: ``if report:`` is not defined.

    Attributes
    ----------
    blocks : tuple of BlockReport
        One report per block, in the order the blocks were given.
    """

    blocks: Tuple[BlockReport, ...]

    @property
    def samplable(self) -> bool:
        """True when every block is samplable: no finding of severity ``"blocks"``."""
        return all(b.samplable for b in self.blocks)

    @property
    def faithful(self) -> bool:
        """True when every block is faithful: no finding that blocks or distorts."""
        return all(b.faithful for b in self.blocks)

    def failing(self) -> Tuple[BlockReport, ...]:
        """The blocks that are not samplable."""
        return tuple(b for b in self.blocks if not b.samplable)

    def distorting(self) -> Tuple[BlockReport, ...]:
        """The blocks that are samplable but not faithful."""
        return tuple(b for b in self.blocks if b.samplable and not b.faithful)

    def findings(self, check: Optional[str] = None) -> Tuple[Finding, ...]:
        """Every finding across every block, optionally filtered by check name.

        Parameters
        ----------
        check : str, optional
            Name of a check, as in :attr:`Finding.check`. None returns all.

        Returns
        -------
        tuple of Finding
            In block order, then the order within each block.
        """
        return tuple(
            f for b in self.blocks for f in b.findings
            if check is None or f.check == check
        )

    def summary(self) -> str:
        """One line. What a script prints before deciding whether to go on."""
        n = len(self.blocks)
        bad = len(self.failing())
        odd = len(self.distorting())
        if bad:
            return f"{bad}/{n} block(s) cannot be sampled as they stand; {odd} more would be distorted"
        if odd:
            return f"{n} block(s) samplable; {odd} would not reproduce the stated covariance without a repair"
        return f"{n} block(s) clean — samplable as stated, no repair needed"

    def __str__(self) -> str:
        parts = [self.summary(), ""]
        parts += [str(b) for b in self.blocks if b.findings]
        return "\n".join(parts).rstrip()

    def recommended_plan(self, *, sum_rule_blocks=()) -> "ConditioningPlan":
        """A default plan for a human to accept or edit; it is never applied unseen.

        It repairs what stops the draw or that the draw would repair unseen. A
        block with a ``log_domain`` finding gets a ``bounded_log`` step, and one with
        a ``"distorts"`` finding of the ``definiteness`` check a projection after
        it. Every other block gets an explicit ``none`` step, so that the plan names
        every block. The projection is ``clip_rescale``, which keeps every stated
        variance and moves the correlations, whatever ``psd_method="auto"`` would
        pick. A block with a sum rule ``C·1 ≈ 0`` gets ``clip``: it keeps the
        eigenvectors, and so the rule, but not the variances. Both cost one
        decomposition where Higham iterates. Capping a variance, rescaling an outlier and masking an
        inert row change what the evaluation states, so they are left out and
        listed in :attr:`ConditioningPlan.notes` with the remedies available.

        Parameters
        ----------
        sum_rule_blocks : iterable
            Keys of blocks that have a sum rule by construction (the bands of a fission
            spectrum), beside those where the ``sum_rule`` check finds one: a file can
            state one rounded out of sight of the check.

        Returns
        -------
        ConditioningPlan
            One or two steps per block, in the order of ``blocks``, and the notes. A
            blocking finding with no remedy (such as a negative variance) is also
            a note.
        """
        steps: List[PlanStep] = []
        notes: List[str] = []
        ruled = {block_key_text(key) for key in sum_rule_blocks}

        for block in self.blocks:
            definiteness = next(
                (f for f in block.findings
                 if f.check == "definiteness" and f.severity == DISTORTS),
                None,
            )
            has_sum_rule = (block_key_text(block.key) in ruled
                            or any(f.check == "sum_rule" for f in block.findings))
            below = next((f for f in block.findings if f.check == "log_domain"), None)
            if below is not None:
                steps.append(PlanStep(key=block.key, remedy="bounded_log", reason=below.summary))

            if definiteness is None and below is not None:
                pass
            elif definiteness is None:
                # Including a matrix with no positive eigenvalue at all: a zero
                # block states no variance anywhere (a note) and anything else
                # there has a negative variance (blocks). Either way there is
                # nothing for a projection to project.
                steps.append(PlanStep(
                    key=block.key, remedy="none",
                    reason="no PSD repair needed or none applies",
                ))
            else:
                remedy = "clip" if has_sum_rule else "clip_rescale"
                reason = f"{definiteness.summary}; repaired by {remedy}, " + (
                    "which preserves the sum rule of this block" if has_sum_rule
                    else "which keeps the stated variances")
                steps.append(PlanStep(key=block.key, remedy=remedy, reason=reason))

            for finding in block.findings:
                if finding.check in ("definiteness", "sum_rule", "log_domain"):
                    continue
                if not finding.remedies and finding.severity != DISTORTS:
                    continue
                notes.append(
                    f"{block_key_text(block.key)}: {finding.check} "
                    f"({finding.severity}) left unrepaired — {finding.summary}. "
                    + ("Available: " + ", ".join(r.name for r in finding.remedies)
                       if finding.remedies else "No repair is offered")
                )
            for finding in block.blocking:
                if not finding.remedies:
                    notes.append(
                        f"{block_key_text(block.key)}: {finding.check} blocks the "
                        f"draw and no repair is offered — {finding.summary}"
                    )

        return ConditioningPlan(steps=tuple(steps), notes=tuple(notes))

    def to_markdown(self) -> str:
        """The summary line and a Markdown table of the findings, one row per finding.

        A block with no findings has one row marked clean. Pipes in the summary
        text are escaped so that they do not split the row.
        """
        rows = [
            "| block | n | severity | check | summary |",
            "|---|---|---|---|---|",
        ]
        for block in self.blocks:
            if not block.findings:
                rows.append(f"| `{block.key}` | {block.order} | — | — | clean |")
                continue
            for finding in block.findings:
                rows.append(
                    f"| `{block.key}` | {block.order} | {finding.severity} "
                    f"| {finding.check} | {finding.summary.replace('|', r'\|')} |"
                )
        return "\n".join([self.summary(), "", *rows])


# ---------------------------------------------------------------------------
# The plan — stage 2 of inspect / decide / apply
# ---------------------------------------------------------------------------

def block_key_text(key: Hashable) -> str:
    """A block key as the text a plan is written and matched by.

    A plan is serialised to JSON, which has no tuple type, so a step names its
    block by this text and :func:`apply_plan` matches on it: two blocks whose keys
    render alike are the same block as far as a plan is concerned. A tuple renders
    as ``"(26056, 2, 1)"`` and a NumPy scalar as its Python value, so the text does
    not depend on the NumPy version.

    Parameters
    ----------
    key : Hashable
        A block key.

    Returns
    -------
    str
        The text of the key.
    """
    if isinstance(key, tuple):
        return "(" + ", ".join(block_key_text(part) for part in key) + ")"
    if isinstance(key, np.generic):
        return str(key.item())
    return str(key)


def _jsonable(value):
    """NumPy scalars and arrays → the Python types ``json`` can write."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@dataclass(frozen=True)
class PlanStep:
    """One repair, on one block, with the parameters it runs with.

    Attributes
    ----------
    key : Hashable
        Key of the block. A step read back with :meth:`from_dict` holds the
        text of :func:`block_key_text`.
    remedy : str
        One of :data:`APPLIABLE_REMEDIES`.
    parameters : dict
        Keyword arguments passed to the repair: ``max_variance`` (and others of
        ``cap_variance_congruence``) for ``"cap"``; ``indices`` and ``targets``
        for ``"rescale_to_family_median"``; ``floor`` for ``"mask_inert"``;
        ``regions``, ``rows`` and ``probabilities`` for ``"zero_regions"``,
        ``"zero_rows"`` and ``"restore_sum_rule"`` (:mod:`kika.cov.entry_repairs`;
        ``"bounded_log"`` takes none); the arguments of the decomposition function for ``"clip_rescale"`` and
        ``"higham"``. ``"clip"`` and ``"none"`` ignore them: the clip always
        uses ``floor=0.0``, no symmetrisation, and returns a matrix without
        negative eigenvalues untouched.
    reason : str
        Why the step was chosen, recorded with the plan.
    """

    key: Hashable
    remedy: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def __str__(self) -> str:
        head = f"{block_key_text(self.key)}: {self.remedy}"
        if self.parameters:
            head += "(" + ", ".join(f"{k}={v!r}" for k, v in self.parameters.items()) + ")"
        return f"{head}  — {self.reason}" if self.reason else head

    def to_dict(self) -> Dict[str, Any]:
        """The step as a JSON-ready dict: ``block`` (the key as text), ``remedy``,
        ``parameters`` and ``reason``."""
        return {
            "block": block_key_text(self.key),
            "remedy": self.remedy,
            "parameters": _jsonable(self.parameters),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlanStep":
        """The step of a dict made by :meth:`to_dict`; its key is the block text.

        Parameters
        ----------
        data : dict
            Needs ``block`` and ``remedy``; ``parameters`` and ``reason`` default
            to empty.

        Returns
        -------
        PlanStep
            The step, with the block text as its key.
        """
        return cls(
            key=data["block"],
            remedy=data["remedy"],
            parameters=dict(data.get("parameters") or {}),
            reason=data.get("reason", ""),
        )


@dataclass(frozen=True)
class ConditioningPlan:
    """The repairs a run is authorised to make, frozen before it starts.

    A human reads a :class:`ConditioningReport`, decides, and writes the decision
    down as a plan; :meth:`ConditioningReport.recommended_plan` gives a starting
    point to edit. A step has no severity or recommendation, only an operation.
    Steps for one block are applied in the order listed, and the order matters:
    capping a variance and then projecting onto the PSD cone is not the same
    matrix as projecting and then capping.

    A round trip through :meth:`to_dict` / :meth:`from_dict` keeps the steps and
    their order, but not the Python type of the block keys (a plan identifies
    blocks by the text of :func:`block_key_text`).

    Attributes
    ----------
    steps : tuple of PlanStep
        The repairs, in order.
    notes : tuple of str
        What was deliberately left unrepaired, as text.
    """

    steps: Tuple[PlanStep, ...] = ()
    notes: Tuple[str, ...] = ()

    def __str__(self) -> str:
        if not self.steps:
            return "empty plan — no block is authorised for any repair"
        lines = [str(step) for step in self.steps]
        if self.notes:
            lines += ["", "left unrepaired:"] + [f"  {note}" for note in self.notes]
        return "\n".join(lines)

    def steps_for(self, key: Hashable) -> Tuple[PlanStep, ...]:
        """The steps naming *key*, in plan order.

        Parameters
        ----------
        key : Hashable
            A block key, matched by the text of :func:`block_key_text`.

        Returns
        -------
        tuple of PlanStep
            Empty if the plan has no step for the block.
        """
        text = block_key_text(key)
        return tuple(s for s in self.steps if block_key_text(s.key) == text)

    def to_dict(self) -> Dict[str, Any]:
        """The plan as a JSON-ready dict: ``version`` (1), ``steps`` and ``notes``."""
        return {
            "version": 1,
            "steps": [step.to_dict() for step in self.steps],
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConditioningPlan":
        """The plan of a dict made by :meth:`to_dict`.

        Parameters
        ----------
        data : dict
            Dict with ``steps`` and ``notes`` (both optional) and ``version``.

        Returns
        -------
        ConditioningPlan
            The plan, with its steps in order.

        Raises
        ------
        ValueError
            If ``data["version"]`` is not 1 (a missing version counts as 1).
        """
        version = data.get("version", 1)
        if version != 1:
            raise ValueError(
                f"conditioning plan version {version} is not readable by this "
                "version of kika; the plan is the authority, so this is a "
                "refusal rather than a best-effort read"
            )
        return cls(
            steps=tuple(PlanStep.from_dict(s) for s in data.get("steps", ())),
            notes=tuple(data.get("notes", ())),
        )

    @classmethod
    def read(cls, path) -> "ConditioningPlan":
        """The plan in a JSON file written by :meth:`write`.

        Parameters
        ----------
        path : str or os.PathLike
            The file, such as the ``conditioning_plan.json`` of a run directory.

        Returns
        -------
        ConditioningPlan
            The plan, with its steps in order and their keys as block text.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        ValueError
            If the file is not JSON, or its ``version`` is not 1.
        """
        text = Path(path).read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not a conditioning plan: {error}") from None
        return cls.from_dict(data)

    def write(self, path) -> Path:
        """Write the plan as JSON (:meth:`to_dict`, indented), replacing *path*.

        Parameters
        ----------
        path : str or os.PathLike
            The file to write.

        Returns
        -------
        pathlib.Path
            The file written.
        """
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


# ---------------------------------------------------------------------------
# Block normalisation
# ---------------------------------------------------------------------------

def as_blocks(blocks) -> List[Tuple[Hashable, np.ndarray]]:
    """Accept a mapping, a sequence of ``(key, matrix)`` pairs, or bare matrices.

    A pair is recognised by its second element being 2-D, which a key never is.
    A bare matrix gets its position as key.

    Parameters
    ----------
    blocks : mapping, sequence of (key, matrix), or sequence of matrices
        The blocks. The order is kept as given and never sorted.

    Returns
    -------
    list of (Hashable, np.ndarray)
        Each matrix as a float array.
    """
    if hasattr(blocks, "items"):
        return [(key, np.asarray(m, dtype=float)) for key, m in blocks.items()]

    out: List[Tuple[Hashable, np.ndarray]] = []
    for index, entry in enumerate(blocks):
        if isinstance(entry, tuple) and len(entry) == 2 and np.ndim(entry[1]) == 2:
            key, matrix = entry
        else:
            key, matrix = index, entry
        out.append((key, np.asarray(matrix, dtype=float)))
    return out


# ---------------------------------------------------------------------------
# Remedy prediction
# ---------------------------------------------------------------------------

def _clipped(matrix: np.ndarray) -> np.ndarray:
    """``V·clip(Λ, 0)·Vᵀ`` — what ``psd_method="clip"`` does to a matrix.

    Was a fourth copy of the projection; now
    :func:`kika.cov.decomposition.clip_projection`, which is where the three
    ways the copies differed are written down.

    **This one is for measurement, and the sampling one is not.** It symmetrises
    and it rebuilds unconditionally, where ``svd_decomposition`` does neither —
    so a prediction made here and a draw made there can disagree in the last
    bits. That is the right way round: a prediction reporting ‖ΔC‖/‖C‖ to two
    significant figures does not care, and a draw that must reproduce a shipped
    ensemble does. :func:`apply_plan` uses the sampling form.
    """
    return clip_projection(matrix, floor=0.0, verbose=False)[0]


def _sum_rule_residual(matrix: np.ndarray) -> float:
    """``max|Σ_j C_ij| / max|C|`` — zero iff every row sums to zero.

    The quantity a normalised distribution's covariance has to keep. MF35
    covaries group-integrated probabilities that sum to one, so its covariance
    annihilates the all-ones vector; any repair that does not preserve that is
    disqualified for PFNS however good its other numbers look.
    """
    scale = float(np.max(np.abs(matrix))) if matrix.size else 0.0
    if scale <= 0.0:
        return 0.0
    return float(np.max(np.abs(matrix.sum(axis=1))) / scale)


def _effect(
    original: np.ndarray,
    repaired: np.ndarray,
    seconds: float,
    *,
    inert_floor: float = INERT_VARIANCE_FLOOR,
) -> Dict[str, Any]:
    """Measure one repair. Two diagonal numbers, and the reason there are two.

    A single "max relative change on the diagonal" is unreadable on real data:
    a PFNS band's lowest groups hold ~1e-17 of the total, so ``clip`` moving
    one of them by 1e-19 in absolute terms reports as 6.8e+15 %. True, and it
    tells you nothing about the variances the evaluation actually stated.

    So the diagonal is split in two at ``inert_floor`` times the block's
    largest variance. That is **not** the predicate the pipelines use to decide
    a row is inert (:func:`inert_row_mask`, an absolute floor, which the
    ``inert_rows`` finding, the ``mask_inert`` remedy and the multigroup draw
    share): this split is relative so that it also reads an absolute block,
    whose variances can all sit below the absolute floor.
    ``stated_diagonal_max_relative_change`` covers rows the file
    gives real variance and answers "did my uncertainties move". ``inert_rows_
    gaining_variance`` counts rows the file gives none that came out with some,
    and answers the question that number was hiding — which is the whole reason
    ``clip_rescale`` was written.
    """
    diag_before = np.diag(original)
    diag_after = np.diag(repaired)
    largest_variance = float(np.max(np.abs(diag_before))) if diag_before.size else 0.0
    floor = inert_floor * largest_variance
    stated = np.abs(diag_before) >= floor if largest_variance > 0 else np.ones_like(diag_before, bool)

    if np.any(stated):
        moved = float(np.max(
            np.abs(diag_after[stated] - diag_before[stated]) / np.abs(diag_before[stated])
        ))
    else:
        moved = 0.0

    inert = ~stated if largest_variance > 0 else np.zeros_like(diag_before, bool)
    gained = int(np.count_nonzero(inert & (np.abs(diag_after) >= floor)))
    # The *change*, not the resulting value — those differ, and reporting the
    # value instead credits a repair that restores a tiny stated variance with
    # having invented it. Reported absolutely as well as by count, because the
    # count almost never fires and the absolute number almost always matters:
    # on the Cf-252 bands ``clip`` adds ~1e-18 of variance to rows whose stated
    # variance is ~7e-17, which is nothing against a largest stated variance of
    # 7e-5 — and a perturbation of order one once PFNS divides a drawn delta by
    # a group probability of the same size. Whether that is negligible is a
    # question about the caller's downstream, so the caller gets the number.
    added = (
        float(np.max(np.abs(diag_after[inert] - diag_before[inert])))
        if np.any(inert) else 0.0
    )

    frobenius = float(np.linalg.norm(original))
    spectrum = np.linalg.eigvalsh(repaired)
    largest = float(spectrum.max()) if spectrum.size else 0.0
    return {
        "stated_diagonal_max_relative_change": moved,
        "inert_rows_gaining_variance": gained,
        "max_variance_added_to_an_inert_row": added,
        "n_inert_rows": int(np.count_nonzero(inert)),
        "frobenius_relative_change": (
            float(np.linalg.norm(repaired - original) / frobenius) if frobenius > 0 else 0.0
        ),
        "min_eigenvalue_ratio": float(spectrum.min() / largest) if largest > 0 else 0.0,
        "sum_rule_residual_after": _sum_rule_residual(repaired),
        "seconds": seconds,
    }


def predict_psd_repairs(
    matrix: np.ndarray,
    *,
    candidates: Sequence[str] = DEFAULT_PSD_CANDIDATES,
    higham_max_iter: int = _PREDICT_HIGHAM_MAX_ITER,
    inert_floor: float = INERT_VARIANCE_FLOOR,
) -> Tuple[Remedy, ...]:
    """Run each candidate PSD repair on *matrix* and measure what it did.

    The numbers come from this matrix, because what decides the choice (whether
    the diagonal has to be exact, whether a sum rule has to survive, whether
    Higham terminates in reasonable time) is a property of the data. The repaired
    matrices are measured and discarded.

    Parameters
    ----------
    matrix : np.ndarray
        Square symmetric matrix, in the space the caller will sample in.
    candidates : sequence of str
        Repairs to run, from ``"clip"``, ``"clip_rescale"``, ``"higham"`` and
        ``"none"``. ``"clip"`` is the eigenvalue clip at 0 (symmetrised),
        ``"clip_rescale"`` is :func:`~kika.cov.decomposition.clip_and_rescale`,
        ``"higham"`` is :func:`~kika.cov.nearest_psd_higham` with the diagonal
        preserved, and ``"none"`` leaves the matrix as it is.
    higham_max_iter : int
        Iteration cap of the Higham prediction. The repair applied by a plan uses
        the default of :func:`~kika.cov.nearest_psd_higham` (1000 up to 2000 rows,
        200 above) unless the step gives ``max_iter``. A prediction that hits
        the cap reports ``converged`` False.
    inert_floor : float
        Rows with a variance below ``inert_floor`` times the largest variance
        are counted apart from the stated rows in the effect.

    Returns
    -------
    tuple of Remedy
        One per candidate, in order, with the measured ``effect`` (see
        :class:`Remedy`) and a ``note`` on what the repair preserves.

    Raises
    ------
    ValueError
        If a candidate is not one of the four names above.
    """
    original = np.asarray(matrix, dtype=float)
    remedies: List[Remedy] = []

    for name in candidates:
        start = time.perf_counter()
        info: Dict[str, Any] = {}
        if name == "clip":
            repaired = _clipped(original)
            note = "preserves eigenvectors, not the diagonal"
        elif name == "clip_rescale":
            repaired, info = clip_and_rescale(original, verbose=False)
            note = (
                "preserves the diagonal exactly; a congruence, so it moves C·1. "
                "Defined only on a non-negative diagonal — its scale factor is "
                "sqrt(diag(C₀)/diag(C_clip)), so a row whose stated variance is "
                "negative comes back identically zero rather than repaired. Read "
                "this remedy together with the negative_variance check"
            )
        elif name == "higham":
            repaired, info = nearest_psd_higham(
                original, preserve_diagonal=True, max_iter=higham_max_iter,
                verbose=False,
            )
            note = "nearest PSD holding the diagonal fixed; iterative, and the slow one"
        elif name == "none":
            repaired = original
            note = "no repair — only admissible if the matrix is already PSD"
        else:
            raise ValueError(
                f"unknown PSD repair {name!r}; expected one of "
                "'clip', 'clip_rescale', 'higham', 'none'"
            )
        effect = _effect(original, repaired, time.perf_counter() - start, inert_floor=inert_floor)
        effect["sum_rule_residual_before"] = _sum_rule_residual(original)
        effect["predicted"] = True
        if name == "higham":
            effect["converged"] = bool(info.get("converged", False))
            effect["iterations"] = info.get("iterations")
        remedies.append(Remedy(name=name, effect=effect, note=note))

    return tuple(remedies)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def _check_finite(matrix: np.ndarray) -> Optional[Finding]:
    bad = ~np.isfinite(matrix)
    count = int(bad.sum())
    if not count:
        return None
    rows = np.flatnonzero(bad.any(axis=1))
    return Finding(
        check="finiteness",
        severity=BLOCKS,
        summary=f"{count} non-finite entr{'y' if count == 1 else 'ies'} across {rows.size} row(s)",
        evidence={"n_non_finite": count, "rows": rows.tolist()[:64]},
    )


#: How many of the entries below -1 a finding lists, lowest first.
_PAIRS_LISTED = 20


def _bound_log_domain(matrix: np.ndarray, stated: np.ndarray):
    """*matrix* with a value where ``log1p`` of *stated* has none, and the finding.

    The value is the one :func:`~kika.cov.entry_repairs.bounded_log` gives. An entry whose
    stated correlation is itself out of [-1, 1] is a fault of the file and keeps none.
    """
    stated = np.asarray(stated, dtype=float)
    below = ~np.isfinite(matrix) & (stated <= -1.0)
    variance, log_variance = np.diag(stated), np.diag(matrix)
    if not below.any() or not np.isfinite(log_variance).all() or (log_variance < 0).any():
        return matrix, None
    sd, log_sd = np.sqrt(np.clip(variance, 0.0, None)), np.sqrt(log_variance)
    below &= -stated <= (1.0 + CORRELATION_ROUNDOFF) * np.outer(sd, sd)
    if not below.any():
        return matrix, None
    filled = np.where(below, -np.outer(log_sd, log_sd), matrix)
    rows, cols = np.nonzero(np.triu(below | below.T))
    order = np.argsort(stated[rows, cols], kind="stable")
    pairs = [(int(rows[k]), int(cols[k]), float(stated[rows[k], cols[k]]),
              float(np.expm1(filled[rows[k], cols[k]]))) for k in order[:_PAIRS_LISTED]]
    (i, j, _stated, value), n = pairs[0], len(rows)
    return filled, Finding(
        check="log_domain", severity=DISTORTS,
        summary=(f"{n} relative covariance(s) at -1 or below, lowest {stated[i, j]:.4g}, which "
                 f"no pair of positive factors can have; the nearest possible there is {value:.4g}"),
        evidence={"n_below": n, "lowest_stated": float(stated[i, j]), "lowest_possible": value,
                  "row": i, "column": j, "pairs": pairs},
        remedies=(Remedy(name="bounded_log", note="each such entry becomes the most negative "
                         "covariance its two stated uncertainties allow"),))


def _check_symmetry(matrix: np.ndarray) -> Optional[Finding]:
    if not np.isfinite(matrix).all():
        return None
    scale = float(np.max(np.abs(matrix))) if matrix.size else 0.0
    if scale <= 0.0:
        return None
    asymmetry = float(np.max(np.abs(matrix - matrix.T)) / scale)
    if asymmetry <= 1e-12:
        return None
    severity = DISTORTS if asymmetry < 1e-6 else BLOCKS
    return Finding(
        check="symmetry",
        severity=severity,
        summary=f"max|C - Cᵀ|/max|C| = {asymmetry:.2e}",
        evidence={"relative_asymmetry": asymmetry},
    )


def _check_negative_variance(matrix: np.ndarray) -> Optional[Finding]:
    diagonal = np.diag(matrix)
    bad = np.isfinite(diagonal) & (diagonal < 0.0)
    count = int(bad.sum())
    if not count:
        return None
    return Finding(
        check="negative_variance",
        severity=BLOCKS,
        summary=f"{count} stated variance(s) below zero, smallest {float(diagonal[bad].min()):.3e}",
        evidence={"n_negative": count, "indices": np.flatnonzero(bad).tolist()[:64]},
        remedies=(),  # deliberately none: σ² < 0 is a data error, not a conditioning one
    )


def _worst_correlation(matrix: np.ndarray) -> float:
    """Largest |ρ| of *matrix* over its rows with a positive finite variance."""
    diagonal = np.diag(matrix)
    usable = np.isfinite(diagonal) & (diagonal > 0.0)
    if usable.sum() < 2:
        return 0.0
    sub = matrix[np.ix_(usable, usable)]
    sigma = np.sqrt(np.diag(sub))
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.abs(sub / np.outer(sigma, sigma))
    np.fill_diagonal(correlation, 0.0)
    correlation = correlation[np.isfinite(correlation)]
    return float(correlation.max()) if correlation.size else 0.0


def _check_correlation_bound(matrix: np.ndarray,
                             stated: Optional[np.ndarray] = None) -> Optional[Finding]:
    diagonal = np.diag(matrix)
    usable = np.isfinite(diagonal) & (diagonal > 0.0)
    if usable.sum() < 2:
        return None
    sub = matrix[np.ix_(usable, usable)]
    sigma = np.sqrt(np.diag(sub))
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = sub / np.outer(sigma, sigma)
    finite = np.isfinite(correlation)
    excess = np.abs(correlation) - 1.0
    bad = finite & (excess > 1e-10)
    count = int(bad.sum())
    if not count:
        return None
    worst = float(np.max(np.abs(correlation[bad])))
    # ENDF writes six significant figures, so a correlation the evaluator
    # stated as exactly 1 comes back as 1 + O(1e-6) and the 2x2 minor is
    # negative by round-off. That is the definiteness check's business (it
    # will find the tiny negative eigenvalue and recommend clip), not a reason
    # to refuse the draw. Measured on U-235 JEFF-4.0 MF33: six correlations at
    # 1.0000002, nothing else wrong with the matrix.
    # A matrix sampled in log space is log1p(Σ), and log1p is concave: a pair
    # the file states fully correlated with different σ comes out with
    # log1p(σ_i σ_j) > sqrt(log1p σ_i² · log1p σ_j²), i.e. |ρ| > 1. No
    # lognormal reproduces such a pair exactly, but the file is not at fault,
    # so this is not a refusal: the definiteness check finds the negative
    # eigenvalue it implies and recommends clip, whose projection restores
    # |ρ| <= 1 and only raises variances. *stated* is Σ as the file gives it.
    if stated is not None and _worst_correlation(np.asarray(stated, dtype=float)) - 1.0 <= CORRELATION_ROUNDOFF:
        return Finding(
            check="correlation_bound",
            severity=NOTE,
            summary=(
                f"{count} correlation(s) of the log-space matrix above 1, worst "
                f"|ρ| = {worst:.4f}, from the log1p transform of correlations the "
                f"file states within [-1, 1]; left to the definiteness check"
            ),
            evidence={"n_out_of_range": count, "max_abs_correlation": worst,
                      "roundoff": False, "log_transform": True},
        )
    if worst - 1.0 <= CORRELATION_ROUNDOFF:
        return Finding(
            check="correlation_bound",
            severity=NOTE,
            summary=(
                f"{count} correlation(s) above 1 by at most {worst - 1.0:.1e}: the "
                f"file's six-figure rounding, left to the definiteness check"
            ),
            evidence={"n_out_of_range": count, "max_abs_correlation": worst,
                      "roundoff": True},
        )
    return Finding(
        check="correlation_bound",
        severity=BLOCKS,
        summary=f"{count} off-diagonal correlation(s) outside [-1, 1], worst |ρ| = {worst:.4f}",
        evidence={"n_out_of_range": count, "max_abs_correlation": worst,
                  "roundoff": False},
    )


def _unmeasured(name: str, reason: str, note: str) -> Remedy:
    return Remedy(name=name, effect={"predicted": False, "reason": reason}, note=note)


def _spectrum(matrix: np.ndarray) -> Optional[np.ndarray]:
    """The eigenvalues, computed once for every check that wants them.

    Three checks here need the spectrum — definiteness, rank, and the auto
    resolution inside the first. Computing it per check costs three O(n³)
    decompositions, which is invisible at n = 122 and is the entire runtime of
    an inspection at n = 2781 (Th-232's resolved range). A pre-flight expensive
    enough that people skip it does not get run.

    Returns None when the matrix has non-finite entries: ``eigvalsh`` would
    raise, and ``_check_finite`` has already reported the real problem.
    """
    if not np.isfinite(matrix).all():
        return None
    spectrum = np.linalg.eigvalsh(matrix)
    return spectrum if spectrum.size else None


def negative_mass_by_family(
    matrix: np.ndarray,
    families: Sequence[Hashable],
    *,
    tolerance: float = 0.0,
) -> List[Dict[str, Any]]:
    """Which pairs of families carry the negative modes, and how much each.

    For every eigenvector ``v`` with eigenvalue below ``-tolerance``, the
    quadratic form ``vᵀCv = λ`` splits exactly over family pairs as
    ``Σ_ab v_aᵀ C_ab v_b``, where ``v_a`` is ``v`` restricted to family ``a``.
    Summed over the negative modes, the ``(a, b)`` term is the *negative mass*
    that pair contributes, and its share of the total says where the
    indefiniteness lives: "91 % of it is in MT4×MT16" is a statement about
    the evaluation that a human can act on -- by leaving MT16 out of the
    request, or by fixing the file -- and a projection cannot make.

    It only scores; it removes nothing.

    Parameters
    ----------
    matrix : np.ndarray
        Square matrix, symmetrised as ``(C + Cᵀ) / 2`` before the decomposition.
    families : sequence of Hashable
        One label per row of *matrix*.
    tolerance : float
        Eigenvalues below ``-abs(tolerance)`` count as negative modes.

    Returns
    -------
    list of dict
        One dict per pair of families (each unordered pair once, a family with
        itself included), sorted by decreasing ``share``: ``pair`` (the two labels
        as text), ``mass`` (the negative mass the pair contributes) and ``share``
        (``mass`` over the total negative mass, so the shares sum to one and a pair
        that reduces the negativity has a negative share). Empty when there is no
        negative mode.

    Raises
    ------
    ValueError
        If *families* does not have one label per row.
    """
    matrix = np.asarray(matrix, dtype=float)
    labels = np.asarray(list(families), dtype=object)
    if labels.shape[0] != matrix.shape[0]:
        raise ValueError(
            f"families has {labels.shape[0]} labels for a {matrix.shape[0]}-row block"
        )
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    negative = np.flatnonzero(values < -abs(tolerance))
    if negative.size == 0:
        return []
    modes = vectors[:, negative]
    total = float(values[negative].sum())
    names = list(dict.fromkeys(labels.tolist()))
    masks = {name: (labels == name) for name in names}
    projected = {name: matrix @ (modes * masks[name][:, None]) for name in names}
    pairs: List[Dict[str, Any]] = []
    for i, a in enumerate(names):
        left = modes * masks[a][:, None]
        for b in names[i:]:
            mass = float(np.einsum("ik,ik->", left, projected[b]))
            if a != b:
                mass *= 2.0  # the (a, b) and (b, a) terms of the symmetric split
            pairs.append({
                "pair": [str(a), str(b)],
                "mass": mass,
                "share": (mass / total) if total != 0.0 else 0.0,
            })
    pairs.sort(key=lambda p: p["share"], reverse=True)
    return pairs


def _check_definiteness(
    matrix: np.ndarray,
    *,
    spectrum: Optional[np.ndarray],
    predict: bool,
    candidates: Sequence[str],
    inert_floor: float,
    families: Optional[Sequence[Hashable]] = None,
) -> Optional[Finding]:
    if spectrum is None:
        return None
    largest = float(spectrum.max())
    smallest = float(spectrum.min())
    if largest <= 0.0 and float(np.max(np.abs(matrix))) <= inert_floor:
        # JEFF-4.0 Pu-242 states its [20, 200] MeV band as a 1x1 zero.
        # A block that states no uncertainty is drawn as no perturbation --
        # the inert-row mask pins every row -- not refused.
        return Finding(
            check="definiteness",
            severity=NOTE,
            summary="no positive eigenvalue — the block states no variance "
                    "anywhere and draws no perturbation",
            evidence={"max_eigenvalue": largest},
        )
    if largest <= 0.0:
        return Finding(
            check="definiteness",
            severity=BLOCKS,
            summary="no positive eigenvalue — the block states no variance anywhere",
            evidence={"max_eigenvalue": largest},
        )
    order = matrix.shape[0]
    ratio = -smallest / largest
    if ratio <= order * ROUNDOFF_RATIO:
        return None

    # Where the negativity lives, when the caller said which rows belong
    # together. One more eigendecomposition, so it is gated like the remedy
    # predictions: past PREDICT_MAX_ORDER the finding is still raised and the
    # attribution is simply absent.
    attribution: List[Dict[str, Any]] = []
    located = ""
    if families is not None and predict:
        attribution = negative_mass_by_family(
            matrix, families, tolerance=order * ROUNDOFF_RATIO * largest,
        )
        if attribution:
            top = attribution[0]
            where = (top["pair"][0] if top["pair"][0] == top["pair"][1]
                     else f"{top['pair'][0]} × {top['pair'][1]}")
            located = f"; {top['share']:.0%} of the negative mass sits in {where}"

    if not predict:
        remedies = [
            _unmeasured(
                name,
                f"order {order} exceeds PREDICT_MAX_ORDER ({PREDICT_MAX_ORDER})",
                "",
            )
            for name in candidates
        ]
        skipped = "; remedies not measured at this order"
    else:
        skipped = ""
        # Higham alone is O(iterations x n^3), so it gets its own ceiling
        # rather than being dropped from the whole prediction at n = 251.
        affordable = [
            name for name in candidates
            if name != "higham" or order <= PREDICT_HIGHAM_MAX_ORDER
        ]
        remedies = list(predict_psd_repairs(
            matrix, candidates=affordable, inert_floor=inert_floor,
        ))
        remedies += [
            _unmeasured(
                name,
                f"order {order} exceeds PREDICT_HIGHAM_MAX_ORDER "
                f"({PREDICT_HIGHAM_MAX_ORDER}); measure it deliberately with "
                "predict_psd_repairs(matrix, candidates=('higham',))",
                "",
            )
            for name in candidates if name not in affordable
        ]

    would_auto = "clip" if ratio < _PSD_AUTO_THRESHOLD else "higham"
    return Finding(
        check="definiteness",
        severity=DISTORTS,
        summary=(
            f"not PSD: λ_min/λ_max = -{ratio:.3e}" + skipped + located
        ),
        evidence={
            "min_eigenvalue": smallest,
            "max_eigenvalue": largest,
            "negativity_ratio": ratio,
            "n_negative": int((spectrum < 0.0).sum()),
            "auto_would_choose": would_auto,
            "negative_mass_by_family": attribution[:16],
        },
        remedies=tuple(remedies),
    )


def _check_rank(
    matrix: np.ndarray, *, spectrum: Optional[np.ndarray], null_tol: float
) -> Optional[Finding]:
    if spectrum is None:
        return None
    largest = float(spectrum.max())
    if largest <= 0.0:
        return None
    n = matrix.shape[0]
    rank = int((spectrum > null_tol * largest).sum())
    if rank == n:
        return None
    return Finding(
        check="rank",
        severity=NOTE,
        summary=f"rank {rank} of {n} — {n - rank} null direction(s) at tol {null_tol:.0e}",
        evidence={"rank": rank, "order": n, "null_fraction": (n - rank) / n},
    )


def inert_row_mask(
    matrix: np.ndarray, *, floor: float = INERT_VARIANCE_FLOOR
) -> np.ndarray:
    """Boolean mask of the rows whose variance the evaluation does not state.

    ``True`` where the diagonal is non-finite or below *floor* in magnitude —
    a reaction below threshold, or a bin the processing code never computed.
    The ``inert_rows`` finding, the ``mask_inert`` remedy and the draw itself
    share this test.

    Parameters
    ----------
    matrix : np.ndarray
        Square matrix.
    floor : float
        Smallest absolute variance that counts as stated.

    Returns
    -------
    np.ndarray
        Boolean array with one entry per row.
    """
    diagonal = np.diag(matrix)
    return ~(np.isfinite(diagonal) & (np.abs(diagonal) >= floor))


def _check_inert_rows(matrix: np.ndarray, *, floor: float) -> Optional[Finding]:
    inert = inert_row_mask(matrix, floor=floor)
    count = int(inert.sum())
    if not count:
        return None
    # A wholly inert block is a note too: the evaluation states no
    # uncertainty there, and the draw honours that by perturbing nothing.
    summary = f"{count}/{matrix.shape[0]} row(s) state no variance (σ² < {floor:.0e})"
    if count == matrix.shape[0]:
        summary += " — the whole block is inert and draws no perturbation"
    return Finding(
        check="inert_rows",
        severity=NOTE,
        summary=summary,
        evidence={"n_inert": count, "indices": np.flatnonzero(inert).tolist()[:64], "floor": floor},
        remedies=(
            Remedy(
                name="mask_inert",
                parameters={"floor": floor},
                note=(
                    "drop the rows before decomposing and pin them to no perturbation. "
                    "generate_samples does this unconditionally; it is wrong wherever a "
                    "sum rule couples the dropped rows to the kept ones, because the "
                    "identity holds on the full vector and not on the retained subspace"
                ),
            ),
        ),
    )


def _check_variance_outliers(
    matrix: np.ndarray,
    *,
    families: Optional[Sequence[Hashable]],
    factor: float,
    min_family_size: int,
) -> Optional[Finding]:
    diagonal = np.diag(matrix)
    usable = np.isfinite(diagonal) & (diagonal > 0.0)
    if usable.sum() < min_family_size:
        return None

    labels = (
        np.asarray(["*"] * matrix.shape[0], dtype=object)
        if families is None
        else np.asarray(list(families), dtype=object)
    )
    if labels.shape[0] != matrix.shape[0]:
        raise ValueError(
            f"families has {labels.shape[0]} labels for a {matrix.shape[0]}-row block"
        )

    flagged: List[int] = []
    detail: List[Dict[str, Any]] = []
    for label in dict.fromkeys(labels.tolist()):
        member = (labels == label) & usable
        if int(member.sum()) < min_family_size:
            continue
        values = diagonal[member]
        median = float(np.median(values))
        if median <= 0.0:
            continue
        over = np.flatnonzero(member & (diagonal > factor * median))
        for index in over.tolist():
            flagged.append(index)
            detail.append({
                "index": index,
                "family": label,
                "variance": float(diagonal[index]),
                "family_median": median,
                "ratio": float(diagonal[index] / median),
            })

    if not flagged:
        return None
    worst = max(d["ratio"] for d in detail)
    return Finding(
        check="variance_outliers",
        severity=DISTORTS,
        summary=(
            f"{len(flagged)} variance(s) above {factor:g}x their family median, "
            f"worst {worst:.2e}x"
        ),
        evidence={"n_flagged": len(flagged), "detail": detail[:64], "factor": factor},
        remedies=(
            Remedy(
                name="rescale_to_family_median",
                parameters={"indices": flagged, "targets": [d["family_median"] for d in detail]},
                note=(
                    "one-sided congruence to the median — preserves correlations and PSD. "
                    "rescale_threshold_bins_congruence takes exactly these two lists"
                ),
            ),
            Remedy(
                name="cap",
                note=(
                    "one global ceiling on every variance, via the same congruence. "
                    "Coarser, and it is what runs today as max_relative_std"
                ),
            ),
        ),
    )


def _check_sum_rule(matrix: np.ndarray, *, tol: float) -> Optional[Finding]:
    if not np.isfinite(matrix).all():
        return None
    residual = _sum_rule_residual(matrix)
    if residual > tol:
        return None
    return Finding(
        check="sum_rule",
        severity=NOTE,
        summary=f"C·1 ≈ 0 to {residual:.1e} — this block covaries a normalised quantity",
        evidence={"residual": residual, "tol": tol},
        remedies=(
            Remedy(
                name="preserve",
                note=(
                    "constrains the PSD choice rather than offering one: the all-ones "
                    "vector is a null direction, so clip (which fixes eigenvectors) keeps "
                    "the identity and clip_rescale (a congruence, which maps 1 to D·1) "
                    "does not. Measured at ~500x degradation on the Cf-252 MF35 bands"
                ),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def inspect_matrix(
    matrix,
    *,
    key: Hashable = 0,
    families: Optional[Sequence[Hashable]] = None,
    square_form: bool = True,
    null_tol: float = DEFAULT_NULL_TOL,
    inert_floor: float = INERT_VARIANCE_FLOOR,
    outlier_factor: float = OUTLIER_FACTOR,
    min_family_size: int = 4,
    sum_rule_tol: float = SUM_RULE_TOL,
    psd_candidates: Sequence[str] = DEFAULT_PSD_CANDIDATES,
    predict: bool = True,
    predict_max_order: int = PREDICT_MAX_ORDER,
    stated=None,
    bound_log: bool = True,
) -> BlockReport:
    """Run every check against one covariance matrix.

    Each check gives a :class:`Finding` of one severity. ``"blocks"`` means a
    draw would fail or sample nothing meaningful (the block is not samplable);
    ``"distorts"`` means a draw runs but does not reproduce the stated covariance
    (the block is not faithful); ``"note"`` implies no action. The checks, in the
    order they run:

    - ``log_domain`` (distorts): with *stated*, entries of -1 or below, which have no
      logarithm. The checks below then run with the lowest value the two variances allow
      there, as ``bounded_log`` sets it. An entry whose stated correlation is below -1 by
      more than ``CORRELATION_ROUNDOFF`` is left to ``finiteness``.
    - ``finiteness`` (blocks): any NaN or infinity.
    - ``negative_variance`` (blocks): a finite diagonal entry below 0. No remedy.
    - ``symmetry``: ``max|C - Cᵀ| / max|C|`` above 1e-12. Distorts below 1e-6,
      blocks from 1e-6 on. Skipped if the matrix is not finite.
    - ``correlation_bound``: ``|ρ| > 1`` by more than 1e-10, over the rows with a
      positive finite variance. A note when the excess is at most
      ``CORRELATION_ROUNDOFF`` (1e-4), or when *stated* shows the excess comes
      only from the log transform; otherwise blocks.
    - ``definiteness``: the negativity ratio ``-λ_min / λ_max`` above
      ``order * ROUNDOFF_RATIO`` (the machine epsilon of float64) distorts, and
      the finding records which repair ``psd_method="auto"`` would pick (``clip``
      below 1e-2, else ``higham``). A matrix with no positive eigenvalue is a
      note if every entry is at most *inert_floor* in magnitude, else blocks.
      Skipped if the matrix is not finite.
    - ``variance_outliers`` (distorts): within a family with at least
      *min_family_size* rows of positive finite variance, a variance above
      *outlier_factor* times the family median.
    - ``inert_rows`` (note): diagonal non-finite or below *inert_floor* in
      magnitude (see :func:`inert_row_mask`).
    - ``rank`` (note): fewer than ``order`` eigenvalues above *null_tol* times the
      largest. Skipped if the matrix is not finite.
    - ``sum_rule`` (note): ``max|Σ_j C_ij| / max|C|`` at most *sum_rule_tol*, which
      marks a covariance of a normalised quantity. Skipped if the matrix is not
      finite.

    Parameters
    ----------
    matrix :
        Square, in whatever space the caller intends to sample in. Checks that
        depend on the space — the outlier factor most of all — are calibrated
        for a *relative* covariance, which is what every pipeline here hands to
        a sampler.
    key : Hashable
        Key recorded in the report.
    families :
        One label per row saying which rows are comparable. Outlier detection
        takes medians within a family, so passing ``(zaid, mt)`` per row asks
        "large for its own reaction" and passing nothing asks "large for this
        block", which on a multi-reaction block is the wrong question.
    square_form :
        Whether the rows and the columns index the *same* quantities. False for
        a cross block — MF34's L=1 against L=2, or an MF33 MT2-against-MT102
        block — where the matrix is an off-diagonal partition of a larger
        covariance. Almost every check assumes square form, because on a cross
        block the diagonal is not a variance, asymmetry is expected and the
        spectrum means nothing; passing False runs only the checks that still
        apply and says why the rest were skipped.
    null_tol : float
        An eigenvalue at or below ``null_tol`` times the largest is a null
        direction (``rank`` check).
    inert_floor : float
        Absolute variance below which a row is inert, and the relative split of
        the effect measurements (see :class:`Remedy`).
    outlier_factor : float
        Multiple of the family median above which a variance is an outlier.
    min_family_size : int
        Smallest number of usable rows for a family to be judged.
    sum_rule_tol : float
        Threshold of the ``sum_rule`` check.
    psd_candidates :
        Which PSD repairs to measure. See :data:`DEFAULT_PSD_CANDIDATES`.
    predict :
        Whether to run those repairs at all. Turning it off makes the
        inspection cheap and leaves the definiteness finding with unmeasured
        options; blocks over ``predict_max_order`` turn it off themselves.
        ``"higham"`` is measured only up to :data:`PREDICT_HIGHAM_MAX_ORDER` rows.
    predict_max_order : int
        Largest order for which the repairs are measured.
    stated :
        When *matrix* is ``log1p(Σ)`` of a relative covariance to be drawn in
        log space, Σ as the file states it. A correlation above 1 that only
        the log transform produces (the file's are within [-1, 1]) is then a
        note left to the definiteness check, not a refusal.
    bound_log : bool
        False leaves every entry with no logarithm to ``finiteness``.

    Returns
    -------
    BlockReport
        Findings ordered by severity, then by the order the checks run in.

    Raises
    ------
    ValueError
        If *matrix* is not 2-D, or if it is not square while *square_form* is
        True. Also if *families* does not have one label per row, but only when
        it is read: with *square_form* False it never is, and otherwise the
        outlier check reads it when at least *min_family_size* rows have a
        positive finite variance, and the definiteness check when it finds a
        negative eigenvalue and *predict* is on for this order.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got shape {matrix.shape}")
    if square_form and matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"expected a square matrix, got shape {matrix.shape} — a rectangular "
            "block is a cross covariance, so pass square_form=False"
        )

    if not square_form:
        candidates = [
            _check_finite(matrix),
            Finding(
                check="cross_block",
                severity=NOTE,
                summary=(
                    "rows and columns index different quantities — not a covariance "
                    "in its own right and never samplable alone"
                ),
                evidence={"shape": tuple(int(s) for s in matrix.shape)},
                remedies=(
                    Remedy(
                        name="assemble",
                        note=(
                            "it conditions only inside the joint matrix its row and "
                            "column blocks belong to. Every check but finiteness is "
                            "skipped here because there is nothing for them to mean: "
                            "the diagonal is not a variance and the spectrum is not "
                            "a spectrum of anything"
                        ),
                    ),
                ),
            ),
        ]
        findings = [f for f in candidates if f is not None]
        findings.sort(key=lambda f: _SEVERITY_ORDER[f.severity])
        return BlockReport(key=key, order=int(matrix.shape[0]), findings=tuple(findings))

    do_predict = predict and matrix.shape[0] <= predict_max_order
    below = None
    if stated is not None and bound_log:
        matrix, below = _bound_log_domain(matrix, stated)
    spectrum = _spectrum(matrix)
    candidates = [
        below,
        _check_finite(matrix),
        _check_negative_variance(matrix),
        _check_symmetry(matrix),
        _check_correlation_bound(matrix, stated),
        _check_definiteness(
            matrix, spectrum=spectrum, predict=do_predict,
            candidates=psd_candidates, inert_floor=inert_floor,
            families=families,
        ),
        _check_variance_outliers(
            matrix, families=families, factor=outlier_factor,
            min_family_size=min_family_size,
        ),
        _check_inert_rows(matrix, floor=inert_floor),
        _check_rank(matrix, spectrum=spectrum, null_tol=null_tol),
        _check_sum_rule(matrix, tol=sum_rule_tol),
    ]
    findings = [f for f in candidates if f is not None]
    findings.sort(key=lambda f: _SEVERITY_ORDER[f.severity])
    return BlockReport(key=key, order=int(matrix.shape[0]), findings=tuple(findings))


def _per_block(value, key, default=None):
    """Resolve a per-block argument that may be one value or a key->value map."""
    if value is None:
        return default
    if hasattr(value, "get") and not isinstance(value, (str, bytes)):
        resolved = value.get(key)
        return default if resolved is None else resolved
    return value


def inspect_blocks(blocks, *, families=None, square_form=None, stated=None,
                   bound_log=None, **kwargs) -> ConditioningReport:
    """Run :func:`inspect_matrix` over a set of blocks.

    Usage::

        report = inspect_blocks(blocks)
        print(report)                       # decide, in front of a human
        if not report.samplable:
            raise SystemExit(report.summary())

    Parameters
    ----------
    blocks : mapping, sequence of (key, matrix), or sequence of matrices
        The blocks, as in :func:`as_blocks`.
    families : sequence or mapping, optional
        Labels per row (see :func:`inspect_matrix`): one sequence applied to every
        block, or a mapping from block key to that block's labels.
    square_form : bool or mapping, optional
        One value for every block, or a mapping from block key to that block's
        value. None means True for every block.
    stated : mapping, optional
        Block key to the stated covariance of a block drawn in log space (see
        :func:`inspect_matrix`). A block without an entry gets None.
    bound_log : bool or mapping, optional
        As in :func:`inspect_matrix`, one value or one per block key. None means True.
    **kwargs
        The remaining keywords of :func:`inspect_matrix`, applied to every block.

    Returns
    -------
    ConditioningReport
        One :class:`BlockReport` per block, in the order of *blocks*.
    """
    reports = [
        inspect_matrix(
            matrix,
            key=key,
            families=_per_block(families, key),
            square_form=_per_block(square_form, key, default=True),
            stated=None if stated is None else stated.get(key),
            bound_log=_per_block(bound_log, key, default=True),
            **kwargs,
        )
        for key, matrix in as_blocks(blocks)
    ]
    return ConditioningReport(blocks=tuple(reports))


# ---------------------------------------------------------------------------
# Stage 3 — apply
# ---------------------------------------------------------------------------

#: The remedies :func:`apply_plan` can carry out, and what each delegates to.
#:
#: ``preserve`` is absent on purpose. It is what the ``sum_rule`` finding
#: offers, and it is a *constraint on the other choices* — "whatever you pick,
#: it must not move C·1" — not an operation. A plan naming it is a plan whose
#: author read a constraint as an instruction, so it is refused by name rather
#: than silently doing nothing.
APPLIABLE_REMEDIES = (
    "none", "clip", "clip_rescale", "higham", "cap",
    "rescale_to_family_median", "mask_inert",
    "zero_regions", "zero_rows", "bounded_log", "restore_sum_rule",
)

_ENTRY_REPAIRS = {
    "zero_regions": (zero_regions, {"regions"}),
    "zero_rows": (zero_rows, {"rows"}),
    "bounded_log": (bounded_log, set()),
    "restore_sum_rule": (restore_sum_rule, {"probabilities"}),
}


def _entry_steps_first(plan: ConditioningPlan) -> ConditioningPlan:
    """The steps of *plan* that act on entries and come before any other in their block."""
    steps, closed = [], set()
    for step in plan.steps:
        key = block_key_text(step.key)
        if step.remedy in _ENTRY_REPAIRS or step.remedy in ("none", "mask_inert"):
            if key not in closed:
                steps.append(step)
        else:
            closed.add(key)
    return ConditioningPlan(steps=tuple(steps))


def _apply_step(matrix: np.ndarray, step: PlanStep, *, verbose: bool, logger):
    """One step. Returns ``(matrix, info)``; the arithmetic is not new here."""
    parameters = dict(step.parameters)
    remedy = step.remedy

    if remedy == "none":
        return matrix, {}

    if remedy in _ENTRY_REPAIRS:
        repair, takes = _ENTRY_REPAIRS[remedy]
        if set(parameters) != takes:
            raise ValueError(f"{remedy} takes {sorted(takes) or 'no parameters'}; "
                             f"got {sorted(parameters)}")
        repaired, info = repair(matrix, **parameters)
        return (matrix if np.array_equal(repaired, matrix) else repaired), info

    if remedy == "clip":
        # Exactly `svd_decomposition`'s clip: floor 0.0, no fold-up to
        # symmetry, and an already-PSD matrix passes through untouched. That
        # last one is what makes conditioning-then-`psd_method="none"`
        # bit-identical to `psd_method="clip"` rather than merely equal.
        return clip_projection(
            matrix, floor=0.0, symmetrise=False, passthrough_when_clean=True,
            verbose=verbose, logger=logger, label="plan clip",
        )

    if remedy == "clip_rescale":
        return clip_and_rescale(matrix, verbose=verbose, logger=logger, **parameters)

    if remedy == "higham":
        parameters.setdefault("preserve_diagonal", True)
        return nearest_psd_higham(matrix, verbose=verbose, logger=logger, **parameters)

    if remedy == "cap":
        if "max_variance" not in parameters:
            raise ValueError(
                f"step {step} needs a max_variance parameter — a cap with no "
                "ceiling is not a repair"
            )
        return cap_variance_congruence(
            matrix, parameters.pop("max_variance"),
            verbose=verbose, logger=logger, **parameters,
        )

    if remedy == "rescale_to_family_median":
        missing = {"indices", "targets"} - set(parameters)
        if missing:
            raise ValueError(
                f"step {step} needs {sorted(missing)}; the `variance_outliers` "
                "finding carries both on its remedy"
            )
        indices = parameters.pop("indices")
        targets = parameters.pop("targets")
        return rescale_threshold_bins_congruence(
            matrix, indices, targets, verbose=verbose, logger=logger, **parameters,
        )

    if remedy == "mask_inert":
        # **Equivalent in effect to what `generate_samples` does, and not
        # bit-identical to it.** That path drops the inert rows and decomposes
        # the (n-k) submatrix; this one zeroes them and decomposes the full n,
        # which leaves the same retained subspace but hands LAPACK a different
        # matrix, so the last bits of the eigenvectors move. Zeroing is the
        # form that belongs in a plan: a block's key indexes its rows, and a
        # step that changed the block's order would invalidate every other
        # step's indices and the parameter mapping the appliers read.
        floor = float(parameters.pop("floor", INERT_VARIANCE_FLOOR))
        if parameters:
            raise ValueError(f"mask_inert takes only `floor`; got {sorted(parameters)}")
        # The same absolute test `_check_inert_rows` makes, so the finding and
        # the repair cannot disagree about which rows are inert.
        inert = inert_row_mask(matrix, floor=floor)
        masked = matrix.copy()
        masked[inert, :] = 0.0
        masked[:, inert] = 0.0
        return masked, {"n_masked": int(inert.sum()), "floor": floor}

    if remedy == "preserve":
        raise ValueError(
            "`preserve` is a constraint the sum_rule finding places on the PSD "
            "choice, not an operation — it says clip is admissible and a "
            "congruence is not. Put that choice in the plan instead"
        )

    raise ValueError(
        f"unknown remedy {step.remedy!r}; {sorted(APPLIABLE_REMEDIES)} are appliable"
    )


def apply_plan(
    blocks,
    plan: ConditioningPlan,
    *,
    verbose: bool = False,
    logger=None,
) -> Tuple[List[Tuple[Hashable, np.ndarray]], Tuple[Dict[str, Any], ...]]:
    """Carry out *plan* on *blocks*, and say what was carried out.

    Each repair calls the function of :mod:`kika.cov.decomposition` that the
    sampling pipelines use, with the parameters of the step. The ``"clip"`` step
    is the clip of ``svd_decomposition``: floor 0, no symmetrisation, and a matrix
    with no negative eigenvalue is returned untouched. ``"mask_inert"`` zeroes the
    rows and columns found by :func:`inert_row_mask` and keeps the order of the
    block. The repairs of :mod:`kika.cov.entry_repairs` change only the entries
    their parameters name.

    Parameters
    ----------
    blocks : mapping, sequence of (key, matrix), or sequence of matrices
        The blocks, as in :func:`as_blocks`.
    plan : ConditioningPlan
        The steps. Blocks are matched to steps by the text of
        :func:`block_key_text`.
    verbose : bool
        Passed to the repair functions.
    logger : logging.Logger, optional
        Passed to the repair functions.

    Returns
    -------
    tuple of (list, tuple of dict)
        The blocks as ``(key, matrix)`` pairs, in the order they went in, repaired
        or not (the block index sets the seed offset downstream), and one record
        per step run. A record has ``block``, ``remedy``, ``parameters``,
        ``reason``, ``n`` (order), ``changed`` (whether the matrix is a new
        object), ``stated_diagonal_max_relative_change``, ``n_rows_removed``
        (rows a mask set to zero, which the previous figure leaves out),
        ``frobenius_relative_change`` (over the entries that were finite),
        ``seconds`` and ``applier_info`` (the
        repair's own info dict). The spectrum is not measured here; run
        :func:`inspect_blocks` on the result for that.

    Raises
    ------
    ValueError
        If a step names a block that is not in *blocks* (nothing is applied), if
        a remedy is unknown or is ``"preserve"`` (a constraint, not an
        operation), or if a step lacks a parameter it needs: ``max_variance``
        for ``"cap"``, ``indices`` and ``targets`` for
        ``"rescale_to_family_median"``; ``"mask_inert"`` takes only ``floor``, and
        the entry repairs exactly their own arguments.
    """
    normalised = as_blocks(blocks)
    present = {block_key_text(key) for key, _ in normalised}
    unmatched = [
        step for step in plan.steps if block_key_text(step.key) not in present
    ]
    if unmatched:
        raise ValueError(
            "the plan names block(s) that are not in this set: "
            + ", ".join(sorted({block_key_text(s.key) for s in unmatched}))
            + f"; blocks present: {sorted(present)}"
        )

    conditioned: List[Tuple[Hashable, np.ndarray]] = []
    applied: List[Dict[str, Any]] = []

    for key, matrix in normalised:
        current = matrix
        for step in plan.steps_for(key):
            start = time.perf_counter()
            repaired, info = _apply_step(current, step, verbose=verbose, logger=logger)
            seconds = time.perf_counter() - start

            diagonal_before, diagonal_after = np.diag(current), np.diag(repaired)
            # Relative split, as in `_effect` (see there why it is not
            # `inert_row_mask`).
            largest = float(np.max(np.abs(diagonal_before))) if diagonal_before.size else 0.0
            stated = (
                np.abs(diagonal_before) >= INERT_VARIANCE_FLOOR * largest
                if largest > 0 else np.zeros_like(diagonal_before, bool)
            )
            removed = np.zeros_like(stated)
            if step.remedy in ("zero_rows", "mask_inert"):
                removed = stated & (diagonal_after == 0.0)
                stated = stated & ~removed
            moved = (
                float(np.max(np.abs(
                    (diagonal_after[stated] - diagonal_before[stated])
                    / diagonal_before[stated]
                ))) if np.any(stated) else 0.0
            )
            before, after = current, repaired
            if not np.isfinite(before).all():
                finite = np.isfinite(before)
                before, after = before[finite], after[finite]
            norm = float(np.linalg.norm(before))
            applied.append({
                "block": block_key_text(key),
                "remedy": step.remedy,
                "parameters": _jsonable(step.parameters),
                "reason": step.reason,
                "n": int(current.shape[0]),
                "changed": bool(repaired is not current),
                "stated_diagonal_max_relative_change": moved,
                "n_rows_removed": int(removed.sum()),
                "frobenius_relative_change": (
                    float(np.linalg.norm(after - before) / norm) if norm > 0 else 0.0
                ),
                "seconds": seconds,
                "applier_info": _jsonable(info),
            })
            current = repaired
        conditioned.append((key, current))

    return conditioned, tuple(applied)
