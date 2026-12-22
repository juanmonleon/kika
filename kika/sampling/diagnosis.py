"""Why a covariance to be sampled is broken, what would correct it, and at what cost.

The pre-flight (:mod:`kika.cov.conditioning`) says that a matrix is not positive
semi-definite or states a correlation above 1. :func:`diagnose` looks for the cause,
because the right correction depends on it: a triangle stored where a full block was
needed, cross terms scaled with the wrong variances and rounded digits leave the same
negative eigenvalue. Each :class:`Diagnosis` carries its evidence, how sure the cause is,
the correction as plan steps with row indices, and what the correction does to the stated
uncertainties. Nothing here changes a draw.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from kika.cov.conditioning import (APPLIABLE_REMEDIES, CORRELATION_ROUNDOFF, ROUNDOFF_RATIO,
                                   PlanStep, _apply_step, _jsonable, block_key_text)
from kika.cov.decomposition import _robust_eigh, clip_and_rescale, clip_projection
from kika.cov.entry_repairs import (bounded_log, restore_sum_rule, row_ranges, zero_regions,
                                    zero_rows)
from kika.cov.impact import Impact, measure_impact
from kika.sampling.mean_values import MeanValues

__all__ = ["Correction", "Diagnosis", "DiagnosisReport", "apply_steps",
           "band_probabilities", "block_findings", "diagnose", "resolved_upper_energy",
           "FAMILIES"]

#: The causes looked for, and what each one is.
FAMILIES = {
    "triangle_in_cross_block": "a cross-order block stored as a symmetric triangle",
    "covariance_without_variance": "rows with covariances and no variance",
    "cross_terms_in_resolved_range": "cross-reaction terms that do not match the variances "
                                     "in the resolved resonance range",
    "negligible_mean_value": "rows where the cross section or the Legendre coefficient is "
                             "almost zero",
    "broken_sum_rule": "a normalised spectrum whose covariance rows do not sum to zero",
    "rounding": "the rounding of the numbers written in the file",
    "below_log_domain": "a relative covariance of -1 or below",
    "log_transform": "a covariance that is valid as stated and not after ln(1 + C)",
    "unexplained": "no cause established",
}

#: Causes this version does not look for: they need the mean values, or a guess.
NOT_LOOKED_FOR = ("a single wrong entry",)

CONFIRMED = "confirmed"
CONSISTENT = "consistent"
NO_CAUSE = "no cause"

#: Row sums of a normalised spectrum's covariance above this are a defect (as in the file checks).
_SUM_RULE_DEFECT = 1e-2
#: Absolute standard deviations below these are negligible: ten times the root of the
#: product cut of the TASMAN code (1e-15, in mb for a cross section), whose covariance
#: estimator is not consistent there.
_NEGLIGIBLE_SD = {34: 10.0 * math.sqrt(1e-15), 33: 1e-3 * 10.0 * math.sqrt(1e-15)}
#: Masking a Legendre row is proposed if ``(2L + 1) sd(a_L)`` stays below this in the bin.
_MASKED_LEGENDRE = 1e-2
#: Masking that leaves a bad block bad must take away at least this share of its lowest
#: eigenvalue, or an impossible pair of bins; if not, the bins were not the trouble.
_LESS_BROKEN = 0.5
#: A correlation further than this above 1 is not the rounding of the file.
_RHO_DEFECT = 1e-3
_LISTED = 10

_ENTRY_REPAIRS = {
    "zero_regions": zero_regions, "zero_rows": zero_rows,
    "bounded_log": bounded_log, "restore_sum_rule": restore_sum_rule,
}


def apply_steps(matrix: np.ndarray, steps: Sequence[PlanStep]) -> np.ndarray:
    """The matrix after *steps*, in order.

    Takes the remedies of :data:`~kika.cov.conditioning.APPLIABLE_REMEDIES` and the
    functions of :mod:`kika.cov.entry_repairs`, which
    :func:`~kika.cov.conditioning.apply_plan` does not run yet.

    Parameters
    ----------
    matrix : np.ndarray
        The block in the space it is drawn in (``log1p(Σ)`` for a log-space draw).
    steps : sequence of PlanStep
        The steps of a :class:`Correction`.

    Returns
    -------
    np.ndarray
        The corrected matrix; *matrix* itself if there are no steps.
    """
    for step in steps:
        if step.remedy in _ENTRY_REPAIRS:
            matrix = _ENTRY_REPAIRS[step.remedy](matrix, **step.parameters)[0]
        else:
            matrix = _apply_step(matrix, step, verbose=False, logger=None)[0]
    return matrix


@dataclass(frozen=True)
class Correction:
    """One way to deal with a defect, and what it does.

    Attributes
    ----------
    label : str
        What it does, in words.
    steps : tuple of PlanStep
        The steps, in order, for the block in the space it is drawn in. Empty when the
        way out is to leave reactions out of the request.
    impact : Impact or None
        The change from the covariance the file states, counting the corrections of the
        diagnoses before this one in the same block. None if it was not measured.
    """

    label: str
    steps: Tuple[PlanStep, ...] = ()
    impact: Optional[Impact] = None

    @property
    def appliable(self) -> bool:
        """Whether :func:`~kika.cov.conditioning.apply_plan` can run every step."""
        return bool(self.steps) and all(s.remedy in APPLIABLE_REMEDIES for s in self.steps)

    def to_dict(self) -> Dict[str, Any]:
        """The correction as a JSON-ready dict."""
        return {"label": self.label, "steps": [s.to_dict() for s in self.steps],
                "impact": None if self.impact is None else self.impact.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Correction":
        """The correction of a dict made by :meth:`to_dict`.

        Parameters
        ----------
        data : mapping
            The dict.

        Returns
        -------
        Correction
            The correction, equal to the one written.
        """
        impact = data.get("impact")
        return cls(data["label"], tuple(PlanStep.from_dict(s) for s in data["steps"]),
                   None if impact is None else Impact.from_dict(impact))


@dataclass(frozen=True)
class Diagnosis:
    """One defect of one block: its cause, evidence and corrections.

    Attributes
    ----------
    block : str
        The block key as text (:func:`~kika.cov.conditioning.block_key_text`).
    family : str
        A key of :data:`FAMILIES`.
    confidence : str
        ``"confirmed"`` (the evidence admits no other cause), ``"consistent"`` (it fits,
        and others may too) or ``"no cause"``.
    summary : str
        One line with the numbers.
    evidence : dict
        The quantities behind the summary, JSON-ready.
    correction : Correction or None
        The correction that goes with the cause. None if there is none, or if another
        diagnosis of the block already includes it.
    alternatives : tuple of Correction
        Other ways out.
    """

    block: str
    family: str
    confidence: str
    summary: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    correction: Optional[Correction] = None
    alternatives: Tuple[Correction, ...] = ()

    def __str__(self) -> str:
        lines = [f"{self.block}: {self.family} ({self.confidence}): {self.summary}"]
        options = ([("correction", self.correction)] if self.correction else [])
        options += [("alternative", a) for a in self.alternatives]
        for kind, option in options:
            lines.append(f"    {kind}: {option.label}"
                         + (f" [{option.impact}]" if option.impact else ""))
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """The diagnosis as a JSON-ready dict."""
        return {"block": self.block, "family": self.family, "confidence": self.confidence,
                "summary": self.summary, "evidence": _jsonable(self.evidence),
                "correction": None if self.correction is None else self.correction.to_dict(),
                "alternatives": [a.to_dict() for a in self.alternatives]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Diagnosis":
        """The diagnosis of a dict made by :meth:`to_dict`.

        Parameters
        ----------
        data : mapping
            The dict.

        Returns
        -------
        Diagnosis
            The diagnosis, equal to the one written.
        """
        correction = data.get("correction")
        return cls(data["block"], data["family"], data["confidence"], data["summary"],
                   dict(data.get("evidence") or {}),
                   None if correction is None else Correction.from_dict(correction),
                   tuple(Correction.from_dict(a) for a in data.get("alternatives", ())))


@dataclass(frozen=True)
class DiagnosisReport:
    """The diagnoses of a set of blocks.

    Attributes
    ----------
    diagnoses : tuple of Diagnosis
        In block order and, within a block, in the order their corrections apply.
    not_checked : tuple of str
        The causes that could not be looked for, and why.
    """

    diagnoses: Tuple[Diagnosis, ...] = ()
    not_checked: Tuple[str, ...] = ()

    def of(self, key) -> Tuple[Diagnosis, ...]:
        """The diagnoses of one block.

        Parameters
        ----------
        key : tuple or str
            The key of the block, or its text as in ``Diagnosis.block``.

        Returns
        -------
        tuple of Diagnosis
            In the order they were found; empty if the block has none.
        """
        text = block_key_text(key)
        return tuple(d for d in self.diagnoses if d.block == text)

    def __str__(self) -> str:
        lines = [str(d) for d in self.diagnoses] or ["no defect found"]
        return "\n".join(lines + [f"not checked: {text}" for text in self.not_checked])

    def to_dict(self) -> Dict[str, Any]:
        """The report as a JSON-ready dict: ``version`` (1), ``diagnoses``, ``not_checked``."""
        return {"version": 1, "diagnoses": [d.to_dict() for d in self.diagnoses],
                "not_checked": list(self.not_checked)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DiagnosisReport":
        """The report of a dict made by :meth:`to_dict`.

        Parameters
        ----------
        data : mapping
            The dict.

        Returns
        -------
        DiagnosisReport
            The report, equal to the one written.

        Raises
        ------
        ValueError
            If ``data["version"]`` is not 1.
        """
        if data.get("version") != 1:
            raise ValueError(f"diagnosis version {data.get('version')!r} is not readable")
        return cls(tuple(Diagnosis.from_dict(d) for d in data["diagnoses"]),
                   tuple(data.get("not_checked", ())))

    def write(self, path) -> Path:
        """Write the report as JSON.

        Parameters
        ----------
        path : str or Path
            The file, replaced if it exists.

        Returns
        -------
        Path
            The path written.
        """
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
        return path

    @classmethod
    def read(cls, path) -> "DiagnosisReport":
        """Read a report.

        Parameters
        ----------
        path : str or Path
            A JSON file written by :meth:`write`.

        Returns
        -------
        DiagnosisReport
            The report, equal to the one written.
        """
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def block_findings(covariances, index) -> Optional[Tuple[Any, ...]]:
    """The findings of the file checks on the sections of a block index.

    Parameters
    ----------
    covariances : CovarianceSuite
        The decoded covariances.
    index : mapping
        The block index of ``assembleRequest``.

    Returns
    -------
    tuple of CovarianceFinding or None
        None if the file was never checked, as with a suite read from GNDS or decoded with
        ``checks=False``. An empty tuple means that it was checked and nothing was found.
    """
    from kika.sampling.section_checks import relevantFindings, sectionFindings

    found = sectionFindings(covariances)
    if not found and getattr(covariances, "covarianceChecks", None) is None:
        return None
    return tuple(relevantFindings(found, index))


def resolved_upper_energy(suite) -> Optional[float]:
    """Top of the resolved resonance range of an evaluation.

    Parameters
    ----------
    suite : ReactionSuite
        The evaluation as a model.

    Returns
    -------
    float or None
        The highest upper energy of its resolved ranges, in eV. None without one.
    """
    from kika.sampling.model_perturbation import _modelResonanceRanges

    tops = [high for lru, _low, high in _modelResonanceRanges(suite) if lru == 1]
    return max(tops) if tops else None


def band_probabilities(endf, index) -> Dict[Any, np.ndarray]:
    """The mean group probabilities of each fission-spectrum band in a block index.

    Parameters
    ----------
    endf : ENDF
        The evaluation, with MF5 read.
    index : mapping
        The block index of ``assembleRequest``.

    Returns
    -------
    dict
        Per MF35 component, the average over the incident energies MF5 tabulates in the
        band (its middle energy if there are none). A component whose MF5 section is not
        a single tabulated spectrum is left out.
    """
    from kika.endf.classes.mf5.partials import MF5PartialTabulated

    out: Dict[Any, np.ndarray] = {}
    mf5 = endf.files.get(5)
    for meta in index.values():
        for component, (low, high) in meta["domains"].items():
            section = mf5.mt.get(component.mt) if mf5 is not None else None
            parts = list(getattr(section, "partials", None) or ())
            if component.mf != 35 or len(parts) != 1 or not isinstance(
                    parts[0], MF5PartialTabulated):
                continue
            grid = meta["grids"][component]
            energies = np.asarray(parts[0].incident_energies, dtype=float)
            nodes = np.flatnonzero((energies >= low) & (energies <= high))
            tables = ([parts[0].group_integrals(int(k), grid) for k in nodes] if nodes.size
                      else [parts[0].group_integrals_at((low + high) / 2.0, grid)])
            out[component] = np.mean(np.asarray(tables, dtype=float), axis=0)
    return out


def _correlation(matrix: np.ndarray, rows: np.ndarray) -> np.ndarray:
    sub = matrix[np.ix_(rows, rows)]
    sd = np.sqrt(np.diag(sub))
    return (sub + sub.T) / 2.0 / np.outer(sd, sd)


def _rounding_bounds(stated: np.ndarray, log: Optional[np.ndarray] = None
                     ) -> Tuple[float, float, Optional[float]]:
    """How negative the file's rounding can make an eigenvalue of the correlation matrix.

    Returns ``(digits, lattice, q)``: the Frobenius norm of half a unit in the sixth figure
    of every entry, and the norm for correlations rounded to a lattice ``q`` (0 and None if
    they are not). In correlation units, because one very uncertain bin would make a bound
    in covariance units cover any defect of the others. With *log*, the rows drawn in log
    space, the errors go through ``ln(1 + C)`` first.

    In the lattice bound, bins that repeat their neighbour are one stated bin split by the
    union grid and count once, with a weight. The errors are then independent, and the norm
    is about twice the root of the largest row sum of their variances.
    """
    from kika.endf.checks.covariances import ENDF_DIGITS, RHO_QUANTUM_SLACK, _rho_quantum

    sd = np.sqrt(np.diag(stated))
    gain, drawn_sd = np.ones_like(stated), sd
    if log is not None:
        both = np.outer(log, log)
        gain = np.where(both, 1.0 / (1.0 + np.where(both, stated, 0.0)), 1.0)
        drawn_sd = np.where(log, np.sqrt(np.log1p(sd ** 2)), sd)
    gain = gain / np.outer(drawn_sd, drawn_sd)
    size = np.abs(stated)
    some = size > 0
    ulp = np.zeros_like(stated)
    ulp[some] = 0.5 * 10.0 ** (np.floor(np.log10(size[some])) - (ENDF_DIGITS - 1))
    digits = float(np.linalg.norm(ulp * gain))

    first = np.concatenate([[True], np.any(stated[1:] != stated[:-1], axis=1)])
    starts = np.flatnonzero(first)
    weight = np.diff(np.append(starts, sd.size)).astype(float)
    one = np.ix_(starts, starts)
    scale = np.outer(sd[starts], sd[starts])
    quantum = _rho_quantum(stated[one] / scale)
    if quantum is None:
        return digits, 0.0, None
    error = quantum / math.sqrt(12.0) * scale * gain[one]
    rows = weight * (error ** 2 @ weight)
    return digits, RHO_QUANTUM_SLACK * 2.0 * math.sqrt(float(rows.max())), quantum


class _Block:
    """One stated block with its corrections so far, and the maps between rows and bins."""

    def __init__(self, key, stated, meta, space, weights, reactions, means):
        from kika.sampling.model_perturbation import logRows

        self.key, self.text, self.meta = key, block_key_text(key), meta
        self.stated = np.asarray(stated, dtype=float)
        self.current = self.stated
        stride = int(meta["stride"])
        self.parts = [(c, slice(i * stride, i * stride + int(meta["widths"][c])))
                      for i, c in enumerate(meta["components"])]
        self.owner = np.repeat(np.arange(len(self.parts)), stride)
        spectra = np.repeat([c.mf == 35 for c in meta["components"]], stride)
        self.log = logRows(meta, space) & ~spectra
        self.weights = None
        if weights is not None:
            self.weights = np.zeros(self.stated.shape[0])
            for component, rows in self.parts:
                self.weights[rows] = np.asarray(weights[component], dtype=float)
        self.reactions = reactions
        size = self.stated.shape[0]
        self.lower, self.largest = np.full(size, np.nan), np.full(size, np.nan)
        self.negligible_sd, self.legendre = np.zeros(size), np.ones(size)
        for component, rows in self.parts:
            self.negligible_sd[rows] = _NEGLIGIBLE_SD.get(component.mf, 0.0)
            if component.mf == 34:
                self.legendre[rows] = 2 * int(component.index) + 1
            if component in means:
                self.lower[rows] = means[component].lower
                self.largest[rows] = means[component].largest

    def means_known(self, rows) -> bool:
        return bool(np.isfinite(self.largest[rows]).all())

    @property
    def is_spectrum(self) -> bool:
        return all(c.mf == 35 for c, _rows in self.parts)

    def place(self, row: int) -> str:
        from kika.sampling.model_perturbation import _rowPlace

        return _rowPlace(row, self.meta)

    def places(self, rows) -> List[str]:
        return [self.place(int(r)) for r in list(rows)[:_LISTED]]

    def rho(self) -> np.ndarray:
        d = np.diag(self.current)
        sd = np.sqrt(np.clip(d, 0.0, None))
        scale = np.outer(sd, sd)
        out = np.divide(self.current, scale, out=np.zeros_like(scale), where=scale > 0)
        np.fill_diagonal(out, 0.0)
        return out

    def drawn(self, matrix: np.ndarray) -> np.ndarray:
        if not self.log.any():
            return matrix
        both = np.outer(self.log, self.log)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(both, np.log1p(matrix), matrix)

    def undrawn(self, matrix: np.ndarray) -> np.ndarray:
        if not self.log.any():
            return matrix
        return np.where(np.outer(self.log, self.log), np.expm1(matrix), matrix)

    def step(self, remedy: str, reason: str, **parameters) -> PlanStep:
        return PlanStep(key=self.text, remedy=remedy, parameters=parameters, reason=reason)

    def impact(self, corrected: np.ndarray) -> Optional[Impact]:
        if not np.isfinite(self.stated).all():
            return None
        return measure_impact(
            self.stated, corrected, place=self.place, weights=self.weights,
            removed=(corrected == 0) | (self.current == 0),
            components={c.describe(): rows for c, rows in self.parts},
            sums=self._derived_sums(corrected))

    def moved_reactions(self, corrected: np.ndarray) -> List[int]:
        moved = np.any(corrected != self.stated, axis=1)
        return sorted({c.mt for c, rows in self.parts if c.mf == 33 and moved[rows].any()})

    def derived(self, corrected: np.ndarray) -> Dict[int, List[int]]:
        """The sums over a reaction that moves, and the block's reactions in each."""
        from kika._constants import MF3_SUM_ORDER, mf3SumComponents

        present = {c.mt for c, _rows in self.parts if c.mf == 33}
        moved = set(self.moved_reactions(corrected))
        out = {}
        for total in MF3_SUM_ORDER:
            if self.reactions is not None and total not in self.reactions:
                continue
            terms = mf3SumComponents(total, present - {total})
            if moved.intersection(terms):
                out[total] = sorted(terms)
        return out

    def _derived_sums(self, corrected: np.ndarray) -> Dict[str, np.ndarray]:
        if self.weights is None:
            return {}
        sums = {}
        for total, terms in self.derived(corrected).items():
            rows = np.zeros_like(self.weights)
            for component, where in self.parts:
                if component.mf == 33 and component.mt in terms:
                    rows[where] = self.weights[where]
            sums[f"MT{total} from {', '.join(f'MT{t}' for t in terms)}"] = rows
        return sums

    def apply(self, step: PlanStep) -> None:
        self.current = apply_steps(self.current, [step])

    def diagnosis(self, family, confidence, summary, evidence, correction=None,
                  alternatives=(), corrected=None) -> Diagnosis:
        if corrected is not None and any(c.mf == 33 for c, _rows in self.parts):
            evidence = {**evidence, "derived_reactions": {
                str(k): v for k, v in self.derived(corrected).items()}}
        return Diagnosis(self.text, family, confidence, summary, _jsonable(evidence),
                         correction, tuple(alternatives))


def _triangle(block: _Block, findings) -> List[Diagnosis]:
    """Cross-order blocks of an angular distribution whose triangle was mirrored."""
    named = [f for f in findings if f.check == "ls1_in_cross_block" and f.level == "defect"
             and f.location.mf == 34 and f.location.l != f.location.l1 and not f.location.mat1]
    regions, pairs = [], []
    for i, (row, rs) in enumerate(block.parts):
        for col, cs in block.parts[i + 1:]:
            if row.mf != 34 or col.mf != 34 or row.index == col.index:
                continue
            sides = {(row.mt, row.index), (col.mt, col.index)}
            if any({(f.location.mt, f.location.l), (f.location.mt1, f.location.l1)} == sides
                   for f in named) and np.any(block.current[rs, cs]):
                regions.append({"rows": [[rs.start, rs.stop]], "cols": [[cs.start, cs.stop]]})
                pairs.append(f"{row.describe()} x {col.describe()}")
    if not regions:
        return []
    worst = float(np.max(np.abs(block.rho())))
    step = block.step("zero_regions", "the file does not hold the lower half of these blocks",
                      regions=regions)
    block.apply(step)
    after = float(np.max(np.abs(block.rho())))
    return [block.diagnosis(
        "triangle_in_cross_block", CONFIRMED,
        f"{len(pairs)} cross-order block(s) stored as a symmetric triangle; |rho| up to "
        f"{worst:.4g} with the mirrored half, {after:.4g} without these blocks",
        {"pairs": pairs, "rho_max": worst, "rho_max_after": after},
        Correction("set the cross-order blocks to zero", (step,), block.impact(block.current)),
        corrected=block.current)]


def _no_variance(block: _Block) -> List[Diagnosis]:
    rows = np.flatnonzero((np.diag(block.current) == 0) & np.any(block.current != 0, axis=1))
    if not rows.size:
        return []
    by_component = {c.describe(): int(np.isin(rows, np.arange(s.start, s.stop)).sum())
                    for c, s in block.parts}
    whole = [c.describe() for c, s in block.parts
             if by_component[c.describe()] and not np.any(np.diag(block.current)[s])]
    step = block.step("zero_rows", "a row without variance can have no covariance",
                      rows=row_ranges(rows))
    bins = block.places(rows)
    block.apply(step)
    return [block.diagnosis(
        "covariance_without_variance", CONFIRMED,
        f"{rows.size} row(s) have covariances and zero variance, from {bins[0]}"
        + (f"; no variance at all for {', '.join(whole)}" if whole else ""),
        {"n_rows": int(rows.size), "bins": bins,
         "rows_per_component": {k: v for k, v in by_component.items() if v},
         "components_without_variance": whole},
        Correction("set these rows to zero", (step,), block.impact(block.current)),
        corrected=block.current)]


def _rows_in_resolved_range(block: _Block, top: float) -> np.ndarray:
    """Cross-section rows below *top*, up to the next point of their own grid above it."""
    low = np.zeros(block.stated.shape[0], dtype=bool)
    for component, rows in block.parts:
        if component.mf != 33:
            continue
        grid = np.asarray(block.meta["grids"][component], dtype=float)
        above = grid[grid > top * (1.0 + 1e-9)]
        limit = above[0] if above.size else np.inf
        low[rows] = grid[:rows.stop - rows.start] < limit
    return low


def _resolved_cross_terms(block: _Block, top: float) -> List[Diagnosis]:
    rho = np.abs(block.rho())
    beyond = np.triu(rho > 1.0 + CORRELATION_ROUNDOFF, 1)
    section = np.repeat([c.mf == 33 for c, _rows in block.parts], int(block.meta["stride"]))
    cross = (block.owner[:, None] != block.owner[None, :]) & np.outer(section, section)
    low = _rows_in_resolved_range(block, top)
    either = low[:, None] | low[None, :]
    fitting = beyond & cross & either
    if not fitting.any():
        return []
    total, fit = int(beyond.sum()), int(fitting.sum())
    i, j = np.unravel_index(int(np.argmax(np.where(fitting, rho, 0.0))), rho.shape)
    worst = float(rho[i, j])

    def regions(selected):
        out = []
        for component, rows in block.parts:
            mine = np.zeros_like(low)
            mine[rows] = True
            chosen, others = np.flatnonzero(mine & selected), np.flatnonzero(section & ~mine)
            if component.mf == 33 and chosen.size and others.size:
                out.append({"rows": row_ranges(chosen), "cols": row_ranges(others)})
        return out

    everything = block.step("zero_regions", "no cross-reaction term kept",
                            regions=regions(section))
    wider = Correction("set every cross-reaction term to zero", (everything,),
                       block.impact(apply_steps(block.current, [everything])))
    step = block.step("zero_regions", "these terms do not match the variances they go with",
                      regions=regions(low))
    block.apply(step)
    return [block.diagnosis(
        "cross_terms_in_resolved_range", CONFIRMED if fit == total else CONSISTENT,
        f"{fit} of the {total} correlations above 1 are between reactions with a bin in the "
        f"resolved range (up to {top:.6g} eV); the largest is {worst:.4g}",
        {"resolved_upper_energy": top, "n_rho_above_one": total, "n_fitting": fit,
         "rho_max": worst, "at": [block.place(int(i)), block.place(int(j))]},
        Correction("set the cross-reaction terms with a bin in the resolved range to zero",
                   (step,), block.impact(block.current)),
        (wider,), corrected=block.current)]


def _sum_rule(block: _Block, probabilities) -> List[Diagnosis]:
    if not block.is_spectrum or len(block.parts) != 1:
        return []
    component, rows = block.parts[0]
    matrix = block.current[rows, rows]
    scale = float(np.max(np.abs(matrix)))
    residual = float(np.max(np.abs(matrix.sum(axis=1)))) / scale if scale > 0 else 0.0
    if residual <= _SUM_RULE_DEFECT:
        return []
    correction, known = None, (probabilities or {}).get(component)
    if known is not None:
        step = block.step("restore_sum_rule", "the group probabilities sum to one",
                          probabilities=[float(p) for p in known])
        block.apply(step)
        correction = Correction("remove the part that changes the normalisation", (step,),
                                block.impact(block.current))
    return [block.diagnosis(
        "broken_sum_rule", CONFIRMED,
        f"the rows of a normalised spectrum's covariance do not sum to zero: residual "
        f"{residual:.3g}"
        + ("" if known is not None else "; the correction needs the group probabilities"),
        {"residual": residual}, correction)]


def _project(block: _Block, drawn: np.ndarray, spectrum, reason: str, remedy: str):
    values, vectors = spectrum
    if remedy == "clip":
        matrix = clip_projection(drawn, eigvals=values, eigvecs=vectors, symmetrise=False,
                                 verbose=False)[0]
    else:
        matrix = clip_and_rescale(drawn, eigvals=values, eigvecs=vectors)[0]
    return block.step(remedy, reason), block.undrawn(matrix)


def _lowest(correlation: np.ndarray, bounds) -> Tuple[float, float]:
    """The lowest eigenvalue, and how far below zero rounding could take it."""
    values = np.linalg.eigvalsh(correlation)
    noise = correlation.shape[0] * ROUNDOFF_RATIO * float(values[-1])
    return float(values[0]), max(bounds[0], bounds[1], noise)


def _is_usable(block: _Block, rows: np.ndarray) -> Tuple[bool, float, int]:
    """Whether these rows are a covariance to rounding, as stated and as drawn.

    With it, the lowest eigenvalue found and the pairs no covariance or draw can have.
    """
    d = np.diag(block.current)
    rows = rows[d[rows] != 0]
    if not rows.size:
        return True, 0.0, 0
    if np.any(d[rows] < 0):
        return False, -np.inf, 0
    square = np.ix_(rows, rows)
    stated, log = block.current[square], block.log[rows]
    rho = _correlation(block.current, rows)
    bad = np.abs(rho) > 1.0 + _RHO_DEFECT
    bad |= np.outer(log, log) & (stated <= -1.0)
    n_bad = int(np.triu(bad, 1).sum())
    lowest, allowed = _lowest(rho, _rounding_bounds(stated))
    if n_bad or -lowest > allowed or not log.any():
        return not n_bad and -lowest <= allowed, lowest, n_bad
    lowest, allowed = _lowest(_correlation(block.drawn(block.current), rows),
                              _rounding_bounds(stated, log))
    return -lowest <= allowed, lowest, 0


def _negligible_means(block: _Block) -> List[Diagnosis]:
    """Rows with a mean value near zero, in the parts of the block that are not usable."""
    from scipy.sparse.csgraph import connected_components

    sd = np.sqrt(np.abs(np.diag(block.current)))
    angular = np.repeat([c.mf == 34 for c, _rows in block.parts], int(block.meta["stride"]))
    # The cut acts on a_L at the lower edge; no edge is known to matter for a cross section.
    mean = np.where(angular, block.lower, block.largest)
    with np.errstate(invalid="ignore"):
        negligible = (sd > 0) & (sd * mean < block.negligible_sd)
        worth = sd * block.largest
    if not negligible.any():
        return []
    out: List[Diagnosis] = []
    chosen: Dict[bool, List[Tuple[np.ndarray, bool, float, float]]] = {True: [], False: []}
    n_parts, part = connected_components(block.current != 0, directed=False)
    for k in np.unique(part[negligible]):
        rows = np.flatnonzero(part == k)
        usable, lowest, n_bad = _is_usable(block, rows)
        if usable:
            continue
        masked = rows[negligible[rows]]
        after, lowest_after, n_bad_after = _is_usable(block, np.setdiff1d(rows, masked))
        if not (after or n_bad_after < n_bad or lowest_after > _LESS_BROKEN * lowest):
            continue
        small = bool(np.all(np.where(angular, block.legendre * worth, 0.0)[masked]
                            < _MASKED_LEGENDRE))
        chosen[small].append((masked, after, lowest, lowest_after))
    for small, groups in chosen.items():
        if not groups:
            continue
        masked = np.sort(np.concatenate([g[0] for g in groups]))
        solved = all(g[1] for g in groups)
        only_angular = bool(angular[masked].all())
        step = block.step("zero_rows", "the mean value is almost zero in these bins",
                          rows=row_ranges(masked))
        corrected = apply_steps(block.current, [step])
        correction = Correction("leave these bins unperturbed", (step,), block.impact(corrected))
        top = masked[int(np.argmax((block.legendre * worth)[masked]))]
        if small:
            block.current = corrected
        unit = "" if angular[top] else " b"
        out.append(block.diagnosis(
            "negligible_mean_value", CONFIRMED if solved and only_angular and small else CONSISTENT,
            f"{masked.size} row(s) with an absolute standard deviation below "
            f"{block.negligible_sd[masked].max():.2g}{unit}; without them the rows they are "
            f"correlated with are "
            + ("a covariance" if solved else "closer to a covariance, and still not one")
            + f". The largest standard deviation given up is {worth[top]:.2g}{unit} "
              f"({block.place(int(top))})"
            + ("" if small else ", too much to leave out by default"),
            {"n_rows": int(masked.size), "bins": block.places(masked), "solved": solved,
             "largest_sd_given_up": float(worth[top]), "largest_sd_at": block.place(int(top)),
             "lambda_min": min(g[2] for g in groups),
             "lambda_min_after": min(g[3] for g in groups)},
            correction if small else None, () if small else (correction,),
            corrected=corrected))
    return out


def _after_entries(block: _Block, findings) -> List[Diagnosis]:
    """What is left once the entries with a known cause are corrected."""
    if not np.any(block.current):
        return []
    d = np.diag(block.current)
    negative = np.flatnonzero(d < 0)
    live = np.flatnonzero(d > 0)
    projection = "clip" if block.is_spectrum else "clip_rescale"
    rho_max = float(np.max(np.abs(block.rho())))
    out: List[Diagnosis] = []

    lowest, allowed, bounds = 0.0, 0.0, (0.0, 0.0, None)
    if live.size:
        bounds = _rounding_bounds(block.current[np.ix_(live, live)])
        lowest, allowed = _lowest(_correlation(block.current, live), bounds)
    explained = not negative.size and -lowest <= allowed and rho_max <= 1.0 + _RHO_DEFECT

    drawn = block.drawn(block.current)
    outside = np.argwhere(np.triu(np.outer(block.log, block.log) & (block.current <= -1.0)))
    bound_step = None
    if outside.size and not negative.size:
        bound_step = block.step("bounded_log", "ln(1 + C) has no value at -1 or below")
        drawn = apply_steps(drawn, [bound_step])
    spectrum, projects = None, False
    if not negative.size:
        spectrum = _robust_eigh((drawn + drawn.T) / 2.0, label="diagnosis", verbose=False,
                                logger=None)
        values = spectrum[0]
        projects = float(values.min()) < -len(values) * ROUNDOFF_RATIO * float(values.max())

    if not explained:
        out.append(_unexplained(block, findings, negative, rho_max, lowest, allowed,
                                drawn, spectrum if projects else None, bound_step, projection))

    if outside.size:
        i, j = min(outside.tolist(), key=lambda p: block.current[p[0], p[1]])
        mts = sorted({block.parts[block.owner[r]][0].mt for r in np.unique(outside)})
        correction = corrected = None
        if bound_step is not None:
            steps, corrected = (bound_step,), block.undrawn(drawn)
            label = "the lowest value a log-normal draw allows at these entries"
            if projects and explained:
                step, corrected = _project(block, drawn, spectrum,
                                           "the bounded matrix is not a covariance", projection)
                steps, label = steps + (step,), label + ", then a projection"
            correction = Correction(label, steps, block.impact(corrected))
        out.append(block.diagnosis(
            "below_log_domain", CONFIRMED,
            f"{len(outside)} relative covariance(s) at -1 or below, {block.current[i, j]:.4g} "
            f"in {block.place(i)} x {block.place(j)}: no pair of positive factors has it",
            {"n": len(outside), "worst": float(block.current[i, j]),
             "at": [block.place(i), block.place(j)], "reactions": mts}, correction,
            (Correction(f"leave {', '.join(f'MT{m}' for m in mts)} out of the request"),),
            corrected=corrected))

    if not explained or not live.size:
        return out
    noise = live.size * ROUNDOFF_RATIO * live.size
    evidence = {"lambda_min": lowest, "bound": allowed, "digit_bound": bounds[0],
                "lattice_bound": bounds[1], "rho_quantum": bounds[2], "rho_max": rho_max}
    where = "correlation matrix"
    transformed = False
    if projects and not outside.size and block.log[live].any():
        in_log = _rounding_bounds(block.current[np.ix_(live, live)], block.log[live])
        lowest_log, allowed_log = _lowest(_correlation(drawn, live), in_log)
        transformed = -lowest_log > allowed_log
        if not transformed and lowest >= -noise:
            lowest, allowed, bounds = lowest_log, allowed_log, in_log
            where += " of ln(1 + C)"
        evidence.update(lambda_min_log=lowest_log, bound_log=allowed_log)
    clips = projects and not outside.size and not transformed
    if lowest < -noise:
        correction = None
        if clips:
            step, corrected = _project(block, drawn, spectrum, "rounding of the file", "clip")
            correction = Correction("clip the negative eigenvalues", (step,),
                                    block.impact(corrected))
        out.insert(0, block.diagnosis(
            "rounding", CONFIRMED,
            f"lowest eigenvalue of the {where} {lowest:.2g}, within the {allowed:.2g} that "
            + (f"correlations rounded to {bounds[2]:g} explain" if bounds[1] > bounds[0]
               else "six figures explain"), evidence, correction))
    if transformed:
        step, corrected = _project(block, drawn, spectrum,
                                   "ln(1 + C) of a valid covariance is not always one",
                                   projection)
        largest = int(np.argmax(np.where(block.log, d, -np.inf)))
        out.append(block.diagnosis(
            "log_transform", CONFIRMED if block.means_known(live) else CONSISTENT,
            f"valid as stated, but the correlation matrix of ln(1 + C) has a lowest eigenvalue "
            f"of {lowest_log:.3g} (rounding explains {allowed_log:.2g}). The largest "
            f"uncertainty is {math.sqrt(d[largest]):.0%} ({block.place(largest)})",
            {**evidence, "largest_sd": math.sqrt(d[largest]),
             "largest_sd_at": block.place(largest)},
            Correction("project, keeping the variances", (step,), block.impact(corrected)),
            corrected=corrected))
    return out


def _unexplained(block: _Block, findings, negative, rho_max, lowest, allowed, drawn, spectrum,
                 bound_step, projection) -> Diagnosis:
    spare: Tuple[Correction, ...] = ()
    if spectrum is not None:
        step, corrected = _project(block, drawn, spectrum,
                                   "no cause established; projected as it stands", projection)
        spare = (Correction("project onto a usable matrix",
                            ((bound_step,) if bound_step else ()) + (step,),
                            block.impact(corrected)),)
    spare += (Correction("leave the reactions of this block out of the request"),)
    told = sorted({f"{f.location}: {f.check}" for f in findings
                   if f.level in ("warn", "defect")})
    problems = []
    if negative.size:
        problems.append(f"{negative.size} negative variance(s), from "
                        f"{block.place(int(negative[0]))}")
    if rho_max > 1.0 + _RHO_DEFECT:
        problems.append(f"|rho| up to {rho_max:.4g}")
    if -lowest > allowed:
        problems.append(f"lowest eigenvalue of the correlation matrix {lowest:.3g}, beyond the "
                        f"{allowed:.2g} that rounding explains")
    return block.diagnosis(
        "unexplained", NO_CAUSE, "; ".join(problems),
        {"n_negative_variances": int(negative.size), "rho_max": rho_max, "lambda_min": lowest,
         "rounding_bound": allowed,
         "reactions": sorted({c.mt for c, rows in block.parts if np.any(block.stated[rows])}),
         "file_findings": told[:_LISTED], "n_file_findings": len(told)}, alternatives=spare)


def diagnose(blocks, index, findings: Optional[Sequence[Any]] = None, *, space="log",
             resolved_upper: Optional[float] = None,
             probabilities: Optional[Mapping[Any, Sequence[float]]] = None,
             weights: Optional[Mapping[Any, Sequence[float]]] = None,
             reactions: Optional[Iterable[int]] = None,
             means: Optional[Mapping[Any, MeanValues]] = None,
             max_order: int = 10000) -> DiagnosisReport:
    """Look for the cause of every defect of a set of covariance blocks.

    The causes are tried in a fixed order, each on the block as the corrections before it
    leave it: triangles stored in cross-order blocks, rows without variance, cross-reaction
    terms in the resolved range, a broken sum rule, bins with a mean value near zero (only
    where the block is still not usable); then what remains is compared with the
    rounding of the file, and with what a log-space draw can take.

    Parameters
    ----------
    blocks : sequence of (key, np.ndarray)
        The covariances as the file states them, from
        ``assembleRequest``. Not ``log1p`` of them.
    index : mapping
        The block index returned with them.
    findings : sequence of CovarianceFinding, optional
        The findings of the file checks (:func:`~kika.sampling.diagnosis.block_findings`).
        None if the file was not checked, which leaves the stored triangles unrecognised.
    space : str or mapping
        The space of the draw, as in
        :func:`~kika.sampling.model_perturbation.perturbFromModel`.
    resolved_upper : float, optional
        Top of the resolved resonance range in eV (:func:`resolved_upper_energy`).
    probabilities : mapping, optional
        Group probabilities per MF35 component (:func:`band_probabilities`), needed to
        correct a broken sum rule.
    weights : mapping, optional
        Per component, one weight per bin for the sums of the impact (cross section times
        bin width gives reaction rates in a flat flux). Default: every bin counts the same,
        and the reactions that are sums of others are named and not measured.
    reactions : iterable of int, optional
        The reactions the evaluation has, to leave out sums it does not state.
    means : mapping, optional
        The mean value per component (:func:`~kika.sampling.mean_values.mean_values`),
        needed to recognise bins where the quantity is almost zero.
    max_order : int
        Blocks with more rows are not diagnosed, and the report says so. A diagnosis holds
        about eight copies of the block in memory.

    Returns
    -------
    DiagnosisReport
        One :class:`Diagnosis` per defect found. A block without any has none.
    """
    not_checked = [f"{text}: not looked for in this version" for text in NOT_LOOKED_FOR]
    if findings is None:
        not_checked.append(f"{FAMILIES['triangle_in_cross_block']}: the file was not checked")
    if resolved_upper is None:
        not_checked.append(f"{FAMILIES['cross_terms_in_resolved_range']}: "
                           "no resolved resonance range given")
    without = sorted({c.describe() for meta in index.values() for c in meta["components"]
                      if c.mf in _NEGLIGIBLE_SD
                      and (c not in (means or {}) or np.isnan(means[c].largest).any())})
    if without:
        not_checked.append(f"{FAMILIES['negligible_mean_value']}: "
                           f"{'no' if means is None else 'not every'} mean value given for "
                           f"{', '.join(without[:_LISTED])}"
                           + (f" and {len(without) - _LISTED} more" if len(without) > _LISTED
                              else ""))
    known = None if reactions is None else set(reactions)
    out: List[Diagnosis] = []
    for key, matrix in blocks:
        if np.shape(matrix)[0] > max_order:
            not_checked.append(f"{block_key_text(key)}: {np.shape(matrix)[0]} rows, more than "
                               f"the limit of {max_order}")
            continue
        block = _Block(key, matrix, index[key], space, weights, known, means or {})
        if not np.isfinite(block.stated).all():
            bad = np.argwhere(~np.isfinite(block.stated))
            out.append(block.diagnosis(
                "unexplained", NO_CAUSE, f"{len(bad)} entries are not finite, the first in "
                f"{block.place(int(bad[0][0]))}", {"n_not_finite": len(bad)}))
            continue
        here = [f for f in findings or ()
                if any(f.location.mf == c.mf and f.location.mt in (None, c.mt)
                       for c, _rows in block.parts)]
        out += _triangle(block, here)
        out += _no_variance(block)
        if resolved_upper is not None:
            out += _resolved_cross_terms(block, resolved_upper)
        out += _sum_rule(block, probabilities)
        out += _negligible_means(block)
        out += _after_entries(block, here)
    return DiagnosisReport(tuple(out), tuple(not_checked))
