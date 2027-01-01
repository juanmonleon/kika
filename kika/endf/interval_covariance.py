"""The covariances that an evaluation states on intervals of energy, for a processing run."""
from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np

from ..algebra import LINLIN
from ..cov.group_arithmetic import tabulated
from ..processing.covariances import NU, IntervalCovariance, Stated
from ..processing.productions import heated_productions
from .classes.mf33.mf33 import cross_section_or_sum
from .derived_blocks import _terms, from_threshold
from .group_averages import _factor as function_table, ends_of, nu_form
from .interval_statements import statements_of_suite, statements_of_tape

_KINDS = {452: "total", 455: "delayed", 456: "prompt"}


def interval_covariance(run, temperature: float) -> IntervalCovariance:
    """What :meth:`~kika.endf.EndfProcessing.interval_covariance` gives."""
    stated, table, resonances = stated_and_tables(run, temperature, productions=True)
    notes = ["the evaluation has a covariance of its resonance parameters (File 32) too, which is not in these values: "
             "run.cross_section_covariance() gives the two added"] if resonances else []
    return IntervalCovariance(stated, table, temperature, notes)


def reactions_with_a_covariance(run) -> dict:
    """``{MT: [MT, ...]}`` of those with a covariance: the reactions it needs whose cross section the evaluation does not have."""
    stated, table, _ = stated_and_tables(run, 0.0)

    def there(mt):
        if stated.members.get(mt):
            return all(there(m) for m in stated.members[mt])
        try:
            table(mt)
        except KeyError:
            return False
        return True

    def lacks(mt):
        return [mt] if not there(mt) else [q for q in _terms(stated, [mt]) if q in stated.quantities and not there(q)]

    return {mt: lacks(mt) for mt in stated.quantities if isinstance(mt, int)}


def _without_productions(stated: Stated) -> Stated:
    """The covariances of the reactions and of the neutrons per fission alone (Files 31 and 33)."""
    def own(name):
        return not any(isinstance(q, str) for q in (name if isinstance(name, tuple) else (name,)))
    kept = {f: {q: v for q, v in getattr(stated, f).items() if own(q)} for f in ("blocks", "short", "sums", "rejected", "members")}
    return replace(stated, other_materials=[m for m in stated.other_materials if own(m[0])], **kept)


def stated_and_tables(run, temperature, productions=False):
    """What an :class:`IntervalCovariance` of a run takes, and whether the evaluation has a File 32.

    The productions (File 40) come only if asked for: their cross sections have to be broadened.
    """
    path = str(run.reconstruction.path)
    if run.source_format == "gnds":
        import kika
        evaluation = kika.read(path, format="gnds")
        stated, resonances = statements_of_suite(evaluation), getattr(evaluation.covarianceSuite, "parameterCovariances", ())
    else:
        from .read_endf import read_endf
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"MF\d+ not found")
            tape = read_endf(path, mf_numbers=[1, 31, 33, 40])
        stated, evaluation = statements_of_tape(tape), run.reconstruction.suite
        resonances = bool((tape.mf[1].mt[451].directory["MF"] == 32).any())
    if not productions:
        stated = _without_productions(stated)
    sections, made = run.cross_sections(temperature), {}
    stated.ends = ends_of(sections)
    tables = {mt: t[:2] for mt, t in sections.items()}

    def table(quantity):
        if quantity in NU:
            return function_table(nu_form(evaluation, _KINDS[quantity]), evaluation_range)
        if not isinstance(quantity, str):
            found = cross_section_or_sum(tables, quantity)
            if found is None:
                raise KeyError(quantity)
            return from_threshold(*tabulated(found))
        if not made:
            work = run._shared_suite(category="covariance-failed")[0]
            made.update({p.label: t for p, t in zip(work.productions, heated_productions(
                work, temperature, sections, thnmax=run.plan.thnmax, thinning=run.plan.thinning))})
        if isinstance(made.get(quantity, ""), str):
            raise KeyError(quantity)
        return from_threshold(*made[quantity][:2], LINLIN)

    evaluation_range = np.array([1.0e-5, max(x[-1] for x, _ in (t[:2] for t in sections.values()))])
    return stated, table, resonances
