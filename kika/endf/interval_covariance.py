"""The covariances that an evaluation states on intervals of energy, for a processing run."""
from __future__ import annotations

import warnings

import numpy as np

from ..algebra import LINLIN
from ..cov.group_arithmetic import tabulated
from ..processing.covariances import NU, IntervalCovariance
from ..processing.productions import heated_productions
from .classes.mf33.mf33 import cross_section_or_sum
from .derived_blocks import from_threshold
from .group_averages import _factor as function_table, nu_form
from .interval_statements import statements_of_suite, statements_of_tape

__all__ = ["interval_covariance"]

_KINDS = {452: "total", 455: "delayed", 456: "prompt"}


def interval_covariance(run, temperature: float) -> IntervalCovariance:
    """The covariances of Files 31, 33 and 40, with the cross sections of a processing run.

    Parameters
    ----------
    run : EndfProcessing
        The run of an ENDF-6 tape or of a GNDS file.
    temperature : float
        One of the temperatures of the run, or 0, in K.

    Returns
    -------
    IntervalCovariance
        On the energies of the evaluation or on groups, as asked of it. That of the resonance
        parameters (File 32) is not in it, and a note says so when the evaluation has one.
    """
    stated, table, resonances = stated_and_tables(run, temperature)
    notes = ["the evaluation has a covariance of its resonance parameters (File 32) too, which is not in these values"] if resonances else []
    return IntervalCovariance(stated, table, temperature, notes)


def stated_and_tables(run, temperature):
    """What an :class:`IntervalCovariance` of a run takes, and whether the evaluation has a File 32."""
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
    sections, made = run.cross_sections(temperature), {}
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
