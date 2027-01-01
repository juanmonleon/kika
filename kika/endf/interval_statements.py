"""What Files 31, 33 and 40 state of the covariances of an evaluation, from its tape or from its model."""
from __future__ import annotations

import re
from typing import Hashable, Optional

import numpy as np

from ..nuclear_data.model import CovarianceMatrix, Mixed, ShortRangeSelfScalingVariance, Sum, pidFromZA
from ..processing.covariances.intervals import PROMISE, Component, ShortRange, Stated, SumRule
from ..processing.groups.integrals import verified

__all__ = ["statements_of_covariances", "statements_of_sections", "statements_of_suite", "statements_of_tape"]

_LABEL = re.compile(r"@label='([^']+)'")


def statements_of_sections(sections, mf: int = 33, out: Optional[Stated] = None) -> Stated:
    """The :class:`Stated` covariances of the sections ``{MT: MF33MT}`` of File 31 or 33."""
    out = Stated() if out is None else out
    for mt, section in sorted(sections.items()):
        if section._mtl:
            out.members.setdefault(int(section._mtl), []).append(int(mt))
        own = [nc for sub in section.subsections if int(sub.mt1) == int(mt) for nc in sub.nc_records]
        for sub in section.subsections:
            name = f"MF{mf}/MT{mt}" + (f" with MT{sub.mt1}" if int(sub.mt1) != int(mt) else "")
            if int(sub.mat1 or 0) not in (0, int(section._mat or 0)):
                material = int(sub.mat1)
                out.other_materials.append((int(mt), material, int(sub.mt1)))
                _subsection(out.beyond.setdefault(material, Stated()), int(mt), (material, int(sub.mt1)), f"MF{mf}/MT{mt} with MT{sub.mt1} of MAT{material}", sub)
            else:
                _subsection(out, int(mt), int(sub.mt1), name, sub, own)
    return out


def _subsection(out, row, column, name, sub, own=()):
    from .model_adapter.covariances import _recordForm

    def rule(nc):
        return float(nc.e1), float(nc.e2), tuple(map(float, nc.ci)), tuple(map(float, nc.xmti))

    if row != column and any(nc.lty != 0 or rule(nc) not in [rule(o) for o in own if o.lty == 0] for nc in sub.nc_records):
        out.reject(row, column, f"{name}: a sum of other reactions that is not the one of MT{row}")
    for record in sub.ni_records:
        if int(record.lb) in (3, 4, 9) or int(record.lb) not in range(10):
            out.reject(row, column, f"{name}: the law LB={int(record.lb)} is not supported")
            continue
        try:
            _form(out, row, column, _recordForm(record), name, record)
        except ValueError as error:
            out.reject(row, column, f"{name}: {error}")
    for nc in sub.nc_records if row == column else ():
        low, high, terms, unread = float(nc.e1), float(nc.e2), (), ""
        if nc.lty != 0:
            unread = f"{name}: from {low:g} to {high:g} eV it is a ratio to a standard (LTY={nc.lty}), which is not supported"
        elif any(float(t) != int(t) for t in nc.xmti) or len(nc.xmti) != len(nc.ci):
            unread = f"{name}: the sum from {low:g} to {high:g} eV names something that is not a reaction"
        else:
            terms = _terms(zip(nc.ci, map(int, nc.xmti)))
        out.sums.setdefault(row, []).append(SumRule(low, high, terms, unread))


def statements_of_tape(tape) -> Stated:
    """The :class:`Stated` covariances of a parsed ENDF-6 tape with its Files 31, 33 and 40."""
    out = Stated()
    for mf in (31, 33):
        file = tape.mf.get(mf) if hasattr(tape, "mf") else None
        statements_of_sections(getattr(file, "mt", {}), mf, out)
        for mt, why in (getattr(file, "parse_errors", None) or {}).items():
            out.reject(int(mt), int(mt), f"MF{mf}/MT{mt} cannot be read: {why}")
    file = tape.mf.get(40) if hasattr(tape, "mf") else None
    sections = getattr(file, "mt", {})
    made = {}
    for mt, section in sections.items():
        for state in section.states:
            made.setdefault((int(mt), int(state.lfs)), set()).add(int(state.izap))
    for mt, section in sorted(sections.items()):
        for state in section.states:
            row = _production(mt, state.izap, state.lfs)
            for sub in state.subsections:
                mt1, lfs1 = int(sub.mt1), int(round(float(sub.xlfs1)))
                name = f"MF40/{row} with MT{mt1}, state {lfs1}"
                same = (mt1, lfs1) == (int(mt), int(state.lfs))
                targets = {int(state.izap)} if same else made.get((mt1, lfs1), set())
                if int(sub.mat1 or 0) not in (0, int(section._mat or 0)):
                    out.other_materials.append((row, int(sub.mat1), mt1))
                elif len(targets) != 1:
                    out.reject(row, name, f"{name}: it is not one product of File 40")
                else:
                    _subsection(out, row, _production(mt1, *targets, lfs1), name, sub)
    for mt, why in (getattr(file, "parse_errors", None) or {}).items():
        out.reject(f"MT{mt}", f"MT{mt}", f"MF40/MT{mt} cannot be read: {why}")
    return out


def statements_of_covariances(sections, mf: Optional[int] = None) -> Stated:
    """The :class:`Stated` covariances of the covariance sections of a suite of the model, of one File or of all."""
    out, sums = Stated(), []
    for section in sections:
        row = _named(section.rowData, mf)
        if row is None:
            continue
        link = section.columnData
        if link is not None and link.otherEvaluation is not None:
            out.other_materials.append((row, link.otherEvaluation, link.ENDF_MT))
            if isinstance(row, int):
                beyond, column = out.beyond.setdefault(link.otherEvaluation, Stated()), (link.otherEvaluation, link.ENDF_MT)
                try:
                    _form(beyond, row, column, section.form, section.label)
                except ValueError as error:
                    beyond.reject(row, column, f"{section.label}: {error}")
            continue
        column = row if link is None else _named(link, mf)
        form = section.form
        if row != column:
            form, stated = _without_sums(form)
            sums += [(row, column, section.label, rule) for rule in stated]
        try:
            if form is not None:
                _form(out, row, column, form, section.label)
        except ValueError as error:
            out.reject(row, column, f"{section.label}: {error}")
    for row, column, label, rule in sums:
        if rule not in out.sums.get(row, []):
            out.reject(row, column, f"{label}: a sum of other reactions that is not the one of MT{row}")
    return out


def statements_of_suite(suite) -> Stated:
    """The :class:`Stated` covariances of an evaluation of the model (a ``ReactionSuite`` read from GNDS)."""
    covariances = suite.covarianceSuite
    out = statements_of_covariances(covariances.covarianceSections if covariances is not None else ())
    for total in suite.sums:
        if total.ENDF_MT is not None and 851 <= total.ENDF_MT <= 870:
            out.members[total.ENDF_MT] = [_target(suite, s.href) for s in total.summands]
    return out


def _without_sums(form):
    """A form without its sums, or None if there is nothing else, and the sums."""
    parts = form.components if isinstance(form, Mixed) else [form]
    rest = [p for p in parts if not isinstance(p, Sum)]
    kept = None if not rest else form if len(rest) == len(parts) else Mixed(components=rest)
    return kept, [_rule(p) for p in parts if isinstance(p, Sum)]


def _named(link, only: Optional[int] = None) -> Optional[Hashable]:
    """The quantity a row or column is about: an MT number, or the label of a production."""
    if link is None or link.ENDF_MFMT is None:
        return None
    mf, mt = map(int, re.split("[/,]", str(link.ENDF_MFMT)))
    if only is not None and mf != only:
        return None
    if mf == 40:
        return _LABEL.search(link.href).group(1)
    return mt if mf in (31, 33) else None


def _target(suite, href):
    label = _LABEL.search(href).group(1)
    return next(r.ENDF_MT for r in [*suite.reactions, *suite.sums] if r.id.label == label)


def _production(mt, izap, lfs) -> str:
    from .model_adapter.productions import IZAP_FISSION, productionLabel
    return "MT18" if int(izap) == IZAP_FISSION else productionLabel(int(mt), pidFromZA(int(izap), int(lfs)))


def _terms(pairs):
    return tuple((float(c), t) for c, t in pairs if float(c) != 0)


def _rule(form) -> SumRule:
    terms = _terms((s.coefficient, int(re.split("[/,]", str(s.ENDF_MFMT))[1])) for s in form.summands)
    return SumRule(0.0 if form.domainMin is None else float(form.domainMin),
                   np.inf if form.domainMax is None else float(form.domainMax), terms)


def _form(out: Stated, row, column, form, name, record=None):
    """Add one form of a section, that of an NI record if there is one, to what is stated."""
    if isinstance(form, Mixed):
        for part in form.components:
            _form(out, row, column, part, name)
    elif isinstance(form, Sum):
        out.sums.setdefault(row, []).append(_rule(form))
    elif isinstance(form, ShortRangeSelfScalingVariance):
        inner = form.matrix
        if row != column:
            raise ValueError("a short-range variance between two reactions is not defined")
        if form.dependenceOnProcessedGroupWidth != "inverse":
            raise ValueError("a variance that grows with the width of the group (LB=9) is not supported")
        if inner.isRelative:
            raise ValueError("a relative short-range variance is not supported")
        if np.any(inner.matrix - np.diag(np.diag(inner.matrix))):
            raise ValueError("a short-range variance is a diagonal matrix")
        kept = ShortRange(_mesh(inner.rowGrid), np.diag(inner.matrix))
        out.short.setdefault(row, []).append(kept)
        _check_law(out, name, kept.mesh, np.diff(kept.mesh) > 0, kept.values, np.diag(_law(record or inner, kept.mesh[:-1], kept.mesh[:-1])))
    elif isinstance(form, CovarianceMatrix) and form.rowGrid is not None:
        columns = form.rowGrid if form.columnGrid is None else form.columnGrid
        out.blocks.setdefault((row, column), []).append(
            Component(form.matrix, _mesh(form.rowGrid), _mesh(columns), bool(form.isRelative)))
        for a, b in {(row, column), (column, row)}:
            if (a, b) == (row, column) or (a, b) not in out.blocks:
                kept = out.between(a, b)[-1] if a == row else out.between(a, b)[-1].transposed
                thick = np.outer(np.diff(kept.rows) > 0, np.diff(kept.columns) > 0)
                _check_law(out, name, kept.rows, thick, kept.matrix, _law(record or form, kept.rows[:-1], kept.columns[:-1]))
    else:
        raise ValueError(f"a {type(form).__name__} is not a covariance on intervals of energy")


def _check_law(out: Stated, name, mesh, thick, kept, wanted):
    """What the calculation takes from a component, against what the file states, in every interval with a width."""
    found, = verified(f"{name}, against the file", np.where(thick, abs(kept - wanted), 0.0), PROMISE * abs(wanted), mesh).values()
    out.checks["laws"] = max(out.checks.get("laws", 0.0), found)


def _law(source, x, y) -> np.ndarray:
    """The numbers of an NI record by its law (ENDF-102 33.2.2.2), or of a matrix, in the intervals that start at *x* and *y*."""
    def within(mesh, energies):
        k = np.searchsorted(np.asarray(mesh, dtype=float), energies, side="right") - 1
        inside = (k >= 0) & (k < len(mesh) - 1)
        return np.where(inside, k, 0), inside

    law = 5 if isinstance(source, CovarianceMatrix) else int(source.lb)
    if law in (0, 1, 2, 8):
        values = np.asarray(source.f_table_k, dtype=float)
        (k, first), (m, second) = within(source.e_table_k, x), within(source.e_table_k, y)
        numbers = np.outer(values[k], values[m]) if law == 2 else np.where(k[:, None] == m, values[k][:, None], 0.0)
        return np.where(np.outer(first, second), numbers, 0.0)
    if isinstance(source, CovarianceMatrix):
        rows, columns = source.rowGrid, source.rowGrid if source.columnGrid is None else source.columnGrid
        values, triangle = source.matrix, False
    elif law == 5:
        rows = columns = source.energies
        values, triangle = source.matrix, int(source.ls or 0) == 1
    else:
        rows, columns, values, triangle = source.row_energies, source.col_energies, source.rect_matrix, False
    (k, first), (m, second), n = within(rows, x), within(columns, y), len(columns) - 1
    if triangle:
        low, high = np.minimum(k[:, None], m), np.maximum(k[:, None], m)
        at = low * n - low * (low - 1) // 2 + high - low
    else:
        at = k[:, None] * n + m
    return np.where(np.outer(first, second), np.ravel(np.asarray(values, dtype=float))[at], 0.0)


def _mesh(grid):
    mesh = np.asarray(grid, dtype=float)
    if np.any(np.diff(mesh) < 0) or not np.all(np.isfinite(mesh)):
        raise ValueError("its energies do not increase")
    return mesh
