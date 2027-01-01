"""The page of the covariance matrix of a nuclide: what is in it, where it comes from and what the evaluation does not give."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .._constants import MT_TO_REACTION
from ..processing.covariances import NU, IntervalState, PairState
from ..processing.covariances.contribution import ROUNDING
from ..processing.groups.integrals import rounding_note
from ..sampling.cross_section_sums import sumMembers
from .multigroup_report import _EXTRA_CSS, GIVEN, MISSING, PARTLY, _many, pair_map
from .reconstruction_report import _CSS, _MARK, NOTE, PASS, WARN, _e, _html_table, _ranges_text, _Raw, _span, reaction_name

__all__ = ["NuclideReport"]

#: A File, and what it is about.
FILES = {31: "neutrons per fission", 32: "resonance parameters", 33: "cross sections", 34: "angular distributions",
         35: "energy spectra", 40: "production of nuclides"}
_NEUTRONS = {452: "neutrons per fission", 455: "delayed neutrons per fission", 456: "prompt neutrons per fission"}
_WORDS = {GIVEN: "given", PARTLY: "given in part", MISSING: "not given"}
_STATES = {PairState.GIVEN: GIVEN, PairState.PARTIAL: PARTLY, PairState.NOT_GIVEN: MISSING}
#: Rows of a matrix whose eigenvalues are worked out for the page.
LARGEST = 6000


class NuclideReport:
    """What :meth:`~kika.endf.nuclide_covariance.NuclideContribution.report_document` returns.

    Parameters
    ----------
    found : NuclideContribution
        The covariances over some groups.
    """

    def __init__(self, found):
        self._found = found

    def to_html(self) -> str:
        """The page as one HTML document.

        Returns
        -------
        str
        """
        name = self._found._source.name
        return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<meta name="color-scheme" content="light dark"><title>{_e(name)}: covariance matrix</title></head>'
                f'<body style="margin:0;background:Canvas">{self._repr_html_()}</body></html>\n')

    def save(self, path) -> Path:
        """Write the page.

        Parameters
        ----------
        path : str or path-like
            The file, usually ``.html``.

        Returns
        -------
        pathlib.Path
        """
        path = Path(path)
        path.write_text(self.to_html(), encoding="utf-8")
        return path

    def _repr_html_(self) -> str:
        return f'<style>{_CSS}{_EXTRA_CSS}</style><div class="kika-report">' + "\n".join(_body(self._found)) + "</div>"


def _kinds(source) -> list:
    """The quantities of each kind that a matrix has, with a name and one of its Files."""
    neutrons = [q for q in source.cross_sections if q in NU]
    return [(title, names) for title, names in (
        ("Cross sections", [q for q in source.cross_sections if q not in NU]), ("Neutrons per fission", neutrons),
        ("Production of nuclides", list(source.productions)), ("Angular distributions", list(source.coefficients)),
        ("Energy spectra", [(mt, "spectrum") for mt in source.spectra])) if names]


def _names(quantity) -> tuple:
    if isinstance(quantity, str):
        return quantity, quantity
    mt = quantity[0] if isinstance(quantity, tuple) else quantity
    label = _NEUTRONS.get(mt) or reaction_name(mt, MT_TO_REACTION)
    full = f"MT{mt} {label}" if label else f"MT{mt}"
    if not isinstance(quantity, tuple):
        return full, f"MT{mt}"
    return (f"{full}, spectrum", f"MT{mt} \u03c7") if quantity[1] == "spectrum" else (f"{full}, order {quantity[1]}", f"MT{mt} l={quantity[1]}")


def _list(quantities) -> str:
    numbers = [q for q in quantities if isinstance(q, int)]
    rest = [_names(q)[0 if isinstance(q, str) else 1] for q in quantities if not isinstance(q, int)]
    return ", ".join([_ranges_text(numbers).replace(" + ", ", ")] * bool(numbers) + rest)


def _files_text(files) -> str:
    return " + ".join(f"File {f}" for f in files) or "none"


class _Blocks:
    """The state and the Files of every pair of quantities, the incident groups of a spectrum taken together."""

    def __init__(self, found):
        self.found, self.names = found, [q for _, names in _kinds(found._source) for q in names]
        self.states, self.counts, self.files, self.lacking = {}, np.zeros(3), {}, {}
        # where an average is zero so is its covariance, which says nothing of what the evaluation gives
        live = {q: np.nan_to_num(found.average(q), nan=1.0) != 0 for q in found.quantities}
        for i, one in enumerate(self.names):
            for other in self.names[i:]:
                count, files, lacking = np.zeros(3), set(), set()
                for p, q in self._pairs(one, other):
                    count += (1 if p == q else 2) * np.bincount(found.pair_state(p, q)[np.ix_(live[p], live[q])].ravel(), minlength=3)
                    files.update(found.files(p, q))
                    lacking.update(self._together(pair) for pair in found.not_given_between(p, q))
                self.counts += count
                self.states[one, other] = GIVEN if not count[1:].any() else MISSING if not count[:2].any() else PARTLY
                self.files[one, other] = tuple(sorted(files)) if self.states[one, other] != MISSING else ()
                self.lacking[one, other] = lacking

    def _pairs(self, one, other):
        members = [_members(self.found, name) for name in (one, other)]
        for i, p in enumerate(members[0]):
            for q in members[1][i:] if one == other else members[1]:
                yield p, q

    @staticmethod
    def _together(pair):
        return tuple(q[:2] if isinstance(q, tuple) and len(q) == 3 and q[1] == "spectrum" else q for q in pair)

    def says(self, pair) -> str:
        lacking = [f"{_names(p)[1]} with {_names(q)[1]}" for p, q in sorted(self.lacking[pair], key=str) if p != q]
        text = f"{_WORDS[self.states[pair]]} ({_files_text(self.files[pair])})" if self.files[pair] else _WORDS[self.states[pair]]
        return text + (f"; not in the evaluation: {', '.join(lacking[:4])}{' and others' * (len(lacking) > 4)}" if lacking else "")


def _is_spectrum(quantity) -> bool:
    return isinstance(quantity, tuple) and quantity[1:2] == ("spectrum",)


def _members(found, name) -> list:
    """The quantities of the matrix under one name: those of a spectrum are its incident groups."""
    return [q for q in found.quantities if isinstance(q, tuple) and q[:2] == name] if _is_spectrum(name) else [name]


def _impossible(found, quantity) -> bool:
    """Whether a covariance is given and is not one to use."""
    return not found.recommended(quantity) and bool((found.state(quantity, "own") == IntervalState.GIVEN).any())


def _groups_text(found, quantity) -> str:
    """How much of a quantity has a variance."""
    members = _members(found, quantity)
    live = [np.nan_to_num(found.average(q), nan=1.0) != 0 for q in members]
    given = [found.state(q) == IntervalState.GIVEN for q in members]
    if _is_spectrum(quantity):
        some, whole = sum(bool((a & b).any()) for a, b in zip(live, given)), sum(bool(a.any()) for a in live)
        own = sum(bool((found.state(q, "own") == IntervalState.GIVEN).any()) for q, b in zip(members, given) if not b.any())
        return f"{some} of {whole} incident groups" + f"; {own} more with what weighs it held fixed" * bool(own)
    null = int(found._null(quantity).sum())
    return f"{int((live[0] & given[0]).sum())} of {int(live[0].sum())} groups" + f", zero in {null}" * bool(null)


def _undeclared(source) -> list:
    """The reactions that are a sum and have no covariance, with the parts that have one and those that do not."""
    members, out = sumMembers(source.reactions), []

    def parts(total):
        inside = {q for p in members[total] for q in members.get(p, ())}
        for p in members[total]:
            if p not in inside:
                yield from (parts(p) if p in members and p not in source.quantities else (p,))

    for total in members:
        found = sorted(parts(total)) if total in source.reactions and total not in source.quantities else ()
        if any(p in source.quantities for p in found):
            out.append((total, [p for p in found if p in source.quantities], [p for p in found if p not in source.quantities]))
    return out


def _body(found) -> list:
    from .. import __version__

    source, blocks, notes = found._source, _Blocks(found), {}
    for name in blocks.names:
        notes[name] = list(dict.fromkeys(line for q in _members(found, name) for line in found.notes(q)))
    wrong = [name for name in blocks.names if any(_impossible(found, q) for q in _members(found, name))]
    absent = [mt for mt in source.reactions if mt not in source.quantities]
    share = blocks.counts / max(blocks.counts.sum(), 1)
    if not blocks.names:
        status, headline, detail = NOTE, "The evaluation gives no covariance", ""
    elif wrong:
        status, headline = WARN, "Some matrices of the evaluation are not to be used"
        detail = f"They have numbers that no covariance can have: {_list(wrong)}."
    elif share[1] or share[2] or absent:
        status, headline, detail = NOTE, "The evaluation does not give every covariance", ""
    else:
        status, headline, detail = PASS, "The evaluation gives every covariance of these quantities", ""
    detail += f" Where neither average is zero, {share[0]:.1%} of the entries of the matrix are given, {share[1]:.1%} are known in part and {share[2]:.1%} are not given." * bool(blocks.names)
    edges = found.edges
    out = ['<p class="eyebrow">kika \u00b7 covariance matrix of a nuclide</p>', f"<h1>{_e(source.name)}</h1>",
           f'<p class="sub">{edges.size - 1} groups, {_e(_span(edges[0], edges[-1]))} \u00b7 weight {_e(found._averages.weight.name)} \u00b7 '
           f"{source.temperature:g} K \u00b7 kika {_e(__version__)}</p>",
           f'<div class="verdict {"pass" if status == PASS else "warn" if status == WARN else "note"}">'
           f'<span class="mark">{_MARK[status]}</span><div><p class="big">{_e(headline)}</p><p>{_e(detail.strip())}</p></div></div>']
    if not blocks.names:
        return out
    out += ['<h2 id="kn-in">What is in the matrix</h2>', _quantities(found, blocks, wrong), *_null(found),
            '<h2 id="kn-pairs">Between quantities</h2>',
            "<p>A value known in part has what the evaluation gives, and leaves out what it does not. A value not given is <code>nan</code>, never zero. "
            "Point at a cell to see its Files and what is missing.</p>",
            pair_map({q: _names(q) for q in blocks.names}, blocks.states, blocks.says, _WORDS, left=260, top=110 if source.productions else 72),
            '<h2 id="kn-files">Where each part comes from</h2>', _by_file(blocks),
            '<h2 id="kn-missing">What is not in the matrix</h2>', *_missing(source, absent),
            '<h2 id="kn-whole">The matrix as a whole</h2>', *_whole(found)]
    lines = [("Groups", rounding_note(found.rounded))] * bool(found.rounded) + [(_names(q)[0], line) for q, those in notes.items() for line in those]
    if lines:
        out += ['<h2 id="kn-notes">Notes</h2>', f"<details><summary>{_many(len(lines), 'note')}</summary>",
                _html_table(("Quantity", "What to know"), lines, nowrap=(0,)), "</details>"]
    return out


def _quantities(found, blocks, wrong) -> str:
    rows = []
    for title, names in _kinds(found._source):
        for q in names:
            has = _groups_text(found, q)
            rows.append((title, _names(q)[0], "" if has.startswith("0 of") or not blocks.files[q, q] else _files_text(blocks.files[q, q]), has, _Raw("<b>not to be used</b>") if q in wrong else ""))
    return _html_table(("Kind", "Quantity", "Its variance comes from", "Has a variance in", ""), rows, nowrap=(0, 1), tall=len(rows) > 20)


def _null(found) -> list:
    count = sum(int(found._null(q).sum()) for q in found.quantities)
    if not count:
        return []
    return [f"<p>The evaluation gives a variance of zero to {_many(count, 'average')} above zero. Nothing can vary with them, so their covariance with any "
            "other is zero. The format does not say whether they have no uncertainty or it was not evaluated.</p>"]


def _by_file(blocks) -> str:
    rows = defaultdict(list)
    for (one, other), files in blocks.files.items():
        if one != other and files:
            rows[files].append((one, other))
    if not rows:
        return "<p>The evaluation relates no two of these quantities.</p>"
    table = []
    for files, pairs in sorted(rows.items()):
        by = defaultdict(list)
        for one, other in pairs:
            by[one].append(other)
        text = "; ".join(f"{_names(one)[1]} with {_list(others)}" for one, others in by.items())
        table.append((_files_text(files), _many(len(pairs), "pair"),
                      _Raw(f"<details><summary>show</summary>{_e(text)}</details>") if len(text) > 160 else text))
    used = sorted({f for files in blocks.files.values() for f in files})
    return ("<p>" + _e("; ".join(f"File {f}: {FILES[f]}" for f in used)) + ". Where there are several, their parts are added: "
            "the average of a coefficient, of a spectrum or of the neutrons per fission moves with the cross section that weighs it.</p>"
            + _html_table(("From", "", "Different quantities"), table, nowrap=(0, 1)))


def _missing(source, absent) -> list:
    out = []
    sums = _undeclared(source)
    if absent:
        out.append(f"<p>The evaluation has a cross section and no covariance of {_e(_list(absent))}.</p>")
    if sums:
        out += ["<p>These are the sum of others, some with a covariance. The evaluation does not say that theirs is the sum, and kika does not make it: "
                "use the parts.</p>",
                _html_table(("Sum", "Parts with a covariance", "Parts without"), [(_names(t)[0], _list(a), _list(b) or "none") for t, a, b in sums], nowrap=(0,))]
    if source.other_materials:
        by = defaultdict(set)
        for mt, material, _ in source.other_materials:
            by[str(material)].add(mt)
        out.append(f"<p>The evaluation gives {_many(len(source.other_materials), 'covariance')} with other materials, which need the cross sections of those. "
                   "<code>with_material</code> gives them, with the matrix of the other nuclide:</p>")
        out.append(_html_table(("Material", "Reactions of this one"), [(m, _list(sorted(mts))) for m, mts in sorted(by.items())], nowrap=(0,)))
    lines = [line for line in source.notes if "with other materials" not in line]
    if lines:
        out.append('<ul class="notes">' + "".join(f"<li>{_e(line)}</li>" for line in lines) + "</ul>")
    out.append("<p>The matrix is for one temperature. The averages at two temperatures come from the same data, so they are not independent, "
               "and their covariance is not here.</p>")
    return out


def _whole(found) -> list:
    names, without = found.quantities, ""
    if sum(map(found.size, names)) > LARGEST:
        names, without = [q for q in names if not _is_spectrum(q)], ", without the spectra"
    low, high = found.joint_eigenvalues(names)
    if not np.isfinite(high):
        return ["<p>No variance is above zero.</p>"]
    text = f"The correlations of all the quantities together{without}, with zero where nothing is given, have eigenvalues from {low:.3g} to {high:.3g}. "
    text += ("None is negative beyond the rounding of the numbers of a file, so it can be sampled." if low >= -ROUNDING * high else
             "Some are negative, so this is not the matrix of any set of variables: it cannot be sampled as it is, and a variance worked out with it can be "
             "wrong. It comes from what the evaluation gives or leaves out, and nothing is corrected here.")
    return [f"<p>{_e(text)}</p>"]
