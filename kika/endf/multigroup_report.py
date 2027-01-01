"""The page that goes with the covariance files of a run: what the evaluation does not give in them, and what is not to be used."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .._constants import MT_TO_REACTION
from .reconstruction_report import (
    _CSS, _MARK, NOTE, PASS, WARN, _count, _e, _energy, _html_table, _ranges_text, _Raw, _span, reaction_name,
)

__all__ = ["Contents", "Finding", "Other", "covariance_page", "groups_of", "in_short", "pair_map"]

#: What a group of a reaction, or a pair of reactions, has in the files.
CLOSED, GIVEN, MISSING, DOUBTFUL, PARTLY, ZERO = "closed", "given", "missing", "doubtful", "partly", "zero"

_GROUP_WORDS = {GIVEN: "given", DOUBTFUL: "in the file, not to be trusted", MISSING: "not given: zero in the file"}
_PAIR_WORDS = {GIVEN: "given", PARTLY: "given in part: the file has the part that is known",
               ZERO: "given, and zero", MISSING: "not given: zero in the file"}
_PAIR_SIGNS = {GIVEN: "●", PARTLY: "◐", ZERO: "0", MISSING: "×"}

_EXTRA_CSS = """
.kika-report svg.plot{display:block;margin:4px 0}
.kika-report svg.plot text{font-size:11px;fill:var(--muted)}
.kika-report svg.plot .axis{stroke:var(--line)}
.kika-report svg.plot .closed{fill:none}
.kika-report svg.plot .given,.kika-report .key .given{fill:var(--accent)}
.kika-report svg.plot .doubtful,.kika-report .key .doubtful{fill:var(--warn)}
.kika-report svg.plot .missing,.kika-report .key .missing{fill:var(--fail)}
.kika-report svg.map .cell{stroke:var(--bg);stroke-width:2;fill:var(--panel)}
.kika-report svg.map .cell.given{fill:var(--note-bg)}.kika-report svg.map .cell.partly{fill:var(--warn-bg)}
.kika-report svg.map .sign{text-anchor:middle;fill:var(--faint)}
.kika-report svg.map .sign.given{fill:var(--accent)}.kika-report svg.map .sign.partly{fill:var(--warn)}
.kika-report .key{display:flex;flex-wrap:wrap;gap:4px 18px;margin:6px 0;font-size:13px;color:var(--muted)}
.kika-report .key b{color:var(--fg)}.kika-report .key svg{vertical-align:-1px;margin-right:6px}
.kika-report .wrap.figure{padding:8px 10px}
"""


class Finding(NamedTuple):
    """Something to look at before the matrices are used."""

    reaction: int
    low: float
    high: float
    title: str
    text: str


class Other(NamedTuple):
    """What there is between two nuclides of the files: the reactions of each and whose evaluation it is from."""

    names: Tuple[str, str]
    pairs: List[Tuple[int, int, str]]
    notes: List[str]


@dataclass
class Contents:
    """What the matrix files of one temperature have, and what they do not.

    Attributes
    ----------
    temperature : float
        In K.
    edges : ndarray
        The groups, in eV.
    groups : dict
        ``{mt: [state of each group]}`` of the reactions in the files.
    pairs : dict
        ``{(mt, mt): state}``.
    absent : list
        The reactions of the table of averages that the files do not have.
    findings : list of Finding
    notes : list of str
    tapes : list of Tape
        Those of Files 34, 35 and 40 (:class:`~kika.endf.multigroup_tapes.Tape`).
    untaped : list of str
        What the evaluation gives of those Files and no tape has; None if no tape was asked for.
    stated_with : list
        ``(mt, material, mt)`` of the covariances that the evaluation gives with other materials.
    others : list of Other
        What there is between each two of the nuclides in the files.
    """

    temperature: float
    edges: np.ndarray
    groups: Dict[int, List[str]] = field(default_factory=dict)
    pairs: Dict[Tuple[int, int], str] = field(default_factory=dict)
    absent: List[int] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    tapes: list = field(default_factory=list)
    untaped: Optional[List[str]] = None
    stated_with: List[Tuple[int, str, int]] = field(default_factory=list)
    others: List[Other] = field(default_factory=list)


def groups_of(edges, states: Sequence[str], wanted: str) -> List[Tuple[float, float]]:
    """The bounds of each run of neighbouring groups in one state."""
    where = np.array([s == wanted for s in states], dtype=int)
    ends = np.flatnonzero(np.diff(np.r_[0, where, 0]))
    return [(float(edges[a]), float(edges[b])) for a, b in zip(ends[::2], ends[1::2])]


def _many(count: int, thing: str) -> str:
    return f"{_count(count)} {thing}{'' if count == 1 else 's'}"


def _name(mt: int) -> str:
    label = reaction_name(mt, MT_TO_REACTION)
    return f"MT{mt} {label}" if label else f"MT{mt}"


def in_short(contents: Sequence[Contents]) -> Optional[str]:
    """What is serious, in one sentence for the screen; None if nothing is."""
    by_title: Dict[str, set] = {}
    for one in contents:
        for found in one.findings:
            by_title.setdefault(found.title, set()).add(found.reaction)
    out = [f"{title[0].lower()}{title[1:]}: {_ranges_text(mts).replace(' + ', ', ')}" for title, mts in by_title.items()]
    for what, text in (("serious", "no covariance in some groups, zero in the tape"), ("wrong", "wrong in the evaluation, not recommended")):
        files = sorted({tape.file for one in contents for tape in one.tapes if getattr(tape, what)})
        if files:
            out.append(f"{text}: " + ", ".join(f"File {mf}" for mf in files))
    return "; ".join(out) or None


def _temperatures(values) -> str:
    return ", ".join(f"{T:g}" for T in values) + " K"


def _alike(contents, what) -> list:
    """The temperatures grouped by the same value of *what*: ``[(temperatures, first of them)]``."""
    out: list = []
    for one in contents:
        for temperatures, first in out:
            if what(first) == what(one):
                temperatures.append(one.temperature)
                break
        else:
            out.append(([one.temperature], one))
    return out


def _energies(ranges) -> str:
    if len(ranges) > 4:
        return f"{len(ranges)} ranges between {_span(ranges[0][0], ranges[-1][1])}"
    return ", ".join(_span(low, high) for low, high in ranges)


def _findings_table(contents) -> str:
    rows: Dict[tuple, list] = {}
    for one in contents:
        ranges: Dict[tuple, list] = {}
        for found in one.findings:
            ranges.setdefault((found.reaction, found.title, found.text), []).append((found.low, found.high))
        for (mt, title, text), where in ranges.items():
            rows.setdefault((mt, tuple(where), title, text), []).append(one.temperature)
    several = len(contents) > 1
    head = ("Reaction", "Energies", "What", "Why") + (("Temperatures",) if several else ())
    return _html_table(head, [(_name(mt), _energies(where), _Raw(f"<b>{_e(title)}</b>"), text) + ((_temperatures(Ts),) if several else ())
                              for (mt, where, title, text), Ts in rows.items()], nowrap=(0,))


def _swatch(css: str) -> str:
    return f'<svg width="12" height="12"><rect class="{css}" width="12" height="12" rx="2"/></svg>'


def _strips(one: Contents) -> str:
    """A line per reaction over the energy, coloured by what the files have."""
    left, width, row, top = 150, 1080, 18, 6
    ends = np.log10(np.maximum(one.edges, 1e-5))
    first, span = ends[0], ends[-1] - ends[0]

    def x(e):
        return left + (np.log10(max(e, 1e-5)) - first) / span * (width - left - 10)

    bottom = top + row * len(one.groups)
    out = []
    for k in range(int(np.ceil(first)), int(np.floor(ends[-1])) + 1, 2 if span > 7 else 1):
        out.append(f'<line class="axis" x1="{x(10.0 ** k):.1f}" x2="{x(10.0 ** k):.1f}" y1="{top}" y2="{bottom}"/>'
                   f'<text x="{x(10.0 ** k):.1f}" y="{bottom + 14}" text-anchor="middle">{_e(_energy(10.0 ** k))}</text>')
    for i, (mt, states) in enumerate(one.groups.items()):
        y = top + i * row
        out.append(f'<text x="{left - 8}" y="{y + 13}" text-anchor="end">{_e(_name(mt))}</text>')
        for state in _GROUP_WORDS:
            for low, high in groups_of(one.edges, states, state):
                out.append(f'<rect class="{state}" x="{x(low):.1f}" y="{y + 4}" width="{max(x(high) - x(low), 2):.1f}" height="{row - 8}" rx="2">'
                           f"<title>{_e(_name(mt))}, {_e(_span(low, high))}: {_e(_GROUP_WORDS[state])}</title></rect>")
    key = "".join(f"<span>{_swatch(state)}{_e(words)}</span>" for state, words in _GROUP_WORDS.items()
                  if any(state in states for states in one.groups.values()))
    return (f'<div class="key">{key}<span>blank: the group average is zero</span></div><div class="wrap figure">'
            f'<svg class="plot" width="{width}" height="{bottom + 22}" role="img" aria-label="What each reaction has over the energy">'
            + "".join(out) + "</svg></div>")


def _map(one: Contents) -> str:
    """A cell per pair of reactions."""
    return pair_map({mt: (_name(mt), f"MT{mt}") for mt in one.groups}, one.pairs, lambda pair: _PAIR_WORDS[one.pairs[pair]], _PAIR_WORDS)


def pair_map(names: Dict[object, Tuple[str, str]], pairs: Dict[tuple, str], says: Callable, words: Dict[str, str], left: int = 150, top: int = 56) -> str:
    """A cell per pair of quantities.

    Parameters
    ----------
    names : dict
        The name of each quantity and the short one.
    pairs : dict
        The state of each pair, the first as they come in *names*.
    says : callable
        What to say of a pair.
    words : dict
        What each state is.
    left, top : int
        The room for the names, in pixels.
    """
    size = 24 if len(names) <= 25 else 16
    out = []
    for i, (mt, (name, short)) in enumerate(names.items()):
        y, across = top + i * size, left + i * size + size / 2
        out.append(f'<text x="{left - 8}" y="{y + size / 2 + 4:.0f}" text-anchor="end">{_e(name)}</text>'
                   f'<text transform="translate({across + 4:.0f} {top - 6}) rotate(-90)">{_e(short)}</text>')
        for j, other in enumerate(names):
            pair = (mt, other) if i <= j else (other, mt)
            state = pairs[pair]
            at = left + j * size
            out.append(f'<g><title>{_e(name)} and {_e(names[other][0])}: {_e(says(pair))}</title>'
                       f'<rect class="cell {state}" x="{at}" y="{y}" width="{size}" height="{size}" rx="4"/>'
                       f'<text class="sign {state}" x="{at + size / 2:.0f}" y="{y + size / 2 + 4:.0f}">{_PAIR_SIGNS[state]}</text></g>')
    there = set(pairs.values())
    key = "".join(f"<span><b>{_PAIR_SIGNS[s]}</b> {_e(text)}</span>" for s, text in words.items() if s in there)
    return (f'<div class="key">{key}</div><div class="wrap figure"><svg class="plot map" width="{left + size * len(names) + 10}" '
            f'height="{top + size * len(names) + 6}" role="img" aria-label="The pairs of reactions">' + "".join(out) + "</svg></div>")


def _pairs_text(one: Contents) -> str:
    across = {pair: state for pair, state in one.pairs.items() if pair[0] != pair[1]}
    if not across:
        return ""
    lost = {s: [p for p, state in across.items() if state == s] for s in (MISSING, PARTLY)}
    if not any(lost.values()):
        return "<p>The evaluation gives the covariance between every two of these reactions.</p>"
    out = [f"<p>Of the {_many(len(across), 'pair')} of different reactions, the evaluation does not give the covariance of {_count(len(lost[MISSING]))}"
           + (f" and gives only a part of that of {_count(len(lost[PARTLY]))}" if lost[PARTLY] else "")
           + ". What is missing is taken as zero, which can make the uncertainty of a result larger or smaller.</p>"]
    for state, pairs in lost.items():
        if pairs:
            rows = [(_name(mt), _ranges_text([q for p, q in pairs if p == mt]).replace(" + ", ", ")) for mt in dict.fromkeys(p for p, _ in pairs)]
            out.append(f"<details><summary>{_many(len(pairs), 'pair')} {_e(_PAIR_WORDS[state])}</summary>"
                       + _html_table(("Reaction", "With"), rows, nowrap=(0,)) + "</details>")
    return "".join(out)


def _tapes(contents) -> List[str]:
    """What each tape of Files 34, 35 and 40 has and does not, and what is in none."""
    if all(one.untaped is None for one in contents):
        return ["<p>The files have cross sections and neutrons per fission (Files 31, 32 and 33). Covariances of angular distributions (File 34), "
                "of energy distributions (File 35) and of the production of nuclides (File 40) are not in them: the format <code>covfil</code> "
                "writes those as tapes of their own.</p>"]
    out = []
    if any(one.tapes for one in contents):
        rows = [(_Raw(f"<code>{_e(tape.name)}</code>"), f"{tape.title[0].upper()}{tape.title[1:]} (File {tape.file})", _energies(tape.zero) if tape.zero else "none",
                 _Raw("<br>".join(_e(f"{note[0].upper()}{note[1:]}.") for note in tape.notes))) for one in contents for tape in one.tapes]
        out.append("<p>NJOY's ERRORR writes these Files apart, and so are they here. Each tape has the covariance of its own File. "
                   "The covariance between two tapes, and with the matrices above, is in none of them."
                   + (" What the weight of an average adds is said at the first temperature." if len(contents) > 1 else "") + "</p>"
                   + _html_table(("Tape", "What it has", "Not given: zero in the tape", "To know"), rows, nowrap=(0,)))
    untaped = list(dict.fromkeys(line for one in contents for line in one.untaped or ()))
    if untaped:
        out.append("<p>The evaluation has this too, and no tape does:</p><ul class=\"notes\">"
                   + "".join(f"<li>{_e(line[0].upper() + line[1:])}</li>" for line in untaped) + "</ul>")
    return out or ["<p>The evaluation has no covariance of angular distributions, of energy distributions or of the production of nuclides "
                   "(Files 34, 35 and 40).</p>"]


def _with_others(contents) -> List[str]:
    """The covariances with other materials: those in the files, and those that the evaluation gives and the files do not have."""
    first, out = contents[0], []
    several = len(first.others) > 1
    for other in first.others:
        if several:
            out.append(f"<h3>{_e(' and '.join(other.names))}</h3>")
        if other.pairs:
            out += [f"<p>Between {_e(' and '.join(other.names))}, the evaluations state these covariances. What is stated of two reactions reaches the sums "
                    "they are in and the neutrons per fission, and those matrices are in the files too. Any other pair is taken as independent, and the files do not have it.</p>",
                    _html_table((*(f"Reaction of {name}" for name in other.names), "From the evaluation of"),
                                [(_name(p), _name(q), name) for p, q, name in other.pairs], nowrap=(0, 1))]
        notes = list(dict.fromkeys(note for one in contents for there in one.others if there.names == other.names for note in there.notes))
        if notes:
            out.append('<ul class="notes">' + "".join(f"<li>{_e(line[0].upper() + line[1:])}.</li>" for line in notes) + "</ul>")
    if first.others:
        out.append("<p>COVERX and BOXER files have the matrices of every nuclide. A COVFIL tape is of the nuclide whose run writes it: it has "
                   "the matrices of that one, and with the others only what its own evaluation states.</p>")
    left: Dict[str, set] = {}
    for mt, material, _ in first.stated_with:
        if material not in {name for other in first.others for name in other.names}:
            left.setdefault(material, set()).add(mt)
    if left:
        out += ["<p>The evaluation gives covariances with these materials too, and the files do not have them. They need the cross sections of the other: "
                "<code>write_multigroup</code> takes its run in <code>with_materials</code>.</p>",
                _html_table(("Material", "Reactions of this one"), [(m, ", ".join(_name(mt) for mt in sorted(mts))) for m, mts in sorted(left.items())], nowrap=(0,))]
    return out


def _sections(contents, what, draw) -> List[str]:
    alike = _alike(contents, what)
    return [(f"<h3>{_e(_temperatures(Ts))}</h3>" if len(alike) > 1 else "") + draw(one) for Ts, one in alike]


def covariance_page(contents: Sequence[Contents], *, name: str, subtitle: str, files: Sequence[Tuple[str, float]]) -> str:
    """The page as one HTML document.

    Parameters
    ----------
    contents : sequence of Contents
        One per temperature.
    name : str
        The nuclide.
    subtitle : str
        The evaluation, the groups and the flux.
    files : sequence of (str, float)
        Each matrix file and its temperature.

    Returns
    -------
    str
    """
    from .. import __version__

    short, sections = in_short(contents), any(one.groups for one in contents)
    missing, partly = ({pair for one in contents for pair, state in one.pairs.items() if state == s} for s in (MISSING, PARTLY))
    absent = sorted({mt for one in contents for mt in one.absent})
    notes = list(dict.fromkeys(line for one in contents for line in one.notes))
    if short:
        status, headline = WARN, "Read this before you use the matrices"
        detail = f"{short[0].upper()}{short[1:]}."
    elif missing or partly or absent:
        status, headline = NOTE, "The evaluation does not give every covariance"
        detail = " ".join([f"No covariance is given between the reactions of {_many(len(missing), 'pair')}."] * bool(missing)
                          + [f"Between those of {_many(len(partly), 'pair')} only a part is given."] * bool(partly)
                          + [f"Not in the files: {_many(len(absent), 'reaction')}."] * bool(absent))
    else:
        status, headline, detail = PASS, "The evaluation gives every covariance of these reactions", ""
    findings, others = any(one.findings for one in contents), _with_others(contents)
    toc = [("findings", "What to look at")] * findings + [("energies", "Over the energy"), ("pairs", "Between reactions")] * sections \
        + [("absent", "Not in the matrices"), ("tapes", "Files 34, 35 and 40")] + [("others", "Other materials")] * bool(others) + [("notes", "Notes")] * bool(notes) + [("files", "Files")]
    out = ['<p class="eyebrow">kika · covariance of the group averages</p>', f"<h1>{_e(name)}</h1>",
           f'<p class="sub">{_e(subtitle)} · {_e(_temperatures(one.temperature for one in contents))} · kika {_e(__version__)} · '
           f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC</p>",
           f'<div class="verdict {"pass" if status == PASS else "warn" if status == WARN else ""} {"note" if status == NOTE else ""}">'
           f'<span class="mark">{_MARK[status]}</span><div><p class="big">{_e(headline)}</p><p>{_e(detail)}</p></div></div>',
           "<p>A matrix file cannot say that a covariance is unknown. Where the evaluation gives none, the file has a <b>zero</b>. "
           "It does not mean that the uncertainty is small.</p>",
           '<nav class="toc">' + "".join(f'<a href="#kc-{a}">{_e(t)}</a>' for a, t in toc) + "</nav>"]
    if findings:
        out += ['<h2 id="kc-findings">What to look at</h2>', _findings_table(contents)]
    if sections:
        out += ['<h2 id="kc-energies">Over the energy</h2>', '<p class="lead">The variance of each reaction in the files.</p>',
                *_sections(contents, lambda one: one.groups, _strips),
                '<h2 id="kc-pairs">Between reactions</h2>',
                *_sections(contents, lambda one: one.pairs, lambda one: _pairs_text(one) + _map(one))]
    out.append('<h2 id="kc-absent">Not in the matrices</h2>')
    if absent:
        out.append(f"<p>The evaluation gives no covariance of {_e(_ranges_text(absent).replace(' + ', ', '))}, so the matrices do not have "
                   f"{'them' if len(absent) > 1 else 'it'}. The table of averages does.</p>")
    else:
        out.append("<p>Every reaction with an average has a covariance.</p>")
    out += ['<h2 id="kc-tapes">Files 34, 35 and 40</h2>', *_tapes(contents)]
    if others:
        out += ['<h2 id="kc-others">Other materials</h2>', *others]
    if notes:
        out.append('<h2 id="kc-notes">Notes</h2><ul class="notes">' + "".join(f"<li>{_e(line)}</li>" for line in notes) + "</ul>")
    out += ['<h2 id="kc-files">Files</h2>',
            _html_table(("File", "Temperature"), [(_Raw(f"<code>{_e(f)}</code>"), f"{T:g} K") for f, T in files])]
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="color-scheme" content="light dark"><title>{_e(name)}: covariance of the group averages</title></head>'
            f'<body style="margin:0;background:Canvas"><style>{_CSS}{_EXTRA_CSS}</style><div class="kika-report">'
            + "\n".join(out) + "</div></body></html>\n")
