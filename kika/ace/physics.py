"""Whether the numbers of a neutron ACE table can be what they say they are.

:func:`examine` goes over a table, one read from a file or one about to be
written, and answers a short list of questions (:data:`QUESTIONS`): are the
cross sections positive, does the total equal its parts, is every probability
table a probability, does an emitted neutron ever come out with less than no
energy. It compares the table with itself and with physics, never with the
evaluation it was made from: a table can pass here and still carry a defect its
evaluation has (an outgoing energy the reaction cannot give, for instance, which
the data checks of :func:`kika.check` look for).

A problem is ``"broken"`` where a transport code cannot use the number (a
probability below zero, a cumulative that goes down, a value that is not a
number), and ``"doubtful"`` where it can, and the value is not physical (a
negative cross section, which some evaluations have).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from kika.ace.contract import Issue

__all__ = ["QUESTIONS", "BROKEN", "DOUBTFUL", "Answer", "examine"]

BROKEN, DOUBTFUL = "broken", "doubtful"

#: What is asked of a table, in order: ``id -> (what holds when it is right, level of a problem)``.
QUESTIONS = {
    "numbers": ("every value is a finite number", BROKEN),
    "grid": ("the energies are positive and ascend", BROKEN),
    "cross_sections": ("no cross section or yield is negative", DOUBTFUL),
    "total": ("the total is the sum of its reactions", DOUBTFUL),
    "thresholds": ("no level is excited below its threshold", DOUBTFUL),
    "nubar": ("the neutrons per fission are positive", DOUBTFUL),
    "probabilities": ("every table of cosines and outgoing energies is a probability", BROKEN),
    "unresolved": ("the unresolved-range tables are probabilities, with no negative value", BROKEN),
    "heating": ("the heating is not negative", DOUBTFUL),
}

#: The total against the sum of its reactions, relative.
TOTAL_TOLERANCE = 1.0e-6
#: A cumulative against 0 and 1 at its ends, and against the integral of its density.
CUMULATIVE_ENDS, CUMULATIVE_INTEGRAL = 1.0e-6, 1.0e-5
#: Rounding of a cosine at -1 or 1, and of a cumulative that should not go down.
COSINE_SLACK, CUMULATIVE_SLACK = 1.0e-9, 1.0e-10
#: Negative heating below this share of the incident energy is the rounding of an energy balance.
HEATING_SHARE = 1.0e-3
#: Below this energy (MeV) a neutron can take energy from the gas, and a negative heating is right.
HEATING_FROM = 1.0e-6
#: A threshold against the energy where the cross section starts, relative.
THRESHOLD_SLACK = 1.0e-6

#: Sums ACE may list beside their parts: they count once.
_PARTS = {4: range(51, 92), 16: range(875, 892), 18: (19, 20, 21, 38), 103: range(600, 650), 104: range(650, 700),
          105: range(700, 750), 106: range(750, 800), 107: range(800, 850)}


@dataclass
class Answer:
    """The answer to one question about a table.

    Attributes
    ----------
    id : str
        The question, a key of :data:`QUESTIONS`.
    checked : int
        How many things were looked at (values, reactions or tables, by question).
    issues : list of ~kika.ace.contract.Issue
        What is wrong, one per reaction and kind of problem, at its worst place.
    level : str
        ``"broken"`` or ``"doubtful"``: how much a problem here matters.
    """

    id: str
    checked: int = 0
    issues: List[Issue] = field(default_factory=list)

    @property
    def level(self) -> str:
        return QUESTIONS[self.id][1]

    @property
    def ok(self) -> bool:
        return not self.issues


def examine(ace) -> List[Answer]:
    """Ask a neutron ACE table every question that applies to it.

    Parameters
    ----------
    ace : ~kika.ace.classes.ace.Ace
        A continuous-energy neutron table whose blocks agree with each other
        (:func:`kika.ace.contract.structure_issues` is empty).

    Returns
    -------
    list of Answer
        In the order of :data:`QUESTIONS`. A question with nothing to look at (no
        fission, no unresolved range) is left out.
    """
    answers: Dict[str, Answer] = {k: Answer(k) for k in QUESTIONS}
    _numbers(ace, answers["numbers"])
    _grid(ace, answers["grid"])
    _crossSections(ace, answers["cross_sections"])
    _total(ace, answers["total"])
    _thresholds(ace, answers["thresholds"])
    _nubar(ace, answers["nubar"])
    _distributions(ace, answers["probabilities"])
    _unresolved(ace, answers["unresolved"])
    _heating(ace, answers["heating"])
    return [a for a in answers.values() if a.checked]


def _array(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _ascends(x, strict=False) -> bool:
    d = np.diff(_array(x))
    return bool(np.all(d > 0) if strict else np.all(d >= 0))


def _numbers(ace, answer):
    if ace.xss_data is not None:
        values = _array(ace.xss_data)[1:]
        answer.checked = values.size
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            answer.issues.append(Issue("XSS", f"word {bad[0] + 1}", f"{bad.size} values are not finite numbers"))


def _grid(ace, answer):
    e = _array(ace.esz_block.energies)
    answer.checked = e.size
    if not _ascends(e):
        answer.issues.append(Issue("ESZ", "", "energy grid not ascending"))
    if e.size and not e[0] > 0:
        answer.issues.append(Issue("ESZ", "", f"energy grid starts at {e[0]:.3g} MeV"))


def _reactions(ace):
    return ace.cross_section.reaction.items() if ace.cross_section else ()


def _crossSections(ace, answer):
    grid = _array(ace.esz_block.energies)

    def look(block, where, values, energies, what="negative cross section"):
        a = _array(values)
        answer.checked += a.size
        if a.size and a.min() < 0:
            k = int(a.argmin())
            at = f" at {energies[k]:.6g} MeV" if k < len(energies) else ""
            answer.issues.append(Issue(block, where, f"{what} (min {a.min():.3g}{at}, {int((a < 0).sum())} points)"))

    for name in ("total_xs", "absorption_xs", "elastic_xs"):
        look("ESZ", name, getattr(ace.esz_block, name), grid, "negative values")
    for mt, r in _reactions(ace):
        look("SIG", f"MT={mt}", r._xs_entries, grid[r.energy_idx:])
    produced = [("SIGP", "", getattr(ace.photon_production_xs, "cross_sections", None) or {})]
    for i, table in (getattr(ace.particle_production_xs, "particle_cross_sections", None) or {}).items():
        produced.append(("SIGH", f"particle {i} ", table))
    for block, prefix, table in produced:
        for mt, r in table.items():
            if hasattr(r, "yields"):
                look(block, f"{prefix}MT={mt}", r.yields, _array(r.energies), "negative yield")
            else:
                look(block, f"{prefix}MT={mt}", r.cross_sections, grid[max(int(r.energy_grid_index) - 1, 0):])


def _total(ace, answer):
    reactions = dict(_reactions(ace))
    total, summed = _array(ace.esz_block.total_xs), _array(ace.esz_block.elastic_xs).copy()
    answer.checked = total.size
    for mt, r in reactions.items():
        if mt in (1, 2, 3, 27, 101) or 201 <= mt < 600 or mt >= 900:
            continue                                    # sums and response functions
        if any(p in reactions for p in _PARTS.get(mt, ())):
            continue
        a = _array(r._xs_entries)
        summed[r.energy_idx:r.energy_idx + a.size] += a
    off = np.abs(total - summed)
    share = off / np.where(total != 0, np.abs(total), 1.0)
    bad = share > TOTAL_TOLERANCE
    if np.any(bad):
        k = int(np.argmax(share))
        answer.issues.append(Issue(
            "ESZ", "total_xs", f"differs from the sum of its reactions at {int(bad.sum())} energies, by up to "
                               f"{100 * share[k]:.2g} % at {_array(ace.esz_block.energies)[k]:.6g} MeV"))


def _thresholds(ace, answer):
    ed, grid = ace.energy_distributions, _array(ace.esz_block.energies)
    reactions = dict(_reactions(ace))
    for mt, laws in (ed.incident_neutron.items() if ed is not None else ()):
        for law in laws:
            if law.law != 3 or mt not in reactions:
                continue
            r = reactions[mt]
            open_ = np.flatnonzero(_array(r._xs_entries) > 0)
            answer.checked += 1
            if open_.size:
                first = grid[r.energy_idx + open_[0]]
                if first < law.aplusoaabsq * (1 - THRESHOLD_SLACK):
                    answer.issues.append(Issue(
                        "DLW", f"MT={mt}", f"the cross section is not zero at {first:.7g} MeV, below the "
                                           f"{law.aplusoaabsq:.7g} MeV where the emitted neutron has energy"))


def _nubar(ace, answer):
    nu = ace.nubar
    if nu is None or not nu.has_nubar:
        return
    for name in ("prompt", "total", "delayed"):
        data = getattr(nu, name, None)
        table = getattr(data, "tabulated", None)
        if table is None or not len(table.nubar_values):
            continue
        values = _array(table.nubar_values)
        answer.checked += values.size
        if values.min() < 0 or name != "delayed" and values.min() <= 0:
            answer.issues.append(Issue("NU", name, f"values down to {values.min():.3g}"))
        if not _ascends(table.energies):
            answer.issues.append(Issue("NU", name, "energies not ascending"))


# ------------------------------------------------------------------ probability tables

class _Tables:
    """Many tables of ``x``, density and cumulative end to end, to look at all of them at once."""

    def __init__(self, x, pdf, cdf, sizes, intt, lines=None):
        self.x, self.pdf, self.cdf = x, pdf, cdf
        self.sizes = np.asarray(sizes, dtype=np.int64)
        self.intt = np.asarray(intt, dtype=np.int64)
        self.first = np.concatenate(([0], np.cumsum(self.sizes)[:-1])).astype(np.int64)
        self.last = self.first + self.sizes - 1
        self.table = np.repeat(np.arange(self.sizes.size), self.sizes)
        self.lines = np.zeros_like(self.sizes) if lines is None else np.asarray(lines, dtype=np.int64)

    @classmethod
    def of(cls, tables, x="e_out"):
        """From dicts with *x*, ``pdf`` and ``cdf``."""
        tables = [t for t in tables if len(t["cdf"])]
        if not tables:
            return None
        join = lambda k: np.concatenate([_array(t[k]) for t in tables])  # noqa: E731
        return cls(join(x), join("pdf"), join("cdf"), [len(t["cdf"]) for t in tables],
                   [int(t.get("intt", t.get("jj", 2)) or 1) for t in tables],
                   [int(t.get("n_discrete", 0) or 0) for t in tables])

    @classmethod
    def inXss(cls, xss, starts, sizes, intt):
        """From tables stored in *xss* as x, density and cumulative, one after the other."""
        starts, sizes = np.asarray(starts, dtype=np.int64), np.asarray(sizes, dtype=np.int64)
        if not sizes.size:
            return None
        offset = np.concatenate(([0], np.cumsum(sizes)[:-1]))
        where = np.repeat(starts - offset, sizes) + np.arange(sizes.sum())
        step = np.repeat(sizes, sizes)
        values = np.asarray(xss, dtype=float)
        return cls(values[where], values[where + step], values[where + 2 * step], sizes, intt)

    def problems(self, cosine=False):
        """``[(what is wrong, tables it happens in, worst table)]``."""
        out = []

        def say(message, value, bad, table):
            if np.any(bad):
                k = int(np.argmax(np.where(bad, value, -np.inf)))
                out.append((message.format(value[k]), int(np.unique(table[bad]).size), int(table[k])))

        x, p, c, t = self.x, self.pdf, self.cdf, self.table
        say("a probability of -{:.3g}", -p, p < 0, t)
        starts, ends = c[self.first], c[self.last]
        # The lines of a discrete spectrum come first: its cumulative starts at the first line's weight.
        plain = self.lines == 0
        each = np.arange(self.sizes.size)
        say("a cumulative that starts {:.3g} away from 0", np.abs(starts), plain & (np.abs(starts) > CUMULATIVE_ENDS), each)
        say("a cumulative that ends {:.3g} away from 1", np.abs(ends - 1), np.abs(ends - 1) > CUMULATIVE_ENDS, each)
        if cosine:
            beyond = np.abs(x) - 1
            say("a cosine {:.3g} beyond -1 or 1", beyond, beyond > COSINE_SLACK, t)
        else:
            say("an outgoing energy of -{:.3g} MeV", -x, x < 0, t)
        if x.size < 2:
            return out
        inside = t[1:] == t[:-1]
        position = np.arange(x.size) - self.first[t]
        dc = np.diff(c)
        say("a cumulative that goes down by {:.3g}", -dc, inside & (dc < -CUMULATIVE_SLACK), t[1:])
        # Between two points of the continuum, the cumulative grows by the density's integral.
        continuum = inside & (position[1:] > self.lines[t[1:]])
        dx = np.diff(x)
        say("abscissae that go back by {:.3g}", -dx, continuum & (dx < 0), t[1:])
        histogram = self.intt[t[1:]] == 1
        area = np.where(histogram, p[:-1], 0.5 * (p[:-1] + p[1:])) * dx
        gap = np.where(continuum, area - dc, 0.0)
        # the error of a table is that of its cumulative, not of one interval
        run = np.cumsum(np.concatenate(([0.0], gap)))
        run = np.abs(run - run[self.first][t])
        say("a cumulative {:.3g} away from the integral of its density", run, run > CUMULATIVE_INTEGRAL, t)
        return out


def _distributions(ace, answer):
    def report(block, where, tables, energies, cosine=False):
        if tables is None:
            return
        answer.checked += tables.sizes.size
        for message, count, worst in tables.problems(cosine):
            at = f" (at {float(energies[worst]):.6g} MeV)" if energies is not None and worst < len(energies) else ""
            answer.issues.append(Issue(block, where, f"{message}{at}, in {count} of {tables.sizes.size} tables"))

    ad = ace.angular_distributions
    if ad is not None:
        dists = [("AND", "elastic", ad.elastic)] + [("AND", f"MT={m}", d) for m, d in ad.incident_neutron.items()]
        dists += [("ANDP", f"MT={m}", d) for m, d in ad.photon_production.items()]
        for i, p in enumerate(ad.particle_production or []):
            dists += [("ANDH", f"particle {i + 1} MT={m}", d) for m, d in p.items()]
        for block, where, d in dists:
            _angular(block, where, d, report, answer)
    ed = ace.energy_distributions
    if ed is not None:
        chains = [("DLW", f"MT={m}", c) for m, c in ed.incident_neutron.items()]
        chains += [("DLWP", f"MT={m}", c) for m, c in ed.photon_production.items()]
        for i, p in enumerate(ed.particle_production or []):
            chains += [("DLWH", f"particle {i + 1} MT={m}", c) for m, c in p.items()]
        chains += [("DNED", f"group {g + 1}", c) for g, c in enumerate(ed.delayed_neutron)]
        for block, where, chain in chains:
            for law in chain:
                _law(block, where, law, report, answer)


def _angular(block, where, d, report, answer):
    forms = list(getattr(d, "energy_forms", None) or [])
    energies = _array(getattr(d, "_energies", []))
    if energies.size and not _ascends(energies):
        answer.issues.append(Issue(block, where, "incident energies not ascending"))
    tabulated = [k for k, form in enumerate(forms) if form == "tabulated"]
    if tabulated:
        join = lambda name: np.concatenate([_array(getattr(d, name)[k]) for k in tabulated])  # noqa: E731
        report(block, where, _Tables(join("_cosine_grid"), join("_pdf"), join("_cdf"),
                                     [len(d._cdf[k]) for k in tabulated],
                                     [int(d.interpolation[k]) or 1 for k in tabulated]), energies[tabulated], True)
    for k, form in enumerate(forms):
        if form == "equiprobable":
            bins = getattr(d, "_cosine_bins", None)
            mu = _array(bins[k] if bins else d._cosine_grid[k])
            answer.checked += 1
            if mu[0] < -1 - COSINE_SLACK or mu[-1] > 1 + COSINE_SLACK or not _ascends(mu):
                answer.issues.append(Issue(block, f"{where} E#{k + 1}", "equiprobable cosines not ascending in [-1, 1]"))


def _law(block, where, law, report, answer):
    from kika.ace.parsers.laws.law_61 import _AngularTables

    say = lambda message: answer.issues.append(Issue(block, where, f"LAW={law.law} {message}"))  # noqa: E731
    p = _array(law.applicability_probabilities)
    if p.size and (p.min() < 0 or p.max() > 1 + 1e-9):
        say("probability outside [0, 1]")
    energies = _array(getattr(law, "incident_energies", None) if getattr(law, "incident_energies", None) is not None
                      else [])
    if energies.size and not _ascends(energies):
        say("incident energies not ascending")
    tables = [t for t in getattr(law, "distributions", None) or [] if isinstance(t, dict) and "cdf" in t]
    if tables:
        report(block, f"{where} LAW={law.law}", _Tables.of(tables), energies)
        r = [_array(t["r"]) for t in tables if "r" in t]
        if r:
            r = np.concatenate(r)
            if r.min() < -1e-9 or r.max() > 1 + 1e-9:
                say(f"pre-compound fraction from {r.min():.3g} to {r.max():.3g}, outside [0, 1]")
    nested = getattr(law, "angular_tables", None)
    if nested is not None and len(nested):
        if isinstance(nested, _AngularTables):
            _, jj, sizes, starts = nested._where
            found = _Tables.inXss(nested._xss, starts, sizes, np.where(np.asarray(jj) == 0, 1, jj))
        else:
            found = _Tables.of(nested, "cosines")
        report(block, f"{where} LAW={law.law} cosines", found, None, True)


def _unresolved(ace, answer):
    urr = ace.unresolved_resonance
    if urr is None or not urr.has_data:
        return
    if not _ascends(urr.energies):
        answer.issues.append(Issue("UNR", "", "energies not ascending"))
    for table in urr.tables:
        answer.checked += 1
        c = _array(table.cumulative_probabilities)
        where = f"{table.energy:.6g} MeV"
        if c.size and (c[0] < 0 or not _ascends(c) or abs(c[-1] - 1) > CUMULATIVE_ENDS):
            answer.issues.append(Issue("UNR", where, "the cumulative does not grow from 0 to 1"))
        for name in ("total_xs", "elastic_xs", "fission_xs", "capture_xs"):
            a = _array(getattr(table, name))
            if a.size and a.min() < 0:
                answer.issues.append(Issue("UNR", where, f"{name[:-3]} down to {a.min():.3g}"))


def _heating(ace, answer):
    e, h = _array(ace.esz_block.energies), _array(ace.esz_block.heating_numbers)
    if not np.any(h):
        return                                          # a table without heating
    answer.checked = h.size
    bad = (e >= HEATING_FROM) & (h < -HEATING_SHARE * e)
    if np.any(bad):
        k = int(np.argmin(np.where(bad, h, 0.0)))
        answer.issues.append(Issue("ESZ", "heating", f"down to {h[k]:.3g} MeV per collision at {e[k]:.6g} MeV, "
                                                     f"negative at {int(bad.sum())} energies"))
