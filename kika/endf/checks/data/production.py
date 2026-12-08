"""MF9 and MF10: the production of radioactive nuclides (ENDF-6 §9, §10).

Both files split a reaction of MF3 among the final states of its residual:
MF9 by multiplicities, MF10 by cross sections. So a section is only meaningful
next to the MF3 section of its MT, and the multiplicities of MF9 describe
fractions of that cross section: ENDF-6 §9.3 has each one, and therefore their
sum, at most unity. Every final state is a TAB1 and gets the table checks first.

MF10/MT18 with IZAP = -1 is the exception §10.3.2 allows: fission of a
sub-actinide given in File 10 alone, with no File 3 section.

Not checked: MF10 against MF3. In the resonance range MF3 is a background, so
the comparison needs the reconstructed cross sections.
"""
from __future__ import annotations

import numpy as np

from ..findings import DEFECT, NOTE, WARN
from .context import Out, Table, Tape, fmt_e
from .tables import check_table

#: How far the multiplicities of MF9 may add away from 1 before a finding.
SUM_SLACK = 1e-3


def _state_table(state) -> Table:
    return Table.of(state.x, state.y, state.interp)


def _has_mf3(tape: Tape, mt: int) -> bool:
    from ...writers.redundant import resolve_sum_components

    mf3 = tape.sections(3)
    unread = tape.parse_errors(3)
    return mt in mf3 or mt in unread or bool(resolve_sum_components(mt, mf3))


def _without_mf3(tape: Tape, mf: int, out: Out) -> None:
    if not tape.has(3) or 3 in tape.parse_failures:
        return
    orphans = []
    for mt, sec in sorted(tape.sections(mf).items()):
        if _has_mf3(tape, mt):
            continue
        states = list(getattr(sec, "states", []) or [])
        if mf == 10 and mt == 18 and states and all(int(s.izap) == -1 for s in states):
            continue
        orphans.append(mt)
    if orphans:
        what = "multiplicities" if mf == 9 else "production cross sections"
        out.add("production_without_mf3", WARN,
                f"MF{mf} gives {what} for {len(orphans)} reaction(s) MF3 does not have "
                f"(MT{', MT'.join(map(str, orphans[:10]))}{', ...' if len(orphans) > 10 else ''}): "
                "a processor that builds the production from MF3 has nothing to apply them to",
                mf=mf, mts=orphans)


def _multiplicity_sum(tape: Tape, mt: int, sec, out: Out) -> None:
    states = list(getattr(sec, "states", []) or [])
    tables = []
    for state in states:
        table = _state_table(state)
        if not check_table(table, out, mf=9, mt=mt, what=f"the multiplicity of LFS={int(state.lfs)}"):
            return
        tables.append(table)
    if not tables:
        return
    lo = max(float(t.x[0]) for t in tables)
    hi = min(float(t.x[-1]) for t in tables)
    if hi <= lo:
        return
    nodes = np.unique(np.concatenate([t.x for t in tables]))
    nodes = nodes[(nodes >= lo) & (nodes <= hi)]
    grid = np.unique(np.concatenate([nodes, 0.5 * (nodes[1:] + nodes[:-1])]))
    total = sum(t(grid) for t in tables)

    above = total > 1.0 + SUM_SLACK
    if above.any():
        i = int(np.argmax(total))
        out.add("multiplicity_sum", DEFECT,
                f"the multiplicities of the {len(tables)} final states add to {total[i]:.6g} at "
                f"{fmt_e(grid[i])}: more of the residual than the reaction makes (ENDF-6 §9.3 "
                "has each multiplicity, and so their sum, at most 1)",
                mf=9, mt=mt, sum=float(total[i]), energy=float(grid[i]),
                states=[int(s.lfs) for s in states],
                energies_above=int(above.sum()))
        return

    xs = tape.xs(mt)
    if xs is None or xs.x.size == 0:
        return
    open_ = xs(grid) > 0
    below = open_ & (total < 1.0 - SUM_SLACK)
    if below.any():
        k = np.flatnonzero(below)
        i = int(k[np.argmin(total[k])])
        out.add("multiplicity_sum", NOTE,
                f"the multiplicities of the {len(tables)} final states add to {total[i]:.6g} at "
                f"{fmt_e(grid[i])}, where MF3 is not zero: the rest of the reaction goes to "
                "final states File 9 does not give",
                mf=9, mt=mt, sum=float(total[i]), energy=float(grid[i]),
                states=[int(s.lfs) for s in states])


def _production_tables(tape: Tape, out: Out) -> None:
    for mt, sec in sorted(tape.sections(10).items()):
        for state in getattr(sec, "states", []) or []:
            check_table(_state_table(state), out, mf=10, mt=mt,
                        what=f"the production cross section of LFS={int(state.lfs)}")


def check_production(tape: Tape, out: Out) -> None:
    if tape.has(9) and 9 in tape.wanted:
        _without_mf3(tape, 9, out)
        for mt, sec in sorted(tape.sections(9).items()):
            _multiplicity_sum(tape, mt, sec, out)
    if tape.has(10) and 10 in tape.wanted:
        _without_mf3(tape, 10, out)
        _production_tables(tape, out)


def descriptions(D, _g, _pct):
    return {
        "production_without_mf3": D(
            "Production of a reaction MF3 does not have", (9, 10), {WARN: "always"},
            "MF9 and MF10 split a reaction of MF3 among the final states of its residual, so their "
            "MT needs a File 3 section (a summation MT counts as present if its partials are). "
            "MF10/MT18 with IZAP = -1 is exempt: ENDF-6 10.3.2 gives sub-actinide fission in File "
            "10 alone."),
        "multiplicity_sum": D(
            "Multiplicities of MF9 do not add to one", (9,),
            {DEFECT: f"the sum is above 1 + {_g(SUM_SLACK)} at some energy",
             NOTE: f"the sum is below 1 - {_g(SUM_SLACK)} where MF3 is not zero"},
            "A multiplicity of File 9 is the fraction of the MF3 cross section that leaves the "
            "residual in one final state (ENDF-6 9.3), so the fractions add to at most one. "
            "A sum below one is allowed: the other final states are not given. The sum is read "
            "on the union of the grids and the midpoints between them."),
    }


def method(_g, _pct):
    return [
        ("Production of radionuclides",
         "MF9 multiplicities and MF10 production cross sections, against MF3 and their own sums. "
         "MF10 is not compared with MF3: in the resonance range MF3 is a background.",
         [(DEFECT, f"MF9 multiplicities that add to more than 1 + {_g(SUM_SLACK)}; any malformed "
                   "table of a final state."),
          (WARN, "an MF9 or MF10 section whose MT has no MF3 section (MF10/MT18 with IZAP = -1 "
                 "excepted)."),
          (NOTE, f"multiplicities that add to less than 1 - {_g(SUM_SLACK)} where MF3 is not "
                 "zero.")]),
    ]
