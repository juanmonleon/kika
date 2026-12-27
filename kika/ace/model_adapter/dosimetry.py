"""A processed suite → the reactions of a dosimetry ACE table (``.NNy``).

What goes in, in this order (the order ACER writes MF 3 then MF 10):

1. **Every cross section with an MT** at the table's temperature, sums
   included (MT 1, 3, 4, 103-107 …), as the processing tabulated them: lin-lin,
   one region, reconstructed and broadened. A level sum the tape does not state
   (MT 103 from MT 600-649, 107 from 800-849, 16 from 875-891 …,
   ``kika.hdf5.processing.LEVEL_SUMS``) is added up on the union grid, as
   RECONR adds it to the PENDF ACER copies: Fe-56 (n,p) is MT 103 of a tape that
   states only its levels. ACER skips MT 1; kika keeps it, since a
   total-collision tally is as legitimate as any other and costs one table.
2. **MT 301 and MT 444** (KERMA and damage energy, eV·b) when the heating stage
   ran, and **MT 203-207** (gas production) computed as kika's GASPR computes
   them for the ``.c`` table: each reaction's σ times the light particles it
   emits, summed on the temperature's union grid. These are what dosimetry
   tallies ask for (dpa from MT 444, helium from MT 207); ACER has them only
   when the PENDF went through HEATR and GASPR first.
3. **Production cross sections**, numbered ``MT + 1000·(10 + LFS)``, or
   ``(50 + LFS)·10⁶ + ZA`` for the products of MT 5
   (:func:`kika.ace.classes.dosimetry.production_mt`, IRDFF-II's numbering):
   MF 10, MF 9 (which ACER ignores) and the MF 6 yields that MF 8 names, each
   broadened to the table's temperature as a cross section
   (:func:`kika.processing.productions.heated_productions`).

An evaluation stated pointwise (IRDFF-II) has every table as it states it, with its own
nodes and interpolation laws, or each broadened on its own
(:func:`pointwiseDosimetryReactions`).

A number the table cannot tell apart (two products of one MT and LFS other
than MT 5, which no evaluation known states) is not written: whoever reads
the table looks a number up and would find one of them. Each such product is
named in the omitted list instead. A cross section zero everywhere is not
written either.
"""
from __future__ import annotations

from functools import partial
from typing import Dict, List, Optional, Tuple

import numpy as np

from kika.ace.classes.dosimetry import DosimetryReaction, production_mt

#: The relative tolerance of the MF 9 products of a pointwise evaluation (lin-lin against the exact product).
PRODUCT_RTOL = 1.0e-3


def _separated(reaction: DosimetryReaction) -> Tuple[DosimetryReaction, int]:
    """The table with every energy distinct in the file's twelve digits, and how many were not.

    Of an energy given more than once, the first and the last value stay, and the first moves to the
    twelve-digit number below. Where a node already holds that number, the first value is left out.
    """
    from kika.algebra import LINLIN, interval_laws, pairs_from_laws

    x, y = np.asarray(reaction.energies, dtype=float), np.asarray(reaction.cross_section, dtype=float)
    power = np.floor(np.log10(x)) - 11
    digits = np.rint(x / 10.0 ** power)
    power, digits = np.where(digits >= 1e12, power + 1, power), np.where(digits >= 1e12, 1e11, digits)
    same = (np.diff(digits) == 0) & (np.diff(power) == 0)
    if not same.any():
        return reaction, 0
    first, last = np.r_[same, False] & ~np.r_[False, same], np.r_[False, same] & ~np.r_[same, False]
    laws = interval_laws(len(x), list(zip(reaction.breakpoints, reaction.interpolation)) or [(len(x), LINLIN)]).copy()
    lowered = np.where(digits == 1e11, (1e12 - 1.0) * 10.0 ** (power - 1), (digits - 1.0) * 10.0 ** power)
    taken = first & np.r_[False, lowered[1:] <= (digits * 10.0 ** power)[:-1] * (1.0 + 1e-13)]
    x = np.where(first, lowered, x)
    keep = np.flatnonzero(~(np.r_[False, same] & np.r_[same, False]) & ~taken)
    laws = np.where(last[keep[1:]], LINLIN, laws[keep[1:] - 1])
    pairs = [] if np.all(laws == LINLIN) else pairs_from_laws(laws)
    return DosimetryReaction(reaction.mt, x[keep], y[keep], breakpoints=[int(n) for n, _ in pairs],
                             interpolation=[int(i) for _, i in pairs]), int(first.sum())


def _finished(reactions, notes) -> List[DosimetryReaction]:
    """The rows as they are written: without those that are zero everywhere, each energy once."""
    zero = [r.mt for r in reactions if not _nonzero(r.cross_section)]
    if zero:
        notes.append(f"{len(zero)} cross sections are zero everywhere and are not written: {_numbers(zero)}")
    rows, steps = [], {}
    for reaction in reactions:
        if _nonzero(reaction.cross_section):
            reaction, n = _separated(reaction)
            rows.append(reaction)
            if n:
                steps[reaction.mt] = n
    if steps:
        notes.append(f"{sum(steps.values())} energies are given twice (steps) in {len(steps)} cross sections; the first "
                     f"of the two is written one unit lower in the twelfth digit: {_numbers(steps)}")
    return rows


def _numbers(mts, most=12) -> str:
    mts = [str(mt) for mt in mts]
    return ", ".join(mts[:most]) + (f" and {len(mts) - most} more" if len(mts) > most else "")


def _nonzero(y) -> bool:
    return bool(np.any(np.asarray(y) != 0.0))


def _gas(suite, crossSections) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """MT 203-207 on the union grid, as :func:`kika.hdf5.processing._gas` sums them."""
    from kika.algebra import LINLIN, evaluate
    from kika.hdf5.processing import (GAS_MTS, NEVER, _gasSums, _gasYields, _Leaf, _strictly, _targetZA,
                                      _withGasNodes, heatedTolerances)
    from kika.processing.gas_production import requireProducts

    requireProducts(suite)
    tables = {mt: _strictly(*(np.asarray(v, dtype=float) for v in table)) for mt, table in crossSections.items()}
    leaves = [_Leaf(reaction, container, reaction.ENDF_MT) for container in ("reactions", "fissionComponents")
              for reaction in getattr(suite, container)
              if reaction.ENDF_MT in tables and reaction.ENDF_MT not in NEVER and reaction.ENDF_MT not in GAS_MTS]
    grid = tables[1][0] if 1 in tables else np.unique(np.concatenate([e for e, _ in tables.values()]))
    yields = _gasYields(leaves, _targetZA(suite))
    values = {leaf.mt: (evaluate(*tables[leaf.mt], LINLIN, grid), 0) for leaf in leaves}
    grid, values, _ = _withGasNodes(grid, values, yields, heatedTolerances(1.0e-3)[0])
    out = {}
    for gasMT, (y, _) in sorted(_gasSums(yields, values, grid).items()):
        if _nonzero(y):
            start = max(0, int(np.argmax(y != 0.0)) - 1)
            out[gasMT] = (grid[start:], y[start:])
    return out


def _levelSums(crossSections) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """The level sums the tape leaves out, each on the union of its levels' grids."""
    from kika.algebra import LINLIN, evaluate
    from kika.hdf5.processing import LEVEL_SUMS

    out = {}
    for mt, levels in LEVEL_SUMS.items():
        parts = [crossSections[c] for c in levels if c in crossSections]
        if mt in crossSections or not parts:
            continue
        grid = np.unique(np.concatenate([np.asarray(e, dtype=float) for e, _ in parts]))
        total = sum(evaluate(e, y, LINLIN, grid) for e, y in parts)
        if _nonzero(total):
            start = max(0, int(np.argmax(total != 0.0)) - 1)
            out[mt] = (grid[start:], total[start:])
    return out


def _ownTable(number, form, factor=1.0) -> DosimetryReaction:
    """A table as the evaluation states it, its nodes and its interpolation laws, times a constant."""
    x, y, regions = form.toEndfRegions()
    nbt = [int(n) for n, _ in regions]
    law = [int(i) for _, i in regions]
    if len(law) == 1 and law[0] == 2:
        nbt, law = [], []
    return DosimetryReaction(number, np.asarray(x, dtype=float), factor * np.asarray(y, dtype=float),
                             breakpoints=nbt, interpolation=law)


def _productions(suite, tables, omitted) -> List[DosimetryReaction]:
    """``tables`` gives, for each production of the suite, ``number -> DosimetryReaction`` or why it has no table."""
    from kika.endf.model_adapter.productions import _levelOf
    from kika.nuclear_data.model.pops import zaFromPid

    found: List[Tuple[int, str, DosimetryReaction]] = []
    zero: List[str] = []
    for production, table in zip(suite.productions, tables):
        if production.ENDF_MT is None or isinstance(table, str):
            omitted.append(f"{production.label}: {table if isinstance(table, str) else 'no MT'}")
            continue
        product = next((p for p in production.outputChannel.products if p.pid != "photon"), None)
        if product is None:
            omitted.append(f"{production.label}: no product to number it by")
            continue
        lfs, _ = _levelOf(suite, product.pid)
        particle = suite.PoPs.particles.get(product.pid) if suite.PoPs is not None else None
        za = getattr(particle, "ZA", None) or zaFromPid(product.pid)
        reaction = table(production_mt(production.ENDF_MT, lfs, za))
        if _nonzero(reaction.cross_section):
            found.append((reaction.mt, production.label, reaction))
        else:
            zero.append(production.label)
    if zero:
        omitted.append(f"{len(zero)} productions are zero everywhere and are not written: {_numbers(zero)}")
    counts: Dict[int, int] = {}
    for number, _, _ in found:
        counts[number] = counts.get(number, 0) + 1
    out = []
    for number, label, reaction in found:
        if counts[number] > 1:
            omitted.append(f"{label}: one of {counts[number]} products that share number {number} "
                           f"(same MT and LFS); a dosimetry table cannot tell them apart")
            continue
        out.append(reaction)
    return out


def _tableOf(form, broaden, name, factor=1.0):
    """``number -> DosimetryReaction`` of a stated table: as it is, or broadened."""
    from kika.processing.productions import tabulated

    if broaden is None:
        return partial(_ownTable, form=form, factor=factor)
    x, y, laws = tabulated(form)
    e, sigma = broaden((x, factor * y, laws), name=name)
    return partial(DosimetryReaction, energies=e, cross_section=sigma)


def _asStated(suite, forms, broaden=None):
    """Each production of a pointwise evaluation: its own table, or its yield times the stated cross section."""
    from kika.processing.productions import constant_over, production_yield, tabulated, times_yield
    from kika.processing.tolerances import DOPPLER_SHARE, THERMAL_FACTOR

    out = []
    for production in suite.productions:
        stated = production_yield(suite, production)
        host = forms.get(production.ENDF_MT)
        if isinstance(stated, str):
            out.append(stated)
        elif stated is None:
            out.append(_tableOf(next(iter(production.crossSection.forms.values())), broaden, production.label))
        elif host is None:
            out.append(f"MT {production.ENDF_MT} has no cross section")
        elif constant_over(stated, (host.domainMin, host.domainMax)):
            out.append(_tableOf(host, broaden, production.label, float(stated[1][0])))
        elif broaden is None:
            x, y = times_yield(tabulated(host), stated, PRODUCT_RTOL)
            out.append(partial(DosimetryReaction, energies=x, cross_section=y))
        else:
            x, y = times_yield(tabulated(host), stated, PRODUCT_RTOL * DOPPLER_SHARE / THERMAL_FACTOR)
            x, y = broaden((x, y, np.full(len(x) - 1, 2)), name=production.label)
            out.append(partial(DosimetryReaction, energies=x, cross_section=y))
    return out


def dosimetryReactions(suite, crossSections, productions, heating: Optional[dict] = None
                       ) -> Tuple[List[DosimetryReaction], List[str]]:
    """``(reactions, omitted)`` of the dosimetry table of ``suite`` at one temperature.

    ``crossSections`` is ``{MT: (E, σ)}`` at that temperature (what
    :meth:`kika.endf.EndfProcessing.cross_sections` returns), ``heating``
    ``{301: (E, h), 444: (E, d)}`` or ``None``. ``suite`` is the whole decoded
    evaluation (its reactions' products give the gas production, its
    ``productions`` the MF 9/10 cross sections).

    Parameters
    ----------
    suite : ReactionSuite
        The decoded evaluation.
    crossSections : dict of int to tuple of numpy.ndarray
        ``{MT: (E, sigma)}`` at the table's temperature. Energies in eV and cross
        sections in barns: they are stored unchanged in the
        :class:`~kika.ace.classes.dosimetry.DosimetryReaction`, which holds eV.
    productions : list
        For each production of ``suite.productions``, its ``(E, sigma)`` at the
        table's temperature or a string that says why it has none
        (:func:`kika.processing.productions.heated_productions`).
    heating : dict of int to tuple of numpy.ndarray, optional
        ``{301: (E, h), 444: (E, d)}``, in eV and eV·b, stored unchanged. A
        quantity that is zero everywhere is not written. Default: none.

    Returns
    -------
    tuple
        ``(reactions, omitted)``. ``reactions`` is a list of
        :class:`~kika.ace.classes.dosimetry.DosimetryReaction`: first those
        of MF 3 (with the level sums the tape lacks), MT 301 and 444 and the gas
        production MT 203-207, in ascending MT, then the production cross sections in
        the order of ``suite.productions``. Each energy appears once in the twelve
        digits of the file.
        ``omitted`` is a list of messages: each production not written and why (the
        reason *productions* gives, no ``ENDF_MT``, or a number shared by several
        products of one MT and LFS), each stated MT 203-207 the computed one
        replaces and how far apart they are, the cross sections that are zero
        everywhere, which are not written, and the energies moved at a step.
    """
    from kika.hdf5.processing import GAS_MTS, gasDifference

    omitted: List[str] = []
    rows: Dict[int, DosimetryReaction] = {}
    for mt, (e, sigma) in crossSections.items():
        e, sigma = np.asarray(e, dtype=float), np.asarray(sigma, dtype=float)
        if e.size and int(mt) not in GAS_MTS:
            rows[int(mt)] = DosimetryReaction(int(mt), e, sigma)
    for mt, (e, values) in _levelSums(crossSections).items():
        rows[mt] = DosimetryReaction(mt, e, values)
    for mt, (e, values) in (heating or {}).items():
        rows[int(mt)] = DosimetryReaction(int(mt), np.asarray(e, dtype=float), np.asarray(values, dtype=float))
    computed = _gas(suite, crossSections)
    for mt, (e, values) in computed.items():
        rows[mt] = DosimetryReaction(mt, e, values)
    for mt in sorted(GAS_MTS.keys() & crossSections.keys()):
        worst, at, peak = gasDifference(crossSections[mt], computed.get(mt))
        omitted.append(f"MT{mt}: the gas production the evaluation states is replaced by the sum over its reactions; "
                       f"they differ by at most {worst:.2g} b at {at:.3g} eV ({peak:.2g} b is the stated peak)")
    reactions = [rows[mt] for mt in sorted(rows)]
    reactions += _productions(suite, [t if isinstance(t, str) else partial(DosimetryReaction, energies=t[0], cross_section=t[1])
                                      for t in productions], omitted)
    return _finished(reactions, omitted), omitted


def pointwiseDosimetryReactions(suite, broaden=None) -> Tuple[List[DosimetryReaction], List[str]]:
    """``(reactions, omitted)`` of an evaluation stated pointwise (no resonance parameters).

    Every MF 3 cross section (sums included) and every MF 9/10 production as
    the evaluation tabulates it, each with its own interpolation laws: nothing
    reconstructed, linearised or broadened, which is what a dosimetry
    evaluation such as IRDFF-II is made to be used as, and what ACER copies.
    An MF 9 production is the multiplicity times the stated σ, tabulated lin-lin
    to ``PRODUCT_RTOL`` (1e-3, relative).

    Parameters
    ----------
    suite : ReactionSuite
        An evaluation whose cross sections are tabulated (``reactions`` and
        ``sums``). Each reaction uses its ``eval`` form, or its first form when it
        has no such label.
    broaden : callable, optional
        ``broaden((x, y, laws), name=...) -> (E, sigma)``, which takes each table to
        the temperature of the dosimetry table on its own, sums included
        (:func:`kika.processing.productions.heated_table`). Default: as stated.

    Returns
    -------
    tuple
        ``(reactions, omitted)`` as :func:`dosimetryReactions` returns them, with
        energies in eV and cross sections in barns: the reactions of MF 3 in
        ascending MT, then the productions. A stated MT 203-207 is written as stated.
        ``omitted`` also names each reaction that has no tabulated cross section.
    """
    from kika.nuclear_data.model import EVAL_LABEL

    omitted: List[str] = []
    rows: Dict[int, DosimetryReaction] = {}
    forms = {}
    for container in ("reactions", "sums"):
        for reaction in getattr(suite, container):
            mt = reaction.ENDF_MT
            if mt is None:
                continue
            form = reaction.crossSection.forms.get(EVAL_LABEL) or next(iter(reaction.crossSection.forms.values()), None)
            if form is None or not hasattr(form, "toEndfRegions"):
                omitted.append(f"{reaction.label}: no tabulated cross section")
                continue
            forms[mt] = form
            rows[int(mt)] = _tableOf(form, broaden, f"MT{mt}")(int(mt))
    reactions = [rows[mt] for mt in sorted(rows)]
    reactions += _productions(suite, _asStated(suite, forms, broaden), omitted)
    return _finished(reactions, omitted), omitted
