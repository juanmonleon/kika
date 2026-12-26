"""What kika's GNDS writer keeps of a tape for the way back: :class:`EndfTapeData`.

:func:`collect` builds it from a suite decoded from ENDF;
:func:`~kika.endf.model_adapter.tape_only.tapeOnlyData` names what it does not hold. :func:`apply` puts the node entries into the provenance
derived for a suite read back from GNDS.
"""
from __future__ import annotations

import collections
from typing import Dict, List, Optional, Tuple

from kika.nuclear_data.model.endf_conversion import EndfTapeData
from kika.nuclear_data.model.provenance import EndfProvenance

from kika.gnds.tape_data import functionTables, pieces, tables

from .derive import DERIVED, provenanceNodes

__all__ = ["collect", "apply", "levelQms"]


def levelQms(suite, nodes=None) -> List[Tuple[str, object, float, float, str]]:
    """``(path, reaction, QM, derived, residual)`` where QI plus the level's PoPs energy, FUDGE's
    rule, does not give MF3's QM. *nodes*: ``provenanceNodes(suite)``, when the caller has it."""
    from kika._records import format_endf_number
    from kika.nuclear_data.model.endf_conversion import reactionQI
    from kika.gnds.encode import levelEnergies
    from .derive.reactions import _decayingResidual, _levelEnergy

    reactions = {id(reaction) for reaction in suite.reactions}
    written = levelEnergies(suite)
    out = []
    for path, reaction in provenanceNodes(suite) if nodes is None else nodes:
        provenance = reaction.provenance
        if (id(reaction) not in reactions or not isinstance(provenance, EndfProvenance)
                or provenance.qm is None or int(getattr(provenance, "lr", 0) or 0) != 0
                or reaction.outputChannel is None):
            continue
        residual = _decayingResidual(reaction)
        level = _levelEnergy(suite, residual) if residual is not None else None
        if level is None and residual is not None:
            level = written.get(residual.pid)
        qi = reactionQI(reaction, suite)
        if level is None or qi is None:
            continue
        derived = float(qi) + level
        if format_endf_number(derived) != format_endf_number(float(provenance.qm)):
            out.append((path, reaction, float(provenance.qm), derived, residual.pid))
    return out


def _undecayedBreakups(suite, nodes) -> List[Tuple[str, EndfProvenance]]:
    """The reactions and sums whose LR the model states no residual decay for (LR=1, 39, 40)."""
    from kika.nuclear_data.model import CrossSectionSum
    from .derive.reactions import _decayingResidual

    reactions = {id(reaction) for reaction in (*suite.reactions, *suite.sums)}
    return [(path, node.provenance) for path, node in nodes
            if id(node) in reactions and isinstance(node.provenance, EndfProvenance)
            and node.provenance.lr
            and (isinstance(node, CrossSectionSum) or _decayingResidual(node) is None)]


def collect(suite) -> Optional[EndfTapeData]:
    """The tape data of a suite decoded from ENDF; ``None`` for any other suite."""
    if getattr(getattr(suite, "provenance", None), "sourceFormat", None) != "endf":
        return None
    data = EndfTapeData()
    from .tape_only import KEYS, tapeOnlyNodes

    walked = list(provenanceNodes(suite))
    for path, _, qm, _, _ in levelQms(suite, walked):
        data.nodes.setdefault(path, {})["qm"] = qm
    for path, provenance in _undecayedBreakups(suite, walked):
        data.nodes.setdefault(path, {}).update(qm=provenance.qm, lr=int(provenance.lr))
    nodes = dict(walked)
    for path, awps in _mf6Awps(suite, nodes).items():
        data.nodes.setdefault(path, {})["mf6Awp"] = awps
    for path, lct in _mf6Lcts(nodes).items():
        data.nodes.setdefault(path, {})["mf6Lct"] = lct
    for path, kind, _ in tapeOnlyNodes(suite, walked):
        fields = nodes[path].provenance.headerFields
        kept = data.nodes.setdefault(path, {}).setdefault("headerFields", {})
        kept.update({key: fields[key] for key in KEYS[kind] if key in fields})
    from .productions import isFissionProduction

    for path, node in nodes.items():
        if any(node is r for r in suite.productions) and isFissionProduction(node):
            provenance = node.provenance
            fields = (getattr(provenance, "headerFields", None) or {}).get("mf10")
            if fields and isinstance(provenance, EndfProvenance):
                entry = data.nodes.setdefault(path, {})
                entry.setdefault("headerFields", {})["mf10"] = fields
                entry["qm"] = provenance.qm
                entry["interpolationRegions"] = [list(p) for p in provenance.interpolationRegions or ()]
    data.mf32 = _mf32(suite)
    data.kinematics = _kinematics(suite)
    data.background = _background(suite, walked)
    return data or None


def _repeats(form) -> list:
    """``[x, y, times]`` of each point a table states several times over."""
    import numpy as np

    runs = []
    for piece in pieces(form):
        xs, ys = np.asarray(piece.xs, float), np.asarray(piece.ys, float)
        same = np.flatnonzero((xs[1:] == xs[:-1]) & (ys[1:] == ys[:-1]))
        for start in same[np.r_[True, np.diff(same) > 1]] if same.size else ():
            times = 1
            while (start + times < xs.size and xs[start + times] == xs[start]
                   and ys[start + times] == ys[start]):
                times += 1
            runs.append([float(xs[start]), float(ys[start]), times])
    return runs


def _background(suite, nodes=None) -> Dict[str, object]:
    """Table points GNDS does not keep, by node path (and table, :func:`tables`).

    ``repeats``: a point a table states several times over, ``[x, y, times]``, which a
    GNDS table holds once. ``absent``: the background regions whose upper edge the
    GNDS writer adds a point at, where the tape has none. ``points``: by :func:`functionTables`
    path, the repeats and the step edges (:func:`_edges`) of every other table."""
    from kika.nuclear_data.model import resonance_background
    from kika.nuclear_data.model import EVAL_LABEL

    repeats, absent = {}, {}
    how = resonance_background.plan(suite)
    nodes = list(provenanceNodes(suite)) if nodes is None else nodes
    for path, node in nodes:
        for suffix, form in tables(node):
            runs = _repeats(form)
            if runs:
                repeats[path + suffix] = runs
            if suffix or how is None:
                continue
            wrapped = resonance_background.wrap(how, getattr(node, "ENDF_MT", None), form,
                                                EVAL_LABEL)
            regions = [name for name, flag in (wrapped[1] if wrapped else {}).items()
                       if resonance_background.DELETE in flag]
            if regions:
                absent[path] = regions
    points = {}
    for path, form in functionTables(suite, nodes):
        entry = {key: value for key, value in (("repeats", _repeats(form)), ("edges", _edges(form)))
                 if value}
        if entry:
            points[path] = entry
    return {key: value for key, value in (("repeats", repeats), ("absent", absent),
                                          ("points", points)) if value}


def _edges(form) -> list:
    """``[where, x, y]`` of the point beyond a step at the table's first or last x, which
    the GNDS writer drops (``encode._stepPieces``)."""
    from kika.gnds.encode import _stepPieces

    runs = pieces(form)
    out = []
    for where, piece in (("first", runs[0]), ("last", runs[-1])) if runs else ():
        kept = _stepPieces(piece)
        end = 0 if where == "first" else -1
        point = [float(piece.xs[end]), float(piece.ys[end])]
        written = kept[end][:2] if where == "first" else kept[end][-2:]
        if [float(v) for v in written] != point:
            out.append([where, *point])
    return out


def _kinematics(suite) -> Dict[str, object]:
    """Each LRF=7 particle pair's masses, charges, spins, parities, PNT and SHF, by
    ``"range/reaction label"``: GNDS takes them from PoPs and the reaction."""
    import dataclasses

    out = {}
    for index, region in enumerate(getattr(suite.resonances, "resolved", None) or ()):
        for reaction in getattr(region.formalism, "resonanceReactions", None) or ():
            if reaction.kinematics is not None:
                out[f"{index}/{reaction.label}"] = dataclasses.asdict(reaction.kinematics)
    return out


def _mf6Awps(suite, nodes) -> Dict[str, Dict[int, float]]:
    """MF6's AWP by reaction path and subsection, where the PoPs mass does not give it."""
    from .derive.energy_angle import _awp

    out = {}
    for path, node in nodes.items():
        provenance = node.provenance
        fields = (provenance.headerFields or {}) if isinstance(provenance, EndfProvenance) else {}
        mf6 = fields.get("mf6")
        if not isinstance(mf6, dict):
            continue
        stated = {int(p["index"]): float(p["awp"]) for p in mf6.get("products", ())
                  if p.get("pid") and p.get("awp") is not None
                  and _awp(suite, p["pid"]) != float(p["awp"])}
        if stated:
            out[path] = stated
    return out


def _mf6Lcts(nodes) -> Dict[str, int]:
    """MF6's LCT by reaction path, where its products' frames state another (LCT=3 on one side of A<=4, LAW=6)."""
    from .derive.energy_angle import lctOf
    from .energy_angle import frameForProduct

    out = {}
    for path, node in nodes.items():
        provenance = node.provenance
        fields = (provenance.headerFields or {}) if isinstance(provenance, EndfProvenance) else {}
        mf6 = fields.get("mf6")
        if not isinstance(mf6, dict) or "lct" not in mf6:
            continue
        products = mf6.get("products", ())
        lct = int(mf6["lct"])
        frames = [(int(p["zap"]) % 1000 <= 4, frameForProduct(lct, int(p["zap"])))
                  for p in products if int(p.get("law", 0)) != 6]
        if lctOf(frames) != lct:
            out[path] = lct
    return out


def _mf32(suite) -> Dict[str, object]:
    """MF32's head fields GNDS's parameter covariance has no place for, by range kind.

    LFW, NAPS of each range, NLS and LAD of an LCOMP=1 or 2 head, L2 of an LRF=7
    particle-pair LIST, the AWRI of each unresolved L block, the HEAD's AWR where it is not
    MF1's, and where they differ from MF2's EL/EH, AP, AWRI and a Breit-Wigner resonance's GT."""
    from kika.endf.classes.mf32.mf32mt151 import (LCOMP1Body, LCOMP2Body, LCOMP2RMLBody,
                                                  UnresolvedBody)
    from kika.endf.parsers.parse_mf32 import parse_mf32_mt151
    from kika.nuclear_data.model.endf_conversion import MF32MT151_KEY

    texts = {}
    for covariance in getattr(suite.covarianceSuite, "parameterCovariances", None) or ():
        fields = getattr(getattr(covariance, "provenance", None), "headerFields", None) or {}
        if fields.get(MF32MT151_KEY) is not None:
            texts[id(fields[MF32MT151_KEY])] = fields[MF32MT151_KEY]
    if len(texts) != 1:
        return {}
    lines = [line for line in next(iter(texts.values())) if line[70:72].strip() == "32"]
    section = parse_mf32_mt151(lines, 151)
    if len(section.isotopes) != 1:
        return {}
    out: Dict[str, object] = {"lfw": int(section.isotopes[0].lfw or 0)}
    mf1 = getattr(getattr(suite, "provenance", None), "awr", None)
    if section._awr is not None and mf1 is not None and float(section._awr) != float(mf1):
        out["awr"] = float(section._awr)
    ranges = section.isotopes[0].energy_ranges
    resolved = [r for r in ranges if r.lru == 1]
    for kind, found in (("resolved", resolved), ("unresolved", [r for r in ranges if r.lru == 2])):
        if len(found) != 1:
            continue
        energyRange, body = found[0], found[0].body
        entry = out[kind] = {"naps": int(energyRange.naps)}
        if isinstance(body, (LCOMP1Body, LCOMP2Body)) and body.control is not None:
            entry["nls"] = int(body.control.n1)
            entry["lad"] = int(body.control.l1)
        if isinstance(body, LCOMP2RMLBody) and body.particle_pairs is not None:
            entry["pairsL2"] = int(body.particle_pairs.l2)
        entry.update(_headAsMF2Differs(suite, energyRange))
        if kind == "resolved":
            entry.update(_resolvedAsMF2Differs(suite, energyRange))
        if isinstance(body, UnresolvedBody):
            entry["awri"] = {int(block.l1): float(block.c1) for block in body.l_blocks}
            if _unresolvedNotInMF2(suite, body):
                entry["body"] = [_fields(record) for record in
                                 (energyRange.control, body.control, *body.l_blocks, body.matrix)]
    return out


def _headAsMF2Differs(suite, energyRange) -> Dict[str, float]:
    """``el``, ``eh``, ``ap`` and ``awri`` where MF32 states other values than MF2, which the
    GNDS covariance takes them from (JEFF-4.0 Rh-103's unresolved EL, Nb-93's AP)."""
    provenance = getattr(suite.resonances, "provenance", None)
    regions = [r for r in (getattr(provenance, "headerFields", None) or {}).get("regions") or ()
               if r.get("lru") == energyRange.lru]
    if len(regions) != 1:
        return {}
    body = energyRange.body
    stated = {"el": energyRange.el, "eh": energyRange.eh,
              "ap": getattr(getattr(body, "control", None), "c2", None)}
    if energyRange.lru == 1:
        own = (getattr(body, "counts", None) or getattr(body, "parameters", None)
               or next(iter(getattr(body, "l_blocks", None) or ()), None))
        stated["awri"] = getattr(own, "c1", None)
    return {name: float(value) for name, value in stated.items()
            if value and float(value) != float(regions[0].get(name) or 0.0)}


def _resolvedAsMF2Differs(suite, energyRange) -> Dict[str, object]:
    """``gt``, ``[[ER, AJ, GT], ...]``, where MF32 states other values than MF2, which the
    GNDS covariance takes them from (JEFF-4.0 Ac-227)."""
    from kika.endf.classes.mf32.mf32mt151 import LCOMP0Body, LCOMP1Body, LCOMP2Body
    from kika.nuclear_data.model.resonances import BreitWigner

    regions = list(getattr(suite.resonances, "resolved", None) or ())
    if len(regions) != 1:
        return {}
    region, out = regions[0], {}
    body = energyRange.body
    if isinstance(region.formalism, BreitWigner):
        if isinstance(body, LCOMP0Body):
            rows = [block.values[18 * k:18 * k + 3] for block in body.l_blocks for k in range(block.n2)]
        elif isinstance(body, LCOMP1Body):
            rows = [block.values[6 * k:6 * k + 3] for block in body.short_range for k in range(block.n2)]
        elif isinstance(body, LCOMP2Body) and body.parameters is not None:
            rows = [body.parameters.values[12 * k:12 * k + 3] for k in range(body.parameters.n2)]
        else:
            rows = []
        from kika.gnds.encode_resonances import _breitWignerRows
        keys = collections.Counter((float(r.energy), float(r.spin))
                                   for _, r in _breitWignerRows(region.formalism))
        totals = {(float(r.energy), float(r.spin)): float(r.totalWidth or 0.0)
                  for _, r in _breitWignerRows(region.formalism)}
        # (ER, AJ) names one row only where it is unique (U-233 repeats energies).
        gt = [[float(e), float(j), float(t)] for e, j, t in rows
              if keys[float(e), float(j)] == 1 and totals[float(e), float(j)] != float(t)]
        if gt:
            out["gt"] = gt
    return out


def _fields(record) -> list:
    """A record's six fields, then its LIST values."""
    return [float(record.c1 or 0), float(record.c2 or 0), int(record.l1), int(record.l2),
            int(record.n1), int(record.n2), [float(v) for v in record.values]]


def _unresolvedNotInMF2(suite, body) -> bool:
    """Whether the GNDS parameter covariance cannot link MF32's unresolved rows (JEFF-4.0 Al-26)."""
    from kika.gnds.parameter_layout import unresolvedRowsNotInMF2

    widths = getattr(getattr(suite.resonances, "unresolved", None), "tabulatedWidths", None)
    if widths is None:
        return True
    rows = [(block.l1, values[6 * k + 1]) for block in body.l_blocks
            for values in [block.values] for k in range(block.n2)]
    return bool(unresolvedRowsNotInMF2(rows, widths))


def apply(suite, report) -> None:
    """State the node entries of the suite's tape data on its derived provenance. In place."""
    data = EndfTapeData.of(suite)
    if not data or not data.nodes:
        return
    nodes = {path: node for path, node in provenanceNodes(suite)}
    for path, fields in data.nodes.items():
        node = nodes.get(path)
        provenance = getattr(node, "provenance", None)
        if not isinstance(provenance, EndfProvenance) or provenance.sourceFormat != DERIVED:
            report.lost(f"kika's endfTapeData names {path}, which this suite has no derived "
                        f"ENDF bookkeeping for; what it held is not written")
            continue
        for name, value in fields.items():
            if name == "headerFields":
                provenance.headerFields.update(value)
            elif name == "mf6Lct":
                if isinstance(provenance.headerFields.get("mf6"), dict):
                    provenance.headerFields["mf6"]["lct"] = int(value)
            elif name == "mf6Awp":
                for product in (provenance.headerFields.get("mf6") or {}).get("products", ()):
                    product["awp"] = value.get(int(product["index"]), product["awp"])
            else:
                setattr(provenance, name, value)
