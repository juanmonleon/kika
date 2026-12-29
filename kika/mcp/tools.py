"""What each tool of the server does, as plain functions of a :class:`~kika.mcp.Workspace`.

Every energy that goes in or comes out is in eV, and every value has its unit beside it. The
functions return plain Python types; :func:`plot` returns the PNG's bytes too. Nothing is
computed here that kika does not already compute: these functions choose, call and trim.
"""
from __future__ import annotations

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .workspace import Workspace

__all__ = ["Curve", "QUANTITIES", "list_evaluations", "describe_file", "get_values", "plot",
           "search_exfor", "get_exfor", "check_evaluation"]

QUANTITIES = ("cross_section", "relative_uncertainty", "legendre_coefficient",
              "angular_distribution", "differential_cross_section")
_ANGULAR = ("angular_distribution", "differential_cross_section")

MAX_CURVES = 8
MAX_VALUES = 500
_MAX_FILES = 200
_MAX_FINDINGS = 50


@dataclass
class Curve:
    """One curve: a reaction (``mt``) of a file, or an EXFOR dataset."""

    file: str | None = None
    mt: int | None = None
    exfor: str | None = None
    label: str | None = None


# ------------------------------------------------------------------ files

def list_evaluations(ws: Workspace, folder: str | None = None, nuclide: str | None = None,
                     limit: int = 50) -> dict:
    """The ENDF and ACE files under *folder* (every served folder by default), from their headers."""
    from kika.library_index import index_ace, index_endf

    limit = max(1, min(int(limit), _MAX_FILES))
    roots = [ws.resolve(folder)] if folder else ws.folders
    wanted = _nuclide_name(nuclide) if nuclide else None
    found: dict[str, dict] = {}
    thermal: list[str] = []
    for root in roots:
        for fmt, index in (("endf", index_endf(root, recursive=True)),
                           ("ace", index_ace(root, recursive=True))):
            thermal += [p for p in index.thermal if p not in thermal and _served(ws, p)]
            # A duplicate has the nuclide and temperature of a file already listed: the same
            # nuclide of another library, which is what a comparison looks for.
            twins = [f for p in index.duplicates
                     for f in (index_endf if fmt == "endf" else index_ace)(p).files]
            for f in index.files + twins:
                if not _served(ws, f.path):
                    continue
                if wanted and f.target.lower() != wanted:
                    continue
                found.setdefault(f.path, {
                    "path": f.path, "nuclide": f.target, "format": fmt,
                    "temperature_K": f.temperature, "sublibrary_NSUB": f.nsub,
                    "size_MB": round(f.size / 1e6, 2), "_order": (f.Z, f.A or 0, f.M, f.path)})
    files = sorted(found.values(), key=lambda e: e.pop("_order"))
    return {"served_folders": [str(p) for p in ws.folders], "total": len(files),
            "files": files[:limit], "truncated": len(files) > limit,
            "thermal_scattering_files": [] if wanted else thermal[:limit]}


def _served(ws: Workspace, path: str) -> bool:
    """Whether a file found while walking is inside the folders once its links are followed."""
    try:
        ws.resolve(path)
        return True
    except (ValueError, OSError):
        return False


def _nuclide_name(text: str) -> str:
    """``Fe-56``, ``fe56``, ``26056`` and ``Fe56`` as the index spells it, in lower case."""
    from kika.library_index import target_name

    text = text.strip()
    if text.isdigit():
        z, a = divmod(int(text), 1000)
        return target_name(z, a or None).lower()
    return text.replace("-", "").replace(" ", "").lower()


def describe_file(ws: Workspace, file: str) -> dict:
    """What a file is, and the reactions it holds."""
    import kika

    path = ws.resolve(file)
    kind = kika.identify(path)
    out: dict[str, Any] = {"path": str(path), "format": kind}
    if kind == "endf":
        from kika.endf.inventory import tape_inventory

        tape = tape_inventory(path, scan=True)
        out.update(material=tape.zsymam, za=tape.za, mat=tape.mat, library=tape.library_tag,
                   sublibrary_NSUB=tape.nsub, problem=tape.problem,
                   files={f"MF{mf}": [_reaction(mt) for mt in tape.mt(mf)] for mf in tape.mf or ()})
        out["resonances"] = "MF2" in out["files"]
    elif kind in ("ace", "gnds", "g4ndl"):
        from kika.plotting import supported_quantities

        source = ws.parsed(path)
        out["quantities"] = [q for q in supported_quantities(source) if q in QUANTITIES]
        if kind == "ace" and hasattr(source, "mt_numbers"):
            out["reactions"] = [_reaction(mt) for mt in sorted(source.mt_numbers)]
        elif hasattr(source, "reactions"):
            out.update(nuclide=getattr(source, "target", None),
                       library=getattr(source, "evaluation", None))
            mts = {int(r.ENDF_MT) for group in (source.reactions, source.sums) for r in group
                   if getattr(r, "ENDF_MT", None) is not None}
            out["reactions"] = [_reaction(mt) for mt in sorted(mts)]
    else:
        out["note"] = "kika reads this format, but this server's tools take ENDF, ACE and GNDS files"
    return out


def _reaction(mt: int) -> dict:
    from kika._constants import mt_to_reaction

    return {"mt": int(mt), "reaction": mt_to_reaction(int(mt))}


# ------------------------------------------------------------------ curves

def _is_gnds(source: Any) -> bool:
    return (type(source).__name__ == "ReactionSuite"
            and getattr(getattr(source, "provenance", None), "sourceFormat", None) == "gnds")


def _is_tape(source: Any) -> bool:
    return type(source).__name__ == "ENDF"


def _reconstruct(source: Any) -> None:
    """σ(E) of an ENDF tape at 0 K, from its resonance parameters when it has them."""
    from kika.processing import pointwise_cross_sections

    try:
        pointwise_cross_sections(source, why="this cross section")
    except Exception as failure:
        raise ValueError(
            f"kika could not reconstruct the cross sections from the resonance parameters: {failure} "
            f"With reconstruct=false the numbers are those of MF3, which in the resonance range are "
            f"only a background and not the cross section.") from failure


def _curve(ws: Workspace, curve: Curve, quantity: str, *, energy: float | None = None,
           order: int | None = None, reconstruct: bool = True, uncertainty: bool = False,
           cosines: Sequence[float] | None = None, sigma: float = 1.0):
    """``(PlotItem, laws)`` of one curve. *laws* are the ENDF laws of a cross section's intervals."""
    if quantity not in QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; use one of {', '.join(QUANTITIES)}")
    if (curve.file is None) == (curve.exfor is None):
        raise ValueError("each curve needs either a file or an exfor dataset, and not both")
    if quantity in _ANGULAR and energy is None:
        raise ValueError(f"{quantity} needs the incident energy, in eV")
    if curve.exfor is not None:
        return _exfor_curve(ws, curve, quantity, energy, uncertainty, sigma), None
    if curve.mt is None:
        raise ValueError(f"{curve.file}: give the reaction as an ENDF MT number (describe_file lists them)")

    from kika.plotting import plottable

    source = ws.parsed(curve.file)
    selector: dict[str, Any] = {"mt": curve.mt}
    if quantity in ("legendre_coefficient", "cross_section") and uncertainty:
        selector.update(uncertainty=True, sigma=sigma)
    if quantity == "legendre_coefficient":
        selector["order"] = 1 if order is None else order
    elif quantity == "relative_uncertainty" and order is not None:
        selector["order"] = order
    elif quantity in _ANGULAR:
        selector["energy"] = energy
        if cosines is not None:
            selector["cosines"] = cosines
    if quantity in ("cross_section", "differential_cross_section"):
        if _is_tape(source):
            selector["reconstructed"] = "auto" if reconstruct else False
            if reconstruct:
                _reconstruct(source)
        elif _is_gnds(source) and quantity == "cross_section":
            return _gnds_cross_section(source, curve, reconstruct)
    item = plottable(source, quantity, label=curve.label, **selector)
    laws = None
    if quantity == "cross_section" and _is_tape(source):
        laws = _tape_laws(source, curve.mt, item)
    return item, laws


def _tape_laws(source: Any, mt: int, item: Any):
    """The interpolation laws of the section the curve was taken from."""
    from kika.algebra import interval_laws

    state = item.data.provenance.state
    pendf = getattr(source, "pendf", None) or {}
    section = pendf[mt] if state == "reconstructed" and mt in pendf else source.files[3].mt[mt]
    return interval_laws(len(item.data.x), section.energy_interpolation)


def _gnds_cross_section(suite: Any, curve: Curve, reconstruct: bool):
    """σ(E) of a GNDS file, reconstructed when its evaluated form is only a background."""
    from kika.algebra import interval_laws
    from kika.plotting import NotPlottable, PlotData, PlotItem, Provenance
    from kika.plotting.quantities import auto_label
    from kika.processing import DEFAULT_PENDF_CACHE_DIR
    from kika.processing.njoy_pendf_cache import pointwise_cross_sections_from_suite

    resonances = getattr(suite, "resonances", None)
    ranges = resonances is not None and bool(resonances.resolved or resonances.unresolved is not None)
    if reconstruct or not ranges:
        tables, _ = pointwise_cross_sections_from_suite(suite, cache_dir=DEFAULT_PENDF_CACHE_DIR)
        if curve.mt not in tables:
            raise NotPlottable(f"MT{curve.mt} is not in this file (it has {sorted(tables)})")
        table = tables[curve.mt]
        x, y, pairs = table.energies, table.values, table.energy_interpolation
        state = "reconstructed" if ranges else "evaluated"
    else:
        x, y, pairs = suite.reactionByENDF_MT(curve.mt).crossSection["eval"].toEndfRegions()
        state = "background"
    provenance = Provenance(format="gnds", evaluation=getattr(suite, "evaluation", None),
                            nuclide=getattr(suite, "target", None), reaction=curve.mt, state=state)
    data = PlotData(x=np.asarray(x, dtype=float), y=np.asarray(y, dtype=float), provenance=provenance,
                    label=curve.label or auto_label("cross_section", provenance))
    data.quantity, data.x_unit, data.y_unit = "cross_section", "eV", "b"
    return PlotItem(data), interval_laws(len(data.x), [(int(n), int(law)) for n, law in pairs])


#: EXFOR's own quantity code (SF6) for each quantity a dataset can be drawn as.
_EXFOR_SF6 = {"cross_section": "SIG", "differential_cross_section": "DA"}


def _exfor_curve(ws: Workspace, curve: Curve, quantity: str, energy, uncertainty: bool, sigma: float):
    """An EXFOR dataset as points, only when it measured the quantity asked for."""
    from kika.exfor import exfor_quantity
    from kika.plotting import plottable

    db = ws.exfor()
    metadata = db.get_dataset_metadata(curve.exfor)
    if metadata is None:
        raise ValueError(f"EXFOR dataset {curve.exfor} is not in the database")
    code = (metadata["reacode"] or "").strip()
    if quantity not in _EXFOR_SF6:
        raise ValueError(f"an EXFOR dataset cannot be drawn as {quantity}")
    if code.startswith("(") or exfor_quantity(code) != _EXFOR_SF6[quantity]:
        raise ValueError(f"EXFOR {curve.exfor} is {code or 'of an unknown quantity'}, which is not "
                         f"a {quantity.replace('_', ' ')}. get_exfor gives its numbers.")
    experiment = db.load_experiment(curve.exfor)
    selector = {} if energy is None else {"energy": energy}
    return plottable(experiment, quantity, label=curve.label, mt=curve.mt, uncertainty=uncertainty,
                     sigma=sigma, **selector)


def _identity(item: Any) -> dict:
    """Where a curve comes from: what a reader needs to not compare unlike things."""
    p = item.data.provenance
    out = {"label": item.data.label, "format": p.format, "evaluation": p.evaluation, "nuclide": p.nuclide,
           "mt": p.reaction, "state": p.state, "temperature_K": _number(p.temperature),
           "frame": p.frame, "detail": p.detail, "source": None if p.source is None else str(p.source)}
    return {k: v for k, v in out.items() if v is not None}


def _notes(items: Sequence[Any]) -> list[str]:
    """What makes these curves not quite comparable, if anything."""
    provenances = [i.data.provenance for i in items]
    states = {p.state for p in provenances}
    notes = []
    if "background" in states:
        notes.append("A curve marked 'background' is MF3 alone: in the resonance range it is not the "
                     "cross section, which needs the resonance parameters (reconstruct=true).")
    if "heated" in states and "reconstructed" in states:
        notes.append("'reconstructed' curves are at 0 K and 'heated' ones are Doppler broadened: they "
                     "differ at the resonances whatever the evaluations say.")
    temperatures = {round(p.temperature) for p in provenances if p.state == "heated" and p.temperature}
    if len(temperatures) > 1:
        notes.append(f"The heated curves are at different temperatures: {sorted(temperatures)} K.")
    if len({p.frame for p in provenances if p.frame}) > 1:
        notes.append("The angular curves are in different frames (CM and LAB).")
    return notes


def _number(value: Any) -> float | None:
    """A JSON-safe number: six significant digits, None for nan and infinities."""
    if value is None or not math.isfinite(value):
        return None
    return float(f"{float(value):.6g}")


# ------------------------------------------------------------------ values

def get_values(ws: Workspace, curves: Sequence[Curve], quantity: str = "cross_section",
               points: Sequence[float] | None = None, group_edges: Sequence[float] | None = None,
               energy: float | None = None, order: int | None = None, reconstruct: bool = True) -> dict:
    """Numbers of one or more curves on the same points or groups, and their differences from the first."""
    curves = _checked(curves)
    if any(c.exfor for c in curves):
        raise ValueError("measured points are not interpolated: use get_exfor for the data, then ask "
                         "here for the evaluation at the measured energies")
    if points is not None and group_edges is not None:
        raise ValueError("give points or group_edges, not both")
    if group_edges is not None and quantity != "cross_section":
        raise ValueError("group averages are only computed for cross_section")
    if points is None and group_edges is None and quantity != "relative_uncertainty":
        raise ValueError("give points (energies in eV, or cosines for an angular quantity) or, for "
                         "cross_section, group_edges in eV to get averages")
    asked = points if points is not None else group_edges
    if asked is not None and len(asked) > MAX_VALUES:
        raise ValueError(f"at most {MAX_VALUES} values per call")
    if asked is not None:
        asked = np.asarray(asked, dtype=float)
        if not np.all(np.isfinite(asked)):
            raise ValueError("points and group_edges must be finite numbers")
    if group_edges is not None and (len(asked) < 2 or asked[0] <= 0 or np.any(np.diff(asked) <= 0)):
        raise ValueError("group_edges must be at least two positive energies, increasing")
    if quantity in _ANGULAR and np.any(np.abs(asked) > 1):
        raise ValueError(f"the points of {quantity} are cosines, between -1 and 1")

    cosines = asked if quantity in _ANGULAR else None
    built = [_curve(ws, c, quantity, energy=energy, order=order, reconstruct=reconstruct, cosines=cosines)
             for c in curves]
    items = [item for item, _ in built]
    data = items[0].data
    out: dict[str, Any] = {"quantity": quantity, "unit": data.y_unit}
    if energy is not None:
        out["incident_energy_eV"] = energy
    if asked is None:
        out["curves"] = [_identity(item) | _groups(item) for item in items]
        out["notes"] = _notes(items)
        return out

    if group_edges is not None:
        out["group_edges_eV"] = asked.tolist()
        out["average"] = "flat weight in energy, over the part of the group each curve covers"
        columns = [_averages(item, laws, asked) for item, laws in built]
    else:
        out["cosines" if quantity in _ANGULAR else "energies_eV"] = asked.tolist()
        columns = [_at(item, laws, asked, quantity) for item, laws in built]
    out["curves"] = []
    for item, column in zip(items, columns):
        entry = _identity(item) | {"values": [_number(v) for v in column]}
        if item is not items[0]:
            with np.errstate(divide="ignore", invalid="ignore"):
                entry["percent_difference_from_first"] = [_number(v) for v in 100 * (column / columns[0] - 1)]
        out["curves"].append(entry)
    out["notes"] = _notes(items)
    if any(np.any(np.isnan(c)) for c in columns):
        out["notes"].append("null: outside the energies the file tabulates.")
    return out


def _checked(curves: Sequence[Curve]) -> list[Curve]:
    if not curves:
        raise ValueError("give at least one curve")
    if len(curves) > MAX_CURVES:
        raise ValueError(f"at most {MAX_CURVES} curves per call")
    return list(curves)


def _at(item: Any, laws, points: np.ndarray, quantity: str) -> np.ndarray:
    """A curve at *points*, by its own interpolation; nan outside its domain."""
    from kika.algebra import LINLIN, evaluate

    x, y = np.asarray(item.data.x, dtype=float), np.asarray(item.data.y, dtype=float)
    if quantity in _ANGULAR:      # already computed at these cosines
        return y
    inside = (points >= x[0]) & (points <= x[-1])
    if quantity == "cross_section" and y[0] == 0:
        inside |= points < x[0]             # below a threshold the cross section is zero
    if quantity == "relative_uncertainty":
        values = y[np.clip(np.searchsorted(x, points, side="right") - 1, 0, len(y) - 1)]
    else:
        values = evaluate(x, y, LINLIN if laws is None else laws, points)
    return np.where(inside, values, np.nan)


def _averages(item: Any, laws, edges: np.ndarray) -> np.ndarray:
    """The mean of a cross section over each group, over the part of it the table covers.

    A table that starts at zero starts at a threshold, and the cross section is zero below it.
    """
    from kika.algebra import LINLIN, group_averages

    x, y = np.asarray(item.data.x, dtype=float), np.asarray(item.data.y, dtype=float)
    low = min(edges[0], x[0]) if y[0] == 0 else x[0]
    return group_averages(x, y, LINLIN if laws is None else laws, np.clip(edges, low, x[-1]))


def _groups(item: Any) -> dict:
    """An uncertainty as the file gives it: one value per group of its own grid."""
    x, y = np.asarray(item.data.x, dtype=float), np.asarray(item.data.y, dtype=float)
    groups = len(x) - 1
    if groups > MAX_VALUES:
        raise ValueError(f"{item.data.label}: {groups} groups, over the limit of {MAX_VALUES}; give points")
    return {"group_edges_eV": x.tolist(), "values": [_number(v) for v in y[:groups]]}


# ------------------------------------------------------------------ plot

def plot(ws: Workspace, curves: Sequence[Curve], quantity: str = "cross_section",
         energy: float | None = None, order: int | None = None, reconstruct: bool = True,
         uncertainty: bool = False, difference: bool = False, x_range: Sequence[float] | None = None,
         y_range: Sequence[float] | None = None, log_x: bool | None = None, log_y: bool | None = None,
         title: str | None = None) -> tuple[bytes, dict]:
    """A PNG of the curves, and where each one comes from."""
    from matplotlib import pyplot as plt

    from kika.plotting import ComparisonBuilder, PlotBuilder

    curves = _checked(curves)
    for name, limits in (("x_range", x_range), ("y_range", y_range)):
        if limits is not None and (len(limits) != 2 or not limits[0] < limits[1]):
            raise ValueError(f"{name} is two increasing numbers")
    if difference and (curves[0].exfor or len(curves) < 2):
        raise ValueError("a difference panel needs a file as the first curve, the reference, and "
                         "at least one more curve")
    angular = quantity in _ANGULAR
    if log_x is None:
        log_x = not angular
    if log_y is None:
        log_y = quantity == "cross_section"
    items = [_curve(ws, c, quantity, energy=energy, order=order, reconstruct=reconstruct,
                    uncertainty=uncertainty or c.exfor is not None)[0] for c in curves]

    plt.switch_backend("Agg")
    options: dict[str, Any] = dict(style="light", figsize=(9, 6), dpi=130, notebook_mode=False,
                                   interactive=False)
    before = set(plt.get_fignums())
    try:
        if difference:
            builder = ComparisonBuilder(**options).set_reference(items[0])
            for c, item in zip(curves[1:], items[1:]):
                (builder.add_scatter_overlay if c.exfor else builder.add_comparison)(item)
            builder.set_difference_panel(mode="relative")
        else:
            builder = PlotBuilder(**options)
            for item in items:
                builder.add_data(item)
        builder.set_labels(title=title).set_scales(log_x=log_x, log_y=log_y)
        if x_range or y_range:
            builder.set_limits(x_lim=tuple(x_range) if x_range else None,
                               y_lim=tuple(y_range) if y_range else None)
        figure = builder.build()
        png = io.BytesIO()
        figure.savefig(png, format="png", dpi=130)
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
    summary = {"quantity": quantity, "x_unit": items[0].data.x_unit, "y_unit": items[0].data.y_unit,
               "curves": [_identity(item) for item in items], "notes": _notes(items)}
    if energy is not None:
        summary["incident_energy_eV"] = energy
    if difference and uncertainty:
        summary["notes"].append("The difference panel is drawn without the uncertainty bands.")
    return png.getvalue(), summary


# ------------------------------------------------------------------ EXFOR

def search_exfor(ws: Workspace, target: str, mt: int | None = None, quantity: str | None = None,
                 projectile: str = "n", author: str | None = None, year_min: int | None = None,
                 year_max: int | None = None, energy_min: float | None = None,
                 energy_max: float | None = None, limit: int = 30) -> dict:
    """The EXFOR datasets of a target, one row each. Energies in eV."""
    limit = max(1, min(int(limit), _MAX_FILES))
    db = ws.exfor()
    # The quantity is filtered here: X4Pro files a transmission under CS, and only EXFOR's own
    # code (SF6) tells it from a cross section. The energy ranges are read last because each
    # one means opening its dataset.
    rows = db.search_datasets(targets=[_exfor_target(target)], projectile=projectile,
                              mts=None if mt is None else [mt], year_min=year_min, year_max=year_max,
                              author=author,
                              energy_min_mev=None if energy_min is None else energy_min / 1e6,
                              energy_max_mev=None if energy_max is None else energy_max / 1e6,
                              include_energy_range=False)
    if quantity:
        rows = [r for r in rows if r["sf6"] == quantity.strip().upper()]
    shown = rows[:limit]
    ranges = db.energy_ranges([r["dataset_id"] for r in shown])
    db.close()

    def ev(value):
        return None if value is None else _number(value * 1e6)

    return {"total": len(rows), "truncated": len(rows) > limit, "datasets": [
        {"dataset": r["dataset_id"], "author": r["author"], "year": r["year"], "target": r["target"],
         "mt": r["mt"], "quantity": r["sf6"] or r["quant"], "reaction_code": r["reacode"], "points": r["ndat"],
         "energy_min_eV": ev(ranges[r["dataset_id"]][0]), "energy_max_eV": ev(ranges[r["dataset_id"]][1])}
        for r in shown]}


def _exfor_target(text: str) -> str:
    """``Fe56`` and ``26056`` as EXFOR's ``Fe-56``; ``Fe-0`` and ``Fe`` stay."""
    import re

    text = text.strip()
    if text.isdigit():
        from kika._constants import ATOMIC_NUMBER_TO_SYMBOL

        z, a = divmod(int(text), 1000)
        return f"{ATOMIC_NUMBER_TO_SYMBOL[z]}-{a}"
    match = re.fullmatch(r"([A-Za-z]{1,2})(\d+)(?:m(\d*))?", text)
    if not match:
        return text
    symbol, a, isomer = match.groups()
    return f"{symbol}-{a}" + ("-m" + isomer if isomer is not None else "")


def get_exfor(ws: Workspace, dataset: str, max_rows: int = 200) -> dict:
    """The points of one EXFOR dataset, with their errors and units. Energies in eV."""
    db = ws.exfor()
    try:
        experiment = db.load_experiment_general(dataset)
        metadata = db.get_dataset_metadata(dataset)
    finally:
        db.close()
    max_rows = max(1, min(int(max_rows), MAX_VALUES))
    table = experiment._data
    units = dict(experiment.units)
    columns = {}
    for name in table.columns:
        values = table[name].head(max_rows).tolist()
        numeric = all(v is None or isinstance(v, (int, float)) for v in values)
        if numeric:
            factor = 1.0
            if units.get(name) == "MeV":
                factor, units[name] = 1e6, "eV"
            values = [None if v is None else _number(v * factor) for v in values]
        else:
            values = [None if v is None else str(v) for v in values]
        columns[str(name)] = values
    return {"dataset": dataset, "author": metadata["author"], "year": metadata["year"],
            "target": metadata["target"], "mt": metadata["mt"], "reaction_code": metadata["reacode"],
            "units": {str(k): str(v) for k, v in units.items()}, "total_points": len(table),
            "truncated": len(table) > max_rows, "columns": columns}


# ------------------------------------------------------------------ checks

def check_evaluation(ws: Workspace, file: str, what: str = "all", level: str = "warn") -> dict:
    """kika's checks of one evaluation: how many findings of each level, and the worst of them."""
    import kika
    from kika.endf.checks.findings import _RANK

    path = ws.resolve(file)
    if not Path(path).is_file():
        raise ValueError("give one file; checking a whole library is `kika check FOLDER` on the command line")
    if level not in _RANK:
        raise ValueError(f"level is one of {', '.join(_RANK)}")
    report = kika.check(path, what=what, progress=False)
    counts = {name: sum(1 for f in report if f.level == name) for name in ("defect", "warn", "note")}
    listed = sorted((f for f in report if _RANK[f.level] >= _RANK[level]), key=lambda f: -_RANK[f.level])
    findings = []
    for finding in listed[:_MAX_FINDINGS]:
        entry = finding.to_dict()
        findings.append({"level": entry["level"], "check": entry["check"],
                         "location": entry["location_str"], "summary": entry["summary"]})
    return {"path": str(path), "checked": what, "counts": counts, "findings": findings,
            "truncated": len(listed) > _MAX_FINDINGS}
