"""The plot cards PLOTR and VIEWR share.

A plot is a dict with the axes and a list of ``curves``; a curve is a dict too.
``generate`` writes them, ``parse`` reads them back into the same dicts, and
``from_objects`` turns the dataclasses of ``viewr_defs`` and ``plotr_defs`` into
them. A field nobody set is left off its card, so that NJOY uses its own default
(automatic scales, generated axis labels, one plot per page).
"""

from __future__ import annotations

import warnings
from math import floor, log10

from ._base import (
    Lines, card_int, fmt_number, is_empty, number_list, parse_card_values, parse_quoted_string, quoted, records,
    resolve_mat_value, to_number,
)

PAGE = (("lori", 1), ("istyle", 2), ("size", 0.3), ("ipcol", 0))
WINDOW = ("iwcol", "factx", "facty", "xll", "yll", "ww", "wh", "wr")
FRAME = (("itype", 4), ("jtype", 0), ("igrid", 2), ("ileg", 0))
SOURCE = ("iverf", "nin", "matd", "mfd", "mtd", "temper", "nth", "ntp", "nkh")
STYLE = (("icon", 0), ("isym", 0), ("idash", 0), ("iccol", 0), ("ithick", 1), ("ishade", 0))
VIEW = (("xv", 15), ("yv", -15), ("zv", 15), ("x3", 2.5), ("y3", 6.5), ("z3", 2.5))
_REALS = {"size", "factx", "facty", "xll", "yll", "ww", "wh", "wr", "temper", "xtag", "ytag", "xpoint",
          *(key for key, _ in VIEW)}


def from_objects(job) -> dict:
    """The page fields and the plots of a ``ViewrPlot`` or a ``PlotrJob``."""
    page = job.page
    return {
        "lori": int(page.orientation), "istyle": int(page.font_style), "size": page.size,
        "ipcol": int(page.page_color),
        "plots": [_plot_from_object(plot) for plot in job.plots if plot.curves],
    }


def _plot_from_object(plot) -> dict:
    row = {
        "iplot": 1 if plot.new_page else -1, "iwcol": int(plot.window_color),
        "title1": plot.title1, "title2": plot.title2,
        "itype": int(plot.plot_type), "jtype": plot.alt_axis_type, "igrid": int(plot.grid),
        "ileg": int(plot.legend_style), "xtag": getattr(plot, "xtag", 0), "ytag": getattr(plot, "ytag", 0),
        "xlabel": plot.x_label, "ylabel": plot.y_label, "zlabel": plot.z_label,
        **{key: getattr(plot, key, 0) for key in WINDOW[1:]},
        "curves": [_curve_from_object(curve) for curve in plot.curves],
    }
    for axis, limits in (("x", plot.x_range), ("y", plot.y_range), ("z", plot.z_range)):
        if limits is not None and (limits.min, limits.max, limits.step) != (0, 0, 0):
            row.update({f"{axis}min": limits.min, f"{axis}max": limits.max, f"{axis}step": limits.step})
    return row


def _curve_from_object(curve) -> dict:
    row = {key: int(getattr(curve.style, key)) for key, _ in STYLE}
    row["legend"] = curve.legend
    source = getattr(curve, "source", None)
    if source is not None:
        row.update({key: getattr(source, key) for key in SOURCE})
    row.update({key: getattr(curve, key) for key in ("xtag", "ytag", "nform") if hasattr(curve, key)})
    view = getattr(curve, "view3d", None)
    if view is not None:
        row.update({key: getattr(view, key) for key, _ in VIEW})
    errors = ("yerr_upper", "yerr_lower", "xerr_upper", "xerr_lower")
    points = []
    for point in curve.data_2d:
        values = [getattr(point, name) for name in errors]
        points.append([point.x, point.y, *(values if any(values) else ())])
    row["points"] = points
    row["families"] = [[x, [list(pair) for pair in pairs]] for x, pairs in getattr(curve, "data_3d", ())]
    return row


# ------------------------------------------------------------------
# Writing
# ------------------------------------------------------------------


def generate(p: dict, from_tape: bool) -> Lines:
    """The cards from the page setup to ``99 /``; none when there is no plot.

    *from_tape* is True for PLOTR, whose curves come from ENDF tapes (card 8).
    """
    if p.get("plot_def") is not None:
        p = from_objects(p["plot_def"])
    plots = records(p.get("plots"), "plots")
    if not plots:
        return []
    lines = [_card(p, PAGE)]
    for number, plot in enumerate(plots, start=1):
        curves = records(plot.get("curves"), f"plot {number}: curves") or [{}]
        plot = _with_steps(plot)
        if from_tape and number == 1 and _from_deck(curves[0], from_tape):
            warnings.warn("NJOY 2016 may hang in PLOTR when the first curve takes its points from the deck; "
                          "put a curve read from a tape first", stacklevel=2)
        for index, curve in enumerate(curves):
            lines.extend(_curve_cards(plot, curve, index, from_tape))
    lines.append("99 /")
    return lines


def _with_steps(plot: dict) -> dict:
    """The plot with a step in every scale that has limits: NJOY stops on a linear
    scale without one."""
    plot = dict(plot)
    itype = abs(card_int(plot, "itype", 4))
    for axis, log in (("x", itype in (3, 4)), ("y", itype in (2, 4)), ("z", False)):
        low, high, step = (_real(plot, axis + part) for part in ("min", "max", "step"))
        low = 0 if low is None and high is not None else low
        if low is None or high is None or low == high:
            continue
        if log and min(low, high) <= 0:
            raise ValueError(f"plot: the {axis} axis is logarithmic and starts at {fmt_number(min(low, high))}")
        plot.update({f"{axis}min": low, f"{axis}max": high, f"{axis}step": step or (1 if log else _step(low, high))})
    return plot


def _step(low: float, high: float) -> float:
    """A round step that cuts the axis in 4 to 10."""
    raw = abs(high - low) / 8
    power = 10.0 ** floor(log10(raw))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= raw * 0.999)


def _real(row: dict, key: str) -> float | None:
    return None if is_empty(row.get(key)) else float(to_number(row[key], key))


def _from_deck(curve: dict, from_tape: bool) -> bool:
    return not from_tape or str(curve.get("iverf")).strip() == "0"


def _points(curve: dict) -> list[list]:
    """The rows ``x y [errors]`` of a curve, given as rows or as pasted lines."""
    points = curve.get("points")
    rows = points.splitlines() if isinstance(points, str) else points or []
    rows = [row for row in (number_list(r, "points") for r in rows) if row]
    for row in rows:
        if len(row) < 2:
            raise ValueError(f"a point needs x and y, and the row {row} has one value")
    return rows


def _curve_cards(plot: dict, curve: dict, index: int, from_tape: bool) -> Lines:
    itype = card_int(plot, "itype", 4)
    ileg = card_int(plot, "ileg", 0)
    # Card 2. iplot: 1 new page, -1 new axes on the page, 2, 3... one more curve on
    # the axes (negative: on the alternate one).
    if index:
        iplot = -(index + 1) if card_int(curve, "alternate", 0) else index + 1
        lines = [f"{iplot} /"]
    else:
        lines = [_trimmed(-1 if card_int(plot, "iplot", 1) < 0 else 1, *_window(plot))]
        # Cards 3 to 7
        lines += [_text(plot.get("title1")), _text(plot.get("title2"))]
        tag = [_number(plot, key) for key in ("xtag", "ytag")] if ileg == 1 else []
        lines.append(_card(plot, FRAME, _trim(tag)))
        for axis in ("x", "y", "z") if card_int(plot, "jtype", 0) else ("x", "y"):
            limits = [_number(plot, axis + part) for part in ("min", "max", "step")]
            lines.append("/" if None in limits else " ".join(limits) + " /")
            lines.append(_text(plot.get(axis + "label")))

    # Card 8: where the data come from. VIEWR reads and ignores it.
    from_deck = _from_deck(curve, from_tape)
    if from_deck:
        lines.append("0 /")
    else:
        head = [card_int(curve, "iverf", 6), card_int(curve, "nin", "{NIN}"),
                resolve_mat_value(curve.get("matd")), card_int(curve, "mfd", 3), card_int(curve, "mtd", "{MTD}")]
        lines.append(_trimmed(*head, *(_number(curve, key) for key in ("temper", "nth", "ntp", "nkh"))))
    if itype > 0:
        lines.append(_card(curve, STYLE))                                             # Card 9
    if ileg != 0:
        lines.append(_text(curve.get("legend")))                                      # Card 10
    if ileg == 2:
        lines.append(_trimmed(*(_number(curve, key) for key in ("xtag", "ytag", "xpoint"))))  # Card 10a
    if itype < 0:
        lines.append(_card(curve, VIEW))                                              # Card 11
    if from_deck:
        lines.extend(_data_cards(curve))
    return lines


def _data_cards(curve: dict) -> Lines:
    """Cards 12 to 14: the points of the deck itself."""
    nform = card_int(curve, "nform", 0)
    lines = [f"{nform} /"]
    if nform == 0:
        lines.extend(" ".join(fmt_number(v) for v in row) + " /" for row in _points(curve))
    else:
        for x, pairs in curve.get("families") or []:
            lines.append(f"{fmt_number(x)} /")
            lines.extend(" ".join(fmt_number(v) for v in pair) + " /" for pair in pairs)
            lines.append("/")
    lines.append("/")
    return lines


def _window(plot: dict) -> list:
    """Card 2 after iplot. Without a width and a height the plot fills the page."""
    values = [_number(plot, key) for key in WINDOW]
    if "0" in (values[5] or "0", values[6] or "0"):
        values[3:] = []
    return values


def _number(row: dict, key: str) -> str | None:
    return None if is_empty(row.get(key)) else fmt_number(row[key], key)


def _card(row: dict, fields, more=()) -> str:
    values = [fmt_number(default if is_empty(row.get(key)) else row[key], key) for key, default in fields]
    return " ".join([*values, *more]) + " /"


def _trim(values) -> list[str]:
    """Without the last values that are unset or 0, for which NJOY has its default."""
    values = list(values)
    while values and values[-1] in (None, "0"):
        values.pop()
    return ["0" if v is None else str(v) for v in values]


def _trimmed(*values) -> str:
    return " ".join([*_trim(values), "/"])


def _text(text) -> str:
    """A title or a label. PLOTR copies it to its tape without escaping quotes, and
    VIEWR stops at an apostrophe there, so it is written as a grave accent."""
    return "/" if is_empty(text) else quoted(str(text).replace("'", "`")) + "/"


# ------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------


def parse(card_lines: list[str], idx: int, result: dict, line_map: dict, from_tape: bool) -> None:
    """Read the cards from the page setup at *idx* into *result*."""
    if idx >= len(card_lines):
        return
    for key, _ in PAGE:
        line_map[key] = [idx]
    result.update(_named(card_lines[idx], [key for key, _ in PAGE]))
    idx += 1

    start = idx
    plots: list[dict] = []
    while idx < len(card_lines):
        c2 = parse_card_values(card_lines[idx])
        iplot = int(c2[0]) if c2 else 1
        if iplot == 99:
            break
        idx += 1
        curve: dict = {}
        if abs(iplot) == 1:
            plot = {"iplot": iplot, **dict(zip(WINDOW, (_value(k, v) for k, v in zip(WINDOW, c2[1:]))))}
            plots.append(plot)
            for key in ("title1", "title2"):
                plot[key] = _read_text(card_lines[idx]); idx += 1
            plot.update({key: value for key, value in FRAME})
            plot.update(_named(card_lines[idx], [key for key, _ in FRAME] + ["xtag", "ytag"])); idx += 1
            for axis in ("x", "y", "z") if plot["jtype"] else ("x", "y"):
                keys = [axis + part for part in ("min", "max", "step")]
                plot.update(zip(keys, (float(to_number(v)) for v in parse_card_values(card_lines[idx])))); idx += 1
                plot[axis + "label"] = _read_text(card_lines[idx]); idx += 1
            plot["curves"] = []
        else:
            plot = plots[-1]
            if iplot < 0:
                curve["alternate"] = 1

        source = _named(card_lines[idx], SOURCE); idx += 1
        if from_tape:
            curve.update(source)
        if plot["itype"] > 0:
            curve.update({key: value for key, value in STYLE})
            curve.update(_named(card_lines[idx], [key for key, _ in STYLE])); idx += 1
        if plot["ileg"] != 0:
            curve["legend"] = _read_text(card_lines[idx]); idx += 1
        if plot["ileg"] == 2:
            curve.update(_named(card_lines[idx], ("xtag", "ytag", "xpoint"))); idx += 1
        if plot["itype"] < 0:
            curve.update({key: value for key, value in VIEW})
            curve.update(_named(card_lines[idx], [key for key, _ in VIEW])); idx += 1
        if not from_tape or source.get("iverf") == 0:
            idx = _read_data(card_lines, idx, curve)
        plot["curves"].append(curve)

    result["plots"] = plots
    line_map["plots"] = list(range(start, idx))


def _read_data(card_lines: list[str], idx: int, curve: dict) -> int:
    c12 = parse_card_values(card_lines[idx]); idx += 1
    curve["nform"] = int(c12[0]) if c12 else 0

    def rows(idx):
        found = []
        while idx < len(card_lines):
            values = [float(to_number(v)) for v in parse_card_values(card_lines[idx])]
            idx += 1
            if not values:
                break
            found.append(values)
        return found, idx

    if curve["nform"] == 0:
        curve["points"], idx = rows(idx)
        return idx
    curve["families"] = []
    while idx < len(card_lines):
        head = parse_card_values(card_lines[idx]); idx += 1
        if not head:
            break
        pairs, idx = rows(idx)
        curve["families"].append([float(to_number(head[0])), pairs])
    return idx


def _value(key: str, token: str):
    number = to_number(token, key)
    return float(number) if key in _REALS else int(number)


def _named(line: str, keys) -> dict:
    return {key: _value(key, token) for key, token in zip(keys, parse_card_values(line))}


def _read_text(line: str) -> str:
    return parse_quoted_string(line) if "'" in line else ""
