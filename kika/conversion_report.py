"""The report of a format conversion: what reading each file and writing it lost or changed.

One file or a batch, in three renderings like kika's other reports: ``to_dict()``
(schema ``kika-conversion-report/1``), ``to_text()`` and ``to_html()``. Build it with
:func:`kika.convert`, or from :class:`ConversionRecord` entries.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

from kika.endf.reconstruction_report import (
    _CSS, FAIL, NOTE, PASS, WARN, _badge, _e, _html_table, _MARK, _Raw, file_sha256)
from kika.nuclear_data.model.conversion import ConversionReport, _foldMessages

__all__ = ["SCHEMA", "ConversionRecord", "ConversionRunReport"]

SCHEMA = "kika-conversion-report/1"

#: The format names as people write them.
FORMAT_NAMES = {"endf": "ENDF-6", "gnds": "GNDS", "g4ndl": "G4NDL", "hdf5": "OpenMC HDF5", "ace": "ACE"}

#: Each stage's entries, by what they mean for the result; every entry is in exactly one.
GROUPS = (("lost", "Lost"), ("changed", "Changed"), ("notes", "Notes"), ("routine", "How the format records it"))


@dataclass
class ConversionRecord:
    """One file through a conversion: its two reports, or why it stopped (``error``)."""

    source: str
    target: Optional[str]
    format: str
    sourceFormat: Optional[str] = None
    read: Optional[ConversionReport] = None
    write: Optional[ConversionReport] = None
    error: Optional[str] = None
    material: Optional[dict] = None


def stage(report: Optional[ConversionReport]) -> Optional[dict]:
    """``{lost, changed, notes, routine}``: the report's entries, each in one group."""
    if report is None:
        return None
    routine = set(report.routine)
    out = {key: [] for key, _ in GROUPS}
    for kind, group in (("losses", "lost"), ("unsupported", "lost"), ("approximations", "changed"),
                        ("warnings", "notes")):
        for message in getattr(report, kind):
            out["routine" if message in routine else group].append(message)
    return out


def _status(entry) -> str:
    if entry["error"] is not None:
        return FAIL
    stages = [s for s in entry["stages"].values() if s]
    if any(s["lost"] for s in stages):
        return WARN
    if any(s["changed"] or s["notes"] for s in stages):
        return NOTE
    return PASS


def _entry(record: ConversionRecord) -> dict:
    source = Path(record.source)
    entry = dict(
        source=dict(path=str(source), name=source.name, format=record.sourceFormat,
                    sha256=file_sha256(source) if source.is_file() else None),
        target=dict(path=None if record.target is None else str(record.target), format=record.format),
        material=record.material or {},
        error=record.error,
        stages=dict(read=stage(record.read), write=stage(record.write)))
    entry["status"] = _status(entry)
    return entry


class ConversionRunReport:
    """A conversion report. ``files`` holds one entry per file, in the order converted."""

    def __init__(self, data: dict):
        self._data = data

    @classmethod
    def build(cls, records: Sequence[ConversionRecord]) -> "ConversionRunReport":
        from kika._config import LIBRARY_VERSION
        formats = sorted({r.format for r in records})
        return cls(dict(schema=SCHEMA,
                        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        software=dict(kika_version=LIBRARY_VERSION),
                        format=formats[0] if len(formats) == 1 else None,
                        files=[_entry(r) for r in records]))

    @property
    def files(self) -> List[dict]:
        return self.to_dict()["files"]

    @property
    def status(self) -> str:
        """The worst of the files: ``"failed"``, ``"warning"``, ``"note"`` or ``"passed"``."""
        found = {f["status"] for f in self._data["files"]}
        return next((s for s in (FAIL, WARN, NOTE) if s in found), PASS)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self._data))

    def to_json(self, **kwargs) -> str:
        return json.dumps(self._data, **({"indent": 1} | kwargs))

    def to_text(self) -> str:
        return _render_text(self._data)

    def to_html(self) -> str:
        return _render_html(self._data)

    def save(self, path):
        """Write by extension: ``.html``/``.htm``, ``.json``, anything else as text."""
        path = Path(path)
        suffix = path.suffix.lower()
        body = (self.to_html() if suffix in (".html", ".htm") else
                self.to_json() if suffix == ".json" else self.to_text())
        path.write_text(body, encoding="utf-8")
        return path

    def __repr__(self):
        files = self._data["files"]
        return f"<ConversionRunReport {len(files)} file(s) to {_target(self._data)}: {_headline(self._data)[1].lower()}>"

    def _repr_html_(self):
        return _render_html(self._data, fragment=True)


# --------------------------------------------------------------------------- page content

_HEADLINE = {PASS: "Converted without loss", NOTE: "Converted, with changes or notes to read",
             WARN: "Converted, with data lost", FAIL: "Not converted"}

_GROUP_MEANING = {
    "lost": "Data in the source that is not in the result, or a construct the reader could not handle.",
    "changed": "Data that is in the result but changed on the way. It looks like data, so it is listed.",
    "notes": "Something looked odd in the source, or a choice was made where the source said nothing. "
             "Nothing was lost.",
    "routine": "How the target format records something that is there: a layout, a required label, "
               "a link rewritten. Nothing was lost or changed in the data.",
}


def _target(d) -> str:
    return FORMAT_NAMES.get(d["format"], d["format"] or "several formats")


def _count(stage_, group):
    return len(stage_[group]) if stage_ else 0


def _counts(entry) -> dict:
    return {key: sum(_count(s, key) for s in entry["stages"].values()) for key, _ in GROUPS}


def _headline(d):
    files = d["files"]
    status = next((s for s in (FAIL, WARN, NOTE) if any(f["status"] == s for f in files)), PASS)
    if len(files) == 1:
        f = files[0]
        if f["error"]:
            return FAIL, _HEADLINE[FAIL], f["error"]
        c = _counts(f)
        return f["status"], _HEADLINE[f["status"]], _tally_sentence(c)
    by = {s: sum(1 for f in files if f["status"] == s) for s in (PASS, NOTE, WARN, FAIL)}
    parts = [f"{n} {text}" for s, n, text in (
        (PASS, by[PASS], "without loss"), (NOTE, by[NOTE], "with changes or notes"),
        (WARN, by[WARN], "with data lost"), (FAIL, by[FAIL], "not converted")) if n]
    head = {FAIL: f"{by[FAIL]} of {len(files)} files not converted",
            WARN: f"{len(files) - by[FAIL]} files converted, {by[WARN]} with data lost",
            NOTE: f"{len(files)} files converted, with changes or notes to read",
            PASS: f"{len(files)} files converted without loss"}[status]
    return status, head, "; ".join(parts) + "."


def _tally_sentence(c) -> str:
    words = [(c["lost"], "lost"), (c["changed"], "changed"), (c["notes"], "note")]
    shown = [f"{n} {w}{'s' if w == 'note' and n != 1 else ''}" for n, w in words if n]
    text = ("Entries: " + ", ".join(shown) + ".") if shown else "Nothing lost, changed or noted."
    if c["routine"]:
        text += f" {c['routine']} entr{'y' if c['routine'] == 1 else 'ies'} on how the format records it."
    return text


def _stage_title(entry, key) -> str:
    if key == "read":
        fmt = FORMAT_NAMES.get(entry["source"]["format"], entry["source"]["format"] or "source")
        return f"Reading the {fmt} file"
    return f"Writing {FORMAT_NAMES.get(entry['target']['format'], entry['target']['format'])}"


def _who(entry) -> str:
    m = entry["material"]
    target = m.get("target") or ""
    match = re.fullmatch(r"([A-Za-z]+)(\d+.*)", target)
    return f"{match[1]}-{match[2]}" if match else (target or entry["source"]["name"])


def _material_text(entry) -> str:
    m = entry["material"]
    evaluation = m.get("evaluation") or ""
    bits = [f"MAT {m['mat']}" if m.get("mat") is not None else None,
            None if re.fullmatch(r"\s*\d+-\s*[A-Za-z]+-\s*\d+\w*\s*", evaluation) else evaluation or None,
            f"{m['projectile']} projectile" if m.get("projectile") not in (None, "n") else None]
    return " · ".join(b for b in bits if b)


def _render_html(d, fragment=False):
    status, headline, detail = _headline(d)
    files = d["files"]
    one = len(files) == 1
    title = (f"{_who(files[0])} to {_target(d)}" if one else f"{len(files)} files to {_target(d)}")
    out = ['<div class="kika-report">',
           '<p class="eyebrow">kika · format conversion</p>',
           f"<h1>{_e(title)}</h1>",
           f'<p class="sub">kika {_e(d["software"]["kika_version"])} · '
           f'{_e(d["generated_utc"].replace("T", " ").replace("+00:00", " UTC"))}</p>',
           f'<div class="verdict {_verdict_class(status)}"><span class="mark">{_MARK[status]}</span>'
           f'<div><p class="big">{_e(headline)}</p><p>{_e(detail)}</p></div></div>']
    if not one:
        out.append('<h2 id="kc-files">Files</h2>')
        out.append('<p class="lead">One row per file. The counts add both stages, reading and writing; '
                   "each file's section below says which stage each entry comes from.</p>")
        out.append(_html_table(
            ("Status", "File", "Material", "Lost", "Changed", "Notes", "Written to"),
            [(_Raw(_badge(f["status"])),
              _Raw(f'<a href="#kc-file-{k}">{_e(f["source"]["name"])}</a>'),
              _who(f), *(_count_cell(f, g) for g in ("lost", "changed", "notes")),
              f["error"] and "not written" or Path(f["target"]["path"] or "").name)
             for k, f in enumerate(files)],
            numeric=(3, 4, 5), nowrap=(0, 1), tall=len(files) > 12))
    for k, f in enumerate(files):
        out.extend(_file_html(f, k, one))
    out.append('<h2 id="kc-about">About the entries</h2>')
    for key, name in GROUPS:
        out.append(f'<div class="tol"><strong>{_e(name)}.</strong> {_e(_GROUP_MEANING[key])}</div>')
    out.append("</div>")
    content = "<style>" + _CSS + "</style>" + "\n".join(out)
    if fragment:
        return content
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="light dark">'
            f"<title>Conversion: {_e(title)}</title></head>"
            '<body style="margin:0;background:Canvas">' + content + "</body></html>")


def _verdict_class(status) -> str:
    return {PASS: "pass", NOTE: "pass", WARN: "warn", FAIL: "fail"}[status]


def _count_cell(entry, group):
    n = _counts(entry)[group]
    return n if n else "-"


def _file_html(f, k, one):
    out = [f'<h2 id="kc-file-{k}">{"" if one else _badge(f["status"]) + " "}{_e(f["source"]["name"])}</h2>']
    rows = [("Material", " · ".join(x for x in (_who(f), _material_text(f)) if x)),
            ("Source", f["source"]["path"]),
            ("SHA-256", f["source"]["sha256"] or "-"),
            ("Written to", f["target"]["path"] if not f["error"] else "nothing written")]
    out.append('<div class="meta"><section><dl>' + "".join(
        f"<dt>{_e(a)}</dt><dd>{f'<code>{_e(b)}</code>' if a in ('Source', 'SHA-256', 'Written to') else _e(b)}</dd>"
        for a, b in rows) + "</dl></section></div>")
    if f["error"]:
        out.append(f'<div class="group"><div class="ghead">{_badge(FAIL)}<span class="ttl">Stopped</span></div>'
                   f"<p>{_e(f['error'])}</p></div>")
    for key in ("read", "write"):
        s = f["stages"][key]
        if s is None:
            continue
        out.append(f"<h3>{_e(_stage_title(f, key))}</h3>")
        shown = False
        for group, name in GROUPS[:3]:
            if not s[group]:
                continue
            shown = True
            folded = _foldMessages(s[group])
            out.append(f'<div class="group"><div class="ghead">{_badge(_GROUP_STATUS[group])}'
                       f'<span class="ttl">{_e(name)}</span><span class="muted">{len(s[group])} '
                       f"entr{'y' if len(s[group]) == 1 else 'ies'}</span></div>")
            out.append(_items_html(folded))
            out.append("</div>")
        if not shown:
            out.append('<p class="muted">Nothing lost, changed or noted.</p>')
        if s["routine"]:
            out.append(f"<details><summary>{len(s['routine'])} entr{'y' if len(s['routine']) == 1 else 'ies'} "
                       "on how the format records it</summary>"
                       f'<ul class="notes">' + "".join(f"<li>{_message(m)}</li>" for m in _foldMessages(s["routine"]))
                       + "</ul></details>")
    return out


_GROUP_STATUS = {"lost": WARN, "changed": NOTE, "notes": NOTE}


def _items_html(messages, first=8):
    shown = messages[:first]
    html = '<ul class="items">' + "".join(f"<li>{_message(m)}</li>" for m in shown) + "</ul>"
    if len(messages) > first:
        html += (f"<details><summary>Show the other {len(messages) - first}</summary><ul class=\"items\">"
                 + "".join(f"<li>{_message(m)}</li>" for m in messages[first:]) + "</ul></details>")
    return html


def _message(text) -> str:
    """Escaped, with the ``**emphasis**`` some converters write as bold."""
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", _e(text))


def _render_text(d) -> str:
    status, headline, detail = _headline(d)
    files = d["files"]
    lines = [f"kika format conversion to {_target(d)}  (kika {d['software']['kika_version']}, "
             f"{d['generated_utc']})", "", f"{headline}. {detail}"]
    for f in files:
        lines += ["", f"== {f['source']['name']}  [{f['status']}]", f"   from {f['source']['path']}",
                  f"   to   {f['target']['path'] if not f['error'] else 'nothing written'}"]
        if f["error"]:
            lines.append(f"   stopped: {f['error']}")
        for key in ("read", "write"):
            s = f["stages"][key]
            if s is None:
                continue
            lines.append(f"  {_stage_title(f, key)}")
            if not any(s[group] for group, _ in GROUPS):
                lines.append("    Nothing lost, changed or noted.")
            for group, name in GROUPS:
                if s[group]:
                    lines.append(f"    {name} ({len(s[group])})")
                    lines += [f"      - {m}" for m in _foldMessages(s[group])]
    return "\n".join(lines) + "\n"
