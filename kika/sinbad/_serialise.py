"""One plain-Python shape per container, for programs that show an entry.

:meth:`kika.sinbad.DataObject.to_dict` and ``Content.to_dict`` live here so
that the classes that read the format stay about reading it. Everything
returned passes ``json.dumps(..., allow_nan=False)``: a number the entry does
not have is ``None``, never NaN.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import numpy as np

from kika.sinbad.content import (
    Content,
    Double,
    DoubleContent,
    ExternalContent,
    FactorChain,
    FunctionalForm,
    Geometry,
    Grid,
    GridContent,
    Gridded,
    Materials,
    Polynomial1d,
    Table,
    UnknownContent,
    XYs1d,
)
from kika.sinbad.exceptions import ContentTypeError

__all__ = ["content_to_dict", "data_object_to_dict", "scalar_to_dict"]


def _number(value: Any) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _numbers(values: Any) -> List[Any]:
    """An array as nested lists, with ``None`` for what is not a finite number."""
    array = np.asarray(values)
    if array.dtype == object:
        return [str(v) for v in array]
    if array.ndim > 1:
        return [_numbers(row) for row in array]
    return [_number(v) for v in array]


def scalar_to_dict(scalar: Any) -> Dict[str, Any]:
    """A :class:`Double` (``value``) or a ``Range`` (``min`` and ``max``), with its unit."""
    if isinstance(scalar, Double):
        out: Dict[str, Any] = {
            "label": scalar.label, "value": _number(scalar.value), "unit": scalar.unit,
        }
        if scalar.uncertainty is not None:
            out["standard_uncertainty"] = _number(scalar.uncertainty.standard)
        return out
    return {
        "label": scalar.label, "min": _number(scalar.min), "max": _number(scalar.max),
        "unit": scalar.unit,
    }


def _axis(axis: Any) -> Dict[str, Any]:
    out = {"index": axis.index, "label": axis.label, "unit": axis.unit}
    if isinstance(axis, Grid):
        out.update(
            style=axis.style, interpolation=axis.interpolation, values=_numbers(axis.values),
        )
    return out


def _table(c: Table) -> Dict[str, Any]:
    return {
        "view": "table",
        "rows": c.nrows,
        "columns": [
            {
                "name": column.name, "unit": column.unit, "role": column.role,
                "kind": column.kind, "text": column.is_text,
                "confidence_level": column.confidence_level,
                "calculated_by": column.calculated_by,
                "response_function": column.response_function,
                "values": _numbers(c[column.name]),
            }
            for column in c.columns
        ],
    }


def _gridded(c: Gridded) -> Dict[str, Any]:
    return {
        "view": "gridded",
        "shape": list(c.shape),
        "symmetry": c.symmetry,
        # Highest index first, which is the order of the dimensions of ``values``.
        "grids": [_axis(g) for g in c.axes.independent],
        "label": c.axes.dependent.label,
        "unit": c.axes.dependent.unit,
        "values": _numbers(c.values),
    }


def _xy(c: XYs1d) -> Dict[str, Any]:
    return {
        "view": "xy", "interpolation": c.interpolation,
        "axes": [_axis(a) for a in c.axes], "x": _numbers(c.x), "y": _numbers(c.y),
    }


def _materials(c: Materials) -> Dict[str, Any]:
    return {
        "view": "materials",
        "materials": [
            {
                "name": m.name, "density": _number(m.density), "density_unit": m.density_unit,
                "units": m.units, "nuclide_format": m.nuclide_format,
                "nuclides": [{"name": n.name, "amount": _number(n.amount)} for n in m.nuclides],
            }
            for m in c
        ],
    }


def _geometry(c: Geometry) -> Dict[str, Any]:
    return {
        "view": "geometry",
        "shapes": [
            {
                "kind": s.kind, "name": s.name, "description": s.description, "axis": s.axis,
                "lengths": [scalar_to_dict(v) for v in s.lengths.values()],
                "layers": [
                    {
                        "name": layer.name, "material": layer.material,
                        "min": _number(layer.min), "max": _number(layer.max), "unit": layer.unit,
                    }
                    for layer in s.layers
                ],
            }
            for s in c.shapes
        ],
    }


def _factors(c: FactorChain) -> Dict[str, Any]:
    return {
        "view": "factors", "operator": c.operator,
        "factors": [
            {
                **scalar_to_dict(f.value), "provenance": f.provenance,
                "uncertainty_as_published": f.uncertainty_as_published,
            }
            for f in c.factors
        ],
        "result": scalar_to_dict(c.result) if c.result is not None else None,
    }


def _raw(element: ET.Element) -> Dict[str, Any]:
    return {"view": "raw", "xml": ET.tostring(element, encoding="unicode").strip()}


def content_to_dict(content: Content) -> Dict[str, Any]:
    """See :meth:`kika.sinbad.content.Content.to_dict`."""
    if isinstance(content, Table):
        body = _table(content)
    elif isinstance(content, Gridded):
        body = _gridded(content)
    elif isinstance(content, GridContent):
        body = {"view": "grid", "grid": _axis(content.grid)}
    elif isinstance(content, XYs1d):
        body = _xy(content)
    elif isinstance(content, Polynomial1d):
        body = {
            "view": "polynomial", "axes": [_axis(a) for a in content.axes],
            "coefficients": _numbers(content.coefficients),
            "domain_min": _number(content.domain_min), "domain_max": _number(content.domain_max),
        }
    elif isinstance(content, Materials):
        body = _materials(content)
    elif isinstance(content, Geometry):
        body = _geometry(content)
    elif isinstance(content, FactorChain):
        body = _factors(content)
    elif isinstance(content, FunctionalForm):
        body = {"view": "function", "form": content.form, "parameters": _parameters(content)}
    elif isinstance(content, DoubleContent):
        body = {"view": "scalar", **scalar_to_dict(content.value)}
    elif isinstance(content, ExternalContent):
        body = {
            "view": "file", "ref": content.ref, "path": content.file.path,
            "format": content.file.format, "archive": content.file.archive,
        }
    elif isinstance(content, UnknownContent):
        body = _raw(content.element)
    else:
        raise ContentTypeError(f"{type(content).__name__} has no plain form")
    return {"kind": content.tag, **body}


def _parameters(content: FunctionalForm) -> List[Dict[str, Any]]:
    return [scalar_to_dict(p) for p in content.parameters.values()]


def _budget(obj: Any) -> Optional[Dict[str, Any]]:
    budget = obj.uncertainty_budget
    if budget is None:
        return None
    table = obj.content if isinstance(obj.content, Table) else None
    components = []
    for c in budget:
        relative = None
        if c.is_quantified and (table is not None or not (c.is_per_point or c.is_partial)):
            relative = _numbers(c.relative(table))
            if len(relative) == 1 and not c.is_per_point and not c.is_partial:
                relative = relative[0]
        components.append({
            "name": c.name, "as_published": c._as_published(),
            "confidence_level": c.confidence_level, "correlation_scope": c.correlation_scope,
            "status": c.status, "ref": c.ref, "source": c.source,
            # A fraction at 1 s.d.: one number for all the points, or one per row.
            "relative": relative,
        })
    return {
        "basis": budget.basis, "combination_rule": budget.combination_rule,
        "covariance": budget.covariance, "components": components,
    }


def data_object_to_dict(obj: Any, content: bool = True) -> Dict[str, Any]:
    """See :meth:`kika.sinbad.DataObject.to_dict`."""
    out: Dict[str, Any] = {
        "label": obj.label, "quantity": obj.quantity, "nature": obj.nature,
        "source": obj.source, "reaction": obj.reaction, "library": obj.library,
        "variant": obj.variant, "note": obj.note,
        "normalisation": obj.normalisation_label, "convention": obj.convention_label,
        "frame": obj.frame_label, "detectors": list(obj.detector_labels),
        "position": obj.position_label, "calculated_by": obj.calculated_by_label,
        "kind": obj.kind,
        "corrections": [
            {
                "kind": c.kind, "direction": c.direction, "applied": c.applied,
                "from": c.from_convention, "to": c.to_convention,
                "magnitude": scalar_to_dict(c.magnitude) if c.is_quantified else None,
                "status": c.status, "method": c.method,
            }
            for c in obj.corrections
        ],
    }
    if content:
        uncertainty = obj.uncertainty
        if uncertainty is not None:
            uncertainty = np.asarray(uncertainty, dtype=float)
            if uncertainty.size == 0:
                uncertainty = None
            elif uncertainty.size == 1 and obj.table.nrows > 1:
                uncertainty = np.full(obj.table.nrows, uncertainty.item())
        out["uncertainty"] = None if uncertainty is None else _numbers(uncertainty)
        out["uncertainty_budget"] = _budget(obj)
        out["content"] = content_to_dict(obj.content)
    return out
