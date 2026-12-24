"""The neutrons of the levels that OpenMC absorbs.

ENDF-6 lets a level of (n,p) or (n,alpha) emit a neutron afterwards, with a yield that is the fraction
of the events that do. OpenMC absorbs every reaction of MT 600-849 (``src/endf.cpp``) and the neutron
with it. Here that fraction of the level joins the reaction the format names after what comes out
(MT22 for a neutron and an alpha) and the level keeps the events without a neutron.
"""
from __future__ import annotations

import copy
from typing import Dict

import numpy as np

from kika import algebra
from kika.processing.photon_production import productionOf

from .exceptions import HDF5FormatError, HDF5UnsupportedError
from .names import MONTE_CARLO_LABEL, heatedLabel, isDisappearance

__all__ = ["withoutAbsorbedNeutrons"]

#: The MT of each light particle's levels and sum, and the MT with a neutron beside that particle.
_WITH_NEUTRON = ((range(600, 650), 103, 28), (range(650, 700), 104, 32), (range(700, 750), 105, 33),
                 (range(750, 800), 106, 34), (range(800, 850), 107, 22))

#: The tolerance of the shares, and of their product with a photon yield.
_SHARE_TOLERANCE = 1.0e-4


def _named(mt):
    """The sum that *mt* belongs to, and the MT with a neutron beside the same particle."""
    found = next(((total, n) for levels, total, n in _WITH_NEUTRON if mt in levels or mt == total), None)
    if found is None:
        raise HDF5UnsupportedError(f"MT{mt} emits a neutron and OpenMC absorbs that reaction")
    return found


def _table(multiplicity, what):
    from kika.nuclear_data import model as m

    form = multiplicity.form
    if isinstance(form, m.Constant1d):
        return np.array([0.0, np.inf]), np.full(2, float(form.constant)), algebra.LINLIN
    if isinstance(form, m.Polynomial1d) and len(form.coefficients) == 1:
        return np.array([0.0, np.inf]), np.full(2, float(form.coefficients[0])), algebra.LINLIN
    if isinstance(form, m.XYs1d) and form.interpolation == m.Interpolation.linlin:
        return np.asarray(form.xs, dtype=float), np.asarray(form.ys, dtype=float), algebra.LINLIN
    raise HDF5UnsupportedError(f"{what}: a {type(form).__name__} yield cannot follow the neutron to another reaction")


def _constant(multiplicity, what):
    _, y, _ = _table(multiplicity, what)
    if np.ptp(y) != 0.0:
        raise HDF5UnsupportedError(f"{what}: a yield that changes with energy, in a reaction OpenMC absorbs")
    return float(y[0])


def _forward(x):
    """The energies with the second of two equal ones moved up, as the cross sections' grid has them."""
    x = np.array(x, dtype=float)
    steps = np.flatnonzero(np.diff(x) == 0) + 1
    x[steps] *= 1.0 + 1.0e-12
    return x


def _scaled(product, share, what):
    """*product* with ``share(E)`` times its yield."""
    from kika.nuclear_data import model as m

    x, y, law = _table(product.multiplicity, what)
    if np.ptp(y) == 0.0:
        u, v = share[0], share[1] * y[0]
    else:
        u, v = algebra.multiply((*share, algebra.LINLIN), (x, y, law), tol=_SHARE_TOLERANCE)
    out = copy.copy(product)
    out.multiplicity = m.Multiplicity(form=m.XYs1d(xs=_forward(u), ys=v, axes=m.multiplicityAxes()))
    return out


def _joined(suite, host, levels, temps):
    """MT *host* with the neutron part of *levels* (``(reaction, neutron, yield)``)."""
    from kika.nuclear_data import model as m

    reaction = next((r for r in suite.reactions if r.ENDF_MT == host), None)
    if reaction is None:
        raise HDF5UnsupportedError(f"MT{levels[0][0].ENDF_MT} emits a neutron, OpenMC absorbs it, and there is no MT{host} "
                                   f"to take it")
    own = next((p for p in reaction.outputChannel.products if p.pid == "n"), None)
    if own is None or _constant(own.multiplicity, f"MT{host}") != 1.0:
        raise HDF5UnsupportedError(f"MT{host} does not emit one neutron")
    parts = [(reaction, own, 1.0), *levels]
    first = heatedLabel(next(iter(temps)))
    tables = [(np.asarray(r.crossSection.forms[first].xs), y * np.asarray(r.crossSection.forms[first].ys), algebra.LINLIN)
              for r, _, y in parts]
    x, rows = algebra.shares(tables, tol=_SHARE_TOLERANCE)
    laws, frames = [], set()
    for (r, neutron, _), row in zip(parts, rows):
        form = neutron.distribution[MONTE_CARLO_LABEL]
        if isinstance(form, m.DistributionMixture):
            raise HDF5UnsupportedError(f"MT{r.ENDF_MT}: a neutron of several laws, in a reaction OpenMC absorbs")
        frames.add(form.productFrame)
        laws.append(m.Weighted(weight=m.XYs1d(xs=_forward(x), ys=row), functional=form))
    if len(frames) > 1:
        raise HDF5FormatError(f"MT{host} and the levels that join it give their neutrons in different frames")
    neutron = copy.copy(own)
    neutron.distribution = m.Distribution()
    neutron.distribution[MONTE_CARLO_LABEL] = m.DistributionMixture(weighted=laws, label=MONTE_CARLO_LABEL)

    out = copy.copy(reaction)
    out.crossSection = m.CrossSection()
    for T in temps:
        label = heatedLabel(T)
        forms = [(r.crossSection.forms[label], y) for r, _, y in parts]
        longest = max((f for f, _ in forms), key=len)
        ys = np.zeros(len(longest))
        for form, y in forms:
            ys[len(ys) - len(form):] += y * np.asarray(form.ys)
        out.crossSection[label] = m.XYs1d(xs=longest.xs, ys=ys, axes=m.crossSectionAxes(), label=label)
    out.outputChannel = copy.copy(reaction.outputChannel)
    out.outputChannel.products = type(reaction.outputChannel.products)()
    products = out.outputChannel.products.products
    products.append(neutron)
    for (r, n, _), row in zip(parts, rows):
        products.extend(_scaled(p, (x, row), f"MT{r.ENDF_MT} {p.label}")
                        for p in r.outputChannel.products if p is not n and productionOf(p) is None)
    return out


def _remainder(reaction, neutron, fraction, temps):
    """*reaction* without the events that emit the neutron; the other products keep their yields."""
    from kika.nuclear_data import model as m

    out = copy.copy(reaction)
    out.crossSection = m.CrossSection()
    for T in temps:
        label = heatedLabel(T)
        form = reaction.crossSection.forms[label]
        out.crossSection[label] = m.XYs1d(xs=form.xs, ys=np.asarray(form.ys) * (1.0 - fraction),
                                          axes=m.crossSectionAxes(), label=label)
    out.outputChannel = copy.copy(reaction.outputChannel)
    out.outputChannel.products = type(reaction.outputChannel.products)()
    out.outputChannel.products.products.extend(p for p in reaction.outputChannel.products if p is not neutron)
    return out


def _reducedSum(reaction, levels, temps):
    """The sum of the levels, less the part of them that emits a neutron."""
    from kika.nuclear_data import model as m

    if any(productionOf(p) is None for p in reaction.outputChannel.products):
        raise HDF5UnsupportedError(f"MT{reaction.ENDF_MT} has products of its own, and levels that emit a neutron in a "
                                   f"reaction OpenMC absorbs")
    out = copy.copy(reaction)
    out.crossSection = m.CrossSection()
    for T in temps:
        label = heatedLabel(T)
        form = reaction.crossSection.forms[label]
        ys = np.array(form.ys, dtype=float)
        for level, _, fraction in levels:
            part = level.crossSection.forms[label]
            if len(part) > len(ys):
                raise HDF5FormatError(f"MT{level.ENDF_MT} opens below MT{reaction.ENDF_MT}, the sum it belongs to")
            ys[len(ys) - len(part):] -= fraction * np.asarray(part.ys)
        out.crossSection[label] = m.XYs1d(xs=form.xs, ys=np.maximum(ys, 0.0), axes=m.crossSectionAxes(), label=label)
    return out


def withoutAbsorbedNeutrons(suite, temps, report) -> Dict[int, object]:
    """``{MT: reaction to write}`` for the reactions the neutrons of absorbed levels change; ``None`` leaves one out.

    A reaction read from an OpenMC file is written as it was read.
    """
    from kika.nuclear_data import model as m

    found: Dict[int, list] = {}
    for reaction in suite.reactions:
        mt = reaction.ENDF_MT
        provenance = getattr(reaction, "provenance", None)
        read = isinstance(provenance, m.Hdf5Provenance) and "center_of_mass" in provenance.attributes
        if mt is None or read or not isDisappearance(mt) or reaction.outputChannel is None:
            continue
        neutron = next((p for p in reaction.outputChannel.products if p.pid == "n"), None)
        if neutron is None:
            continue
        fraction = _constant(neutron.multiplicity, f"MT{mt}")
        if not 0.0 < fraction <= 1.0:
            raise HDF5UnsupportedError(f"MT{mt}: {fraction:g} neutrons per event, in a reaction OpenMC absorbs")
        found.setdefault(_named(mt), []).append((reaction, neutron, fraction))
    out: Dict[int, object] = {}
    for (total, host), levels in found.items():
        out[host] = _joined(suite, host, levels, temps)
        whole = [r.ENDF_MT for r, _, y in levels if y == 1.0]
        for reaction, neutron, fraction in levels:
            out[reaction.ENDF_MT] = None if fraction == 1.0 else _remainder(reaction, neutron, fraction, temps)
        summed = next((r for r in suite.sums if r.ENDF_MT == total), None)
        if summed is not None:
            out[total] = _reducedSum(summed, levels, temps)
        names = ", ".join(f"MT{r.ENDF_MT} ({y:g})" for r, _, y in levels)
        report.approximated(
            f"{len(levels)} reactions that OpenMC absorbs emit a neutron, in the fraction of the events given in brackets: "
            f"{names}. That fraction of each is written in MT{host}, with the photon yields of the reaction; the reaction keeps the "
            f"cross section of the events without a neutron" + (f", and {len(whole)} that always emit one are left out" if whole else ""),
            unaffectedScopes=())
    return out
