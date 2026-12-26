"""The distributions of an evaluation as the energies and cosines that groups integrate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..algebra import HISTOGRAM, LINLIN, evaluate, integral, integration_weights, sample_on_union, union
from ..nuclear_data import model as m
from ..nuclear_data import spectrum_laws
from ..nuclear_data.model.functions.integration import tabulateFunction1d
from ..processing.groups.angular import CosineTable, Cosines, TwoBody
from ..processing.groups.spectra import TAIL, UNIT_BASE, Formula, Line, PhaseSpace, Table, Tables
from ..processing.tabulation.photon_lines import PhotonLines
from ..processing.tabulation.two_body import lessRecoil

__all__ = ["Emitted", "cosines", "energy_laws"]

#: Codes between incident energies, as they are read here.
_READ = {1: 1, 2: 2, 3: 3, 11: 1, 12: UNIT_BASE, 21: 1, 22: UNIT_BASE}
_JOINT = (2, 12, 22)


@dataclass(frozen=True)
class Emitted:
    """What reading a distribution takes besides the distribution.

    Attributes
    ----------
    what : str
        The reaction and the particle, for the messages.
    reaction : TwoBody
        The masses, in units of the neutron's, and the Q value in eV.
    by_unit_base : bool
        Law 2 between incident energies is read by unit base: a particle of MF6.
    lines : PhotonLines, optional
        Which lines the leading points of every table are.
    binding : bool
        A primary photon states the binding energy, from which the recoil is still to be taken.
    """

    what: str
    reaction: TwoBody
    by_unit_base: bool = False
    lines: Optional[PhotonLines] = None
    binding: bool = False


def energy_laws(form, emitted: Emitted) -> List[Tuple[Tuple, object]]:
    """The outgoing energy of a distribution, as ``(factors, law)`` for each of the laws it adds up.

    Parameters
    ----------
    form
        A distribution of the model, in its own frame.
    emitted : Emitted
        What was emitted and by which reaction.

    Raises
    ------
    ValueError
        If the energy follows from the angle (two bodies), or the form or an
        interpolation law has no reading here. It names the reaction.
    """
    what = emitted.what
    if isinstance(form, (m.AngularTwoBody, m.Isotropic2d)) or isinstance(getattr(form, "energy", None), m.LevelEnergy):
        raise ValueError(f"{what}: of two bodies the energy follows from the cosine; there is no spectrum apart from it")
    if isinstance(form, m.KalbachMann):
        return [((), _tables(form.f, emitted, _JOINT))]
    if isinstance(form, m.EnergyAngular):
        return [((), _tables(form.xys3d, emitted, _JOINT, _energy_of_joint))]
    if isinstance(form, m.AngularEnergy):
        return [((), _tables(form.xys3d, emitted, _JOINT, _energy_of_cosines))]
    if not isinstance(form, m.Uncorrelated) or form.energy is None:
        raise ValueError(f"{what}: a {type(form).__name__} states no outgoing energy")
    energy = form.energy
    if isinstance(energy, m.WeightedFunctionals):
        parts = [_table(w.weight) for w in energy.weighted]
        grid = union([x for x, _, _ in parts])
        whole = sum(sample_on_union(*p, grid) for p in parts)
        # The table of ones gives every factor the energies of all of them.
        over = () if np.all(whole == 1.0) else ((grid, np.ones(grid.size), LINLIN), lambda e: 1.0 / evaluate(grid, whole, LINLIN, e, outside="hold"))
        return [((part, *over), _law(w.functional, emitted)) for part, w in zip(parts, energy.weighted)]
    return [((), _law(energy, emitted))]


def cosines(form, what: str) -> Cosines:
    """The cosine of a distribution that states it apart from the energy.

    Raises
    ------
    ValueError
        If it does not, or an interpolation law has no reading here.
    """
    angular = getattr(form, "angular", None) if isinstance(form, (m.AngularTwoBody, m.Uncorrelated)) else form
    frame = m.Frame(form.productFrame).value
    if isinstance(angular, m.Isotropic2d):
        return Cosines([(HISTOGRAM, np.array([0.0, np.finfo(float).max]), [np.ones(1), np.ones(1)])], frame)
    if getattr(form, "isRecoil", False) or not isinstance(angular, (m.XYs2d, m.Regions2d)):
        raise ValueError(f"{what}: the evaluation does not give its cosine apart from the outgoing energy, or gives only that "
                         "of the other product")
    regions = []
    for region in _regions(angular):
        # Every table spans [-1, 1], where unit base is the plain law.
        code = _code(region, what, tuple(_READ))
        law = LINLIN if code == UNIT_BASE else code
        nodes = [np.asarray(f.coefficients) if isinstance(f, m.Legendre) else CosineTable(*_table(f)) for f in region.function1ds]
        regions.append((law, np.array(region.outerDomainValues, dtype=float), nodes))
    return Cosines(regions, frame)


def _regions(form) -> list:
    if isinstance(form, m.Regions2d):
        return [r for node in form.function2ds for r in _regions(node)]
    return [form]


def _code(region, what, known):
    code = int(region.endfInterpolationCode)
    if code not in known:
        raise ValueError(f"{what}: interpolation law {code} between incident energies is not supported")
    return _READ[code]


def _table(function):
    if isinstance(function, m.Constant1d):
        return np.array([function.domainMin, function.domainMax]), np.full(2, float(function.constant)), LINLIN
    return tabulateFunction1d(function)


def _tables(form, emitted, known=tuple(_READ), convert=None):
    regions, at, moving = [], 0, {}
    for region in _regions(form):
        code = _code(region, emitted.what, known)
        if code == LINLIN and emitted.by_unit_base:
            code = UNIT_BASE
        inner = region.function1ds if isinstance(region, m.XYs2d) else region.function2ds
        curves = [[_table(f)] for f in inner] if convert is None else convert(inner, emitted.what, code)
        tables = [Table(float(f.outerDomainValue), c) for f, c in zip(inner, curves)]
        if emitted.lines is not None:
            for table, names in zip(tables, emitted.lines.nodes[at:], strict=False):
                _set_apart(table, names, emitted.lines.primary, moving, at)
                at += 1
        regions.append((code, tables))
    if not moving:
        return Tables(regions, emitted.what)
    slope = emitted.lines.ratio
    return Tables(regions, emitted.what, [
        (Line(emitted.lines.primary[name], slope), np.array([found.get(k, 0.0) for k in range(at)]))
        for name, found in moving.items()])


def _set_apart(table, names, primary, moving, at):
    """Leave in *table* its lines at a fixed energy, and in ``moving[name][at]`` what each primary one has."""
    (x, y, laws), = table.curves
    stays = np.ones(len(x), dtype=bool)
    for k, name in enumerate(names):
        if name in primary:
            stays[k] = False
            found = moving.setdefault(name, {})
            found[at] = found.get(at, 0.0) + float(y[k])
    if not stays.all():
        # The laws are those of the intervals: the dropped points open the table.
        laws = laws if np.ndim(laws) == 0 else np.asarray(laws)[len(x) - int(stays.sum()):]
    table.curves, table.lines = [(x[stays], y[stays], laws)], int(stays[:len(names)].sum())


def _energy_of_joint(surfaces, what, _):
    """The integral over the cosine at every outgoing energy, under the law between them."""
    if not all(isinstance(s, m.XYs2d) for s in surfaces):
        raise ValueError(f"{what}: several interpolation laws between outgoing energies are not supported")
    return [[(np.array(s.outerDomainValues, dtype=float), np.array([_size(node) for node in s.function1ds]),
              int(s.endfInterpolationCode))] for s in surfaces]


def _size(node):
    if isinstance(node, m.Legendre):
        return float(node.coefficients[0]) if node.coefficients.size else 0.0
    return float(integral(*_table(node)))


def _energy_of_cosines(surfaces, what, code):
    """The integral over the cosine, as one curve; by unit base, one per cosine where their ranges differ."""
    given = []
    for s in surfaces:
        law = int(s.endfInterpolationCode)
        curves = [_table(f) for f in s.function1ds]
        kinds = {int(k) for _, _, laws in curves for k in np.atleast_1d(laws)}
        if law not in (HISTOGRAM, LINLIN) or not (kinds <= {LINLIN} or kinds <= {HISTOGRAM}):
            raise ValueError(f"{what}: interpolation law {law} between cosines with {sorted(kinds)} between outgoing energies "
                             "is not supported")
        given.append((law, np.array(s.outerDomainValues, dtype=float), [(x, y, min(kinds)) for x, y, _ in curves]))
    if code != UNIT_BASE or not any(len({(x[0], x[-1]) for x, _, _ in curves}) > 1 for _, _, curves in given):
        return [[_sum(integration_weights(mu, law), curves)] for law, mu, curves in given]
    every = np.unique(np.concatenate([mu for _, mu, _ in given]))
    out = []
    for law, mu, curves in given:
        if mu[0] != every[0] or mu[-1] != every[-1]:
            raise ValueError(f"{what}: tables of cosines that span different ranges are not supported")
        full = []
        for at in every:
            i = min(int(np.searchsorted(mu, at, side="right")) - 1, mu.size - 2)
            t = float(law == LINLIN or at == mu[-1]) * (at - mu[i]) / (mu[i + 1] - mu[i])
            full.append(curves[i + int(t)] if t in (0.0, 1.0) else _sum((1.0 - t, t), curves[i:i + 2]))
        out.append([(x, w * y, kind) for w, (x, y, kind) in zip(integration_weights(every, law), full)])
    return out


def _sum(weights, curves):
    grid = union([x for x, _, _ in curves])
    return grid, sum(w * sample_on_union(*c, grid) for w, c in zip(weights, curves)), curves[0][2]


def _law(energy, emitted):
    what = emitted.what
    if isinstance(energy, (m.XYs2d, m.Regions2d)):
        return _tables(energy, emitted)
    if isinstance(energy, m.DiscreteGamma):
        return Line(float(energy.value))
    if isinstance(energy, m.DiscretePhotonEnergy) and energy.primaryFlag != 2:
        return Line(float(energy.energy))
    r = emitted.reaction
    if isinstance(energy, m.PrimaryGamma):
        start = lessRecoil(energy.value, r.target) if emitted.binding else float(energy.value)
        return Line(start, r.target / (r.target + r.projectile))
    if isinstance(energy, m.NBodyPhaseSpace):
        from .._constants import NEUTRON_MASS_AMU

        whole = float(energy.mass.convertedTo("amu").value) / NEUTRON_MASS_AMU
        return PhaseSpace(int(energy.numberOfProducts), r.target / (r.target + r.projectile), r.q,
                          (whole - r.product) / whole)
    nodes = energy.incidentEnergies() if hasattr(energy, "incidentEnergies") else np.zeros(0)
    if nodes.size < 2:
        raise ValueError(f"{what}: a {type(energy).__name__} has no reading here")
    if isinstance(energy, m.GeneralEvaporation):
        return _scaled_table(energy, nodes, what)

    def values(function, at=nodes):
        return np.asarray(function.evaluate(at, outOfRange="hold"), dtype=float)

    def smallest(function):
        low = float(values(function).min())
        if not low > 0:
            raise ValueError(f"{what}: a parameter of the {type(energy).__name__} is not positive")
        return low

    threshold = -np.inf if energy.U is None else -energy.upperBound(0.0)
    common = dict(nodes=nodes, threshold=threshold, norm=energy._norm, what=what)
    reach = energy.upperBound(nodes[-1])
    if isinstance(energy, (m.SimpleMaxwellianFission, m.Evaporation)):
        theta = energy.theta
        power = 0.5 if isinstance(energy, m.SimpleMaxwellianFission) else 1.0
        return Formula(lambda x, t: x ** power * np.exp(-x / t), lambda e: (values(theta, e),), scale=smallest(theta),
                       top=min(reach, TAIL * float(values(theta).max())), **common)
    if isinstance(energy, m.Watt):
        a, b = energy.a, energy.b
        most, more = float(values(a).max()), float(values(b).max())
        smallest(b)
        return Formula(lambda x, a, b: 0.5 * (np.exp(np.sqrt(b * x) - x / a) - np.exp(-np.sqrt(b * x) - x / a)), lambda e: (values(a, e), values(b, e)), scale=min(smallest(a), 1.0 / more),
                       top=min(reach, most * (np.sqrt(TAIL) + 0.5 * np.sqrt(most * more)) ** 2), **common)
    if isinstance(energy, m.MadlandNix):
        T, light, heavy = energy.T_M, *(float(q.convertedTo("eV").value) for q in (energy.EFL, energy.EFH))
        low, high = smallest(T), float(values(T).max())
        # The formula has a logarithm at the energy per nucleon of each fragment.
        steps = np.sqrt(low) * 0.25 ** np.arange(12.0)
        marks = np.concatenate([(np.sqrt(f) + np.r_[-steps, 0.0, steps]) ** 2 for f in (light, heavy)])
        return Formula(lambda x, t: spectrum_laws.madland_nix(x, light, heavy, t), lambda e: (values(T, e),), scale=low,
                       top=(np.sqrt(heavy) + np.sqrt(TAIL * high)) ** 2, marks=marks, **common)
    raise ValueError(f"{what}: a {type(energy).__name__} has no reading here")


def _scaled_table(energy, nodes, what):
    theta = np.asarray(energy.theta.evaluate(nodes, outOfRange="hold"), dtype=float)
    x, y, laws = energy._g()
    if np.ptp(theta) != 0 or energy.upperBound(nodes[0]) < x[-1] * theta[0]:
        raise ValueError(f"{what}: a table scaled by a parameter that depends on the incident energy, or cut by it, is not "
                         "supported")
    return Tables([(LINLIN, [Table(float(e), [(x * theta[0], y / theta[0], laws)]) for e in nodes[[0, -1]]])], what)
