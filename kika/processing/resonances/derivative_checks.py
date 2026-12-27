"""Checks of the resonance derivatives, made on the evaluation being processed.

The formulas are held to the reconstruction itself: every listed number is moved, the
region is prepared and evaluated again, and the change is compared with the derivatives.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
import re

import numpy as np

from .parallel import _lower_thread_priority
from .prepare import evaluate_region, prepare_resonances
from .r_matrix import _ChannelFunctions
from .unresolved import _physics

__all__ = ["DerivativeCheck", "DerivativeCheckError"]

VALUE_TOLERANCE = 1e-10
PROBE_TOLERANCE = 5e-7
IDENTITY_TOLERANCE = 1e-9
CONDITION_LIMIT = 4.5e4
_STEP = 3e-4
_HIDDEN, _HIDDEN_ROUNDS, _LEVEL = .1, 3, 1e-5
_BLOCK_BYTES = 32 * 1024**2
_PROBE_WIDTHS = (-2., -.4, .5, 3.)
_CENTRAL = ((1, 8 / 12), (-1, -8 / 12), (2, -1 / 12), (-2, 1 / 12))
_FORWARD = ((0, -25 / 12), (1, 48 / 12), (2, -36 / 12), (3, 16 / 12), (4, -3 / 12))


class DerivativeCheckError(RuntimeError):
    """The derivatives of the resonance cross sections failed one of their checks."""


@dataclass(frozen=True)
class DerivativeCheck:
    """What the checks of one region found; every figure is the largest over the energies tried.

    Attributes
    ----------
    energies : int
        Energies tried: up to four around each level and the two ends of the region; 32 in an unresolved region.
    probes : dict
        Difference between the derivatives and the change of the reconstruction, over the larger
        of that change and the sum of the moduli of the terms: with every listed number that is not
        zero moved at once (``"all"``), one kind
        at a time (``"ER"``, ``"GN"``...), the widths listed as zero (``"zero"``), and the numbers
        that weigh little in the probe of their kind, moved apart (``"hidden"``).
    identity : float or None
        R-matrix: the derivative of the total from its own formula against the sum over the reactions.
    condition : float or None
        R-matrix: largest condition number of the channel matrix without the nearest level.
    unprobed : tuple of str
        Kinds whose effect on every reaction is lost in the rounding of the reconstruction.
    unseen : int
        Parameters whose derivative could be off by 1 % without any probe showing it. Not worked out
        in an unresolved region, where it and ``unseen_effect`` are 0.
    unseen_effect : float
        Largest change of any reaction, over the total cross section, when one of those
        parameters moves by its own value (a resonance energy, by the width of its level), to
        first order. Widths listed as zero do not enter.
    repeated : dict
        The probes that went over the limit and were made again there with a third of the step, with
        the difference of the first time. ``probes`` has that of the second.
    """
    energies: int
    probes: dict = field(default_factory=dict)
    identity: float | None = None
    condition: float | None = None
    unprobed: tuple = ()
    unseen: int = 0
    unseen_effect: float = 0.
    repeated: dict = field(default_factory=dict)


def check_values(order, energies, values, region, context):
    """Hold the cross sections of the derivative kernel to those of the reconstruction."""
    sigma = evaluate_region(energies, region, context, native=True)
    worst = max(np.max(abs(row - sigma.get(mt, 0.)) / sigma[1]) for mt, row in zip(order, values))
    if not worst <= VALUE_TOLERANCE:
        raise DerivativeCheckError(f"the cross sections computed with the derivatives differ from the reconstruction "
                                   f"by {worst:.1e} of the total")


def check_region(derivatives, workers=1):
    """Run every check that needs the whole region, and raise if one fails."""
    energies = probe_energies(derivatives)
    sigma = evaluate_region(energies, derivatives._region, derivatives._context, native=True)[1]
    names, steps = _directions(derivatives.parameters)
    repeated = {}
    probes, share, reach = _probe(derivatives, energies, names, steps, sigma, workers, repeated)
    unprobed = tuple(n for n in names if n not in probes)
    values, limit = np.array([p.value for p in derivatives.parameters]), _linear_steps(derivatives)
    level = limit * np.minimum(1, _LEVEL / np.maximum(reach * limit, 1e-300))
    kinds = [k for k, n in enumerate(names) if n != "all"]
    for _ in range(_HIDDEN_ROUNDS):
        hidden = share < _HIDDEN
        turn = {names[k]: _representable(np.where(hidden, level, 0.) * np.sign(steps[k]), values) for k in kinds}
        turn = {name: s for name, s in turn.items() if s.any()}
        if not turn:
            break
        again = {}
        found, more, _ = _probe(derivatives, energies, list(turn), np.array(list(turn.values())), sigma, workers, again)
        if again:
            repeated["hidden"] = max(repeated.get("hidden", 0.), *again.values())
        if found:
            probes["hidden"] = max(probes.get("hidden", 0.), *found.values())
        share = np.maximum(share, more)
    unseen = np.any(steps[kinds] != 0, axis=0) & (share * .01 <= PROBE_TOLERANCE)
    widths = _level_widths(derivatives.parameters)
    whole = np.array([widths.get((p.group, p.resonance), 0.) if p.name == "ER" else abs(p.value) for p in derivatives.parameters])
    identity, condition = _flux_identity(derivatives, energies, workers) if derivatives._r_matrix else (None, None)
    problems = [f"the change of the reconstruction differs by {v:.1e} (moving {k})" for k, v in probes.items()
                if not v <= PROBE_TOLERANCE]
    if identity is not None and not identity <= IDENTITY_TOLERANCE:
        problems.append(f"the sum over the reactions differs from the total by {identity:.1e}")
    if condition is not None and not condition <= CONDITION_LIMIT:
        problems.append(f"the channel matrix has a condition number of {condition:.1e}")
    if problems:
        raise DerivativeCheckError(f"derivatives of the resonance range {derivatives.low:g} to {derivatives.high:g} eV: "
                                   + "; ".join(problems))
    return DerivativeCheck(len(energies), probes, identity, condition, unprobed,
                           int(unseen.sum()), float(np.max((reach * whole)[unseen], initial=0.)), repeated)


def _probe(derivatives, energies, names, steps, sigma, workers, repeated):
    """Largest difference of each direction, and for each column its largest share of its direction and its effect per unit step.

    Every column belongs to one direction besides ``"all"``.
    """
    kinds = [k for k, n in enumerate(names) if n != "all"]
    moved = np.flatnonzero(steps.any(axis=0))
    every, some = len(moved) == steps.shape[1], steps[:, moved]
    owner, combined = (some[kinds] != 0).argmax(axis=0), abs(some[kinds]).sum(axis=0)
    floor = 5 / PROBE_TOLERANCE * 40 * np.finfo(float).eps * sigma
    predicted = np.zeros((len(derivatives._order), len(energies), len(names)))
    moduli = np.zeros_like(predicted)
    share, reach = np.zeros(steps.shape[1]), np.zeros(steps.shape[1])
    for chosen, _, block in derivatives._blocks(energies, workers):
        block = block if every else block[..., moved]
        predicted[:, chosen] = block @ some.T
        block = abs(block)
        moduli[:, chosen] = block @ abs(some.T)
        reach[moved] = np.maximum(reach[moved], (block / sigma[chosen][:, None]).max(axis=(0, 1)))
        sums = moduli[:, chosen][..., kinds]
        inverse = np.divide(1., sums, out=np.zeros_like(sums), where=sums > floor[chosen][:, None])
        share[moved] = np.maximum(share[moved], (block * inverse[..., owner]).max(axis=(0, 1)) * combined)
    probes = {}
    for k, name in enumerate(names):
        change = _change(derivatives, steps[k], energies, _FORWARD if name == "zero" else _CENTRAL, workers)
        size = np.maximum(moduli[..., k], abs(change))
        seen = size > floor
        if seen.any():
            off = np.divide(abs(predicted[..., k] - change), size, out=np.zeros_like(size), where=seen)
            if np.max(off) > PROBE_TOLERANCE:
                repeated[name] = float(np.max(off))
                _probe_again(derivatives, energies, steps[k], name, off, floor, workers)
            probes[name] = float(np.max(off))
    return probes, share, reach


def _probe_again(derivatives, energies, steps, name, off, floor, workers):
    """Where a probe fails, a third of its step: the error of the difference falls 81 times, that of a derivative does not."""
    bad = off > PROBE_TOLERANCE
    at = np.flatnonzero(bad.any(axis=0))
    steps = _representable(steps / 3, np.array([p.value for p in derivatives.parameters]))
    predicted, moduli = np.zeros((2, len(derivatives._order), len(at)))
    for chosen, _, block in derivatives._blocks(energies[at], workers):
        predicted[:, chosen], moduli[:, chosen] = block @ steps, abs(block) @ abs(steps)
    change = _change(derivatives, steps, energies[at], _FORWARD if name == "zero" else _CENTRAL, workers)
    size = np.maximum(moduli, abs(change))
    again = bad[:, at] & (size > floor[at])
    off[:, at] = np.where(again, abs(predicted - change) / np.where(again, size, 1), off[:, at])


def _linear_steps(derivatives):
    """The largest step of each listed number: a part of the width, or of the distance for a level far outside the region."""
    widths = _level_widths(derivatives.parameters)
    centres = {(p.group, p.resonance): p.value for p in derivatives.parameters if p.name == "ER"}
    out = np.zeros(len(derivatives.parameters))
    for i, p in enumerate(derivatives.parameters):
        width, centre = widths.get((p.group, p.resonance), 0.), centres.get((p.group, p.resonance), derivatives.low)
        distance = max(derivatives.low - centre, centre - derivatives.high, 0.)
        far = distance > 30 * width
        if p.name == "ER":
            out[i] = 1e-3 * min(distance, abs(centre)) if far else _STEP * min(width, abs(centre))
        else:
            out[i] = (10 if far else 1) * _STEP * (abs(p.value) or width)
    return out


def _representable(steps, values):
    """Steps rounded so that value +- step and value +- 2 step are floating-point numbers."""
    unit = np.spacing(4 * np.maximum(abs(values), abs(steps)))
    return np.sign(steps) * np.maximum(unit, np.round(abs(steps) / unit) * unit)


def check_unresolved(derivatives):
    """The same probes for the average parameters of an unresolved region, at 32 energies."""
    energies = np.geomspace(derivatives.low, derivatives.high, 32)[1:-1]
    energies = np.r_[derivatives.low, energies, derivatives.high]
    values, moved = derivatives._evaluate(energies)
    check_averages(values, energies, derivatives._region)
    rng = np.random.default_rng(20261226)
    kinds = np.array([p.name for p in derivatives.parameters])
    draw = lambda: _STEP * rng.choice((-1., 1.), len(kinds)) * rng.uniform(.5, 1., len(kinds))
    steps = {"all": draw(), **{str(k): np.where(kinds == k, draw(), 0.) for k in np.unique(kinds)}}
    rounding = 40 * np.finfo(float).eps * values[1]
    probes, unprobed = {}, []
    for name, step in steps.items():
        change = dict.fromkeys(moved, 0.)
        for t, weight in _CENTRAL:
            side = _physics(energies, _scaled_groups(derivatives, 1 + t * step))
            change = {mt: change[mt] + weight * side[mt] for mt in moved}
        found = [abs(moved[mt] @ step - change[mt])[seen] / size[seen] for mt in moved
                 for size in [np.maximum(abs(moved[mt]) @ abs(step), abs(change[mt]))]
                 for seen in [size > 5 / PROBE_TOLERANCE * rounding] if seen.any()]
        if found:
            probes[name] = float(max(map(np.max, found)))
        else:
            unprobed.append(name)
    worst = max(probes, key=probes.get)
    if not probes[worst] <= PROBE_TOLERANCE:
        raise DerivativeCheckError(f"derivatives of the unresolved range {derivatives.low:g} to {derivatives.high:g} eV: "
                                   f"the change of the averages differs by {probes[worst]:.1e} (moving {worst})")
    return DerivativeCheck(len(energies), probes, unprobed=tuple(unprobed))


def check_averages(values, energies, region):
    """Hold the averages computed with the derivatives to the dilute cross sections."""
    sigma = _physics(energies, region.groups)
    worst = max(np.max(abs(values[mt] - sigma[mt]) / sigma[1]) for mt in values)
    if not worst <= VALUE_TOLERANCE:
        raise DerivativeCheckError(f"the averages computed with the derivatives differ from the unresolved cross "
                                   f"sections by {worst:.1e} of the total")


def _scaled_groups(derivatives, factors):
    def scaled(average, factor):
        return replace(average, constant=None if average.constant is None else average.constant * factor,
                       curves=tuple((x, tuple(v * factor for v in y), law) for x, y, law in average.curves))
    factor = {(p.l, p.j, p.name): f for p, f in zip(derivatives.parameters, factors)}
    out = []
    for g in derivatives._region.groups:
        at = [factor.get((int(g.l), float(g.spin), name), 1.) for name in ("D", "GN0", "GG", "GF", "GX")]
        out.append(replace(g, spacing=scaled(g.spacing, at[0]), averages=tuple(map(scaled, g.averages, at[1:]))))
    return out


def probe_energies(derivatives):
    """Four energies around each level and the two ends of the region."""
    low, high = max(derivatives.low, 1e-3), np.nextafter(derivatives.high, 0)
    centres, widths = {}, _level_widths(derivatives.parameters)
    for p in derivatives.parameters:
        if p.name == "ER":
            centres[p.group, p.resonance] = p.value
    near = [e + x * widths.get(level, 0.) for level, e in centres.items() for x in _PROBE_WIDTHS]
    inside = [e for e in near if low < e < high]
    return np.unique([low, *inside, high])


def _level_widths(parameters):
    widths = {}
    for p in parameters:
        if p.group is not None and p.name != "ER":
            widths[p.group, p.resonance] = widths.get((p.group, p.resonance), 0.) + abs(p.value)
    return widths


def _directions(parameters):
    """Names and ``steps[direction, parameter]``: all the numbers at once, each kind, and the widths listed as zero."""
    rng = np.random.default_rng(20261226)
    widths = _level_widths(parameters)
    kinds = np.array([re.sub(r"\d+$", "", p.name) for p in parameters])
    value = np.array([p.value for p in parameters])
    width = np.array([widths.get((p.group, p.resonance), abs(p.value)) for p in parameters])
    scale = np.where(kinds == "ER", np.minimum(width, abs(value)), abs(value))

    def draw(chosen):
        step = _STEP * scale * rng.choice((-1., 1.), len(value)) * rng.uniform(.5, 1., len(value))
        return _representable(np.where(chosen & (scale > 0), step, 0.), value)

    out = {"all": draw(np.ones(len(value), bool)), **{str(k): draw(kinds == k) for k in np.unique(kinds)}}
    out["zero"] = np.where((value == 0) & (kinds != "ER"), _STEP * width * rng.uniform(.5, 1., len(value)), 0.)
    out = {k: v for k, v in out.items() if v.any()}
    return list(out), np.array(list(out.values()))


def _change(derivatives, steps, energies, stencil, workers=1):
    """The change of the reconstruction along ``steps``, by a fourth-order difference: ``[reaction, energy]``."""
    resonances, context, region = derivatives._source
    out = np.zeros((len(derivatives._order), len(energies)))

    def moved(t):
        moves = {p: t * s for p, s in zip(derivatives.parameters, steps) if s}
        prepared = prepare_resonances(_moved(resonances, region, moves), context)
        side = next(r for r in prepared.regions if r.low == derivatives.low and r.approximation != "Unresolved")
        return evaluate_region(energies, side, context, native=True)

    with ThreadPoolExecutor(max(1, min(workers, len(stencil))), initializer=_lower_thread_priority) as pool:
        for (_, weight), sigma in zip(stencil, pool.map(moved, [t for t, _ in stencil])):
            for r, mt in enumerate(derivatives._order):
                out[r] += weight * sigma.get(mt, 0.)
    return out


def _moved(resonances, region, moves):
    """The resonances with ``moves[parameter]`` added to the listed numbers."""
    out = copy(resonances)
    out.resolved = list(resonances.resolved)
    target = out.resolved[region] = copy(resonances.resolved[region])
    target.formalism = copy(target.formalism)
    rows = {}
    for p, step in moves.items():
        if p.group is not None:
            rows.setdefault(p.group, {}).setdefault(p.resonance, []).append((p.name, step))
    radii = {int(p.name[2:]): p.value + step for p, step in moves.items() if p.group is None}
    if hasattr(target.formalism, "resonanceParameters"):
        _move_breit_wigner(target.formalism, rows, radii)
    else:
        _move_r_matrix(target.formalism, rows, radii)
    return out


def _move_breit_wigner(formalism, rows, radii):
    fields = dict(ER="energy", GN="neutronWidth", GG="captureWidth", GF="fissionWidth")
    table = formalism.resonanceParameters = copy(formalism.resonanceParameters)
    table.spinGroups = [copy(g) for g in table.spinGroups]
    for i, group in enumerate(table.spinGroups):
        if group.L in radii:
            group.scatteringRadius = radii[group.L]
        group.resonances = list(group.resonances)
        for row, moves in rows.get(i, {}).items():
            old = group.resonances[row]
            new = {fields[name]: (getattr(old, fields[name]) or 0.) + step for name, step in moves}
            if old.totalWidth:
                new["totalWidth"] = old.totalWidth + sum(step for name, step in moves if name != "ER")
            group.resonances[row] = replace(old, **new)


def _move_r_matrix(formalism, rows, radii):
    formalism.spinGroups = [copy(g) for g in formalism.spinGroups]
    reactions = {r.label: r for r in formalism.resonanceReactions}
    for i, group in enumerate(formalism.spinGroups):
        group.channels = [copy(c) for c in group.channels]
        names, fission = [], iter(("GFA", "GFB"))
        for channel in group.channels:
            reaction = reactions[channel.resonanceReaction]
            neutron = reaction.reactionMT == 2 or reaction.label == "elastic"
            names.append("GG" if reaction.eliminated else "GN" if neutron else next(fission, None))
            if neutron and channel.L in radii:
                channel.hardSphereRadius = channel.scatteringRadius = radii[channel.L]
        group.energies, group.widths = list(group.energies), list(group.widths)
        for row, moves in rows.get(i, {}).items():
            widths = list(group.widths[row])
            for name, step in moves:
                if name == "ER":
                    group.energies[row] += step
                else:
                    widths[int(name[3:]) - 1 if name.startswith("GAM") else names.index(name)] += step
            group.widths[row] = widths


def _flux_identity(derivatives, energies, workers):
    """Largest difference between d(total) from the forward amplitude and the sum over the reactions, and the condition."""
    worst, condition = 0., 1.
    sectors = [s for s in derivatives._sectors if len(s.er)]
    columns = max((s.a.shape[0] * (2 + s.a.shape[1]) for s in sectors), default=1)
    size = max(4 * workers, _BLOCK_BYTES // (8 * len(derivatives._order) * columns))
    for start in range(0, len(energies), size):
        chosen = energies[start:start + size]
        functions = _ChannelFunctions(chosen)
        functions.plan([c for s in sectors for c in s.channels])
        for sector in sectors:
            difference, number = _sector_identity(derivatives, sector, functions, chosen, workers)
            worst, condition = max(worst, difference), max(condition, number)
    return float(worst), float(condition)


def _sector_identity(derivatives, sector, functions, energies, workers):
    count, channels = sector.a.shape
    # Unit slopes, so that the columns are the bare (energy, capture width, amplitude) of each level.
    bare = copy(sector)
    bare.energy_slope, bare.width_slope = np.zeros_like(sector.a), np.ones_like(sector.a)
    bare.capture_sign = np.ones(count)
    columns = np.arange(count * (2 + channels)).reshape(count, 2 + channels)
    summed = np.zeros((len(derivatives._order), len(energies), columns.size))
    values, total = np.zeros(summed.shape[:2]), np.zeros(len(energies))
    derivatives._accumulate(bare, functions, columns, None, summed, values, total, workers)
    boundary, p, phases = bare._functions(functions)
    logarithmic = boundary + 1j * p
    d = 1 / (bare.er - energies[:, None] - .5j * bare.gamma)
    # The pole of the nearest level is added after the inversion: with it, the matrix is singular in the limit.
    rows, nearest = np.arange(len(energies)), np.argmax((abs(logarithmic) @ (bare.a * bare.a).T) * abs(d), axis=1)
    pole, amplitude = d[rows, nearest], bare.a[nearest]
    d[rows, nearest] = 0.
    products = (bare.a[:, :, None] * bare.a[:, None, :]).reshape(count, -1)
    far = np.eye(channels) - (d @ products).reshape(len(energies), channels, channels) * logarithmic[:, None, :]
    inverse = np.linalg.inv(far)
    column = np.einsum("icd,id->ic", inverse, amplitude)
    dressed = 1 / (1 / pole - np.sum(amplitude * logarithmic * column, axis=1))
    inverse += (dressed[:, None] * column)[:, :, None] * np.einsum("ic,icd->id", amplitude * logarithmic, inverse)[:, None, :]
    factor = 4 * np.pi * 0.01 / (bare.k2 * energies) * bare.weight
    amplitudes = np.zeros((len(energies), count, 2 + channels), dtype=complex)
    for e in bare.entrances:
        b = inverse[:, e, :] @ bare.a.T * d
        b[rows, nearest] = dressed * column[:, e]
        fb = (factor * p[:, e] * np.exp(-2j * phases[:, e]))[:, None] * b
        fbb = fb * b
        amplitudes[:, :, 0] -= fbb
        amplitudes[:, :, 1] += .5j * fbb
        amplitudes[:, :, 2:] += 2 * fb[:, :, None] * inverse[:, None, e, :]
    closed = amplitudes.imag
    # The modulus, because the imaginary part goes through zero; at least a thousandth of the largest of its kind there.
    size = abs(summed).sum(axis=0).reshape(closed.shape) + abs(amplitudes)
    size = np.maximum(size, 1e-3 * size.max(axis=1, keepdims=True))
    difference = abs(summed.sum(axis=0).reshape(closed.shape) - closed)
    return np.max(np.divide(difference, size, out=np.zeros_like(size), where=size > 0)), np.max(np.linalg.cond(far))
