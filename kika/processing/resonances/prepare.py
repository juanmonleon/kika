"""Immutable preparation of supported neutron resolved and dilute URR models."""
from dataclasses import dataclass, replace
import math
import numpy as np

from .breit_wigner import Group, Level, LevelSource, evaluate_bw
from .context import NeutronContext
from .reich_moore import evaluate_rm
from .radii import prepare_radius
from .channel_functions import neutral_channel_functions


class UnsupportedResonanceError(ValueError):
    """The requested model contains physics not supported by this evaluator."""
    def __init__(self,message,*,category='unsupported-physics'):
        super().__init__(message)
        self.category=category


@dataclass(frozen=True)
class PreparedRegion:
    low: float
    high: float
    approximation: str
    groups: tuple[Group, ...]
    unresolved: object | None = None


@dataclass(frozen=True)
class PreparedResonances:
    """Immutable snapshot. ``evaluate`` returns MT -> array in barns.

    Values are resonance contributions; LSSF=1 contributes zero because its
    dilute cross sections already belong to the evaluated background.
    All energies must be inside one of the prepared regions. At a shared
    boundary the region on the right owns the point; the final high endpoint
    is included. Returned MT1 sums all physical partials, including competition.
    For ENDF BW, competition already belongs to MF3: assembly must honor
    ``competitive_in_background`` and must not add that partial twice.

    Returned by :func:`prepare_resonances`.

    Attributes
    ----------
    context : NeutronContext or None
        The context the regions were prepared with. None only for a tape with
        no resonance regions prepared with ``allow_empty=True``.
    regions
        The prepared resolved and unresolved regions, sorted by lower energy and
        not overlapping. Each has ``low`` and ``high`` energies in eV.
    preparation_notes : tuple of str
        One sentence for each case where preparation used a value other than the
        one a reader might expect (a declared AWRI instead of the context's, a
        total width that differs from the sum of its partials, a negative
        competitive width rounded to zero, and similar). Empty when nothing was
        adjusted.
    """
    context: NeutronContext | None
    regions: tuple[PreparedRegion, ...]
    preparation_notes: tuple[str, ...] = ()

    def evaluate(self, energies, *, block_size=8192, diagnostics=None):
        """Resonance contributions to the cross sections at *energies*.

        Parameters
        ----------
        energies
            A scalar or a one-dimensional array of energies in eV, finite and
            positive, each inside a prepared region (gaps between regions are
            refused).
        block_size
            Energies evaluated per batch; a positive integer. It sets memory and
            speed, not the values.
        diagnostics : dict, optional
            If given, the solvers add counters and error estimates to it (their
            keys name the solver, for example ``rm_max_solver_residual``). None
            records nothing.

        Returns
        -------
        dict of int to numpy.ndarray
            For every MT any region produces (1, 2, 18 and 102 for each region,
            plus the partial MTs it adds, such as a competitive reaction), the contribution in barn, in the
            shape of *energies*. Empty if there are no regions. A region that does not produce an MT contributes zero to it.

        Raises
        ------
        ValueError
            If *energies* has more than one dimension or holds a value that is
            not finite and positive, *block_size* is not a positive integer, or
            an energy lies outside every prepared region.
        """
        energy = np.asarray(energies, dtype=float)
        if energy.ndim > 1 or np.any(~np.isfinite(energy)) or np.any(energy <= 0):
            raise ValueError("energies must be a scalar or 1D finite positive eV array")
        if not isinstance(block_size, (int, np.integer)) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        flat = energy.reshape(-1)
        owner = np.full(flat.size, -1, dtype=int)
        for i, region in enumerate(self.regions):
            owner[(flat >= region.low) & (flat <= region.high)] = i
        if np.any(owner < 0):
            raise ValueError("energies outside prepared regions (including gaps)")
        mts = {mt for r in self.regions for mt in region_mts(r)}
        output = {mt: np.zeros(flat.size) for mt in sorted(mts)}
        for i, region in enumerate(self.regions):
            indices = np.flatnonzero(owner == i)
            for start in range(0, indices.size, block_size):
                selected = indices[start:start+block_size]
                values = evaluate_region(flat[selected], region, self.context, diagnostics)
                for mt in values:
                    output[mt][selected] = values[mt]
        return {mt: values.reshape(energy.shape) for mt, values in output.items()}


def _positive(value, name):
    if value is None or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def prepare_resonances(resonances, context, *, conversion_report=None, allow_empty=False):
    """Prepare model ``Resonances``; explicit context, no ENDF width positions.

    Neutron BW/RM, scalar/tabulated radii in fm; BW also supports explicit competition.
    Dilute URR supports canonical mean widths; uncertified conventions reject
    the entire request before evaluation.
    Provenance is inspected only to detect data not yet expressible in the
    canonical model; it never supplies coefficients to the kernel.

    Parameters
    ----------
    resonances
        A ``kika.nuclear_data.model`` ``Resonances``: resolved regions in eV with
        radii in fm, and optionally an unresolved region.
    context : NeutronContext
        Target mass ratio and spin. If a Breit-Wigner region's model carries a
        target spin, it must equal ``context.target_spin``. A spin group that
        declares its own AWRI is prepared with that ratio (and a note is kept).
    conversion_report
        The report of the conversion that produced *resonances*, if any. A report
        that is not clean for cross sections (it lists losses, approximations or
        unsupported data) makes preparation refuse. None skips the check.
    allow_empty
        If True, a *resonances* with no resolved region and no unresolved region
        is accepted, with ``context=None`` too, and gives a result with no
        regions. If False it raises.

    Returns
    -------
    PreparedResonances
        The prepared regions, with the notes of every adjustment made.

    Raises
    ------
    TypeError
        If *resonances* is not a model ``Resonances`` or *context* is not a
        ``NeutronContext`` (a None context is allowed only in the empty case
        above).
    UnsupportedResonanceError
        For physics the evaluator does not do, so that nothing is evaluated
        silently wrong: a dirty *conversion_report*; a mixture of isotopes;
        a formalism other than Breit-Wigner (single- or multi-level),
        Reich-Moore or neutral R-matrix; regions that overlap; energy or radius
        units that are not eV and fm; competitive-channel data with an unsupported
        exit L or without region ownership; a resonance J incompatible with L and the
        target spin; a negative width; and the other cases its message names.
        (It is a ``ValueError``.)
    ValueError
        If *resonances* has no regions and *allow_empty* is False, a resolved
        domain is invalid, a parameter is not finite, the model's target spin
        disagrees with *context*, or a competitive Q or reaction MT is invalid.
    """
    from kika.nuclear_data.model.resonances import BreitWigner, Resonances, RMatrix

    empty=isinstance(resonances,Resonances) and not resonances.resolved and resonances.unresolved is None
    if not isinstance(resonances, Resonances) or not (isinstance(context,NeutronContext) or (allow_empty and empty and context is None)):
        raise TypeError("expected model Resonances and NeutronContext")
    if conversion_report is not None and not conversion_report.isCleanFor('cross-sections'):
        raise UnsupportedResonanceError("input conversion reports losses, approximations or unsupported data",category='conversion-not-clean')
    if empty and not allow_empty:
        raise ValueError("no resonance regions")
    header = getattr(resonances.provenance, "headerFields", None) or {}
    if not empty and len(header.get("isotopes", [])) > 1:
        raise UnsupportedResonanceError("isotope mixtures are not implemented")
    for record in header.get("regions", []):
        if record.get("kind") == "unsupported" or (record.get("kind") == "unresolved" and resonances.unresolved is None):
            raise UnsupportedResonanceError("source contains a dropped or unsupported region")
        if ("el" not in record or "eh" not in record) and (
                record.get("nro") or record.get("naps") == 2 or
                any(b.get("lrx") or b.get("qx") for b in record.get("l_blocks", []))):
            raise UnsupportedResonanceError("competitive channel metadata or radius has no region ownership")
    radius = resonances.scatteringRadius
    if radius is not None:
        if radius.unit not in (None, "fm"):
            raise UnsupportedResonanceError("radii must be normalized to fm")
    prepared = []
    notes = []
    for region in sorted(resonances.resolved, key=lambda r: r.domainMin):
        low = float(region.domainMin)
        high = _positive(region.domainMax, "domainMax")
        if not math.isfinite(low) or low < 0 or low >= high:
            raise ValueError("invalid resolved domain")
        if prepared and low < prepared[-1].high:
            raise UnsupportedResonanceError("overlapping resolved regions")
        if region.domainUnit != "eV":
            raise UnsupportedResonanceError("energy units must be normalized to eV")
        bw = region.formalism
        if isinstance(bw, RMatrix):
            from .prepare_reich_moore import prepare_rm
            if bw.resonanceReactions and all(rr.kinematics is not None for rr in bw.resonanceReactions):
                from .prepare_r_matrix import prepare_rml
                groups = prepare_rml(region,resonances,context,notes)
                approximation = 'RMatrixNeutral'
            else:
                groups = prepare_rm(region,resonances,context,notes)
                approximation = 'ReichMoore'
            prepared.append(PreparedRegion(low,high,approximation,groups))
            continue
        if not isinstance(bw, BreitWigner):
            raise UnsupportedResonanceError("only BreitWigner is implemented")
        for record in header.get("regions", []):
            if record.get("el") != low or record.get("eh") != high:
                continue
            if record.get("naps") not in (None, 0, 1, 2):
                raise UnsupportedResonanceError("unknown source radius convention")
            if record.get("naps") == 2 and bw.radiusPolicy is None:
                raise UnsupportedResonanceError("NAPS2 was not normalized into radiusPolicy")
            for block in record.get("l_blocks", []):
                # QX means nothing without LRX (ENDF-102 D.1.2; NJOY reads it only then):
                # JEFF-4.0 Pu-242 states QX=0.99, its AP, with LRX=0 on GT=GN+GG+GF.
                if block.get("lrx"):
                    matching = [g for g in bw.resonanceParameters.spinGroups if g.L == block.get("l")]
                    if not matching or matching[0].competitiveChannel is None:
                        raise UnsupportedResonanceError("competitive channel metadata is not modeled")
        if bw.PoPs is not None:
            particles = list(bw.PoPs.particles.values())
            if len(particles) == 1 and particles[0].spin is not None:
                spin = particles[0].spin
                if spin.unit != "hbar" or float(spin.value) != context.target_spin:
                    raise ValueError("model target spin disagrees with context")
        approximation = getattr(bw.approximation, "value", bw.approximation)
        if approximation not in ("SingleLevel", "MultiLevel"):
            raise UnsupportedResonanceError("unknown BreitWigner approximation")
        if bw.radiusUnit not in (None, "fm"):
            raise UnsupportedResonanceError("formalism radii must be normalized to fm")
        groups = []
        seen = set()
        for group_index, group in enumerate(bw.resonanceParameters.spinGroups):
            if not isinstance(group.L, (int, np.integer)) or not 0 <= group.L <= 64:
                raise UnsupportedResonanceError("BW supports integer L=0..64")
            if group.L in seen:
                raise UnsupportedResonanceError("duplicate L blocks must be normalized first")
            seen.add(group.L)
            ctx = context
            if group.atomicWeightRatio is not None:
                ctx = replace(context, atomic_weight_ratio=group.atomicWeightRatio)
                if ctx.atomic_weight_ratio != context.atomic_weight_ratio:
                    notes.append(f"L={group.L}: using declared AWRI={ctx.atomic_weight_ratio:g}")
            phase_radius = group.scatteringRadius
            if phase_radius is None:
                phase_radius = bw.scatteringRadius
            if region.scatteringRadius is not None:
                phase_radius = region.scatteringRadius
            elif radius is not None and radius.isEnergyDependent:
                if len(resonances.resolved) != 1:
                    raise UnsupportedResonanceError("global tabulated radius is ambiguous across regions")
                phase_radius = radius
            elif phase_radius is None and radius is not None:
                phase_radius = radius
            policy = bw.radiusPolicy
            if policy is not None and policy.phaseRadius is not None:
                phase_radius = policy.phaseRadius
            try:
                phase_radius = prepare_radius(phase_radius)
                mode = policy.channelMode if policy is not None else (
                    "mass" if bw.calculateChannelRadius else "phase")
                if mode == "mass":
                    channel_radius = prepare_radius(ctx.mass_channel_radius_fm)
                elif mode == "phase":
                    channel_radius = phase_radius
                elif mode == "constant":
                    channel_radius = prepare_radius(policy.channelRadius)
                else:
                    raise ValueError("unknown channel radius mode")
                # Validate domain coverage before producing a prepared object.
                phase_radius.evaluate(np.array([max(low, np.finfo(float).tiny), high]))
                channel_radius.evaluate(np.array([max(low, np.finfo(float).tiny), high]))
            except ValueError as error:
                raise UnsupportedResonanceError(str(error)) from error
            comp = group.competitiveChannel
            if comp is not None and comp.L is None and all(
                    math.isclose(r.totalWidth, r.neutronWidth + r.captureWidth + r.fissionWidth,
                                 rel_tol=5e-6, abs_tol=1e-12) for r in group.resonances):
                # LRX=1 whose GT-GN-GG-GF is rounding on every level (JEFF-4.0 Ni-59, QX=-1e-9,
                # GX <= 3.3e-7 GT): the competitive reaction carries no width, so its exit L,
                # which ENDF does not state, is not needed. Compare RECONR, which zeroes
                # GX < 1e-5 GT level by level.
                notes.append(f"L={group.L}: LRX=1 but GT-GN-GG-GF is within rounding on all "
                             f"{len(group.resonances)} levels; no competitive width")
                comp = None
            if comp is not None:
                if comp.L is None:
                    # ENDF-102 D.3.1 and (D.123): the competitive penetrability is the elastic one, at its L.
                    notes.append(f"L={group.L}: competitive exit L not stated; the elastic L={group.L} taken")
                    comp = replace(comp, L=group.L)
                if not isinstance(comp.L, (int, np.integer)) or not 0 <= comp.L <= 64:
                    raise UnsupportedResonanceError("competitive exit L is unsupported")
                if not math.isfinite(comp.Q):
                    raise ValueError("competitive Q must be finite [eV]")
                if (not isinstance(comp.reactionMT, int) or not 3 <= comp.reactionMT <= 999
                        or comp.reactionMT in (18, 102)):
                    raise ValueError("competitive reaction must have a distinct partial MT")
                exit_awr = _positive(comp.atomicWeightRatio if comp.atomicWeightRatio is not None
                                     else ctx.atomic_weight_ratio, "competitive AWRI")
                exit_radius = _positive(comp.channelRadius if comp.channelRadius is not None
                                        else replace(ctx,atomic_weight_ratio=exit_awr).mass_channel_radius_fm,
                                        "competitive radius [fm]")
            levels = []
            # LRX=0 with GT != GN+GG+GF: (count, largest relative difference).
            inconsistent = [0, 0.0]
            negative_gn = negative_gx = uncoupled_j = 0
            for row, res in enumerate(group.resonances):
                data = (res.energy, res.spin, res.totalWidth, res.neutronWidth,
                        res.captureWidth, res.fissionWidth)
                if not all(math.isfinite(v) for v in data):
                    raise ValueError("nonfinite resonance parameter")
                if res.energy == 0:
                    raise UnsupportedResonanceError("zero-energy width reference is undefined")
                if res.captureWidth < 0 or res.fissionWidth < 0:
                    raise UnsupportedResonanceError("negative BW capture or fission width is invalid")
                negative_gn += res.neutronWidth < 0
                spin = abs(res.spin)  # ENDF-102: AJ sign carries no BW channel-spin information.
                # Allowed neutron coupling: s = |I-1/2| or I+1/2, J in |L-s|..L+s.
                allowed = set()
                for channel_spin in {abs(ctx.target_spin-.5), ctx.target_spin+.5}:
                    lower, upper = abs(group.L-channel_spin), group.L+channel_spin
                    allowed.update(lower + n for n in range(round(upper-lower)+1))
                if spin not in allowed:
                    if approximation != "SingleLevel":
                        # MLBW interferes within a J sector, and a J that does not couple has none.
                        raise UnsupportedResonanceError("resonance J is incompatible with L and target spin",
                                                        category="invalid-J")
                    uncoupled_j += 1
                partial_sum = res.neutronWidth + res.captureWidth + res.fissionWidth
                # Zero is the model's unspecified GT default. Nonzero GT must agree:
                # unresolved excess is competitive physics, never silently dropped.
                gx = 0.0
                agrees = math.isclose(res.totalWidth, partial_sum, rel_tol=5e-6, abs_tol=1e-12)
                if comp is not None:
                    if res.totalWidth == 0 and partial_sum != 0:
                        raise ValueError("competitive BW requires explicit GT")
                    gx = res.totalWidth - partial_sum
                    if gx < 0:
                        if not agrees:
                            negative_gx += 1
                        else:
                            notes.append(f"E={res.energy:g}, L={group.L}: rounded negative GX={gx:g} to zero")
                            gx = 0.0
                elif res.totalWidth and not math.isclose(res.totalWidth, partial_sum,
                                                       rel_tol=5e-6, abs_tol=1e-12):
                    # No competitive reaction (LRX=0): ENDF-6 makes GT = GN+GG+GF, and
                    # RECONR (csslbw, csmlbw) and FUDGE take the line shape from the
                    # partial widths, GT only placing grid nodes. A disagreeing GT is
                    # the evaluation's inconsistency, reported, not a refusal.
                    inconsistent[0] += 1
                    inconsistent[1] = max(inconsistent[1], abs(res.totalWidth - partial_sum) / res.totalWidth)
                elif comp is None and res.totalWidth and res.totalWidth != partial_sum:
                    notes.append(f"E={res.energy:g}, L={group.L}: GT={res.totalWidth:.17g}; "
                                 f"using GN+GG+GF={partial_sum:.17g} within rounding tolerance")
                if partial_sum + gx == 0:
                    continue  # identically inactive level, no division by zero
                reference_radius = channel_radius.evaluate(abs(res.energy))
                pr = neutral_channel_functions(group.L, np.sqrt(ctx.k_squared_per_ev*abs(res.energy))*reference_radius)[0]
                if pr <= 0:
                    raise UnsupportedResonanceError("neutron reference penetrability underflows")
                if gx:
                    ratio = ctx.atomic_weight_ratio/(1+ctx.atomic_weight_ratio)
                    reference = abs(ratio*res.energy+comp.Q)
                    if reference == 0:
                        raise UnsupportedResonanceError("competitive reference is exactly at threshold")
                    coefficient = 2*ctx.neutron_mass_mev*1e-6/ctx.hbar_c_mev_fm**2*exit_awr/(1+exit_awr)
                    pxr = neutral_channel_functions(comp.L, np.sqrt(coefficient*reference)*exit_radius)[0]
                    if pxr <= 0:
                        raise UnsupportedResonanceError("competitive reference penetrability underflows")
                levels.append(Level(res.energy, spin, res.neutronWidth,
                                    res.captureWidth, res.fissionWidth, gx,
                                    source=LevelSource(group_index, row)))
            if inconsistent[0]:
                notes.append(f"L={group.L}: {inconsistent[0]} resonance(s) state GT != GN+GG+GF with no "
                             f"competitive reaction (LRX=0), largest relative difference "
                             f"{inconsistent[1]:.3g}; the partial widths are used, as RECONR and FUDGE do")
            if uncoupled_j:
                notes.append(f"L={group.L}: {uncoupled_j} SLBW level(s) with a J that does not couple L to "
                             f"the target spin, evaluated with the stated J's statistical factor")
            if negative_gn or negative_gx:
                notes.append(f"L={group.L}: {negative_gn} level(s) with GN < 0 and {negative_gx} with "
                             f"GT-GN-GG-GF < 0 beyond rounding, evaluated as stated")
            groups.append(Group(group.L, channel_radius, phase_radius, tuple(levels), context=ctx,
                competitive_mt=None if comp is None else comp.reactionMT,
                competitive_l=None if comp is None else comp.L,
                competitive_q=0. if comp is None else comp.Q,
                competitive_awr=None if comp is None else exit_awr,
                competitive_radius=None if comp is None else exit_radius,
                competitive_in_background=False if comp is None else comp.inEvaluatedBackground))
        if not groups:
            raise ValueError("BW needs at least one L block (may contain no levels)")
        prepared.append(PreparedRegion(low, high, approximation, tuple(groups)))
    if resonances.unresolved is not None:
        from .unresolved import prepare_unresolved
        prepared.append(prepare_unresolved(resonances.unresolved, context, notes))
    prepared.sort(key=lambda r: r.low)
    if any(a.high > b.low for a,b in zip(prepared[:-1],prepared[1:])):
        raise UnsupportedResonanceError("overlapping resonance regions")
    return PreparedResonances(context, tuple(prepared), tuple(notes))


def region_mts(region):
    return {1,2,18,102} | {mt for g in region.groups for mt in getattr(g,'reaction_mts',())} | {
        g.competitive_mt for g in region.groups if g.competitive_mt is not None}


def group_radii(group):
    channels = getattr(group,'channels',())
    return tuple(r for c in channels for r in (c.radius,c.phase_radius)) if channels else (group.channel_radius,group.phase_radius)


def group_knots(group):
    knots = set()
    for average in getattr(group,'averages',()) + ((group.spacing,) if hasattr(group,'spacing') else ()):
        knots.update(average.knots)
    for c in getattr(group,'channels',()):
        if not c.effective:knots.add(c.threshold)
        for table in (c.external,c.phase_function):
            if table is not None and table.kind == 'table':
                for curve in table.real+table.imaginary:knots.update(curve.x)
    return knots


def group_thresholds(group):
    """The energies where a channel of *group* opens inside the range: an R-Matrix
    Limited channel's threshold, or a Breit-Wigner competitive reaction's."""
    out = {c.threshold for c in getattr(group,'channels',()) if not c.effective}
    q = getattr(group,'competitive_q',0.)
    context = getattr(group,'context',None)
    if q < 0 and context is not None and any(getattr(lv,'competitive',0) for lv in group.levels):
        out.add(-q*(1+context.atomic_weight_ratio)/context.atomic_weight_ratio)
    return {t for t in out if np.isfinite(t) and t > 0}


def group_breaks(group):
    breaks = set()
    for average in getattr(group,'averages',()) + ((group.spacing,) if hasattr(group,'spacing') else ()):
        breaks.update(average.breaks)
    for c in getattr(group,'channels',()):
        if not c.effective and c.penetrability == 'unity':breaks.add(c.threshold)
        for table in (c.external,c.phase_function):
            if table is None or table.kind!='table':continue
            for curves in (table.real,table.imaginary):
                for index,curve in enumerate(curves):
                    if curve.law == 1:breaks.update(curve.x[1:])
                    if index and curves[index-1].y[-1] != curve.y[0]:breaks.add(curve.x[0])
    return breaks


def energy_block_size(region, maximum=8192, work_bytes=64*1024**2,*,absorption_rtol=0.,native=False):
    """Size exact RM/RML energy batches from a conservative workspace estimate.

    Covers level/channel temporaries per energy, not retained tables, parser
    data, BLAS allocations, or augmented systems at exceptional pole clusters.
    Thus ``work_bytes`` is a workspace target, not a process-memory guarantee.
    """
    if region.approximation not in ('ReichMoore','RMatrixNeutral'):return maximum
    largest=1;fixed=0
    for group in region.groups:
        n=len(group.levels)
        c=len(getattr(group,'channels',())) or 3
        # Both production solvers use separable reduced amplitudes: no
        # energy x level x channel tensor is materialized.
        largest=max(largest,128*(n+c*c+1))
        fixed=max(fixed,32*n*c*c)
    if largest+fixed>work_bytes:
        from .grid import ReconstructionConvergenceError
        raise ReconstructionConvergenceError('one RM/RML energy exceeds the temporary workspace target',
            category='memory-budget-exhausted')
    diagonal_rml = (region.approximation=='RMatrixNeutral' and all(
        not g.level_metric and all(not ch.charge_strength and ch.external is None
            and ch.boundary==0. and (ch.shift!='calculate' or ch.l==0 or ch.effective)
            for ch in g.channels) for g in region.groups))
    if ((region.approximation=='ReichMoore' or diagonal_rml) and absorption_rtol==1e-8
            or region.approximation=='ReichMoore' and native and absorption_rtol==0.):
        from ._rm_acceleration import eligible
        # The reference single-energy limit above is retained: exceptional
        # rows must still be solvable within the requested workspace target.
        streaming=True;native_fixed=65536;native_per_energy=1
        for group in region.groups:
            if not group.levels:continue
            if diagonal_rml:er,gamma,a=group.kernel_arrays
            else:er,gamma,a=group.kernel_data
            c=a.shape[1]
            if not eligible(np.zeros(1),er,gamma,a,np.ones((1,c)),work_bytes,True,absorption_rtol):
                streaming=False;break
            native_fixed=max(native_fixed,65536+32*len(er)*c*c)
            native_per_energy=max(native_per_energy,256*(c*c+c+1))
        if streaming and native_fixed+native_per_energy<=work_bytes:
            return max(1,min(maximum,(work_bytes-native_fixed)//native_per_energy))
    return max(1,min(maximum,(work_bytes-fixed)//largest))


def evaluate_region(energies,region,context,diagnostics=None,*,work_bytes=64*1024**2,absorption_rtol=0.,native=False):
    """Cross sections of one prepared region at ``energies``.

    ``absorption_rtol=0`` is exact. By default it is the NumPy reference
    solver; ``native=True`` computes the same exact quantities in the compiled
    kernel (Reich-Moore: all-level sums and direct capture, no Gram
    contraction; Breit-Wigner: the same level sums), falling back to NumPy
    wherever the kernel is unavailable or a row is ineligible. Publication
    verification uses it; the tests hold it to the NumPy reference.
    """
    if region.approximation == 'Unresolved':
        from .unresolved import evaluate_unresolved
        return evaluate_unresolved(energies,region,diagnostics)
    if region.approximation == 'RMatrixNeutral':
        from .r_matrix import evaluate_rml
        out = {mt:np.zeros_like(energies) for mt in region_mts(region)}
        block=energy_block_size(region,work_bytes=work_bytes,absorption_rtol=absorption_rtol)
        for start in range(0,len(energies),block):
            sl = slice(start,start+block)
            for mt,value in evaluate_rml(energies[sl],region.groups,context,diagnostics,work_bytes=work_bytes,absorption_rtol=absorption_rtol).items():out[mt][sl] = value
        return out
    if region.approximation=='ReichMoore':
        # Limit temporary level/channel arrays independently of caller block size.
        out={mt:np.zeros_like(energies) for mt in (1,2,18,102)}
        block=energy_block_size(region,work_bytes=work_bytes,absorption_rtol=absorption_rtol,native=native)
        for start in range(0,len(energies),block):
            sl=slice(start,start+block)
            for mt,value in evaluate_rm(energies[sl],region.groups,context,diagnostics,work_bytes=work_bytes,
                                        absorption_rtol=absorption_rtol,native=native).items():out[mt][sl]=value
        return out
    return evaluate_bw(energies,region.groups,region.approximation,context,work_bytes=work_bytes,
                       accelerated=absorption_rtol==1e-8 or native)
