"""Adaptive linear tables with thermal seeds and separate validation probes.

All finite-probe claims are empirical. No point removal is attempted: thinning
can be added only with a fresh verification. The table engine is independent
of the resonance linearizer's max(actual, chord) error scaling.
"""
from dataclasses import dataclass, asdict
import math
from collections import OrderedDict
from types import MappingProxyType
import numpy as np

from kika import algebra
from kika.processing.tolerances import thermalFactor

from .core import (PreparedDopplerCurve, DopplerOptions, DopplerInputError,
                   DopplerConvergenceError, evaluate_broadened, _immutable,
                   _quantity, KB, ENGINE_VERSION, _selected_backend)
from ._panels import PanelSamples

REFINE = (.25, .5, .75)
CHECK = (.1127016653792583, .276393202250021, .723606797749979, .8872983346207417)
VERIFY = (.0694318442029737, .3300094782075719, .6699905217924281, .9305681557970262)


class _ConstructionSamples:
    """Bounded deterministic samples of immutable sources, construction only.

    The adaptive solver retains interval certificates rather than off-grid
    values, so construction normally evaluates each requested point directly.
    This avoids Python cache entries with no reuse. A bounded value cache is
    retained as an internal diagnostic option; later verification is fresh.
    """
    def __init__(self, evaluate, keys, options):
        self.evaluate = evaluate
        self.keys = tuple(keys)
        self.entry_estimate = 256*(len(keys)+1)
        self.limit = 0
        self.batch = max(1,min(options.block_size,options.max_work_bytes//(2048*(len(keys)+1))))
        self.samples = OrderedDict()
        self.hits = self.evaluations = 0

    def __call__(self, q, left_boundary=None):
        q=np.asarray(q,dtype=float)
        values={k:np.empty(len(q)) for k in self.keys}
        errors={k:np.empty(len(q)) for k in self.keys}
        for start in range(0,len(q),self.batch):
            v,e=self._batch(q[start:start+self.batch],left_boundary)
            for k in self.keys:
                values[k][start:start+self.batch]=v[k]
                errors[k][start:start+self.batch]=e[k]
        return values,errors

    def _batch(self, q, left_boundary):
        if not self.limit:
            values,errors=self.evaluate(q,left_boundary)
            self.evaluations+=len(q)
            return values,errors
        identifiers=[(float(e),left_boundary if e==left_boundary else None) for e in q]
        found={key:self.samples[key] for key in identifiers if key in self.samples}
        missing={key:float(q[i]) for i,key in enumerate(identifiers) if key not in found}
        if missing:
            values,errors=self.evaluate(np.array(list(missing.values())),left_boundary)
            self.evaluations+=len(missing)
            for i,key in enumerate(missing):
                found[key]=tuple((float(values[k][i]),float(errors[k][i])) for k in self.keys)
        self.hits+=len(identifiers)-len(missing)
        values={k:np.array([found[key][j][0] for key in identifiers]) for j,k in enumerate(self.keys)}
        errors={k:np.array([found[key][j][1] for key in identifiers]) for j,k in enumerate(self.keys)}
        if self.limit:
            for key in identifiers:
                self.samples[key]=found[key]
                self.samples.move_to_end(key)
                if len(self.samples)>self.limit:self.samples.popitem(last=False)
        return values,errors

    def finish(self):
        diagnostics=dict(reused_samples=self.hits,source_evaluations=self.evaluations,
                         maximum_entries=self.limit,cache_allowance_bytes=self.limit*self.entry_estimate,
                         retained_entries_after_construction=0)
        self.samples.clear()
        return diagnostics


def _options(options):
    options = DopplerOptions() if options is None else options
    if not isinstance(options, DopplerOptions):
        raise DopplerInputError('invalid-options', 'DopplerOptions required')
    return options


def _domain(curves, domain):
    low = max(float(c.regions[0][0][0]) for c in curves)
    high = min(float(c.regions[-1][0][-1]) for c in curves)
    if domain is None:
        if low == 0:
            raise DopplerInputError('missing-output-domain', 'positive lower output bound required')
        domain = (low, high)
    if not isinstance(domain, (tuple, list)) or len(domain) != 2:
        raise DopplerInputError('invalid-domain', 'pair of eV bounds required')
    lo, hi = (_quantity(v, 'output_domain') for v in domain)
    if lo >= hi or lo < low or hi > high:
        raise DopplerInputError('invalid-domain', 'domain must restrict all source tables')
    return lo, hi


def _breaks(curves, per_options, temperature, domain):
    lo, hi = domain
    points = {lo, hi}
    for c, opt in zip(curves, per_options):
        if temperature == c.source_temperature:
            points.update(float(x[0]) for x, _ in c.regions if lo < x[0] < hi)
        if opt.threshold_policy == 'zero_below' and lo < opt.threshold < hi:
            points.add(float(opt.threshold))
    return tuple(sorted(points))


def _source_features(xs, ys, begin, end, work_bytes):
    """Yield source extrema in bounded chunks, keeping both neighbour slopes."""
    yield float(xs[0])
    yield float(xs[-1])
    # Two differences, masks and candidate indices fit in this conservative
    # per-row allowance. Chunk edges are never treated as physical boundaries.
    block=max(1,work_bytes//128)
    for start in range(begin+1,end-1,block):
        stop=min(end-1,start+block)
        left=ys[start:stop]-ys[start-1:stop-1]
        right=ys[start+1:stop+1]-ys[start:stop]
        extrema=np.flatnonzero((left*right<0)|((left==0)!=(right==0)))+start
        yield from xs[extrema]


def _seeds(curves, temperature, lo, hi, point_budget, work_bytes):
    seeds = {lo, hi}
    # A coarse lethargy guard plus the thermal flanks of every extremum and
    # boundary of the source, even when the feature lies outside the output
    # domain: that prevents a midpoint-only missed narrow peak. The source
    # knots themselves are not seeds. The broadened curve is smoother than the
    # source, and seeding every knot (Fe-56 below 850 keV: 102 230 of them,
    # against 582 extrema) put the table at the source's density before the
    # first probe; the refinement and its reserved verification add a node
    # wherever the chord misses, so the tolerance is met as before, on fewer
    # nodes.
    n = max(2, math.ceil(math.log(hi/lo)/math.log(2))+1)
    if n > point_budget:
        raise DopplerConvergenceError('resources', 'lethargy seeds exceed max_points')
    seeds.update(np.geomspace(lo, hi, n).tolist())
    for c in curves:
        h = math.sqrt(KB*(temperature-c.source_temperature)/c.context.atomic_weight_ratio)
        for xs, ys in c.regions:
            # Input extrema include peaks thinner than any output probe spacing.
            window_lo=max(0.,math.sqrt(lo)-26*h)**2
            window_hi=(math.sqrt(hi)+26*h)**2
            begin=max(0,int(np.searchsorted(xs,window_lo))-1)
            end=min(len(xs),int(np.searchsorted(xs,window_hi,side='right'))+1)
            for knot in _source_features(xs,ys,begin,end,work_bytes):
                if not window_lo<=knot<=window_hi: continue
                y = math.sqrt(float(knot))
                for shift in (-8., -4., -2., -1., -.5, -.25, 0., .25, .5, 1., 2., 4., 8.):
                    shifted = y+shift*h
                    if shifted > 0:
                        energy = shifted*shifted
                        if lo < energy < hi: seeds.add(energy)
            if len(seeds) > point_budget:
                raise DopplerConvergenceError('resources', 'thermal seeds exceed max_points')
    return np.array(sorted(seeds))


def _ratio(reference, candidate, eta, options, share, factor=1.):
    """``factor`` multiplies the chord's error only (NJOY's thermal rule is on the
    interpolation, not on the kernel's own uncertainty ``eta``)."""
    available = share*(options.atol + options.rtol*np.maximum(np.abs(reference)-eta, 0.))
    return (np.abs(candidate-reference)*factor+eta)/available


def _merged(grid, values, errors, added):
    """The nodes with those of ``added`` (``[(energies, values, errors)]``, rows by reaction) in order."""
    x = np.concatenate([grid, *(a[0] for a in added)])
    x, first = np.unique(x, return_index=True)
    return (x, *(np.concatenate([old, *(a[i] for a in added)], axis=1)[:, first]
                 for i, old in ((1, values), (2, errors))))


def _reused_intervals(grid, certificates):
    """A certificate is valid only while both endpoints remain neighbours."""
    passed=np.zeros(len(grid)-1,dtype=bool)
    if len(certificates):
        rows=np.searchsorted(grid,certificates[:,0])
        inside=rows<len(grid)-1
        rows=rows[inside];certificates=certificates[inside]
        valid=(grid[rows]==certificates[:,0])&(grid[rows+1]==certificates[:,1])
        passed[rows[valid]]=True
    return passed


def _retain_intervals(grid, passed, limit):
    rows=np.flatnonzero(passed)[:limit]
    return np.column_stack((grid[rows],grid[rows+1]))


def _adaptive(evaluate, seeds, options, budget, keys, h=None):
    if len(seeds)*len(keys) > budget:
        raise DopplerConvergenceError('resources', 'initial table exceeds max_points')
    def kernel(q):
        values, errors = evaluate(q)
        return np.array([values[k] for k in keys]), np.array([errors[k] for k in keys])
    panels = None if h is None else PanelSamples(kernel, float(seeds[0]), float(seeds[-1]), h, options, len(keys))
    sample = kernel if panels is None else panels
    # Retain only table nodes; successful off-grid probes are not cached.
    grid = np.asarray(seeds, dtype=float)
    values, errors = sample(grid)
    batch = max(1, min(16384, options.max_work_bytes//(2048*(len(keys)+1))))
    if 2048*(len(keys)+1) > options.max_work_bytes:
        raise DopplerConvergenceError('resources', 'table scratch exceeds max_work_bytes')
    # Numeric endpoint pairs retain certificates in one eighth of the work
    # allowance (16 bytes/pair). No source probe arrays survive an iteration.
    # Stale pairs are dropped whenever their endpoints cease to be neighbours.
    verified=np.empty((0,2),dtype=float)
    reserved_seen=0.
    cache_limit=options.max_work_bytes//128
    maximum_certificates=0
    maxrefine, maxcheck, evaluations = 0., 0., len(seeds)
    for iteration in range(options.max_iterations):
        data = dict(zip(keys, values))
        additions = []
        # Refinement by prediction, with no probe: the chord error of each
        # interval is estimated from the second differences of the values
        # already at the nodes, (Δx²/8)·|f''|, and the nodes it needs are
        # inserted at once, n = ceil(1.1·sqrt(ratio)) equal parts. Acceptance
        # stays with the reserved verification family below, which probes
        # every interval and refines wherever it fails; a feature the
        # prediction cannot see between nodes is caught there, and the seeds
        # already flank every extremum of the source.
        iteration_refine = 0.
        if len(grid) >= 3:
            dx = np.diff(grid)
            insert = []
            for y, node_errors in zip(values, errors):
                slope = np.diff(y)/dx
                curvature = np.zeros(len(grid))
                curvature[1:-1] = 2*np.abs(np.diff(slope))/(grid[2:]-grid[:-2])
                curvature[0], curvature[-1] = curvature[1], curvature[-2]
                local = np.maximum(curvature[:-1], curvature[1:])
                predicted = dx*dx/8*local
                eta = np.abs(node_errors)
                reference = np.minimum(np.abs(y[:-1]), np.abs(y[1:]))
                available = options.table_share*(options.atol + options.rtol*np.maximum(reference-eta[:-1], 0.))
                # The thermal rule (kika.processing.tolerances: BROADR's errthn/5 below 0.4999 eV), by the left node
                ratio = predicted/available*thermalFactor(grid[:-1])
                insert.append(ratio)
            ratio = np.max(np.vstack(insert), axis=0)
            iteration_refine = float(np.max(ratio)) if len(ratio) else 0.
            failing = np.flatnonzero(ratio > 1)
            if len(failing):
                counts = np.minimum(np.ceil(1.1*np.sqrt(ratio[failing])).astype(int), 64)
                points = np.concatenate([grid[i] + dx[i]*np.arange(1, n)/n for i, n in zip(failing, counts)])
                points = points[(points > grid[0]) & (points < grid[-1])]
                if (len(grid)+len(points))*len(keys) > budget:
                    raise DopplerConvergenceError('resources', 'refinement exceeds max_points')
                if panels is not None: panels.prepare(points)
                for start in range(0, len(points), batch*7):
                    chunk = points[start:start+batch*7]
                    additions.append((chunk, *sample(chunk))); evaluations += len(chunk)
        iteration_check = 0.
        maxrefine, maxcheck = iteration_refine, iteration_check
        if not additions:
            # A separate probe family must pass before accepting. Failed
            # verification refines the mesh; it never widens the tolerance.
            # An interval that passed is the same function and chord until a
            # node is inserted inside it, so it is verified once.
            passed=_reused_intervals(grid,verified)
            pending=np.flatnonzero(~passed)
            chords={k:algebra.prepare_evaluator(grid,data[k],algebra.LINLIN) for k in keys} if len(pending) else {}
            if panels is not None and len(pending):
                panels.prepare((grid[pending][:,None]+np.diff(grid)[pending][:,None]*np.array(VERIFY)).ravel())
            for start in range(0,len(pending),batch):
                rows=pending[start:start+batch]
                left,right=grid[rows],grid[rows+1]
                fractions=np.array(VERIFY)
                q=left[:,None]+(right-left)[:,None]*fractions
                actual,eta=sample(q.ravel());evaluations+=q.size
                ratios=np.zeros(q.shape)
                for j,k in enumerate(keys):
                    chord=chords[k](q.ravel(),outside='hold').reshape(q.shape)
                    ratios=np.maximum(ratios,_ratio(actual[j].reshape(q.shape),chord,eta[j].reshape(q.shape),options,
                                                    options.table_share,thermalFactor(left)[:,None]))
                maxima=np.max(ratios,axis=1)
                accepted=maxima<=1
                if np.any(accepted):
                    reserved_seen=max(reserved_seen,float(np.max(maxima[accepted])))
                    passed[rows[accepted]]=True
                failed=np.flatnonzero(~accepted)
                if len(failed):
                    columns=np.argmax(ratios[failed],axis=1);points=q[failed,columns];index=failed*len(VERIFY)+columns
                    if not np.all((left[failed]<points)&(points<right[failed])):
                        raise DopplerConvergenceError('unresolvable-grid','verification cannot refine')
                    additions.append((points,actual[:,index],eta[:,index]))
                if (len(grid)+sum(len(a[0]) for a in additions))*len(keys)>budget:
                    raise DopplerConvergenceError('resources','verification refinement exceeds max_points')
            verified=_retain_intervals(grid,passed,cache_limit)
            maximum_certificates=max(maximum_certificates,len(verified))
            if not additions:
                # Nodes carry the exact source values, but their numeric
                # uncertainty must fit the table budget too.
                node_maximum=max(float(np.max(_ratio(y,y,eta,options,options.table_share)))
                                 for y,eta in zip(values,errors))
                reserved_maximum=max(reserved_seen,node_maximum)
                if reserved_maximum>1:
                    raise DopplerConvergenceError('table-verification-failed','node uncertainty exceeds budget')
                return grid,data,dict(iterations=iteration+1,evaluations=evaluations,
                                      refinement_ratio=maxrefine,check_ratio=maxcheck,
                                      reserved_verification_ratio=reserved_maximum,
                                      kernel_evaluations=evaluations if panels is None else panels.kernel_points,
                                      polynomial_panels=0 if panels is None else len(panels.lefts),
                                      certificate_cache=dict(maximum_entries=maximum_certificates,
                                          capacity=cache_limit,retained_numeric_bytes=verified.nbytes,
                                          allowance_bytes=cache_limit*16))
        grid, values, errors = _merged(grid, values, errors, additions)
    raise DopplerConvergenceError('tabulation-budget-exhausted', 'max_iterations reached')


def _forms(tables, keys, label):
    from kika.nuclear_data.model import XYs1d, Regions1d, crossSectionAxes
    result = {}
    for key in keys:
        regions = [XYs1d(x.copy(), y[key].copy(), axes=crossSectionAxes(), label=label) for x,y in tables]
        result[key] = regions[0] if len(regions)==1 else Regions1d(regions, axes=crossSectionAxes(), label=label)
    return result


def _evaluate_curve(curve, q, temperature, options, left_boundary=None):
    q=np.asarray(q,dtype=float)
    actual_q=q.copy()
    if left_boundary is not None and temperature != curve.source_temperature:
        actual_q[actual_q==left_boundary]=np.nextafter(left_boundary,0.)
    result=evaluate_broadened(curve,actual_q,temperature=temperature,options=options)
    values=result.values.copy()
    if left_boundary is not None and temperature == curve.source_temperature:
        indices=np.flatnonzero(q==left_boundary)
        for x,y in curve.regions:
            if x[0]<left_boundary<=x[-1]:
                values[indices]=algebra.evaluate(x,y,algebra.LINLIN,left_boundary,outside='hold')
                break
        if options.threshold_policy=='zero_below' and left_boundary<=options.threshold:
            values[indices]=0.
    return values,result.kernel_error_estimates+result.tail_bounds


def _tabulate(curves, per_options, temperature, domain, options, evaluate, keys, label, progress=None):
    temperature = _quantity(temperature, 'temperature', True)
    if any(temperature < c.source_temperature for c in curves):
        raise DopplerInputError('cooling', 'T1<T0')
    bounds = _breaks(curves, per_options, temperature, domain)
    tables, diagnostics = [], []
    used = 0
    for i, (low,high) in enumerate(zip(bounds[:-1], bounds[1:])):
        # A semantic boundary belongs to the right. The preceding region stores
        # the left limit independently, including zero_below at the threshold.
        left_high = i < len(bounds)-2
        def segment(q):
            return evaluate(q,left_boundary=high if left_high else None)
        # No heating/linearization when deltaT=0: canonical source knots suffice.
        identity = all(temperature==c.source_temperature for c in curves)
        if identity:
            seeds = np.unique(np.r_[low,high,*[x[(x>low)&(x<high)] for c in curves for x,_ in c.regions]])
            y, _ = segment(seeds)
            check = dict(iterations=0, evaluations=len(seeds), refinement_ratio=0., check_ratio=0., identity=True)
            if (used+len(seeds)*len(keys))>options.max_points:
                raise DopplerConvergenceError('resources', 'identity exceeds max_points')
        else:
            seeds = _seeds(curves, temperature, low, high, options.max_points//len(keys),options.max_work_bytes)
            h = min(math.sqrt(KB*(temperature-c.source_temperature)/c.context.atomic_weight_ratio) for c in curves)
            seeds, y, check = _adaptive(segment, seeds, options, options.max_points-used, keys, h)
        tables.append((seeds, y)); diagnostics.append(check)
        used += len(seeds)*len(keys)
        if progress is not None: progress((i+1)/(len(bounds)-1))
    forms = _forms(tables, keys, label)
    frozen = tuple((_immutable(x), MappingProxyType({k:_immutable(y[k]) for k in keys})) for x,y in tables)
    identity=all(temperature==c.source_temperature for c in curves)
    conventions=[(domain[0],min(domain[1],o.threshold)) for o in per_options
                 if o.threshold_policy=='zero_below' and o.threshold>domain[0]]
    return forms, frozen, dict(points=used, regions=diagnostics, empirical_verification=False,
                              global_error_bound=False, table_share=options.table_share,
                              serialization_share=options.serialization_share,
                              region_domains=[(a,b) for a,b in zip(bounds[:-1],bounds[1:])],
                              heated_domains=[] if all(temperature==c.source_temperature for c in curves) else [domain],
                              conserved_domains=[domain] if identity and not conventions else [],
                              convention_modified_domains=conventions,
                              unsupported_domains=[], thinning=False)


def _verify_construction(forms, tables, diagnostics, label):
    """Check publication against nodes already checked by the adaptive solver.

    Each final chord passed VERIFY, read lin-lin, against the immutable source;
    nodes passed their numeric-error budget. These certificates apply only to
    the freshly constructed table. Public verification and attachment still
    evaluate the source afresh, including all nodes and reserved fractions.
    """
    from kika.nuclear_data.model import XYs1d, Regions1d
    keys=set(tables[0][1])
    if set(forms)!=keys:
        raise DopplerInputError('coverage-changed','result reactions differ')
    maximum=0.
    for index,(grid,values) in enumerate(tables):
        check=diagnostics[index]
        ratio=0. if check.get('identity') else check['reserved_verification_ratio']
        if not math.isfinite(ratio) or ratio>1:
            raise DopplerConvergenceError('table-verification-failed','construction certificate exceeds budget')
        maximum=max(maximum,ratio)
        for key,form in forms.items():
            children=form.function1ds if isinstance(form,Regions1d) else [form]
            if form.label!=label:
                raise DopplerInputError('label-conflict','output form label changed')
            if len(children)!=len(tables):
                raise DopplerInputError('region-structure-changed','regions differ')
            child=children[index]
            if not isinstance(child,XYs1d) or child.domainUnit!='eV' or child.rangeUnit!='b':
                raise DopplerInputError('invalid-units','canonical eV/b output required')
            if not np.array_equal(child.xs,grid) or not np.array_equal(child.ys,values[key]):
                raise DopplerInputError('construction-table-changed','published nodes differ from checked source samples')
    return {key:maximum for key in forms}


def _verify(forms, tables, evaluate, options, *, share, label=None):
    from .core import prepare_curve, DopplerContext, SupportPolicy
    from kika.nuclear_data.model import XYs1d, Regions1d
    if set(forms) != set(tables[0][1]):
        raise DopplerInputError('coverage-changed', 'result reactions differ')
    maximum = {k:0. for k in forms}
    for index,(grid, _) in enumerate(tables):
        lo, hi = float(grid[0]), float(grid[-1])
        readers = {}
        knots = {float(v) for v in grid}
        for key,form in forms.items():
            if label is not None and form.label != label:
                raise DopplerInputError('label-conflict', 'output form label changed')
            children = form.function1ds if isinstance(form, Regions1d) else [form]
            if len(children)!=len(tables): raise DopplerInputError('region-structure-changed', 'regions differ')
            child = children[index]
            if not isinstance(child, XYs1d) or child.domainMin != lo or child.domainMax != hi:
                raise DopplerInputError('domain-changed', 'boundary moved')
            p = prepare_curve(child, context=DopplerContext(1.), source_temperature=0.,
                              support=SupportPolicy('zero','zero'), negative_policy='preserve_signed')
            if child.domainUnit != 'eV' or child.rangeUnit != 'b':
                raise DopplerInputError('invalid-units', 'canonical eV/b output required')
            readers[key] = p.regions[0]
            knots.update(p.regions[0][0].tolist())
        mesh = np.array(sorted(knots))
        batch = max(1, min(options.block_size//5, options.max_work_bytes//(2048*(len(forms)+1))))
        chords = {key: algebra.prepare_evaluator(x, y, algebra.LINLIN) for key, (x, y) in readers.items()}
        for start in range(0,len(mesh)-1,batch):
            left,right=mesh[start:start+batch],mesh[start+1:start+batch+1]
            left=left[:len(right)]
            q=np.unique(np.r_[left,right,(left[:,None]+(right-left)[:,None]*np.array(VERIFY)).ravel()])
            actual,eta=evaluate(q,left_boundary=hi if index<len(tables)-1 else None)
            factor=thermalFactor(mesh[np.searchsorted(mesh,q,'right')-1])
            for key in readers:
                ratio=_ratio(actual[key],chords[key](q, outside='hold'),eta[key],options,share,factor)
                maximum[key]=max(maximum[key],float(np.max(ratio)))
    if any(v>1 for v in maximum.values()):
        raise DopplerConvergenceError('table-verification-failed', f'table exceeds budget: {maximum}')
    return maximum


def _read_form(form,energies):
    from kika.nuclear_data.model import Regions1d
    energies=np.asarray(energies,dtype=float)
    children=form.function1ds if isinstance(form,Regions1d) else [form]
    values=np.empty_like(energies); owner=np.full(len(energies),-1)
    for i,c in enumerate(children):owner[(energies>=c.domainMin)&(energies<=c.domainMax)]=i
    if np.any(owner<0):raise DopplerInputError('invalid-domain','reference probes outside table')
    for i,c in enumerate(children):
        selected=owner==i
        values[selected]=algebra.evaluate(c.xs,c.ys,algebra.LINLIN,energies[selected],outside='hold')
    return values


def _external_check(forms,energies,reference,uncertainty,options):
    energies=np.asarray(energies,dtype=float)
    if energies.ndim!=1 or not len(energies) or np.any(~np.isfinite(energies)) or np.any(energies<=0):
        raise DopplerInputError('invalid-energy','positive reference probes')
    if set(reference)!=set(forms):raise DopplerInputError('coverage-changed','reference reaction set differs')
    maxima={}
    for key,form in forms.items():
        value=np.asarray(reference[key],dtype=float)
        eta=np.asarray(uncertainty[key],dtype=float)
        if value.shape!=energies.shape or eta.shape!=energies.shape or np.any(~np.isfinite(value)) or np.any(~np.isfinite(eta)) or np.any(eta<0):
            raise DopplerInputError('invalid-reference','finite value/uncertainty arrays required')
        maxima[key]=float(np.max(_ratio(value,_read_form(form,energies),eta,options,1.)))
    if any(v>1 for v in maxima.values()):
        raise DopplerConvergenceError('reference-verification-failed',f'external reference exceeds budget: {maxima}')
    return dict(maximum_ratios=maxima,probes=len(energies),method='external-reference',global_error_bound=False)


@dataclass(frozen=True)
class DopplerResult:
    """A broadened cross section tabulated on an adaptive grid.

    Returned by :func:`broaden_curve`. The table is linear-linear in eV and barn.

    Attributes
    ----------
    form
        An ``XYs1d`` (one region) or a ``Regions1d``, labelled with the label
        given to :func:`broaden_curve`.
    report
        Read-only mapping that describes the run: ``points``, ``regions`` (the
        diagnostics of each region's refinement), source and final temperature
        (K), ``units`` (eV, b, K), ``options``, the threshold convention if any,
        ``thinning`` (False: no node is removed), ``verification_ratio`` and
        ``empirical_verification`` (False) and ``global_error_bound`` (False).
    prepared : PreparedDopplerCurve
        The source.
    temperature : float
        Final temperature in K.
    options : DopplerOptions
        The options the run used.
    """
    form: object
    report: object
    prepared: PreparedDopplerCurve
    temperature: float
    options: DopplerOptions
    _tables: tuple

    def evaluate(self, energies):
        """Evaluate the broadening directly at *energies* (eV), not the table.

        Same as :func:`evaluate_broadened` with this result's source, temperature
        and options.

        Parameters
        ----------
        energies
            Non-empty one-dimensional array of energies in eV, finite and positive.

        Returns
        -------
        DopplerEvaluation
            Values in barn.
        """
        return evaluate_broadened(self.prepared, energies, temperature=self.temperature, options=self.options)

    def verify_table(self, form=None, *, total_budget=False):
        """Check a table against the source evaluated afresh; return the worst ratio.

        Each interval of the table is probed at its nodes and at four fractions of
        its width. The ratio is the error (interpolation plus the kernel's error
        estimate) over the allowed ``atol + rtol * |sigma|``; the interpolation
        error counts five times where the interval's left node is below 0.4999 eV,
        the thermal rule the table was built to.

        Parameters
        ----------
        form
            The table to check: a reloaded or edited copy of ``form``, with the
            same regions, in eV and barn. None checks the result's own.
        total_budget
            If True the allowed error is the whole tolerance; if False (default)
            only ``options.table_share`` of it, the share the table was built to.

        Returns
        -------
        float
            The largest ratio found; at most 1 when the table passes.

        Raises
        ------
        DopplerConvergenceError
            If a ratio exceeds 1.
        DopplerInputError
            If the table's regions, boundaries or units differ from the result's.
        """
        def evaluate(q,left_boundary=None):
            v,e=_evaluate_curve(self.prepared,q,self.temperature,self.options,left_boundary)
            return {0:v},{0:e}
        share=1. if total_budget else self.options.table_share
        return _verify({0:self.form if form is None else form},self._tables,evaluate,self.options,share=share)[0]

    def verify_reference(self,energies,values,*,uncertainty=None):
        """Check the table against reference values supplied by the caller.

        The whole tolerance is allowed here, not only the table's share.

        Parameters
        ----------
        energies
            One-dimensional array of energies in eV, finite and positive, inside the
            table.
        values
            Reference cross sections in barn at *energies*.
        uncertainty
            Their uncertainties in barn, not negative, same shape. None is zero.

        Returns
        -------
        dict
            ``maximum_ratios`` (``{0: largest ratio}``), ``probes`` (the number of
            energies), ``method`` (``"external-reference"``) and
            ``global_error_bound`` (False).

        Raises
        ------
        DopplerConvergenceError
            If the ratio exceeds 1.
        DopplerInputError
            If the energies, values or uncertainties are invalid or of the wrong
            shape, or an energy lies outside the table.
        """
        uncertainty=np.zeros(len(energies)) if uncertainty is None else uncertainty
        return _external_check({0:self.form},energies,{0:values},{0:uncertainty},self.options)


def broaden_curve(prepared, *, temperature, options=None, output_domain=None, label='heated', progress=None):
    """Tabulate the free-gas broadened source on an adaptive linear grid.

    Nodes are added until the table's interpolation error is within
    ``options.table_share`` of ``atol + rtol * |sigma|``, checked at separate
    probes. No node is removed afterwards. At the source temperature the table is
    the source's own nodes.

    Parameters
    ----------
    prepared : PreparedDopplerCurve
        The source, from :func:`prepare_curve`.
    temperature
        Final temperature in K, not below the source's.
    options : DopplerOptions, optional
        None gives ``DopplerOptions()``.
    output_domain
        ``(low, high)`` in eV, inside the source's range. None uses the whole
        source range, which then must start above zero.
    label
        Non-empty label of the output form.
    progress
        ``progress(fraction)`` is called after each region of the output.

    Returns
    -------
    DopplerResult
        The table and its report.

    Raises
    ------
    DopplerInputError
        If *prepared* or *options* is of the wrong type, *label* is empty, the
        domain is missing or invalid, or the temperature is below the source's.
    DopplerConvergenceError
        If a point, iteration or memory limit is exhausted, the kernel cannot meet
        its budget, or the final verification of the table exceeds the budget.
    """
    if not isinstance(prepared, PreparedDopplerCurve):
        raise DopplerInputError('invalid-prepared', 'prepare_curve required')
    options=_options(options)
    temperature=_quantity(temperature,'temperature',True)
    if not isinstance(label,str) or not label: raise DopplerInputError('invalid-label','label required')
    domain=_domain((prepared,),output_domain)
    def evaluate(q,left_boundary=None):
        v,e=_evaluate_curve(prepared,q,temperature,options,left_boundary)
        return {0:v},{0:e}
    from ._blocks import warm
    warm(prepared,temperature,options,domain)
    construction=_ConstructionSamples(evaluate,(0,),options)
    forms,tables,report=_tabulate((prepared,),(options,),temperature,domain,options,construction,(0,),label,progress)
    report.update(engine='doppler-table-3',core_engine=ENGINE_VERSION,backend=_selected_backend(options),source_hash=prepared.source_hash,temperature_source=prepared.source_temperature,
                  temperature_final=temperature,options=asdict(options),accuracy_scope='input_table',
                  delta_temperature=temperature-prepared.source_temperature,mass=asdict(prepared.context),
                  source_temperature_origin=prepared.source_temperature_origin,kB_eV_per_K=KB,
                  units=dict(energy='eV',cross_section='b',temperature='K'),support=asdict(prepared.support),
                  negative_policy=prepared.negative_policy,threshold_policy=options.threshold_policy,
                  threshold=options.threshold,retained_table_numeric_bytes=sum(x.nbytes+sum(v.nbytes for v in y.values()) for x,y in tables),
                  source_minimum=min(float(np.min(y)) for _,y in prepared.regions),
                  result_minimum=min(float(np.min(y[0])) for _,y in tables),
                  distribution_temperature_treatment='not-processed',covariance_temperature_treatment='not-processed')
    result=DopplerResult(forms[0],MappingProxyType(report),prepared,temperature,options,tables)
    ratio=_verify_construction({0:result.form},tables,report['regions'],label)[0]
    report['construction_samples']=construction.finish()
    report['verification_ratio']=ratio
    report['table_verification']='reserved-fractions-and-node-error-against-local-polynomials-or-kernel'
    report['construction_verification']='adaptive-certificates-and-exact-publication'
    return result
