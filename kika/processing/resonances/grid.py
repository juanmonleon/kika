"""Batched multi-reaction linearization with explicit empirical error checks."""
from collections.abc import Mapping
from dataclasses import dataclass
import functools
import math
import numpy as np

from kika.algebra.compare import mixed_error_ratio
from kika.algebra.evaluate import chord
from kika.algebra.integrate import GAUSS3_WEIGHTS
from kika.processing.tolerances import thermalFactor


@functools.lru_cache(maxsize=64)
def _key_index(keys):
    return {key:i for i,key in enumerate(keys)}


@functools.lru_cache(maxsize=64)
def _shared_keys(keys):
    """One tuple object for every segment with the same reactions."""
    return keys


class ReactionColumns(Mapping):
    """A read-only ``{reaction: value}`` of one segment's checks.

    A segment's report holds a value for every reaction, and a material
    with thousands of segments made them most of what a reconstruction kept
    (JENDL-5 Cl-35: 3 376 segments x 234 reactions, 173 MB as dicts). The
    keys are shared between segments; floats are stored as one array and
    read back as Python floats. It reads, compares and copies like the dict
    it replaces; ``dict(columns)`` gives that dict.
    """
    __slots__=('_keys','_values')

    def __init__(self,items):
        keys,values=zip(*items) if items else ((),())
        self._keys=_shared_keys(tuple(keys))
        floats=all(type(v) is float for v in values)
        self._values=np.array(values,dtype=float) if floats and values else tuple(values)

    @classmethod
    def of(cls,keys,values):
        """Columns from a key tuple and its values (an array or a tuple)."""
        self=cls.__new__(cls)
        self._keys=_shared_keys(tuple(keys));self._values=values
        return self

    def __getitem__(self,key):
        value=self._values[_key_index(self._keys)[key]]
        return float(value) if isinstance(self._values,np.ndarray) else value

    def __iter__(self):return iter(self._keys)
    def __len__(self):return len(self._keys)
    def __contains__(self,key):return key in _key_index(self._keys)
    def __repr__(self):return repr(dict(self))
    def __reduce__(self):return (ReactionColumns,(list(self.items()),))


class ReconstructionConvergenceError(RuntimeError):
    """No result is returned when a requested numerical budget is exhausted."""
    def __init__(self,message,*,category='verification-failed'):
        super().__init__(message)
        self.category=category


#: Point budget of a whole-material reconstruction (``reconstruct_endf``, a
#: model suite's cross sections). ``ReconstructionOptions`` keeps its
#: conservative 200 000 for direct callers; a whole evaluated actinide needs
#: more (ENDF/B-VIII.1 U-238 stores 1.66 M points, ~1.9 GB peak). Reaching the
#: budget rejects the material with category ``budget-exhausted``; it never
#: relaxes the tolerance.
DEFAULT_MAX_POINTS = 4_000_000


@dataclass(frozen=True)
class ReconstructionOptions:
    """Strict mixed error in barns; limits never relax tolerances.

    Half the requested budget is used for tabulation, leaving headroom for
    serialization. Finite interior probes are empirical checks, not a global
    mathematical bound. Negative values are retained and reported.
    ``max_work_bytes`` targets temporary batches and seed-panel chunks; retained
    input/output, adaptive chunk growth and backend allocations are additional.
    A dense exceptional solve exceeding its estimated target raises explicitly.

    Attributes
    ----------
    rtol : float
        Relative tolerance as a fraction, strictly between 0 and 1. Default 1e-3.
    atol : float
        Absolute tolerance in barn, finite and positive. Default 1e-12. A panel
        error is measured as ``|actual - linear| / (atol + rtol * max(|actual|,
        |linear|))``, and the tabulation refines until that is at most one half
        at every probe; the other half is the headroom left for serialisation.
    max_points : int
        Largest number of energies the tabulation may hold, counted over all
        its energy regions, at least 2. Default 200000. Exceeding it raises
        ``ReconstructionConvergenceError``.
    max_iterations : int
        Largest number of refinement passes. Default 40. Exceeding it raises
        ``ReconstructionConvergenceError``.
    block_size : int
        Energies evaluated per batch of the resonance physics. Default 8192. It
        sets speed and memory, not the result.
    max_work_bytes : int
        Target for the temporary arrays of a batch and for the size of the
        seed-panel chunks, in bytes. Default 64 MiB. It is not a bound on the
        process memory, and an exceptional dense solve whose estimated size
        exceeds it raises ``ReconstructionConvergenceError``.

    A value outside its range, or an integer field that is not an ``int``,
    raises ``ValueError`` when the options are built.
    """
    rtol: float = 1e-3
    atol: float = 1e-12
    max_points: int = 200000
    max_iterations: int = 40
    # 8192: the fixed Python cost of a batch (a millisecond per spin group)
    # amortised over four times the energies; peak memory unchanged, since
    # max_work_bytes bounds the temporaries (W-183 5.5 -> 4.9 s).
    block_size: int = 8192
    max_work_bytes: int = 64*1024**2

    def __post_init__(self):
        if not math.isfinite(self.rtol) or not 0 < self.rtol < 1:
            raise ValueError('rtol must be finite and between zero and one')
        if not math.isfinite(self.atol) or self.atol <= 0:
            raise ValueError('atol must be finite and positive [barn]')
        for name in ('max_points','max_iterations','block_size','max_work_bytes'):
            value=getattr(self,name)
            if not isinstance(value,int) or isinstance(value,bool) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if self.max_points < 2:
            raise ValueError('max_points must be at least two')


# Refinement and the second check use distinct interior locations. They both
# influence the adaptive mesh; external V3 probes must be independently chosen.
REFINEMENT_FRACTIONS=np.array([.25,.5,.75])
VERIFICATION_FRACTIONS=np.array([.1127016653792583,.276393202250021,
                                  .723606797749979,.8872983346207417])


def error_ratio(actual, linear, options):
    """:func:`kika.algebra.compare.mixed_error_ratio` at the tolerances of *options*."""
    return mixed_error_ratio(actual,linear,options.rtol,options.atol)


def check_dense_workspace(size,work_bytes):
    """Reject an exceptional dense system before allocating its workspace."""
    if 64*size*size>work_bytes:
        raise ReconstructionConvergenceError(
            f'dense resonance system of order {size} exceeds max_work_bytes={work_bytes}',
            category='memory-budget-exhausted')


def linearize(evaluate, seeds, options, point_budget, *, constants=None, deferred=None):
    """:func:`linearize_steps` driven by *evaluate* (energies -> {MT: values})."""
    from kika.algebra import drive
    return drive(linearize_steps(seeds,options,point_budget,constants=constants,deferred=deferred),
                 lambda request:evaluate(request[0]))


def _requests_of(steps, columns, mts):
    """Pass a refinement's requests up as energies, its answers back as columns."""
    try:
        request=next(steps)
        while True:
            request=steps.send(columns((yield request[0],mts)))
    except StopIteration as stop:
        return stop.value


def linearize_steps(seeds, options, point_budget, *, constants=None, deferred=None, keys=None):
    """Refine independent seed-panel chunks on the same shared reaction mesh.

    A generator: it yields ``(energies, mts)`` and is sent ``{MT: values}``
    there, for every MT or, when *mts* is a tuple, at least for those; it
    returns ``(grid, values, check)``. :func:`linearize` drives it
    with one function; the suite advances many segments together so that
    their resonance physics is evaluated in one batch.

    The workspace target sizes starting chunks; final tables and an adaptive
    chunk's growth are additional storage. It is not a bound on process RSS.
    Accepted panels retain all probes and the same error budgets. A failing panel gains its
    worst probe and the midpoint; adding all seven probes multiplies output size.
    ``constants`` declares functions proven constant by their source model,
    never inferred from equal samples. They retain output and diagnostics but
    need no adaptive column. Workspace sizing uses the active column count;
    retained complete output tables remain additional storage.
    ``deferred`` maps untouched piecewise-linear source columns to their own
    readers. They are checked at all seven final probes after refining the
    active columns; any failure repeats the chunk with every column active.
    Source knots must be seeds. Deferral never skips accepted-panel checks.
    With *keys* (every reaction, in output order) the seed request asks for
    the refined columns only: constants and deferred columns take their
    tables from their values and readers, never from these.
    """
    x=np.unique(np.asarray(seeds,dtype=float))
    if len(x)>point_budget:
        raise ReconstructionConvergenceError('seed grid exceeds max_points',category='budget-exhausted')
    first=yield from _seed_values(x,keys,constants,deferred)
    count=max(1,sum(mt not in (constants or {}) and mt not in (deferred or {}) for mt in first))
    # Conservative live-array estimate for seven probes, sorting, chords,
    # ratios, kept probes, and child panels. Adaptive growth remains explicit.
    panels=max(1,min(4096,options.max_work_bytes//(1024*(count+1))))
    if len(x)-1<=panels:
        return (yield from _linearize_chunk(x,options,point_budget,first=first,constants=constants,deferred=deferred))
    chunks=[];checks=[];points=0
    for start in range(0,len(x)-1,panels):
        end=min(start+panels,len(x)-1)
        future_seeds=len(x)-end-1
        budget=point_budget-points-future_seeds+(1 if start else 0)
        grid,values,check=yield from _linearize_chunk(x[start:end+1],options,budget,
            first={mt:None if v is None else v[start:end+1] for mt,v in first.items()},constants=constants,deferred=deferred)
        keep=slice(1,None) if start else slice(None)
        chunks.append((grid[keep],{mt:v[keep] for mt,v in values.items()}))
        checks.append(check);points+=len(grid[keep])
    grid=np.concatenate([chunk[0] for chunk in chunks])
    values={mt:np.concatenate([chunk[1][mt] for chunk in chunks]) for mt in first}
    check=dict(iterations=max(c['iterations'] for c in checks),
        evaluations=sum(c['evaluations'] for c in checks)-(len(checks)-1),
        refinement_maxima=ReactionColumns([(mt,max(c['refinement_maxima'][mt] for c in checks)) for mt in first]),
        verification_maxima=ReactionColumns([(mt,max(c['verification_maxima'][mt] for c in checks)) for mt in first]),
        verification_worst={mt:max(((c['verification_maxima'][mt],c['verification_worst'][mt]) for c in checks
                                    if mt in c.get('verification_worst',{})),key=lambda t:t[0])[1]
                            for mt in first if any(mt in c.get('verification_worst',{}) for c in checks)},
        integrals=ReactionColumns([(mt,{weight:{name:sum(c['integrals'][mt][weight][name] for c in checks)
            for name in checks[0]['integrals'][mt][weight]} for weight in ('dE','dE_over_E')}) for mt in first]),
        refinement_chunks=len(chunks))
    limited=_merge_field_limited([c['field_limited'] for c in checks if 'field_limited' in c])
    if limited:check['field_limited']=limited
    return grid,values,check


def _linearize_chunk(seeds, options, point_budget, *, first=None, constants=None, deferred=None):
    """Return a common grid, values and checks; retain node evaluations.

    The refinement itself is :func:`kika.algebra.refine`, the one adaptive
    engine in kika: the three primary fractions reject failing panels first;
    a candidate accepted panel also passes all four verification fractions.
    A panel whose mixed error ratio exceeds one half anywhere gains
    its worst tested probe and midpoint. Exact previous-pass probes are reused
    on new panels; only missing energies are evaluated.
    """
    from kika.algebra import RefinementError, refine_steps

    x=np.unique(np.asarray(seeds,dtype=float))
    if len(x)>point_budget:
        raise ReconstructionConvergenceError('seed grid exceeds max_points',category='budget-exhausted')
    if first is None:first=yield x,None
    seeded=len(x)
    constants={} if constants is None else constants
    deferred={} if deferred is None else deferred
    mts=[mt for mt in first if mt not in constants and mt not in deferred]
    # Keep one real column even on an entirely constant span, preserving the
    # ordinary probe/budget/unresolvable checks and reporting conventions.
    if not mts:mts=[next(iter(first))]
    columns=lambda values:np.column_stack([np.asarray(values[mt],dtype=float) for mt in mts])
    fractions=np.r_[REFINEMENT_FRACTIONS,VERIFICATION_FRACTIONS]
    try:
        result=yield from _requests_of(refine_steps(x,columns(first),
                      lambda actual,linear:error_ratio(actual,linear,options)/.5,
                      fractions=fractions,insert='balanced',max_passes=options.max_iterations,
                      max_points=point_budget,keep_probes=True,
                      precheck=3,reuse_probes=True,scale=thermalFactor,sign_roots=True,
                      field=_endf_field),columns,tuple(mts))
    except RefinementError as exc:
        message={'points':'refinement exceeds max_points',
                 'passes':'refinement exceeds max_iterations',
                 'unresolvable':'required separation is not representable in float64'}[exc.reason]
        category={'points':'budget-exhausted','passes':'iterations-exhausted','unresolvable':'float64-separation'}[exc.reason]
        raise ReconstructionConvergenceError(message,category=category) from exc
    done=_chunk_tables(result.x,{mt:result.y[:,j] for j,mt in enumerate(mts)},result.probe_x,result.probe_y,
                       first,constants,deferred,options,result.passes,seeded+result.evaluations,
                       roots=(result.root_x,result.root_y))
    if done is None:
        # Deferral is only scheduling: a column that fails any ordinary
        # accepted-panel probe must take part in a fresh complete refine.
        extra_evaluations=result.evaluations
        # Release retained candidate probes before allocating the retry.
        result=None
        if any(v is None for v in first.values()):first=None
        grid,values,check=yield from _linearize_chunk(seeds,options,point_budget,
            first=first,constants=constants)
        check['evaluations']+=extra_evaluations
        return grid,values,check
    return done


def chord_roots(x, y, low=-np.inf, high=np.inf):
    """Where a linear table's chord crosses zero strictly inside a panel and inside (*low*, *high*)."""
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    c=np.flatnonzero((y[:-1]*y[1:]<0)&(x[1:]>x[:-1]))
    r=x[c]+(x[c+1]-x[c])*(y[c]/(y[c]-y[c+1]))
    return r[(r>low)&(r<high)]


def _endf_field(x):
    from kika._records import round_to_precise_endf_field
    return round_to_precise_endf_field(x)


def field_neighbours(x):
    """The highest and the lowest energies of the 11-column ENDF field at or below and
    at or above *x* (both *x* when the field holds it)."""
    x=float(x);near=float(_endf_field([x])[0]);out=[near,near]
    for side,sign in ((0,-1.),(1,1.)):
        step=abs(x)*1e-12+np.finfo(float).tiny
        while sign*(out[side]-x)<0:
            out[side]=float(_endf_field([x+sign*step])[0]);step*=2
    return tuple(out)


def field_steps(x):
    """Indices of the panels of a linear table with no energy of the 11-column ENDF
    field strictly inside: a written table cannot split them."""
    x=np.asarray(x,dtype=float)
    c=np.flatnonzero(x[1:]>x[:-1])
    if not len(c):return c
    if x[0]>=1e-9 and x[-1]<1e10:
        # The field keeps at least seven digits here: a wider panel holds one.
        c=c[x[c+1]-x[c]<=1e-5*x[c+1]]
        if not len(c):return c
    a,b=x[c],x[c+1]
    # If any field value lies inside, the one nearest the midpoint does.
    middle=_endf_field(a+(b-a)/2)
    return c[~((a<middle)&(middle<b))]


def threshold_steps(x, steps, thresholds):
    """Of the field *steps* of the table *x*, those in an unbroken run that starts at
    the panel holding one of *thresholds*."""
    x=np.asarray(x,dtype=float);steps=set(np.asarray(steps).tolist());out=set()
    for t in thresholds:
        if not x[0]<=t<x[-1]:continue
        p=int(np.searchsorted(x,t,'right'))-1
        while p in steps:out.add(p);p+=1
    return np.array(sorted(out),dtype=int)


def field_step_crossings(x, y):
    """The :func:`field_steps` of a linear table where it changes sign."""
    y=np.asarray(y,dtype=float);c=field_steps(x)
    return c[y[c]*y[c+1]<0]


def accept_field_limited(points, ratio, reference, values, x, y, panels, options, record, steps=()):
    """*ratio* with zero at the probes inside *panels* (:func:`field_step_crossings` of
    the table *x*, *y*) that keep within the mixed budget taken at the larger of their
    panel's two ends, and at the probes inside *steps* (other field steps, where a
    channel opens: :func:`threshold_steps`) whose *reference* keeps within that budget
    of the range between the two end values. *record* gathers those over the whole
    budget: their panels (by left energy), largest ratio, and largest absolute error
    with its energy."""
    panels=np.asarray(panels,dtype=np.intp);steps=np.asarray(steps,dtype=np.intp)
    if not len(panels) and not len(steps):return ratio
    points=np.asarray(points,dtype=float)
    p=np.clip(np.searchsorted(x,points,'right')-1,0,len(x)-2)
    kind=np.zeros(len(x)-1,dtype=np.int8);kind[panels]=1;kind[steps]|=2
    c=np.flatnonzero(kind[p])
    if not len(c):return ratio
    p,q,kind=p[c],points[c],kind[p[c]]
    reference=np.asarray(reference,dtype=float)[c]
    error=np.abs(reference-np.asarray(values)[c])
    scale=np.maximum(np.abs(y[p]),np.abs(y[p+1]))
    inside=(q>x[p])&(q<x[p+1])
    budget=(options.atol+options.rtol*scale)/thermalFactor(q)
    beyond=np.maximum(np.minimum(y[p],y[p+1])-reference,reference-np.maximum(y[p],y[p+1]))
    accept=inside&((((kind&1)>0)&(error<=budget))|(((kind&2)>0)&(beyond<=budget)))
    if not accept.any():return ratio
    over=accept&(np.asarray(ratio)[c]>1)
    if over.any():
        record.setdefault('panels',set()).update(x[p[over]].tolist())
        record['ratio']=max(record.get('ratio',0.),float(np.max(np.asarray(ratio)[c][over])))
        at=np.flatnonzero(over)[int(np.argmax(error[over]))]
        if error[at]>record.get('error',-1.):record['error'],record['energy']=float(error[at]),float(q[at])
    ratio=np.array(ratio,dtype=float);ratio[c[accept]]=0.
    return ratio


def _field_limited_checks(x, y, panel_at, probes, samples, linear, ratio, roots, root_ratio, root_linear, options, names):
    """:func:`accept_field_limited` on each refined column *j* (``y[:, j]``), in place on
    *ratio* (panels, probes, columns) and *root_ratio*; *panel_at* gives each panel
    row's interval in *x*. Returns ``{names[j]: record}`` for the columns that have any."""
    out={}
    for j,name in enumerate(names):
        intervals=field_step_crossings(x,y[:,j])
        if not len(intervals):continue
        record={}
        rows=np.flatnonzero(np.isin(panel_at,intervals))
        if len(rows):
            ratio[rows,:,j]=accept_field_limited(probes[rows].ravel(),ratio[rows,:,j].ravel(),samples[rows,:,j].ravel(),
                linear[rows,:,j].ravel(),x,y[:,j],intervals,options,record).reshape(len(rows),-1)
        if roots is not None:
            root_ratio[:,j]=accept_field_limited(roots[0],root_ratio[:,j],roots[1][:,j],root_linear[:,j],
                x,y[:,j],intervals,options,record)
        if record.get('panels'):
            out[name]=dict(panels=len(record['panels']),ratio=record['ratio'],error=record['error'],energy=record['energy'])
    return out


def _merge_field_limited(records):
    """One record per reaction from several checks' ``field_limited``."""
    out={}
    for record in records:
        for mt,r in record.items():
            m=out.setdefault(mt,dict(panels=0,ratio=0.,error=-1.,energy=None))
            m['panels']+=r['panels'];m['ratio']=max(m['ratio'],r['ratio'])
            if r['error']>m['error']:m['error'],m['energy']=r['error'],r['energy']
    return out


def field_rounding(x, y, points):
    """At each of *points*, a bound on the rounding the written table *x*, *y* carries
    there: the larger of its panel's two node values' half field steps (an upper
    bound within a factor two)."""
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    p=np.clip(np.searchsorted(x,points,'right')-1,0,len(x)-2)
    nodes=np.unique(np.r_[p,p+1])
    w=y[nodes];step=np.abs(w)*1e-12+np.finfo(float).tiny;half=np.zeros(len(w))
    todo=np.arange(len(w))
    while len(todo):
        moved=_endf_field(w[todo]+step[todo])!=w[todo]
        half[todo[moved]]=step[todo[moved]]
        todo=todo[~moved];step[todo]*=2
    at=dict(zip(nodes.tolist(),half))
    return np.maximum([at[i] for i in p.tolist()],[at[i] for i in (p+1).tolist()])


def verification_batches(grid,batch_size,fractions=VERIFICATION_FRACTIONS):
    """Original nodes, then every panel's probes, without a full probe array."""
    grid=np.asarray(grid,dtype=float)
    for start in range(0,len(grid),batch_size):
        yield grid[start:start+batch_size]
    fractions=np.asarray(fractions)
    # Flat indexing preserves the former panel-major order even for tiny batches.
    for start in range(0,(len(grid)-1)*len(fractions),batch_size):
        index=np.arange(start,min(start+batch_size,(len(grid)-1)*len(fractions)))
        panel,probe=np.divmod(index,len(fractions))
        yield grid[panel]+(grid[panel+1]-grid[panel])*fractions[probe]

def _refined(keys,constants,deferred):
    return [mt for mt in keys if mt not in constants and mt not in deferred] or [keys[0]]


def _seed_values(x,keys,constants,deferred):
    """The seed request: every reaction, or with *keys* the refined ones."""
    if keys is None:
        return (yield x,None)
    keys=tuple(keys);constants=constants or {};deferred=deferred or {}
    values=yield x,tuple(_refined(keys,constants,deferred))
    return {mt:values.get(mt) for mt in keys}


def linearize_group_steps(spans, options, point_budget, keys):
    """Refine consecutive segments of one region in one refinement.

    *spans* is a list of ``(seeds, constants, deferred)``, one per segment,
    in order; consecutive segments share their edge, which becomes a
    zero-width interval: a step, never refined, valued by each side's own
    segment. Panels are refined independently, so each segment's grid and
    checks are those it gets refined alone (the columns of the others are
    constant or affine on its panels and never fail there); what is shared
    is the cost per refinement, which a material cut into thousands of
    one-panel segments (JENDL-5 Cl-35) paid thousands of times.

    A generator: it yields ``(energies, mts, segment)`` -- *segment* the
    span index of each energy -- and is sent ``{MT: values}`` there. It
    returns ``(tables, check)``: per span ``(grid, values)`` and one
    check for the group; or, where a deferred column fails, per span
    ``(grid, values, check)`` or None for the caller to refine alone, and
    None.
    """
    from kika.algebra import RefinementError, refine_steps
    xs=[np.unique(np.asarray(seeds,dtype=float)) for seeds,_,_ in spans]
    if sum(len(x) for x in xs)>point_budget:
        raise ReconstructionConvergenceError('seed grid exceeds max_points',category='budget-exhausted')
    x=np.concatenate(xs);node=np.repeat(np.arange(len(xs)),[len(v) for v in xs])
    keys=tuple(keys);union=[];owned=[]
    for _,constants,deferred in spans:
        mts=_refined(keys,constants,deferred);owned.append(mts)
        for mt in mts:
            if mt not in union:union.append(mt)
    # The seed request asks for the refined columns only (see linearize_steps).
    values=yield x,tuple(union),node
    first={mt:values.get(mt) for mt in keys}
    starts=np.r_[0,np.cumsum([len(v) for v in xs])]
    index={mt:j for j,mt in enumerate(union)}
    columns=lambda values:np.column_stack([np.asarray(values[mt],dtype=float) for mt in union])
    # The span of each starting interval; a boundary step has none of its own.
    interval=np.repeat(np.arange(len(xs)),[len(v) for v in xs])[:-1]
    evaluations=np.zeros(len(xs),dtype=np.int64)
    steps=refine_steps(x,columns(first),lambda actual,linear:error_ratio(actual,linear,options)/.5,
        fractions=np.r_[REFINEMENT_FRACTIONS,VERIFICATION_FRACTIONS],insert='balanced',
        max_passes=options.max_iterations,max_points=point_budget,keep_probes=True,precheck=3,reuse_probes=True,
        scale=thermalFactor,sign_roots=True,field=_endf_field)
    try:
        try:
            q,owner=next(steps)
            while True:
                segment=interval[owner]
                evaluations+=np.bincount(segment,minlength=len(xs))
                q,owner=steps.send(columns((yield q,tuple(union),segment)))
        except StopIteration as stop:
            result=stop.value
    except RefinementError as exc:
        message={'points':'refinement exceeds max_points',
                 'passes':'refinement exceeds max_iterations',
                 'unresolvable':'required separation is not representable in float64'}[exc.reason]
        category={'points':'budget-exhausted','passes':'iterations-exhausted','unresolvable':'float64-separation'}[exc.reason]
        raise ReconstructionConvergenceError(message,category=category) from exc
    # Each edge is twice in the grid: the first copy ends the span below, the
    # second starts the one above. Added nodes are strictly inside a span.
    bounds=[]
    for k in range(len(xs)):
        a=int(np.searchsorted(result.x,xs[k][0],'left'))+(1 if k else 0)
        b=int(np.searchsorted(result.x,xs[k][-1],'left'))+1
        bounds.append((a,b))
    panels=np.cumsum([0]+[b-a-1 for a,b in bounds])
    def alone():
        # Each span's own checks, as if refined alone (a deferred column of
        # some span failed: _chunk_tables marks it for its own retry).
        out=[]
        for k,((_,constants,deferred),mts) in enumerate(zip(spans,owned)):
            f={mt:None if v is None else v[starts[k]:starts[k+1]] for mt,v in first.items()}
            (a,b),p0,p1=bounds[k],panels[k],panels[k+1]
            take=[index[mt] for mt in mts]
            passes=int(result.probe_pass[p0:p1].max()) if p1>p0 else 0
            inside=(result.root_x>result.x[a])&(result.root_x<result.x[b-1])
            out.append(_chunk_tables(result.x[a:b],{mt:result.y[a:b,index[mt]] for mt in mts},result.probe_x[p0:p1],
                                     result.probe_y[p0:p1][:,:,take],f,constants,deferred,options,passes,
                                     len(xs[k])+int(evaluations[k]),
                                     roots=(result.root_x[inside],result.root_y[inside][:,take])))
        return out,None
    return _group_tables(result,xs,bounds,panels,keys,spans,union,index,evaluations,options,alone)


def _ranges(starts,stops):
    """The indices ``starts[i]:stops[i]`` of every *i*, end to end."""
    sizes=stops-starts;total=int(sizes.sum())
    return np.repeat(starts-(np.cumsum(sizes)-sizes),sizes)+np.arange(total)


def _group_tables(result,xs,bounds,panels,keys,spans,union,index,evaluations,options,alone):
    """The group's tables and one check for the whole group.

    The tables are those of each span refined alone, laid end to end on the
    common grid (each edge twice): its refined columns from the common
    refinement, its constants and its deferred columns from their readers,
    with each span's constants alongside (``constant``, NaN where none). The check is the group's, as
    linearize aggregates the chunks of one segment: maxima are the maxima
    over every panel, evaluations add, iterations are the deepest pass.
    """
    pos=np.flatnonzero(np.diff(result.x)>0)
    probes=result.probe_x
    if len(pos)!=len(probes):return alone()
    span_of_panel=np.repeat(np.arange(len(xs)),np.diff(panels))
    x1,x2=result.x[pos],result.x[pos+1]
    fractions=(probes-x1[:,None])/(x2-x1)[:,None]
    gauss=[3,1,6]
    factor=(x2-x1)[:,None]*GAUSS3_WEIGHTS
    factors=(('dE',factor),('dE_over_E',factor*(1/probes[:,gauss])))
    # Columns no span refines: deferred in some spans, constant in the rest.
    deferred_any=set().union(*(d for _,_,d in spans))
    late=[mt for mt in keys if mt not in index and mt in deferred_any]
    # The group's tables: the common grid (each edge twice), one column per
    # reaction and each segment's constants (NaN: not a constant there).
    where={mt:i for i,mt in enumerate(keys)}
    lengths=np.array([b-a for a,b in bounds]);starts=np.r_[0,np.cumsum(lengths)]
    constant=np.full((len(xs),len(keys)),np.nan);has=np.zeros((len(xs),len(keys)),dtype=bool)
    deferred_in=np.zeros((len(xs),len(keys)),dtype=bool)
    index_of=where.__getitem__
    for k,(_,constants,deferred) in enumerate(spans):
        if constants:
            # (Positions and values laid out by the caller when its order is
            # these keys; otherwise looked up.)
            at=getattr(constants,'columns',None)
            if at is not None and (constants.order is keys or constants.order==keys):
                constant[k,at]=constants.column_values;has[k,at]=True
            else:
                at=list(map(index_of,constants));constant[k,at]=list(constants.values());has[k,at]=True
        if deferred:deferred_in[k,list(map(index_of,deferred))]=True
    y={}
    for j,mt in enumerate(keys):
        if mt in index:y[mt]=result.y[:,index[mt]]
        # A column constant on every span is left to its reader, who takes
        # it from constant and lengths when it needs the table.
    # Deferred columns that no span refines: their readers at every span's
    # nodes and probes, one curve read for all the spans that share it.
    late_samples={};late_nodes={}
    for mt in late:
        j=where[mt]
        column=np.repeat(constant[:,j],lengths)
        sampled=np.repeat(constant[:,j],np.diff(panels))[:,None]*np.ones(probes.shape[1])
        users=np.flatnonzero(deferred_in[:,j])
        readers=[spans[k][2][mt] for k in users.tolist()]
        # Every user's nodes and probes, laid out once; a segment closed on
        # the left at its high reads that high's left neighbour, as its
        # reader does. The read is elementwise.
        sizes=lengths[users];counts=np.diff(panels)[users]
        node_at=_ranges(starts[users],starts[users+1]);panel_at=_ranges(panels[users],panels[users+1])
        e_nodes=result.x[node_at];e_probes=probes[panel_at]
        closed=[(u,r.left_high) for u,r in enumerate(readers) if getattr(r,'left_high',None) is not None]
        if closed:
            high=np.full(len(users),np.nan);toward=np.full(len(users),np.nan)
            for u,(h,l) in closed:high[u]=h;toward[u]=l
            for e,owner in ((e_nodes,np.repeat(np.arange(len(users)),sizes)),(e_probes,np.repeat(np.arange(len(users)),counts))):
                hit=e==(high[owner] if e.ndim==1 else high[owner][:,None])
                rows_hit=np.nonzero(hit)[0]
                e[hit]=np.nextafter(high[owner][rows_hit],toward[owner][rows_hit])
        node_end=np.r_[0,np.cumsum(sizes)];panel_end=np.r_[0,np.cumsum(counts)]
        # A reaction cut at its jumps has a curve per piece: each run of
        # users of one curve is read in one call.
        u=0
        while u<len(users):
            curve=getattr(readers[u],'curve',None);v=u+1
            if curve is None:
                k=int(users[u]);p0,p1=panels[k],panels[k+1];n=lengths[k]
                value=np.asarray(readers[u](np.r_[result.x[starts[k]:starts[k+1]],probes[p0:p1].ravel()]),dtype=float)
                column[starts[k]:starts[k+1]]=value[:n];sampled[p0:p1]=value[n:].reshape(probes[p0:p1].shape)
                u=v;continue
            while v<len(users) and getattr(readers[v],'curve',None) is curve:v+=1
            a,b=node_end[u],node_end[v];c,d=panel_end[u],panel_end[v]
            value=np.asarray(curve.evaluate(np.concatenate([e_nodes[a:b],e_probes[c:d].ravel()])),dtype=float)
            column[node_at[a:b]]=value[:b-a];sampled[panel_at[c:d]]=value[b-a:].reshape(d-c,-1)
            u=v
        y[mt]=column;late_samples[mt]=sampled
        late_nodes[mt]=np.stack([column[pos],column[pos+1]],axis=1)
    table=dict(x=result.x,lengths=lengths,y=y,constant=constant)
    checked=list(union)+late
    samples=result.probe_y
    nodes=np.stack([result.y[pos],result.y[pos+1]],axis=1)
    if late:
        samples=np.concatenate([samples,np.stack([late_samples[mt] for mt in late],axis=-1)],axis=-1)
        nodes=np.concatenate([nodes,np.stack([late_nodes[mt] for mt in late],axis=-1)],axis=-1)
    # A column constant on a span is its constant there, on the nodes and
    # the probes alike, so it never counts against that span.
    for j,mt in enumerate(checked):
        on=has[:,where[mt]][span_of_panel]
        if np.any(on):
            value=constant[:,where[mt]][span_of_panel][on][:,None]
            samples[on,:,j]=value;nodes[on,:,j]=value
    linear=chord(nodes[:,0,None,:],nodes[:,1,None,:],fractions[:,:,None])
    # The thermal rule (kika.processing.tolerances), by each panel's left node, as the refinement applied it
    ratio=error_ratio(samples,linear,options)*thermalFactor(result.x[pos])[:,None,None]
    for j,mt in enumerate(late):
        r=ratio[:,:,len(union)+j]
        deferred_here=deferred_in[:,where[mt]][span_of_panel]
        if np.any(~np.isfinite(r[deferred_here])) or np.any(r[deferred_here]>.5):return alone()
    refinement=np.zeros(len(keys));verification=np.zeros(len(keys));integrals=[None]*len(keys);worst={}
    where={mt:i for i,mt in enumerate(keys)}
    roots=(result.root_x,result.root_y) if result.root_x is not None and len(result.root_x) else None
    if roots is not None:root_ratio,root_linear=_root_ratios(result.x,result.y,roots,options)
    limited=_field_limited_checks(result.x,result.y,pos,probes,samples,linear,ratio,roots,
        *((root_ratio,root_linear) if roots is not None else (None,None)),options,list(union))
    for j,mt in enumerate(checked):
        r=ratio[:,:,j];i=where[mt]
        refinement[i]=float(np.max(r[:,:3]));verification[i]=float(np.max(r[:,3:]))
        panel,probe=np.unravel_index(int(np.argmax(r[:,3:])),r[:,3:].shape);probe+=3
        worst[mt]=(float(probes[panel,probe]),float(samples[panel,probe,j]),float(linear[panel,probe,j]))
        if roots is not None and j<len(union):_fold_roots(roots,root_ratio,root_linear,j,i,verification,worst,mt)
        a=np.ascontiguousarray(samples[:,gauss,j]);l=np.ascontiguousarray(linear[:,gauss,j])
        integrals[i]={name:{'reference_estimate':float(np.sum(f*a)),'linear_estimate':float(np.sum(f*l)),
                            'absolute_difference_estimate':float(np.sum(f*np.abs(a-l)))} for name,f in factors}
    by_column={}
    for i,mt in enumerate(keys):
        if integrals[i] is not None:continue
        # Constant on every span: its quadrature is the constant's, the same
        # for every reaction with the same constants (most are zero).
        token=constant[:,i].tobytes();estimates=by_column.get(token)
        if estimates is None:
            value=constant[:,i][span_of_panel][:,None]
            estimates=by_column[token]={name:float(np.sum(f*value)) for name,f in factors}
        integrals[i]={name:dict(reference_estimate=estimates[name],linear_estimate=estimates[name],
                                absolute_difference_estimate=0.) for name,f in factors}
    check=dict(iterations=int(result.probe_pass.max()) if len(result.probe_pass) else 0,
               evaluations=int(sum(len(x) for x in xs)+evaluations.sum()),
               refinement_maxima=ReactionColumns.of(keys,refinement),
               verification_maxima=ReactionColumns.of(keys,verification),
               verification_worst=worst,integrals=ReactionColumns.of(keys,tuple(integrals)))
    if limited:check['field_limited']=limited
    return table,check


def _root_ratios(x, nodes, roots, options):
    """Mixed error ratios of the chord-root probes against the final tables:
    ``(ratio, linear)``, each ``(roots, columns)``."""
    rx,ry=roots
    p=np.searchsorted(x,rx,'right')-1
    linear=chord(nodes[p],nodes[p+1],((rx-x[p])/(x[p+1]-x[p]))[:,None])
    return error_ratio(ry,linear,options)*thermalFactor(x[p])[:,None],linear


def _fold_roots(roots, ratio, linear, j, i, verification, worst, mt):
    """Raise column *j*'s verification maximum (slot *i*) to its worst root probe."""
    if not len(ratio):return
    at=int(np.argmax(ratio[:,j]))
    if ratio[at,j]>verification[i]:
        verification[i]=float(ratio[at,j])
        worst[mt]=(float(roots[0][at]),float(roots[1][at,j]),float(linear[at,j]))


def _chunk_tables(x, y, probes, actual, first, constants, deferred, options, iterations, evaluations, *, roots=None):
    """Tables and checks of one refined span, or None when a deferred column
    fails a probe (the caller then refines with every column active).

    *y* maps the refined columns, in the order of *actual*'s last axis, to
    their node values; every other reaction of *first* is deferred or
    constant.
    """
    y=dict(y)
    column={mt:j for j,mt in enumerate(y)}
    # On very narrow panels a nominal fraction may round onto an endpoint.
    # Compare the line at the *representable* queried abscissa.
    actual_fractions=(probes-x[:-1,None])/np.diff(x)[:,None]
    gauss_indices=[3,1,6]
    energy=probes[:,gauss_indices]
    factor=np.diff(x)[:,None]*GAUSS3_WEIGHTS
    factors=(('dE',factor),('dE_over_E',factor*(1/energy)))
    keys=tuple(first)
    # The checked columns -- refined and deferred -- in one stacked array; a
    # material cut into thousands of segments has hundreds of constant
    # partials in each, which only need their shared table and quadrature.
    late=[mt for mt in keys if mt in deferred and mt not in column]
    for mt in late:y[mt]=np.asarray(deferred[mt](x),dtype=float)
    checked=list(column)+late
    samples=actual
    if late:
        extra=np.stack([np.asarray(deferred[mt](probes.ravel()),dtype=float).reshape(probes.shape) for mt in late],axis=-1)
        samples=np.concatenate([actual,extra],axis=-1)
    tables=np.stack([y[mt] for mt in checked],axis=-1)
    linear=chord(tables[:-1,None,:],tables[1:,None,:],actual_fractions[:,:,None])
    ratio=error_ratio(samples,linear,options)*thermalFactor(x[:-1])[:,None,None]
    if late:
        bad=np.any(~np.isfinite(ratio[:,:,len(column):])) or np.any(ratio[:,:,len(column):]>.5)
        if bad:return None
    index=_key_index(_shared_keys(keys))
    refinement=np.zeros(len(keys));verification=np.zeros(len(keys));integrals=[None]*len(keys)
    worst={}
    a_all=np.ascontiguousarray(np.moveaxis(samples[:,gauss_indices,:],-1,0))
    l_all=np.ascontiguousarray(np.moveaxis(linear[:,gauss_indices,:],-1,0))
    if roots is not None and roots[0] is not None and len(roots[0]):
        root_ratio,root_linear=_root_ratios(x,tables[:,:len(column)],roots,options)
    else:roots=root_ratio=root_linear=None
    limited=_field_limited_checks(x,tables[:,:len(column)],np.arange(len(x)-1),probes,samples,linear,ratio,
                                  roots,root_ratio,root_linear,options,list(column))
    for k,mt in enumerate(checked):
        r=ratio[:,:,k];i=index[mt]
        refinement[i]=float(np.max(r[:,:3]));verification[i]=float(np.max(r[:,3:]))
        # Where the verification maximum sits: (energy, sampled, tabulated).
        panel,probe=np.unravel_index(int(np.argmax(r[:,3:])),r[:,3:].shape);probe+=3
        worst[mt]=(float(probes[panel,probe]),float(samples[panel,probe,k]),float(linear[panel,probe,k]))
        if roots is not None and k<len(column):_fold_roots(roots,root_ratio,root_linear,k,i,verification,worst,mt)
        a,b=a_all[k],l_all[k]
        integrals[i]={name:{'reference_estimate':float(np.sum(f*a)),'linear_estimate':float(np.sum(f*b)),
                            'absolute_difference_estimate':float(np.sum(f*np.abs(a-b)))} for name,f in factors}
    by_value={}
    def constant(value):
        # Many modeled partials are identically zero on a resonance span.
        # Their table and quadrature are made, and reported, once per value.
        token=float(value).hex()
        if token not in by_value:
            table=np.full(len(x),value);table.setflags(write=False)
            quadrature={}
            for name,f in factors:
                estimate,difference=float(np.sum(f*value)),float(np.sum(f*0.))
                quadrature[name]=dict(reference_estimate=estimate,linear_estimate=estimate,
                                      absolute_difference_estimate=difference)
            by_value[token]=(table,quadrature)
        return by_value[token]
    out={}
    for i,mt in enumerate(keys):
        if mt in y:out[mt]=y[mt]
        else:out[mt],integrals[i]=constant(constants[mt])
    check=dict(iterations=iterations,evaluations=evaluations,
               refinement_maxima=ReactionColumns.of(keys,refinement),
               verification_maxima=ReactionColumns.of(keys,verification),
               verification_worst=worst,integrals=ReactionColumns.of(keys,tuple(integrals)))
    if limited:check['field_limited']=limited
    return x,out,check
