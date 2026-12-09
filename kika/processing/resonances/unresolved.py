"""Immutable dilute URR preparation and evaluation on the canonical model.

ENDF cross-section interpolation is kept separate from parameter functions: the
dilute cross sections are those of the parameters at every energy, and a declared
INT only seeds the tabulation with its nodes. Gaps wider than 1.26 take RECONR's
standard grid, adapted from ``rdf2u2`` (see ``NOTICE``), and ten logarithmic nodes
per decade where it leaves a gap above 3.
Competition affects the width denominator only; its cross section is in MF3.
"""
from dataclasses import dataclass,replace
from functools import cached_property
import numpy as np
from kika.algebra import evaluate,join_pieces,pairs_from_laws,split_at_discontinuities
from kika.algebra.evaluate import panel_value
from .breit_wigner import Group
from .radii import prepare_radius
from .channel_functions import neutral_channel_functions
from .fluctuations import width_products


@dataclass(frozen=True)
class Average:
    constant: float | None = None
    curves: tuple = ()

    @property
    def knots(self):return tuple(x for curve in self.curves for x in curve[0])

    @property
    def breaks(self):
        result=set()
        for i,(x,y,law) in enumerate(self.curves):
            if law==1:result.update(x[1:])
            if i and self.curves[i-1][1][-1]!=y[0]:result.add(x[0])
        return result

    @cached_property
    def table(self):return _joined(self.curves)

    def evaluate(self,energy):
        e=np.asarray(energy,dtype=float)
        if self.constant is not None:return np.full_like(e,self.constant)
        x,y,laws=self.table
        if not np.all((e>=x[0])&(e<=x[-1])):raise ValueError('URR parameter function does not cover the evaluation domain')
        return np.asarray(evaluate(x,y,laws,e),dtype=float).reshape(e.shape)


def _joined(curves):
    return join_pieces([(np.asarray(x,dtype=float),np.asarray(y,dtype=float),np.full(len(x)-1,law)) for x,y,law in curves])


def _runs(laws):
    return [0]+[end-1 for end,_ in pairs_from_laws(laws)]


def opened_at(f,threshold):
    """``f``, a competitive width, opening at the competing reaction's threshold.

    A width that is zero at a node and nonzero at the next one is a channel
    opening between them; interpolating from the zero node opens it there,
    below its threshold (ENDF/B-VIII.1 Eu-156: GX = 0 at 15 keV, 0.27 eV at
    25 keV, MT51 from 22.7 keV; lin-lin gave 0.13 eV at 20 keV and the capture
    13 % low there). That stretch is zero up to the threshold
    and lin-lin from there; a width the evaluator states below the threshold
    is kept.
    """
    if f.constant is not None or not np.isfinite(threshold):return f
    curves=[]
    for x,y,law in f.curves:
        x,y=list(x),list(y);i=next((i for i in range(len(x)-1) if x[i]<threshold<x[i+1] and y[i]==0<y[i+1]),None)
        if i is None:curves.append((tuple(x),tuple(y),law));continue
        if i:curves.append((tuple(x[:i+1]),tuple(y[:i+1]),law))
        curves.append(((x[i],threshold),(0.,0.),2));curves.append(((threshold,x[i+1]),(0.,y[i+1]),2))
        if i+1<len(x)-1:curves.append((tuple(x[i+1:]),tuple(y[i+1:]),law))
    return Average(curves=tuple(curves))


def with_competition_opened(region,threshold):
    """A prepared URR ``region`` with every spin group's competitive width passed through :func:`opened_at`."""
    if not np.isfinite(threshold) or not region.groups:return region
    return replace(region,groups=tuple(replace(g,averages=g.averages[:3]+(opened_at(g.averages[3],threshold),))
                                       for g in region.groups))


def _say(notes,message):
    if notes is not None and message not in notes:notes.append(message)


def _reach(x,y,laws,low,high,notes,check):
    """``(x, y, laws)`` reaching ``[low, high]``: a table short of a region edge is carried
    there by its outer interval and law, as NJOY's ``terp1`` does (reconr ``csunr2``, lin-lin as here; purr ``intr2``, unresr ``intr``); FUDGE
    refuses it. JENDL-5 Pr-141 tabulates to 100 keV a region declared to 160 keV."""
    x=list(x);y=list(y);laws=list(laws)
    if x[0]>low:
        value=float(panel_value(*np.atleast_1d(x[0],y[0],x[1],y[1],laws[0],low))[0])
        _say(notes,f'URR parameters start at {x[0]:g} eV in a region from {low:g} eV; '
                                          f"the first interval's law carries them there, as NJOY does")
        x.insert(0,low);y.insert(0,value);laws.insert(0,laws[0])
    if x[-1]<high:
        value=float(panel_value(*np.atleast_1d(x[-2],y[-2],x[-1],y[-1],laws[-1],high))[0])
        _say(notes,f'URR parameters end at {x[-1]:g} eV in a region to {high:g} eV; '
                                          f"the last interval's law carries them there, as NJOY does")
        x.append(high);y.append(value);laws.append(laws[-1])
    check(y)
    return np.asarray(x,dtype=float),np.asarray(y,dtype=float),laws


def average(function,values,grid,constant,low,high,*,positive=False,reduced=False,notes=None):
    from kika.nuclear_data.model import Constant1d,XYs1d,Regions1d
    from .prepare import UnsupportedResonanceError
    def check(v):
        a=np.asarray(v,dtype=float)
        if np.any(~np.isfinite(a)) or np.any(a<=0 if positive else a<0):
            raise ValueError('URR level spacings must be positive and mean widths nonnegative')
    if function is not None:
        allowed_units=('eV','eV**(1/2)','eV**0.5') if reduced else ('eV',)
        if function.domainUnit!='eV' or function.rangeUnit not in allowed_units:
            raise UnsupportedResonanceError('URR parameter functions require normalized eV energy and width/spacing units')
        if isinstance(function,Constant1d):
            if function.domainMin>low or function.domainMax<high:raise ValueError('URR constant domain does not cover region')
            constant=float(function.constant)
        else:
            curves=function.function1ds if isinstance(function,Regions1d) else [function]
            result=[];pieces=[]
            for curve in curves:
                if not isinstance(curve,XYs1d):raise UnsupportedResonanceError('URR averages require constant1d, XYs1d or regions1d')
                if curve.domainUnit!='eV' or curve.rangeUnit not in allowed_units:
                    raise ValueError('URR average energies and widths/spacings must have normalized units')
                x=np.asarray(curve.xs);y=np.asarray(curve.ys);law=curve.endfInterpolationCode
                check(y)
                if len(x)<2 or np.any(~np.isfinite(x)) or np.any(x<=0) or np.any(np.diff(x)<0):raise ValueError('invalid URR parameter grid')
                if law not in (1,2,3,4,5):raise UnsupportedResonanceError('unknown URR parameter interpolation')
                if law in (4,5) and np.any(y<=0):raise ValueError('URR logarithmic parameters must be positive')
                pieces.append((x,y,law))
            if any(a[0][-1]!=b[0][0] for a,b in zip(pieces[:-1],pieces[1:])):
                raise ValueError('URR parameter regions overlap or have gaps')
            for x,y,laws in split_at_discontinuities(*join_pieces(pieces)):
                cuts=_runs(laws)
                for a,b in zip(cuts[:-1],cuts[1:]):
                    result.append((tuple(x[a:b+1]),tuple(y[a:b+1]),int(laws[a])))
            if not result:raise ValueError('URR parameter grid does not cover region')
            if result[0][0][0]>low or result[-1][0][-1]<high:
                if len(result[0][0])<2 or len(result[-1][0])<2:raise ValueError('URR parameter grid does not cover region')
                first,last=result[0],result[-1]
                if first[0][0]>low:
                    fx,fy,_=_reach(first[0],first[1],[first[2]]*(len(first[0])-1),low,first[0][-1],notes,check)
                    result[0]=(tuple(fx),tuple(fy),first[2])
                    if len(result)==1:last=result[0]
                if last[0][-1]<high:
                    lx,ly,_=_reach(last[0],last[1],[last[2]]*(len(last[0])-1),last[0][0],high,notes,check)
                    result[-1]=(tuple(lx),tuple(ly),last[2])
            if any(a[0][-1]!=b[0][0] for a,b in zip(result[:-1],result[1:])):raise ValueError('URR parameter regions overlap or have gaps')
            return Average(curves=tuple(result))
    if constant is None:
        if values is None:raise ValueError('missing URR average')
        values=np.asarray(values,dtype=float)
        if values.ndim!=1 or not len(values):raise ValueError('invalid URR average values')
        if len(values)==1:constant=float(values[0])
        else:
            x=np.asarray(grid,dtype=float)
            if x.shape==values.shape and len(x)>1:
                # A node repeated with the same value is one node (B-VIII.1 Th-229 states
                # 10 eV twice, every column equal); a repeated energy with another value
                # is still refused below.
                repeated=np.r_[False,(np.diff(x)==0)&(np.diff(values)==0)]
                x,values=x[~repeated],values[~repeated]
            if x.ndim!=1 or x.shape!=values.shape or np.any(~np.isfinite(x)) or np.any(x<=0) or np.any(np.diff(x)<=0):raise ValueError('invalid URR average grid')
            if len(x)<2 and (x[0]>low or x[-1]<high):raise ValueError('URR parameter grid does not cover region')
            check(values)
            # ENDF's INT is the law of sigma; tabulated parameters go lin-lin, as in RECONR (csunr2).
            laws=np.full(len(x)-1,2)
            if x[0]>low or x[-1]<high:
                x,values,laws=_reach(x,values,laws,low,high,notes,check);laws=np.asarray(laws)
            cuts=_runs(laws)
            return Average(curves=tuple((tuple(x[a:b+1]),tuple(values[a:b+1]),int(laws[a]))
                                        for a,b in zip(cuts[:-1],cuts[1:])))
    check(constant)
    return Average(constant=float(constant))


@dataclass(frozen=True)
class UnresolvedGroup(Group):
    spin: float = 0.
    spacing: Average | None = None
    averages: tuple = ()
    degrees: tuple = ()
    reduced_neutron: bool = True


@dataclass(frozen=True)
class UnresolvedData:
    self_shielding_only: bool = False
    grid: tuple = ()
    stated_law: int | None = None
    quadrature: tuple = ()
    components: tuple = ()
    potential_curves: tuple = ()
    breaks: tuple = ()


def _physics(energy,groups,diagnostics=None,*,include_potential=True):
    e=np.asarray(energy,dtype=float);out={mt:np.zeros_like(e) for mt in (1,2,18,102)};potential=set()
    for group in groups:
        ctx=group.context;k2=ctx.k_squared_per_ev*e
        rho=np.sqrt(k2)*group.channel_radius.evaluate(e)
        p,_,_=neutral_channel_functions(group.l,rho)
        _,_,phi=neutral_channel_functions(group.l,np.sqrt(k2)*group.phase_radius.evaluate(e))
        spacing=group.spacing.evaluate(e)
        widths=np.stack([v.evaluate(e) for v in group.averages],axis=1)
        # ENDF GN0 is reduced, including the explicitly stated neutron nu.
        active=widths[:,0]>0
        if group.reduced_neutron and np.any(active&(p==0)):
            raise FloatingPointError('URR neutron penetrability underflows; no silent zero-width substitution')
        if group.reduced_neutron and np.any(active):
            widths[active,0]=np.exp(np.log(widths[active,0])+.5*np.log(e[active])
                +np.log(group.degrees[0])+np.log(p[active])-np.log(rho[active]))
        if np.any(active&((widths[:,0]==0)|~np.isfinite(widths[:,0]))):
            raise FloatingPointError('URR physical neutron width is outside floating-point range')
        products=np.stack([width_products(row,group.degrees,diagnostics=diagnostics) for row in widths])
        factor=2*np.pi**2*.01/k2*(2*group.spin+1)/(2*(2*ctx.target_spin+1))/spacing
        out[2]+=factor*(products[:,0]-2*widths[:,0]*np.sin(phi)**2)
        out[102]+=factor*products[:,1];out[18]+=factor*products[:,2]
        if include_potential and group.l not in potential:
            out[2]+=4*np.pi*.01/k2*(2*group.l+1)*np.sin(phi)**2;potential.add(group.l)
    if any(np.any(~np.isfinite(v)) for v in out.values()):raise FloatingPointError('nonfinite dilute URR cross section')
    out[1]=out[2]+out[18]+out[102]
    return out


def _potential(energy,groups):
    e=np.asarray(energy,dtype=float);result=np.zeros_like(e);seen=set()
    for group in groups:
        if group.l in seen:continue
        k2=group.context.k_squared_per_ev*e
        _,_,phi=neutral_channel_functions(group.l,np.sqrt(k2)*group.phase_radius.evaluate(e))
        result+=4*np.pi*.01/k2*(2*group.l+1)*np.sin(phi)**2;seen.add(group.l)
    return result


def _sigma_nodes(grid,low,high,reconr=True):
    """The tabulation's seeds, or for a per-group policy the nodes its law interpolates between.

    The parameters' nodes, and in every gap wider than WIDE (1.26) the standard grid
    EGRIDU, as RECONR does (``rdf2u2``: ``enex>wide*ener`` fills from ``egridu``
    past ``ener+ener/1000``). A gap the standard grid does not reach (below 10 eV,
    above 8.5 MeV) keeps ten points a decade once it is wider than a factor 3.

    ``reconr=False`` keeps that factor-3 rule alone, for the per-group and
    potential-scattering grids of kika's GNDS extension, which RECONR has not.
    """
    from .probability_tables import EGRIDU,WIDE
    grid=np.asarray(grid,dtype=float)
    if (grid.ndim!=1 or len(grid)<2 or not np.all(np.isfinite(grid))
            or grid[0]!=low or grid[-1]!=high or np.any(np.diff(grid)<=0)):
        raise ValueError(f'URR sigma grid must run in increasing order from {low:g} to {high:g} eV; '
                         f'got {len(grid)} node(s) from {grid[0] if len(grid) else float("nan"):g} '
                         f'to {grid[-1] if len(grid) else float("nan"):g} eV')
    nodes=set(grid)
    for a,b in zip(grid[:-1],grid[1:]):
        if not reconr:
            if b/a>3:nodes.update(np.geomspace(a,b,int(np.ceil(10*np.log10(b/a)))+1))
            continue
        if b<=WIDE*a:continue
        fill=EGRIDU[(EGRIDU>=a+a/1000)&(EGRIDU<b)]
        nodes.update(float(e) for e in fill)
        if b/a>3 and (not fill.size or fill[0]/a>3 or b/fill[-1]>3):
            nodes.update(np.geomspace(a,b,int(np.ceil(10*np.log10(b/a)))+1))
    return nodes


GRID_FRACTION=1.0e-2


def _grid_misses(grid,law,groups):
    """Per MT, the interval midpoints where sigma interpolated with INT misses the parameters' by > 1 % (ENDF-102 2.4.2)."""
    x=np.asarray(grid,dtype=float);mid=np.sqrt(x[:-1]*x[1:])
    nodes,exact=_physics(x,groups),_physics(mid,groups);out={}
    for mt in (1,2,18,102):
        ref=exact[mt];positive=ref>0
        if not positive.any():continue
        miss=np.where(positive,np.abs(evaluate(x,nodes[mt],law,mid)/np.where(positive,ref,1.)-1),0.)
        i=int(np.argmax(miss));out[mt]=(int(np.count_nonzero(miss>GRID_FRACTION)),float(miss[i]),float(mid[i]))
    return len(mid),out


def _sigma_curves(grid,breaks,law,low,high,calculate):
    curves=[]
    for a,b in zip(sorted({low,high}|breaks)[:-1],sorted({low,high}|breaks)[1:]):
        x=np.asarray(sorted({a,b}|{v for v in grid if a<v<b}));energies=x.copy()
        if b<high:energies[-1]=np.nextafter(b,a)
        y=np.asarray(calculate(energies))
        if law in (4,5) and np.any(y<=0) and not np.all(y==0):
            raise ValueError('logarithmic URR sigma law requires positive nonzero partials')
        curves.append((tuple(x),tuple(y),law))
    return tuple(curves)


def _curve_values(energies,curves):
    return np.asarray(evaluate(*_joined(curves),energies),dtype=float).reshape(np.shape(energies))


def _group_breaks(group):
    from .prepare import group_breaks
    cuts=set(group_breaks(group))
    for radius in (group.channel_radius,group.phase_radius):
        previous=1
        for nbt,code in radius.interpolation:
            if code==1:cuts.update(radius.energies[previous:nbt])
            previous=nbt
    return cuts


def prepare_unresolved(region,context,notes,*,check_grid=True):
    from .prepare import PreparedRegion,UnsupportedResonanceError
    from kika.nuclear_data.model.enums import INTERPOLATION_TO_ENDF_INT
    low,high=float(region.domainMin),float(region.domainMax);source=region.tabulatedWidths
    if not np.isfinite(low+high) or not 0<low<high or region.domainUnit!='eV':raise ValueError('invalid URR eV domain')
    if source is None:raise UnsupportedResonanceError('missing tabulated URR widths')
    if source.selfShieldingOnly:
        notes.append('URR LSSF=1: dilute cross sections already in MF3; no additional mean or probability tables')
        return PreparedRegion(low,high,'Unresolved',(),UnresolvedData(True))
    if source.radiusUnit not in (None,'fm'):raise ValueError('URR radii must be normalized to fm')
    stated_awri=None
    if source.PoPs is not None:
        particles=list(source.PoPs.particles.values())
        mass=particles[0].mass if len(particles)==1 else None
        if mass is not None:
            # ENDF states the URR's AWRI per l-block, and the region's PoPs holds it as a mass
            from .context import awri_from_mass
            stated_awri=awri_from_mass(mass.convertedTo('amu').value,context.neutron_mass_amu)
        if len(particles)==1 and particles[0].spin is not None:
            spin=particles[0].spin
            if spin.unit!='hbar':raise ValueError('URR target spin must be in hbar')
            if float(spin.value)!=context.target_spin:
                # ENDF states SPI per range and NJOY (rdf2un) and FUDGE take each range's own;
                # B-VIII.1 Sm-153 gives 5/2 in the resolved range and 3/2 here.
                notes.append(f"URR target spin {float(spin.value):g} differs from the material's "
                             f"{context.target_spin:g}; the range's own is used, as NJOY and FUDGE do")
                context=replace(context,target_spin=float(spin.value))
    policy=source.radiusPolicy
    if policy is None:raise UnsupportedResonanceError('URR radius policy is absent; declare radiusPolicy explicitly before calculating',category='missing-radius-policy')
    phase=prepare_radius(policy.phaseRadius if policy.phaseRadius is not None else source.scatteringRadius)
    groups=[];seen=set();laws=set();grids=[];policies=[];lcontexts={};linlin_tables=set()
    for sg in source.spinGroups:
        l,j=sg.L,float(sg.J)
        if not isinstance(l,(int,np.integer)) or not 0<=l<=64 or not np.isfinite(j) or j<0 or not float(2*j).is_integer():raise ValueError('invalid URR L/J')
        allowed=any(abs(l-s)<=j<=l+s and float(l+s-j).is_integer() for s in {abs(context.target_spin-.5),context.target_spin+.5})
        if not allowed:
            # One effective J per L (B-VIII.1 Pu-243 and U-241: L=0 with J=I). No coupling of
            # L and s gives it, but in the URR J enters only through g_J, and NJOY (unresr,
            # purr) and FUDGE take the stated J's g_J; so does kika, and says so.
            notes.append(f'URR L={l} J={j:g} is no coupling of L with I={context.target_spin:g}; '
                         f'taken as stated, g_J=(2J+1)/(2(2I+1)), as NJOY and FUDGE do')
        if (l,j) in seen:raise ValueError('duplicate URR L/J group')
        awri=sg.atomicWeightRatio if sg.atomicWeightRatio is not None else stated_awri
        seen.add((l,j));ctx=context if awri is None or awri==context.atomic_weight_ratio else replace(context,atomic_weight_ratio=awri)
        if l in lcontexts and lcontexts[l]!=ctx:raise UnsupportedResonanceError('URR groups of one L disagree on mass')
        lcontexts[l]=ctx
        channel=prepare_radius(ctx.mass_channel_radius_fm) if policy.channelMode=='mass' else phase if policy.channelMode=='phase' else prepare_radius(policy.channelRadius) if policy.channelMode=='constant' else None
        if channel is None:raise ValueError('unknown URR channel radius policy')
        for r in (phase,channel):r.evaluate([low,high])
        law=None if sg.crossSectionInterpolation is None else INTERPOLATION_TO_ENDF_INT.get(sg.crossSectionInterpolation)
        if sg.crossSectionInterpolation is not None and law is None or law not in (None,1,2,3,4,5):
            raise UnsupportedResonanceError('URR cross-section interpolation supports INT1-5')
        spacing=average(sg.levelSpacingFunction,sg.levelSpacing,sg.levelSpacingEnergies if sg.levelSpacingEnergies is not None else source.energyGrid,None,low,high,positive=True,notes=notes)
        by_label={}
        labels={'neutron':'neutron','elastic':'neutron','capture':'capture','fission':'fission','competitive':'competitive'}
        links={rr.label:rr.reactionMT for rr in source.resonanceReactions}
        mt_labels={2:'neutron',102:'capture',18:'fission',19:'fission'}
        for c in sg.channels:
            mt=links.get(c.label)
            name=labels.get(c.label,mt_labels.get(mt,'competitive' if mt is not None and mt>0 else None))
            if name is None:raise UnsupportedResonanceError(f'unidentified URR width channel {c.label!r}')
            if mt is not None and name!=mt_labels.get(mt,'competitive'):
                raise ValueError('URR width label/MT mismatch')
            if c.neutronWidthConvention not in ('reduced','physical') or (name!='neutron' and c.neutronWidthConvention!='reduced'):
                raise ValueError('URR physical neutron-width convention belongs only to the neutron channel')
            if name in by_label:raise ValueError('duplicate URR width channel')
            if not np.isfinite(c.degreesOfFreedom) or c.degreesOfFreedom<0:raise ValueError('URR degrees of freedom must be real and nonnegative')
            f=average(c.averageFunction,c.widths,c.energies if c.energies is not None else source.energyGrid,c.constantWidth,low,high,reduced=name=='neutron' and c.neutronWidthConvention=='reduced',notes=notes)
            by_label[name]=(f,float(c.degreesOfFreedom))
            if name=='neutron':reduced_neutron=c.neutronWidthConvention=='reduced'
        if 'neutron' not in by_label:raise ValueError('URR group needs a reduced neutron width')
        pairs=[by_label.get(name,(Average(0.),0.)) for name in ('neutron','capture','fission','competitive')]
        if reduced_neutron and pairs[0][1]==0 and any(v>0 for v in (pairs[0][0].constant,) if v is not None):
            raise UnsupportedResonanceError('nonzero reduced GN0 requires positive neutron nu; fixed physical widths are not reduced GN0')
        if reduced_neutron and pairs[0][1]==0 and any(v>0 for curve in pairs[0][0].curves for v in curve[1]):
            raise UnsupportedResonanceError('nonzero reduced GN0 requires positive neutron nu; fixed physical widths are not reduced GN0')
        groups.append(UnresolvedGroup(l,channel,phase,(),context=ctx,spin=j,spacing=spacing,averages=tuple(p[0] for p in pairs),degrees=tuple(p[1] for p in pairs),reduced_neutron=reduced_neutron))
        laws.add(law)
        if law not in (None,2) and sg.levelSpacingFunction is None:linlin_tables.add(law)
        if law is not None:
            grid=(sg.crossSectionEnergies if sg.crossSectionEnergies is not None else
                  sg.levelSpacingEnergies if sg.levelSpacingEnergies is not None else source.energyGrid)
            if grid is None:raise ValueError('URR cross-section interpolation requires a declared energy grid')
            grid=tuple(dict.fromkeys(map(float,grid)))   # a repeated node is one node (Th-229)
            # Seeds are EL, the nodes inside and EH, as NJOY's rdf2un adds EL and EH and rdf2u2 skips the
            # nodes outside (Pr-141 short of EH; ENDF/B-VII.1 U-239 and Zr-90 past EL and EH).
            outside=[e for e in grid if not low<=e<=high]
            if outside:
                _say(notes,f'URR parameter table has {len(outside)} node(s) outside [{low:g}, {high:g}] eV '
                           f'({", ".join(f"{e:g}" for e in outside)} eV): they interpolate the parameters '
                           'but seed no energy')
            grid=(low,)+tuple(e for e in grid if low<e<high)+(high,) if grid else grid
            grids.append(grid)
        elif sg.crossSectionEnergies is not None:raise ValueError('URR sigma grid requires an interpolation policy')
        policies.append((law,None if law is None else tuple(map(float,grid))))
    if not groups:raise ValueError('URR needs spin groups')
    if linlin_tables:
        notes.append(f'URR parameter tables interpolated lin-lin between nodes; INT={sorted(linlin_tables)} is the cross-section law')
    explicit=source.potentialScatteringInterpolation
    if explicit is not None:
        potential_law=None if explicit=='continuous' else INTERPOLATION_TO_ENDF_INT.get(explicit)
        if explicit!='continuous' and potential_law not in (1,2,3,4,5):
            raise UnsupportedResonanceError('URR potential interpolation supports continuous or INT1-5')
        nodes={low,high};breaks=set();diagnostics={};components=[]
        for group,(code,declared_grid) in zip(groups,policies):
            cuts={v for v in _group_breaks(group) if low<v<high};breaks.update(cuts)
            if code is None:components.append(());continue
            local_nodes=_sigma_nodes(declared_grid,low,high,reconr=False)|cuts;nodes.update(local_nodes)
            if code==1:breaks.update(v for v in local_nodes if low<v<high)
            sampled={}
            def calculate(e):
                key=tuple(e)
                if key not in sampled:sampled[key]=_physics(e,(group,),diagnostics,include_potential=False)
                return sampled[key]
            components.append(tuple(_sigma_curves(local_nodes,cuts,code,low,high,
                lambda e,mt=mt:calculate(e)[mt]) for mt in (2,18,102)))
        potential_curves=()
        if potential_law is not None:
            declared=source.potentialScatteringEnergies
            if declared is None:declared=source.energyGrid
            if declared is None:raise ValueError('URR potential interpolation requires an explicit grid')
            potential_cuts=set()
            for group in groups:
                radius=group.phase_radius;previous=1
                for nbt,code in radius.interpolation:
                    if code==1:potential_cuts.update(v for v in radius.energies[previous:nbt] if low<v<high)
                    previous=nbt
            local_nodes=_sigma_nodes(declared,low,high,reconr=False)|potential_cuts;nodes.update(local_nodes)
            potential_curves=_sigma_curves(local_nodes,potential_cuts,potential_law,low,high,lambda e:_potential(e,groups))
            breaks.update(potential_cuts)
            if potential_law==1:breaks.update(v for v in local_nodes if low<v<high)
        elif source.potentialScatteringEnergies is not None:
            raise ValueError('continuous URR potential does not use an interpolation grid')
        notes.append(f'URR per-group sigma policies; explicit potential policy {explicit}')
        data=UnresolvedData(grid=tuple(sorted(nodes)),quadrature=tuple(diagnostics.items()),
            components=tuple(components),potential_curves=potential_curves,breaks=tuple(sorted(breaks)))
        return PreparedRegion(low,high,'Unresolved',tuple(groups),data)
    if source.potentialScatteringEnergies is not None:raise ValueError('URR potential grid requires a policy')
    if len(laws)!=1 or grids and len(set(grids))!=1:raise UnsupportedResonanceError('mixed URR sigma laws or grids need an explicit aggregate interpolation convention')
    law=next(iter(laws));data=UnresolvedData()
    if law is not None:
        # ENDF-102 2.4.2: interpolating sigma misses the parameters by >1 % in most INT=2 evaluations.
        nodes=_sigma_nodes(grids[0],low,high)
        # An explicit function step retains both one-sided values.
        breaks=set()
        for group in groups:
            for value in (group.spacing,)+group.averages:breaks.update(value.breaks)
            for radius in (group.channel_radius,group.phase_radius):
                previous=1
                for nbt,int_code in radius.interpolation:
                    if int_code==1:breaks.update(radius.energies[previous:nbt])
                    previous=nbt
        breaks={x for x in breaks if low<x<high}
        nodes.update(breaks);grid=np.asarray(sorted(nodes))
        data=UnresolvedData(grid=tuple(grid),stated_law=law,breaks=tuple(sorted(breaks)))
        notes.append(f'URR sigma INT={law} not interpolated: the parameters are evaluated at every energy, '
                     f'seeded with {len(grid)} nodes')
        if check_grid:_report_grid_misses(grids[0],law,groups,notes)
    else:notes.append('URR evaluates physical energy dependence using each canonical parameter function')
    notes.append('URR dilute mean; real nu; fixed nu=0; competition only in total width')
    return PreparedRegion(low,high,'Unresolved',tuple(groups),data)


def _report_grid_misses(grid,law,groups,notes):
    intervals,rows=_grid_misses(grid,law,groups)
    missed={mt:row for mt,row in rows.items() if row[0]}
    if not missed:return
    mt,(count,worst,at)=max(missed.items(),key=lambda item:item[1][1])
    message=(f'URR grid misses ENDF-102 2.4.2: sigma with INT={law} between the evaluated nodes is off the '
             f'parameters by more than {GRID_FRACTION:.0%} at '
             + ', '.join(f'{n} (MT{m})' for m,(n,_,_) in sorted(missed.items()))
             + f' of {intervals} interval midpoints, worst {worst:.2%} (MT{mt} at {at:.6g} eV); '
             'kika evaluates the parameters at every energy')
    notes.append(message)
    import warnings
    warnings.warn(message,RuntimeWarning,stacklevel=3)


def evaluate_unresolved(energies,region,diagnostics=None):
    data=region.unresolved
    if diagnostics is not None:
        for key,value in data.quadrature:
            diagnostics[key]=max(diagnostics.get(key,0),value)
    if data.self_shielding_only:return {mt:np.zeros_like(energies) for mt in (1,2,18,102)}
    if data.components:
        out={mt:np.zeros_like(energies) for mt in (2,18,102)}
        for group,curves in zip(region.groups,data.components):
            values=(_physics(energies,(group,),diagnostics,include_potential=False) if not curves
                    else {mt:_curve_values(energies,c) for mt,c in zip((2,18,102),curves)})
            for mt in out:out[mt]+=values[mt]
        out[2]+=(_curve_values(energies,data.potential_curves) if data.potential_curves
                 else _potential(energies,region.groups))
        out[1]=out[2]+out[18]+out[102];return out
    return _physics(energies,region.groups,diagnostics)


def normalize_unresolved_links(suite,resonances,source_style):
    """Resolve canonical local reaction identities on a copy, never from a format."""
    from copy import deepcopy
    from .suite import _entries,_target
    if resonances is None or resonances.unresolved is None:return resonances
    source=resonances.unresolved.tabulatedWidths
    if source is None or source.selfShieldingOnly or not source.resonanceReactions:return resonances
    result=deepcopy(resonances);entries=_entries(suite)
    for rr in result.unresolved.tabulatedWidths.resonanceReactions:
        if rr.href is None:
            if rr.reactionMT is None:raise ValueError('URR reaction requires an MT or a local reaction link')
            continue
        href=rr.href.rstrip('/')
        if not href.endswith('/crossSection'):href+='/crossSection'
        key,_=_target(href,'/reactionSuite/resonances/unresolved/tabulatedWidths',entries,source_style)
        mt=entries[key].ENDF_MT
        if mt is None:raise ValueError('URR linked reaction requires an explicit reaction MT')
        if rr.reactionMT is not None and rr.reactionMT!=mt:raise ValueError('URR reaction MT/link mismatch')
        rr.reactionMT=mt
    return result
