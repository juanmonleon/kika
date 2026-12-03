"""Checks on independent probes, assembly ownership and lossy serialization."""
from copy import deepcopy
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from kika.nuclear_data.model import Axis,Axes,XYs1d,Regions1d,ConversionReport,Background,ResonancesWithBackground
from kika.nuclear_data.model.resonances import CompetitiveChannel,Resonance
from kika.processing.resonances import (NeutronContext,prepare_resonances,tabulate_resonances,
    ReconstructionOptions,ReconstructionConvergenceError,UnsupportedResonanceError)
from test_resonance_foundations import model


AXES=Axes([Axis(1,'energy_in','eV'),Axis(0,'crossSection','b')])


def prepared(m=None):
    m=model() if m is None else m
    for r in m.resolved:r.domainMin,r.domainMax=10.,300.
    return prepare_resonances(m,NeutronContext(56.,0.))


def constant(value):return XYs1d([10.,300.],[value,value],axes=AXES)


@pytest.mark.parametrize('dtype',[np.float64,np.float32,np.int64])
def test_error_ratio_reuses_only_owned_float64_arrays(dtype):
    from kika.processing.resonances.grid import error_ratio
    a=np.array([-3,0,5],dtype=dtype);b=np.array([2,0,-4],dtype=dtype)
    a.flags.writeable=b.flags.writeable=False
    options=ReconstructionOptions()
    expected=np.abs(a-b)/(options.atol+options.rtol*np.maximum(np.abs(a),np.abs(b)))
    np.testing.assert_array_equal(error_ratio(a,b,options),expected)
    assert error_ratio(3.,2.,options)==1./(options.atol+options.rtol*3.)


def test_report_quadrature_columns_are_the_gauss3_fractions():
    from kika.algebra import GAUSS3_FRACTIONS
    from kika.processing.resonances.grid import REFINEMENT_FRACTIONS, VERIFICATION_FRACTIONS
    np.testing.assert_array_equal(np.r_[REFINEMENT_FRACTIONS,VERIFICATION_FRACTIONS][[3,1,6]],GAUSS3_FRACTIONS)


def test_error_ratio_preserves_extended_scalar_promotion():
    from kika.processing.resonances.grid import error_ratio
    options=ReconstructionOptions(rtol=np.longdouble('0.001'),atol=np.longdouble('1e-8'))
    a=np.array([1.,-3.]);b=np.array([2.,-2.])
    expected=np.abs(a-b)/(options.atol+options.rtol*np.maximum(np.abs(a),np.abs(b)))
    actual=error_ratio(a,b,options)
    assert actual.dtype==expected.dtype
    np.testing.assert_array_equal(actual,expected)


def test_deferred_source_columns_keep_all_panel_checks_and_exact_values():
    from kika.processing.resonances.grid import linearize
    options=ReconstructionOptions()
    def evaluate(q):return {2:q*q,16:np.interp(q,[1.,1.5,2.],[4.,1.,3.])}
    x,y,check=linearize(evaluate,[1.,1.5,2.],options,options.max_points,
        deferred={16:lambda q:evaluate(q)[16]})
    bx,by,bc=linearize(evaluate,[1.,1.5,2.],options,options.max_points)
    np.testing.assert_array_equal(x,bx)
    for mt in y:np.testing.assert_array_equal(y[mt],by[mt])
    assert check==bc


def test_curved_deferred_column_retries_full_refinement():
    from kika.processing.resonances.grid import linearize
    options=ReconstructionOptions()
    calls=[]
    def evaluate(q):
        calls.append(len(q))
        return {2:q,16:q*q}
    x,y,check=linearize(evaluate,[1.,2.],options,options.max_points,
        deferred={16:lambda q:q*q})
    assert len(x)>2
    bx,by,bc=linearize(evaluate,[1.,2.],options,options.max_points)
    np.testing.assert_array_equal(x,bx)
    for mt in y:np.testing.assert_array_equal(y[mt],by[mt])
    assert check['evaluations']>bc['evaluations']
    for key in ('refinement_maxima','verification_maxima','integrals'):
        assert check[key]==bc[key]


def assert_budget(result,points):
    for mt,value in result.evaluate(points).items():
        actual=result.forms[mt].evaluate(points)
        ratio=abs(actual-value)/(result.options.atol+result.options.rtol*np.maximum(abs(actual),abs(value)))
        assert np.max(ratio)<=1


def test_common_grid_final_background_and_independent_probes():
    p=prepared()
    bg={2:constant(1.),102:constant(.4),16:constant(.6)}
    result=tabulate_resonances(p,backgrounds=bg,sums={1:(2,18,102,16)})
    grid=result.forms[2].xs
    # Physics uses a common master grid; exact constant outputs need only ends.
    assert np.array_equal(result._grids[0],grid)
    assert len(result.forms[16].xs)==2
    assert all(set(f.xs)<=set(grid) for f in result.forms.values())
    probes=np.unique(np.r_[np.geomspace(10.,300.,1701),np.linspace(99.,101.,1013)])
    assert_budget(result,probes)
    values=result.evaluate(probes)
    np.testing.assert_allclose(values[1],sum(values[mt] for mt in (2,18,102,16)))
    np.testing.assert_allclose(values[2],p.evaluate(probes)[2]+1.)
    assert result.report['global_error_bound'] is False
    assert max(result.verify_forms(result.forms).values())<=1


def test_narrow_peak_is_seeded_without_absolute_energy_spacing_floor():
    m=model(levels=[Resonance(100.,.5,1e-9,4e-10,6e-10,0.)])
    result=tabulate_resonances(prepared(m),options=ReconstructionOptions(rtol=.01,atol=1e-6))
    assert np.min(np.diff(result.forms[102].xs))<1e-9
    assert_budget(result,100.+np.linspace(-2e-9,2e-9,401))


@pytest.mark.parametrize('law', ['flat','lin-lin','lin-log','log-lin','log-log'])
def test_background_laws_and_snapshots(law):
    bg=XYs1d([10.,300.],[1.,4.],interpolation=law,axes=AXES)
    m=model(levels=[])
    result=tabulate_resonances(prepared(m),backgrounds={16:bg})
    e=np.array([20.,50.,100.,200.])
    expected=bg.evaluate(e)
    np.testing.assert_allclose(result.evaluate(e)[16],expected)
    bg.ys[:]=99.
    np.testing.assert_allclose(result.evaluate(e)[16],expected)


def test_final_cancellation_budget_and_negative_values_are_retained():
    p=prepared()
    knots=np.r_[10.,np.linspace(99.,101.,31),300.]
    bg=XYs1d(knots,-p.evaluate(knots)[102],axes=AXES)
    result=tabulate_resonances(p,backgrounds={102:bg},options=ReconstructionOptions(rtol=.02,atol=1e-3))
    assert_budget(result,np.linspace(99.,101.,1127))
    assert result.report['minima'][102]<0


def test_competitive_mf3_ownership_prevents_double_counting():
    m=model()
    group=m.resolved[0].formalism.resonanceParameters.spinGroups[0]
    group.resonances[0].totalWidth=.7
    group.competitiveChannel=CompetitiveChannel(-20.,L=0,inEvaluatedBackground=True)
    p=prepared(m)
    bg={51:constant(.6),2:constant(.1),102:constant(.2)}
    result=tabulate_resonances(p,backgrounds=bg,sums={1:(2,18,102,51),4:(51,)})
    e=np.array([20.,25.,100.,200.])
    values=result.evaluate(e)
    np.testing.assert_allclose(values[51],.6,rtol=0,atol=1e-12)
    np.testing.assert_allclose(values[1],p.evaluate(e)[1]-p.evaluate(e)[51]+.9)
    np.testing.assert_allclose(values[4],values[51])
    with pytest.raises(ValueError,match='ownership'):
        tabulate_resonances(p)


def test_lrx_without_exit_l_needs_a_width_beyond_rounding():
    # JEFF-4.0 Ni-59: LRX=1, QX=-1e-9, GT-GN-GG-GF <= 3.3e-7 GT. ENDF gives no exit L; with no
    # competitive width there is nothing to use it for, and the levels are the LRX=0 ones.
    m=model()
    group=m.resolved[0].formalism.resonanceParameters.spinGroups[0]
    reference=prepared(deepcopy(m))
    for r in group.resonances:
        r.totalWidth=(r.neutronWidth+r.captureWidth+r.fissionWidth)*(1+3e-7)
    group.competitiveChannel=CompetitiveChannel(-1e-9,inEvaluatedBackground=True)
    p=prepared(m)
    e=np.array([20.,100.,200.])
    assert 51 not in p.evaluate(e)
    np.testing.assert_allclose(p.evaluate(e)[1],reference.evaluate(e)[1],rtol=1e-14)
    assert any('LRX=1' in note for note in p.preparation_notes)
    group.resonances[0].totalWidth*=1.01
    assert any('exit L not stated' in note for note in prepared(m).preparation_notes)


@pytest.mark.parametrize('graph,message',[
    ({1:(4,),4:(1,)},'cycle'),
    ({1:(2,2)},'duplicate'),
    ({1:(999,)},'missing'),
    ({1:(4,102),4:(102,)},'double counts')])
def test_invalid_sum_graphs_reject_before_result(graph,message):
    with pytest.raises(ValueError,match=message):tabulate_resonances(prepared(),sums=graph)


@pytest.mark.parametrize('options,message',[
    (ReconstructionOptions(max_points=20),'max_points'),
    (ReconstructionOptions(rtol=1e-9,max_iterations=1),'max_iterations')])
def test_exhausted_limits_do_not_return_partial_results(options,message):
    with pytest.raises(ReconstructionConvergenceError,match=message):
        tabulate_resonances(prepared(),options=options)


def test_unsupported_or_missing_background_semantics_rejected():
    with pytest.raises(ValueError,match='cover'):
        tabulate_resonances(prepared(),backgrounds={2:XYs1d([20.,300.],[0.,0.],axes=AXES)})
    with pytest.raises(UnsupportedResonanceError,match='axes'):
        tabulate_resonances(prepared(),backgrounds={2:XYs1d([10.,300.],[0.,0.])})
    with pytest.raises(ValueError,match='rebuilt sum'):
        tabulate_resonances(prepared(),backgrounds={1:constant(0.)},sums={1:(2,18,102)})
    with pytest.raises(UnsupportedResonanceError,match='resolve'):
        tabulate_resonances(prepared(),backgrounds={2:ResonancesWithBackground(
            Background(resolvedRegion=constant(0.)),resonanceRegionHref='external.xml#/resonances')})
    with pytest.raises(TypeError,match='ReconstructionOptions'):
        tabulate_resonances(prepared(),options=0)


def test_background_wrapper_and_histogram_jump_keep_one_sided_values():
    bg=XYs1d([10.,80.,300.],[1.,4.,4.],interpolation='flat',axes=AXES)
    wrapper=ResonancesWithBackground(Background(resolvedRegion=bg))
    result=tabulate_resonances(prepared(),backgrounds={16:wrapper})
    form=result.forms[16]
    assert isinstance(form,Regions1d)
    np.testing.assert_allclose(form.evaluate([np.nextafter(80.,10.),80.,np.nextafter(80.,300.)]),[1.,4.,4.])
    x,y,_=form.toEndfRegions()
    assert list(y[x==80.])==[1.,4.]
    assert max(result.verify_forms(result.forms).values())<=1


def test_endf_duplicate_abscissae_preserve_both_background_limits():
    bg=XYs1d([10.,80.,80.,300.],[1.,1.,4.,4.],axes=AXES)
    result=tabulate_resonances(prepared(),backgrounds={16:bg})
    points=np.array([np.nextafter(80.,10.),80.,np.nextafter(80.,300.)])
    np.testing.assert_allclose(result.evaluate(points)[16],[1.,4.,4.])
    np.testing.assert_allclose(result.forms[16].evaluate(points),[1.,4.,4.])


def test_adjacent_resonance_regions_keep_jump_and_right_ownership():
    m=model()
    first=m.resolved[0]
    first.domainMin,first.domainMax=10.,150.
    second=deepcopy(first)
    second.domainMin,second.domainMax=150.,300.
    second.formalism.scatteringRadius=7.
    m.resolved.append(second)
    p=prepare_resonances(m,NeutronContext(56.,0.))
    result=tabulate_resonances(p)
    e=np.array([np.nextafter(150.,10.),150.,np.nextafter(150.,300.)])
    for mt,v in p.evaluate(e).items():
        np.testing.assert_allclose(result.evaluate(e)[mt],v,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(result.forms[mt].evaluate(e),v,rtol=1e-3,atol=1e-8)


def test_gap_never_becomes_an_interpolation_panel():
    m=model()
    m.resolved[0].domainMin,m.resolved[0].domainMax=10.,140.
    second=deepcopy(m.resolved[0])
    second.domainMin,second.domainMax=160.,300.
    m.resolved.append(second)
    result=tabulate_resonances(prepare_resonances(m,NeutronContext(56.,0.)))
    with pytest.raises(ValueError,match='gaps'):result.evaluate(150.)
    with pytest.raises(ValueError,match='gap'):result.forms[2].toEndfRegions()
    with pytest.raises(ValueError,match='gaps'):result.forms[2].evaluate(150.,outOfRange='raise')


def test_gnds_write_reload_and_serialization_failure():
    from kika.gnds.encode import _function
    from kika.gnds.primitives import readAxes,readForm
    result=tabulate_resonances(prepared())
    reloaded={}
    for mt,form in result.forms.items():
        root=ET.Element('crossSection')
        report=ConversionReport()
        node=_function(root,form,report,'R3-test')
        assert report.isClean
        node=ET.fromstring(ET.tostring(node))
        reloaded[mt]=readForm(node,readAxes(node,None))
    assert max(result.verify_forms(reloaded).values())<=1
    corrupted=deepcopy(reloaded)
    corrupted[102].ys*=1.1
    with pytest.raises(ReconstructionConvergenceError,match='budget'):result.verify_forms(corrupted)
    changed_law=deepcopy(reloaded)
    changed_law[102].interpolation=type(changed_law[102].interpolation).loglog
    with pytest.raises(ReconstructionConvergenceError,match='interpolation law'):result.verify_forms(changed_law)


def test_endf_actual_decimal_write_and_parse_are_within_budget():
    from kika.endf.classes.mf3.mf3mt import MF3MT
    from kika.endf.model_adapter import decodeMF3MT,encodeMF3MT
    from kika.endf.parsers.parse_mf3 import parse_mf3_mt
    result=tabulate_resonances(prepared())
    reloaded={}
    for mt,form in result.forms.items():
        source=MF3MT(number=mt,_za=26056.,_awr=56.,_mat=2631,_qm=0.,_qi=0.,_lr=0,
                      _energies=[10.,300.],_cross_sections=[0.,0.],_interpolation=[(2,2)],_nr=1,_np=2)
        reaction,_=decodeMF3MT(source)
        reaction.crossSection['recon']=form
        output,report=encodeMF3MT(reaction,label='recon')
        assert report.isClean
        decoded,_=decodeMF3MT(parse_mf3_mt(str(output).splitlines(),mt))
        reloaded[mt]=decoded.crossSection['eval']
    assert max(result.verify_forms(reloaded).values())<=1


def test_endf_rounding_can_destroy_a_narrow_peak_and_is_rejected():
    from kika.endf.classes.mf3.mf3mt import MF3MT
    from kika.endf.model_adapter import decodeMF3MT
    from kika.endf.parsers.parse_mf3 import parse_mf3_mt
    m=model(levels=[Resonance(100.,.5,1e-9,4e-10,6e-10,0.)])
    result=tabulate_resonances(prepared(m),options=ReconstructionOptions(rtol=.01,atol=1e-6))
    reloaded={}
    for mt,form in result.forms.items():
        source=MF3MT(number=mt,_za=26056.,_awr=56.,_mat=2631,_qm=0.,_qi=0.,_lr=0,
                      _energies=form.xs.tolist(),_cross_sections=form.ys.tolist(),
                      _interpolation=[(len(form.xs),2)],_nr=1,_np=len(form.xs))
        decoded,_=decodeMF3MT(parse_mf3_mt(str(source).splitlines(),mt))
        reloaded[mt]=decoded.crossSection['eval']
    with pytest.raises(ReconstructionConvergenceError,match='budget'):result.verify_forms(reloaded)


def test_tabulated_integral_against_independent_adaptive_quadrature():
    from scipy.integrate import quad
    result=tabulate_resonances(prepared(),backgrounds={16:constant(.6)})
    estimate=result.report['regions'][0]['integrals'][16]
    assert estimate['dE']['reference_estimate']==pytest.approx(.6*290.,rel=1e-13)
    assert estimate['dE_over_E']['reference_estimate']==pytest.approx(.6*np.log(30.),rel=1e-10)
    # Adaptive quadrature locations are independent of the tabulator's probes.
    integral=quad(lambda e:float(result.evaluate(e)[102]),10.,300.,
                  points=[99.,99.9,100.,100.1,101.],epsabs=1e-6,epsrel=1e-9)[0]
    table=result.forms[102].integrate()
    assert abs(integral-table)<=result.options.rtol*abs(integral)+result.options.atol*290.


def test_a_gt_without_competition_that_disagrees_is_reported_and_the_partials_used():
    # Na-23, Ar-36, Ar-38 and Mo-95 of ENDF/B-VIII.1 state GT != GN+GG+GF with LRX=0;
    # RECONR and FUDGE take the line shape from the partial widths, and kika refused.
    reference=prepared()
    m=model()
    group=m.resolved[0].formalism.resonanceParameters.spinGroups[0]
    r=group.resonances[0]
    r.totalWidth=2*(r.neutronWidth+r.captureWidth+r.fissionWidth)
    p=prepared(m)
    e=np.array([20.,50.,100.,200.])
    a,b=reference.evaluate(e),p.evaluate(e)
    for k in a:np.testing.assert_array_equal(a[k],b[k])
    assert any('LRX=0' in note and 'partial widths are used' in note for note in p.preparation_notes)


def test_the_2200_m_per_s_energy_is_a_node_wherever_the_domain_holds_it():
    m=model()
    for r in m.resolved:r.domainMin,r.domainMax=1e-5,300.
    result=tabulate_resonances(prepare_resonances(m,NeutronContext(56.,0.)))
    for form in result.forms.values():
        children=form.function1ds if isinstance(form,Regions1d) else [form]
        xs=np.concatenate([c.xs for c in children]);ys=np.concatenate([c.ys for c in children])
        assert .0253 in xs or np.all(ys==ys[0])
