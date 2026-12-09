"""Native dilute URR physics, interpolation semantics and MF3 ownership."""
from copy import deepcopy
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gamma
from kika.nuclear_data.model import Axis,Axes,XYs1d,Regions1d
from kika.nuclear_data.model.enums import Interpolation
from kika.nuclear_data.model.resonances import (
    Resonances,UnresolvedRegion,TabulatedWidths,UnresolvedSpinGroup,
    UnresolvedChannel,RadiusPolicy,ScatteringRadius)
from kika.processing.resonances import (
    NeutronContext,prepare_resonances,tabulate_resonances,UnsupportedResonanceError)


def model(*,law=None,grid=None,shielding=False,nu=1.):
    group=UnresolvedSpinGroup(0,.5,levelSpacing=[100.],channels=[
        UnresolvedChannel('neutron',nu,constantWidth=.02),
        UnresolvedChannel('capture',0.,constantWidth=.1),
        UnresolvedChannel('fission',0.,constantWidth=.2),
        UnresolvedChannel('competitive',0.,constantWidth=.3)],
        crossSectionInterpolation=law)
    widths=TabulatedWidths([group],energyGrid=grid,scatteringRadius=6.,radiusUnit='fm',
        radiusPolicy=RadiusPolicy(channelMode='mass'),selfShieldingOnly=shielding)
    return Resonances(unresolved=UnresolvedRegion(100.,200.,tabulatedWidths=widths))


CONTEXT=NeutronContext(100.,0.)


@pytest.mark.parametrize('nu',[.75,1.,1.5,2.4])
def test_cross_sections_against_direct_gamma_average(nu):
    energy=140.;m=model(nu=nu);got=prepare_resonances(m,CONTEXT).evaluate(energy)
    neutron=.02*np.sqrt(energy)*nu;fixed=.6;shape=nu/2;theta=neutron/shape
    # Independent integral over physical neutron widths, not a Laplace transform.
    def density(x):return x**(shape-1)*np.exp(-x/theta)/(gamma(shape)*theta**shape)
    qng=quad(lambda x:x*.1/(x+fixed)*density(x),0,np.inf,epsabs=1e-13)[0]
    qnn=quad(lambda x:x*x/(x+fixed)*density(x),0,np.inf,epsabs=1e-13)[0]
    k2=CONTEXT.k_squared_per_ev*energy;phi=np.sqrt(k2)*6.
    factor=2*np.pi**2*.01/k2/100.
    expected_el=factor*(qnn-2*neutron*np.sin(phi)**2)+4*np.pi*.01/k2*np.sin(phi)**2
    assert got[2]==pytest.approx(expected_el,rel=3e-10)
    assert got[102]==pytest.approx(factor*qng,rel=3e-10)
    assert got[18]==pytest.approx(2*factor*qng,rel=3e-10)
    assert got[1]==got[2]+got[18]+got[102]
    assert set(got)=={1,2,18,102}  # GX affects widths, no extra competitive cross section.


@pytest.mark.parametrize('law',[Interpolation.linlin,Interpolation.loglog])
def test_a_declared_sigma_law_evaluates_the_parameters_between_nodes(law):
    from kika.algebra import evaluate
    m=model(law=law,grid=[100.,120.]);m.unresolved.domainMax=120.
    prepared=prepare_resonances(m,CONTEXT)
    physical_model=model();physical_model.unresolved.domainMax=120.
    physical=prepare_resonances(physical_model,CONTEXT)
    got=prepared.evaluate([105.,110.,115.]);expected=physical.evaluate([105.,110.,115.])
    for mt in got:np.testing.assert_allclose(got[mt],expected[mt],rtol=1e-14)
    endpoints=physical.evaluate([100.,120.])
    interpolated=evaluate([100.,120.],endpoints[102],2 if law==Interpolation.linlin else 5,[105.,110.,115.])
    assert np.max(abs(interpolated/got[102]-1))>1e-5


def test_a_sigma_grid_that_misses_the_parameters_by_one_percent_is_reported():
    grid=[100.,200.];middle=np.sqrt(100.*200.)
    with pytest.warns(RuntimeWarning,match='2.4.2'):
        notes=prepare_resonances(model(law=Interpolation.linlin,grid=grid),CONTEXT).preparation_notes
    exact=prepare_resonances(model(),CONTEXT).evaluate([100.,200.,middle])
    miss={mt:abs((v[0]+(v[1]-v[0])*(middle-100.)/100.)/v[2]-1) for mt,v in exact.items()}
    assert min(miss.values())>.01
    note=next(n for n in notes if '2.4.2' in n)
    assert f'worst {max(miss.values()):.2%}' in note and 'of 1 interval midpoints' in note
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dense=prepare_resonances(model(law=Interpolation.linlin,grid=list(np.linspace(100.,200.,11))),CONTEXT)
    assert not any('2.4.2' in n for n in dense.preparation_notes)


def test_wide_panel_seeds_take_reconr_standard_grid():
    # RECONR's rdf2u2: a panel wider than 1.26 takes its standard grid (egridu).
    from kika.processing.resonances.probability_tables import EGRIDU
    m=model(law=Interpolation.linlin,grid=[100.,10000.]);m.unresolved.domainMax=10000.
    prepared=prepare_resonances(m,CONTEXT);grid=np.array(prepared.regions[0].unresolved.grid)
    np.testing.assert_array_equal(grid,np.r_[100.,EGRIDU[(EGRIDU>=100.1)&(EGRIDU<10000.)],10000.])
    assert np.max(grid[1:]/grid[:-1])<=1.26
    physical=deepcopy(m);physical.unresolved.tabulatedWidths.spinGroups[0].crossSectionInterpolation=None
    expected=prepare_resonances(physical,CONTEXT).evaluate(grid)
    for mt,values in prepared.evaluate(grid).items():np.testing.assert_allclose(values,expected[mt],rtol=2e-14)


def test_self_shielding_only_never_reconstructs_again():
    m=model(shielding=True);w=m.unresolved.tabulatedWidths
    w.radiusPolicy=None;w.spinGroups[0].J=123.;w.spinGroups[0].channels=[]
    prepared=prepare_resonances(m,CONTEXT)
    for value in prepared.evaluate([100.,150.,200.]).values():np.testing.assert_array_equal(value,0.)
    assert any('LSSF=1' in note for note in prepared.preparation_notes)


def test_preparation_is_an_independent_snapshot_and_tabulation_verifies():
    m=model();prepared=prepare_resonances(m,CONTEXT);expected=prepared.evaluate([120.,180.])
    m.unresolved.tabulatedWidths.spinGroups[0].channels[0].constantWidth=50.
    for mt,values in prepared.evaluate([120.,180.]).items():np.testing.assert_array_equal(values,expected[mt])
    result=tabulate_resonances(prepared)
    assert max(result.verify_forms(result.forms).values())<=1


def test_parameter_function_owns_its_grid_and_interpolation():
    axes=Axes([Axis(1,'energy_in','eV'),Axis(0,'width','eV')])
    m=model();c=m.unresolved.tabulatedWidths.spinGroups[0].channels[1]
    c.averageFunction=XYs1d([100.,130.,200.],[.1,.3,.5],axes=axes,interpolation=Interpolation.loglog)
    c.constantWidth=99.  # Compatibility fields never override the canonical function.
    prepared=prepare_resonances(m,CONTEXT)
    np.testing.assert_allclose(prepared.regions[0].groups[0].averages[1].evaluate([130.,200.]),[.3,.5])
    assert 130. in prepared.regions[0].groups[0].averages[1].knots


@pytest.mark.parametrize('law',[Interpolation.linlin,Interpolation.loglog])
def test_tabulated_parameters_are_linlin_whatever_the_int(law):
    # ENDF case C: the INT of a J-state is the law of its cross sections, not of its parameters.
    m=model(law=law,grid=[100.,10000.]);m.unresolved.domainMax=10000.
    channels=m.unresolved.tabulatedWidths.spinGroups[0].channels
    channels[1].constantWidth=None;channels[1].widths=np.array([.1,.4])
    channels[3].constantWidth=None;channels[3].widths=np.array([0.,.2])
    prepared=prepare_resonances(m,CONTEXT);group=prepared.regions[0].groups[0]
    assert group.averages[1].evaluate([1000.])[0]==pytest.approx(.1+.3*900/9900,rel=1e-14)
    assert group.averages[3].evaluate([1000.])[0]==pytest.approx(.2*900/9900,rel=1e-14)
    assert any('interpolated lin-lin' in n for n in prepared.preparation_notes)==(law==Interpolation.loglog)


def test_a_competitive_width_rising_from_zero_opens_at_the_threshold():
    # Eu-156 B-VIII.1 in miniature: GX = 0 at 15 keV, 0.27 eV at 25 keV, MT51
    # from 22.7 keV. Closed below the threshold, lin-lin from it; a width the
    # evaluator states below the threshold, or a constant one, is kept.
    from kika.processing.resonances.unresolved import Average,opened_at
    f=Average(curves=(((1e4,1.5e4,2.5e4,3e4),(0.,0.,.27,.3),5),))
    g=opened_at(f,22746.2)
    np.testing.assert_allclose(g.evaluate([1.2e4,2e4,22746.2,2.4e4,2.5e4,2.8e4]),
        [0,0,0,.27*(2.4e4-22746.2)/(2.5e4-22746.2),.27,f.evaluate([2.8e4])[0]],rtol=1e-14,atol=0)
    assert opened_at(f,np.inf) is f and opened_at(Average(constant=.1),2e4).constant==.1
    stated=Average(curves=(((1e4,2.5e4),(.1,.27),2),))
    assert opened_at(stated,22746.2).evaluate([2e4])[0]==stated.evaluate([2e4])[0]


def test_reconstruction_opens_the_competitive_width_at_the_competing_threshold():
    from types import SimpleNamespace as NS
    from kika.processing.resonances.suite import _open_competition

    def tabulated(grid,gx):
        group=UnresolvedSpinGroup(0,.5,levelSpacing=[100.]*len(grid),channels=[
            UnresolvedChannel('neutron',1.,constantWidth=.02),
            UnresolvedChannel('capture',0.,constantWidth=.1),
            UnresolvedChannel('competitive',0.,widths=np.array(gx))])
        widths=TabulatedWidths([group],energyGrid=grid,scatteringRadius=6.,radiusUnit='fm',
            radiusPolicy=RadiusPolicy(channelMode='mass'))
        return prepare_resonances(Resonances(unresolved=UnresolvedRegion(100.,200.,tabulatedWidths=widths)),CONTEXT)
    mt51=NS(ENDF_MT=51,crossSection=NS(forms={'eval':XYs1d(xs=[1e-5,150.,300.],ys=[0.,0.,.5])}))
    suite=NS(reactions=[mt51],sums=[],fissionComponents=[])
    opened=_open_competition(tabulated([100.,140.,200.],[0.,0.,.3]),suite,'eval')
    e=np.array([145.,175.])
    closed,from_threshold=tabulated([100.,200.],[0.,0.]),tabulated([100.,150.,200.],[0.,0.,.3])
    assert opened.evaluate(e[:1])[102][0]==closed.evaluate(e[:1])[102][0]
    np.testing.assert_allclose(opened.evaluate(e[1:])[102],from_threshold.evaluate(e[1:])[102],rtol=1e-14)


def test_mf3_step_at_int_boundary_keeps_its_following_interval():
    from test_resonance_tabulation import AXES
    background=Regions1d([
        XYs1d([100.,150.,150.],[1.,1.,4.],axes=AXES),
        XYs1d([150.,200.],[4.,16.],axes=AXES,interpolation=Interpolation.loglog)],axes=AXES)
    prepared=prepare_resonances(model(shielding=True),CONTEXT)
    result=tabulate_resonances(prepared,backgrounds={102:background})
    probes=np.array([np.nextafter(150.,100.),150.,175.,200.])
    np.testing.assert_allclose(result.evaluate(probes)[102],background.evaluate(probes),rtol=1e-14)
    assert result.evaluate(probes)[102][0]==1.
    assert result.evaluate(probes)[102][1]==4.
    assert max(result.verify_forms(result.forms).values())<=1


@pytest.mark.parametrize('edit,match',[
    (lambda m:setattr(m.unresolved.tabulatedWidths,'radiusPolicy',None),'radius policy'),
    (lambda m:setattr(m.unresolved.tabulatedWidths.spinGroups[0],'levelSpacing',[-1.]),'spacings'),
    (lambda m:setattr(m.unresolved.tabulatedWidths.spinGroups[0].channels[0],'degreesOfFreedom',0.),'GN0'),
])
def test_ambiguous_or_invalid_inputs_reject_before_evaluation(edit,match):
    m=model();edit(m)
    with pytest.raises(ValueError,match=match):prepare_resonances(m,CONTEXT)


def test_an_effective_j_is_taken_with_its_statistical_factor():
    # B-VIII.1 Pu-243 and U-241: one L=0 group with J=I, no coupling of L and s. NJOY and
    # FUDGE take the stated J's g_J; here J=0 on I=0 halves g_J against J=1/2.
    reference=prepare_resonances(model(),CONTEXT)
    m=model();m.unresolved.tabulatedWidths.spinGroups[0].J=0.
    prepared=prepare_resonances(m,CONTEXT)
    assert any('J=0 is no coupling' in note for note in prepared.preparation_notes)
    e=140.
    assert prepared.evaluate(e)[102]==pytest.approx(reference.evaluate(e)[102]/2,rel=1e-13)


def test_a_repeated_node_with_one_value_is_one_node():
    # B-VIII.1 Th-229 states its URR grid's 10 eV twice, every column equal.
    grid=[100.,150.,200.]
    m=model(law=Interpolation.linlin,grid=grid)
    g=m.unresolved.tabulatedWidths.spinGroups[0];g.levelSpacing=[100.,110.,120.]
    reference=prepare_resonances(deepcopy(m),CONTEXT)
    m.unresolved.tabulatedWidths.energyGrid=[100.,150.,150.,200.];g.levelSpacing=[100.,110.,110.,120.]
    e=np.array([120.,150.,170.])
    np.testing.assert_array_equal(prepare_resonances(m,CONTEXT).evaluate(e)[102],reference.evaluate(e)[102])
    g.levelSpacing=[100.,110.,111.,120.]
    with pytest.raises(ValueError,match='grid'):prepare_resonances(m,CONTEXT)


@pytest.mark.parametrize('law',[Interpolation.linlin,Interpolation.loglog])
def test_a_table_short_of_the_region_edge_is_carried_by_its_outer_interval(law):
    # JENDL-5 Pr-141 tabulates to 100 keV a region declared to 160 keV: NJOY reads the outer
    # interval past its end; kika does the same, lin-lin whatever the INT, and says so.
    m=model(law=law,grid=[125.,150.])
    g=m.unresolved.tabulatedWidths.spinGroups[0];g.levelSpacing=[105.,110.]
    short=prepare_resonances(m,CONTEXT)
    assert sum('carries them there' in n for n in short.preparation_notes)==2
    lo,hi=short.regions[0].groups[0].spacing.evaluate(np.array([100.,200.]))
    np.testing.assert_allclose([lo,hi],[100.,120.],rtol=1e-14)
    m.unresolved.tabulatedWidths.energyGrid=[150.];g.levelSpacing=[110.]
    assert prepare_resonances(m,CONTEXT).regions[0].groups[0].spacing.constant==110.


def test_a_table_past_the_region_edges_seeds_inside_and_interpolates_over_all_its_nodes():
    # ENDF/B-VII.1 U-239 tabulates from 100 eV a region from 102.5 eV, and Zr-90 to 300 keV one to 100 keV.
    m=model(law=Interpolation.linlin,grid=[90.,150.,250.])
    g=m.unresolved.tabulatedWidths.spinGroups[0];g.levelSpacing=[100.,110.,130.]
    past=prepare_resonances(m,CONTEXT)
    assert sum('2 node(s) outside [100, 200] eV (90, 250 eV)' in n for n in past.preparation_notes)==1
    region=past.regions[0]
    seeds=region.unresolved.grid
    assert seeds[0]==100. and seeds[-1]==200. and 90. not in seeds and 250. not in seeds
    np.testing.assert_allclose(region.groups[0].spacing.evaluate(np.array([100.,200.])),
                               [100.+10.*10./60.,110.+20.*50./100.],rtol=1e-14)


def test_global_radius_is_never_a_urr_fallback():
    m=model();m.scatteringRadius=ScatteringRadius(constant=99.,unit='fm')
    prepared=prepare_resonances(m,CONTEXT)
    assert prepared.regions[0].groups[0].phase_radius.constant==6.
    m.unresolved.tabulatedWidths.scatteringRadius=None
    with pytest.raises(ValueError,match='radius'):prepare_resonances(m,CONTEXT)


def test_mixed_sigma_conventions_are_not_resolved_by_the_last_group():
    m=model(law=Interpolation.linlin,grid=[100.,200.]);w=m.unresolved.tabulatedWidths
    w.spinGroups[0].J=0.
    other=deepcopy(w.spinGroups[0]);other.J=1.;other.crossSectionInterpolation=Interpolation.loglog
    w.spinGroups.append(other)
    with pytest.raises(UnsupportedResonanceError,match='mixed URR sigma'):
        prepare_resonances(m,NeutronContext(100.,.5))


def test_zero_capture_and_no_non_neutron_width_has_exact_elastic_limit():
    m=model();g=m.unresolved.tabulatedWidths.spinGroups[0]
    g.channels=g.channels[:1]
    energy=np.array([100.,150.,200.]);got=prepare_resonances(m,CONTEXT).evaluate(energy)
    k2=CONTEXT.k_squared_per_ev*energy;phi=np.sqrt(k2)*6.;gn=.02*np.sqrt(energy)
    expected=2*np.pi**2*.01/k2/100.*gn*(1-2*np.sin(phi)**2)+4*np.pi*.01/k2*np.sin(phi)**2
    np.testing.assert_allclose(got[2],expected,rtol=1e-14)
    np.testing.assert_array_equal(got[102],0.);np.testing.assert_array_equal(got[18],0.)


def test_negative_values_are_retained_under_a_log_sigma_law_too():
    m=model();w=m.unresolved.tabulatedWidths;w.scatteringRadius=600.
    g=w.spinGroups[0];g.channels=g.channels[:1];g.levelSpacing=np.array([.001])
    plain=prepare_resonances(m,CONTEXT).evaluate(150.)[2];assert plain<0
    g.crossSectionInterpolation=Interpolation.loglog;w.energyGrid=np.array([100.,200.])
    assert prepare_resonances(m,CONTEXT).evaluate(150.)[2]==plain


def test_underflow_is_an_explicit_failure_instead_of_a_dropped_channel():
    m=model();g=m.unresolved.tabulatedWidths.spinGroups[0];g.L=64;g.J=64.5
    m.unresolved.domainMin,m.unresolved.domainMax=1e-8,2e-8
    prepared=prepare_resonances(m,CONTEXT)
    with pytest.raises(FloatingPointError,match='penetrability underflows'):prepared.evaluate(1e-8)


@pytest.mark.parametrize('sigma_law',[None,Interpolation.linlin])
def test_parameter_steps_retain_both_sides(sigma_law):
    axes=Axes([Axis(1,'energy_in','eV'),Axis(0,'width','eV')])
    m=model(law=sigma_law,grid=[100.,200.]);g=m.unresolved.tabulatedWidths.spinGroups[0]
    g.channels[1].averageFunction=Regions1d([
        XYs1d([100.,150.],[.1,.1],axes=axes),XYs1d([150.,200.],[.9,.9],axes=axes)],axes=axes)
    prepared=prepare_resonances(m,CONTEXT)
    energy=np.array([np.nextafter(150.,100.),150.]);values=prepared.evaluate(energy)
    assert values[102][1]>3*values[102][0]
    result=tabulate_resonances(prepared)
    assert isinstance(result.forms[102],Regions1d)
    assert max(result.verify_forms(result.forms).values())<=1


def test_case_b_reader_declares_sigma_law_and_kernel_evaluates_parameters():
    from kika.endf.classes.mf2.mf2mt151 import (
        MF2MT151,Isotope,EnergyRange,UnresolvedCaseB,URR_LValue_CaseB,URR_JState_CaseB)
    from kika.endf.model_adapter import decodeMF2MT151
    section=MF2MT151(number=151)
    section._za,section._awr,section._mat,section._nis=100100.,100.,1001,1
    parameters=UnresolvedCaseB(0.,.6,0,2,1,[100.,120.],[URR_LValue_CaseB(100.,0,[
        URR_JState_CaseB(d=100.,aj=.5,amun=1.,gn0=.02,gg=.1,muf=2,gf=[.1,.9])])])
    section._isotopes=[Isotope(100100.,1.,1,1,[EnergyRange(100.,120.,2,1,0,0,parameters)])]
    m,_,report=decodeMF2MT151(section);assert report.isClean
    g=m.unresolved.tabulatedWidths.spinGroups[0]
    assert g.crossSectionInterpolation==Interpolation.linlin
    v=prepare_resonances(m,CONTEXT).evaluate([100.,110.,120.])
    g.crossSectionInterpolation=None
    expected=prepare_resonances(m,CONTEXT).evaluate([100.,110.,120.])
    for mt in v:np.testing.assert_allclose(v[mt],expected[mt],rtol=1e-14)
    assert v[102][1]!=pytest.approx((v[102][0]+v[102][2])*.5,rel=1e-9)


def writable_urr_suite(shielding=False):
    from test_resonance_publication import writable_suite
    from test_resonance_suite import curve
    from kika.endf.model_adapter import decodeMF2MT151,encodeMF2MT151
    from kika.endf.classes.mf2.mf2mt151 import (
        EnergyRange,UnresolvedCaseC,URR_LValue_CaseC,URR_JState_CaseC,URR_EnergyPoint)
    from kika.nuclear_data.model.resonances import ResonanceReaction
    suite=writable_suite()
    section=encodeMF2MT151(suite.resonances,suite.resonances.provenance)
    points=[URR_EnergyPoint(e,100.,0.,.02,.1,0.) for e in (300.,700.)]
    parameters=UnresolvedCaseC(0.,.6,int(shielding),1,[URR_LValue_CaseC(56.,0,[
        URR_JState_CaseC(.5,2,0.,1.,0.,0.,points)])])
    isotope=section._isotopes[0];isotope.num_energy_ranges=2
    isotope.energy_ranges.append(EnergyRange(300.,700.,2,2,0,0,parameters))
    suite.resonances,provenance,report=decodeMF2MT151(section)
    suite.resonances.provenance=provenance;suite.report=report
    widths=suite.resonances.unresolved.tabulatedWidths
    widths.resonanceReactions=[ResonanceReaction('neutron',reactionMT=2,
        href="/reactionSuite/reactions/reaction[@label='elastic']"),
        ResonanceReaction('capture',reactionMT=102,href="/reactionSuite/reactions/reaction[@label='capture']")]
    for label,value in [('elastic',2.),('capture',1.)]:
        b=suite.reactions[label].crossSection['eval'].background
        b.unresolvedRegion=curve(300.,700.,0.);b.fastRegion=curve(700.,1000.,value)
    b=suite.sums[1].crossSection['eval'].background
    b.unresolvedRegion=curve(300.,700.,.5);b.fastRegion=curve(700.,1000.,3.5)
    return suite


@pytest.mark.parametrize('shielding',[False,True])
def test_rrr_urr_boundaries_and_native_publication(tmp_path,shielding):
    import kika
    from kika.processing.resonances import reconstruct_suite,attach_reconstruction,ReactionKey
    from kika.endf.writers.assemble import writeReconstructedEndfTape
    from kika.endf import read_endf
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.gnds.decode import readReactionSuite
    from kika.gnds.xpath import Document
    suite=writable_urr_suite(shielding);ctx=NeutronContext(56.,0.)
    result=reconstruct_suite(suite,ctx);attach_reconstruction(suite,result)
    e=np.array([np.nextafter(300.,10.),300.,500.,np.nextafter(700.,300.),700.])
    v=result.evaluate(e)[ReactionKey('reactions','elastic')]
    assert v[0]!=v[1];assert v[-1]==2.
    xml=tmp_path/'urr.xml';report=kika.write(suite,xml,resonance_extensions=True)
    assert report.isClean,vars(report)
    loaded,report=readReactionSuite(Document.parse(xml));assert report.isClean,vars(report)
    assert max(result.verify_suite(loaded).values())<=1.
    before=prepare_resonances(suite.resonances,ctx).evaluate([300.,500.,700.])
    after=prepare_resonances(loaded.resonances,ctx).evaluate([300.,500.,700.])
    for mt in before:np.testing.assert_allclose(after[mt],before[mt],rtol=3e-14,atol=1e-14)
    endf=tmp_path/'processed.endf';report=writeReconstructedEndfTape(suite,result,endf)
    assert report.isClean,vars(report)
    loaded,report=decodeReactionSuite(read_endf(str(endf)));assert report.isClean,vars(report)
    assert max(result.verify_suite(loaded,label='eval').values())<=1.


@pytest.mark.parametrize('shielding',[False,True])
def test_suite_assembly_retains_mf3_competition_and_lssf(shielding):
    from kika.nuclear_data.model import (ReactionSuite,Reaction,ReactionId,CrossSection,
        CrossSectionSum,Summands,Add,Evaluated,RangeQuantity,PhysicalQuantity,
        Background,ResonancesWithBackground)
    from kika.processing.resonances import reconstruct_suite,attach_reconstruction,ReactionKey
    from test_resonance_tabulation import AXES
    suite=ReactionSuite('URR','n','Fm100')
    suite.styles.add(Evaluated('eval',temperature=PhysicalQuantity(0.,'K'),
        projectileEnergyDomain=RangeQuantity(100.,200.,'eV')))
    suite.resonances=model(shielding=shielding)
    from kika.nuclear_data.model.resonances import ResonanceReaction
    widths=suite.resonances.unresolved.tabulatedWidths
    widths.spinGroups[0].channels[0].label='incident neutron'
    widths.resonanceReactions=[ResonanceReaction('incident neutron',
        href="/reactionSuite/reactions/reaction[@label='elastic']")]
    def curve(value):return XYs1d([100.,200.],[value,value],axes=AXES,label='eval')
    labels=[]
    for label,mt,value in [('elastic',2,1.),('capture',102,.2),('fission',18,.3),('extra',16,.4)]:
        labels.append(label)
        form=ResonancesWithBackground(Background(unresolvedRegion=curve(value)),
            resonanceRegionHref='/reactionSuite/resonances/unresolved',label='eval')
        suite.reactions.append(Reaction(ReactionId(label,ENDF_MT=mt),CrossSection({'eval':form})))
    suite.sums.append(CrossSectionSum(ReactionId('total',ENDF_MT=1),CrossSection({'eval':curve(1.9)}),
        summands=Summands([Add(f"/reactionSuite/reactions/reaction[@label='{label}']/crossSection") for label in labels])))
    result=reconstruct_suite(suite,CONTEXT)
    energy=np.array([100.,125.,150.,200.]);values=result.evaluate(energy)
    physics=prepare_resonances(model(shielding=shielding),CONTEXT).evaluate(energy)
    for label,mt,value in [('elastic',2,1.),('capture',102,.2),('fission',18,.3),('extra',16,.4)]:
        np.testing.assert_allclose(values[ReactionKey('reactions',label)],value+physics.get(mt,0.),rtol=1e-14)
    np.testing.assert_allclose(values[ReactionKey('sums','total')],1.9+physics[1],rtol=1e-14)
    attach_reconstruction(suite,result)
    assert suite.resonances.unresolved.tabulatedWidths.resonanceReactions[0].reactionMT is None
    assert max(result.verify_suite(suite).values())<=1
    for reaction in suite.reactions:assert reaction.crossSection['eval'].background.unresolvedRegion.ys[0] in (1.,.2,.3,.4)
