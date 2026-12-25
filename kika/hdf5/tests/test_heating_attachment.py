"""Energy bookkeeping across exclusive fission channels and output temperatures."""
import pickle
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from kika.nuclear_data import model as m
from kika.processing import heating as H
from kika.hdf5.processing import RECON_LABEL,_attachHeating,_moveTo,processSuite
from kika.hdf5.names import heatedLabel

TAPE=Path(__file__).resolve().parents[2]/'endf/tests/data/micro_fe56_structural.endf'


def polynomial(value):
    return m.Polynomial1d(coefficients=np.array([value]),domainMin_=0.,domainMax_=1e8)


def test_attachment_uses_exclusive_fission_cross_sections_once_at_each_temperature(monkeypatch):
    # EFR in MT301 and EFR + EGP in MT901; EB (7) and EGD (13) in neither.
    grid=np.array([1.,2.]); temperatures=[293.6,600.]
    labels=['293K','600K']; grids={name:grid for name in labels}
    def rx(mt,value):
        cs=m.CrossSection()
        for name in labels:
            label=heatedLabel(name)
            cs[label]=m.XYs1d(xs=grid,ys=np.full(2,value),label=label)
        return m.Reaction(id=m.ReactionId(label=str(mt),ENDF_MT=mt),crossSection=cs,
                          outputChannel=m.OutputChannel(Q=m.Q(value=0.)))
    # Total fission is a sum; its exclusive channels are the only channels
    # that may contribute to heating and damage.
    elastic=rx(2,2.); first=rx(19,3.); second=rx(20,5.); total=rx(18,8.)
    release=m.FissionEnergyRelease(label='MonteCarlo',promptProductKE=polynomial(100.),
        delayedBetaEnergy=polynomial(7.),promptGammaEnergy=polynomial(11.),delayedGammaEnergy=polynomial(13.))
    total.outputChannel.fissionFragmentData=m.FissionFragmentData(fissionEnergyReleases=[release])
    out=NS(reactions=[elastic],fissionComponents=[first,second],sums=[total],productions=[])
    work=NS(reactions=[elastic],sums=[],fissionComponents=[])
    rest=(np.array([1e-5,3.]),np.array([9.,8.]))
    elastic.crossSection[RECON_LABEL]=m.XYs1d(xs=rest[0],ys=rest[1],label=RECON_LABEL)
    seen=[]
    def calculation(suite,E,sigma,**kwargs):
        n=len(E)
        assert np.array_equal(sigma[19],np.full(n,3.))
        assert np.array_equal(sigma[20],np.full(n,5.))
        assert kwargs['qa']=={2:1.}
        assert all(np.array_equal(a,b) for a,b in zip(kwargs['elastic'],rest)) and kwargs['thnmax']==2.
        seen.append(kwargs['temperature'])
        return H.HeatingResult(E,np.full(n,4.),np.full(n,4.),np.full(n,38.),
            fissionKerma=np.full(n,800.),fissionKermaLocal=np.full(n,888.),
            perReaction={2:(np.full(n,2.),np.full(n,2.),np.full(n,3.)),
                         19:(np.zeros(n),np.zeros(n),np.full(n,4.)),
                         20:(np.zeros(n),np.zeros(n),np.full(n,4.))})
    monkeypatch.setattr(H,'heatingOf',calculation)
    _attachHeating(out,work,temperatures,dict.fromkeys(labels,0.),grids,['kerma','damage'],
        235.,92,235,None,m.ConversionReport(),heatingPartials=[302,318,442,445,901],qa={2:1.},thnmax=2.)
    assert list(dict.fromkeys(seen))==temperatures
    response={r.ENDF_MT:r for r in out.productions}
    for name in labels:
        label=heatedLabel(name)
        assert np.array_equal(response[301].crossSection[label].ys,np.full(2,4.+800.))
        assert np.array_equal(response[901].crossSection[label].ys,np.full(2,4.+888.))
        assert np.array_equal(response[318].crossSection[label].ys,np.full(2,800.))
        assert np.array_equal(response[442].crossSection[label].ys,np.full(2,88.))
        assert np.array_equal(response[302].crossSection[label].ys,np.full(2,4.))
        assert np.array_equal(response[445].crossSection[label].ys,np.full(2,6.))
        assert np.array_equal(response[444].crossSection[label].ys,np.full(2,38.))
    assert response[445].provenance.attributes['center_of_mass']==0
    assert response[301].provenance.attributes['fission_heating']=='EFR'


def test_an_energy_added_for_the_heat_leaves_every_cross_section_as_it_was():
    grid=np.array([1.,2.,4.,8.]); label=heatedLabel('293K')
    def rx(mt,xs,ys):
        cs=m.CrossSection(); cs[label]=m.XYs1d(xs=xs,ys=ys,label=label)
        return m.Reaction(id=m.ReactionId(label=str(mt),ENDF_MT=mt),crossSection=cs,
                          outputChannel=m.OutputChannel(Q=m.Q(value=0.)))
    out=NS(reactions=[rx(2,grid,np.array([9.,7.,5.,3.])),rx(51,grid[2:],np.array([0.,6.]))],fissionComponents=[],sums=[],
           productions=[rx(207,grid[1:],np.array([0.,1.,2.]))])
    _moveTo(np.array([1.,1.5,2.,3.,4.,8.]),label,out)
    elastic,level=(r.crossSection[label] for r in out.reactions); gas=out.productions[0].crossSection[label]
    assert (elastic.xs.tolist(),elastic.ys.tolist())==([1.,1.5,2.,3.,4.,8.],[9.,8.,7.,6.,5.,3.])
    assert (level.xs.tolist(),level.ys.tolist())==([4.,8.],[0.,6.])
    assert (gas.xs.tolist(),gas.ys.tolist())==([2.,3.,4.,8.],[0.,.5,1.,2.])


def test_what_two_processings_of_a_suite_share_changes_neither():
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.hdf5.processing import _reconstructed

    work=_reconstructed(decodeReactionSuite(read_endf(str(TAPE)))[0],None,m.ConversionReport())
    def content(out):
        return [(r.ENDF_MT,label,form.xs.tobytes(),form.ys.tobytes()) for r in [*out.reactions,*out.productions]
                for label,form in sorted(r.crossSection.forms.items())],[
                pickle.dumps(p.distribution) for r in out.reactions for p in r.outputChannel.products]
    alone,kept=content(processSuite(work,workers=1)),{}
    processSuite(work,workers=1,omit=('kerma','damage'),kept=kept)
    tabulated=set(kept)
    assert content(processSuite(work,workers=1,kept=kept))==alone
    assert tabulated and {key for key in kept if key[0]=='tabulated'}<=tabulated


def test_the_free_neutron_is_a_target_with_no_charge():
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf

    suite=decodeReactionSuite(read_endf(str(TAPE)))[0]
    suite.target,suite.resonances='n',None
    out=processSuite(suite,workers=1,omit=('urr',),awr=1.)
    assert [out.provenance.attributes[key] for key in ('Z','A')]==[0,1]
    assert {301,444}<={r.ENDF_MT for r in out.productions}


def test_the_files_of_the_free_neutron_carry_its_name():
    from kika.ace.model_adapter import encodeAce
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.hdf5.names import parseGndsName
    from kika.hdf5.neutron_encode import encodeNeutron

    suite=decodeReactionSuite(read_endf(str(TAPE)))[0]
    suite.target,suite.resonances='n',None
    out=processSuite(suite,workers=1,omit=('urr','kerma'),awr=1.)
    header=encodeAce(out,293.6)[0].header
    assert (header.zaid,header.nxs_array[2],*header.nxs_array[10:12])==(1,1,0,1)
    assert next(iter(encodeNeutron(out).children))=='n1' and parseGndsName('n1')==(0,1,0)


@pytest.mark.parametrize('ids',[[302,302],[True],[302.0]])
def test_invalid_request_is_rejected_before_processing(ids):
    with pytest.raises(ValueError,match='distinct integer'):
        processSuite(None,heatingPartials=ids)


def test_undetermined_active_recoil_is_rejected_by_kinematic_response():
    grid=np.array([1.,2.])
    result=H.HeatingResult(grid,np.zeros(2),np.zeros(2),np.zeros(2),
                         perReaction={91:(grid,grid,grid)})
    with pytest.raises(NotImplementedError,match='recoil energy for MT91'):
        result.partialsOf({91:np.ones(2)},[443])


@pytest.mark.parametrize('mt',[302,303,304,318,351,401,402,442,443,445,446,447])
def test_extra_heating_read_from_hdf5_remains_a_production_response(mt):
    from kika.hdf5.neutron_decode import _place
    suite=NS(reactions=[],sums=[],fissionComponents=[],productions=[])
    _place(suite,[(mt,1,(m.ReactionId(label=f'heating-{mt}',ENDF_MT=mt),
                        m.CrossSection(),m.OutputChannel(Q=m.Q(value=0.)),
                        m.Hdf5Provenance(attributes={'redundant':1})))])
    assert len(suite.productions)==1 and suite.productions[0].ENDF_MT==mt
    assert suite.sums==[] and suite.reactions==[]
