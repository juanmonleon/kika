"""Dense scheduling must retain the reference path for ineligible backends."""
import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import kika
from kika.hdf5 import processing as P
from kika.nuclear_data import model as m
from kika.processing.doppler import DopplerOptions, core, _blocks


@pytest.mark.parametrize("mode", ["native", "absent", "python", "negative", "small-memory"])
def test_dense_schedule_respects_native_eligibility(mode,monkeypatch):
    tape=Path(__file__).resolve().parents[2]/"endf/tests/data/micro_fe56_structural.endf"
    suite=kika.read(tape,covariances=False)
    for reaction in suite.reactions:
        if reaction.ENDF_MT in (2,102):
            x=np.geomspace(1e-5,1e4,513)
            y=np.full(len(x),-1. if mode=="negative" else 1.)
            reaction.crossSection["recon"]=m.XYs1d(xs=x,ys=y,label="recon")
    monkeypatch.setattr(P,"CHUNK_KNOTS",32)
    monkeypatch.setattr(_blocks,"_DENSE_SOURCE",128)
    monkeypatch.setattr(core,"_native",None if mode=="absent" else SimpleNamespace(prepare_blocks=True))
    options=DopplerOptions(backend="python" if mode=="python" else "auto",
                          max_work_bytes=32*1024**2 if mode=="small-memory" else 64*1024**2)
    entries,leaves,lo,hi,tasks=P._broadenPlan(suite,2250.,options)
    assert len(leaves)==2
    assert all(len(keys)==1 for keys,_ in tasks)
    for leaf in leaves:
        domains=[domain for keys,domain in tasks if keys==[leaf]]
        assert len(domains)==1 if mode=="native" else len(domains)>2
        assert (domains[0][0],domains[-1][1])==(lo,hi)
        assert all(a[1]==b[0] for a,b in zip(domains,domains[1:]))
    # No source ordinate or style is altered by choosing a schedule.
    for key in leaves:
        np.testing.assert_array_equal(entries[key].crossSection["recon"].ys,y)


def test_a_smooth_reaction_does_not_take_the_nodes_a_resonant_one_needs():
    tape=Path(__file__).resolve().parents[2]/"endf/tests/data/micro_fe56_structural.endf"
    suite=kika.read(tape,covariances=False)
    suite.styles.add(m.CrossSectionReconstructed(label="recon",derivedFrom="eval"))
    x=np.geomspace(1e-5,2e7,4001)
    peaks=1+1e3/(1+((x[:,None]-np.geomspace(10,1e3,12))/.5)**2).sum(axis=1)
    for reaction in suite.reactions:
        if reaction.ENDF_MT in (2,102):
            y=peaks if reaction.ENDF_MT==2 else np.full(len(x),2.)
            reaction.crossSection["recon"]=m.XYs1d(xs=x,ys=y,label="recon")
    heated,_=P._broadened(suite,293.6,np.inf,None)
    def nodes(mt):
        label=next(r.label for r in suite.reactions if r.ENDF_MT==mt)
        energies=P._flatten(heated[label])[0]
        return np.count_nonzero((energies>9)&(energies<1100))
    assert nodes(102)<nodes(2)/2


def test_a_sum_of_many_tiny_partials_stays_within_the_absolute_floor():
    tape=Path(__file__).resolve().parents[2]/"endf/tests/data/micro_fe56_structural.endf"
    suite=kika.read(tape,covariances=False)
    suite.styles.add(m.CrossSectionReconstructed(label="recon",derivedFrom="eval"))
    x=np.geomspace(1e6,2e7,2001)
    y=2e-10*(x/1e7)**3
    elastic,capture=(next(r for r in suite.reactions if r.ENDF_MT==mt) for mt in (2,102))
    elastic.crossSection["recon"]=m.XYs1d(xs=x,ys=np.ones(len(x)),label="recon")
    capture.crossSection["recon"]=m.XYs1d(xs=x,ys=y,label="recon")
    labels=[capture.label]
    for level in range(39):
        partial=copy.deepcopy(capture)
        partial.id=m.ReactionId(label=f"level {level}",ENDF_MT=600+level)
        suite.reactions.append(partial)
        labels.append(partial.label)
    probes=np.linspace(2e6,1.9e7,4001)

    def worst(options):
        heated,_=P._broadened(suite,293.6,np.inf,options)
        total=sum(np.interp(probes,*P._flatten(heated[label])) for label in labels)
        exact=len(labels)*np.interp(probes,x,y)
        return np.max(np.abs(total-exact)/(options.rtol*exact+P.HEATED_FLOOR))
    options=P.dopplerOptions(1e-3)
    assert worst(options)<1
    # The floor given whole to each partial.
    assert worst(replace(options,atol=len(suite.reactions)*options.atol))>2


@pytest.mark.parametrize("thnmax", [np.inf, 1.95e7])
def test_a_reaction_that_rises_in_the_last_interval_is_broadened(thnmax):
    """ENDF/B-VIII.1 Y-90 MT17 is zero up to 18.5 MeV and nonzero at 20 MeV alone: below the
    ceiling every knot is zero, and the reaction came out as zero at every temperature."""
    tape=Path(__file__).resolve().parents[2]/"endf/tests/data/micro_fe56_structural.endf"
    suite=kika.read(tape,covariances=False)
    suite.styles.add(m.CrossSectionReconstructed(label="recon",derivedFrom="eval"))
    curves={2:([1e-5,2e7],[3.,3.]),102:([1e-5,1.85e7,2e7],[0.,0.,.0143])}
    for reaction in suite.reactions:
        if reaction.ENDF_MT in curves:
            x,y=curves[reaction.ENDF_MT]
            reaction.crossSection["recon"]=m.XYs1d(xs=np.array(x),ys=np.array(y),label="recon")
    entries,leaves,lo,hi,tasks=P._broadenPlan(suite,thnmax)
    late=next(k for k in leaves if entries[k].ENDF_MT==102)
    assert hi==min(thnmax,2e7)
    assert any(late in keys for keys,_ in tasks)
    heated,_=P._broadened(suite,293.6,thnmax,None)
    x,y=P._flatten(heated[late.label])
    middle=1.9e7
    assert np.interp(middle,x,y)==pytest.approx(.0143*(middle-1.85e7)/1.5e6,rel=2e-3)
