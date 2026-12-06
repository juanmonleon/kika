"""Whole-tape publication verifies representation before replacing a file."""
from copy import deepcopy
from pathlib import Path
import pytest
from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite, decodeMF2MT151
from kika.endf.classes.mf2.mf2mt151 import (
    MF2MT151,Isotope,EnergyRange,ResolvedResonanceRange,LValueBlock,Resonance)
from kika.endf.writers.assemble import writeReconstructedEndfTape
from kika.processing.resonances import attach_reconstruction, ReconstructionConvergenceError, ReactionKey
from test_resonance_suite import suite_model,run


def writable_suite(l=0):
    suite=suite_model()
    source,_=decodeReactionSuite(read_endf(str(Path(__file__).resolve().parents[2]/
        'endf/tests/data/micro_fe56_structural.endf'),mf_numbers=[1,3]))
    suite.provenance=deepcopy(source.provenance)
    for reaction in list(suite.reactions)+list(suite.sums):
        original=source.reactionByENDF_MT(reaction.ENDF_MT if reaction.ENDF_MT!=16 else 2)
        reaction.provenance=deepcopy(original.provenance)
        reaction.outputChannel.Q=deepcopy(original.outputChannel.Q)
    section=MF2MT151(number=151)
    section._za,section._awr,section._mat,section._nis=26056.,56.,2631,1
    parameters=ResolvedResonanceRange(0.,.5,0,0,[LValueBlock(56.,l,1,
        [Resonance(100.,l+.5,.3,.1,.2,0.)],0.,0)])
    section._isotopes=[Isotope(26056.,1.,0,1,[EnergyRange(10.,300.,1,2,0,1,parameters)])]
    suite.resonances,provenance,report=decodeMF2MT151(section)
    suite.resonances.provenance=provenance
    suite.report=report
    return suite


def test_successful_publication_is_a_complete_processed_tape(tmp_path):
    suite=writable_suite();result=run(suite);attach_reconstruction(suite,result)
    target=tmp_path/'processed.endf'
    target.write_text('previous file')
    report=writeReconstructedEndfTape(suite,result,target)
    assert report.isClean
    reloaded,report=decodeReactionSuite(read_endf(str(target)))
    assert report.isClean
    assert reloaded.provenance.headerFields['lrp']==2
    assert max(result.verify_suite(reloaded,label='eval').values())<=1
    assert not list(tmp_path.glob('.processed.endf.*'))


def test_a_published_table_is_one_region_per_law(tmp_path):
    """NJOY reads 20 regions at most; the jumps go in as repeated energies."""
    suite=writable_suite();result=run(suite);attach_reconstruction(suite,result)
    target=tmp_path/'processed.endf'
    writeReconstructedEndfTape(suite,result,target)
    tape=read_endf(str(target),mf_numbers=[3])
    sections=tape.mf[3].mt
    assert sections
    for section in sections.values():
        laws=[law for _,law in section._interpolation]
        assert all(a!=b for a,b in zip(laws,laws[1:]))


def test_unrepresentable_peak_does_not_replace_existing_file(tmp_path):
    suite=writable_suite(l=3);result=run(suite);attach_reconstruction(suite,result)
    target=tmp_path/'processed.endf';target.write_text('previous file')
    with pytest.raises(ReconstructionConvergenceError):
        writeReconstructedEndfTape(suite,result,target)
    assert target.read_text()=='previous file'
    assert not list(tmp_path.glob('.processed.endf.*'))


def test_source_edited_after_attachment_cannot_be_published(tmp_path):
    suite=writable_suite();result=run(suite);attach_reconstruction(suite,result)
    suite.resonances.resolved[0].formalism.resonanceParameters.spinGroups[0].resonances[0].captureWidth=.25
    target=tmp_path/'processed.endf'
    with pytest.raises(ValueError,match='source changed'):
        writeReconstructedEndfTape(suite,result,target)
    assert not target.exists()


@pytest.mark.parametrize('case',['closed_end','vanishing_panel'])
def test_a_jump_one_ulp_from_a_knot_is_written_as_a_repeated_energy(tmp_path,case):
    import numpy as np
    from kika.nuclear_data.model import XYs1d,Regions1d
    from kika.nuclear_data.model.enums import Interpolation
    from test_resonance_tabulation import AXES
    suite=writable_suite()
    if case=='closed_end':
        # A histogram whose last value differs from the one before: a jump at the domain's end.
        form=XYs1d([10.,500.,1000.],[.5,.5,.8],interpolation=Interpolation.flat,axes=AXES,label='eval')
        at,sides=1000.,[.5,.8]
    else:
        # A log-log panel to zero is zero just after its first knot.
        form=Regions1d([XYs1d([10.,500.],[.5,.5],axes=AXES),
                        XYs1d([500.,1000.],[.5,0.],interpolation=Interpolation.loglog,axes=AXES)],label='eval')
        at,sides=500.,[.5,0.]
    suite.reactions['extra'].crossSection['eval']=form
    result=run(suite);attach_reconstruction(suite,result)
    target=tmp_path/'jump.endf'
    assert writeReconstructedEndfTape(suite,result,target).isClean
    back,report=decodeReactionSuite(read_endf(str(target)))
    table=back.reactionByENDF_MT(16).crossSection['eval']
    x=np.concatenate([c.xs for c in getattr(table,'function1ds',[table])])
    y=np.concatenate([c.ys for c in getattr(table,'function1ds',[table])])
    np.testing.assert_array_equal(y[x==at][-2:],sides)
    assert np.count_nonzero(x==at)==2
    held=result.last_field_limited.get(ReactionKey('reactions','extra'),{})
    assert (held.get('jump_energy'),held.get('jump_points',0)>0)==((at,True) if case=='vanishing_panel' else (None,False))
    assert held.get('jump_error',0.)==(.5 if case=='vanishing_panel' else 0.)


def test_a_value_matching_neither_side_of_a_written_jump_still_fails():
    import numpy as np
    from kika.processing.resonances.suite import _accept_written_jumps
    from kika.processing.resonances import ReconstructionOptions
    points=np.array([400.,500.]);ratio=np.array([.1,50.]);record={}
    out=_accept_written_jumps(points,ratio,np.array([1.,.7]),np.array([1.,0.]),np.array([500.]),np.array([.5]),
                              ReconstructionOptions(),record)
    np.testing.assert_array_equal(out,ratio)
    assert record=={}
