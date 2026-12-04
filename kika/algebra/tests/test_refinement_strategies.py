"""Staged rejection and exact reuse preserve all accepted-panel controls."""
import numpy as np
import pytest
from kika.algebra import refine

FRACTIONS=np.array([.25,.5,.75,.1127016653792583,.276393202250021,
                    .723606797749979,.8872983346207417])

@pytest.mark.parametrize('precheck',[0,1,3])
@pytest.mark.parametrize('reuse',[False,True])
def test_every_final_panel_keeps_all_its_actual_probes(precheck,reuse):
    calls=[]
    def physics(q,owner):
        calls.extend(q.tolist())
        return np.column_stack((q*q,np.exp(q)))
    x=np.array([0.,1.]);y=physics(x,None)
    calls.clear()
    result=refine(x,y,physics,lambda a,b:abs(a-b)/1e-4,
        fractions=FRACTIONS,insert='balanced',keep_probes=True,
        precheck=precheck,reuse_probes=reuse)
    assert result.evaluations==len(calls)
    assert result.probe_x.shape==(len(result.x)-1,7)
    np.testing.assert_array_equal(result.probe_y[:,:,0],result.probe_x**2)
    np.testing.assert_array_equal(result.probe_y[:,:,1],np.exp(result.probe_x))
    f=(result.probe_x-result.x[:-1,None])/np.diff(result.x)[:,None]
    chord=result.y[:-1,None,:]+np.diff(result.y,axis=0)[:,None,:]*f[:,:,None]
    assert np.max(abs(result.probe_y-chord))<=1e-4
    if precheck or reuse:
        baseline=refine(x,y,physics,lambda a,b:abs(a-b)/1e-4,
            fractions=FRACTIONS,insert='balanced',keep_probes=True)
        assert result.evaluations<baseline.evaluations

def test_additional_probe_can_reject_a_panel_that_passes_the_prefix():
    center=FRACTIONS[3]
    def physics(q,owner):return np.exp(-((q-center)/.004)**2)
    result=refine([0.,1.],physics(np.array([0.,1.]),None),physics,
        lambda a,b:abs(a-b)/1e-3,fractions=FRACTIONS,insert='balanced',
        precheck=3,reuse_probes=True,keep_probes=True)
    assert center in result.x
    assert np.max(result.y)>.99
    f=(result.probe_x-result.x[:-1,None])/np.diff(result.x)[:,None]
    chord=result.y[:-1,None]+np.diff(result.y)[:,None]*f
    assert np.max(abs(result.probe_y-chord))<=1e-3

def test_cache_uses_starting_interval_identity_at_repeated_boundary():
    x=np.array([0.,1.,1.,2.]);y=np.array([0.,1.,11.,14.])
    def physics(q,owner):return q*q+np.where(owner==2,10.,0.)
    result=refine(x,y,physics,lambda a,b:abs(a-b)/.03,
        snap=lambda q:np.round(q*4)/4,insert='balanced',
        unresolvable='accept',precheck=2,reuse_probes=True)
    expected=result.x**2+np.where(result.x>1.,10.,0.)
    # The two original limits at the repeated boundary retain their values.
    expected[np.flatnonzero(result.x==1.)[1]]=11.
    np.testing.assert_array_equal(result.y,expected)

def test_unresolvable_kept_panel_has_no_missing_staged_probes():
    result=refine([0.,1.],[0.,0.],lambda q,owner:np.ones(len(q)),
        lambda a,b:abs(a-b)*10,fractions=FRACTIONS,insert='balanced',
        min_width_ulps=1e20,unresolvable='accept',keep_probes=True,precheck=3)
    assert result.unresolved==1
    np.testing.assert_array_equal(result.probe_y,np.ones((1,7)))

@pytest.mark.parametrize('precheck',[-1,8,True,1.2])
def test_invalid_precheck_rejected(precheck):
    with pytest.raises(ValueError,match='precheck'):
        refine([0.,1.],[0.,1.],lambda q,o:q,lambda a,b:abs(a-b),precheck=precheck)


def test_scale_multiplies_the_ratios_of_the_panels_by_their_left_node():
    from kika.algebra import drive, refine_steps
    f = lambda q: 1/np.sqrt(q)
    x = np.array([1e-3, 1., 10.])
    steps = refine_steps(x, f(x), lambda a, b: abs(a-b)/abs(a)/1e-3,
                         scale=lambda x1: np.where(x1 < 1., 4., 1.))
    result = drive(steps, lambda request: f(request[0]))
    left, width = result.x[:-1], np.diff(result.x)
    q = left[:, None]+width[:, None]*np.linspace(.05, .95, 19)
    chord = np.interp(q.ravel(), result.x, result.y).reshape(q.shape)
    error = np.max(abs(chord-f(q))/f(q), axis=1)
    assert error[left < 1.].max() <= 1.02e-3/4
    assert 1.02e-3/4 < error[left >= 1.].max() <= 1.02e-3


def _mixed(a,b):
    return abs(a-b)/(1e-9+1e-3*np.maximum(abs(a),abs(b)))/.5


def test_sign_roots_hold_the_absolute_floor_where_a_chord_crosses_zero():
    # Near a zero the mixed budget is the floor alone, and no fixed fraction lands on the zero.
    physics=lambda q,owner:np.column_stack((np.sin(3*q)-.2,q+1))
    x=np.array([0.,2.]);y=physics(x,None)
    def worst_at_roots(result):
        u,w=result.y[:-1,0],result.y[1:,0]
        c=np.flatnonzero(u*w<0)
        r=result.x[c]+np.diff(result.x)[c]*u[c]/(u[c]-w[c])
        return np.max(_mixed(physics(r,None)[:,0],0.)),r
    plain=refine(x,y,physics,_mixed,fractions=FRACTIONS,insert='balanced',keep_probes=True,precheck=3)
    assert worst_at_roots(plain)[0]>5
    result=refine(x,y,physics,_mixed,fractions=FRACTIONS,insert='balanced',keep_probes=True,precheck=3,
                  reuse_probes=True,sign_roots=True)
    ratio,roots=worst_at_roots(result)
    assert len(roots)==2 and ratio<=1
    assert result.probe_x.shape==(len(result.x)-1,7)
    np.testing.assert_array_equal(result.root_y,physics(result.root_x,None))
    assert set(roots)<=set(result.root_x)


def test_sign_roots_change_nothing_without_a_crossing():
    physics=lambda q,owner:np.column_stack((np.sin(3*q)+2,q+1))
    x=np.array([0.,2.]);y=physics(x,None)
    kw=dict(fractions=FRACTIONS,insert='balanced',keep_probes=True,precheck=3,reuse_probes=True)
    plain=refine(x,y,physics,_mixed,**kw)
    rooted=refine(x,y,physics,_mixed,sign_roots=True,**kw)
    for name in ('x','y','probe_x','probe_y','probe_pass'):
        np.testing.assert_array_equal(getattr(rooted,name),getattr(plain,name))
    assert rooted.evaluations==plain.evaluations and len(rooted.root_x)==0


def _field(q):
    return np.round(np.asarray(q,dtype=float)*1e3)/1e3


def test_a_field_keeps_the_nodes_of_a_crossing_panel_on_it():
    # The floor of 1e-9 at the roots needs panels far narrower than the field's 1e-3.
    physics=lambda q,owner:np.column_stack((np.sin(3*q)-.2,q+1))
    x=np.array([0.,2.]);y=physics(x,None)
    result=refine(x,y,physics,_mixed,fractions=FRACTIONS,insert='balanced',keep_probes=True,precheck=3,
                  reuse_probes=True,sign_roots=True,field=_field)
    c=np.flatnonzero(result.y[:-1,0]*result.y[1:,0]<0)
    ends=result.x[np.r_[c,c+1]]
    assert len(c)==2 and result.field_limited>=2 and result.unresolved==0
    np.testing.assert_array_equal(_field(ends),ends)
    np.testing.assert_allclose(np.diff(result.x)[c],1e-3)


def test_a_field_does_not_excuse_a_panel_that_keeps_its_sign():
    from kika.algebra import RefinementError
    with pytest.raises(RefinementError,match='cannot be split'):
        refine([0.,1.],[1.,1.],lambda q,owner:np.full(len(q),2.),lambda a,b:abs(a-b)*10,
               min_width_ulps=1e20,field=_field)


def test_a_field_changes_nothing_where_no_chord_changes_sign():
    physics=lambda q,owner:np.column_stack((np.sin(3*q)+2,q+1))
    x=np.array([0.,2.]);y=physics(x,None)
    kw=dict(fractions=FRACTIONS,insert='balanced',keep_probes=True,precheck=3,reuse_probes=True,sign_roots=True)
    plain=refine(x,y,physics,_mixed,**kw)
    fielded=refine(x,y,physics,_mixed,field=_field,**kw)
    for name in ('x','y','probe_x','probe_y','probe_pass'):
        np.testing.assert_array_equal(getattr(fielded,name),getattr(plain,name))
    assert fielded.field_limited==0
