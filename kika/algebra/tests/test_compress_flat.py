import numpy as np
import pytest
from kika.algebra import compress_flat, evaluate, left_limit, right_limit


@pytest.mark.parametrize('laws',[1,2,[2,2,1,1,2,2]])
def test_only_exact_constant_spans_are_removed(laws):
    x=np.arange(1.,8.);y=np.array([0.,0.,0.,4.,4.,4.,4.])
    cx,cy,cl=compress_flat(x,y,laws)
    q=np.linspace(0.,8.,401)
    for read in (evaluate,left_limit,right_limit):
        np.testing.assert_array_equal(read(cx,cy,cl,q),read(x,y,laws,q))
    assert len(cx)<len(x)
    assert not np.shares_memory(cx,x) and not np.shares_memory(cy,y)


def test_steps_law_boundaries_and_signed_zero_survive():
    x=np.array([1.,2.,2.,3.,4.,5.,6.]);y=np.array([0.,0.,1.,1.,1.,-0.,0.])
    cx,cy,cl=compress_flat(x,y,[2,2,2,1,2,2])
    np.testing.assert_array_equal(cx,x)
    np.testing.assert_array_equal(np.signbit(cy),np.signbit(y))


def test_log_laws_and_nonconstant_nodes_are_not_thinned():
    x=np.arange(1.,5.);y=np.ones(4)
    for law in (3,4,5):
        np.testing.assert_array_equal(compress_flat(x,y,law)[0],x)
    y[2]=np.nextafter(1.,2.)
    np.testing.assert_array_equal(compress_flat(x,y,2)[0],x)


@pytest.mark.parametrize('case',['constant','step','negative_zero','law_boundary','overflow'])
def test_long_constant_tables_preserve_limits_and_numeric_regimes(case):
    x=np.arange(1.,102.);y=np.zeros(len(x));laws=np.full(len(x)-1,2)
    if case=='step':x[50]=x[49]
    if case=='negative_zero':y[50]=-0.
    if case=='law_boundary':laws[50:]=1
    if case=='overflow':x=np.r_[np.linspace(-1e308,-1e307,51),np.linspace(1e307,1e308,50)]
    cx,cy,cl=compress_flat(x,y,laws)
    for reader in (evaluate,left_limit,right_limit):
        np.testing.assert_array_equal(reader(cx,cy,cl,x),reader(x,y,laws,x))
    if case=='constant':assert len(cx)==2
    if case=='step':assert np.count_nonzero(cx==x[49])==2
    if case=='negative_zero':assert np.signbit(cy).sum()==1
    if case=='law_boundary':assert set(cl)=={1,2}
    if case=='overflow':np.testing.assert_array_equal(cx,x)
    assert not np.shares_memory(cx,x) and not np.shares_memory(cy,y)


def _composed(x,y,lengths):
    from kika.algebra import compress_flat_pieces, join_continuous_pieces
    ends=np.cumsum(lengths)
    return join_continuous_pieces(compress_flat_pieces(zip(np.split(x,ends[:-1]),np.split(y,ends[:-1]))))


def _assert_same_pieces(a,b):
    assert len(a)==len(b)
    for (xa,ya),(xb,yb) in zip(a,b):
        np.testing.assert_array_equal(xa,xb);np.testing.assert_array_equal(ya,yb)
        np.testing.assert_array_equal(np.signbit(ya),np.signbit(yb))


@pytest.mark.parametrize('seed',range(20))
def test_compress_and_join_flat_is_the_composition_bit_for_bit(seed):
    from kika.algebra import compress_and_join_flat
    rng=np.random.default_rng(seed)
    lengths=rng.integers(2,7,size=rng.integers(2,12))
    xs=[];ys=[];edge=0.
    for n in lengths:
        x=edge+np.cumsum(rng.integers(0,2,size=n)+rng.random(n)*0)
        x=np.sort(np.r_[edge,edge+np.cumsum(rng.random(n-1)+.1)]) if rng.random()<.7 else x
        y=rng.choice([0.,-0.,1.,2.],size=n)
        if xs and rng.random()<.5:
            x[0]=xs[-1][-1];y[0]=ys[-1][-1]
        xs.append(x);ys.append(y);edge=x[-1]+(0. if rng.random()<.5 else 1.)
    x=np.concatenate(xs);y=np.concatenate(ys)
    _assert_same_pieces(compress_and_join_flat(x,y,lengths),_composed(x,y,lengths))


def test_join_continuous_pieces_joins_only_exact_continuations():
    from kika.algebra import join_continuous_pieces
    a=(np.array([1.,2.]),np.array([0.,0.]))
    b=(np.array([2.,3.]),np.array([0.,1.]))
    c=(np.array([3.,4.]),np.array([2.,2.]))
    d=(np.array([4.,5.]),np.array([-0.,0.]))
    out=join_continuous_pieces([a,b,c,(np.array([4.,5.]),np.array([2.,3.]))])
    assert [len(x) for x,_ in out]==[3,3]
    assert len(join_continuous_pieces([(np.array([3.,4.]),np.array([0.,0.])),d]))==2
    assert join_continuous_pieces([])==[]


def test_compress_and_join_flat_falls_back_and_raises_like_the_composition():
    from kika.algebra import compress_and_join_flat
    x=np.array([1.,2.,2.,3.,4.]);y=np.array([1.,1.,1.,1.,5.])
    _assert_same_pieces(compress_and_join_flat(x,y,[1,4]),_composed(x,y,[1,4]))
    with pytest.raises(ValueError):
        compress_and_join_flat(np.array([1.,2.,3.,4.]),np.array([1.,np.nan,1.,1.]),[2,2])
