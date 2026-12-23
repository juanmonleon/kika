"""Numerical damage controls: closed moments, held support and thresholds."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from kika.nuclear_data import model as m
from kika.processing import heating as H


N=H.NEUTRON_REST_ENERGY
STOPPING=32/(3*np.pi)*5.4386734424e-4**.5  # with the electron-neutron mass ratio of CODATA 2018


def spectrum(flat=False):
    return m.XYs2d(function1ds=[
        m.Xs_pdf_cdf1d(xs=[0.,1e6],pdf=[1e-6,1e-6],cdf=[0.,1.],outerDomainValue=1e6),
        m.Xs_pdf_cdf1d(xs=[0.,4e6],pdf=[.5e-6,0.],cdf=[0.,1.],outerDomainValue=2e6)],
        interpolation=m.Interpolation.flat if flat else m.Interpolation.linlin,
        interpolationQualifier=m.InterpolationQualifier.unitBase)


@pytest.mark.parametrize("flat",[False,True])
def test_tabulated_recoil_retains_incident_energy_with_held_support(monkeypatch,flat):
    monkeypatch.setattr(H,"lindhard",lambda e,*args:e); monkeypatch.setattr(H, "_heating_native", None)  # the NumPy reference uses the stub
    E=np.array([0.,1.,1e6,1.25e6,1.5e6,np.nextafter(2e6,-np.inf),2e6,3e6,1e8])
    f=np.where(E>=2e6,1.,0.) if flat else np.clip((E-1e6)/1e6,0.,1.)
    width=1e6+3e6*f;mean=width*((1-f)/2+f/3);square=width**2*((1-f)/3+f/6)
    actual=H._emissionDamage(m.Uncorrelated(energy=spectrum(flat)),E,238.,92,0.)
    np.testing.assert_allclose(actual,(E*(E+2*N)+square+2*N*mean)/(2*238.*N),atol=.1,rtol=1.1e-4)


def test_tabulated_recoil_splits_displacement_threshold_against_scalar_quad():
    A,Z,ed=55.,26,40.;law=m.XYs2d(function1ds=[m.Xs_pdf_cdf1d(
        xs=[0.,1e5],pdf=[1e-5,1e-5],cdf=[0.,1.],outerDomainValue=1e5)])
    E=3e4
    # Independent scalar integration, including the threshold in angle.
    def partition(r):
        scale=30.735473291*Z*Z*(2*Z**(2/3))**.5*2
        factor=STOPPING*Z**(2/3)*Z**.5*(2*A)**1.5/((2*Z**(2/3))**.75*A**2)
        z=r/scale
        return r/(1+factor*(3.4008*z**(1/6)+.40244*z**.75+z))
    edge=brentq(lambda r:partition(r)-ed,ed,50*ed,xtol=1e-12)
    P=(E*E+2*E*N)**.5;top=((A*N+edge)**2-(A*N)**2)**.5
    def integrand(ep):
        q=(ep*ep+2*ep*N)**.5;last=min(1.,(P*P+q*q-top*top)/(2*P*q)) if q else 1.
        if last<=-1:return 0.
        return quad(lambda u:partition(((A*N)**2+P*P+q*q-2*P*q*u)**.5-A*N),-1,last,epsabs=1e-7)[0]/2/1e5
    cuts=sorted({0.,1e5,*[v for v in (((N*N+(P+s*top)**2)**.5-N) for s in (-1,1)) if 0<v<1e5]})
    expected=sum(quad(integrand,a,b,epsabs=1e-6)[0] for a,b in zip(cuts[:-1],cuts[1:]))
    actual=H._emissionDamage(m.Uncorrelated(energy=law),np.array([E]),A,Z,ed)[0]
    assert actual==pytest.approx(expected,abs=.02,rel=2e-5)


def test_tabulated_recoil_does_not_mutate_source_and_accepts_empty_query():
    law=spectrum();before=[(np.array(t.xs),np.array(t.pdf)) for t in law.function1ds]
    assert H._emissionDamage(m.Uncorrelated(energy=law),np.array([]),238.,92,25.).size==0
    H._emissionDamage(m.Uncorrelated(energy=law),np.array([1e6]),238.,92,25.)
    for t,(x,p) in zip(law.function1ds,before):
        np.testing.assert_array_equal(t.xs,x);np.testing.assert_array_equal(t.pdf,p)


def test_tabulated_recoil_refuses_zero_mass():
    law=m.XYs2d(function1ds=[m.Xs_pdf_cdf1d(xs=[0.,1.],pdf=[0.,0.],cdf=[0.,0.],outerDomainValue=1.)])
    with pytest.raises(ValueError,match="positive width and mass"):
        H._emissionDamage(m.Uncorrelated(energy=law),np.array([1.]),238.,92,25.)


@pytest.mark.parametrize("frame",[m.Frame.lab,m.Frame.centerOfMass])
@pytest.mark.parametrize("flat",[False,True])
def test_charged_damage_preserves_closed_boost_moment_with_held_spectrum(monkeypatch,frame,flat):
    monkeypatch.setattr(H,"lindhard",lambda e,*args:e); monkeypatch.setattr(H, "_heating_native", None)  # the NumPy reference uses the stub
    E=np.array([0.,1e6,1.25e6,1.5e6,2e6,3e6,1e8]);A,ap=28.,4.
    f=np.where(E>=2e6,1.,0.) if flat else np.clip((E-1e6)/1e6,0.,1.)
    mean=(1e6+3e6*f)*((1-f)/2+f/3)
    gamma=(E+N+A*N)/np.sqrt((1+A)**2*N*N+2*A*N*E)
    expected=mean+((gamma-1)*(mean+ap*N) if frame==m.Frame.centerOfMass else 0.)
    form=m.Uncorrelated(energy=spectrum(flat),productFrame=frame)
    actual=H._particleDamage(form,E,H._Kinematics(A=A,Q=0.,awp=ap),2,ap,14,A,0.)
    np.testing.assert_allclose(actual,expected,atol=.1,rtol=1.1e-4)


def test_charged_lab_damage_splits_threshold_against_independent_scalar_integral():
    z,a,Z,A,ed=1.,1.,14,28.,25.;top=1e5
    law=m.XYs2d(function1ds=[m.Xs_pdf_cdf1d(xs=[0.,top],pdf=[1/top,1/top],cdf=[0.,1.],outerDomainValue=1e6)])
    def partition(r):
        scale=30.735473291*z*Z*np.sqrt(z**(2/3)+Z**(2/3))*(a+A)/A
        factor=STOPPING*z**(2/3)*np.sqrt(Z)*(a+A)**1.5/((z**(2/3)+Z**(2/3))**.75*a**1.5*np.sqrt(A))
        v=r/scale
        return r/(1+factor*(3.4008*v**(1/6)+.40244*v**.75+v))
    expected=quad(partition,brentq(lambda r:partition(r)-ed,ed,50*ed,xtol=1e-12),top,epsabs=1e-6)[0]/top
    form=m.Uncorrelated(energy=law,productFrame=m.Frame.lab)
    actual=H._particleDamage(form,np.array([1e6,3e6]),H._Kinematics(A=A,Q=0.,awp=a),z,a,Z,A,ed)
    np.testing.assert_allclose(actual,expected,atol=.02,rtol=2e-5)
