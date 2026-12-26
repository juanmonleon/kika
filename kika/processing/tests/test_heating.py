"""kika's own KERMA and damage: the pieces against closed forms."""
import numpy as np
import pytest
from scipy.integrate import quad

from kika.nuclear_data import model as m
from kika.processing import heating as H


def _table(xs, pdf, E, flat=False, discrete=0):
    from kika.processing.tabulation.tables import pdfTable

    table, _ = pdfTable(np.asarray(xs, float), np.asarray(pdf, float), histogram=flat,
                        discrete=discrete, outer=E)
    return table


def _captureRecoil(E, A, Q, kicks):
    """Recoil of the capture's compound from P² = E(E + 2m) plus the squares of its photons' energies."""
    mass, square = (A + 1) * H.NEUTRON_REST_ENERGY - Q, E * (E + 2 * H.NEUTRON_REST_ENERGY) + kicks
    return square / (np.sqrt(mass ** 2 + square) + mass)


def _kicked(E, A, Q, kick, Z, ed, points=20000):
    """Damage of the compound with a kick at an isotropic angle to its motion: the midpoint rule in the cosine."""
    mu, m1 = -1 + (np.arange(points) + 0.5) * 2 / points, H.NEUTRON_REST_ENERGY
    P, mass = np.sqrt(E * (E + 2 * m1)), (A + 1) * m1 - Q
    square = P * P + kick * kick + 2 * P * kick * mu
    return float(np.mean(H.lindhard(square / (np.sqrt(mass ** 2 + square) + mass), Z, A + 1, Z, A, ed)))


def _capturePhoton(E, A, Q):
    """Lab energy of the one photon of a capture against its cosine in the centre of mass, from the invariant mass."""
    m1 = H.NEUTRON_REST_ENERGY
    P, root = np.sqrt(E * (E + 2 * m1)), np.sqrt(((A + 1) * m1) ** 2 + 2 * A * m1 * E)
    p = (root ** 2 - ((A + 1) * m1 - Q) ** 2) / (2 * root)
    return lambda mu: p * (np.sqrt(1 + (P / root) ** 2) + P / root * mu)


def _exactRecoil(E, A, mass, rest, e, mu, cm):
    """Four-momentum balance of a residual of rest energy ``rest`` left by a particle ``(mass, e, mu)``."""
    m = H.NEUTRON_REST_ENERGY
    P, p = np.sqrt(E * E + 2 * E * m), np.sqrt(e * e + 2 * e * mass)
    along, across = p * mu, p * p * (1 - mu * mu)
    if cm:
        beta = P / (E + m + A * m)
        along = (along + beta * (e + mass)) / np.sqrt(1 - beta * beta)
    square = (P - along) ** 2 + across
    return square / (np.sqrt(rest * rest + square) + rest)


def _largestElasticRecoil(E, A):
    m = H.NEUTRON_REST_ENERGY
    return 2 * A * m * E * (E + 2 * m) / ((1 + A) ** 2 * m * m + 2 * A * m * E)


def test_displacement_energy_is_konobeyevs_table_and_none_outside_it():
    # Nucl. Energy Technol. 3 (2017) 169, table 4: 81 elements.
    assert [H.displacementEnergy(Z) for Z in (6, 14, 26, 41, 74, 92)] == [69., 37., 40., 78., 90., 39.]
    assert H.DISPLACEMENT_ENERGIES[50] == (20, 10)
    assert len(H.DISPLACEMENT_ENERGIES) == 81 and min(H.DISPLACEMENT_ENERGIES) == 3 and max(H.DISPLACEMENT_ENERGIES) == 92
    assert [Z for Z in range(3, 93) if H.displacementEnergy(Z) is None] == [7, 8, 9, 10, 17, 18, 36, 54, 86]
    assert H.displacementModels(8, None) == {} and H.displacementModels(8, 28.0)["nrt"].ed == 28.0
    assert set(H.displacementModels(26, 0.0)) == {"arc-dpa"}


def test_damage_without_a_threshold_counts_every_recoil():
    # Isotropic elastic: the recoil is uniform up to its largest value.
    A, Z = 15.858, 8
    form = m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
    E = np.array([1e-3, 1., 30., 1e3, 1e5, 1e7])
    got = H._twoBodyDamage(form, E, A, 0., Z, 0., elastic=True)
    top = _largestElasticRecoil(E, A)
    expected = [quad(lambda t: float(H.lindhard(np.array([t ** 3]), Z, A, Z, A, 0.)[0]) * 3 * t * t, 0., r ** (1 / 3),
                     epsabs=0., epsrel=1e-10, limit=200)[0] / r for r in top]
    np.testing.assert_allclose(got, expected, rtol=5e-4)
    assert got[0] > 0


def test_a_stated_threshold_must_be_an_energy():
    with pytest.raises(ValueError, match="threshold displacement energy"):
        H.heatingOf(m.ReactionSuite(projectile="n", target="Fe56", evaluation="x"), np.array([1., 2.]), {}, awr=55., Z=26, ed=-1.)


def test_lindhard_has_a_hard_step_and_no_damage_without_charge():
    # The step is where the damage energy reaches 40 eV, as in the NRT count.
    E = np.array([10.0, 40.0, 45.3, 45.4, 1e5])
    d = H.lindhard(E, 26, 55.85, 26, 55.85, 40.0)
    assert np.all(d[:3] == 0) and d[3] >= 40.0 and 0 < d[4] < 1e5
    np.testing.assert_array_equal(d > 0, H.DisplacementModel("nrt", 40.0).count(
        H.lindhard(E, 26, 55.85, 26, 55.85, 0.0)) > 0)
    assert np.all(H.lindhard(E, 0, 1.0, 26, 55.85, 40.0) == 0)
    # Robinson's formula by hand at 100 keV, Fe in Fe.
    z, a = 26.0, 55.85
    el = 30.73547 * z * z * np.sqrt(2 * z ** (2 / 3)) * 2
    kl = 0.07952411 / np.sqrt(1.00866491595) * z ** (2 / 3) * np.sqrt(z) * (2 * a) ** 1.5 / ((2 * z ** (2 / 3)) ** 0.75 * a ** 1.5 * np.sqrt(a))
    eps = 1e5 / el
    assert H.lindhard(1e5, z, a, z, a, 40.0) == pytest.approx(
        1e5 / (1 + kl * (3.4008 * eps ** (1 / 6) + 0.40244 * eps ** 0.75 + eps)), rel=2e-7)


def test_the_self_ion_stopping_constant_is_the_one_the_nrt_standard_prints():
    neutron = 1.00866491595  # u: the constant takes masses in neutron masses
    assert 2 ** 0.75 * H.LINDHARD_STOPPING * np.sqrt(neutron) == pytest.approx(0.1337, abs=5e-5)


def test_expectations_over_a_table_are_exact_for_polynomials():
    t = _table([0.0, 1.0, 3.0], [1.0, 1.0, 0.0], 1.0)
    # density 1 on [0,1], 1 -> 0 on [1,3]: normalised by 2.
    assert H._expect(t, lambda x: np.ones_like(x)) == pytest.approx(1.0)
    mean = (0.5 + 5.0 / 3.0) / 2.0
    assert H._expect(t, lambda x: x) == pytest.approx(mean)


def test_a_line_counts_with_its_weight():
    # A line of weight 0.5 at 2, and a continuum of integral 1 on [0, 1].
    t = _table([2.0, 0.0, 1.0], [0.5, 1.0, 1.0], 1.0, discrete=1)
    assert H._expect(t, lambda x: x) == pytest.approx((0.5 * 2.0 + 1.0 * 0.5) / 1.5)


def test_isotropic_elastic_deposits_two_a_over_a_plus_one_squared():
    A = 55.454
    mu = _table([-1.0, 1.0], [0.5, 0.5], 1.0)
    angular = m.XYs2d(function1ds=[mu, _table([-1.0, 1.0], [0.5, 0.5], 2e7)])
    form = m.AngularTwoBody(angular=angular, productFrame=m.Frame.centerOfMass)
    E = np.array([1.0, 1e3, 1e6])
    mean = H._meanEnergyOf(form, E, H._Kinematics(A=A, Q=0.0))
    assert np.allclose(E - mean, E * 2 * A / (A + 1) ** 2)


def test_a_level_takes_the_excitation_out_of_the_neutron():
    A, Q = 55.454, -846778.0
    mu = _table([-1.0, 1.0], [0.5, 0.5], 1e6)
    angular = m.XYs2d(function1ds=[mu, _table([-1.0, 1.0], [0.5, 0.5], 2e7)])
    level = m.LevelEnergy(threshold=(A + 1) / A * -Q, massRatio=(A / (A + 1)) ** 2)
    form = m.Uncorrelated(angular=angular, energy=level, productFrame=m.Frame.centerOfMass)
    E = np.array([2e6])
    mean = H._meanEnergyOf(form, E, H._Kinematics(A=A, Q=Q))
    r2 = 1 - (A + 1) / A * -Q / E
    assert mean == pytest.approx(E * (1 + A * A * r2) / (A + 1) ** 2)


def test_photon_lines_ignore_the_frame_and_primaries_take_the_neutron_energy():
    line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=846778.0,
                                                        atomicWeightRatio=55.454),
                          productFrame=m.Frame.centerOfMass)
    E = np.array([1e6, 1e7])
    k = H._Kinematics(A=55.454, Q=0.0, awp=0.0)
    assert np.allclose(H._meanEnergyOf(line, E, k), 846778.0)
    primary = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=2, energy=7.6e6,
                                                           atomicWeightRatio=55.454))
    assert np.allclose(H._meanEnergyOf(primary, E, k), 7.6e6 + 55.454 / 56.454 * E)


def test_mf6_continuum_photon_balance_integrates_density_instead_of_trapezoids(monkeypatch):
    # p(E') = 2(1-E') on [0,1]: <E'> = 1/3, while endpoint trapezoids give zero.
    # This exercises the whole heating path with MF6 provenance and conservation.
    from types import SimpleNamespace as NS
    spectrum = m.XYs2d(function1ds=[_table([0., 1.], [2., 0.], 2.)])
    form = m.Uncorrelated(energy=spectrum, productFrame=m.Frame.lab)
    photon = NS(pid="photon", distribution=NS(forms={"MonteCarlo": form}))
    rx = NS(ENDF_MT=91, outputChannel=NS(Q=NS(value=0.), products=[photon]))
    suite = NS(reactions=[rx])
    monkeypatch.setattr(H, "_yield", lambda product, grid: np.ones(len(grid)))
    monkeypatch.setattr(H, "_statedInMF6", lambda evaluation, mt: True)
    result = H.heatingOf(suite, np.array([2.]), {91: np.array([3.])}, awr=55., Z=26)
    assert result.kerma[0] == pytest.approx(5.)
    assert result.kermaLocal[0] == pytest.approx(6.)
    assert result.perReaction[91][0][0] == pytest.approx(5./3.)


def test_unit_base_cm_mean_comes_from_the_joint_law_not_blended_lab_moments():
    energy=m.XYs2d(function1ds=[_table([0.,1.],[1.,1.],10.),_table([0.,4.],[.5,0.],20.)],
                    interpolationQualifier=m.InterpolationQualifier.unitBase)
    angular=[]
    for E,width,mean_mu in ((10.,1.,.2),(20.,4.,.1)):
        children=[_table([-1.,1.],[.5-1.5*mean_mu,.5+1.5*mean_mu],x) for x in (0.,width)]
        angular.append(m.XYs2d(function1ds=children,outerDomainValue=E))
    form=m.EnergyAngularMC(energy=energy,energyAngular=m.XYs3d(function2ds=angular),productFrame=m.Frame.centerOfMass)
    # At E=15 the unit support has width 2.5. Its density is a half-mixture
    # of a uniform and a triangular law; the joint angular first moments
    # travel with each source component under that mapping.
    cm=2.5*(.5+1./3.)/2
    cross=np.sqrt(2.5)*(.2*2./3.+.1*8./15.)/2
    expected=cm+15./9.+2*np.sqrt(15./9.)*cross
    got=H._meanEnergyOf(form,np.array([15.]),H._Kinematics(A=2.,Q=0.))
    assert got[0]==pytest.approx(expected,abs=1e-12)


def test_unit_base_photon_moments_map_both_support_and_density():
    energy=m.XYs2d(function1ds=[_table([0.,1.],[1.,1.],10.),_table([0.,4.],[.5,0.],20.)],
                    interpolationQualifier=m.InterpolationQualifier.unitBase)
    form=m.Uncorrelated(energy=energy,productFrame=m.Frame.lab)
    k=H._Kinematics(A=2.,Q=0.,awp=0.)
    assert H._meanEnergyOf(form,np.array([15.]),k)[0]==pytest.approx(2.5*(.5+1./3.)/2)
    assert H._meanEnergyOf(form,np.array([15.]),k,moment=2)[0]==pytest.approx(2.5**2*(1./3.+1./6.)/2)


@pytest.mark.parametrize("explicit_primary", [False, True])
def test_two_body_capture_includes_compound_recoil_and_photon_kick(monkeypatch, explicit_primary):
    from types import SimpleNamespace as NS
    A, binding = .9991673, 2223300.
    grid = np.array([.0253, 1e6, 2e7])
    line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=2,
                            energy=binding, atomicWeightRatio=A), productFrame=m.Frame.lab)
    photon = NS(pid="photon", distribution=NS(forms={"MonteCarlo": line}))
    sourceForm = (m.Uncorrelated(angular=m.Isotropic2d(),
                      energy=m.PrimaryGamma(value=binding, domainMin=1e-5, domainMax=2e7),
                      productFrame=m.Frame.centerOfMass) if explicit_primary
                  else m.AngularTwoBody(angular=m.Isotropic2d()))
    sourcePhoton = NS(pid="photon", distribution=NS(forms={"eval": sourceForm}))
    rx = NS(ENDF_MT=102, outputChannel=NS(Q=NS(value=2224648.), products=[photon]))
    source = NS(outputChannel=NS(products=[sourcePhoton]))
    evaluation = NS(reactions=(), findReactionByENDF_MT=lambda mt: source)
    monkeypatch.setattr(H, "_yield", lambda product, grid: np.ones(len(grid)))
    monkeypatch.setattr(H, "_statedInMF6", lambda evaluation, mt: True)
    result = H.heatingOf(NS(reactions=[rx]), grid, {102: np.ones(len(grid))}, awr=A, Z=1, evaluation=evaluation)
    inLab = _capturePhoton(grid, A, 2224648.)
    np.testing.assert_allclose(result.kerma, grid + 2224648. - inLab(0.), rtol=2e-7)
    np.testing.assert_allclose(result.kermaLocal, grid + 2224648., rtol=1e-12)
    np.testing.assert_allclose(result.kermaLocal - result.kerma - result.defect[102], binding+A/(A+1)*grid, rtol=1e-9)
    mu = -1 + (np.arange(20000) + .5) * 1e-4
    recoils = grid + 2224648. - inLab(mu[:, None])
    np.testing.assert_allclose(result.damage, [np.mean(H.lindhard(T, 1, A + 1, 1, A, 0.0)) for T in recoils.T], rtol=1e-4)


def test_light_particle_masses_are_the_ones_ace_and_endf_state():
    from kika.processing.tabulation.distribution import LIGHT_PARTICLE_AWP
    for key, pid in (("p", "H1"), ("d", "H2"), ("t", "H3"), ("h", "He3"), ("a", "He4")):
        assert H.PARTICLE_MASS_RATIO[key] == pytest.approx(LIGHT_PARTICLE_AWP[pid], abs=6e-6)


def test_elastic_ignores_the_isomer_energy_stated_as_its_q(monkeypatch):
    from types import SimpleNamespace as NS
    monkeypatch.setattr(H, "_yield", lambda product, grid: np.ones(len(grid)))
    E = np.array([1e3, 1e5, 2e6]); A = 130.8
    neutron = NS(pid="n", multiplicity=None, distribution=NS(forms={"MonteCarlo": m.AngularTwoBody(
        angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)}))
    run = lambda q: H.heatingOf(NS(reactions=[NS(ENDF_MT=2, outputChannel=NS(Q=NS(value=q), products=[neutron]))]),
                                E, {2: np.ones(3)}, awr=A, Z=53, qm={2: q})
    zero, stated = run(0.0), run(1.2e5)
    m1 = H.NEUTRON_REST_ENERGY; m2 = A * m1
    np.testing.assert_allclose(zero.kerma, m2 * E * (E + 2 * m1) / ((m1 + m2) ** 2 + 2 * m2 * E), rtol=1e-11)
    np.testing.assert_array_equal(stated.kerma, zero.kerma)
    np.testing.assert_array_equal(stated.damage, zero.damage)


def test_a_heating_that_is_not_a_number_is_refused_naming_its_reaction():
    from types import SimpleNamespace as NS

    one, bad = np.ones(3), np.array([1.0, np.nan, 1.0])
    result = NS(grid=np.array([1.0, 2.0, 3.0]), kerma=bad, kermaLocal=one, damage=one,
                perReaction={2: (one, one, one), 16: (bad, one, None), 17: (bad, one, one)})
    with pytest.raises(ArithmeticError, match=r"between 2 and 2 eV \(MT16\)"):
        H._requireFinite(result, {2: one, 16: one, 17: np.array([0.0, 0.0, 1.0])})


def test_an_elastic_whose_neutron_could_not_be_tabulated_says_so():
    from types import SimpleNamespace as NS
    E = np.array([1e3, 2e6])
    result = H.heatingOf(NS(reactions=[NS(ENDF_MT=2, outputChannel=NS(Q=NS(value=0.0), products=[]))]),
                         E, {2: np.ones(2)}, awr=176.4, Z=72)
    np.testing.assert_array_equal(result.kerma, E)
    assert any(note.startswith("MT2: a neutron leaves") for note in result.notes)


def test_capture_cascade_does_not_take_two_body_recoil_branch():
    from types import SimpleNamespace as NS
    photon = NS(pid="photon", distribution=NS(forms={"eval": m.Uncorrelated()}))
    evaluation = NS(reactions=(), findReactionByENDF_MT=lambda mt: NS(outputChannel=NS(products=[photon])))
    from kika.processing.heating_ledger import Boost
    assert H._twoBodyCapture([(photon,m.Uncorrelated())], evaluation, Boost(np.array([1.]), 55.), 55., 7e6) is None


def test_histogram_joint_cm_mean_retains_constant_density_and_angle_in_each_bin():
    spectra=[];angular=[]
    for E,scale in ((100.,1.),(200.,2.)):
        x=np.array([0.,10.,20.])*scale
        spectra.append(m.Xs_pdf_cdf1d(xs=x,pdf=np.array([2.,1.,0.])/(30*scale),
            cdf=np.array([0.,2./3.,1.]),interpolation=m.Interpolation.flat,outerDomainValue=E))
        children=[_table([-1.,1.],[.5-1.5*mu,.5+1.5*mu],e) for e,mu in zip(x,(.2,-.3,0.))]
        angular.append(m.XYs2d(function1ds=children,interpolation=m.Interpolation.flat,outerDomainValue=E))
    form=m.EnergyAngularMC(energy=m.XYs2d(function1ds=spectra,interpolationQualifier=m.InterpolationQualifier.unitBase),
        energyAngular=m.XYs3d(function2ds=angular),productFrame=m.Frame.centerOfMass)
    grid=np.array([100.,150.,200.]);scale=grid/100.
    cm=(2*50+150)/30*scale
    cross=(2*.2*10**1.5-.3*(20**1.5-10**1.5))*2/3/30*np.sqrt(scale)
    expected=cm+grid/9+2*np.sqrt(grid/9)*cross
    actual=H._meanEnergyOf(form,grid,H._Kinematics(A=2.,Q=0.))
    np.testing.assert_allclose(actual,expected,rtol=0.,atol=1e-12)
    from kika.hdf5.distributions import encodeCorrelated,decodeCorrelated
    decoded=decodeCorrelated(encodeCorrelated(form),m.Frame.centerOfMass)
    assert all(str(t.interpolation)=='flat' for t in decoded.energyAngular.function2ds)
    np.testing.assert_allclose(H._meanEnergyOf(decoded,grid,H._Kinematics(A=2.,Q=0.)),expected,rtol=0.,atol=1e-12)


def test_mf12_capture_uses_the_compound_recoil_and_the_primary_kick_at_each_energy(monkeypatch):
    from types import SimpleNamespace as NS
    A,binding=29.,6e6
    E=np.array([.0253,1e6,2e7])
    form=m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=2,energy=binding,atomicWeightRatio=A),productFrame=m.Frame.lab)
    p=NS(pid='photon',distribution=NS(forms={'MonteCarlo':form}))
    rx=NS(ENDF_MT=102,outputChannel=NS(Q=NS(value=binding),products=[p]))
    source=NS(provenance=NS(headerFields={'mf12':{'lo':1}}),outputChannel=NS(products=[]))
    evaluation=NS(reactions=(), findReactionByENDF_MT=lambda mt:source)
    monkeypatch.setattr(H,'_yield',lambda p,E:np.ones(len(E)))
    result=H.heatingOf(NS(reactions=[rx]),E,{102:np.ones(len(E))},awr=A,Z=14,evaluation=evaluation,kinematic=True)
    expected=_captureRecoil(E,A,binding,(binding+A*E/(A+1))**2)
    np.testing.assert_allclose(result.kerma,expected,rtol=1e-13)
    np.testing.assert_allclose(result.kinematicUpper[102],expected,rtol=1e-13)
    # One recoil: the kick at an isotropic angle to the compound's motion.
    np.testing.assert_allclose(result.damage,[_kicked(e,A,binding,binding+A*e/(A+1),14,H.displacementEnergy(14)) for e in E],rtol=1e-6)


def test_capture_whose_photon_is_given_in_the_centre_of_mass_is_two_bodies(monkeypatch):
    from types import SimpleNamespace as NS
    A, Z, Q, mean = 9., 26, 2.2e6, -0.2
    E, axes = np.array([.0253, 1e6, 2e7]), None
    angular = m.XYs2d(function1ds=[_table([-1., 1.], [.5 - 1.5 * mean, .5 + 1.5 * mean], e) for e in (1e-5, 2e7)])
    stated = m.Uncorrelated(angular=angular, energy=m.PrimaryGamma(value=Q, domainMin=1e-5, domainMax=2e7, axes=axes),
                            productFrame=m.Frame.centerOfMass)
    given = m.Uncorrelated(angular=angular, energy=m.DiscretePhotonEnergy(primaryFlag=2, energy=Q, atomicWeightRatio=A),
                           productFrame=m.Frame.lab)
    photon = lambda forms: NS(pid="photon", distribution=NS(forms=forms))                        # noqa: E731
    source = NS(provenance=NS(headerFields={}), outputChannel=NS(products=[photon({"eval": stated})]))
    monkeypatch.setattr(H, "_yield", lambda p, E: np.ones(len(E)))
    reaction = NS(ENDF_MT=102, outputChannel=NS(Q=NS(value=Q), products=[photon({"MonteCarlo": given})]))
    result = H.heatingOf(NS(reactions=[reaction]), E, {102: np.ones(3)}, awr=A, Z=Z,
                         evaluation=NS(reactions=(), findReactionByENDF_MT=lambda mt: source))
    inLab = _capturePhoton(E, A, Q)
    np.testing.assert_allclose(result.kerma, E + Q - inLab(mean), rtol=2e-7)
    mu = -1 + (np.arange(20000) + .5) * 1e-4
    damages = [H.lindhard(e + Q - inLab(mu[:, None])[:, i], Z, A + 1, Z, A, H.displacementEnergy(Z)) for i, e in enumerate(E)]
    np.testing.assert_allclose(result.damage, [np.mean((1 + 3 * mean * mu) * d) for d in damages], rtol=1e-4)


def _photonLines(energies, A):
    return [(object(), m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=e, atomicWeightRatio=A),
                                      productFrame=m.Frame.lab)) for e in energies]


def test_capture_damage_is_one_recoil_with_the_vector_sum_of_its_photons(monkeypatch):
    # Two photons of one energy e: the squared momentum of their sum is uniform on [0, 4e²].
    A, Z, e = 55., 26, 3e6
    ed = H.displacementEnergy(Z)
    monkeypatch.setattr(H, "_yield", lambda p, E: np.full(len(E), 2.0))
    grid = np.array([.0253, 1e3, 1e5, 1e6])
    got = H._captureDamage(_photonLines([e], A), grid, A, Z, ed, 0.)
    kicks = 2 * e * np.sqrt((np.arange(2000) + 0.5) / 2000)
    np.testing.assert_allclose(got, [np.mean([_kicked(E, A, 0., k, Z, ed, 200) for k in kicks]) for E in grid], rtol=3e-4)
    # Neither the photons one by one nor their mean recoil.
    apart = 2 * _kicked(.0253, A, 0., e, Z, ed)
    assert abs(got[0] / apart - 1) > 0.02


def test_capture_damage_of_a_spectrum_is_that_of_simulated_cascades(monkeypatch):
    A, Z, y = 196., 79, 2.6
    ed, lines = H.displacementEnergy(Z), np.array([6.2e6, 2.5e6, 0.3e6])
    share = np.array([0.3, 0.8, 1.5])
    photons = _photonLines(lines, A)
    rate = {id(p): v for (p, _), v in zip(photons, share)}
    monkeypatch.setattr(H, "_yield", lambda p, E: np.full(len(E), rate[id(p)]))
    grid = np.array([.0253, 1e4, 2e5])
    got = H._captureDamage(photons, grid, A, Z, ed, 6.5e6)
    rng, n = np.random.default_rng(5), 400_000
    number = 2 + (rng.random(n) < y - 2)
    momentum = np.zeros((n, 3))
    for k in range(3):
        e = np.where(number > k, rng.choice(lines, n, p=share / y), 0.0)
        c, phi = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
        momentum += e[:, None] * np.stack([np.sqrt(1 - c * c) * np.cos(phi), np.sqrt(1 - c * c) * np.sin(phi), c], 1)
    for E, value in zip(grid, got):
        square = (momentum[:, :2] ** 2).sum(1) + (momentum[:, 2] + np.sqrt(E * (E + 2 * H.NEUTRON_REST_ENERGY))) ** 2
        mass = (A + 1) * H.NEUTRON_REST_ENERGY - 6.5e6
        d = H.lindhard(square / (np.sqrt(mass ** 2 + square) + mass), Z, A + 1, Z, A, ed)
        assert abs(value - d.mean()) < 4 * d.std() / np.sqrt(n)


def test_capture_damage_does_not_depend_on_where_the_threshold_falls_in_a_bin(monkeypatch):
    # Two photons of one energy that only pass E_d when they are nearly parallel.
    A, Z = 177., 72
    ed, mass = H.displacementEnergy(Z), (A + 1) * H.NEUTRON_REST_ENERGY
    threshold = H._thresholdOf(ed, Z, A + 1, Z, A)
    e = 0.51 * np.sqrt(threshold * (threshold + 2 * mass))
    monkeypatch.setattr(H, "_yield", lambda p, E: np.full(len(E), 2.0))
    square = 4 * e * e * (np.arange(400_000) + 0.5) / 400_000
    exact = H.lindhard(square / (np.sqrt(mass ** 2 + square) + mass), Z, A + 1, Z, A, ed).mean()
    got = H._captureDamage(_photonLines([e], A), np.array([1e-3]), A, Z, ed, 0.)
    np.testing.assert_allclose(got, exact, rtol=1e-4)


def test_capture_damage_below_the_displacement_threshold_is_not_negative(monkeypatch):
    A, Z = 9.93, 4
    photons = _photonLines([3.7e5, 7.4e5], A)
    rate = {id(p): v for (p, _), v in zip(photons, (1.57, 1e-12))}
    monkeypatch.setattr(H, "_yield", lambda p, E: np.full(len(E), rate[id(p)]))
    got = H._captureDamage(photons, np.array([1e-5, .0253, 1.0]), A, Z, H.displacementEnergy(Z), 5e5)
    assert np.all(got >= 0.0) and np.all(got < 1e-3)


def test_capture_damage_without_photon_data_is_one_photon_of_all_the_energy(monkeypatch):
    A, Z, Q = 55., 26, 7.6e6
    ed, grid = H.displacementEnergy(Z), np.array([.0253, 1e5, 2e6])
    kick = H.Boost(grid, A).twoBody(Q, 0.)[1]
    alone = [_kicked(E, A, Q, k, Z, ed) for E, k in zip(grid, kick)]
    np.testing.assert_allclose(H._captureDamage([], grid, A, Z, ed, Q), alone, rtol=1e-6)
    monkeypatch.setattr(H, "_yield", lambda p, E: (E < 1e6).astype(float))
    lit = grid < 1e6
    got = H._captureDamage(_photonLines([2e6], A), grid, A, Z, ed, Q, lit=lit)
    np.testing.assert_allclose(got, [_kicked(E, A, Q, 2e6 if on else k, Z, ed) for E, k, on in zip(grid, kick, lit)], rtol=1e-5)


def test_a_capture_without_photons_leaves_a_recoil_and_the_rest_is_in_mt901_alone(monkeypatch):
    from types import SimpleNamespace as NS
    A,binding=2.,6e6;E=np.array([1e6,2e7+10])
    form=m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=2,energy=binding,atomicWeightRatio=A),productFrame=m.Frame.lab)
    multiplicity=NS(forms={},form=NS(domainMin=1e-5,domainMax=2e7))
    p=NS(pid='photon',multiplicity=multiplicity,distribution=NS(forms={'MonteCarlo':form}))
    rx=NS(ENDF_MT=102,outputChannel=NS(Q=NS(value=binding),products=[p]))
    source=NS(provenance=NS(headerFields={'mf12':{'lo':1}}),outputChannel=NS(products=[]))
    monkeypatch.setattr(H,'_yield',lambda p,E:(E<=2e7).astype(float))
    result=H.heatingOf(NS(reactions=[rx]),E,{102:np.ones(len(E))},awr=A,Z=1,
        evaluation=NS(reactions=(), findReactionByENDF_MT=lambda mt:source),kinematic=True)
    recoil=_captureRecoil(E,A,binding,H.Boost(E,A).twoBody(binding,0.)[1]**2)[1]
    assert result.kerma[1]==pytest.approx(recoil,rel=1e-13)
    assert result.kermaLocal[1]==pytest.approx(E[1]+binding,rel=1e-13)
    assert result.defect[102][1]==pytest.approx(E[1]+binding-recoil,rel=1e-13)
    assert any("no photons are given" in note and "2e+07 and 2e+07 eV" in note for note in result.notes)
    expected=E[1]/(A+1)+(binding+A*E[1]/(A+1))**2/(2*H.NEUTRON_REST_ENERGY*(A+1))
    assert result.kinematicUpper[102][1]==pytest.approx(expected,rel=1e-14)


@pytest.mark.parametrize("cover", (1.0, 0.9, 1.1, 0.0))
def test_a_capture_with_its_photons_on_mt3_recoils_from_their_spectrum(cover):
    from types import SimpleNamespace as NS
    A, binding = 110., 7e6
    E = np.array([.0253, 1e3])
    number = lambda y: m.Multiplicity(form=m.Constant1d(constant=y, domainMin_=0., domainMax_=2e7))
    line = lambda e: NS(forms={"MonteCarlo": m.Uncorrelated(  # noqa: E731
        energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=e, atomicWeightRatio=A), productFrame=m.Frame.lab)})
    products = [NS(pid="photon", multiplicity=number(y * cover), distribution=line(e)) for y, e in ((1., 4e6), (3., 1e6))]
    capture = NS(ENDF_MT=102, outputChannel=NS(Q=NS(value=binding), products=[]))
    suite = NS(reactions=[capture], sums=[NS(ENDF_MT=3, outputChannel=NS(Q=NS(value=0.), products=products))])
    sigma = {102: np.array([2., 3.]), 3: np.array([2., 3.])}
    result = H.heatingOf(suite, E, sigma, awr=A, Z=48)
    whole = H.Boost(E, A).twoBody(binding, 0.)[1] ** 2
    kicks = (E + binding) * (16. + 3.) / 7. * 1e6 if cover else whole
    recoil = _captureRecoil(E, A, binding, kicks)
    np.testing.assert_allclose(result.kerma, sigma[102] * recoil, rtol=1e-12)
    np.testing.assert_allclose(result.kermaLocal, sigma[102] * (E + binding), rtol=1e-12)
    np.testing.assert_allclose(result.defect[102] + result.defect[3], E + binding - recoil - cover * 7e6, rtol=1e-9)
    assert any("in MT901 and not in MT301" in note for note in result.notes) == (cover < 1.0)
    own = [NS(pid="photon", multiplicity=number(y), distribution=line(e)) for y, e in ((1., 4e6), (3., 1e6))] if cover else []
    capture.outputChannel.products = own
    alone = H.heatingOf(NS(reactions=[capture]), E, {102: sigma[102]}, awr=A, Z=48)
    np.testing.assert_allclose(result.damage, alone.damage, rtol=2.5e-4)  # E + Q against the 7 MeV of the lines


@pytest.mark.parametrize("name,shape", [("SimpleMaxwellianFission", 1.5), ("Evaporation", 2.)])
def test_analytic_emission_damage_retains_logarithmic_parameter_law(name, shape, monkeypatch):
    from scipy.special import gammainc
    theta = m.XYs1d(xs=[1e-5, 1.5e7, 3e7], ys=[1295500., 1492300., 1499835.],
                    interpolation=m.Interpolation.linlog)
    law = getattr(m, name)(U=m.PhysicalQuantity(-3e7, "eV"), theta=theta)
    form = m.Uncorrelated(energy=law, productFrame=m.Frame.lab)
    E = np.array([1e-5, 786.4939, 1e4, 1e6, 2e7, 3e7]); A = 238.
    # With an identity partition the angular cross term integrates to zero,
    # and the spectrum's first moment has a closed incomplete-gamma form.
    monkeypatch.setattr(H, "lindhard", lambda recoil, *args: recoil); monkeypatch.setattr(H, "_heating_native", None)  # the NumPy reference uses the stub
    t = theta.evaluate(E); upper = (E + 3e7) / t; n = H.NEUTRON_REST_ENERGY
    mean = shape * t * gammainc(shape+1, upper) / gammainc(shape, upper)
    square = shape * (shape+1) * t * t * gammainc(shape+2, upper) / gammainc(shape, upper)
    expected = (E * (E + 2*n) + square + 2*n * mean) / (2 * A * n)
    actual = H._emissionDamage(form, E, A, 92, 0.)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=.1)


def test_analytic_emission_damage_refuses_invalid_parameter_instead_of_zero():
    law = m.SimpleMaxwellianFission(U=m.PhysicalQuantity(-3e7, "eV"),
        theta=m.XYs1d(xs=[1., 2.], ys=[-1., -1.]))
    with pytest.raises(ValueError, match="positive theta"):
        H._emissionDamage(m.Uncorrelated(energy=law), np.array([1., 2.]), 238., 92, 25.)


def test_analytic_emission_damage_does_not_interpolate_across_zero_support(monkeypatch):
    from scipy.special import gammainc
    law = m.SimpleMaxwellianFission(U=m.PhysicalQuantity(1e6, "eV"),
        theta=m.XYs1d(xs=[1., 2e6], ys=[1e6, 1e6]))
    E = np.array([1e-5, 1e6, 1e6+1., 2e6])
    monkeypatch.setattr(H, "lindhard", lambda recoil, *args: recoil); monkeypatch.setattr(H, "_heating_native", None)  # the NumPy reference uses the stub
    actual = H._emissionDamage(m.Uncorrelated(energy=law), E, 238., 92, 0.)
    np.testing.assert_array_equal(actual[:2], [0., 0.])
    upper = (E[2:]-1e6)/1e6
    n = H.NEUTRON_REST_ENERGY
    mean, square = 1.5e6*gammainc(2.5, upper)/gammainc(1.5, upper), 3.75e12*gammainc(3.5, upper)/gammainc(1.5, upper)
    expected = (E[2:]*(E[2:] + 2*n) + square + 2*n*mean)/(2*238.*n)
    np.testing.assert_allclose(actual[2:], expected, rtol=2e-5, atol=.1)


@pytest.mark.parametrize("qualifier", [None, m.InterpolationQualifier.unitBase])
def test_photon_unit_base_maps_only_continuum_and_retains_line_mass(qualifier):
    first = m.Xs_pdf_cdf1d(xs=[10., 1., 3.], pdf=[.2, .4, .4], cdf=[.2, .2, 1.],
        numberOfDiscrete=1, outerDomainValue=10.)
    last = m.Xs_pdf_cdf1d(xs=[20., 2., 6.], pdf=[.4, .15, .15], cdf=[.4, .4, 1.],
        numberOfDiscrete=1, outerDomainValue=20.)
    form = m.Uncorrelated(energy=m.XYs2d(function1ds=[first, last],
        interpolationQualifier=qualifier), productFrame=m.Frame.lab)
    E = np.array([15.]); k = H._Kinematics(A=55., Q=0., awp=0.)
    # At the midpoint the continuum is uniform on [1.5, 4.5], mass .7;
    # the two unchanged lines carry mean mass .1 at 10 and .2 at 20.
    assert H._meanEnergyOf(form, E, k)[0] == pytest.approx(7.1, abs=1e-12)
    assert H._meanEnergyOf(form, E, k, moment=2)[0] == pytest.approx(96.825, abs=1e-12)
    from kika.hdf5.distributions import encodeContinuous, decodeContinuous
    decoded = decodeContinuous(encodeContinuous(form.energy))
    roundtrip = m.Uncorrelated(energy=decoded, productFrame=m.Frame.lab)
    assert H._meanEnergyOf(roundtrip, E, k)[0] == pytest.approx(7.1, abs=1e-12)


@pytest.mark.parametrize("name,shape", [("SimpleMaxwellianFission", 1.5), ("Evaporation", 2.)])
@pytest.mark.parametrize("power", [.5, 1, 2])
def test_analytic_energy_moments_against_normalized_adaptive_quadrature(name, shape, power):
    from scipy.integrate import quad
    theta = m.XYs1d(xs=[1., 1e8], ys=[1e5, 3e6], interpolation=m.Interpolation.linlog)
    law = getattr(m, name)(U=m.PhysicalQuantity(1., "eV"), theta=theta)
    E = np.array([1., 1.+1e-9, 2., 1e4, 1e6, 1e8])
    expected = [0.]
    for e in E[1:]:
        t = float(theta.evaluate(e)); top = law.upperBound(e); ratio = top/t
        # Scale to [0,1] for tiny support; otherwise split the independent
        # sqrt-energy quadrature where the exponential density is appreciable.
        if ratio < 1:
            norm = quad(lambda u: u**(shape-1)*np.exp(-ratio*u), 0, 1, epsabs=1e-12)[0]
            moment = top**power*quad(lambda u: u**(shape-1+power)*np.exp(-ratio*u), 0, 1, epsabs=1e-12)[0]/norm
        else:
            cuts = np.unique(np.r_[0., np.sqrt(ratio), 1., 2., 4., 8.])
            cuts = cuts[cuts <= np.sqrt(ratio)]
            def integral(p):
                return sum(quad(lambda v: v**(2*shape-1+2*p)*np.exp(-v*v), a, b, epsabs=1e-12)[0]
                           for a,b in zip(cuts[:-1], cuts[1:]))
            moment = t**power*integral(power)/integral(0)
        expected.append(moment)
    np.testing.assert_allclose(H._analyticSpectrumMoment(law, E, power), expected, rtol=2e-9, atol=1e-12)
    if power in (1,2):
        form = m.Uncorrelated(energy=law, productFrame=m.Frame.lab)
        np.testing.assert_allclose(H._meanEnergyOf(form, E, H._Kinematics(A=238., Q=0.), power), expected, rtol=2e-9, atol=1e-12)


@pytest.mark.parametrize("theta", [-1., float("nan"), float("inf")])
def test_analytic_energy_moments_refuse_invalid_active_theta(theta):
    law = m.Evaporation(U=m.PhysicalQuantity(0., "eV"),
                       theta=m.XYs1d(xs=[1., 2.], ys=[theta, theta]))
    with pytest.raises(ValueError, match="positive theta|non-finite"):
        H._analyticSpectrumMoment(law, np.array([1., 2.]), 1)


def test_analytic_energy_cm_isotropic_shift_and_unsupported_second_moment():
    law = m.Evaporation(U=m.PhysicalQuantity(0., "eV"),
                       theta=m.XYs1d(xs=[1., 1e8], ys=[1e6, 1e6]))
    form = m.Uncorrelated(energy=law, angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
    E = np.array([1., 1e5, 1e8]); k = H._Kinematics(A=55., Q=0.)
    expected = H._analyticSpectrumMoment(law, E, 1) + E/(k.A+1)**2
    np.testing.assert_allclose(H._meanEnergyOf(form, E, k), expected, rtol=1e-14)
    with pytest.raises(NotImplementedError, match="second moment"):
        H._meanEnergyOf(form, E, k, 2)


def test_mf6_capture_443_uses_independent_photon_kicks_and_the_compound_recoil():
    from types import SimpleNamespace as NS
    A = 55.; E = np.array([1., 1e5, 1e7]); binding = 2e6
    form = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=binding, atomicWeightRatio=A), productFrame=m.Frame.lab)
    product = NS(pid="photon", multiplicity=m.Multiplicity(form=m.Constant1d(constant=2.,domainMin_=0.,domainMax_=2e7)),
                 distribution=NS(forms={"MonteCarlo":form}))
    source = NS(provenance=NS(headerFields={"mf6":{"lct":1}}), outputChannel=NS(products=[]))
    reaction = NS(ENDF_MT=102,outputChannel=NS(Q=NS(value=5e6),products=[product]))
    result = H.heatingOf(NS(reactions=[reaction]),E,{102:np.ones(len(E))},awr=A,Z=26,
                        evaluation=NS(reactions=(), findReactionByENDF_MT=lambda mt:source),kinematic=True)
    expected = _captureRecoil(E, A, 5e6, 2 * binding ** 2)
    np.testing.assert_allclose(result.kinematicUpper[102],expected,rtol=1e-13)
    np.testing.assert_allclose(result.kerma,expected,rtol=1e-13)


@pytest.mark.parametrize("A,ed", [(1.,25.), (55.,40.), (238.,25.)])
def test_two_body_damage_splits_displacement_threshold_and_controls_interpolation(A,ed,monkeypatch):
    # An identity partition above ed gives an exact truncated uniform-recoil
    # integral. This checks threshold clipping without copying quadrature.
    monkeypatch.setattr(H,"lindhard",lambda recoil,*args:np.where(recoil>=ed,recoil,0.)); monkeypatch.setattr(H, "_heating_native", None)  # the NumPy reference uses the stub
    monkeypatch.setattr(H,"_thresholdOf",lambda target,*args:target)
    form=m.AngularTwoBody(angular=m.Isotropic2d(),productFrame=m.Frame.centerOfMass)
    from scipy.optimize import brentq
    activation=brentq(lambda e:_largestElasticRecoil(e,A)-ed,ed,ed*(A+1)**2,xtol=1e-9)
    E=np.unique(np.r_[activation*np.array([.999999,1.,1.000001,1.4]),np.geomspace(activation,1e8,17)])
    maximum=_largestElasticRecoil(E,A)
    expected=np.where((E>=activation)&(maximum>=ed),(maximum**2-ed**2)/(2*maximum),0.)
    actual=H._twoBodyDamage(form,E,A,0.,26,ed,elastic=True)
    np.testing.assert_allclose(actual,expected,atol=.02,rtol=2e-5)


@pytest.mark.parametrize("extent", ["below","above","mixed"])
def test_unit_base_held_spectrum_keeps_exact_incident_boost(extent):
    energy=m.XYs2d(function1ds=[_table([0.,1.],[1.,1.],10.),_table([0.,4.],[.5,0.],20.)],
                    interpolationQualifier=m.InterpolationQualifier.unitBase)
    angular=[]
    for E,width,mu in ((10.,1.,.2),(20.,4.,.1)):
        angular.append(m.XYs2d(function1ds=[_table([-1.,1.],[.5-1.5*mu,.5+1.5*mu],x) for x in (0.,width)],outerDomainValue=E))
    form=m.EnergyAngularMC(energy=energy,energyAngular=m.XYs3d(function2ds=angular),productFrame=m.Frame.centerOfMass)
    E={"below":np.array([1e-5,1.,9.]),"above":np.array([21.,100.,1e6]),"mixed":np.array([1e-5,1.,9.,21.,100.,1e6])}[extent]
    low=E<10.;mean=np.where(low,.5,4./3.);cross=np.where(low,.2*2./3.,.1*2.*8./15.)
    expected=mean+E/9.+2*np.sqrt(E/9.)*cross
    np.testing.assert_allclose(H._meanEnergyOf(form,E,H._Kinematics(A=2.,Q=0.)),expected,rtol=1e-14,atol=1e-12)


def test_fission_chances_use_common_aggregate_spectrum_once_without_double_counting(monkeypatch):
    from types import SimpleNamespace as NS
    form=object();neutron=NS(pid="n",distribution=NS(forms={"MonteCarlo":form}))
    def reaction(mt,products):return NS(ENDF_MT=mt,outputChannel=NS(Q=NS(value=0.),products=products))
    suite=NS(reactions=[reaction(19,[]),reaction(20,[])],sums=[reaction(18,[neutron])])
    calls=[]
    def emission(g,*args):
        assert g is form;calls.append(g);return np.array([123.,234.])
    monkeypatch.setattr(H,"_emissionDamage",emission)
    E=np.array([1.,2.]);xs={18:np.array([4.,2.]),19:np.array([1.,2.]),20:np.array([3.,0.])}
    result=H.heatingOf(suite,E,xs,awr=238.,Z=92)
    np.testing.assert_array_equal(result.damage,[4*123.,2*234.])
    assert len(calls)==1
    assert 18 not in result.perReaction


def test_inelastic_damage_keeps_both_sides_of_reaction_threshold(monkeypatch):
    A=55.;Q=-1e6;threshold=(A+1)/A*(-Q)
    monkeypatch.setattr(H,"lindhard",lambda recoil,*args:recoil); monkeypatch.setattr(H, "_heating_native", None)  # the NumPy reference uses the stub
    form=m.AngularTwoBody(angular=m.Isotropic2d(),productFrame=m.Frame.centerOfMass)
    E=np.array([threshold/10,np.nextafter(threshold,-np.inf),threshold,threshold+1.,2*threshold])
    n=H.NEUTRON_REST_ENERGY;rest=A*n-Q;s=(1+A)**2*n*n+2*A*n*E   # the mean recoil: the residual's energy in the CM, boosted
    own=np.maximum((s+rest**2-n*n)/(2*np.sqrt(s)),rest)
    expected=np.where(E>=threshold,own*(E+n+A*n)/np.sqrt(s)-rest,0.)
    np.testing.assert_allclose(H._twoBodyDamage(form,E,A,Q,26,0.,elastic=False),expected,atol=.02,rtol=2e-5)



def test_kalbach_mean_maps_continuum_and_keeps_sampled_parameters_on_source_support():
    energy=m.XYs2d(function1ds=[_table([0.,1.],[1.,1.],10.),_table([0.,4.],[.5,0.],20.)],interpolationQualifier=m.InterpolationQualifier.unitBase)
    rs=m.XYs2d(function1ds=[m.XYs1d(xs=[0.,1.],ys=[.2,.2],outerDomainValue=10.),m.XYs1d(xs=[0.,4.],ys=[.8,.8],outerDomainValue=20.)])
    aa=m.XYs2d(function1ds=[m.XYs1d(xs=[0.,1.],ys=[1.,1.],outerDomainValue=10.),m.XYs1d(xs=[0.,4.],ys=[2.,2.],outerDomainValue=20.)])
    form=m.KalbachMann(f=energy,r=rs,a=aa,productFrame=m.Frame.centerOfMass)
    E=np.array([15.]);cm=2.5*(.5+1/3)/2
    mu1=.2*(1/np.tanh(1.)-1.);mu2=.8*(1/np.tanh(2.)-.5)
    cross=np.sqrt(2.5)*(mu1*2/3+mu2*8/15)/2
    expected=cm+15/9+2*np.sqrt(15/9)*cross
    np.testing.assert_allclose(H._meanEnergyOf(form,E,H._Kinematics(A=2.,Q=0.)),[expected],atol=1e-10,rtol=1e-12)
    np.testing.assert_allclose(H._meanEnergyOf(form,E,H._Kinematics(A=2.,Q=0.,awp=0.)),[cm],atol=1e-12,rtol=1e-14)



def test_generated_mf6_recoil_uses_canonical_cm_moments_and_requires_missing_residual():
    from types import SimpleNamespace as NS
    energy=m.XYs2d(function1ds=[_table([0.,4.],[.25,.25],E) for E in (10.,20.)],interpolationQualifier=m.InterpolationQualifier.unitBase)
    angles=m.XYs3d(function2ds=[m.XYs2d(function1ds=[_table([-1.,1.],[.2,.8],x) for x in (0.,4.)],outerDomainValue=E) for E in (10.,20.)])
    form=m.EnergyAngularMC(energy=energy,energyAngular=angles,productFrame=m.Frame.centerOfMass)
    records=[{"zap":1,"law":1},{"zap":0,"law":1}]
    source=NS(provenance=NS(headerFields={"mf6":{"products":records}}))
    evaluation=NS(reactions=(), findReactionByENDF_MT=lambda mt:source)
    E=np.array([5.,10.,15.,20.,25.]);A=55.;k=H._Kinematics(A=A,Q=0.)
    cross=.2*2/3*2
    expected=E*A/(A+1)**2+2/A-2*np.sqrt(E)/(A+1)*cross
    np.testing.assert_allclose(H._generatedMF6Recoil(evaluation,16,form,E,k),expected,rtol=1e-12,atol=1e-14)
    records.append({"zap":2004,"law":0})
    assert H._generatedMF6Recoil(evaluation,16,form,E,k) is None



def test_zero_lower_unit_base_support_has_closed_incident_dependence():
    energy=m.XYs2d(function1ds=[_table([0.,1.],[1.,1.],10.),_table([0.,4.],[.5,0.],20.)],interpolationQualifier=m.InterpolationQualifier.unitBase)
    angular=[]
    for E,width,mu in ((10.,1.,.2),(20.,4.,.1)):
        angular.append(m.XYs2d(function1ds=[_table([-1.,1.],[.5-1.5*mu,.5+1.5*mu],x) for x in (0.,width)],outerDomainValue=E))
    form=m.EnergyAngularMC(energy=energy,energyAngular=m.XYs3d(function2ds=angular),productFrame=m.Frame.centerOfMass)
    E=np.linspace(10.,20.,101);fraction=(E-10)/10;width=1+3*fraction
    expected=width*((1-fraction)*.5+fraction/3)+E/9+2*np.sqrt(E/9*width)*((1-fraction)*.2*2/3+fraction*.1*8/15)
    np.testing.assert_allclose(H._meanEnergyOf(form,E,H._Kinematics(A=2.,Q=0.)),expected,rtol=2e-15,atol=1e-14)


@pytest.mark.parametrize("host", ("reaction", "sum", "sum without a section", "neither"))
def test_the_photons_of_mf13_are_the_production_of_the_tape_at_every_temperature(host):
    from types import SimpleNamespace as NS
    x = np.array([1e6, 2e6, 3e6])
    sigma, production = np.array([0., 1e-8, 1e-2]), np.array([0., 2e-4, 3e-2])
    own = m.XYs1d(xs=x, ys=sigma if host != "neither" else production)
    quotient = np.divide(production, own.ys, out=np.zeros(3), where=own.ys > 0)

    def reaction(forms, mf13=False):
        photon = NS(pid="photon", multiplicity=m.Multiplicity(form=m.XYs1d(xs=x, ys=quotient)))
        return NS(ENDF_MT=3, crossSection=NS(forms=forms), outputChannel=NS(products=[photon]),
                  provenance=NS(headerFields={"mf13": {}} if mf13 else {}))

    whole = reaction({"eval": own})
    stated = {"reaction": {"eval": own}, "sum": {"eval": m.Reference(href="/sum")},
              "sum without a section": {"eval": m.XYs1d(xs=x, ys=production)}, "neither": {"eval": own}}[host]
    given = NS(reactions=[], orphanProducts=[], findReactionByENDF_MT=lambda mt: whole)
    (given.reactions if host == "reaction" else given.orphanProducts).append(reaction(stated, mf13=True))
    out = NS(reactions=[NS(ENDF_MT=mt, outputChannel=None) for mt in (51, 103)], sums=[], orphanProducts=[])
    hung = reaction({"heated_294K": own})
    {"reaction": out.reactions, "neither": out.orphanProducts}.get(host, out.sums).append(hung)
    product = hung.outputChannel.products[0]
    E = np.linspace(0.9e6, 3e6, 64)
    # What the processing delivers is not what the reading divided by: here, a resonance the evaluation leaves to MF2.
    hot = 1e-3 + 1.0 / (1.0 + ((E - 1.7e6) / 5e4) ** 2)
    hot[-1] = 0.0
    now = {"reaction": {3: hot}, "sum": {3: hot}, "sum without a section": {51: 0.25 * hot, 103: 0.75 * hot}, "neither": {}}[host]
    token = H._PRODUCED.set(H._producedPhotons(out, given, E, now))
    try:
        section = H._sectionOn(out, given, hung, E, now)
        got = H._yield(product, E) * section
        dark = H._darkProduction([(product, None)], [NS(energy=1e6)], section)
    finally:
        H._PRODUCED.reset(token)
    tape = np.interp(E, x, production, left=0.0)
    lit = np.ones(len(E), dtype=bool)
    lit[-1] = host == "neither"
    np.testing.assert_allclose(got[lit], tape[lit], rtol=1e-12)
    np.testing.assert_allclose(dark, np.where(lit, 0.0, 1e6 * tape), rtol=1e-12)
    said = H._darkNotes({105: dark}, np.full(len(E), 1e5), E)
    assert (len(said) == 1 and "MT105" in said[0]) == (host != "neither")
    token = H._PRODUCED.set({id(product): (tape, section)})
    try:
        cold, hot, above = (H._productionNotes(out, T) for T in (0.0, 293.6, 4000.0))
    finally:
        H._PRODUCED.reset(token)
    assert cold == [] and "MT3 " in hot[0] and "less than 2e-4" in hot[0] and "only known up to 3000 K" in above[0]


@pytest.mark.tape
@pytest.mark.slow
def test_the_production_of_mf13_hardly_needs_the_doppler_broadening(monkeypatch):
    """F-19 has the worst MT301 of the 44 evaluations with MF13, away from the steps of the production."""
    from pathlib import Path

    from kika._nuclear_data import nuclear_data
    from kika.endf.process import ProcessingPlan, process_endf
    from kika.processing import heating_grid
    from kika.processing.doppler import DopplerContext, DopplerOptions, SupportPolicy
    from kika.processing.doppler.core import evaluate_broadened, prepare_curve

    path = (nuclear_data("endf") or Path("missing")) / "jendl5/n_009-F-019.dat"
    if not path.exists():
        pytest.skip(f"{path} not available")
    given, compute, seen = H._producedPhotons, heating_grid.heatingOnGrid, []

    def gas(production, grid, awr, T):
        cuts = np.flatnonzero(np.diff(np.log(np.maximum(production, 1e-300))) > 5.0) + 1  # each stretch between steps
        out = np.array(production)
        for part in np.split(np.arange(len(grid)), cuts):
            if len(part) > 1 and np.any(production[part] > 0):
                curve = prepare_curve(((grid[part], production[part]),), context=DopplerContext(awr), source_temperature=0.0,
                                      support=SupportPolicy("two_point", "constant"), negative_policy="preserve_signed")
                out[part] = evaluate_broadened(curve, grid[part], temperature=T,
                                               options=DopplerOptions(rtol=1e-5, atol=1e-14)).values
        return out

    def both(suite, grid, sigma, **options):
        as_given = compute(suite, grid, sigma, **{**options, "kept": None})
        T = options["temperature"]
        if T:
            points = as_given[0]
            cross = {mt: np.interp(points, grid, v) for mt, v in sigma.items()}
            pick = {k: v for k, v in options.items() if k not in ("kept", "tolerance")}
            with monkeypatch.context() as patch:
                patch.setattr(H, "_producedPhotons", lambda *a: {
                    key: (gas(made, points, options["awr"], T), section) for key, (made, section) in given(*a).items()})
                hot = H.heatingOf(suite, points, cross, **{**pick, "workers": 1})
            cold = as_given[2]
            here = points < 1.9e7
            seen.append([float(np.max(np.abs(getattr(cold, q) - getattr(hot, q))[here] / np.abs(getattr(hot, q))[here]))
                         for q in ("kerma", "kermaLocal")])
        return as_given

    monkeypatch.setattr(heating_grid, "heatingOnGrid", both)
    process_endf(str(path), ProcessingPlan(temperatures=(293.6, 3000.0), heating=True, workers=1, urr=False))
    assert len(seen) == 2 and all(0 < heat < 2e-4 and local < 1e-12 for heat, local in seen), seen


def test_what_the_photons_of_a_sum_do_not_cover_is_uncovered_once():
    one = np.ones(4)
    sigma = {51: 2. * one, 91: one, 107: one, 18: one, 4: 3. * one, 3: 5. * one}
    left = {51: 3. * one, 91: 4. * one, 107: -1. * one, 18: 7. * one}  # 10 eV-barn under MT4, 7 more under MT3
    lumps = {4: np.array([0., 1., 5., 1.]), 3: np.array([1., 0., 1., 4.])}
    photons = {**{mt: 0. * one for mt in left}, **lumps}
    got = H._uncovered(lumps, H._lumpMembers(lumps, {}), sigma, left, photons)
    np.testing.assert_allclose(got[4], [0., 7., 0., 0.])  # its photons carry 3 and 15
    np.testing.assert_allclose(got[3], [17. - 5., 0., 7. - 5., 0.])
    few = H._uncovered(lumps, H._lumpMembers(lumps, {}), sigma, left, {**photons, 91: 1e-3 * one})
    np.testing.assert_allclose(few[4], got[4])  # a few photons of its own do not take a reaction out of the sum
    alone = H._uncovered({3: lumps[3]}, H._lumpMembers({3: lumps[3]}, {}), sigma, left, {**photons, 18: one})
    np.testing.assert_allclose(alone[3], [10. - 5., 0., 10. - 5., 0.])  # fission has photons of its own


@pytest.mark.parametrize("cover", (0.0, 0.4, 1.0, 1.3))
def test_a_level_keeps_in_mt901_what_the_photons_of_mt3_do_not_carry(cover):
    from types import SimpleNamespace as NS
    A, level, E = 55.45, 1e6, np.array([2e6, 5e6])
    law = m.AngularTwoBody(angular=m.XYs2d(function1ds=[m.XYs1d(xs=[-1., 1.], ys=[.5, .5], outerDomainValue=e) for e in (1e6, 2e7)]))
    neutron = NS(pid="n", multiplicity=m.Multiplicity(form=m.Constant1d(constant=1., domainMin_=0., domainMax_=2e7)),
                 distribution=NS(forms={"MonteCarlo": law}))
    line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=level, atomicWeightRatio=A), productFrame=m.Frame.lab)
    photon = NS(pid="photon", distribution=NS(forms={"MonteCarlo": line}),
                multiplicity=m.Multiplicity(form=m.Constant1d(constant=cover, domainMin_=0., domainMax_=2e7)))
    suite = NS(reactions=[NS(ENDF_MT=51, outputChannel=NS(Q=NS(value=-level), products=[neutron]))],
               sums=[NS(ENDF_MT=3, outputChannel=NS(Q=NS(value=0.), products=[photon]))])
    cross = 2. * np.ones(2)
    result = H.heatingOf(suite, E, {51: cross, 3: cross}, awr=A, Z=26, qm={51: 0.})
    np.testing.assert_allclose(result.kermaLocal - result.kerma, 2. * level, rtol=1e-9)
    np.testing.assert_allclose(result.uncovered[3], 2. * level * (1. - cover if 0 < cover < 1 else 0.), atol=1e-3)
    parts = result.partialsOf({51: cross, 3: cross}, (901, 446), local=True)
    np.testing.assert_allclose(parts[901], result.kermaLocal, rtol=1e-12)
    np.testing.assert_allclose(parts[446], result.damage, rtol=1e-12)
    assert any(note.startswith("MT3: its photons do not reach") for note in result.notes) == (cover == 0.4)
    over = [note for note in result.notes if "MT901 leaves the excess out" in note]
    assert len(over) == (cover == 1.3) and all("the photons stated on MT3" in note for note in over)


@pytest.mark.parametrize("own", (True, False))
def test_fission_leaves_its_fragments_and_its_photons_are_counted_once(own):
    # MT3 states photons that reactions closed by balance (MT28) share. Where fission states
    # none, they include fission's, of which EGP says how many.
    from types import SimpleNamespace as NS
    E = np.array([1e6, 1e7]); one = np.ones(len(E))

    def line(energy, count, mode="prompt"):
        form = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=energy, atomicWeightRatio=239.),
                              productFrame=m.Frame.lab)
        return NS(pid="photon", provenance=NS(attributes={"emission_mode": mode}),
                  multiplicity=m.Multiplicity(form=m.Constant1d(constant=count, domainMin_=0., domainMax_=2e7)),
                  distribution=NS(forms={"MonteCarlo": form}))

    def term(value):
        return m.Polynomial1d(coefficients=np.array([value]), domainMin_=0., domainMax_=2e7)

    release = m.FissionEnergyRelease(label="MonteCarlo", promptProductKE=term(1.7e8), promptGammaEnergy=term(7e6),
                                     delayedBetaEnergy=term(6e6), delayedGammaEnergy=term(5e6))
    chance = NS(ENDF_MT=19, outputChannel=NS(Q=NS(value=2e8), products=[]))
    photons = [line(1e6, 6.), line(4e5, 3., "delayed")] if own else []
    fission = NS(ENDF_MT=18, outputChannel=NS(Q=NS(value=2e8), products=photons,
                 fissionFragmentData=NS(fissionEnergyReleases=[release])))
    balance = NS(ENDF_MT=28, outputChannel=NS(Q=NS(value=1e6), products=[]))
    nonelastic = NS(ENDF_MT=3, outputChannel=NS(Q=NS(value=0.), products=[line(5e5, 32.)]))
    suite = NS(reactions=[balance], fissionComponents=[chance], sums=[fission, nonelastic])
    result = H.heatingOf(suite, E, {28: 40 * one, 19: 2 * one, 18: 2 * one, 3: one}, awr=239., Z=94)
    np.testing.assert_allclose(result.fissionKerma, 2 * 1.7e8 * one, rtol=1e-14)
    np.testing.assert_allclose(result.fissionKermaLocal, 2 * (1.7e8 + 7e6) * one, rtol=1e-14)
    np.testing.assert_allclose(result.kerma, 40 * (E + 1e6) - (1.6e7 if own else 1.6e7 - 2 * 7e6), rtol=1e-12)
    np.testing.assert_allclose(result.defect[18], 1e6 if own else 7e6, rtol=1e-12)
    np.testing.assert_allclose(result.kermaLocal, 40 * (E + 1e6), rtol=1e-12)
    assert 18 not in result.photonEnergy

    # Without the release only fission above 20 MeV leaves an MT301 to give.
    del fission.outputChannel.fissionFragmentData
    for sigma, complete in ((one, False), (np.array([0., 0.]), True)):
        got = H.heatingOf(suite, E, {28: 40 * one, 19: sigma, 18: sigma, 3: one}, awr=239., Z=94)
        assert got.complete is complete and got.fissionKerma is None
    high = H.heatingOf(suite, 2.5 * E + 1.9e7, {28: 40 * one, 19: np.array([0., 1.]), 18: np.array([0., 1.]), 3: one},
                       awr=239., Z=94)
    assert high.complete and high.fissionWithoutHeat == 2.15e7
    fission.outputChannel.fissionFragmentData = NS(fissionEnergyReleases=[release])

    # The sum's own cross section, when MF3 does not give it, has fission once.
    fission.outputChannel.products = photons
    whole = NS(reactions=[balance, fission], fissionComponents=[], sums=[nonelastic])
    rebuilt = H.heatingOf(whole, E, {28: 40 * one, 18: 2 * one}, awr=239., Z=94)
    np.testing.assert_allclose(rebuilt.photonCross[3], 42 * one, rtol=1e-14)


def test_heavy_tabulation_is_done_once_per_form_and_forgotten_with_it(monkeypatch):
    import gc
    from kika.processing import tabulation as T
    from kika.processing.tabulation import TabulationContext
    calls = []

    def tabulate(form, context):
        calls.append(context.mt)
        if context.mt == 2:
            raise ValueError("no such law")
        return ("table", context.mt)

    monkeypatch.setattr(T, "tabulateDistribution", tabulate)
    form = m.Uncorrelated()
    first = TabulationContext(awr=55., zaTarget=26056, mt=103, Q=0., pid="H1", zaEmitted=1001)
    assert H._tabulateHeavy(form, first) == H._tabulateHeavy(form, first) == ("table", 103)
    assert calls == [103]
    failing = TabulationContext(awr=55., zaTarget=26056, mt=2, Q=0., pid="H1", zaEmitted=1001)
    for _ in range(2):
        with pytest.raises(ValueError, match="no such law"):
            H._tabulateHeavy(form, failing)
    assert calls == [103, 2]
    key = id(form)
    assert key in H._HEAVY_TABULATIONS
    del form
    gc.collect()
    assert key not in H._HEAVY_TABULATIONS


def test_a_capture_is_lit_by_any_of_its_photons_not_the_last():
    """Cl-35 MT102's last MF12 subsection starts at 100 keV; below it the
    others still emit, so the capture Q is not deposited there."""
    from types import SimpleNamespace as NS
    A,binding=34.,8e6;E=np.array([.0253,1e3,5e5])
    def photon(lo,hi):
        function=m.XYs1d(xs=[lo,hi],ys=[1.,1.])
        form=m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0,energy=binding,atomicWeightRatio=A),productFrame=m.Frame.lab)
        return NS(pid='photon',multiplicity=NS(forms={'eval':function},form=function),distribution=NS(forms={'MonteCarlo':form}))
    rx=NS(ENDF_MT=102,outputChannel=NS(Q=NS(value=binding),products=[photon(1e-5,1e5),photon(1e5,2e7)]))
    source=NS(provenance=NS(headerFields={'mf12':{'lo':1}}),outputChannel=NS(products=[]))
    result=H.heatingOf(NS(reactions=[rx]),E,{102:np.ones(len(E))},awr=A,Z=17,evaluation=NS(reactions=(), findReactionByENDF_MT=lambda mt:source))
    expected=_captureRecoil(E,A,binding,binding**2)
    np.testing.assert_allclose(result.kerma,expected,rtol=1e-12)


def test_an_mf6_capture_keeps_the_compound_recoil():
    """The compound nucleus carries E/(A+1) whatever file states the
    photons; HEATR's tabsq6 drops it for MF6 and keeps it for MF12."""
    from types import SimpleNamespace as NS
    A,binding=34.,8e6;E=np.array([.0253,2.24e4,1e6])
    form=m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0,energy=binding,atomicWeightRatio=A),productFrame=m.Frame.lab)
    function=m.XYs1d(xs=[1e-5,2e7],ys=[1.,1.])
    p=NS(pid='photon',multiplicity=NS(forms={'eval':function},form=function),distribution=NS(forms={'MonteCarlo':form}))
    rx=NS(ENDF_MT=102,outputChannel=NS(Q=NS(value=binding),products=[p]))
    source=NS(provenance=NS(headerFields={'mf6':True}),outputChannel=NS(products=[]))
    result=H.heatingOf(NS(reactions=[rx]),E,{102:np.ones(len(E))},awr=A,Z=17,evaluation=NS(reactions=(), findReactionByENDF_MT=lambda mt:source))
    expected=_captureRecoil(E,A,binding,binding**2)
    np.testing.assert_allclose(result.kerma,expected,rtol=1e-12)


def test_displacement_models_follow_nordlund():
    # N_d = 0 below E_d, 1 up to 2E_d/0.8, 0.8 T/(2E_d) xi above; arc-dpa's xi
    # tends to c at high damage energy (b < 0), so arc/NRT -> c.
    nrt = H.DisplacementModel("nrt", 40.0)
    arc = H.displacementModels(26, 40.0)["arc-dpa"]
    assert (arc.ed, arc.b, arc.c) == (40.0, -0.568, 0.286)
    T = np.array([10., 39.999, 40., 99.9, 100., 1e3, 1e8])
    np.testing.assert_array_equal(nrt.count(T)[:5], [0, 0, 1, 1, 0.8 * 100 / 80])
    np.testing.assert_allclose(nrt.count(T)[5:], 0.8 * T[5:] / 80, rtol=1e-15)
    assert arc.count(np.array([100.]))[0] == pytest.approx(1.0)       # xi(2E_d/0.8) = 1
    assert arc.count(np.array([1e8]))[0] / nrt.count(np.array([1e8]))[0] == pytest.approx(0.286, rel=2e-2)
    assert set(H.displacementModels(92, 39.0)) == {"nrt"}
    assert set(H.displacementModels(74, 90.0)) == {"nrt", "arc-dpa"}
    assert H.displacementModels(74, 90.0)["arc-dpa"].ed == 70.0       # its own E_d


def test_displacements_reach_the_quadrature_threads():
    # A pool thread does not inherit a context variable: with threads, the model
    # must still be the one the caller set (else it silently counts MT444).
    form = m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
    E = np.geomspace(1e3, 1e7, 24)
    token = H._DISPLACEMENTS.set(H.DisplacementModel("nrt", 40.0))
    try:
        one = H._twoBodyDamage(form, E, 55.4, 0., 26, 40.0, elastic=True)
        threads = H._energyThreads.set(4)
        try:
            four = H._twoBodyDamage(form, E, 55.4, 0., 26, 40.0, elastic=True)
        finally:
            H._energyThreads.reset(threads)
    finally:
        H._DISPLACEMENTS.reset(token)
    damage = H._twoBodyDamage(form, E, 55.4, 0., 26, 40.0, elastic=True)
    np.testing.assert_array_equal(one, four)
    assert np.all(one[-5:] < damage[-5:] / 10)     # displacements, not eV


def test_heating_result_carries_nrt_and_arc_dpa():
    from types import SimpleNamespace as NS
    form = m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
    n = NS(pid="n", distribution=NS(forms={"MonteCarlo": form}), multiplicity=None)
    rx = NS(ENDF_MT=2, outputChannel=NS(Q=NS(value=0.), products=[n]))
    E = np.array([1e4, 1e6])
    assert H.heatingOf(NS(reactions=[rx]), E, {2: np.array([3., 2.])}, awr=55.4, Z=26).displacements == {}
    result = H.heatingOf(NS(reactions=[rx]), E, {2: np.array([3., 2.])}, awr=55.4, Z=26, displacements=True)
    assert set(result.displacements) == {"nrt", "arc-dpa"}
    nrt, arc = result.displacements["nrt"], result.displacements["arc-dpa"]
    np.testing.assert_array_equal(nrt, np.array([3., 2.]) * result.displacementsPerReaction["nrt"][2])
    assert np.all(arc < nrt) and np.all(arc > 0.2 * nrt)
    assert any("arc-dpa with E_d = 40 eV" in note for note in result.notes)


def test_what_is_kept_gives_the_next_grid_the_same_numbers():
    from types import SimpleNamespace as NS
    angular = m.XYs2d(function1ds=[_table([-1., 0., 1.], [.3, .5, .7], 1e3), _table([-1., 1.], [.5, .5], 2e7)])
    form = m.AngularTwoBody(angular=angular, productFrame=m.Frame.centerOfMass)
    n = NS(pid="n", distribution=NS(forms={"MonteCarlo": form}), multiplicity=None)
    suite = NS(reactions=[NS(ENDF_MT=mt, outputChannel=NS(Q=NS(value=Q), products=[n])) for mt, Q in ((2, 0.), (51, -8e5))])
    first, second = np.geomspace(1e2, 2e7, 30), np.geomspace(1e2, 2e7, 77)
    options = dict(awr=55.4, Z=26, displacements=True)
    sigma = lambda E: {2: np.full(len(E), 3.), 51: np.where(E > 9e5, 1., 0.)}                  # noqa: E731
    alone, kept = H.heatingOf(suite, second, sigma(second), **options), {}
    H.heatingOf(suite, first, sigma(first), kept=kept, **options)
    count = len(kept)
    assert count
    again = H.heatingOf(suite, second, sigma(second), kept=kept, **options)
    assert len(kept) == count
    np.testing.assert_array_equal(again.damage, alone.damage)
    np.testing.assert_array_equal(again.kerma, alone.kerma)
    for name, values in alone.displacements.items():
        np.testing.assert_array_equal(again.displacements[name], values)


def test_the_damage_energy_is_the_same_with_and_without_the_displacements():
    from types import SimpleNamespace as NS
    angular = m.XYs2d(function1ds=[_table([-1., 0., 1.], [.3, .5, .7], 1e3), _table([-1., 1.], [.5, .5], 2e7)])
    form = m.AngularTwoBody(angular=angular, productFrame=m.Frame.centerOfMass)
    n = NS(pid="n", distribution=NS(forms={"MonteCarlo": form}), multiplicity=None)
    suite, E = NS(reactions=[NS(ENDF_MT=2, outputChannel=NS(Q=NS(value=0.), products=[n]))]), np.geomspace(1e2, 2e7, 77)
    alone, both = (H.heatingOf(suite, E, {2: np.full(77, 3.)}, awr=55.4, Z=26, displacements=d) for d in (False, True))
    np.testing.assert_array_equal(alone.damage, both.damage)
    assert not alone.displacements and both.displacements


def test_the_joint_two_body_quadrature_reproduces_the_separate_passes():
    # MT444 within its own tolerance of the separate quadrature (.01 eV + 1e-5),
    # the displacements within DISPLACEMENT_RTOL of their own passes.
    angular = m.XYs2d(function1ds=[_table([-1., 0., 1.], [.3, .5, .7], 1e3), _table([-1., 1.], [.5, .5], 2e7)])
    form = m.AngularTwoBody(angular=angular, productFrame=m.Frame.centerOfMass)
    E = np.geomspace(1e2, 2e7, 40); A, Z, ed = 55.454, 26, 40.0
    models = tuple(H.displacementModels(Z, ed).values())
    separate = H._twoBodyDamage(form, E, A, 0., Z, ed, elastic=True)
    joint = H._twoBodyDamageJoint(form, E, A, 0., Z, ed, True, models)
    assert np.all(np.abs(joint[:, 0] - separate) <= .02 + 2e-5 * np.abs(separate))
    for k, model in enumerate(models):
        token = H._DISPLACEMENTS.set(model)
        try:
            own = H._twoBodyDamage(form, E, A, 0., Z, ed, elastic=True)
        finally:
            H._DISPLACEMENTS.reset(token)
        assert np.all(np.abs(joint[:, 1 + k] - own) <= 1e-6 + 3e-4 * np.abs(own)), model.name


def _dense_recoil(E, A, mp, M, zr, Z, spectrum, angular, cm):
    """The reference: ``∫∫ p(E') p(mu|E') df(E_R) dE' dmu`` by adaptive quadrature (lin-lin p(E'))."""
    from scipy import integrate

    xs, ps = (np.asarray(v, dtype=float) for v in spectrum)
    norm = np.trapezoid(ps, xs)

    def f(mu, e):
        er = _exactRecoil(E, A, mp * H.NEUTRON_REST_ENERGY, M * H.NEUTRON_REST_ENERGY, e, mu, cm)
        return np.interp(e, xs, ps) / norm * float(angular(e, mu)) * float(H.lindhard(np.array(er), zr, M, Z, A, 0.0))

    return integrate.dblquad(f, xs[0], xs[-1], -1.0, 1.0, epsrel=1e-11)[0]


@pytest.mark.parametrize("frame", [m.Frame.centerOfMass, m.Frame.lab])
def test_one_particle_recoil_integrates_the_particles_joint_energy_angle_law(frame):
    # A proton emitted with a triangular spectrum on [0, 8 MeV] whose angular
    # slope changes with E' (forward at the top of the spectrum): the recoil of
    # the residual, by momentum conservation, against a brute-force integral.
    A, Z, E0 = 59.35, 28, 14e6
    top = 8e6
    energy = m.XYs2d(function1ds=[_table([0., top], [2. / top, 0.], E0)])
    slopes = (0.0, 0.6)
    children = [_table([-1., 1.], [.5 - .5 * s, .5 + .5 * s], x) for x, s in zip((0., top), slopes)]
    form = m.EnergyAngularMC(energy=energy, energyAngular=m.XYs3d(function2ds=[
        m.XYs2d(function1ds=children, outerDomainValue=E0)]), productFrame=frame)
    k = H._Kinematics(A=A, Q=0., awp=H.PARTICLE_MASS_RATIO["p"])
    M = A + 1.0 - k.awp
    got = H._recoilDamage(form, np.array([E0]), k, Z - 1, M, Z, A, 0.0)[0]
    slope = lambda e, mu: (0.5 + 0.5 * (slopes[0] + (slopes[1] - slopes[0]) * e / top) * mu)
    want = _dense_recoil(E0, A, k.awp, M, Z - 1, Z, ([0., top], [2. / top, 0.]), slope,
                         frame == m.Frame.centerOfMass)
    assert got == pytest.approx(want, rel=1e-6)


def test_one_particle_recoil_is_the_same_for_each_way_of_stating_isotropy():
    A, Z, E0, top = 26.0, 13, 10e6, 6e6
    k = H._Kinematics(A=A, Q=0., awp=H.PARTICLE_MASS_RATIO["a"])
    M, zr = A + 1.0 - k.awp, Z - 2
    spectrum = lambda: m.XYs2d(function1ds=[_table([0., top], [1. / top, 1. / top], E0)])
    flat = m.XYs3d(function2ds=[m.XYs2d(function1ds=[_table([-1., 1.], [.5, .5], x) for x in (0., top)],
                                        outerDomainValue=E0)])
    joint = m.EnergyAngularMC(energy=spectrum(), energyAngular=flat, productFrame=m.Frame.centerOfMass)
    uncorrelated = m.Uncorrelated(energy=spectrum(), angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
    grid = np.array([E0])
    a = H._recoilDamage(joint, grid, k, zr, M, Z, A, 0.0)[0]
    b = H._recoilDamage(uncorrelated, grid, k, zr, M, Z, A, 0.0)[0]
    want = _dense_recoil(E0, A, k.awp, M, zr, Z, ([0., top], [1. / top, 1. / top]),
                         lambda e, mu: .5, True)
    assert a == pytest.approx(want, rel=1e-6)
    assert b == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("slope", [None, 0.0, 0.6])
def test_a_charged_levels_residual_recoils_with_the_particles_momentum(slope):
    from scipy.integrate import quad

    A, Z, E0 = 57.44, 28, 5e6
    k = H._Kinematics(A=A, Q=4e5, awp=H.PARTICLE_MASS_RATIO["p"])
    M, zr = A + 1.0 - k.awp, Z - 1
    level = m.LevelEnergy(threshold=-(A + 1) / A * 4e5, massRatio=A / (A + 1) * M / (M + k.awp))
    if slope is None:
        angular, slope = m.Isotropic2d(), 0.0
    else:
        density = [(1 - slope) / 2, (1 + slope) / 2]
        angular = m.XYs2d(function1ds=[_table([-1., 1.], density, x) for x in (1e-5, 2e7)])
    form = m.Uncorrelated(energy=level, angular=angular, productFrame=m.Frame.centerOfMass)
    got = H._recoilDamage(form, np.array([E0]), k, zr, M, Z, A, 40.0)[0]
    n = H.NEUTRON_REST_ENERGY
    mass, rest, s = k.awp * n, M * n - k.Q, (1 + A) ** 2 * n * n + 2 * A * n * E0
    e = (s + mass ** 2 - rest ** 2) / (2 * np.sqrt(s)) - mass
    want = quad(lambda mu: float(H.lindhard(_exactRecoil(E0, A, mass, rest, e, np.array([mu]), True), zr, M, Z, A, 40.0)[0])
                * (1 + slope * mu) / 2, -1, 1, epsabs=0, epsrel=1e-12, limit=200)[0]
    assert got == pytest.approx(want, rel=1e-6)


def _section(products):
    from types import SimpleNamespace as NS
    return NS(ENDF_MT=649, outputChannel=NS(products=products))


def _product(pid, form):
    from types import SimpleNamespace as NS
    return NS(pid=pid, distribution=NS(forms={"eval": form}),
              multiplicity=NS(form=NS(evaluate=lambda grid: np.ones(len(grid)))))


def test_a_section_without_its_residual_gets_heatrs_one_particle_recoil(monkeypatch):
    from types import SimpleNamespace as NS
    import kika.nuclear_data.model.endf_conversion as conversion

    A, Z, E0, top = 59.35, 28, 14e6, 8e6
    energy = m.XYs2d(function1ds=[_table([0., top], [1. / top, 1. / top], E0)])
    angles = m.XYs3d(function2ds=[m.XYs2d(function1ds=[_table([-1., 1.], [.5, .5], x) for x in (0., top)],
                                          outerDomainValue=E0)])
    proton = m.EnergyAngularMC(energy=energy, energyAngular=angles, productFrame=m.Frame.centerOfMass)
    monkeypatch.setattr(H, "_tabulateHeavy", lambda form, context: form)
    monkeypatch.setattr(conversion, "reactionQI", lambda source, evaluation: 0.0)
    grid = np.array([E0])
    k = H._Kinematics(A=A, Q=0., awp=H.PARTICLE_MASS_RATIO["p"])
    own = H._particleDamage(proton, grid, k, 1, k.awp, Z, A, 40.0)
    recoil = H._recoilDamage(proton, grid, k, Z - 1, A + 1.0 - k.awp, Z, A, 40.0)
    assert recoil[0] > 50 * own[0]                         # the recoil is the damage

    def run(products):
        source = _section(products)
        evaluation = NS(reactions=(), findReactionByENDF_MT=lambda mt: source, PoPs=None)
        notes = []
        out = H._heavyProducts(source, evaluation, grid, A, Z, 28060, 40.0, notes)
        return out[1], notes

    alone, notes = run([_product("H1", proton)])
    np.testing.assert_allclose(alone, own + recoil, rtol=1e-12)
    assert any("one-particle" in n for n in notes)
    # With the residual listed, its own distribution gives its damage: no generated recoil.
    withResidual, notes = run([_product("H1", proton), _product("Co60", proton)])
    assert not any("one-particle" in n for n in notes)
    # A residual that is itself a light particle (He-3(n,p)t) generates nothing.
    light, notes = H._heavyProducts(_section([_product("H1", proton)]),
                                    NS(reactions=(), findReactionByENDF_MT=lambda mt: _section([_product("H1", proton)]),
                                       PoPs=None), grid, 2.98, 2, 2003, 25.0, [])[1], []
    assert not any("one-particle" in n for n in notes)


def _twoParticles(A, E0, top=8e6, topN=4e6):
    """A proton (centre of mass, flat in E' and μ) and a neutron (lab, isotropic, flat in E')."""
    energy = m.XYs2d(function1ds=[_table([0., top], [1. / top, 1. / top], x) for x in (1e6, 2e7)])
    angles = m.XYs3d(function2ds=[m.XYs2d(function1ds=[_table([-1., 1.], [.5, .5], x) for x in (0., top)],
                                          outerDomainValue=E) for E in (1e6, 2e7)])
    proton = m.EnergyAngularMC(energy=energy, energyAngular=angles, productFrame=m.Frame.centerOfMass)
    neutron = m.Uncorrelated(energy=m.XYs2d(function1ds=[_table([0., topN], [1. / topN, 1. / topN], x)
                                                         for x in (1e6, 2e7)]),
                             angular=m.Isotropic2d(), productFrame=m.Frame.lab)
    return proton, neutron


def test_the_independent_recoil_keeps_the_momentum_balance(monkeypatch):
    # With df(E) = E the damage is <E_R>, closed: for independent momenta
    # <|P - p1 - p2|^2> = P^2 - 2P(<p1z> + <p2z>) + <p1^2> + <p2^2> + 2<p1z><p2z>.
    A, Z, E0, top, topN = 59.35, 28, 14e6, 8e6, 4e6
    proton, neutron = _twoParticles(A, E0, top, topN)
    mp = H.PARTICLE_MASS_RATIO["p"]
    M = A + 1.0 - mp - 1.0
    monkeypatch.setattr(H, "lindhard", lambda E, *args: np.asarray(E, dtype=float))
    monkeypatch.setattr(H, "_heating_native", None)       # the patched df is the NumPy path's
    one = np.ones(1)
    got = H._independentRecoilDamage([(proton, mp, one), (neutron, 1.0, one)], np.array([E0]),
                                     A, Z, Z - 1, M, 40.0)[0]
    n = H.NEUTRON_REST_ENERGY
    m1, P = mp * n, np.sqrt(E0 * E0 + 2 * E0 * n)
    beta = P / (E0 + n + A * n)
    g2 = 1 / (1 - beta * beta)
    # Uniform spectra on [0, top]: <e> = top/2, <e^2> = top^2/3; isotropic, so <p mu> = 0.
    p1z = np.sqrt(g2) * beta * (top / 2 + m1)
    own = top ** 2 / 3 + m1 * top
    p1sq = own * (2 + g2) / 3 + g2 * beta ** 2 * (own + m1 * m1)
    p2sq = topN ** 2 / 3 + n * topN
    want = (P * P - 2 * P * p1z + p1sq + p2sq) / (2 * M * n)
    assert got == pytest.approx(want, rel=1e-5)            # up to T/2M, 4e-6: the second moments are kept


def test_the_independent_recoil_is_the_monte_carlo_of_its_model():
    A, Z, E0, top, topN = 59.35, 28, 14e6, 8e6, 4e6
    proton, neutron = _twoParticles(A, E0, top, topN)
    mp = H.PARTICLE_MASS_RATIO["p"]
    M = A + 1.0 - mp - 1.0
    one = np.ones(1)
    got = H._independentRecoilDamage([(proton, mp, one), (neutron, 1.0, one)], np.array([E0]),
                                     A, Z, Z - 1, M, 40.0)[0]
    rng = np.random.default_rng(7)
    n = 2_000_000

    def iso(size):
        mu, phi = rng.uniform(-1, 1, size), rng.uniform(0, 2 * np.pi, size)
        s = np.sqrt(1 - mu * mu)
        return np.stack([s * np.cos(phi), s * np.sin(phi), mu])

    rest = H.NEUTRON_REST_ENERGY
    P = np.sqrt(E0 * E0 + 2 * E0 * rest)
    beta = P / (E0 + rest + A * rest)
    e = rng.uniform(0, top, n)
    p1 = np.sqrt(e * e + 2 * mp * rest * e) * iso(n)
    p1[2] = (p1[2] + beta * (e + mp * rest)) / np.sqrt(1 - beta * beta)
    e = rng.uniform(0, topN, n)
    p2 = np.sqrt(e * e + 2 * rest * e) * iso(n)
    q = -p1 - p2
    q[2] += P
    er = np.sqrt((M * rest) ** 2 + (q * q).sum(axis=0)) - M * rest
    d = H.lindhard(er, Z - 1, M, Z, A, 40.0)
    assert got == pytest.approx(d.mean(), rel=5 * d.std() / d.mean() / np.sqrt(n) + 2e-4)


def test_a_multi_particle_section_without_its_residual_recoils_from_all_of_them(monkeypatch):
    from types import SimpleNamespace as NS
    import kika.nuclear_data.model.endf_conversion as conversion

    A, Z, E0 = 59.35, 28, 14e6
    proton, neutron = _twoParticles(A, E0)
    monkeypatch.setattr(H, "_tabulateHeavy", lambda form, context: form)
    monkeypatch.setattr(conversion, "reactionQI", lambda source, evaluation: 0.0)
    grid = np.array([E0])
    mp = H.PARTICLE_MASS_RATIO["p"]

    def run(products):
        source = _section(products)
        notes = []
        out = H._heavyProducts(source, NS(reactions=(), findReactionByENDF_MT=lambda mt: source, PoPs=None),
                               grid, A, Z, 28060, 40.0, notes)
        return out[1], notes

    k = H._Kinematics(A=A, Q=0., awp=mp)
    own = H._particleDamage(proton, grid, k, 1, mp, Z, A, 40.0)
    both = H._independentRecoilDamage([(proton, mp, np.ones(1)), (neutron, 1.0, np.ones(1))], grid,
                                      A, Z, Z - 1, A - mp, 40.0)
    got, notes = run([_product("n", neutron), _product("H1", proton)])
    np.testing.assert_allclose(got, own + both, rtol=1e-12)
    assert any("all 2 particles" in n for n in notes)
    # A yield that is not a whole number (a lumped section): the one-particle recoil.
    half = _product("n", neutron)
    half.multiplicity = NS(form=NS(evaluate=lambda grid: np.full(len(grid), 0.5)))
    got, notes = run([half, _product("H1", proton)])
    assert any("one-particle" in n for n in notes)


def test_two_protons_leave_one_residual(monkeypatch):
    # (n,2p): one product of yield 2 is two independent protons and one residual,
    # not twice the recoil from one proton (HEATR's sixbar: the recoil's yield is 1).
    from types import SimpleNamespace as NS
    import kika.nuclear_data.model.endf_conversion as conversion

    A, Z, E0 = 57.44, 28, 14e6
    proton, _ = _twoParticles(A, E0)
    monkeypatch.setattr(H, "_tabulateHeavy", lambda form, context: form)
    monkeypatch.setattr(conversion, "reactionQI", lambda source, evaluation: 0.0)
    grid = np.array([E0])
    mp = H.PARTICLE_MASS_RATIO["p"]
    two = _product("H1", proton)
    two.multiplicity = NS(form=NS(evaluate=lambda grid: np.full(len(grid), 2.0)))
    source = _section([two])
    notes = []
    got = H._heavyProducts(source, NS(reactions=(), findReactionByENDF_MT=lambda mt: source, PoPs=None),
                           grid, A, Z, 28058, 40.0, notes)[1]
    k = H._Kinematics(A=A, Q=0., awp=mp)
    own = 2 * H._particleDamage(proton, grid, k, 1, mp, Z, A, 40.0)
    recoil = H._independentRecoilDamage([(proton, mp, np.full(1, 2.0))], grid, A, Z, Z - 2,
                                        A + 1 - 2 * mp, 40.0)
    np.testing.assert_allclose(got, own + recoil, rtol=1e-12)
    assert any("all 2 particles" in n for n in notes)


def test_a_recoil_starts_at_the_first_energy_that_emits():
    # ENDF/B-VIII.1 C-12 MT91 from GNDS: the law starts at 7.8864 MeV, the yield at 7.88667, the next node is 20 MeV.
    A, Z, E0 = 59.35, 28, 14e6
    proton, neutron = _twoParticles(A, E0)
    mp = H.PARTICLE_MASS_RATIO["p"]
    start, end = (float(H._incidentNodes(proton)[i]) for i in (0, -1))
    opens = start + 1e-3 * (end - start)
    grid = np.array([0.999 * start, opens, 0.5 * (start + end), end])

    def recoil(y):
        return H._independentRecoilDamage([(proton, mp, y), (neutron, 1.0, y)], grid, A, Z, Z - 1, A - mp, 40.0)

    always, late = recoil(np.ones(4)), recoil(np.array([0.0, 1.0, 1.0, 1.0]))
    assert late[0] == 0.0
    np.testing.assert_allclose(late[1:], always[1:], rtol=2e-3)


def _neutrons(form, y):
    from types import SimpleNamespace as NS
    return [(NS(pid="n", multiplicity=NS(forms={}, form=NS(evaluate=lambda grid: np.full(len(grid), y)))), form)]


def test_a_neutron_section_without_its_residual_recoils_from_its_neutrons(monkeypatch):
    A, Z, E0, topN = 55.45, 26, 14e6, 4e6
    _, neutron = _twoParticles(A, E0, topN=topN)
    grid = np.array([E0])
    # One neutron isotropic in the lab: its exact recoil is HEATR's tabdam.
    notes = []
    one = H._neutronResidualDamage(91, _neutrons(neutron, 1.0), grid, A, Z, 40.0, 0.0, notes)
    assert one[0] == pytest.approx(H._emissionDamage(neutron, grid, A, Z, 40.0)[0], rel=1e-4)
    assert any("the neutron's energy-angle law" in n for n in notes)
    # With df(E) = E: two independent isotropic neutrons leave <E_R> = (P² + 2<p²>)/(2(A-1)m).
    monkeypatch.setattr(H, "lindhard", lambda E, *args: np.asarray(E, dtype=float))
    monkeypatch.setattr(H, "_heating_native", None)       # the patched df is the NumPy path's
    notes = []
    two = H._neutronResidualDamage(16, _neutrons(neutron, 2.0), grid, A, Z, 40.0, 0.0, notes)[0]
    n = H.NEUTRON_REST_ENERGY
    square = lambda count: E0 * (E0 + 2 * n) + count * (topN ** 2 / 3 + n * topN)
    assert two == pytest.approx(square(2) / (2 * (A - 1) * n), rel=1e-5)
    assert any("all 2 neutrons" in n for n in notes)
    # A yield that is not whole: HEATR's one-particle recoil, one neutron and mass A.
    notes = []
    lumped = H._neutronResidualDamage(5, _neutrons(neutron, 1.7), grid, A, Z, 40.0, 0.0, notes)[0]
    assert lumped == pytest.approx(square(1) / (2 * A * n), rel=1e-5)
    assert any("one-particle" in n for n in notes)


def test_an_mf4_charged_level_is_two_bodies_not_capdam(monkeypatch):
    # MF4 states a level's alpha by its angle alone (no yield): one alpha, two bodies,
    # as HEATR's disbar; with nothing but MF3, the same level isotropic in the CM.
    from types import SimpleNamespace as NS
    import kika.nuclear_data.model.endf_conversion as conversion

    A, Z, Q = 15.858, 8, -2.2143e6
    grid = np.array([5e6, 14e6])
    monkeypatch.setattr(conversion, "reactionQI", lambda source, evaluation: Q)
    alpha = NS(pid="He4", distribution=NS(forms={"eval": m.Isotropic2d(productFrame=m.Frame.centerOfMass)}),
               multiplicity=None)
    source = NS(ENDF_MT=800, outputChannel=NS(products=[alpha]))
    notes = []
    got = H._heavyProducts(source, NS(reactions=(), findReactionByENDF_MT=lambda mt: source, PoPs=None),
                           grid, A, Z, 8016, 25.0, notes)[1]
    np.testing.assert_allclose(got, H._levelDamage(800, grid, A, Z, 25.0, Q), rtol=1e-12)
    assert any("two-body level" in n for n in notes)
    assert not np.allclose(got, H._absorptionDamage(800, grid, A, Z, 25.0, Q), rtol=0.05)


def test_capdam_takes_the_continuums_own_particle():
    A, Z, Q, grid = 55.45, 26, -1e6, np.array([14e6])
    for continuum, lumped in ((649, 103), (699, 104), (749, 105), (799, 106), (849, 107)):
        np.testing.assert_array_equal(H._absorptionDamage(continuum, grid, A, Z, 40.0, Q),
                                      H._absorptionDamage(lumped, grid, A, Z, 40.0, Q))


def test_a_thermal_capture_of_iron_without_photons():
    from types import SimpleNamespace as NS
    E, A, Q = np.array([0.0253, 1.]), 55.454, 7.646e6
    suite = NS(reactions=[NS(ENDF_MT=102, outputChannel=NS(Q=NS(value=Q), products=[]))], sums=[])
    result = H.heatingOf(suite, E, {102: np.ones(2)}, awr=A, Z=26, displacements=True)
    assert result.kerma[0] == pytest.approx(551., abs=0.5) and result.damage[0] == pytest.approx(458., abs=0.5)
    assert result.kermaLocal[0] == pytest.approx(E[0] + Q, rel=1e-9) and result.defect[102][0] == pytest.approx(Q - 551., abs=1.)
    assert result.displacements["nrt"][0] == pytest.approx(4.58, abs=0.01)
    assert result.displacements["arc-dpa"][0] == pytest.approx(2.69, abs=0.01)


def test_only_the_reactions_that_take_an_approximation_of_heatr_are_named():
    from types import SimpleNamespace as NS
    E, none = np.array([5e6, 14e6]), NS(Q=NS(value=1e6), products=[])
    suite = NS(reactions=[NS(ENDF_MT=mt, outputChannel=none) for mt in (103, 107, 600)], sums=[])
    said = [note for note in H.heatingOf(suite, E, {mt: np.ones(2) for mt in (103, 107, 600)}, awr=55.45, Z=26).notes
            if "as NJOY HEATR" in note]
    assert len(said) == 1 and said[0].startswith("damage of MT103, MT107, as NJOY HEATR: one particle")


def test_a_mixture_below_its_weights_domain_is_read_at_its_first_energy():
    # O-17 MT16: two laws weighted from 4.39 MeV, read at the grid's 1e-5 eV
    # by the neutron recoil; every weight is zero there and nothing was drawn.
    spectrum = m.XYs2d(function1ds=[_table([0., 1e6], [1e-6, 1e-6], 4.39e6),
                                    _table([0., 2e6], [5e-7, 5e-7], 2e7)])
    law = m.Uncorrelated(energy=spectrum, productFrame=m.Frame.lab)
    weight = m.XYs1d(xs=[4.39e6, 2e7], ys=[0.5, 0.5])
    mixture = m.DistributionMixture(weighted=[m.Weighted(weight=weight, functional=law),
                                              m.Weighted(weight=weight, functional=law)])
    below = H._labMomenta(mixture, 1e-5, 1.0, 16.0)
    first = H._labMomenta(mixture, 4.39e6, 1.0, 16.0)
    for a, b in zip(below, first):
        np.testing.assert_array_equal(a, b)


def test_a_null_table_is_read_from_the_nearest_table_that_emits():
    # Ra-225 ENDF/B-VIII.1 states a spectrum of zeros at its threshold; the
    # neutron recoil read there had nothing to draw from.
    zero = m.Xs_pdf_cdf1d(xs=[0.0, 1e6], pdf=[0.0, 0.0], cdf=[0.0, 0.0],
                          interpolation=m.Interpolation.linlin, outerDomainValue=1e6)
    law = m.Uncorrelated(energy=m.XYs2d(function1ds=[zero, _table([0., 2e6], [5e-7, 5e-7], 2e7)]),
                         productFrame=m.Frame.lab)
    at = H._labMomenta(law, 1e6, 1.0, 224.0)
    nearest = H._labMomenta(law, 2e7, 1.0, 224.0)
    for a, b in zip(at, nearest):
        np.testing.assert_array_equal(a, b)


def test_the_recoils_on_threads_are_the_sequential_ones_bit_for_bit():
    # The incident energies of _recoilDamage and _independentRecoilDamage run on the
    # processing's threads: the values are the sequential loop's, to the bit.
    A, Z, E0 = 59.35, 28, 14e6
    proton, neutron = _twoParticles(A, E0)
    mp = H.PARTICLE_MASS_RATIO["p"]
    M = A + 1.0 - mp - 1.0
    grid = np.geomspace(2e6, 2e7, 40)
    one = np.ones(len(grid))
    k = H._Kinematics(A=A, Q=-5e6, awp=mp)

    def run(threads):
        token = H._energyThreads.set(threads)
        try:
            return (H._independentRecoilDamage([(proton, mp, one), (neutron, 1.0, one)], grid, A, Z, Z - 1, M, 40.0),
                    H._recoilDamage(proton, grid, k, Z - 1, M, Z, A, 40.0))
        finally:
            H._energyThreads.reset(token)

    for a, b in zip(run(1), run(4)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("law", ["table", "kalbach", "apart"])
def test_the_damage_of_a_residual_follows_the_angle_that_the_evaluation_states(law):
    """Against a plain sum over energy and angle; leaving backwards, isotropic directions give a third too much."""
    A, E, rest = 125.8, np.array([8e6, 1.4e7]), 939565420.5
    k = H._Kinematics(A=A, Q=0., awp=A)
    top, cosine, slope, share = 1e5, -.27, 1., -.9
    x, cm = np.linspace(0., top, 41), m.Frame.centerOfMass

    def pdf(mu, mean):
        if law == "kalbach" and mean:
            return slope / (2. * np.sinh(slope)) * (np.cosh(slope * mu) + share * np.sinh(slope * mu))
        return .5 * (1. + 3. * mean * mu)

    def spectrum(e):
        return m.Xs_pdf_cdf1d(xs=x, pdf=np.full(len(x), 1. / top), cdf=x / top, outerDomainValue=e)

    def angle(value, mean):
        mu = np.array([-1., 1.])
        return m.Xs_pdf_cdf1d(xs=mu, pdf=pdf(mu, mean), cdf=np.array([0., 1.]), outerDomainValue=value)

    def form(mean):
        energy = m.XYs2d(function1ds=[spectrum(e) for e in E])
        if law == "kalbach":
            r, a = (m.XYs2d(function1ds=[m.XYs1d(xs=x, ys=np.full(len(x), v), outerDomainValue=e) for e in E])
                    for v in ((share, slope) if mean else (0., 1e-9)))
            return m.KalbachMann(f=energy, r=r, a=a, productFrame=cm)
        if law == "apart":
            return m.Uncorrelated(angular=m.XYs2d(function1ds=[angle(e, mean) for e in E]), energy=energy, productFrame=cm)
        angles = m.XYs3d(function2ds=[m.XYs2d(function1ds=[angle(v, mean) for v in x], outerDomainValue=e) for e in E])
        return m.EnergyAngularMC(energy=energy, energyAngular=angles, productFrame=cm)

    got, isotropic = (H._particleDamage(form(mean), E, k, 53, A, 53, A, 30.) for mean in (cosine, 0.))
    emitted, mu = (np.arange(4000) + .5) / 4000 * top, (np.arange(400) + .5) / 200 - 1.
    for value, energy in zip(got, E):
        momentum = np.sqrt(energy * (energy + 2. * rest))
        total = np.sqrt((energy + (A + 1.) * rest) ** 2 - momentum ** 2)
        gamma, boost = (energy + (A + 1.) * rest) / total, momentum / total
        inside = np.sqrt(emitted * (emitted + 2. * A * rest))[:, None]
        lab = gamma * emitted[:, None] + (gamma - 1.) * A * rest + boost * inside * mu
        expected = np.mean(H.lindhard(lab, 53, A, 53, A, 30.) * 2. * pdf(mu, cosine))
        assert value == pytest.approx(expected, rel=3e-4)
    assert isotropic[1] > 1.2 * got[1]


def test_a_gnds_evaluation_asks_for_its_breakups():
    from types import SimpleNamespace as NS

    channel = m.OutputChannel(Q=m.Q(value=-7.0e6))
    evaluation = m.ReactionSuite(projectile="n", target="C12", evaluation="x",
                                 reactions=[m.Reaction(id=m.ReactionId(label="n + C12_e2", ENDF_MT=52), outputChannel=channel)])
    E = np.array([1.0e7, 1.5e7])
    call = dict(awr=11.898, Z=6, evaluation=evaluation, zaTarget=6012)
    with pytest.raises(ValueError, match="breakups="):
        H.heatingOf(NS(reactions=[]), E, {}, **call)
    H.heatingOf(NS(reactions=[]), E, {}, breakups={52: 23}, **call)
