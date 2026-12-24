"""The energy ledger: relativistic kinematics, moments under the file's interpolation law, and the recoil."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing.heating import NEUTRON_REST_ENERGY as MN
from kika.processing import heating as H
from kika.processing.heating_ledger import Boost, Moments, meanLabEnergy, momentsOf, momentumRecoil


def _table(x, p, outer, flat=False):
    x, p = np.asarray(x, float), np.asarray(p, float)
    area = np.sum(np.diff(x) * (p[:-1] if flat else (p[:-1] + p[1:]) / 2))
    return m.Xs_pdf_cdf1d(xs=x, pdf=p / area, cdf=np.linspace(0, 1, len(x)), outerDomainValue=outer,
                          interpolation=m.Interpolation.flat if flat else m.Interpolation.linlin)


def _dense(x, y, n=200001):
    """∫ y dx of a function on [x0, x1] by the midpoint rule in √x."""
    r = np.linspace(np.sqrt(x[0]), np.sqrt(x[1]), n)
    c = 0.5 * (r[:-1] + r[1:])
    return np.sum(y(c * c) * 2 * c * np.diff(r))


@pytest.mark.parametrize("A, Q", [(0.9991673, 0.0), (11.9, -4.44e6), (55.454, -846778.0), (236.0, 2.0e6)])
def test_two_body_products_close_energy_and_momentum(A, Q):
    boost = Boost(np.array([1e6, 8e6, 2e7]) + 1.2 * max(-Q, 0.0), A)
    partner = boost.masses - Q - MN
    Tn, pn = boost.twoBody(Q, MN)
    TR, pR = boost.twoBody(Q, partner)
    np.testing.assert_allclose(pn, pR, rtol=1e-9)
    for mu in (-1.0, 0.3, 1.0):
        total = boost.toLab(Tn, mu * pn, MN) + boost.toLab(TR, -mu * pR, partner)
        np.testing.assert_allclose(total, boost.E + Q, rtol=1e-9)


def test_two_body_tends_to_the_newtonian_limit():
    A = 55.454
    boost = Boost(np.array([1.0]), A)
    np.testing.assert_allclose(boost.twoBody(0.0, MN)[0], (A / (A + 1)) ** 2, rtol=1e-6)


def test_frames_are_inverse():
    boost = Boost(np.array([2e7]), 8.9)
    T, p = np.array([3.1e6]), np.array([2.2e7])
    lab = boost.toLab(T, p, MN)
    forward = (1 + boost.coshLess1) * p + boost.sinh * (T + MN)
    back = boost.toCM(lab, forward, MN)
    np.testing.assert_allclose(back[0], T, rtol=1e-9)
    np.testing.assert_allclose(back[1], p, rtol=1e-9)


@pytest.mark.parametrize("lows", [(0.0, 0.0), (1e4, 3e5)])
@pytest.mark.parametrize("points", [3, 60])
def test_unit_base_moments_are_those_of_the_interpolated_distribution(lows, points):
    (a0, a1), (b0, b1) = (lows[0], 1.3e6), (lows[1], 6.0e6)
    xa, xb = np.linspace(a0, a1, 6), np.linspace(b0, b1, 9)
    pa, pb = np.array([1, 4, 3, 2, 1, 0.0]), np.array([0, 5, 6, 4, 3, 2, 1, 0.5, 0.0])
    mua, mub = np.linspace(0.0, 0.5, 6), np.linspace(0.1, 0.9, 9)
    angular = lambda mus, xs, E: m.XYs2d(function1ds=[                                      # noqa: E731
        _table([-1, 1], [0.5 - 1.5 * c / 3 * 1, 0.5 + 1.5 * c / 3 * 1], x) for c, x in zip(mus, xs)], outerDomainValue=E)
    form = m.EnergyAngularMC(
        energy=m.XYs2d(function1ds=[_table(xa, pa, 2e6), _table(xb, pb, 8e6)],
                       interpolationQualifier=m.InterpolationQualifier.unitBase),
        energyAngular=m.XYs3d(function2ds=[angular(mua, xa, 2e6), angular(mub, xb, 8e6)]),
        productFrame=m.Frame.centerOfMass)
    boost = Boost(np.linspace(2e6, 8e6, points), 55.454)
    got = momentsOf(form, boost, MN, 0.0)
    i = points // 2
    f = (boost.E[i] - 2e6) / 6e6
    low, high = (1 - f) * a0 + f * b0, (1 - f) * a1 + f * b1
    expected = np.zeros(3)
    for w, x, table, mus in ((1 - f, xa, form.energy.function1ds[0], mua), (f, xb, form.energy.function1ds[1], mub)):
        back = lambda e, x=x: x[0] + (e - low) / (high - low) * (x[-1] - x[0])              # noqa: E731
        # the mean cosine of the angular tables above is c/3
        density = lambda e: np.interp(back(e), x, table.pdf) * (x[-1] - x[0]) / (high - low)  # noqa: E731,B023
        cosine = lambda e: np.interp(back(e), x, mus) / 3                                    # noqa: E731,B023
        for k, g in enumerate((lambda e: e, lambda e: e * e, lambda e: cosine(e) * np.sqrt(e * (e + 2 * MN)))):  # noqa: B023
            expected[k] += w * _dense((low, high), lambda e: density(e) * g(e))              # noqa: B023
    np.testing.assert_allclose([got.energy[i], got.square[i], got.forward[i]], expected, rtol=2e-6)


def test_without_unit_base_the_moments_are_linear():
    form = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.lab, energy=m.XYs2d(function1ds=[
        _table([0, 1e6], [1, 1], 1e6), _table([0, 4e6], [1, 1], 5e6)]))
    got = momentsOf(form, Boost(np.array([1e6, 3e6, 5e6, 9e6]), 100.0), MN, 0.0)
    np.testing.assert_allclose(got.energy, [5e5, 1.25e6, 2e6, 2e6], rtol=1e-12)


def test_file_6_particles_with_int_2_are_read_by_unit_base():
    tables = [_table([0, 1e6], [1, 1], 1e6), _table([0, 4e6], [1, 1], 5e6)]
    boost = Boost(np.array([1e6, 2e6, 3e6, 5e6]), 100.0)
    read = {}
    for qualifier in (None, m.InterpolationQualifier.unitBase, m.InterpolationQualifier.correspondingPoints):
        form = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.lab,
                              energy=m.XYs2d(function1ds=tables, interpolationQualifier=qualifier))
        read[qualifier] = [momentsOf(form, boost, MN, 0.0, unitBase=u).square for u in (False, True)]
    plain, unit, points = read.values()
    np.testing.assert_allclose(plain[1], unit[0], rtol=1e-12)
    np.testing.assert_allclose(plain[1][2], 2.5e6 ** 2 / 3, rtol=1e-12)
    assert abs(plain[0][2] / plain[1][2] - 1) > 0.3
    for one in (unit, points):
        np.testing.assert_array_equal(*one)
    np.testing.assert_allclose(meanLabEnergy(m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.lab,
                                                            energy=m.XYs2d(function1ds=tables)), boost.E, awr=100.0, awp=1.0, Q=0.0),
                               [0.5e6, 0.875e6, 1.25e6, 2e6], rtol=1e-12)


def test_recoil_of_one_particle_is_the_two_body_one():
    A, Q = 8.9, -1.7e6
    boost = Boost(np.array([5e6, 2e7]), A)
    T, p = boost.twoBody(Q, MN)
    recoil = momentumRecoil([(np.ones(2), MN, Moments(T, T * T, 0.4 * p, True))], boost, Q)
    np.testing.assert_allclose(recoil + boost.toLab(T, 0.4 * p, MN), boost.E + Q, rtol=1e-9)


def _independent(emitted, boost, Q):
    """The momentum of particles that ignore each other's recoil: what the residual does not take."""
    M = boost.masses - Q - sum(y * m for y, m, _ in emitted)
    square = sum(y * (v.square + 2 * m * v.energy - v.forward ** 2) for y, m, v in emitted)
    square = square + sum(y * v.forward for y, _, v in emitted) ** 2
    return square / (np.sqrt(M * M + square) + M)


@pytest.mark.parametrize("A, masses", [(8.9, (1., 3.97)), (55.454, (1., 1.)), (55.454, (0.999, 3.97))])
def test_recoil_of_two_particles_is_the_mean_of_both_orders(A, masses):
    # Isotropic from what emits it: <P^2> = <p1^2>(1 - 2 m2/(M - m1)) + <p2^2>, or with 1 and 2 exchanged.
    boost, Q = Boost(np.array([1.0]), A), 9e6
    T = (3e6, 2e6)
    emitted = [(np.ones(1), k * MN, Moments(np.array([t]), np.array([t * t]), np.zeros(1), True))
               for k, t in zip(masses, T)]
    M, (m1, m2) = A + 1, masses
    p1, p2 = (t * t + 2 * k * MN * t for t, k in zip(T, masses))
    orders = [p1 * (1 - 2 * m2 / (M - m1)) + p2, p1 + p2 * (1 - 2 * m1 / (M - m2))]
    rest = boost.masses - Q - (m1 + m2) * MN
    expected = [q / (np.sqrt(rest ** 2 + q) + rest) for q in orders]
    np.testing.assert_allclose(momentumRecoil(emitted, boost, Q), np.mean(expected), rtol=2e-4)
    assert _independent(emitted, boost, Q)[0] > 1.01 * max(expected)


def test_recoil_of_two_neutrons_against_a_simulation_of_one_after_the_other():
    A, Q, n = 55.454, -1.12e7, 400000
    rng = np.random.default_rng(5)
    boost = Boost(np.array([1.5e7]), A)

    def leaving():
        p = np.sqrt((e := rng.uniform(2e5, 3e6, n)) * (e + 2 * MN))
        mu, phi = 2 * np.sqrt(rng.uniform(0, 1, n)) - 1, rng.uniform(0, 2 * np.pi, n)
        side = p * np.sqrt(1 - mu * mu)
        return np.array([side * np.cos(phi), side * np.sin(phi), p * mu])

    first = leaving()
    second = leaving() - first * MN / (boost.masses - MN)
    M = boost.masses - Q - 2 * MN
    T = np.sqrt(M * M + ((first + second) ** 2).sum(0)) - M
    expected = np.mean(boost.toLab(T, -(first + second)[2], M))
    both = np.concatenate([first, second], axis=1)
    e = np.sqrt(MN * MN + (both ** 2).sum(0)) - MN
    emitted = [(np.full(1, 2.0), MN, Moments(*(np.array([v]) for v in (e.mean(), (e * e).mean(), both[2].mean())), True))]
    np.testing.assert_allclose(momentumRecoil(emitted, boost, Q), expected, rtol=3e-3)
    independent = boost.toLab(_independent(emitted, boost, Q), -2 * both[2].mean(), M)
    assert abs(independent[0] / expected - 1) > 4e-3


def test_a_sums_photons_are_taken_only_from_what_closes_by_balance():
    # Per energy: no photons; the levels' excitation and part of the rest; more than there is; less than the levels need.
    one = np.ones(4)
    lump = np.array([0., 9., 100., 1.])
    heats = {91: 5 * one, 103: 10 * one, 22: 20 * one, 51: 3 * one}
    free = {103: 8 * one, 22: 20 * one}
    defect = {91: 2 * one, 103: 0 * one, 22: 0 * one, 51: 50 * one}
    photons = {**dict.fromkeys(heats, 0 * one), 3: lump, 4: one}
    sigma = {91: one, 103: one, 22: 0.5 * one, 51: one, 3: one, 4: one}
    H._shareLumps(lumps := {3: lump, 4: np.array([0., 1., 1., 1.])}, H._lumpMembers(lumps, {}), sigma, heats, free, defect, photons)
    share = np.array([0., 9 / 18., 1., 1 / 18.])             # MT4 covers MT51 and MT91
    np.testing.assert_allclose(heats[103], 10 - 8 * share)
    np.testing.assert_allclose(heats[22], 20 - 20 * share)
    np.testing.assert_allclose(defect[22], 20 * share)
    assert np.array_equal(heats[91], 5 * one) and np.array_equal(heats[51], 3 * one)
    heats, defect = {91: 5 * one, 103: 10 * one}, {91: 2 * one, 103: 0 * one}
    H._shareLumps({3: lump}, H._lumpMembers({3: lump}, {}), sigma, heats, {103: 8 * one}, defect, {91: 0 * one, 103: 0 * one})
    np.testing.assert_allclose(heats[103], [10, 10 - 7, 2, 10])


def test_an_excitation_without_photons_is_in_mt901_alone():
    A, level = 55.454, 8.5e5
    form = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass,
                          energy=m.LevelEnergy(threshold=level * (A + 1) / A, massRatio=(A / (A + 1)) ** 2))
    number = m.Multiplicity(form=m.Constant1d(constant=1., domainMin_=0., domainMax_=2e7))
    neutron = NS(pid="n", distribution=NS(forms={"MonteCarlo": form}), multiplicity=number)
    line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=level, atomicWeightRatio=A),
                          productFrame=m.Frame.lab)
    photon = NS(pid="photon", distribution=NS(forms={"MonteCarlo": line}), multiplicity=number)
    E, sigma = np.array([1e6, 5e6]), {51: np.ones(2), 4: np.ones(2)}

    def heat(products, sums=()):
        rx = NS(ENDF_MT=51, outputChannel=NS(Q=NS(value=-level), products=products))
        return H.heatingOf(NS(reactions=[rx], sums=list(sums)), E, sigma, awr=A, Z=26, qm={51: 0.}, zaTarget=26056)

    without, own = heat([neutron]), heat([neutron, photon])
    summed = heat([neutron], [NS(ENDF_MT=4, outputChannel=NS(Q=NS(value=0.), products=[photon]))])
    boost = Boost(E, A)
    recoil = E - level - boost.toLab(boost.twoBody(-level, MN)[0], 0., MN)
    for result in (without, own, summed):
        np.testing.assert_allclose(result.kerma, recoil, rtol=1e-9)
        np.testing.assert_allclose(result.kermaLocal, recoil + level, rtol=1e-9)
    assert (without.photonless, own.photonless, summed.photonless) == ((51,), (), ())
    np.testing.assert_allclose(without.defect[51], level, rtol=1e-9)
    np.testing.assert_allclose(own.defect[51], 0., atol=1e-3)
    np.testing.assert_allclose(summed.defect[51] + summed.defect[4], 0., atol=1e-3)


@pytest.mark.parametrize("cover", (0., 1e-9, .4, 4.))
def test_mt901_is_what_the_neutrons_leave_whatever_photons_are_given(cover):
    A, level, Q = 36.649, 1.5e6, 4.6e6
    E = np.array([1e3, 1e6])
    constant = lambda value: m.Multiplicity(form=m.Constant1d(constant=value, domainMin_=0., domainMax_=2e7))
    line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=level, atomicWeightRatio=A),
                          productFrame=m.Frame.lab)
    flat = m.XYs2d(function1ds=[m.XYs1d(xs=[0., 6e5], ys=[1 / 6e5, 1 / 6e5], outerDomainValue=e) for e in (1e-5, 2e7)])
    alpha = NS(pid="He4", multiplicity=constant(1.), distribution=NS(forms={
        "eval": m.Uncorrelated(angular=m.Isotropic2d(), energy=flat, productFrame=m.Frame.lab)}))
    recoil = NS(pid="S34", multiplicity=constant(1.), distribution=alpha.distribution)
    photon = NS(pid="photon", multiplicity=constant(cover), distribution=NS(forms={"MonteCarlo": line}))
    rx = NS(ENDF_MT=107, label="107", outputChannel=NS(Q=NS(value=Q), products=[alpha, recoil, photon]),
            provenance=m.EndfProvenance(mat=1828, awr=A, za=18037, qm=Q, lr=0))
    evaluation = NS(reactions=(rx,), findReactionByENDF_MT=lambda mt: rx, PoPs=m.PoPs())
    result = H.heatingOf(NS(reactions=[rx]), E, {107: 5. * np.ones(2)}, awr=A, Z=18, qm={107: Q}, zaTarget=18037,
                         evaluation=evaluation)
    assert result.ways[107] == "stated"
    np.testing.assert_allclose(result.kerma, 5. * 6e5, rtol=1e-6)  # two boxes of 3e5 eV
    np.testing.assert_allclose(result.kermaLocal / 5., E + Q, rtol=1e-6)
    np.testing.assert_allclose(result.defect[107], E + Q - 6e5 - cover * level, atol=1.)
    said = [note for note in result.notes if "less energy than the reactions have" in note]
    assert len(said) == (cover < 4.) and all("MT107" in note and "not in MT301" in note for note in said)
    assert any("MT301 can be too low" in note for note in result.notes) == (cover < 4.)
    assert any("more energy than the reactions have" in note for note in result.notes) == (cover == 4.)


@pytest.mark.parametrize("Z, near, above", ((8, 69, "5.5"), (36, 19, "5"), (54, 22, "12"), (93, 44, "34"), (26, None, None)))
def test_an_element_without_a_displacement_energy_says_from_where_a_threshold_would_not_matter(Z, near, above):
    note = H._thresholdNote(Z, H.displacementEnergy(Z), False)
    assert ("in a sample of 23 evaluations" in note) == (near is not None)
    if near:
        assert f"a threshold of {near} eV" in note and f"above {above} keV" in note


@pytest.mark.parametrize("lit", (True, False))
def test_a_level_without_photons_among_others_that_have_them_is_named_with_its_weight(lit):
    A, E, levels = 56., np.array([2e6, 5e6]), {51: 5e5, 52: 1e6}
    constant = lambda value: m.Multiplicity(form=m.Constant1d(constant=value, domainMin_=0., domainMax_=2e7))

    def reaction(mt):
        slowed = m.LevelEnergy(threshold=levels[mt] * (A + 1) / A, massRatio=(A / (A + 1)) ** 2)
        neutron = NS(pid="n", multiplicity=constant(1.), distribution=NS(forms={"MonteCarlo": m.Uncorrelated(
            angular=m.Isotropic2d(), energy=slowed, productFrame=m.Frame.centerOfMass)}))
        line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=levels[mt], atomicWeightRatio=A),
                              productFrame=m.Frame.lab)
        photon = NS(pid="photon", multiplicity=constant(1.), distribution=NS(forms={"MonteCarlo": line}))
        return NS(ENDF_MT=mt, outputChannel=NS(Q=NS(value=-levels[mt]),
                                               products=[neutron, photon] if lit and mt == 51 else [neutron]))

    result = H.heatingOf(NS(reactions=[reaction(51), reaction(52)]), E, {51: np.ones(2), 52: np.ones(2)}, awr=A, Z=26,
                         qm={51: 0., 52: 0.}, zaTarget=26056)
    notes = [note for note in result.notes if "while other levels have theirs" in note]
    assert len(notes) == lit
    if lit:
        assert notes[0].startswith("MT52:") and f"{1e6 / result.kermaLocal[0]:.2g} of it at 2e+06 eV" in notes[0]


@pytest.mark.parametrize("target, photons, said", ((46102, False, True), (46102, True, False), (2003, False, False)))
def test_a_charged_particle_given_by_its_cross_section_alone_bounds_the_heat(target, photons, said):
    Z, A = divmod(target, 1000)
    E, Q = np.array([1e6, 1e7]), 1e6
    constant = lambda value: m.Multiplicity(form=m.Constant1d(constant=value, domainMin_=0., domainMax_=2e7))
    line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=3e5, atomicWeightRatio=float(A)),
                          productFrame=m.Frame.lab)
    photon = NS(pid="photon", multiplicity=constant(1.), distribution=NS(forms={"MonteCarlo": line}))
    rx = NS(ENDF_MT=103, outputChannel=NS(Q=NS(value=Q), products=[photon] if photons else []))
    result = H.heatingOf(NS(reactions=[rx]), E, {103: np.ones(2)}, awr=float(A), Z=Z, qm={103: Q}, zaTarget=target)
    np.testing.assert_allclose(result.kerma, E + Q - 3e5 * photons, rtol=1e-9)
    notes = [note for note in result.notes if "cannot be too high by more than that" in note]
    assert len(notes) == said and all("MT103" in note and "1 of MT301" in note for note in notes)


@pytest.mark.parametrize("photons", (False, True))
def test_a_level_that_breaks_up_leaves_its_energy_in_the_fragments(photons):
    """LR=28 with no photons, and with those that MF13 states on an MT28 without a cross section."""
    A, QI, QM, line = 13.883, -9.6e6, -7.55e6, 8e5
    form = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass,
                          energy=m.LevelEnergy(threshold=-QI * (A + 1) / A, massRatio=(A / (A + 1)) ** 2))
    number = m.Multiplicity(form=m.Constant1d(constant=1., domainMin_=0., domainMax_=2e7))
    channel = NS(Q=NS(value=QI), products=[NS(pid="n", distribution=NS(forms={"MonteCarlo": form}),
                                              multiplicity=number)])
    level = NS(ENDF_MT=60, label="60", outputChannel=channel)
    stated = NS(ENDF_MT=60, label="60", outputChannel=channel,
                provenance=m.EndfProvenance(mat=725, awr=A, za=7014, qm=QM, lr=28))
    evaluation = NS(reactions=(stated,), findReactionByENDF_MT=lambda mt: stated, PoPs=None)
    gamma = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=line, atomicWeightRatio=A),
                           productFrame=m.Frame.lab)
    E = np.array([1.2e7, 1.8e7])
    orphan = NS(ENDF_MT=28, crossSection=NS(forms={"293K": m.XYs1d(xs=E, ys=[.5, .5])}),
                outputChannel=NS(products=[NS(pid="photon", distribution=NS(forms={"MonteCarlo": gamma}),
                                              multiplicity=number)]))
    result = H.heatingOf(NS(reactions=[level], orphanProducts=[orphan] if photons else []), E, {60: np.ones(2)},
                         awr=A, Z=7, qm={60: QM}, zaTarget=7014, evaluation=evaluation)
    boost = Boost(E, A)
    fragments = E + QM - boost.toLab(boost.twoBody(QI, MN)[0], 0., MN)
    np.testing.assert_allclose(result.kermaLocal, fragments, rtol=1e-9)
    np.testing.assert_allclose(result.kerma, fragments - (.5 * line if photons else 0.), rtol=1e-9)
    assert result.photonless == ()
    partials = result.partialsOf({60: np.ones(2)}, (301, 901, 442))
    np.testing.assert_allclose(partials[301], result.kerma, rtol=1e-12)
    np.testing.assert_allclose(partials[901], result.kermaLocal, rtol=1e-12)
    np.testing.assert_allclose(partials[442], .5 * line if photons else 0., rtol=1e-12)


@pytest.mark.parametrize("neutron, photons", ((3e5, 0.), (3e6, 0.), (3e6, 1e6)))
def test_neutrons_with_more_energy_than_their_reaction_lower_mt901_below_mt301(neutron, photons):
    A, Q, E = 100., -5e6, np.array([1e7, 1.2e7])
    constant = lambda value: m.Multiplicity(form=m.Constant1d(constant=value, domainMin_=0., domainMax_=2e7))
    flat = m.XYs2d(function1ds=[m.XYs1d(xs=[0., 2. * neutron], ys=[.5 / neutron] * 2, outerDomainValue=e)
                                for e in (1e-5, 2e7)])
    line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=1e6, atomicWeightRatio=A),
                          productFrame=m.Frame.lab)
    products = [NS(pid="n", multiplicity=constant(3.), distribution=NS(forms={
        "MonteCarlo": m.Uncorrelated(angular=m.Isotropic2d(), energy=flat, productFrame=m.Frame.lab)}))]
    if photons:
        products.append(NS(pid="photon", multiplicity=constant(photons / 1e6), distribution=NS(forms={"MonteCarlo": line})))
    rx = NS(ENDF_MT=17, outputChannel=NS(Q=NS(value=Q), products=products))
    result = H.heatingOf(NS(reactions=[rx]), E, {17: np.ones(2)}, awr=A, Z=40, qm={17: Q}, zaTarget=40101)
    np.testing.assert_allclose(result.kermaLocal, E + Q - 3 * neutron, atol=10.)
    assert np.all(result.kerma > 0)
    assert any("MT901 is below MT301" in note for note in result.notes) == (neutron > 1e6)


def test_photons_on_a_sum_that_no_reaction_makes_stay_as_stated():
    line = m.Uncorrelated(energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=1e6, atomicWeightRatio=50.),
                          productFrame=m.Frame.lab)
    photon = NS(pid="photon", distribution=NS(forms={"MonteCarlo": line}),
                multiplicity=m.Multiplicity(form=m.Constant1d(constant=2., domainMin_=0., domainMax_=2e7)))
    E, cross = np.array([1e6, 5e6]), np.full(2, 3.)
    result = H.heatingOf(NS(reactions=[], sums=[NS(ENDF_MT=103, outputChannel=NS(Q=NS(value=0.), products=[photon]))]),
                         E, {103: cross}, awr=50., Z=22)
    np.testing.assert_allclose(result.kermaLocal, 6e6)
    assert not np.any(result.kerma)
    np.testing.assert_allclose(result.partialsOf({103: cross}, (901,))[901], 6e6)
