"""Unresolved-resonance probability tables from the model's URR parameters.

Ladder sampling on kika's model. At each energy of the unresolved grid the average parameters
are frozen and resonance ladders are drawn from them -- spacings from the
Gaussian orthogonal ensemble (GOE), widths from chi-square distributions of the
stated degrees of freedom -- the cross sections are evaluated at random energies inside each
ladder, the elastic multilevel and capture and fission single-level Breit-Wigner, with free-gas
Doppler broadening (the psi/chi line shapes, through the Faddeeva function), and the samples are
binned by total cross section into probability bands with their conditional
partial cross sections. The procedure is NJOY PURR's (``purr.f90``,
``unrest``), with its choices kept where they are choices:

- a ladder is abstract: the 10 000 sample energies cover ``0.9 nermax`` times
  the smallest mean spacing less ``navoid`` mean spacings at each end, and every
  spin sequence is drawn over that whole span;
- at least 16 ladders (each with the levels of eight of PURR's), shared by
  every temperature so that the tables of different temperatures
  are correlated as PURR's are, and more where those leave the table's error
  above 5e-3 (see below);
- a resonance contributes within a reach of ``a Γ + max(a Γ, b Δ)`` of its
  energy, Δ the Doppler width;
- ladders are not rescaled one by one (PURR's default ``nmode = 0``; the
  per-ladder rescaling of ``nmode = 1`` divides by a ladder's mean resonance
  elastic, which interference can put near zero);
- band boundaries are placed with PURR's spacing, finer in both tails
  (``purr.f90:2274-2318``), per temperature;
- LSSF=1 tables are factors on smooth cross sections (``multiply_smooth``):
  each band's conditional mean over the mean of all samples. LSSF=0 tables
  hold cross sections: the sampled ones plus the MF3 background, scaled to the
  dilute average (below);
- the competition flags follow PURR's rule (``purr.f90:1159-1190``).

Choices not kept. PURR draws each spacing from Wigner's surmise, independently;
kika's spacings are the GOE's, whose neighbours anticorrelate (-0.27 against 0),
in blocks of :data:`GOE_BLOCK` levels. PURR's ladder has ``nermax = 1000``, ``navoid = 300``,
``a = 31.83`` and ``b = 20``; that reach cuts enough of the Lorentzian tails to
bias the self-shielding factors by up to 5e-3 (ENDF/B-VIII.1 Xe-135 capture at
190 eV and 10 b). kika's four are eight times PURR's, and beyond its reach each
level adds its 0 K Lorentzian, summed over the ring and its images in closed form
(:func:`_farField`), so the reach no longer biases the factors.
PURR draws a width from a table of 20 slice means
of the chi-square with nu rounded to an integer, and never samples the capture width;
kika draws from the chi-square itself with real nu (see the note below), the
capture width too when its nu is positive. PURR's ladder of a sequence is a line
whose samples keep ``navoid`` spacings from its ends; kika's is a row of independent
periodic rings of :data:`RING_LEVELS` levels, each repeated on both sides as far as a
resonance reaches, so no sample sees a ladder end, where the 1/x interference term of
the elastic sums to a spurious tilt (U-235 at 25 keV and 1200 K: the elastic f moved 4.5
jackknife sigma when the Doppler reach outgrew PURR's margins).
PURR's elastic is single-level Breit-Wigner, which goes negative where resonances overlap
and is floored there (ENDF/B-VIII.1 Fe-58 at 350 keV: 4.8 % of the samples); kika's is the
multilevel one, ``C g |1 - exp(-2i phi) (1 + A)|^2`` for each sequence (``C = pi / k^2``, ``A``
the sum of the levels' amplitudes), written level by level in the same psi/chi form so that
Doppler broadening stays linear. On a ring they are exact: each level's coefficients carry its
interference with every other level and image (:func:`_interference`) and with its own images
(a factor ``y coth y``, ``y = pi Gamma / L``), and the ring adds ``-C g (pi sum Gn / L)^2``.
The psi/chi terms are broadened within each level's reach and taken at 0 K beyond it.
PURR places the band bounds on its first ladder's totals, kika on the first 16
ladders' (one ladder's bounds move from seed to seed, which the jackknife cannot
see), with the last bound infinite and a total on a bound in the lower band.
PURR draws the ladders it is asked for; kika draws on at an energy until every
error it checks is at most 5e-3 (at most 4096). PURR floors a negative elastic
at 1e-6 b; kika adds each MF3 background with its sign, counts the samples it takes below
zero, and refuses a table with an impossible band (:class:`NegativeBackgroundError`).
PURR scales each table to its own
dilute averages (``purr.f90:2509-2530``): for LSSF=1 kika's factors come to the
same; kika scales each LSSF=0 row to the exact dilute average of the parameters
plus its MF3 background, and moves each band's total by what its partials moved.
The competition opens at 1e-12 and the MF3 evaluation is shaded by 1e-6, where
PURR uses 1e-5 for both.

The random numbers are kika's (NumPy, seeded). The GOE levels, the rings, the multilevel
elastic, the exact chi-square and the longer reach make the tables kika's, not PURR's.

:func:`bandBounds`, :data:`EGRIDU` with the grid filling of :func:`unresolvedGrid`, and
:func:`sigfig` are translated from NJOY2016 (``purr.f90``, ``reconr.f90``,
``util.f90``); the span the ladder is sampled over and its sampling (``_ladderSpan``,
``_tablesAt`` with its constants, reach and elastic floor), the single-level line-shape
coefficients of :func:`_coefficients` (capture, fission and the elastic's single-level part), :func:`competitionFlags` and the MF3
inputs of :func:`probabilityTableInputs` are adapted from PURR (``unrest``,
``rdf3un``). See ``NOTICE``.

Every table carries its statistical error (``ProbabilityTableStatistics``):
the ladder is the statistical unit -- the samples of one ladder share its
resonances and are not independent -- so the errors are delete-one-ladder
jackknife errors over the ladders, with the bands held at their bounds (as
FRENDY's ``check_statistical_error``, which uses the CLT on each band's
``p · σ``). ``errorTarget`` stops drawing ladders once they are small enough,
with ``ladders`` as the cap.

``background`` adds the smooth cross section PURR takes from MF3 (``probabilityTableInputs``):
for LSSF=0 the file's MF3 values; for LSSF=1, where MF3 already holds the dilute
average, no elastic, fission or capture background, and only the competition kept in
the total.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = ["NegativeBackgroundError", "NegativeResonanceError", "ProbabilityTableOptions", "probabilityTables", "competitionFlags", "bandBounds"]

#: Eight times PURR's constants (``purr.f90``): resonances per ladder and resonances
#: kept clear of each end, which set the sampled span, and the reach of a resonance in
#: widths and Doppler widths.
NERMAX = 8 * 1000
NAVOID = 8 * 300
REACH_WIDTHS = 8 * 31.83
REACH_DOPPLER = 8 * 20.0

#: Levels per block of GOE spacings: the middle of a tridiagonal GOE matrix a quarter
#: larger (Dumitriu and Edelman, J. Math. Phys. 43 (2002) 5830), unfolded with the
#: semicircle and rescaled to a unit mean. The eigenvalues cost the square of the block;
#: 128 on a ring of 512 gives the f of one block of 512 within 1e-3.
GOE_BLOCK = 128

#: Levels per periodic ring of a sequence's ladder, four GOE blocks. Where levels overlap, rings of
#: 128 bias f by up to 4.5e-3; 512 matches 1024 and a converged GOE line within about 2e-3.
RING_LEVELS = 4 * GOE_BLOCK

# Widths are drawn from the exact chi-square (Porter-Thomas), not from
# PURR's ``ladr2`` table of 20 slice means: those keep the mean width but
# lose 5.6 % of <x^2> for 1 degree of freedom, and the tables came out up to
# 8 jackknife sigma short of self-shielding (U-235). FUDGE draws the
# exact one too; NJOY keeps the table.


class NegativeBackgroundError(ValueError):
    """A written band is impossible (a partial below zero, a total not above
    zero) because a smooth MF3 background is negative there."""


class NegativeResonanceError(RuntimeError):
    """The resonance part of a sample is further below zero than its 0 K tails explain:
    a numerical fault of kika, since the resonance sums cannot give it."""


@dataclass(frozen=True)
class ProbabilityTableOptions:
    """The numerical choices of :func:`probabilityTables`.

    Attributes
    ----------
    bins : int
        Probability bands per table. Default 20.
    ladders : int
        Most resonance ladders drawn at one energy. Default 4096. Fewer are drawn
        when ``errorTarget`` is met.
    samples : int
        Random energies evaluated inside each ladder. Default 10000.
    seed : int
        Seed of the random numbers (each energy has its own stream derived from
        it, so a table does not depend on ``workers``). Default 1.
    native : bool
        Use the compiled line-shape kernel when it is built; False evaluates the
        Faddeeva function exactly in NumPy. Default True.
    errorTarget : float or None
        Statistical error, as a fraction, at which drawing ladders stops: every
        band's share of the dilute average and the relative error of the
        self-shielding factor at each ``sigma0`` must be at most this. None draws
        all ``ladders``. Must be positive. Default 5e-3.
    checkEvery : int
        Ladders between two checks of the target, at least 2. Default 10.
    minimumLadders : int
        Ladders drawn before the target is first checked, at least 2; the band
        bounds are placed on their totals. Default 16.
    sigma0 : tuple of float
        Background cross sections in barn of the self-shielding factors in the
        statistics. Default ``(1, 10, 100, 1000, 10000)``.

    Raises
    ------
    ValueError
        On construction, if ``errorTarget`` is not positive, ``checkEvery`` is
        below 2 or ``minimumLadders`` is below 2.
    """
    bins: int = 20
    #: Ladders per energy; with :attr:`errorTarget` the most that are drawn.
    ladders: int = 4096
    samples: int = 10000
    seed: int = 1
    #: The C kernel of ``_rm_native`` (Humlicek's W4 line shapes) when built;
    #: ``False`` evaluates the Faddeeva function exactly in NumPy, the reference.
    native: bool = True
    #: Stop drawing ladders at an energy once every statistical error checked
    #: is at most this (``None``: always draw :attr:`ladders`): each band's
    #: ``p_b · factor_b`` (its share of the dilute average) and the relative
    #: error of ``f(σ0)`` at :attr:`sigma0`, for every reaction with a nonzero
    #: average at every temperature.
    errorTarget: Optional[float] = 5.0e-3
    #: How often, in ladders, the target is checked (FRENDY: 10).
    checkEvery: int = 10
    #: The fewest ladders drawn before the target is first checked; the band
    #: bounds are placed on these ladders' totals.
    minimumLadders: int = 16
    #: Background cross sections (b) of the Bondarenko factors in the statistics.
    sigma0: Tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0)

    def __post_init__(self):
        if self.errorTarget is not None and not self.errorTarget > 0:
            raise ValueError(f"errorTarget must be positive; got {self.errorTarget}")
        if self.checkEvery < 2:
            raise ValueError(f"checkEvery must be at least 2 ladders; got {self.checkEvery}")
        if self.minimumLadders < 2:
            raise ValueError(f"minimumLadders must be at least 2; got {self.minimumLadders}")


def _nativeKernel():
    try:
        from . import _rm_native
    except ImportError:
        return None
    return _rm_native if hasattr(_rm_native, "urr_ladder") else None


def bandBounds(totals: np.ndarray, bins: int) -> np.ndarray:
    """PURR's band boundaries (``tval``) from the totals given; the last is +inf.

    Parameters
    ----------
    totals
        Total cross sections of the samples, in barn (any number of samples
        large enough for the bins).
    bins
        Number of bands.

    Returns
    -------
    numpy.ndarray
        ``bins`` upper bounds in barn, increasing, the last ``inf``. Each of the
        others is one of the sorted samples, chosen so that the bands are finer in
        both tails; a bound that does not exceed the previous one is set to 1.05
        times it.
    """
    es = np.sort(np.asarray(totals, dtype=float))
    nsamp = len(es)
    nebin = int(nsamp / (bins - 10 + 1.76))
    ibin = max(nebin // 200, 1)
    tval = np.empty(bins)
    for i in range(1, bins):
        ibin = min(ibin, nsamp)
        tval[i - 1] = es[ibin - 1]
        if i > 1 and tval[i - 1] <= tval[i - 2]:
            tval[i - 1] = tval[i - 2] + tval[i - 2] / 20
        if i == 1:
            ibin += nebin // 40
        elif i == 2:
            ibin += nebin // 10
        elif i == 3:
            ibin += nebin // 4
        elif i == 4:
            ibin += nebin // 2
        elif 4 < i < bins - 5:
            ibin += nebin
        elif i == bins - 5:
            ibin += nebin // 2
        elif i == bins - 4:
            ibin += nebin // 4
        elif i == bins - 3:
            ibin += nebin // 10
        elif i == bins - 2:
            ibin += nebin // 40
        elif i == bins - 1:
            ibin += nebin // 200
    tval[-1] = np.inf
    return tval


def competitionFlags(competingMTs: Sequence[int]):
    """``(inelastic, absorption)`` as PURR sets them from the competing reactions.

    Parameters
    ----------
    competingMTs
        MTs of the reactions that compete in the URR. MT 4 and below, 18, 19 and
        102 are ignored.

    Returns
    -------
    tuple of int
        ``inelastic``: -1 if no MT from 51 to 91 competes, that MT if exactly one
        does, 4 if several do. ``absorption``: -1 if no other MT competes, that MT
        if exactly one does, 0 if several do.
    """
    inelastic, absorption = -1, -1
    for mt in competingMTs:
        if mt <= 4 or mt in (18, 19, 102):
            continue
        if 51 <= mt <= 91:
            inelastic = mt if inelastic < 0 else 4
        else:
            absorption = mt if absorption < 0 else 0
    return inelastic, absorption


def _prepared(region, context, competitiveThreshold=np.inf):
    """The URR spin groups of a model region, prepared even when LSSF=1, GX opened at ``competitiveThreshold``."""
    from .unresolved import prepare_unresolved, with_competition_opened

    source = region.tabulatedWidths
    if getattr(source, "selfShieldingOnly", False):
        region = replace(region, tabulatedWidths=replace(source, selfShieldingOnly=False))
    return with_competition_opened(prepare_unresolved(region, context, [], check_grid=False), competitiveThreshold)


def _psiChi(x, xi):
    """SLBW Doppler line shapes (ENDF-102 D.1.4): ψ, χ from the Faddeeva function."""
    from scipy.special import wofz

    w = wofz(0.5 * xi * (x + 1j))
    factor = 0.5 * np.sqrt(np.pi) * xi
    return factor * w.real, factor * w.imag


def _sequence(group, energy):
    """A spin sequence's frozen parameters at ``energy``."""
    from .channel_functions import neutral_channel_functions

    ctx = group.context
    k2 = ctx.k_squared_per_ev * energy
    rho = np.sqrt(k2) * float(group.channel_radius.evaluate([energy])[0])
    p, _, _ = neutral_channel_functions(group.l, np.array([rho]))
    _, _, phi = neutral_channel_functions(
        group.l, np.array([np.sqrt(k2) * float(group.phase_radius.evaluate([energy])[0])]))
    means = np.array([float(v.evaluate([energy])[0]) for v in group.averages])
    if group.reduced_neutron and means[0] > 0:
        means[0] = means[0] * np.sqrt(energy) * group.degrees[0] * float(p[0]) / rho
    return dict(group=group, D=float(group.spacing.evaluate([energy])[0]), means=means,
                degrees=np.asarray(group.degrees, dtype=float), phi=float(phi[0]), k2=k2,
                g=(2 * group.spin + 1) / (2 * (2 * ctx.target_spin + 1)))


def _goeMatrix(rng):
    """The diagonal and the squared off-diagonal of one tridiagonal GOE matrix."""
    size = GOE_BLOCK + GOE_BLOCK // 4
    return rng.standard_normal(size), rng.chisquare(np.arange(size - 1, 0, -1)) / 2.0


def _eigenvalues(diagonals, squared, native=None):
    """The sorted eigenvalues of symmetric tridiagonal matrices, one per row."""
    if native is not None and hasattr(native, "urr_eigenvalues"):
        # Last row first: the QL iteration converges in fewer sweeps with the small off-diagonals at the top.
        values = diagonals[:, ::-1].copy()
        if not native.urr_eigenvalues(*values.shape, values.reshape(-1), squared[:, ::-1].ravel()):
            raise RuntimeError("GOE eigenvalues did not converge")
        return np.sort(values, axis=1)
    from scipy.linalg.lapack import dsterf

    values = np.empty_like(diagonals)
    for row, (diagonal, square) in enumerate(zip(diagonals, squared)):
        values[row], info = dsterf(diagonal, np.sqrt(square))
        if info != 0:
            raise RuntimeError(f"GOE eigenvalues did not converge (dsterf info {info})")
    return np.sort(values, axis=1)


def _goeSpacings(matrices, native=None):
    """The level spacings of :func:`_goeMatrix` matrices, of unit mean: a row of :data:`GOE_BLOCK` for each."""
    eigenvalues = _eigenvalues(*(np.array(v) for v in zip(*matrices)), native)
    size = eigenvalues.shape[1]
    radius2 = 2.0 * size
    first = (size - GOE_BLOCK) // 2
    lam = np.clip(eigenvalues[:, first:first + GOE_BLOCK + 1], -np.sqrt(radius2), np.sqrt(radius2))
    unfolded = (lam * np.sqrt(np.maximum(radius2 - lam * lam, 0.0))
                + radius2 * np.arcsin(lam / np.sqrt(radius2))) / (2 * np.pi)
    spacings = np.diff(unfolded, axis=1)
    return spacings * (GOE_BLOCK / spacings.sum(axis=1))[:, None]


def _widths(rng, seq, n):
    """``n`` levels' neutron, capture, fission and competitive widths from the exact chi-square."""
    widths = []
    for mean, nu in zip(seq["means"], seq["degrees"]):
        if mean <= 0:
            widths.append(np.zeros(n))
        elif nu <= 0:
            widths.append(np.full(n, mean))
        else:
            widths.append(mean * rng.chisquare(nu, n) / nu)
    while len(widths) < 4:
        widths.append(np.zeros(n))
    return widths


def _rings(levels, rng, seq, emin, emax, native=None):
    """A sequence's ladder over ``[emin, emax)``: independent periodic rings of
    :data:`RING_LEVELS` levels, each ``(start, period, energies, widths)``.

    Energies come from ``levels`` and widths from ``rng``, so two spacing laws compare
    on the same widths and samples.
    """
    period = RING_LEVELS * seq["D"]
    starts = emin + period * np.arange(np.ceil((emax - emin) / period))
    matrices, origins = [], []
    for _ in starts:
        matrices += [_goeMatrix(levels) for _ in range(RING_LEVELS // GOE_BLOCK)]
        origins.append(levels.uniform())
    rings = []
    for start, origin, spacings in zip(starts, origins, _goeSpacings(matrices, native).reshape(-1, RING_LEVELS)):
        offsets = np.concatenate([[0.0], np.cumsum(spacings[:-1])]) / spacings.sum()
        rings.append((start, period, start + period * np.sort((origin + offsets) % 1.0), _widths(rng, seq, RING_LEVELS)))
    return rings


def _ladderSpan(sequences):
    """The span ``(emin, emax)`` of the samples: PURR's ladder less its margins.

    The rings repeat periodically, so the span needs no margin for the reach.
    """
    density = sum(1.0 / s["D"] for s in sequences)
    dmin = min(s["D"] for s in sequences)
    emin = 10.0
    return emin, emin + 0.9 * NERMAX * dmin - 2.0 * NAVOID / density


def _interference(er, gn, gt, period, native=None):
    """Each level's sum over the others of the ring, and all their images, of
    ``Γn_s / (E_s - E_r + i (Γ_r + Γ_s) / 2)``: ``Γn_s (π/L) cot(π z / L)``."""
    u = np.exp((2j * er - gt) * np.pi / period)
    v = np.exp((-2j * er - gt) * np.pi / period)
    if native is not None and hasattr(native, "urr_interference"):
        qr, qi = np.empty(len(er)), np.empty(len(er))
        native.urr_interference(len(er), np.ascontiguousarray(u.real), np.ascontiguousarray(u.imag),
                                np.ascontiguousarray(v.real), np.ascontiguousarray(v.imag),
                                np.ascontiguousarray(gn, dtype=float), qr, qi)
        return 1j * (np.pi / period) * (qr + 1j * qi)
    w = u[None, :] * v[:, None]
    terms = 1j * (np.pi / period) * gn[None, :] * (w + 1.0) / (w - 1.0)
    np.fill_diagonal(terms, 0.0)
    return terms.sum(axis=1)


def _coefficients(seq, er, gn, gg, gf, gt, period, native=None):
    """Each level's ψ and χ coefficients of the multilevel elastic, ψ of capture and
    fission (barn), and the elastic's constant, on a ring of ``period``."""
    c = np.pi * 0.01 / seq["k2"] * seq["g"]
    sigma0 = 4 * c * gn / gt
    phi = seq["phi"]
    q = _interference(er, gn, gt, period, native)
    y = np.pi * gt / period
    cel = sigma0 * (np.cos(2 * phi) - 1.0 + gn / gt * (y / np.tanh(y))) - sigma0 * q.imag
    sel = sigma0 * np.sin(2 * phi) - sigma0 * q.real
    constant = -c * (np.pi * gn.sum() / period) ** 2
    return cel, sel, sigma0 * gg / gt, sigma0 * gf / gt, constant


def _estimates(C, S, T, sigma0, transportXS=None, multiplySmooth=True):
    """A table's estimates from its ladder sums, over any leading axes.

    ``C`` (..., M) samples per band, ``S`` (..., 4, M) their sums of total,
    elastic, fission and capture, ``T`` (..., 4) the sums over all samples.
    Returns the band probabilities, the factors, each band's share
    ``p · factor`` of the dilute average, and the Bondarenko factors ``f(σ0)``
    of the four rows from the bands' cross sections, ``(..., 4, K)``.
    """
    n = C.sum(-1)
    p = C / n[..., None]
    means = np.where(C[..., None, :] > 0, S / np.maximum(C, 1)[..., None, :], 0.0)
    overall = T / n[..., None]
    live = overall != 0
    factor = np.where(live[..., None], means / np.where(live, overall, 1.0)[..., None], 1.0)
    contribution = p[..., None, :] * factor
    if transportXS is not None:
        # OpenMC multiplies the partial factors by smooth elastic, fission
        # and ALL non-fission absorption, then reconstructs the total. The
        # published total row is not used by the transport reader.
        elastic, fission, capture, inelastic = transportXS
        if multiplySmooth:
            means = factor * np.asarray([0., elastic, fission, capture])[..., None]
        else:
            # LSSF=0 tables carry absolute barns. OpenMC does not multiply
            # those partials by smooth cross sections.
            means = means.copy()
        means[..., 0, :] = means[..., 1:4, :].sum(-2) + inelastic
    dilute = (p[..., None, :] * means).sum(-1)
    shielding = np.empty(means.shape[:-1] + (len(sigma0),))
    for k, s0 in enumerate(sigma0):
        w = p / (means[..., 0, :] + s0)
        shielding[..., k] = (w[..., None, :] * means).sum(-1) / w.sum(-1)[..., None]
    shielding = np.where(dilute[..., None] != 0,
                         shielding / np.where(dilute != 0, dilute, 1.0)[..., None], 1.0)
    return dict(probability=p, factor=factor, contribution=contribution, shielding=shielding, crossSection=means.copy())


def _ladderStatistics(lc, ls, lt, sigma0, transportXS=None, multiplySmooth=True):
    """Estimates and their delete-one-ladder jackknife errors from per-ladder sums.

    ``lc`` (L, M), ``ls`` (L, 4, M), ``lt`` (L, 4): one row per ladder, the
    bands fixed. The ladders are independent and identically distributed
    given the bands, so the jackknife over them is the error of the table.
    """
    lc, ls, lt = (np.asarray(a, dtype=float) for a in (lc, ls, lt))
    L = lc.shape[0]
    C, S, T = lc.sum(0), ls.sum(0), lt.sum(0)
    full = _estimates(C, S, T, sigma0, transportXS, multiplySmooth)
    out = dict(full, ladders=L)
    if L < 2:
        for key, value in full.items():
            out[key + "Sigma"] = np.full_like(value, np.inf)
        return out
    loo = _estimates(C - lc, S - ls, T - lt, sigma0, transportXS, multiplySmooth)
    for key, value in loo.items():
        out[key + "Sigma"] = np.sqrt((L - 1) / L * ((value - value.mean(0)) ** 2).sum(0))
    return out


def _converged(stats, target):
    """Every band share and every relative ``f(σ0)`` error of a live row within ``target``."""
    for st in stats:
        # A row without an average (fission of a non-fissile) is all ones.
        for r in (r for r in range(4) if np.any(st["factor"][r] != 1.0)):
            if not np.all(st["contributionSigma"][r] <= target):
                return False
            if not np.all(st["shieldingSigma"][r] <= target * np.abs(st["shielding"][r])):
                return False
    return True


def _scaledTo(dilute, means, overall):
    """LSSF=0 bands with each partial row scaled to its ``dilute`` average; the total moves by what they moved."""
    out = means.copy()
    for r, value in zip((1, 2, 3), dilute):
        if overall[r] != 0:
            out[r] = means[r] * (value / overall[r])
    out[0] = means[0] + (out[1:4] - means[1:4]).sum(0)
    return out


def _periodicImages(period, reach, er, *values):
    """A ring's levels ``er`` repeated every ``period`` as far as ``reach`` past each end,
    with their ``values``."""
    copies = np.ceil(reach / period)
    shifts = period * np.arange(-copies, copies + 1)
    energies = np.ascontiguousarray((er[None, :] + shifts[:, None]).ravel(), dtype=float)
    return [energies] + [np.ascontiguousarray(np.tile(v, len(shifts)), dtype=float) for v in values]


def _accumulate(native, es, er, gt, cel, sel, ccap, cfis, delta, el, ca, fi):
    """Add the levels' Doppler-broadened elastic, capture and fission to the sorted samples ``es``."""
    if native is not None:
        native.urr_ladder(len(es), len(er), float(delta), REACH_WIDTHS, REACH_DOPPLER,
                          es, er, gt, cel, sel, ccap, cfis, el, ca, fi)
        return
    index, owner = _withinReach(es, er, gt, delta)
    if index is None:
        return
    x = 2.0 * (es[index] - er[owner]) / gt[owner]
    if delta > 0:
        psi, chi = _psiChi(x, gt[owner] / delta)
    else:
        psi, chi = 1.0 / (1.0 + x * x), x / (1.0 + x * x)
    el += np.bincount(index, cel[owner] * psi + sel[owner] * chi, len(es))
    ca += np.bincount(index, ccap[owner] * psi, len(es))
    fi += np.bincount(index, cfis[owner] * psi, len(es))


def _withinReach(es, er, gt, delta):
    """The (sample, level) pairs within each level's reach, as sample and level indices."""
    reach = REACH_WIDTHS * gt + np.maximum(REACH_WIDTHS * gt, REACH_DOPPLER * delta)
    lo = np.searchsorted(es, er - reach, side="left")
    hi = np.searchsorted(es, er + reach, side="right")
    counts = hi - lo
    if counts.sum() == 0:
        return None, None
    owner = np.repeat(np.arange(len(er)), counts)
    start = np.repeat(lo - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
    return np.arange(counts.sum()) + start, owner


def _nearLorentzians(native, es, er, gt, cel, sel, ccap, cfis, delta, el, ca, fi):
    """Subtract the 0 K Lorentzians of the pairs :func:`_accumulate` broadens."""
    if native is not None and hasattr(native, "urr_near_lorentzians"):
        native.urr_near_lorentzians(len(es), len(er), float(delta), REACH_WIDTHS, REACH_DOPPLER,
                                    es, er, gt, cel, sel, ccap, cfis, el, ca, fi)
        return
    index, owner = _withinReach(es, er, gt, delta)
    if index is None:
        return
    x = 2.0 * (es[index] - er[owner]) / gt[owner]
    psi, chi = 1.0 / (1.0 + x * x), x / (1.0 + x * x)
    el -= np.bincount(index, cel[owner] * psi + sel[owner] * chi, len(es))
    ca -= np.bincount(index, ccap[owner] * psi, len(es))
    fi -= np.bincount(index, cfis[owner] * psi, len(es))


def _farField(es, er, gt, coefficients, period, native=None):
    """The ring's 0 K Lorentzians, all levels and images, at ``es``: rows elastic, capture, fission."""
    cel, sel, ccap, cfis = (np.ascontiguousarray(v, dtype=float) for v in coefficients)
    out = np.zeros((3, len(es)))
    x, r = np.ascontiguousarray(es - es[0]), np.ascontiguousarray(er - es[0], dtype=float)
    gt = np.ascontiguousarray(gt, dtype=float)
    if native is not None and hasattr(native, "urr_far_field"):
        native.urr_far_field(len(es), len(er), float(period), x, r, gt, cel, sel, ccap, cfis, out[0], out[1], out[2])
        return out
    # -(Γ/2)(π/L)(w+1)/(w-1), w = exp(2πi(e-E)/L - πΓ/L); w - 1 and |w|² - 1 from w itself would cancel.
    a = -np.pi * gt / period
    psiScale = -0.5 * gt * np.pi / period * np.expm1(2.0 * a)
    for start in range(0, len(es), 2048):
        part = slice(start, start + 2048)
        phase = 2.0 * np.pi / period * (x[part, None] - r[None, :])
        half = np.sin(0.5 * phase)
        wi = np.exp(a) * np.sin(phase)
        dr = np.expm1(a) * np.cos(phase) - 2.0 * half * half
        d = dr * dr + wi * wi
        psi, chi = psiScale / d, (gt * np.pi / period) * wi / d
        out[0, part] = psi @ cel + chi @ sel
        out[1, part] = psi @ ccap
        out[2, part] = psi @ cfis
    return out


def _sampleAgain(e, rings, delta):
    """Elastic, capture and fission at the sample ``e`` with the tails beyond the reach heated too, and how far
    (b) below zero their being cold can take each: their ``Δ²/4`` times second derivative, all in absolute value.

    The mean of a 0 K Lorentzian at ``e ± Δ/√2`` is the heated one up to terms in ``Δ⁴``.
    """
    at, out, explained = np.array([e]), np.zeros(3), np.zeros(3)
    for er, gt, coefficients, period, constant, images in rings:
        near = np.zeros((3, 1))
        _accumulate(None, at, *images, delta, *near)
        out += near[:, 0]
        out[0] += constant
        _, owner = _withinReach(at, images[0], images[1], delta)
        for shifted in (at - delta / np.sqrt(2.0), at + delta / np.sqrt(2.0)):
            out += 0.5 * _farField(shifted, er, gt, coefficients, period, None)[:, 0]
            if owner is not None:
                levels, widths, cel, sel, ccap, cfis = (v[owner] for v in images)
                x = 2.0 * (shifted - levels) / widths
                psi, chi = 1.0 / (1.0 + x * x), x / (1.0 + x * x)
                out -= 0.5 * np.array([cel @ psi + sel @ chi, ccap @ psi, cfis @ psi])
        away = np.abs(e - er + period * np.arange(-2, 3)[:, None])
        cold = away > REACH_WIDTHS * gt + np.maximum(REACH_WIDTHS * gt, REACH_DOPPLER * delta)
        symmetric = np.where(cold, 6.0 * (0.5 * gt) ** 2 / away ** 4, 0.0).sum(0)
        interference = np.where(cold, gt / away ** 3, 0.0).sum(0)
        cel, sel, ccap, cfis = np.abs(coefficients)
        explained += 0.25 * delta ** 2 * np.array([cel @ symmetric + sel @ interference, ccap @ symmetric, cfis @ symmetric])
    return out, explained


_BACKGROUNDS = ("MF3 backgrounds, competition included, add up to", "MF3 MT2 background is",
                "MF3 MT18 background is", "MF3 MT102 background is")


def _refuseImpossibleBands(means, written, live, E, T):
    """Raise :class:`NegativeBackgroundError` on a populated band of a partial below zero or a total not above zero."""
    for row, name in enumerate(("total", "elastic", "fission", "capture")):
        for values in (means[row, live], written[row, live]):
            bad = values <= 0 if row == 0 else values < 0
            if np.any(bad):
                raise NegativeBackgroundError(
                    f"The {name} band of the probability table at {E:g} eV, {T:g} K is "
                    f"{values[bad].min():.4g} ({'not positive' if row == 0 else 'negative'}): "
                    f"the evaluation's {_BACKGROUNDS[row]} below zero there")


def _tablesAt(job, keepLadders=False):
    """The tables of one energy at every temperature: ``(nT, 6, bins)``, with
    their statistics (one dict per temperature) and, with ``keepLadders``,
    the per-ladder sums.

    Its own random stream, seeded by ``(seed, index)``, so the tables do not
    depend on how the energies are split between processes.
    """
    from kika._constants import BOLTZMANN_CONSTANT

    prepared, A, E, ie, temperatures, bkg, competitionBkg, options = job[:8]
    transportXS = job[8] if len(job) > 8 else [None] * len(temperatures)
    multiplySmooth = job[9] if len(job) > 9 else True
    dilute = job[10] if len(job) > 10 else None
    native = _nativeKernel() if options.native else None
    rng = np.random.default_rng([options.seed, ie])
    levels = np.random.default_rng([options.seed, ie, 1])
    nT, bins = len(temperatures), options.bins
    tables = np.zeros((nT, 6, bins))
    sequences = [_sequence(g, E) for g in prepared.groups]
    potential, seen = 0.0, set()
    for s in sequences:
        if s["group"].l not in seen:
            potential += 4 * np.pi * 0.01 / s["k2"] * (2 * s["group"].l + 1) * np.sin(s["phi"]) ** 2
            seen.add(s["group"].l)
    dopplers = [np.sqrt(4.0 * t * BOLTZMANN_CONSTANT * 1.0e6 * E / A) for t in temperatures]
    emin, emax = _ladderSpan(sequences)
    # The sums ladder by ladder: the table is their total, the errors their
    # jackknife.
    lc = np.zeros((nT, options.ladders, bins))
    ls = np.zeros((nT, options.ladders, 4, bins))
    lt = np.zeros((nT, options.ladders, 4))
    used = options.ladders
    # Per temperature, samples with total <= 0 and with elastic, fission, capture < 0.
    negative = np.zeros((nT, 4), dtype=np.int64)
    recomputed = np.zeros(nT, dtype=np.int64)
    # The band bounds come from the totals of the first ``pool`` ladders, not
    # PURR's first one: bounds move from seed to seed and the jackknife, which
    # holds them fixed, does not see it (on 16 ladders f(σ0) moves 0.06 of its
    # sigma against bounds on 64). Those ladders' samples wait until the
    # bounds exist.
    pool = min(options.minimumLadders, options.ladders)
    bounds = None
    waiting = []

    def binned(it, ladder, totals, elastic, fission, capture):
        which = np.minimum(np.searchsorted(bounds[it], totals, side="left"), bins - 1)
        lc[it, ladder] = np.bincount(which, minlength=bins)
        for row, values in enumerate((totals, elastic, fission, capture)):
            ls[it, ladder, row] = np.bincount(which, values, bins)
        lt[it, ladder] = [totals.sum(), elastic.sum(), fission.sum(), capture.sum()]
    for ladder in range(options.ladders):
        es = np.sort(rng.uniform(emin, emax, options.samples))
        el = np.zeros((nT, len(es)))
        ca = np.zeros((nT, len(es)))
        fi = np.zeros((nT, len(es)))
        drawn = []
        for s in sequences:
            for start, period, er, (gn, gg, gf, gx) in _rings(levels, rng, s, emin, emax, native):
                gt = gn + gg + gf + gx
                keep = gt > 0
                lo, hi = np.searchsorted(es, [start, start + period])
                if hi == lo or not keep.any():
                    continue
                er, gn, gg, gf, gt = (v[keep] for v in (er, gn, gg, gf, gt))
                *coefficients, constant = _coefficients(s, er, gn, gg, gf, gt, period, native)
                reach = REACH_WIDTHS * gt.max() + max(REACH_WIDTHS * gt.max(), REACH_DOPPLER * max(dopplers))
                images = _periodicImages(period, reach, er, gt, *coefficients)
                drawn.append((lo, hi, (er, gt, coefficients, period, constant, images)))
                # Beyond each level's reach its tail is the 0 K Lorentzian, summed over the whole ring in closed form.
                far = _farField(es[lo:hi], er, gt, coefficients, period, native)
                for it, delta in enumerate(dopplers):
                    _accumulate(native, es[lo:hi], *images, delta, el[it, lo:hi], ca[it, lo:hi], fi[it, lo:hi])
                    _nearLorentzians(native, es[lo:hi], *images, delta, el[it, lo:hi], ca[it, lo:hi], fi[it, lo:hi])
                    el[it, lo:hi] += far[0]
                    ca[it, lo:hi] += far[1]
                    fi[it, lo:hi] += far[2]
                    el[it, lo:hi] += constant
        samples = []
        for it in range(nT):
            # Where the levels nearly cancel, cold tails beyond heated ones can leave a sample just below zero; one
            # further below than they explain stays as it is and is refused.
            for j in np.flatnonzero((potential + el[it] < 0) | (ca[it] < 0) | (fi[it] < 0)):
                again, explained = _sampleAgain(es[j], [ring for lo, hi, ring in drawn if lo <= j < hi], dopplers[it])
                if np.all(np.array([potential + el[it, j], ca[it, j], fi[it, j]]) >= -explained):
                    el[it, j], ca[it, j], fi[it, j] = again
                    recomputed[it] += 1
            resonant = dict(elastic=potential + el[it], fission=fi[it], capture=ca[it])
            for name, values in resonant.items():
                if np.any(values < 0):
                    raise NegativeResonanceError(f"The resonance {name} cross section of a ladder sample is "
                                       f"{values.min():.4g} b at {E:g} eV, {temperatures[it]:g} K, which the "
                                       "resonance sums cannot give: a numerical fault of kika")
            # The MF3 backgrounds are added with their sign, as the evaluation states them.
            elastic = resonant["elastic"] + bkg[2]
            capture = resonant["capture"] + bkg[102]
            fission = resonant["fission"] + bkg[18]
            total = elastic + capture + fission + competitionBkg
            negative[it] += [np.count_nonzero(total <= 0), np.count_nonzero(elastic < 0),
                             np.count_nonzero(fission < 0), np.count_nonzero(capture < 0)]
            samples.append((total, elastic, fission, capture))
        if bounds is None:
            # Held in float32 but the totals, which decide the band: 6e-8 per
            # sample against a 5e-3 target, and 40 % of the memory (64 ladders
            # x 6 temperatures: ~75 MB a process instead of ~120).
            waiting.append([(s[0],) + tuple(v.astype(np.float32) for v in s[1:]) for s in samples])
            if len(waiting) == pool:
                bounds = [bandBounds(np.concatenate([w[it][0] for w in waiting]), bins) for it in range(nT)]
                for n, held in enumerate(waiting):
                    for it in range(nT):
                        binned(it, n, *held[it])
                waiting = []
        else:
            for it in range(nT):
                binned(it, ladder, *samples[it])
        if (options.errorTarget is not None and ladder + 1 >= options.minimumLadders
                and (ladder + 1 - options.minimumLadders) % options.checkEvery == 0
                and ladder + 1 < options.ladders):
            n = ladder + 1
            if _converged([_ladderStatistics(lc[it, :n], ls[it, :n], lt[it, :n], options.sigma0, transportXS[it], multiplySmooth)
                           for it in range(nT)], options.errorTarget):
                used = n
                break
    lc, ls, lt = lc[:, :used], ls[:, :used], lt[:, :used]
    stats = [_ladderStatistics(lc[it], ls[it], lt[it], options.sigma0, transportXS[it], multiplySmooth) for it in range(nT)]
    converged = None if options.errorTarget is None else _converged(stats, options.errorTarget)
    for it, st in enumerate(stats):
        st["converged"] = converged
        st["negativeSamples"] = negative[it]
        st["recomputedSamples"] = recomputed[it]
    counts, sums, everything = lc.sum(1), ls.sum(1), lt.sum(1)
    for it in range(nT):
        n = counts[it].sum()
        means = np.where(counts[it] > 0, sums[it] / np.maximum(counts[it], 1), 0.0)
        overall = everything[it] / n
        safe = np.where(overall != 0, overall, 1.0)
        factors = np.where(overall[:, None] != 0, means / safe[:, None], 1.0)
        # Seven significant digits and a last 1, as acefc.f90 (5979-5981) writes the CDF.
        cdf = np.array([float(f"{c:.6e}") for c in np.cumsum(counts[it] / n)])
        cdf[-1] = 1.0
        tables[it, 0] = cdf
        if multiplySmooth:
            tables[it, 1:5] = factors
        else:
            tables[it, 1:5] = means if dilute is None else _scaledTo(dilute, means, overall)
        _refuseImpossibleBands(means, tables[it, 1:5], counts[it] > 0, E, temperatures[it])
        # Placeholder, unused by OpenMC (nuclide.cpp:963-987). In ACE it is 1.0, a
        # unit factor for LSSF=1 but 1 MeV per collision for LSSF=0 (acefc.f90:5972).
        tables[it, 5] = 1.0e6
    if keepLadders:
        return tables, stats, dict(counts=lc, sums=ls, totals=lt)
    return tables, stats


def probabilityTables(region, context, energies, temperatures, *,
                      background: Optional[Dict[int, np.ndarray]] = None,
                      competing: Sequence[int] = (),
                      options: ProbabilityTableOptions = ProbabilityTableOptions(),
                      workers: int = 1, transportXS=None, competitiveThreshold: float = np.inf):
    """``{T: ProbabilityTables}`` at the temperatures (K) on ``energies`` (eV).

    ``region`` is the model's ``UnresolvedRegion``, ``context`` the
    :class:`~kika.processing.resonances.NeutronContext`. ``background`` gives a
    smooth cross section per MT (1, 2, 18, 102) at each energy (``probabilityTableInputs``);
    ``competing`` the MTs whose smooth cross sections compete in the URR, for
    the flags; ``competitiveThreshold`` (``competitionThreshold``) where a
    competitive width that rises from zero opens.

    Each table carries its statistical error as ``statistics``
    (``ProbabilityTableStatistics``); ``options.errorTarget`` draws
    ladders at each energy only until that error is reached. ``transportXS``
    optionally maps each kelvin temperature to an (nE, 4) array of smooth
    elastic, fission, non-fission absorption and competing inelastic XS (b).
    With it, shielding and its stopping error follow OpenMC's actual reader;
    without it they describe the unscaled ladder cross sections. Fixed-count
    table values are unaffected by this diagnostic choice.

    Parameters
    ----------
    region
        The unresolved region of a model ``Resonances``, with its tabulated
        widths. If they are self-shielding only (LSSF=1) the tables hold factors
        on the smooth cross sections; otherwise absolute cross sections in barn.
    context : NeutronContext
        Target mass ratio and spin.
    energies
        One-dimensional array of energies in eV at which a table is made.
    temperatures
        A temperature or a sequence of them, in K. All are computed together on
        the same ladders.
    background
        Mapping from MT to an array of smooth cross sections in barn, one value
        per energy. MTs 2, 18 and 102 give the backgrounds of elastic, fission
        and capture; MT 1, if present, adds the competition (total minus those
        three) to the total. A missing MT is zero. None means no background.
    competing
        MTs of the competing reactions, used only for the flags
        ``inelastic`` and ``absorption`` of the result.
    options : ProbabilityTableOptions
        Default ``ProbabilityTableOptions()``: 20 bands, between 16 and 4096
        ladders of 10000 samples each, stopping at a statistical error of 5e-3,
        seed 1.
    workers
        Processes, each taking a whole energy at a time. 1, the default, runs in
        this process; more is used only when there is more than one energy and
        this process may start processes. ``KIKA_WORKERS`` is not read. The tables
        do not depend on it.
    transportXS
        Mapping from every temperature in K (as a float) to a finite, non-negative
        array of shape ``(len(energies), 4)`` in barn: smooth elastic, fission,
        non-fission absorption and inelastic. None describes the ladder cross
        sections themselves.
    competitiveThreshold
        Energy in eV at which a competitive width that rises from zero opens.
        ``inf``, the default, changes nothing.

    Returns
    -------
    dict of float to ProbabilityTables
        One entry per temperature (as a float, in K). Each holds ``energies``,
        ``table`` of shape ``(len(energies), 6, bins)``, the interpolation law 2,
        the ``inelastic`` and ``absorption`` flags and the ``statistics``. In
        ``table``, row 0 is the cumulative probability of the bands and rows 1 to
        4 the total, elastic, fission and capture values of each band (factors for
        a self-shielding-only region, barn otherwise); row 5 is filled with 1e6
        and is not used in transport.

    Raises
    ------
    ValueError
        If a ``transportXS`` array is not finite, non-negative and of shape
        ``(len(energies), 4)``.
    KeyError
        If ``transportXS`` lacks one of the temperatures.
    NegativeBackgroundError
        If a negative MF3 background makes a band of a table a partial below zero or
        a total not above zero (the first one found).
    NegativeResonanceError
        If the resonance part of a sample is below zero, a numerical fault of kika.
    """
    from kika.nuclear_data.model import ProbabilityTables, ProbabilityTableStatistics

    temperatures = [float(t) for t in np.atleast_1d(temperatures)]
    energies = np.asarray(energies, dtype=float)
    results = _run(_tablesAt, region, context, energies, temperatures, background, options, workers, transportXS,
                   competitiveThreshold)
    tables = np.stack([r[0] for r in results], axis=1)              # (nT, nE, 6, bins)
    inelastic, absorption = competitionFlags(competing)
    out = {}
    for it, t in enumerate(temperatures):
        st = [r[1][it] for r in results]

        def stack(key):
            return np.stack([s[key] for s in st])

        statistics = ProbabilityTableStatistics(
            ladders=np.array([s["ladders"] for s in st]), sigma0=np.asarray(options.sigma0, dtype=float),
            probabilitySigma=stack("probabilitySigma"), factorSigma=stack("factorSigma"),
            contributionSigma=stack("contributionSigma"), shielding=stack("shielding"),
            shieldingSigma=stack("shieldingSigma"), crossSectionSigma=stack("crossSectionSigma"),
            negativeSamples=stack("negativeSamples"), recomputedSamples=stack("recomputedSamples"), errorTarget=options.errorTarget,
            converged=None if options.errorTarget is None else np.array([s["converged"] for s in st]),
            shieldingBasis="openmc_transport" if transportXS is not None else "ladder_cross_sections")
        out[t] = ProbabilityTables(energies=energies, table=tables[it], interpolation=2,
                                   inelastic=inelastic, absorption=absorption,
                                   multiplySmooth=bool(region.tabulatedWidths.selfShieldingOnly),
                                   statistics=statistics)
    return out


def _ladderAccumulators(region, context, energies, temperatures, *, background=None,
                        competing=(), options=ProbabilityTableOptions(), workers=1):
    """Per energy, the per-ladder sums behind :func:`probabilityTables` (diagnostics):
    ``counts`` (nT, L, M), ``sums`` (nT, L, 4, M), ``totals`` (nT, L, 4)."""
    temperatures = [float(t) for t in np.atleast_1d(temperatures)]
    results = _run(partial(_tablesAt, keepLadders=True), region, context,
                   np.asarray(energies, dtype=float), temperatures, background, options, workers)
    return [r[2] for r in results]


def _run(task, region, context, energies, temperatures, background, options, workers, transportXS=None,
         competitiveThreshold=np.inf):
    """``task`` on every energy's job, in ``workers`` processes."""
    prepared = _prepared(region, context, competitiveThreshold)
    multiplySmooth = bool(region.tabulatedWidths.selfShieldingOnly)
    background = background or {}
    if transportXS is not None:
        transportXS = {float(t): np.asarray(transportXS[float(t)], dtype=float)
                       for t in temperatures}
        for values in transportXS.values():
            if values.shape != (len(energies), 4) or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError("transportXS must provide finite nonnegative (nE, 4) arrays "
                                 "of elastic, fission, non-fission absorption and inelastic XS")

    def bkgAt(mt, ie):
        return float(np.asarray(background[mt])[ie]) if mt in background else 0.0

    exact = None
    if not multiplySmooth:
        from .unresolved import _physics

        exact = _physics(energies, prepared.groups)
    jobs = []
    for ie, E in enumerate(energies):
        bkg = {mt: bkgAt(mt, ie) for mt in (2, 18, 102)}
        competitionBkg = (bkgAt(1, ie) - bkg[2] - bkg[18] - bkg[102]) if 1 in background else 0.0
        dilute = None if exact is None else tuple(float(exact[mt][ie]) + bkg[mt] for mt in (2, 18, 102))
        jobs.append((prepared, float(context.atomic_weight_ratio), float(E), ie, temperatures,
                     bkg, competitionBkg, options,
                     [None if transportXS is None else transportXS[t][ie] for t in temperatures], multiplySmooth,
                     dilute))
    from kika.processing.workers import can_spawn
    if workers > 1 and len(jobs) > 1 and can_spawn():
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            return list(pool.map(task, jobs))
    return [task(job) for job in jobs]


# ----------------------------------------------------------------------
# PURR's inputs: the energy grid, the backgrounds and the competition
# ----------------------------------------------------------------------

#: RECONR/PURR's standard grid (``egridu``), used to fill gaps in the URR grid.
EGRIDU = np.array([
    1.0e1, 1.25e1, 1.5e1, 1.7e1, 2.0e1, 2.5e1, 3.0e1, 3.5e1, 4.0e1, 5.0e1, 6.0e1, 7.2e1,
    8.5e1, 1.0e2, 1.25e2, 1.5e2, 1.7e2, 2.0e2, 2.5e2, 3.0e2, 3.5e2, 4.0e2, 5.0e2, 6.0e2,
    7.2e2, 8.5e2, 1.0e3, 1.25e3, 1.5e3, 1.7e3, 2.0e3, 2.5e3, 3.0e3, 3.5e3, 4.0e3, 5.0e3,
    6.0e3, 7.2e3, 8.5e3, 1.0e4, 1.25e4, 1.5e4, 1.7e4, 2.0e4, 2.5e4, 3.0e4, 3.5e4, 4.0e4,
    5.0e4, 6.0e4, 7.2e4, 8.5e4, 1.0e5, 1.25e5, 1.5e5, 1.7e5, 2.0e5, 2.5e5, 3.0e5, 3.5e5,
    4.0e5, 5.0e5, 6.0e5, 7.2e5, 8.5e5, 1.0e6, 1.25e6, 1.5e6, 1.7e6, 2.0e6, 2.5e6, 3.0e6,
    3.5e6, 4.0e6, 5.0e6, 6.0e6, 7.2e6, 8.5e6])
#: A gap wider than this ratio is filled from :data:`EGRIDU` (``wide``).
WIDE = 1.26


def sigfig(x: float, digits: int = 7, shade: int = 0) -> float:
    """NJOY's ``sigfig`` (``util.f90``): ``x`` to ``digits`` figures, shaded by ``shade`` in the last."""
    if x == 0:
        return 0.0
    a = np.log10(abs(x))
    power = int(a)
    if a < 0:
        power -= 1
    power = digits - 1 - power
    ii = int(np.floor(x * 10.0 ** power + 10.0 ** (digits - 11) + 0.5))
    if ii >= 10 ** digits:
        ii //= 10
        power -= 1
    return (ii + shade) * 10.0 ** (-power) * 1.0000000000001


def unresolvedGrid(region) -> np.ndarray:
    """The unresolved-range energy grid, as NJOY's PURR builds it (``rdf2un``): the range's ends, shaded
    inward, the parameters' interior nodes, and the standard grid in the gaps."""
    source = region.tabulatedWidths
    lo, hi = float(region.domainMin), float(region.domainMax)
    first = source.spinGroups[0] if source.spinGroups else None
    declared = (first.levelSpacingEnergies if first is not None and first.levelSpacingEnergies is not None
                else source.energyGrid)
    independent = declared is None
    nodes = {sigfig(lo, 7, +1), sigfig(hi, 7, -1)}
    if declared is not None:
        nodes.update(float(e) for e in np.asarray(declared)[1:-1] if lo <= e <= hi)
    nodes = sorted(nodes)
    out = [nodes[0]]
    for a, b in zip(nodes[:-1], nodes[1:]):
        if independent or b >= WIDE * a:
            et = a
            while True:
                above = EGRIDU[EGRIDU > et + et / 100]
                et = float(above[0]) if above.size else b
                if et >= b:
                    break
                out.append(et)
        out.append(b)
    return np.array(out)


#: The MF3 sections PURR reads (``rdf3un``): their thresholds decide the competition.
def _readsMf3(mt: int) -> bool:
    return (mt < 6 or 10 < mt < 12 or 15 < mt < 43 or 43 < mt < 46 or 49 < mt < 92
            or 100 < mt < 110 or 110 < mt < 118 or 150 < mt <= 200 or mt >= 600) and mt <= 891


def _threshold(form) -> float:
    """Where a reaction starts as PURR reads it: the point before its first nonzero value.

    PURR reads MF3 from the ENDF tape with ``gety1``, which skips all but the
    last zero before the first nonzero point (``endf.f90:1974-1999``). An MF3 tabulated from 1e-5 eV with zeros up to a
    MeV threshold (ENDF/B-VIII.1 Pu-240 MT20, 21, 38) starts at that MeV
    threshold, not at the table's first energy. A reaction that is zero
    everywhere never starts.
    """
    background = getattr(form, "background", None)
    if background is not None:
        pieces = (background.resolvedRegion, background.unresolvedRegion, background.fastRegion)
        return min((_threshold(p) for p in pieces if p is not None), default=np.inf)
    x = getattr(form, "xs", None)
    y = getattr(form, "ys", None)
    if x is None and hasattr(form, "toEndfRegions"):
        x, y, _ = form.toEndfRegions()
    if x is None or y is None:
        return float(form.domainMin)
    nonzero = np.flatnonzero(np.asarray(y, dtype=float) != 0.0)
    if not nonzero.size:
        return np.inf
    return float(np.asarray(x, dtype=float)[max(int(nonzero[0]) - 1, 0)])


def _mf3Sections(suite, form):
    """``{MT: cross-section function}`` of the reactions PURR reads."""
    sections = {}
    for container in (suite.reactions, suite.sums, suite.fissionComponents):
        for reaction in container:
            mt = reaction.ENDF_MT
            if mt is None or mt in sections or not _readsMf3(mt):
                continue
            f = form(reaction.crossSection)
            if f is not None:
                sections[mt] = f
    return sections


def competitionThreshold(suite, form=None):
    """Where the competition opens: the lowest threshold of a competing reaction (eV).

    The reactions are :func:`probabilityTableInputs`' (MT > 4 but fission and capture),
    each starting as :func:`_threshold` reads it; ``inf`` with none.
    """
    if form is None:
        def form(component):
            forms = component.forms if component is not None else None
            if not forms:
                return None
            return forms.get("eval") or next(iter(forms.values()))
    starts = [_threshold(f) for mt, f in _mf3Sections(suite, form).items()
              if mt > 4 and mt not in (18, 19, 102)]
    return min(starts, default=np.inf)


def probabilityTableInputs(suite, energies, form=None):
    """``(background, competing)`` for :func:`probabilityTables`, by NJOY PURR's rules.

    ``form(component)`` returns the evaluated cross-section function of a
    reaction (default: the ``eval`` form, else the first). The competition
    exists only where the total exceeds elastic + fission + capture; then
    every reaction PURR reads whose threshold is below the top of the grid
    competes. For LSSF=1 the elastic, fission and capture backgrounds are
    zero -- the file's MF3 *is* the average -- and only the competition is
    kept in the total (``purr.f90:1195-1232``); for LSSF=0 the MF3 values are
    the backgrounds.
    """
    energies = np.asarray(energies, dtype=float)
    if form is None:
        def form(component):
            forms = component.forms if component is not None else None
            if not forms:
                return None
            return forms.get("eval") or next(iter(forms.values()))
    sections = _mf3Sections(suite, form)
    at = energies.copy()
    at[0] *= 1.0 + 1e-6
    at[-1] *= 1.0 - 1e-6

    def value(mt):
        return np.asarray(sections[mt].evaluate(at), dtype=float) if mt in sections else np.zeros(len(at))

    parts = value(2) + value(18) + value(102)
    if 1 in sections:
        total = value(1)
    else:
        # No MT1: the sum of the exclusive reactions, which is what it states.
        total = np.zeros(len(at))
        for reaction in suite.reactions:
            f = form(reaction.crossSection)
            if f is not None:
                total = total + np.asarray(f.evaluate(at), dtype=float)
    excess = total - parts
    tol = 1.0e-6
    competing = []
    start = np.flatnonzero(excess > 1.0e-12)
    if start.size:
        for mt, f in sorted(sections.items()):
            if mt > 4 and mt not in (18, 19, 102) and (1.0 + 1e-6) * _threshold(f) < energies[-1]:
                competing.append(mt)
    lssf = bool(getattr(suite.resonances.unresolved.tabulatedWidths, "selfShieldingOnly", False))
    if lssf:
        competition = np.where(excess > tol * total, excess, 0.0)
        if not competing:
            competition[:] = 0.0
        else:
            competition[energies < energies[start[0]]] = 0.0
        background = {1: competition, 2: np.zeros(len(at)), 18: np.zeros(len(at)), 102: np.zeros(len(at))}
    else:
        background = {1: total, 2: value(2), 18: value(18), 102: value(102)}
    return background, competing
