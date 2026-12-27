"""Derivatives of the 0 K cross sections with respect to the listed resonance parameters.

Every derivative is a closed formula in the numbers the evaluation lists (energies,
widths, scattering radii; only the slope of a charged penetrability is a difference), through the conversion the reconstruction applies to them:
a listed width keeps its value when its resonance energy moves, so the reduced
amplitude and the reference shift move with it.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import local

import numpy as np
from scipy.sparse import issparse

from ._rm_acceleration import MAX_CHANNELS, _native
from .channel_functions import neutral_channel_functions, neutral_shift_difference
from .derivative_checks import check_region, check_values
from .parallel import _lower_thread_priority
from .parameter_matching import ListedResonance
from .prepare import UnsupportedResonanceError, prepare_resonances
from .r_matrix import RMLChannel, _ChannelFunctions
from .radii import RadiusFunction

__all__ = ["ResonanceParameter", "ResolvedDerivatives", "prepare_resolved_derivatives"]

_BLOCK_BYTES = 32 * 1024**2


@dataclass(frozen=True)
class ResonanceParameter:
    """One listed number of a resolved region, a member of ``ResolvedDerivatives.parameters``.

    Attributes
    ----------
    group : int or None
        Index of its spin group in the resonances of the evaluation. None for a scattering radius.
    resonance : int or None
        Its row in that group. None for a scattering radius.
    name : str
        ``ER`` (resonance energy), ``GN``, ``GG``, ``GF``, ``GFA``, ``GFB`` (widths), ``GAM1``...
        (the widths of an R-matrix limited group, in channel order), or ``AP0``, ``AP1``...
        (the scattering radius of that orbital momentum).
    value : float
        The number listed: in eV, or in fm for a radius.
    """
    group: int | None
    resonance: int | None
    name: str
    value: float


def _shift_derivative(l, rho, p, s):
    """rho dS/drho of a neutral open channel."""
    regular = s + l
    return (2 * l + 1) * regular - regular**2 - rho**2 + p**2


def _reference_slope(channel, energies):
    """d ln P / dE_lambda of a channel's reference penetrability, at each listed energy."""
    if channel.effective or channel.penetrability != "calculate":
        return np.zeros(len(energies))
    channel_energy = channel.channel_energy(energies)
    reference = abs(channel_energy)
    if channel.charge_strength:
        return _log_slope(channel, reference) * channel.cm_ratio / channel_energy
    rho = np.sqrt(channel.k_squared(reference)) * channel.radius.constant
    s = neutral_channel_functions(channel.l, rho, phase=False)[1]
    return (1 - 2 * s) * channel.cm_ratio / (2 * channel_energy)


def _log_slope(channel, reference):
    """d ln P / d ln E of a charged channel: no closed form in eta, so a central difference of order 8."""
    from .coulomb import charged_channel_log_functions

    def log_p(e):
        k = np.sqrt(channel.k_squared(e))
        return charged_channel_log_functions(channel.l, channel.charge_strength / k,
                                             k * channel.radius.constant)[0]
    step = 0.02
    total = np.zeros(len(reference))
    for k, weight in enumerate((4 / 5, -1 / 5, 4 / 105, -1 / 280), start=1):
        total += weight * (log_p(reference * np.exp(k * step)) - log_p(reference * np.exp(-k * step)))
    return total / step


class _BreitWignerSector:
    """The levels of one L block, single- or multi-level."""

    def __init__(self, group, context, multilevel, radius_moves_widths):
        self.group, self.context, self.momentum = group, group.context or context, group.l
        self.multilevel, self.radius_moves_widths = multilevel, radius_moves_widths
        self.mts = {2, 102, 18}
        levels = sorted(group.levels, key=lambda lv: lv.spin)
        self.parameters = [[ResonanceParameter(lv.source.group, lv.source.row, name, value) for name, value in
                            (("ER", lv.energy), ("GN", lv.neutron), ("GG", lv.capture), ("GF", lv.fission))]
                           for lv in levels]
        take = lambda name: np.array([getattr(lv, name) for lv in levels], dtype=float)
        self.er, self.gn, self.gg, self.gf, self.gx = map(take, ("energy", "neutron", "capture", "fission", "competitive"))
        self.weight = (2 * take("spin") + 1) / (2 * (2 * self.context.target_spin + 1))
        spins = sorted({lv.spin for lv in levels})
        self.spin_index = np.array([spins.index(lv.spin) for lv in levels], dtype=int)
        self.spin_weight = np.array([(2 * j + 1) / (2 * (2 * self.context.target_spin + 1)) for j in spins])
        self.a = group.channel_radius.constant
        k2, l = self.context.k_squared_per_ev, group.l
        self.rho_ref = np.sqrt(k2 * abs(self.er)) * self.a
        self.p_ref, self.s_ref, _ = neutral_channel_functions(l, self.rho_ref, phase=False)
        self.pi_ref = 1 - 2 * self.s_ref
        self.shift_ref = _shift_derivative(l, self.rho_ref, self.p_ref, self.s_ref)
        if np.any(self.gx):
            ratio = self.context.atomic_weight_ratio / (1 + self.context.atomic_weight_ratio)
            exit_ratio = group.competitive_awr / (1 + group.competitive_awr)
            self.exit = (ratio, 2 * self.context.neutron_mass_mev * 1e-6 / self.context.hbar_c_mev_fm**2 * exit_ratio)
            reference = ratio * self.er + group.competitive_q
            self.px_ref, sx, _ = neutral_channel_functions(
                group.competitive_l, np.sqrt(self.exit[1] * abs(reference)) * group.competitive_radius, phase=False)
            self.px_slope = (1 - 2 * sx) * ratio / (2 * reference)

        gx = self.gx / self.px_ref if np.any(self.gx) else self.gx
        squared = k2 * abs(self.er) * self.a**2
        self._native_levels = (self.er, self.gn, self.gg, self.gf, gx, 1 / self.p_ref, squared, self.pi_ref,
                               self.pi_ref / (2 * self.er), self.shift_ref,
                               self.px_slope if np.any(self.gx) else self.gx)

    @property
    def native(self):
        return self.multilevel

    def accumulate_native(self, energies, columns, radius_column, out, values, workers):
        l, ctx = self.group.l, self.context
        k2 = ctx.k_squared_per_ev * energies
        p, s, phi = neutral_channel_functions(l, np.sqrt(k2) * self.a)
        p_phase, radius = p, self.group.phase_radius.constant
        if self.group.phase_radius != self.group.channel_radius:
            p_phase, _, phi = neutral_channel_functions(l, np.sqrt(k2) * radius)
        beta, sin2, sin_double, cos_double = np.pi * 0.01 / k2, np.sin(phi)**2, np.sin(2 * phi), np.cos(2 * phi)
        opened = self._competition(energies)
        phase_slope = p_phase / radius if radius else np.zeros_like(p)
        values[0] += (2 * l + 1) * 4 * beta * sin2
        if radius_column is not None:
            out[0][:, radius_column] += (2 * l + 1) * 4 * beta * sin_double * phase_slope
        per_radius = 1 / self.a if radius_column is not None and self.radius_moves_widths and l else 0.
        s_slope = _shift_derivative(l, np.sqrt(k2) * self.a, p, s)
        failed = 0
        for index, weight in enumerate(self.spin_weight):
            chosen = slice(*np.searchsorted(self.spin_index, (index, index + 1)))
            count = chosen.stop - chosen.start
            shift = self._shift(energies, chosen).ravel() if l > 2 else np.empty(0)
            failed += _native.derivatives_breit_wigner(
                len(energies), count, l, out.shape[2], -1 if radius_column is None else radius_column,
                ctx.k_squared_per_ev * self.a**2, per_radius, workers,
                (energies, beta * weight, p, opened, k2 * self.a**2, sin2, sin_double, cos_double, phase_slope, s_slope,
                 shift, *(v[chosen] for v in self._native_levels), columns[chosen].astype(float).ravel(),
                 out[:3].reshape(-1), values[:3].reshape(-1)))
        return failed

    def _shift(self, energies, chosen=slice(None)):
        e_ref = abs(self.er[chosen])[None, :]
        c = self.context.k_squared_per_ev * self.a**2
        return neutral_shift_difference(self.group.l, c * e_ref, c * energies[:, None], c * (e_ref - energies[:, None]))

    def _competition(self, energies):
        """Penetrability of the competitive exit, zero below its threshold."""
        px = np.zeros(len(energies))
        if np.any(self.gx):
            available = self.exit[0] * energies + self.group.competitive_q
            opened = available > 0
            px[opened] = neutral_channel_functions(self.group.competitive_l, np.sqrt(self.exit[1] * available[opened])
                                                   * self.group.competitive_radius, phase=False)[0]
        return px

    def _channel(self, energies):
        l, ctx = self.group.l, self.context
        k2 = ctx.k_squared_per_ev * energies
        rho = np.sqrt(k2) * self.a
        p, s, phi = neutral_channel_functions(l, rho)
        p_phase = p
        if self.group.phase_radius != self.group.channel_radius:
            p_phase, _, phi = neutral_channel_functions(l, np.sqrt(k2) * self.group.phase_radius.constant)
        shift = self._shift(energies) if l else np.zeros((len(energies), len(self.er)))
        gx = self._competition(energies)[:, None] * (self.gx / self.px_ref if np.any(self.gx) else self.gx)
        return np.pi * 0.01 / k2, rho, p, s, phi, p_phase, shift, gx

    def accumulate(self, energies, columns, radius_column, out, values):
        """Add this sector to ``values[r, i]`` and, for the wanted columns, to ``out[r, i, column]``.

        ``r`` is 0 for elastic, 1 for capture and 2 for fission."""
        beta, rho, p, s, phi, p_phase, shift, gx = self._channel(energies)
        sin2, sin_double, cos_double = np.sin(phi)**2, np.sin(2 * phi), np.cos(2 * phi)
        l = self.group.l
        hard = (2 * l + 1) * 4 * beta * sin2
        d_hard = (2 * l + 1) * 4 * beta * sin_double
        gn = p[:, None] / self.p_ref * self.gn
        width = gn + self.gg + self.gf + gx
        delta = energies[:, None] - self.er - self.gn * shift / (2 * self.p_ref)
        denominator = delta**2 + (width / 2)**2
        x = gn / denominator
        g = beta[:, None] * self.weight
        values[1] += np.sum(g * x * self.gg, axis=1)
        values[2] += np.sum(g * x * self.gf, axis=1)
        count = len(self.spin_weight)
        onto = np.zeros((len(self.er), count))
        onto[np.arange(len(self.er)), self.spin_index] = 1.
        if self.multilevel:
            real, imaginary = 2 * sin2[:, None] - (x * width / 2) @ onto, sin_double[:, None] + (x * delta) @ onto
            values[0] += hard + beta * ((real**2 + imaginary**2 - 4 * sin2[:, None]) @ self.spin_weight)
        else:
            values[0] += hard + np.sum(g * x * (gn - 2 * width * sin2[:, None] + 2 * delta * sin_double[:, None]), axis=1)

        def add(d_gn, d_delta, d_width, d_gg=0., d_gf=0., d_phi=None):
            d_x = (d_gn - x * (2 * delta * d_delta + width * d_width / 2)) / denominator
            capture = g * (d_x * self.gg + x * d_gg)
            fission = g * (d_x * self.gf + x * d_gf)
            if self.multilevel:
                d_real = -(d_x * width + x * d_width) / 2
                d_imaginary = d_x * delta + x * d_delta
                elastic = 2 * g * (real[:, self.spin_index] * d_real + imaginary[:, self.spin_index] * d_imaginary)
            else:
                shape = gn - 2 * width * sin2[:, None] + 2 * delta * sin_double[:, None]
                elastic = g * (d_x * shape + x * (d_gn - 2 * d_width * sin2[:, None] + 2 * d_delta * sin_double[:, None]))
            return elastic, capture, fission

        slope = self.pi_ref / (2 * self.er)
        ratio = p[:, None] / self.p_ref
        ones, zero = np.ones_like(gn), np.zeros_like(gn)
        d_gn = -gn * slope
        d_gx = -gx * self.px_slope if np.any(self.gx) else 0.
        moved = -1 - self.gn * (self.shift_ref - shift * self.pi_ref) / (4 * self.er * self.p_ref)
        kinds = ((d_gn, moved, d_gn + d_gx, 0., 0.), (ratio, -shift / (2 * self.p_ref), ratio, 0., 0.),
                 (zero, zero, ones, 1., 0.), (zero, zero, ones, 0., 1.))
        for kind, change in enumerate(kinds):
            wanted = np.flatnonzero(columns[:, kind] >= 0)
            if len(wanted):
                for r, value in enumerate(add(*change)):
                    out[r][:, columns[wanted, kind]] += value[:, wanted]
        if radius_column is None:
            return
        r_phase = self.group.phase_radius.constant
        d_phi = p_phase / r_phase
        if self.multilevel:
            d_elastic = d_hard + beta * ((4 * sin_double[:, None] * real + 4 * cos_double[:, None] * imaginary
                                          - 4 * sin_double[:, None]) @ self.spin_weight)
        else:
            d_elastic = d_hard + np.sum(g * x * (-2 * width * sin_double[:, None] + 4 * delta * cos_double[:, None]), axis=1)
        out[0][:, radius_column] += d_elastic * d_phi
        if self.radius_moves_widths and l:
            s_slope = _shift_derivative(l, rho, p, s)[:, None]
            d_gn = 2 * gn * shift / self.a
            d_delta = -self.gn * ((self.shift_ref - s_slope) - shift * self.pi_ref) / (2 * self.p_ref * self.a)
            for r, value in enumerate(add(d_gn, d_delta, d_gn)):
                out[r][:, radius_column] += value.sum(axis=1)


class _RMatrixSector:
    """The levels of one (J, parity) with an eliminated capture width: Reich-Moore or R-matrix limited."""

    def __init__(self, energies, gamma, amplitudes, widths, capture_sign, weight, k2, channels, entrances, mts,
                 radius_moves_widths, parameters, momentum):
        self.parameters, self.momentum = parameters, momentum
        self.weight, self.k2, self.channels, self.entrances = weight, k2, channels, entrances
        self.radius_moves_widths = radius_moves_widths
        # Amplitudes in units of the largest of each channel: a charged exit deep in its barrier has
        # P near underflow and amplitudes near overflow, but their product is ordinary.
        self.scale = np.max(abs(amplitudes), axis=0, initial=0.)
        self.scale[self.scale == 0] = 1.
        self.er, self.gamma, self.a = energies, gamma, amplitudes / self.scale
        self.capture_sign = capture_sign
        self.mts = {2, 102, *mts}
        with np.errstate(divide="ignore", invalid="ignore"):
            self.width_slope = np.where(widths != 0, self.a / (2 * widths), 0.)
        self.energy_slope = np.zeros_like(self.a)
        for j, channel in enumerate(channels):
            used = self.a[:, j] != 0
            self.energy_slope[used, j] = -self.a[used, j] / 2 * _reference_slope(channel, energies[used])

    def number_reactions(self, order):
        self.reaction = np.array([order.index(c.mt) for c in self.channels])

    @property
    def native(self):
        return len(self.er) > 0 and len(self.channels) <= MAX_CHANNELS

    def _functions(self, functions):
        """The boundary term L, the penetrability and the phase of every channel, in the scaled amplitudes."""
        parts = [functions(c) for c in self.channels]
        with np.errstate(over="raise"):
            p = np.stack([np.exp(v[3] + 2 * np.log(s)) for v, s in zip(parts, self.scale)], axis=1)
        return (np.stack([v[1].real * s**2 for v, s in zip(parts, self.scale)], axis=1), p,
                np.stack([v[2].real for v in parts], axis=1))

    def accumulate_native(self, functions, columns, radius_column, out, values, total, workers):
        energies = functions.energies
        boundary, p, phases = self._functions(functions)
        shift = self._radius_shift(energies) if radius_column is not None else None
        slope = np.zeros(len(energies)) if radius_column is None else self._phase_slope(energies, self.entrances[0])
        return _native.derivatives_r_matrix(
            len(energies), len(self.er), len(self.channels), len(out), out.shape[2],
            -1 if radius_column is None else radius_column, tuple(self.entrances), tuple(map(int, self.reaction)),
            shift is not None, workers,
            (energies, 4 * np.pi * 0.01 / (self.k2 * energies) * self.weight, boundary.ravel(), p.ravel(),
             np.sin(phases).ravel(), np.cos(phases).ravel(), slope, np.empty(0) if shift is None else shift.ravel(),
             self.er, self.gamma / 2, self.capture_sign, *(v.T.ravel() for v in (self.a, self.energy_slope, self.width_slope)),
             columns.astype(float).ravel(), out.reshape(-1), values.reshape(-1), total))

    def accumulate(self, functions, columns, radius_column, out, values, total):
        """As :meth:`_BreitWignerSector.accumulate`; ``columns`` has ER, GG and one column per channel."""
        energies = functions.energies
        boundary, p, phases = self._functions(functions)
        logarithmic = boundary + 1j * p
        factor = 4 * np.pi * 0.01 / (self.k2 * energies) * self.weight
        a, n = self.a, len(self.er)
        if not n:
            for c in self.entrances:
                values[0] += factor * np.sin(phases[:, c])**2
                total += factor * np.sin(phases[:, c])**2
                if radius_column is not None:
                    out[0][:, radius_column] += factor * np.sin(2 * phases[:, c]) * self._phase_slope(energies, c)
            return
        half = self.gamma / 2
        d = self.er - energies[:, None] - 1j * half
        rows = np.arange(len(energies))
        with np.errstate(divide="ignore"):
            nearest = np.argmax((abs(logarithmic) @ (a * a).T) / abs(d), axis=1)
        d_near = d[rows, nearest]
        inverse = d.copy()
        inverse[rows, nearest] = 1.
        inverse = 1 / inverse
        inverse[rows, nearest] = 0.
        far = np.einsum("il,lc,ld->icd", inverse, a, a, optimize=True)
        eye = np.eye(a.shape[1])
        shift = self._radius_shift(energies) if radius_column is not None else None
        m_far = np.linalg.inv(eye - far * logarithmic[:, None, :])
        a_near = a[nearest]
        v = np.einsum("icd,id->ic", m_far, a_near)
        left = np.einsum("ic,icd->id", a_near * logarithmic, m_far)
        dressed = d_near - np.sum(a_near * logarithmic * v, axis=1)
        beta_near = v / dressed[:, None]
        m = (m_far * (d_near / dressed)[:, None, None] if a.shape[1] == 1
             else m_far + beta_near[:, :, None] * left[:, None, :])
        beta = np.einsum("icd,ld->ilc", m, a) * inverse[:, :, None]
        beta[rows, nearest] = beta_near
        for entrance in self.entrances:
            b = beta[:, :, entrance]
            w = np.einsum("ilc,l->ic", beta, a[:, entrance])
            h = np.einsum("ilc,l,il->ic", beta, half, b.conj())
            q = half * b.conj() * inverse + ((logarithmic * h) @ a.T) * inverse
            t = (inverse * half * b.conj())
            t[rows, nearest] = 0.
            t = t @ a
            q[rows, nearest] = (half[nearest] * beta_near[:, entrance].conj() + np.sum(left * t, axis=1)) / dressed
            pn, phi = p[:, entrance], phases[:, entrance]
            turn = np.exp(-1j * phi)
            alpha = np.sin(phi) - turn * pn * w[:, entrance]
            weights = 2 * factor[:, None] * pn[:, None] * p * w.conj()
            weights[:, entrance] = -2 * factor * pn * alpha.conj() * turn
            partial = factor[:, None] * pn[:, None] * p * abs(w)**2
            partial[:, entrance] = factor * abs(alpha)**2
            for c, r in enumerate(self.reaction):
                values[r] += partial[:, c]
            values[1] += factor * pn * h[:, entrance].real
            total += factor * (np.sin(phi)**2 + pn * (turn**2 * w[:, entrance]).imag)
            m_n = m[:, entrance, :]
            for r in range(len(out)):
                if r == 1:
                    capture = 2 * factor * pn
                    bq = b * q
                    d_energy = -capture[:, None] * bq.real
                    d_gamma = capture[:, None] * (-0.5 * bq.imag + 0.25 * abs(b)**2)
                    d_amplitude = lambda j: capture[:, None] * (
                        m_n[:, j, None] * q + (logarithmic[:, j] * h[:, j])[:, None] * b).real
                else:
                    chosen = np.flatnonzero(self.reaction == r)
                    if not len(chosen):
                        continue
                    s = np.einsum("ic,ilc->il", weights[:, chosen], beta[:, :, chosen])
                    k = np.einsum("ic,icj->ij", weights[:, chosen], m[:, chosen, :])
                    d_energy = -(b * s).real
                    d_gamma = -0.5 * (b * s).imag
                    d_amplitude = lambda j: (k[:, j, None] * b + m_n[:, j, None] * s).real
                self._chain(out[r], columns, d_energy, d_gamma, d_amplitude, radius_column, shift)
            if radius_column is not None:
                d_phi = self._phase_slope(energies, entrance)
                bent = np.cos(phi) + 1j * turn * pn * w[:, entrance]
                out[0][:, radius_column] += 2 * factor * (alpha.conj() * bent).real * d_phi

    def _chain(self, out, columns, d_energy, d_gamma, d_amplitude, radius_column, shift):
        wanted = np.flatnonzero(columns[:, 1] >= 0)
        out[:, columns[wanted, 1]] += d_gamma[:, wanted] * self.capture_sign[wanted]
        for j in range(self.a.shape[1]):
            if not np.any(self.a[:, j]):
                continue
            change = d_amplitude(j)
            d_energy = d_energy + change * self.energy_slope[:, j]
            wanted = np.flatnonzero(columns[:, 2 + j] >= 0)
            out[:, columns[wanted, 2 + j]] += change[:, wanted] * self.width_slope[wanted, j]
            if shift is not None and j == self.entrances[0]:
                out[:, radius_column] += np.sum(change * self.a[:, j] * shift, axis=1)
        wanted = np.flatnonzero(columns[:, 0] >= 0)
        out[:, columns[wanted, 0]] += d_energy[:, wanted]

    def _phase_slope(self, energies, c):
        channel = self.channels[c]
        radius = channel.phase_radius.constant
        k = np.sqrt(channel.k_squared(channel.channel_energy(energies)))
        return neutral_channel_functions(channel.l, k * radius, phase=False)[0] / radius

    def _radius_shift(self, energies):
        """(S at the level's energy - S) / a: the change of every width at fixed listed widths.

        P and the reference P enter only as P(E)/P_ref here, so their two radius derivatives combine."""
        channel = self.channels[self.entrances[0]]
        if not self.radius_moves_widths or not channel.l:
            return None
        a, e_ref = channel.radius.constant, abs(self.er)[None, :]
        c = self.k2 * a**2
        return neutral_shift_difference(channel.l, c * e_ref, c * energies[:, None], c * (e_ref - energies[:, None])) / a


class ResolvedDerivatives:
    """Derivatives of the cross sections of one resolved region at 0 K.

    Returned by :func:`prepare_resolved_derivatives`. The table of a heavy nuclide does not
    fit in memory, so besides :meth:`evaluate` it can be reduced as it is computed, over the
    energies (:meth:`weighted`) or over the parameters (:meth:`projected`).

    The first of these calls checks the derivatives of the whole region against the
    reconstruction (:attr:`check`), and every call its cross sections. A check that fails
    raises :class:`DerivativeCheckError`. Energies that are not finite, positive and inside
    the region raise ``ValueError``.

    Parameters
    ----------
    region, context, sectors, parameters, source, whole
        Set by :func:`prepare_resolved_derivatives` and :meth:`select`; not meant to be given by hand.

    Attributes
    ----------
    parameters : tuple of ResonanceParameter
        The columns of every table, in order.
    reactions : tuple of int
        The MT numbers: the reactions the region gives, and 1, their sum. A competitive reaction
        is not among them: the evaluation gives it in its background, which these parameters
        do not change.
    low, high : float
        Limits of the region, in eV.
    """

    def __init__(self, region, context, sectors, parameters, source, whole=None):
        self._source, self._whole, self._check = source, whole or self, None
        self._region, self._context, self._sectors = region, context, sectors
        self.low, self.high = region.low, region.high
        self.parameters = tuple(parameters)
        mts = set().union(*(sector.mts for sector in sectors))
        self.reactions = (1, *sorted(mts))
        self._order = (2, 102, *sorted(mts - {2, 102}))
        self._r_matrix = isinstance(sectors[0], _RMatrixSector)
        if self._r_matrix:
            for sector in sectors:
                sector.number_reactions(self._order)
        index = {(p.group, p.resonance, p.name): i for i, p in enumerate(self.parameters)}
        column = lambda p: -1 if p is None else index.get((p.group, p.resonance, p.name), -1)
        self._columns = [np.array([[column(p) for p in row] for row in sector.parameters], dtype=np.int64)
                         for sector in sectors]
        self._radii = [index.get((None, None, f"AP{sector.momentum}")) for sector in sectors]

    @property
    def levels(self):
        """Every resonance the region lists, ``{(group, resonance): ListedResonance}``, those without a derivative included."""
        resonances, _, region = self._source
        formalism = resonances.resolved[region].formalism
        if hasattr(formalism, "resonanceParameters"):
            return {(g, i): ListedResonance(r.spin, r.energy, {"GN": r.neutronWidth, "GG": r.captureWidth, "GF": r.fissionWidth})
                    for g, group in enumerate(formalism.resonanceParameters.spinGroups) for i, r in enumerate(group.resonances)}
        limited = self._region.approximation == "RMatrixNeutral"
        names = _limited_names if limited else _reich_moore_names
        return {(g, i): ListedResonance(g if limited else group.spins[i] if group.spins else group.spin,
                                        float(energy), dict(zip(names(formalism, g), map(float, group.widths[i]))))
                for g, group in enumerate(formalism.spinGroups) for i, energy in enumerate(group.energies)}

    def select(self, parameters):
        """The same derivatives for some of the parameters.

        Parameters
        ----------
        parameters : iterable of ResonanceParameter
            Members of ``parameters``, none repeated.

        Returns
        -------
        ResolvedDerivatives
            Its columns are in the order given. The checks of the region are not run again.

        Raises
        ------
        ValueError
            If one is repeated or is not among the parameters of this object.
        """
        parameters = tuple(parameters)
        if len(set(parameters)) != len(parameters) or not set(parameters) <= set(self.parameters):
            raise ValueError("the parameters must be distinct members of this object's parameters")
        return ResolvedDerivatives(self._region, self._context, self._sectors, parameters, self._source, self._whole)

    @property
    def check(self):
        """What the checks of the whole region found, a :class:`DerivativeCheck`."""
        if self._whole._check is None:
            self._whole._check = check_region(self._whole)
        return self._whole._check

    def _over_blocks(self, energies, use, workers):
        """``use(slice, derivatives[r, i, parameter])`` of every block of energies, checked, in order; blocks run on threads."""
        energies, size = self._valid(energies), self._block_size(1)
        if self._whole._check is None:
            self._whole._check = check_region(self._whole, workers)
        starts = range(0, len(energies), size)
        threads = max(1, min(workers, len(starts)))
        memory = local()

        def run(start):
            chosen = slice(start, start + size)
            at = energies[chosen]
            shape = len(self._order), len(at)
            if getattr(memory, "shape", None) != shape:
                memory.shape, memory.values, memory.block = shape, np.empty(shape), np.empty((*shape, len(self.parameters)))
            values, block = memory.values, memory.block
            self._fill(at, values, block, workers // threads)
            check_values(self._order, at, values, self._region, self._context)
            return use(chosen, block)

        with ThreadPoolExecutor(threads, initializer=_lower_thread_priority) as pool:
            yield from pool.map(run, starts)

    def _block_size(self, workers):
        return max(4 * workers, _BLOCK_BYTES // (8 * len(self._order) * max(len(self.parameters), 1)))

    def _valid(self, energies):
        energies = np.ascontiguousarray(energies, dtype=float)
        if energies.ndim != 1 or np.any(~np.isfinite(energies)):
            raise ValueError("energies must be a one-dimensional array of finite values in eV")
        if np.any(energies < self.low) or np.any(energies > self.high) or np.any(energies <= 0):
            raise ValueError(f"energies must lie in the region, {self.low:g} to {self.high:g} eV")
        if not self.parameters:
            raise ValueError("the region has no parameters")
        return energies

    def _blocks(self, energies, workers):
        """Yield ``(slice, values[r, i], derivatives[r, i, parameter])`` in the internal order of the reactions."""
        energies, size = self._valid(energies), self._block_size(workers)
        shape = len(self._order), min(size, len(energies))
        out, values = np.empty((*shape, len(self.parameters))), np.empty(shape)
        for start in range(0, len(energies), size):
            chosen = energies[start:start + size]
            if len(chosen) != shape[1]:
                shape = len(self._order), len(chosen)
                out, values = np.empty((*shape, len(self.parameters))), np.empty(shape)
            self._fill(chosen, values, out, workers)
            yield slice(start, start + size), values, out

    def _fill(self, energies, values, out, workers, native=True):
        values[:], out[:] = 0., 0.
        total = np.zeros(len(energies))
        functions = energies
        if self._r_matrix:
            functions = _ChannelFunctions(energies)
            functions.plan([c for sector in self._sectors for c in sector.channels])
        for sector, columns, radius in zip(self._sectors, self._columns, self._radii):
            args = (functions, columns, radius, out, values, *([total] if self._r_matrix else []))
            self._accumulate(sector, *args, workers, native=native)
        if not np.isfinite(out.sum()):
            raise FloatingPointError("a derivative is outside the floating-point range")

    @staticmethod
    def _accumulate(sector, *args, native=True):
        if native and _native is not None and sector.native:
            if sector.accumulate_native(*args):
                raise FloatingPointError("the channel matrix of a sector is singular")
        else:
            sector.accumulate(*args[:-1])

    def _by_reaction(self, arrays):
        by_order = dict(zip(self._order, arrays))
        return {1: arrays.sum(axis=0), **{mt: by_order[mt] for mt in self.reactions[1:]}}

    def evaluate(self, energies, *, workers=1):
        """The table of the derivatives.

        Parameters
        ----------
        energies : array_like
            In eV, inside the region, in any order.
        workers : int
            Threads; the result does not depend on them.

        Returns
        -------
        dict
            ``{mt: array[energy, parameter]}``, in barn per eV (per fm for a radius).
        """
        out = np.zeros((len(self._order), len(energies), len(self.parameters)))

        def store(chosen, block):
            out[:, chosen] = block
        for _ in self._over_blocks(energies, store, workers):
            pass
        return self._by_reaction(out)

    def weighted(self, energies, weights, *, workers=1):
        """The table reduced over the energies.

        Parameters
        ----------
        energies : array_like
            In eV, inside the region, in any order.
        weights : numpy.ndarray or scipy sparse matrix
            ``weights[functional, energy]``, what multiplies the table from the left.
        workers : int
            Threads; the result does not depend on them.

        Returns
        -------
        dict
            ``{mt: array[functional, parameter]}``, in barn per eV (per fm for a radius) times
            the unit of *weights*.
        """
        out = np.zeros((len(self._order), weights.shape[0], len(self.parameters)))
        weights = weights.tocsc() if issparse(weights) else weights

        def add(chosen, block):
            part, rows = weights[:, chosen], slice(None)
            if issparse(part):
                rows = np.unique(part.indices)
                part = part.tocsr()[rows]
            return rows, [part @ b for b in block]
        for rows, sums in self._over_blocks(energies, add, workers):
            for total, s in zip(out, sums):
                total[rows] += s
        return self._by_reaction(out)

    def projected(self, energies, matrix, *, workers=1):
        """The table reduced over the parameters.

        Parameters
        ----------
        energies : array_like
            In eV, inside the region, in any order.
        matrix : numpy.ndarray
            ``matrix[parameter, k]``, what multiplies the table from the right.
        workers : int
            Threads; the result does not depend on them.

        Returns
        -------
        dict
            ``{mt: array[energy, k]}``.
        """
        out = np.zeros((len(self._order), len(energies), matrix.shape[1]))

        def store(chosen, block):
            out[:, chosen] = block @ matrix
        for _ in self._over_blocks(energies, store, workers):
            pass
        return self._by_reaction(out)


def prepare_resolved_derivatives(resonances, context, *, region=0):
    """Prepare the derivatives of one resolved region with respect to its listed parameters.

    A particle width listed as zero in an R-matrix is not among the parameters: the cross
    sections go as its square root there and have no derivative.

    Parameters
    ----------
    resonances, context
        As for :func:`~kika.processing.resonances.prepare_resonances`.
    region
        Index of the region in ``resonances.resolved``.

    Returns
    -------
    ResolvedDerivatives

    Raises
    ------
    UnsupportedResonanceError
        For what the reconstruction does not support either, and for tabulated radii,
        listed reduced amplitudes, background R-matrices, tabulated phases, Brune
        parameters, relativistic kinematics and R-matrices without eliminated capture.
    """
    model = resonances.resolved[region]
    prepared = next(r for r in prepare_resonances(resonances, context).regions
                    if r.low == model.domainMin and r.approximation != "Unresolved")
    _reject(model, prepared)
    policy = model.formalism.radiusPolicy
    mode = policy.channelMode if policy is not None else (
        "mass" if getattr(model.formalism, "calculateChannelRadius", False) else "phase")
    breit_wigner = prepared.approximation in ("SingleLevel", "MultiLevel")
    if breit_wigner:
        sectors = [_BreitWignerSector(g, context, prepared.approximation == "MultiLevel", mode == "phase")
                   for g in prepared.groups]
    else:
        make = _limited_sector if prepared.approximation == "RMatrixNeutral" else _reich_moore_sector
        sectors = [make(g, model.formalism, context, mode == "phase") for g in prepared.groups]
    parameters = [p for sector in sectors for row in sector.parameters for p in row if p is not None]
    radii = {} if prepared.approximation == "RMatrixNeutral" else {g.l: g.phase_radius.constant for g in prepared.groups}
    parameters += [ResonanceParameter(None, None, f"AP{l}", radius) for l, radius in sorted(radii.items()) if radius]
    return ResolvedDerivatives(prepared, context, sectors, parameters, (resonances, context, region))


def _reject(model, prepared):
    formalism = model.formalism
    problems = {
        "tabulated scattering radii": any(
            r.constant is None for g in prepared.groups for c in (getattr(g, "channels", None) or (None,))
            for r in ((g.channel_radius, g.phase_radius) if c is None else (c.radius, c.phase_radius))),
        "listed reduced amplitudes": getattr(formalism, "reducedWidthAmplitudes", False),
        "R-matrices without an eliminated capture width": getattr(formalism, "approximation", None) == "FullRMatrix",
        "Brune parameters": getattr(formalism, "boundaryCondition", None) == "Brune",
        "relativistic kinematics": getattr(formalism, "relativisticKinematics", False),
        "background R-matrices": any(c.external is not None for g in prepared.groups for c in getattr(g, "channels", ())),
        "a competitive reaction outside the background": any(
            getattr(g, "competitive_mt", None) is not None and not g.competitive_in_background for g in prepared.groups),
        "tabulated phases": any(c.phase_function is not None for g in prepared.groups for c in getattr(g, "channels", ())),
    }
    for what, found in problems.items():
        if found:
            raise UnsupportedResonanceError(f"derivatives are not implemented for {what}")


def _r_matrix_sector(levels, amplitudes, gamma, formalism, names, **arguments):
    """Sector of ``levels`` with the listed widths and parameters read back from the model's table."""
    levels = [(k, lv) for k, lv in enumerate(levels) if np.any(amplitudes[k])]
    keep = [k for k, _ in levels]
    widths, sign = np.zeros((len(levels), amplitudes.shape[1])), np.ones(len(levels))
    parameters = []
    for i, (_, lv) in enumerate(levels):
        g, row, columns = lv.source.group, lv.source.row, lv.source.columns
        listed = formalism.spinGroups[g].widths[row]
        entries = [ResonanceParameter(g, row, "ER", lv.energy)] + [None] * (1 + amplitudes.shape[1])
        for name, value, column in zip(names(g), listed, columns):
            if column < 0:
                sign[i] = -1. if value < 0 else 1.
                entries[1] = ResonanceParameter(g, row, name, float(value))
            elif value:
                widths[i, column] = value
                entries[2 + column] = ResonanceParameter(g, row, name, float(value))
        parameters.append(entries)
    return _RMatrixSector(np.array([lv.energy for _, lv in levels], dtype=float), gamma[keep], amplitudes[keep],
                          widths, sign, parameters=parameters, **arguments)


def _limited_names(formalism, g):
    return [f"GAM{i + 1}" for i in range(len(formalism.spinGroups[g].channels))]


def _reich_moore_names(formalism, g):
    reactions = {r.label: r for r in formalism.resonanceReactions}
    widths = iter(("GFA", "GFB"))
    return ["GG" if reaction.eliminated else
            "GN" if reaction.reactionMT == 2 or reaction.label == "elastic" else next(widths)
            for reaction in (reactions[c.resonanceReaction] for c in formalism.spinGroups[g].channels)]


def _limited_sector(group, formalism, context, _):
    energies, gamma, amplitudes = group.kernel_arrays
    ctx = group.context or context
    return _r_matrix_sector(
        group.levels, amplitudes, gamma, formalism,
        lambda g: _limited_names(formalism, g),
        weight=(2 * group.spin + 1) / (2 * (2 * ctx.target_spin + 1)), k2=ctx.k_squared_per_ev,
        channels=group.channels, entrances=group.entrances, mts=sorted({c.mt for c in group.channels}),
        radius_moves_widths=False, momentum=None)


def _reich_moore_sector(group, formalism, context, radius_moves_widths):
    ctx = group.context or context
    count = max((len(lv.fission_amplitudes) for lv in group.levels), default=0)
    amplitudes = np.array([(lv.neutron_amplitude, *lv.fission_amplitudes) for lv in group.levels],
                          dtype=float).reshape(len(group.levels), 1 + count)
    ratio = ctx.atomic_weight_ratio / (1 + ctx.atomic_weight_ratio)
    unit = RadiusFunction(constant=1.)
    neutron = RMLChannel(2, group.l, group.channel_spin, 0., ratio, ctx.k_squared_per_ev / ratio, group.channel_radius,
                         group.phase_radius, "calculate", "zero", 0.)
    fission = RMLChannel(18, 0, 0., 0., ratio, 0., unit, RadiusFunction(constant=0.), "unity", "zero", 0., effective=True)

    return _r_matrix_sector(
        group.levels, amplitudes, np.array([lv.capture for lv in group.levels], dtype=float), formalism,
        lambda g: _reich_moore_names(formalism, g),
        weight=(2 * group.spin + 1) / (2 * (2 * ctx.target_spin + 1)), k2=ctx.k_squared_per_ev,
        channels=(neutron, *[fission] * count), entrances=(0,), mts=(2, 18, 102),
        radius_moves_widths=radius_moves_widths, momentum=group.l)
