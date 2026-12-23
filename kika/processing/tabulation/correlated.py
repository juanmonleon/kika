"""Correlated energy-angle distributions → Monte Carlo tables.

- **Kalbach-Mann** (MF6 LAW=1 LANG=2): ``f`` becomes a normalised table with
  its cumulative, ``r`` stays on the same outgoing grid, and the slope ``a``
  is the evaluator's when given and Kalbach's systematics otherwise
  (:mod:`.kalbach`).
- **Kalbach-Mann with an incident photon**: the slope is Eq. 6.5 and the
  shape Eq. 6.6 of ENDF-6 (:func:`.kalbach.photonKalbachDensity`), which no ACE
  law 44 can hold, so it becomes an ``energyAngularMC`` (law 61): the same
  outgoing spectrum, and at each E' the shape tabulated in mu.
- **energyAngular** (MF6 LAW=1 LANG=1, NA > 0): at each (E, E') the series
  ``sum (2l+1)/2 f_l P_l(mu)``; ``f_0`` is the outgoing spectrum, and the
  angular table at E' is the series averaged over the energies the reader
  gives it (:mod:`.joint`), tabulated in mu (``energyAngularMC``).
- **angularEnergy** (MF6 LAW=7, laboratory): mu outermost, the joint density
  f(mu, E') per cosine. Re-sorted to E' outermost, as ACER's ``topfil`` does: on the union of the
  cosines' outgoing grids, the spectrum is the integral over mu and the
  angular table at each E' the joint density there, averaged in the same way.
  OpenMC's exporter cannot write LAW=7 at all (``laboratory.py:141-142``);
  this is the re-expression the ``correlated`` layout admits.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .angular import _linlinXY, _negativePart, muTable
from .incident import mapFunction2d
from .joint import servedCosines
from .kalbach import histogramSlopes, kalbachSlope, photonKalbachDensity
from .tables import TabulationOptions, pdfTable, refine

#: The parts of ``rtol`` left to the joint distribution of energy and cosine of one incident energy.
JOINT_SHARE = 0.5

__all__ = ["tabulateKalbachMann", "tabulatePhotonKalbachMann", "tabulateEnergyAngular",
           "tabulateAngularEnergy", "isotropicEnergyAngular"]


def _m():
    from kika.nuclear_data import model

    return model


def _flat(form):
    m = _m()
    if isinstance(form, m.XYs2d):
        return list(form.function1ds)
    return [f for region in form.function2ds for f in _flat(region)]


def tabulateKalbachMann(form, options: TabulationOptions, *, zaEmitted: int, zaTarget: int,
                        discrete: Optional[Sequence[int]] = None, zaProjectile: int = 1):
    """KalbachMann(f, r[, a]) → KalbachMann of tables, ``r`` and ``a`` on f's grid.

    Parameters
    ----------
    form
        A model ``KalbachMann`` with ``f`` (outgoing-energy tables, eV) and ``r``
        and optionally ``a``, each a two-dimensional table per incident energy.
    options : TabulationOptions
        ``negative``, and ``rtol`` and ``maxPoints`` for the slope of a histogram
        (and ``angularSeeds`` for a photon). The ``f`` tables keep their own
        points otherwise, and a law other than lin-lin or histogram is converted
        at a fixed tolerance of 1e-4.
    zaEmitted, zaTarget
        ZA of the emitted particle and of the target, for the slope when the
        evaluation gives no ``a``.
    discrete
        Per incident energy, how many leading outgoing points are lines.
    zaProjectile
        1 for a neutron (default), 0 for a photon (ENDF-6 Eq. 6.5).

    Returns
    -------
    tuple
        ``(form, negative)``. The ``KalbachMann``, labelled ``"MonteCarlo"``: ``f``
        as normalised tables with cumulative, and ``r`` and ``a`` on ``f``'s
        outgoing grid: the evaluator's ``a`` interpolated there, else Kalbach's
        systematics at each point. A histogram has one slope per interval, the one
        that gives its mean cosine, and an interval is cut where that is not enough
        (:func:`.kalbach.histogramSlopes`). And ``(negative part, incident energy)``
        where ``f`` is negative somewhere.

    Raises
    ------
    ValueError
        If ``options.maxPoints`` outgoing energies do not keep the joint
        distribution of a histogram within half of ``options.rtol``.
    """
    from kika.algebra import evaluate
    from kika.algebra.laws import HISTOGRAM, LINLIN

    m = _m()
    rs, as_ = _flat(form.r), (_flat(form.a) if form.a is not None else None)
    lines, slopes, negative = {}, {}, []

    def convert(f, k):
        x, y, histogram = _linlinXY(f)
        nd = int(discrete[k]) if discrete is not None and k < len(discrete) else 0
        table, _ = pdfTable(x, y, histogram=histogram, options=options, discrete=nd,
                            outer=f.outerDomainValue)
        part = _negativePart(x, y, histogram, nd)
        if part:
            negative.append((part, float(f.outerDomainValue)))
        r = onGrid(rs[k], table.xs)
        if histogram and as_ is None and zaProjectile and len(table.xs) - nd > 1:
            at = lambda e: kalbachSlope(float(table.outerDomainValue), e, zaEmitted, zaTarget, zaProjectile)  # noqa: E731
            edges, interval, a = histogramSlopes(table.xs[nd:], np.diff(table.cdf[nd:]), r[nd:-1], at,
                                                 JOINT_SHARE * options.rtol, options.maxPoints)
            slopes[k] = np.r_[at(table.xs[:nd]), a, at(table.xs[-1:])]
            if len(edges) > len(table.xs) - nd:
                stated = np.r_[np.arange(nd), nd + interval, len(table.xs) - 1]
                r = r[stated]
                table, _ = pdfTable(np.r_[table.xs[:nd], edges], table.pdf[stated],
                                    histogram=True, options=options, discrete=nd, outer=f.outerDomainValue)
        lines[k] = (table, histogram, r)
        return table

    def onGrid(function, energies):
        x, y, histogram = _linlinXY(function)
        if np.array_equal(x, energies):
            return y
        return evaluate(x, y, HISTOGRAM if histogram else LINLIN, energies, outside="hold")

    fTables = mapFunction2d(form.f, convert)

    def column(k, values):
        table, histogram, _ = lines[k]
        law = m.Interpolation.flat if histogram else m.Interpolation.linlin
        return m.XYs1d(xs=table.xs, ys=values, interpolation=law,
                       outerDomainValue=table.outerDomainValue)

    def rAt(f, k):
        return column(k, lines[k][2])

    def aAt(f, k):
        table = lines[k][0]
        if k in slopes:
            return column(k, slopes[k])
        if as_ is not None:
            return column(k, onGrid(as_[k], table.xs))
        return column(k, kalbachSlope(float(table.outerDomainValue), table.xs, zaEmitted, zaTarget,
                                      zaProjectile))

    rForm = mapFunction2d(form.f, rAt)
    aForm = mapFunction2d(form.f, aAt)
    return m.KalbachMann(f=fTables, r=rForm, a=aForm, label="MonteCarlo",
                         productFrame=form.productFrame), negative


def tabulatePhotonKalbachMann(form, options: TabulationOptions, *, zaEmitted: int, zaTarget: int,
                              discrete: Optional[Sequence[int]] = None):
    """KalbachMann(f, r[, a]) of an incident photon → energyAngularMC (ENDF-6 Eq. 6.5-6.6).

    The outgoing spectrum and ``r`` are :func:`tabulateKalbachMann`'s, the slope
    the evaluator's or Eq. 6.5; at each E' point the cosine table is Eq. 6.6
    refined to the tabulation's tolerance. Returns ``(form, negative)`` as they do.
    """
    m = _m()
    km, negative = tabulateKalbachMann(form, options, zaEmitted=zaEmitted, zaTarget=zaTarget, discrete=discrete,
                                       zaProjectile=0)
    fTables, rTables, aTables = (list(_flat(km.f)), list(_flat(km.r)), list(_flat(km.a)))
    seeds = np.linspace(-1.0, 1.0, max(3, options.angularSeeds))
    angular = []
    for table, r, a in zip(fTables, rTables, aTables):
        tables = []
        for eOut, rr, aa in zip(table.xs, r.ys, a.ys):
            rr, aa = float(rr), float(aa)
            if aa == 0.0 or rr == 0.0:
                tables.append(_isotropicTable(float(eOut)))
                continue
            mu, p = refine(lambda q, rr=rr, aa=aa: photonKalbachDensity(q, rr, aa), seeds, options)
            mu_table, _ = pdfTable(mu, p, options=options, outer=float(eOut), what="photon Kalbach angle")
            tables.append(mu_table)
        angular.append(m.XYs2d(function1ds=tables, outerDomainValue=table.outerDomainValue,
                               interpolation=m.Interpolation.flat if table.interpolation == m.Interpolation.flat
                               else m.Interpolation.linlin))
    energyForm = km.f
    xys = form.f
    return m.EnergyAngularMC(energy=energyForm,
                             energyAngular=m.XYs3d(function2ds=angular,
                                                   interpolation=getattr(xys, "interpolation", m.Interpolation.linlin),
                                                   interpolationQualifier=getattr(xys, "interpolationQualifier", None)),
                             label="MonteCarlo", productFrame=form.productFrame), negative


def _isotropicTable(outer):
    table, _ = pdfTable([-1.0, 1.0], [0.5, 0.5], outer=outer)
    return table


def isotropicEnergyAngular(form):
    """An isotropic tabulated ``Uncorrelated`` as the same ``energyAngularMC``, a flat cosine table at each E'."""
    m = _m()
    if not isinstance(form.angular, m.Isotropic2d) or not isinstance(form.energy, m.XYs2d):
        raise NotImplementedError(f"an uncorrelated law with a {type(form.angular).__name__} cosine and a "
                                  f"{type(form.energy).__name__} energy has no correlated form here")
    tables = [m.XYs2d(function1ds=[_isotropicTable(float(x)) for x in t.xs], outerDomainValue=t.outerDomainValue)
              for t in form.energy.function1ds]
    return m.EnergyAngularMC(energy=form.energy, energyAngular=m.XYs3d(function2ds=tables), label="MonteCarlo",
                             productFrame=form.productFrame)


def _legendreBasis(order: int):
    """``(2l+1)/2`` times the integral of ``P_l`` from -1 to 101 cosines, one row per ``l``."""
    from numpy.polynomial import legendre

    mu = np.linspace(-1.0, 1.0, 101)
    P = legendre.legvander(mu, order + 1)
    return np.array([(mu + 1.0) / 2.0 if l == 0 else (P[:, l + 1] - P[:, l - 1]) / 2.0 for l in range(order + 1)])


def tabulateEnergyAngular(form, options: TabulationOptions, *,
                          discrete: Optional[Sequence[int]] = None):
    """energyAngular (Legendre in mu per E') → energyAngularMC.

    Parameters
    ----------
    form
        A model ``EnergyAngular`` whose ``xys3d`` holds, per incident energy (eV)
        and outgoing energy (eV), a Legendre series or a tabulated density in mu.
    options : TabulationOptions
        Tolerances and negative-density policy.
    discrete
        Per incident energy, how many leading outgoing points are lines.

    Returns
    -------
    tuple
        ``(form, negative)``. The ``EnergyAngularMC``, labelled ``"MonteCarlo"``: the
        outgoing spectrum ``f_0`` as a normalised table per incident energy and,
        at each outgoing energy, an angular table. Of a Legendre series lin-lin in
        the outgoing energy it is the average over the energies the reader gives
        it (:mod:`.joint`); otherwise it is the density there divided by ``f_0``,
        isotropic where ``f_0`` is zero. And ``(negative part, incident energy)``
        where the density is negative somewhere: its negative part over the whole.

    Raises
    ------
    ValueError
        If ``options.maxPoints`` outgoing energies do not keep the joint
        distribution within half of ``options.rtol``.
    """
    m = _m()
    xys3d = form.xys3d
    spectra, angular, negative, made = [], [], [], {}
    for k, surface in enumerate(xys3d.function2ds):
        energy = surface.outerDomainValue
        nd = int(discrete[k]) if discrete is not None and k < len(discrete) else 0
        nodes = list(surface.function1ds)
        eOut = np.array([n.outerDomainValue for n in nodes], dtype=float)
        histogram = surface.interpolation == m.Interpolation.flat
        if all(isinstance(n, m.Legendre) for n in nodes):
            c = np.zeros((len(nodes), max(1, max(len(n.coefficients) for n in nodes))))
            for row, n in zip(c, nodes):
                row[:len(n.coefficients)] = n.coefficients
            shapes = np.divide(c, c[:, :1], out=np.zeros_like(c), where=c[:, :1] > 0)
            if not histogram and c.shape[1] > 1 and len(nodes) - nd > 1:
                e, f, served = servedCosines(eOut[nd:], c[nd:], _legendreBasis(c.shape[1] - 1),
                                             JOINT_SHARE * options.rtol, options.maxPoints)
                eOut, c, shapes = np.r_[eOut[:nd], e], np.vstack([c[:nd], f]), np.vstack([shapes[:nd], served])
            f0, cosines = c[:, 0], [m.Legendre(coefficients=s) if s[0] > 0 else None for s in shapes]
        else:
            f0 = np.array([_magnitude(n) for n in nodes], dtype=float)
            cosines = [_normalisedNode(n, f) if f > 0 else None for n, f in zip(nodes, f0)]
        table, _ = pdfTable(eOut, f0, histogram=histogram, options=options, discrete=nd, outer=energy)
        spectra.append(table)
        tables, shares = [], np.zeros(len(eOut))
        for i, (outer, cosine) in enumerate(zip(table.xs, cosines)):
            if cosine is None:
                tables.append(_isotropicTable(outer))
                continue
            key = np.trim_zeros(cosine.coefficients, "b").tobytes() if isinstance(cosine, m.Legendre) else None
            if key in made:
                muTable_, shares[i] = made[key]
                tables.append(_copyAt(muTable_, outer))
                continue
            muTable_, shares[i] = muTable(cosine, options, outer=outer)
            tables.append(muTable_)
            if key is not None:
                made[key] = muTable_, shares[i]
        part = _negativePart(eOut, f0, histogram, nd) + float(shares @ _served(table, nd, histogram))
        negative += [(part, float(energy))] if part else []
        angular.append(m.XYs2d(function1ds=tables, outerDomainValue=energy,
                                interpolation=surface.interpolation))
    energyForm = m.XYs2d(function1ds=spectra, interpolation=xys3d.interpolation,
                         interpolationQualifier=xys3d.interpolationQualifier)
    return m.EnergyAngularMC(energy=energyForm,
                             energyAngular=m.XYs3d(function2ds=angular,
                                                   interpolation=xys3d.interpolation,
                                                   interpolationQualifier=xys3d.interpolationQualifier),
                             label="MonteCarlo", productFrame=form.productFrame), negative


def _copyAt(table, outer):
    """A table's copy, with its own arrays, at another outer value."""
    import copy

    table = copy.copy(table)
    table.xs, table.pdf, table.cdf = table.xs.copy(), table.pdf.copy(), table.cdf.copy()
    table.outerDomainValue = float(outer)
    return table


def _served(table, lines: int, histogram: bool):
    """The probability each node of an outgoing-energy table gives its cosine table."""
    step = np.diff(table.cdf[lines:])
    mass = np.zeros(len(table.xs))
    mass[:lines] = table.pdf[:lines]
    mass[lines:-1] += step if histogram else step / 2
    if not histogram:
        mass[lines + 1:] += step / 2
    return mass


def _magnitude(node) -> float:
    m = _m()
    if isinstance(node, m.Legendre):
        return float(node.coefficients[0]) if node.coefficients.size else 0.0
    from kika.algebra import panel_integrals
    from kika.algebra.laws import HISTOGRAM, LINLIN

    x, y, histogram = _linlinXY(node)
    return float(np.sum(panel_integrals(x, y, HISTOGRAM if histogram else LINLIN)))


def _normalisedNode(node, magnitude):
    m = _m()
    if isinstance(node, m.Legendre):
        return m.Legendre(coefficients=node.coefficients / magnitude)
    x, y, histogram = _linlinXY(node)
    return m.XYs1d(xs=x, ys=y / magnitude,
                   interpolation=m.Interpolation.flat if histogram else m.Interpolation.linlin)


def _statedCurves(cosines, what):
    """``(curves, histogram)``: every cosine's ``(x, y, law)``, one law, lin-lin or a histogram, for all of them."""
    from kika.algebra import interval_laws, to_linlin
    from kika.algebra.laws import HISTOGRAM, LINLIN

    m = _m()
    curves, flat = [], []
    for c in cosines:
        x, y, pairs = (c if isinstance(c, m.Regions1d) else m.Regions1d(function1ds=[c])).toEndfRegions()
        laws = interval_laws(len(x), pairs)
        flat.append(set(np.asarray(laws).tolist()))
        curves.append((np.asarray(x, dtype=float), np.asarray(y, dtype=float), laws))
    if all(f == {HISTOGRAM} for f in flat):
        return curves, True
    if any(HISTOGRAM in f for f in flat):
        raise ValueError(f"{what}: histograms and other interpolation laws in the outgoing energy at one "
                         f"incident energy")
    return [(*(to_linlin(x, y, laws, tol=1e-4) if set(np.asarray(laws).tolist()) != {LINLIN} else (x, y)), LINLIN)
            for x, y, laws in curves], False


def _cosineBasis(mu, law):
    """The integral from ``mu[0]`` to four cosines per interval of the density that is 1 at one ``mu``, one row each."""
    from kika.algebra import cumulative_integral, evaluate
    from kika.algebra.laws import HISTOGRAM

    parts = np.arange(4) / 4
    fine = np.append((mu[:-1, None] + parts * np.diff(mu)[:, None]).ravel(), mu[-1])
    return np.array([cumulative_integral(fine, evaluate(mu, row, law, fine), HISTOGRAM if law == HISTOGRAM else law)
                     for row in np.eye(len(mu))])


def tabulateAngularEnergy(form, options: TabulationOptions):
    """angularEnergy (LAW=7, mu outermost) → energyAngularMC (E' outermost).

    Parameters
    ----------
    form
        A model ``AngularEnergy`` whose ``xys3d`` holds, per incident energy (eV)
        and cosine, the joint density in outgoing energy (eV).
    options : TabulationOptions
        ``negative``, and ``rtol`` and ``maxPoints`` for the outgoing energies
        added to lin-lin tables. A law other than lin-lin or histogram in the
        outgoing energy is converted at a fixed tolerance of 1e-4.

    Returns
    -------
    tuple
        ``(form, negative)``. The ``EnergyAngularMC``, labelled ``"MonteCarlo"``,
        laboratory frame. The outgoing grid is the union of the cosines' grids;
        the spectrum is the integral over mu by the law stated between cosines, a
        histogram where the curves are. The angular table of an outgoing energy is
        the joint density there, normalised, in a histogram, and its average over
        the energies the reader gives it in a lin-lin table (:mod:`.joint`);
        isotropic where there is none. And ``(negative part, incident energy)``
        where the spectrum is negative somewhere.

    Raises
    ------
    ValueError
        If one incident energy mixes histograms and other laws in the outgoing
        energy, or states a law between cosines other than lin-lin or histogram;
        or if ``options.maxPoints`` outgoing energies do not keep the joint
        distribution within half of ``options.rtol``.
    """
    from kika.algebra import integration_weights, sample_on_union, union
    from kika.algebra.laws import HISTOGRAM, LINLIN

    m = _m()
    xys3d = form.xys3d
    between = {m.Interpolation.linlin: LINLIN, m.Interpolation.flat: HISTOGRAM}
    spectra, angular, negative = [], [], []
    for surface in xys3d.function2ds:
        energy = surface.outerDomainValue
        cosines = list(surface.function1ds)
        muLaw = between.get(getattr(surface, "interpolation", None))
        if muLaw is None:
            raise ValueError(f"E={energy}: the law between cosines is neither lin-lin nor a histogram")
        mu = np.array([c.outerDomainValue for c in cosines], dtype=float)
        curves, histogram = _statedCurves(cosines, f"E={energy}")
        grid = union(x for x, _, _ in curves)
        joint = np.array([sample_on_union(x, y, law, grid) for x, y, law in curves]).T
        cosineTables = joint
        if not histogram and len(mu) > 1:
            grid, joint, cosineTables = servedCosines(grid, joint, _cosineBasis(mu, muLaw),
                                                      JOINT_SHARE * options.rtol, options.maxPoints)
        weights = integration_weights(mu, muLaw) if len(mu) > 1 else np.ones(1)
        spectrum = joint @ weights
        part = _negativePart(grid, spectrum, histogram)
        if part:
            negative.append((part, float(energy)))
        table, _ = pdfTable(grid, spectrum, histogram=histogram, options=options, outer=energy)
        spectra.append(table)
        tables = [pdfTable(mu, row, histogram=muLaw == HISTOGRAM, options=options, outer=eOut)[0]
                  if len(mu) > 1 and row @ weights > 0 else _isotropicTable(eOut) for eOut, row in zip(grid, cosineTables)]
        angular.append(m.XYs2d(function1ds=tables, outerDomainValue=energy))
    return m.EnergyAngularMC(energy=m.XYs2d(function1ds=spectra, interpolation=xys3d.interpolation),
                             energyAngular=m.XYs3d(function2ds=angular,
                                                   interpolation=xys3d.interpolation),
                             label="MonteCarlo", productFrame=m.Frame.lab), negative
