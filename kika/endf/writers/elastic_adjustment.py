"""The ENDF tape of an elastic adjustment (:mod:`kika.nuclear_data.elastic_adjustment`)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite, encodeMF3MT, encodeMF4MT
from kika.endf.writers.endf_writer import ENDFWriter
from kika.endf.writers.mf33_writer import create_mf33_from_covariance, write_mf33_to_file
from kika.endf.writers.mf34_writer import create_mf34_from_covariance, write_mf34_to_file
from kika.endf.writers.update_directory import update_mf1_directory
from kika.nuclear_data import ratio_correction as _rc
from kika.nuclear_data.elastic_adjustment import (
    ELASTIC_MT, ElasticAdjustment, ElasticPrior, _group_index,
)
from kika.nuclear_data.forward import ElasticView
from kika.nuclear_data.model.functions import XYs1d
from kika.sampling.resonance_region import reconstructedBase

__all__ = ["write_adjusted_tape"]


def _merged_edges(prior_edges, inside_edges, lo, hi, rtol=5e-6):
    """The prior's group edges, with *inside_edges* added within ``[lo, hi]``: no group
    straddles a prior edge, so the prior lifts onto the merged groups exactly.  An edge
    within *rtol* of one already kept (``lo`` and ``hi`` first, then the prior's) is
    dropped: ENDF's seven digits would write the two as one energy."""
    kept = [float(lo), float(hi)]
    inside = [x for x in np.asarray(inside_edges, float) if lo < x < hi]
    for x in list(np.asarray(prior_edges, float)) + inside:
        if not np.any(np.isclose(x, kept, rtol=rtol, atol=0.0)):
            kept.append(float(x))
    return np.unique(kept)


def write_adjusted_tape(adjustment: ElasticAdjustment, suite, source, pendf, out, *,
                        prior: ElasticPrior, sigma_edges, legendre_edges,
                        cross_section_label: Optional[str] = None):
    """The corrected evaluation as an ENDF tape, with the MT2 covariances it now has.

    The tape is *source* with MF3 from RECONR's *pendf* and LRP=2 (the cross sections
    are complete pointwise, the resonance parameters stay for reference), and then:

    * MF3 MT2 is the posterior cross section, and MF3 MT1 moves by the same amount, so
      the total still sums; MF4 MT2 is the posterior angular distribution;
    * MF33 MT2 and MF34 MT2 are one self-covariance each on a merged grid: inside the
      node range :meth:`~kika.nuclear_data.elastic_adjustment.ElasticAdjustment.group_covariances` on *sigma_edges* /
      *legendre_edges*, relative to the corrected values; outside it the evaluation's
      own (*prior*, the MF33 sum resolved), on its own groups; nothing between the
      two.  The one-spacing tails past the end nodes move with the correction but take
      the evaluation's covariance: the hats pin the correction to zero at their ends,
      so the posterior there would claim an exactness the data do not give;
    * every covariance the file states between MT2 and another reaction is removed
      (MT2's cross sub-sections and the MT1-MT2 one in MT1's section): the update does
      not move the other reactions, and a stated cross block against a moved MT2 would
      no longer be a covariance.  A covariance another reaction *derives* through MT2
      (an NC sum that names MT2, such as JEFF's MT1 = MT2 + MT102 below 1 MeV) stays,
      and follows MT2's.  The joint MF33 keeps the evaluation's inertia;
    * Legendre orders the evaluation's MF34 states above ``max_order`` keep its
      covariance everywhere: the update did not move them.

    Every other section is the evaluation's.

    Parameters
    ----------
    adjustment : ElasticAdjustment
        What :func:`~kika.nuclear_data.elastic_adjustment.adjust_elastic` returned.
    suite : ReactionSuite
        The evaluation the adjustment started from (read with its reconstruction).
    source, pendf : path-like
        The evaluation's ENDF tape and the RECONR output the suite was read with.
    out : path-like
        The tape to write.
    prior : ElasticPrior
        The evaluation's covariance the adjustment used (:func:`~kika.nuclear_data.elastic_adjustment.elastic_prior`).
    sigma_edges, legendre_edges : array_like
        Group boundaries [eV] of the posterior inside the node range; edges outside it
        are ignored.
    cross_section_label : str, optional
        The MT2 cross section of *suite*; by default ``'recon'`` when present.

    Returns
    -------
    pathlib.Path
        *out*.

    Raises
    ------
    ValueError
        If *pendf*'s MT2 is not the cross section *suite* holds (the tape would not
        sum).
    """
    out = Path(out)
    label = _rc._cross_section_label(suite, cross_section_label)
    post = adjustment.apply(suite, cross_section_label=label)
    v0 = ElasticView.from_suite(suite, cross_section_label=label)
    v1 = ElasticView.from_suite(post, cross_section_label=label)
    with tempfile.TemporaryDirectory() as tmp:
        base = reconstructedBase(Path(source), Path(pendf), Path(tmp) / "base.endf")
        bsuite, _ = decodeReactionSuite(read_endf(str(base)))
        mt2 = bsuite.reactions[ELASTIC_MT]
        old = mt2.crossSection["eval"]
        bx, by, _ = old.toEndfRegions()
        xe = v0.xs_energies
        mid = 0.5 * (xe[1:] + xe[:-1])[np.diff(xe) > 0]     # off the steps of a repeated energy
        if not np.allclose(np.interp(mid, np.asarray(bx, float), np.asarray(by, float)),
                           v0.sigma(mid), rtol=1e-6, atol=1e-12):
            raise ValueError("the PENDF's MT2 is not the cross section the suite was read with")
        mt2.crossSection["eval"] = XYs1d(v1.xs_energies, v1.xs_values,
                                         axes=getattr(old, "axes", None), label="eval")
        sections = [(3, ELASTIC_MT, encodeMF3MT(mt2)[0])]
        total = next((r for r in getattr(bsuite, "sums", []) or [] if r.ENDF_MT == 1), None)
        if total is not None:
            x, y, _ = total.crossSection["eval"].toEndfRegions()
            x = np.asarray(x, float)
            grid = np.unique(np.concatenate([x, v1.xs_energies]))
            new = np.interp(grid, x, np.asarray(y, float)) + v1.sigma(grid) - v0.sigma(grid)
            tx = total.crossSection["eval"]
            total.crossSection["eval"] = XYs1d(grid, new, axes=getattr(tx, "axes", None),
                                               label="eval")
            sections.append((3, 1, encodeMF3MT(total)[0]))
        product = post.reactions[ELASTIC_MT].outputChannel.products.byPid("n")[0]
        sections.append((4, ELASTIC_MT, encodeMF4MT(product.distribution["eval"],
                                                    product.provenance, ELASTIC_MT)[0]))
        shutil.copyfile(base, out)
    for mf, mt, encoded in sections:
        if not ENDFWriter(str(out)).replace_mt_section(encoded, mf_number=mf,
                                                       output_filepath=str(out),
                                                       update_directory=False):
            raise RuntimeError(f"writing MF{mf}/MT{mt} of {out} failed")
    update_mf1_directory(str(out))

    tape = read_endf(str(out))
    za, mat = float(tape.zaid), int(tape.mat)
    s_lo, s_hi = adjustment.sigma_nodes[[0, -1]]
    a_lo, a_hi = adjustment.legendre_nodes[[0, -1]]
    se = _merged_edges(prior.sigma_edges, sigma_edges, s_lo, s_hi)
    le = _merged_edges(prior.legendre_edges, legendre_edges, a_lo, a_hi)
    s_in = (se[:-1] >= s_lo) & (se[1:] <= s_hi)
    l_in = (le[:-1] >= a_lo) & (le[1:] <= a_hi)
    si, li = np.flatnonzero(s_in), np.flatnonzero(l_in)
    gc = adjustment.group_covariances(suite, se[si[0]:si[-1] + 2], le[li[0]:li[-1] + 2],
                                      cross_section_label=label)
    centres = 0.5 * (se[:-1] + se[1:])
    sig = np.zeros((se.size - 1, se.size - 1))
    if prior.sigma_edges.size >= 2:
        g = _group_index(prior.sigma_edges, centres)
        ok = (g >= 0) & ~s_in
        sig[np.ix_(ok, ok)] = prior.sigma_relative[np.ix_(g[ok], g[ok])]
    sig[np.ix_(si, si)] = gc["sigma_relative"]

    lmax = max(adjustment.max_order, max(prior.legendre_orders, default=0))
    ng = le.size - 1
    leg = np.zeros((ng, lmax, ng, lmax))
    if prior.legendre_orders:
        npg = prior.legendre_edges.size - 1
        nlp = len(prior.legendre_orders)
        rel = prior.legendre_relative.reshape(nlp, npg, nlp, npg)
        g = _group_index(prior.legendre_edges, 0.5 * (le[:-1] + le[1:]))
        ok = np.flatnonzero(g >= 0)
        for il, l in enumerate(prior.legendre_orders):
            for jl, l1 in enumerate(prior.legendre_orders):
                block = rel[il, :, jl, :]
                leg[ok[:, None], l - 1, ok[None, :], l1 - 1] = block[np.ix_(g[ok], g[ok])]
    # a corrected order inside the range has the posterior and nothing else
    corrected = np.zeros((ng, lmax), bool)
    corrected[np.ix_(l_in, np.arange(adjustment.max_order))] = True
    leg[corrected, :, :] = 0.0
    leg[:, :, corrected] = 0.0
    lp = adjustment.max_order
    post_rel = gc["legendre_relative"].reshape(li.size, lp, li.size, lp)
    leg[np.ix_(li, np.arange(lp), li, np.arange(lp))] = post_rel

    write_mf33_to_file(str(out), create_mf33_from_covariance(
        0.5 * (sig + sig.T), se, za, v0.awr, mat, ELASTIC_MT), str(out))
    mf33 = read_endf(str(out)).get_file(33)
    for mt in list(mf33.sections):
        section = mf33.get_section(mt)
        if mt == ELASTIC_MT or section is None:
            continue
        kept = [sub for sub in section.subsections if sub.mt1 != ELASTIC_MT]
        if len(kept) != len(section.subsections):
            section._subsections[:] = kept
            section._nl = len(kept)
            write_mf33_to_file(str(out), section, str(out))
    flat = leg.reshape(ng * lmax, ng * lmax)
    write_mf34_to_file(str(out), create_mf34_from_covariance(
        0.5 * (flat + flat.T), le, lmax, za, v0.awr, mat, ELASTIC_MT), str(out))
    return out
