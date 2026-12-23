"""An electro-atomic evaluation → the electron blocks of an EPRDATA table (JXS 19-27).

What each block holds is adapted from dryad, the code of NJOY3 that writes LANL's
eprdata25 (``src/njoy/format/ace/write/electroatomic``; see ``NOTICE``): JXS 19-27
have no other published specification.

- **ESZE** (JXS 19): the union of every MF23 grid (:func:`~.tables.unionGrid`), each
  cross section lin-lin on it (a step at a table's end is dropped first),
  cut below 10 eV (a step at 10 eV keeps only its upper copy). Columns: energy
  (MeV), total = ((σ_el + σ_brem) + σ_exc) + Σσ_ion, elastic (MT525, the large-angle
  one), bremsstrahlung, excitation, Σσ_ion, then each subshell's σ_ion.
- **EXCIT** (JXS 20) and **BREML** (JXS 26): the excitation's and the
  bremsstrahlung's energy loss, ``E − Ē`` on their own grids (Ē the electron's
  ``averageProductEnergy``).
- **ELASI/ELAS** (JXS 21-22): the large-angle elastic's tabulated P(μ|E), as μ and
  its cumulative trapezoid, normalised (the last value set to 1).
- **EION** (JXS 23): per subshell, the knock-on electron's spectra as E′ (MeV) and
  cdf; a header of the counts and of where each block starts.
- **BREMI/BREME** (JXS 24-25): the bremsstrahlung photon's spectra, likewise.
- **SELAS** (JXS 27): the transport-corrected elastic, μ̄′(E)·σ_525(E) with μ̄′ the
  mean of 1 − μ of each angular table (exact for lin-lin) interpolated log-log in E,
  then the total elastic MT526.

**Locators.** The EION header names where each subshell's block starts as an XSS
index. Here those indices are counted **from the first electron word** (as if
JXS(19) were 1); ``kika.ace.encoders.photoatomic.encode_photoatomic`` adds
where the electron blocks actually start, so the photon blocks before them can
change length.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from kika.algebra import LINLIN, LOGLOG, evaluate, legendre_moments, sample_on_union, union
from kika.processing.tabulation import TabulationOptions, normalisedTable

from .tables import _table, unionGrid

__all__ = ["electronBlocks", "ELECTRON_CUTOFF"]

#: The electron cross sections start here (eV), as eprdata25 cuts them: the
#: elastic is not defined below it, and a total without it would be incomplete.
ELECTRON_CUTOFF = 10.0
_MICRO = 1e-6
_REFUSE_NEGATIVE = TabulationOptions(negative="raise")


def _meanOf(x, p) -> float:
    """The mean of ``x`` over the lin-lin density ``p``."""
    area, first = legendre_moments(x, p, LINLIN, 1)
    return first / area


def _spectra(form2d) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    return [(float(f.outerDomainValue), np.asarray(f.xs, dtype=float), np.asarray(f.ys, dtype=float))
            for f in form2d.function1ds]


def _product(reaction, label):
    return next(p for p in reaction.outputChannel.products if p.label == label)


def _energyLoss(reaction) -> Tuple[np.ndarray, np.ndarray]:
    mean = _product(reaction, "e-").averageProductEnergy
    if mean is None:
        raise ValueError(f"MT {reaction.ENDF_MT} of the electro-atomic evaluation has no mean energy of the outgoing "
                         f"electron: kika does not read it from GNDS, only from an ENDF tape")
    ape = mean["eval"]
    e = np.asarray(ape.xs, dtype=float)
    return e * _MICRO, (e - np.asarray(ape.ys, dtype=float)) * _MICRO


def _spectrumWords(spectra, scale: float, what: str) -> Tuple[List, np.ndarray]:
    """``(head, data)``: energies, lengths and locators; then each spectrum's abscissae and cumulative."""
    lengths = [x.size for _, x, _ in spectra]
    locators = np.concatenate(([0], np.cumsum(2 * np.array(lengths))[:-1]))
    data = [part for _, x, p in spectra
            for part in (x * scale, normalisedTable(x, p, options=_REFUSE_NEGATIVE, what=what)[2])]
    return [[e * _MICRO for e, _, _ in spectra], lengths, locators], np.concatenate(data)


def electronBlocks(electrons) -> Tuple[List[int], np.ndarray, List]:
    """``(NXS(8..12), words, JXS(19..32) relative to the first word)`` of ``electrons``.

    ``electrons`` is an electro-atomic ``reactionSuite`` from the model (projectile
    ``e-``). The words are laid out ESZE, EXCIT, ELASI, ELAS, EION, BREMI, BREME,
    BREML, SELAS; the EION header's block indices count from the first word
    (see the module docstring).

    Parameters
    ----------
    electrons : ReactionSuite
        The electro-atomic evaluation, with energies in eV and cross sections in
        barns. Every cross section must be lin-lin, and MT 525, 526, 527 and 528
        and the ionisation MTs from 534 on must be present.

    Returns
    -------
    tuple
        ``(nxs, words, jxs)``. ``nxs`` is the list ``[NE, NXL, NA, NB, NBL]``, the
        counts that go to NXS(8) to NXS(12). ``words`` is the ``float64`` array of
        the electron blocks, with energies in MeV (the model's eV times 10**-6),
        cross sections in barns and the energy losses in MeV. ``jxs`` is the list
        for JXS(19) to JXS(32): the offset of each block from the first word of
        ``words`` (0 for ESZE), ``None`` for a JXS entry with no block.

    Raises
    ------
    ValueError
        If an electro-atomic cross section is not lin-lin.
    """
    reactions = {r.ENDF_MT: r for r in list(electrons.reactions) + list(electrons.incompleteReactions)
                 + list(electrons.sums) if r.ENDF_MT is not None}
    mts = sorted(reactions)
    ionisation = [mt for mt in mts if mt >= 534]
    tables = {mt: _table(reactions[mt]) for mt in mts}
    full = union([unionGrid(list(tables.values())), [ELECTRON_CUTOFF]])
    start = np.searchsorted(full, ELECTRON_CUTOFF, side="right") - 1
    grid = full[start:]
    columns = {mt: sample_on_union(*tables[mt], LINLIN, full)[start:] for mt in mts}
    ne, nssh = grid.size, len(ionisation)

    words: List[np.ndarray] = []
    rel: Dict[int, int] = {}

    def count() -> int:
        return sum(w.size for w in words)

    def block(k, *parts):
        rel[k] = count()
        words.extend(np.asarray(p, dtype=float) for p in parts)

    elastic = columns[525] if 525 in columns else columns[526]
    ion = [columns[mt] for mt in ionisation]
    iontot = sum(ion[1:], ion[0])
    total = elastic + columns[527] + columns[528] + iontot
    block(19, grid * _MICRO, total, elastic, columns[527], columns[528], iontot, *ion)

    e, loss = _energyLoss(reactions[528])
    nxl = e.size
    block(20, e, loss)

    angular = _spectra(_product(reactions[525], "e-").distribution["eval"].angular)
    head, data = _spectrumWords(angular, 1.0, "large-angle elastic")
    block(21, *head)
    block(22, data)

    rel[23] = count()
    header = np.zeros(3 * nssh)
    words.append(header)
    for k, mt in enumerate(ionisation):
        spectra = _spectra(_product(reactions[mt], "e-").distribution["eval"].energy)
        head, data = _spectrumWords(spectra, _MICRO, f"MT{mt} knock-on electron")
        first = count() + 1                          # 1-based, counted from the first electron word
        header[[k, nssh + k, 2 * nssh + k]] = len(spectra), first, first + 3 * len(spectra)
        words.extend(np.asarray(p, dtype=float) for p in (*head, data))

    photon = _spectra(_product(reactions[527], "photon").distribution["eval"].energy)
    head, data = _spectrumWords(photon, _MICRO, "bremsstrahlung photon")
    block(24, *head)
    block(25, data)

    e, loss = _energyLoss(reactions[527])
    nbl = e.size
    block(26, e, loss)

    transport = evaluate([e for e, _, _ in angular], [_meanOf(1.0 - mu[::-1], p[::-1]) for _, mu, p in angular],
                         LOGLOG, grid, outside="hold")
    block(27, transport * columns[525], columns[526])

    na, nb = len(angular), len(photon)
    nxs = [ne, nxl, na, nb, nbl]
    jxs = [rel.get(k) for k in range(19, 33)]
    return nxs, np.concatenate(words), jxs
