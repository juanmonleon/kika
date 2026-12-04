"""Draw ``resonance_reconstruction_grid.svg`` and ``.pdf``: a reconstructed table and its budget.

Data: Fe-56 of JEFF-4.0, from the test tape ``kika/endf/tests/data/micro_fe56_structural.endf``
(MF 1, 2 and 3 of the elastic, the capture and the total). Run from anywhere; it reconstructs
the tape at the default tolerances and writes both files next to itself.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika.algebra.compare import mixed_error_ratio  # noqa: E402
from kika.endf import reconstruct_endf  # noqa: E402
from kika.processing.tolerances import thermalFactor  # noqa: E402

HERE = Path(__file__).resolve().parent
TAPE = HERE.parents[3] / "kika/endf/tests/data/micro_fe56_structural.endf"
WINDOW = (2.0e4, 3.5e4)
PROBES = 20000
INK = "#1a202c"


def build():
    rec = reconstruct_endf(TAPE)
    tables = rec.tables_by_mt()
    forms = rec.result.forms_by_mt
    key = {mt: next(k for k, f in rec.result.forms.items() if f is form) for mt, form in forms.items()}
    options = rec.result.options
    probes = np.geomspace(*WINDOW, PROBES)
    exact = rec.result.evaluate(probes)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True,
                                      gridspec_kw=dict(height_ratios=[3, 2], hspace=0.08))
    elastic = tables[2]
    inside = (elastic.energies >= WINDOW[0]) & (elastic.energies <= WINDOW[1])
    top.plot(probes / 1e3, exact[key[2]], color=INK, lw=0.9, label="physics (MF 2 + MF 3), exact")
    top.plot(elastic.energies[inside] / 1e3, elastic.values[inside], "o", ms=2.2, mfc="none",
             mec="#2b6cb0", mew=0.7, label=f"nodes of the table ({inside.sum()} in this window)")
    top.set_yscale("log")
    top.set_ylabel("elastic cross-section (b)")
    top.legend(loc="lower right", frameon=False, fontsize=8)

    styles = {2: ("-", "#2b6cb0", "elastic (MT 2)"), 102: ("--", "#c05621", "capture (MT 102)")}
    for mt, (ls, colour, label) in styles.items():
        table = tables[mt]
        linear = np.interp(probes, table.energies, table.values)
        ratio = mixed_error_ratio(exact[key[mt]], linear, options.rtol, options.atol) * thermalFactor(probes)
        bottom.plot(probes / 1e3, ratio, ls, color=colour, lw=0.7, label=label)
    for level, text in ((0.5, "refinement acceptance, 0.5"), (1.0, "budget, 1")):
        bottom.axhline(level, color=INK, lw=0.6, ls=":")
        bottom.text(WINDOW[1] / 1e3, level, text, ha="right", va="bottom", fontsize=7, color=INK)
    bottom.set_ylim(0, 1.15)
    bottom.set_ylabel("$f\\,r$ at probes")
    bottom.set_xlabel("incident neutron energy (keV)")
    bottom.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    bottom.set_xlim(WINDOW[0] / 1e3, WINDOW[1] / 1e3)
    for ax in (top, bottom):
        ax.tick_params(labelsize=8)
    fig.suptitle(f"Fe-56, JEFF-4.0, 0 K; rtol = {options.rtol:g}, atol = {options.atol:g} b",
                 fontsize=9, y=0.93)
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"resonance_reconstruction_grid.{suffix}", bbox_inches="tight")
    print(f"max f r: elastic {float(np.max(mixed_error_ratio(exact[key[2]], np.interp(probes, tables[2].energies, tables[2].values), options.rtol, options.atol))):.3f}")


if __name__ == "__main__":
    build()
