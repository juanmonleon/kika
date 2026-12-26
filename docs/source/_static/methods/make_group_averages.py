"""Draw ``group_averages.svg`` and ``.pdf``: a cross-section with its group averages, and a spectrum in bands.

Data: Fe-56 of JEFF-4.0, from ``kika/endf/tests/data/micro_fe56_structural.endf``, and Be-9 of
ENDF/B-VIII.1, from ``micro_be9_mf6.endf`` next to it. Run from anywhere; it writes both files next to itself.
"""
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika.endf import read_endf, reconstruct_endf  # noqa: E402
from kika.endf.group_averages import GroupAverages  # noqa: E402
from kika.endf.model_adapter import decodeReactionSuite  # noqa: E402
from kika.energy_grids import grids  # noqa: E402
from kika.processing.groups import ReactionRate, Weight  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "kika/endf/tests/data"
WINDOW = (1.0e4, 1.0e5)
INK = "#1a202c"


def steps(ax, edges, values, *args, **kwargs):
    ax.plot(np.repeat(edges, 2)[1:-1], np.repeat(values, 2), *args, **kwargs)


def build():
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    table = reconstruct_endf(DATA / "micro_fe56_structural.endf").tables_by_mt()[2]
    inside = (table.energies > WINDOW[0]) & (table.energies < WINDOW[1])
    left.plot(table.energies[inside] / 1e3, table.values[inside], color="#a0aec0", lw=0.7, label="reconstructed at 0 K")
    for name, colour, ls in (("ECCO33", "#c05621", "-"), ("XMASLWPC172", "#2b6cb0", "--")):
        edges = 1e6 * np.sort(np.asarray(getattr(grids, name)))
        got = ReactionRate(table.energies, table.values, edges, Weight.slowing_down()).cross_section()
        steps(left, edges / 1e3, got.average, color=colour, ls=ls, lw=1.1, label=f"average, {edges.size - 1} groups")
    left.set(xscale="log", yscale="log", xlim=np.array(WINDOW) / 1e3, xlabel="incident neutron energy (keV)",
             ylabel="elastic cross-section (b)")
    left.set_xticks([10, 20, 50, 100], ["10", "20", "50", "100"])
    left.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    left.set_title("Fe-56, JEFF-4.0, flux 1/E", fontsize=9)

    suite, _ = decodeReactionSuite(read_endf(str(DATA / "micro_be9_mf6.endf")))
    edges = np.array([2.5e6, 5e6, 1e7, 1.5e7])
    bounds = np.linspace(0, 1.4e7, 71)
    form = suite.findReactionByENDF_MT(16).crossSection["eval"]
    x = np.asarray(form.toEndfRegions()[0])
    y = np.asarray(form.toEndfRegions()[1])
    got = GroupAverages(suite, {16: (x, y)}, edges, Weight.constant()).spectrum(16, "n", bounds)
    for g, (colour, ls) in enumerate((("#2b6cb0", "-"), ("#c05621", "--"), (INK, ":"))):
        steps(right, bounds / 1e6, got.average[g, 1:-1] / np.diff(bounds) * 1e6, color=colour, ls=ls, lw=1.1,
              label=f"{edges[g] / 1e6:g} to {edges[g + 1] / 1e6:g} MeV")
    right.set(yscale="log", ylim=(1e-4, 2), xlabel="outgoing neutron energy (MeV)", ylabel="probability per MeV")
    right.set_title(f"Be-9(n,2n), ENDF/B-VIII.1, {got.frame} frame", fontsize=9)
    for ax in (left, right):
        ax.tick_params(labelsize=8)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"group_averages.{suffix}", bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import sys

    fig = build()
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], dpi=110)
