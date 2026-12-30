"""Draw ``spectrum_covariance.svg`` and ``.pdf``: the uncertainty of a fission spectrum on the mesh of the file and in groups.

Data: U-235 of ENDF/B-VIII.1 (``n-092_U_235.endf``), whose path is the first argument. It writes both files next to itself.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika.algebra import overlap_fractions  # noqa: E402
from kika.endf import ProcessingPlan, process_endf  # noqa: E402
from kika.energy_grids import grids  # noqa: E402
from kika.processing.groups import Weight  # noqa: E402

HERE = Path(__file__).resolve().parent
RANGE = 1
WINDOW = (1.0e4, 2.0e7)


def steps(ax, edges, values, *args, **kwargs):
    ax.plot(np.repeat(edges, 2)[1:-1], np.repeat(values, 2), *args, **kwargs)


def build(path):
    source = process_endf(path, ProcessingPlan(temperatures=(293.6,), urr=False, heating=False)).spectrum_covariance()
    own = source.ranges()[RANGE]
    edges = 1e6 * np.sort(np.asarray(grids.ECCO33))
    groups = source.groups(edges, Weight.constant(), [own.low, own.high])
    size = groups.average()[0]
    share = overlap_fractions(own.bounds, edges)
    apart = np.sqrt((share ** 2) @ np.diag(own.covariance)) / size

    fig, (top, low) = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True, height_ratios=(1, 1.4))
    middle = np.log(own.bounds[1:] / np.maximum(own.bounds[:-1], 1e-5))
    steps(top, own.bounds / 1e6, own.average / middle, color="#4a5568", lw=0.9)
    top.set(ylabel="probability per\nunit of lethargy")
    top.set_title(f"U-235, ENDF/B-VIII.1, neutrons of fission, incident energies from {own.low / 1e6:g} to {own.high / 1e6:g} MeV", fontsize=9)
    steps(low, own.bounds / 1e6, 100 * own.relative_deviation, color="#a0aec0", lw=1.0, label=f"on the {own.bounds.size - 1} intervals of the file")
    steps(low, edges / 1e6, 100 * groups.relative_deviation()[0], color="#c05621", lw=1.6, label="33 groups")
    steps(low, edges / 1e6, 100 * apart, color="#2b6cb0", ls="--", lw=1.2, label="33 groups, if the intervals were not correlated")
    low.set(xscale="log", xlim=np.array(WINDOW) / 1e6, xlabel="energy of the emitted neutron (MeV)", ylabel="relative standard deviation (%)", yscale="log", ylim=(0.03, 100))
    low.legend(frameon=False, fontsize=8)
    for ax in (top, low):
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"spectrum_covariance.{suffix}", bbox_inches="tight")
    for g in np.flatnonzero((edges[1:] > WINDOW[0]) & (edges[:-1] < WINDOW[1])):
        print(f"{edges[g]:.5g} to {edges[g + 1]:.5g} eV: probability {size[g]:.4g}, {100 * groups.relative_deviation()[0][g]:.3g} %, not correlated {100 * apart[g]:.3g} %")
    return fig


if __name__ == "__main__":
    fig = build(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=110)
