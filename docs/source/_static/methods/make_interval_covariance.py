"""Draw ``interval_covariance.svg`` and ``.pdf``: the uncertainty of a cross-section on the energies of the file and in groups.

Data: Ni-58 of ENDF/B-VIII.1 (``n-028_Ni_058.endf``), whose path is the first argument. It writes both files next to itself.
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika.endf import read_endf, reconstruct_endf  # noqa: E402
from kika.endf.interval_statements import statements_of_sections  # noqa: E402
from kika.energy_grids import grids  # noqa: E402
from kika.processing.covariances import IntervalCovariance  # noqa: E402
from kika.processing.groups import Weight  # noqa: E402

HERE = Path(__file__).resolve().parent
WINDOW = (2.0e3, 1.0e5)
MT = 102


def steps(ax, edges, values, *args, **kwargs):
    ax.plot(np.repeat(edges, 2)[1:-1], np.repeat(values, 2), *args, **kwargs)


def by_width(stated, edges):
    """What the groups would have if every interval counted by its width in lethargy."""
    out = np.zeros(edges.size - 1)
    for c in stated.between(MT, MT):
        for g, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            share = np.diff(np.log(np.clip(c.rows, low, high))) / np.log(high / low)
            out[g] += share @ c.matrix @ share
    return np.sqrt(out)


def build(path):
    table = reconstruct_endf(path).tables_by_mt()[MT]
    stated = statements_of_sections(read_endf(str(path), mf_numbers=[1, 33]).get_file(33).sections)
    source = IntervalCovariance(stated, {MT: (table.energies, table.values, 2)}.__getitem__)
    edges = 1e6 * np.sort(np.asarray(grids.ECCO33))
    own, groups = source.intervals(MT), source.groups(edges, Weight.slowing_down())

    fig, (top, low) = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True, height_ratios=(1, 1.3))
    inside = (table.energies > WINDOW[0]) & (table.energies < WINDOW[1])
    top.plot(table.energies[inside] / 1e3, table.values[inside], color="#4a5568", lw=0.7)
    top.set(yscale="log", ylabel="capture (b)")
    top.set_title("Ni-58, ENDF/B-VIII.1, File 33, MT 102, 0 K, flux 1/E", fontsize=9)
    steps(low, own.edges / 1e3, 100 * own.relative_deviation(MT), color="#a0aec0", lw=1.0, label="on the energies of the file")
    steps(low, edges / 1e3, 100 * groups.relative_deviation(MT), color="#c05621", lw=1.6, label="33 groups")
    steps(low, edges / 1e3, 100 * by_width(stated, edges), color="#2b6cb0", ls="--", lw=1.2, label="33 groups, if intervals counted by their width")
    low.set(xscale="log", xlim=np.array(WINDOW) / 1e3, xlabel="incident neutron energy (keV)", ylabel="relative standard deviation (%)")
    low.set_ylim(0, 35)
    low.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    low.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    low.legend(frameon=False, fontsize=8)
    for ax in (top, low):
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"interval_covariance.{suffix}", bbox_inches="tight")
    for g in np.flatnonzero((edges[1:] > WINDOW[0]) & (edges[:-1] < WINDOW[1])):
        print(f"{edges[g]:.5g} to {edges[g + 1]:.5g} eV: {100 * groups.relative_deviation(MT)[g]:.2f} %, by width {100 * by_width(stated, edges)[g]:.2f} %")
    return fig


if __name__ == "__main__":
    fig = build(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=110)
