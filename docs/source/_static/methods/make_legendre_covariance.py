"""Draw ``legendre_covariance.svg`` and ``.pdf``: a Legendre coefficient of a resonant nuclide, its group averages and their uncertainty.

Data: Fe-56 of JENDL-5 (``n_026-Fe-056.dat``), whose path is the first argument. It writes both files next to itself.
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika.algebra import evaluate  # noqa: E402
from kika.endf import ProcessingPlan, process_endf  # noqa: E402
from kika.energy_grids import grids  # noqa: E402
from kika.processing.groups import Weight  # noqa: E402

HERE = Path(__file__).resolve().parent
WINDOW = (1.0e5, 1.0e6)
FIRST = (2, 1)


def steps(ax, edges, values, *args, **kwargs):
    ax.plot(np.repeat(edges, 2)[1:-1], np.repeat(values, 2), *args, **kwargs)


def build(path):
    run = process_endf(path, ProcessingPlan(temperatures=(293.6,), urr=False, heating=False))
    source = run.angular_covariance()
    edges = 1e6 * np.sort(np.asarray(grids.VITAMINJ175))
    flux = Weight.slowing_down()
    groups, lab = source.groups(edges, flux), source.groups(edges, flux, frame="lab")
    alone = source._averages(edges, flux, by_rate=False).average((*FIRST, "centerOfMass")).average
    table = source.angular.table((*FIRST, "centerOfMass"))
    e = np.geomspace(*WINDOW, 4000)

    fig, (top, low) = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True, height_ratios=(1.2, 1))
    top.plot(e / 1e3, evaluate(*table, e), color="#a0aec0", lw=0.7, label="File 4")
    steps(top, edges / 1e3, groups.average(FIRST), color="#c05621", lw=1.6, label="average over the reaction rate")
    steps(top, edges / 1e3, alone, color="#2b6cb0", ls="--", lw=1.2, label="average over the flux alone")
    top.axhline(0, color="#4a5568", lw=0.5)
    top.set(ylabel="$a_1$ in the centre of mass", ylim=(-0.35, 0.6))
    top.set_title("Fe-56, JENDL-5, elastic scattering, 293.6 K, 175 groups, flux 1/E", fontsize=9)
    steps(low, edges / 1e3, groups.deviation(FIRST), color="#c05621", lw=1.6, label="centre of mass, the frame of File 34")
    steps(low, edges / 1e3, lab.deviation(FIRST), color="#4a5568", ls="--", lw=1.2, label="laboratory")
    low.set(xscale="log", xlim=np.array(WINDOW) / 1e3, xlabel="incident neutron energy (keV)", ylabel="standard deviation of $a_1$", ylim=(0, None))
    low.set_xticks([100, 200, 500, 1000], ["100", "200", "500", "1000"])
    low.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for ax in (top, low):
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"legendre_covariance.{suffix}", bbox_inches="tight")
    for g in np.flatnonzero((edges[1:] > WINDOW[0]) & (edges[:-1] < WINDOW[1])):
        print(f"{edges[g]:.5g} to {edges[g + 1]:.5g} eV: a1 {groups.average(FIRST)[g]:.4f}, over the flux {alone[g]:.4f}, laboratory {lab.average(FIRST)[g]:.4f}; "
              f"deviation {groups.deviation(FIRST)[g]:.4f}, laboratory {lab.deviation(FIRST)[g]:.4f}")
    return fig


if __name__ == "__main__":
    fig = build(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=110)
