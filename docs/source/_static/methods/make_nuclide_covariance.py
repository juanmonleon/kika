"""Draw ``nuclide_covariance.svg`` and ``.pdf``: the correlations of the averages of a nuclide, with what the evaluation does not give.

Data: U-235 of ENDF/B-VIII.1 (``n-092_U_235.endf``), whose path is the first argument. It writes both files next to itself.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from kika.endf import ProcessingPlan, process_endf  # noqa: E402
from kika.energy_grids import grids  # noqa: E402
from kika.processing.covariances import PairState  # noqa: E402
from kika.processing.groups import Weight  # noqa: E402

HERE = Path(__file__).resolve().parent
INCIDENT = (1.0e6, 2.0e6)
COLOURS = LinearSegmentedColormap.from_list("correlation", ["#2b6cb0", "#f7f7f5", "#c05621"])


def build(path):
    edges = np.sort(np.asarray(grids.ECCO33)) * 1e6
    found = process_endf(path, ProcessingPlan(temperatures=(293.6,), urr=False, heating=False)).nuclide_covariance().groups(edges, Weight.slowing_down())
    g = int(np.searchsorted(edges, INCIDENT[0], side="right")) - 1
    names = {2: "elastic", 4: "inelastic", 18: "fission", 102: "capture", 456: "prompt neutrons\nper fission", (2, 1): "elastic, $a_1$",
             (18, "spectrum", g): "fission spectrum"}
    matrix, state = found.matrix(list(names))
    deviation = np.sqrt(np.nan_to_num(np.diag(matrix)))
    scale = np.outer(deviation, deviation)
    shown = np.divide(np.nan_to_num(matrix), scale, out=np.zeros_like(matrix), where=scale > 0)
    size = len(shown)

    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    image = ax.imshow(shown, cmap=COLOURS, vmin=-1, vmax=1, interpolation="nearest")
    plt.rcParams["hatch.linewidth"] = 0.5
    image.axes.contourf(np.arange(size), np.arange(size), (state == PairState.PARTIAL).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    assert not (state == PairState.NOT_GIVEN).any()
    for k in range(1, len(names)):
        ax.axhline(33 * k - 0.5, color="#4a5568", lw=0.6)
        ax.axvline(33 * k - 0.5, color="#4a5568", lw=0.6)
    middle = np.arange(len(names)) * 33 + 16
    ax.set_xticks(middle, names.values(), fontsize=8, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(middle, names.values(), fontsize=8)
    ax.tick_params(length=0)
    ax.set(xlim=(-0.5, size - 0.5), ylim=(size - 0.5, -0.5))
    ax.set_title("U-235, ENDF/B-VIII.1, 293.6 K, 33 groups, flux $1/E$", fontsize=9)
    fig.colorbar(image, ax=ax, shrink=0.75, label="correlation").ax.tick_params(labelsize=8)
    ax.legend(handles=[Patch(facecolor="none", edgecolor="#4a5568", hatch="////", lw=0.4, label="the evaluation gives only a part")],
              loc="upper right", bbox_to_anchor=(1.0, -0.2), frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"nuclide_covariance.{suffix}", bbox_inches="tight")
    print("incident group", edges[g], edges[g + 1], "eV; File 35 range shares", found.coverage((18, "spectrum", g))[0])
    for i, one in enumerate(names):
        for j, other in enumerate(list(names)[i:], i):
            at = slice(33 * i, 33 * i + 33), slice(33 * j, 33 * j + 33)
            counts = np.bincount(state[at].ravel(), minlength=3)
            print(one, other, "given, in part, not given:", counts, "largest correlation", f"{np.abs(shown[at]).max():.2g}", "Files", found.files(one, other), found.not_given_between(one, other)[:4])
    spectrum = (18, "spectrum", g)
    own = found.deviation(spectrum, "own")
    for part in ("fission", "neutrons"):
        print(part, "over own, at most", np.nanmax(np.divide(found.deviation(spectrum, part), own, out=np.zeros_like(own), where=own > 0)))
    return fig


if __name__ == "__main__":
    fig = build(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=110)
