"""Draw ``photon_production_section.svg`` and ``.pdf``: a photon cross-section and the same photons as a yield.

Data: N-15 of JEFF-4.0, MT 105 (MF 3 and MF 13), ``endf/jeff40/n_7-N-015g.jeff`` under
``KIKA_NUCLEAR_DATA``. Run from anywhere; it writes both files next to itself.
"""
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika import algebra  # noqa: E402
from kika.endf.model_adapter import decodeReactionSuite  # noqa: E402
from kika.endf.model_adapter.photons import photonProductions  # noqa: E402
from kika.endf.read_endf import read_endf  # noqa: E402

HERE = Path(__file__).resolve().parent
TAPE = Path(os.environ["KIKA_NUCLEAR_DATA"]) / "endf/jeff40/n_7-N-015g.jeff"
MT = 105
INK = "#1a202c"


def build():
    suite, _ = decodeReactionSuite(read_endf(str(TAPE)))
    stated = [table for (mt, _), table in photonProductions(suite, {}).items() if mt == MT]
    x, y = algebra.add([(*table, algebra.LINLIN) for table in stated])
    reaction = suite.findReactionByENDF_MT(MT)
    sx, sy, pairs = reaction.crossSection["eval"].toEndfRegions()
    sx, sy = algebra.to_linlin(sx, sy, algebra.interval_laws(len(sx), pairs))

    nodes = np.unique(np.concatenate([x, sx]))
    nodes = nodes[(nodes >= max(x[0], sx[0])) & (nodes <= min(x[-1], sx[-1]))]
    sigma = algebra.evaluate(sx, sy, algebra.LINLIN, nodes)
    gamma = algebra.evaluate(x, y, algebra.LINLIN, nodes)
    ratio = np.divide(gamma, sigma, out=np.zeros_like(gamma), where=sigma > 0)
    probes = np.unique(np.concatenate([nodes, np.linspace(nodes[0], nodes[-1], 20000)]))
    product = np.interp(probes, nodes, ratio) * algebra.evaluate(sx, sy, algebra.LINLIN, probes)

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.plot(x / 1e6, y * 1e3, "-", color=INK, lw=1.2, label="$\\sigma_\\gamma$ of MF 13, as written in the files")
    ax.plot(probes / 1e6, product * 1e3, "--", color="#c05621", lw=1.0,
            label="yield $\\sigma_\\gamma/\\sigma$ at the energies of both tables, times $\\sigma$")
    ax.set_xlabel("incident neutron energy (MeV)")
    ax.set_ylabel("photon production cross-section (mb)")
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("N-15, JEFF-4.0, photons of MT 105", fontsize=9)
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"photon_production_section.{suffix}", bbox_inches="tight")
    print(f"peak: stated {y.max() * 1e3:.3g} mb, as a yield {product.max() * 1e3:.3g} mb; "
          f"integral ratio {np.trapezoid(product, probes) / np.trapezoid(y, x):.3f}; nodes {nodes.size}")


if __name__ == "__main__":
    build()
