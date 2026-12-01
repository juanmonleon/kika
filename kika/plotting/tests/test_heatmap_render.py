"""How a heatmap's matrix is painted, and on what page."""
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import QuadMesh  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.image import AxesImage  # noqa: E402

from kika.plotting import HeatmapBuilder, heatmap_grid  # noqa: E402
from kika.plotting.heatmap_builder import _VECTOR_CELLS_MAX  # noqa: E402
from kika.plotting.plot_data import CovarianceHeatmapData  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _data(n, block=1):
    """A correlation-like matrix, constant over ``block`` x ``block`` cells."""
    rng = np.random.default_rng(n)
    coarse = rng.uniform(-1, 1, size=(-(-n // block),) * 2)
    corr = np.kron(coarse, np.ones((block, block)))[:n, :n]
    corr[: n // 2, n // 2:] = np.nan
    corr[n // 2:, : n // 2] = np.nan
    return CovarianceHeatmapData(
        matrix_data=corr, matrix_type="corr", zaid=8016,
        energy_grid=np.logspace(-5, 7, n + 1), scale="log", mt_labels=["MT2"],
    )


def _builder(n, block=1, **kwargs):
    data = _data(n, block)
    builder = HeatmapBuilder(figsize=(4, 4), dpi=50, **kwargs)
    lim = (float(data.energy_grid[0]), float(data.energy_grid[-1]))
    builder.set_limits(x_lim=lim, y_lim=lim)
    return builder.add_heatmap(data)


def _matrix_artist(fig):
    ax = fig.axes[0]
    return [a for a in ax.get_children() if isinstance(a, (QuadMesh, AxesImage))][0]


def test_a_small_matrix_keeps_its_cells_as_vectors():
    fig = _builder(40).build()
    assert isinstance(_matrix_artist(fig), QuadMesh)


def test_a_large_matrix_is_one_image_and_a_small_svg():
    n = int(np.sqrt(_VECTOR_CELLS_MAX)) + 50
    fig = _builder(n).build()
    assert isinstance(_matrix_artist(fig), AxesImage)
    buf = io.BytesIO()
    fig.savefig(buf, format="svg")
    assert buf.getbuffer().nbytes < 2_000_000


def test_the_image_paints_what_the_mesh_paints(monkeypatch):
    """Same colours: only borders between patches may land a pixel apart."""
    n = int(np.sqrt(_VECTOR_CELLS_MAX)) + 50

    def png(builder):
        buf = io.BytesIO()
        builder.build().savefig(buf, format="png", dpi=200)
        return plt.imread(io.BytesIO(buf.getvalue()))

    image = png(_builder(n, block=16))
    monkeypatch.setattr("kika.plotting.heatmap_builder._VECTOR_CELLS_MAX", n * n)
    mesh = png(_builder(n, block=16))
    assert image.shape == mesh.shape
    differs = np.abs(image - mesh).max(axis=2) > 30 / 255
    assert differs.mean() < 0.02


def test_background_replaces_the_page_and_the_empty_cells_follow_it():
    fig = _builder(40, background="#0b1d29", style="dark").build()
    assert to_hex(fig.get_facecolor()) == "#0b1d29"
    masked = _builder(40, background="#0b1d29", style="dark")._masked_cell_color()
    assert to_hex(fig.axes[0].get_facecolor()) == masked != "#0b1d29"


def test_a_grid_takes_the_background_too():
    fig = heatmap_grid([_builder(40, background="#f8fafc"), _builder(30, background="#f8fafc")])
    assert to_hex(fig.get_facecolor()) == "#f8fafc"


def test_energy_labels_thin_to_a_regular_stride_and_clear_the_block_seam():
    from kika.plotting.heatmap_builder import _labels_that_fit

    labels, decades = {}, {}
    for block, start in enumerate((0.0, 14.0)):
        for i, decade in enumerate(range(-5, 9)):
            pos = start + i
            labels[pos] = f"1e{decade:+03d}"
            decades[pos] = (decade, 1.0)
    kept = _labels_that_fit(labels, decades, min_gap=2.5)
    kept_decades = [decades[p][0] for p in sorted(kept)]
    assert all(d % 3 == 0 for d in kept_decades)
    gaps = np.diff(sorted(kept))
    assert gaps.min() >= 2.5
    assert len(kept) >= 6
