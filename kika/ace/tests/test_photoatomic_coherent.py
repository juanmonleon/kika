"""The table a transport code draws the coherent angle from, read the way the codes read it."""
import numpy as np
import pytest

from kika.ace.processing.photoatomic.coherent import COHERENT_RTOL, coherentNodes

X = np.concatenate(([0.0], np.geomspace(1e-3, 1e3, 61)))
F = 26.0 / (1.0 + (X / 0.6) ** 2) ** 1.5


def _exact(at):
    """∫ F² d(x²) from 0 with F lin-lin, by the cubic each interval gives."""
    a, b, fa, fb = X[:-1], X[1:], F[:-1], F[1:]
    slope = (fb - fa) / (b - a)
    c = fa - slope * a
    part = lambda lo, hi: (c ** 2 * (hi ** 2 - lo ** 2) + 4 / 3 * c * slope * (hi ** 3 - lo ** 3)  # noqa: E731
                           + 0.5 * slope ** 2 * (hi ** 4 - lo ** 4))
    return np.array([part(np.minimum(a, v), np.minimum(b, v)).sum() for v in at])


def test_the_integral_is_exact_and_every_node_is_kept():
    nodes, integral, _ = coherentNodes(X, F)
    assert set(X) <= set(nodes.tolist()) and nodes.size > X.size
    np.testing.assert_allclose(integral, _exact(nodes), rtol=1e-9)


@pytest.mark.parametrize("reading", ["linear", "log-log"])
def test_a_reader_gets_the_integral_within_the_tolerance(reading):
    nodes, integral, _ = coherentNodes(X, F)
    q = nodes ** 2
    k = np.repeat(np.arange(1, q.size - 1), 9)
    t = np.tile(np.linspace(0.1, 0.9, 9), q.size - 2)
    at = q[k] + t * (q[k + 1] - q[k])
    if reading == "log-log":
        t = np.log(at / q[k]) / np.log(q[k + 1] / q[k])
        read = integral[k] * (integral[k + 1] / integral[k]) ** t
    else:
        read = integral[k] + t * (integral[k + 1] - integral[k])
    assert np.abs(read / _exact(np.sqrt(at)) - 1).max() < 1.05 * COHERENT_RTOL


def test_the_mean_of_one_minus_the_cosine_is_kept():
    nodes, integral, forgiven = coherentNodes(X, F)
    x = np.linspace(0.0, 1.0, 400001) ** 3 * X[-1]
    y = 2.0 * x ** 3 * np.interp(x, X, F) ** 2
    true = (0.5 * np.diff(x) * (y[1:] + y[:-1])).sum()
    read = (np.diff(integral) * 0.5 * (nodes[1:] ** 2 + nodes[:-1] ** 2)).sum()
    assert abs(read / true - 1) < COHERENT_RTOL
    assert forgiven >= 0
