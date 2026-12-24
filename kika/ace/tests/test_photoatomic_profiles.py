"""The Compton profiles as transport codes read them, against the hydrogenic 1s profile, which is known exactly."""
import numpy as np
import pytest

from kika.ace.processing.photoatomic import bmmProfiles, filledProfile, linearProfile

PZ = np.asarray(bmmProfiles(1)[0], float)
FINE = np.concatenate(([0.0], np.geomspace(1e-3, 100.0, 20001)))
SCALES = (1, 3, 6, 13, 26, 50, 82)


def hydrogenic(q, p):
    return 8.0 / (3.0 * np.pi * q) / (1.0 + (p / q) ** 2) ** 3


def exact(q):
    y = hydrogenic(q, FINE)
    c = np.concatenate(([0.0], np.cumsum(0.5 * np.diff(FINE) * (y[1:] + y[:-1]))))
    return c / c[-1]


def read(p, y, *, linear=True):
    """The cumulative a code samples: J linear between momenta (OpenMC), or constant from each momentum
    until the tabulated cumulative of the next one is reached (MCNP5, LA-UR-04-0488)."""
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * np.diff(p) * (y[1:] + y[:-1]))))
    pdf, cdf = y / cdf[-1], cdf / cdf[-1]
    k = np.clip(np.searchsorted(p, FINE, side="right") - 1, 0, p.size - 2)
    d = FINE - p[k]
    if linear:
        return cdf[k] + pdf[k] * d + 0.5 * (np.diff(pdf) / np.diff(p))[k] * d * d
    return np.minimum(cdf[k] + pdf[k] * d, cdf[k + 1])


def worst(written, **how):
    return max(np.abs(read(*written(hydrogenic(q, PZ)), **how) - exact(q)).max() for q in SCALES)


def meanError(written):
    mean = lambda c: np.sum(np.diff(FINE) * (1.0 - 0.5 * (c[1:] + c[:-1])))  # noqa: E731
    return max(abs(mean(read(*written(hydrogenic(q, PZ)))) / mean(exact(q)) - 1.0) for q in SCALES)


def test_the_filled_profile_holds_in_both_readings():
    def filled(j):
        return filledProfile(PZ, j)

    assert worst(filled) < 7e-4 and worst(filled, linear=False) < 1.5e-3
    assert meanError(filled) < 2e-3
    assert worst(lambda j: (PZ, j)) > 2e-2


def test_the_fitted_values_hold_in_the_linear_reading():
    def fitted(j):
        return PZ, linearProfile(PZ, j)

    assert worst(fitted) < 5e-3 and meanError(fitted) < 2e-3


@pytest.mark.parametrize("z", [1, 8, 26, 82, 100])
def test_the_published_values_are_kept_and_no_profile_rises(z):
    for published in bmmProfiles(z)[2]:
        published = np.asarray(published, float)
        at, filled = filledProfile(PZ, published)
        assert at.size == 157 and np.array_equal(filled[np.searchsorted(at, PZ)], published)
        assert np.diff(filled).max() <= 1e-12 * filled[0]
        fitted = linearProfile(PZ, published)
        assert np.diff(fitted).max() <= 1e-12 * fitted[0] and fitted[-2] > fitted[-1] > 0.0
