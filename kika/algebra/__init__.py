"""Mathematics only: tabulated one-dimensional functions and the linear Gaussian update.

Almost all of the package is about tabulated functions; ``gaussian_update`` is
the one exception, the posterior of a Gaussian prior given linear data, which
spectrum adjustment and every other generalized least-squares fit in kika
share.

A tabulated function here is three arrays: abscissae ``x`` (non-decreasing),
ordinates ``y``, and one interpolation law per *interval*, ``laws``, with the
ENDF/GNDS codes 1-5 (histogram, lin-lin, lin-log, log-lin, log-log). Nothing
else: no units, no reaction numbers, no file formats, no physics. Those live
above this package, which **imports nothing from kika** --
``kika/algebra/tests/test_algebra.py`` enforces it -- so the model, the format adapters and the
physics can all build on it without a cycle.

**This package is mathematics only, and that is its purpose.** A function here
takes and returns numbers, tables and laws: no energies or cross sections as
such, no flux, no reaction, no evaluation, no physical model or constant. The
law codes are ENDF's numbering of the five interpolation laws, which is a
convention for the mathematics, not physics. A docstring may say *where* a rule
was learned -- a tape that broke a sum, a processor that disagreed -- but
nothing here depends on it. Something that needs a physical model (the ENDF
fission-spectrum laws, a resonance formalism, a flux shape with physical
parameters) belongs in the calculation layer that builds on this one: the
ENDF fission-spectrum laws live in :mod:`kika.nuclear_data.spectrum_laws`
because they need a physical model. ``tests/test_algebra.py`` freezes the list of submodules so that a
new one is added on purpose.

The rules every function in the package keeps:

* **One implementation per operation.** Evaluating, integrating or summing a
  table is done here or nowhere.
* **Exact, or it raises.** Each law is evaluated and integrated in closed form.
  What has no closed form is first re-expressed as lin-lin to a tolerance the
  caller states (:func:`to_linlin`). A log law on a non-positive value is an
  error, never a silent lin-lin. A log-y panel with an end at exactly 0 (and
  none below) is read as the limit of its own law, not refused: 0 inside the
  panel, with the jump at the non-zero end (``kika.algebra.laws.vanishing_panels``).
  NJOY's ``terp1`` gives the same except for log-lin with the first value 0.
  JEFF-4.0 writes such panels (MT102 from 0 to 0 under the resolved range,
  and from 3.7e-4 b to 0 between 30 and 200 MeV).
* **A discontinuity is a repeated abscissa.** ``(x, y_left), (x, y_right)`` is
  a step, kept as such by every operation; nothing turns it into a ramp.
* **Zero outside the domain**, unless the caller asks otherwise.
* **Speed from numpy, pass by pass.** Recursive refinement is a sequence of
  vectorised passes over every panel still being refined.

Submodules: ``laws`` (law codes and their ENDF ``(NBT, INT)`` spelling),
``evaluate`` (values, one-sided limits and the lin-lin chord), ``grid`` (unions of grids,
discontinuities, regions, flat runs and continuing pieces), ``integrate`` (closed-form integrals, group
integrals, 1/x weight, group integrals of a product of two tables, the three-point Gauss rule), ``refine`` (the adaptive refinement engine and
:func:`to_linlin`), ``arithmetic`` (sums and products, and tables read on one common
grid to compare them), ``fold`` (Gaussian folds), ``chebyshev`` (polynomials
through Chebyshev points), ``legendre`` (values, integral, zeros and lobes of a Legendre series), ``compare``
(differences of two tables, of a table against its own window or group
averages, and the mixed relative and absolute error ratio), ``thin`` (dropping points of tables on one grid to a stated
error), ``gaussian_update`` (the posterior of a Gaussian prior given linear
data), ``measure`` (integrals of any smooth function against a product of tables),
``family`` (the same for many functions at once),
``unit_base`` (integrals over bands of a family of tables read by unit base).
"""
from .laws import (HISTOGRAM, LINLIN, LINLOG, LOGLIN, LOGLOG, LAWS, METHODS,
                   interval_laws, laws_on_refinement, method_laws,
                   pairs_from_laws, validate)
from .evaluate import (chord, chord_error, evaluate, interpolate_between, left_limit, right_limit,
                       sample_on_union)
from .grid import (compress_and_join_flat, compress_flat, compress_flat_pieces, discontinuities,
                   join_continuous_pieces, join_pieces, one_sided_limits, split_at_discontinuities, union)
from .integrate import (GAUSS3_FRACTIONS, GAUSS3_WEIGHTS, cumulative_integral, cumulative_integrals,
                        group_averages, group_integrals, integral, integration_weights, interval_averages, interval_integrals,
                        log_window_averages, legendre_coefficients, legendre_moments, panel_integrals,
                        overlap_fractions, parabola_weights,
                        product_group_integrals)
from .chebyshev import chebyshev_basis, chebyshev_points
from .legendre import legendre_cumulative, legendre_projection, legendre_lobes, legendre_rows, legendre_values, legendre_zeros
from .fold import box_gaussian_fold_nodes, fold_tabulated, gaussian_fold_nodes
from .refine import RefinementError, RefineResult, drive, refine, refine_steps, to_linlin
from .arithmetic import add, add_products, multiply, on_common_grid, quotient_nodes, shares
from .prepared import prepare_evaluator
from .thin import thin_common_grid
from .compare import (difference, interpolate_to_grid, mixed_error_ratio, read_pair,
                      steps_difference, window_difference)
from .gaussian_update import LinearUpdate, linear_update
from .measure import Measure, ScaledMeasure
from .family import interpolation_integrals, smooth_integrals
from .unit_base import unit_base_band_integrals

__all__ = [
    "HISTOGRAM", "LINLIN", "LINLOG", "LOGLIN", "LOGLOG", "LAWS", "METHODS",
    "interval_laws", "laws_on_refinement", "method_laws", "pairs_from_laws", "validate",
    "chord", "chord_error", "evaluate", "interpolate_between", "left_limit", "right_limit", "sample_on_union",
    "compress_and_join_flat", "compress_flat", "compress_flat_pieces", "discontinuities",
    "join_continuous_pieces", "join_pieces", "one_sided_limits", "split_at_discontinuities", "union",
    "GAUSS3_FRACTIONS", "GAUSS3_WEIGHTS", "cumulative_integral", "cumulative_integrals", "group_averages",
    "group_integrals", "integral", "integration_weights", "interval_averages", "interval_integrals", "log_window_averages",
    "legendre_coefficients", "legendre_moments", "panel_integrals", "product_group_integrals",
    "overlap_fractions", "parabola_weights",
    "chebyshev_basis", "chebyshev_points", "legendre_cumulative", "legendre_projection", "legendre_lobes", "legendre_rows",
    "legendre_values", "legendre_zeros",
    "box_gaussian_fold_nodes", "fold_tabulated", "gaussian_fold_nodes",
    "RefinementError", "RefineResult", "drive", "refine", "refine_steps", "to_linlin",
    "add", "add_products", "multiply", "on_common_grid", "quotient_nodes", "shares", "prepare_evaluator",
    "difference", "interpolate_to_grid", "mixed_error_ratio", "read_pair", "steps_difference", "window_difference",
    "thin_common_grid",
    "LinearUpdate", "linear_update", "Measure", "ScaledMeasure", "interpolation_integrals", "smooth_integrals",
    "unit_base_band_integrals",
]
