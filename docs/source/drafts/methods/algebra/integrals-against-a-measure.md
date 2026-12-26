# Integrating against a product of tables

```{admonition} At a glance
:class: note
**Computes:** $\int g(x)\,f_1(x) f_2(x) \cdots dx$ over the cells of a mesh, where the $f_i$ are
tables or smooth functions and $g$ is a smooth function, a set of values read between nodes, or
the integral over a band of a second variable of a table that depends on both.

**Applies to:** tables with one interpolation law per interval (codes 1-5) and functions that are
smooth between stated points.

**Entry points:** `kika.algebra.Measure`, `kika.algebra.ScaledMeasure`,
`kika.algebra.interpolation_integrals`, `kika.algebra.smooth_integrals`,
`kika.algebra.unit_base_band_integrals`.

**Status:** experimental — not yet in a release (after 0.6.0).
```

## Background

A group average is a ratio of integrals of products: a flux, a cross-section with tens of
thousands of points, a multiplicity, a distribution. Every factor is smooth between its own
points and the product has a closed form only for the simplest pairs of laws. The factors
in front are often the same for many different $g$ (every band of outgoing energy, every
Legendre order), so the cost is decided by how the rough factors are kept between one $g$ and the
next. The interpolation laws are those of {doc}`tabulated-functions`.

## What it computes

The **measure** $dm(x) = \prod_i f_i(x)\,dx$ on the range that all the tables share, and

$$
I_c = \int_{X_c}^{X_{c+1}} g(x)\,dm(x)
$$ (eq-integrals-measure-cell)

for every cell $c$ of a mesh $X_0 < X_1 < \dots$, with an estimate of its error.
The measure is zero outside that range.

## Method

**1. Panels.** The range is cut at every point of every table, at the bounds of the mesh and at the
points where a function is said not to be smooth. On each panel the product is integrated by two
Gauss-Legendre rules, of $n$ and $n-3$ points, with $n = 8 + \lfloor (t + 8)/2 \rfloor$ for $t$
tables: the larger one is exact for a product of lin-lin tables times a polynomial of degree 7. One rule has a point in the
middle of the panel and the other has none, so a step near the middle does not give both the same value. Where
the two differ by more than $10^{-11}$ of the integral of the absolute value, the panel is halved
(in $\ln x$ when it spans more than a factor of 2) and both halves are tested again.

**2. Eight points per interval.** On an interval $[a,b]$ that holds any number of panels, the measure
is replaced by eight weights $W_j$ at the Gauss-Legendre points $x_j$ of the interval that give the
same integral for every polynomial $p$ up to degree 7,

$$
\sum_{j=1}^{8} W_j\,p(x_j) = \int_a^b p(x)\,dm(x),
\qquad
W_j = w_j \sum_{k=0}^{7} \frac{2k+1}{2}\,P_k(u_j)\,M_k,
\quad M_k = \int_a^b P_k(u(x))\,dm(x),
$$ (eq-integrals-measure-points)

with $u$ the coordinate that runs from $-1$ to $1$ on $[a,b]$, and $u_j, w_j$ the points and weights
of the eight-point rule. The moments $M_k$ come from the panels. For
intervals that end anywhere they are kept in a binary tree of the panels, so an interval with $N$
panels is made of about $2 \log_2 N$ parts and only the panels at its two ends are integrated again.
A function $g$ is then evaluated a few times however many panels the interval holds.

**3. The error of $g$.** The eight values of $g$ in a part are expanded in Legendre polynomials. The
last two terms, times the integral of $|dm|$, are taken as the error. While the errors of a total
exceed its tolerance, the intervals that
exceed their share of it (the tolerance over twice the number of intervals of the total) are halved. The tolerance is relative to the integral of $|g|$: $2\cdot10^{-10}$ by default in steps 5 and
6, and stated by the caller in `Measure.integrate`.

**4. Values read between nodes** (`interpolation_integrals`). When $g$ is given at nodes $e_i$ and
read between them by law 1, 2 or 3, it is linear in the values at the nodes, and
{eq}`eq-integrals-measure-cell` is a matrix product, $I_c = \sum_i H_{ci}\,g(e_i)$. The matrix $H$ is computed
once and serves any number of functions on those nodes. For laws 1 and 2 it is exact given the panels. For law
3 the weights hold a logarithm, integrated to $10^{-11}$.

**5. Many smooth functions** (`smooth_integrals`). Functions that are smooth between the same cuts are
evaluated together at the eight points of each interval between cuts, and their polynomials are integrated over every
cell inside it. A cell narrower than the interval costs no new evaluation.

**6. Bands of a table read by unit base** (`unit_base_band_integrals`). Let $y(x; e)$ be tabulated in
$x$ at some $e_i$, with ranges $[L_i, L_i + D_i]$. Unit base reads it at a fraction $t$ between two of
them by scaling both to $[0,1]$. With $v = (x - L_t)/D_t$ and $L_t$, $D_t$ linear in $t$,

$$
D_t\,y_t(x) = (1-t)\,D_a\,y_a(L_a + v D_a) + t\,D_b\,y_b(L_b + v D_b).
$$ (eq-integrals-measure-unit-base)

The integral over a band $[X_1, X_2]$ is then the same combination of partial integrals of the two tables,
between limits that move with $t$. It is a smooth function of $t$ except where a bound of the band
crosses a point of either table, which happens at

$$
t = \frac{X - L_a - v D_a}{(L_b - L_a) + v\,(D_b - D_a)},
$$ (eq-integrals-measure-crossing)

for each scaled abscissa $v$ of the two. The interval of $e$ is cut at all of these, and on each piece the partial
integrals are integrated against the measure as in step 3.

## Conventions and choices

- **The caller says where a function is not smooth.** The cuts are a condition for a right answer, and a missing one is not always noticed. Where the
  rules disagree about a step, halving corners it but never meets the tolerance across it, and the call fails. A step or a peak that lies
  between the points of both rules, or in the gap between the end of an interval and its first point, gives a wrong integral with a small error estimate. A corner in the slope
  converges, at the cost of some tens of halvings.
- **Each cell is added on its own.** A difference of two running sums carries the rounding of the
  whole sum, which is the largest term of a cell that is small next to its neighbours.
- **Distances are measured from the nearest point of a table.** A band that a table only
  just enters, or a table of almost no width next to a threshold, is a difference of two nearly equal
  numbers. Keeping the start of an interval and the distance past it as separate numbers keeps the digits.
- **Tolerances relative to each total**, not to the largest one: a band with $10^{-12}$ of
  the production has as many correct digits as any other, down to rounding.

## Limits and failure modes

Refused (`ValueError`): an invalid table; an infinite range; a mesh bound inside the range that is
not among the cuts (`Measure.integrals`); values between nodes under laws 4 or 5, which are not linear in the values at the
nodes; a `ScaledMeasure` of more than two tables or of a table with a log law.

`RefinementError`: a panel or an interval that does not converge in 60 halvings, or a calculation that needs more than 4096 pieces
plus 64 for each one it started with. It gives the abscissa.

A tolerance below the rounding error of $g$ is never met. `integrate` takes that rounding error as
an argument, and accepts an interval whose error is below it when halving stops converging. The unit-base
bands use it with eight units of rounding ($2.2\cdot10^{-16}$ each) of the integral of the table or, if larger, of its largest value times its largest $|x|$, for the
rounding of an abscissa moves a narrow peak past a bound.

## Validation

Against composite Gauss-Legendre quadrature that shares no code with it, in `kika/algebra/tests/`: the integrals of a product of two
tables and a function per cell, and between any bounds
(`test_measure.py::test_integrals_per_cell`, `::test_integrate_between_any_bounds`); the first eight
moments of the points, to $10^{-12}$ (`::test_cell_points_carry_the_first_eight_moments`); bands by unit base, to $10^{-9}$ of
each band (`::test_band_integrals_against_quadrature`), next to a threshold and in a band the table only just enters
(`::test_a_threshold_table_of_almost_no_width`, `::test_a_band_the_spectrum_only_just_enters`); the
weights of values read between nodes and the smooth families (`test_family.py`). A narrow peak that leaves a band just after an interval starts converges
(`::test_a_narrow_peak_that_leaves_a_band_just_after_a_cell_starts`), and a function that cannot reach the tolerance is
an error (`test_measure.py::test_a_function_that_is_nowhere_near_smooth_is_an_error`,
`test_family.py::test_what_does_not_reach_the_tolerance_is_an_error`).

## Diagnostics

`Measure.integrate`, `smooth_integrals` and `unit_base_band_integrals` return an error estimate with every integral. `Measure.integrals` returns in its place the integral of the
absolute value, against which the $10^{-11}$ of step 1 is measured. `interpolation_integrals` returns the matrix alone.

## Implementation

`kika/algebra/measure.py` (steps 1 to 3), `kika/algebra/family.py` (steps 4 and 5) and
`kika/algebra/unit_base.py` (step 6).

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §0.5.2 (interpolation laws, unit base).
