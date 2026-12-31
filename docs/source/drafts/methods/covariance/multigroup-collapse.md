# Moving a covariance on bins to another mesh

```{admonition} At a glance
:class: note
**Computes:** the covariance matrix that a quantity constant on the bins of one energy mesh has on the bins of another, under a weighting function, and its change between relative and absolute.

**Applies to:** any covariance matrix on bins. The samplers of MF 31 and MF 33 use it to bring the matrices of several reactions to one mesh. The averages of an evaluation have their own pages, named in *Background*.

**Entry points:** {py:func}`kika.processing.multigroup.compute_rebin_operator` with {py:func}`~kika.processing.multigroup.collapse_covariance`; {py:func}`~kika.processing.multigroup.relative_to_absolute` and {py:func}`~kika.processing.multigroup.absolute_to_relative`.

**Status:** experimental — since 0.2.0.
```

## Background

Two covariance matrices can be added or drawn together only on the same mesh. If a matrix is known on bins and nothing else is, the quantity it describes is taken as constant inside each bin, and its average over any other bin is a weighted mean
of those constants.

This is not how the covariances of an evaluation go to groups. There the cross-section inside a bin decides how much each bin counts: {doc}`covariance-assembly` for cross-sections, neutrons per fission and productions,
{doc}`legendre-covariance` for the coefficients of an angular distribution and {doc}`spectrum-covariance` for spectra.

## What it computes

For a covariance $C$ on the bins $h$ of a mesh, the bins $g$ of another and a weight $w(E)$,

$$
C' = M\,C\,M^\top, \qquad
M_{gh} = \frac{\int_{g \cap h} w(E)\,dE}{\int_{g} w(E)\,dE}.
$$ (eq-multigroup-collapse-rebin)

## Method

**1. The operator.** For every pair of bins, the integral of $w$ over the part they share is the difference of its antiderivative at the two ends, divided by that over $g$. A bin whose integral is below $10^{-15}$ (in the units of $w$ times energy) has no average, and is refused. `WeightingFunction` has the constant weight, which is
the default, $1/E$, a Maxwellian flux $E\,e^{-E/kT}$ with $kT = 0.0253$ eV, and $\sqrt{E}\,e^{-E/\theta}$ with $\theta = 1.29\times10^{6}$ eV.

**2. The matrix** is {eq}`eq-multigroup-collapse-rebin`. If every bin $g$ is inside one bin $h$, each row of $M$ has a single 1 and $C$ is copied to the finer bins.

**3. Relative and absolute.** With the values $x$ of the rows and $x'$ of the columns, `relative_to_absolute` is $C = \operatorname{diag}(x)\,R\,\operatorname{diag}(x')$ and `absolute_to_relative` its inverse, with `nan` in every row or column whose value is at most $10^{-15}$ in
magnitude (the default of `epsilon`).

## Conventions and choices

NJOY and FUDGE do this step inside their own processing of covariances. What is said of them was read in `covcal`, `gridd`, `colaps` and `covout` of ERRORR (NJOY2016.78) and in `CovarianceMatrix.group`, `toAbsolute` and `toRelative` (FUDGE 6.14.0).

- **The quantity is constant in a bin.** A matrix on bins says nothing about what happens inside them. Where the cross-section is known, {doc}`covariance-assembly` and {doc}`legendre-covariance` use it. FUDGE makes the same assumption with the same formula. ERRORR makes it on
  the mesh that joins the groups and the energies of all the matrices, where a bin is only ever split, and then goes to groups with the reaction rate of each of those intervals.
- **The weight is the caller's.** The samplers only split bins, and there the weight cancels. It counts where bins are joined. FUDGE has the constant weight alone, and ERRORR takes the flux of the groups.
- **Relative stays relative, and absolute stays absolute.** The operator takes the matrix as it is. The covariance of relative deviations over joined bins is that of the average only if the quantity is the same in all of them.
  FUDGE groups a relative matrix in the same way. ERRORR multiplies by the cross-section in each interval first and joins absolute covariances, which is what {doc}`covariance-assembly` does with the cross-section inside each interval.
- **Outside the first mesh the result is zero.** A bin $g$ that reaches beyond it counts the missing part as having no covariance. A caller that has to tell zero from not known marks those bins, as the samplers of MF 31 and MF 33 do. NJOY and FUDGE also put zero there, and neither marks it.
- **A relative covariance over a zero does not exist.** `absolute_to_relative` returns `nan`, so that nobody reads it as an uncertainty of zero. ERRORR divides by the product of the two averages or by $10^{-20}$ b², whichever is larger, and writes zero if the product is not positive. FUDGE replaces a zero product by $10^{-8}$. Below its floor, each gives a
  number that depends on it. The samplers of kika have a floor too, in their own conversion: where the average cross-section is below $10^{-3}$ of the largest one of the reaction, or below $10^{-9}$ b, nothing is perturbed.

## Limits and failure modes

- The meshes have to increase (`ValueError`), and the antiderivative has to be that of the weight, which is not checked.
- A bin where the weight has nearly vanished is refused, and the whole request with it (`ValueError`, which names the first one). With the Maxwellian flux these are all the bins above about 1 eV. Just above the limit of $10^{-15}$ the rounding moves a share by up to $2\times10^{-5}$ with that flux (measured 2026-12-31).
- The weight $1/E$ replaces an energy below $10^{-30}$ eV by that one, so a mesh that starts at 0 is accepted and its first bin depends on that number.
- A bin partly outside the first mesh has a variance that is too small, since the part outside counts as zero.
- A `nan` anywhere in $C$ makes the whole result `nan`. The samplers carry those bins apart.

## Validation

- **By hand.** Two bins joined into one with the constant weight and with $1/E$, one bin split in two, a bin half outside the mesh, one wholly outside, and a relative covariance over a zero: equal to the values by hand to $10^{-7}$ or better (`kika/processing/tests/test_multigroup.py`).
- **Against FUDGE 6.14.0.** 200 random covariances of 3 to 60 bins taken to other random meshes with the constant weight. The largest difference, over the largest element of each matrix, is $2.0\times10^{-16}$. On 40 of them in exact fractions, both are within $2.1\times10^{-16}$ (measured 2026-12-31).
- **A fixed case.** A covariance on 4 bins taken to 8 with a constant weight: the rows of the operator add up to 1 to $10^{-12}$, and the result is symmetric to $10^{-12}$ and equal to a stored one to $10^{-9}$
  (`kika/processing/tests/test_numeric_goldens.py::test_multigroup_collapse_golden`). The last part detects a change and does not say that the numbers are right.

## Diagnostics

None. The rows of the operator add up to 1 for the bins inside the first mesh, and to less for the others.

## Implementation

- `kika.processing.multigroup`: everything on this page. The shares are those of `kika.algebra.overlap_fractions`, taken over the integral of the weight. `kika.sampling.mf33_sampling` uses it, and through it `kika.sampling.mf31_sampling`.

No part is taken from another program.

## References

- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: ERRORR.
- C. Mattoon, B. Beck and G. Gert, "Managing and processing nuclear data libraries with FUDGE", *EPJ Web of
  Conferences* 284, 14010 (2023), doi:10.1051/epjconf/202328414010.
