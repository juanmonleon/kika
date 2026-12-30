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

**1. The operator.** For every pair of bins, the integral of $w$ over the part they share is the difference of its antiderivative at the two ends, divided by that over $g$. A bin whose integral is below $10^{-15}$ gets a row of zeros. `WeightingFunction` has the constant weight, which is
the default, $1/E$, a Maxwellian flux $E\,e^{-E/kT}$ with $kT = 0.0253$ eV, and $\sqrt{E}\,e^{-E/\theta}$ with $\theta = 1.29\times10^{6}$ eV.

**2. The matrix** is {eq}`eq-multigroup-collapse-rebin`. If every bin $g$ is inside one bin $h$, each row of $M$ has a single 1 and $C$ is copied to the finer bins.

**3. Relative and absolute.** With the values $x$ of the rows and $x'$ of the columns, `relative_to_absolute` is $C = \operatorname{diag}(x)\,R\,\operatorname{diag}(x')$ and `absolute_to_relative` its inverse, with `nan` in every row or column whose value is at most $10^{-15}$ in
magnitude.

## Conventions and choices

- **The quantity is constant in a bin.** A matrix on bins says nothing about what happens inside them. Where the cross-section is known, {doc}`covariance-assembly` and {doc}`legendre-covariance` use it.
- **Relative stays relative, and absolute stays absolute.** The operator takes the matrix as it is. The covariance of relative deviations over joined bins is that of the average only if the quantity is the same in all of them.
- **Outside the first mesh the result is zero.** A bin $g$ that reaches beyond it counts the missing part as having no covariance. A caller that has to tell zero from not known marks those bins, as the sampler of MF 33 does.

## Limits and failure modes

- No input is checked: the meshes have to increase, and the antiderivative has to be that of the weight.
- A bin partly outside the first mesh has a variance that is too small, since the part outside counts as zero.

## Validation

- **A fixed case.** A covariance on 4 bins taken to 8 with a constant weight: the rows of the operator add up to 1 to $10^{-12}$, and the result is symmetric to $10^{-12}$ and equal to a stored one to $10^{-9}$
  (`kika/processing/tests/test_numeric_goldens.py::test_multigroup_collapse_golden`). The last part detects a change and does not say that the numbers are right.

## Diagnostics

None. The rows of the operator add up to 1 for the bins inside the first mesh, and to less for the others.

## Implementation

- `kika.processing.multigroup`: everything on this page. `kika.sampling.mf33_sampling` uses it, and through it `kika.sampling.mf31_sampling`.

No part is taken from another program.
