# Averaging the covariances of the Legendre coefficients

```{admonition} At a glance
:class: note
**Computes:** the covariance matrix of the group averages of the Legendre coefficients of an angular distribution, in the laboratory or in the centre of mass. Without groups, the matrix on the energies of the evaluation, in the frame of the file.

**Applies to:** MF 34 of ENDF-6 and the same sections of a GNDS (Generalized Nuclear Database Structure, Mattoon et al. 2025) file, with the distributions of MF 4 or MF 6, the cross-sections at the temperature asked for, and the covariances of
those cross-sections in MF 33 and MF 32.

**Entry points:** {py:meth}`kika.endf.EndfProcessing.angular_covariance`, whose result has `groups` and `intervals`.

**Status:** experimental — not yet in a release (after 0.6.0).
```

## Background

The angular distribution of a reaction with two products is a series in the cosine $\mu$ of the emitted particle,

$$
f(\mu, E) = \sum_{\ell \ge 0} \frac{2\ell+1}{2}\,a_\ell(E)\,P_\ell(\mu), \qquad a_0 = 1,
$$ (eq-legendre-covariance-series)

in the laboratory or in the centre of mass. File 34 of an ENDF (Evaluated Nuclear Data File) evaluation gives, for pairs of orders, the covariance of $a_\ell(E)$ and $a_{\ell'}(E')$ on intervals
of incident energy (ENDF-6 Ch. 34). The numbers are written with the laws of File 33, relative or absolute ({doc}`covariance-assembly`). It says in which of the two frames
the coefficients are, or that it is the frame of the distribution. An order $\ell = 0$ stands for the cross-section, so the file may also give a covariance between $\sigma$ and a coefficient.

A calculation with groups uses the average of $a_\ell$ over the scattered particles, and often wants it in the laboratory when the file is in the centre of mass. This page gives the covariance of that average.

## What it computes

For groups bounded by $E_0 < E_1 < \dots < E_G$ (eV), a flux $\phi(E)$ and the cross-section $\sigma(E)$ of the reaction, the covariance of

$$
\bar a_{\ell,g} = \frac{1}{R_g}\int_g \phi\,\sigma\,a_\ell\,dE, \qquad R_g = \int_g \phi\,\sigma\,dE,
$$ (eq-legendre-covariance-average)

between groups, orders and reactions, as an absolute matrix (`covariance`) and divided by the product of the averages (`relative_covariance`). Two parts can be asked for apart: `"own"`, the
uncertainty of the coefficient, and `"weight"`, that of the cross-section that weighs it. The whole is their sum, plus the covariance between the two where the file states one between $\sigma$ and a coefficient. The covariance of $\bar a_{\ell,g}$ with the averages of the cross-sections is also given.

The averages can be in the frame of File 34, which is the default, or in the other one (`frame="lab"` or `frame="centerOfMass"`). Without groups, `intervals` gives the matrix on the energies of the evaluation, in the frame of File 34, with a constant flux and no
cross-section, and then the numbers of the file come back. Every group says whether the evaluation gives it, and what is not given is `nan`, never zero.

## Method

**1. What is stated.** File 34 is read as {doc}`covariance-assembly` reads File 33: every matrix with its two lists of energies, kept apart from the others. Files 33 and 32 of the same evaluation are read too. The coefficients come from the
angular distribution, by the interpolation law of the file between its energies. A tabulated distribution is projected on $P_\ell$ ({doc}`../processing/group-averaging`, step 6).

**2. The deviation of an average.** To first order in the deviations of the coefficient and of the cross-section,

$$
\delta\bar a_{\ell,g} = \underbrace{\frac{1}{R_g}\int_g \phi\,\sigma\,\delta a_\ell\,dE}_\text{own}
 \;+\; \underbrace{\frac{1}{R_g}\int_g \phi\,(a_\ell - \bar a_{\ell,g})\,\delta\sigma\,dE}_\text{weight}.
$$ (eq-legendre-covariance-deviation)

The second part is zero where the coefficient or $\delta\sigma/\sigma$ does not change inside the group. It grows where a resonance changes both.

**3. The matrix.** Between the edges of the groups and the energies of every matrix, each number of the file is constant. A relative matrix $F$ between $a_\ell$ (intervals $i$) and $a_{\ell'}$ (intervals $j$) adds to the covariance of the averages

$$
C_{gg'} \mathrel{+}= \sum_{ij} G_{gi}\,F_{ij}\,G'_{g'j}, \qquad G_{gi} = \frac{1}{R_g}\int_{g \cap i} \phi\,\sigma\,a_\ell\,dE,
$$ (eq-legendre-covariance-matrix)

and $G'$ is $G$ for the second quantity. For an absolute matrix the integral of $G$ is that of $\phi\,\sigma$ alone. The matrices of $\sigma$ enter in the same way, with $\phi\,(a_\ell - \bar a_{\ell,g})\,\sigma$ in the place of $\phi\,\sigma\,a_\ell$.
A matrix between $\sigma$ and a coefficient has one factor of each kind. It gives the covariance between the two parts of {eq}`eq-legendre-covariance-deviation`, which only the whole has.

**4. The resonance parameters.** File 32 moves $\sigma$ through the parameters $p$ of the resonances. Its contribution to the second part is $S\,M S^\top$, with $M$ the covariance of the parameters and

$$
S_{gp} = \frac{1}{R_g}\int_g \phi\,(a_\ell - \bar a_{\ell,g})\,\frac{\partial\sigma}{\partial p}\,dE,
$$ (eq-legendre-covariance-parameters)

calculated as {doc}`resonance-parameter-covariance` calculates the derivatives of an average cross-section, with the coefficient as a further factor of the weight.

**5. The other frame.** The coefficients of one frame are linear in those of the other,

$$
a'_m(E) = \sum_\ell T_{m\ell}(E)\,a_\ell(E),
$$ (eq-legendre-covariance-frames)

with factors that depend on the energy. With $\mu_L(\mu_C, E)$ the relation between the cosines of a reaction with two products
({eq}`eq-group-averaging-lab`, relativistic), they are, to the laboratory and to the centre of mass,

$$
T^{C \to L}_{m\ell} = \frac{2\ell+1}{2}\int_{-1}^{1} P_m(\mu_L)\,P_\ell(\mu_C)\,d\mu_C,
\qquad
T^{L \to C}_{m\ell} = \frac{2\ell+1}{2}\int_{-1}^{1} P_m(\mu_C)\,P_\ell(\mu_L)\,\frac{d\mu_L}{d\mu_C}\,d\mu_C .
$$ (eq-legendre-covariance-factors)

The deviation of $a'_m$ is that of the orders with a covariance of their own, $\delta a'_m = \sum_{\ell\,\text{given}} T_{m\ell}\,\delta a_\ell$. So its first part takes from every pair of given orders, with $T_{m\ell}(E)$ inside the integral of
{eq}`eq-legendre-covariance-matrix`. In the second part, $a'_m$ and its average take the place of $a_\ell$ and $\bar a_{\ell,g}$.

The integrals over the cosine are Gauss-Legendre quadratures. Those over the energy are the ones of the group averages in the laboratory ({doc}`../processing/group-averaging`, step 7). The factors are
evaluated at every energy of the quadrature, since between two energies of the file they are not linear.

**6. What is given.** The state of a group is that of {doc}`covariance-assembly`, step 7, for each part. The first part needs a covariance of the order over the whole group, and the second one of the cross-section. Where the file has no covariance of the cross-section, the whole (`covariance`) is
not given and the first part (`covariance(part="own")`) is. In the other frame an order is given if the file has a matrix of that order with itself. What the average owes to orders without one is measured by `missing`, the
share $\sum_{\ell\,\text{not given}}|t_\ell| / \sum_\ell |t_\ell|$ with $t_\ell = \int_g \phi\,\sigma\,T_{m\ell}\,a_\ell\,dE$ and $\ell$ from 1 to 40.

Between two quantities, the covariance has a term for each pair of what moves them: the coefficient or the cross-section that weighs it on one side, and the same on the other. The evaluation often gives some
and not all. Between $\bar a_1$ of the elastic scattering and $\bar\sigma$ of the capture, for example, it may give the covariance of the two cross-sections and say nothing of the coefficient with the capture. The terms that are given are added, `pair_state`
marks the result as `PARTIAL` and `not_given_between` lists the others. If no term is given the value is `nan`. Inside one variance, and between two orders that the file relates, the coefficient and its cross-section are
independent unless the file says otherwise.

**7. Checks.** The ones of {doc}`covariance-assembly`, step 8. They allow the same error: $10^{-8}$ of the sum of the contributions to an entry without signs. The derivatives of step 4 have the tolerances of their page. A comparison that fails
stops the calculation, and no matrix is given.

{numref}`fig-legendre-covariance` shows a nuclide with resonances.

```{figure} ../../../_static/methods/legendre_covariance.*
:name: fig-legendre-covariance

The coefficient $a_1$ of the elastic scattering of Fe-56 (JENDL-5, 293.6 K, 175 groups, flux $1/E$). Above, the values of File 4 and two averages. Below, the standard deviation of the average over the reaction
rate in both frames. Look at the groups near 300 keV: the coefficient changes sign inside them, and the two averages differ by more than the standard deviation.
```

From 302 to 334 keV the average over the reaction rate is 0.010 and that over the flux alone is 0.057, with a standard deviation of 0.0016. In a nuclide this heavy the change of frame moves the average by about $2/(3A) = 0.012$ and hardly
touches the standard deviation. In a light one the standard deviation of $a_1$ hardly changes either (0.24 % for O-16 of ENDF/B-VIII.1), but the average does, and with it the relative standard deviation: in the median of 175 groups the average in the laboratory is
1.7 times that in the centre of mass, and the relative standard deviation goes from 8.1 % to 3.3 % (flux $1/E$, 293.6 K, measured 2026-12-29).

## Conventions and choices

Two codes process File 34 by themselves and were compared with kika in their sources: the ERRORR module of NJOY (2016.78, MacFarlane et al. 2017) and FUDGE 6.14.0 (Mattoon et al. 2023), the reference code of the GNDS format. FRENDY (2024-10-30) reads and writes
the file without taking it to groups, SANDY 1.2.0 calls ERRORR, and OpenMC 0.16.0 does not read it.

| Point | kika | ERRORR | FUDGE |
|---|---|---|---|
| Reactions and orders | all that the file has | elastic scattering, order 1 | every order of a reaction with itself |
| A number of the file | the same at every energy of its interval | the same | the same |
| Weight of the average | $\phi\,\sigma$ | $\phi\,\sigma$ between intervals of the common mesh, $\phi$ inside each | the width |
| Average of the coefficient | over the reaction rate, with its sign | over the flux; a negative one counts as zero | not used |
| Uncertainty of $\sigma$ | the second part of {eq}`eq-legendre-covariance-deviation` | left out | left out |
| Change of frame | at every energy, from every order that has a covariance | order 1 to the laboratory, with one factor | none |
| File 34 in the laboratory with File 4 in the centre of mass | the number multiplies the coefficient of the laboratory | the frame of File 34 is not used: the number multiplies the average that ERRORR has, that of the centre of mass with the factor or that of the laboratory from GROUPR | the frame is kept with the matrix |
| Energies outside the matrix | not given | zero | zero |
| A matrix that is not positive semi-definite | as the file gives it, with a note on all the orders together | as the file gives it, with no message | as the file gives it, with a warning for the matrix of an order with itself |
| A variance that no distribution can have | marked as not recommended | not looked at | a warning if the variance is negative, or above one limit for every relative uncertainty |

The reasons, and the size of the differences that were measured, follow.

- **The weight is the reaction rate.** The coefficients describe the particles that scatter, so an average over them counts $\phi\,\sigma$. An average over the flux alone gives the same importance to the bottom of a resonance as to its peak. ERRORR averages a coefficient over the flux inside each interval between the energies of the file and of the groups, and joins the intervals with the reaction rate. The two agree where $\sigma$ or $a_\ell$ does not change
  inside those intervals.
- **The uncertainty of the cross-section is part of that of the average.** The average {eq}`eq-legendre-covariance-average` depends on $\sigma$, and {eq}`eq-legendre-covariance-deviation` is its first-order deviation. ERRORR gives the first part alone. FUDGE averages the relative matrix by
  width and forms no average of the coefficient.
  For O-16 of ENDF/B-VIII.1 the second part raises the standard deviation of $\bar a_1$ by up to 4.2 % in the 175 groups of VITAMIN-J and 7.5 % in 15 groups made of every eleventh limit of it (flux $1/E$, 293.6 K, measured 2026-12-29). Where the relative covariance of $\sigma$ is the same over a group it does nothing.
- **The two parts have names, and the first can be used alone.** In ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 every reaction with a File 34 has a File 33 (742, counted 2026-12-29), but not always up to the same energy. Where the second is missing, the first part is still what the file says of the coefficient with a fixed weight.
- **The covariance changes frame with the coefficients, at every energy.** Keeping the relative numbers of the centre of mass for the coefficients of the laboratory is simpler, but it overlooks that part of the laboratory's $a_1$, about
  $2\gamma/3$ (with $\gamma$ the ratio of speeds, $1/A$ for elastic scattering), comes from the change of frame alone and has no uncertainty. Against {eq}`eq-legendre-covariance-factors`, it multiplies the standard deviation of $\bar a_1$ of O-16 by 1.7 in the median group. In one group of every ten the factor is below 0.25 or above
  $7\times10^{4}$, the highest where the coefficient of the centre of mass is near zero (first part, 175 groups, measured 2026-12-29). ERRORR gives the order 1 of elastic scattering in the laboratory: it multiplies the $a_1$ of the centre of mass by one element of the matrix
  that changes the frame, the same at every energy, without the term of the change of frame alone and without the other orders, which its average of the cosine does have.
- **An order without a covariance is not given in either frame, and the orders that are given count alone.** The file says nothing of the others. A coefficient of the laboratory takes from
  every order of the centre of mass, so if all of them were needed it could never be given. `missing` says how much of the average comes from them.
- **A number stated in the laboratory applies to the coefficient of the laboratory.** Some evaluations give File 4 in the centre of mass and File 34 in the laboratory (Mn-55, the tungsten isotopes and U-238 of ENDF/B-VIII.1 among them). The relative number then
  multiplies the coefficient after the change of frame.
- **Below the energy where two cosines of the centre of mass share one of the laboratory**, a covariance stated in the laboratory is not given in the centre of mass. This is the case just above the threshold of a level.
- **The absolute matrix is the main result.** A coefficient changes sign, and a relative deviation has no bound where the average goes through zero. The relative matrix is divided by the average of each group with no floor, so it is not finite where the average is zero.
- **The matrix is delivered as the evaluation gives it.** A matrix that is not positive semi-definite is not corrected. {doc}`conditioning-and-psd` describes the repairs that a calculation may choose.
- **A variance has a limit.** Whatever the distribution, $a_\ell$ is a mean of $P_\ell(\mu)$, so it is between the lowest value $m_\ell$ of $P_\ell$ and 1. A quantity that cannot leave that interval, with mean $a_\ell$, has a variance of at most $(1-a_\ell)(a_\ell - m_\ell)$, reached when it takes only the two extremes.
  A matrix that passes it by more than 1 % on the energies of the evaluation is marked as not recommended. O-16 of ENDF/B-VIII.1, the example of this section, is one: four of its variances are too large, by up to 13 times in the standard deviation. It is used here because
  its coefficient, its cross-section and its change of frame all count.

## Limits and failure modes

Not given, with the reason in `notes`:

- a section whose distribution has no Legendre coefficients here (an energy-angle distribution, or a reaction without one), and one whose blocks are in more than one frame;
- a section with File 34 in the centre of mass and the distribution in the laboratory;
- an absolute covariance between a coefficient and the cross-section, and covariances with another material ({doc}`nuclide-covariance` gives those of its cross-sections);
- the energies from the first where the distribution of the file is all zeros;
- the laws that {doc}`covariance-assembly` does not read, for the pair of orders that has them;
- the total, in a group where the evaluation gives no covariance of $\sigma$. The first part is given.

Refused:

- a pair (MT, order) without a covariance (`KeyError`);
- a frame in which some reaction of the result cannot be given (`ValueError`). A distribution in the laboratory is only given there, and one such reaction is enough to refuse the whole request;
- the group structures and fluxes that {doc}`covariance-assembly` refuses;
- a check that fails (`ArithmeticError`, or `ProcessingOutputError` for the derivatives of the resonance parameters).

Limits:

- A block of File 34 between two orders zero is not read, since it is the covariance of the cross-section, which File 33 gives.
- In the other frame, step 4 takes the coefficient as linear between energies chosen to make that true to $10^{-8}$.
- The average is linear in the deviations. The product of the two is left out.
- The change of frame is that of two products. The kinematics has no uncertainty.
- `missing` is a share of the average. It is no bound of the covariance that is left out.
- The coefficients of the laboratory above the highest order with a covariance are not given, though they have an uncertainty.

## Validation

- **Against changed tables.** The File 33 and File 34 part of an average, in both frames, for elastic scattering and a level, against finite differences of the group averages of tables with one interval changed at a time: every entry within $2\times10^{-7}$ of the largest
  (`kika/processing/covariances/tests/test_angular.py::test_both_parts_are_what_the_averages_do_when_the_tables_move`).
- **From the laboratory to the centre of mass**, against a calculation that forms the density in the laboratory and integrates it: $10^{-6}$ (`::test_from_the_laboratory_to_the_centre_of_mass`).
- **The resonance parameters**, against averages with the cross-section moved by the derivative of each of the three parameters that count most: $2\times10^{-5}$
  (`kika/endf/tests/test_angular_covariance.py::test_the_resonance_parameters_move_the_average_through_the_cross_section`).
- **The numbers of the file come back** on the energies of the evaluation, to $10^{-9}$, for U-238 (laboratory) and Ne-20 (centre of mass) (`::test_what_file_34_says_comes_back`).
- **What is left out is counted, and a missing order is not given** (`test_angular.py::test_what_is_left_out_is_counted_and_an_order_without_its_own_is_not_given`), and neither is the region with two cosines
  (`::test_where_two_cosines_share_one_of_the_laboratory_nothing_is_given_in_the_centre_of_mass`).
- **Against ERRORR** of NJOY 2016.78 (a local gfortran build, measured 2026-12-29), for elastic scattering and the order 1, the only one that ERRORR gives. The 727 tapes of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 with a File 34 for it were taken to the 175 groups of VITAMIN-J with a flux $1/E$ at 293.6 K.
  ERRORR started from cross-sections of kika, thinned to $10^{-3}$. It takes no tolerance as input.
  - *What is compared.* ERRORR has only the first part of {eq}`eq-legendre-covariance-deviation`, so kika's was taken alone. Where ERRORR goes to the laboratory with its factor, its matrix was divided by the square of that factor. In four tapes ERRORR needs group averages, which another NJOY module, GROUPR, prepares, and in two of them kika's relative
    covariance was multiplied by the averages in the laboratory, as ERRORR does. The metric is the largest difference over the entries of a matrix, divided by the two standard deviations of kika. Groups with a variance under $10^{-7}$ do not count. In six tapes the limit was lowered. At $10^{-16}$ the largest difference changes in Ni-60 of JENDL-5, from 0.05 to 0.13, and at $10^{-19}$ also in Pb-208 of JEFF-4.0, from 0.03 to 1.1, in the group from $10^{-5}$ eV.
  - *The results of the two codes.* Of 703 tapes, 119 agree to $10^{-3}$, 362 to $10^{-2}$ and 462 to $5\times10^{-2}$. In 72 it reaches one standard deviation, 8 of them pass it, and the largest difference is 34 (Fe-56 of JENDL-5). The standard deviations agree to 0.31 % or better in every group compared of half of the tapes. In 108 tapes some group differs by more than 5 %, and
    the standard deviation of ERRORR goes from 0.18 to 6.0 times that of kika, both in Fe-56 of JENDL-5.
  - *The choices of ERRORR.* The sum was made again in a script with them: the coefficient averaged over the flux alone between two energies of the union of both meshes, the negative averages taken as zero and, after GROUPR, the cross-section and the flux constant inside a group. The averages are those of kika. It gives the matrices of ERRORR to $10^{-3}$ in 681 tapes, to $10^{-2}$ in 702, and to
    $2.2\times10^{-2}$ in Fe-56 of JENDL-5, in units of its own standard deviations. The test with changed tables, at the top of this list, supports kika's average.
  - *Not compared.* In 24 tapes, all of isomers of JEFF-4.0, every coefficient of odd order is zero in the evaluation, so both codes give a null matrix for the order 1. In 13 tapes ERRORR has a value in a group that the covariance of the file covers only in part, which kika says is not given.
- **Against FUDGE** 6.14.0 (measured 2026-12-29). The `group` method of its covariance matrices averages the relative numbers by width, without the coefficient, so its groups are another quantity. That same average was made of the matrices that kika reads. The largest difference, over the largest entry of the matrix,
  is below $10^{-12}$ in the 12 738 matrices of 727 tapes. The 8 that have the order 0 were not compared (ENDF/B-VIII.1, U-235 and U-238). Their largest entry in groups is $3.5\times10^{-18}$.
- **Time** (CPU seconds on one thread of an Intel i9-11900K, the least of 3 alternated runs of each code, measured 2026-12-31). The codes start from the same tape and, for groups, the same cross-sections at 293.6 K. Making those is not counted, and neither is starting Python and importing kika or FUDGE. NJOY is the build above.
  Its time is that of MODER, ERRORR and, in the three tapes that need it, GROUPR. The ten tapes were chosen to cover the frames and the numbers of orders of the three libraries, so their total does not stand for a library.

  | The same work | kika | The other code | kika is faster in |
  |---|---|---|---|
  | One matrix, as ERRORR calculates it: elastic scattering, order 1, the first part alone, 175 groups, in the frame of the file (before the factor of ERRORR) | 9.8 s | ERRORR 13 s | 6 of 10 |
  | That matrix in the laboratory, as ERRORR writes it | 25 s | ERRORR, the same 13 s | 1 of 10 |
  | Every matrix of Files 34 and 35 in the tape, on the energies of the evaluation | 3.0 s | FUDGE 15 s | 10 of 10 |

  In the first row, O-16 of ENDF/B-VIII.1 makes the difference (1.8 s against 5.3 s), and the other nine take 8.0 s in kika and 8.1 s in ERRORR. In the second, ERRORR multiplies by one factor, and kika takes every order of the file to the laboratory at every energy. The groups of FUDGE are another quantity, so their time was not
  compared. Both codes read a tape cut to Files 1 to 5, 34 and 35, and nearly all of the time of FUDGE is reading it into its model.

  What a whole request takes in kika has no counterpart in the other codes: every pair of orders of each reaction, with both parts of {eq}`eq-legendre-covariance-deviation`, on 175 groups in the frame of the file (the least of 1 or 2 runs). The cross-sections, from 3.6 s in Ne-20 to 130 s in U-235, come before and are not in the table.

  | Tape | Coefficients (a reaction and an order) | Reading the evaluation and its Files 32, 33 and 34 | Matrices, first part alone | After those, with both parts |
  |---|---|---|---|---|
  | O-16 of ENDF/B-VIII.1 | 1 | 5.0 s | 0.92 s | 0.66 s |
  | Al-27 of JEFF-4.0 | 6 | 0.69 s | 0.66 s | 0.53 s |
  | U-235 of ENDF/B-VIII.1 | 2 | 3.9 s | 2.2 s | 1.4 s |
  | Ne-20 of ENDF/B-VIII.1 | 6 | 0.55 s | 0.31 s | 8.7 s |
  | Pb-208 of JEFF-4.0 | 23 | 1.0 s | 4.3 s | 21 s |
  | W-182 of JEFF-4.0 | 2 | 3.7 s | 1.8 s | 50 s |
  | Pt-192 of JEFF-4.0 | 6 | 6.1 s | 3.8 s | 710 s |

  Reading includes decoding the whole evaluation. In Ne-20, W-182 and Pt-192 the expensive part is the second, because the cross-section is differentiated with respect to every resonance parameter of File 32 ({doc}`resonance-parameter-covariance`). In Pt-192 there are 5475 of them. In Pb-208 it is the 276 pairs of orders.

## Diagnostics

- `state` and `coverage` of an order: whether each group is given, whole or for each part, and the share of it that is.
- `missing` of an order: see step 6. Zero in the frame of the file.
- `notes` of an order, in words: those of {doc}`covariance-assembly`; variances that no distribution can have; negative eigenvalues of the matrix of all the orders of the reaction together; and the largest `missing`.
- `impossible_variances` and `largest_correlation` of the source: the numbers behind the first ones, on the energies of the evaluation.
- `recommended`: false for an order with such a variance, a negative one or a correlation above 1.01 in absolute value, or whose cross-section has a wrong matrix in File 32.
- `checks`: the largest discrepancy that each comparison found, over what it allows. Never above 1.

## Implementation

- `kika.processing.covariances.angular`: steps 2, 3, 5 and 6, on the matrix of {doc}`covariance-assembly` and with no knowledge of a file format. `AngularTables` holds the coefficients and the factors of the change of frame.
- `kika.endf.angular_covariance`: step 1 for a tape and for a GNDS file, the notes and the limits of a variance. Step 4 is in `kika.endf.cross_section_covariance`, with the derivatives of `kika.endf.resonance_covariance`. `to_multigroup` hands the result to the plots and to `kika.UQ`.
- `kika.processing.groups.angular`: the averages and the kinematics.
- `kika.algebra`: the integrals (`Measure`, `smooth_integrals`) and the projections on Legendre polynomials (`legendre_projection`).

No part is taken from another program.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: Ch. 4, Ch. 33 and Ch. 34.
- C. Mattoon, G. Gert, A. Holcomb, D. Brown, D. Wiarda, C. Chapman, W. Haeck and
  M. Staley, *GNDS-2.1 Specifications*, OECD Nuclear Energy Agency (2025): Ch. 25.
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: ERRORR.
- C. Mattoon, B. Beck and G. Gert, "Managing and processing nuclear data libraries with FUDGE", *EPJ Web of
  Conferences* 284, 14010 (2023), doi:10.1051/epjconf/202328414010.
