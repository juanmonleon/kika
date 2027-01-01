# Joining the covariances of a nuclide

```{admonition} At a glance
:class: note
**Computes:** the covariance matrix of the group averages of every quantity of a nuclide that has a covariance: cross-sections, neutrons per fission, productions of nuclides, Legendre coefficients and the fission spectrum, with the covariances between any two of them.

**Applies to:** MF 31 to MF 35 and MF 40 of ENDF-6, and the same sections of a GNDS (Generalized Nuclear Database Structure, Mattoon et al. 2025) file, with the cross-sections at the temperature asked for.

**Entry points:** {py:meth}`kika.endf.EndfProcessing.nuclide_covariance`, whose result has `groups`, `intervals` and {py:meth}`~kika.endf.nuclide_covariance.NuclideCovariance.with_material`, for the covariances with another nuclide.

**Status:** experimental — not yet in a release (after 0.6.0).
```

## Background

An evaluation in the format ENDF (Evaluated Nuclear Data File) gives its covariances in several Files: 31 for the neutrons per fission, 32 for the resonance parameters, 33 for the cross-sections, 34 for the Legendre coefficients, 35 for the energy
spectra and 40 for the production of nuclides (ENDF-6 Ch. 31 to 35 and 40). The pages of this chapter describe what each one gives. A calculation that depends on several of these quantities needs them together, and the covariances between
quantities of different Files too.

Few of those are written in a file. Of the 960 tapes with covariances in ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, none gives one between the neutrons per fission and a cross-section or between the coefficients of two reactions, and two give
one between a cross-section and a coefficient (U-235 and U-238 of ENDF/B-VIII.1; counted 2026-12-31). Others follow from the averages themselves. The average of $\bar\nu$, of a coefficient or of a spectrum is weighted by a reaction rate, so a deviation of that cross-section moves it. It is then related to every quantity that is related to that cross-section.

## What it computes

For the groups $g$ of a structure and a flux $\phi(E)$, a vector $\bar q$ with the averages of every quantity that has a covariance, and the matrix

$$
C_{ab} = \operatorname{cov}(\bar q_a, \bar q_b),
$$ (eq-nuclide-covariance-matrix)

absolute (`covariance`, `matrix()`) or divided by the two averages. Each quantity has a name and a value per group:

- an MT number, for a cross-section or for $\bar\nu$ (452, 455 or 456), in b or in neutrons per fission;
- a label such as `"MT102 Ag110_e1"`, for the production of a nuclide (File 40), in b;
- `(MT, order)`, for a Legendre coefficient;
- `(18, "spectrum", g)`, for the probabilities $\bar Y_{g,j}$ that a neutron made at once by a fission of the incident group $g$ leaves in the outgoing group $j$.

With every entry comes its state (`pair_state`): given, given in part, or not given. A value that is not given is `nan`, and one given in part is the sum of what is known. A page in HTML (`report_document()`) says which Files each block comes from and what the evaluation does not give.
Without groups, `intervals` gives the covariance of cross-sections, $\bar\nu$, productions and coefficients on the energies of the file, as their pages describe. It has no spectrum.

With the covariances of a second nuclide, `with_material` gives those between the two: a row for each average of the first and a column for each one of the second, absolute or relative, with the same states.

## Method

**1. What moves the averages.** Every average is taken to first order in the deviations of what the evaluation gives with a covariance. A cross-section or a production moves with itself. The others have a second part, through the rate that is their weight:

| Average | Moves with | Equation |
|---|---|---|
| $\bar\nu$ | the neutrons per fission and $\sigma_f$ | {eq}`eq-covariance-assembly-nubar` |
| $\bar a_\ell$ | the coefficient and the cross-section of its reaction | {eq}`eq-legendre-covariance-deviation` |
| $\bar Y$ | the spectrum, $\sigma_f$ and the neutrons per fission | {eq}`eq-nuclide-covariance-spectrum` |

A covariance between two averages has one term for each pair of what moves them, and each term is a sum over the matrices of the file between those two
({eq}`eq-covariance-assembly-matrix`). The resonance parameters of File 32 move every average that has a cross-section in it, and add $S_a M S_b^\top$ with $M$ their covariance and $S$ the derivatives of each average ({doc}`resonance-parameter-covariance`).

**2. The spectrum.** The probability of the outgoing group $j$ at the incident energy $E$ is $Y_j(E) = \int_j \chi(E \to E')\,dE'$, and its average over the incident group $g$ is that of the neutrons,

$$
\bar Y_{g,j} = \frac{1}{N_g}\int_g \phi\,\bar\nu\,\sigma_f\,Y_j\,dE, \qquad N_g = \int_g \phi\,\bar\nu\,\sigma_f\,dE .
$$ (eq-nuclide-covariance-average)

Here $\bar\nu$ is the prompt one (MT 456), or the total if the evaluation has no other. To first order,

$$
\delta\bar Y_{g,j} = \underbrace{\frac{1}{N_g}\int_g \phi\,\bar\nu\,\sigma_f\,\delta Y_j\,dE}_\text{own}
 + \underbrace{\frac{1}{N_g}\int_g \phi\,\bar\nu\,(Y_j - \bar Y_{g,j})\,\delta\sigma_f\,dE}_\text{fission}
 + \underbrace{\frac{1}{N_g}\int_g \phi\,\sigma_f\,(Y_j - \bar Y_{g,j})\,\delta\bar\nu\,dE}_\text{neutrons} .
$$ (eq-nuclide-covariance-spectrum)

The first part is that of File 35 ({doc}`spectrum-covariance`). The other two are zero where the spectrum does not change inside the incident group. Each can be asked for by its name, and `"weight"` is the two together. If the outgoing groups hold the whole spectrum, each part adds up to zero over them.

**3. Few functions in the place of many groups.** The second and third parts need an integral per outgoing group, and with File 32 one more per resonance parameter. But the $Y_j(E)$ change all together, and are combinations of a few functions,

$$
Y_j(E) \simeq \sum_k s_k(E)\,u_{kj} .
$$ (eq-nuclide-covariance-shapes)

A table of the $Y_j$ is refined in energy, from the limits of the incident groups and the end of File 32. A step is accepted when $Y_j$ is within $10^{-6}$ (absolute) of its chord at a quarter, a half and three quarters of the step in $\ln E$, or when it is narrower than 1024 units of the last digit. A singular value decomposition of the table gives orthonormal rows $u_k$, and as many are kept as leave out at most $10^{-8}$ (absolute) of any probability. It is made first with the energies below the end of File 32 alone, so that the parameters
move as few functions as possible, and then with the rest. The integrals are made for each $s_k$, and $u$ takes them to the groups.

**4. Between two incident groups.** File 35 has one matrix for a range of incident energies. Two incident groups of the same range have the covariance of the range between them, and for two of different ranges the file says nothing of their own parts. An incident group over two ranges is not given ({doc}`spectrum-covariance`, step 4); `groups(incident=)` lets the incident groups follow the ranges. The other two parts are related through Files 31, 32 and 33 whatever the range.
The incident groups may be fewer than those of the cross-sections, each made of whole ones, and the outgoing groups may be others.

**5. What is given.** A group has a variance under the conditions of the page of its quantity. A spectrum also needs the covariances of $\sigma_f$ and of its $\bar\nu$ over the whole incident group. If one of them is missing, the whole is not given. The parts that are known are, and a note says that the other factor is held fixed. A set of parts is given as a sum only when all of them are known.

Between two averages,

- **given**: the evaluation relates every pair of what moves them, or a pair that it does not relate has a part with a variance of zero;
- **given in part**: it relates some pairs. The value is the sum of the terms that are known, and `not_given_between` lists the others. Between two cross-sections it is so where File 32 gives a part and File 33 says nothing;
- **not given**: it relates none, or one of the averages has no variance. The value is `nan`.

Some pairs are taken as independent when the file says nothing of them, and do not make a covariance partial: a coefficient, a spectrum or $\bar\nu$ with the rate that is its own weight. This holds inside one variance, between two orders that the file relates, between two incident groups of a spectrum and between two kinds of $\bar\nu$.

**6. A variance of zero.** If the evaluation gives a variance of zero to an average, its covariance with any other is zero, whether the file writes it or not. The page counts these averages.

A part of the weight is zero in two cases, found from the grids and not from the value. One is that the quantity is constant over the whole group. The other is that the group is inside one interval of a relative matrix of the rate, for a rate that is not a sum of others. All the rate then moves by one factor, which cancels in the average. The resonance parameters are not a factor, so only the first case takes away their part. Made as the difference of two integrals, those parts would be a rounding of about $10^{-16}$
of the average. That has no effect on a covariance, but the correlations divided by it would be large and have no meaning.

**7. Another nuclide.** An evaluation may also give, in File 33, a covariance between one of its reactions and one of another material (ENDF-6 §33.2, the field MAT1). With the matrices of both nuclides, `with_material` takes those blocks. They relate the quantities that they name and every average that moves with them: a sum that contains the reaction, and $\bar\nu$ or the spectrum where it is their weight. Let $F_{ik}$ be the relative covariance that the file gives
between the interval $i$ of a reaction of the first nuclide and the interval $k$ of one of the second. Then

$$
\operatorname{cov}(\bar q_a, \bar q_b) = \sum_{ik} G^{(1)}_{ai}\,F_{ik}\,G^{(2)}_{bk} ,
$$ (eq-nuclide-covariance-between)

summed over the blocks between the two, where $G_{ai}$ is the change of $\bar q_a$ for a relative deviation of one in that reaction over the interval $i$: what steps 1 and 2 integrate. Each nuclide makes its own $G$ with its cross-sections. The flux and the groups are the same for both.
The block may be in the tape of either nuclide. If both have it and the numbers differ by more than $10^{-5}$ in relative terms, the one used is that of the nuclide that `with_material` is asked of, and a note says by how much the other differs. What neither tape gives is taken as independent, and is zero.
That is not so of a block that a tape has and kika cannot read, for the reasons that {doc}`covariance-assembly` gives, or of an average whose variance its own evaluation does not give. There the covariance is not given (`nan`), for that reaction and for all that it moves.

**8. Checks.** Each block has the ones of the page of its quantity. In the second case of step 6, the sum that is taken as zero must be zero to $10^{-11}$ of its terms without signs. Between two nuclides, {eq}`eq-nuclide-covariance-between` is compared with the same sum made cell by cell on the union of all the energies, in up to 64 groups of each nuclide spread over the structure, and the numbers of the file with those of their averages over single intervals. Both agree to $10^{-11}$ of their terms without signs. A comparison that fails is an `ArithmeticError`, and no matrix is given.

{numref}`fig-nuclide-covariance` shows the matrix of a nuclide.

```{figure} ../../../_static/methods/nuclide_covariance.*
:name: fig-nuclide-covariance

Correlations of the averages of U-235 (ENDF/B-VIII.1, 293.6 K, 33 groups, flux $1/E$), the energy increasing to the right and downwards in each block. The spectrum is that of the incident group from 0.82 to 1.4 MeV, and its groups are those of the emitted neutron. Look at the hatched blocks: the evaluation relates something of what moves the two averages, and not all.
```

The cross-sections are fully related to one another. The prompt neutrons per fission are not related to them in the file. What those blocks have comes from $\sigma_f$, the weight of $\bar\nu$, and the correlations reach 0.0028. Between $\bar a_1$ of the elastic scattering and the fission they reach 0.49, in groups where
the coefficient has no uncertainty of its own in the file and its average moves with the elastic cross-section alone.

## Conventions and choices

No other code was found that makes this matrix. The ERRORR module of NJOY (2016.79, MacFarlane et al. 2017) makes one matrix for each File in a run, and FUDGE (6.14.0, Mattoon et al. 2023) takes each section of the file to groups by itself. Both were read in their sources.
FRENDY (2024-10-30, Tada et al. 2024) takes the group covariances that ERRORR wrote. In the blocks that these codes do make, the pages of each quantity say where kika agrees with them.

- **Each block is calculated when it is asked for**, from the matrices of the file and one set of integrals. The alternative is to keep the derivatives of every average with respect to every parameter. It was not needed: what is expensive is File 32, and it is not made twice. A calculation that needs two reactions pays for those two.
- **The weight of an average is part of its uncertainty**, in the three averages that have one. ERRORR and FUDGE leave it out. For the spectrum it depends on how wide the incident groups are. In 33 groups with as many incident ones, the part of $\sigma_f$ is at most 0.15 % of the standard deviation that File 35 gives in U-235 and 0.09 % in Pu-239, both of ENDF/B-VIII.1, and 32 % in Th-230 of JEFF-4.0. That of $\bar\nu$ is at most 0.09 % in U-235
  and 0.05 % in Pu-239 (flux $1/E$, measured 2026-12-31). With one incident group per range of File 35, it is 32 % in the last range of U-238 of ENDF/B-VIII.1 (33 outgoing groups, measured 2027-01-01). With incident groups that are each inside one interval of Files 31 and 33 both are zero.
- **A value known in part is given, and marked.** A `nan` would hide a covariance that the evaluation does state, and a number without a mark would pass for the whole. What is missing may be larger than what is given. A calculation has to look at `pair_state`.
- **What is not given is not zero.** ENDF-6 §33.3.2 says that the absence of a covariance does not mean that there is none.
- **Two nuclides are independent unless a tape says otherwise.** Inside a nuclide, what the file leaves out is not given. Between two it is taken as zero, and the result of `kika.UQ` says so. Two evaluations made apart are related only through data that they share, such as the standard of a ratio measurement, and the format has a place to state that. Were it not given instead, no result for a system with two nuclides would have a useful interval: only 11 of the 960 tapes say anything of another material. ERRORR gives the pairs of another material that it is asked for, and FUDGE keeps such a section with a link to the other evaluation that it does not follow. Neither says what holds for the rest.
- **Two tapes that disagree are not averaged.** The covariance of the capture of Au-197 with the fission of U-235 is in both tapes of ENDF/B-VIII.1, and they differ. It is the only such pair in the three libraries. The mean of the two would be a number that no evaluation gives. The uncertainty of the ratio of the two rates in a fission spectrum is 1.273 % with the tape of gold, 1.278 % with that of uranium and 1.307 % without either (measured 2027-01-01). ERRORR takes the block of the tape that it is given and does not look at the other.
- **The quantities that only move by their weight are in it too.** They receive little: between U-235 and U-238, a correlation of at most 0.03 for $\bar\nu$ and 0.0014 for the spectrum (JENDL-5, 33 groups, flux $1/E$, measured 2027-01-01). Leaving them out would need a limit, and a user would have to know it. ERRORR gives the reactions of the file with the pairs of the other material that are asked of it. It makes derived sums in another mode (`iread=1`), which takes no other material.
- **A covariance larger than the variances allow is given as it is**, with a note that counts the entries. The three libraries relate 35 pairs of reactions of two nuclides. On the energies of the files and above the resonances of both, where File 33 has all the variance, seven of them have correlations above 1: six in ENDF/B-VIII.1 and one in JEFF-4.0 (counted 2027-01-01). They reach 1.96 between the fissions of U-235 and U-238, and 2.24 between those of U-233 and Pu-240. In other pairs the variance is zero at energies where the covariance is not.
- **A sum that the evaluation does not state is not made.** An evaluation may have a covariance of the partial reactions and none of the inelastic or of the total one, without a statement that the covariance of the sum is theirs. It gives nothing between most of the parts, so a sum made here would take those covariances as zero. The page lists these sums with the parts that have a covariance and those that do not.
  The parts are in the matrix, and a response is propagated through them. Where the file does state the sum, it is made ({doc}`covariance-assembly`).
- **A variance of zero is taken as the file gives it**, and counted. The format has no mark to tell a quantity without uncertainty from one that was not evaluated. Who reads the page may know which it is.
- **The part of a weight is taken as zero by its cause, and not by its size.** A limit below which a variance counts as rounding would also cut real ones: in U-235 of ENDF/B-VIII.1 two averages have a relative deviation of $2\times10^{-9}$ and $8\times10^{-9}$ that comes from the file.
- **A bound that misses an end of the evaluation by rounding is that end.** Evaluations start at $10^{-5}$ eV and end at 20 MeV or above, and a structure converted from MeV or read in single precision may have
  a bound at $10^{-7}$ of it. Taken literally, the group holds energies without data, and nothing of it is given. A bound within $10^{-6}$ of an end, in relative terms, is taken as the end,
  and `rounded` and the page of the report say so. That is the difference that {doc}`../uq/sandwich` allows between two structures. The end of a covariance that stops before its cross-section does not have this margin.
- **One temperature.** Averages at two temperatures come from the same data, so they are not independent, and their covariance is not given. This matters for a response that depends on both, such as a Doppler coefficient.
- **The matrix is delivered as the evaluation gives it.** `joint_eigenvalues` gives the extreme eigenvalues of the correlations of all the quantities together, with zero where nothing is given. A negative one may come from a matrix of the file or from what it leaves out. Nothing is corrected. {doc}`conditioning-and-psd` describes the repairs that a calculation may choose.

## Limits and failure modes

Not given, and said in the page:

- in the matrix of one nuclide, the covariances with another material. The page lists them, and `with_material` gives them from the two runs. File 33 has 51 of these matrices in 11 of the 960 tapes;
- a covariance with another material in File 34 or File 40. ENDF-6 §34.1 has no provision for the first, though its record has the field MAT1. No tape of the three libraries has either (counted 2027-01-01);
- between two nuclides, a block that is not read and the pairs whose reaction has no variance, with a note for each;
- what the pages of each quantity leave out, with the same notes;
- the spectra of the delayed neutrons and those of other reactions, which have no covariance in the three libraries.

Refused:

- a quantity without a covariance (`KeyError`);
- `with_material` with the same nuclide (`ValueError`);
- incident groups that do not start and end at limits of the groups of the cross-sections, and a frame in which some reaction cannot be given (`ValueError`);
- a check that fails (`ArithmeticError`, or `ProcessingOutputError` for the derivatives of the resonance parameters).

Limits:

- The averages are linear in the deviations. The products of two of them, such as those of $\sigma_f$ and $\bar\nu$ in the spectrum, are left out.
- File 40 is not related to File 32. The productions come from File 10, which the resonance parameters do not move here.
- `matrix()` takes half the sum of each block and its transpose, which removes a rounding. The page leaves the spectra out of the eigenvalues when there are more than 6000 rows.
- Between two nuclides the temperatures may differ, and nothing checks that they are those of the system. A note says if the two evaluations name different libraries: a covariance is stated with an evaluation of the same library.
- The matrix has a row for each value, so its size grows with the incident groups of the spectrum. U-235 of ENDF/B-VIII.1 has 1617 rows in 33 groups, and would have 33 425 (about 9 GB) in 175 groups with as many incident ones. `incident` asks for fewer, and has no effect in an evaluation without spectra.
- The propagation of `kika.UQ` takes it as it is ({doc}`../uq/sandwich`), and the similarity of two systems only where every covariance that it needs is given whole. No format of another code has all the quantities together: `write_multigroup` writes the cross-sections and $\bar\nu$ in one file, and the average cosine, each spectrum and the productions in tapes of their own, without the parts of the weight.

## Validation

- **Every block is that of its own page.** In a case with Files 32, 33, 34 and 40, and in a small Fe-56 tape, the blocks of cross-sections, productions and coefficients are those of `cross_section_covariance`, `interval_covariance` and `angular_covariance` to $10^{-12}$
  (`kika/endf/tests/test_nuclide_covariance.py::test_every_block_is_that_of_its_view` and `::test_every_block_of_a_run_is_that_of_its_view`). Their comparisons with ERRORR, FUDGE and exact cases are on those pages.
- **The parts of the spectrum that come from the weight**, against a sum over cells of averages of the spectrum made apart, without the functions of {eq}`eq-nuclide-covariance-shapes`: $2\times10^{-5}$ of the largest entry, between every two incident groups, and $2\times10^{-4}$ for the covariance with the capture
  (`::test_the_weight_of_a_spectrum_against_its_cells`).
- **The resonance parameters in the spectrum**, against the covariance of the fission in 1500 narrow groups, each with its own spectrum: $2\times10^{-3}$ (`::test_the_resonances_move_a_spectrum_as_the_fissions_of_narrow_groups_do`).
- **The three parts** add up to the whole, and each adds up to nothing over the outgoing groups (`::test_a_spectrum_is_the_sum_of_its_three_parts_and_adds_up_to_nothing`).
- **The bounds at the ends**: a structure off by $6\times10^{-8}$ gives the matrix of the exact one, bit for bit, and one off by $10^{-5}$ keeps its group without data
  (`::test_a_bound_that_misses_an_end_of_the_evaluation_by_rounding_is_that_end`, `::test_every_output_says_which_bound_was_taken_as_the_end`).
- **The states**: a quantity whose $\bar\nu$ has no covariance, what is given in part and what is missing (`::test_what_moves_a_spectrum_and_is_not_given`, `::test_what_is_known_between_quantities_of_different_kinds`), and the `nan` of the matrix where the state says so (`::test_the_whole_matrix_and_its_state`).
- **Two nuclides**: two evaluations taken as one, whose matrix then has the blocks between them, give the same to $10^{-13}$ of the terms without signs
  (`kika/processing/covariances/tests/test_between.py::test_it_is_the_covariance_of_the_two_evaluations_taken_as_one`), and a wrong number stops the calculation (`::test_a_wrong_number_is_found`). The cross-section and the $\bar\nu$ of one with the capture of the other are those of a sum over cells to $10^{-9}$, and the spectrum to $2\times10^{-4}$
  (`kika/endf/tests/test_material_covariance.py::test_every_kind_of_quantity_against_its_cells`). The same file has the rules of step 7: two tapes that state the same pair (`::test_two_evaluations_that_state_the_same_pair`),
  what is not stated and what is not read (`::test_what_is_not_stated_and_what_is_not_read`) and what is larger than the variances (`::test_a_covariance_larger_than_the_variances_is_given_and_said`).
- **Two nuclides, against ERRORR** (NJOY 2016.79 with later corrections of ERRORR, a local build and not a release, which gives these blocks if the other material is asked for, `iread=2`), from the same tapes and the same cross-sections at 293.6 K, in 33 groups with a flux $1/E$: the capture of Au-197 with the fission of U-235, and the fission of U-235 with the fission and with the capture of U-238 (ENDF/B-VIII.1); the fission of U-235 with that of U-238 and with that of Pu-239 (JENDL-5).
  The relative covariances agree to $3.7\times10^{-5}$ of the sum of the absolute values of their terms, in every group (measured 2027-01-01). GROUPR was run on the 33 groups joined with every energy of the blocks, where what ERRORR takes as constant in a group is so.
  In the COVFIL tape that kika writes for Au-197, the capture with the fission of U-235 has the numbers of ERRORR, to $2.2\times10^{-5}$ in each. The tape of kika has four blocks more, with what the fission moves in U-235: the total cross-section and the three $\bar\nu$. ERRORR has none of these, because File 33 does not state them.
- **The zeros of step 6**: that of a null variance
  (`kika/endf/tests/test_interval_covariance.py::test_the_covariance_with_an_average_of_null_variance_is_zero_though_it_is_not_stated`), and those of the weight, with matrices of one and of several intervals
  (`kika/processing/covariances/tests/test_intervals.py::test_what_an_average_cannot_take_from_its_weight_is_exactly_zero`).
- **Evaluations drawn from the covariances.** The numbers that the evaluation gives are moved at random, and each moved evaluation goes through a calculation apart, which has neither the derivatives nor the shares that make the matrix: the cross-sections, $\bar\nu$, coefficients and spectra are changed on their own energies, the sums are made again, and with File 32 the resonances are reconstructed and broadened again, by the functions that kika always uses for that. With the numbers of the evaluation it gives the averages of kika.
  The deviation of a response over the draws is then compared with the one that the matrix gives. The responses are the reaction rates, their ratios, the means of $\bar\nu$, of the coefficients and of the spectrum, and 16 random combinations of all the averages. The fluxes are four: thermal, $1/E$, a fission spectrum, and from 5 to 20 MeV (33 groups, 293.6 K, measured 2027-01-01):

  | Evaluation | Files | Draws | Responses | (drawn − matrix − not linear) / its standard error: largest, root mean square | Error of the matrix, over the variance |
  |---|---|---|---|---|---|
  | Fe-56 of JEFF-4.0 | 33, 34 | 512 | 61 | 2.8, 0.93 | $7\times10^{-9}$ |
  | U-235 of ENDF/B-VIII.1 | 31, 33, 34, 35 | 512 | 137 | 3.2, 1.28 | $3\times10^{-6}$ |
  | Na-23 of ENDF/B-VIII.1 | 32, 33, 34 | 512 | 79 | 2.5, 1.31 | $6\times10^{-5}$ |

  The error of the matrix comes from the same draws made $2^{-10}$ and $2^{-8}$ times as large, where a response is a straight line, so it has no statistical error. *Not linear* is what the whole uncertainty adds to that. The responses are correlated, so the root mean square need not be close to one. The matrices have negative eigenvalues (in correlation, down to $-1.7$ in U-235): the positive and the negative part are drawn apart and their variances subtracted, and no number is cut at zero.
  A rate is linear in the numbers of Files 31, 33 and 34, and its variance has nothing that is not linear. A ratio has: with a capture uncertain by 16 to 20 %, the ratios to it have up to a third more variance than the matrix gives (from 16.7 to 19.3 % in the deviation of (n,p) over capture of Fe-56 in a fission spectrum). That is a property of a first-order propagation and not of the matrix. A ratio to a rate that is uncertain by more than 100 % (MT5 of U-235) has no variance that can be measured.
  In Na-23 the draws move the resonances too. In a single draw and group the change at small amplitude agrees with that of the matrix within $3.4\times10^{-3}$ of the standard deviation. That is the error of the energies on which this check broadens: with four times as many, in the four draws that are farthest, it falls to $2.8\times10^{-4}$. Some widths are only 1.5 to 3 standard deviations from zero, so 69 of the 1024 evaluations moved by the whole uncertainty have a width of the other sign, and the reconstruction refuses one of them. They are counted and not cut, and what is not linear is therefore not measured there at the whole uncertainty: with half of it, 3 of 1024 have such a width. The ratios to a capture that is uncertain by 41 % (in a fission spectrum) or 58 % (above 5 MeV) have no variance that can be measured either.
  A test does the same on a small evaluation with Files 32 and 33 (`kika/endf/tests/test_rates_of_drawn_evaluations.py::test_evaluations_drawn_have_the_deviation_of_the_matrix`, `::test_the_covariance_of_the_rates_is_that_of_the_evaluations_moved`).
- **Time**, against ERRORR (CPU seconds on one thread of an Intel i9-11900K, the least of 2 alternated runs, measured 2027-01-01). Both start from the same tape, without File 32, and the same cross-sections at 293.6 K. Making those is not counted; reading them and the tape is. NJOY is a local gfortran build of its development branch after the version 2016.79. It runs in two inputs, one for Files 31, 33 and 34 and one for File 35, each with the GROUPR module that the averages of $\bar\nu$ and of the spectrum need.
  The groups are the 33 of ECCO (the structure of the cell code of that name).
  *The same blocks* are those that ERRORR makes: every pair of File 31 and of File 33, the order 1 of the elastic scattering, and the spectrum of each range. *The whole matrix* has every block, with the parts of the weight.

  | Tape | kika, the same blocks | kika, the whole matrix | ERRORR and GROUPR |
  |---|---|---|---|
  | U-235 of ENDF/B-VIII.1 | 7.6 s | 11 s | 16 s |
  | Pu-239 of ENDF/B-VIII.1 | 7.2 s | 11 s | 13 s |
  | U-235 of JENDL-5 | 11 s | 16 s | 19 s |
  | Na-23 of JENDL-5 | 3.0 s | 3.3 s | 1.8 s |
  | Fe-56 of JENDL-5 | 7.8 s | 8.8 s | 3.5 s |
  | U-238 of ENDF/B-VIII.1 | 7.5 s | 8.8 s | 6.1 s |

  For the same blocks kika takes from 0.48 to 0.58 of the time of NJOY in the first three tapes, and from 1.2 to 2.3 times as much in the other three. In Fe-56 nearly half of the time of kika is reading, and half of the rest is the preparation of the integrals, one for each combination of a cross-section and the energies of a matrix. File 32 adds its own time ({doc}`resonance-parameter-covariance`):
  the whole matrix of Th-232 of ENDF/B-VIII.1 takes 140 s in 33 groups at 0 K, with two processes and without reading the tape (measured 2026-12-31).

  *Two nuclides*: every pair of File 33 of the first and its blocks with the second, which ERRORR makes in one run. NJOY runs GROUPR for each material, on the 33 groups joined with the energies of the blocks, and ERRORR. Both codes read the same files: for each nuclide, a tape with Files 1, 2, 3 and 33, and its cross-sections. The reading is in parentheses (MODER in NJOY). The numbers of the blocks agree to $2\times10^{-5}$ of the largest.

  | First and second tape | kika | ERRORR and GROUPR |
  |---|---|---|
  | Au-197 and U-235 of ENDF/B-VIII.1 | 2.5 s (1.5 s) | 2.5 s (2.3 s) |
  | U-235 and U-238 of ENDF/B-VIII.1 | 7.6 s (1.9 s) | 17 s (3.8 s) |
  | U-235 and Pu-239 of JENDL-5 | 5.1 s (1.2 s) | 8.7 s (1.9 s) |
  | U-235 and U-238 of JENDL-5 | 5.5 s (1.4 s) | 13 s (3.8 s) |

## Diagnostics

- `pair_state` and `not_given_between`: what the evaluation gives between two quantities, and what is missing.
- `files`: the Files that a block comes from.
- `state`, `coverage`, `notes` and `recommended` of a quantity: those of its page. `state` also takes a part of a spectrum.
- `joint_eigenvalues`: a smallest value below $-5\times10^{-7}$ of the largest (the rounding of a file with six figures) means that no set of variables has this matrix. It cannot be sampled as it is, and a variance calculated with it can be wrong.
- `checks`: the largest discrepancy that each comparison found, over what it allows. Never above 1.
- Between two nuclides, `pairs` of the result of `with_material` says from which evaluation each block comes, and its `notes` what was not read and where the tapes disagree. Those of its `groups` also count the entries that are larger than the variances allow, in the pairs that the tapes state.
- The page (`report_document`): the quantities and the Files of their variances, a map of what is given between each two, the share of the matrix in each state, the sums and the other materials that are not in it, the averages with a variance of zero, the eigenvalues and every note. Look first at the line at the top, which says if some matrix is not to be used.

## Implementation

- `kika.endf.nuclide_covariance`: the quantities, the spectrum among them, the states and the matrix.
- `kika.endf.spectrum_averages` and `kika.processing.covariances.shapes`: steps 2 and 3.
- `kika.processing.covariances.intervals` and `.contribution`: the terms of step 1 and the rules of steps 5 and 6, for every quantity alike. `.angular` and `kika.endf.cross_section_covariance` add the coefficients and the resonance parameters.
- `kika.endf.interval_statements`: the blocks of File 33, those with another material among them.
- `kika.endf.material_covariance` and `kika.processing.covariances.between`: step 7.
- `kika.endf.nuclide_report`: the page.
- `kika.algebra`: the refinement of a table (`refine`) and the integrals.

No part is taken from another program.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: Ch. 31 to 35 and Ch. 40.
- C. Mattoon, G. Gert, A. Holcomb, D. Brown, D. Wiarda, C. Chapman, W. Haeck and
  M. Staley, *GNDS-2.1 Specifications*, OECD Nuclear Energy Agency (2025): Ch. 25.
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: ERRORR.
- K. Tada, A. Yamamoto, S. Kunieda, C. Konno, R. Kondo, T. Endo, G. Chiba, M. Ono
  and M. Tojo, "Development of nuclear data processing code FRENDY version 2", *Journal of
  Nuclear Science and Technology* (2024), doi:10.1080/00223131.2023.2278600.
- C. Mattoon, B. Beck and G. Gert, "Managing and processing nuclear data libraries with FUDGE", *EPJ Web of
  Conferences* 284, 14010 (2023), doi:10.1051/epjconf/202328414010.
