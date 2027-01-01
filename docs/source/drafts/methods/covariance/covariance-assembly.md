# Assembling the covariances given on energy intervals

```{admonition} At a glance
:class: note
**Computes:** the covariance matrix of the averages of cross-sections, of neutrons per fission and of the production of
nuclides, on the energies of the evaluation or on any group structure.

**Applies to:** MF 31, MF 33 and MF 40 of ENDF-6, and the same sections of a GNDS (Generalized Nuclear Database Structure) file, with the cross-sections at the temperature
asked for.

**Entry points:** {py:meth}`kika.endf.EndfProcessing.interval_covariance`, what this page describes;
{py:meth}`kika.endf.EndfProcessing.cross_section_covariance`, the same with the covariance of the resonance parameters added; and
`MF33MT.to_xs_covmat`, the relative matrix of one section.

**Status:** experimental — not yet in a release (after 0.6.0).
```

## Background

An ENDF (Evaluated Nuclear Data File) evaluation gives the covariance of a cross-section $\sigma(E)$ as numbers on intervals of incident energy
(File 33, ENDF-6 Ch. 33), and in the same way that of the neutrons per fission $\bar\nu(E)$ (File 31) and of the
production of a nuclide in one of its states (File 40). GNDS holds the same
matrices with other names (GNDS Ch. 25). A number between two intervals may be

- **relative**: the covariance of $\sigma_a(E)$ and $\sigma_b(E')$ is the number times $\sigma_a(E)\,\sigma_b(E')$, at every $E$ and $E'$ of the two
  intervals;
- **absolute**: the number, in b², is the covariance itself;
- **short-range** (LB=8): an absolute variance of the *average* over an interval that is inverse to the width of what is averaged. It describes
  fluctuations too narrow to be resolved, and it does not correlate one interval with another.

Several matrices may be given for one pair of reactions. They add. Instead of a matrix, the file may say that between two energies a reaction is a
**sum** of others, $\sigma_a = \sum_b c_b\,\sigma_b$, and its covariance follows from theirs (an NC sub-subsection with
LTY=0, ENDF-6 §33.2.2.1). A set of reactions may also share one covariance, that of their
sum (a *lumped* reaction, MT 851 to 870), and then has none of its own.

A resonance evaluation often has a File 32, the covariance of the resonance parameters. What that file gives is to be added to what
this page describes, and is not part of it ({doc}`resonance-parameter-covariance` describes it and the sum).

## What it computes

For groups bounded by $E_0 < E_1 < \dots < E_G$ (eV) and a flux $\phi(E)$, the covariance of the averages

$$
\bar\sigma_{a,g} = \frac{1}{\Phi_g}\int_g \phi\,\sigma_a\,dE, \qquad \Phi_g = \int_g \phi\,dE,
$$ (eq-covariance-assembly-average)

as an absolute matrix (b², or neutrons² for $\bar\nu$), the same divided by the product of the averages, and for every group
whether the evaluation gives it (`state`): *given*, given for *a part* of the group, or *not given*. Only a group that is given has a number. The others are `nan`, never
zero. The covariance between two averages that are both given has a state of its own (`pair_state`, step 7). The groups may be the intervals of the evaluation, with a constant flux (`intervals`), and then the numbers of the file come back, or any structure with any flux (`groups`).

## Method

**1. What is stated.** Every matrix is read with its two lists of energies, as relative or absolute, and kept apart from the others. The laws LB=0, 1, 2, 5
and 6 give a matrix $F$ (ENDF-6 §33.2.2.2): diagonal for 0 (absolute) and 1, the product of two vectors for 2, written
in full for 5 (or its upper triangle) and 6 (with a list of energies for each reaction). LB=8 gives one variance $V_i$ per interval. The model read from a GNDS file
gives the same matrices, and the rest of the calculation does not know where they come from.

**2. The deviation of a quantity.** Let $\delta\sigma_a(E)$ be the deviation of $\sigma_a$ from its value. Where the file states a sum, it is replaced by the
deviations of its terms, and those by the deviations of theirs, until only reactions that have their own matrices are left:

$$
\delta\sigma_a(E) = \sum_b c_{ab}(E)\,\delta\sigma_b(E),
$$ (eq-covariance-assembly-sum)

with $c_{ab}$ constant between the ends of the sums. A reaction reached by two ways has one coefficient, the sum of both. Outside every
sum, $\delta\sigma_a$ is its own. Inside a sum, a matrix that the file gives there for the reaction with itself is the covariance of one more deviation, and
is added.

**3. Cells.** The edges of the groups, the energies of every matrix that involves a reaction $b$ and the ends of the sums are merged into one list.
In each of the cells between them, the matrices and the coefficients are constant. For each cell $k$ of $b$ the integrals

$$
u_{b,k} = \int_k \phi\,\sigma_b\,dE \quad\text{(relative)}, \qquad v_{b,k} = \int_k \phi\,dE \quad\text{(absolute)},
$$ (eq-covariance-assembly-cell)

are those of kika's group averages ({doc}`../processing/group-averaging`), with $\sigma_b$ between its points by its own law. Step 8 checks them.

**4. The matrix.** $C_{gg'}$ is the covariance between $\bar\sigma_{a,g}$ and the average $\bar\sigma_{a',g'}$ of a second quantity $a'$, which may be $a$ itself. The average is linear in the
deviation, so $C$ is a finite sum. A matrix $F$ between $b$ (intervals $i$) and $b'$ (intervals $j$) adds

$$
C_{gg'} \mathrel{+}= \sum_{ij} G_{gi}\,F_{ij}\,G'_{g'j},
\qquad
G_{gi} = \frac{1}{\Phi_g}\sum_{k \in g \cap i} c_{ab,k}\,u_{b,k},
$$ (eq-covariance-assembly-matrix)

with $v$ in the place of $u$ for an absolute matrix, and $G'$ the same as $G$ for $a'$, $b'$ and $j$. The relative weight of an interval inside a group is therefore its share of the
**reaction rate**, and not of the width of the group.

**5. Short-range variances.** A variance of the average inverse to the width is that of a deviation with no correlation between two energies, of density
$V_i\,\Delta_i$, where $\Delta_i$ is the width of the interval. Let $i(k)$ be the interval that holds the cell $k$. For the average {eq}`eq-covariance-assembly-average` it gives

$$
C_{gg} \mathrel{+}= \frac{1}{\Phi_g^2} \sum_b \sum_{k \in g} c_{ab,k}\,c_{a'b,k}\,V_{i(k)}\,\Delta_{i(k)} \int_k \phi^2\,dE,
$$ (eq-covariance-assembly-short)

and nothing between two groups. With a constant flux and a group equal to the interval it is $V_i$, and with half the interval,
$2V_i$.

**6. Neutrons per fission.** $\bar\nu$ is averaged over the fission rate, $\bar\nu_g = \int_g \phi\,\sigma_f\,\bar\nu\,dE / R_g$ with $R_g = \int_g \phi\,\sigma_f\,dE$,
so its average also moves when $\sigma_f$ does:

$$
\delta\bar\nu_g = \frac{1}{R_g}\int_g \phi\,\sigma_f\,\delta\bar\nu\,dE + \frac{1}{R_g}\int_g \phi\,(\bar\nu - \bar\nu_g)\,\delta\sigma_f\,dE.
$$ (eq-covariance-assembly-nubar)

Both terms go through steps 3 to 5, with $R_g$ in the place of $\Phi_g$, and with $\phi\,\sigma_f$ and $\phi\,(\bar\nu - \bar\nu_g)$ in the place of $\phi$. The result can be asked for whole, or each term alone. The second also gives a covariance between $\bar\nu_g$ and the cross-sections.
On the energies of the evaluation the flux alone is the weight, and the second term does not exist. A $\bar\nu$ that the evaluation gives as a constant or a straight line is used from $10^{-5}$ eV to the last energy of the cross-sections, and one given as a polynomial of a higher degree is refused (`ValueError`).

**7. What is given.** The energies where $\sigma_a$ is not zero and the file states no covariance are collected, for a sum also those of its terms. A group
that they do not touch is given; one that they fill has nothing; one that they touch is given for a part, with the share of
$\int_g \phi\,|\sigma_a|\,dE$ that is covered. A covariance between two reactions is not given when the file states none and none follows from its sums, with two exceptions. If the evaluation gives a variance of zero to one of the two, it is zero.
If another source gives a part of it (the resonance parameters between two cross-sections, or the fission rate that weighs $\bar\nu$), the value is that part, and `pair_state` marks it as `PARTIAL`.
Two sums that name each other over the same energies, two that overlap and one that kika does not read leave their energies without a covariance.

**8. Checks.** An entry is promised to $10^{-8}$ of the sum of its contributions without signs. Every request makes these comparisons:

- when the evaluation is read, each $F$ and $V$ with the formula of its law on the numbers of the record (or with the matrix of the GNDS file), in every interval
  and for a pair in both orders;
- the integrals over the cells of a group, those of $\phi^2$ included, with the integral over the whole group, which allows a tenth of the promise;
- up to 64 × 64 entries of the matrix with a plain double sum over cells, with $F$ and $V$ read at each one, which allows a thousandth of it, as do the next two;
- every entry with that of the pair calculated in the other order, unless the file states the pair in both orders or a matrix of one reaction that is not symmetric: those are given as they come;
- the calculation on the energies where the matrices of a pair are stated with the numbers of the file, all of them. It does not depend on the groups, and it is made the
  first time that a pair is used.

A comparison that fails is an `ArithmeticError`, and no matrix is given.

{numref}`fig-covariance-assembly` shows the result on a real evaluation.

```{figure} ../../../_static/methods/interval_covariance.*
:name: fig-covariance-assembly

Capture of Ni-58 (ENDF/B-VIII.1, 0 K, flux $1/E$) and the part of its uncertainty that File 33 gives. Look at the group from 9.1 to 15 keV: the resonances near 13.5 keV carry most of its
reaction rate, so the group has 7.8 %. If every interval counted by its width in lethargy, it would have 14 %.
```

The group from 9.1 to 15 keV touches three intervals of the file, with 24 % (up to 11.5 keV), 12 % (up to 13.5 keV) and 5.5 % (above). The resonances are in the last two, and the
average has 7.8 %, between their values. Below 9 keV each group has one number of the file all over it, and both ways of counting agree.

### Worked example

A cross-section with an LB=8 variance of 0.04 b² between 0 and 1 eV and between 1 and 2 eV. The average over 0 to 2 eV with a constant flux has
$(0.04 \cdot 1 \cdot 1 + 0.04 \cdot 1 \cdot 1)/2^2 = 0.02$ b²: twice the width, half the variance. Over 0 to 0.5 eV it has $0.04 \cdot 1 \cdot 0.5 / 0.5^2 = 0.08$ b²
(`kika/processing/covariances/tests/test_intervals.py::test_short_range_variance_over_two_intervals_and_over_half_of_one`).

## Conventions and choices

Two codes do the same job, and each choice below says where they agree with kika and where they do not: ERRORR, the covariance module of the nuclear data processing code NJOY (MacFarlane et al. 2017), and FUDGE (Mattoon et al. 2023), the
reference code of the GNDS format. What is said of them was read in their sources (`errorr.f90` of NJOY 2016.78 and `fudge/covariances` of FUDGE 6.14.0) and seen in the comparisons of *Validation*. The three read the laws LB=0, 1, 2, 5 and 6 alike: constant inside each rectangle.

- **The matrix of the evaluation is the default result, and groups are given when asked for.** A group structure and a flux are choices of a calculation.
  The intervals are those of the evaluator, and a matrix on them loses nothing. FUDGE also starts from them, and ERRORR always gives groups.
- **An interval counts by its reaction rate.** A relative number multiplies the cross-section at each energy, so inside a group the interval that holds
  a resonance decides. ERRORR reaches the same through the multigroup cross-section on the union of the group structure and
  the intervals of the file. FUDGE counts each interval by its width in energy. In a group from 1 to 100 eV with one resonance at 6.67 eV, two intervals that meet at 6.9 eV, on its flank, and a closed solution of 2.33 %, the reaction rate gives that value, the flux $1/E$ gives 11.6 % and the width in energy 18.8 % (measured 2026-12-27). The choice does nothing where the relative numbers are the same over the group.
- **A sum applies only between its energies**, and a reaction may have several, or a sum on some energies and a matrix on the others. ENDF-6 §33.2.2.1 describes the sum as valid over the whole
  range of the file, but gives it its two energies, and evaluations use them. The coefficients are those of the file, also when the cross-sections of the evaluation do not add up to what the sum says. The report then tells by how much. ERRORR and FUDGE respect the two energies too.
- **A sum includes the covariances between its terms, and gives those of the sum with the other reactions.** Both follow from the sum. ERRORR does the same. FUDGE adds the matrix of each term with itself only, and between the sum and
  another reaction it gives what the file writes. A term that is itself a sum is replaced by its own terms, in kika and in FUDGE. ERRORR does not resolve it.
- **A matrix of its own inside a sum is added.** ENDF-6 §33.3.3 asks for zeros there. In a file that has other numbers, the sum gives the covariance of the terms, and the numbers
  can only be an uncertainty that the terms do not have. Dropping them would lose part of what the file states. FUDGE adds them, and ERRORR does not use them.
- **A covariance stated twice is counted once.** A file may give numbers between a reaction and another one at energies where the first is a sum, with no covariance of its own there. The sum already
  fixes that covariance, so those numbers are left out and the report says so. Li-7 of ENDF/B-VIII.1 and JEFF-4.0 is the only case in the 385 sums of File 33 of
  ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 (measured 2026-12-27). Between 0.1 and 0.5 MeV its elastic cross-section is the total but for a capture of $2.5\times10^{-5}$ b or less, and so is its standard
  deviation (2.0 % from 111 to 183 keV). With both it would be 3.7 %, and the largest correlation 1.19.
- **LB=8 is uncorrelated from one energy to another.** That is what a variance inverse to the width means, and it fixes how it goes through any flux: by
  $\int \phi^2$, {eq}`eq-covariance-assembly-short`. A formula with the widths alone, as in the manual of the format, is the case of a constant flux.
  ERRORR uses it inside each interval of the union of the group structure and the intervals of the file, and then weighs with the flux, so its result depends on the limits that the other reactions add to the union.
  FUDGE does not take it to groups: a matrix with an LB=8 part among others loses it.
- **The variance of LB=8 is absolute, whatever its size.** Just above a threshold the cross-section goes to zero and the variance does not, so the relative standard deviation can be
  far above 100 %. It is what the file says. No floor is put under the average that divides. ERRORR divides by the product of the two averages or by $10^{-20}$ b², whichever is larger, and writes zero if the product is not positive. FUDGE replaces a product of zero by $10^{-8}$.
- **The cross-sections are kika's**, reconstructed and Doppler-broadened to the temperature asked for. A relative covariance on the intervals of the file does not depend on them
  unless it comes from a sum, or some of its matrices are absolute (LB=0 and LB=8). ERRORR takes them from the tape it is given (the PENDF), at its temperature, and FUDGE from the evaluation.
- **A cross-section is zero below its first energy**, also when its first value is not zero: a threshold given as a step stays a step. That of a lumped reaction is the sum of its members, as in ERRORR. A reaction with a covariance and no cross-section is a defect that kika names, and ERRORR stops, or goes on with a cross-section of zero and a message: 9 of the 12 tapes where it stops in the comparison of *Validation* are for this.
- **Every product of a reaction has its covariance.** File 40 gives one for each final state of the residual nucleus. FUDGE treats each one too. ERRORR reads the first of each section, 3375 of the 6797 of the three libraries.
- **Neutrons per fission are averaged over the fission rate if the evaluation has MT 18**, the total, the delayed and the prompt ones alike. Without it the flux is the weight.
  A group makes $\int\phi\sigma_f\bar\nu\,dE$ neutrons in $\int\phi\sigma_f\,dE$ fissions, and $\bar\nu$ of the group is their ratio. ERRORR weighs with the fission rate
  only inside the intervals between the energies of the covariances and the limits of the groups, and joins those intervals into a group with the flux alone, so the two codes differ wherever $\sigma_f$ changes
  from one interval of a group to the next. FUDGE weighs by the width. Neither of them has the second term of {eq}`eq-covariance-assembly-nubar`.
- **What is not given is not zero.** ENDF-6 §33.3.2 says that the absence of a covariance does not mean a perfectly known cross-section. A zero would be used as one. ERRORR writes zero, and FUDGE gives no matrix.
  On the energies of the evaluation, a term of a sum without a covariance is left out if it is at most $10^{-8}$ of the sum of the terms without signs, and the report counts
  those intervals. It happens just above thresholds, where a reaction of a negligible size would leave the elastic cross-section without an uncertainty.
- **A group is all or nothing.** The covariance of an average over a group needs the covariance over all of it. Neither zero for the rest nor the average over the covered part is
  the covariance of that average. The share covered is reported. ERRORR takes zero for the part that is not covered, and FUDGE does the same.
- **The matrix is delivered as the file gives it.** A matrix that is not positive semi-definite, or that has a covariance larger than its variances allow, is not corrected. ERRORR and FUDGE do not correct it when they take it to groups either. The first is
  reported with its extreme eigenvalues when the lowest is below $-5\times10^{-7}$ of the highest (the rounding of a file with six figures), the second also marks the reaction as not recommended. {doc}`conditioning-and-psd` describes the repairs that a
  calculation may choose.
- **Two reactions with no covariance between them are uncorrelated inside a sum**, and the report says how many pairs of terms are in that case. Asked for on its own, the covariance of such a pair is not given, or is the part that step 7 says.
- **Every request is checked** (step 8). ERRORR and FUDGE make no comparison of this kind. What it costs is in *Validation*.

## Limits and failure modes

Not given, with the reason in the report:

- a covariance stated as a ratio to a standard (NC with LTY=1, 2 or 3), or a sum that names something that is not a reaction, between the energies of that statement. ERRORR calculates the ratios if it is given the tape of the standard;
- a pair with a matrix that is not read, at all its energies: the laws LB=3, 4, 7 and 9, an LB=8 that is relative, not diagonal or between two reactions, a sum between two reactions that is not that of the first one,
  a section with a record that cannot be read, and a File 40 subsection that is not one product. ERRORR reads LB=3 and 4. Neither these laws nor the ratios to a standard are used in ENDF/B-VIII.1, JEFF-4.0 or JENDL-5;
- the covariance of the averages of a reaction that the evaluation does not have, and that is not the sum of others it has: there is no average. The relative matrix that the file states of it is
  given as it is, on the energies of the evaluation only, and marked as not recommended. An absolute part (LB=0 or LB=8) is not in it, and a note says so;
- a reaction stated as a sum, at the energies of that sum where the evaluation gives a covariance of one of the terms that is not zero, and no cross-section of it (MT 4 of Cr-50 of JEFF-4.0 above 8.73 MeV, which needs MT 22). A note says that it is a defect
  of the evaluation. A term with neither of the two is left out of the sum, and a note names it. ERRORR stops at a sum with a reaction that has no section in the covariance file;
- a group that reaches beyond the energies of the cross-section by more than a rounding ({doc}`nuclide-covariance`, *Conventions and choices*), even if the file gives a covariance there, and a group where it gives none;
- covariances with another material. {doc}`nuclide-covariance` gives them from the runs of the two.

Refused:

- a quantity of which the evaluation states no covariance (`KeyError`). A reaction that shares the covariance of a lumped one (MT 851 to 870) is in that case: only the lumped reaction has it;
- a group structure that does not increase, has a negative or infinite edge or has fewer than two; a flux $1/E$, Watt or fission over one that starts at 0; and a tabulated flux that does not cover it (`ValueError`);
- a flux that is not a `Weight` (`TypeError`);
- the relative matrix of a sum from `MF33MT.to_xs_covmat` without the cross-sections, and that of several reactions from `build_mf33_covariance` when the record of one of them does not reach all its energies:
  the matrix is zero there if the cross-section is zero, and `nan` if it is not or the evaluation does not give it (`MF33NeedsCrossSections`).
  If the cross-sections are given and the evaluation has none for one of the reactions, only that reaction is left out (and a sum that needs it, if nothing of the sum can be given), with a warning that says that it is a defect of the evaluation. The report of the run lists those reactions (*The cross section of every covariance*);
- a comparison of step 8 that fails (`ArithmeticError`).

Limits:

- The covariance of the resonance parameters (File 32) is not in these values, and a note says so when the evaluation has one.
- The average is linear in the deviation, and so is the average of $\bar\nu$ to first order: {eq}`eq-covariance-assembly-nubar` leaves out the product of the two deviations.
- The flux is fixed. The covariance is that of averages at infinite dilution, and says nothing of the uncertainty of the flux itself.

## Validation

- **Hand-solved cases.** Independent and fully correlated intervals inside a group, absolute plus relative matrices, a pair with different energies for each reaction and either way round, LB=8 under a constant
  flux and one proportional to $E$, sums over part of the energies, sums of sums, and $\bar\nu$ over the fission rate, to $10^{-12}$ or better
  (`kika/processing/covariances/tests/test_intervals.py`).
- **A resonance inside an interval and across the edge of a group**, against integrals in 40-digit arithmetic, for constant and $1/E$ fluxes: relative difference below $10^{-9}$
  (`test_intervals.py::test_a_resonance_inside_an_interval_and_across_a_group`).
- **The numbers of the file come back** on the energies of the evaluation, to $10^{-12}$, for cross-sections, neutrons per fission and productions
  (`kika/endf/tests/test_interval_covariance.py::test_on_the_energies_of_the_evaluation_the_numbers_of_the_file_come_back`).
- **ENDF and GNDS state the same** (`::test_the_tape_and_its_model_state_the_same`, `::test_gnds_states_the_same_as_the_tape`).
- **A calculation with an error in it is refused** (`test_intervals.py::test_a_wrong_aggregation_is_refused`, `::test_a_wrong_short_range_variance_is_refused`,
  `::test_a_table_not_the_one_averaged_is_refused`, `::test_a_pair_that_is_not_its_transpose_is_refused`,
  `::test_the_numbers_of_the_file_are_checked_once_for_all_the_groups`), and so is a record expanded wrong
  (`test_interval_covariance.py::test_a_record_expanded_wrong_is_refused`).
- **Against ERRORR** of NJOY 2016.78 (measured 2026-12-27): the relative covariances of File 33 on the 33 groups of ECCO-33 with a $1/E$ flux at 293.6 K, from the same tape without its File 32 and the same
  cross-sections (kika's, thinned to $10^{-3}$; ERRORR takes no tolerance as input), for ENDF/B-VIII.1, JEFF-4.0 and JENDL-5. The metric is the largest difference over the entries of a pair of reactions, divided by
  the sum of the contributions to the entry without signs. Of 49 309 pairs in 898 tapes, 84 % differ by less than $10^{-3}$. The other 7689 were calculated again at their worst entry by an independent program that
  reads the records of the tape and integrates the same cross-sections exactly. kika's value is the nearer one in all of them, at $4\times10^{-4}$ or less, and below $10^{-6}$ in 99 % of the LB=8 ones and in every sum.
  Most of the difference is one step of ERRORR: it divides the covariance by the product of the two averages, or by $10^{-20}$ b² if the product is smaller. That is the case in 5920 of the pairs
  (for a reaction with itself, an average below $10^{-10}$ b), and in 5873 of them ERRORR gives, to 1 %, the value of the independent program after that step. Not compared: 21 tapes (ERRORR stops in 12, and in 9 writes no matrix that kika can
  read) and 1909 pairs that ERRORR does not write. NJOY 2016.79 with later corrections of ERRORR (a local build, not a release;
  measured 2026-12-28) gives the same numbers in the 6450 matrices of a sample of 85 tapes.
- **The files of `write_multigroup` against ERRORR** (NJOY 2016.78, measured 2026-12-29, each code with its own cross-sections, LANL 30 groups, $1/E$, 293.6 K): Al-27, Zr-90, Mn-55, Pu-241 and B-10 of
  ENDF/B-VIII.0 and Fe-56 of JEFF-3.3. The largest difference of a pair, over the product of the two deviations, has a median of $10^{-5}$ to $10^{-4}$. The large ones are a correlation that B-10 states between MT 800 and MT 801,
  which ERRORR leaves out of MT 107 (without it kika gives its value to $4\times10^{-5}$), and the groups where a reaction starts: MT 22 of Fe-56,
  where kika gives the value of the only interval that covers it, and MT 4 of B-10, not settled. ERRORR must read the PENDF and not a GENDF (`ngout` = 0): with one it takes the
  cross-section as constant in each group, and the same six differ by tens of per cent. File 31 needs the GENDF, so its result depends on the groups of GROUPR.
- **Against ERRORR, neutrons per fission and productions** (File 31 and File 40; the same local build, measured 2026-12-28), with the flux, the temperature, the metric and the cross-sections of the previous
  comparison, on two group structures: ECCO-33, and ECCO-33 with every energy of the covariances added. For these files ERRORR starts from group averages that
  another NJOY module, GROUPR, prepares, here on the second structure. It reads one production per reaction and
  tape, so each of the others was given to it on a tape of its own. The 7181 pairs that differ by more than $10^{-4}$, counting both structures, were calculated again at their worst entry by an independent program of
  the same kind. For neutrons per fission kika's value is the first term of {eq}`eq-covariance-assembly-nubar`, the only one that ERRORR has. kika agrees with it to $8\times10^{-6}$ in all of them, and is the nearer one in all.
  - *Neutrons per fission*, 1131 pairs of 222 tapes. With the energies of the covariances as groups, 99 % agree to $10^{-3}$. The other 8 are in groups above 20 MeV of three tapes, where ERRORR gives zero.
    On ECCO-33, 16 % agree to $10^{-3}$: the rest is the weight described above, and the independent program gives ERRORR's value to $5\times10^{-4}$ when it takes that weight. In the group of each
    tape where it changes most, that weight moves the standard deviation of the total $\bar\nu$ by 1.6 % in the median of 210 tapes, and by a factor of 3 in the worst.
    In 7 pairs ERRORR gives a value for a group that the file covers only in part, which kika says is not given.
  - *Productions*, 5942 pairs of 456 tapes on ECCO-33. 69 % agree to $10^{-3}$, and 98.6 % when kika's covariance is divided as ERRORR divides it.
    With the energies of the covariances as groups, 6737 pairs, there are more groups with a very small average: 36 %, and 91 % with that division.
- **Against FUDGE** 6.14.0 (measured 2026-12-28), where the two define the same thing. FUDGE groups by width, without a flux, so kika was given a constant one, and the same cross-sections. Of the 923
  tapes with one of these files, FUDGE reads 918, and 907 have a matrix to compare. The metric is that of the comparison with ERRORR.
  - *Relative matrices on the energies of the evaluation*: 52 620, equal to $3\times10^{-14}$, neutrons per fission included.
  - *Absolute covariances over groups made of whole intervals of the file*: 45 799 of File 33, to $10^{-9}$, and 6644 of File 40, to $10^{-5}$ (FUDGE reads those productions from a tape with seven figures).
    In File 33, 15 753 of them also have an LB=8 part, which FUDGE leaves out of a mixed matrix. It was taken out of kika's too.
  - *Matrix of a sum with itself*: 224, to $10^{-10}$. In another 9 the sum has a single term. FUDGE takes the relative matrix of that term to absolute with the cross-section of the sum, and two of them differ by $10^{-6}$ and one, MT 3
    of Ni-58, by $2\times10^{-3}$. For Ni-58 the independent calculation with the cross-section of the term gives kika's value.
  - *A sum with another reaction*: 260 pairs. FUDGE gives only the numbers that the file has for the pair, without the part that follows from the sum, and 135 pairs of Li-7, Pb-204, Pb-206, Pb-207 and Pb-208 differ for that reason.
    ERRORR gives 134 of them, and agrees with kika to $3\times10^{-4}$.
  - *Not compared*, since the definitions differ: averages with a flux, groups that cut an interval of the file (FUDGE takes the cross-section as flat inside it), sums of terms with a covariance between them (FUDGE
    leaves it out), and neutrons per fission in groups or stated as the sum of the delayed and the prompt ones, which kika weighs by the fission rate.
- **Time** (CPU seconds on one thread of an Intel i9-11900K, median of 2 or 3 alternated runs of each code, measured 2026-12-31 with other calculations on the machine). The three codes start from the same tape and the same cross-sections at 293.6 K, and making those (the productions of File 40 among them) is not counted: kika broadens those productions as it goes, and that time was measured apart and taken off.
  Neither is starting Python and importing kika (3 to 4 s) or FUDGE. kika counts reading, every matrix, every comparison of step 8 and, for File 33 against NJOY, writing. NJOY is version 2016.79 with later corrections (the local build above, compiled with gfortran), and counts what it needs
  after the cross-sections: MODER to read the tapes, GROUPR for Files 31 and 40, and ERRORR.

  | Job | Tapes | kika | The other code | kika is faster in |
  |---|---|---|---|---|
  | File 33, ECCO-33, a sample of the lighter tapes | 20 | 29 s | NJOY 19 s | 6 of 20 |
  | File 33, ECCO-33, the heaviest tapes of the three libraries | 10 | 73 s | NJOY 220 s | 7 of 10 |
  | File 31, ECCO-33 | 10 | 6.9 s | NJOY 5.0 s | none of 10 |
  | File 40, ECCO-33 | 8 | 4.7 s | NJOY 9.5 s | 6 of 8 |
  | File 33, on the energies of the evaluation | 7 | 14 s | FUDGE 31 s | 7 of 7 |

  The sample stands for the 898 tapes with a File 33: about 1400 s in kika and 1100 s in NJOY for all of them. A typical tape takes about a second in both, and 1.3 times as long in kika (median). kika falls behind where the cross-sections have many points (13 s against 3.3 s in Pt-192 of JEFF-4.0),
  because it integrates them with the weight (more than 80 % of the time in the two tapes profiled, Pt-192 and Pu-239 of ENDF/B-VIII.1), between the energies of the covariances and again for the comparisons of step 8. It is ahead where the matrices are large or many
  (O-16 of ENDF/B-VIII.1, 6.5 s against 55 s; Ni-59 of JEFF-4.0, with 642 pairs, 5.2 s against 69 s). The same NJOY compiled with LLVM flang takes 47 s for the 20 tapes. Nearly all the time of FUDGE is reading the tape into its model.

## Diagnostics

- `state` and `coverage` of a reaction: whether each group is given, and the share of it that is.
- `pair_state` of two reactions: whether each covariance between them is given, given in part or not given; `not_given_between` lists what is missing.
- `rounded`: the bounds taken as an end of the evaluation.
- `notes` of a reaction, in words: what is not read; groups that are not given, and whether it is the quantity or its covariance that the evaluation lacks there; groups given for a part; terms left out of a sum, and
  terms that the evaluation does not have; a covariance stated twice; a sum that the cross-sections do not meet within 1 %, or that is not zero
  where the reaction is; pairs of terms taken as uncorrelated; negative eigenvalues; a covariance larger than the variances allow. The last one, and a sum
  that is not met, are worth a look at the evaluation. Those of the whole object add the members of lumped reactions, the covariances with other materials and the presence of a File 32.
- `recommended`: false for a reaction with a correlation above 1.01 in absolute value, and for one that the evaluation does not have.
- `checks`: the largest discrepancy that each comparison of step 8 found, over what it allows. Never above 1.

## Implementation

- `kika.processing.covariances.intervals`: steps 2 to 8 but the comparison with the laws, with no knowledge of a file format. `Stated` holds what the file says and resolves the sums. `AverageCovariance` does the rest.
- `kika.processing.covariances.contribution`: the energies of the evaluation, the state, the notes and the relative matrix.
- `kika.endf.interval_statements`: step 1, from the records of a tape or from the canonical model, and its comparison with the laws.
- `kika.endf.interval_covariance`: the cross-sections, the heated productions and the neutrons per fission of a processing run.
- `kika.endf.derived_blocks`: the relative matrix of a reaction stated as a sum, for `to_xs_covmat` and the sampler of File 33.
- `kika.algebra.measure` and `kika.processing.groups`: the integrals.

No part is taken from another program.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: Ch. 31, Ch. 33 and Ch. 40.
- C. Mattoon, G. Gert, A. Holcomb, D. Brown, D. Wiarda, C. Chapman, W. Haeck and
  M. Staley, *GNDS-2.1 Specifications*, OECD Nuclear Energy Agency (2025): Ch. 25.
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: ERRORR.
- C. Mattoon, B. Beck and G. Gert, "Managing and processing nuclear data libraries with FUDGE", *EPJ Web of
  Conferences* 284, 14010 (2023), doi:10.1051/epjconf/202328414010.
