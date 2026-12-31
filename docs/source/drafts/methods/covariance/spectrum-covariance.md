# Taking the covariances of energy spectra to groups

```{admonition} At a glance
:class: note
**Computes:** the covariance matrix of the probabilities that an emitted neutron leaves in each group of outgoing energy, for each range of incident energies of the evaluation or for any group of them.

**Applies to:** MF 35 of ENDF-6 and the same sections of a GNDS (Generalized Nuclear Database Structure, Mattoon et al. 2025) file, in practice the prompt neutrons of fission (MT 18), with the spectra of MF 5 or MF 6.

**Entry points:** {py:meth}`kika.endf.EndfProcessing.spectrum_covariance`, whose result has `ranges` and `groups`.

**Status:** experimental — not yet in a release (after 0.6.0).
```

## Background

A spectrum is a density $\chi(E \to E')$ over the outgoing energy $E'$, whose integral is one at every incident energy $E$. File 35 of an ENDF (Evaluated Nuclear Data File) evaluation divides the incident energies into ranges. For each range $r$ it has a mesh
of outgoing energies and a matrix $F^r_{kk'}$ (law LB=7, ENDF-6 Ch. 35): the absolute covariance of the probabilities of the intervals $k$ and $k'$ of the mesh,

$$
Y_k = \int_k \chi(E \to E')\,dE' .
$$ (eq-spectrum-covariance-probability)

The probabilities add up to one, so their deviations add up to zero, and so does each row of the matrix. The format allows a sum of $10^{-5} Y_k$ (its eq. 35.1). It has no place for a covariance between two ranges.

## What it computes

For groups $j$ of outgoing energy, groups $g$ of incident energy and a flux $\phi(E)$, the covariance of the probabilities

$$
\bar Y_{g,j} = \frac{\int_g \phi\,\nu\sigma\,\int_j \chi\,dE'\,dE}{\int_g \phi\,\nu\sigma\,dE},
$$ (eq-spectrum-covariance-average)

with $\nu\sigma$ the cross-section times the neutrons that it emits, as absolute numbers (`covariance`), as standard deviations (`deviation`) and over the probability (`relative_deviation`). A value that the evaluation does not give is `nan`.

Without groups, `ranges` gives what the evaluation has: the matrix of each range on its own mesh, untouched, with the probabilities of the spectrum averaged over the range and what is wrong with the matrix, if anything.

## Method

**1. What is stated.** Every range is read with its two incident energies, its mesh and its matrix. The ranges are put in order.

**2. The probabilities** {eq}`eq-spectrum-covariance-average` are group averages of the spectrum ({doc}`../processing/group-averaging`, steps 3 and 4). The incident groups are cut at the ends of the ranges, so the share of a group that is in each range is known. The outgoing
groups are cut at the ends of the mesh of each range, so what the mesh leaves out is known too.

**3. From the mesh to the groups.** Inside a range, the numbers of the file are the same at every incident energy, so an average over energies of one range has the covariance of the range. Inside an interval of the mesh, the covariance is spread
evenly over the energy (ENDF-6 eq. 35.3). Then

$$
C_{jj'} = \sum_{kk'} P_{jk}\,F^r_{kk'}\,P_{j'k'}, \qquad P_{jk} = \frac{|j \cap k|}{|k|},
$$ (eq-spectrum-covariance-matrix)

with $|k|$ the width of the interval $k$ and $|j \cap k|$ that of its part inside the group. A group made of whole intervals adds their numbers, and there the rule of the even spread does nothing.

**4. What is given.** A group of outgoing energy is given if the mesh of the range covers it, or if the spectrum has at most $10^{-8}$ of the group outside the mesh. An incident group is given if it is all in one range, to the same $10^{-8}$ of its neutrons.
A group over two ranges is not given, because its covariance needs that between the ranges. `deviation_between` has two reference cases, with $w_r$ the share of the range $r$ and $s_r$ the standard deviation in it: $\sqrt{\sum_r w_r^2 s_r^2}$ if the ranges are not correlated, and
$\sum_r w_r s_r$, the largest possible, if they are fully correlated.

**5. The digits of the file.** A matrix written with a few digits does not add up to zero exactly. The rows of a range are taken as adding up to zero if every sum is below $10^{-5} Y_k$, or if every sum could come from rounding alone: at most the sum, over the row, of half a unit of the last digit of
each number. The number of digits is read from the matrix.

**6. Checks.** Each matrix {eq}`eq-spectrum-covariance-matrix` is calculated a second time from the density of the covariance in the cells that the mesh and the groups make together, and the sums of its rows are compared with those of the file taken to the
groups. Both allow a difference of $10^{-12}$ of the sum of the magnitudes of the terms. One that fails is an `ArithmeticError`, and no matrix is given.

Figure 1 shows a range of U-235.

```{figure} ../../../_static/methods/spectrum_covariance.*
:name: fig-spectrum-covariance

The neutrons of fission of U-235 (ENDF/B-VIII.1) for incident energies from 0.5 to 5 MeV (constant flux, 293.6 K): the spectrum, and its relative standard deviation on the 640 intervals of the file and in 33 groups. Look at the dashed line, what the groups would have if the intervals were not
correlated.
```

Neighbouring intervals deviate together, so a group has nearly the relative deviation of its intervals: 5.6 % from 183 to 302 keV, where independent intervals would leave 1.6 %.

## Conventions and choices

Two codes process File 35 by themselves and were compared with kika in their sources: the ERRORR module of NJOY (2016.78, MacFarlane et al. 2017) and FUDGE 6.14.0 (Mattoon et al. 2023). FRENDY (2024-10-30) reads and writes the file without taking it to groups,
SANDY 1.2.0 calls ERRORR, and OpenMC 0.16.0 does not read it.

| Point | kika | ERRORR | FUDGE |
|---|---|---|---|
| Reactions and ranges | all that the file has | fission, one range in a run | all that the file has |
| Inside an interval of the mesh | spread evenly over the energy | the same, times the flux at the outgoing energy | a constant value |
| A group of several intervals | the sum of their numbers | the same | their average by width |
| An incident group over two ranges | not given; the two reference cases are | no incident groups | the ranges are not joined |
| Energies outside the mesh | not given, with the share that is covered | zero | zero |
| Relative to | the probabilities of each incident group | one spectrum for the whole range, the one that GROUPR gives | the matrix is kept absolute |
| Rows that do not add up to zero | as the file gives them, marked as not recommended | corrected with eq. 35.2 where a positive sum passes the limit | not looked at |
| A matrix that is all zeros | zero, marked as not recommended | zero | zero, with a warning |
| A variance that no probability can have | marked as not recommended | not looked at | a warning if it is negative |

The reasons, and the size of the differences that were measured, follow.

- **The evaluator's mesh is the default result, and groups are given when asked for**, as in {doc}`covariance-assembly`.
- **The even spread is the rule of the format.** Spreading the covariance with the spectrum would make the relative deviation constant inside an interval, and would make the matrix depend on a spectrum that has to be chosen. The choice matters only in groups that cut an
  interval, and `cuts` says which they are. ERRORR takes the same rule.
- **The matrix belongs to the probabilities.** FUDGE averages the numbers of the intervals by width, as if they were a density. For groups wider than the intervals of the file, that is not the covariance of the probability of the group.
- **Inside a range the spectrum deviates as a whole.** The file has one matrix for the spectra of a range (ENDF-6 35.1), so their deviations are taken as the same at all of its energies, and an average over some of them has the full covariance of the range. If they were independent, the
  average would have less.
- **Nothing is assumed between ranges.** Taking them as independent makes the deviation of a wide incident group too small if they are positively correlated, by an amount that the evaluation does not tell. The two reference cases are there for whoever has to choose.
- **The rows are not corrected.** ENDF-6 has a correction for a matrix whose rows do not add up to zero (its eq. 35.2), and ERRORR applies it where a sum passes $10^{-5} Y_k$ with a positive sign. The correction changes the variances. In a matrix far from zero it makes a new
  one, that the evaluator did not give. kika gives the matrix as it is, says that it is not recommended and by how much it fails.
- **The digits of the numbers count.** A matrix with four digits can miss $10^{-5} Y_k$ in an interval with a small probability, though nothing is wrong with it. The second test of step 5 separates that case from the others.
- **The spectrum of a group is that of the group.** The spectrum changes with the incident energy, so each incident group has its own probabilities, and a relative covariance is divided by them. In a range where the spectrum does not change, this choice does nothing. ERRORR takes one spectrum for the whole of a range, and is run once per range.

## Limits and failure modes

Not given, with the reason in `notes` (for all the ranges of the reaction, in a tape):

- a section with a law other than LB=7, or whose reaction has no spectrum that can be averaged;
- a section with two ranges that overlap, a range that starts below zero or ends before it starts, a mesh that does not increase or a matrix with an entry that is not a number;
- in a GNDS file, a relative matrix, a sum of matrices or a covariance between two ranges.

A range of zero width (26 in JEFF-4.0, at $10^{-5}$ eV, counted 2026-12-29) is given by `ranges`, with the spectrum of that energy. No incident group takes it. A range that the file starts at 0 eV (Pu-238 of ENDF/B-VIII.1 alone) is given as it is, with a note, and its average spectrum starts with the cross-section.

Refused: a reaction without a covariance (`KeyError`); a group structure that does not increase (`ValueError`) and a flux that is not a `Weight` (`TypeError`), as in {doc}`../processing/group-averaging`.

A matrix is **not recommended** if

- its rows do not add up to zero (step 5);
- a variance is negative, or larger by more than 1 % than $Y_k(1-Y_k)$, the most that a quantity between 0 and 1 with mean $Y_k$ can have;
- an entry is larger than its two variances allow, by more than 1 %;
- it is all zeros. The spectrum would have no uncertainty.

A matrix with negative eigenvalues below $-5\times10^{-7}$ of the largest has a note.

## Validation

- **Cases made by hand**: groups that join and cut intervals, a group over two ranges with its two reference cases, a mesh that ends inside a group, and a matrix with each of the defects of the last section (`kika/processing/covariances/tests/test_spectra.py`).
- **Against changed spectra.** The factors $P$ of {eq}`eq-spectrum-covariance-matrix`, against group averages of a spectrum that depends on the incident energy and whose density is changed in every interval of the mesh: $10^{-8}$ of the change (`test_spectra.py::test_the_covariance_is_that_of_a_spectrum_that_moves`).
- **The numbers of the file come back**, bit for bit, on its own mesh (`kika/endf/tests/test_spectrum_covariance.py::test_what_file_35_says_comes_back`), and to $10^{-12}$ from a GNDS file that kika writes from the same tape (`::test_the_same_from_gnds`).
- **Few digits.** A matrix with exact sums, rounded to four digits, passes, and one with a sum added to it does not (`test_spectra.py::test_a_matrix_written_with_few_digits_adds_up_to_them`).
- **Against ERRORR** of NJOY 2016.78 (revision `3c9873d`, a local gfortran build, measured 2026-12-29), one run per range of incident energies: the 2049 matrices of 203 tapes of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, on the 175 groups of VITAMIN-J with a constant flux. The weight inside an interval is then the width in both codes. ERRORR started from cross-sections of kika, thinned to
  $10^{-3}$. It takes no tolerance as input. The metric is the largest difference over the entries, divided by the two standard deviations of kika. Groups whose standard deviation is below $10^{-4}$ of the largest one, or whose probability in ERRORR is below $10^{-9}$, do not count. In 14 matrices everything is zero.
  - *Rows that add up to zero*, 788 matrices: 787 agree to $5.5\times10^{-6}$. The other one, of U-233 in JEFF-4.0 from 3.5 MeV, differs by $7.0\times10^{-4}$, because ERRORR corrects it.
  - *Rows that do not*, 1247 matrices, 1245 of them of JEFF-4.0. ERRORR corrects 1241 and kika none. In JEFF-4.0 the difference is 1.6 standard deviations in the median, from 0.95 to 3.4 in the central 80 %, and up to $6\times10^{9}$ in U-239, whose sums are the farthest from zero.
  - *The correction of ERRORR* takes the spectrum of the first incident energy of the range that File 5 has, multiplied by the probability of that part of File 5. It reads the interpolation table of that probability over its last value, so the probability falls to zero at the last energy, and the spectrum used does not add up to one.
    This correction was made in a script on the matrices that kika reads. It gives those of ERRORR to $10^{-4}$ in 1246 of the 1247, and to $1.8\times10^{-4}$ in the other one, in units of the standard deviations of ERRORR.
- **Against FUDGE** 6.14.0 (revision `5e66a75`, measured 2026-12-29). The `group` method of its covariance matrices averages the numbers by width, which is right for a density and not for the probability of an interval, so its groups are another quantity. The same average was made of the matrices that kika reads. The largest difference, over the largest entry of the matrix,
  is below $10^{-12}$ in the 2049 matrices of 203 tapes.
- **Time** (CPU seconds on one thread of an Intel i9-11900K, the least of 3 alternated runs of each code, measured 2026-12-31). The codes start from the same tape and, for groups, the same cross-sections at 293.6 K. Making those is not counted, and neither is starting Python and importing kika or FUDGE. NJOY is the build above. Its time is that of MODER, one
  GROUPR and one call of ERRORR for each range of incident energies. The ten tapes have from 1 to 51 ranges, 118 in all. In three of them the first range has no width: kika reads its matrix and has no incident group for it.

  | The same work | kika | The other code | kika is faster in |
  |---|---|---|---|
  | The matrix of every range, 175 groups, constant flux | 12 s | ERRORR 74 s | 10 of 10 |
  | Every matrix of Files 34 and 35 in the tape, on the energies of the evaluation | 3.4 s | FUDGE 14 s | 10 of 10 |

  ERRORR needs a call for each range, and each call starts again from the tapes, so the difference tends to grow with their number: 0.86 s against 1.0 s with one (U-233 of ENDF/B-VIII.1) and 1.2 s against 18 s with 51 (Ra-226 of JEFF-4.0). The groups of FUDGE are another quantity, so their time was not compared. Both codes read a tape cut
  to Files 1 to 5, 34 and 35, and nearly all of the time of FUDGE is reading it into its model.

## Diagnostics

- `state`: whether each probability is given. `shares`: the part of the neutrons of each incident group in every range.
- `cuts`: the groups with a limit inside an interval of the mesh.
- `ranges()[r].unbalance`: the largest sum of a row over the probability of its interval; `normalised`, `defects` and `outside` (the part of the spectrum outside the mesh).
- `recommended`, for each incident group, and `notes`, in words.
- `checks`: the largest discrepancy that each comparison found, over what it allows. Never above 1.

## Implementation

- `kika.processing.covariances.spectra`: steps 2 to 6, with no knowledge of a file format.
- `kika.endf.spectrum_covariance`: step 1, for a tape and for a GNDS file.
- `kika.processing.groups.spectra`: the probabilities. `kika.algebra.overlap_fractions`: the matrix $P$.

No part is taken from another program.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: Ch. 5 and Ch. 35.
- C. Mattoon, G. Gert, A. Holcomb, D. Brown, D. Wiarda, C. Chapman, W. Haeck and
  M. Staley, *GNDS-2.1 Specifications*, OECD Nuclear Energy Agency (2025): Ch. 25.
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: ERRORR.
- C. Mattoon, B. Beck and G. Gert, "Managing and processing nuclear data libraries with FUDGE", *EPJ Web of
  Conferences* 284, 14010 (2023), doi:10.1051/epjconf/202328414010.
