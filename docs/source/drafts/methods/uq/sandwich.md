# Propagating covariances to a response with the sandwich rule

```{admonition} At a glance
:class: note
**Computes:** the first-order nuclear-data uncertainty of a response,
$\sigma_R/R = \sqrt{S^\top C S}$, from a multigroup sensitivity profile and relative
covariance matrices, with its breakdown by nuclide and reaction, the part due to
cross-reaction correlations, a confidence interval for the statistical uncertainty of
the sensitivities, and the interval that the covariances not given leave open.

**Applies to:** sensitivity profiles from SDF files, MCNP, Serpent or the benchmark
database; multigroup cross-section covariances (MF 33 type, and $\bar\nu$ blocks under
MT 452, 455 and 456), multigroup Legendre-coefficient covariances (MF 34 type), and the matrix
of a nuclide or of two ({doc}`../covariance/nuclide-covariance`), which adds the spectrum of the fission neutrons.

**Entry points:** {py:func}`kika.UQ.sandwich.sandwich_uncertainty_propagation`;
the alignment alone, {py:func}`kika.UQ.alignment.align_sensitivity_covariance` and
{py:func}`kika.UQ.alignment.prepare_covariance`.

**Status:** stable — since 0.1.1 (strict alignment since 0.3.0); with the matrix of a nuclide, experimental — not yet in a release (after 0.6.0).
```

## Background

To first order in the parameters $x_i$ of the nuclear data, a change $\delta x$ moves the
response by $\delta R / R = \sum_i S_i\,\delta x_i / x_i$, with $S_i$ the sensitivity
coefficients of {doc}`sensitivities`. If the relative changes have covariance $C_{ij} =
\operatorname{Cov}(\delta x_i/x_i, \delta x_j/x_j)$, the relative variance of the response is

$$
\left(\frac{\sigma_R}{R}\right)^2 = \sum_{i,j} S_i\, C_{ij}\, S_j = S^\top C\, S ,
$$ (eq-sandwich-rule)

the first-order (sandwich) rule. Its terms are relative because both $S$ and $C$ are:
ENDF (Evaluated Nuclear Data File) evaluations state their covariances mostly relative
(MF 33 for cross-sections, MF 34 for Legendre coefficients, ENDF-6 Ch. 33-34), processed
into multigroup form, and a sensitivity is a relative derivative.
Here $i$ runs over parameters (nuclide, reaction or Legendre order, energy group).
(First-order propagation: Cacuci 2003.)

## What it computes

Input: one sensitivity profile with its response value $R$, and covariance blocks
$C_{kl}$ (one $G \times G$ matrix per pair of parameter keys $k$, $l$ on the profile's
$G$-group grid). Output:

$$
V = S^\top C\, S, \qquad u = \sqrt{|V|}, \qquad \sigma_R = u\,|R| ,
$$ (eq-sandwich-result)

with $u$ the relative uncertainty, and with $S_k$ the $G$ sensitivities of key $k$,

$$
V_k = S_k^\top (C S)_k, \qquad
A_k = S_k^\top C_{kk}\, S_k, \qquad
V_\text{corr} = \sum_k (V_k - A_k) = \sum_{k \ne l} S_k^\top C_{kl}\, S_l ,
$$ (eq-sandwich-contributions)

where $\sum_k V_k = V$. $V_k$ is the contribution of key $k$ with its correlations to every
other key, $A_k$ its contribution alone (correlations between its own groups included),
and $V_\text{corr}$ what cross-reaction correlations add. A bootstrap interval for $u$
accounts for the statistical uncertainty of $S$.

## Method

**1. The profile.** An SDF object is turned into a format-neutral profile (ascending grid in
MeV, region-integrated profiles only; see {doc}`sensitivities`). Then:

- MT 1 is always removed: it is the sum of the reactions the profile also lists, and a
  covariance of the total would count the same uncertainty twice;
- MT 0 (a pseudo-total some files carry) is removed unless the reaction filter names it;
- the reaction filter keeps, per ZAID, the listed MTs (an empty list keeps all of that
  ZAID, and an absent ZAID is dropped), or with the key `"ALL_NUCLIDES"` the listed MTs for
  every nuclide;
- $\bar\nu$ is kept once per nuclide. With the total (MT 452) and one or both components
  (prompt MT 456, delayed MT 455) present, `nubar_mode="total"` (the default) keeps the
  total and drops the components; `"components"` keeps the components and drops the total,
  but only when both are present, and keeps the total otherwise. The mode may be given per
  ZAID.

Nothing left after this is an error.

**2. Parameter keys.** A profile entry with MT below 4000 is the cross-section key
(xs, ZAID, MT); MT $4000 + \ell$ is the Legendre key (legendre, ZAID, 2, $\ell$), the
order-$\ell$ coefficient of elastic scattering. The spectrum of the fission neutrons has a key for each
range of incident energies (step 4). Covariance blocks carry the same keys:
cross-section blocks by (ZAID, MT) of row and column, Legendre blocks by (ZAID, MT,
$\ell$).

**3. The grids.** The profile's grid, converted to MeV, is the reference. Every
covariance's grid is converted from its stated unit to MeV and must have the same number
of boundaries and agree boundary by boundary within a relative tolerance (default
$10^{-6}$ here, with no absolute tolerance). No interpolation or condensation is done;
condensing is a separate, explicit step ({doc}`sensitivities`).

**4. The blocks.** Each block is checked to be square, without infinities and of the grid's size. A `nan` is a
covariance that is not given (step 9). Here it is accepted; the function that only aligns,
{py:func}`~kika.UQ.alignment.align_sensitivity_covariance`, refuses it unless `not_given="mark"`.
A block flagged absolute is made relative with the cross-sections the covariance carries,

$$
C^\text{rel}_{kl,gh} = \frac{C^\text{abs}_{kl,gh}}{\sigma_{k,g}\,\sigma_{l,h}} ,
$$ (eq-sandwich-relative)

and a covariance with no flags at all is taken as relative, which the report records. A
diagonal block ($k = l$) that is not symmetric is symmetrised as $(C + C^\top)/2$ when
the asymmetry is within $5\cdot10^{-7}$ relative and $2\cdot10^{-8}$ absolute (the
single-precision rounding of binary COVERX libraries), and refused otherwise. Each block is
stored with its transpose under $(l, k)$; a block given twice must agree to $10^{-12}$.

The matrix of a nuclide ({doc}`../covariance/nuclide-covariance`) can be given too, alone or
beside covariances of others. Only the blocks that a sensitivity asks for are calculated.
Cross-sections and $\bar\nu$ have the key of their MT, and the coefficients of elastic
scattering that of their order, with the blocks between the two kinds. Two sensitivities have
no quantity of the same name:

- MT 251 is to the average cosine in the laboratory, the coefficient of order 1. It is
  matched if the groups were asked for with `frame="lab"`.
- MT 1018 is to the spectrum of fission, for all incident energies together. It is shared out
  between the ranges of incident energy of File 35, each a key of its own, as follows.

The profile of the same nuclide gives $S^\nu_g$, the sensitivity to the neutrons per fission (MT 452, or 456 without it): the part of the
importance of the fission neutrons of the system that is made in the incident group $g$. A range $r$ has a part $\theta_{gr}$ of the fission neutrons of
each group, from the flux that the matrix was averaged with, and so the part $w_r = \sum_g \theta_{gr} S^\nu_g / \sum_g S^\nu_g$ of that
importance. With $p_r$ the part of the neutrons made in the range, $\chi_r$ its spectrum and $\varphi_h$ the importance of a neutron that leaves in the group $h$,

$$
S^\chi_h = \sum_r p_r\,\chi_{r,h}\,\varphi_h - c\,\sum_r p_r\,\chi_{r,h}, \qquad w_r = \frac{p_r \sum_h \chi_{r,h}\,\varphi_h}{\sum_g S^\nu_g} , \qquad
c = \sum_g S^\nu_g - \sum_h S^\chi_h .
$$ (eq-sandwich-spectrum)

The constant $c$ is zero in a sensitivity to the spectrum as it is, and $\sum_g S^\nu_g$ in one constrained to add up to zero. The first equation gives $\varphi$ for some $p$ and the second
$p$ for that $\varphi$, so they are solved in turns from $p = w$, until no $p_r$ changes by more than $10^{-12}$. The sensitivity to the spectrum of the
range is then

$$
S^\chi_{r,h} = \frac{p_r\,\chi_{r,h}}{\sum_q p_q\,\chi_{q,h}}\,S^\chi_h ,
$$ (eq-sandwich-spectrum-range)

and these add up to $S^\chi_h$. The covariance between two ranges, and between a spectrum and anything else, is `nan`. If some of the importance is of
neutrons made outside every range, so are the variances, in part.

Otherwise they are uncovered, and the error says why. No sensitivity is matched to
a production. In the matrix of a nuclide, an average of zero has a relative
covariance of zero if its absolute one is zero, and `nan` if it is not.

**5. Matching keys.** A key of the profile is covered when the covariance has its
diagonal block $C_{kk}$. By default (`alias_policy="exact"`) only the same key covers it.
With `alias_policy="tsurfer"`, an uncovered key may be covered by an alias: the bound or
natural ZAIDs 4309 and 4509 to 4009, 1801 and 1901 to 1001, 6312 to 6000; MT 101 and 102
for each other; and the MCNP identifier MT −2 to MT 101. An alias with two covering
candidates is refused. When two keys of one profile map to the same covariance key, the
one needing fewer changes wins (the exact key, then a ZAID alias, then an MT alias) and
the other is excluded and recorded; a tie is refused. A key nothing covers is an error
(`MissingCovarianceError`), unless `missing="drop"`, which drops it and records the loss.
Any other negative MT is refused. The alias table is TSURFER's (SCALE 6.3.1 manual).

**6. Assembly.** The covered keys are sorted (by kind, ZAID, MT, order) and laid out
$G$ groups each, giving $S$ (zeros for a key a profile does not list) and the absolute
standard deviations $\sigma_S$ of its entries. $C$ is assembled block by block; a pair of
keys with no block gets zeros, and is recorded in `zero_covariance_blocks`. It does not open the
interval of step 9, which is for entries that are `nan`. The assembled matrix must be symmetric to
$10^{-12}$.

**7. The rule.** {eq}`eq-sandwich-result` and {eq}`eq-sandwich-contributions` are
evaluated with one product $C S$. The absolute uncertainty needs $R$: a profile with no
response value, or a zero one, is refused.

**8. The bootstrap** (on by default). With $\varepsilon^{(b)}$ a vector of independent
standard normals, $b = 1, \dots, B$ (default $B = 1000$, optional seed),

$$
S^{(b)} = S + \sigma_S \odot \varepsilon^{(b)}, \qquad
u^{(b)} = \sqrt{\big|S^{(b)\top} C\, S^{(b)}\big|} ,
$$ (eq-sandwich-bootstrap)

and the interval at level $q$ (default 0.95) is the pair of percentiles
$100\,(1-q)/2$ and $100\,(1+q)/2$ of the $u^{(b)}$; their mean and standard
deviation (with $B - 1$) are reported too. It needs $\sigma_S$ for every entry.

**9. What is not given.** Entries of $C$ that are `nan` count as zero in {eq}`eq-sandwich-rule`, so $V$ and $u$ are those of what
is given. An entry of which only a part is known counts with that part, and is missing for the interval if it is marked. The matrix of a nuclide marks it, and a file or a
`CrossSectionCovariance` cannot. Where both sensitivities are not zero, the true variance depends on the missing covariances. By the Cauchy-Schwarz
inequality none of them is larger than the product of two standard deviations. For two keys $k$ and $l$, the groups of $k$ that
lack the covariance with the same groups of $l$ are taken together, as a set $a$ with its set $b$, and

$$
|V_\text{true} - V| \le \Delta = \sum_{(a,b)} d_a\,d_b, \qquad d_a^2 = \sum_{g,h \in a} S_g\,C_{gh}\,S_h ,
$$ (eq-sandwich-interval)

over the ordered pairs of keys. If a covariance is missing inside $a$, $d_a = \sum_{g \in a} |S_g| \sqrt{C_{gg}}$. The interval of the relative uncertainty is
from $\sqrt{\max(V - \Delta, 0)}$ to $\sqrt{V + \Delta}$. It is from zero to infinity if a variance that is needed is missing or negative, if the known covariance of a set $a$ gives it
a negative variance, or if $V + \Delta$ is negative. A group with a sensitivity of zero does not count, whatever its statistical uncertainty.

## Conventions and choices

- **What is not given gives an interval.** Taking a missing covariance as zero gives a number that looks complete, and refusing to
  calculate hides what is known. The uncertainty of what is given and the interval say both. Where everything is given the two ends are equal.
  The interval holds for every completion that is a covariance matrix (positive semi-definite), and may be wider than they need.
- **Relative throughout.** The rule is evaluated on relative quantities, and $u$ is the
  relative uncertainty whatever the response's unit; the absolute one is $u\,|R|$.
- **Strict alignment.** Grids must agree after unit conversion and keys must be covered,
  or the call fails. Partial overlaps, interpolated grids and silently dropped reactions
  give a number that looks like the answer and is not; dropping is available, explicit and
  recorded in the report with how much of the profile it removed.
- **A missing block is a zero correlation.** Two covered keys with no stated covariance
  between them are taken as uncorrelated, because most covariance libraries leave such blocks out
  and do not say why. A library that marks them as not given (`nan`) gets the interval instead.
- **Two nuclides are independent unless a covariance between them is passed.** The printed result says it, and names the pairs of nuclides that have one.
  `with_nuclide` makes it from two processed evaluations ({doc}`../covariance/nuclide-covariance`). If they state one that was not passed, an assumption of the report says so.
- **A sensitivity to the spectrum is shared out between the ranges of File 35.** The file has one covariance
  for each range of incident energies, and the sensitivity does not say the incident energy. Giving all of it to one
  range would take, for a thermal system, the spectrum of 20 MeV fissions as readily as that of thermal ones. The profile itself
  says where the system has its fissions, so the user has nothing to choose.
- **Two ranges are neither independent nor fully correlated.** ENDF-6 §35.1 does not allow a covariance between them, and says in the same place that the uncertainties are
  highly correlated between incident energies. $u$ has only what is given, which is the value for independent ranges, and the upper
  end of the interval has that of ranges that move together.
- **The spectrum moves by its own probabilities alone.** The mean spectrum of a system also changes when $\sigma_f$ or $\bar\nu$ change, because other fissions then weigh more.
  A transport calculation with $\chi(E \to E')$ has that in the sensitivities to $\sigma_f$ and $\bar\nu$, and adding it here would count it twice.
- **Totals are not counted with their parts.** MT 1 is removed, and $\bar\nu$ is counted
  once, because a profile and a covariance library usually state both the total and the
  partials.
- **Aliases are opt-in.** The TSURFER table maps keys that name the same physics in
  different libraries (a bound-atom ZAID, capture as MT 101 or 102); applying it by default
  would hide a mismatch between the profile and the library.
- **$\sqrt{|V|}$.** A covariance that is not positive semi-definite can give $V < 0$; the
  uncertainty is taken from $|V|$, and $V$ is reported with its sign so that the case is
  visible.
- **The bootstrap is parametric and covers $S$ only.** The groups of $S$ are drawn
  independently from normals with the stated absolute standard deviations. It does not
  account for the uncertainty of the covariance itself, nor for the Monte Carlo
  uncertainty of $R$, which is reported (`response_error`) and not combined.

## Limits and failure modes

Refused (`ValueError`, or its subclasses `AlignmentError` and `MissingCovarianceError`):

- no covariance; a confidence level outside $(0, 1)$; fewer than two bootstrap samples;
- no reaction left after the filters; no key left after alignment;
- a covariance grid that does not match the profile's, a covariance without a multigroup
  grid, an unknown energy unit;
- a block that is not square, with an infinite entry, of the wrong size, a diagonal block that is
  materially asymmetric, a block given twice with different values, an assembled matrix
  that is not symmetric;
- an absolute `CrossSectionCovariance` without the row and column cross-sections, or with a zero one;
- the covariance of a spectrum (MF 35) or of productions (MF 40) read from a file, whose MT is that of
  a reaction and which is not the covariance of its cross-section;
- an uncovered key under `missing="error"`, which includes the spectrum of fission when the evaluation has several ranges and the profile has no sensitivity to $\bar\nu$, when that
  sensitivity gives a range a negative part, and when {eq}`eq-sandwich-spectrum` has no solution with positive importances; an ambiguous alias; an alias collision of equal
  standing; a negative MT other than −2;
- a bootstrap over a profile with unknown sensitivity uncertainties (repeat with
  `bootstrap=False`); a profile without a non-zero response value.

Reported instead of done: everything the alignment decided, in `alignment_report` (see
*Diagnostics*); excluded $\bar\nu$ entries, as a warning.

Limits of the method: the rule is first-order, so it describes the response only where
the response is linear in the data over the spread the covariance implies (the
second-order coefficients of {doc}`sensitivities` measure this); the result is only as
fine as the common group structure, and only covers the keys both sides state.

A group of the profile that a limit of File 35 cuts is shared between the ranges by the flux of the matrix, which is not that of the system. The
report gives the uncertainty of the spectrum with the whole group in the lower range and in the upper one.
Sensitivities made with one spectrum for every incident energy lack the change of the mean spectrum with $\sigma_f$ and $\bar\nu$, and kika cannot tell.

## Validation

The tests below passed on 2027-01-01 unless marked.

- **Hand calculations.** One group, one reaction, $S = 0.1$, $C = 0.04$: $V = 0.004$;
  two groups and two reactions with a block-diagonal $C$: $V = 1.80625\cdot10^{-3}$ and
  each $V_k$ equal to its hand value; one group, two reactions with correlation 0.5:
  $V = 5.2\cdot10^{-3}$ and $V_\text{corr} = 1.2\cdot10^{-3}$. All to $10^{-10}$
  (`kika/UQ/tests/test_sandwich.py::TestSandwichFormulaBasic::test_hand_calculation_verification_simple`,
  `::TestSandwichFormulaBasic::test_hand_calculation_2x2_matrix`,
  `::TestSandwichFormulaBasic::test_hand_calculation_with_correlation`).
- **Contributions.** $\sum_k V_k$ and $V - V_\text{corr}$ agree to $10^{-10}$
  (`::TestContributionCalculations::test_contributions_sum_to_total`); Legendre-only and
  mixed cross-section and Legendre profiles propagate with both covariance types
  (`::TestSandwichFormulaLegendre::test_legendre_only_basic_propagation`,
  `::TestSandwichFormulaMixed::test_mixed_data_propagation`).
- **The bootstrap** equals the percentiles, mean and standard deviation of
  {eq}`eq-sandwich-bootstrap` drawn independently with the same seed
  (`::TestSandwichFormulaBasic::test_bootstrap_uses_additive_absolute_sensitivity_sigma`).
- **Selections.** MT 0 is excluded unless named
  (`::test_mt0_pseudo_total_is_excluded_from_uq`); with $\bar\nu$ total and components
  present, $V = 0.3^2 \cdot 0.0025$ in `"total"` mode and the sum of the component terms
  in `"components"` mode, to $10^{-9}$
  (`::TestNubarDoubleCounting::test_total_nubar_kept_components_dropped`,
  `::TestNubarDoubleCounting::test_components_mode_keeps_prompt_delayed`).
- **Alignment** (`kika/UQ/tests/test_alignment.py`): union alignment with
  inserted zeros and zero blocks recorded; eV covariance grids converted, a grid off by
  10 % at one boundary refused; an absolute block made relative,
  {eq}`eq-sandwich-relative`; each TSURFER alias refused under `"exact"` and applied under
  `"tsurfer"`; coverage after `missing="drop"` (0.5 of the keys, 0.25 of $\sum|S|$ in the
  test); collisions, duplicate blocks, single-precision asymmetry and material asymmetry.
- **The interval** holds the uncertainty of random covariances, complete ones with some blocks removed
  (`kika/UQ/tests/test_alignment.py::test_the_interval_holds_every_covariance_that_completes_what_is_given`). It is exact in a case of two groups
  (`::test_a_pair_not_given_leaves_an_interval_for_the_uncertainty`), and has no upper end without a variance
  (`::test_a_variance_not_given_leaves_no_upper_bound`).
- **The matrix of a nuclide** gives the variance and the marks of its own numbers, $s^\top C\,s$ to $10^{-12}$, with
  coefficients of both frames, beside another nuclide, and with the spectrum
  (`kika/endf/tests/test_nuclide_covariance.py::test_the_propagation_takes_the_matrix_and_its_marks`,
  `::test_the_propagation_takes_a_nuclide_beside_the_covariance_of_another`,
  `::test_a_sensitivity_to_the_spectrum_is_that_of_its_ranges`). The covariance between two nuclides adds what it should to the variance, to $10^{-9}$, and the result says which pairs have one
  (`kika/endf/tests/test_nuclide_pair_covariance.py::test_the_propagation_of_two_nuclides`). The tapes of a spectrum and of productions are refused
  (`kika/UQ/tests/test_alignment.py::test_a_spectrum_or_a_production_is_not_taken_for_the_cross_section`).
- **The ranges of the spectrum.** In systems made with a known importance, three spectra and random fissions, each range gets back the part of the neutrons that it makes, to
  $10^{-9}$, and its deviation, to $10^{-8}$, with the sensitivity constrained and without. The upper end of the interval is that of ranges that move together
  (`kika/UQ/tests/test_fission_spectrum.py`).
- **Against CALINS on a real case.** For the HEU-COMP-INTER-003-001 profile of the DICE
  database condensed to SCALE 44 groups, with the SCALE 6.2.3 44-group covariance library,
  $u$ is required to match a frozen CALINS value to $5\cdot10^{-10}$ absolute
  (`kika/benchmarks/tests/test_real_dice_scale44.py::test_real_dice_scale44_sandwich_and_ck_match_frozen_calins_reference`).
  It needs a DICE database in kika's schema and the SCALE 44-group COVERX file, and
  is skipped without them (passed 2026-10-20).

## Diagnostics

{py:func}`~kika.UQ.sandwich.sandwich_uncertainty_propagation` returns an
`UncertaintyResult`:

- `total_variance` ($V$) and `total_uncertainty` ($u$); `relative_uncertainty` is the same
  number as `total_uncertainty`, both relative; `response_value` ($R$) and
  `response_error` (the Monte Carlo uncertainty of $R$, not combined);
- `contributions`: per key, `variance_contribution` ($V_k$), `relative_contribution`
  ($V_k/V$), `uncertainty_contribution` ($\sqrt{|V_k|}$) and `auto_variance_contribution`
  ($A_k$); a Legendre key is shown as MT $4000 + \ell$. **A negative $V_k$** means
  correlations with other keys reduce the variance;
- `interval` and `complete`: see step 9. **`complete` false** means that $u$ is only that of what is given; `alignment_report.not_given` lists the
  pairs of keys that lack something, and `null_variance` the keys with a sensitivity and a variance of zero;
- `correlation_effects` ($V_\text{corr}$); `n_reactions`, `n_energy_groups`;
- `bootstrap_ci_low`, `bootstrap_ci_high`, `bootstrap_mean`, `bootstrap_std`,
  `bootstrap_n_samples`, `ci_level`. **A bootstrap interval that is wide compared with $u$** means
  the statistical uncertainty of the sensitivities matters for the answer;
- `alignment_report`: `aliases`, `dropped` and `missing_covariance`, `policy_exclusions`
  (keys removed by the filters, MT 0, MT 1, $\bar\nu$ and alias preference),
  `zeros_inserted`, `zero_covariance_blocks`, `assumptions` (unit conversions, blocks
  treated as relative, conversions from absolute, symmetrisations), and
  `parameter_coverage` and `sensitivity_coverage`, the fractions of the profile's keys and
  of its $\sum |S|$ that were kept. **Coverage below 1** means part of the response's
  sensitivity has no covariance and is missing from $u$.

## Implementation

- `kika.UQ.sandwich`: the profile selections, the rule, the contributions, the bootstrap.
- `kika.UQ.alignment`: parameter keys, grid checks, block normalisation, aliases,
  assembly and the report; `prepare_covariance` normalises the blocks once for several
  profiles on one grid.
- `kika.UQ.fission_spectrum`: the sensitivity to the spectrum of fission by range of incident energy.
- `kika.sensitivities.profile`: the format-neutral profile.
- `kika.cov.cross_section_covariance`, `kika.cov.multigroup.mg_legendre_covariance`: the
  covariance containers the blocks come from.
- `kika.endf.nuclide_covariance`, `kika.endf.nuclide_pair_covariance`: the matrices of a nuclide and of two.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual: Data Formats and Procedures for the Evaluated
  Nuclear Data Files ENDF/B-VI, ENDF/B-VII and ENDF/B-VIII*, Brookhaven National
  Laboratory (2023), doi:10.2172/2007538. Cited as ENDF-6: Ch. 33-34 (covariances of
  cross-sections and of angular distributions).
- D. G. Cacuci, *Sensitivity and Uncertainty Analysis, Volume I: Theory*, Chapman &
  Hall/CRC (2003): first-order (sandwich) uncertainty propagation.
- W. Wieselquist and R. A. Lefebvre (eds.), *SCALE 6.3.1 User Manual*, ORNL/TM-SCALE-6.3.1,
  Oak Ridge National Laboratory (2023), doi:10.2172/1959594: TSURFER (the alias table).
- B. Petillon, P. Arthur, R. Vuiart, V. Jaiswal and M. Brovchenko, "CALINS: a new ASNR
  software for sensitivity and uncertainty analysis in nuclear criticality safety
  evaluations", NCSD 2025, American Nuclear Society, 282-289 (2025),
  doi:10.13182/NCSD25-47777.
