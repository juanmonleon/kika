# Averaging cross-sections over the unresolved resonance range

```{admonition} At a glance
:class: note
**Computes:** the infinitely dilute average elastic, capture and fission cross-sections
of the unresolved resonance range at 0 K, from the average resonance parameters of
MF 2 (LRU=2), with the width-fluctuation averages integrated exactly over
$\chi^2$ width distributions of real degrees of freedom.

**Applies to:** an unresolved range of an incident-neutron model suite (ENDF-6 cases A,
B and C, LSSF=0 or 1, or the equivalent GNDS data), as part of the reconstruction of
{doc}`resonance-reconstruction`.

**Entry points:** through {py:func}`kika.endf.reconstruction.reconstruct_endf` and
{py:func}`kika.processing.resonances.reconstruct_suite`; the width-fluctuation averages alone are
{py:func}`kika.processing.resonances.fluctuations.width_products`.

**Status:** experimental — since 0.5.0.
```

```{versionchanged} unreleased
The parameters are evaluated at every energy, also where a law for the cross-sections is
declared; ENDF parameter tables are read lin-lin; the width-fluctuation integrals run on fixed
panels with the balance as the promise; a competitive width rising from zero opens at the
competing threshold (`CHANGELOG.md`, *Changed results*).
```

## Background

Above some energy the resonances of a nucleus overlap or are too close to be resolved
by experiment, and an evaluation states only their statistics (ENDF-6 Ch. 2, LRU=2):
for each spin sector $(\ell, J)$ a mean level spacing $D_{\ell J}(E)$, average partial
widths $\bar\Gamma_{x}(E)$ for the neutron, capture, fission and competitive channels,
and the number of degrees of freedom $\nu_x$ of the $\chi^2$ distribution each width is
assumed to follow (AMUN, AMUG, AMUF, AMUX). The neutron width is given reduced, as
$\bar\Gamma_n^0$. Case A states constant parameters and no fission, case B constant
parameters with fission widths tabulated on an energy grid, case C every parameter
tabulated on an energy grid with its interpolation law INT.

The cross-section averaged over many resonances, for a flux that the resonances do not
depress (infinite dilution), follows from averaging the single-level formulas over the
distributions of the widths. Because a width appears in the numerator and in the total
width of the denominator, the average of $\Gamma_n\Gamma_x/\Gamma$ is not the ratio of
average widths: the width-fluctuation correction is this difference. MF 3 holds a
background in the range; with LSSF=1 it already holds the dilute average itself, and the
MF 2 parameters are there only for self-shielding.

## What it computes

Input: the unresolved range of the model (its spin groups, parameter functions, radius
policy and interpolation conventions) and the target mass ratio $A$ and spin $I$. Output,
at an energy $E$ of the range, the resonance contributions $\sigma^\text{res}_x(E)$ for
MT 2, 18 and 102 and their sum, which are added to the MF 3 background as in
{doc}`resonance-reconstruction` and tabulated to the same tolerance. With $k$, $\beta =
\pi/k^2$ and $g_J$ as in {eq}`eq-resonance-reconstruction-kinematics`,

$$
\begin{aligned}
\sigma_x(E) &= 2\pi\beta \sum_{\ell, J} \frac{g_J}{D_{\ell J}}\, Q_{nx}^{\ell J},
\qquad x = \gamma, f,\\
\sigma_n(E) &= 4\beta \sum_\ell (2\ell+1)\sin^2\varphi_\ell
+ 2\pi\beta \sum_{\ell, J} \frac{g_J}{D_{\ell J}}
\Big(Q_{nn}^{\ell J} - 2\bar\Gamma_n^{\ell J}\sin^2\varphi_\ell\Big),
\end{aligned}
$$ (eq-unresolved-resonances-sigma)

with $\sigma_t = \sigma_n + \sigma_\gamma + \sigma_f$ and the width-fluctuation averages

$$
Q_{nc}^{\ell J} = \left\langle \frac{\Gamma_n \Gamma_c}{\Gamma_n + \Gamma_\gamma + \Gamma_f + \Gamma_x} \right\rangle ,
$$ (eq-unresolved-resonances-q)

the average over independent widths $\Gamma_y = \bar\Gamma_y\,\chi^2_{\nu_y}/\nu_y$ of
the sector. The competitive width enters the denominator only.

## Method

**1. Parameters at $E$.** $D_{\ell J}(E)$ and every $\bar\Gamma_y(E)$ are evaluated from
their own functions: a constant (also an ENDF table of one value, whatever its node), a GNDS
function with the law it declares (a step between its regions is kept with both one-sided
values), or an ENDF table read lin-lin (a node stated twice with the same values is one node;
twice with different values is refused). A competitive width that is zero at one node and
not at the next is zero up to the lowest threshold of the competing reactions in MF 3 (the
reactions and the threshold of {doc}`probability-tables`) and lin-lin from there to the
next node. A table that stops short of an edge of the range
is carried to that edge by its outer interval read past its end, as NJOY does (`terp1` on
the outer interval), and the energy grid of the cross-sections gains the edge as a node, as
NJOY's `rdf2un` adds EL and EH; a preparation note says so. A table with nodes outside the
range is interpolated over all its nodes, and only EL, the nodes inside and EH seed the
energy grid, as NJOY's `rdf2u2` keeps only the nodes in the range; a preparation note names
the nodes left out. The physical average neutron
width is

$$
\bar\Gamma_n^{\ell J}(E) = \nu_n\,\bar\Gamma_n^{0,\ell J}(E)\,\sqrt{E}\;\frac{P_\ell(k a_c)}{k a_c},
$$ (eq-unresolved-resonances-neutron-width)

with $E$ in eV, $P_\ell$ from {eq}`eq-resonance-reconstruction-recurrence` and $a_c$ the
channel radius ($P_\ell/\rho$ is the ENDF $V_\ell$: 1, $\rho^2/(1+\rho^2)$, ...). A width
the model marks as physical is used as it is. The factor $\nu_n$ is ENDF-102's
(Appendix D); RECONR's `unfac` returns $V_\ell$ multiplied by AMUN, the same product.

**2. Radii.** The phase radius $a_\varphi$ is AP($E$) when the range has NRO=1, else AP;
the channel radius $a_c$ follows NAPS: 0, the mass formula
{eq}`eq-resonance-reconstruction-mass-radius` with the target mass in amu (the AWRI of the
sector's block times the neutron mass); 1,
$a_\varphi$; 2, the constant AP (with a warning, as ENDF-6 defines NAPS=2 for resolved
ranges). The radius of a resolved range is never used here.

**3. Width-fluctuation averages.** With $1/\Gamma = \int_0^\infty e^{-t\Gamma}\,dt$ and
the Laplace transforms of the $\chi^2$ distributions, every average reduces to one
integral. Let $\mathcal{F}$ be the channels with $\nu_y > 0$ (fluctuating),
$\theta_y = 2\bar\Gamma_y/\nu_y$, and $\Gamma_\text{fix}$ the sum of the widths with
$\nu_y = 0$ (fixed). Then

$$
\begin{aligned}
Q_{nc} &= \bar\Gamma_n\bar\Gamma_c \int_0^\infty
\frac{e^{-t\Gamma_\text{fix}}\prod_{y\in\mathcal{F}}(1+\theta_y t)^{-\nu_y/2}}
{(1+\theta_n t)^{[n\in\mathcal{F}]}\,(1+\theta_c t)^{[c\in\mathcal{F}]}}\,dt ,
\qquad c \ne n,\\
Q_{nn} &= \bar\Gamma_n^2\Big(1+\frac{2}{\nu_n}\Big) \int_0^\infty
\frac{e^{-t\Gamma_\text{fix}}\prod_{y\in\mathcal{F}}(1+\theta_y t)^{-\nu_y/2}}
{(1+\theta_n t)^{2[n\in\mathcal{F}]}}\,dt ,
\end{aligned}
$$ (eq-unresolved-resonances-laplace)

where $[\cdot]$ is 1 when the condition holds and 0 otherwise (for $\nu_n = 0$ the factor
$1 + 2/\nu_n$ is replaced by 1, and $\theta_n$ does not enter). The integrals are computed in $s = \ln t$, after scaling
all widths by the largest, by adaptive quadrature (relative tolerance $2\cdot10^{-12}$) on
fixed panels of 4 units from $s = -40$ to $s = -\ln\Gamma_\text{fix}$ (to $+40$ when no
width is fixed), plus the two infinite ends. Below $s = -40$ the integrand is under
$e^{s}$, so that end holds less than $4.3\cdot10^{-18}$; past $-\ln\Gamma_\text{fix}$ the
fixed width cuts it off doubly exponentially. Each integral must report an error below
$10^{-10}$ of its value, but that is the quadrature's own estimate, not a bound (see
*Conventions and choices*). What the evaluation guarantees is that the averages conserve
the entrance width,

$$
\Big\lvert \sum_c Q_{nc} \big/ \bar\Gamma_n - 1 \Big\rvert \le 2\cdot10^{-10},
$$ (eq-unresolved-resonances-balance)

the sum running over all channels, competitive included; otherwise the evaluation
raises. The balance checks the sum, not how it is shared among channels, so it gives no
bound for each average; their accuracy was measured (see *Validation*). Two limits are
exact: a sector whose only non-zero width is the neutron one has
$Q_{nn} = \bar\Gamma_n$, and a sector with every $\nu_y = 0$ has $Q_{nc} = \bar\Gamma_n
\bar\Gamma_c/\sum_y\bar\Gamma_y$.

**4. Energy dependence.** How $\sigma$ varies between parameter energies depends on what
the data declare:

- **No interpolation law** (case A, or a model group without one): $\sigma$ is computed
  at every energy the tabulation asks for, from the interpolated parameters.
- **A law for the cross-sections** (case B, INT=2; case C, the INT of its J-states):
  $\sigma$ is computed as above, at every energy the tabulation asks for, from the
  interpolated parameters. The declared grid only seeds the tabulation: its nodes; in every
  panel $(a, b)$ wider than a factor 1.26, the points of RECONR's standard grid (13 a decade
  from 10 eV to 8.5 MeV: 1.0, 1.25, 1.5, 1.7, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.2, 8.5)
  from $a + a/1000$ up to $b$; and, in a panel wider than a factor 3 where that grid adds no
  point or leaves more than a factor 3 at either end, $\lceil 10\log_{10}(b/a)\rceil + 1$
  nodes equally spaced in $\ln E$. Every step of a parameter or radius table
  becomes a node with both one-sided values. All sectors must share one law and one grid.
- **Per-sector conventions** (a model with an explicit aggregate policy, which GNDS and
  kika's GNDS extensions can state and ENDF cannot): each sector's terms are tabulated on
  its own grid with its own law and summed (seeded only with the factor-3 fill, not RECONR's
  grid; a sector with no law is evaluated at every energy), and the potential term
  $4\beta\sum_\ell(2\ell+1)\sin^2\varphi_\ell$ is either computed continuously or
  tabulated with its own law.

**5. LSSF=1.** The resonance contribution is zero at every energy of the range: MF 3
already holds the dilute cross-section. The parameters are not evaluated, and nothing is
added.

**6. Tabulation.** The range is one or more segments of the material's grid (cut at its
boundaries, at histogram steps and at parameter jumps), seeded with the nodes above, and
refined and verified exactly as in {doc}`resonance-reconstruction`. At the boundary with
the resolved range the right-hand region owns the point and the jump is kept.

## Conventions and choices

- **Real degrees of freedom.** $\nu_y$ may be any non-negative real number; it is not
  rounded to an integer, and the integral is computed for it directly, with no
  fixed-point quadrature table. $\nu_y = 0$ means a width that does not fluctuate.
- **Fixed panels in $s$, and the balance as the promise.** The quadrature's error
  estimate is not reliable on long intervals in $s$: with a single interval up to
  $-\ln\Gamma_\text{fix}$, the capture average of an ENDF/B-VIII.1 Ar-36 row
  ($\bar\Gamma_n = 7.64$ eV with $\nu_n = 1$, $\bar\Gamma_\gamma = 0.639$ eV fixed) was
  $4.1\cdot10^{-9}$ off its closed form under an estimate of $1.3\cdot10^{-12}$, and with
  one more cut at $s = -40$ an ENDF/B-VIII.1 Sm-149 row
  ($\bar\Gamma_n/\bar\Gamma_\gamma = 1.87$) was $1.2\cdot10^{-11}$ off under
  $6.3\cdot10^{-13}$ (measured 2026-12-08). Panels of 4 units leave no such row in the
  measurements of *Validation*, and make the unresolved tabulation of the LSSF=0 ranges of
  ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 37 % slower; these averages take 96 % of its time
  (measured 2026-12-08). The estimate is still required, but what is promised is
  what is checked independently of it, the balance of {eq}`eq-unresolved-resonances-balance`:
  it caught the Ar-36 error, diluted by $Q_{n\gamma}/\bar\Gamma_n = 0.059$ to
  $2.4\cdot10^{-10}$. NJOY 2016.78 (`gnrl`), FRENDY 20241030
  (`calc_width_fluctuation_factor`) and FUDGE 6.14.0 (`getFluctuationIntegrals`) use one
  ten-point table with integer $\nu$ and no error estimate. That table, evaluated here on
  the Ar-36 row (not a run of those codes), gives a capture average $7.1\cdot10^{-4}$ high
  and a balance off by $2.3\cdot10^{-8}$ (measured 2026-12-08); NJOY and FRENDY process the tape. The panels
  matter only where a single interval misses: elsewhere the averages move by at most
  $4.9\cdot10^{-13}$.
- **Capture in cases A and B is fixed** ($\nu_\gamma = 0$): these cases state no AMUG; FUDGE does
  the same.
- **Parameters are interpolated, not cross-sections**, also where a law for the
  cross-sections is declared. ENDF-102 section 2.4.2 recommends interpolating the
  cross-sections between nodes only where that agrees with interpolating the parameters
  to 1 %, and otherwise asks processing codes to refine with the parameters until it
  does. Most evaluations miss that 1 %: in ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, at the
  energies RECONR adds between nodes no more than a factor 3 apart, the median of each
  INT=2 tape's worst capture difference is 4.7 % (LSSF=0) and 5.7 % (LSSF=1), and 308 of
  329 tapes are off by more than 1 % (measured 2026-12-07). So the cross-section of the parameters is the target, and the
  tabulation reaches it to its tolerance. A grid that misses the 1 % is a defect of the
  evaluation, and kika reports it (Diagnostics): at the geometric midpoint of each interval
  of an LSSF=0 range's grid, 108 of the 194 such ranges with a law for the cross-sections
  in the three libraries are off by more than 1 % somewhere, 85 of 100 with INT=2 and 23 of
  94 with INT=5 (worst ENDF/B-VIII.1 Tb-160, capture 150 % off at 71 eV; measured
  2026-12-08). RECONR and FRENDY compute the cross-sections on a grid and interpolate them
  with INT: RECONR on the nodes and its standard grid in panels wider than 1.26, FRENDY on
  the nodes and a standard grid of 13 points a decade from 10 eV to 8.5 MeV. FUDGE evaluates
  the parameters on the nodes plus 13 points a decade where two are more than a factor 3
  apart, and refines until linear interpolation meets its tolerance.
- **ENDF parameter tables are lin-lin; INT is the law of the cross-sections.** ENDF-6
  defines INT for the cross-sections and leaves the parameters' law open. Each interior
  node of the 514 ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 ranges with INT=5 was left out and
  predicted from its neighbours (2026-12-07): lin-lin is closer for capture at 5 208 of
  9 757 nodes in gaps up to a factor 3, the INT at 1 920 (median error $7.0\cdot10^{-5}$
  against $4.0\cdot10^{-4}$), and at 213 of 277 in wider gaps, the INT at 49
  ($1.1\cdot10^{-5}$ against $2.9\cdot10^{-4}$; there the largest error is lin-lin's,
  $7.6\cdot10^{-2}$ against $3.6\cdot10^{-2}$). Fission does not separate the two laws
  (lin-lin closer at 658 nodes, the INT at 573), and per tape the worst capture error is
  smaller with lin-lin in 255 tapes and with the INT in 179. RECONR (`csunr2`) and FRENDY's
  dilute averages take the parameters lin-lin; PURR (`intr2`) and FUDGE follow the INT. GNDS declares a law per function and kika keeps it: a GNDS translation that
  writes the INT on the parameter curves, as FUDGE and kika's writer do, gives other
  cross-sections between nodes than its ENDF source, and the writer warns of it. The two
  laws differ by more than $10^{-3}$ in the dilute capture of 59 of the 94 LSSF=0 ranges
  with INT=5, up to 18 % (JEFF-4.0 Cm-247; measured 2026-12-08).
- **Competition only widens the denominator.** Its cross-section belongs to MF 3 (of its
  own MT), so no competitive resonance contribution is produced. FUDGE and FRENDY do the
  same.
- **A competitive width rising from zero opens at the competing threshold.** Between a node
  where $\bar\Gamma_x = 0$ and the next, where it is positive, the competing reaction opens,
  and below its threshold the channel is closed: $\bar\Gamma_x = 0$ there is kinematics, not
  an estimate. ENDF-102 (§2.4.2) says nothing on thresholds in the widths. Read lin-lin from
  the zero node, as NJOY RECONR does (`csunr2`, `terp1`), the width is positive below the
  threshold and lowers the capture and the fission. The threshold is the first point of MF 3
  before a nonzero value of the competing reactions, as PURR reads it; the probability tables
  use the same width, so their mean and the dilute average agree. A width the evaluator states
  below the threshold is kept. The rule moves the dilute capture by more than $10^{-3}$ in 12
  of the 197 LSSF=0 ranges of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, up to 16 % (ENDF/B-VIII.1
  Eu-156 at 22.4 keV, where $\bar\Gamma_x$ is 0 at 15 keV and 0.27 eV at 25 keV and MT 51
  opens at 22.7 keV; measured 2026-12-08). Between the threshold and the next node the
  lin-lin shape is kika's: the evaluation does not give one.
- **One potential term per $\ell$**, with the phase radius, whatever the number of $J$
  sectors of that $\ell$.
- **Negative results are kept**, whatever law the cross-sections declare;
  a per-sector policy that interpolates with a log law (INT=4, 5) values that are not all
  positive (or all zero) is refused.
- **The range's own target spin.** ENDF-6 states SPI per range; when the unresolved range
  states one that differs from the material's, $g_J$ uses the range's, as NJOY
  (`rdf2un`) and FUDGE do, with a note.
- **A stated $J$ that no coupling reaches is taken as stated.** Some evaluations give
  one effective $J$ per $\ell$ (for example $\ell = 0$ with $J = I$). In the unresolved
  range $J$ enters only through $g_J = (2J+1)/(2(2I+1))$, and NJOY (UNRESR, PURR) and
  FUDGE use the stated $J$'s $g_J$; kika does the same and notes it, where the resolved
  range refuses such a $J$.
- **Parameters short of a range edge are extended, not refused.** The outer interval
  and its law carry the table to the edge, which is what NJOY computes for the same file;
  FUDGE refuses it. The extension is the evaluator's last interval, not new physics, and
  the note in the report says where it was applied.
- **Parameters past a range edge are used, not refused.** A node outside the range still
  sets the parameters inside it by interpolation, as the evaluation states them; it only
  stops being an energy of the grid. NJOY (`rdf2u2`), FUDGE (`generateEnergyGrid`) and
  FRENDY keep only the nodes in the range too. Of the 1777 ENDF/B-VII.1, ENDF/B-VIII.0,
  ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 tapes with an unresolved range, three have such nodes,
  all in ENDF/B-VII.1: U-239 (100 eV, below 102.5 eV), Zr-90 (200 and 300 keV, above
  100 keV) and Sm-144 (540 keV, above 536 keV; census of 2026-12-10). Their dilute averages
  agree with RECONR's MT152 (NJOY 2016.78) at its 21, 13 and 56 nodes within
  $1.4\cdot10^{-4}$, $2.7\cdot10^{-3}$ and $1.9\cdot10^{-3}$, the largest in capture.

## Limits and failure modes

What this page computes is the infinitely dilute average at 0 K, which is what a transport
code needs where self-shielding in the range does not matter. Self-shielding is carried by
probability tables and Bondarenko factors (what NJOY PURR produces, MacFarlane et al.
2017), which kika computes from the same parameters at the temperatures asked for:
{doc}`probability-tables`. What is computed nowhere: a competitive cross-section from
MF 2; interference between the unresolved and resolved ranges; Bondarenko factors by NJOY
UNRESR's quadrature (the probability tables give them by sampling, as PURR does).

Refused (`UnsupportedResonanceError` or `ValueError`) while the range is prepared, before any
evaluation:

- a range without a radius policy (`missing-radius-policy`); an unknown NAPS;
- $\ell > 64$, or a $J$ that is not a non-negative multiple of 1/2; a width whose label
  and MT disagree;
- a duplicate $(\ell, J)$, sectors of one $\ell$ with different masses;
- a sector without a neutron width, a non-zero reduced $\bar\Gamma_n^0$ with $\nu_n = 0$,
  a channel that cannot be identified as neutron, capture, fission or competitive, a
  physical-width convention on a channel other than the neutron one, a negative $\nu$;
- a GNDS parameter function of a single point, functions whose regions overlap or leave
  gaps, an ENDF node repeated with different values; non-positive spacings or negative
  widths; an interpolation law outside INT=1-5, or a log law (INT=4, 5) on a GNDS parameter
  with a value that is not positive;
- a law for the cross-sections without a grid, or a grid without a law;
- sectors with different cross-section laws or grids and no aggregate policy;
- more than one unresolved range in MF 2 (the conversion then reports unsupported data).

Raised during the evaluation (`FloatingPointError`): a neutron penetrability that
underflows; a ratio of widths outside the floating-point range; a quadrature that does not
converge in 250 subintervals, or fails its error or balance check
({eq}`eq-unresolved-resonances-balance`); a cross-section that is not finite.

## Validation

The tests below passed on 2026-12-08, with the compiled integrand loaded.

- **Against a direct average.** The cross-sections of a sector with fixed capture,
  fission and competitive widths, for $\nu_n = 0.75, 1, 1.5, 2.4$, against an
  independent quadrature over the $\chi^2$ density of the neutron width (not a Laplace
  transform), relative $3\cdot10^{-10}$
  (`kika/processing/tests/test_unresolved.py::test_cross_sections_against_direct_gamma_average`).
- **Width-fluctuation averages.** 32 reference values from independent direct and
  Laplace calculations and closed forms, among them the Ar-36 and Sm-149 rows of
  *Conventions and choices*, relative $2\cdot10^{-12}$, with and without the compiled
  integrand (`kika/processing/tests/test_unresolved_fluctuations.py::test_independent_width_products`);
  invariance under scaling of all widths by $10^{-240}$ to $10^{240}$ and under
  permutation, $3\cdot10^{-12}$
  (`kika/processing/tests/test_unresolved_fluctuations.py::test_scaling_and_permutation`);
  the fixed-width limit, $10^{-15}$
  (`kika/processing/tests/test_unresolved_fluctuations.py::test_fixed_width_limit`);
  $\nu = 10^{12}$ tends to it, $3\cdot10^{-11}$
  (`kika/processing/tests/test_unresolved_fluctuations.py::test_large_real_nu_converges_to_fixed_widths`); the compiled integrand against
  Python, $3\cdot10^{-13}$
  (`kika/processing/tests/test_unresolved_fluctuations.py::test_native_quadrature_callback_matches_python_and_unavailable_binary`).
- **The panels, measured** (2026-12-08, compiled integrand). Against closed forms (for
  $\nu_n = 1, 2$ with every other width fixed): at most $5.4\cdot10^{-12}$ on 490
  constructed rows; at most $7.9\cdot10^{-12}$ on the 115 956 rows that have one, of
  130 214 taken from the 197 LSSF=0 unresolved ranges of ENDF/B-VIII.1, JEFF-4.0 and
  JENDL-5 (the 195 below and two of case A) at 20 energies a decade (the worst, Au-197,
  is the closed form's own accuracy); at most $1.3\cdot10^{-15}$ across ±0.1 % and ±5 %
  in $\bar\Gamma_n/\bar\Gamma_\gamma$ around the Ar-36 and Sm-149 rows. For the other
  rows there is no closed form: 2928 constructed ones agree to $3.7\cdot10^{-15}$ with
  the same integrand on panels from $s = -84$ at relative $2\cdot10^{-14}$, a reference of
  the same kind as the method (it meets the closed forms to $5.4\cdot10^{-12}$ where they
  exist); the 14 258 such corpus rows rest on the balance and the comparison below. On
  the 5 559 621 rows that the tabulation of those 197 ranges evaluates, the balance stays below
  $6.9\cdot10^{-15}$, and the averages differ from a single interval up to
  $-\ln\Gamma_\text{fix}$ by at most $4.9\cdot10^{-13}$ except on the Ar-36 row; that
  comparison says nothing of the piece past $-\ln\Gamma_\text{fix}$, which both share.
- **Interpolation.** With a law for the cross-sections declared, the values between
  nodes are those of the parameters, $10^{-14}$
  (`kika/processing/tests/test_unresolved.py::test_a_declared_sigma_law_evaluates_the_parameters_between_nodes`),
  and $2\cdot10^{-14}$ for every scalar law
  (`kika/processing/tests/test_unresolved_completion.py::test_every_scalar_sigma_law_evaluates_the_parameters`);
  a panel from 100 eV to 10 keV is seeded with RECONR's standard grid, 27 nodes at most a
  factor 1.25 apart
  (`kika/processing/tests/test_unresolved.py::test_wide_panel_seeds_take_reconr_standard_grid`);
  the ENDF case B reader declares INT=2 and the kernel evaluates the parameters
  (`kika/processing/tests/test_unresolved.py::test_case_b_reader_declares_sigma_law_and_kernel_evaluates_parameters`).
- **What is written, against the parameters.** On the 195 LSSF=0 unresolved ranges of
  ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 (measured 2026-12-08, default tolerances),
  the tabulated range was probed at 0.1, 0.25, 0.75 and 0.9 of every interval in $\ln E$
  and at its midpoint: the worst capture error of a tape is at most $5.0\cdot10^{-4}$
  (median $4.8\cdot10^{-4}$), total $4.7\cdot10^{-4}$, elastic $4.5\cdot10^{-4}$, fission
  $4.9\cdot10^{-4}$, and the run's own check stays at 0.41 of its budget, on 23 152 points.
  Interpolating the cross-sections with INT between the seed nodes misses the parameters
  by up to $8.6\cdot10^{-2}$ in capture (JEFF-4.0 Cm-247), with 185 of 193 tapes above
  $10^{-3}$, on 8.5 % fewer points (measured 2026-12-07, with the parameters read with the INT).
- **Ownership and conventions.** LSSF=1 adds nothing
  (`kika/processing/tests/test_unresolved.py::test_self_shielding_only_never_reconstructs_again`); MF 3 competition and LSSF in
  a full suite
  (`kika/processing/tests/test_unresolved.py::test_suite_assembly_retains_mf3_competition_and_lssf`);
  a competitive width rising from zero opens at the threshold of a competing MF 3 reaction
  (`kika/processing/tests/test_unresolved.py::test_reconstruction_opens_the_competitive_width_at_the_competing_threshold`);
  the resolved radius is never a fallback
  (`kika/processing/tests/test_unresolved.py::test_global_radius_is_never_a_urr_fallback`);
  mixed laws are refused
  (`kika/processing/tests/test_unresolved.py::test_mixed_sigma_conventions_are_not_resolved_by_the_last_group`);
  per-sector policies sum their terms and one potential
  (`kika/processing/tests/test_unresolved_completion.py::test_mixed_group_policies_sum_resonance_terms_and_one_potential`).
- **Irregular input taken as NJOY takes it.** A stated $J$ that no coupling reaches is
  used with its $g_J$
  (`kika/processing/tests/test_unresolved.py::test_an_effective_j_is_taken_with_its_statistical_factor`);
  a node stated twice with one value is one node
  (`kika/processing/tests/test_unresolved.py::test_a_repeated_node_with_one_value_is_one_node`);
  a table short of the region edge is carried there by its outer interval, whatever the INT
  (`kika/processing/tests/test_unresolved.py::test_a_table_short_of_the_region_edge_is_carried_by_its_outer_interval`);
  a table past both edges seeds the grid with EL, its inside nodes and EH, names the nodes
  left out, and interpolates over all its nodes
  (`kika/processing/tests/test_unresolved.py::test_a_table_past_the_region_edges_seeds_inside_and_interpolates_over_all_its_nodes`).
- **Boundaries and publication.** The resolved/unresolved boundary keeps its jump, and the
  result is published and reloaded
  (`kika/processing/tests/test_unresolved.py::test_rrr_urr_boundaries_and_native_publication`).

No test in this repository compares these averages with NJOY UNRESR at infinite
dilution. Against RECONR's dilute averages (MT 152 of its PENDF, NJOY 2016.78) at the
evaluation's nodes of 1159 tapes of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 (measured
2026-12-07), total and elastic agree within $9.1\cdot10^{-4}$ everywhere; capture has a
median difference of $3.7\cdot10^{-4}$ and a largest of $1.0\cdot10^{-2}$ (JEFF-4.0 Ti-50 at
2 MeV). The two causes were measured. NJOY's ten-point quadrature reproduces RECONR's
Ti-50 capture to seven figures ($6.117\cdot10^{-4}$ b), where an independent average over
the $\chi^2$ densities gives $6.055\cdot10^{-4}$ b, kika's value. And NJOY sets fission and
competitive widths below $10^{-8}$ eV to zero: Pa-233 of ENDF/B-VIII.1 and JEFF-4.0 states
GF near $10^{-9}$ eV, and RECONR's fission at 106.6 eV is $8.7\cdot10^{-10}$ b against
$1.175\cdot10^{-6}$ b from kika and from the independent average. RECONR and PURR cover only
$\ell \le 2$; ENDF/B-VIII.1 and JEFF-4.0 Fe-58 state $\ell = 3$, and RECONR's elastic there
is 14 222 b at 350 keV, where kika agrees with the independent average.

## Diagnostics

The reconstruction report ({doc}`resonance-reconstruction`) describes each unresolved
range in its resonance-range rows (case, LSSF, number of sectors and energies, and the
treatment: evaluation at every energy of the output grid, with the INT stated for the
cross-sections and not used, or the LSSF=1 note that MF 3 already holds the dilute
cross-section). `preparation_notes` records the stated law (not
used to interpolate) and the number of seed nodes, and the conventions applied ("real nu; fixed nu=0; competition only in total
width"). For an LSSF=0 range with a law for the cross-sections, the preparation also
interpolates the cross-sections of the parameters at the evaluation's nodes with that law
to the geometric midpoint of each interval and compares them with the parameters' own
there; where they differ by more than 1 % (ENDF-102 section 2.4.2), a `RuntimeWarning` and
a preparation note give the count of missing intervals per MT and the single worst
difference with its MT and energy
(`kika/processing/tests/test_unresolved.py::test_a_sigma_grid_that_misses_the_parameters_by_one_percent_is_reported`).
The check does not change what is written; the probability tables, which prepare the same
range again, skip it (`check_grid=False`). A caller of `PreparedResonances.evaluate` with a `diagnostics` dictionary also
receives `urr_max_quadrature_relative_error` (the largest relative error a quadrature
reported), `urr_max_width_product_balance_error` (the left side of
{eq}`eq-unresolved-resonances-balance`) and `urr_laplace_integrals` (how many integrals
were computed).

## Implementation

- `kika.processing.resonances.unresolved`: preparation (radii, parameter functions,
  conventions, the seeds of the tabulation), the cross-sections of
  {eq}`eq-unresolved-resonances-sigma`, and, for per-sector policies, their tabulation on the
  declared grids. The seeds (only the parameter nodes inside the range) and the filling of
  wide panels with RECONR's standard grid (`_sigma_nodes`) are adapted from RECONR's
  `rdf2u2` (NJOY 2016.78; see `NOTICE`); carrying a table to the range
  edge follows NJOY's `terp1`, read with `kika.algebra.evaluate.panel_value`. `opened_at` and `with_competition_opened` open a competitive
  width at the competing threshold, which the reconstruction of a suite reads from MF 3
  (`kika.processing.resonances.suite`) and the probability tables share.
- {py:mod}`kika.processing.resonances.fluctuations`: `width_products`, the integrals of
  {eq}`eq-unresolved-resonances-laplace`; its integrand has a compiled form in
  `kika.processing.resonances._rm_native`, used when loaded.
- `kika.endf.model_adapter.resonances`: the reading of cases A, B and C and of NRO, NAPS
  and LSSF into the model.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: Ch. 2 (unresolved parameters, LRU=2), App. D (unresolved
  cross-sections).
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: UNRESR, PURR.
- C. E. Porter and R. G. Thomas, "Fluctuations of nuclear reaction widths", *Physical
  Review* 104, 483-491 (1956): the $\chi^2$ width distributions.
- FUDGE 6.14.0 (Lawrence Livermore National Laboratory): `getFluctuationIntegrals`.
- FRENDY, release of 2024-10-30 (Japan Atomic Energy Agency): `calc_width_fluctuation_factor`.
