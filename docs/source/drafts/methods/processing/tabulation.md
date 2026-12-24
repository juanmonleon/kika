# Tabulating secondary distributions for Monte Carlo

```{admonition} At a glance
:class: note
**Computes:** from the evaluated distribution of one product, the tables a Monte Carlo
code samples: normalised densities on lin-lin (or histogram) grids with their cumulative,
in $\mu$ and in $E'$, for angular distributions, energy spectra, Kalbach-Mann and
correlated energy-angle distributions.

**Applies to:** the model's distribution forms (`angularTwoBody`, `uncorrelated`,
`KalbachMann`, `energyAngular`, `angularEnergy`) as decoded from ENDF-6 (Evaluated Nuclear Data File) MF 4, MF 5, MF 6
and MF 15 or from GNDS (Generalized Nuclear Database Structure); neutron and photon products in the OpenMC HDF5 writer, and the
light charged particles as well for an ACE (A Compact ENDF) table; charged particles and recoils in the
heating.

**Entry points:** {py:func}`kika.processing.tabulation.tabulateDistribution`,
{py:class}`kika.processing.tabulation.TabulationContext`,
{py:class}`kika.processing.tabulation.TabulationOptions`,
{py:func}`kika.processing.tabulation.tabulateAngular`,
{py:func}`kika.processing.tabulation.tabulateEnergy`,
{py:func}`kika.processing.tabulation.tabulateKalbachMann`,
{py:func}`kika.processing.tabulation.tabulateEnergyAngular`,
{py:func}`kika.processing.tabulation.tabulateAngularEnergy`.

**Status:** experimental — since 0.5.0 (the products of an incident photon in the laboratory, the lists given twice and the second
look at the finished tables: not yet in a release).
```

## Background

An evaluation states the distribution of a secondary particle in the form the evaluator
chose: Legendre coefficients $a_\ell(E)$ for an angular distribution, a parametrised law
(evaporation, Madland-Nix) or a table for an energy spectrum, Kalbach-Mann parameters, or
a joint density in $(\mu, E')$ (ENDF-6 §4, §5, §6). A continuous-energy Monte Carlo code
samples tables: at each incident energy $E$, a density in $\mu$ or $E'$ that is linear (or
constant) between nodes, with its cumulative, so that a random number is inverted on the
cumulative directly. NJOY's ACER makes those tables for an ACE file, and OpenMC's HDF5
files carry the same ones (MacFarlane et al. 2017, ACER chapter). kika makes them on the
model, so the format writer only serialises them.

Throughout, $\mu$ is the cosine of the emission angle, $E'$ the outgoing energy (eV),
and an angular distribution in Legendre form is

$$
f(\mu) = \sum_{\ell=0}^{N} \frac{2\ell+1}{2}\, a_\ell\, P_\ell(\mu), \qquad a_0 = 1.
$$ (eq-tabulation-legendre)

## What it computes

For each incident energy of the evaluated form, one table $\{x_j, p_j, c_j\}$ in $x = \mu$
or $x = E'$: nodes $x_j$, a density $p_j \ge 0$ normalised to 1, and its cumulative
$c_j$, with $c_1 = 0$ and $c_n = 1$ (the model's `xs_pdf_cdf1d`). Between nodes the
density is linear (lin-lin) or constant (histogram). For a lin-lin table

$$
c_j = \frac{1}{Z}\sum_{l<j} \frac{(p_l + p_{l+1})(x_{l+1} - x_l)}{2}, \qquad
Z = \sum_{l<n} \frac{(p_l + p_{l+1})(x_{l+1} - x_l)}{2},
$$ (eq-tabulation-cdf)

and $p_j$ is the stated (or evaluated) density divided by $Z$; for a histogram the
interval area is $p_l(x_{l+1}-x_l)$. When the first $n_d$ points of a spectrum are
discrete lines (ENDF's ND), their weights come first in the cumulative and the continuum
follows: $c_j = \sum_{l\le j} w_l/Z$ over the lines, then the lines' total plus
{eq}`eq-tabulation-cdf` over the continuum, with $Z$ the sum of both.

The result is a new form under the `MonteCarlo` label, of the kind the evaluated one
maps to:

| evaluated | Monte Carlo |
|---|---|
| `angularTwoBody`, elastic (MT 2) | `angularTwoBody` of $\mu$ tables |
| `angularTwoBody`, a discrete level (MT 51-90, 600-648, 650-698, 700-748, 750-798, 800-848, 875-890) or MT 103-107, with a Q value | `uncorrelated`: $\mu$ tables and a level energy law |
| `angularTwoBody`, the light residual of another product (a recoil link) | `uncorrelated`: the partner's $\mu$ mirrored, and a level energy law; after a capture, $E'$ tables |
| `angularTwoBody`, a photon with a Q value (two-body capture) | `uncorrelated`: $\mu$ tables and a primary photon line |
| `uncorrelated` | `uncorrelated` of $\mu$ and $E'$ tables, or the law kept; a sum of weighted spectra becomes a mixture |
| `KalbachMann` | `KalbachMann` with $f$ as tables and $r$, $a$ on $f$'s grid |
| `energyAngular`, `angularEnergy` | `energyAngularMC`: $E'$ tables, and a $\mu$ table at each $E'$ |

## Method

### Refinement to a tolerance

A parametrised spectrum $f$, which can be evaluated anywhere, is refined
from a set of seed points. In each pass every open interval $[x_l, x_{l+1}]$ is tested at
$t = 1/4$, $1/2$ and $3/4$ of its width:

$$
\big| f(x_t) - \big[f(x_l) + t\,(f(x_{l+1}) - f(x_l))\big] \big|
\le r_\text{tol}\,|f(x_t)| + a_\text{tol}\,\max_j |f(x_j)|,
$$ (eq-tabulation-criterion)

where the maximum runs over every value computed so far. An interval that fails at any of
the three points gains the worst of them as a node, and its two parts stay open; the others are
closed. An interval narrower than four units in the last place of its ends is not split.
Refinement stops when no interval is open, and raises when the next pass would exceed
`maxPoints` (10 000 by default) nodes in one table, or after 100 passes (with the same message). A Legendre series has
its own criterion {eq}`eq-tabulation-legendre-criterion` and at most 40 passes, and raises where an
interval can no longer be split. The largest Legendre table of the neutron
evaluations of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 needs 2971 (Zr-91, the continuum neutron). The defaults are
$r_\text{tol} = a_\text{tol} = 10^{-3}$.

### Angular distributions

- **Legendre.** The series {eq}`eq-tabulation-legendre` is refined until its chord is
  within the tolerance of the density itself, minima included:

  $$
  \lvert \tilde p(\mu) - p(\mu) \rvert \le 0.6\, r_\text{tol}\, \max\big(p(\mu),\; 5\cdot10^{-9} P\big),
  $$ (eq-tabulation-legendre-criterion)

  with $P$ the integral of the positive part of the series. It is tested at a quarter, the
  half and three quarters of every panel, and a panel that fails is cut at the worst of
  them. The seeds are $\mu_j = -\cos(\pi j / (2N+4))$, $j = 0 \dots 2N+4$, for a series of
  order $N$: equal steps in angle, where a Legendre polynomial oscillates evenly. A series
  of order 0 or 1 is a straight line and gets the two ends.
- **Legendre: negative part.** The zeros of the series are the real eigenvalues of its
  companion matrix in $(-1, 1)$. They are only looked for where
  $a_0 \le \sum_{\ell\ge1}(2\ell+1)|a_\ell|$; elsewhere the density is positive, since
  $|P_\ell| \le 1$. The zeros are points of the table, with density 0, and the density is 0
  in the lobes where the series is negative, so the table is the positive part of the
  series, normalised. In a series with zeros the panels are also tested at $1/64$ and
  $63/64$, since next to a zero the relative error of a chord is largest at the zero. The
  integrals of the lobes are exact, from the antiderivative of the series.
- **Tabulated.** The stated points are kept. A table under another interpolation law is
  converted to lin-lin first ({doc}`../algebra/tabulated-functions`), within the same
  $10^{-3}$ of the density; a histogram stays a histogram.
- **Regions.** A distribution in two regions (ENDF LTT=3: Legendre below, tabulated
  above) is flattened into one list of incident energies. The boundary energy, which both
  regions state, keeps both functions: the region above at the boundary energy, the
  region below at the largest floating-point number under it. An ACE file has twelve
  digits, so there the region below is at the twelve-digit number under the boundary. The
  two laws mix over that width only ($10^{-5}$ to $10^{-4}$ eV in ACE), and a particle at the
  boundary energy takes the law above it whichever way the reader searches.
- **Isotropic.** An isotropic distribution stays isotropic and no table is written, since
  OpenMC samples $\mu$ uniformly where the angle is absent. Four cases carry an explicit
  two-point table, $p = 1/2$ on $[-1, 1]$ at $10^{-5}$ eV and 20 MeV: the elastic (MT 2), the
  two-body photon, the charged particle of a level or of MT 103-107, and the light residual of
  another product.

### Energy spectra

- **Tables** (MF 5 LF=1, MF 6 LAW=1 NA=0, MF 15): the stated points, normalised with
  {eq}`eq-tabulation-cdf`, histogram or lin-lin as stated, with their discrete lines. A table
  under another law is converted to lin-lin first, within $10^{-4}$ of the density whatever
  $r_\text{tol}$.
- **Photon lines with a continuum** (MF 6 LAW=1, $n_d > 0$). The number of lines and their
  energies can change between incident energies, and a primary line moves with the incident
  energy. ACE and HDF5 get different structures, each exact for its reader:

  - *ACE*: one law 4 whose tables all list the same lines in the same order, those of every incident
    energy, with probability 0 where the evaluation leaves one out. Two lines are the same when their
    energies are equal. A primary is known by its energy at zero incident energy, $E_0$ (the same
    primary within $10^{-4}$ of it), and stands at $E_0 + E\,A/(A+1)$. The continuum follows, histogram or lin-lin as stated. A table that has only
    lines, beside another with a continuum, takes the range of that continuum with density 0, because
    the reader scales between the ranges of both.
  - *HDF5*: one law 2 per line (LP=2 for a primary) and one law 4 for the continuum, each with its
    probability as a function of the incident energy.

  The continuum alone is normalised, so a reader mixes two of its tables with the weight $r$ of
  {eq}`eq-tabulation-incident-fraction`, where the spectrum mixes them with the share of the continuum in
  each too. Let $s_i$ and $s_{i+1}$ be the shares of the continuum at two incident energies. At a
  fraction $t$ of the interval the share is $s(t) = (1-t)s_i + t s_{i+1}$ and the second table
  weighs $w(t) = t\,s_{i+1}/s(t)$ in the continuum. Between $t = u$ and $t = v$ the cumulative of the
  spectrum is off by at most

  $$
  \Delta = \tfrac14\,|s(v) - s(u)|\,\big[w(v) - w(u)\big]\,D, \qquad
  D = \frac12\int |p_{i+1} - p_i|\,dx,
  $$ (eq-tabulation-continuum-apart)

  with $p$ the densities of the two continua over their own ranges scaled to $[0, 1]$, so that $D$ bounds the
  distance between their cumulatives. Where $\Delta$ passes $r_\text{tol}/2$ the interval is
  halved, with the exact mixture of both tables at its middle, until none does.
- **Maxwellian fission, evaporation and Watt** (LF=7, 9, 11): kept as laws; OpenMC samples
  them analytically.
- **General evaporation** (LF=5), which OpenMC does not sample:
  tabulated at the incident energies its parameters are given at. The seeds of
  $P(E'|E) = g(E'/\theta(E))/\theta(E)$ are $\theta(E)\,x_i$ over the
  abscissae $x_i$ of $g$, up to $E - U$; when $g$ is a histogram, the table is that
  histogram, $g$ evaluated at each interval's midpoint, because a lin-lin refinement of a
  step never converges. The table is then refined by {eq}`eq-tabulation-criterion`. At an incident energy below
  the law's support the spectrum is a histogram concentrated at $E' = 0$, on
  $[0, \max(10^{-9}E, 10^{-11}\text{ eV})]$.
- **Madland-Nix** (LF=12), which ACE has no law for and OpenMC does not sample: tabulated from its closed form
  (ENDF-6 §5.1.1.6), with the density within $r_\text{tol}$ relative down to $5\times10^{-9}$ of
  its peak. The upper end is where the spectrum has fallen by thirty decades. The
  density starts as $\sqrt{E'}$, so the seeds are $E' = 0$ and points in equal ratios down to
  where it is below that floor. Tables are added between the energies of $T_M(E)$ until the
  cumulative read by unit base is within $r_\text{tol}/2$ of the law's, tested at a quarter,
  the half and three quarters of each interval, which is halved where any of them fails.
- **Energy in the laboratory with the cosine in the centre of mass** (MF 5 with MF 4 in
  the centre of mass: O-18 of ENDF/B-VIII.1). ENDF-6 gives the energies of MF 5 in the laboratory
  whatever the frame of MF 4, and a transport code has one frame for both. The pair becomes
  a joint table in the laboratory, with the stated spectrum of $E'$ and, at each $E'$, the
  laboratory cosine of an emission isotropic in the centre of mass:

  $$
  \mu_\text{cm} = \frac{s\mu - V}{\sqrt{s^2 + V^2 - 2Vs\mu}}, \qquad
  p(\mu|E') \propto \left|\frac{d\mu_\text{cm}}{d\mu}\right|
  = \frac{s^2\,|s - V\mu|}{(s^2 + V^2 - 2Vs\mu)^{3/2}}, \qquad
  s = \sqrt{E'}, \quad V = \frac{\sqrt{E}}{A+1}.
  $$ (eq-tabulation-two-frames)

  Below $E' = V^2$ only $\mu_\text{cm} \le -\sqrt{1 - s^2/V^2}$ can occur. The other cosines are left out
  and the rest normalised. The report gives the share left out (at most 0.7 %). Incident energies
  are added by bisection.
- **Photon lines**: a discrete photon of energy $E_\gamma$ (ACE law 2, LP=0) and a primary
  photon (LP=2, which needs the target's mass ratio $A$; the emitted energy is then
  $E_0 + E\,A/(A+1)$, with $E_0$ from {eq}`eq-tabulation-primary`).
- **N-body phase space** and level energies are kept as laws.
- **Products listed twice** (MT 16 of H-2 in JENDL-5). The tape gives the two neutrons and the proton
  as LAW=7 tables, and gives them again above 20 MeV as a three-body phase space, LAW=6. Added up, as MF 6
  asks of its subsections, they are six nucleons, and three are there. Each list has by itself, over every interval
  between two energies of its yields, all the $A + 1$ nucleons or none. In an interval where only one is whole kika
  writes that one, and where both are, the one whose mean laboratory energies
  add up to $E + Q$. The report says so. The heating counts the same list. In that tape it is the LAW=7 list up to 20 MeV and the phase
  space above. The two laws are in different frames, and a reaction has one in a transport table, so
  the phase space becomes a joint table in the laboratory (ENDF-6 eq. 6.25):

  $$
  f(E', \mu) \propto \sqrt{E'}\,\left[E_\text{max} - \left(E^* + E' - 2\mu\sqrt{E^* E'}\right)\right]^{3N/2 - 4},
  \qquad E^* = \frac{E\,a_b}{(A+1)^2},
  \qquad E_\text{max} = \frac{a_t - a_b}{a_t}\left(\frac{A}{A+1}\,E + Q\right),
  $$ (eq-tabulation-phase-space)

  with $N$ bodies of total mass $a_t$, $a_b$ the mass of the product, both in neutron masses, and $E_\text{max}$ its
  largest energy in the centre of mass. It is zero where the bracket is negative. Incident energies are added by
  bisection.
- **A sum of weighted spectra** (ENDF NK > 1) becomes a mixture: one `uncorrelated` term
  per spectrum, each with the same angular tables and its own weight $p_k(E)$.

### Between incident energies

An evaluation gives tables at some incident energies and a law between them (the INT of
the ENDF-6 TAB2 record). A transport code has one law. At an incident energy $E$ between
$E_i$ and $E_{i+1}$ it takes the table $i+1$ with probability

$$
r = \frac{E - E_i}{E_{i+1} - E_i},
$$ (eq-tabulation-incident-fraction)

the table $i$ otherwise, and scales the sampled energy linearly from the range of that
table to the range at $E$, whose ends are interpolated with the same $r$ (MCNP 6.3.2 manual,
§2.4.3.5.4; OpenMC 0.16, `ContinuousTabular::sample`). That is unit-base interpolation,
INT=22, and those tables are written as they are. The other laws are turned into tables
that this reading reproduces:

- **Linear at a fixed $E'$** (Cartesian, INT=2): the tables of a region get one common range
  of $E'$, with zero density where a table had none. Unit base between two tables with
  the same ends is Cartesian interpolation.
- **Constant** (INT=1): each table is written again just below the next incident energy, at
  the largest floating-point number under it (the twelve-digit number under it in ACE).
- **Linear in $\ln E$** (INT=3): tables are added between $E_i$ and $E_{i+1}$, equally spaced
  in $\ln E$, each one the stated mixture of the two. With $n$ parts of ratio
  $\rho = (E_{i+1}/E_i)^{1/n}$ and $u = \ln\rho$, the cumulative read between two of them
  differs from the stated one by at most

  $$
  \frac{D}{n}\left[\frac{1}{u}\ln\frac{\rho - 1}{u} - \frac{1}{u} + \frac{1}{\rho - 1}\right],
  \qquad D = \frac12\int |p_{i+1} - p_i|\,dx .
  $$ (eq-tabulation-incident-logarithm)

  The bracket is the largest distance between $\ln E$ and its chord in one part, and $D$ bounds
  the distance between the two cumulatives. $n$ is the smallest number that brings the
  product to $r_\text{tol}/2 = 5\times10^{-4}$.

INT=2 is Cartesian in MF 5, in MF 15 and for the photons of MF 6. ENDF-6 does not admit it for
MF 6 LAW=1, where some evaluations write it all the same. There kika reads every
particle, neutron, charged or residual, by unit base, and the report counts the products.

A distribution in several regions of incident energy, each with its law, becomes one list of
tables. Where two regions end in different tables at their common energy, the one below is
moved just under it, as for angular regions.

### Discrete-level and two-body kinematics

A neutron emitted from a discrete level of a two-body reaction gets no $E'$ table: its
energy follows from the Q value of the level, with its sign:

$$
E_\text{th} = -\frac{A+1}{A}\,Q, \qquad m = \left(\frac{A}{A+1}\right)^2, \qquad
E' = m\,(E - E_\text{th}) \ \text{(centre of mass)}.
$$ (eq-tabulation-level)

For an isomeric target the levels below the isomer have $Q > 0$: $E_\text{th}$ is then
negative and the neutron gains energy. ACE law 3 and the level law of OpenMC's HDF5 store
$E_\text{th}$ and $m$ and evaluate {eq}`eq-tabulation-level`, so they take a negative
$E_\text{th}$ as it is.

A light charged particle of mass $m_b$ (in neutron masses) follows the same law (ACE law
33) with

$$
m = \frac{A\,(A+1-m_b)}{(A+1)^2}.
$$ (eq-tabulation-level-charged)

$m_b$ is the mass the evaluation states: the AWP of the product's MF 6 subsection, or the
particle's mass in the model when there is no such subsection. When neither exists it is a
constant of kika.

When the residual is itself a light particle (the triton of He-3(n,p), the alpha particle of
Li-6(n,t)), the evaluation gives it as the recoil of its partner (MF 6 LAW=4). It leaves
at $-\mu$, so its table is the partner's with the cosine reversed, and its energy is
{eq}`eq-tabulation-level-charged` with its own mass.

A **primary photon** is written as a line with the constant

$$
E_0 = B - \frac{B^2}{2(A+1)\,m_nc^2},
$$ (eq-tabulation-primary)

where $B$ is the binding energy released (EG of MF 12 with LP=2, or the Q value for a
two-body photon) and $m_nc^2$ the neutron rest energy: the photon's energy is what the
recoil of the residual leaves. An energy stated for the photon itself (the AWP field of
MF 6 LAW=2) is kept as it is. A line has one constant and one slope, so it is exact at low
incident energy and approximate above; the report gives its largest error and the Doppler
half width that a line leaves out.

The **light residual of a capture** (the deuteron of H-1, the alpha particle of He-3)
receives in the centre of mass

$$
T = \sqrt{k^2 + M_r^2} - M_r, \qquad k = \frac{s - M_r^2}{2\sqrt s}, \qquad
s = (A+1)^2 m_n^2 + 2 A m_n E,
$$ (eq-tabulation-capture-residual)

with $c = 1$, $M_r$ the residual's mass and $k$ the photon's momentum. $T$ is quadratic in the photon's
energy (1.3 keV for the deuteron at thermal energy), so no level law describes it. It is
written as one energy per incident energy (a histogram $2\times10^{-6}$ wide, relative to $T$), at
the incident energies that keep a straight line within $10^{-3}$ of {eq}`eq-tabulation-capture-residual` (39 for H-1 and 14 for He-3
in ENDF/B-VIII.1).

### Kalbach-Mann

The spectrum $f(E'|E)$ (ENDF MF 6 LAW=1 LANG=2) becomes normalised tables with their
discrete lines. The pre-compound fraction $r$ (not the $r$ of
{eq}`eq-tabulation-incident-fraction`) is read on the outgoing energies of $f$ with its
own law (lin-lin or histogram, constant outside its range), and so is the slope $a$ when the
evaluator gives it. When only $r$ is
given (NA=1, as in every Kalbach-Mann record of ENDF/B-VIII.1), the slope comes from
Kalbach's systematics (Kalbach 1988; ENDF-6 §6.2.3.2), at the table's incident energy
and at each outgoing energy taken as the emitted energy $\epsilon$:

$$
\begin{aligned}
e_a &= \frac{E\,A_t}{A_t + A_p} + S_a, \qquad
e_b = \frac{\epsilon\,(A_r + A_b)}{A_r} + S_b,\\
X_1 &= \frac{\min(e_a, 130)\,e_b}{e_a}, \qquad
X_3 = \frac{\min(e_a, 41)\,e_b}{e_a},\\
a &= 0.04\,X_1 + 1.8\times10^{-6}\,X_1^3 + 6.7\times10^{-7}\,M\,m\,X_3^4,
\end{aligned}
$$ (eq-tabulation-kalbach)

energies in MeV, with $A_t$, $A_p$, $A_r$, $A_b$ the mass numbers of target, projectile,
residual and emitted particle, $M = 1$ for an incident neutron, and Kalbach's $m = 1/2$ for an
emitted neutron, 1 for a proton, deuteron, triton or helium-3 and 2 for an alpha. The
separation energies $S_a$ (projectile from the compound) and $S_b$ (emitted particle
from the compound) are Kalbach's mass formula (her eq. 4) minus the break-up energy of
the light particle (ENDF-6 Appendix H). As in OpenMC's implementation, mass numbers
are used for the masses and natural carbon is taken as C-12.

Where $f$ is lin-lin a transport code interpolates $a$ between the outgoing energies. Where
$f$ is a histogram it uses one slope over the whole interval, while
{eq}`eq-tabulation-kalbach` grows across it. The mean cosine of the Kalbach density is
$r\,(\coth a - 1/a)$, so the slope $a_l$ written for the interval $[E'_l, E'_{l+1}]$ is the one
that keeps the interval's mean cosine:

$$
\coth a_l - \frac{1}{a_l} = \frac{1}{E'_{l+1} - E'_l} \int_{E'_l}^{E'_{l+1}}
\Big[\coth a(E') - \frac{1}{a(E')}\Big]\, dE',
$$ (eq-tabulation-kalbach-histogram)

by Gauss quadrature and Newton's method. If the joint distribution
({eq}`eq-tabulation-joint`) is still off by more than $r_\text{tol}/2$, the intervals that
contribute most are halved, with the same $f$ and $r$ in both halves.

An incident photon has another slope and another shape in $\mu$. Both are in
{doc}`photonuclear-tables`.

### Correlated energy-angle distributions

- **`energyAngular`** (MF 6 LAW=1 LANG=1, Legendre or tabulated in $\mu$ at each $E'$):
  at each $(E, E')$ the magnitude $f_0$ is $a_0$ of the Legendre node, or the integral of a
  tabulated node. The $E'$ table is $f_0$ on the outgoing energies, normalised by
  {eq}`eq-tabulation-cdf`. The $\mu$ table of a histogram, of a discrete line or of a node
  tabulated in $\mu$ is the node divided by $f_0$, tabulated as an angular distribution
  above; where $f_0 = 0$ it is isotropic. That of a Legendre node in a lin-lin table is
  {eq}`eq-tabulation-served`.
- **`angularEnergy`** (MF 6 LAW=7, $\mu$ outermost, laboratory frame): at each $E$ the
  outgoing grid is the union of the $E'$ grids of all the cosines $\mu_k$, and the joint
  density $f(\mu_k, E')$ is each cosine's table read on it with the interpolation law the
  evaluation states (zero outside its own range). The spectrum is
  $\int f(\mu, E')\,d\mu$ over the $\mu_k$, by the law stated between cosines, and the
  $\mu$ table at each $E'$ is the column $f(\mu_k, E')$, normalised over the $\mu_k$
  (isotropic where the spectrum is zero or there is one cosine). Where the $E'$ tables are
  histograms the result is a histogram too, and it is exact; where they are lin-lin the
  column is averaged by {eq}`eq-tabulation-served`. The result has $E'$
  outermost, the order OpenMC's correlated distribution requires.

**The $\mu$ table of a lin-lin node.** From a lin-lin table a transport code draws $E'$ from
the spectrum and then takes the $\mu$ table of one node, the nearer in cumulative
probability. Between two nodes it therefore changes table at the energy $E'_{l+1/2}$ where
half of the interval's probability is reached, and node $l$ serves
$[E'_{l-1/2}, E'_{l+1/2}]$. The table written for it is the average of the joint density
over those energies,

$$
p_l(\mu) = \frac{\int_{E'_{l-1/2}}^{E'_{l+1/2}} f(\mu, E')\, dE'}
{\int_{-1}^{1} \int_{E'_{l-1/2}}^{E'_{l+1/2}} f(\mu, E')\, dE'\, d\mu},
$$ (eq-tabulation-served)

exact because $f$ is linear in $E'$ there. The distribution of $\mu$ over the whole spectrum
is then the evaluation's. What remains is where in $E'$ each $\mu$ comes from, and it is
measured as the largest distance between two joint cumulatives,

$$
D = \max_{E',\,\mu} \left\lvert \int_{-1}^{\mu}\! \int_0^{E'}
\big[\tilde f(\mu', \epsilon) - f(\mu', \epsilon)\big]\, d\epsilon\, d\mu' \right\rvert
\Big/ \int_{-1}^{1}\! \int_0^\infty f\, d\epsilon\, d\mu',
$$ (eq-tabulation-joint)

with $\tilde f$ what the transport code draws. While $D > r_\text{tol}/2$, the intervals whose
own contribution is at least half of the largest are cut at their middle, where the density
is the interpolated one. The comparison is made at 101 cosines (four per interval of the
evaluation's for `angularEnergy`) and eight energies in each half of an interval, and asks
0.9 of the bound there.

### Negative densities

A truncated Legendre series can turn negative. With `negative="clip"` (the default) an
angular distribution is replaced by its positive part, cut at the zeros of the series
(above). In the other tables the nodes where the density is negative are set to zero. The
table is renormalised in both cases. With `negative="raise"` the table is refused.

### A second look at the finished tables

The refinement stops when its own probes pass. Before a table is handed over it is read again, as a
transport code reads it, and compared with the evaluation at the fractions 0.146, 0.382, 0.618 and
0.854 of every interval, which no probe uses:

- **Cosine tables of a Legendre series**, in MF 4 and at every outgoing energy of a correlated
  distribution: the density against the positive part of the series, normalised, within
  $r_\text{tol}$ (of the density, or of $5\times10^{-9}$ where it is smaller). In a correlated
  distribution that is lin-lin in $E'$, the series is the average over the energies the node serves,
  integrated again from the evaluation.
- **Correlated distributions**: the joint cumulative at nine cosines, the last one $\mu=1$, where it
  is the cumulative of the spectrum, within $r_\text{tol}/2$. This holds for the lin-lin series,
  for `angularEnergy`, for a Kalbach-Mann histogram whose slope comes from the systematics, for an energy in
  the laboratory with a cosine in the centre of mass, and for the phase space in the laboratory. The tables of an
  incident photon have their own reading ({doc}`photonuclear-tables`).
- **Madland-Nix spectra**: the density at the tables within $r_\text{tol}$ and the cumulative between
  them within $r_\text{tol}/2$.
- **A logarithmic law between incident energies** (INT=3): the cumulative between the tables,
  within $r_\text{tol}/2$.

A correlated table of an evaluation that is negative somewhere is allowed, on top of its limit,
the negative part it leaves out. That part is in the report.

A table over its limit raises `TableCheckError` and no file is written. The processing report gives, for each kind, how many tables were
read and the largest distance seen. That distance is what was found at those positions. It does
not bound the error between them.

The other tables are the evaluation's own points and are not compared.

## Conventions and choices

- **A spectrum is refined relative to its value and to its peak.** The absolute term of
  {eq}`eq-tabulation-criterion` is relative to the largest value of the table: a density a
  thousand times below its peak is not refined to 0.1 % of itself, which would put most
  points where almost no particle is emitted.
- **A cosine is refined relative to the density alone.** A point detector and a weight
  window use the density at one cosine, not the cumulative, so the minima count as much as
  the peak. With an absolute term of $10^{-3}$ of the peak, the density of ten reactions of
  C-12, Fe-56, U-238 and Pb-208 is off by up to a factor of 3.8 at densities above
  $5\cdot10^{-4}$, and {eq}`eq-tabulation-legendre-criterion` takes 1.8 times the points.
  NJOY 2016.78 refines at the midpoint to $2\cdot10^{-4}$ relative plus $10^{-6}$ and thins to
  $2\cdot10^{-3}$ plus $10^{-7}$ (`ptleg2`); FUDGE 6.14.0 refines to $0.8\cdot10^{-3}$ relative
  from $4(N-1)+1$ equal intervals and the roots; FRENDY 20241030 refines to $10^{-3}$ plus $10^{-10}$
  and thins to $10^{-3}$.
- **0.6 of the tolerance at the test points.** The chord can be worse between them. At 0.7
  the worst density of 71 624 series of the three libraries was off by $1.0\cdot10^{-3}$
  (Pa-233 of JEFF-4.0); at 0.6 it is under $r_\text{tol}$ with a margin (see *Validation*).
  One pass at that tolerance gives fewer points than a finer refinement followed by a
  thinning, and leaves nothing to check afterwards: the moments follow from the density.
- **Three test points per interval, not one.** A midpoint can sit on the chord by
  coincidence while the function bulges on both sides of it. With a midpoint-only test
  and three seeds, Fe-56's elastic at 1.438 MeV (ENDF/B-VIII.1) would keep $[-1, 0]$ as
  one segment, and the table's mean cosine would be $-0.031$ where $a_1 = -0.073$ (measured 2026-12-23);
  testing at a quarter, a half and three quarters closes that case (see *Validation*).
- **No Legendre form is written.** Neither ACE nor OpenMC's HDF5 has a Legendre form for
  an angular distribution: ACE has isotropic, 32 equiprobable bins and tabulated
  ($\mu$, pdf, cdf), and OpenMC reads tables. A table is also what a transport code
  samples directly, by inverting its cumulative, where a series that can turn negative
  would need rejection sampling.
- **The average over the energies a node serves, and few added nodes.** For LAW=7, NJOY
  2016.78 and FRENDY 20241030 write the density at the node, on the union of the outgoing
  energies of the cosines. That gives $D$ up to $6.0\times10^{-2}$ in N-14 (JENDL-5), and
  bringing it to $5\times10^{-4}$ takes 22 891 outgoing energies from 13 226. The average takes
  15 322 (see *Validation*). MCNP 6.3 and OpenMC 0.16 both take the table of the nearer node
  (MCNP manual §2.4.3.5.4.12), which is what the average is made for.
- **0.9 of the bound where it is compared.** The comparison looks at a few energies and cosines
  per interval, and the distance between them can be larger. With the margin it stays under
  $5\times10^{-4}$ on a finer comparison (see *Validation*).
- **A cumulative is what is compared, not the density at a midpoint.** A transport code draws
  from the tables, and a difference of the density at one energy says little when that energy
  holds little probability. Half of the tolerance is left for the $\mu$ tables themselves.
- **One slope per histogram interval keeps its mean cosine.** The slope of the lower edge,
  which NJOY 2016.78 and OpenMC 0.16 write, is always too small inside the interval, and $D$
  goes from $3.3\times10^{-3}$ to $1.3\times10^{-2}$ in six evaluations from C-12 to Yb-170.
- **The positive part, cut at the zeros.** A negative probability cannot be sampled, and
  the positive part is the law closest to the stated one that can. NJOY 2016.78 raises every
  value below $10^{-10}$ to $10^{-10}$ at the points of its table (`ptleg2`), so the shape next to a zero depends on where
  those points fall. With the zeros among the points the tolerance holds up to them, with 11
  to 37 % fewer points than bisection needs to approach them. The report says how large the
  negative part is; no size of it makes kika refuse the evaluation.
- **Stated tables keep their points.** A tabulated distribution is not re-gridded: the
  evaluator's points are what the evaluation asserts, and lin-lin interpolation between
  them is what the evaluation defines (after conversion of the law when it is not
  lin-lin).
- **Analytic spectra stay analytic where OpenMC samples them.** Tabulating a Maxwellian,
  evaporation or Watt spectrum would add points and an interpolation error to what the
  transport code computes exactly.
- **Kalbach's slope as OpenMC computes it.** The two approximations of OpenMC's
  implementation (mass numbers for masses, C-12 for natural carbon) are kept, so the
  slopes are those of OpenMC's own conversion of the same evaluation.
- **Both sides of a boundary between angular regions are kept.** ENDF states the
  boundary energy in both regions, and their densities may differ there. OpenMC finds the
  interval of an incident energy with a lower-bound search, so a repeated energy would
  select the law below at the exact boundary; moving the law below to the largest
  floating-point number under the boundary keeps both, and OpenMC and kika's own
  interpolation then both use the law above at and beyond the boundary. Only the
  processed table's coordinate moves; the evaluated form is not changed.
- **Tables carry the law between incident energies.** Neither file can state one
  between the cosine tables. For outgoing energies the sampling described in the MCNP manual does
  not use the INT the file gives, and OpenMC follows it only for a constant law in one region.
  NJOY 2016.78, FUDGE 6.14.0, FRENDY 20241030 and OpenMC's converter write the evaluation's
  tables and add no incident energy.
- **INT=2 in MF 6 depends on the product.** The format gives no meaning to it there, so the
  physics decides. The largest $E'$ of a particle grows with the incident energy, and the Cartesian
  mixture puts probability above it: more than $10^{-3}$ in 21.5 % of the intervals of neutrons and
  39.4 % of those of protons to alpha particles in ENDF/B-VIII.1, against 0.3 % and 0.4 % by
  unit base (kinematic limit at the middle of each interval, measured 2026-12-22). For photons,
  whose spectrum has features at fixed energies, a table left out is better predicted from its
  neighbours by the Cartesian mixture (median distance between cumulatives $1.21\times10^{-2}$, against
  $2.39\times10^{-2}$).
- **The same lines in every table of an ACE file.** MCNP interpolates line $k$ of a table with
  line $k$ of the next and asks for the same number in both (MCNP 6.3.2 manual, §2.4.3.5.4.4). In
  ENDF/B-VIII.1 the number changes in 5.1 % of the intervals. NJOY 2016.78 and FRENDY 20241030 also
  write the union of the lines, NJOY where no table already has them all.
- **A law per line in HDF5.** OpenMC 0.16 takes the lines of one of the two tables, so in a law 4 a
  primary line keeps the energy it has at one of the two incident energies: half-way it is off by up to 0.5 MeV
  (9.5 % of the line in Cu-65 of JENDL-5). It also moves a line slightly when the continuum is
  lin-lin. Law 2 has neither error. An ACE file of kika converted with OpenMC's API keeps both.
- **A primary line gains $A/(A+1)$ of the incident energy.** The format asks for a negative energy and
  does not say whether it includes that part. In ENDF/B-VIII.1 the ten evaluations with primaries
  include it. JENDL-5 (477 evaluations) and Bi-209 of JEFF-4.0 give one constant from
  $10^{-5}$ eV to 200 MeV, which is $E_0$. The balance of energy says so: in the capture of C-13 of JENDL-5 the photons
  carry $Q + E\,A/(A+1)$ within $10^{-3}$ up to 13 MeV when the primaries gain it, and half of it at 10 MeV
  when they stay fixed.
- **The Q value of a level keeps its sign.** OpenMC's Python converter takes $|Q|$
  (`LevelInelastic` from ENDF, version 0.16.0), which turns the energy gained from an
  isomeric target into a loss; NJOY 2016.78 and FRENDY 20241030 keep the sign, as kika
  does. ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 have 439 such levels. For the first level of
  Am-242m1 (ENDF/B-VIII.1, $Q = 48.6$ keV) a 1 MeV neutron leaves with 1.040 MeV in the
  centre of mass, and with $|Q|$ it would leave with 0.943 MeV.
- **The mass of a light product is the evaluation's.** Evaluations round it differently
  (some state the atomic mass), and {eq}`eq-tabulation-level-charged` divides the energy of
  the reaction with it, so the pair of products keeps the evaluation's own balance. Against
  one fixed set of masses the energy of the particle of a level moves by up to $2.7\times10^{-4}$ (the alpha
  particles of Be-7 in JENDL-5).
- **The recoil is taken from a primary photon.** ENDF-6 (File 12, LP=2) defines the photon's
  energy with that recoil subtracted; NJOY 2016.78 and FRENDY 20241030 write EG as it is.
  At zero incident energy the difference is 6.9 keV for H-2 and 1.1 keV for Cl-35.
- **The residual of a capture gets a table.** NJOY 2016.78 and FRENDY 20241030 give it the
  level law, which hands the residual its mass share of the Q value: 2.22 MeV for the
  deuteron of H-1 at thermal energy, where it has 1.3 keV.
- **Histograms in LAW=7 stay histograms.** ENDF/B-VIII.1 (Be-9), JEFF-4.0 (four evaluations)
  and JENDL-5 (23) state the outgoing energies of LAW=7 as histograms, and N-15 of JENDL-5
  some of the cosines as well. Reading them lin-lin moves the cumulative by up to 0.065 and
  the mean energy by 14 % for the neutrons of Be-9(n,2n) of ENDF/B-VIII.1.

## Limits and failure modes

- `ValueError` when a LAW=7 product mixes histograms and other laws in the outgoing energy
  at one incident energy, or states between cosines a law other than lin-lin or histogram.
- A primary photon and the residual of a capture are not exact at high energy. At 20 MeV the
  photon's mean laboratory energy is off by $2.6\times10^{-3}$ (He-3) and at 150 MeV by
  $1.7\times10^{-2}$ (H-2). The residual's is off by $2.4\times10^{-3}$ (H-1) and
  $1.9\times10^{-3}$ (He-3) at 20 MeV, because transport codes go to the laboratory without
  relativity.
- `ValueError` when a table would need more than `maxPoints` nodes (those added for the joint
  distribution included), when a density integrates to zero, when a series is zero, not finite or has no
  positive part, with `negative="raise"` and a negative density, when a primary photon has no mass
  ratio, and for an unknown `negative` policy.
- `TableCheckError` (a `ValueError`) when a finished table, read again, is farther from the
  evaluation than its tolerance.
- `TypeError` for a form with no tabulation (an angular distribution that is not
  `XYs2d`, `regions2d` or isotropic; an energy form outside the list above; a
  distribution kind outside the table above).
- `ValueError` for a cosine in the centre of mass with an energy in the laboratory when the cosine
  is not isotropic or the energy law is a table. No evaluation of the three libraries has one. Also
  at an incident energy where such a law has no outgoing energy.
- Products listed twice are written once only when each list has, at every energy, either all the nucleons or none, with
  constant yields. Anything else is left as the evaluation gives it. `HDF5FormatError` when the lists
  have different yields, when the reaction states no $Q$, or when one that is needed is neither a laboratory table with nodes at the energies where the
  choice changes nor a phase space. The report says which list is written, and how far each is from $E + Q$.
- `ValueError` for a phase space at an incident energy below its threshold.
- `NotImplementedError` for a neutron law beside a correlated one in an ACE reaction when it is not isotropic, or its energy is
  not a table: only an isotropic tabulated spectrum is rewritten as joint tables. No evaluation of the three libraries
  has one.
- `ValueError` for a law between incident energies with no tabulation: INT=4, 5, 13 to 15 and
  23 to 25, and INT=1 or 3 in a correlated distribution. No evaluation of ENDF/B-VIII.1,
  JEFF-4.0 or JENDL-5 has one. Also for a spectrum with lines and INT=3.
- `NotImplementedError` for Kalbach's systematics with a projectile other than a neutron or a photon,
  or an emitted particle heavier than an alpha.
- The OpenMC writer raises the `TypeError` and `ValueError` of this list as an `HDF5FormatError` (a
  `ValueError`) that names the reaction and the product.
- `None` (no Monte Carlo form) for a heavy recoil product, an `unspecified` or branching
  distribution, and a two-body product that is neither elastic, nor a discrete level or
  MT 103-107 with a Q value, nor a photon with a Q value. The OpenMC writer then leaves the product out
  and says so in the report.
- Corresponding points (INT=12) between incident energies are not kept: the tables are the
  evaluation's, and the transport code reads them by unit base. The report counts the products
  (F-19 and Si-28, Si-29 and Si-30 in ENDF/B-VIII.1 and JEFF-4.0).

## Validation

In `kika/processing/tabulation/tests/test_tabulation.py`:

- `test_refine_reaches_the_tolerance`: $e^x$ on $[0, 5]$ refined at
  $r_\text{tol} = 10^{-4}$, $a_\text{tol} = 0$ is reproduced lin-lin within
  $2\times10^{-4}$ (relative) at 10 001 points.
- `test_a_legendre_series_of_order_one_is_two_points`.
- `test_a_legendre_table_is_within_the_tolerance_of_its_series`: four positive series,
  among them one of order 40 and the Fe-56 elastic at 1.438 MeV, within $10^{-3}$ of the
  density at 20 001 cosines.
- `test_a_negative_legendre_series_gives_its_positive_part_between_its_zeros`: the same for
  two series that turn negative, zero where the series is negative, and the size of the
  negative part.
- `test_histogram_cdf_and_discrete_lines`: two lines and a histogram continuum, with the
  weights and the cumulative of {eq}`eq-tabulation-cdf`.
- `test_angular_regions_retain_both_sides_of_a_boundary`: two regions sharing an energy
  keep both laws, the lower one just under the boundary, and the mean cosine survives
  the HDF5 encoding; `test_angular_boundary_coordinates_match_openmc_lower_bound_without_source_edits`:
  OpenMC's lower-bound search selects the same law as kika's interpolation at and around
  the boundary, to $10^{-14}$, and the evaluated form is unchanged.
- `test_photon_lines.py`: the same lines in every table; the laws of the HDF5 file against the table
  of the ACE file at 61 incident energies, probabilities to $10^{-14}$ and cumulative to
  $5\times10^{-4}$, at a fixed energy and by unit base.
- `test_evaporation_table_from_a_law`: every table of a general evaporation is
  normalised, starts at 0, ends at 1 and is monotone.
- `test_a_level_gives_the_neutron_its_centre_of_mass_energy`: {eq}`eq-tabulation-level`
  against the energy left in the centre of mass, for a negative and a positive Q value.
- `test_a_level_shares_the_energy_with_the_stated_mass_of_the_particle`:
  {eq}`eq-tabulation-level-charged` against momentum conservation, with a stated mass and
  without one.
- `test_two_body.py`: the capture photon and residual against conservation of
  four-momentum, the mirrored cosine for a series, a lin-lin table and a histogram, the
  two bodies of a level sharing the available energy, and the products of Li-6.
- The light products of He-3 and Li-6 (ENDF/B-VIII.1) in a written ACE table: law 33
  has the constants of the table published with the library to its seven digits.
- `test_angle_energy_keeps_the_laws_the_evaluation_states`: the mean energy and cosine of a
  LAW=7 product with histograms, with lin-lin tables and with a histogram in the cosine.
  In written ACE tables, Be-9 of ENDF/B-VIII.1 and JEFF-4.0 and N-15 of JENDL-5 reproduce the
  evaluation's cumulative, mean energy and mean cosine to $2\times10^{-12}$.
- `test_kalbach_slope_is_of_order_one_and_grows_with_the_emitted_energy`: the systematic
  slope is finite and increases with the emitted energy (no comparison with OpenMC).
- `test_kalbach_mann_gets_a_slope_on_f_grid`: $a$ is computed on $f$'s outgoing grid.
- `test_energy_angular_legendre_becomes_mc`: a Legendre `energyAngular` becomes valid
  $E'$ and $\mu$ tables.
- `test_a_series_in_the_outgoing_energy_keeps_the_joint_distribution` and
  `test_a_kalbach_histogram_keeps_the_joint_distribution`: what a transport code draws from
  the tables against the stated density, integrated by quadrature, within $6\times10^{-4}$ in
  the joint cumulative (the $\mu$ tables' own error included).
- `test_a_negative_correlated_density_is_reported`.

Every table is within its tolerance between the cosines where it was checked too. The series
of the MF 4 sections of 152 evaluations of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 (at most 40
positive series per section, 71 624 in all, up to order 60) were compared with their tables at 63
cosines inside every interval: the largest relative error of the density is $8.6\times10^{-4}$, for a
tolerance of $10^{-3}$ (measured 2026-12-22).

The joint distribution of {eq}`eq-tabulation-joint` was computed with a second reader of the
ENDF-6 tape, separate from kika's, at two to eight times the energies and cosines kika
compares (measured 2026-12-22). The bound is $5\times10^{-4}$. $D$ is the largest of all the incident energies, first with the density or
the slope at the node:

| law | evaluation | tables | $D$, node | $D$, kika | outgoing energies stated | written |
|---|---|---|---|---|---|---|
| `energyAngular` | Fe-56, ENDF/B-VIII.1 | 492 | $3.0\times10^{-2}$ | $4.5\times10^{-4}$ | 31 484 | 31 577 |
| `energyAngular` | U-235, ENDF/B-VIII.1 | 437 | $1.2\times10^{-2}$ | $4.4\times10^{-4}$ | 52 422 | 52 583 |
| Kalbach-Mann, histogram | Nb-93, ENDF/B-VIII.1 | 382 | $1.0\times10^{-2}$ | $4.3\times10^{-4}$ | 19 408 | 19 423 |
| Kalbach-Mann, histogram | Mo-95, JEFF-4.0 | 663 | $1.3\times10^{-2}$ | $4.4\times10^{-4}$ | 28 469 | 28 502 |
| `angularEnergy` | H-2, JEFF-4.0 | 53 | $1.2\times10^{-2}$ | $3.4\times10^{-4}$ | 5 985 | 6 026 |
| `angularEnergy` | N-14, JENDL-5 | 173 | $6.0\times10^{-2}$ | $4.4\times10^{-4}$ | 13 226 | 15 322 |
| `angularEnergy` | O-16, JENDL-5 | 174 | $3.7\times10^{-2}$ | $4.5\times10^{-4}$ | 13 087 | 14 991 |
| `angularEnergy` | Pb-205, JENDL-5 | 336 | $5.0\times10^{-3}$ | $4.4\times10^{-4}$ | 46 330 | 46 440 |

(intervals, not energies, in the Kalbach-Mann rows).

In `test_incident.py`, tables read as a transport code reads them, against the stated law between
incident energies: the Cartesian law on histograms and lin-lin tables to $10^{-12}$, a constant law, and a logarithmic one over ratios of 1.5, $10^3$ and
$10^9$ of the incident energy, within $5\times10^{-4}$.

In `test_two_frames.py`, the spectrum and the cosine of {eq}`eq-tabulation-two-frames` in one table,
to $5\times10^{-4}$. The six reactions of O-18 of ENDF/B-VIII.1, against a reader that
shares no code with kika (measured 2026-12-22): joint cumulative within $4.6\times10^{-4}$ at and between the tables, and
mean energy within $8.7\times10^{-4}$. Read all in the centre of mass, their mean energy was 2.7 to
5.7 % high.

The same file reads the phase space of {eq}`eq-tabulation-phase-space` for a neutron of H-2(n,2n) between 20 and 200 MeV as a
transport code does: its mean energy and its mean momentum along the beam are within $10^{-3}$ of the exact ones at each incident energy
written.
The choice between two lists is in
`kika/hdf5/tests/test_restated.py::test_the_list_whose_energies_add_up_is_written_at_each_energy`.

The Madland-Nix spectra of the evaluations that have them, against the formula computed with SciPy
(measured 2026-12-22): between two tables, at nine energies, the cumulative is within
$4.1\times10^{-4}$ and the mean energy within $9.3\times10^{-4}$; at the tables, the density is within
$9.5\times10^{-4}$ above $5\times10^{-9}$ of its peak, the cumulative within $1.5\times10^{-4}$ and the
mean energy within $1.8\times10^{-4}$. Am-241 and Am-243 of ENDF/B-VII.1 state 55 energies each and
get 83 tables of 927 to 931 points.

On evaluations, the same reading at three energies inside every interval, against a reader
that shares no code with kika (measured 2026-12-22). $D$ is the largest distance between cumulatives, with
the tables as stated and with those written:

| law | evaluation | intervals | $D$, as stated | $D$, written |
|---|---|---|---|---|
| INT=3, elastic | Xe-130, ENDF/B-VIII.1 | 34 | $8.8\times10^{-3}$ | $4.2\times10^{-4}$ |
| INT=3, elastic | Lu-175, ENDF/B-VIII.1 | 30 | $1.1\times10^{-2}$ | $4.7\times10^{-4}$ |
| INT=3, elastic | Lu-176, ENDF/B-VIII.1 | 30 | $1.1\times10^{-2}$ | $4.2\times10^{-4}$ |
| INT=2, photons | N-14, ENDF/B-VIII.1 | 31 | 0.80 | $7\times10^{-16}$ |
| INT=2, capture photons | Xe-130, ENDF/B-VIII.1 | 36 | $1.5\times10^{-2}$ | $7\times10^{-16}$ |
| INT=1, neutrons | N-15, JEFF-4.0 | 37 | 0.93 | $6\times10^{-16}$ |
| INT=1, photons | C-12, JENDL-5 | 21 | 0.37 | $6\times10^{-16}$ |

The photon spectra with lines of six evaluations, in the ACE and HDF5 files that kika writes at 293.6 K, each read as its
transport code reads it, against a reader of the tape that shares no code with kika (measured 2026-12-22): at the stated
incident energies and at three between each two.

| evaluation | spectra with lines | ACE, continuum | HDF5, continuum |
|---|---|---|---|
| Cl-37, ENDF/B-VIII.1 | 71 | $1\times10^{-12}$ | $3.5\times10^{-4}$ |
| Cu-65, ENDF/B-VIII.1 | 47 | $3\times10^{-12}$ | $3.6\times10^{-4}$ |
| Pt-190, ENDF/B-VIII.1 | 8 | $1\times10^{-12}$ | $3.9\times10^{-4}$ |
| C-13, JENDL-5 | 55 | $1.5\times10^{-9}$ | $3.1\times10^{-4}$ |
| O-17, JENDL-5 | 124 | $1\times10^{-12}$ | $4.7\times10^{-4}$ |
| Cu-65, JENDL-5 | 179 | $2\times10^{-12}$ | $4.2\times10^{-4}$ |

The columns are the largest distance between the cumulatives of the continuum, per photon. In both
files the probability of a line is within $5\times10^{-13}$ and its energy within $1.9\times10^{-6}$ (the
figures the tape gives a primary line with).

In `test_check.py`, the second look passes sound tables and refuses a cosine table without three of
its points, two tables exchanged, the cosines of another outgoing energy, a spectrum tilted by 1 %, a
wrong Kalbach slope and a missing incident energy. Over 60 evaluations of
ENDF/B-VIII.1, JEFF-4.0, JENDL-5 and ENDF/B-VII.1 (measured 2026-12-23) it read 267 062 cosine tables, 8910 joint
tables, 166 Madland-Nix tables and 327 intervals of incident energy with INT=3 or Madland-Nix. None
was over its limit, and the largest distances were 0.90, 0.91, 0.91 and 0.92 of it.

Every table in these tests is checked to start at 0, end at 1, be monotone and have a
non-negative density. The OpenMC writer's contract checker rejects a file whose
cumulative does not end at 1
(`kika/hdf5/tests/test_contract.py::test_a_bad_cdf_is_caught`).

## Diagnostics

The conversion report passed in the {py:class}`kika.processing.tabulation.TabulationContext`
receives, per reaction and product, an `approximated` entry
for every angular distribution of an `angularTwoBody` or `uncorrelated` form that is
negative somewhere, and for every correlated one: at how many incident energies, at how many of them the negative part is
above $10^{-3}$ of the integral, and the largest one with its energy. It is worth reading: the
tables differ from the evaluation by that much. For the spectra with a negative density it gives the
number of tables. The second look at the finished tables leaves `tableChecks` in the report: for each
kind (`cosine`, `spectrum`, `joint`, `incident`), how many tables were read and the largest distance. The ACE writer counts the distributions that change at one incident
energy, and names the energies. In the OpenMC writer
({py:func}`kika.hdf5.processing.processSuite`, step 4), any other product with no distribution or with a
multiplicity that is not a function is listed as `lost`, with the reason, and is not written. A
distribution that cannot be tabulated stops the processing, with the reaction, the product and
the reason: no file is written without it.

## Implementation

- Translated from OpenMC: Kalbach's slope systematics in
  `kika.processing.tabulation.kalbach` (`kalbachSlope`). The licence page lists them with their notices ({doc}`/license`).
- Following another code's routine, without its code: the discrete-level laws
  (`openmc/data/reaction.py`) and the re-sorting of `angularEnergy` to outgoing energy outermost
  (`topfil` of NJOY's ACER). The rest is kika's own or the ENDF-6 manual's.
- `kika.processing.tabulation.tables`: the options, the refinement, normalisation and
  cumulative, the negative-density rule.
- `kika.processing.tabulation.angular`: Legendre and tabulated $P(\mu|E)$, regions.
- `kika.algebra.legendre`: the values of a Legendre series (a native kernel when it is built,
  NumPy otherwise), its zeros and the integrals of its lobes; `kika.algebra.refine`: the
  refinement of the cosine.
- `kika.processing.tabulation.energy`: $P(E'|E)$ tables, parametrised laws, single photon lines.
- `kika.processing.tabulation.photon_lines`: photon spectra with lines, as one table and as one
  law per line. `kika.hdf5.neutron_encode` asks for the second when it writes the file.
- `kika.processing.tabulation.kalbach`: Kalbach's slope systematics and the slopes of a
  histogram.
- `kika.processing.tabulation.joint`: the average over the energies a node serves and the
  added nodes.
- `kika.processing.tabulation.incident`: the law between incident energies.
- `kika.processing.tabulation.two_frames`: an energy in the laboratory with a cosine in the centre
  of mass, and the phase space in the laboratory.
- `kika.hdf5.restated`: products listed twice.
- `kika.processing.tabulation.correlated`: Kalbach-Mann, `energyAngular`, `angularEnergy`, and an isotropic spectrum
  as joint tables (`isotropicEnergyAngular`).
- `kika.processing.tabulation.distribution`: the dispatch on the evaluated form, the
  level kinematics.
- `kika.processing.tabulation.check`: the second look at the finished tables.
- `kika.processing.tabulation.boosted`: the products of an incident photon in the laboratory, with its integrals compiled in
  `_boosted_native.c` ({doc}`photonuclear-tables`).
- `kika.processing.tabulation.two_body`: the primary photon, the residual of a capture and
  the mirrored cosine.
- `kika.hdf5.processing` (step 4 of {py:func}`kika.hdf5.processing.processSuite`) calls the
  dispatch for every neutron and photon product, with the discrete lines of
  the MF 6 record; a missing distribution of MT 2, or of a neutron or light charged particle from a
  discrete level, is taken as isotropic in the centre of mass, and a multiplicity they do not state is the
  one the MT implies; an isotropic photon gets an explicit
  two-point histogram over the reaction's energy range. `kika.processing.heating` uses the
  same dispatch for charged particles and recoils. The chain is {doc}`processing-chain`.

## References

- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: ACER.
- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §4 (MF 4), §5 (MF 5), §6 (MF 6; §6.2.3.2 Kalbach-Mann), Appendix H.
- C. Kalbach, "Systematics of continuum angular distributions: Extensions to higher
  energies", *Physical Review C* 37, 2350-2370 (1988), doi:10.1103/PhysRevC.37.2350.
- J. A. Kulesza (ed.), *MCNP Code Version 6.3.2 Theory & User Manual*, LA-UR-26-23119,
  Rev. 1, Los Alamos National Laboratory (2026): §2.4.3.5.4.
- P. K. Romano, N. E. Horelik, B. R. Herman, A. G. Nelson, B. Forget and K. Smith,
  "OpenMC: A state-of-the-art Monte Carlo code for research and development", *Annals of
  Nuclear Energy* 82, 90-97 (2015), doi:10.1016/j.anucene.2014.07.048.
