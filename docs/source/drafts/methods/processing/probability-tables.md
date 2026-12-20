# Computing unresolved-resonance probability tables

```{admonition} At a glance
:class: note
**Computes:** at each energy of the unresolved resonance range and each temperature,
probability tables of the total, elastic, fission and capture cross-sections: bands of
the total cross-section with their probabilities and conditional partial cross-sections,
stated as factors on the smooth cross-sections when the evaluation sets LSSF=1 and as
cross-sections scaled to the dilute average when it sets LSSF=0, with a statistical error
for every number of the table.

**Applies to:** the unresolved range (MF 2, LRU=2, LSSF=0 or 1) of an incident-neutron
model suite read from ENDF-6 or GNDS (LSSF is ENDF's self-shielding flag: 1 when MF 3
already holds the dilute cross-section); written to a PENDF as MF 2/MT 153, to an ACE file
as its unresolved tables and to an OpenMC HDF5 file as its `urr` tables.

**Entry points:** {py:func}`kika.processing.resonances.probability_tables.probabilityTables`
with {py:class}`kika.processing.resonances.probability_tables.ProbabilityTableOptions`;
through {py:func}`kika.endf.process_endf` (the `urr` stage of a
{py:class}`kika.endf.ProcessingPlan`) and {py:func}`kika.hdf5.processing.processSuite`.

**Status:** experimental — since 0.5.0.
```

```{versionchanged} unreleased
The lines of a ring are summed without a cut: broadened near a sample, to second order in the Doppler
width beyond, and from a Fourier series where the width is two level spacings or more. A sample that
comes out below zero is computed again (`CHANGELOG.md`, *Unreleased*).
```

## Background

In the unresolved resonance range an evaluation states the statistics of the resonances
and not the resonances themselves (ENDF-6 Ch. 2, LRU=2): for each spin sector
$(\ell, J)$ a mean level spacing $D$, average widths $\bar\Gamma_y$ of the neutron,
capture, fission and competitive channels, and the number of degrees of freedom $\nu_y$ of
the $\chi^2$ distribution each width follows. The infinitely dilute average cross-section
follows from these parameters by averaging over the width distributions
({doc}`unresolved-resonances`). It is the right cross-section only where the flux is not
depressed by the resonances. In a dense absorber the flux dips at every resonance, and the
reaction rate depends on how the cross-section is distributed around its average, not on
the average alone.

The probability-table method (Levitt 1972) carries that distribution. At an energy $E$ the
total cross-section, seen at random energies near $E$, is a random variable; its range is
cut into $M$ bands, and the table gives each band's probability $p_b$ and the mean total,
elastic, fission and capture cross-sections conditional on the total being in that band.
A Monte Carlo code samples a band at each collision and uses its cross-sections. The
distribution is obtained by drawing resonance ladders: sequences of resonances whose
levels have the statistics of the Gaussian orthogonal ensemble (GOE) and whose widths
follow the $\chi^2$ distributions of the evaluation (Porter and Thomas 1956), evaluated
with the multilevel Breit-Wigner elastic and single-level capture and fission, and Doppler
broadened. NJOY PURR (MacFarlane et al. 2017) does the same with Wigner's spacing
distribution and the single-level elastic; kika follows PURR's procedure elsewhere and
keeps its choices where they are choices.

The same bands give the Bondarenko self-shielding factor (Bondarenko 1964): with a
background cross-section $\sigma_0$ standing for the other nuclides of a mixture, the
flux-weighted cross-section of reaction $x$ relative to its dilute average.

## What it computes

Input: the unresolved region of the model with its target mass ratio $A$ and spin $I$,
the energies $E_i$ of the table, the temperatures $T$ (K), the smooth background
cross-sections at each $E_i$ (from MF 3), and the reactions that compete in the range.
Output, for each temperature, a `ProbabilityTables` of the model
(`kika.nuclear_data.model.processed_forms`): an array $(N_E, 6, M)$ over the $N_E$
energies and $M$ bands, holding for each band the cumulative probability and the total, elastic,
fission, capture and heating values, with the interpolation law between energies (2,
lin-lin), the two competition flags, `multiplySmooth` (true when the evaluation sets
LSSF=1 and the values are factors, false for LSSF=0 and cross-sections), and the
statistics of the table (`ProbabilityTableStatistics`).

At one energy, let $\sigma_x(\varepsilon)$, $x \in \{t, n, f, \gamma\}$, be the total,
elastic, fission and capture cross-sections of a ladder at the sample energy
$\varepsilon$, and let the $n_L$ ladders give $n_L N$ samples. With $\mathcal{B}_b$ the
samples whose total falls in band $b$, of number $N_b$,

$$
p_b = \frac{N_b}{n_L N},\qquad
\bar\sigma_{x,b} = \frac{1}{N_b}\sum_{s\in\mathcal{B}_b}\sigma_x(\varepsilon_s),\qquad
\bar\sigma_x = \frac{1}{n_L N}\sum_{s}\sigma_x(\varepsilon_s),\qquad
\phi_{x,b} = \frac{\bar\sigma_{x,b}}{\bar\sigma_x} .
$$ (eq-probability-tables-factors)

The table stores the cumulative probabilities $\sum_{b'\le b} p_{b'}$ and, per band, a value
for each reaction. With LSSF=1 the values are the factors $\phi_{x,b}$: a transport code
multiplies each by the smooth cross-section of its reaction at the collision energy (MF 3,
which already is the dilute average), and since $\sum_b p_b\,\phi_{x,b} = 1$ by construction
the table reproduces the smooth cross-section on average and carries only its distribution.
With LSSF=0 the values are cross-sections, which the transport code uses as they are: each
partial is scaled so that its mean is the dilute average of {doc}`unresolved-resonances`
plus its MF 3 background (below).

## Method

### Energies of the table

The table energies follow PURR's grid (`rdf2un`): the two ends of the range rounded to
seven significant figures and moved one unit of the seventh figure inward, the interior
energies of the declared parameter grid (the level-spacing energies of the first spin
sector, else the range's energy grid), and, in every gap between consecutive nodes wider
than a factor 1.26, the energies of NJOY's standard unresolved grid (78 energies from
10 eV to 8.5 MeV, about thirteen per decade) that lie inside the gap and more than 1 %
above the previous energy. PURR stops filling at 5 MeV; kika fills up to the end of the
range. A range whose
parameters are constant (no declared grid) is filled the same way over its whole span.

### Frozen parameters

At each table energy $E$ every sector's parameters are evaluated from their own functions
and then held fixed for the ladders. A parameter that ENDF tabulates on the evaluation's
nodes is interpolated lin-lin between them: the INT of its $J$-state is the law of the
cross-sections. A GNDS function is evaluated with the law it declares. A competitive width that is zero at one node and not at the next is a
channel opening between them: it is zero up to the lowest threshold of the competing
reactions (below) and lin-lin from there to the next node, not from the zero node, as in
the dilute cross-sections of {doc}`unresolved-resonances`. The
parameters are the spacing $D$, the average widths
$\bar\Gamma_n, \bar\Gamma_\gamma, \bar\Gamma_f, \bar\Gamma_x$ (the physical neutron width
from the reduced one as in {eq}`eq-unresolved-resonances-neutron-width`), the degrees of
freedom, the hard-sphere phase shift $\varphi_\ell$ at the phase radius, and
$g_J = (2J+1)/[2(2I+1)]$. With $k^2 = 2 m_n E\,[A/(A+1)]^2/\hbar^2$, the potential
cross-section is

$$
\sigma_\text{pot} = \frac{4\pi}{k^2}\sum_\ell (2\ell+1)\sin^2\varphi_\ell ,
$$ (eq-probability-tables-potential)

one term per $\ell$, taken from the first sector of that $\ell$. The radii and the
refusals are those of the dilute average ({doc}`unresolved-resonances`), whose
preparation is reused; for LSSF=1 the parameters are prepared all the same, since the
tables need them even where MF 3 already holds the average.

### Ladders

A ladder is abstract and spans PURR's sampled span, with PURR's constants eight times
larger: from $E_\text{low} = 10$ eV over
$0.9\,n_\text{max}\,D_\text{min} - 2\,n_\text{avoid}/\rho$, with $n_\text{max} = 8000$,
$n_\text{avoid} = 2400$, $D_\text{min}$ the smallest spacing of the sectors at $E$ and
$\rho = \sum 1/D$ the total level density. Every sector covers that span with its own row
of rings: ring $k$ holds the energies $[E_\text{low} + k\Lambda, E_\text{low} + (k+1)\Lambda)$,
with $\Lambda = 512\,D$, and its levels repeat with period $\Lambda$ on both sides of it. A ring's 512
levels come from four blocks of 128 GOE eigenvalues. The eigenvalues
$\lambda_1 < \ldots < \lambda_n$ of the $n \times n$ symmetric tridiagonal matrix with
diagonal $a_i \sim N(0, 1)$ and off-diagonal $b_k \sim \chi_{n-k}/\sqrt{2}$,
$k = 1, \ldots, n-1$, have the joint distribution of the GOE (Dumitriu and Edelman 2002).
With $n = 160$, each is unfolded by the semicircle law's level count,

$$
u(\lambda) = \frac{\lambda\sqrt{2n - \lambda^2} + 2n \arcsin\!\big(\lambda/\sqrt{2n}\big)}{2\pi} ,
$$ (eq-probability-tables-goe)

and the 129 central values give the 128 spacings of a block, scaled to a mean of one. Four independent
blocks in a row are the ring's spacings $s_1, \ldots, s_{512}$, and its levels are
at $E_\text{low} + k\Lambda + \Lambda\,\{u_0 + (s_1 + \ldots + s_{j-1})/\sum_i s_i\}$,
$j = 1, \ldots, 512$, with $u_0$ uniform on $(0, 1)$ and $\{\cdot\}$ the fractional part,
so the spacing that closes the ring is $s_{512}$. Rings are drawn independently, and each
resonance draws its widths independently, channel by channel:

- $\bar\Gamma_y \le 0$: the width is zero;
- $\nu_y = 0$: the width is $\bar\Gamma_y$ (it does not fluctuate);
- $\nu_y > 0$: $\Gamma_y = \bar\Gamma_y\,\chi^2_{\nu_y}/\nu_y$, drawn from the
  continuous distribution, integer $\nu$ or not.

The total width is $\Gamma = \Gamma_n + \Gamma_\gamma + \Gamma_f + \Gamma_x$; the
competitive width enters $\Gamma$ only. A resonance with $\Gamma = 0$ is dropped.

### Cross-sections at the sample energies

$N = 10\,000$ sample energies are drawn uniformly over the span. A sample in a ring of a
sector sees that ring's resonances and their images $E_r + j\Lambda$, $j \in \mathbb{Z}$, and no
other ring of the sector, so no sample sees the end of a ladder. With the Doppler width
$\Delta = \sqrt{4 k_B T E/A}$ (at the table energy $E$), each image of a resonance $r$ adds,
at every sample $\varepsilon$ of its ring,

$$
\begin{aligned}
\sigma_n &\mathrel{+}= \sigma_r^0\Big[\big(\cos 2\varphi_\ell - 1 + \tfrac{\Gamma_{n,r}}{\Gamma_r}\,y_r\coth y_r - \operatorname{Im} Q_r\big)\,\psi(x_r, \xi_r)
 + \big(\sin 2\varphi_\ell - \operatorname{Re} Q_r\big)\,\chi(x_r, \xi_r)\Big],\\
\sigma_\gamma &\mathrel{+}= \sigma_r^0\,\frac{\Gamma_{\gamma,r}}{\Gamma_r}\,\psi(x_r, \xi_r),\qquad
\sigma_f \mathrel{+}= \sigma_r^0\,\frac{\Gamma_{f,r}}{\Gamma_r}\,\psi(x_r, \xi_r),\\
\sigma_r^0 &= \frac{4\pi}{k^2}\,g_J\,\frac{\Gamma_{n,r}}{\Gamma_r},\qquad
x_r = \frac{2(\varepsilon - E_r)}{\Gamma_r},\qquad \xi_r = \frac{\Gamma_r}{\Delta},\qquad
y_r = \frac{\pi\Gamma_r}{\Lambda} ,
\end{aligned}
$$ (eq-probability-tables-mlbw)

with the free-gas Doppler line shapes of ENDF-6 App. D,

$$
\psi(x,\xi) = \frac{\sqrt\pi\,\xi}{2}\,\operatorname{Re} w\!\Big(\frac{\xi(x+i)}{2}\Big),\qquad
\chi(x,\xi) = \frac{\sqrt\pi\,\xi}{2}\,\operatorname{Im} w\!\Big(\frac{\xi(x+i)}{2}\Big),
$$ (eq-probability-tables-psi-chi)

where $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$ is the Faddeeva function; at $T = 0$,
$\psi = 1/(1+x^2)$ and $\chi = x/(1+x^2)$. Capture and fission are single-level
Breit-Wigner. The elastic is the multilevel Breit-Wigner one of the sector,
$(\pi/k^2)\,g_J\,\lvert 1 - e^{-2i\varphi_\ell}(1 + \mathcal{A})\rvert^2$ with
$\mathcal{A} = i\sum_s \Gamma_{n,s}/(E_s - \varepsilon - i\Gamma_s/2)$ over every resonance
$s$ of the ring and its images, written resonance by resonance so that each term still
broadens through $\psi$ and $\chi$. The cross terms of $\lvert\mathcal{A}\rvert^2$ go into
each resonance's
coefficients through

$$
Q_r = \sum_{s \ne r} \Gamma_{n,s}\,\frac{\pi}{\Lambda}\,
\cot\!\Big(\frac{\pi}{\Lambda}\big(E_s - E_r + \tfrac{i}{2}(\Gamma_r + \Gamma_s)\big)\Big) ,
$$ (eq-probability-tables-interference)

the sum over the other resonances of the ring and all their images in closed form; a
resonance's own images give the factor $y_r\coth y_r$. Together these leave a constant,
$-(\pi/k^2)\,g_J\,(\pi\sum_s\Gamma_{n,s}/\Lambda)^2$, added to the elastic of every sample
of the ring. The interference sum is closed over the ring and its images, and so is the sum of
a resonance's 0 K lines over its images,

$$
C_r(\varepsilon) = \sum_{j}\frac{\Gamma_r/2}{z_r - j\Lambda}
= \frac{\Gamma_r}{2}\,\kappa\cot(\kappa z_r) ,\qquad
z_r = \varepsilon - E_r + \tfrac{i}{2}\Gamma_r ,\quad \kappa = \frac{\pi}{\Lambda} ,
$$ (eq-probability-tables-far)

with $C_r = \chi - i\psi$ at 0 K. Broadening takes one of two forms, by the Doppler width.

- **$\Delta < 2D$ ($\Lambda/256$): lines and tails.** With $\Delta_\text{max}$ the largest width below
  $2D$ among the temperatures, the image of a resonance within $20\,\Delta_\text{max}$ of a sample adds
  its broadened line {eq}`eq-probability-tables-psi-chi`, and the other images of that resonance their
  0 K sum, $C_r$ less the 0 K line of that image. A resonance farther away adds $C_r$ and, up to
  $300\,\Delta_\text{max}$, the first term that broadening gives it,

  $$
  \frac{\Delta^2}{4}\,\frac{d^2 C_r}{d\varepsilon^2}
  = \frac{\Delta^2}{2}\,C_r\left(\kappa^2 + \frac{C_r^2}{(\Gamma_r/2)^2}\right) .
  $$ (eq-probability-tables-curvature)

  These sums are the same for every temperature, the last one up to its factor $\Delta^2$, so each
  further temperature costs its near lines only.
- **$\Delta \ge 2D$: the Fourier series of the ring.** The sum is periodic in $\varepsilon$ with period
  $\Lambda$, and broadening multiplies each of its harmonics by a Gaussian factor. Broadened, $C_r$ becomes

  $$
  C_r^{\Delta}(\varepsilon) = -\,i\,\frac{\Gamma_r}{2}\,\kappa\Big(1 + 2\sum_{n \ge 1}
  e^{-(n\kappa\Delta)^2}\,e^{2in\kappa z_r}\Big) .
  $$ (eq-probability-tables-fourier)

  The sums over the resonances, $\sum_r c_r\,\Gamma_r e^{-2in\kappa(E_r - i\Gamma_r/2)}$ with $c_r$ each
  reaction's coefficients, are computed once for all samples and temperatures. The series stops at the
  harmonic whose factor is $e^{-36}$: 489 harmonics at $\Delta = 2D$, 17 at $60D$.

With every term summed, at $T = 0$, this is the multilevel elastic of the ring: its coefficients
give the periodic amplitude squared to below $10^{-11}$ relative
(`test_the_multilevel_elastic_of_a_ring_is_its_periodic_amplitude_squared`). The sample's
cross-sections are then

$$
\sigma_n = \sigma_\text{pot} + \textstyle\sum_r(\ldots) + \sigma^\text{bg}_{2},\quad
\sigma_\gamma = \textstyle\sum_r(\ldots) + \sigma^\text{bg}_{102},\quad
\sigma_f = \textstyle\sum_r(\ldots) + \sigma^\text{bg}_{18},\quad
\sigma_t = \sigma_n + \sigma_\gamma + \sigma_f + \sigma^\text{bg}_c ,
$$ (eq-probability-tables-sample)

with $\sigma^\text{bg}_{\text{MT}}$ the smooth backgrounds below and $\sigma^\text{bg}_c$
the competition, each added with its sign. A sample whose resonance part comes out below
zero is computed again without the approximations of the sum. The new value is used if they explain the
difference; otherwise the calculation raises an error (*Conventions and choices*). A negative MF 3 background can take a
sample below zero, and such samples are counted and used as they are (*Conventions and
choices*). All temperatures use the same ladders and the same sample energies, so
the tables of different temperatures are correlated as PURR's are.

### Bands

The band boundaries come from the totals of the first $L_\text{min} = 16$ ladders
(`minimumLadders`), pooled and sorted, at each temperature; those ladders' samples are
held until the boundaries exist. With $N_\text{pool}$ the pooled sample count and
$n_e = \lfloor N_\text{pool}/(M - 8.24)\rfloor$, boundary $i = 1, \ldots, M-1$ is
the sorted total of rank $r_i$, where $r_1 = \max(\lfloor n_e/200\rfloor, 1)$ and
$r_{i+1} = r_i + \lfloor w_i n_e\rfloor$ with

$$
(w_1, \ldots, w_{M-2}) = \big(\tfrac{1}{40}, \tfrac{1}{10}, \tfrac{1}{4}, \tfrac{1}{2},
\underbrace{1, \ldots, 1}_{M-10}, \tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{10}, \tfrac{1}{40}\big) ;
$$ (eq-probability-tables-bands)

a boundary not above the previous one is set to the previous one times 1.05, and the last
band is open above. The nominal probabilities are therefore
$(\tfrac{1}{200}, \tfrac{1}{40}, \tfrac{1}{10}, \tfrac{1}{4}, \tfrac{1}{2}, 1, \ldots, 1,
\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{10}, \tfrac{1}{40}, \tfrac{1}{200})/(M - 8.24)$:
finer in both tails, where self-shielding lives. A sample of total $\sigma_t$ belongs to
the band $b$ with $t_{b-1} < \sigma_t \le t_b$. The samples of every ladder are then
accumulated in these fixed bands and {eq}`eq-probability-tables-factors` gives the table.
The cumulative probabilities are rounded to seven significant figures and the last is
set to 1, as ACER writes them (`acefc`). The heating row holds $10^6$ in every band, which
is how the official OpenMC files store PURR's unit factor.

With LSSF=0 each partial row is then scaled to the dilute average: with $\bar\sigma_x$ the
mean of the samples and $\sigma_x^\text{dil}$ the dilute average of the parameters at $E$,

$$
\sigma_{x,b} \to \bar\sigma_{x,b}\,\frac{\sigma_x^\text{dil} + \sigma^\text{bg}_x}{\bar\sigma_x},
\qquad x \in \{n, f, \gamma\},
$$ (eq-probability-tables-scaling)

and each band's total moves by what its three partials moved. This follows PURR's
renormalization of the tables to the computed infinitely dilute values (`purr`, after the
ladders).

### Backgrounds and competition

The smooth backgrounds follow PURR's reading of MF 3 (`rdf3un`), at each table energy
(the two ends nudged inward by a relative $10^{-6}$, where PURR uses $10^{-5}$):

- **LSSF=0.** $\sigma^\text{bg}_2$, $\sigma^\text{bg}_{18}$, $\sigma^\text{bg}_{102}$ are
  the MF 3 values of MT 2, 18 and 102, and
  $\sigma^\text{bg}_c = \sigma_1 - \sigma_2 - \sigma_{18} - \sigma_{102}$ from MF 3 (MT 1,
  or the sum of the exclusive reactions when the file has no MT 1). When MF 3 already
  holds the resonances (LRP=2, as a perturbation run's base tape writes it), the URR
  mean of the parameters is taken out of it first: added again to the ladders it would
  count twice, which puts the elastic and capture tables of Rh-103 of ENDF/B-VIII.1 at
  twice the dilute cross-section (measured 2026-10-18).
- **LSSF=1.** MF 3 already is the dilute average, so the partial backgrounds are zero.
  Only the competition is kept: the excess of the total over $\sigma_2 + \sigma_{18} +
  \sigma_{102}$ where it exceeds $10^{-6}$ of the total (PURR: $10^{-5}$), zero below the first energy with
  an excess, and zero everywhere when no reaction competes.

A reaction competes when the total exceeds elastic, fission and capture somewhere in the
range, and it is one of the MF 3 sections PURR reads, other than MT 1-4, 18, 19 and 102,
with its threshold below the top of the range; the threshold is the energy before the
first nonzero value of the section, as NJOY's `gety1` reads it. The competition flags follow
PURR (`rdf3un`): the
inelastic flag is the MT of the only competing level reaction (MT 51-91), 4 when there
are several, and $-1$ when there is none; the absorption flag is the MT of the only other
competing reaction, 0 when there are several, and $-1$ when there is none.

In a perturbation run the tables are computed once, on the unperturbed evaluation, and
shared by the samples. A sample perturbs MF 3 and not MF 2, so the tables' shapes do not
change; its cross-sections reach them through the smooth ones for LSSF=1 tables
(factors), and, for LSSF=0 tables (cross-sections, which a transport code does not
multiply), by scaling each band of MT 2, 18 and 102 by the sample's cross-section over
the evaluation's at that energy (shifting it by their difference when MF 3 is a
background).

### Statistical error

The ladder is the statistical unit: the samples of one ladder share its resonances and
are not independent, while different ladders are independent and identically distributed
given the bands. For every estimate $\theta$ of the table (each $p_b$, each
$\phi_{x,b}$, each band's share $p_b\phi_{x,b}$ of the dilute average, each Bondarenko
factor), let $\theta_{(i)}$ be the same estimate from the sums of all ladders but $i$,
with the bands held at their boundaries. The delete-one-ladder jackknife error is

$$
s_\theta = \sqrt{\frac{n_L-1}{n_L}\sum_{i=1}^{n_L}\big(\theta_{(i)} - \bar\theta_{(\cdot)}\big)^2},
\qquad \bar\theta_{(\cdot)} = \frac{1}{n_L}\sum_i \theta_{(i)} ,
$$ (eq-probability-tables-jackknife)

and infinite when $n_L < 2$. The Bondarenko factors are computed from the bands at the
backgrounds $\sigma_0$ of the options (1, 10, 100, 1 000 and 10 000 b by default):

$$
\sigma_x(\sigma_0) = \frac{\sum_b p_b\,\sigma_{x,b}/(\sigma_{t,b} + \sigma_0)}
{\sum_b p_b/(\sigma_{t,b} + \sigma_0)},\qquad
f_x(\sigma_0) = \frac{\sigma_x(\sigma_0)}{\sum_b p_b\,\sigma_{x,b}} ,
$$ (eq-probability-tables-bondarenko)

$f_x = 1$ for a reaction with no average. Two bases are available for the band
cross-sections $\sigma_{x,b}$. By default they are the band means
$\bar\sigma_{x,b}$ of the ladder cross-sections themselves (`ladder_cross_sections`).
With the smooth cross-sections of a processed file (`openmc_transport`, which
{py:func}`kika.hdf5.processing.processSuite` uses), they are what OpenMC's reader forms:
$\phi_{n,b}$ times the smooth elastic, $\phi_{f,b}$ times the smooth fission, the capture
factor times the smooth non-fission absorption, and a total rebuilt as their sum plus the
smooth inelastic competition. That basis is meant for LSSF=1 tables, whose rows are
factors. The basis changes only the statistics; the table is the same.

The ladders are drawn to an error target $\tau$ (`errorTarget`, $5\cdot10^{-3}$ by
default): the target is first checked after $L_\text{min} = 16$ ladders and then every
`checkEvery` (10) ladders below the cap `ladders` (4096), and drawing stops at an energy
once, at every temperature and for every reaction whose factors are not all exactly 1,
every band's $s_{p\phi}$ is at most $\tau$ and every $f_x(\sigma_0)$ has a relative
error at most $\tau$. `errorTarget=None` draws exactly `ladders`. The random stream is the
same with or without the target, so a table that stopped after $n$ ladders is identical
to one drawn with $n$ ladders.

## Conventions and choices

- **PURR's procedure, kika's random numbers.** The sample count, band spacing,
  competition rule and energy grid are PURR's, and the sampled span is eight times PURR's;
  the departures are listed below, and each moves the
  factors by $10^{-3}$ to $10^{-2}$ somewhere, so kika's tables are not PURR's. The random
  numbers are NumPy's, seeded per energy by `(seed, energy index)` for the widths and the
  samples and `(seed, energy index, 1)` for the levels, so a table does not depend on how
  the energies are split among processes.
- **20 bands, at least 16 ladders, and more where the error asks for them.** PURR draws
  the ladders it is asked for everywhere (OpenMC's `make_ace` asks for 64, `20 64`), and at
  a fixed count the error differs widely: with 64 ladders the worst error checked is
  $2$-$4\cdot10^{-3}$ for U-235, U-238 and Pu-239 but 1-3 % for Eu-156, Pm-148 or Hf-182
  (ENDF/B-VIII.1, 294 K). kika draws at least 16 ladders, each with the levels of eight of
  PURR's, and then what the $5\cdot10^{-3}$ target asks for (Eu-156: 19 s with 64 fixed
  ladders, 80 s to the target). The minimum is a cost and not an error choice: over 39
  energies where every temperature stopped at a minimum of 64 (24 of ENDF/B-VIII.1, 10 of
  JEFF-4.0, 5 of JENDL-5; 16 seeds, 293.6 K, against 1 024 ladders), the difference of
  $f(\sigma_0)$ from the reference over its stated error has rms 1.03 (95 % interval
  0.99-1.07) with a minimum of 16, 1.03 with 32 and 1.02 with 64, and no mean offset beyond
  3.0 standard errors. With 16 the tables stop at the target where 64 left them below it;
  over the LSSF=0 tapes of those three libraries the estimate, at one temperature, is about
  1.6 times fewer ladders (measured 2026-12-11). Measured on four ENDF/B-VIII.1
  tapes at 293.6 and 900 K on one core, a table (one energy and temperature) takes 0.52 s of CPU for
  Ni-62, 0.85 s for Se-76, 1.70 s for Gd-157 and 0.71 s for U-238 (2026-12-20), against 2.1, 1.9, 2.6 and
  2.7 s of NJOY 2016.78 with 100 ladders of PURR's size (2026-12-11). Stopping on the error does not bias the factors:
  against 2 048 fixed ladders, over eight seeds and 2 160 factors of Eu-156, the
  standardized difference has mean $\approx 0$ and standard deviation 0.97, with 4.0 %
  beyond 2 (expected 4.6 %). The ladders are shared by all temperatures. The rule, a
  check every 10 ladders on each band's share of the dilute average, follows FRENDY's
  (`ProbabilityTableCalculator`); kika adds the relative error of $f(\sigma_0)$ and takes
  the error from the jackknife, where FRENDY uses the central limit theorem per band. NJOY
  and FUDGE draw a fixed number of ladders.
- **With LSSF=1 the tables are factors (`multiplySmooth`).** Each band's conditional mean
  is divided by the mean of all samples, so the table carries no magnitude. The magnitude comes from
  the smooth cross-section the transport code already has, and a table computed with
  slightly different parameters cannot shift the dilute average.
- **Every line is summed over the whole ring, not cut.** PURR's ladder holds 1 000 resonances
  per sector, keeps the samples 300 mean spacings from its ends and lets a resonance reach
  $31.83\,\Gamma_r + \max(31.83\,\Gamma_r, 20\,\Delta)$. A Lorentzian line loses a fixed
  share of its area beyond any reach, so the cut biases the tables, not only their noise.
  Against a reach sixteen times PURR's, with the same random numbers (ten seeds of 64
  ladders, 293.6 K, ENDF/B-VIII.1; measured 2026-12-07 with Wigner spacings on one line
  and the single-level elastic), PURR's reach leaves the self-shielding factor of Xe-135 capture at 190 eV
  and 10 b 5.4(0.3)e-3 low and Gd-157 capture at 307 eV 3.7(0.2)e-3 low, the order of the
  tables' $5\cdot10^{-3}$ error target, which does not include it. On the rings, a cut at eight
  times PURR's reach still moves the factors (largest $\lvert\Delta f\rvert$ over
  the four rows and the $\sigma_0$, mostly capture at 1 b) by more than $5\cdot10^{-3}$ in 9
  of the 1163 ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 tapes and by more than $10^{-3}$ in 242, at the lowest
  energy of each range or at its largest $\bar\Gamma_n/D$ (JEFF-4.0 Co-62m at 1.64 keV,
  $1.83\cdot10^{-2}$; 16 ladders, 293.6 K, no MF 3 background, the cut tables with
  the elastic floored at $10^{-6}$ b; measured 2026-12-09). NJOY keeps
  PURR's reach and FRENDY reaches $2 \times 31.83\max(\Gamma_r, \Delta)$, so kika's factors
  differ from theirs by this bias.
- **Lines and tails below two spacings, a Fourier series above.** The error of both forms is
  measured on rings of 512 levels against a sum that evaluates the Faddeeva function at the 35
  nearest images of every level ($\Gamma/D$ from $10^{-3}$ to 5, $\Delta/D$ from 0.002 to 140, 1 240
  samples; measured 2026-12-20). Lines and tails are within $8.9\cdot10^{-5}$, the error of the W4
  approximation of the line; with the exact line, within $2.2\cdot10^{-5}$. Broadening the lines up to
  $15\,\Delta$ leaves $6.2\cdot10^{-5}$ and up to $10\,\Delta$ $3.4\cdot10^{-4}$, for the same time. The
  series is within $1.4\cdot10^{-10}$ at $\Delta = 2D$; above, what is left is the reference's own cut at 35
  images, and falls as more are added. It costs less the wider the line: a ring takes
  2.9 ms with it and 1.8 ms with lines at $\Delta = D$, 1.5 and 2.0 ms at $2D$, 0.8 and 2.4 ms at $4D$,
  and 0.2 ms at $60D$. Widths of $2D$ and more are 9 % of the rings of the 1163 tapes at 293.6, 600, 900,
  1 200 and 2 500 K, and in 94 tapes $20\,\Delta$ on each side is wider than the ring at some energy and temperature (up to $\Delta = 140D$,
  JEFF-4.0 Pt-195m). Broadening each line to $254.64\,\Gamma_r + \max(254.64\,\Gamma_r, 160\,\Delta)$
  instead, with 0 K tails beyond, takes 1.3 to 3.3 times the CPU time for the tables of
  ENDF/B-VIII.1 Fe-58, Gd-157, U-235 and U-238 at 293.6 and 900 K, and moves their factors by at
  most $6.8\cdot10^{-7}$ ($1.4\cdot10^{-3}$ of their statistical error).
- **No floor; a negative MF 3 background is used as stated, and an impossible band
  refuses the table.** At 0 K the resonance part of each sample cannot be negative: the
  elastic is the square of one amplitude and capture and fission are sums of positive
  lines, and broadening keeps it so. The sums of kika can still fail at the
  minimum between two interfering levels, where the elastic is a difference of terms of
  several barns, by the error of their approximations. kika computes a sample below zero again with
  the Faddeeva function at the nearest image of every level (from $\Delta = 2D$ up, with the series in
  NumPy, which has no approximation), and uses that value if it differs from the sum by no more
  than those approximations explain: $10^{-4}$ of each line broadened with W4, and the first term left
  out of each tail. With $x = \Delta/\lvert z_r\rvert$, that term is at most $\tfrac{15}{4}x^4\psi$ in $\psi$ and
  $\tfrac34x^4\lvert C_r\rvert$ in $\chi$ up to $300\,\Delta$, and $\tfrac32x^2\psi$ and
  $\tfrac12x^2\lvert C_r\rvert$ beyond; the bound adds them in absolute value and doubles the sum. On rings of
  four level widths ($\Gamma/D$ from $10^{-3}$ to 5) and eight Doppler widths ($\Delta/D$ from 0.002 to 60), 300
  samples each, the sum differs from the recomputed value by at most 0.50 of that bound
  (measured 2026-12-20). `recomputedSamples` counts these samples. A sample further from its exact value,
  or still below zero when computed again, is a fault of kika and raises. No evaluation measured
  needs it: 400 ladders of JENDL-5 Ce-144 at 100 eV, where leaving the tails at 0 K takes one sample below
  zero, and the tables of ENDF/B-VIII.1 Fe-58, Gd-157, U-235 and U-238 and of three tapes with wide lines,
  at 293.6 and 900 K, give none (measured 2026-12-20; the three libraries have not been run whole). With
  LSSF=0 a sample adds the smooth MF 3 backgrounds, and some evaluations state negative
  ones (34 of the 196 LSSF=0 ranges somewhere in their range, 33 in the elastic and 6 in
  the capture). kika adds them with their sign and counts the samples they take below
  zero; it refuses a table only where a populated band holds a partial below zero or a
  total not above zero, which a transport code cannot use. PURR and FRENDY floor the
  elastic at $10^{-6}$ b and FUDGE clips it at zero. Eight LSSF=0 ranges have samples below
  zero in a count with 16 ladders at every URR energy and five temperatures; the other 26
  ranges with a negative background have not been run with the production stopping rule.
  With every URR energy at 293.6, 600, 900, 1200 and 2500 K and that rule (measured
  2026-12-09), the eight split in two. ENDF/B-VIII.1 Na-22, Nd-144, Ar-36 and Cd-106 have
  negative bands (down to $-4.9$ b, Na-22 elastic at 15 keV; Ar-36 capture
  $-3.7\cdot10^{-4}$ b at 46.5 keV at every temperature), which kika refuses; clipping their
  samples at zero would move the capture factors of Ar-36 and Cd-106 by 3 % to 4 %, and
  without it Na-22 and Nd-144 miss the error target at 60 of 65 and 85 of 105 points
  (energy, temperature). ENDF/B-VIII.1 Cd-111 and Mo-95 and JEFF-4.0 Au-197 and
  Cm-250 have none and are written as the evaluation states them; clipping at zero would
  move their factors by at most $7.0\cdot10^{-4}$ (Cd-111 capture at 40 keV). A sample
  whose total is not above zero inside a positive band (83 in Mo-95, whose lowest total
  band is 0.90 b) is averaged into its band; the factors weight the band means, so no
  weight is taken at a total that is not positive.
- **LSSF=0 tables are scaled to the exact dilute average.** A table that holds cross-sections
  passes its mean to the transport code as the dilute cross-section. kika scales each partial
  row to the dilute average of {doc}`unresolved-resonances` at that energy plus its MF 3
  background, and moves each band's total by what its partials moved, so the bands still sum.
  Unscaled, the mean is the ladders' sample mean, which the ladder noise puts off the average; with
  each line cut at a reach as well, it was $-2.1$ % to $+2.3$ % off at single energies (ENDF/B-VIII.1
  and JEFF-4.0, LSSF=0 materials; measured 2026-12-07).
  NJOY and FRENDY scale to their own averages too ({eq}`eq-probability-tables-scaling`).
  The self-shielding factors move only through the total's weight, by at most
  $7\cdot10^{-4}$.
- **The table as a whole is normalised, not each ladder.** PURR can rescale every ladder
  to the dilute average (its `nmode = 1`); it does not by default, and kika does not at
  all: the rescaling divides by a ladder's mean resonance elastic, which interference
  can put near zero.
- **The exact $\chi^2$, not PURR's table.** PURR draws a width from a fixed table of the
  20 conditional means of equiprobable slices of $\chi^2_\nu$, $\nu$ = 1-4 (`ladr2`), with
  $\nu$ rounded to an integer, and never samples the capture width; FRENDY uses the slices
  only in its NJOY-compatible mode, and FRENDY and FUDGE otherwise draw the exact
  distribution. The slice means keep the mean width but
  lose 5.6 % of $\langle x^2\rangle$ for $\nu = 1$ (2.832 against 3), so the widths
  fluctuate less than the evaluation states and the tables understate self-shielding: for
  U-235 at 1 b, $1 - f$ by 3.7 % in fission, 2.4 % in capture and 5.6 % in the total, 1.6 to
  8 times the table's own statistical error. kika draws the exact distribution, at no
  measurable cost.
- **GOE levels, not Wigner spacings.** Wigner's surmise is close to the GOE's
  nearest-neighbour distribution (variance 0.273 against 0.286), but its spacings are
  independent: neighbouring GOE spacings are correlated ($-0.27$), and the number of GOE
  levels in a stretch of $n$ mean spacings varies as $(2/\pi^2)\ln n$, against about
  $0.27\,n$ for independent Wigner spacings (Mehta 2004). Resonances of one sequence have the
  GOE's statistics, and the stiffer ladder shields less: with the same widths and samples
  (ENDF/B-VIII.1, 256 ladders, 293.6 K; measured 2026-12-08 on one line with the
  single-level elastic and GOE blocks of 128), GOE levels raise $f$ at 10 b by up to
  $3.7(0.2)\cdot10^{-3}$ (U-235 capture at 2.25 keV; fission $3.4(0.1)\cdot10^{-3}$) and
  $2.3(0.1)\cdot10^{-3}$ (Pu-239 capture at 12.75 keV), and the elastic by up to
  $9.3(0.6)\cdot10^{-4}$ (Gd-157 at 55 keV); at 100 b by at most $1.1\cdot10^{-3}$. On
  rings of 128 with the multilevel elastic the U-235 capture row gives $3.31(0.15)\cdot10^{-3}$,
  and an independent prototype that draws its own GOE rings gives $4.1(1.0)\cdot10^{-3}$
  over five seeds. Blocks from a matrix a
  quarter larger than the block keep the unfolded density flat and have the GOE's spacing
  variance and neighbour correlation (`test_spacings_have_the_goe_statistics`).
  Drawing GOE levels costs time. With LAPACK's `dsterf` nine tenths of it went to
  the eigenvalues of the tridiagonal matrices, which the next choice makes seven times faster; with it, one temperature of ENDF/B-VIII.1 U-235 took
  1.6 to 2.1 times as long as Wigner spacings (CPU time, 155-203 s to 326 s) and Fe-58 5.1
  to 7.1 times (11.5-16 s to 81.7 s). NJOY's PURR and FRENDY draw Wigner spacings; FUDGE draws
  GOE levels by default in its library (`generatePDFs`) and Wigner spacings by default in
  its `processURR.py` script (FUDGE 6.14).
- **Eigenvalues of eight matrices at a time.** The eigenvalues come from the QL iteration
  without square roots of Pal, Walker and Kahan, as LAPACK's `dsterf` computes them. Each of its
  steps waits for the one before, so one matrix gains nothing from vector instructions; kika
  runs eight matrices at once, in two vectors of four lanes, each matrix with its own shifts. A matrix of
  160 takes 43 µs (59 µs without AVX2) against 310 to 320 µs with `dsterf`, gives the same
  bytes whatever matrices it shares a batch with, and differs from `dsterf` by at most
  $2.3\cdot10^{-13}$; the factors of ENDF/B-VIII.1 Fe-58, Gd-157, U-235 and U-238 move by at
  most $9\cdot10^{-12}$ (measured 2026-12-20). Built with MSVC, which lacks these vector
  types, the kernel runs them one by one; that path takes 300 µs a matrix in a GCC build, with the same
  bytes.
- **Four blocks of 128 levels on a ring, not one of 512.** The eigenvalues cost the square of
  the matrix order: with `dsterf`, the spacings of a ring take 1.7 ms (random numbers included) from four matrices of 160
  and 5.4 ms from one of 640. Levels of different blocks are independent, so the number of levels in 50 to 100
  mean spacings varies 10 % more than with one block, and the factors do not see it. For one
  sequence at 0 K with $\Gamma_n/D$ of 0.1, 0.3, 1 and 2.94 (measured 2026-12-19, 1 148 to 57 441 rings),
  the total's factor at $\sigma_0 = 0.3$ b moves by $-0.06(0.04)$, $-0.16(0.14)$, $0.07(0.26)$ and
  $0.10(0.48)$ in $10^{-3}$, relative; in JEFF-4.0 Gd-161 at 71.2 keV and Pt-195m at 97.9 keV, the
  strongest overlaps, the factors move by at most $1.4(0.8)\cdot10^{-4}$ and $1.0(0.5)\cdot10^{-4}$. Value
  and two standard errors stay within about $10^{-3}$ in all of them, a fifth of the tables' error target
  (`test_the_goe_block_does_not_move_the_self_shielding` repeats two of the cases on
  250 rings). The tables of ENDF/B-VIII.1 U-238, JENDL-5 Gd-157 and JEFF-4.0 Fe-58 take 1.33, 1.35 and
  1.49 times less CPU time per ladder than with one block (293.6 and 900 K, one process, eigenvalues with
  `dsterf`).
- **Band boundaries on the first 16 ladders, not one.** Boundaries move from seed to
  seed, and the jackknife, which holds them fixed, does not see it. With 64 fixed ladders
  and the same random numbers (nine energies of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, 16
  seeds, 293.6 K), boundaries on 2, 16 or 32 ladders instead of 64 move $f(\sigma_0)$ by
  0.18, 0.055 and 0.030 of its stated error (rms), and the spread over seeds is the same
  with each, 1.08-1.09 times the stated error (measured 2026-12-11). PURR and FRENDY place the boundaries on their first ladder; FUDGE uses 50 equiprobable
  bands.
- **The multilevel elastic, not the single-level one.** PURR's elastic is single-level
  Breit-Wigner, which drops the interference between resonances and goes negative where
  they overlap; PURR and FRENDY floor it at $10^{-6}$ b and FUDGE clips it at zero
  (ENDF/B-VIII.1 Fe-58 at 350 keV: 4.6 % of the samples of kika's ladders below
  $10^{-6}$ b with that elastic). The multilevel elastic is the square of one amplitude
  and the form ENDF-6 gives for resolved resonances. Its sum over pairs of resonances converges only
  conditionally: cut at a window of $K$ neighbours or at a reach, it misses a constant
  $-(\pi/k^2)\,g_J\,\pi^2(\bar\Gamma_n/D)^2$ and a remainder that falls as $1/\sqrt K$ and
  breaks the minima. On a ring the sum is closed
  ({eq}`eq-probability-tables-interference`). With LSSF=0 the tables are scaled to the exact
  dilute average, and with LSSF=1 they are factors, so the multilevel elastic changes the
  shape of $f(\sigma_0)$ and not the dilute cross-section. With the same ladders
  (ENDF/B-VIII.1, 256 ladders, 293.6 K, rings of 128; measured 2026-12-08), the elastic
  $f$ at 10 b moves by $-1.75(0.01)\cdot10^{-2}$ for Fe-58 at 350 keV, most of it the floor
  the single-level elastic needed (without the floor the two differ there by
  $-9.3(3.6)\cdot10^{-4}$), $-3.7\cdot10^{-3}$ for Gd-157 at 307 eV and $-3.1\cdot10^{-3}$
  for Xe-135 at 5 keV, and by at most $10^{-3}$ in U-235, U-238 and Pu-239. An independent
  prototype, which builds its own rings and does not floor the elastic, gives the same
  multilevel factors: Fe-58 at 350 keV and 10 b, $+5.1\cdot10^{-4}$ apart (0.4 sigma). With
  rings of 128 levels, the multilevel elastic adds 14 % to U-235 (351 s to 401 s) and about
  30 % to Fe-58 (80 s to 105 s). FUDGE's probability tables use the single-level elastic
  too.
- **Periodic rings, not one line with margins.** PURR samples one line of resonances and
  keeps the samples 300 spacings from its ends. That margin is shorter than the reach it gives a
  resonance at high temperature; a sample near an end then sees resonances on one side
  only, and the $1/x$ interference term of the elastic can tilt it. On rings repeated without end no sample sees
  an end at any temperature, and for a fixed number of ladders a table does not depend on
  the other temperatures asked with it. The multilevel elastic needs the rings as well
  (above). Against the line with margins that cover the reach (256 ladders each, 293.6 K,
  six evaluations, 18 energies; measured 2026-12-08 with rings of 128 and the single-level
  elastic), the factors at 10 b move by at most $1.5\cdot10^{-3}$ (Gd-157 elastic at
  307 eV, 1.7 jackknife sigma), and beyond 3 sigma in the elastic and in the total that
  follows it, at most $3.4\cdot10^{-4}$ (Fe-58 at 3 MeV, 4.2 sigma) and down to 8.5 keV
  (U-235, 3.2 sigma). On that kernel,
  U-235 took 8 % more time on the rings than on the line (326 s to 351 s), and Fe-58 the
  same within the timing's noise.
- **Rings of 512 levels.** Where the levels of a sequence do not overlap, the ring size does
  not show: rings of 128, 256 and 512 levels give the same factors within their statistical
  error (ENDF/B-VIII.1 U-235 at 2.25 keV, Pu-239 at 5 keV and Xe-135 at 190 eV, 1 024
  ladders, single-level elastic: all $\lvert z\rvert \le 1.6$). Where they overlap, a small
  ring biases the factors, with a sign that changes with the overlap (measured 2026-12-08
  and 09, 1 024 ladders, 293.6 K, multilevel elastic, each pair of sizes on one shared
  seed). Against rings of 512, rings of 128 give the elastic of ENDF/B-VIII.1 Fe-58 at
  350 keV a factor at 10 b higher by $8.5\cdot10^{-4}$ (against the mean of three seeds of
  512), and the total of JEFF-4.0 Gd-161 at
  71.2 keV and the elastic of JEFF-4.0 Pt-195m at 97.9 keV factors lower by
  $4.5(0.4)\cdot10^{-3}$ and $3.9(0.2)\cdot10^{-3}$, the size of the tables' error target.
  Those two have the largest mean neutron width over spacing of ENDF/B-VIII.1, JEFF-4.0 and
  JENDL-5 (2.94 and 1.75). Rings of 256 still differ by $9.0(3.4)\cdot10^{-4}$ in Gd-161.
  Rings of 1 024 give the factors of rings of 512 in both (32 differences, none beyond
  2 sigma). Against a reference that is not a ring (one sequence at 0 K, $\Gamma_n/D$ from 1 to
  2.94, its amplitude summed over $K$ GOE levels on each side of each sample, $K$ = 1 000,
  2 000 and 4 000, and the limit taken as $1/K$; measured 2026-12-09), the total's factor of
  rings of 512 at the smaller background of the measurement ($\sigma_0 = 0.3$) is
  $2.4(1.7)\cdot10^{-3}$, $1.4(1.2)\cdot10^{-3}$ and $1.1(0.9)\cdot10^{-3}$ below the limit
  (relative; $\Gamma_n/D$ = 1, 2 and 2.94), and rings of 1 024 and 2 048 are as close; no
  trend with the ring size is resolved (rings of 2 048 sit 2.3 sigma above rings of 512 at
  $\Gamma_n/D = 1$). Each doubling of $K$ shrinks the step to 0.53-0.73 of the previous
  one, so the $1/K$ limit is somewhat short; with $1/\sqrt K$, rings of 512 would sit
  $2.3\cdot10^{-3}$ below it at $\Gamma_n/D = 2$. That resolution, about $2\cdot10^{-3}$,
  is what is measured, not exactness. Rings of 512 cost 3.7 times rings of 128 in Fe-58
  (106 s to 395 s at one temperature) and 2.8 times in U-235 (309-401 s to 853 s), with the
  cotangent sum in NumPy: it grows as the square of the ring's level count. In the compiled
  kernel the interference sum of one ring of 512 takes 1.4 ms against 27.9 ms, and a table at one energy
  and one temperature (64 ladders) 23.8 s of CPU time against 95.5 s for Fe-58 at 350 keV and
  37.5 s against 130 s for U-235 at 2.25 keV (measured 2026-12-09, machine loaded); the
  tables agree to $4.5\cdot10^{-15}$ relative.
- **ENDF parameter tables are lin-lin.** ENDF-6 defines the INT of a $J$-state as the law
  of its cross-sections and leaves the parameters' law open. Leaving each interior node out
  and predicting it from its neighbours, lin-lin is the closer law for the evaluators' own
  parameters ({doc}`unresolved-resonances`). NJOY's RECONR reads them lin-lin
  (`csunr2`), as kika does; PURR (`intr2`), FRENDY's tables and FUDGE interpolate them with
  the INT. Only ranges with INT=5 differ: at the table
  energies of the 514 such ranges of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, following the INT
  instead moves the dilute capture by more than $10^{-3}$ in 242 and more than $10^{-2}$ in
  109, up to 25 % (JENDL-5 Se-77; ENDF/B-VIII.1 Hf-182, 18.8 %).
- **LSSF=1 backgrounds are zero, not MF 3 minus the dilute average.** That is PURR's
  reading. MF 3 minus the average of the parameters would add a deterministic bias
  wherever the evaluation's MF 3 is not that average.
- **Approximate line shapes by default.** The compiled kernel (`_urr_kernel.h`, AVX2 where
  the processor has it) evaluates the Faddeeva
  function of the near lines, below $\Delta = 2D$, with Humlíček's W4 approximation (Humlíček 1982), relative error of order
  $10^{-4}$, the precision class of PURR's own rational approximations;
  `native=False` evaluates it exactly in NumPy, the reference the kernel is tested
  against. On rings the two differ by at most $8.9\cdot10^{-5}$ of the largest value (above).
- **The statistics follow the ladder.** A per-sample error would treat the
  $N$ correlated samples of a ladder as independent and understate the error. The
  jackknife holds the band boundaries fixed. FRENDY estimates the same statistical
  error with the central limit theorem on each band, which Tada and Endo (2023) found to
  agree with the jackknife and the bootstrap at a lower cost.

## Limits and failure modes

Refused before any ladder is drawn (`UnsupportedResonanceError` or `ValueError`): every
refusal of the unresolved preparation ({doc}`unresolved-resonances`: no radius policy, a
sector without a neutron width, a single-node parameter table that does not cover the
range, and the others listed there). Also refused (`ValueError`):
an `errorTarget` that is not positive, a `checkEvery` or a `minimumLadders` below 2, and
smooth cross-sections for the OpenMC basis that are not finite, non-negative arrays of one
row per energy; a `KeyError` when those smooth cross-sections miss a requested temperature.
The preparation raises `FloatingPointError` when a neutron width or a dilute cross-section
is not finite, and GOE eigenvalues that do not converge raise `RuntimeError`. A
`ProbabilityTables` whose array is not $(N_E, 6, M)$ over its $N_E$ energies is refused
when it is built. A table with a populated band whose partial is below zero, or whose
total is not above zero, is refused with `NegativeBackgroundError` (a `ValueError`),
naming the band, the energy, the temperature and the MF 3 background; a sample whose
resonance part is below zero, and stays so or differs from its recomputed value by more than the
approximations of the sum explain, raises `NegativeResonanceError` (a `RuntimeError`), a fault
of kika.

Known limits of the method:

- The band boundaries come from 16 ladders, so they are still random; that variability,
  which the jackknife does not include, is measured negligible (above).
- The band spacing {eq}`eq-probability-tables-bands` has $M - 10$ central bands and is
  meant for $M \ge 11$; the options do not check $M$.
- Capture and fission are single-level; the elastic interferes within a sector but not
  between sectors, and the competitive width is never a cross-section of its own.
- Below $\Delta = 2D$ a line farther than 20 Doppler widths (of the hottest temperature below $2D$) is
  broadened to second order in $\Delta$, and farther than 300 taken at 0 K. The tails' error is at most
  $2.2\cdot10^{-5}$ of the largest value (above).
- Interference with the resolved range is not represented.
- The statistics are attached to the tables in memory; no file format kika writes
  carries them.

In {py:func}`kika.endf.process_endf` the stage raises only when a worker process dies: a
material without an unresolved range is `skipped` (`urr-absent`), a plan without
temperatures is `skipped` (`urr-no-temperature`), parameters the method does not support
give `rejected` (`urr-unsupported`), tables whose statistical error misses the target
within the cap give `rejected` (`urr-target-not-reached`, the energies in
`details["missed_eV"]`), tables a negative MF 3 background makes impossible give
`rejected` (`urr-negative-background`, also where the target is missed), a resonance part
below zero `rejected` (`urr-negative-resonance`), and any other error `rejected`
(`urr-failed`); every earlier result is kept, and after `urr-target-not-reached`,
`urr-negative-background` or `urr-negative-resonance` `write_pendf`, `write_ace` and
`write_hdf5` raise `ProcessingOutputError`. {py:func}`kika.hdf5.processing.processSuite` raises `HDF5FormatError` when the
tables name an inelastic competitor of which the evaluation has no level, and
`ValueError` when tables passed in miss a requested temperature. The GNDS output of
{py:class}`kika.endf.EndfProcessing` omits the tables (GNDS 2.0, the schema kika writes,
has no element for them) and lists them under `omitted`.

## Validation

The tests below passed on 2026-12-20 with rings of 512, with the compiled kernel loaded,
except those on a whole evaluation, which need the ENDF/B-VIII.1 Cf-252 tape and the
`--deep` option, and `test_rh103_tables_from_its_lrp2_reconstruction_equal_the_tapes`, whose two tables
differ by $7.7\cdot10^{-8}$ where it asks for $10^{-9}$: their backgrounds differ by $2\cdot10^{-8}$ b at
the two ends of the range.

- **Line shapes** (`kika/processing/tests/test_probability_tables.py`, as every test named below by its name
  alone). The kernel's own $\sin$, $\cos$ within $2.3\cdot10^{-16}$ and $\exp$ within a relative
  $4.5\cdot10^{-16}$, and its W4 within a relative $10^{-4}$ of `wofz` over
  $-20 \le x \le 20$, $10^{-6} \le y \le 20$ (`::test_ladder_special_functions`).
- **GOE levels and rings.** Spacings of mean 1 with the GOE's variance (0.2856 within
  0.003) and neighbour correlation ($-0.27$ within 0.01)
  (`::test_spacings_have_the_goe_statistics`); the kernel's eigenvalues against LAPACK's, to
  $10^{-12}$ and to the same bytes alone and in a batch of 15
  (`::test_native_eigenvalues_match_lapack_and_do_not_depend_on_the_batch`), and for matrices
  that split, repeat eigenvalues or span 20 orders of magnitude, to $10^{-13}$ of the largest
  (`::test_native_eigenvalues_of_matrices_that_split_repeat_or_vanish`); the total's self-shielding factor with four blocks
  of 128 levels on a ring against one of 512, within $10^{-3}$ plus three standard errors
  (`::test_the_goe_block_does_not_move_the_self_shielding`); a sequence is drawn as whole rings over PURR's
  sampled span (`::test_a_sequence_is_drawn_as_whole_rings_over_the_span`,
  `::test_the_span_is_purrs_ladder_less_its_margins`).
- **Sums over a ring.** In NumPy and in C, against the Faddeeva function at the 35 nearest images of
  every level and the 0 K cotangent beyond, for four level widths from $10^{-3}$ to 8 spacings and seven
  Doppler widths from 0 to 40, together and one by one: within $1.5\cdot10^{-4}$ of the largest value
  below two spacings, $10^{-7}$ at 0 K and with the series
  (`::test_a_ring_is_the_sum_of_every_level_and_image_at_every_doppler_width`); NumPy and C against
  each other, to $10^{-12}$ with the series
  (`::test_the_kernel_and_numpy_split_a_ring_alike`); and one ring in C against itself with every
  energy moved by 4 096 spacings, to $10^{-8}$ (`::test_a_ring_sum_does_not_depend_on_where_its_zero_is`).
- **Multilevel elastic.** The interference of a ring against its cotangent sum
  {eq}`eq-probability-tables-interference`, also for two resonances $10^{-7}$ eV apart, to
  $10^{-12}$
  (`::test_the_ring_interference_is_the_cot_sum_also_for_close_levels`); the elastic of a
  ring at $T = 0$ against $(\pi/k^2)\,g_J\,\lvert 1 - e^{-2i\varphi}(1 + A)\rvert^2$ summed
  over the images, to $10^{-11}$ relative
  (`::test_the_multilevel_elastic_of_a_ring_is_its_periodic_amplitude_squared`).
- **PURR's conventions.** The competition flags (`::test_competition_flags_follow_purr`);
  band boundaries increasing and open above (`::test_band_bounds_are_increasing_and_open_at_the_top`);
  the widths carry the whole Porter-Thomas spread, $\langle x^2\rangle = 1 + 2/\nu$
  within 2 % for $\nu$ = 1, 2, 3, 4 and 1.7 (`::test_widths_carry_the_whole_porter_thomas_spread`);
  the competition opens
  at the lowest competing threshold (`::test_the_competition_opens_at_the_lowest_competing_threshold`);
  NJOY's seven-figure rounding
  (`::test_sigfig_is_njoys`); the grid's shaded ends and filled gaps
  (`::test_unresolved_grid_shades_the_ends_and_fills_wide_gaps`).
- **Statistical error.** With equal band counts the probabilities have no error, below
  $10^{-12}$ (`::test_jackknife_of_a_mean_is_the_clt_error`); out of sample, over 12
  independent replicas of 16 ladders, the spread of the elastic $f(1\ \text{b})$ over its
  mean jackknife error is between 0.5 and 1.6
  (`::test_statistics_match_the_spread_of_independent_replicas`); the default target is
  $5\cdot10^{-3}$ after 16 ladders with a cap of 4 096
  (`::test_the_default_stops_at_5e3_after_16_ladders_capped_at_4096`); without a
  target every ladder is drawn (`::test_without_a_target_every_ladder_is_drawn`); a reached
  target gives the same table as that many ladders, and an unreachable one runs to the cap
  and says so (`::test_an_error_target_stops_early_with_the_same_table_as_that_many_ladders`);
  by default the target is first checked at 16 ladders; invalid targets are refused
  (`::test_error_target_must_be_positive`).
- **Parameter interpolation** (`kika/processing/tests/test_unresolved.py`). ENDF
  tabulated widths are lin-lin whatever the INT, and a preparation note says so
  (`::test_tabulated_parameters_are_linlin_whatever_the_int`); a competitive width rising
  from zero opens at the threshold, and a stated or constant one is kept
  (`::test_a_competitive_width_rising_from_zero_opens_at_the_threshold`).
- **OpenMC basis.** The shielding uses the partial factors times the smooth
  cross-sections and ignores the total row (`::test_transport_shielding_uses_partial_factors_and_ignores_the_total_row`);
  the basis leaves the table unchanged (`::test_transport_diagnostics_do_not_change_fixed_count_tables`);
  the transport columns take the leaf reactions and build the competing sum
  (`::test_transport_columns_take_leaves_and_build_the_competing_sum`); the report line
  names only reactions with an average (`::test_report_line_names_only_reactions_with_an_average`).
- **Negative backgrounds.** A capture background of $-0.02$ b moves the summed capture of
  all samples by $-0.02$ b times their number, to $10^{-6}$ relative (float32 while the band
  bounds are drawn), so nothing is clipped, and some capture samples, and no other, are
  counted below zero (`::test_a_negative_background_is_added_with_its_sign_and_counted`);
  $-0.05$ b makes a capture band negative and refuses the table, naming the MF 3 MT 102
  background (`::test_a_background_that_makes_a_band_negative_refuses_the_table`); a
  resonance part below zero raises (`::test_a_negative_resonance_part_is_a_fault_of_kika`),
  also when only the sum over the ladder is wrong and the sample computed again would be right
  (`::test_a_sample_further_below_zero_than_the_kernel_explains_is_refused_not_recomputed`); at
  the interference minima of a ring of 128 levels the elastic stays positive, within the bound of
  its exact value, and the sample computed again is exact to $10^{-10}$ b
  (`::test_the_elastic_between_interfering_levels_stays_positive`).
  In `process_endf` the refusal rejects the stage as `urr-negative-background` and
  `write_ace` raises (the same guard stops `write_pendf` and `write_hdf5`)
  (`kika/endf/tests/test_process_endf.py::test_urr_bands_a_negative_background_makes_impossible_stop_the_files`);
  a resonance part below zero rejects it as `urr-negative-resonance` and all three writers
  raise (`::test_a_negative_resonance_part_stops_the_files`);
  and the report warns of the counted samples
  (`::test_the_report_warns_of_samples_a_negative_background_takes_below_zero`).
- **LSSF=0 scaling** (`kika/processing/tests/test_probability_lssf.py`). The tables
  average to the exact dilute cross-section plus its background
  (`::test_lssf_zero_tables_average_to_the_exact_dilute_cross_section_plus_background`).
- **Backgrounds of a reconstructed MF 3 and a sample's cross-sections**
  (`kika/hdf5/tests/test_urr_lssf0_background.py`). With LRP=2 the ladders get MF 3 less
  the URR mean (`::test_an_lrp2_mf3_gives_the_ladders_its_background_less_the_urr_mean`);
  unit factors give the table back (`::test_unit_factors_give_the_table_back`); a complete
  MF 3 scales the bands and a background MF 3 shifts them
  (`::test_a_complete_mf3_scales_the_bands_and_the_total_follows`,
  `::test_a_background_mf3_shifts_the_bands_by_what_the_realisation_moved`); the Rh-103
  tables from its LRP=2 reconstruction equal those from the tape
  (`::test_rh103_tables_from_its_lrp2_reconstruction_equal_the_tapes`, which needs the
  tape). The four that need no tape passed on 2026-10-20.
- **On a whole evaluation** (Cf-252, ENDF/B-VIII.1, 16 ladders, skipped when the tape is
  not on the machine). The stage produces 20 bands at every energy with cumulative
  probabilities non-decreasing and ending at 1
  (`kika/endf/tests/test_process_endf.py::test_urr_tables_on_a_whole_tape`), without
  broadening (`::test_urr_tables_without_broadening`); every PENDF material carries
  MF 2/MT 153 (`::test_pendf_carries_mt153_at_each_temperature`); the HDF5 written from
  the tables of the stage equals the one the HDF5 writer computes from scratch
  (`::test_hdf5_equals_the_hdf5_writer_from_scratch`); tables short of their error stop
  the files (`::test_urr_tables_short_of_their_error_stop_the_files`). MT 153 states the
  LSSF of its tables (`::test_mt153_states_the_lssf_of_its_tables`, no tape needed).

No test in this repository compares the tables with an independent calculation of the
same ladders' statistics on an evaluation.

### Comparison with NJOY PURR

The comparison takes 1159 of the 1163 tapes of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 with an unresolved range, at
every energy of it and at 293.6 and 900 K, with the factors $f_x(\sigma_0)$ of the four rows at $\sigma_0$ from
10 to $10^4$ b (NJOY 2016.78 and FRENDY with 100 ladders of PURR's size; kika with its target; measured 2026-12-19,
before the sums of *Method* moved the factors by up to $6.8\cdot10^{-7}$). The other four tapes are refused for their
negative backgrounds. The root-mean-square difference of a tape has a median of
0.0022 between kika and NJOY, 0.0030 between kika and FRENDY, and 0.0025 between NJOY and FRENDY. In 53 tapes kika stands
apart from both. In 51 of them the multilevel elastic is the cause; in the other two (JEFF-4.0 Gd-161 and Pt-195m, with widths
of up to three spacings), the ends of PURR's finite ladder.

## Diagnostics

- **Stage report** of {py:func}`kika.endf.process_endf` (`stage("urr")`): `status`
  (`done`, `skipped`, `rejected`), `category`, a one-line `summary` (bands, energies,
  range, temperatures, ladders drawn), and `details`: `temperatures`, `n_energies`, `bins`,
  `ladders` (the cap), `ladders_drawn` (min, median, max per energy), `range_eV`,
  `missed_eV` when the target is missed, `negative_samples` (per temperature and energy,
  the samples a negative MF 3 background takes below zero, by partial and total, out of
  those drawn) when there are some, and `error` when rejected. The processing report
  warns of such samples (check *Probability tables use the MF3 backgrounds as stated*).
- **`EndfProcessing.probability_tables`**: per temperature, `energies`, the six rows
  (`cdf`, `total`, `elastic`, `fission`, `capture`, `heating`) as $(N, M)$ arrays,
  `factors`, `interpolation`, `inelastic` and `absorption`.
- **Statistics** (`ProbabilityTables.statistics`): `ladders` drawn per energy, the
  jackknife errors `probabilitySigma`, `factorSigma`, `crossSectionSigma` and
  `contributionSigma` (the band
  share $p_b\phi_{x,b}$, the statistic to watch: it is the band's error in units of the
  dilute average), `shielding` and `shieldingSigma` (the factors
  {eq}`eq-probability-tables-bondarenko` and their errors at each $\sigma_0$),
  `shieldingBasis`, `negativeSamples` (per energy, the samples with a total not above
  zero and with an elastic, fission or capture below zero), `recomputedSamples` (per energy,
  the samples computed again with the exact line of every level), and, with a target,
  `errorTarget` and `converged` per energy.
  `worst()` gives, per reaction, the largest band share error and the largest relative
  error of $f$ at each $\sigma_0$. A `converged` false means the target was not reached
  within the cap at that energy.
- **Conversion report** of {py:func}`kika.hdf5.processing.processSuite`: one warning
  stating that the tables are kika's (ladders, samples, bands, energies) and not PURR's,
  and one line per temperature with the worst relative error of
  $f(\sigma_0)$ at the smallest $\sigma_0$ and the worst band share per reaction, the
  ladders drawn, the basis, and whether the target was reached at every energy. Tables
  passed in from another suite (a perturbation run sharing the unperturbed tables) are
  reported as not perturbed.

## Implementation

- Translated from NJOY2016 (2016.78): PURR's band boundaries (`bandBounds`, `unrest`), its
  energy grid (`EGRIDU` and the gap filling of `unresolvedGrid`, `rdf2un`) and util's
  `sigfig`. Adapted from PURR: the sampled span (`_ladderSpan`), the constants `NERMAX` and
  `NAVOID` (each eight times PURR's) and the 10 000
  samples, the accumulation of elastic, capture and fission from $\psi$ and $\chi$ (`_ringSums` and the C
  kernel's `line` in `_urr_kernel.h`), the single-level line-shape coefficients of
  `_coefficients` (capture, fission and the single-level part of the elastic), and the
  competition flags and MF 3 inputs
  (`competitionFlags`, `probabilityTableInputs`, `rdf3un`). The kernel's `kexp` and
  `ksincos` are adapted from fdlibm, and its eigenvalues (`urr_ql`, `ql_shift` and `ql_lanes`) from the QL branch
  of LAPACK's `dsterf` (3.12.1). The licence page lists them with their notices
  ({doc}`/license`).
- Following a routine, without its code: the threshold of a competing section (`_threshold`,
  NJOY's `gety1`), the CDF to seven figures with a last 1 (ACER's `acefc`), the scaling of
  LSSF=0 tables (`_scaledTo`, PURR after the ladders), the stopping rule every 10 ladders
  (FRENDY's `ProbabilityTableCalculator`), the lin-lin parameter tables (RECONR's `csunr2`)
  and the reach of a short parameter table (`terp1`).
- kika's own, or from the literature: the GOE levels (Dumitriu and Edelman), the periodic
  rings and the multilevel elastic on them, the sums over a ring as lines, curved tails or a Fourier
  series (`_ringSums`, and `urr_ring` of `_rm_native.c`), the samples computed again
  (`_sampleAgain`), the widths from the exact $\chi^2$ with real
  $\nu$, and the jackknife.
- `kika.processing.resonances.probability_tables`: the grid (`unresolvedGrid`), the
  backgrounds and competition (`probabilityTableInputs`, {py:func}`kika.processing.resonances.probability_tables.competitionFlags`),
  the band boundaries ({py:func}`kika.processing.resonances.probability_tables.bandBounds`),
  the ladders, the sample cross-sections, the factors and the jackknife
  ({py:func}`kika.processing.resonances.probability_tables.probabilityTables`), energies in
  parallel processes when `workers` > 1.
- `kika.processing.resonances._rm_native`: the compiled sums of a ring (`urr_ring`, with the
  loops of `_urr_kernel.h`), with exponential, sine and cosine adapted from fdlibm and Humlíček's
  W4, the ring's cotangent sum (`urr_interference`) and the eigenvalues of the GOE matrices
  (`urr_eigenvalues`); used when built and `native` is
  true. `native=False` evaluates them in NumPy and LAPACK, with the exact Faddeeva function and
  the same split into lines, tails and series; the kernel is tested against it and both against the
  sum over every image.
  With AVX2 the loops run four samples or four levels per vector, each lane with the scalar
  operations in their order, so the tables are the same to the byte; `KIKA_RM_BASELINE=1` forces
  the scalar path.
- `kika.processing.resonances.unresolved`: the preparation of the sectors, shared with the
  dilute average.
- `kika.nuclear_data.model.processed_forms`: `ProbabilityTables` and
  `ProbabilityTableStatistics`.
- `kika.hdf5.processing`: `urrTablesOf` (grid, backgrounds and tables of a suite), the
  OpenMC smooth cross-sections of the statistics, and the attachment of the tables to
  MT 2, 18 and 102 under the `urr` style of each temperature.
- `kika.endf.process`: the `urr` stage, and MF 2/MT 153 of the PENDF. MT 153 is placed
  after MF 2/MT 151 in each broadened material, in PURR's layout: a HEAD record with ZA,
  AWR, the two competition flags, the interpolation law and $M$; a LIST record with the
  temperature, the LSSF of the tables (1 for factors, 0 for cross-sections, which ACER
  copies into the ACE file) and the number of energies; then, per energy, $E$, the band
  probabilities (not cumulative), the total, elastic, fission and capture rows, and a
  heating row of zeros (as PURR leaves it without HEATR), all to seven significant
  figures. The section is parsed back and compared with the table (relative $10^{-6}$)
  before the file is replaced, and the MF 1 directory is rebuilt.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: Ch. 2 (unresolved parameters, LRU=2; multilevel Breit-Wigner),
  App. D (single-level Breit-Wigner, Doppler line shapes $\psi$ and $\chi$).
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: PURR.
- L. B. Levitt, The probability table method for treating unresolved neutron resonances in
  Monte Carlo calculations, *Nucl. Sci. Eng.* 49 (1972) 450-457.
- C. E. Porter and R. G. Thomas, Fluctuations of nuclear reaction widths, *Phys. Rev.* 104
  (1956) 483-491.
- I. I. Bondarenko (ed.), *Group Constants for Nuclear Reactor Calculations*, Consultants
  Bureau, New York (1964).
- J. Humlíček, Optimized computation of the Voigt and complex probability functions,
  *J. Quant. Spectrosc. Radiat. Transfer* 27 (1982) 437-444.
- K. Tada, A. Yamamoto, S. Kunieda, C. Konno, R. Kondo, T. Endo, G. Chiba, M. Ono and
  M. Tojo, "Development of nuclear data processing code FRENDY version 2", *Journal of
  Nuclear Science and Technology* 61, 830-839 (2024), doi:10.1080/00223131.2023.2278600.
- K. Tada and T. Endo, "Statistical uncertainty quantification of probability tables for
  unresolved resonance cross sections", *EPJ Web of Conferences* 284, 14013 (2023),
  doi:10.1051/epjconf/202328414013.
- M. L. Mehta, *Random Matrices*, 3rd ed., Elsevier (2004): Wigner's spacing
  distribution and the GOE's spacing statistics.
- I. Dumitriu and A. Edelman, Matrix models for beta ensembles, *J. Math. Phys.* 43 (2002)
  5830-5847, doi:10.1063/1.1507823.
