# Writing photonuclear tables

```{admonition} At a glance
:class: note
**Computes:** the photonuclear ACE (A Compact ENDF) table of a nuclide: reaction cross sections, their sum, a heating number and, for each particle the reactions emit, its production, yields, angles and energies.
**Applies to:** ENDF-6 (Evaluated Nuclear Data File) photonuclear evaluations (sublibrary `g`, NSUB = 0): MF 3, MF 4, MF 5, MF 6, MF 1 MT 452/455/456/458, and the level de-excitation MF 12/MF 14 states on the residuals.
**Entry points:** {py:func}`kika.endf.photonuclear_ace`, {py:func}`kika.ace.processing.photonuclear.photonuclearTable`, {py:class}`kika.ace.classes.photonuclear.PhotonuclearAce`.
**Status:** experimental — since 0.5.0 (the products in the laboratory, the energies added to the grid and the heating of every particle: not yet in a release).
```

## Background

A photonuclear table (class letter `u`, `26056.01u`) is what MCNP reads to transport
photons through nuclear reactions: the giant resonance, quasi-deuteron absorption,
photofission. The projectile is a photon of energy $E$ (eV) and momentum $E/c$, with no
rest mass, which changes the kinematics every neutron table assumes.

The layout is the one NJOY2016's ACER writes with `iopt = 5` (`acepn.f90`, `phnout`):

- `NXS(1)` is the length of `XSS`, `NXS(2)` the target's ZA, `NXS(3)` the number of grid
  energies NES, `NXS(4)` the reactions NTR, `NXS(5)` the particle kinds NTYPE,
  `NXS(6)` = 2, `NXS(7)` = 12 (the words of one particle entry), `NXS(9)` the isomeric
  state, `NXS(10)` and `NXS(11)` Z and A, `NXS(16)` = 1.
- `JXS(1)` points at the grid (MeV), followed by the total cross section (`JXS(2)`);
  `JXS(3)` at the nonelastic and `JXS(4)` at the elastic when the evaluation has one
  (`JXS(3)` = `JXS(2)` and `JXS(4)` = 0 otherwise); `JXS(5)` at the heating number
  (MeV per collision); `JXS(6)` to `JXS(9)` at MTR, the Q values (MeV), the locators and
  the cross sections, each `IE, NE` and NE values from grid point IE; `JXS(10)` at the
  particle entries and `JXS(11)` at the words after them.
- Each particle entry has 12 words: IPT (1 n, 2 γ, 9 p, 31 d, 32 t, 33 He-3, 34 α), the
  number of reactions, and the locations of its production cross section (PXS), its
  heating number (PHN), its reactions (MTRP), their frames (TYRP, +1 laboratory, −1 centre
  of mass), and the yields, angles and energy laws of each (SIGP, ANDP, DLWP, with their
  locator blocks). The angular records and the energy laws are those of neutron tables
  ({doc}`../formats/ace`).

Kalbach-Mann systematics for an incident photon (ENDF-6 §6.2.3.2) differ from a
neutron's in slope and in shape:

$$
a_\gamma(E, E_b) = a_n(E, E_b)\,\sqrt{\frac{E}{2 m_n}}\;\min\!\left(4, \max\!\left(1, \frac{9.3}{\sqrt{E_b}}\right)\right),
\qquad
f(\mu, E, E_b) = \frac{f_0}{2}\left[(1 - r) + r\,\frac{a}{\sinh a}\,e^{a\mu}\right],
$$ (eq-photonuclear-tables-kalbach)

with $f_0$ the density of the emitted energy, $r$ the pre-compound fraction and $a = a_\gamma$ the slope;
$E$, $E_b$ (the emitted particle's centre-of-mass energy) and the neutron mass
$m_n$ in MeV, and $a_n$ the neutron's slope with $E$ in place of the neutron's energy
(compound nucleus = target + neutron). $a_\gamma = 4\,a_n\sqrt{E/2m_n}$ at $E_b = 0$.

## What it computes

From the evaluation of a photon on a nucleus of rest energy $M_A$:

1. The reaction cross sections $\sigma_r(E)$, lin-lin, on one grid of energies, each from
   its first evaluated energy; and their sum
   $\sigma_t = \sum_r \sigma_r$ over the reactions written.
2. For each particle kind $k$, the reactions that emit it with their yields $y_{r,k}(E)$,
   their frames, angular records and energy laws; the production cross section
   $\sum_r y_{r,k}\,\sigma_r$ and the heating number
   $\mathrm{PHN}_k = \sum_r y_{r,k}\,\sigma_r \langle E'_{r,k}\rangle / \sigma_t$, with
   $\langle E'\rangle$ the mean laboratory energy.
3. The heating number, the energy that every product of the collision carries:

   $$
   \mathrm{THN}(E) = \frac{1}{\sigma_t}\sum_r \sigma_r(E)\Big[\sum_{k} y_{r,k}\langle E'_{r,k}\rangle + \sum_{R} y_{r,R}\langle E_{r,R}\rangle + F_r(E)\Big],
   $$ (eq-photonuclear-tables-thn)

   the emitted particles $k$ (neutrons and photons included), the residual nuclei $R$, and for
   fission $F_r$, the fragments' share. The energy left where the collision happens is THN
   less the $\mathrm{PHN}_k$ of the particles that the code transports.

## Method

1. **Reactions.** Every reaction of the evaluation is written, except the sums: MT 201-207
   (particle production), MT 1 and MT 3 (when anything else is stated), MT 4 beside levels
   50-91 and MT 103-107 beside their levels. A cross section in a law other than lin-lin
   is linearised to a relative $10^{-4}$, the original points kept. The grid is the union
   of the reactions' grids, a repeated energy kept as a step, and of the energies that the
   productions need. Between two energies where every $y_{r,k}$ and $\sigma_r$ is linear, the
   production $\sum_r y_{r,k}\sigma_r$ is a parabola, and its distance to its chord is known
   exactly. The intervals are halved until the chord is within
   $10^{-3}\,(P + 10^{-9} \max P)$ of the production $P$ of every particle. They are halved again until
   the heat of every particle, and what stays at the collision, are read within the same bound at a quarter, half
   and three quarters of each. Intervals of $10^{-9}$ of the energy or less are not halved, and the report counts
   those where the heat is not within it.
2. **Two-body kinematics.** For a particle $b$ of a two-body reaction (MF 6 LAW 2), and
   for a light recoil that comes with it (LAW 4), the centre-of-mass energy is exact and
   relativistic. With $s = M_A^2 + 2EM_A$, $M_B = M_A - m_b - Q$:

   $$
   p^{*2} = \frac{\big(s - (m_b + M_B)^2\big)\big(s - (m_b - M_B)^2\big)}{4s},\qquad
   T_b^* = \sqrt{p^{*2} + m_b^2} - m_b ,
   $$ (eq-photonuclear-tables-twobody)

   above the threshold $E_{th} = \big((m_b + M_B)^2 - M_A^2\big)/2M_A$. The rest energies are
   nuclear masses of the 2020 Atomic Mass Evaluation (atomic less $Z$ electron masses). $Q$
   is the reaction's, except in MT 5, which lumps channels and states $Q = 0$: there it is
   the channel's, $M_A - m_b - M_B^{(0)} - E_{lev}$, with the residual's ground-state mass
   and its level energy from the evaluation. A product with a spectrum uses the evaluation's mass of the
   target, in neutron masses, for $M_A$, and the ratio of the light particle for $m_b$. A recoil's angle is its partner's with
   $\mu^* \to -\mu^*$.
3. **Energy and angle in the laboratory.** Every product stated in the centre of mass
   (Kalbach-Mann, Legendre series, an isotropic spectrum, two bodies) is written in the
   laboratory as law 61, a table of outgoing energies with a table of cosines at each. With
   $f^*(T^*, \mu^*)$ the evaluation's density, $T^*$ and $p^*$ the energy and momentum of
   the product in the centre of mass and $T$, $p$, $\mu$ those of the laboratory,

   $$
   f(T, \mu) = \frac{p}{p^*}\, f^*(T^*, \mu^*),\qquad
   T + m_b = \gamma\,(T^* + m_b + \beta p^*\mu^*),\qquad
   p\,\mu = \gamma\,\big(p^*\mu^* + \beta (T^* + m_b)\big),
   $$ (eq-photonuclear-tables-lorentz)

   with $\beta = E/(E + M_A)$ and $\gamma = (1 - \beta^2)^{-1/2}$. The change is exact, for a
   photon product too ($m_b = 0$), whose change is never taken below $\gamma\beta = 10^{-9}$ (see *Limits*). The Kalbach slope and shape are
   {eq}`eq-photonuclear-tables-kalbach`, with the evaluator's slope when there is one.

   - *Spectrum.* $f(T) = \int f(T, \mu)\,d\mu$, integrated over the centre-of-mass
     energies that can give $T$, on energies refined until it is linear between them to
     $10^{-3}f + 10^{-3}\max f$.
   - *Cosines.* A code that samples law 61 takes the cosine from the table of the nearer
     energy in cumulative probability, so each table answers for a zone of energies: half
     the probability to each side of its own. It holds the density of the cosine averaged
     over that zone, linear between its cosines to $10^{-3}$ of itself (of
     $5\times10^{-9}$ per unit cosine where the density is smaller than that).
   - *Together.* What a zone loses is the relation between energy and cosine inside it.
     Zones are halved until the probability of an energy below $T$ and a cosine below
     $\mu$, read from the table as a code does, is within $5\times10^{-4}$ of the exact one
     for every $T$ and $\mu$.
   - *Two bodies.* At one incident energy $T$ fixes $\mu$, and the density is a line in the plane
     of the two: $f(T) = f^*(\mu^*)/(\gamma\beta p^*)$ with
     $\mu^* = (T + m_b - \gamma(T^* + m_b))/(\gamma\beta p^*)$. Each table of cosines holds the average
     over its zone, which spans only the cosines that occur in it. The first table is at
     $E_{th}(1 + 10^{-6})$, where every product has the velocity of the centre of mass.
   - *Incident energies.* Between two tables a code reads their energies by unit base (each
     spectrum as a function of the fraction of its own range). Intervals
     are halved until that reading puts the joint probability off by less than
     $2.5\times10^{-4}$, except where the production of the particle by the reaction is zero, and
     except where its channel has just opened: there an interval narrower than
     $w E$, $w = \sqrt{k_B\Theta/M_Ac^2}$ with $k_B$ Boltzmann's constant and $\Theta = 293.6$ K, is left as it is ($w$ is $3.7\times10^{-6}$
     for H-2 and $3.4\times10^{-7}$ for Th-232). A channel has just opened while its product is slower
     than the centre of mass or its largest $T^*$ is below $1000\,wE$. The evaluation is read by unit base in
     the centre of mass (the photons that state INT=2, at a fixed $T^*$: {doc}`tabulation`), and
     the cosine of two bodies at a fixed $\mu^*$.
4. **Distributions stated in the laboratory** (MF 4/MF 5, and the photons of MF 6 with
   LCT = 3) are tabulated as for a neutron ({doc}`tabulation`).
5. **De-excitation photons.** When a reaction states no photon of its own and leaves a
   residual level whose de-excitation the evaluation gives (MF 12/MF 14 with LO = 2,
   carried by the residual), the cascade's lines are written on that reaction: one entry
   whose yield is the sum of the lines' yields and whose energy law is a table of discrete
   lines, each with probability $y_i / \sum y_i$, isotropic in the laboratory.
6. **Fission neutrons.** MT 18's prompt neutrons (multiplicity $\bar\nu_p$) and its
   delayed families $i$ ($\bar\nu_i$, each with its spectrum) are one entry: the yield is
   $\bar\nu_p + \sum_i \bar\nu_i$ and the energy law a chain, the prompt law with
   probability $\bar\nu_p/\bar\nu$ and each family's spectrum with $\bar\nu_i/\bar\nu$. When
   the prompt law carries its angle (law 61), each family is written as law 61 with
   isotropic cosine tables. The delayed neutrons of MT 455 that have no spectrum are added
   to $\bar\nu_p$ and take the prompt spectrum. Without MT 18, the first, second and later chances of fission
   are written as reactions.
7. **Laboratory energies.** The mean laboratory energy of a product stated in the centre of
   mass comes from the evaluation, not from its table:

   $$
   \langle T\rangle = \gamma\,\big(\langle T^*\rangle + \beta\,\langle p^*\mu^*\rangle\big) + (\gamma - 1)\,m_b ,
   $$ (eq-photonuclear-tables-boost)

   at every energy of the grid. That of a product stated in the laboratory is the mean of its
   table, read by unit base between two incident energies, as ACE laws 4 and 61 are sampled.
8. **Residuals.** A residual with a distribution contributes its mean laboratory energy;
   a two-body recoil its exact energy, $T_B^*$ by {eq}`eq-photonuclear-tables-twobody`
   with $b$ and $B$ exchanged, taken to the laboratory with its partner's angle reversed. A
   residual without one recoils
   against what was emitted, as in a neutron's reaction: its mean square momentum in the centre of
   mass is that of {eq}`eq-heating-momentum`, with the products $i$ of the reaction, the photons
   among them and $M_c = M_A$, and its mean energy goes to the laboratory by {eq}`eq-photonuclear-tables-boost`. A
   residual that the evaluation does not list is the nucleus that completes the target. The residuals of
   MT 5 are the exception: without a distribution (MF 6 LAW 0, as in 168 of the 222 evaluations of
   ENDF/B-VIII.1) they add nothing to $\mathrm{THN}$, and the report gives the energy they would have.
9. **Particles without a distribution.** The MT number names the particles a reaction
   emits, except in MT 5. Where the evaluation gives one no distribution, and its other
   products do not add up to the target, the table does not emit it. The reaction then
   leaves $E + Q_r$ less the mean energies of the products it does state.
10. **Fission.** $F_r = \mathrm{EFR}(E) + \mathrm{EGP}(E)$, the kinetic energy of the fragments and the prompt photons, from MF 1 MT 458 when the
   evaluation has it, as for neutrons ({doc}`heating`). Without it,
   $F_r = E + Q_r - \sum y\langle E'_n\rangle$ over the fission neutrons (0 when the stated $Q_r$ is not
   positive), which keeps the
   delayed betas' and gammas' energy local too.
11. **Production and heating blocks.** PXS starts one grid point below the lowest energy
    where the particle is produced. PHN and THN are
    {eq}`eq-photonuclear-tables-thn` on the grid; where the total is zero the heating number is that of the
    next energy, because a code interpolates from it. MTRP is in ascending order, for neutrons the MF 4/MF 5
    reactions first and the MF 6 ones after. Yields are lin-lin, with MFTYPE (their kind in the table) 6, or 12 for
    MF 4/MF 5 neutrons and for de-excitation photons. When a reaction gives a particle several times (the 23 photons
    of the capture of N-14), it is one entry: the yields add and the laws are a chain, each with its part of the
    yield.
12. **Encoding and writing.** The blocks are laid out in `phnout`'s order. Counts,
    locators, MT numbers, frames and interpolation codes are integer words (I20), the rest
    reals (E20.11). The header has ZAID $1000Z + A$ (an isomer $+\,300 + 100m$), the
    suffix `.01u` (0 K) unless another is asked for, temperature 0. The table is written
    through a temporary file, read back in strict mode and compared word for word before
    it replaces an existing one, and its line is added to the `xsdir`.

## Conventions and choices

- **The grid carries the productions.** A code takes the number of particles of a collision from
  the production and the total, each read lin-lin. On the grid of the cross sections alone, as
  ACER writes it, a production between two energies is off by more than 1 % in 213 of the 222
  evaluations of ENDF/B-VIII.1, since a yield that starts at zero multiplies a cross section
  that does too. The energies added for the productions bring the grids from 35-1308 energies to 35-1324, with a
  median of 578, before those added for the heat, and the largest error to $10^{-3}$ (measured 2026-12-24).
- **And the heat of each particle on its own.** A code multiplies a heating number by the total, both read
  lin-lin, after taking from THN the numbers of the particles it follows. An error that is small in the sum
  is not small in what is left. So the energies also keep, to $10^{-3}$ and $10^{-9}$ of its largest value, the heat
  of every particle and what stays when all are followed. As all are positive, any choice of particles is
  then within the same bound where it is checked. Of 13 evaluations (measured 2026-12-24) the grids grow by 15 to 1097 energies,
  and the largest error between them is $1.2\times10^{-3}$. With the energies of the productions alone it is $0.4$ of what
  is left in N-14 and O-16, and more than the heat itself in Be-9.
- **Kalbach-Mann is the photon's.** ENDF-6 defines Eq. {eq}`eq-photonuclear-tables-kalbach`
  for an incident photon, and FUDGE implements it. ACER computes a neutron's slope and
  writes law 44, a neutron's shape, which cannot hold the photon's.
- **Energy and angle are written in the laboratory.** The class admits the centre of mass, and
  ACER writes it. The code then has to take the product to the laboratory, and the reader that was
  designed with the class does it without the photon's momentum (White, p. 60): the product keeps
  its centre-of-mass energy. Read that way, the particles of 60 tables with a spectrum drawn at random from
  ENDF/B-VIII.1 are displaced by more than $10^{-3}$ (the mean of $|\Delta\ln T| + |\Delta\mu|$) in 83 % of the tables,
  and by more than $10^{-2}$ in 33 % (measured 2026-12-23). In the laboratory nothing is left to the reader.
- **Each cosine table is an average over its zone.** A table of the cosines at its own energy is
  what the tabulated value of a law would be, and a code would use it for every energy of the zone.
  The average gives the distribution of the cosine exactly, whatever the width of the zone.
- **Where a channel has just opened the tables get no nearer than the motion of the nuclei.** There
  the products are slow in the centre of mass and its velocity is not: the shape in the laboratory
  changes with the square root of the distance to the threshold, and the tables a fixed error needs
  follow a geometric series towards it. Where the products of H-2 and He-3 are slower than the
  centre of mass they come out in a cone that closes at the threshold, and halving the intervals does not
  end. The motion of a nucleus at temperature $\Theta$ spreads the energy a photon has
  for it by $w = \sqrt{k_B\Theta/M_Ac^2}$ of itself, which neither the table nor the code applies. Between two
  tables nearer than that, a code reads the distribution of a photon whose energy is off by less than $w$
  at room temperature (at 20 K the spread is 3.8 times smaller). Anywhere else, two tables that
  near are halved further, and the processing stops if they do not hold the error.
- **Two-body energies are exact.** ACER writes one law 33 (an energy linear in the incident one) in the centre of mass with
  $E' = (A - A_b)/A\,(E + Q)$, which neglects the photon's momentum, puts the threshold
  at $-Q$ and is off by 0.8 % for the proton of Be-9 at 20 MeV and by 1.1 % at 100 MeV, more the nearer to
  the threshold. $T_b^*$ is not linear in the incident energy, and law 33 can only be read in the centre of mass.
- **MT 5's two-body channels take their own Q.** MT 5 states $Q = 0$. With it, He-3's
  deuteron of $\gamma + {}^3\mathrm{He} \to p + d$ would carry the 5.49 MeV binding as
  kinetic energy; ACER's law 33 does.
- **Masses from AME2020.** The energy of two bodies near a threshold rests on differences of masses. The
  evaluation gives masses as ratios to the neutron's, to six or seven digits and only for the products it lists;
  AME2020 gives every nucleus on one scale. The table is packaged with
  kika (`data/ame2020_masses.npz`), regenerated from the evaluation's `mass_1.mas20` by
  `data/make_ame_table.py`.
- **The centre of mass moves with the photon's momentum.** A neutron of energy $E$ gives
  it $\beta = \sqrt{2E/m_n}/(A + 1)$, for Be-9 8.7 times the photon's at 20 MeV and 2.8 times at 200 MeV; ACER takes its
  laboratory energies with that.
- **Sums are not reactions.** ACER adds MT 201-207 into the total: Zr-90's total comes out
  2.0 times MT 5 at the giant resonance and 10.9 times at 200 MeV, and its PHN and THN are per that total. kika
  leaves them out, and the other sums (H-2 states MT 3 beside its only partial, MT 50).
- **De-excitation photons are written.** ACER does not read MF 12 to MF 15. Eight
  evaluations of ENDF/B-VIII.1 state photons there (719 sections of MF 12, in seven of the evaluations on the
  residuals' levels), and ACER's tables have none of them.
- **Delayed neutrons are written.** ACER writes the prompt $\bar\nu$ only (MT 456 over
  MT 452 when both are given). The table has no delayed block, and a chain in MT 18's entry
  keeps the number of neutrons and their spectra.
- **A delayed neutron without a spectrum takes the prompt one.** The evaluation states how many
  there are, and the closest distribution it gives is that of the prompt neutrons of the same
  fission. Th-232 and Pu-238 of ENDF/B-VIII.1 need it: the delayed neutrons are up to 2 %
  and 0.07 % of their total above 6 MeV. Leaving them out would lose neutrons that the evaluation counts.
  The report says so, because the mean energy of these neutrons is then too high (delayed
  neutrons have a few hundred keV).
- **A particle without a distribution is left out, and reported.** Its number is known and
  its energy is not. A spectrum made up for it would transport particles that no
  evaluation supports, so its energy stays at the collision. Five evaluations of
  ENDF/B-VIII.1 need this: N-14 (the proton of MT 103, 94 % of the total cross section at
  9.17 MeV) and W-180, 182, 183 and 186 (every charged particle and the capture photon,
  and in W-182 and W-186 the neutron of levels 50 to 71, in W-182 up to 96 % of the total
  at 9.25 MeV). The heat rests on the $Q$ the evaluation states: N-14 states 0 for MT 103,
  where the masses give −7.55 MeV, and the report says so.
- **The heating counts every particle.** M. C. White, who defined the class, takes THN as the
  energy deposited if every product stops where it is made, neutrons and photons included, and
  has the code subtract the PHN of the particles it transports. With that definition PHN is
  never above THN. ACER adds the charged particles only, so subtracting its neutrons' PHN takes
  away an energy that was not there. The MCNP manual does not say which one it reads, and no
  MCNP run has settled it.
- **The heating sums energies, not balances.** {eq}`eq-photonuclear-tables-thn` adds the mean
  energies of the products the evaluation states. ACER builds its THN from $E + Q$ terms: with
  $Q = 0$ in MT 5 that keeps every emitted nucleon's binding energy as heat (5.1 MeV per
  collision in Bi-209 at 8 MeV, where the recoil is a fraction of a keV), counts capture twice and adds the law-2
  particles' energy: for H-2 its THN is 2.5 times $E + Q$, the whole energy there is. The balance $E + Q - \sum_{n,\gamma} y\langle E'\rangle$ is not used
  instead: MT 5 states no $Q$, because it lumps channels.
- **The nuclei of MT 5 without a distribution do not heat.** MT 5 gives the mean number of each particle and
  not which ones leave together, and the momentum left to a nucleus depends on that. In the photodisintegration
  of Li-6 at 5 MeV, whose open channels are known, the momentum of the mean products gives 715 keV and the
  channels 2.5 keV. Heating by it would put in the table an energy that nobody states, so it stays out, as in
  a neutron table ({doc}`heating`). In 38 evaluations of ENDF/B-VIII.1 that do state these recoils, the momentum
  of the mean products gives them with a median error of 3 to 8 % between 10 and 50 MeV, and of 19 % at 100 MeV and 31 %
  at 140 MeV, where it is too high. So it serves
  to say how much is missing: of all the heat, 0.3 % at 15 MeV and 1.0 % at 140 MeV (medians of the 168
  evaluations without them), and 17 % at 15 MeV in the worst, F-19. It weighs more in what stays at the collision when
  neutrons and photons are followed: medians of 69 % at 15 MeV and 2.7 % at 140 MeV (measured 2026-12-24).
- **Each reaction starts at its first evaluated energy**, as in ACER. A neutron table
  starts one point below the first non-zero value; here the evaluation's threshold point is
  kept so that the reactions keep their stated ranges.

## Limits and failure modes

- Cosines are written to $2^{-30}$. Where a two-body product is slower than the centre of mass its
  density has an integrable infinity at the edge of the cone, and at the energy of a product at rest
  in the centre of mass that of a continuous spectrum has one at $\mu = 1$. The table follows them
  to that resolution, with the exact probability in the step that ends at $\mu = 1$ (when it is more than
  $10^{-5}$ of the table), and the check of the finished table leaves out the cosine intervals narrower than two and a half of these steps.
  The table follows the cosines inside a cone wider than $2^{-21}$ in $1 - \mu$ and the check looks inside one
  wider than $2^{-20}$. A narrower one (the first $10^{-9}$ of the energy above a threshold) has too few of these
  steps for the tolerance.
- A photon whose nucleus moves with $\gamma\beta$ under $10^{-9}$ (an incident energy under about 1 eV per unit of mass number)
  gets the change of frame of $10^{-9}$: a smaller one is lost in the rounding of its energy. Its spectrum is within $1.1\times10^{-7}$ of
  that of a nucleus at rest. In ENDF/B-VIII.1 this is the first table, at $10^{-5}$ eV, of Zr-90 and of Sn-118 (measured 2026-12-25;
  `kika/processing/tabulation/tests/test_boosted.py::test_a_photon_of_nearly_no_energy_keeps_its_spectrum` holds a
  constructed one to $10^{-6}$).
- Within one incident energy, what a zone loses is bounded between the cosines looked at too. Between two
  incident energies the joint probabilities are compared on a mesh of 129 cosines, and 129 more inside a
  cone, by 130 or more energies. An edge of the evaluated spectrum moves across it from one incident energy
  to the next, and between two points of the mesh the error can be over its limit.
- {py:class}`~kika.processing.tabulation.check.TableCheckError` when a finished table, read again, is
  farther from the evaluation than its tolerance.
- {py:func}`~kika.endf.photonuclear_ace` raises {py:class}`~kika.endf.ProcessingOutputError`:
  - `ace-failed` for a tape that is not photonuclear, for one with resonance parameters,
    and when the table cannot be built or does not read back as written;
  - `ace-table-exists` when the `xsdir` already names the table, unless `replace=True`; the table file is
    written by then and stays.
- {py:func}`~kika.ace.processing.photonuclear.photonuclearTable` raises `NotImplementedError` for what it does not write: a
  product stated in the centre of mass in a form other than Kalbach-Mann, a Legendre series or an isotropic
  tabulated spectrum (an N-body phase space, a tabulated cosine); discrete lines in the centre of mass; a
  Kalbach-Mann distribution in the laboratory; a primary photon; one particle in both frames in one reaction; a
  prompt chain with delayed families; a two-body angle with a step in the incident energy; and the elastic
  scattering of the photon (MT 2). It raises `ValueError` when 10 000 outgoing energies do not hold the joint
  probability, and `KeyError` when a mass it needs is not in AME2020. {py:func}`~kika.endf.photonuclear_ace` gives each of
  them as `ace-failed`.
- The tables are large (see *Validation*): the length of the heaviest, 380 million numbers in Co-59, is within what
  the header of the format can state, but the reader needs the memory for it. No run of MCNP has read one of them.
- What stays at the collision lacks the recoil of the nuclei of MT 5 when the evaluation gives them no distribution.
- The recoil of the other residuals without a distribution neglects the correlations between the
  emitted particles' momenta but for the recoil they share. It is exact for one emitted particle and,
  with two, the mean of the two orders in which they can leave.
- The decoder ({py:func}`kika.ace.read_ace`) refuses a table whose locators fall outside
  `XSS`, whose counts do not fit their blocks, with a particle kind not in the seven, a
  frame other than ±1 or a yield record of an unknown MFTYPE.

## Validation

- Format: the six tables NJOY2016 writes for its photonuclear tests (U-235 and Bi-209 of
  ENDF/B-VIII.0, Co-59, He-3 and Pu-239 of the IAEA library, Ra-226 of TENDL-2019) and an
  LA150u table (C-12) are read, encoded from what was read and written: words, integer
  spellings and bytes come back unchanged
  (`kika/ace/tests/test_photonuclear_ace.py::test_a_table_reads_and_writes_back_byte_for_byte`,
  run where those tables are on disk).
- Kinematics and systematics without data: Eq. {eq}`eq-photonuclear-tables-kalbach`
  normalised and with $\langle\mu\rangle = r(\coth a - 1/a)$ to $10^{-10}$
  (`kika/processing/tabulation/tests/test_boosted.py`); the photon slope
  is the neutron's times its factor; AME2020 gives He-3's break-up Q; the two-body energies
  conserve energy and momentum; a product at rest in the centre of mass has $\tfrac12 m_b\beta^2$ in the laboratory, with
  the photon's $\beta$
  (`kika/ace/tests/test_photonuclear_tables.py`).
- The laboratory tables without data (`test_boosted.py`): $1.2\times10^{6}$ products drawn on a
  regular mesh of the centre of mass and sent to the laboratory by their four-momenta, against what a
  reader of law 61 samples from the table, for a neutron, a proton, an alpha particle, a photon and the
  neutron of a two-body reaction, faster and slower than the centre of mass.
  The joint probabilities agree within $10^{-3}$, the mean energy and the mean momentum along the
  photon within $10^{-3}$.
- Content, on ENDF/B-VIII.1 where it is on disk (`test_photonuclear_tables.py`):
  - H-2's heating is $E + Q$, the energy its photodisintegration gives the two particles, to
    $10^{-6}$ from the threshold of the exact kinematics on (`::test_deuteron_photodisintegration_heats_by_the_exact_balance`);
  - the heating numbers of O-16 times its total, read between the energies of the table, are the heat of each
    particle and what stays when all are followed, to $1.3\times10^{-3}$
    (`::test_the_heat_read_lin_lin_is_the_one_of_the_evaluation`);
  - Fe-56, whose nuclei of MT 5 have no distribution, heats by its particles alone, and the report says what is
    missing (`::test_the_nuclei_of_mt_5_without_energy_do_not_heat_and_are_reported`);
  - He-3's productions, read between the energies of the table, are the yields times the cross
    section of the evaluation to $10^{-3}$
    (`::test_productions_read_lin_lin_are_yield_times_cross_section`);
  - He-3's deuteron takes what the $p + d$ channel's Q leaves
    (`::test_lumped_two_body_takes_the_channel_q`);
  - W-180, whose capture states no photon, heats by $E$ at its first energy, where nothing else is open
    (`::test_a_particle_nothing_distributes_leaves_its_energy_at_the_collision`);
  - U-235's fission neutrons are $\bar\nu_p + \bar\nu_d$, with one law per delayed family
    (`::test_fission_neutrons_include_the_delayed_ones`), and Pu-238's, which has no delayed
    spectrum, are $\bar\nu$ of MT 452
    (`::test_delayed_neutrons_without_a_spectrum_are_counted_with_the_prompt_ones`);
  - {py:func}`kika.endf.photonuclear_ace` writes He-3's table, which reads back
    (`::test_photonuclear_ace_writes_a_table_that_reads_back`).
- Against NJOY2016.78 ACER `iopt = 5`, after RECONR at 0.001 as its tests run it, on
  sixteen ENDF/B-VIII.1 evaluations (H-2, He-3, Be-9, C-12, O-16, Ca-40, Fe-56, Co-59,
  Zr-90, Nb-93, Pb-208, Bi-209, Th-232, U-235, U-238, Pu-239), on the energies both grids
  have (measured 2026-12-24):
  - the same reactions (but the sums MT 201 and 203-207 that NJOY writes for Zr-90) and particle kinds, and the
    same reactions for each particle but Co-59's photons, where kika has the de-excitation ones;
  - cross sections within $5\times10^{-7}$ (NJOY's seven digits), except U-235 and U-238, which
    state a law other than lin-lin, within $7\times10^{-4}$ (NJOY linearises to $10^{-3}$, kika to
    $10^{-4}$);
  - production cross sections within $2\times10^{-5}$, except where kika writes what NJOY drops:
    Co-59's de-excitation photons, and the delayed neutrons of Th-232, U-235, U-238 and Pu-239
    (0.1 to 2.3 % at most);
  - the heat of each particle (its heating number times the total) within $3\times10^{-5}$ in Pb-208, and in
    Ca-40 within $4\times10^{-4}$ but for the deuteron ($1.1\times10^{-3}$). In the others the medians are
    at most $1.2\times10^{-2}$, except He-3's deuteron, which takes its channel's $Q$ (31 %). The largest differences are
    just above a threshold: 37 % for the alpha particle of Be-9 at 2.7 MeV, 29 % for its neutron at 1.69 MeV, 21 % for
    the neutrons of Nb-93 at 9 MeV and 20 % for those of Fe-56 at 11.5 MeV and for the photons of Th-232 at 5 MeV;
  - at the energies that the evaluation states, the mean energy of the neutrons of MT 5 of Fe-56 and Nb-93 against
    the products of the evaluated spectrum sent to the laboratory one by one: kika within $4\times10^{-4}$ and
    NJOY within $7\times10^{-3}$, but for Fe-56 at 12 MeV, where it is $2.7\times10^{-2}$ above. Between two
    of those energies NJOY takes the mean as linear, and kika the mean of the spectrum that a code samples there,
    read by unit base;
  - THN less the neutrons' and photons' PHN, against NJOY's THN, within $10^{-4}$ for Pb-208, Ca-40, U-238
    and Pu-239; elsewhere the differences of the heating bullets above.
- The whole ENDF/B-VIII.1 photonuclear sublibrary (222 evaluations) through
  {py:func}`kika.endf.photonuclear_ace` of the development version that follows 0.6.0, with its fixed tolerance of $10^{-3}$
  (measured 2026-12-25): every table is written and read back strictly.
  NJOY2016.78's own reader of photonuclear tables (ACER `iopt = 7`, the check its tests run) reads 211 and
  writes them back with the same NXS, JXS and XSS. The other 11 were not given to it: they are longer than its array of
  50 million numbers, whose length is fixed when it is compiled.
- What is left where a channel has just opened, in the same run: 14 543 pairs of incident energies in 172 evaluations, narrower
  than the thermal spread of the photon energy and more than $10^{-3}$ apart in the joint cumulative
  (0.61 at most, in Y-89). In all of them the energy of the product is under 161 of those widths, or it is slower than
  the centre of mass.
- Size and time, in the same run: 73 GB in ASCII, 150 MB at the median, 11 tables over 1 GB and 7.7 GB the largest
  (Co-59). One thread takes 7 minutes of an i9-11900K at the median and 1.2 hours at most, and the memory is 0.6 GB at the
  median and 20 GB for Co-59. On the sixteen evaluations above kika's tables are 85 times NJOY's in all (36 at the
  median, 2.8 for Th-232, 2300 for He-3). NJOY copies the incident energies of the evaluation; kika adds those that
  the reading between them needs, 2.9 tables for each one stated in continuous spectra and 3.1 in two-body reactions, and writes
  a two-body product as an energy spectrum with its cosines, some 5000 numbers per table.

## Diagnostics

The report of {py:func}`~kika.ace.processing.photonuclear.photonuclearTable` (`table.report`)
says, in its lists `warnings`, `approximations` and `losses`:

- which MTs were left out as sums, and which of those the evaluation states more than $10^{-3}$ away from the sum of
  their parts (in ENDF/B-VIII.1, the MT 3 of Be-9, by 0.45 % at 20 MeV);
- for each product taken to the laboratory, the incident energies added, and between how many pairs of
  them the reading is off by more than its tolerance because the channel has just opened, with the largest
  error and its energy;
- how many energies the productions added to the grid, and how many the heating, and how many intervals of
  $10^{-9}$ of the energy were left with the heat off by more than its bound;
- the particles that a reaction gives several times, written as one entry, and the delayed families written with the
  prompt neutrons;
- the reactions whose evaluation states no photons and whose particles leave part of $E + Q$, with
  the largest energy per collision that the heating lacks;
- which delayed families have no spectrum, and the share of the fission neutrons they are;
- that residuals without a distribution were given their momentum-balance recoil, and in
  which MTs;
- the energy that the nuclei of MT 5 without a distribution would have by momentum balance, which is not in the
  heating: per collision, and as a part of the heat, where the cross section is largest, and its largest value;
- that fission without MF 1 MT 458 keeps the delayed betas' and gammas' energy local;
- the particles without a distribution, with their reactions, the largest share those
  reactions have of the total cross section and its energy;
- a stated $Q$ that is more than 0.1 MeV from the masses, where the heating rests on it;
- each product left out, and why (no distribution, no multiplicity, no Monte Carlo form).

The sums, the grid, the recoils and fission's betas are the method. The others should be read.

## Implementation

- {py:mod}`kika.ace.processing.photonuclear.tables`: reactions, grid, products, two-body
  kinematics, de-excitation photons, delayed neutrons, heating
  ({py:func}`~kika.ace.processing.photonuclear.photonuclearTable`). The masses are
  `data/ame2020_masses.npz`, regenerated by `data/make_ame_table.py`.
- {py:mod}`kika.processing.tabulation.boosted`: the products of the centre of mass in the
  laboratory, their mean energies and the photon's Kalbach shape. The neutron's slope that the photon's scales is in
  {py:mod}`kika.processing.tabulation.kalbach`, translated from OpenMC's `kalbach_slope`, which takes mass numbers for the
  separation energies and natural carbon as C-12; the licence page lists it with its notice. The two integrals that take most of the time are
  compiled (`_boosted_native`, C), with a NumPy version that gives the same numbers to $3\times10^{-6}$ of
  themselves. The checks of the finished tables are in
  {py:mod}`kika.processing.tabulation.check`.
- {py:mod}`kika.processing.heating`: the mean laboratory energies of the rest, with the photon's
  centre-of-mass velocity.
- {py:mod}`kika.ace.encoders.photonuclear`: the layout.
- {py:mod}`kika.ace.parsers.parse_photonuclear` and {py:mod}`kika.ace.classes.photonuclear`:
  decoding and the decoded table.
- {py:mod}`kika.endf.process`: the entry point, header and `xsdir`.

## References

- A. C. Kahler (ed.), *The NJOY Nuclear Data Processing System, Version 2016*,
  LA-UR-17-20093, Los Alamos National Laboratory (2016): ACER, `iopt = 5`.
- ENDF-6 Formats Manual, CSEWG Document ENDF-102, BNL-203218-2018-INRE (2018): §1.2,
  §6.2.3.2 (Kalbach-Mann for incident photons), §12, §14.
- M. C. White, *Development and Implementation of Photonuclear Cross-Section Data for Mutually
  Coupled Neutron-Photon Transport Calculations in the Monte Carlo N-Particle (MCNP) Radiation
  Transport Code*, LA-13744-T, Los Alamos National Laboratory (2000): p. 60 (the frame) and appendix A (the table).
- M. B. Chadwick, P. G. Young and S. Chiba, *Photonuclear angular distribution systematics
  in the quasideuteron regime*, J. Nucl. Sci. Technol. 32, 1154-1158 (1995).
- W. J. Huang, M. Wang, F. G. Kondev, G. Audi and S. Naimi, *The AME 2020 atomic mass
  evaluation (I)*, Chinese Physics C 45, 030002 (2021); M. Wang et al., *(II)*, ibid. 030003.
- P. K. Romano et al., *OpenMC: A state-of-the-art Monte Carlo code for research and development*, Ann. Nucl.
  Energy 82, 90-97 (2015): `openmc.data.kalbach_slope`.
- C. Kalbach, *Systematics of continuum angular distributions: extensions to higher
  energies*, Phys. Rev. C 37, 2350 (1988).
