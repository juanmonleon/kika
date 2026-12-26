# Computing heating (KERMA) and damage cross-sections

```{admonition} At a glance
:class: note
**Computes:** the energy per reaction that stays where a neutron reacts, as cross-sections: heating (MT 301), heating with the photons deposited on the spot (MT 901), damage energy (MT 444), and displacements (NRT and arc-dpa).
**Applies to:** incident-neutron evaluations of one nuclide, at 0 K or broadened, with their secondary distributions.
**Entry points:** {py:func}`kika.processing.heating.heatingOf`, {py:func}`kika.endf.process_endf`, {py:func}`kika.hdf5.processing.processSuite`.
**Status:** experimental — since 0.5.0.
```

```{versionchanged} unreleased
The method of the whole page, and with it MT 301, MT 901 and MT 444 (`CHANGELOG.md`, *Unreleased*).
```

## Background

The **KERMA** (kinetic energy released in matter) of a reaction is the kinetic energy it gives
to charged particles and to the nucleus it leaves. These stop within micrometres, so their
energy heats the place of the collision. Neutrons and photons carry theirs elsewhere, and a
transport code follows them. Multiplied by the cross-section, the KERMA becomes a response in
eV·b whose integral over the flux is the heat produced per atom. The ENDF-6 format (Evaluated
Nuclear Data File) keeps the section numbers MT 301 to 450 for these responses, MT 301 being
the sum over reactions (ENDF-6 §0.4, table 13).

The nucleus that recoils in a solid spends part of its energy on electrons and part on moving
other nuclei. The second part is the **damage energy**, MT 444. Dividing it by the energy it
takes to displace an atom gives the number of displacements, which is how radiation damage of
structural materials is usually reported (dpa, displacements per atom).

An evaluation seldom states the KERMA. It gives cross-sections, Q values and distributions of
the emitted particles, often from different sources, and the energies do not always add up to
what the reaction has available. There are two ways to a heating number. The **energy balance**
subtracts from the available energy whatever leaves, and calls the rest heat. The **direct
sum** adds up what the charged particles and the recoil carry. They agree when the evaluation
conserves energy; when it does not, the balance puts the discrepancy in the heat and the direct
sum leaves it in view.

## What it computes

For an incident energy $E$ (laboratory, eV), each reaction $r$ has a ledger, in eV per reaction:

$$
E+Q_r=N_r+G_r+H_r+\Delta_r .
$$ (eq-heating-ledger)

$Q_r$ is the Q value of everything the reaction emits (QM of MF 3, corrected as
{eq}`eq-heating-breakup-q` says), $N_r$ the mean laboratory energy of its neutrons, $G_r$ that
of the photons the evaluation states for $r$ itself, and $H_r$ the **heat**: the mean kinetic
energy of its charged particles and of its residual nucleus. $\Delta_r$ is the **energy
defect**, what the evaluation leaves without a product. It can have either sign. With
$\sigma_r(E)$ in barns, the outputs are

$$
\begin{aligned}
\text{MT 301}&=\sum_r\sigma_rH_r+\sigma_f\,E_{FR},\\
\text{MT 901}&=\sum_r\sigma_r\,(E+Q_r-N_r)+\sigma_f\,(E_{FR}+E_{GP}),\\
\text{MT 444}&=\sum_r\sigma_r\,\langle T_d\rangle_r ,
\end{aligned}
$$ (eq-heating-outputs)

all in eV·b. The sums over $r$ run over the reactions that exclude one another (no reaction is
counted again through a sum such as MT 4); in the first two they leave out fission, which has its
own term. $\sigma_f$ is the fission cross-section, and
$E_{FR}$, $E_{GP}$ the kinetic energy of the fission fragments and the prompt photon energy per
fission. MT 5 states no $Q$: its term in MT 901 is $H_5+G_5$. $T_d$ is the
damage energy of a recoil and $\langle\cdot\rangle_r$ the mean over what reaction $r$ emits.

**MT 301 is for a calculation that transports the photons.** MT 901 is for one that does not:
everything that the neutrons do not take away stays where the reaction happens. The displacement cross-sections
$\sum_r\sigma_r\langle N_d\rangle_r$, in b·displacements, use a model
$N_d(T_d)$ of the displacements one recoil makes ({eq}`eq-heating-displacements`).

MT 901 is not an ENDF-6 number: it is the one OpenMC reads as local heating.

Parts of the sums can be asked for (`heatingPartials` in `processSuite`, or `partialsOf` on the
result), with the numbers of HEATR (the heating module of NJOY): 300 + MT for the heat of one
reaction, 303, 304, 318, 401 and
403 to 407 for groups of them (nonelastic, inelastic, fission, everything that absorbs the neutron
without fission, and each charged particle), 445 to 447 for the damage of the elastic, the inelastic
and that absorption, and 442 for
the photon energy. MT 443 is HEATR's kinematic check of the heat; it is a diagnostic, not a
bound.

The energy defect is delivered per reaction and per energy, and is not in MT 301. In MT 901 each
reaction leaves $H_r+G_r+\Delta_r$, the defect with its sign. With the energy the evaluation gives the
neutrons it adds up to $E+Q$ in every reaction but MT 5 and fission, whatever the photons of the file are.

## Method

### Kinematics

All kinematics are relativistic (ENDF-6, appendix E), with $c=1$ and energies in eV. Let
$m_n$ be the neutron rest energy ($1.00866491595\times931.49410242$ MeV) and $M=Am_n$ the
target's, $A$ being its mass in neutron masses. The neutron brings a momentum $P$, the total
energy in the centre of mass is $W$, and the kinetic energy available there is $K_c$:

$$
P^2=E(E+2m_n),\qquad W^2=(m_n+M)^2+2ME,\qquad K_c=\frac{2ME}{W+m_n+M}.
$$ (eq-heating-cm)

The centre of mass moves with $\sinh\eta=P/W$. A product of rest energy $m_b$, with mean
kinetic energy $\langle T\rangle$ and mean momentum along the beam $\langle p_z\rangle$ in the
centre of mass, has in the laboratory

$$
\langle K\rangle=\langle T\rangle+(\cosh\eta-1)\left(\langle T\rangle+m_b\right)
+\sinh\eta\,\langle p_z\rangle ,\qquad
\cosh\eta-1=\frac{P^2}{W\left(W+E+m_n+M\right)} .
$$ (eq-heating-boost)

The second form avoids the loss of figures of $\cosh\eta-1$ at low energy. A recoil whose
momentum squared is $p^2$ has the kinetic energy

$$
K(p^2,M_R)=\frac{p^2}{\sqrt{M_R^2+p^2}+M_R}.
$$ (eq-heating-kinetic)

### Mean energies of the emitted particles

The distributions of the neutrons and photons are the ones the transport files carry
({doc}`tabulation`), so the heat and the transported particles agree. Those of the charged
particles and recoils, which the files do not carry, come from the evaluation. For each emitted
particle the moments $\langle T\rangle$, $\langle T^2\rangle$ and $\langle p_z\rangle$ are
computed at the incident energies where the evaluation tabulates its distribution, in the frame
it is given in, and {eq}`eq-heating-boost` takes them to the laboratory.

Between two tabulated energies the distribution is the one the interpolation law of the file
defines (ENDF-6 §0.5.2.2). Take the unit-base law, with tables $p_1$, $p_2$ over the outgoing
ranges $[a_1,b_1]$, $[a_2,b_2]$ and $f$ the fraction of the way from $E_1$ to $E_2$. The mean is

$$
\langle E'\rangle=a+(b-a)\left[(1-f)\frac{\langle E'\rangle_1-a_1}{b_1-a_1}
+f\,\frac{\langle E'\rangle_2-a_2}{b_2-a_2}\right],\qquad
\begin{aligned}a&=(1-f)a_1+fa_2,\\ b&=(1-f)b_1+fb_2,\end{aligned}
$$ (eq-heating-unit-base)

which is quadratic in $f$: a straight line between $\langle E'\rangle_1$ and
$\langle E'\rangle_2$ is another distribution. Without unit base (the plain blend of the two
tables) the moments are linear in $f$. File 6 admits only the unit-base and the corresponding-point
laws, but many files join its tables with the plain one (INT=2). Their neutrons, charged particles and
recoils are read by unit base, because the plain blend gives them energies above the kinematic
limit; their photons are read as the file says. Outside its tables a distribution keeps the moments of the
nearest one.

The yield $y_i$ of a particle is the table of the evaluation. MF 13 gives photons as a production
cross-section $\sigma_\text{prod}(E)$ with its own interpolation law. There
$y=\sigma_\text{prod}(E)/\sigma(E,T)$ at every energy, with the cross-section $\sigma$ that the heat
multiplies it by, so that the photons delivered are $\sigma_\text{prod}$ at every temperature. The ACE and HDF5 files carry the same
production ({doc}`photon-production`).

### The recoil of a two-body reaction

When one particle leaves a residual in a known state, energy and momentum fix both. With the Q
value of the level, $Q_I$ (QI of MF 3), an emitted particle of rest energy $m_b$ has a partner of
rest energy $M_p=m_n+M-Q_I-m_b$ and, in the centre of mass,

$$
K'=\max(K_c+Q_I,0),\qquad T^*=\frac{K'(K'+2M_p)}{2(K'+m_b+M_p)},\qquad p^*=\sqrt{T^*(T^*+2m_b)} .
$$ (eq-heating-two-body)

Only the mean cosine $\bar\mu$ of the emission in the centre of mass enters the mean energy: the
particle has $\langle p_z\rangle=p^*\bar\mu$ in {eq}`eq-heating-boost`, and the recoil the rest.
For the elastic, on a target at rest, this gives

$$
H_2^{\,0}=\frac{MP^2}{s}\,(1-\bar\mu),
$$ (eq-heating-elastic-rest)

whose limit at low energy is the familiar $2AE(1-\bar\mu)/(A+1)^2$.

### Elastic scattering on a gas

At a temperature $T$ the target moves, and a slow neutron can leave with more energy than it
brought. The elastic heat is the average over a Maxwellian gas (the model of the Doppler
broadening, {doc}`doppler-broadening`) with the 0 K cross-section $\sigma_0$ and the mean cosine
$\bar\mu$, both at the relative energy. In units of the most probable speed of the gas,
$x_n=\sqrt{AE/k_BT}$ is the neutron's speed and $x$ the relative speed, whose energy is
$E_x=x^2k_BT/A$. With $e_\mp=e^{-(x\mp x_n)^2}$,

$$
\begin{aligned}
H_2&=\frac{2k_BT}{(A+1)^2}\,
\frac{\int_0^\infty x^2\sigma_0(E_x)\,[1-\bar\mu(E_x)]\,B(x)\,dx}
{\int_0^\infty x^2\sigma_0(E_x)\,(e_--e_+)\,dx},\\
B(x)&=(A+1)\left[x\,x_n(e_-+e_+)-\tfrac12(e_--e_+)\right]-Ax^2(e_--e_+).
\end{aligned}
$$ (eq-heating-gas)

The integrals cover $|x-x_n|\le6$, cut at the points of $\sigma_0$ and of $\bar\mu$, with
Gauss-Legendre rules on each piece. The gas is Newtonian; the result is multiplied by the ratio
between {eq}`eq-heating-elastic-rest` and its low-energy limit, which matters only at energies
where the gas no longer does. $H_2$ is negative where the gas heats the neutron. At 0 K, and
above the ceiling `thnmax` if one is given (the energy where the Doppler broadening stops),
$H_2=H_2^{\,0}$.

### The recoil from the momentum of what is emitted

When the evaluation states the emitted particles and not the residual, the residual takes the
momentum they leave. An evaluation gives the law of each particle and not how they are
correlated, so a rule is needed for more than one. In the centre of mass, let particle $i$ have
the yield $y_i$, the rest energy $m_i$, the mean squared momentum
$\langle p_i^2\rangle=\langle T_i^2\rangle+2m_i\langle T_i\rangle$ and the mean momentum along
the beam $\langle p_{z,i}\rangle$, and let $M_c=m_n+M$. kika takes

$$
\begin{aligned}
\Pi&=\sum_iy_i\langle p_{z,i}\rangle ,\qquad
\langle P_R^2\rangle=\Pi^2+\sum_i\rho_i\left[y_i\langle p_i^2\rangle-v_i\right],\\
\rho_i&=1-\frac{\sum_{j\ne i}y_jm_j+\max(y_i-1,0)\,m_i}{M_c-m_i},\qquad
v_i=\begin{cases}y_i\langle p_{z,i}\rangle^2&y_i\ge1,\\ (y_i\langle p_{z,i}\rangle)^2&y_i<1.\end{cases}
\end{aligned}
$$ (eq-heating-momentum)

The residual, of rest energy $M_R=M_c-Q_I-\sum_iy_im_i$, has the kinetic energy
$K(\langle P_R^2\rangle,M_R)$ of {eq}`eq-heating-kinetic` and the momentum $-\Pi$ along the beam in
{eq}`eq-heating-boost`. The photons enter the sum with $m_i=0$. The factor $\rho_i$ says that a
particle leaves symmetrically from whatever emits it, so the particles that are still inside
share its recoil and later carry their part away. For one particle $\rho=1$ and the result is
exact. For two it is the mean over the two orders of emission.

### Which rule each reaction takes

The heat $H_r$ is the first of these that applies. $\langle E'_n\rangle$ is the mean laboratory
energy of the neutrons, $e_c$ the energy that the levels of the residual give to conversion
electrons, and the name in parentheses the one the report uses.

1. **Elastic** (`two-body`): {eq}`eq-heating-gas`.
2. **Inelastic level, MT 51-90, whose residual stays whole** (`two-body`; the flag LR of MF 3, which says how the residual
   breaks up, is 0, 31, 39 or 40):
   $H_r=E+Q_I-\langle E'_n\rangle+e_c$.
3. **Inelastic level whose residual breaks up into charged particles** (`two-body`; any other LR but 1,
   whose particles are in MF 6 and which goes to rules 5 to 7):
   $H_r=E+Q_r-\langle E'_n\rangle-G_r$.
4. **Charged-particle level** (`two-body`; MT 600-648, 650-698, 700-748, 750-798, 800-848):
   $H_r=E+Q_I+e_c$.
5. **Any other, with all its charged particles and its residual stated** (`stated`): the sum of
   their mean energies.
6. **Any other, with its light particles stated and not its residual** (`momentum`): the sum of
   their mean energies plus the recoil of {eq}`eq-heating-momentum`.
7. **The rest** (`balance`): $H_r=E+Q_r-N_r-G_r$. These are the reactions that emit a charged
   particle without a distribution, the levels that break up into further neutrons, and the MT
   numbers that do not say which particles come out.

Three reactions are apart:

- **MT 5**: what its stated charged particles and recoils carry; zero, with a note, if there are
  none. The report calls it `stated` or `nothing stated` and gives it no defect.
- **Capture, MT 102** (`recoil`): {eq}`eq-heating-capture`.
- **Fission** (`release`): $E_{FR}$.

The light particles are p, d, t, He-3 and the alpha. For two bodies, energy conservation between
them is the direct sum: $E+Q_I$ is the kinetic energy of both and nothing else. The excitation
$Q_r-Q_I$ of the level then goes to the photons $G_r$ and, if they do not take it all, to
$\Delta_r$. When the level breaks up, the excitation becomes kinetic energy of the fragments and is
heat.

**The balance is the exception.** A particle that is emitted with an energy nobody
states can only be had by difference, so there $\Delta_r=0$ by construction and any error of the
evaluation is in the heat. The other rules leave

$$
\Delta_r=E+Q_r-N_r-G_r-H_r .
$$ (eq-heating-defect)

For MT 5, whose Q value describes no single reaction, no defect is computed.

### The Q value of a residual that breaks up

A reaction whose residual breaks up (LR, ENDF-6 §3.4.4 and appendix B.2) should
state in QM the Q value of all it emits (ENDF-6 §3.3.2). Some evaluations give that of the first
step alone, and the energy of the breakup would then appear as heat, or be missing from it. For
MT 51-91 and 600-849 with such a flag, kika compares QM with the first step's $Q_1$ from atomic
masses (AME2020). If they agree within 50 keV, QM left the breakup out and the Q value becomes

$$
Q_r=Q_1+\sum_\ell w_\ell\Bigl(m_\text{left}-\sum_jm_{\ell,j}\Bigr) ,
$$ (eq-heating-breakup-q)

with $m_\text{left}$ the mass of the nucleus the first step leaves and $m_{\ell,j}$ those of the
pieces of breakup $\ell$. The pieces of a breakup are its light particles and the rest of the
nucleus. For LR = 1 there is one breakup for each light particle whose yield the evaluation
states beyond that of the MT, and $w_\ell$ is that extra yield. For the other flags there is one,
into the particles the flag names, with $w=1$ for MT 91 and $w=1-\min[1,G_r/(Q_1-Q_I)]$ for
a level, whose photons say what fraction of the residuals stays whole. The Q value is one number,
so $G_r$ and the extra yields enter with their largest values over energy. The new value is used if
it differs from $Q_1$ by more than 50 keV. If a mass is not known, QM stands.

### Radiative capture

A capture leaves one nucleus of rest energy $M_R=(A+1)m_n-Q$. It is hit once by the neutron and
then once by each photon it emits, and all this is over before it slows down. So there is **one
recoil, with the sum of the momenta**. The photons leave in independent directions, so the
cross terms average to zero:

$$
H_{102}=K\!\left(P^2+\sum_iy_i\langle E_{\gamma,i}^2\rangle,\;M_R\right).
$$ (eq-heating-capture)

Which photons are in the sum depends on what the evaluation gives at that energy:

- **Photons of its own** (MF 12, 13 or 6 on MT 102): those. What they leave of $E+Q$ is
  $\Delta_{102}$.
- **A single photon given in the centre of mass** (a two-body law): the recoil of
  {eq}`eq-heating-two-body` with $m_b=0$ and the photon's angular distribution.
- **None of its own, but photons on MT 3**: photons with the spectrum of MT 3, whose number is
  multiplied by the factor that makes their energy the whole energy of the capture,

  $$
  y_i\to y_i\,\frac{E+Q}{\sum_jy_j\langle E_{\gamma,j}\rangle}.
  $$ (eq-heating-capture-sum)

- **None at all**: one photon with all the available energy, $p^*$ of {eq}`eq-heating-two-body`
  with $m_b=0$. For a given energy one photon is the largest kick, so this recoil is an
  **upper bound**.

In the last two cases the rest of the energy, $E+Q-H_{102}$, is photon energy. The photons of
MT 3 take what they cover of it (next section). What nobody covers is in MT 901 and in
$\Delta_{102}$, never in MT 301.

### Photons stated on a sum of reactions

An evaluation may state its photons on a sum: MT 3 (nonelastic), MT 4 (all inelastic), MT 16,
or MT 103 to 107 over their levels. Such photons carry energy away from the members that have no
photons of their own, and the file does not say how much from each. kika takes the sums from the
smallest to the largest. For the sum $s$, with $\sigma_sG_s$ the energy its photons carry
(eV·b), and among the members $r$ that neither have photons of their own nor were served by a
smaller sum:

1. The members with a direct heat say what is theirs: their defect $\Delta_r$, when positive,
   and for a fission without photons of its own $E_{GP}$.
2. What the photons have left is taken from the members closed by difference. Let $F_r$ be the
   part of their energy that came out of a subtraction: the whole heat of a `balance`, the
   excitation $Q_r-Q_I-G_r$ of a level that breaks up, $E+Q-H_{102}$ of a capture without
   photons of its own. All give the same fraction $\kappa_s$:

$$
\begin{aligned}
\kappa_s&=\min\left[1,\;\max\left(0,\;
\frac{\sigma_sG_s-\sum_{\text{direct}}\sigma_r\max(\Delta_r,0)}
{\sum_{\text{closed}}\sigma_rF_r}\right)\right],\\
\Delta_r&\to\Delta_r+\kappa_sF_r,\qquad H_r\to H_r-\kappa_sF_r\quad(r\ne102) .
\end{aligned}
$$ (eq-heating-share)

   The heat of the capture is its recoil and does not change: $\kappa_s$ only says how much of its
   photon energy the photons of the sum account for.
3. If the photons do not reach the energy that was left to them, the shortfall is, with the
   $\Delta_r$ of step 2,

$$
U_s=\max\Bigl(\sum_r\sigma_r\max(\Delta_r,0)-\sigma_sG_s+\sum_{s'\subset s}U_{s'},\,0\Bigr) .
$$ (eq-heating-uncovered)

   Here $r$ is every member not served by a smaller sum, also those with photons of their own: what
   their products leave out is asked of the sum first. The exception is a fission with its own
   photons, whose energy release MF 1/MT 458 states.

The shortfall of a smaller sum $s'$ is first asked of the larger one that contains it, and only
the last one remains. This is the **uncovered energy**. It is in MT 901, as part of $E+Q_r-N_r$, and
not in MT 301. A photon transport calculation loses it, and the report says how much and where.

A photon section whose MT has no cross-section of its own is treated as a sum, over the levels
whose LR is that MT, and is served before the others. If the evaluation gives none of the reactions
of a sum, no $Q$ says what its photons take, and MT 901 has their energy as stated.

### Products that do not add up

The defect $\Delta_r$ is corrected nowhere. When it is positive, some energy has no product: MT 901
has it, MT 301 does not. When it is negative, the products carry more than the reaction has:
they are in MT 301 as stated, and MT 901 leaves the excess out. If the excess is of the
neutrons, MT 901 can be below MT 301, and the term of one reaction below zero.
The report names both cases above 1 % of MT 901, with the reaction and the energies, and says where
MT 901 is below MT 301. Where the missing energy is of a reaction that emits charged particles,
it also says how much MT 301 may lack: only there can it belong to something that stays.

### Fission

The heat of a fission is the kinetic energy of its fragments, which only the energy release of MF
1/MT 458 states (ENDF-6 §1.5). MT 301 takes $E_{FR}$ (the format manual's own definition of the
fission KERMA) and MT 901 adds the prompt photons $E_{GP}$, both at the incident energy. Where
fission states no photons of its own and MT 3 has them, $E_{GP}$ says how much of them is of the
fission. The prompt neutrons are transported. The delayed betas and photons
($E_B$, $E_{GD}$) are in neither MT 301 nor MT 901: the fission products release them later, as
they decay, and how much depends on the history of the material.

### Damage energy

The damage energy of a recoil follows Lindhard's partition in the form of Robinson used by the
NRT standard (Norgett, Robinson and Torrens 1975). A nucleus $(Z_r,A_r)$ with kinetic energy
$E_R$ moving in a lattice of $(Z_l,A_l)$ gives

$$
\begin{aligned}
T_d&=\frac{E_R}{1+k_L\left(3.4008\,\zeta^{1/6}+0.40244\,\zeta^{3/4}+\zeta\right)},\qquad \zeta=\frac{E_R}{E_L},\\
E_L&=E_0\,Z_rZ_l\,\bigl(Z_r^{2/3}+Z_l^{2/3}\bigr)^{1/2}\,\frac{A_r+A_l}{A_l},\qquad
E_0=\frac{27.211386245988\ \text{eV}}{(9\pi^2/128)^{1/3}}=30.74\ \text{eV},\\
k_L&=k_0\,\frac{Z_r^{2/3}Z_l^{1/2}(A_r+A_l)^{3/2}}{\bigl(Z_r^{2/3}+Z_l^{2/3}\bigr)^{3/4}A_r^{3/2}A_l^{1/2}},\qquad
k_0=\frac{32}{3\pi}\sqrt{\frac{m_e}{m_n}}=0.07918 .
\end{aligned}
$$ (eq-heating-lindhard)

The two constants come from the Hartree energy and the masses of the electron and the neutron of
CODATA 2018. The masses $A$ are in neutron masses, which is why $k_0$ has $m_n$; with masses in u
it would be 0.07952.

**The threshold is on the damage energy.** A recoil with $T_d<E_d$ displaces nothing and counts
zero in MT 444, where $E_d$ is the threshold displacement energy. An uncharged recoil counts zero
too. $E_d$ is that of the target's element in table 4 of Konobeyev et al. (2017), which gives 81
elements with their uncertainty; among them

| Element | C | Al | Si | Cr | Fe | Ni | Cu | Zr | W | U |
|---|---|---|---|---|---|---|---|---|---|---|
| $E_d$ (eV) | 69 | 27 | 37 | 40 | 40 | 33 | 30 | 40 | 90 | 39 |

The table has no value for H, He, N, O, F, Cl, Ne, Ar, Kr, Xe, Rn, nor above U. For these
**there is no threshold**: MT 444 counts every recoil, and there are no NRT displacements. The
option `displacement_energy` (`ed` in `heatingOf`) sets a value in eV for any element, and 0 asks
for no threshold.

MT 444 averages $T_d$ over every charged product. The partition is not linear, so the mean energy
of a recoil is not enough and the average runs over the distribution. The exception is an emitted
particle that the evaluation gives with one energy or with N-body phase space, taken at its mean
laboratory energy. A centre-of-mass spectrum goes to the laboratory with the
angle that the evaluation gives with it.

- **Elastic and inelastic levels:** the two-body recoil over the angular distribution, with the
  target at rest, by Gauss-Legendre rules whose order is doubled from 8 up to 64 until two agree.
- **Capture:** the vector sum of the momenta (next section).
- **Charged particles and recoils the evaluation states:** each with its own partition in the
  target's lattice, over its spectrum.
- **A residual the evaluation does not state:** its recoil from the emitted particles. For one
  particle, over its joint energy-angle law. For several with whole yields, the momenta are drawn
  from each law independently and added as vectors. If a yield is not a whole number, one
  particle is taken: the heaviest charged one or, if only neutrons are stated, one neutron and a
  residual of the target's mass. Residuals of $Z\le2$ count nothing here.
- **A charged-particle level given by its cross-section alone:** two bodies, isotropic in the
  centre of mass.
- **Any other charged-particle reaction given by its cross-section alone:** the residual of one
  particle $(z,a)$, isotropic in the centre of mass. The two share the energy available, but at
  most the Coulomb barrier $1.029\times10^6\,zZ/(a^{1/3}+A^{1/3})$ eV. The particle is the one
  of MT 103-107 or of the continuum of its levels, and a proton for any other MT.
- **Fission:** the recoil of the target from one neutron of the prompt spectrum, isotropic in
  the laboratory. The fragments are not followed, so this is not a damage energy of fission.

### Damage of a capture

Each photon kicks the same nucleus, so $T_d$ is evaluated once, at the energy of the total
momentum. The evaluation gives the mean number $y$ of photons and their inclusive spectrum, not
which photons come together. kika lets each capture emit $\lfloor y\rfloor$ or $\lceil y\rceil$
photons, with the probabilities that give the mean $y$, drawn from that spectrum in independent
isotropic directions. The mean squared momentum is then the one of {eq}`eq-heating-capture`.

The sum of the kicks has a length $S$ whose distribution has a closed route. The projection on
an axis of an isotropic vector of length $p$ is uniform in $[-p,p]$, and projections add. The
density $g$ of the projection of the sum is therefore the convolution power of the density for
one photon, and for any function $h$

$$
\langle h(S)\rangle=2\int_0^\infty g(x)\,\frac{d}{dx}\bigl[x\,h(x)\bigr]\,dx .
$$ (eq-heating-cascade)

The convolution is done with a cosine transform over 2048 bins, one of whose edges is the momentum
of a recoil with $T_d=E_d$: the step of the damage does not fall inside a bin. The neutron's momentum $P$ is at
an isotropic angle to $S$, so the squared momentum of the recoil is uniform between $(P-S)^2$ and
$(P+S)^2$, and

$$
h(S)=\frac1{4PS}\int_{(P-S)^2}^{(P+S)^2}T_d\bigl(K(q,M_R)\bigr)\,dq .
$$ (eq-heating-kick)

The average is computed at energies chosen until it is linear between them, to $10^{-3}$ eV per
capture plus $10^{-4}$ of it, and read on the table from there. The recoil is the compound nucleus, $(Z,A+1)$. The photons are those the heat uses: its
own, those of MT 3, or a single one.

### Displacements

The number of displacements of one recoil is

$$
N_d(T_d)=\begin{cases}0&T_d<E_d,\\1&E_d\le T_d<2E_d/0.8,\\
\dfrac{0.8\,T_d}{2E_d}\,\xi(T_d)&T_d\ge2E_d/0.8,\end{cases}
\qquad
\xi(T_d)=\frac{1-c}{(2E_d/0.8)^b}\,T_d^{\,b}+c .
$$ (eq-heating-displacements)

NRT (Norgett, Robinson and Torrens) has $\xi=1$. The athermal recombination-corrected model
(arc-dpa, Nordlund et al. 2018) accounts for the atoms that fall back into place as a cascade
cools; it exists for the six elements whose constants its table 1 gives, with its own $E_d$:

| Element | $E_d$ (eV) | $b$ | $c$ |
|---|---|---|---|
| Fe | 40 | −0.568 | 0.286 |
| Ni | 39 | −1.01 | 0.23 |
| Cu | 33 | −0.68 | 0.16 |
| Pd | 41 | −0.88 | 0.15 |
| W | 70 | −0.56 | 0.12 |
| Pt | 42 | −1.12 | 0.11 |

$N_d$ is not linear in $T_d$, so it is averaged over the recoils in the same integrals as MT 444,
and not computed from MT 444. {py:func}`kika.processing.heating.dpa` folds the result with a
spectrum.

### The energies of the table

The cross-sections come linear between the energies of their grid. A heat is a cross-section times
an energy that is not linear, so the table needs energies of its own. For MT 301, MT 901 and
MT 444 (with fission), kika adds energies until, at a quarter, a half and three quarters of every
interval it examines,

$$
\bigl|\,R(E)-R_\text{lin}(E)\,\bigr|\le10^{-3}\left(|R(E)|+10^{-9}E\ \text{b}\right),
$$ (eq-heating-tolerance)

where $R$ is computed at $E$ and $R_\text{lin}$ read linearly between the two ends. The second
term keeps a quantity that crosses zero from asking for endless points. MT 444 is also allowed
$\varepsilon\,\sigma_\gamma(E)$ on the right, with $\varepsilon=10^{-3}$ eV per capture (and $10^{-8}$
eV for an element without $E_d$): it is the precision of the convolution, and where the photons of a
capture cannot displace an atom there is nothing below it to follow. Computing and reading add up,
so the error of MT 444 from a capture is about $10^{-3}$ of it plus $2\varepsilon$ per capture. The
second part is the larger where a capture dominates MT 444 with less than 2 eV of damage energy, as in
Be-10 and C-14, and the report says at which energies. The tables of the other reactions have an
absolute precision of their own, 0.01 eV per reaction in the elastic scattering, which is
more than $10^{-3}$ just above the energy where the hardest elastic recoil reaches $E_d$.

An interval is examined if it is wider than 1 %, holds an incident energy of one of the
evaluation's distributions or yields, or if the change of the energies per reaction across it
says so. With $\delta$ the change between its two ends and $k_r$ the energy per reaction in any
of the three quantities, the bound on the error of the product, $\sum_r|\delta
k_r|(\sigma_{r,1}+\sigma_{r,2})/4+
|\sum_r\delta k_r\,\delta\sigma_r|/4$, is compared with the tolerance times the mean of the quantity. A failing interval is
cut at the evaluation's energies nearest to an even division, or evenly, into 2 to 8 pieces. The
energy where the hardest elastic recoil reaches $T_d=E_d$ is always added: the damage has a
corner there. A step of the evaluation is given by two energies a relative $10^{-12}$ apart. The
cross-sections are read linearly at the added energies, so they do not change.

### Worked example

Take a thermal neutron ($E=0.0253$ eV) captured by Fe-56, $A=55.454$ and $Q=7.646$ MeV, in an
evaluation that gives no capture photons.

1. The neutron's momentum is $P=6.9$ keV, negligible. One photon takes the available energy:
   {eq}`eq-heating-two-body` with $m_b=0$ gives $p^*=7.645$ MeV.
2. The residual has $M_R=(A+1)m_n-Q=53.03$ GeV, so {eq}`eq-heating-capture` gives
   $H_{102}=p^{*2}/2M_R=551$ eV. This goes to MT 301.
3. The remaining 7.6 MeV, 99.99 % of the energy of the capture, goes to MT 901 and to
   $\Delta_{102}$. A transport code that reads MT 301 will not deposit it anywhere, because no
   photon carries it.
4. For the damage, $E_L=175.7$ keV and $k_L=0.1549$ ($Z_r=Z_l=26$, $A_r=A+1$, $A_l=A$), so
   {eq}`eq-heating-lindhard` gives $T_d=458$ eV, above $E_d=40$ eV.
5. With $2E_d/0.8=100$ eV, {eq}`eq-heating-displacements` gives 4.6 displacements per capture
   with NRT and 2.7 with arc-dpa.

{numref}`fig-heating-by-reaction` shows the same evaluation over energy. The capture makes the
heat up to about 65 eV, where the elastic recoils overtake it, and all of the damage up to
about 650 eV: below that no elastic recoil reaches the threshold (its hardest one needs 45 eV of
kinetic energy for 40 eV of damage energy). At the resonance at 1.15 keV the capture leads again.

```{figure} /_static/methods/heating_by_reaction.*
:name: fig-heating-by-reaction

Heating (MT 301, top) and damage energy (MT 444, bottom) of Fe-56 of JEFF-4.0 at 293.6 K, in
eV·b, with the elastic (thin solid) and the capture (dashed) that make them; the thick grey line
is the total. Look at where the lines cross: the elastic overtakes the capture near 65 eV in the heat, and makes no damage below about 650 eV, where its hardest recoil reaches $E_d=40$ eV. The tape is reduced to the elastic and the capture and has no photons, so the
recoil of the capture is that of a single photon, its largest. Below the axis of the top panel
the elastic heat falls to zero at 0.050 eV and is negative at lower energies.
```

## Conventions and choices

- **The heat is a direct sum and the defect is apart.** An energy balance would put in MT 301
  whatever energy the evaluation gives to no product, though no product carries it. Separating it
  gives the KERMA of what the evaluation says is emitted, and shows its inconsistencies by
  reaction and energy. HEATR (NJOY is Los Alamos's nuclear data processing
  system) closes by balance: for a reaction whose products are in MF 6 it sums them and then
  adds the rest of the balance to the total (`ebal6` in `nheat`), so its MT 301 conserves energy
  with the photon file of the same evaluation even where the products do not. The two are the
  same number where the evaluation conserves energy, and in the reactions kika itself closes by
  balance.
- **Relativistic kinematics.** The format asks for it (ENDF-6, appendix E), and the corrections
  grow with $E/m_n$: by {eq}`eq-heating-elastic-rest`, the elastic recoil of a heavy target is
  larger than the Newtonian one by about $E/2m_n$, 1 % at 20 MeV and $5\cdot10^{-4}$ at 1 MeV,
  below which it does nothing. HEATR uses Newtonian kinematics in the elastic and discrete
  levels (`disbar`) and in the recoil of a capture (`disgam`, `capdam`).
- **Between tables, the distribution of the file.** {eq}`eq-heating-unit-base` is the mean of the
  distribution the transport code samples, so the heat and the emitted particles are consistent
  at every energy. HEATR interpolates the mean energies linearly between the incident energies
  (`sixbar`, `conbar`). It makes no difference at those energies or when the ranges do not
  change.
- **The recoil of several particles shares momentum.** Drawing all particles as if each left the
  compound nucleus at rest counts too much recoil. HEATR generates the recoil from a single
  emission of the leading particle, and says so in its output ("one-particle recoil approx.
  used", `hinit`). For one emitted particle the two are the same model, except that kika
  averages the damage over the angle and HEATR, for a spectrum in the centre of mass, takes the
  recoil at the mean cosine of each laboratory energy (`h6cm`).
- **The elastic on a moving target.** With the target at rest, a thermal neutron always leaves
  heat. In a gas at the same temperature the exchange averages out over the spectrum. The closed
  formula for a constant cross-section fails next to a resonance, so kika integrates the actual
  one. HEATR takes the target at rest at every temperature. Away from resonances the difference
  falls as $k_BT/E$; next to one it lasts to higher energies.
- **A capture is one recoil.** The transitions of a cascade are much faster than the slowing down
  of the nucleus, so the momenta add before the nucleus stops. For the heat, the mean square of a
  sum of independent kicks is the sum of the mean squares, and the vector sum changes little. For
  the damage it matters, because the partition and the threshold are not linear. HEATR adds the
  damage of one recoil per photon (`disgam`, `tabsqr`), each on its own, and leaves the neutron's
  momentum out of the damage when the photons are in MF 12 (`gheat`).
- **The damage of a residual the evaluation does not state** comes from every particle emitted,
  with their joint energy-angle laws, and from the residual that is left when they are gone. In
  HEATR a neutron given by MF 4 and 5 leaves isotropically in the laboratory from a nucleus of
  the target's mass (`tabdam`), whatever the number of neutrons, and the damage of (n,np) and
  (n,nα) is that of (n,p) and (n,α) (`conbar`). One neutron at low outgoing energies makes little
  difference; several, or a particle emitted forward, make more. kika keeps HEATR's rules for
  fission and, close to it, for a charged particle given by its cross-section alone.
- **A capture without photons of its own heats by its recoil alone.** Its energy leaves as photons
  whether the file states them or not. HEATR deposits it in MT 301 when the material has no photon
  file, as its header says, which keeps the energy in a neutron-only calculation; for that
  calculation kika has MT 901. With the photons on MT 3, HEATR subtracts them from the total heat
  and the capture closes by balance; kika takes their spectrum for the recoil. The spectrum of
  MT 3 mixes the photons of all its reactions; at low energies, where capture is all there is of
  it, that is no approximation.
- **MT 901 is what the neutrons leave of the available energy.** HEATR's local heating is the same
  difference. Adding up the stated products instead would lose the energy that none carries, and
  deposit energy that does not exist where they carry too much: 17 evaluations of ENDF/B-VIII.1 give the photons
  of the capture twice, on MT 102 and on MT 3 (Se-78, Hf-176), and at low energies the sum is
  twice the energy of the capture.
- **Energy that no stated product carries is in MT 901 alone.** In a level that the evaluation
  leaves excited it is photon energy. Elsewhere the file does not say whose it is: a photon, or a
  product whose spectrum is too soft. MT 901 is the energy that stays when the photons do, so it
  needs no answer, and one small photon in the file does not change it. MT 301 would, so it keeps
  to what is stated, and the report says by how much it may be low. HEATR puts all of it in both. In
  a residual of mass number 5 or less there is no bound excited state, and the energy left over is
  not announced as missing photons.
- **Fission deposits $E_{FR}$ in MT 301.** It is the definition of the format manual (ENDF-6
  §1.5), and the prompt photons are transported like any others. HEATR starts from
  $E_{FR}+E_{GP}$ and subtracts the photons of MF 12 and 13, which gives $E_{FR}$ when the photon
  files carry exactly $E_{GP}$ and otherwise leaves the difference in the heat. Without MF 1/MT
  458, HEATR closes fission by balance with a message; kika gives no MT 301, since nothing else
  in the file states what the fragments carry.
- **The threshold is on the damage energy.** The displacement count uses it so
  ({eq}`eq-heating-displacements`), and MT 444 with the same rule counts the same recoils. HEATR
  applies it to the recoil's kinetic energy (`df`) and gives no elastic damage at the incident
  energies whose hardest recoil is under 25 eV (`disbar`). The two differ for recoils between $E_d$ and the energy whose damage energy is
  $E_d$, 40 to 45 eV in iron, and far above agree.
- **One table of $E_d$, and no default.** HEATR has values for a short list of elements and 25 eV
  for the rest. An invented threshold is hard to tell from a measured one in the result, so an
  element without a value gets none. It matters little for the damage energy of fast recoils and
  much for slow ones, and the user can set it. To compare with another code, give both the same
  value.
- **The constants of the partition are computed.** HEATR writes them rounded (30.724 eV
  and 0.0793).
- **Energies are added.** HEATR gives its results on the energies of the total cross-section, and
  what is between them depends on the tolerance of RECONR and BROADR for another quantity. Where the
  cross-sections already need a dense grid (resonances) few energies are added.
- **Negative heats are kept.** A negative $H_r$ (apart from the elastic) says that the emission
  carries more than is available: in a table of the evaluation, or between two of them, where the
  unit-base law fills the gap after a threshold (common in (n,2n) and (n,3n), whose first table is
  often a narrow flat box). A transport code samples those same energies. Setting the heat to zero
  would hide it and add energy. It is reported.

## Limits and failure modes

- **A fission without MF 1/MT 458 below 20 MeV:** no MT 301 and no MT 901. The heating stage
  gives MT 444 alone with the category `heating-unsupported`. If fission opens above 20 MeV they
  are given and a note says that its heat is missing from there up.
- **`ValueError`:** a threshold `ed` that is negative or not finite, or an auxiliary Q value that is
  not finite, for a reaction that does not exist, or of both kinds for the same one. Auxiliary Q values are
  options that replace the Q value of one reaction's balance, constant (`qa`) or tabulated over
  energy (`qbar`); a constant one does nothing above MT 100 unless the products are in MF 6, and a
  note says so. **`NotImplementedError`:** an auxiliary Q value for a fission without an
  energy release. Where there is one, the release decides the heat and the auxiliary value is
  only noted. A tabulated one that is not a one-dimensional function of the data model is a
  **`TypeError`**, and one that does not cover the energies of the heating a `ValueError`.
- **A distribution that cannot be tabulated** rejects the heating stage with the category
  `heating-distribution`, and any other error with `heating-failed`. The earlier results are kept.
- **A heating or a damage that is not a finite number** is never written: `heatingOf` raises an `ArithmeticError` that
  names the reactions, and the stage is rejected with `heating-failed`.
- **Without the evaluation** (`heatingOf` called without `evaluation`), charged particles and
  recoils have no source: the reactions that emit them close by balance, except the
  charged-particle levels, and their damage is that of a cross-section alone.
- **A neutron that cannot be read.** If a reaction emits a neutron and none of its distributions can be
  tabulated (the tables of the evaluation are all zero, for instance), the energy the neutron takes is
  not known and all the energy of the reaction counts as heat, which is too much. A note names the
  reaction.
- **An isomer keeps its energy.** When a reaction leaves the residual in an isomeric state, its
  excitation is in MT 901 as if it were released at once. The 661 keV of Ba-137m, which lives for
  minutes, are 11 % of MT 901 in the Ba-137 of JENDL-5 at 1 MeV. The evaluation does not give the
  half-life. The report names the levels without photons when other levels have them, with their
  part of MT 901; besides isomers there are levels that decay by electrons, and omissions.
- **The damage of a level that breaks up** is that of the whole recoil before it breaks up, although
  its heat counts the fragments.
- **Mean over orders:** {eq}`eq-heating-momentum` does not know the order of emission nor the
  correlation of the particles. The note of the report that names these reactions gives the largest
  difference found with any other order of emission, and says when the recoil is used above
  20 MeV, where that was not measured.
- **The damage and the heat use two models of the same recoil** when several particles are
  emitted: independent momenta in the damage, {eq}`eq-heating-momentum` in the heat. The damage
  recoil is then somewhat harder.
- **Emission given in the laboratory:** the momentum balance needs centre-of-mass moments. The mean
  square of the kinetic energy is taken there in proportion to the square of the mean, and photons
  given in the laboratory are used as if in the centre of mass.
- **MT 444 without a threshold does not compare at low energies with one that has it.** For the
  elements without a published $E_d$, MT 444 also counts the recoils too weak to displace an atom.
  In 23 evaluations of these elements, the $E_d$ of a neighbour (the highest, 19 to 69 eV) changes
  MT 444 by less than 1 % above 0.4 keV in H and He, 5.5 keV up to neon, 12 keV up to xenon and
  34 keV in Rn and the transuranics, and by less than $5\cdot10^{-5}$ in a fission spectrum. A
  higher $E_d$ would raise those energies. Below them MT 444 can be several times larger (2.9 at
  0.0253 eV in Np-237), and just under the energy where the elastic begins to displace the two have no
  common scale. The report gives the energy of the element. Set `displacement_energy` if the
  low-energy damage matters.
- **The elastic damage has the target at rest.** At thermal energies no recoil reaches a
  threshold and it makes no difference; without a threshold (oxygen, say) the small damage there
  is that of a target at rest.
- **The damage of fission** follows no fragments, which carry nearly all the energy.
- **MT 301 is as good as the spectra of the charged particles.** Many evaluations made with a nuclear
  model code give the products of an exothermic (n,p) or (n,α) a flat spectrum below a few keV that does not
  add up to $Q$. The sum of the products is then far too low: in Ar-37 of ENDF/B-VIII.1 and Na-22 of
  JEFF-4.0 they carry 7 % of $E+Q$ at thermal energies, where JENDL-5 gives the charged particles all of
  it (Ar-37) and 71 % (Na-22). MT 901 is complete, and the report says how much MT 301 may lack.
- **MT 301 is an upper bound for a reaction given by its cross-section alone.** When the evaluation
  gives an (n,p) or an (n,α) no particle distribution, no levels and no photons, nothing says how
  much of $E+Q$ the residual keeps and emits later. All of it is in MT 301. It is exact when the
  residual is left in its ground state. For the (n,p) of Pd-102 at 12 MeV, which JENDL-5 gives this
  way, the products of JEFF-4.0 carry 56 % of $E+Q$. The report names the reactions and the largest
  part of MT 301 that comes from them. That part is the most that MT 301 can be too high because of
  them; it is no estimate of the error.
- **The single recoil without photons** is an upper bound, both for the heat and for the damage
  of a capture.
- **The displacement cross-sections are not covered by the tolerance** {eq}`eq-heating-tolerance`:
  they are given at the energies that MT 301, MT 901 and MT 444 need. The NRT count has steps of
  its own.
- **The production of MF 13 is not broadened.** The format gives it without a temperature. Up to
  3000 K the difference with broadening each continuous stretch of it stays below
  $2\cdot10^{-4}$ of MT 301, and MT 901 does not depend on it. Many evaluations move the photons of a
  reaction from one file to another at some energy, and the production has a step there. Within
  a Doppler width of such a step, or of a ramp narrower than that width, broadening would move the
  photons of one side only, and the bound does not hold. A note names the reactions, and says so when the temperature is above 3000 K,
  where the difference is not known.
- **Photons of MF 13 where the cross-section is zero.** Where the reaction delivered has no
  cross-section the photons are in no heat, and a note gives the energies and the size. Where MF 3
  itself is zero, as under resolved resonances, the reading cannot turn the production into a
  yield, and declares it. There the heat has no photons to count, and the excitation of the levels
  is in MT 901 and not in MT 301, as in any reaction without them (O-16 of JEFF-4.0, MT 107 from
  5.6 to 6 MeV).
- **$E_d$ and $k_L$ are properties of an element.** In a compound the recoil also moves among other
  atoms, and MT 444 of one nuclide assumes a lattice of itself.

## Validation

The checks of the physics, all in `kika/processing/tests/`:

- Two bodies conserve energy and momentum to $10^{-9}$
  (`test_heating_ledger.py::test_two_body_products_close_energy_and_momentum`) and tend to the
  Newtonian formulas (`::test_two_body_tends_to_the_newtonian_limit`).
- The elastic heat {eq}`eq-heating-gas` equals an average over target velocities, written apart
  from it, across a resonance and with a mean cosine that varies, for mass ratios of 1.0, 12
  and 236 (`test_elastic_free_gas.py::test_the_heat_is_the_average_over_the_gas`, $2\cdot10^{-5}$
  relative plus a small floor); a fast neutron finds the target at rest
  (`::test_a_fast_neutron_finds_the_target_at_rest_with_the_evaluations_cosine`).
- The moments between tables are those of the interpolated distribution to $2\cdot10^{-6}$
  (`test_heating_ledger.py::test_unit_base_moments_are_those_of_the_interpolated_distribution`).
- The recoil of {eq}`eq-heating-momentum` is the two-body one for one particle
  (`test_heating_ledger.py::test_recoil_of_one_particle_is_the_two_body_one`, $10^{-9}$) and the
  mean over both orders for two (`::test_recoil_of_two_particles_is_the_mean_of_both_orders`,
  $2\cdot10^{-4}$). For two neutrons it agrees with a simulation of one after the other
  to $3\cdot10^{-3}$, where independent momenta are off by more than $4\cdot10^{-3}$
  (`::test_recoil_of_two_neutrons_against_a_simulation_of_one_after_the_other`).
- The damage of a capture agrees with simulated cascades within their statistics
  (`test_heating.py::test_capture_damage_of_a_spectrum_is_that_of_simulated_cascades`) and, for a
  fixed set of photons, with the vector sum to $3\cdot10^{-4}$; adding the damage of the photons
  one by one is off by more than 2 % there
  (`::test_capture_damage_is_one_recoil_with_the_vector_sum_of_its_photons`).
- The damage of a capture does not depend on where the threshold falls among the bins
  (`test_heating.py::test_capture_damage_does_not_depend_on_where_the_threshold_falls_in_a_bin`); one below
  the threshold adds no energies
  (`test_heating_grid.py::test_the_damage_of_a_capture_below_the_threshold_takes_no_energies`), and a step of
  half an eV per capture is still found (`::test_a_step_of_half_an_ev_per_capture_is_still_a_step`).
- A capture without photons, or with them on MT 3, follows the rules above
  (`test_heating.py::test_a_capture_without_photons_leaves_a_recoil_and_the_rest_is_in_mt901_alone`,
  `::test_a_capture_with_its_photons_on_mt3_recoils_from_their_spectrum`). The numbers of the
  worked example are those of `::test_a_thermal_capture_of_iron_without_photons`.
- A reaction given by its cross-section alone is reported as an upper bound, except when its residual
  is too light to be left excited
  (`test_heating_ledger.py::test_a_charged_particle_given_by_its_cross_section_alone_bounds_the_heat`).
- The photons of a sum come only out of what was closed by difference
  (`test_heating_ledger.py::test_a_sums_photons_are_taken_only_from_what_closes_by_balance`), and
  the energy they do not cover is counted once
  (`test_heating.py::test_what_the_photons_of_a_sum_do_not_cover_is_uncovered_once`,
  `::test_a_level_keeps_in_mt901_what_the_photons_of_mt3_do_not_carry`).
- The levels without photons among others that have them are named with their part of MT 901
  (`test_heating_ledger.py::test_a_level_without_photons_among_others_that_have_them_is_named_with_its_weight`).
- MT 901 is $E+Q$ minus the neutrons whatever photons the evaluation gives
  (`test_heating_ledger.py::test_mt901_is_what_the_neutrons_leave_whatever_photons_are_given`), also when the
  neutrons have too much
  (`::test_neutrons_with_more_energy_than_their_reaction_lower_mt901_below_mt301`).
- Photons given in MF 13 have the production of the tape at every energy, whatever the
  cross-section of the reaction
  (`test_heating.py::test_the_photons_of_mf13_are_the_production_of_the_tape_at_every_temperature`),
  and broadening it moves the heat by less than the bound given in the limits
  (`::test_the_production_of_mf13_hardly_needs_the_doppler_broadening`).
- The Q value of a breakup is that of the masses
  (`test_breakup_q.py::test_the_q_is_that_of_what_is_emitted`), and a QM that already has it
  stands (`::test_qm_stands`).
- For a nucleus in its own lattice $k_L=2^{3/4}k_0Z^{2/3}A^{-1/2}$, and $2^{3/4}k_0=0.1337$ for
  masses in u is the constant the NRT standard prints
  (`test_heating.py::test_the_self_ion_stopping_constant_is_the_one_the_nrt_standard_prints`);
  the displacement models follow the published formula
  (`::test_displacement_models_follow_nordlund`).
- The three quantities are linear to the promised $10^{-3}$ between the energies given
  (`test_heating_grid.py::test_the_heat_and_the_damage_are_linear_between_the_energies_given`).
- The delayed energies of fission are in neither output
  (`test_heating.py::test_fission_leaves_its_fragments_and_its_photons_are_counted_once`).

### Comparison with HEATR

NJOY is neither a dependency of kika nor the truth, and this comparison is not a test of the
repository. NJOY 2016.78 (RECONR and BROADR at $10^{-3}$, then HEATR with its own $E_d$, once with
the photons transported and once with them deposited) and kika (its default $10^{-3}$, $E_d$ of
Konobeyev et al. 2017) processed ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 at 293.6 K. Both give MT 301
and MT 901 in 1 846 evaluations and MT 444 in 1 940 (measured 2026-12-24). The table has the ratio of kika to HEATR: its median and, in
brackets, the range that holds 90 % of the evaluations where both are positive. The
averages are over $1/E$ (0.5 eV to 0.1 MeV), the Watt spectrum of U-235 and 13.5 to 14.5 MeV.

| | 0.0253 eV | $1/E$ | Watt | 14 MeV |
|---|---|---|---|---|
| MT 301 | 0.97 (0.30-1.07) | 0.98 (0.55-1.02) | 0.86 (0.058-1.02) | 0.88 (0.12-1.24) |
| MT 901 | 1.000 (0.999-1.034) | 1.005 (0.988-1.042) | 1.001 (0.999-1.006) | 1.001 (0.998-1.005) |
| MT 444 | 1.05 (0.52-2.1) | 1.00 (0.87-1.4) | 1.00 (0.97-1.04) | 1.00 (0.93-1.07) |

- **MT 901 is the same quantity in both codes**, and differs by more than 1 % in 1.4 % of the evaluations
  at 14 MeV, 2.8 % in the Watt spectrum and 18 % at 0.0253 eV. Most of the largest thermal differences are captures
  where HEATR's value is not the energy available: 2.1 MeV per capture in W-184 of ENDF/B-VIII.1, whose
  $Q$ is 5.75 MeV. kika's is $E+Q$ to $10^{-3}$ for MT 102 to 117 in every evaluation.
- **MT 301 is another quantity.** HEATR's has the energy that no product carries, and kika's
  does not. HEATR's is negative somewhere in 193 evaluations, where the photons of the file take more than its balance has.
  kika's is in 14: twelve where the target gas gives energy to the neutron (H-3, He-4, Be-10, C-14, N-15), and S-35 and
  Ca-41 of ENDF/B-VIII.1, by photon branching ratios far above 1 in their MF 12. By groups of reactions (elastic,
  discrete and continuum inelastic, fission, capture, the rest), HEATR's heat is within 3 % of MT 301 of kika's
  sum, or of that sum plus the defect, in 977 evaluations below 1 eV, 727 from 1 eV to 0.1 MeV, 965 from 0.1
  to 3 MeV and 579 from 3 to 19.5 MeV. The causes found in the others:
  - the recoil of the capture. In the eight evaluations checked against their own files kika's is
    theirs to $5\cdot10^{-4}$, and HEATR's is 1.1 to 1.5 times higher at low energies;
  - the straight line between mean energies, where the file asks for unit base. In nine
    evaluations a separate reader of the photons of MT 91 agrees with kika to $1.4\cdot10^{-6}$, and
    HEATR is off by 3.9 to 54 % between the incident energies of the file;
  - reactions that HEATR sums and others that it closes by balance within the same group.
- **MT 444 differs at low energies and little at high ones**: by more than 10 % in 1 047
  evaluations at 0.0253 eV, 17 in the Watt spectrum and 107 at 14 MeV. The values of $E_d$ are not the
  main reason: at 0.0253 eV that share is 58 % where both codes use the same one and 57 % where they do not.
  Most of the thermal damage is that of the capture, one recoil in kika and one for each photon in HEATR.
  The simulated cascades of the tests check kika's arithmetic and not its model, since they too draw the
  photons independently. Which of the two is closer to the real damage is not known.

## Diagnostics

{py:func}`kika.endf.process_endf` returns a stage report named `heating`. Its `details`:

- `energy_balance`: per MT, at 0 K and up to 20 MeV. `way` is the rule that gave the heat
  (`photons of a sum` for a sum that carries photons), `defect_share` the largest
  $\sigma_r\Delta_r$ over MT 301, with its sign, `energy_eV` where it is, and `photonless` says
  that no photon is stated for the energy left in the residual. The defect of a sum is its photon
  energy with the sign changed, always negative, and that of fission is $E_{GP}$ minus the photons
  that the evaluation states on fission.
- `negative`: per temperature, the regions where MT 301 is negative, with their range, the deepest
  value per collision, the reactions that cause it, and `material` if it is deeper than 0.1 % of
  $E$. The elastic heat that the gas makes negative is not counted.
- `added_points` and `steps_inside`: the energies added to the grid, and the steps of the
  evaluation that no energy resolves, with their error.
- `displacement_energy_eV`: the $E_d$ used, or none.
- `notes`: what the method decided for this evaluation, in sentences.
- `temperatures`, `mts`, `n_points`, `error`: what was computed, and the reason when it was not.

The same information is in the object `heatingOf` returns: `defect`, `ways`, `photonless`,
`uncovered` ($U_s$, one array per sum), `perReaction`, `complete` (false when a fission has no heat) and
`notes`.

What should worry the reader, first to last:

1. **MT 301 missing** (`heating-unsupported`; `complete` false). The HDF5 file has no KERMA and the
   heating numbers of an ACE table are zero. A heating tally with either is wrong.
2. **A large `defect_share` in a reaction that has photons.** The evaluation's emission does not
   conserve energy. MT 301 is still what its products carry, but the heat plus the transported
   energy will not add up to $E+Q$. In the entry of a single reaction, a negative share means more
   emitted than available.
3. **Notes saying that no photon transport receives an energy** (a capture without photons;
   photons on a sum that fall short). A coupled neutron-photon calculation loses that energy. Use
   MT 901 or another photon source.
4. **`negative` with `material`.** The reactions named emit more than they have.
5. **`balance` as the way of an important reaction.** Its heat carries every error of its neutron
   and photon data, and its defect of zero proves nothing. If it emits charged particles and has no photons either, a note
   ("cannot be too high by more than that") gives its largest part of MT 301.
6. **Notes on the mean cosine.** The angular table that is sampled moves the heat of the two-body
   reactions by more than $10^{-3}$ of MT 301, or the evaluation's Legendre series goes negative;
   the heat is that of the distribution without its negative part, the one that is sampled.
7. **A capture with a single-photon recoil** in a material whose low-energy damage matters: the
   damage is an upper bound.

A note "a neutron leaves and none of its distributions could be used" means that MT 301 and MT 901 are
too high in that reaction.

A note "damage of MT…, as NJOY HEATR" names the reactions whose damage takes one of two
approximations: fission, and a charged particle given by its cross-section alone.

Where the results go:

- **PENDF tape** (pointwise ENDF), with `heating=True`: MT 301 and MT 444, at 0 K and at each
  temperature.
- **HDF5** (the nuclide file of OpenMC): MT 301 (with $E_{FR}$; its attribute `fission_heating`
  says `EFR`), MT 901 and MT 444.
- **ACE** (A Compact ENDF, the format of MCNP): the heating number, MT 301 over the total
  cross-section, in MeV per collision.
- **`run.displacements[T]["nrt"]` and `["arc-dpa"]`:** the displacement cross-sections. No file has
  them.

By default the heating is computed only for the ACE and HDF5 files being written;
`heating=False` leaves it out of them, and their report says so under `omitted`.

## Implementation

- `kika.processing.kinematics`: the boost, two bodies, thresholds.
- `kika.processing.heating_ledger`: the moments of the distributions, the recoil by momentum and
  the ledger of one reaction.
- `kika.processing.breakup_q`: the Q value of a breakup.
- `kika.processing.heating`: `heatingOf` (the sums, the capture, the photons on sums, fission),
  the elastic on a gas, the partition, the damage of each kind of reaction and the displacement
  models.
- `kika.processing.heating_capture`: the damage of a cascade.
- `kika.processing.fission_energy`: the energies of MF 1/MT 458 at each incident energy, translated from
  OpenMC (see `NOTICE`).
- `kika.processing.heating_grid`: the added energies (`heatingOnGrid`, what the files use).
- `kika.processing.heating_cosines`: the check of the mean cosines.
- `kika.endf.process` (the heating stage and its report), `kika.hdf5.processing` and
  `kika.ace.model_adapter` (the files).

A compiled kernel does the inner integrals of the damage and of the elastic heat. The Python path is
the definition; `kika/processing/tests/test_heating_native.py` (the damage) and
`test_elastic_free_gas.py::test_the_kernel_gives_the_definition` compare them.

Two pieces are adapted from NJOY2016's `heatr.f90` (see `NOTICE`). One is the damage of a charged
particle given by its cross-section alone (`capdam`), with relativistic kinematics, the threshold
on the damage energy, and in the continua MT 699, 749, 799 and 849 the particle that the MT emits
(HEATR takes a proton). The other is MT 443, which follows the branches of `nheat`.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §0.4 (MT numbers), §0.5.2.2 (interpolation of distributions), §1.5
  (fission energy release), §3.3.2 (Q values), §3.4.4 and appendix B.2 (inelastic levels and
  LR), appendix E (kinematics).
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791. What is said of HEATR was read in `heatr.f90` of NJOY 2016.78.
- M. J. Norgett, M. T. Robinson and I. M. Torrens, "A proposed method of calculating
  displacement dose rates", *Nuclear Engineering and Design* 33 (1975) 50-54.
- J. Lindhard, V. Nielsen, M. Scharff and P. V. Thomsen, "Integral equations governing
  radiation effects", *Matematisk-fysiske Meddelelser, Det Kongelige Danske
  Videnskabernes Selskab* 33(10) (1963).
- A. Yu. Konobeyev, U. Fischer, Yu. A. Korovin and S. P. Simakov, "Evaluation of effective
  threshold displacement energies and other data required for the calculation of advanced atomic
  displacement cross-sections", *Nuclear Energy and Technology* 3 (2017) 169,
  doi:10.1016/j.nucet.2017.08.007: table 4.
- K. Nordlund, S. J. Zinkle, A. E. Sand et al., "Improving atomic displacement and
  replacement calculations with physically realistic damage models", *Nature Communications* 9
  (2018) 1084, doi:10.1038/s41467-018-03415-5: eqs. 4-5 and table 1.
- M. Wang, W. J. Huang, F. G. Kondev, G. Audi and S. Naimi, "The AME 2020 atomic mass
  evaluation (II)", *Chinese Physics C* 45, 030003 (2021).
- E. Tiesinga, P. J. Mohr, D. B. Newell and B. N. Taylor, "CODATA recommended values of the
  fundamental physical constants: 2018", *Reviews of Modern Physics* 93, 025010 (2021).
