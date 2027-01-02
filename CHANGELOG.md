# Changelog

## Unreleased

### Added

- `perturbFromModel` and `perturbProcessed` take `independentNuclides=True`, for samples of several nuclides used in one
  calculation. Without it those samples are correlated: always with one seed, and with Sobol also with different seeds.
- `perturbFromModel(covarianceSource=)` takes a COVFIL, COVERX or BOXER matrix too, for ENDF and GNDS evaluations: one factor per
  group of the matrix for the cross sections, and the evaluation's own covariances for the rest. Samples and a sandwich-formula
  calculation can then use the same matrix and groups.
- `kika.sampling.joint_blocks.perturbableReactions`: the reactions of a covariance suite that `perturbFromModel` can draw, those
  stated in several matrices or as absolute ones included, without the cross sections.
- `perturbFromModel` and `perturbProcessed` take `sumPartials`: `{4: [51, 52]}` moves those levels by the covariance of MT4, and
  `{4: None}` all of them, in place of the covariances they have. The file does not say how the uncertainty of a sum is shared, and
  the run notes the assumption. `kika.sampling.cross_section_sums.reactionLevels` and the `levels` of `inspectProcessed` say which
  covariance can move each level.
- `perturbFromModel(nWorkers=)` puts the events of each sample in the log as it ends, no longer all at the end, so a run can be followed
  and stopped (`RunCancelled`). When it is stopped or a sample fails, the samples in hand finish and no more are started.
- `perturbFromModel(reconstructionEngine=)` takes `"fudge"` and `"frendy"` too, for the cross sections of the resonance region. `reconstructionProgram`
  says which copy of the program to run. `RunLog.cancelled` can stop them while they run.
- `fastTMC_batch`: the decomposition of many responses with their bootstrap resamples in common, which gives the intervals of `fastTMC`
  on each one (to rounding) in a small fraction of the time: 1925 responses of 1000 samples in 0.4 s, where they took 15 s.
  `convergence_analysis` and `read_tmc_table` are faster too, and `TMCTable.axes_by_tally` gives the axes of every tally at once.

### Changed results

- `Material.to_integer_fractions` gives the simple ratio behind fractions written with a few decimals: 0.666667 and 0.333333
  are 2 and 1, where they were 666667 and 333333. Fractions that no ratio of integers up to 200 gives back stay as they were.
- `perturbFromModel` repairs an indefinite covariance of cross sections, Legendre coefficients or nu-bar with `clip_rescale`, which keeps the
  uncertainties of the file, where `clip` raised them (MT2 of U-235 of ENDF/B-VIII.1 at 950 eV: 3.6 to 4.7 %). The samples of a seed change in
  those blocks; blocks that need no repair and fission spectra, whose sum rule needs `clip`, give the same. To repeat an older run, pass its
  `conditioning_plan.json` as `conditioningPlan`. `ConditioningReport.recommended_plan(sum_rule_blocks=)` names the blocks that keep `clip`.
- The covariance of a reaction that MF31 or MF33 states as a sum of others: each sum applies between its own energies,
  where the first one was taken at all of them (Li-7 of ENDF/B-VIII.1, MT1 at 8.75 MeV: 77 % to 0.65 %), and a small
  cross section no longer sets it to zero. Where a reaction of the sum has a cross section and no covariance, the matrix
  is `nan`; `perturb_PENDF_files` and `perturb_nubar_files` do not perturb those energies and list them in their summary.
- `compute_rebin_operator` raises a `ValueError` for a bin where the integral of the weight vanishes (the Maxwellian flux above about 1 eV), where it gave a covariance of zero.
- The matrix of several MF33 reactions (`load_mf33_covariance`, `build_mf33_covariance`) is `nan`, no longer zero, at energies
  that the record of a reaction leaves out and where its cross section is not zero (MT51 of C-12 of ENDF/B-VIII.1 above 6.455 MeV;
  many reactions of JEFF-4.0 above 29 MeV). Sampling draws the same factors and now lists those energies as not perturbed.
- The MF31 matrix built from a tape (`load_mf31_covariance`, `build_mf31_covariance`) is `nan`, no longer zero, where the evaluation gives no covariance of a
  nu-bar (MT452 above 20 MeV in Am-241 of ENDF/B-VIII.1 and 14 tapes of JEFF-4.0 and JENDL-5), as it already was from a model. Sampling does not change.
- Where neither the record nor the cross section of a reaction reaches, that matrix is `nan` too (U-235 of ENDF/B-VIII.1 above 30 MeV; H-1
  and B-10 below 1e-5 eV). Telling this needs σ(E): `load_mf33_covariance` reconstructs it, and `build_mf33_covariance` raises `MF33NeedsCrossSections` without it.
- A reaction with a covariance and no cross section in the evaluation (MT11 of Cl-35 of JEFF-4.0) no longer stops the matrix of the
  others: it is left out, and the warning, the report of a processing run and the summary of a perturbation say that it is a
  defect of the evaluation. A sum that needs it (MT4 of Cr-50) is `nan` where the covariance of the missing reaction is not zero.
- Li-7 of ENDF/B-VIII.1 and JEFF-4.0 states the covariance of MT2 with MT1 again between the energies where MT2 is a sum.
  It is no longer added to that of the sum: the uncertainty of MT2 goes from 3.7 to 2.0 % above 0.1 MeV.
- MF33 blocks that need cross sections take kika's own (`kika.processing.pointwise_cross_sections`) in
  `load_mf33_covariance` and the uncertainty bands of a plot. They took NJOY's or the
  bare MF3, without its resonances.
- MF31 and MF33 matrices that need the average cross section of an interval, which are those stated as a sum of
  other reactions and those that add absolute and relative parts: the average has a constant weight, where it was 1/E.
  It moves intervals that are wide next to the structure of the cross section (Si-28 of JEFF-4.0, MT1 near thermal: 2.1 %
  to 1.0 %). `elastic_prior` and the covariance checks take the same average.
- The group covariances of Legendre coefficients (`run.angular_covariance()`, in place of `MF34_to_MG`): the uncertainty of the
  cross section that weighs the averages counts too, and matrices are given as the evaluation states them, with no projection. In the
  laboratory, the covariance that a file gives in the center of mass is transformed with the coefficients: the deviation of the
  first order of Ne-20 of ENDF/B-VIII.1 falls by 8 % (median of 175 groups).
- `kika.energy_grids`: boundaries that were in error between 3.9 and 8.3 keV in SHEM-295, SHEM-361 (four) and
  SHEM-315 (eight) are corrected; the width of those groups changes by up to 40 %. Sixteen structures, XMAS-172
  and ECCO-1968 among them, had their boundaries rounded to five digits and now have all of them.
- The `"maxwellian"` weight of `WeightingFunction` is now the flux, `E exp(-E/kT)`, and no
  longer the density. The average of a 1/v cross section below 0.1 eV drops by 1 to 12 %.
- `kika.algebra.group_integrals` and the group averages built on it: each group is summed on its own. A
  group much smaller than those below it had relative errors up to 1e-2 or more, and now has 1e-11 or less.
- Heating and damage: the masses of the deuteron, triton, helion and alpha particle were off by
  7e-6, 3.7e-4, 1e-4 and 1.3e-3. They are now those of CODATA 2018.
- Heating and damage of a capture that states a primary photon: its recoil now takes the photon's
  energy at each incident energy, where it took the binding energy at all of them.
- Heating and damage of eleven isomeric targets of ENDF/B-VIII.1 (I-132m1, Al-26m1, Ag-118m1 and
  others): the energy of the isomer, which these files state as the Q-value of the elastic
  scattering, is no longer deposited in each elastic collision.
- Damage energy and displacements: the two constants of the Lindhard partition are computed from
  CODATA 2018, in place of the rounded ones NJOY uses, for masses in neutron masses. The damage energy of a recoil
  rises by 1e-4 to 2e-3.
- Damage energy (MT444): the threshold displacement energy applies to the damage energy of the recoil,
  as in the NRT count of displacements, where it applied to its kinetic energy. The elastic damage
  starts where a recoil can displace an atom of the material, at the energy that gives in place of a fixed 25 eV.
- Damage energy and displacements: the threshold displacement energy of each element is that of
  Konobeyev et al. (2017), in place of NJOY's default table. For an element they give none for, such
  as oxygen, the damage energy counts every recoil and there are no NRT displacements, unless
  `ProcessingPlan.displacement_energy` (new) states one.
- Heating: the energies of the products are computed with relativistic kinematics, capture included,
  and with the distribution that the evaluation's interpolation law gives between two of its incident
  energies. Particles of File 6 joined with INT=2, which ENDF-6 does not admit there, are read by unit
  base. At 20 MeV the heat of an elastic collision rises by up to 1 % (hydrogen's is the same) and
  that of a capture by about 1 %. The recoils of the damage (MT444, NRT and arc-dpa) are relativistic too.
- Heating: the elastic scattering deposits its energy in a target that moves as a free gas at the
  temperature of the cross sections, where the target was at rest. The heating changes below a few
  keV and near resonances (ENDF/B-VIII.1 U-238 at 293.6 K: up to 6 % at 990 eV), and that of
  the elastic is negative where the gas gives energy to the neutron.
- Heating: the heat of a reaction is the energy of the charged particles and the residual nucleus it
  leaves, where it was the energy balance `E + Q` minus neutrons and photons. An evaluation whose
  products do not add up no longer puts the difference in MT301: it is in MT901 alone, and reported by
  reaction. MT301 can be much too low where the evaluation gives a charged particle a placeholder spectrum
  (Ar-37 and Na-22 at thermal energies, by a factor above 10); the report says so. It also says how much
  of MT301 comes from reactions given by their cross section alone, where MT301 can be too high.
- Heating: the photons that an evaluation states on a sum (MT3, MT4) no longer lower the heat of
  reactions whose products are all stated. The PENDF left out those on a sum without a cross section of its
  own: the MT301 of ENDF/B-VIII.1 Nb-93 falls by up to a factor of 30 between 1 and 10 MeV.
- Heating of a level whose residual breaks up into particles that the evaluation states (LR = 1, six light
  nuclides of JENDL-5): each particle is added. The MT301 of C-13 and C-14 falls by about half at 14 MeV
  and that of C-11 rises by 5 %.
- Heating of eight evaluations whose QM leaves out the energy that the breakup of the residual costs (C-12 of
  ENDF/B-VIII.1 and JEFF-4.0, O-16 and others of JENDL-5): it is taken from the masses of what is emitted, and
  the report names each reaction. At 14 MeV MT301 falls by 21 % in C-12 and 29 % in O-16.
- Heating and damage of C-12 read from the GNDS file of ENDF/B-VIII.1 now agree with those read from its
  ENDF-6 file.
- Heating and damage: MT301, MT901 and MT444 are linear between their energies to 1e-3, where they missed by up to 3 %
  in C-12 and by more where the damage begins or the evaluation has a step. The energies this takes join the
  grid of the ACE and HDF5 files (127 of 3567 in ENDF/B-VIII.1 C-12, 638 of 103,597 in Fe-56), whose cross
  sections stay the same.
- Damage of a capture (MT444, NRT and arc-dpa): each capture is one recoil, with the momenta of the neutron and of
  its photons added as vectors, where every photon had a recoil of its own. In ENDF/B-VIII.1 the thermal
  damage energy rises by 23 % in Au-197 and 49 % in Nb-93, and falls by 1 to 3 % in C-12, F-19 and Na-23.
- Damage of a capture: computed to 1e-3 eV per capture, where it was 0.05 eV, and exact at the threshold
  displacement energy. It moves thermal MT444 by up to 2 % (I-135 of JEFF-4.0) where a capture gives a few eV. Where
  it gives next to nothing the energies no longer follow the rounding (2326 in place of 27,963 in Be-10 of
  JEFF-4.0), and the report says so.
- Damage of a product that the evaluation gives in the centre of mass with an angle: the angle is used, where directions
  were isotropic. It moves MT444 of I-127 in ENDF/B-VIII.1 (by -6 % at 14 MeV), the one evaluation that gives its
  residuals so.
- Heating and damage of a capture whose one photon the evaluation gives in the centre of mass (H-1 in the three
  libraries, He-3 in ENDF/B-VIII.1): the recoil follows from the kinematics of two bodies and the photon's angular
  distribution. It was up to 1.9 % high at 20 MeV; the total MT301 moves by 3e-5 at most.
- Heating and damage of a capture whose photons the evaluation does not give in its own section: where they are on MT3
  (97 evaluations, 95 of them in JENDL-5), its recoil has their spectrum; where there are none (28), it is that of a single
  photon. The energy that no stated photon carries is in MT901 and no longer in MT301, and the report says how much:
  the thermal MT301 of JENDL-5 Ra-226 falls from 5.8e7 to 630 eV-barn.
- MT901 where the evaluation gives the photons of several reactions together (MT3, MT4, MT103 to MT107; 159 evaluations):
  it is what the neutrons leave of the available energy, whatever those photons carry. It rises by up to 36 % at 14 MeV
  (Na-23 of ENDF/B-VIII.1), and at thermal energies it halves in 17 evaluations of ENDF/B-VIII.1 that give the photons of
  the capture twice (Se-78, Hf-176).
- Heating where the evaluation gives the photons as a production cross section (MF13, 44 evaluations): the photons are
  that production at every energy and temperature. MT301 of N-15 is no longer negative near 10.9 MeV.
- Damage energy (MT444) of the ACE and HDF5 files: it comes from the same quadrature as the PENDF's, which is closer
  to the exact integral. It moves by up to 3e-3 just above the energy where the damage of the elastic begins.
- `HeatingResult.partialsOf(local=True)`: the damage partials no longer include photon energy, and the heat of a reaction is
  all that its neutrons leave, with no photons of a sum added.
- The free neutron as a target (ENDF/B-VIII.1): the heating and the ACE table no longer stop for lack of a Z.
  Its ZAID is 1, and its HDF5 file names it `n1`.
- Heating of the 94 evaluations of the three libraries that have fission and no MF1/MT458: every file
  carries the damage (MT444) and none carries MT301 or MT901, whose fission part is not known. The PENDF
  had neither, and the ACE and HDF5 files had an MT301 without the fission.
- Heating of fission: MT301 is the kinetic energy of the fragments (EFR of MF1/MT458) in the PENDF, ACE and
  HDF5 files alike, and MT901 adds the prompt photons (EGP). The HDF5 file no longer counts the delayed betas: its
  MT301 for ENDF/B-VIII.1 U-235 falls by 3.7 %, below that of OpenMC's own tools.
- The scattering law of a crystal is read below its first tabulated alpha with the Debye-Waller factor of the evaluation. In
  JEFF-4.0 the scattering cross section of Ca in CaH2 at 0.0253 eV falls by about 30 %, and that of Zr in ZrH1.5 by 2 % at 293.6 K and 25 % at 700 K.
- A thermal table is read at the tabulated temperature nearest to the one asked for. Above 500 K, in evaluations with
  temperatures 1 K apart (UO2, PuO2 and Zircaloy in JEFF-4.0), it took the lower one: up to 1.4 % in the cross section.
- Thermal tables resolve a narrow quasi-elastic peak and very small cross sections. That of hydrogen in paraffinic oil was
  up to 1.5 % too high above 1 eV, and up to 0.7 % of the spectrum of diamond at 20 K was misplaced.
- Thermal tables with coherent elastic scattering keep every Bragg edge of the evaluation up to the
  top energy of the table. Earlier versions left out the weakest edges, which moved the elastic cross
  section by up to 2.5e-4 and dropped the first edge of SiO2.
- Thermal tables at low temperature no longer carry a false tail at low outgoing energies, which held up
  to 43 % of the spectrum at 20 K, and their inelastic cross section is no longer low near 1 eV: at 20 K
  it rises by 10 % for polystyrene and 59 % for toluene.
- Thermal tables now end at the upper energy of the evaluation. They ended at the last energy of a fixed
  grid below it: 9.85 eV for a law valid up to 10 eV, 4.9 eV for one valid up to 5 eV.
- The inelastic cross section of beryllium metal with coherent one-phonon scattering rises by up to 0.3 %
  between 4 and 22 meV at 77 K. Peaks of the scattering law were stepped over in the integral over angle.
- Thermal tables store 32, 64, 128 or 256 equiprobable cosines per outgoing energy, the fewest that keep the angular
  moments; they stored 16, which was not enough in any table tested. Most files are two to four times larger.
  `ThermalInelasticOptions` no longer takes `nbin`.
- Thermal tables have incident energies wherever a transport code would misread the spectrum or the angles between two of
  them, not only the cross section, and the free gas is refined too. They have 1.3 to 4.2 times as many energies.
- Thermal tables of light nuclides scattering nearly forward are finer in outgoing energy. The second angular moment
  of the free gas of hydrogen at 20 K was off by up to 0.019 at 9 eV.
- Thermal ACE tables carry the incoherent elastic scattering with 64 equiprobable cosines (16 before) and on energies of
  its own. On those of the inelastic part its cross section was misread by up to 0.2 % between two of them.
  `write_thermal_suite` no longer takes `bins`.
- The incoherent elastic cross section of a thermal table is now per atom in the evaluations that give it for the whole
  molecule. Versions 0.5.0 to 0.6.0 wrote it 2 to 12 times too high for polyethylene (CH2), lucite, ice, mesitylene, toluene and Al2O3.
- Thermal tables no longer spread a step of the outgoing spectrum over the next interval, which moved the angular moments of
  para-hydrogen at 14 K by up to 1e-3. They have up to 1.6 % more outgoing energies.
- Doppler broadening no longer drops a reaction whose table is zero everywhere except at its last
  point. Versions 0.5.0 to 0.6.0 returned 0 b for it and left it out of the total. This affects 41
  evaluations of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, by up to 1 % of the total at 20 MeV.
- Processing a library up to the heated PENDF is about ten times faster, mostly in the Doppler
  broadening. The tolerance is the same, the tables move within it, and each reaction keeps fewer
  points.
- Probability tables are about five times faster. The tables are a new random draw, within their
  statistical error.
- Gas production (MT203-207) now counts the particles an evaluation leaves out of a reaction's products,
  and breaks up residuals that do not hold together, such as Li-5 and B-9. It changes light
  evaluations, mostly of JENDL-5 and JEFF-4.0: Li-6 of JENDL-5 has 4.8 times the protons up to 20 MeV.
- A probability table with a slightly negative sample between interfering resonances is now corrected
  where possible. Version 0.6.0 refused the whole table (JENDL-5 Ce-144).
- A relative covariance of -1 or below is no longer drawn as 0 in a log-space draw, as it was with
  `conditioningPlan=False` and in the ACE, PENDF and nu-bar samplers (ENDF/B-VIII.1 and JEFF-4.0 Fe-56
  MT102 between 582 and 620 keV). No pair of positive factors has it. `perturbFromModel` and
  `perturbProcessed` now run where they stopped: by default they take the lowest value the two
  uncertainties allow (-0.67 for the -2.0 of Fe-56) and warn. The other samplers, `conditioningPlan=False`
  and Legendre coefficients in log space refuse it.

- Dosimetry tables: the cross sections of isomers and other radionuclides (MF9, MF10) are now
  Doppler-broadened. MF10 was written at 0 K, and MF9 was multiplied after broadening.
- Gas production (MT203-207) is now right between the energies of the grid when a reaction's yield
  depends on the energy. It was up to 99 % off there (alphas of W-185), and the grid has a few more points.
- Dosimetry tables: gas production (MT203-207) is always the sum over the reactions, as in the other
  tables. The writer kept the evaluation's own when it stated one.
- Dosimetry tables: an energy where a cross section steps is written as two energies that differ in
  the twelfth digit. It was written twice.
- Neutrons that an evaluation gives in several parts for one reaction are now one product in the ACE and
  HDF5 tables. The second neutron of F-19(n,2n) in ENDF/B-VIII.1 and JEFF-4.0, and of one Be-9 reaction in
  JEFF-4.0, was never emitted.
- ACE tables: the heating numbers of the charged particles follow the energies that the heating counts for them. Those of
  O-16 in ENDF/B-VIII.1 change by up to 4 %.
- A heating or damage that is not a finite number is refused, naming the reactions, and never written.
- H-2 of JENDL-5 can be written as an ACE or HDF5 table. Its (n,2n) products are listed twice above 20 MeV, and the
  list that conserves energy is written, with a line in the report.
- The neutrons that (n,p) and (n,alpha) levels emit (Ne-20, C-14 and four more nuclides of JENDL-5) now reach
  the transport codes: OpenMC lost them, up to 0.1 neutrons per collision in Ne-20. In the HDF5 table those events
  are in MT22 and MT28, and in the ACE table they are no longer part of the absorption.
- ACE and HDF5 tables: a reaction that starts with a step (MT5 at 20 or 30 MeV) is no longer counted in the total
  below its first energy, and sums no longer hold what their parts leave out below their thresholds. The grids
  are smaller, by 14 % in Cl-37 of JEFF-4.0 and 46 % in C-11 of JENDL-5.
- Inelastic levels that give energy to the neutron (isomeric targets such as Am-242m1) are now
  written so. The ACE and HDF5 tables took that energy away from it instead.
- The energy of light charged particles from discrete levels now uses the particle mass the
  evaluation states. It moves by a few parts in ten thousand at most.
- Inelastic photons of 13 isomeric targets of ENDF/B-VIII.1 (such as Hg-197m1 and Re-186m1) are no
  longer missing: in Hg-197m1, 13 of 24 levels had none.
- An evaluation whose photons cannot be written as it states them is now refused for heating, ACE and
  HDF5: S-35 and Ca-41 of ENDF/B-VIII.1, whose photon probabilities go up to 1.8e7.
- Photons that an evaluation gives as cross sections (MF13, for example in N-14, O-16 and B-10) now
  keep that cross section at every temperature. It was off by up to 18 times (N-15). OpenMC files
  carry these photons on MT202, including those of N-14 that were left out before.
- Photo-atomic tables: every subshell of the evaluation is now a Compton shell with its own electrons and
  binding energy (10 in Fe, where there were 7). OpenMC now relaxes the vacancy of every Compton collision;
  it skipped 12 of the 26 electrons of Fe. The 6d electron of Bk, which was left out, is now included.
- The heating numbers of photo-atomic tables now count Compton collisions with bound, moving electrons, as the
  transport samples them. They change by up to 1.3 % in H and 0.3 % in heavier elements, and are
  within 0.1 % between the energies of the grid too.
- The Compton profiles of photo-atomic tables have more momenta (157 for 31), because transport codes read them
  linearly: the mean momentum of an electron came out 4 % high. OpenMC's file keeps the 31 momenta, with fitted values.
- The coherent form factor of photo-atomic tables has a few more nodes (23 at most), so that the scattering
  angle a transport code draws from it is within 0.1 %.
- The heating of an ACE table, which a transport code reads as the heating number times the total, is now within 0.1 %
  between the energies of the grid too. It was up to 5 % off in Au-197, and the grids have up to 2 % more points.
- The total photon production read between the energies of an ACE or HDF5 table is now within 0.1 %.
  The grids have a few more points, 13 in C-12 and 133 in Au-197.
- A photon yield is now zero outside the energies where the evaluation gives it, and the report
  says so. The transport codes held its last value (7 evaluations of JEFF-4.0, such as Th-227).
- The report now says how much energy of delayed fission photons the photon yields leave out, which stated
  totals differ from the sum of their photons, and how much energy cascades leave in levels with no decay.
- Primary capture photons of MF12 (LP=2) are now written without the recoil energy of the residual
  nucleus, 6.9 keV in H-2 and about 1 keV in Cl-35.

- Angle-energy distributions (MF6 LAW=7) stated as histograms, such as the neutrons of Be-9(n,2n), are
  now written as histograms. Their mean energy was up to 14 % off in ENDF/B-VIII.1 and more in JEFF-4.0.
- Angular tables in ACE and HDF5 are now within 0.1 % of the evaluated density at every cosine. The deep
  minima of forward-peaked distributions could be off by a factor of several.
- An angular distribution that is negative somewhere is cut where it crosses zero, and the report says
  how negative it is and at which energy.
- Distributions correlated in energy and angle (Kalbach-Mann, Legendre and LAW=7 in MF6) now keep the
  evaluated relation between both within 0.05 %. It was up to 1 % off, and 6 % in LAW=7 of JENDL-5.
- O-18 of ENDF/B-VIII.1: the neutrons of MT 16, 17, 22, 28, 33 and 91 have the laboratory energies the
  evaluation states. They were read in the centre of mass, 3 to 6 % too high.
- Madland-Nix fission spectra (Am-241 and Am-243 of ENDF/B-VII.1) are now tabulated within 0.1 %, tail
  included. The mean energy was off by 0.5 %.
- Outgoing energy spectra that the evaluation interpolates at a fixed outgoing energy (MF 5, MF 15 and the
  photons of MF 6) are now read so by MCNP, OpenMC and Serpent from ACE and HDF5 tables.
- Primary capture photons of MF6 now have their energy in ACE and HDF5 tables, and gain with the incident
  energy. They were written with a negative one. This affects most of JENDL-5.
- Some evaluations lost the neutrons of a reaction because their angular distribution needed more
  points than allowed (Zr-91, Rh-103 and Ce-139 of ENDF/B-VIII.1, Sb-126 of JENDL-5). They are written
  now, and a distribution that cannot be tabulated stops the processing with the reason.
- Photon spectra with discrete lines list the same lines at every incident energy in ACE tables, as MCNP
  requires, and one law per line in HDF5.
- Distributions whose evaluation is constant or logarithmic in the incident energy now stay so in ACE
  and HDF5 tables. They were read as linear, which moved the elastic cosines of Xe-130, Lu-175 and
  Lu-176 of ENDF/B-VIII.1 by up to 1 % and the neutrons of N-15 of JEFF-4.0 by much more.
- Where an angular distribution changes at one incident energy (usually 20 MeV), ACE tables now give two
  energies that differ in the twelfth digit. They gave the same energy twice.
- The main energy grid of neutron ACE tables no longer repeats an energy where a cross section has a step: the two
  sides differ in the twelfth digit, and at the step the table gives the same side as the HDF5 file. The photon
  yields do the same, and the total photon production is the sum of the yields as written.
- The total photon production of an ACE table (GPD) reads each yield by its own interpolation law, where it read all of
  them as linear. It moves by up to 6 % in K-40 and by less than 1 % in K-41, Mg-25 and Mg-26, all of ENDF/B-VIII.1.
- ACE tables give the tabulated part of an N-body phase space (law 66: H-2 and Li-6 of ENDF/B-VIII.1, H-2 of
  JENDL-5). NJOY could not read those tables again without it.
- Photonuclear ACE: where a reaction emits a particle whose distribution the evaluation does not give
  (N-14, W-180, W-182, W-183 and W-186 of ENDF/B-VIII.1), its energy is now in the heating and the report
  names it. Residual nuclei that the evaluation does not list heat by their recoil.
- Photonuclear ACE: the delayed neutrons of Th-232 and Pu-238 of ENDF/B-VIII.1, which have no spectrum
  there, are written with the prompt one. They were left out (up to 2 % of the fission neutrons).
- Photonuclear ACE: the total heating number (THN) now counts the neutrons and photons too, as the format
  defines it, so that a code can subtract the particles it transports. Without MF1/458, the heating of
  photofission now includes the energy of the photon.
- Photonuclear ACE: the energy grid now includes the points that the production of each particle needs to
  be right within 0.1 % between them. It was off by more than 1 % in most evaluations, mostly near thresholds.
  It also has those that the heating of each particle, and of what stays at the collision, needs for the same.
- Photonuclear ACE: products whose energy or angle the evaluation gives in the centre of mass are now
  written in the laboratory (law 61), with the incident energies that a code needs to read them right in
  between. They were left in the centre of mass, where a code takes them to the laboratory without the photon's
  momentum. Files are several times larger.
- Photonuclear ACE: the heating no longer has the recoil of the nuclei of MT5 whose energy the evaluation does
  not give, as in the neutron tables. The report says how much it would be. In other reactions that recoil
  follows the rule of the neutron tables.

### Added

- `kika.sampling.processed_perturbation.perturbProcessed` perturbs the cross sections of an ACE or OpenMC HDF5 file with a group
  covariance (COVFIL, COVERX or BOXER), and writes files of the same format, with the report, rehearsal and run directory of `perturbFromModel`.
  `inspectProcessed` says beforehand which reactions the two files allow.
- `kika.fudge.reconstruct_with_fudge` and `kika.frendy.reconstruct_with_frendy` reconstruct the cross sections of an evaluation at 0 K with
  those codes, and nothing else, and write them as a PENDF. FRENDY states the first energy of its tables twice, with two values; the second
  one, which is not in the evaluation, is taken off here and in the PENDF of `process_with_frendy`.
- `kika.frendy.process_with_frendy` processes an ENDF-6 evaluation with FRENDY, the code of the Japan Atomic Energy Agency:
  incident neutrons to ACE, PENDF and multigroup files (GENDF, MATXS), and thermal scattering laws to ACE, for which it needs no other file.
  Each temperature is a run of its own, several at once. FRENDY is not a dependency: `kika.frendy.find_frendy` starts the one it is given. Its ACE
  tables have photons and probability tables, and their heating is zero. The four evaluations of ENDF/B-VIII.1 that its own notes say it processes wrongly are refused.
- `kika.fudge.process_with_fudge` processes an incident-neutron evaluation (ENDF-6 or GNDS) with FUDGE, Livermore's code, and
  keeps its ACE tables and its processed GNDS file, or translates it from ENDF-6 to GNDS with its covariances. FUDGE is not a dependency: `kika.fudge.find_fudge` starts the one of the Python
  or folder it is given. It also runs on Windows, where FUDGE alone does not start. The ACE tables of FUDGE have no photons and
  their heating is zero. Its `log` holds the commands that ran and what they printed.
  Neither the name of the user nor that of the computer reaches its files, where FUDGE alone writes both and stops if one has an accent.
- A PENDF, from NJOY or from kika, goes to ACE and OpenMC HDF5 (`kika.process(pendf, evaluation=...)`,
  `kika.endf.process_pendf`, `kika process --evaluation`) and to G4NDL (`kika.convert(..., evaluation=...)`). The cross sections
  are the PENDF's, at its temperatures, with every point kept, and its evaluation gives the angles, energies, photons and
  unresolved parameters. The report warns when the two are not of the same data. `kika.conversion_plan(..., evaluation=...)`
  pairs each PENDF with the evaluation of its nuclide.
- `kika.conversion_table()`: which formats kika turns into which, for neutron data and thermal scattering laws, with what each
  pair asks for and why the others do not go. `kika.conversion_plan` refuses with it.
  Covariances in energy groups (`covariance`) and the group library deterministic codes take (`multigroup`, not made yet) are two formats.
- `kika.process("G4NDL4.7/Fe56")` (`kika.g4ndl.process_g4ndl`): an isotope of a G4NDL library is broadened from its 0 K cross
  sections and written as ACE, OpenMC HDF5 or PENDF. G4NDL holds no resonance parameters, so there are no probability tables.
- `format="pendf"` in `kika.write` and `kika.convert`: a PENDF with the cross sections of an ACE table or of an OpenMC HDF5 file,
  one material for each temperature, with the probability tables of the unresolved range in MF2/153.
- `kika.convert` takes ACE tables, OpenMC HDF5 files and the isotopes of a G4NDL library: neutron ACE to HDF5 and back without
  processing again, and all three to GNDS as processed data.
- Processed thermal scattering tables go between ACE, OpenMC HDF5 and G4NDL in every direction with `kika.convert` and
  `kika.write`, without processing again. The cross sections of a table of whole molecules (benzene, SiO2) are multiplied by its
  atoms in G4NDL, where they are per principal atom, and divided on the way back. ACE takes the cross section at the incident
  energies of the outgoing neutrons, and the report says how much that moves it between them.
- `kika.process` takes a thermal scattering law from GNDS, as from its ENDF tape, and writes it to G4NDL too
  (`write(folder, "g4ndl")`), with the files Geant4 looks up for each isotope.
- `read_covfil`, `kika.read` and `kika.identify` take the activation covariances (MF40) that ERRORR writes. With `read_covfil`,
  `metadata['products']` names the nuclide and the state each reaction leaves.
- `read_covfil`, `kika.read` and `kika.identify` take the covariances of spectra (MF35) that ERRORR writes (`metadata['incident_energy']`), and `write_covfil` writes MF35 and MF40.
- NJOY decks: `InputDeck.mixr`, and `read_deck` reads the MIXR cards.
- `run.group_averages(structure, weight, temperature)` on a processed evaluation: averages over any group structure of its cross
  sections, neutrons per fission, spectra of every emitted particle and Legendre coefficients, with a flux
  chosen from a catalogue or given as a table (`kika.processing.groups.Weight`). Each integral has an error below 1e-9 and is checked as it is made.
- `write_ace` and `write_hdf5` report what the tables approximate, move or leave out (`details["notes"]` of their stage and
  the processing report).
- The angle and energy tables of the emitted particles are read again once finished and compared with
  the evaluation. The processing report gives the largest difference, and a table outside its
  tolerance stops the processing.
- OpenMC's photon file of an element (`Fe.h5`), from the same evaluations as the photo-atomic ACE table:
  `write(folder, "hdf5")` after `kika.process`, or `write_hdf5` after `process_photoatomic`. It has not
  been run in OpenMC yet.
- `kika.algebra.integration_weights`, to integrate many tables given on one grid.
- `dosimetry_ace(..., temperature=)` takes a dosimetry evaluation stated at a temperature, such as
  IRDFF-II (293.6 K), to a higher one.
- `nuclides=` in `kika.process` and `processThermal`: a thermal scattering table takes any name when its
  nuclides are given, not only the names of OpenMC's registry.
- A free-gas table names in its report the energies where a resonance of the nuclide spoils its spectra, which take a
  constant cross section. `freeGasTables` takes the elastic at 0 K for it (`elastic0K=`).
- The report of a thermal table says when the alpha grid of the evaluation starts so high that the cross section at
  thermal energies is an extrapolation (calcium in CaH2 of JEFF-4.0).
- `kika.sampling.diagnosis.diagnose` looks for the cause of a covariance that cannot be sampled as
  stated and gives the correction for it, with its effect on the variances, the correlations and
  the sums (`kika.cov.impact.measure_impact`). The sampler does not run it by itself.
- A conditioning plan can also run the corrections of a diagnosis: `zero_regions`, `zero_rows`,
  `bounded_log` and `restore_sum_rule`. With `bounded_log`, a relative covariance of -1 or below
  can be drawn in log space.
- `prepare_resolved_derivatives` and `prepare_unresolved_derivatives` (`kika.processing.resonances`): the derivatives of the
  0 K cross sections with respect to every resonance parameter an evaluation lists, scattering radii included, and those
  of the dilute averages of the unresolved range with respect to its average parameters. Each run checks them against the
  reconstruction itself and stops if they disagree; `check` says what it found.
- `run.resonance_covariance()` on a processed evaluation: the covariance that the uncertainties of the resonance parameters (MF32)
  give to the cross sections, over any group structure or at given energies, at the temperatures of the run. Each value comes with
  an index of whether first order holds for it; MF33 is not added, and what the evaluation does not settle is not given, never zero.
- `run.cross_section_covariance()` on a processed evaluation: the covariance of its cross sections and nu-bar, over any group
  structure or on the energies of the evaluation, with what MF31, MF32 and MF33 give added. Between two reactions of which only a part
  of the covariance is known it gives that part, and `pair_state` says so.
- `run.nuclide_covariance()` on a processed evaluation: every covariance that it gives of the nuclide (MF31 to MF35 and MF40) as one matrix
  over any group structure, with what is not known between two quantities marked. `groups(...).report_document()` is a page that
  says which File each part comes from and what the evaluation does not give. `sandwich_uncertainty_propagation` takes it, with its marks, and
  matches sensitivities to MT251 (`frame="lab"`) and to the fission spectrum, MT1018, which it shares out between the incident energy ranges of MF35.
- `a.nuclide_covariance().with_nuclide(b.nuclide_covariance())`: the covariances that the evaluations of two nuclides state between them (MF33), for
  `sandwich_uncertainty_propagation` beside the matrix of each. `run.write_multigroup(..., with_nuclides=[other_run])` writes them in COVERX, BOXER and COVFIL.
  The printed result of a propagation says that two nuclides are taken as independent, and between which ones a covariance was given.
- In the group averages and covariances of a processed evaluation, a group bound that misses the first or last energy of the evaluation by less than a millionth
  of it is taken as that energy, and the output says so.
- `run.write_multigroup(directory, structure, weight)` on a processed evaluation: per temperature, a table of the group
  averages (CSV) and the relative covariance of MF31, MF32 and MF33 (COVERX, COVFIL or BOXER: `formats=`). Where the evaluation gives no covariance the
  file has a zero (or the part that it gives, between two reactions), and an HTML page beside it shows where, and which matrices are not to be used; a warning says so on the screen.
- `run.write_multigroup(..., formats="covfil")` adds a tape each for the average cosine of the elastic scattering (MF34), the fission spectrum
  of each range of incident energies (MF35) and the productions of nuclides (MF40), as ERRORR writes them. The page says what they leave out.
- `run.interval_covariance()` on a processed evaluation: the part of MF31 and MF33 alone, and the covariance of the
  productions of MF40. What the evaluation does not give is `nan`, never zero; of a reaction it does not have, only the
  relative matrix that it states is given, not recommended.
- `run.angular_covariance()` on a processed evaluation: the covariance of its Legendre coefficients (MF34) over any group structure, in
  the frame of the evaluation or the other. `groups(...).to_multigroup()` gives it to the plots and to `kika.UQ`.
- `run.spectrum_covariance()` on a processed evaluation: the covariance of the group probabilities of the fission neutrons (MF35), as
  the evaluation gives it for each range of incident energies or over any groups. It says which matrices a spectrum cannot have.
- `kika.algebra.chebyshev_points` and `chebyshev_basis`, for interpolating smooth functions.
- `kika.algebra.parabola_weights`: the weights on the nodes and midpoints of a grid that integrate any function read as a
  parabola on each panel.
- `kika.algebra.legendre_values`, `legendre_rows`, `legendre_cumulative`, `legendre_zeros` and `legendre_lobes`,
  for Legendre series.
- EXFOR angular data carry the angular resolution an entry declares (`ANG-RSL`), what it says of its
  flight path, and the declared energy width at each energy.

### Changed

- `sandwich_uncertainty_propagation` no longer stops where the covariance is not given (`nan`) and the sensitivity is not zero: it gives the
  uncertainty of what is given, says so, and adds the `interval` in which the true one is, whatever the missing covariances are.
- `check_covariances`: a resonance of MF32 that MF2 does not have (`parameters_not_in_mf2`) is now a defect, and
  one MF32 lists more times than MF2 is reported (`resonances_repeated`, new).
- Cross sections and nu-bar are drawn in log space only: `space="linear"` is refused for MF31 and
  MF33 in every sampler, since it could write negative cross sections. MF34 keeps both. The joint
  MF33-MF34 sampler still draws linearly and stops if a cross-section factor is not positive.
- `DopplerOptions.max_iterations` defaults to 200 (it was 40).
- `TabulationOptions` no longer has `angularMomentAtol`.
- The Windows wheels are compiled with clang and run faster.
- The `angular_tables` of a law 61 read from an ACE file are a sequence that cannot be lengthened, and
  a file with many of them takes much less memory.
- The error function of the Doppler kernel now comes from fdlibm, which has a clear licence. Results
  are the same up to rounding.

### Fixed

- `read_mcnp` reads the `nR` and `nI` shorthand in the `CELL` of a PERT card (`CELL=1 2i 4`), where it raised. The isotope and material of a
  `c kika:pert_zaid=` comment no longer pass to later PERT cards of another perturbed material, written by hand or by another program.
- The processing report of a GNDS evaluation no longer says that it lacks MF1/MT451: its data checks read the GNDS file as an ENDF
  tape. They are now those of `kika.check`.
- An evaluation read from GNDS with resolved resonances, such as Al-27 of ENDF/B-VIII.0, can be processed to ACE and HDF5. It stopped with "a pointwise cross section is needed".
- An OpenMC HDF5 file with a constant photon yield, such as that of H-2, can be written as ACE.
- `kika.convert` of an ENDF decay or fission-yield tape to GNDS reported the file as not written after writing it.
- An NJOY deck takes a MAT number wherever it takes an isotope name (`get_mat_number`, `InputDeck`). It wrote 9228, the MAT
  of U-235, in its place. A name kika does not know is now a `ValueError`, where it also became U-235, and a GAMINR or
  WIMSR card without a material has the `{MAT}` placeholder of the other modules.
- `load_isotopes`: seven isomers whose ground state has no MAT in the table have their name (`Co62m`, `Ag106m`, `Ag118m`,
  `Te127m`, `Te129m`, `Ho166m`, `Ir194m`). They had that of the ground state.
- NJOY decks (`InputDeck`, `read_deck`), whose cards NJOY 2016.78 now reads as they were meant:
  - LEAPR: the comments of card 20 were not written, so NJOY stopped on every deck. `lat=1` was left out as if it were
    NJOY's default, which is 0: alpha and beta were on another grid. A mixed moderator has its own spectrum per temperature.
  - DTFR, CCCCR, MATXSR, RESXSR, WIMSR, POWR, PLOTR and VIEWR: cards missing, out of order or split in two, names
    between asterisks, and counts that did not match their lists.
  - GAMINR takes the name of an isotope as that of its element, whose photoatomic data have MAT 100 Z. It wrote the MAT
    of the neutron evaluation, which is not in those files.
  - A field left empty is a field not given. It was written as `None` or as a gap, which moved the numbers after it.
  - Numbers keep all their digits, lists may be
    lists or text, and options their name or their number. A deck that was read writes the same cards again.
- The LEAPR card of a deck takes its options as text (`"1"`), as the other modules do.
- The log of a perturbation run is written in UTF-8, so a line with a symbol such as σ is no longer lost on Windows.
- `write_dosimetry_ace` no longer fails on evaluations whose File 8 takes a yield from File 6
  (LMF=6), which is most of JEFF-4.0 and JENDL-5. Those radionuclides are now in the table.
- Dosimetry tables take a radionuclide in a level above the 98th. The writer refused the whole table.
- ACE tables now carry the light products of two-body reactions that were left out: the triton and
  alpha of Li-6(n,t), the triton of He-3(n,p), and the deuteron and alpha of capture in H-1 and He-3.
- The 64 thermal scattering tapes of JEFF-4.0 that lost their elastic or inelastic part on reading (60
  of zirconium and tin in Zircaloy, and ortho and para hydrogen and deuterium) are read whole. A temperature
  whose Bragg list does not match the edges is left out with a warning.
- In a thermal law with a second atom treated in the short-collision-time approximation, that atom now
  counts every one of its atoms per molecule. The cross sections of benzene and SiO2 change by
  less than 1e-6.
- The Python 3.13 and 3.14 wheels no longer carry compiled files for older Python versions.
- The processing report no longer blames an evaluation for a mismatch between a total and its parts
  next to a threshold when the mismatch came from kika's own check.
- `ProcessingPlan(thnmax=...)` refuses strings and booleans.
- Writing an ACE table refuses a reaction whose constant number of neutrons is not whole. When the number came
  from GNDS it was cut to the whole part.
- `read_coverx` keeps the reactions of File 33 that the reaction table does not name, such as the lumped MT 851 to 870 and
  the levels of MT 600 to 849. It dropped them, with a warning.
- `write_boxer` splits a matrix that takes more than 880 values or 900 repetitions into the pages NJOY's COVR uses. A large
  one was written with a count that did not fit its field, which nothing could read.
- ERRORR decks with `ign=19` no longer have group bounds after card 7: 19 has been the ECCO 33-group structure since NJOY2012, and
  NJOY stopped at the extra cards. The option that reads bounds beside 1 is -1.
- `write_covfil` and `write_boxer` write the MAT number of the evaluation where the covariance has it: that of an isomer cannot
  be told from its ZA.
- An EXFOR column of angle widths or errors no longer replaces the angles.
- A group whose covariance the evaluation does not give (`nan`) stays `nan` in the uncertainties of
  `CrossSectionCovariance.to_plot_data` and of Legendre heat maps, where it came out as 0, and on the diagonal of a
  correlation matrix, where it came out as 1.
- `MultigroupLegendreCovariance.plot_covariance_heatmap` draws. It stopped with a `TypeError` on every call. Its arguments are now those of `LegendreCovariance.plot_covariance_heatmap` (`legendre_coeffs` and `cmap` replace `orders` and `colormap`).
- Two MF33 records of a reaction with energies between them stay apart in the model and in GNDS, where one matrix stated a zero there
  (MT2 of C-12). The covariance of MT4 of C-12 from the model or from GNDS is now that of the tape.
- `to_covfil` writes the pairs of reactions without a covariance as zeros, as ERRORR does, so that COVR can read the whole material.
- `to_boxer` and `to_covfil` refuse a covariance with `nan` before writing. BOXER never finished and COVFIL left half a file.
- Uncertainty propagation and similarity accept a covariance with `nan` where every sensitivity is zero, and say so in the
  alignment report. Where a sensitivity is not zero they name the reaction.

### Removed

- `MF34_to_MG` and its other name `collapse_to_multigroup`: use `run.angular_covariance().groups(...)`, and `to_multigroup()` for the
  `MultigroupLegendreCovariance` that it returned.
- `CrossSectionCovariance.project_to_grid`, which took the cross section at the middle of each interval;
  `MF33MT.resolve_nc_lty0`, which is now part of `to_xs_covmat`; and `resolve_derived_covariance`: use
  `run.interval_covariance()`, or `to_xs_covmat` with cross sections of your own.

## 0.6.0 (2026-12-17)

### Added

- `kika.nuclear_data.forward.CircularDetector`, passed to `ForwardSetup(detector=...)`: the angles
  a round detector face sees from a round beam spot, from the radii and the distance in cm, in
  place of the uniform band of `angular_half_width_deg`. The elastic adjustment uses it as well.
- `kika.endf.dcs.differential_xs_vs_energy(detector_full_angle_deg=...)` averages a differential
  cross section over a round detector face, given by the full angle it subtends in the laboratory.
  `detector_cosines` is the quadrature and `detector_average` applies it to a curve against angle.
- The broaden stage records, per temperature and MT, the largest broadened value below the
  table's first energy (`below_threshold_b`). Broadening spreads a reaction below its threshold,
  and that part is not delivered: each table starts where the evaluation's does. On twelve
  evaluations it is at most 9.3e-3 b (ENDF/B-VIII.1 Fe-57).
- The processing report lists the sums (MT1, 3, 4, 103 and so on) that fall out of their tolerance
  just below the threshold of one of their partials, because the heated tail of that partial is in
  no table (`sums_below_threshold`): how many thresholds, the gap in b and as a part of the sum,
  and where the largest is. No value changes. It happens in about 780 of the 1946 evaluations of
  ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 at 293.6 and 900 K, mostly in MT3 and MT4, and in MT1 in
  about a dozen. It costs up to about 0.2 s per temperature on the evaluations with most reactions.
- After thinning, the broadening checks each heated table against its broadened form at every
  node of that form, from the table's first energy to the top of the broadening: the difference
  over the stated tolerance (1e-3, 2e-4 below 0.4999 eV) times max(|broadened|, 1e-8 b), plus the
  thinning's own 1e-12 b floor, so a table within what the thinning allows passes at any
  tolerance. A run above 1 is refused (`doppler-verification-failed`), and the broaden stage keeps
  the worst ratio per temperature and MT (`thinning_check`). On twelve evaluations of
  ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 the worst is 0.50; with the floors of before this release, ten (temperature, MT) pairs
  in four of them failed it, up to 5.4 (U-238 fission). Over the whole of the three libraries
  (1946 evaluations at 293.6 and 900 K) every evaluation passes and the worst is 0.63, on a value
  of 1e-8 b where the absolute floor weighs as much as the relative part. It costs under 0.5 s an
  evaluation.
- An LSSF=0 unresolved range whose cross-section grid misses ENDF-102 section 2.4.2's 1 % is
  reported: at the geometric midpoint of each interval of the evaluation's grid, the
  cross-sections interpolated with the stated INT are compared with the parameters' own, and a
  `RuntimeWarning` and a preparation note count, per MT, the intervals off by more than 1 %, with
  the worst difference and its energy. What is written does not change (the parameters are
  evaluated at every energy). In ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, 108 of the 194 LSSF=0
  ranges with a cross-section law miss it somewhere (85 of 100 with INT=2, 23 of 94 with INT=5);
  the largest is ENDF/B-VIII.1 Tb-160, capture 148 % off at 71 eV.
- `kika.g4ndl.write_overlay`, `prepare_workspace`, `apply_overlay`, `reset_workspace` and
  `applied_overlay`: an isotope's files for a base G4NDL library, kept as a set with a manifest of
  hashes, and a working copy of the base (one per concurrent Geant4 job) switched between such
  sets. Applying depends only on the copy and the set: it first puts back what earlier sets
  replaced, so an apply cut short by a killed process does no harm, and it refuses a copy whose
  files are not the set's base. Plain files and `os.replace` only: the same on Windows, Linux
  and macOS.
- `kika.sampling.mf4_positivity.project_mf4_rows`: the positivity projection of many Legendre
  series of one length at once; the model route projects every negative series of a
  realisation through it.
- `kika.tsl.write_g4ndl_thermal`: writes a thermal scattering material as G4NDL
  `ThermalScattering` files. All 58 materials of G4NDL 4.7.1 are written back and read by
  Geant4's rules as the originals.
- The resonance reconstruction report has `output_sha256`, a SHA-256 of the output tables that
  two runs can be compared by (the input already had `source_sha256`). The reconstruction
  report document lists it with the other fingerprints.
- `kika.algebra` gains the pieces the reconstruction grid used privately: `chord`,
  `mixed_error_ratio`, `GAUSS3_FRACTIONS` and `GAUSS3_WEIGHTS`, `compress_and_join_flat` and
  `join_continuous_pieces`.
- `kika.algebra.chord_error`: the largest relative deviation of the lin-lin chord from each
  interpolation law over a panel: in closed form for laws 1, 2, 4 and 5 and for a law-3 panel
  with an end at zero, and by a golden-section search over its single maximum for other law-3
  panels.
- `kika.algebra.evaluate.panel_value` evaluates ENDF's charged-particle law (INT=6) given the
  reaction's threshold. Tables still refuse INT=6, since they do not carry the threshold; no
  File 3 or File 10 section of ENDF/B-VIII.1, JEFF-4.0 or JENDL-5 uses it.

### Changed results

- Heated cross sections: the broadening covers the whole range of the evaluation, where it
  stopped at NJOY BROADR's default ceiling (the top of the resolved range, never above 6.5 MeV)
  and kept the 0 K values above it. An evaluation's MF3 is at 0 K over its whole range, and
  broadening changes it above the resonances too: under the old ceiling ENDF/B-VIII.1 Fe-57
  elastic was 0.30 off an exact broadening, Fe-56 total 3.6e-2, U-235 fission 1.7e-2, and the
  threshold rises of Fe-56 were not broadened at all. Now every table of twelve evaluations of
  ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 is within 8.7e-4 of the exact broadening up to 20 MeV
  and 5.1e-4 above. The heated grids have 9.2 % more points in all (Fe-56 +45 %, O-16 +37 %),
  and processing the twelve took 60 % longer (625 to 997 s on one machine; Fe-56 49 to 230 s).
- PENDF: each reaction's first energy is a node of the heated grid, and a zero next to a nonzero
  value is written at the 11-column field energy between the two. Broadened over the whole
  range, eight of the twelve evaluations wrote a heated PENDF that did not read back: a first
  point off the field was rounded on writing next to a steep rise from zero. Where a sum jumps
  at a reaction's first energy from a nonzero value (a level opening above a continuum that
  starts lower, as MT4 does in many JENDL-5 evaluations), the field energy just below the first
  energy is a node too: the jump was a ramp over the last interval, and rounding its left node
  on writing moved the value read back, so those PENDFs did not read back either. The broadened
  nodes of the heated grid sit on the 11-column field as well (the nudged faces of a step
  excepted), so the PENDF holds the energies its values were taken at: off the field, a node
  where a table crosses zero steeply read back beyond the absolute floor (the elastic of
  ENDF/B-VIII.1 Fe-54, negative near 3.5 keV through its MF3 background).
- Heated cross sections: a free neutron target (the n + n evaluation of ENDF/B-VIII.1, ZA 1) is
  broadened as a free target of mass ratio 1, where it was refused as
  `doppler-unsupported-target`. Its heated elastic is within 4.6e-4 of an exact broadening of the
  0 K table at 293.6 and 900 K. Natural elements and bound targets are still refused.
- Heated cross sections: below each reaction's first energy the broadening continues the 0 K
  table as c0 + c1/sqrt(E) through its first two points (`SupportPolicy(lower="two_point")`),
  where it continued the first value as 1/v. It falls back to a constant when c1 < 0 or the first
  value is not positive, and to 1/v when c0 < 0. Elastic scattering, nearly constant at the
  lowest energies, was the reaction 1/v misplaced most: at 1e-5 eV and 293.6 K it moves by up to
  1.3e-3 (Pu-239, U-238, U-235) in twelve evaluations; nothing else moves, and no grid changes.
- Heated cross sections: the Doppler table and the thinning of each temperature's grid have an
  absolute floor of 1e-12 b (`kika.hdf5.processing.HEATED_FLOOR`), where the table had 1e-8 b
  and the thinning 1e-10 of each reaction's largest value. Small reactions, and the low parts of
  others, lost the stated 1e-3 under the old floors: against an exact broadening of the 0 K
  table, ENDF/B-VIII.1 Cl-35 capture was 2.5e-3 off and U-235 MT4 1.3e-2, both now within it.
  Over twelve evaluations of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 at 293.6 and 900 K, the
  heated grids change by -2.1 % (O-16) to +21 % (Cl-35), +1.2 % for U-238. The delivered values
  move by at most 4.7e-4 in seven of them, and by up to 0.2 in small reactions of the other five
  (U-238 MT5 near 1 keV, relative to the value or to 1e-8 b).
- Probability tables: the error target is first checked after 16 ladders, not 64
  (`ProbabilityTableOptions.minimumLadders`), and the band bounds are placed on those 16
  ladders' totals. Each kika ladder holds the levels of eight of PURR's, so 16 are 128 of
  PURR's. A table that stopped at 64 now stops where the 5e-3 target is met, from 16 on; a
  table that drew more than 64 is checked at other counts and its band bounds come from
  fewer ladders, so its bands change too. Over 39 energies of ENDF/B-VIII.1, JEFF-4.0 and
  JENDL-5 that stopped at 64 (16 seeds, 293.6 K, against 1 024 ladders), the difference of
  f(σ0) from the reference over its stated error has rms 1.03 with a minimum of 16 and 1.02
  with 64; the LSSF=0 tapes of the three libraries draw about 1.6 times fewer ladders
  (estimate at one temperature).
- Unresolved resonances: a parameter table with nodes outside the range [EL, EH] is no longer
  refused ("URR sigma grid must span its domain in increasing order"). Its nodes still set the
  parameters inside the range by interpolation; only EL, the nodes inside and EH seed the
  energy grid, and a preparation note names the nodes left out. ENDF/B-VII.1 Zr-90 and
  Sm-144 are now reconstructed; ENDF/B-VII.1 U-239 gets past its unresolved range and stops
  on its MF3 MT1 and MT18, which run to 30 MeV in a 20 MeV domain. No other ENDF/B-VII.1,
  ENDF/B-VIII.0, ENDF/B-VIII.1, JEFF-4.0 or JENDL-5 tape has such nodes; the 0 K PENDF of
  JENDL-5 Pr-141 and ENDF/B-VIII.1 Zr-90, Cd-111 and U-235 is unchanged byte for byte. The
  grid error now gives the range and the grid's ends.
- Probability tables: the elastic of a sample is no longer floored at 1e-6 b. Each partial is
  its resonance part plus its MF3 background, with its sign, and a table with a populated band
  of a partial below zero, or of the total not above zero, is refused with the new
  `NegativeBackgroundError`; `process_endf` then rejects the `urr` stage as
  `urr-negative-background` and writes no PENDF, ACE or HDF5 file of the material. Of the 196
  LSSF=0 ranges of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, the eight with samples below zero in a
  count with 16 ladders were run with the production stopping rule: this refuses Na-22,
  Nd-144, Ar-36 and Cd-106 of ENDF/B-VIII.1, whose negative MF3 backgrounds gave bands down to -4.9 b (Na-22
  elastic at 15 keV); those tables used to be written. The samples a negative background takes
  below zero are counted (`ProbabilityTableStatistics.negativeSamples`, the stage's
  `details["negative_samples"]`), and the processing report warns of them: ENDF/B-VIII.1 Cd-111
  and Mo-95 and JEFF-4.0 Au-197 and Cm-250 are written with some. Of those, only Mo-95 and
  Cm-250 had elastic samples under the floor; their factors move by at most 2.5e-5. A resonance
  part below zero, which the sums cannot give, raises the new `NegativeResonanceError` as a
  fault of kika, and `process_endf` rejects the stage as `urr-negative-resonance`, again with
  no file of the material.
- Probability tables: beyond its reach (eight times PURR's) each resonance now adds its 0 K
  Lorentzian, summed in closed form over the whole ring of levels and all its images; the reach
  cut those tails, a fixed share of each line, in the elastic, capture and fission. The
  self-shielding factors move, mostly up (16 ladders, 293.6 K, against the cut tables with
  the floor): by more than 5e-3 in 4 of the 1163 ENDF/B-VIII.1, JEFF-4.0
  and JENDL-5 tapes at their energy of largest neutron width over spacing (JEFF-4.0 Sm-146
  +1.07e-2) and in 9 at either end of the range (JEFF-4.0 Co-62m +1.83e-2 at 1.64 keV,
  Gd-161 +1.25e-2 at 25 eV; JEFF-4.0 Ni-66 -5.3e-3 at 10 keV), by more than 1e-3 in 242 at
  either end. Against a reach sixteen times longer they agree within 2.5e-4 (1.0 sigma), and
  halving the reach or making it four times longer moves them by at most 4.5e-7 in the three
  cases measured. The resonance part of a sample no longer goes
  below zero (the smallest is 1.3e-6 b), so the 1e-6 b elastic floor acts only through a
  negative MF3 background. The tails cost a factor 1.65 in CPU time (median over 675 tapes, at most
  1.96).
- PENDF MF2/MT153: the LIST record states the LSSF of its tables (0 when the bands hold
  cross-sections, 1 when they hold factors). It was always 1, so a reader such as ACER would
  multiply the LSSF=0 tables of kika's PENDF by the smooth cross-sections.
- LSSF=0 unresolved ranges: a competitive width that is zero at one node and not at the next
  now opens at the lowest competing threshold of MF3 in the 0 K dilute cross-sections too (zero
  up to it, lin-lin from it), as the probability tables already read it; it opened at the zero
  node. Between those nodes the dilute capture of 12 of the 197 LSSF=0 ranges of ENDF/B-VIII.1,
  JEFF-4.0 and JENDL-5 moves by more than 1e-3: up to +16 % in ENDF/B-VIII.1 Eu-156 at 22.4 keV
  (elastic +5.2 %), then Pr-143 7.4 %, JEFF-4.0 Cm-248 6.1 % (fission 5.6 %), Pm-148 4.9 % and
  Te-125 4.4 %. The PENDF, ACE and HDF5 smooth cross-sections move with it, and so does the URR
  mean taken off an MF3 that already holds the resonances; the probability tables do not. The
  competing threshold of a resonances-with-background form is read from its background.
- The heated tables, the heated PENDF, ACE and HDF5 no longer ramp after a step whose next node
  lies within the 1e-12 nudge of its right face. That face, moved up by one part in 1e12 as ACER
  does, passed such a node and was sorted behind it: JEFF-4.0 Pd-105 and Cs-134 capture (MT102),
  a step at 30 MeV with a zero one ULP above, read up to 3.7e-4 and 1.9e-4 b between 30 and
  200 MeV, where the evaluation gives 0, and MT1, MT3, MT301, MT444 and MT901 moved with it. The
  right face now goes halfway to that node, or is dropped when the node is one ULP above. The
  broadening stage lists each such step by temperature and MT (`short_steps`), and the ACE and
  HDF5 conversion report names it. Of 50 ENDF/B-VIII.1, JEFF-4.0 and JENDL-5
  tapes only those two change; ENDF/B-VIII.1 Au-197's ACE and HDF5 keep the same bytes.
- The mean parameters of an ENDF unresolved range (case C tables) are interpolated lin-lin
  between their nodes; the INT of each J-state is read as the law of the cross sections, which
  is how ENDF-6 defines it. Before, the parameters followed the INT. Leaving each interior node
  of the ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 ranges with INT=5 out and predicting it from its
  neighbours, lin-lin is closer for capture at 5208 of 9757 nodes in gaps up to a factor 3
  (median error 7.0e-5 against 4.0e-4) and at 213 of 277 in wider gaps. Only the 514 ranges
  with INT=5 change, and only between nodes: at the probability-table energies the dilute
  capture moves by more than 1e-3 in 242 and more than 1e-2 in 109 (up to 25 %, JENDL-5 Se-77);
  in the dilute cross sections of the 94 LSSF=0 ones, by more than 1e-3 in 59 (up to 17.6 %,
  JEFF-4.0 Cm-247). A GNDS function keeps the law it declares, so a GNDS translation that writes
  the INT on the parameter curves (FUDGE and kika do) now gives other cross sections between
  nodes; writing such a GNDS warns of it.
- The unresolved width-fluctuation averages
  (`kika.processing.resonances.fluctuations.width_products`) are integrated on fixed panels of
  4 units in `s = ln t` from -40 up to the fixed-width cutoff. On one interval the quadrature's error
  estimate missed errors: on an ENDF/B-VIII.1 Ar-36 row the capture average was 4.1e-9 off its
  closed form under an estimate of 1.3e-12, and the balance check refused the tape. Ar-36 is now
  processed (capture within 5.0e-4 of the parameters). On the 5.56 million rows the tabulation
  of the 197 LSSF=0 ranges of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 evaluates, the averages move
  by at most 4.9e-13 elsewhere; the unresolved tabulation is 37 % slower.
- LSSF=0 dilute cross sections in the unresolved range are tabulated from the parameters at
  every energy, to the reconstruction's tolerance, and verified against them. Before, the
  cross sections were computed on the evaluation's nodes plus RECONR's fill and interpolated
  with the stated INT, and the tabulation and its check followed that curve; ENDF-102 section
  2.4.2 refines towards the parameters wherever interpolating the cross sections misses them
  by 1 %, which most INT=2 evaluations do. Against the parameters, the written capture was
  off by a median 4.8e-3 per tape and up to 8.6e-2 (JEFF-4.0 Cm-247), with 185 of 193
  ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 tapes above 1e-3; it is now within 5.0e-4. The
  unresolved range holds 9 % more points. A logarithmic INT no longer rejects a negative
  elastic cross section.
- Unresolved-resonance probability tables are drawn on ladders eight times PURR's: resonances
  per ladder, margins and the reach of each resonance (`31.83 Γ + max(31.83 Γ, 20 Δ)` before).
  PURR's reach cuts a fixed share of the Lorentzian tails, which biased the self-shielding
  factors: against a reach sixteen times PURR's, with the same random numbers, ENDF/B-VIII.1
  Xe-135 capture at 190 eV and 10 b was 5.4e-3 low and Gd-157 capture at 307 eV 3.7e-3 low;
  eight times leaves 6.3(3.2)e-4 and 0.4(1.7)e-4. The tables take 3.3 to 4.4 times as long
  (ENDF/B-VIII.1 U-235: 30.5 s to 135.4 s at one temperature).
- LSSF=0 probability tables are scaled, row by row, to the exact dilute average of the
  parameters plus the MF3 background, and each band's total moves by what its partials moved.
  Their mean was the ladders' sample mean: in ENDF/B-VIII.1 and JEFF-4.0 tables it was off the
  dilute cross section by -2.1 % to +2.3 % at single energies (Xe-135 capture, Cm-244 fission),
  bias of the reach and ladder noise together. The self-shielding factors move by at most 7e-4.
- Unresolved-resonance ladders draw the levels of each spin sequence from the Gaussian
  orthogonal ensemble: blocks of a tridiagonal random matrix (Dumitriu and Edelman 2002) a
  quarter larger than the block, unfolded to a flat density. Before, the levels were independent
  Wigner spacings, which have about the GOE's nearest-neighbour distribution but not its
  correlation between neighbouring spacings (-0.27) nor its stiffness. The stiffer ladder
  shields less: with the same widths and samples (ENDF/B-VIII.1, 256 ladders, 293.6 K), the
  self-shielding factors at 10 b rise by up to 3.7(0.2)e-3 (U-235 capture at 2.25 keV) and
  2.3(0.1)e-3 (Pu-239 capture at 12.75 keV), and the elastic ones by up to 9.3(0.6)e-4 (Gd-157
  at 55 keV); at 100 b by at most 1.1e-3. The tables take 1.6 to 2.1 times as long
  (ENDF/B-VIII.1 U-235 at one temperature, CPU time: 155-203 s to 326 s; Fe-58: 16 s to 84 s),
  nine tenths of it in the eigenvalues.
- Each spin sequence's ladder is a row of periodic rings of 128 GOE levels over PURR's sampled
  span, and a sample sees the resonances of its ring and their images as far as a resonance
  reaches, so no sample sees the end of a ladder. Before, the ladder was one line whose end
  margins grew with the Doppler reach of a mean resonance at the hottest temperature asked, so a
  table depended on the other temperatures asked with it, and wider resonances still reached
  past the margins. Against that line (ENDF/B-VIII.1, six evaluations, 18 energies, 256 ladders,
  293.6 K), the factors at 10 b move by at most 1.5e-3 (Gd-157 elastic at 307 eV, 1.7 sigma),
  and beyond 3 sigma only in the elastic above 20 keV, by at most 3.4e-4 (Fe-58 at 3 MeV, 4.4
  sigma). U-235 takes 8 % more time (326 s to 351 s).
- The elastic of the unresolved probability tables is multilevel Breit-Wigner, summed exactly
  over each ring and its images; capture and fission stay single-level. Before, it was PURR's
  single-level elastic, which drops the interference between resonances and was floored where it
  went negative (ENDF/B-VIII.1 Fe-58 at 350 keV: 4.8 % of the samples). The dilute cross
  sections do not change (LSSF=0 tables are scaled to the exact dilute average and LSSF=1 tables
  are factors); the shape of the self-shielding factors does. With the same ladders
  (ENDF/B-VIII.1, 256 ladders, 293.6 K), the elastic factor at 10 b moves by -1.75(0.01)e-2 for
  Fe-58 at 350 keV, -3.7e-3 for Gd-157 at 307 eV and -3.1e-3 for Xe-135 at 5 keV, and by at most
  1e-3 in U-235, U-238 and Pu-239. Most of the Fe-58 change is the floor the single-level
  elastic needed: without it, the two elastics differ there by -9.3(3.6)e-4. The tables take
  14 % more time in U-235 (351 s to 401 s) and about 30 % in Fe-58.
- A ring and a GOE block hold 512 levels, not 128. Where the levels of a sequence overlap, rings
  of 128 biased the factors, with a sign that changes with the overlap: against rings of 512
  (1 024 ladders, 293.6 K, same seed), the factor at 10 b was +8.5e-4 higher for the elastic of
  ENDF/B-VIII.1 Fe-58 at 350 keV (mean of three seeds), and lower by 4.5(0.4)e-3 for the total of
  JEFF-4.0 Gd-161 at 71.2 keV and by 3.9(0.2)e-3 for the elastic of JEFF-4.0 Pt-195m at
  97.9 keV, the two tapes whose neutron widths overlap most. Rings of 512 match rings of 1 024
  there (no difference beyond 2 sigma) and, for one sequence with mean neutron width over
  spacing from 1 to 2.94, a GOE line summed to convergence within about 2e-3 of the factor.
  Where levels do not overlap the factors stay within their statistical error. The tables take
  3.7 times as long in Fe-58 (106 s to 395 s) and 2.8 times in U-235 (309-401 s to 853 s).
- Replacing or removing a section of an ENDF tape keeps every record it leaves unchanged byte
  for byte, columns 76 to 80 included, and so does the MF1/MT451 directory it rebuilds. Rewriting
  ENDF/B-VIII.1 Fe-56 with nothing changed now gives the tape itself: a blank in column 76 of
  its MF1 text used to be dropped.
- `read_endf`, `open_endf` and the ENDF writers read and write tapes as cp1252 with
  surrogateescape on every platform: one character per byte, and any byte reads and comes back
  as it was. On Windows this is what they read before; elsewhere the locale's codec decided.
  The en dash IRDFF-II writes as 0x96 reads as an en dash, and a byte cp1252 leaves undefined
  no longer stops the read.
- The resonance reconstruction re-expresses a File 10 production table lin-lin as it tabulates
  File 3: to half its relative tolerance, five times tighter below 0.4999 eV, where it took the
  whole tolerance everywhere. A File 10 table no longer comes out looser than its reaction. Of
  ENDF/B-VIII.1 only Ta-180m1 has such a table (log-log, above the thermal range: 467 points,
  473 before); of JENDL-5, 70 isomer productions (Sc-44m1: 875 points, 528 before).
  `kika.algebra.to_linlin` takes the same `scale` as `refine_steps` for that.
- `kika.algebra.to_linlin` cuts each lin-log, log-lin and log-log panel into the fewest equal
  steps (in ln x, x and sqrt|y|) whose chords pass `chord_error` at the tolerance, where it
  refined on probes at a quarter, a half and three quarters of each panel. A lin-log panel
  ending on a zero, as at a threshold, now meets the tolerance next to the zero: it reached
  1.12 times it there, and 1.27 times on ENDF/B-VIII.1 data near a threshold. Fewer points are
  added: 1/v at a relative 1e-4 takes 70.6 points per decade (97.6 before), and the lin-log,
  log-lin and log-log sections of five ENDF/B-VIII.1 materials 26 % fewer. A lin-log panel that
  changes sign keeps the probe refinement.
- 0.0253 eV is a node of the reconstruction grid wherever the domain holds it, as in RECONR,
  so the value quoted most is not read off a chord. Evaluations that already have it as a
  knot (ENDF/B-VII.1 Mn-55 and ENDF/B-VIII.1 Fe-56, Fe-57, Cl-35 and W-183 were checked)
  are unchanged.
- R-Matrix Limited no longer adds hard-sphere scattering for elastic (J, L, s) sectors the
  file does not declare: ENDF-102 includes only the terms the evaluator specified. A note
  lists such sectors and what they would add. Of ENDF/B-VIII.1 and JEFF-4.0 only Fe-57 has
  them; its elastic changes by up to 3.7 % (at an interference minimum near 183 keV), its
  total by up to 3.3 %.
- Negative neutron widths (Breit-Wigner, and Reich-Moore LRF=3 records) and a Breit-Wigner
  GT - GN - GG - GF negative beyond rounding are evaluated as stated, with a note counting
  them; they were refused. A negative capture or fission width is still refused. No
  evaluation of ENDF/B-VIII.1 or JEFF-4.0 has any of them.
- A Breit-Wigner competitive width (LRX=1) whose exit orbital momentum is not stated takes the
  elastic one, as ENDF-102 (D.3.1, D.123) gives the competitive penetrability; the
  preparation used to reject it. A `competitiveChannels` supplement still states it. No
  evaluation of ENDF/B-VIII.1 or JEFF-4.0 has such a width beyond rounding.
- A single-level Breit-Wigner resonance whose J does not couple L to the target spin is
  evaluated with that J's statistical factor, with a note counting such levels; it was refused.
  In SLBW the J enters only through g. Evaluations that state J = I, the convention for an
  unknown J, are now reconstructed: ENDF/B-VII.1 U-241, Pu-243 and Pm-148m1. Multi-level
  Breit-Wigner still refuses such a J, which has no sector to interfere in.
- In a panel where a reconstructed table changes sign, the refinement probes only energies the
  11-column ENDF field can hold, and inserts the chord's root only if it is one. Nodes closing in
  on a root used to come closer than the field's step (1e-7 eV at a few hundred eV), collide when
  written and fail the reload. A panel between two adjacent field energies that still misses the
  tolerance is accepted, and so is a sum that closes only within its written parts' rounding
  (parts that cancel near the sum's root): the verification counts both and the report lists them
  under `field_limited`. At the default tolerance nothing is field-limited. The tables of
  materials with such roots move by at most half a budget at the same tolerance (ENDF/B-VII.1
  U-240 and Nb-93, ENDF/B-VIII.1 Fe-54 and Ni-60).
- `ReconstructionOptions.atol` defaults to 1e-12 b, where it was 1e-8 b. Below `atol`/`rtol` the
  absolute part of the tolerance decides, and a reaction of a few times 1e-8 b could come out
  several per cent off: the MT103 of ENDF/B-VIII.1 Cl-35 made at 1e-8 b differs by up to 3.6e-3
  from the one made at 1e-12 b, against a relative tolerance of 1e-3. The cost is at most 1.3 %
  more points on ENDF/B-VIII.1 Cl-35, Fe-56 and Ni-58, and no more time. Next to a steep root of a
  table the ENDF energy field cannot always meet the new floor; those panels are accepted and
  reported (above). `ENGINE_VERSION` becomes `kika-native-suite-7`.
- The ENDF writer merges the knots of a reconstructed table that round to one energy of the
  11-column field into that energy and the field energies just outside them, each evaluated on
  the table; it used to keep them, and they were written as repeated energies with different
  values. A real jump (a repeated energy) keeps its knots. An inelastic channel that opens as a
  square root inside a resolved range, at an energy the field cannot hold, failed on reload for
  that reason: ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 Fe-57 (MT51 at 14.67 keV) are now written, with
  zero at the field energy below the threshold. The panels between adjacent field energies just
  above it still miss the tolerance, and no table the field can hold meets it there. On reload,
  from the panel holding a channel's threshold along the run of panels with no field energy
  inside, a probe is accepted where the cross section stays within the tolerance of the range
  between the panel's two end values; no other panel is excused, so a peak narrower than a field
  step is still refused. The accepted panels are reported under `field_limited`. The
  reconstructed tables in memory do not change; of other materials, only files where two knots
  already rounded to one energy are written differently, well inside the tolerance.
  `ENGINE_VERSION` becomes `kika-native-suite-8`.
- R-Matrix Limited channels without a computed shift (ENDF SHF=0) take S - B = 0, as ENDF-102
  says BND is needed only with SHF=1; a declared BND was used before as L = -B + iP. No
  evaluation of ENDF/B-VIII.1 or JEFF-4.0 has such a channel. The preparation notes the
  ignored constant.
- The `g4ndl` emitter of `perturbFromModel` writes each sample as the nuclide's elastic files
  for the base (`kika.g4ndl.write_overlay`) and no longer a whole library: about 2 s per sample
  instead of 15-30 s, no hard links (NTFS allows 1024 per file) and no same-volume requirement.
  `RunResult.paths("g4ndl")` gives the overlays, and `samples[i]["files"]["g4ndl"]` holds
  `"overlay"` instead of `"library"`, with `"bytes"`, the size of the overlay on disk.
  `G4NDLOptions.share` is removed.
- Angular positivity of a perturbed Legendre series is checked over the whole of [-1, 1]
  (`kika.sampling.mf4_positivity.legendre_minimum`: the ends and the roots of the
  derivative), not on 101 cosines, and the projection adds the low minima to its
  constraints until none is negative. A projected series keeps a floor of 1e-6 (1 is
  isotropic), so it stays non-negative once written with ENDF's seven figures. On Pb-208 (order 24 to 30, peaks of 80 times the
  isotropic value) the 101-cosine check missed dips and the projection left most repaired
  series negative between its cosines.
- `perturbFromModel` always repairs a negative angular distribution (Legendre or table) and
  says so in a run warning (`legendre_positivity`), with the counts per realisation in the
  `applied` event under `positivity`. A series whose unmoved orders alone are negative is
  left and counted as `n_unrepaired`.
- `MF4MTLegendre.get_coefficients_at_energy` and `MF4MTMixed.get_legendre_coefficients`
  interpolate between grid energies with the section's (NBT, INT) laws; they returned `[]`
  for any energy that was not exactly a grid point.

### Changed

- `adjust_elastic` keeps the angular distribution positive. The change of the Legendre coefficients is
  applied in proportion to the evaluation's own distribution: the plain sum where the correction is
  small, exponential where the sum would approach zero. A fit can now start in a resonance region
  where the evaluation nearly vanishes (Pb-208 from 1 MeV). Where the series cut at order 64
  dips below zero, the distribution is written as tables from the record before, with Legendre
  below, as an ENDF LTT=3 section; the notes give the energy. `ElasticAdjustment.shape_limit` states where the correction turns exponential.
- `verify_table()` of a broadening result holds the intervals whose left node is below 0.4999 eV
  to the thermal rule the table is built to: their interpolation error counts five times. It
  checked a five times looser bound there before. On twelve evaluations of ENDF/B-VIII.1, JEFF-4.0
  and JENDL-5 at 293.6 and 900 K it refuses no table, and the worst ratio of each is the same as
  before (it lies above 0.4999 eV). `process_endf` does not call it; its check after thinning
  already applied the rule.
- Probability tables: with AVX2, the far field of each ring (`urr_far_field`) runs four samples
  per vector and the cotangent sum (`urr_interference`) four levels per vector, each lane with the
  scalar code's operations in its order, so every table is the same to the byte (ENDF/B-VIII.1
  Ni-62, Gd-157 and U-238, JEFF-4.0 Sm-146 and Xe-133, three energies each at 293.6 and 900 K).
  The two kernels take 1.75 and 2.9 times less time, a table 1.1 to 1.34 times less CPU.
- Probability tables: the cotangent sum of each ring runs in the compiled kernel
  (`urr_interference`), 20 times faster than in NumPy; a table takes about a quarter of the
  time (Fe-58 at 350 keV, 95.5 s to 23.8 s of CPU). The tables agree with the NumPy sum to
  roundoff (4.5e-15 relative), and `native=False` keeps the NumPy sum.
- Reconstruction report: the row of an LSSF=0 unresolved range names the evaluation's law for
  the cross-sections (INT) and says it is not used to interpolate; `urr_interpolation`, always
  empty before, holds that INT.
- `process_endf`: a heated table that ends in a step at the domain's last energy is written. A
  histogram that jumps at its last node (ENDF/B-VIII.1 Cd-110 MT28, and MT1 with it, at 20 MeV)
  is held at 0 K as two nodes one ULP apart; the heated PENDF and GNDS writers now keep that pair
  apart and stopped before ("isolated point"). The PENDF writes the energy twice (0.0116 | 0.0166
  b); the GNDS keeps the one-ULP rise inside its last region, since a GNDS region boundary cannot
  close the domain. The write stage lists the tables in `domain_end_steps`. One-ULP pairs inside
  the grid are joined as before, and the PENDF and GNDS of Pd-105, Cs-134 (JEFF-4.0) and Fe-56
  keep the same bytes.
- `process_endf`: URR probability tables that do not reach their statistical error (0.5 %) with
  4096 ladders now reject the `urr` stage with the new category `urr-target-not-reached`, and
  `write_pendf`, `write_ace` and `write_hdf5` refuse with it. Before, the tables were written
  and the report said at how many energies the error was not reached.
- Reading and writing ENDF are faster, with the same results over 270 tapes (neutron tapes of
  ENDF/B-VII.1, B-VIII.0, B-VIII.1, JEFF-4.0 and JENDL-5, the other ENDF/B-VIII.1 sublibraries,
  thermal scattering, IRDFF-II and kika's test tapes), in every full, selective and lazy read
  and every section replacement. The MAT/MF/MT columns are parsed once per distinct value, LIST
  and TAB1 bodies are read in the C extension, and the MF1 directory is rebuilt in memory,
  without a second write and read. Reads and section replacements take about half the time: a
  full read of ENDF/B-VIII.1 Fe-56 0.36 s (0.89 s before), replacing its MF4 0.37 s (1.18 s).
- `read_endf(..., mf_numbers=...)` reads the tape once.
- MF34 sampling reads its source tape once per process: four samples of JENDL-5 Fe-56 take
  about 2 s (11 s before), with the same bytes.
- Writing GNDS, ENDF from the model and ACE is faster, with the same bytes for eleven
  ENDF/B-VIII.1 nuclides (H-1 to Pu-242) written from ENDF, GNDS and ACE, with and without the C
  extension. The GNDS writer's walks over the processed forms skip the axes and look up each
  type's fields once, it gathers the ENDF provenance nodes once, and it serialises the tree in
  memory; LIST bodies, ACE XSS words and GNDS number lists are formatted in the C extension. For
  ENDF/B-VIII.1 U-235: GNDS from GNDS 1.7 s (3.6 s before), from ENDF 1.9 s (3.1 s), from ACE
  3.9 s (5.9 s); ENDF from the model 2.7 s (3.5 s); ACE 4.6 s (5.4 s).
- The Reich-Moore and R-Matrix Limited flux balance must hold to 1e-4 of the capture (never
  looser than the absolute 1e-9 it was, plus a 1e-13 floor), so a small capture computed wrong
  no longer passes. Over every Reich-Moore and R-Matrix Limited material of ENDF/B-VIII.1 and
  JEFF-4.0 (2000 energies per region and every level peak, plus the full reconstruction grids
  of Fe-57, Cl-35 and O-16), the worst gap is 6.2e-6 of the capture (JEFF-4.0 O-16 at
  5.07 MeV); no evaluation is refused.
- The reconstruction report states the tolerance it delivered and where the absolute part
  takes over (below `atol`/`rtol`, 1e-5 b with the defaults).
- A reaction table that opens below its kinematic threshold by more than 1e-5 of it, or with
  a nonzero value below it, is warned about (`RuntimeWarning`) when the reconstruction raises
  its first energy; the seven-figure rounding the rule exists for stays silent.
- The resonance reconstruction warns (`RuntimeWarning`) when a sum the evaluation states differs
  from the sum of its parts by more than 1 % and 1e-3 b, the threshold at which the
  reconstruction report already flags it; the output still uses the sum of the parts.
  ENDF/B-VIII.1 Cl-35 does so in MT1, MT3 and MT103.
- `process_endf` and `process_gnds` raise a `RuntimeError` when a worker process of the
  broadening, URR or heating stage dies (usually a script without the
  `if __name__ == "__main__":` guard on Windows or macOS). The stage used to be recorded as
  `rejected`, and the run returned with no broadened temperature.
- `kika.g4ndl.patch_isotope(share="hardlink")` links the base's files from several threads and
  takes the inventories with `os.scandir`: about 14 s instead of 37 s per library on the
  17 096 files of JEFF-4.0.
- The G4NDL thermal reader keeps the zero-density rows of the inelastic outgoing tables, which
  Geant4 integrates over.
- The ACE summary lists a block with no data as "Not available" (an empty URR block was listed
  as available), and the MT summary names each produced particle instead of "Particle Type N".
- `ElasticView.from_suite` reads `'eval'` from an ENDF tape with LRP=2, whose MF3 is the whole
  cross section, as the G4NDL writer already did; it refused it whenever MF2 held resonances,
  so the tape `write_adjusted_tape` writes could not be read back.

### Removed

- `thnmax="njoy"`, `kika.hdf5.processing.njoyThnmax` and `NJOY_THNMAX_CAP`: there is one
  broadening range, the evaluation's. `thnmax` (in `ProcessingPlan`, `processSuite`,
  `urrTablesFor` and the perturbation options) is a number in eV, for measuring what a ceiling
  costs, or `None`, the default and the whole range. A run with a number names and counts in its
  broaden stage the reactions that keep their 0 K values above it (`zero_kelvin_above_thnmax`).
- `ProcessingPlan.urr_ladders`: with the stopping rule it was a cap, not a number of ladders, so
  it could not match another code's fixed count. `kika.hdf5.processing.urrTablesOf` with
  `ProbabilityTableOptions(ladders=N, errorTarget=None)` draws exactly N.
- `perturbFromModel(angularPositivity=...)` and `PerturbationSet.applyToSuite(angularPositivity=...)`:
  a realisation with f(mu) < 0 is not a distribution, so there is no report-only mode.
- `positivity_check_points` of `perturb_ENDF_files`, `perturb_joint_mf33_mf34` and
  `perturb_ENDF_PENDF_combined` (`positivity_check_points_mf34`), and `n_points` of
  `check_mf4_positivity` and `project_mf4_to_positive`: the check no longer uses a grid.

## 0.5.3 (2026-12-01)

### Added

- `HeatmapBuilder(background=...)`: the page colour of a heatmap, its empty cells and its
  uncertainty strips, so it can sit on the surface it is shown on. A matrix above 20 000 cells
  is painted as one image: O-16 MF33 with four MTs builds in 2 s instead of 20 s, and Fe-56
  MF33 as SVG is 253 KB instead of 691 MB.
- `kika.endf.writers.assemble.energyCovarianceTape(suite, covarianceSuite)`: the MF35 sections
  and the MF5 sections they are relative to, built in memory as `writeEndfTape` writes them, so
  `MF35MT` (bands, `relative_uncertainty`) works on a suite read from GNDS without a tape.
  The result is bit-identical to the tape written and read back.
- `kika check --format html json md`: the check report also as JSON (`to_dict`) and Markdown,
  beside or instead of the HTML page, for a pipeline that reads the findings.
- `kika.processing.heating.dpa`: displacements per atom from a displacement cross section
  (`EndfProcessing.displacements`, NRT or arc-dpa) folded with a neutron flux, pointwise or
  in groups. A flux gives dpa/s; a fluence gives dpa.
- `kika.materials`: OpenMC `materials.xml` written (`Material.to_openmc`,
  `MaterialCollection.to_openmc`) and read (`read_openmc_materials`), without OpenMC installed.
- `MaterialCollection.emission_report(code, library=...)`: per material, what the MCNP, Serpent
  or OpenMC cards leave out and which tables an xsdir, xsdata or `cross_sections.xml` lacks, as
  an HTML page. `Material.emission_losses` and `Material.library_tables` give the parts.
- `Material.to_dict` / `from_dict`, `Material.keywords` (MCNP m-card keywords) and
  `Material.thermal_scattering` (the `mt` card, read by `read_mcnp`); `Nuclide.z`, `.a`,
  `.isomer`; `MaterialCollection[id or name]`.

### Changed results

- The joint MF31/MF33 check (`joint_not_positive_semidefinite`) runs on the long-range part of
  each block, LB=8/9 left out. A self block that paired LB=5 with LB=8 and had no sigma(E) was
  dropped from the joint, and with sigma(E) the short-range variance hid cross blocks that
  disagree with their self blocks. TENDL files written by TEFAL (LB=5 and LB=6 with the threshold
  at different energies) now get a defect: TENDL-2026 Ne-20, Ru-100, Sn-116 and Th-227, and
  ENDF/B-VIII.1 V-51. ENDF/B-VIII.1 F-19 gets a second one. MF40 has the same joint check.
- MF32 LCOMP=2 (LRF=1-3): the matrix covers ER, GN, GG and, on a fissile nuclide, the fission
  widths, as ENDF-6 §32.2.3.1-2 states, zero uncertainties included. kika counted only the widths
  with a non-zero uncertainty, so sections that follow the format (JEFF-4.0 Tc-98, Re-186m, Pt-191,
  Ac-227; JENDL-5 Pu-240) were refused with a `decode_error` defect. They now decode and pass.
- An MF33 block that sums absolute (LB=0/8/9) and relative components no longer needs NJOY.
  `decodeCovarianceSuite` (and `kika.read`) takes σ(E) from the tape's own MF3 when it has no
  resonance ranges, and from kika's reconstruction at 1e-3 otherwise; a PENDF set on
  `endf.pendf` first (NJOY's, through `attach_pendf`) is still used as it is. New:
  `kika.processing.pointwise_cross_sections`. The matrices move by at most 2e-7 (relative) from
  the NJOY RECONR ones on the IRDFF-II and ENDF/B-VIII.1 tapes compared.
- Atomic masses come from AME2020. U-234, U-235 and U-238 had no mass (it fell back to the mass
  number: 235.0 for 235.0439), so weight/atom conversions with uranium, the EXFOR target mass and
  the mass fallbacks of MF1/451 and MF6 move by up to about 2e-4.
- Natural Rh, Sn and La expand into Rh-103, Sn-112.. and La-138/139 (they gave Rh-99, Sn-102 and
  La-140).
- `perturb_material` took a natural element's mass as 1.0; densities of materials with natural
  elements change.
- `N_AVOGADRO` is the SI value 6.02214076e23 (it was 6.02214e23).
- `expand_natural_elements` on a weight-fraction material splits each element by its isotopes'
  mass shares and leaves the other nuclides as they were (it renormalised the material), and adds
  to an isotope already present (it overwrote it).

### Changed

- `NOTICE` names every file translated or copied from NJOY2016, FUDGE, OpenMC and mcnptools,
  with the routines it comes from and the notice each licence requires; each of those files
  says so in its header, and the licence page reproduces `NOTICE`. Versions up to 0.5.1
  shipped code derived from NJOY2016, FUDGE, OpenMC and mcnptools without these notices.
  No change to results.
- NJOY's module names (PURR, HEATR, THERMR, ACER…) name NJOY only: kika's own steps are named
  by what they compute, and reports say "as NJOY's HEATR" where they cite it.
  `probability_tables.purrGrid` is now `unresolvedGrid` and `purrInputs` is
  `probabilityTableInputs`.
- A heatmap's uncertainty strips take the page and ink of its style: in a dark style they were
  light grey with black labels. Light styles draw as before.
- MCNP and Serpent cards are written with every number in its shortest exact form and read back
  before they are returned; a card that does not read back raises.
- The material readers refuse what they used to skip: a nuclide listed twice for the same data
  class, a token that is neither a keyword nor a ZAID and its fraction, a Serpent material with no
  nuclides, an `mt` card for a material the deck lacks. `add_nuclide` refuses a fraction type
  other than the material's, and a library suffix of an unknown data class.
- `to_serpent` refuses a material with no density (it wrote -1.0 g/cc) and writes only the neutron
  library of each nuclide.
- `write_to_mcnp` replaces each card where it stands (`force_rewrite` deleted the cards between
  the first and last material), sees a change of material library, keyword, name or `mt` card,
  and keeps the file's line endings and bytes. Serpent reads and writes keep them too.
- Isomer ZAIDs in the LANL (95642) and NEA (95342) forms are read as the isomer they name.
- Materials, nuclides and collections print as one line.

### Removed

- `kika.mcnp.material` and `kika.mcnp.parse_materials`: import from `kika.materials`.
- `Nuclide.convert_natural_element`, which printed: use `Material.expand_natural_elements`.
