# Covariances

The covariances of an evaluation are what sampling and uncertainty propagation start from.
This chapter describes what kika does with them before either: checks a covariance section
as the file writes it, assembles the matrices given on energy intervals, gives the covariances of averages over groups, and prepares a set of blocks for a draw (the pre-flight and the repairs
that make a matrix positive semi-definite).

Reading and writing covariances is in Part II (the ENDF and GNDS chapters, and
{doc}`../formats/covariance-files` for the multigroup formats). Drawing from them is the
next chapter. The pages are in the order a covariance goes through them.

- {doc}`covariance-checks`: what is checked in a covariance section as written.
- {doc}`covariance-assembly`: the covariances of cross-sections, neutrons per fission and
  productions, on the energies of the evaluation or on groups.
- {doc}`resonance-parameter-covariance`: the covariance that the uncertainties of the resonance
  parameters give to the cross-sections.
- {doc}`legendre-covariance`: the covariances of the Legendre coefficients, on the energies of the
  evaluation, or on groups in either frame.
- {doc}`spectrum-covariance`: the covariances of the energy spectra, by range of incident energy or on groups.
- {doc}`nuclide-covariance`: all of these in one matrix, with the covariances between quantities of different Files and with another nuclide.
- {doc}`multigroup-collapse`: moving a covariance on bins to another mesh.
- {doc}`conditioning-and-psd`: the pre-flight and the repairs before a draw.

```{toctree}
:hidden:

covariance-checks
covariance-assembly
resonance-parameter-covariance
legendre-covariance
spectrum-covariance
nuclide-covariance
multigroup-collapse
conditioning-and-psd
```
