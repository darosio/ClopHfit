# 0002. Put the Kd(pH) linkage in the quench model, not in a separate fitter

Status: proposed (2026-12-07), branch `experiment/kd-ph-linkage`

## Context

The manuscript needs `Kd(pH) = Kd1 * (1 + 10**(pH - pKa))` fitted to a whole
chloride series at once, sharing `Kd1` and `pKa` across the titrations of one
construct, with the pH of each titration known only to the accuracy of the
electrode.

This is not expressible today. Every EnSpire model fits one `K` per dataset:

- `quench-bayes` fixes one amplitude per channel and shares a protein factor per
  well, which is what makes `K` identified (`docs/adr/0001` is unrelated to this);
- `global-bayes` leaves the per-well amplitude free, and on the campaign's data
  the fit quality is flat to 0.01 % over a 5x range of `K` - it does not identify
  `K` at all;
- `vanthoff-*` makes `K` a function of temperature, which is the right shape of
  idea but the wrong covariate.

Workarounds outside the library were tried and are not good enough:

1. Fit each titration, then fit the linkage curve to the ten `K` values. This
   reduces each titration to one Gaussian number and loses the asymmetry, the
   amplitude structure and the latent chloride axis (the two-stage route).
1. Build a joint model over the *reduced* spectra (one two-state coordinate per
   well) in the analysis repository. It reproduces the per-titration `K` values
   exactly, but the free per-scan amplitude is degenerate with `Kd1` for
   titrations that do not saturate, and the endmember spectra are not modelled.

The second of those worked only after the per-well coordinate was taken from the
right singular vector; with the amplitude treated properly it should not need the
crutch. Either way, the model belongs in the library: it is the same spectral
likelihood with one line of the hierarchy changed, and duplicating it downstream
means duplicating the parsers, the latent chloride axis and the noise model.

## Decision

Extend `clophfit.prenspire.runs.quench` with a *series* mode. Keep the existing
per-dataset model as the outer likelihood and replace only the line that
generates `K`:

```text
per dataset:   log K_d  ~ prior                        (today)
series mode:   log K_d  = log Kd1 + log1p(10**(pH_true - pKa))
```

`pH_true` is latent per titration around its recorded value with the electrode
accuracy (a shared calibration offset may be needed; see the risk below). A
chloride series is a group of EnSpire exports that share a construct, so the
grouping belongs in the note files or a series manifest, not in the model.

The independent pH titration enters as a **second likelihood on the same `pKa`
node**, modelled as a two-state mixture of its own endmember spectra with the
protonated fraction `invlogit(ln10 * (pKa - pH_true))`. It must not enter as an
informative prior on `pKa` once its data are in the joint model, or the
experiment is counted twice.

Do not reuse the per-dataset `K` fitted values as data. Delete them from the
likelihood, not from the model.

## Consequences

- One new runner module (`runs/quench_series.py` or a `--series` flag), reusing
  the existing spectral likelihood, `XPrior` latent chloride, the protein-factor
  hierarchy and the noise model unchanged.
- `pKa` becomes a sampled site shared by two likelihoods; the existing per-dataset
  modes must be untouched and keep passing their tests.
- Acceptance test 1: with `pKa` free per dataset, the series model must reproduce
  the current per-dataset `K` values. If it does not, the shared likelihood has
  been perturbed.
- Acceptance test 2: with the pooling on, the estimate must agree, within its
  interval, with the two-stage fit on the same data (`Kd1` 28.8 mM,
  `pKa` 7.71 for the A09 December series).
- Test 3: simulated series with known `Kd1`, `pKa` and a pH offset must recover
  the mean; the offset is the quantity most likely to be confounded.

## Temperature

A series measured at one temperature needs nothing extra. A series that spans two
temperatures does: the linkage model routes temperature into `Kd` only through
`pKa(T)`, so the model must carry the van 't Hoff relation on `pKa` as well, or the
temperature effect is absorbed into `Kd1` and `pKa` and both are biased.

This is not hypothetical. For A09 the pKa falls from 8.25 at 20 C to 7.83 at 37 C
(dH = +45.5 kJ/mol), which the linkage predicts must make `Kd` rise with
temperature above the pKa - Kd(37)/Kd(20) = 1.00 at pH 5.2 but 1.72 at pH 8.15 -
while leaving it flat at pH 5-6. Any series that mixes temperatures will show that
pattern, and without `pKa(T)` in the model it will be misfiled as a chloride
enthalpy.

So the series mode should take temperature as a covariate exactly as it takes pH,
and the natural implementation reuses `vanthoff-*`: those already parameterise
`K(T)`; this ADR parameterises `K(pH)`; a two-temperature series needs both on the
same node.

## Risks

- **`pKa` versus a pH calibration offset.** Only `pH_true - pKa` is informed by
  the chloride data, so a free shared offset is degenerate with `pKa`. The offset
  prior must come from the electrode's documented accuracy (0.03 pH in the
  campaign's notes), not be inferred freely.
- **Amplitude/`K` degeneracy returns** for series that do not saturate. The
  quench model's fixed per-channel amplitude is what prevents it; do not offer the
  series mode on `global-bayes` until that is measured.
- **Series that disagree.** Two determinations of one construct can differ in
  `Kd1` by tens of percent while agreeing on `pKa` (A09: summer 1984 and December
  2014 differ by 34 % in `Kd1`). The series model needs an optional between-group
  term on `log Kd1`, or it will report a spurious precision.
- Version bump and manuscript re-verification, per the analysis repository's rule
  that the manuscript pins the library version.
