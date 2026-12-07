# 0002. Put the Kd(pH) linkage in the quench model, not in a separate fitter

Status: proposed (2026-12-07). A first implementation was attempted and
**withdrawn** the same day; see "First implementation" below. No code on this
branch.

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

## First implementation: withdrawn

A series mode was implemented by the simple route: the model already broadcasts
over `(n_conc, n_rep)`, so a pH series is one stacked dataset with one pH per
replicate, and only the line generating `Kd` changes. That part worked -
per-replicate `Kd` equalled `Kd1 (1 + 10**(pH - pKa))` to the digit, and a
synthetic two-condition series with known Kd1 = 30 mM and pKa = 7.7 recovered
both. 35 tests passed.

It was withdrawn because on real data it does not reproduce the reference. Fitting
the eight December A09 conditions through the band-reduced ladder
(`exc_anionic` + `em_exc278`) returns **Kd1 = 13.1 mM, pKa = 6.944**
[6.76, 7.03], against **29.8 mM, 7.773 [7.70, 7.82]** from the whole-scan model
that the manuscript uses. Per-condition fits of the same ladders agree with the
stage-one values, so the ladder is not at fault; more wells moved pKa *down*
(6.951 -> 6.897), so it is not under-powering either.

**Diagnosed cause.** The noise parameters cannot be shared across conditions.
Fitting each condition alone:

| pH   | Kd (mM) | sigma_protein | sigma_obs (exc) | sigma_obs (278 nm) |
| ---- | ------- | ------------- | --------------- | ------------------ |
| 6.34 | 36.4    | 0.083         | 0.039           | 0.013              |
| 6.73 | 30.6    | 0.046         | 0.053           | 0.008              |
| 7.25 | 29.2    | 0.051         | 0.003           | **0.153**          |
| 7.67 | 56.6    | 0.008         | 0.031           | 0.004              |
| 8.15 | 120.4   | 0.025         | 0.030           | 0.009              |

The 278 nm window needs 0.153 at one pH and 0.004-0.01 elsewhere, a 40-fold
spread, so one shared value reweights the residuals and the shared curve absorbs
it as a steeper shape. `bound_channels` was ruled out: it moves Kd at pH 5.5 from
27.1 to 21.9 but leaves pH 7.7 at 57.7.

**Why the fix was not landed.** Per-condition noise means a per-condition
`sigma_obs` inside `_observe`, whose ragged branch normalises as
`n_obs * sum(log sigma) / n_channel` - correct only for a channel-only sigma. Two
attempts to generalise it broke `test_masked_likelihood_matches_the_full_grid_one`
and the runner test, because that path is shared with the vanthoff fitter. Doing
this properly means generalising `_observe` to a per-cell normalising constant and
re-verifying every caller, which is its own change with its own tests.

So the next attempt should start from `_observe`, not from the series mode.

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
