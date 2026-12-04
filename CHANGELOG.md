<!-- markdownlint-disable MD024 -->
<!-- vale write-good.TooWordy = NO -->

# Changelog

## [0.17.0] - 2026-12-04

### 🚀 Features

- *(spectral)* Whole-spectrum model with a pooled latent axis and species basis
- *(quench)* Static-quenching chloride model and joint van't Hoff runners
- Isosbestic reporting, residual tests, van't Hoff CLI and golden refresh
- *(quench)* One dispensed chloride axis and one free Kd per temperature
- *(spectral)* One free pKa per temperature, and a chi-square test of the line
- *(enspire)* Multi-temperature Bayesian routing, per-K screening, artifact naming
- *(figures)* Posterior ridges, thermodynamic panes, one joint residual document
- *(enspire)* Read the equilibrated temperature from the export

### 🐛 Bug Fixes

- *(diagnostics)* Summarise the reported variables, not every lookalike
- *(prenspire)* Read a note's numbers, not its strings
- *(bands)* Match a measured temperature to its setpoint block
- Type errors

### 🚜 Refactor

- *(enspire)* Move the band run behind prenspire.run (#1469)
- *(enspire)* Move every EnSpire run behind prenspire.run (#1470)
- *(spectral)* Draw the global panels outside the fit (#1472)
- *(bayes)* Split fitting/bayes.py by concern, and record the global-Bayes decision (#1471)
- *(figures)* Shared quench panels and one joint residual figure

### ⚡ Performance

- *(spectral)* Low-rank mass matrix for the joint pH model

### 🧪 Testing

- *(enspire)* Add golden characterisation for ppr enspire (#1468)
- *(enspire)* Cover joins and refresh golden outputs

### 🦾 Build

- *(deps)* Bump h5netcdf from 1.8.2 to 1.8.3
- *(deps)* Bump pandas from 3.1.1 to 3.1.2

## [0.17.0] - 2026-12-04

### 🚀 Features

- *(spectral)* Whole-spectrum model with a pooled latent axis and species basis
- *(quench)* Static-quenching chloride model and joint van't Hoff runners
- Isosbestic reporting, residual tests, van't Hoff CLI and golden refresh
- *(quench)* One dispensed chloride axis and one free Kd per temperature
- *(spectral)* One free pKa per temperature, and a chi-square test of the line
- *(enspire)* Multi-temperature Bayesian routing, per-K screening, artifact naming
- *(figures)* Posterior ridges, thermodynamic panes, one joint residual document
- *(enspire)* Read the equilibrated temperature from the export

### 🐛 Bug Fixes

- *(diagnostics)* Summarise the reported variables, not every lookalike
- *(prenspire)* Read a note's numbers, not its strings
- *(bands)* Match a measured temperature to its setpoint block

### 🚜 Refactor

- *(enspire)* Move the band run behind prenspire.run (#1469)
- *(enspire)* Move every EnSpire run behind prenspire.run (#1470)
- *(spectral)* Draw the global panels outside the fit (#1472)
- *(bayes)* Split fitting/bayes.py by concern, and record the global-Bayes decision (#1471)
- *(figures)* Shared quench panels and one joint residual figure

### ⚡ Performance

- *(spectral)* Low-rank mass matrix for the joint pH model

### 🧪 Testing

- *(enspire)* Add golden characterisation for ppr enspire (#1468)
- *(enspire)* Cover joins and refresh golden outputs

### 🦾 Build

- *(deps)* Bump h5netcdf from 1.8.2 to 1.8.3

## [0.16.1] - 2026-11-09

### 🐛 Bug Fixes

- Type errors

### 🦾 Build

- *(deps)* Bump pymc from 6.3.2 to 6.4.0
- *(deps)* Bump odrpack from 0.7.0 to 0.7.1
- *(deps)* Bump pandas from 3.1.0 to 3.1.1
- Manual cruft update
- *(agents)* Skills to refactor

## [0.16.0] - 2026-11-06

### 🚀 Features

- *(prenspire)* Drop Trp-normalisation, add --method bayes, fix x-error figures
- *(prenspire)* --x-sigma per-well pH-axis prior for --method bayes
- *(enspire)* Add whole-spectrum marginal-species Bayes fitter and keep mcr-constrained-bayes
- *(enspire)* Acid state in the free whole-spectrum Bayes fit
- *(enspire)* Van't Hoff across temperatures on a NUTS posterior
- *(spectral)* Opt-in well screen for the whole-spectrum global fit
- *(enspire)* Screen points before the band posterior, and switch its likelihood
- *(prenspire)* Join exports split by temperature, and let the van't Hoff fit take them
- *(prenspire)* Locate the isosbestic point and normalise spectra to it
- *(prenspire)* Normalise every well to the isosbestic point, for every method
- *(prenspire)* Keep the two temperatures on one amplitude scale when normalising
- *(prenspire)* Drop the acid end from the isosbestic search
- *(spectral)* Per-scan QC, per-scan residuals and a well-level interval
- *(spectral)* Paired delta of two scans from the same wells
- *(enspire)* --global-qc runs the per-scan screen before the whole-spectrum fit
- *(spectral)* Screen wells against the fitted species, not against their neighbours
- *(enspire)* --global-qc for the whole-spectrum Bayes fitters too
- *(spectral)* Verify the screen against the refitted model
- *(svd)* Let the whole-spectrum screen feed the legacy projection
- *(enspire)* Echo the wells the screen drops, for every whole-spectrum method
- *(prenspire)* Locate the crossing from the fitted species, and draw the global fit's panels
- *(prenspire)* Correct every scan by one per-well coefficient, and draw it
- *(spectral)* Keep the panels on the measured scale, band the crossing, dump --inspect
- *(spectral)* [**breaking**] Bound the species spectra below, and name the fraction right
- *(enspire)* [**breaking**] Pool the latent axis across replicate wells, off by default
- *(vanthoff-bayes)* Tie the two temperatures' axes through the buffer offset
- *(global-bayes)* Add a posterior predictive check that can fail
- *(prenspire)* Add global Bayesian spectral panels

### 🐛 Bug Fixes

- *(prenspire)* Pooled HDI, per-sample titrant axis, unfitted-band tolerance
- *(prenspire)* Reject degenerate MCR fits, one wavelength axis per scan, van't Hoff on its own axis
- *(bayes)* Keep the chain count under the test harness
- *(prenspire)* Fit each bayes band once, not twice
- *(lint)* After manual pre-commit-config update
- *(lock)* After manual cruft update
- *(typing)* Carry the acid flag in the mcr-bayes plot tuple
- *(enspire)* Name the vanthoff-bayes wells the curves actually used
- *(spectral)* Sample the free-species Bayes spectra in a spline basis
- *(prenspire)* Stop piling up timestamped measurement exports
- *(spectral)* Do not test wells that sit at the instrument floor
- *(enspire)* Refuse options the chosen method would silently ignore
- *(spectral)* One badly-explained scan is enough when it is badly enough
- Make --global-qc monotone, and refuse to write under data/raw
- *(prenspire)* Reject an isosbestic point that is not one, and stop svd dying on lmfit's exception
- *(vanthoff-bayes)* Read the tie's pH per temperature, not per well

### 🚜 Refactor

- *(bayes)* [**breaking**] Remove the unreachable x_prior
- *(prenspire)* Drop the shared-wavelength isosbestic mode
- [**breaking**] Retire the MCR Bayesian methods
- [**breaking**] Retire the MCR method, and record what produced each table

### 📚 Documentation

- *(spectral)* Stop pointing at the removed benchmark artefacts
- *(benchmarks)* Record that quadrature-marginalising the axis fails
- Record the Bayesian follow-ups after the axis-pooling study
- Record the buffer Delta_pH(20->37 C) as a shared constraint to exploit
- Correct the buffer Delta_pH note - it is a function of pH, not a constant
- Pair the separate temperature notes, and correct Delta_pH from 224 pairs
- Refit Delta_pH without the set-up-phase plate, and plan the constraint
- Fold the electrode protocol into the dpH plan, and retire the 28 kJ/mol scare
- Attribute dPH to the buffer mixture, and close the correction question
- Delta_H is per mutant, so compare mutants hierarchically, not point to point
- Record the marginalized fitter's collapsing species prior

### 🧪 Testing

- Pin the panel scale, the isosbestic band and the inspect sidecar
- Pin the species floor, the recorded options and the MCR removal
- *(benchmarks)* Measure the latent-axis pooling recovery
- Reduce warnings from edge cases and fixtures

### 🦾 Build

- *(deps)* Bump pandas from 3.0.6 to 3.1.0
- *(deps)* Bump odrpack from 0.6.1 to 0.7.0
- *(ci)* Manual upgrade pyproject.toml
- *(ci)* Manual cruft update
- Stay on py 3.14 until h5py wheel
- *(deps)* Bump h5netcdf from 1.8.1 to 1.8.2

## [0.15.3] - 2026-10-08

### 🐛 Bug Fixes

- *(zenodo)* Tidy up

## [0.15.2] - 2026-10-08

### 🐛 Bug Fixes

- *(zenodo)* Add CITATION.cff and keep it in step with make bump

## [0.15.2] - 2026-10-07

### 🐛 Bug Fixes

- *(zenodo)* Add CITATION.cff and keep it in step with make bump

## [0.15.1] - 2026-10-07

### 🐛 Bug Fixes

- *(bayes)* Bug in sigma_obs

## [0.15.0] - 2026-10-06

### 🚀 Features

- *(fitting)* Add pooled runs test with fitted-residual null and Anderson-Darling p-values
- *(prenspire)* Whole-spectrum global K fit by variable projection
- *(prenspire)* Use the excitation scan alone for the global spectral fit
- *(fitting)* Optional acid state in the global spectral fit
- *(fitting)* Optional acid-step factor in the global and multi-well pH fits
- *(prtecan)* Under --acid-scale a dim label 1 is judged monotone without its acid step

### 🐛 Bug Fixes

- *(fitting)* Residual diagnostics of acid-scaled fits use the scaled prediction

### 📚 Documentation

- *(prenspire)* Record the readout-arm score of the whole-spectrum fit
- *(prtecan)* The label-1 acid turnover is the loss of emission at the last addition
- Point to the analysis scripts now kept in the arslanbaeva repository

### 🧪 Testing

- *(cli)* Run ppr enspire --method global on the shipped G10 plate

## [0.14.0] - 2026-09-23

### 🚀 Features

- Add pH-dependent noise
- Vectorize pymc and improve NoiseModel adoption
- *(fitting)* Replace random_walk with per_well/hierarchical x models, fix multi-well ordering bug
- *(fitting)* Add model_validation, ctr_validation, and diagnostic_plots
- Model validation with robust residual
- *(bayes)* Mixture-outlier robustness, residual-refit alignment, data-derived priors (#1383)
- Detect bad wells with more robust plot
- *(bayes)* Vectorize the multi-well PyMC K prior
- *(prtecan)* Accept a Titration InitVar in TitrationResults
- *(residuals)* Add robust MAD-z outlier flag to residual_statistics (#1395)
- *(data)* Add mask_steps / mask_label_steps to drop step indices per label (#1396)
- *(prtecan)* Titration.fit_plate returning TitrationResults with unified .residuals (#1398)
- *(bayes)* Allow floors to be shared too
- *(fitting)* Outlier display, robust screening, and ye_mag_parameterization
- *(prtecan)* Add McmcSpec to carry the sampling decision
- *(bayes)* Add a separable per-well ye_mag parameterization
- *(grid)* Own the grid-expansion machinery in the library
- *(grid)* Let a knob declare the kwarg it is passed as
- *(cli)* Restore --mcmc multi, wired to the joint fit
- *(cli)* Offer ODR and the per-well ye_mag knobs
- *(cli)* Add --print-spec to name and sign a resolved analysis
- *(outliers)* Screen residuals by a robust median/MAD z-score
- *(models)* Optional Hill coefficient on the binding model
- *(cli)* Let --mcmc multi reach the robust and free-K model
- *(fitting)* Fit a whole plate classically, from the CLI
- *(fitting)* Canonical residual columns on the plate fitters
- *(bayes)* Two-stage pH-axis prior via XPrior
- *(bayes)* Carry the two-stage x prior into the multi-well fit
- *(fitting)* Buffer estimators over reps and pH, and a pH axis for ye_mag
- *(prtecan)* Per-label bad-well detection, heterogeneous labels, diagnostics
- *(prtecan)* Make --plate-fit report like every other fitter
- *(plate_lm)* Profile-likelihood intervals for K
- *(plate_lm)* Error-model diagnostics, prediction weighting, FGLS calibration
- *(plate_lm)* Screen on a calibrated ruler, fit K on the plain one
- *(prtecan)* Report the buffer's read noise apart from its pooled spread
- *(prtecan)* Supply the noise floor, and scale it to the plate's Gain
- *(diagnostics)* Screen wells on the data, before anything is fitted
- *(prtecan)* Retire bad_wells.csv for a screening that says why
- *(noise)* Fit one gain and alpha per label across every plate at once
- *(prtecan)* Judge a dim channel by its curve, not only its level
- *(diagnostics)* Cut post-fit on sK in pH, not on sK over K
- *(plate_fit)* Let the Bayesian fit inherit the classical screen's verdict
- *(plate_fit)* Write the points the screen removed, and fix plot_k without controls
- *(plate_fit)* Screen the 400 nm channel on fractional deviation
- *(prtecan)* Judge dimness against the plate, not only the read noise
- *(cli)* Give each noise term its own mode
- *(noise)* Fix any subset of the noise terms, and weight the regression
- *(plate_lm)* Let the iterative calibration hold noise terms
- *(cli)* Let ppr choose the multi-well fit's latent pH axis
- *(prtecan)* Report wells whose fitted K is undetermined, after the fit
- *(fitting)* Bound Kd to 1 mM - 100x the top [Cl], and report non-binders
- *(fitting)* Residual assumption tests, and a y = x Q-Q reference
- *(fitting)* Calibrate gain, and optionally the floor, from pooled residuals
- *(prtecan)* Gain-calibrated fits, a ye_mag on structured noise, residual tests in the export
- *(fitting)* Heteroskedasticity-robust standard errors for a fitted well
- *(bayes)* A control group's replicates may differ by a learned sigma_w
- *(bayes)* --mcmc-x-start-between-learn, and why it is not the default
- *(enspire)* Fit spectral titrations from named bands, and screen them
- *(tecan)* Fit a chosen measurement label, not always every one

### 🐛 Bug Fixes

- *(type)* Fix mapping type in assign_error_model for mypy
- *(bayes)* Assign dims to sigma_obs in hierarchical model to avoid xarray dimension overflow
- Pymc plotting
- *(fitting)* Bypass az.summary for x_per_well extraction via xarray
- *(bayes)* Avoid negative values for floor and gain
- *(bayes)* Robust noise priors and safe sigma from lmfit stderr
- *(bayes)* Direct sigma extraction from xarray
- Model validation with none noise_model and sigma_obs is absent
- *(bayes)* Random_seed
- *(bayes)* De-noise x-error pipetting prior in create_x_true
- Missing cookiecutter sync blind spot
- *(bayes)* Keep NNLS-zeroed noise terms estimable (#1404)
- *(docs)* After mini trace odr refit
- *(prtecan)* Close final-review gaps on titration-config-decoupling
- *(ctr-loo)* Exclude discarded wells from control holdout enumeration
- *(prtecan)* Read chloride list files, which never parsed
- *(models)* Keep the pH form inside double range
- *(fitting)* Stop clipping the noise variance to 1.0
- *(types)* Restore green make type on main
- Three silent losses - the HDI, a label, and a curve
- *(plate_fit)* Show what the screen discarded, honour --ctr-free-k, report the noise
- *(prtecan)* Pin the measured noise floor instead of letting it drift
- *(prtecan)* Pin the structured floor to read noise, not pooled buffer spread
- *(export)* Let a supplied floor reach the plate noise model
- *(bayes)* Build the multi noise model over every well's labels
- *(plate_lm)* Stop the screen deleting the points that pin the plateaus
- *(plate_lm)* Drop a label too damaged to clean, rather than keep it dirty
- *(plate_lm)* Make the ratiometric exemption a veto over every screen
- *(plate_lm)* Screen deficits only, at 0.09
- *(plate_lm)* Robust solves converge, calibration stops cycling, screen ruler is its own switch
- Chloride runs survive non-binding controls and plot gaps; ppr sets chains and seed
- *(residuals)* Standardize robust fits' residuals through their own likelihood
- *(fitting)* Correct every noise calibration for the degrees of freedom the fit spent
- *(tests)* MultiFitResult comes from data_structures, not bayes
- *(enspire)* The anionic band needs a different window for chloride

### 🚜 Refactor

- Split prtecan god module into parsers, models, and titration
- Extract fitting export logic out of Titration
- Resolve architecture debt and fix bugs
- *(tecan)* Migrate all dataset labels to string identifiers
- Remove redundant ErrorModels
- Completely remove error_models.py abstraction
- Simplify Titration._create_data_array via assign_error_model
- Remove hardcoded Tecan heuristic gain_defaults
- Add PlateNoiseModel
- Clean up bayes
- Consistent use of NoiseModel
- *(residuals)* Make residuals extraction more robust
- Add helper for az.compare and correct CTR-LOO
- ResidualAnalysis
- *(bayes)* Update to numba default and SamplerConfig
- *(bayes)* Unify x latent across models; reconcile hierarchical to de-noised prior
- *(bayes)* Rename multi-well x-error trace variables for consistency
- *(residuals)* Rename p_outlier_per_point column to p_outlier (#1391)
- *(bayes)* Drop hierarchical_per_well, default per-well x_start on (#1394)
- *(residuals)* Drop collect_multi_residuals
- *(fitting)* Split FitResult.mini into .mini/.trace/.odr, drop generic (#1399)
- Consolidate plate-level fitting on TitrationResults (#1403)
- *(tecan)* Accept raw_dir cli param
- *(prtecan)* Drop the dead cache-reset tuple
- *(cli)* Retire the no-op --mcmc multi modes
- *(prtecan)* Pass noise_mode into _structured_noise
- *(prtecan)* Pass an McmcSpec into the export chain
- *(prtecan)* Remove sampler vocabulary from TitrationConfig
- *(bayes)* Warn when per_well_ye_mags is resolved from learn_ye_mags
- *(prtecan)* Say what the bg_adj condition actually tests

### 📚 Documentation

- Fix y1 to 1 in residual point docstring
- *(readme)* Add model validation and diagnostics usage examples
- Consolidate prtecan QC + residual showcases into tutorial (#1387)
- Add plate-refit consolidation spec and fitresult-backend-fields plan
- Add plate-refit consolidation implementation plan
- Parameterize the two-pass noise strategy in the refit plan
- Add TitrationConfig decoupling spec
- Add TitrationConfig decoupling implementation plan
- *(enspire)* Qualify the band ranking with the session that was left out
- *(enspire)* Record that dropping exc_anionic for exc_neutral loses too

### ⚡ Performance

- Avoid collinearity in fit_noise_model_from_residuals
- *(plate_lm)* Give the solver derivatives, and a budget it can finish
- *(enspire)* Make the anionic and 420-emission bands the default pair

### 🎨 Styling

- Normalise suppressions to the current ruff syntax

### 🧪 Testing

- Speed up mcmc multi tests via sub_res trick and explicit tuning
- Suppress arviz, seaborn, and pymc warnings
- Fix warning
- *(fitting)* Stabilize flaky test_fit_binding_pymc_ph on macOS/py3.12 (#1390)
- *(prtecan)* Close two review gaps on titration-config-decoupling
- Make `make type` pass again

### 🦾 Build

- *(deps)* Bump pymc from 6.0.0 to 6.3.2
- *(deps)* Bump odrpack from 0.5.0 to 0.6.1
- *(deps)* Bump tqdm from 4.67.3 to 4.70.1
- Add deps to export traces
- *(deps)* Bump arviz from 1.1.0 to 1.3.0
- *(deps)* Bump matplotlib from 3.10.9 to 3.11.2
- *(deps)* Bump scipy from 1.17.1 to 1.18.1
- *(deps)* Bump pandas from 3.0.3 to 3.0.6
- *(deps)* Bump corner from 2.2.3 to 2.3.0
- *(deps)* Bump pyparsing from 3.3.2 to 3.3.3

### 🐙 CI/CD

- Update cruft-update manually

### ◀️ Revert

- *(prtecan)* The read-noise floor is right for label 2 only, not both

## [0.13.0] - 2026-05-19

### 🚀 Features

- *(tecan)* Improve loggings and warnings
- *(tecan)* Mcmc delta pH as TruncatedNormal
- *(tecan)* Multi mcmc with scheme return not only trace
- *(tecan)* Drop emcee fit
- Add logging_config
- *(tecan)* Pymc_odr
- *(tecan)* Pymc_odr use exact xc not x_true
- *(tecan)* Add Reweighted LS and glob IRLS
- *(tecan)* Add ye_mag for each label
- *(tecan)* Add result_multi_mcmc (#1000)
- New pymc_multi and outlier2 fit (#1025)
- Enhance CLI error handling
- *(fitting)* Add residuals analysis module and bayes robustness fixes
- *(benchmarks)* Final fitting method comparison
- *(benchmarks)* Comprehensive fitting method comparison
- *(bayes)* Add fit_binding_pymc_multi_noise with learned noise model
- *(cli)* Add --mcmc multi-noise option for noise-aware MCMC fitting
- *(prtecan)* Export trace NetCDF and shared noise params for multi-noise MCMC
- *(prtecan)* Auto-export residual CSVs alongside fit results
- *(residuals)* Add diagnostic plots exported alongside fit results
- *(bayes)* Add fit_binding_pymc_multi_noise_xrw with per-well pH random walk
- *(bayes)* Add --nuts-sampler CLI option with GPU support and clear import errors
- *(bayes)* Use per-well x_per_well for lb4 xrw .dat/.png export
- *(cli)* Rationalize ppr tecan options and add --fit-method/--outlier
- *(bayes)* Add --ctr-free-k hierarchical CTR replicate K
- *(cli)* Add --mcmc-samples option and outlier/sampler comparison scripts
- *(scripts)* Test outlier zscore at 3.0, 2.5, and 2.0 thresholds
- *(scripts)* Extend compare to L1/L3; document α estimation analysis
- *(prtecan)* Add --noise-alpha for proportional noise correction
- Add mcmc_multi_noise_xrw_free_ctr mode and noise calibration helpers
- *(fitting)* Add detect_bad_wells() in diagnostics module
- *(diagnostics)* Add detect_bad_wells_from_dat() and ppr detect-bad-wells CLI
- *(tecan)* Extend benchmark runner
- *(tecan)* Add factorized Tecan registry
- *(tecan)* Add real data benchmark
- Add mcmc noise plots and detect and discard bad wells
- *(fitting)* Add robust options to consolidated multi mcmc
- *(fitting)* Add buffer bg_noise as sigma_read estimate
- Add outlier masking, bad-well detection, and infer_gain support

### 🐛 Bug Fixes

- *(tecan)* Typing in pymc ODR fit
- *(tecan)* Tutorial
- Empty result when mcmc fails
- *(tecan)* Returned FitResult ds
- *(tecan)* Global fit test
- Renovate configuration file
- Logger for outliers in glob_reweighted
- Yanked click 8.2.2
- Cruft-update
- *(ci)* Remove .rej files in cruft-update workflow
- *(prtecan)* Switch global fit from outlier2 to Huber-loss WLS
- *(prtecan)* Stream per-well PNG+data export as each fit completes
- *(prtecan)* Move noise-extras export after per-well loop to restore streaming
- *(bayes)* Disable progressbar for JAX vectorized chain_method
- *(plot)* Sort wells within each CTR group in K{i}.png top panel
- *(bayes)* Handle None stderr in weighted_stats and n_sd
- *(scripts)* Capture ppr exit code via temp file, not SIGPIPE-prone pipeline
- Typing error
- Guard against NaN z-scores in outlier2 for zero-noise datasets
- *(bayes)* Fix zip length mismatch in fit_binding_pymc_multi_noise_xrw
- *(bayes)* Replace hierarchical CTR K with flat per-well priors in ctr_free_k mode
- Lmfit covariance edge case in test
- Make type|xdoc after diagnostic
- *(bayes,synthetic,tests)* Resolve pre-commit lint issues from new CTR K init and tecan error model
- Set optimizer=fast_compile in PYTENSOR_FLAGS to prevent nutpie kernel limit
- Set JAX_PLATFORM_NAME=cpu to prevent GPU OOM with blackjax/numpyro
- Accept underscores in --mcmc option (e.g. multi_noise_xrw)
- Update plot_ppc_well variable names to match new likelihood naming conventions
- *(docs)* Update notebooks and plotting.py for arviz 1.x API
- Plot_qc_mean_vs_std after Arviz 1.x
- Detect and discard logic

### 🚜 Refactor

- *(tecan)* Redesign Titration fit; results as cached_property
- *(tecan)* Add TitrationResults remove Plotter and print_fitting
- *(tecan)* Removed verbose from cli
- *(tecan)* Create dataset (any number)
- *(tecan)* Dict (with label as key) for data, results, bg
- *(tecan)* Simplify plot_k and dataframes export
- *(tecan)* Pymc removing priors with cov
- *(tecan)* Core data structure in data.py
- *(tecan)* Pymc_many_scheme
- *(tecan)* Fit_binding_pymc_multi
- Logger config
- Rename binding to fitting
- *(tecan)* Move plot_fit into plotting
- *(fitting)* Move out ODR
- *(fitting)* Move out PyMC
- *(fitting)* Rename fitting -> core
- FitResult and scipy-stubs (#1035)
- Improve prtecan error handling and validation
- Improve fit_bayes test coverage
- The logger; add tests for tecan
- Dilution correction and removed redundant tests
- Add benchmarks to compare fit and error models
- Merge refactor_benchmark branch
- Remove redundant fit; improve synthetic data
- Ds.plot() make_dataset
- Bayes tests and add transitive deps
- *(odr)* Switch ODR backend to odrpack and add shared utils
- *(fitting)* [**breaking**] Unify fit_binding_glob with method/reweight/remove_outliers params
- *(fitting)* Remove redundant wls and iterative fit methods
- Remove outlier2, recursive, reweighted because redundant
- Fit-combination registry
- *(fitting)* Consodidate odr and single mcmc
- *(fitting)* Remove redundant functions
- Plot_qc_mean_vs_std
- Clean uo bayes
- Decouple error modeling and orchestrator, fix pipeline tests

### 📚 Documentation

- Fix prtecan tutorial
- Add back ReadTheDocs
- Try fix RtD
- Add pdf and epub to RtD
- Try not using requirements.txt
- Update readme to cruft template
- Improve documentation for core fitting models
- Devel
- Fix make docs warnings and errors
- Add expand prtecan docstrings
- *(todo)* Record L2/L4 fit-method and MCMC comparison conclusions
- *(todo)* Update fit-method tables with L1/L3 results (all 4 plates)
- *(todo)* Add L1 MCMC results; buffer well contamination findings; correct xrw assessment
- Further adjust tutorial after Arviz 1.x

### 🎨 Styling

- Consistent test dependency requirements

### 🧪 Testing

- For fitting
- Few prtecan edge cases" (#1109)
- Remove duplicate prtecan test classes

### 🦾 Build

- *(deps)* Bump pymc from <=5.18.2 to 6.0.0
- *(deps)* Bump codecov/codecov-action from 5.0.7 to v5.5.1
- *(deps)* Bump ruff from <=0.8.1 to <=0.11.10
- *(deps)* Bump coverage[toml] from <=7.6.8 to <=7.8.1
- *(deps)* Bump commitizen from <=4.0.0 to <=4.8.1
- *(deps)* Bump numpy from <=2.1.3 to <=2.2.3
- *(pre-commit)* Update hooks
- *(deps)* Bump hatch from 1.13.0 to 1.14.1
- *(deps)* Bump matplotlib from <=3.9.3 to 3.10.9
- *(deps)* Update pydata-sphinx-theme requirement
- Update ruff codes in pyproject
- *(deps)* Bump mypy from <=1.13.0 to <=1.15.0
- *(deps)* Update types-setuptools
- *(deps)* Bump click from <=8.1.7 to 8.3.1
- *(deps)* Bump nbsphinx from <=0.9.5 to <=0.9.7
- *(deps)* Update sphinx-autodoc-typehints
- *(deps)* Bump scipy from <=1.14.1 to 1.17.1
- *(deps)* Bump pygments from <=2.18.0 to <=2.19.1
- *(deps)* Bump pre-commit from <=4.0.1 to <=4.2.0
- *(deps)* Bump pip from 24.3.1 to 25.1.1
- Drop ruff-lsp
- Remove isort from toml
- Add uv to hatch
- Lint with npm prettier
- *(deps)* Bump sphinx from <=8.1.3 to <=8.2.3
- *(deps)* Bump pytest from <=8.3.4 to <=8.3.5
- *(deps)* Bump arviz from <=0.20.0 to 0.23.4
- *(deps)* Bump pandas-stubs from <=2.2.3.241126 to <=2.2.3.250308
- *(deps)* Bump lmfit from <=1.3.2 to 1.3.4
- Add uv.lock
- Fix python version for default hatch env
- Adopt .venv and auto update uv.lock
- *(deps)* Bump actions/setup-python from 4 to v6
- Update renovate lint and release (#936)
- *(deps)* Bump python Docker tag to v3.13 (#940)
- *(deps)* Bump sympy from 1.13.3 to 1.14.0
- *(deps)* Bump pandas from 2.2.3 to 3.0.3
- *(deps)* Bump xlrd from 2.0.1 to 2.0.2
- Drop py3.10
- *(deps)* Bump actions/download-artifact from v4 to v7
- *(deps)* Bump actions/checkout from v4 to v6
- *(deps)* Bump actions/upload-pages-artifact from v3 to v4
- *(deps)* Bump git-cliff from 2.10.0 to 2.10.1
- *(deps)* Bump coverage from 7.10.6 to 7.10.7
- Add cruft
- Cruft update
- Drop Python 3.11
- *(deps)* Bump astral-sh/setup-uv from v6 to v7
- *(deps)* Bump peter-evans/create-pull-request from v7 to v8
- *(deps)* Bump actions/cache from v4 to v5
- *(deps)* Bump python Docker tag to v3.14 (#1121)
- Manual cruft upgrade
- Manual cruft update
- *(deps)* Bump tqdm from 4.67.1 to 4.67.3
- Manual cruft update to autoapi docs

### 🐙 CI/CD

- Add back pre-commit.ci to autofix uv lock with yanked pkgs
- *(fix)* Pre-commit.ci autofix labl
- Drop hatch; improve release
- *(fix)* Cruft-update
- Add `uv lock --upgrade` into renovate
- Cruft manages workflows and docs/dev/lint/test deps
- Test temporary downgrade in cookiecutter
- Fix cruft-update
- Fix cruft-update uv lock error
- Manual update typos in pre-commit-config
- Skip slow real-data benchmark in default CI
- Cruft manual update

## v0.12.0 (2024-12-03)

### Feat

- **tecan**: wip for estimation of x_true L1…L4
- **tecan**: x_errc[0] is the less uncertain x_true
- **tecan**: mcmc scheme improvements
- **tecan**: improve multi mcmc scheme
- **tecan**: Add fit_binding_pymc_many_scheme and mcmc start from odr result
- **tecan**: Add discard logic to PlateScheme
- **tecan**: Scale n_sd to median sK from glob fit
- **tecan**: Recursive ODR fit with outliers removal
- **tecan**: Add results[4] for pymc fit of ds without outliers
- **tecan**: Add pymc multi-dataset fit
- **tecan**: Add pymc fit; glob now reports K as first param
- **tecan**: Add emcee fit
- **tecan**: ODR fit in lb3 masking outliers
- **tecan**: Add bg_mth meansd with a single y_err estimate
- **tecan**: Add x_err to DataArray and dataset to FitResult
- **tecan**: Switch to list.pH.csv with x_err
- **tecan**: Use x_err to fit buffer
- **tecan**: Add x_err to Titration fromlistfile
- **tecan**: Add mask support for DataArray in addition to ~isnan

### Fix

- **tecan**: bg_adj only negative not buffer titrations
- **docs**: avoid print_fitting
- commitizen pre-push
- **tecan**: pymc deps in pyproject.toml
- **tecan**: mean of empty bg_err[i]
- **tecan**: ODR fit; da.x_err yerr always ones

### Test

- **tecan**: Adopt new format with x_err for list.{pH,cl}.csv
- **tecan**: Omit types.py

### Build

- **pre-commit**: update hooks (#787)
- **deps**: update matplotlib requirement from <=3.9.2 to <=3.9.3 (#786)
- **deps**: update pytest requirement from <=8.3.3 to <=8.3.4 (#785)
- **deps**: update ruff requirement from <=0.8.0 to <=0.8.1 (#784)
- **deps**: update pandas-stubs requirement (#783)
- **deps**: update types-setuptools requirement (#782)
- **deps**: update commitizen requirement from <=3.31.0 to <=4.0.0 (#781)
- **pre-commit**: update hooks (#780)
- **deps**: update corner requirement from <=2.2.2 to <=2.2.3 (#779)
- **deps**: update coverage[toml] requirement from <=7.6.7 to <=7.6.8 (#778)
- **deps**: update tqdm requirement from <=4.67.0 to <=4.67.1 (#777)
- **deps**: update ruff requirement from <=0.7.4 to <=0.8.0 (#776)
- **deps**: bump codecov/codecov-action from 5.0.4 to 5.0.7 (#775)
- **deps**: bump codecov/codecov-action from 5.0.2 to 5.0.4 (#774)
- **deps**: update types-setuptools requirement (#773)
- **deps**: update types-setuptools requirement (#772)
- **deps**: update pymc requirement from <=5.18.1 to <=5.18.2 (#771)
- **pre-commit**: update hooks (#770)
- **deps**: update coverage[toml] requirement from <=7.6.5 to <=7.6.7 (#767)
- **deps**: update ruff requirement from <=0.7.3 to <=0.7.4 (#769)
- **deps**: update types-setuptools requirement (#768)
- **deps**: update commitizen requirement from <=3.30.1 to <=3.31.0 (#766)
- **deps**: bump codecov/codecov-action from 5.0.0 to 5.0.2 (#765)
- **deps**: bump codecov/codecov-action from 4.6.0 to 5.0.0 (#764)
- **deps**: update coverage[toml] requirement from <=7.6.4 to <=7.6.5 (#763)
- **deps**: update types-setuptools requirement (#762)
- **deps**: update pymc requirement from <=5.18.0 to <=5.18.1 (#761)
- **deps**: update types-setuptools requirement (#760)
- **pre-commit**: update hooks (#759)
- **deps**: update ruff requirement from <=0.7.2 to <=0.7.3 (#758)
- **deps**: update commitizen requirement from <=3.30.0 to <=3.30.1 (#757)
- **deps**: update tqdm requirement from <=4.66.6 to <=4.67.0 (#756)
- **deps**: update types-setuptools requirement (#755)
- **deps**: update types-setuptools requirement (#754)
- **deps**: update pymc requirement from <=5.17.0 to <=5.18.0 (#753)
- **pre-commit**: update hooks (#752)
- **deps**: update numpy requirement from <=2.1.2 to <=2.1.3 (#751)
- **deps**: update ruff requirement from <=0.7.1 to <=0.7.2 (#750)
- **deps**: update tqdm requirement from <=4.66.5 to <=4.66.6 (#749)
- **pre-commit**: update hooks (#748)
- **deps**: bump pip from 24.2 to 24.3.1 in /.github/workflows (#747)
- **deps**: update types-setuptools requirement (#746)
- **deps**: update ruff requirement from <=0.7.0 to <=0.7.1 (#745)
- **deps**: update commitizen requirement from <=3.29.1 to <=3.30.0 (#744)
- **deps**: update autodocsumm requirement from <=0.2.13 to <=0.2.14 (#743)
- **deps**: update mypy requirement from <=1.12.1 to <=1.13.0 (#742)
- **deps**: update pydata-sphinx-theme requirement (#741)
- **pre-commit**: update hooks (#740)
- **deps**: update mypy requirement from <=1.12.0 to <=1.12.1 (#738)
- **deps**: update types-setuptools requirement (#739)
- **deps**: update coverage[toml] requirement from <=7.6.3 to <=7.6.4 (#737)
- **deps**: update types-setuptools requirement (#736)
- **deps**: update ruff requirement from <=0.6.9 to <=0.7.0 (#735)
- **deps**: update mypy requirement from <=1.11.2 to <=1.12.0 (#734)
- **deps**: bump hatch from 1.12.0 to 1.13.0 in /.github/workflows (#733)
- **deps**: update sphinx requirement from <=8.1.0 to <=8.1.3 (#732)
- **deps**: update coverage[toml] requirement from <=7.6.2 to <=7.6.3 (#730)
- **deps**: update types-setuptools requirement (#731)
- **deps**: update sphinx requirement from <=8.0.2 to <=8.1.0 (#729)
- **deps**: update coverage[toml] requirement from <=7.6.1 to <=7.6.2 (#728)
- **deps**: update pandas-stubs requirement (#727)
- **deps**: update pre-commit requirement from <=4.0.0 to <=4.0.1 (#726)
- **deps**: update sphinx-autodoc-typehints requirement (#725)
- **deps**: update pandas requirement from <=2.2.2 to <=2.2.3 (#724)
- **deps**: bump pascalgn/automerge-action from 0.16.3 to 0.16.4 (#715)
- **deps**: update pre-commit requirement from <=3.8.0 to <=4.0.0 (#723)
- **deps**: update pymc requirement from <=5.16.2 to <=5.17.0 (#720)
- **deps**: update numpy requirement from <=2.1.1 to <=2.1.2 (#722)
- **deps**: update ruff requirement from <=0.6.4 to <=0.6.9 (#721)
- **deps**: update types-setuptools requirement from <=74.1.0.20240907 to <=75.1.0.20240917 (#708)
- **deps**: bump codecov/codecov-action from 4.5.0 to 4.6.0 (#719)
- **deps**: update arviz requirement from <=0.19.0 to <=0.20.0 (#718)
- **deps**: update commitizen requirement from <=3.29.0 to <=3.29.1 (#716)
- **deps**: update pandas requirement from <=2.2.2 to <=2.2.3 (#713)
- **deps**: update sphinx-autodoc-typehints requirement from <=2.4.0 to <=2.4.4 (#711)
- **deps**: update sympy requirement from <=1.13.2 to <=1.13.3 (#710)
- **pre-commit**: update hooks (#707)
- **deps**: update pytest requirement from <=8.3.2 to <=8.3.3 (#704)
- **deps**: update pandas-stubs requirement (#703)
- **pre-commit**: update hooks (#702)
- **deps**: update types-setuptools requirement (#701)
- **deps**: update sphinx-autodoc-typehints requirement (#700)
- **deps**: update ruff requirement from <=0.6.3 to <=0.6.4 (#699)
- **deps**: update types-setuptools requirement (#698)
- **deps**: update numpy requirement from <=2.1.0 to <=2.1.1 (#697)
- **pre-commit**: update hooks (#696)
- **deps**: update types-setuptools requirement (#695)
- **deps**: update types-setuptools requirement (#694)
- **deps**: update sphinx-autodoc-typehints requirement (#693)
- **deps**: update ruff requirement from <=0.6.2 to <=0.6.3 (#692)
- **pre-commit**: update hooks (#690)
- **deps**: update mypy requirement from <=1.11.1 to <=1.11.2 (#689)
- **deps**: update ruff requirement from <=0.6.1 to <=0.6.2 (#688)
- Drop Read the Docs
- Switch from codespell to typos

### Refactor

- **tecan**: mcmc option
- **tecan**: Only DataArray(x,y,xe,ye) initialize Dataset
- **tecan**: Remove ebar plot and sel option
- **tecan**: Remove all well pdf plot

### chore

- **tecan**: Improve fit_binding_mcmc_many
- **tecan**: Increase ODR recursive tolerance

## v0.11.0 (2024-08-22)

### Feat

- **tecan**: Buffer plot display fit result
- **tecan**: Adjust negative value also when --bg is None
- **tecan**: Alternative weight when buffer is empty
- **tecan**: Validate cli options
- **tecan**: Enrich and clean export_dat_fit
- **tecan**: Optional buffer adjustment to avoid negative values
- **tecan**: Add fit fit_err to properties buffers(\_norm)
- **tecan**: Add `fit_buffer`
- **tecan**: Add plot_temperature
- **tecan**: New buffer plot
- **tecan**: Add buffers{,\_norm} dfs to titan
- **tecan**: Add ODR fit
- **tecan**: buffer subtraction until non negative
- **tecan**: Adjust Lbg bg_subtract to avoid negative values

### Fix

- **tecan**: export pdf to use last lbg
- **tecan**: plot_temperature
- **tecan**: Dataset creation
- **tecan**: lbg subtraction tolerance threshold
- **tecan**: when only one lbg can be built

### Docs

- **tecan**: Correct tecan tutorial

### Test

- **tecan**: Fix cli testing tecan_cl

### Build

- **deps**: update types-setuptools requirement (#687)
- **deps**: update types-setuptools requirement (#686)
- **deps**: update xdoctest requirement from <=1.1.6 to <=1.2.0 (#685)
- **deps**: update scipy requirement from <=1.14.0 to <=1.14.1 (#684)
- **pre-commit**: update hooks (#683)
- **deps**: update numpy requirement from <=2.0.1 to <=2.1.0 (#680)
- **deps**: update ruff requirement from <=0.6.0 to <=0.6.1 (#682)
- **deps**: update types-setuptools requirement (#681)
- **deps**: update ruff requirement from <=0.5.7 to <=0.6.0 (#678)
- **deps**: update nbsphinx requirement from <=0.9.4 to <=0.9.5 (#677)
- **deps**: update matplotlib requirement from <=3.9.1.post1 to <=3.9.2 (#676)
- **deps**: update types-setuptools requirement (#675)
- **pre-commit**: update hooks (#674)
- **deps**: update sympy requirement from <=1.13.1 to <=1.13.2 (#673)
- **deps**: update commitizen requirement from <=3.28.0 to <=3.29.0 (#672)
- **deps**: update ruff requirement from <=0.5.6 to <=0.5.7 (#671)
- **deps**: update pandas-stubs requirement (#670)
- **deps**: update matplotlib requirement from <=3.9.1 to <=3.9.1.post1 (#669)
- Re-enable windows pytests
- **tecan**: Try restore xdoctest with windows
- **deps**: update pandas-stubs requirement from <=2.2.2.240603 to <=2.2.2.240805 (#666)
- **deps**: update autodocsumm requirement from <=0.2.12 to <=0.2.13 (#668)
- **deps**: update types-setuptools requirement (#667)
- **pre-commit**: update hooks (#665)
- **deps**: update coverage[toml] requirement from <=7.6.0 to <=7.6.1 (#664)
- **deps**: update tqdm requirement from <=4.66.4 to <=4.66.5 (#663)
- **deps**: update ruff requirement from <=0.5.5 to <=0.5.6 (#662)
- **deps**: update xdoctest requirement from <=1.1.5 to <=1.1.6 (#661)
- **deps**: update mypy requirement from <=1.11.0 to <=1.11.1 (#660)
- **deps**: update sphinx requirement from <=7.4.7 to <=8.0.2 (#659)
- **pre-commit**: update hooks (#658)
- **deps**: bump pip from 24.1.2 to 24.2 in /.github/workflows (#657)
- **deps**: update pre-commit requirement from <=3.7.1 to <=3.8.0 (#656)
- **deps**: update types-setuptools requirement (#655)
- **deps**: update pytest requirement from <=8.3.1 to <=8.3.2 (#654)
- **deps**: update ruff requirement from <=0.5.4 to <=0.5.5 (#653)
- **deps**: update arviz requirement from <=0.18.0 to <=0.19.0
- **deps**: update types-setuptools requirement (#652)
- **deps**: update types-setuptools requirement (#651)
- **pre-commit**: update hooks (#650)
- **deps**: update ruff requirement from <=0.5.3 to <=0.5.4 (#649)
- **deps**: update lmfit requirement from <=1.3.1 to <=1.3.2 (#648)
- **deps**: update types-setuptools requirement (#647)
- **deps**: update sympy requirement from <=1.13.0 to <=1.13.1 (#646)
- **deps**: update pytest requirement from <=8.2.2 to <=8.3.1 (#645)
- **deps**: update mypy requirement from <=1.10.1 to <=1.11.0 (#644)
- **deps**: update numpy requirement from <=2.0.0 to <=2.0.1 (#643)
- **deps**: update sphinx requirement from <=7.4.6 to <=7.4.7 (#642)
- **deps**: update ruff requirement from <=0.5.2 to <=0.5.3 (#640)
- **deps**: update sphinx requirement from <=7.4.5 to <=7.4.6 (#639)
- **deps**: update commitizen requirement from <=3.27.0 to <=3.28.0 (#638)
- **deps**: update sphinx-autodoc-typehints requirement (#637)
- **deps**: update sphinx requirement from <=7.4.4 to <=7.4.5 (#636)

### Refactor

- **tecan**: plot_k; fix plot_ebar
- **tecan**: cli options grouped into TecanConfig BREAKING CHANGE
- **tecan**: Export data and fit using all params combinations
- **tecan**: Add TitrationPlotter
- **tecan**: New Buffer dataclass extracted from Titration
- **tecan**: Merge export and fit simplifies cli
- **tecan**: Adopt logging
- **tecan**: Cleanup fitdata and data_nrm
- **tecan**: tit extends tfg; new params is TitrationConfig
- **tecan**: Composition Over Inheritance; Merge Titration(Analysis)
- **tecan**: Drop FitKwargs with ini:fin and weight
- **tecan**: Separate glob fitting from label weights assignment
- Dataset

### chore

- **tecan**: buffer adjust msg

## v0.10.9 (2024-07-16)

### Build

- **deps**: update sphinx requirement from <=7.3.7 to <=7.4.4 (#635)
- **pre-commit**: update hooks (#634)
- **deps**: update ruff requirement from <=0.5.1 to <=0.5.2 (#633)
- **deps**: update coverage[toml] requirement from <=7.5.4 to <=7.6.0 (#632)
- **deps**: update types-setuptools requirement (#631)
- **deps**: update sympy requirement from <=1.12.1 to <=1.13.0 (#630)
- **pre-commit**: update hooks (#629)
- **deps**: update ruff requirement from <=0.5.0 to <=0.5.1 (#628)
- **deps**: bump pip from 24.1.1 to 24.1.2 in /.github/workflows (#627)
- **deps**: update matplotlib requirement from <=3.9.0 to <=3.9.1 (#626)
- **deps**: update types-setuptools requirement (#625)
- **pre-commit**: update hooks (#624)
- **deps**: update openpyxl requirement from <=3.1.4 to <=3.1.5 (#623)
- Add pydocstringformatter lint to pre-commit
- **deps**: update ruff requirement from <=0.4.10 to <=0.5.0 (#622)
- **deps**: bump pip from 24.1 to 24.1.1 in /.github/workflows (#621)
- **deps**: update pydata-sphinx-theme requirement (#620)

### Refactor

- Drop pkg_resources in favor of importlib.metadata
- lint SLF
- After pylint
- lint PGH and enforce mypy type ignore code
- RET lint
- import only for type checking
- npy lint et al.

## v0.10.8 (2024-06-25)

### Fix

- hatch bump script
- missing int conversion `svd fit with NaN value`
- svd fit with NaN value
- numpy plugin for mypy

### Build

- **pre-commit**: update hooks (#617)
- **deps**: update mypy requirement from <=1.10.0 to <=1.10.1 (#619)
- **deps**: update scipy requirement from <=1.13.1 to <=1.14.0 (#618)
- **deps**: update sphinx-autodoc-typehints requirement (#616)
- **deps**: update coverage[toml] requirement from <=7.5.3 to <=7.5.4 (#615)
- **deps**: bump pip from 24.0 to 24.1 in /.github/workflows (#614)
- **deps**: update ruff requirement from <=0.4.9 to <=0.4.10 (#613)
- **deps**: update sphinx-autodoc-typehints requirement (#612)
- **pre-commit**: update hooks (#611)
- **deps**: update ruff requirement from <=0.4.8 to <=0.4.9 (#610)
- **deps**: update numpy requirement from <=1.26.4 to <=2.0.0 (#609)
- **deps**: bump codecov/codecov-action from 4.4.1 to 4.5.0 (#608)
- **deps**: update openpyxl requirement from <=3.1.3 to <=3.1.4 (#607)
- **pre-commit**: update hooks (#606)
- **deps**: update xdoctest requirement from <=1.1.4 to <=1.1.5 (#605)
- **deps**: update ruff requirement from <=0.4.7 to <=0.4.8 (#604)
- **deps**: update pytest requirement from <=8.2.1 to <=8.2.2 (#603)
- **deps**: update sphinx-autodoc-typehints requirement (#602)
- **deps**: update pandas-stubs requirement (#601)
- **pre-commit**: update hooks (#600)
- **deps**: update xdoctest requirement from <=1.1.3 to <=1.1.4 (#599)
- **deps**: update ruff requirement from <=0.4.6 to <=0.4.7 (#598)
- **deps**: update openpyxl requirement from <=3.1.2 to <=3.1.3 (#597)
- **deps**: update sympy requirement from <=1.12 to <=1.12.1 (#596)
- **deps**: bump hatch from 1.11.1 to 1.12.0 in /.github/workflows (#595)
- **deps**: update pydata-sphinx-theme requirement (#594)
- **deps**: update ruff requirement from <=0.4.5 to <=0.4.6 (#593)
- **deps**: update coverage[toml] requirement from <=7.5.2 to <=7.5.3 (#592)
- **pre-commit**: update hooks (#591)
- **deps**: update coverage[toml] requirement from <=7.5.1 to <=7.5.2 (#590)
- **deps**: bump hatch from 1.11.0 to 1.11.1 in /.github/workflows (#589)
- **deps**: update sphinxcontrib-plantuml requirement (#588)
- **deps**: update ruff requirement from <=0.4.4 to <=0.4.5 (#587)
- **deps**: update scipy requirement from <=1.13.0 to <=1.13.1 (#586)
- **pre-commit**: update hooks (#583)
- update pytest requirement from <=8.2.0 to <=8.2.1 (#582)
- update commitizen requirement from <=3.25.0 to <=3.26.0 (#581)
- update matplotlib requirement from <=3.8.4 to <=3.9.0 (#580)
- update sphinx-click requirement from <=5.2.2 to <=6.0.0 (#579)
- bump codecov/codecov-action from 4.3.1 to 4.4.0 (#578)
- bump hatch from 1.10.0 to 1.11.0 in /.github/workflows (#577)
- update pandas-stubs requirement (#576)
- update sphinx-click requirement from <=5.1.0 to <=5.2.2 (#575)
- **pre-commit**: update hooks (#574)
- update pre-commit requirement from <=3.7.0 to <=3.7.1 (#573)
- update ruff requirement from <=0.4.3 to <=0.4.4 (#572)
- update nbsphinx requirement from <=0.9.3 to <=0.9.4 (#571)
- **pre-commit**: update hooks (#570)
- update pygments requirement from <=2.17.2 to <=2.18.0 (#569)
- update ruff requirement from <=0.4.2 to <=0.4.3 (#568)
- update coverage[toml] requirement from <=7.5.0 to <=7.5.1 (#567)
- bump hatch from 1.9.7 to 1.10.0 in /.github/workflows (#566)
- update tqdm requirement from <=4.66.2 to <=4.66.4 (#565)
- bump codecov/codecov-action from 4.3.0 to 4.3.1 (#564)
- update commitizen requirement from <=3.24.0 to <=3.25.0 (#563)
- **pre-commit**: update hooks (#562)
- update pytest requirement from <=8.1.1 to <=8.2.0 (#561)
- update ruff requirement from <=0.4.1 to <=0.4.2 (#560)
- bump hatch from 1.9.4 to 1.9.7 in /.github/workflows (#559)
- update mypy requirement from <=1.9.0 to <=1.10.0 (#558)
- update coverage[toml] requirement from <=7.4.4 to <=7.5.0 (#557)
- update emcee requirement from <=3.1.5 to <=3.1.6 (#555)
- update ruff requirement from <=0.4.0 to <=0.4.1 (#554)
- update lmfit requirement from <=1.3.0 to <=1.3.1 (#553)
- update sphinx requirement from <=7.3.6 to <=7.3.7 (#552)
- update commitizen requirement from <=3.22.0 to <=3.24.0 (#551)
- update ruff requirement from <=0.3.7 to <=0.4.0 (#550)
- update sphinx-autodoc-typehints requirement (#549)
- update sphinx requirement from <=7.3.4 to <=7.3.6 (#548)
- update sphinx requirement from <=7.2.6 to <=7.3.4 (#547)
- update emcee requirement from <=3.1.4 to <=3.1.5 (#546)
- bump codecov/codecov-action from 4.2.0 to 4.3.0 (#539)
- **fix**: prettier in pre-commit

### CI/CD

- Merge docs into ci.yml

### chore

- Modify pre-commit update message
- update pre-commit hooks (#556)
- **build**: Adjust pre-commit config

## v0.10.7 (2024-04-16)

### Fix

- **ci**: Use token to upload to TestPyPI
- The spectra glob emcee progress to False

### Docs

- Correct tutorials using pymc with cov_matrix
- Fix prenspire tutorial
- Fix prtecan tutorial
- Fix LMfit tutorial
- Fix LMfit tutorial

### Build

- update ruff requirement from <=0.3.6 to <=0.3.7 (#544)
- update commitizen requirement from <=3.21.3 to <=3.22.0 (#543)
- update ruff requirement from <=0.3.5 to <=0.3.6 (#542)
- update pandas requirement from <=2.2.1 to <=2.2.2 (#541)
- update sphinx-autodoc-typehints requirement from <=2.0.0 to <=2.0.1 (#540)
- **docs**: Update to the official upload-artifact action
- **style**: Fix few ruff linting errors
- Drop python 3.9; add 3.12
- update scipy requirement from <=1.12.0 to <=1.13.0
- update arviz requirement from <=0.17.1 to <=0.18.0 (#537)
- update lmfit requirement from <=1.2.2 to <=1.3.0 (#536)
- update matplotlib requirement from <=3.8.3 to <=3.8.4 (#535)
- bump codecov/codecov-action from 4.1.1 to 4.2.0 (#534)
- update ruff requirement from <=0.3.4 to <=0.3.5 (#532)
- update commitizen requirement from <=3.20.0 to <=3.21.3 (#530)
- bump actions/configure-pages from 4 to 5 (#529)

### Refactor

- **build**: Adopt pydoclint and drop darglint
- **build**: From black to ruff format; tutorials

### chore

- update pre-commit hooks (#545)
- update pre-commit hooks (#538)
- update pre-commit hooks (#531)

## v0.10.6 (2024-03-28)

### Fix

- **ci**: Add codecov token
- commitizen version v3.13.0 from 3.12.0
- avoid warnings from some pytest

### Docs

- Adopt github-pages-deploy-action

### Build

- bump codecov/codecov-action from 4.1.0 to 4.1.1 (#528)
- update pre-commit requirement from <=3.6.2 to <=3.7.0 (#526)
- update ruff requirement from <=0.3.3 to <=0.3.4 (#525)
- update commitizen requirement from <=3.18.4 to <=3.20.0 (#524)
- update ruff requirement from <=0.3.2 to <=0.3.3 (#522)
- update pandas-stubs requirement (#521)
- update coverage[toml] requirement from <=7.4.3 to <=7.4.4 (#520)
- update commitizen requirement from <=3.18.3 to <=3.18.4 (#519)
- update arviz requirement from <=0.17.0 to <=0.17.1 (#518)
- bump hatch from 1.9.3 to 1.9.4 in /.github/workflows (#516)
- update commitizen requirement from <=3.18.0 to <=3.18.3 (#515)
- update mypy requirement from <=1.8.0 to <=1.9.0 (#514)
- update pytest requirement from <=8.1.0 to <=8.1.1 (#513)
- update ruff requirement from <=0.3.1 to <=0.3.2 (#512)
- update sphinxcontrib-plantuml requirement from <=0.28 to <=0.29 (#511)
- update commitizen requirement from <=3.17.0 to <=3.18.0 (#510)
- update ruff requirement from <=0.3.0 to <=0.3.1 (#509)
- update commitizen requirement from <=3.16.0 to <=3.17.0 (#508)
- update pytest requirement from <=8.0.2 to <=8.1.0 (#507)
- update ruff requirement from <=0.2.2 to <=0.3.0 (#506)
- bump codecov/codecov-action from 4.0.2 to 4.1.0 (#505)
- update commitizen requirement from <=3.15.0 to <=3.16.0 (#504)
- bump codecov/codecov-action from 4.0.1 to 4.0.2 (#503)
- update pytest requirement from <=8.0.1 to <=8.0.2 (#502)
- update pandas requirement from <=2.2.0 to <=2.2.1 (#501)
- update coverage[toml] requirement from <=7.4.2 to <=7.4.3 (#500)
- update sphinxcontrib-plantuml requirement from <=0.27 to <=0.28 (#499)
- update coverage[toml] requirement from <=7.4.1 to <=7.4.2 (#498)
- update ruff requirement from <=0.2.1 to <=0.2.2 (#496)
- update pytest requirement from <=8.0.0 to <=8.0.1 (#495)
- update pre-commit requirement from <=3.6.1 to <=3.6.2 (#494)
- update commitizen requirement from <=3.14.1 to <=3.15.0 (#493)
- update pandas-stubs requirement (#492)
- update matplotlib requirement from <=3.8.2 to <=3.8.3 (#491)
- update tqdm requirement from <=4.66.1 to <=4.66.2 (#489)
- update pre-commit requirement from <=3.6.0 to <=3.6.1 (#488)
- update sphinx-autodoc-typehints requirement (#487)
- update ruff requirement from <=0.2.0 to <=0.2.1 (#486)
- update numpy requirement from <=1.26.3 to <=1.26.4 (#485)
- bump pip from 23.3.2 to 24.0 in /.github/workflows (#484)
- update commitizen requirement from <=3.14.0 to <=3.14.1 (#483)
- bump codecov/codecov-action from 3.1.6 to 4.0.1 (#482)
- update commitizen requirement from <=3.13.0 to <=3.14.0 (#480)
- update ruff requirement from <=0.1.15 to <=0.2.0 (#481)
- bump codecov/codecov-action from 3.1.5 to 3.1.6 (#478)
- update xdoctest requirement from <=1.1.2 to <=1.1.3 (#477)
- update ruff requirement from <=0.1.14 to <=0.1.15 (#476)
- update pytest requirement from <=7.4.4 to <=8.0.0 (#475)
- update coverage[toml] requirement from <=7.4.0 to <=7.4.1 (#474)
- update sphinx-autodoc-typehints requirement (#473)
- bump codecov/codecov-action from 3.1.4 to 3.1.5 (#472)
- update seaborn requirement from <=0.13.1 to <=0.13.2 (#471)
- bump hatch from 1.9.2 to 1.9.3 in /.github/workflows (#470)
- bump hatch from 1.9.1 to 1.9.2 in /.github/workflows (#469)
- update pandas requirement from <=2.1.4 to <=2.2.0 (#467)
- update ruff requirement from <=0.1.13 to <=0.1.14 (#468)
- update scipy requirement from <=1.11.4 to <=1.12.0 (#466)
- update pydata-sphinx-theme requirement from <=0.15.1 to <=0.15.2 (#465)
- update ruff requirement from <=0.1.12 to <=0.1.13 (#464)
- update ruff requirement from <=0.1.11 to <=0.1.12 (#463)
- update autodocsumm requirement from <=0.2.11 to <=0.2.12 (#462)
- update pydata-sphinx-theme requirement from <=0.14.4 to <=0.15.1 (#461)
- update numpy requirement from <=1.26.2 to <=1.26.3 (#460)
- update ruff requirement from <=0.1.9 to <=0.1.11 (#459)
- update seaborn requirement from <=0.13.0 to <=0.13.1 (#458)
- update pytest requirement from <=7.4.3 to <=7.4.4 (#457)
- update arviz requirement from <=0.16.1 to <=0.17.0 (#456)
- update coverage[toml] requirement from <=7.3.4 to <=7.4.0 (#455)
- update pandas-stubs requirement (#454)
- bump hatch from 1.9.0 to 1.9.1 in /.github/workflows (#453)
- update ruff requirement from <=0.1.8 to <=0.1.9 (#452)
- update mypy requirement from <=1.7.1 to <=1.8.0 (#451)
- update coverage[toml] requirement from <=7.3.3 to <=7.3.4 (#450)
- bump hatch from 1.8.1 to 1.9.0 in /.github/workflows (#446)
- update pandas-stubs requirement (#445)
- bump pip from 23.3.1 to 23.3.2 in /.github/workflows (#444)
- bump actions/download-artifact from 3 to 4 (#443)
- update coverage[toml] requirement from <=7.3.2 to <=7.3.3 (#442)
- bump hatch from 1.8.0 to 1.8.1 in /.github/workflows (#441)
- update ruff requirement from <=0.1.7 to <=0.1.8 (#440)
- bump hatch from 1.7.0 to 1.8.0 in /.github/workflows (#439)
- update pandas requirement from <=2.1.3 to <=2.1.4 (#438)
- update pre-commit requirement from <=3.5.0 to <=3.6.0 (#437)
- bump actions/setup-python from 4 to 5 (#436)
- bump actions/deploy-pages from 2 to 3 (#435)
- bump actions/configure-pages from 2 to 4 (#434)
- update ruff requirement from <=0.1.6 to <=0.1.7 (#433)
- update mypy requirement from <=1.7 to <=1.7.1 (#432)
- update commitizen requirement from <3.12.1 to <3.13.1
- bump pydata-sphinx-theme from 0.14.3 to 0.14.4 (#429)
- update pygments requirement from <2.17.2 to <2.17.3 (#428)
- bump sphinx-click from 5.0.1 to 5.1.0 (#427)
- update pygments requirement from <2.16.2 to <2.17.2 (#425)
- bump ruff from 0.1.5 to 0.1.6 (#424)
- update matplotlib requirement from <3.8.2 to <3.8.3 (#423)
- update scipy requirement from <1.11.4 to <1.11.5 (#422)
- update numpy requirement from <1.26.2 to <1.26.3 (#420)
- bump sphinx-autodoc-typehints from 1.25.0 to 1.25.2 (#419)
- update mypy requirement from <1.7 to <1.8 (#418)
- update pandas requirement from <2.1.3 to <2.1.4 (#417)
- bump sphinx-autodoc-typehints from 1.24.1 to 1.25.0 (#416)
- bump ruff from 0.1.4 to 0.1.5 (#415)
- bump ruff from 0.1.3 to 0.1.4 (#413)
- bump sphinx-autodoc-typehints from 1.24.0 to 1.24.1 (#412)
- update matplotlib requirement from <3.8.1 to <3.8.2 (#411)
- bump sphinxcontrib-plantuml from 0.26 to 0.27 (#410)
- bump pydata-sphinx-theme from 0.14.2 to 0.14.3 (#409)
- update pandas requirement from <2.1.2 to <2.1.3 (#407)
- bump ruff from 0.1.2 to 0.1.3 (#406)
- update xdoctest requirement from <1.1.2 to <1.1.3 (#405)
- bump pydata-sphinx-theme from 0.14.1 to 0.14.2 (#404)
- bump ruff from 0.1.1 to 0.1.2 (#403)
- update pytest requirement from <7.4.3 to <7.4.4 (#402)
- bump pip from 23.3 to 23.3.1 in /.github/workflows (#400)
- update commitizen requirement from <3.10.2 to <3.12.1 (#398)
- bump ruff from 0.1.0 to 0.1.1 (#399)
- bump ruff from 0.0.292 to 0.1.0 (#397)
- bump pip from 23.2.1 to 23.3 in /.github/workflows (#395)
- bump pre-commit from 3.4.0 to 3.5.0 (#394)
- update numpy requirement from <1.26.1 to <1.26.2 (#393)
- update commitizen requirement from <3.10.1 to <3.10.2 (#392)
- update mypy requirement from <1.6 to <1.7 (#391)
- update coverage[toml] requirement from <7.3.2 to <7.3.3 (#388)
- bump ruff from 0.0.291 to 0.0.292 (#387)
- update seaborn requirement from <0.12.3 to <0.13.1 (#386)
- bump pandas-stubs from 2.0.3.230814 to 2.1.1.230928 (#385)
- update scipy requirement from <1.11.3 to <1.11.4 (#384)
- bump ruff from 0.0.290 to 0.0.291 (#382)
- update commitizen requirement from <3.9.1 to <3.10.1 (#381)
- update pandas requirement from <2.1.1 to <2.1.2 (#380)
- bump pydata-sphinx-theme from 0.14.0 to 0.14.1 (#379)

### CI/CD

- Sync dependabot update time
- Docs from gh actions

### Refactor

- **build**: Run pre-commit autoupdate

### chore

- update pre-commit hooks (#527)
- update pre-commit hooks (#523)
- update pre-commit hooks (#517)
- update pre-commit hooks (#497)
- update pre-commit hooks (#490)
- update pre-commit hooks (#426)
- update pre-commit hooks (#421)
- update pre-commit hooks (#414)
- update pre-commit hooks (#408)
- update pre-commit hooks (#401)
- update pre-commit hooks (#396)
- update pre-commit hooks (#390)
- update pre-commit hooks (#389)
- update pre-commit hooks (#383)
- update pre-commit hooks (#378)

## v0.10.5 (2023-09-18)

### Docs

- Improve README.md

### Build

- update matplotlib requirement from <3.7.4 to <3.8.1
- update numpy requirement from <1.25.3 to <1.26.1 (#377)
- bump pydata-sphinx-theme from 0.13.3 to 0.14.0 (#376)
- update commitizen requirement from <3.8.3 to <3.9.1 (#374)
- bump ruff from 0.0.289 to 0.0.290 (#373)
- bump sphinx from 7.2.5 to 7.2.6 (#372)
- bump ruff from 0.0.288 to 0.0.289 (#371)
- bump ruff from 0.0.287 to 0.0.288 (#369)
- update matplotlib requirement from <3.7.3 to <3.7.4 (#368)
- update commitizen requirement from <3.8.1 to <3.8.3 (#367)

### Refactor

- Fix type annotations of matplotlib-3.8.1

### chore

- update pre-commit hooks (#370)

## v0.10.4 (2023-09-08)

### Fix

- Remove insane `min=0` for S0

### Docs

- Fix readme usage instruction

### Test

- Fix test_fit_titration_glob missing a parametrized condition test

### Build

- update pytest requirement from <7.4.2 to <7.4.3 (#366)

## v0.10.3 (2023-09-07)

### Fix

- **note_to_csv**: Ensure unix EOL

### Docs

- Add usage instruction for `ppr enspire` and `note_to_csv`

### Test

- For note_to_csv

### Build

- update coverage[toml] requirement from <7.3.1 to <7.3.2 (#365)
- update commitizen requirement from <3.7.2 to <3.8.1 (#364)

## v0.10.2 (2023-09-05)

### Fix

- **docs**: click cli

### Build

- bump actions/checkout from 3 to 4 (#363)
- update commitizen requirement from <3.7.1 to <3.7.2 (#361)
- bump pre-commit from 3.3.3 to 3.4.0 (#360)
- bump ruff from 0.0.286 to 0.0.287 (#359)
- update pytest requirement from <7.4.1 to <7.4.2 (#358)
- update pandas requirement from <2.0.4 to <2.1.1 (#357)
- bump sphinx from 7.2.4 to 7.2.5 (#356)
- bump sphinx from 7.2.3 to 7.2.4 (#354)
- update commitizen requirement from <3.6.1 to <3.7.1 (#353)
- bump sphinxcontrib-plantuml from 0.25 to 0.26 (#352)
- bump nbsphinx from 0.9.2 to 0.9.3 (#351)
- bump ruff from 0.0.285 to 0.0.286 (#350)
- bump sphinx from 7.2.2 to 7.2.3 (#349)
- bump sphinx-click from 4.4.0 to 5.0.1 (#346)
- update click requirement from <8.1.7 to <8.1.8 (#347)
- bump ruff from 0.0.284 to 0.0.285 (#345)
- update scipy requirement from <1.11.2 to <1.11.3 (#344)
- bump sphinx from 7.1.2 to 7.2.2 (#343)

### chore

- update pre-commit hooks (#362)
- update pre-commit hooks (#355)
- update pre-commit hooks (#348)

## v0.10.1 (2023-08-16)

### Fix

- (#342)
- pd.Index generic (#341)
- Refactor to accommodate ruff update to 0.0.280

### Docs

- Add pdf to RtD
- Add all formats to RtD

### Build

- bump pandas-stubs from 2.0.2.230605 to 2.0.3.230814
- bump pandas-stubs from 2.0.2.230605 to 2.0.3.230814
- update coverage[toml] requirement from <7.2.8 to <7.3.1 (#340)
- update mypy requirement from <1.5 to <1.6 (#339)
- update tqdm requirement from <4.65.3 to <4.66.2 (#338)
- bump ruff from 0.0.283 to 0.0.284 (#337)
- update tqdm requirement from <4.65.1 to <4.65.3 (#335)
- bump ruff from 0.0.282 to 0.0.283 (#334)
- update pygments requirement from <2.15.2 to <2.16.2 (#332)
- prettier --prose-wrap=preserve
- bump sphinx from 7.1.1 to 7.1.2 (#331)
- bump ruff from 0.0.281 to 0.0.282 (#330)
- update commitizen requirement from <3.5.5 to <3.6.1 (#327)
- update numpy requirement from <1.25.2 to <1.25.3 (#328)
- bump ruff from 0.0.280 to 0.0.281 (#326)
- update commitizen requirement from <3.5.4 to <3.5.5 (#325)
- bump sphinx from 7.0.1 to 7.1.1 (#324)
- bump pip from 23.2 to 23.2.1 in /.github/workflows (#321)
- bump ruff from 0.0.278 to 0.0.280 (#320)
- bump sphinx-autodoc-typehints from 1.23.3 to 1.24.0 (#319)
- update click requirement from <8.1.6 to <8.1.7 (#318)

### chore

- update pre-commit hooks
- update pre-commit hooks
- update pre-commit hooks (#333)
- ruff 0.281 keys() refactor
- update pre-commit hooks
- update pre-commit hooks

## v0.10.0 (2023-07-19)

### Feat

- Add spec to `fit-titration` dropping fit_titration_old
- Add fit-titration glob dropping fit_titration_glob_old

### Docs

- Update ipynb

### Test

- Update coverage run

### Build

- update arviz requirement from <0.16.1 to <0.16.2 (#317)
- bump pre-commit from 3.0.1 to 3.3.3 (#315)
- Eliminate pip-deepfreeze
- Relocate 'docs' from 'envs.docs.scripts' to 'default.scripts'
- Relocate coverage into tests
- Relocate 'lint' from 'envs.lint.scripts' to 'default.scripts'
- bump pip from 23.1.2 to 23.2 in /.github/workflows (#314)
- update commitizen requirement from <3.5.3 to <3.5.4 (#313)
- Eliminate dependency on typeguard

### Refactor

- Simplify plot_emcee fix options in fit-titration glob
- Reorganize `fit-titration glob` test data files
- Add FitKwargs into TitrationAnalysis to streamline fit() method
- Remove type ignore in PlateScheme also add PlateScheme test

### chore

- update pre-commit hooks (#316)

## v0.9.1 (2023-07-15)

### Docs

- Fix zenodo badge to auto-update

### Refactor

- Remove silencer noqa for merge_md and norm metadata

## v0.9.0 (2023-07-15)

### Feat

- Change tecan and enspire as subcommands of `ppr`
- pr.tecan exports png for each well
- **prtecan**: new fit; sort results; add export_png
- New glob-emcee fitting; add note_to_csv

### Fix

- plots of critical cl fit
- tit_cl K>epsilon; refactor is_ph as Titration attribute
- fit_tecan in main cli

### Docs

- Update tutorials and (partially) UML
- Update zotero DOI
- Add click doc for note_to_csv

### Build

- update click requirement from <8.1.5 to <8.1.6 (#311)
- update lmfit requirement from <1.2.2 to <1.2.3 (#312)
- update arviz requirement from <0.15.2 to <0.16.1 (#310)
- bump ruff from 0.0.277 to 0.0.278 (#309)
- bump actions/upload-pages-artifact from 1 to 2 (#308)
- update numpy requirement from <1.25.1 to <1.25.2 (#306)
- update click requirement from <8.1.4 to <8.1.5 (#304)
- update matplotlib requirement from <3.7.2 to <3.7.3 (#303)
- bump ruff from 0.0.275 to 0.0.277 (#301)

### Refactor

- Rename TitrationAnalysis.results and .result_dfs
- Use `is_ph` instead of `kind`
- Removes confint
- **cli**: pr.tecan and pr.enspire
- Drop py3.8

### chore

- Remove redundant NaN filtering
- update pre-commit hooks (#307)
- update pre-commit hooks (#300)

## v0.8.1 (2023-07-03)

### Docs

- fix pointer to changelog in project.toml (#274)

### Build

- update pandas requirement from <2.0.3 to <2.0.4 (#297)
- update scipy requirement from <1.11.1 to <1.11.2 (#296)
- bump sphinx-autodoc-typehints from 1.23.2 to 1.23.3 (#294)
- update pytest requirement from <7.3.3 to <7.4.1 (#292)
- update commitizen requirement from <3.3.1 to <3.5.3 (#291)
- update scipy requirement from <1.10.2 to <1.11.1 (#293)
- bump ruff from 0.0.272 to 0.0.275 (#289)
- update mypy requirement from <1.4 to <1.5 (#286)
- update numpy requirement from <1.24.4 to <1.25.1 (#284)
- bump sphinx-autodoc-typehints from 1.23.0 to 1.23.2 (#283)
- update commitizen requirement from <3.2.3 to <3.3.1 (#281)
- update pytest requirement from <7.3.2 to <7.3.3 (#279)
- bump ruff from 0.0.270 to 0.0.272 (#278)
- bump pandas-stubs from 2.0.1.230501 to 2.0.2.230605 (#276)

### Refactor

- **docs**: Drop rpy; convert into LMfit.ipynb

### chore

- update pre-commit hooks (#295)
- update pre-commit hooks (#285)
- update pre-commit hooks (#280)
- update pre-commit hooks (#275)

## v0.8.0 (2023-06-05)

### Feat

- **prenspire**: build and fit single-and-global SVD-or-band titrations
- **clop**: fit_titration for old note
- **clop**: `fit titration global old` and `fit titration old` as cli command
- add \_\_version\_\_ for output into "Meas-{version}"

### Test

- **clop**: add test for new fit_titration cli

### Docs

- Add instruction to install auto completion

### Build

- remove pygrep-hook: python-check-blanket-noqa and python-no-eval
- update coverage[toml] requirement from <7.2.7 to <7.2.8 (#272)
- update pandas requirement from <2.0.2 to <2.0.3 (#271)
- bump nbsphinx from 0.9.1 to 0.9.2 (#269)
- bump ruff from 0.0.269 to 0.0.270 (#268)
- update coverage[toml] requirement from <7.2.6 to <7.2.7 (#267)
- update rpy2 requirement from <3.5.12 to <3.5.13 (#265)
- bump ruff from 0.0.267 to 0.0.269 (#264)

### Refactor

- **prenspire**: new Note (titration build) and fit_titration cmd; keep the old
  ExpNote for compatibility with old note files.
- **prenspire**: analyze_spectra_glob for SVD or multiple bands
- **prenspire**: SVD spectra expand (with helpers functions) on old
  `fit_titration` script

### chore

- update pre-commit hooks (#270)
- update pre-commit hooks (#266)

## v0.7.1 (2023-05-18)

### Fix

- **docs**: README links to pages

### Docs

- Enhance the alignment between the changelog and tags

### Build

- bump codecov/codecov-action from 3.1.3 to 3.1.4 (#262)

### Refactor

- **enspire**: Adopt dataclass with helper functions

### chore

- update pre-commit hooks (#261)

## v0.7.0 (2023-05-15)

### Feat

- **prtecan**: Typecheck PlateScheme and improve docs

### Test

- Refactor fixtures for prtecan

### Build

- bump ruff from 0.0.265 to 0.0.267 (#259)
- bump sphinx from 7.0.0 to 7.0.1 (#258)
- bump typeguard from 4.0.0rc6 to 4.0.0 (#257)

## v0.6.0 (2023-05-12)

### Feat

- **prenspire**: Read platemap othen than 96-well

### Build

- update commitizen requirement from <3.2.2 to <3.2.3 (#256)

## v0.5.4 (2023-05-11)

### Docs

- Reorganize readme sphinx etc.

### Build

- update mypy requirement from <1.3 to <1.4 (#253)
- update sympy requirement from <1.11.2 to <1.13.0 (#251)

## v0.5.3 (2023-05-09)

### Docs

- updated docs/README.md

## v0.5.2 (2023-05-09)

### CI/CD

- Unify CI/CD into a single workflow

## v0.5.1 (2023-05-09)

### Fix

- **CI/CD**: release to PyPI

## v0.5.0 (2023-05-09)

### Feat

- Add prenspire to parse PerkinElmer files

### Build

- bump ruff from 0.0.264 to 0.0.265 (#246)
- bump typeguard from 4.0.0rc5 to 4.0.0rc6 (#245)
- update commitizen requirement from <3.2.1 to <3.2.2 (#244)

### chore

- update pre-commit hooks (#247)
- default to python 3.11

## v0.4.10 (2023-05-03)

### Refactor

- Labelblock KEYS

## v0.4.9 (2023-05-03)

### Build

- bump sphinx from 6.2.1 to 7.0.0 (#236)
- bump ruff from 0.0.263 to 0.0.264 (#243)
- bump autodocsumm from 0.2.10 to 0.2.11 (#242)
- update lmfit requirement from <1.2.1 to <1.2.2 (#241)

### Refactor

- update typeguard to 4.0.0rc5

## v0.4.8 (2023-05-02)

### Docs

- Lint README.md with markdownlint-cli

### Build

- update lmfit requirement from <1.1.1 to <1.2.1 (#213)
- remove pyupgrade as ruff "UP" fully replaces it
- bump pandas-stubs from 2.0.0.230412 to 2.0.1.230501 (#240)
- update commitizen requirement from <3.1.1 to <3.2.1 (#239)
- update coverage[toml] requirement from <7.2.4 to <7.2.6 (#238)
- bump pip from 23.1.1 to 23.1.2 in /.github/workflows (#235)
- update commitizen requirement from <2.42.2 to <3.1.1 (#234)
- bump sphinx from 6.1.3 to 6.2.1 (#233)
- bump ruff from 0.0.262 to 0.0.263 (#232)
- update pandas requirement from <2.0.1 to <2.0.2 (#231)
- bump pip from 23.1 to 23.1.1 in /.github/workflows (#229)
- update numpy requirement from <1.24.3 to <1.24.4 (#227)
- bump codecov/codecov-action from 3.1.2 to 3.1.3 (#225)
- update corner requirement from <2.2.2 to <2.2.3 (#211)
- update pygments requirement from <2.14.1 to <2.15.2 (#223)
- bump pip from 23.0.1 to 23.1 in /.github/workflows (#222)
- update pytest requirement from <7.2.3 to <7.3.2 (#220)
- bump pandas-stubs from 1.5.3.230321 to 2.0.0.230412 (#218)
- bump ruff from 0.0.260 to 0.0.262 (#224)
- update rpy2 requirement from <3.5.11 to <3.5.12 (#221)
- bump sphinx-autodoc-typehints from 1.22 to 1.23.0 (#219)
- bump codecov/codecov-action from 3.1.1 to 3.1.2 (#217)
- bump pip-deepfreeze from 1.1.0 to 1.2.0 in /.github/workflows (#216)
- update mypy requirement from <1.2 to <1.3 (#210)
- update coverage[toml] requirement from <7.2.3 to <7.2.4 (#209)
- bump hatch from 1.6.3 to 1.7.0 in /.github/workflows (#207)
- update pandas requirement from <1.5.4 to <2.0.1 (#205)
- bump pydata-sphinx-theme from 0.13.1 to 0.13.3 (#204)
- bump ruff from 0.0.259 to 0.0.260 (#203)
- bump ruff from 0.0.258 to 0.0.259 (#201)
- bump ruff from 0.0.257 to 0.0.258 (#199)
- bump pandas-stubs from 1.5.3.230304 to 1.5.3.230321 (#198)

### CI/CD

- skip tests when only docs are changed

### chore

- update pre-commit hooks (#230)
- update pre-commit hooks (#214)
- update pre-commit hooks (#206)

## v0.4.7 (2023-03-21)

### Docs

- Update Readme

### Build

- **docs**: fix RTD

## v0.4.6 (2023-03-21)

### Style

- yaml with prettier through apheleia

### Build

- bump actions/deploy-pages from 1 to 2 (#196)
- update coverage[toml] requirement from <7.2.2 to <7.2.3 (#193)
- bump nbsphinx from 0.8.12 to 0.9.1 (#191)
- update openpyxl requirement from <3.1.2 to <3.1.3 (#189)
- bump myst-parser from 0.19.1 to 1.0.0 (#187)
- update mypy requirement from <1.1 to <1.2 (#186)
- bump pydata-sphinx-theme from 0.13.0 to 0.13.1 (#185)
- bump pandas-stubs from 1.5.3.230227 to 1.5.3.230304 (#184)
- update rpy2 requirement from <3.5.10 to <3.5.11 (#183)
- update tqdm requirement from <4.64.2 to <4.65.1 (#182)
- update pytest requirement from <7.2.2 to <7.2.3 (#181)
- bump sphinxcontrib-plantuml from 0.24.1 to 0.25 (#180)
- update matplotlib requirement from <3.7.1 to <3.7.2 (#179)
- bump myst-parser from 0.18.1 to 0.19.1 (#178)
- bump pydata-sphinx-theme from 0.12.0 to 0.13.0 (#176)
- bump pandas-stubs from 1.5.3.230214 to 1.5.3.230227 (#175)
- update rpy2 requirement from <3.5.9 to <3.5.10 (#174)
- update coverage[toml] requirement from <7.2.1 to <7.2.2 (#173)
- update commitizen requirement from <2.42.1 to <2.42.2 (#172)
- update coverage[toml] requirement from <7.1.1 to <7.2.1 (#171)
- bump pip from 23.0 to 23.0.1 in /.github/workflows (#170)
- update scipy requirement from <1.10.1 to <1.10.2 (#169)
- bump pandas-stubs from 1.5.3.230203 to 1.5.3.230214 (#168)
- update openpyxl requirement from <3.1.1 to <3.1.2 (#167)
- update matplotlib requirement from <3.6.4 to <3.7.1 (#166)
- bump pip-deepfreeze from 1.0.0 to 1.1.0 in /.github/workflows (#165)
- update commitizen requirement from <2.41.1 to <2.42.1 (#164)
- **style**: more pre-commit checks and formatting
- update commitizen requirement from <2.40.1 to <2.41.1
- update mypy requirement from <0.992 to <1.1 (#162)
- pylsp-ruff,mypy as dev deps
- **lint**: updt
- update rpy2 requirement from <3.5.8 to <3.5.9 (#160)
- bump pandas-stubs from 1.5.2.230105 to 1.5.3.230203 (#159)
- update numpy requirement from <1.24.2 to <1.24.3 (#158)

### Refactor

- **build**: pre-commit autoupdate
- remove unneeded symbols in prtecan.\_\_all\_\_
- separate fitting from prtecan and define \_\_all\_\_

### chore

- update pre-commit hooks (#197)

## v0.4.5 (2023-02-03)

### Fix

- docs update

## v0.4.4 (2023-02-03)

### Fix

- **docs**: emcee sections

## v0.4.3 (2023-02-03)

### Build

- update ipykernel requirement from <6.20.3 to <6.21.2 (#156)
- **docs**: use stable-python 3.11; update docs and style cleaning

## v0.4.2 (2023-02-01)

### Fix

- CD testpypi

## v0.4.1 (2023-02-01)

### Fix

- **docs**: CI badge

### Docs

- venv with hatch and pre-commit init instruction

### Build

- bumping lmfit from 1.0.3 to 1.1.0
- update xdoctest requirement from <1.1.1 to <1.1.2 (#155)
- update openpyxl requirement from <3.0.11 to <3.1.1 (#154)
- update ipython requirement from <8.8.1 to <8.9.1 (#152)
- update emcee requirement from <3.1.4 to <3.1.5 (#151)
- bump pip from 22.3.1 to 23.0 in /.github/workflows (#148)
- dropped pip-df
- **deps**: bump numpy 1.24.1

## v0.4.0 (2023-01-30)

### Feat

- **build**: ruff (#144)

## v0.3.20 (2023-01-28)

### Build

- bump jupyter-client from 7.4.9 to 8.0.1 (#143)

### CI/CD

- fix rtd and sudden lint failing isort installation

## v0.3.19 (2023-01-28)

### Fix

- build and rtd

## v0.3.18 (2023-01-28)

### CI/CD

- fix CD publish

## v0.3.17 (2023-01-28)

### Fix

- mypy after updates

### Style

- pyproject deps and updates

### Build

- **commitizen**: pre-commit autoupdate
- **ci**: dropped nox and pdm in favor of hatch (#141)
- bump websocket-client from 1.4.2 to 1.5.0 (#140)
- bump nbclassic from 0.4.8 to 0.5.1 (#139)
- bump jupyter-client from 7.4.8 to 8.0.1 (#138)
- bump prometheus-client from 0.15.0 to 0.16.0 (#130)
- bump sphinxcontrib-applehelp from 1.0.2 to 1.0.4 (#129)
- bump jupyter-core from 5.1.0 to 5.1.5 (#134)
- bump nbconvert from 7.2.6 to 7.2.9 (#136)
- bump debugpy from 1.6.4 to 1.6.6 (#131)
- bump sphinx-autodoc-typehints from 1.21.1 to 1.21.8 (#135)
- bump commitizen from 2.39.1 to 2.40.0 (#127)
- bump bleach from 5.0.1 to 6.0.0 (#128)
- bump nbsphinx from 0.8.11 to 0.8.12 (#125)
- bump coverage from 7.0.5 to 7.1.0 (#137)
- bump pandas from 1.5.2 to 1.5.3 (#123)
- bump markupsafe from 2.1.1 to 2.1.2 (#118)

## v0.3.16 (2023-01-16)

### Fix

- clop --version after click updates (#68)

### Style

- correct few typos (#69)

## v0.3.15 (2023-01-13)

### Refactor

- tests and src for pylint
- **py3.11**: include py3.11 in supported versions

## v0.3.14 (2023-01-01)

### CI/CD

- fix CD

## v0.3.13 (2022-12-30)

### Style

- prettify .yml and .md files

### Build

- **deps**: pdm update
- **pre-commit**: autoupdate prettier isort cz pdm shellcheck
- **cz**: to bump and generate changelog

### CI/CD

- automating CD
- test cleaning workflows

## v0.3.12 (2022-12-13)

### CI Changes

- Drop poetry in favor of PDM.
- Taken inspiration from [scikit-hep](https://github.com/scikit-hep/cookie).
- PDM, pre-commit and nox are required on the local system e.g. archlinux.
- Many format checkers are pinned in .pre-commit-config.yaml.

### Fix

- docs: pre-commit install instruction in readme.

### Feat

- docs: pages.yml generates gh-pages.

### Update

- build: manual update poetry deps
- build(deps): bump virtualenv in /.github/workflows (#53)
- build(deps): bump nox from 2022.8.7 to 2022.11.21 in /.github/workflows (#50)
- build(deps): bump numpy from 1.23.4 to 1.23.5 (#52)
- build(deps): bump pandas from 1.5.1 to 1.5.2 (#51)
- build(deps): bump rpy2 from 3.5.5 to 3.5.6 (#49)
- build(deps): bump pip from 22.3 to 22.3.1 in /.github/workflows (#47)

## v0.3.11 (2022-11-04)

### Fix

- docs build and update deps

### Update

- build(deps): bump virtualenv in /.github/workflows (#43)
- build(deps): bump actions/setup-python from 1 to 4 (#42)

## v0.3.10 (2022-11-02)

### Feat

- Add --fit-all flag exporting fit along with data.
- Always export all available data (directory hard coded).

### Refactor

- Avoid code introspection.
- Use fit_routine() in **main**.
- Add Metadata and PlateScheme dataclasses.
- `Map` and `filter` for metadata manipulation.
- TitrationAnalysis inherits from Titration.
- Class method moved out of class into module level function.
- tit and titan .data can be None -> many type ignore required.
- buffer_wells set to components.
- slots and InitVar for lines in Labelblock, but dataclass slots works only in
  py3.10.
- Labelblock is created by a list-of-lines.
- Considered: LabelblockList(OrderedList).

### Update

- build(deps): bump seaborn from 0.12.0 to 0.12.1 (#29)
- build(deps): bump scipy from 1.9.1 to 1.9.3 (#28)
- build(deps): bump pandas from 1.5.0 to 1.5.1 (#27)
- build(deps): bump pip from 22.2.2 to 22.3 in /.github/workflows (#26)
- build(deps): bump pandas-stubs from 1.4.4.220919 to 1.5.0.221012 (#25)
- build(deps): bump numpy from 1.23.3 to 1.23.4 (#24)
- build(deps): bump rpy2 from 3.5.4 to 3.5.5 (#23)
- build(deps): bump poetry from 1.2.0 to 1.2.2 in /.github/workflows (#21)
- build(deps): bump emcee from 3.1.2 to 3.1.3 (#18)
- build(deps): bump codecov/codecov-action from 3.1.0 to 3.1.1 (#16)
- build(deps): bump actions/setup-python from 1 to 4 (#15)

## v0.3.9 (2022-10-02)

### Feat

- LabelblocksGroup metadata now list all values if not identical.
- [ci] Add nox -s bump.
- [ci] Add nox -s coverage and codecov flag in readme.

### Refactor

- Removed temperatures attribute as already present in metadata.
- Slightly improved design for TecanfilesGroup(List[Tecanfile]).
- Prototyped NormalizedLabelblock class.
- Removed of os.path in favor of pathlib.Path

## v0.3.8 (2022-09-24)

### Fix

- missing xlrd issue.

## v0.3.7 (2022-09-23)

### Fix

- `clop prtecan` Install from pipx.

### Refactor

- Path and str are mixing.
- tests do not use os.chdir() anymore.

## v0.3.6 (2022-09-21)

### Feat

- [docs] Add click-sphinx.

### Fix

- pipx installation?
- Remain an issue in lbG test ph5,cl20 all metadata are list (exception str).

### Refactor

- dataclasses in prtecan.
- string normalization to black default.
- [ci] isort and pyupgrade from pre-commit.
- [ci] safety.
- [docs] README.md and CHANGELOG.md.

## v0.3.5 (2022-09-11)

### Changed

- Update poetry 1.2.0 and notebook.

## v0.3.4 (2022-09-07)

### Fixed

- Python deps \"\>3.8, \<3.11\" in pyproject.

### Changed

- Update poetry 1.2.0 and notebook.

## v0.3.3 (2022-05-27)

- Update deps for notebooks.

## v0.3.2 (2022-03-15)

- Add zenodo.

## v0.3.1 (2022-03-14)

### Fixed

- Removed :math: directive from README.rst and plantuml.

## v0.3.0 (2022-03-14)

### Fixed

- warning for keys_unk set used as index in pd.

### Added

- Tecan file parser.
- Import fit_titrations scripts with many test data.
- usage.org (exported to .rst) serves as tutorial in docs and includes:
  - liaisan-data
  - new-bootstrap
  - lmfit global
  - emcee (extremely slow)
- command `clop`.
- (docs) usage.org.
- Adopt pre-commit, poetry and nox.
- <https://pypi.org/project/readme-renderer/> in lint.
- (build) Github actions.

### Changed

- Update to python 3.9 and 3.10.
- Update dependencies:

      poetry show --outdated

  with required minor changes in old scripts.

- nox-poetry.
- pandas.rpy (\<=0.19) now lives in rpy2.

## v0.2.1 (2021-11-18)

- Update to python 3.6.
- Py.test for:
  - `fit_titration.py`
  - `fit_titration_global.py`
- lmfit==0.8.3 to prevent `fit-titration_global.py` to fail.
- [\_tmpoutput]{.title-ref} is not deleted; watch out for false positive.

## v0.2.0 (2021-11-14)

- Reference for running older scripts; reproducibility thanks to
  [Poetry](https://python-poetry.org) and
  [Pyenv](https://github.com/pyenv/pyenv):

      LDFLAGS=-L/usr/lib/openssl-1.0/ CFLAGS=-I/usr/include/openssl-1.0/ \
        pyenv install 3.4.10
      ++CONFIGURE_OPTS="--without-ensurepip" pyenv install 3.5.8++
      CC=clang pyenv install 3.5.10
      poetry env use 3.5
      poetry install
      .. fit_titration.py Meas/A04\ Cl_A.csv NTT-A04-Cl_note -t cl -d output-enspire
      .. fit_titration_global.py D05.dat output-D05 --boot 99
      .. fit_titration_global.py -t cl --boot 999 B05-20130628-cor.dat output-B05

- Note that `fit_rpy.py` did never work (indeed did not use #!/usr/bin/env
  python).

- Tested dependencies for `fit_titration` (without warnings):

      cycler          0.10.0 Composable style cycles
      lmfit           0.8.3  Least-Squares Minimization with Bounds and Constraints
      matplotlib      1.5.3  Python plotting package
      numpy           1.10.4 NumPy: array processing for numbers, strings, …
      pandas          0.18.1 Powerful data structures for data analysis, …
      pyparsing       2.4.7  Python parsing module
      python-dateutil 2.8.1  Extensions to the standard Python datetime module
      pytz            2021.3 World timezone definitions, modern and historical
      rpy2            2.3.10 Python interface to the R language (embedded R)
      scipy           0.18.1 SciPy: Scientific Library for Python
      seaborn         0.7.1  Seaborn: statistical data visualization
      six             1.16.0 Python 2 and 3 compatibility utilities

## 0.1.0 (2021-3-4)

- Initial placeholder.
