"""Tests for Bayesian handling of x-error adjustments."""

from __future__ import annotations

import arviz as az  # type: ignore[import-untyped]
import numpy as np
from lmfit import Parameters  # type: ignore[import-untyped]

from clophfit.fitting import bayes
from clophfit.fitting.bayes_config import SamplerConfig
from clophfit.fitting.data_structures import (
    DataArray,
    Dataset,
    FitResult,
    _Result,  # ruff: ignore[import-private-name]
)


def test_fit_binding_pymc_x_error_adjustment() -> None:
    """Validate that Bayesian x-errors push ``x_true`` toward the latent value.

    We simulate a dataset where the "true" x is slightly offset from the observed
    x and then verify that the posterior for ``x_true`` moves in the correct
    direction once ``x_errc`` information is provided.
    """
    # 1. Simulate Data
    # True parameters
    k_true = 7.0
    s0_true = 100.0
    s1_true = 1000.0

    # Observed x (pH) - slightly wrong
    xc_obs = np.array([8.0, 7.5, 7.0, 6.5, 6.0])
    # True x - let's say the middle point is actually 7.1 instead of 7.0
    # This means at pH 7.0 (obs), the signal should be higher than expected for k=7
    xc_true = np.array([8.0, 7.5, 7.1, 6.5, 6.0])

    # Generate y based on xc_true
    def binding_model(x: np.ndarray, k: float, s0: float, s1: float) -> np.ndarray:
        return np.asarray(
            s0 + (s1 - s0) * (10 ** (x - k) / (1 + 10 ** (x - k))),
            dtype=np.float64,
        )

    y_true = binding_model(xc_true, k_true, s0_true, s1_true)
    # Add small noise to y
    rng = np.random.default_rng(42)
    y_obs = y_true + rng.normal(0, 5.0, size=len(y_true))

    # Define uncertainties — step 2 gets larger x_errc so the
    # cumulative-maximum step-sigma gives the model freedom to shift
    # x_true[2] toward 7.1.
    x_errc = np.array([0.05, 0.05, 0.15, 0.15, 0.15])
    y_err = np.array([5.0] * 5)

    # Create Dataset
    da = DataArray(xc=xc_obs, yc=y_obs, x_errc=x_errc, y_errc=y_err)
    ds = Dataset({"test_sample": da}, is_ph=True)

    # Initial Parameters (lmfit style)
    params = Parameters()
    params.add("K", value=k_true)
    params.add("S0_test_sample", value=s0_true)
    params.add("S1_test_sample", value=s1_true)

    fr: FitResult = FitResult(dataset=ds, result=_Result(params))

    # 2. Run Bayesian Fit with x-error modeling
    # n_xerr=1.0 enables x_true modeling. The x-true shift competes with the
    # per-sample y-error scale (``ye_mag``), so the effect on x_true[2] is small
    # (order 0.02 pH). Fix ``random_seed`` for reproducible draws, and use enough
    # of them that the Monte-Carlo error on the posterior mean (~sd/sqrt(ESS)) is
    # well below that shift; otherwise the boundary check below flips sign.
    fit_res = bayes.fit_binding_pymc(
        fr, n_xerr=1.0, sampler=SamplerConfig(n_samples=4000, random_seed=42)
    )
    assert fit_res.trace is not None
    assert hasattr(fit_res.trace, "posterior")
    trace = fit_res.trace

    # 3. Analyze Results
    # Keep full float precision: ``az.summary`` rounds to 2 decimals by default,
    # which collapses the small shift onto the 7.0 boundary.
    summary = az.summary(trace, round_to=8)
    means = {str(key): float(value) for key, value in summary["mean"].to_dict().items()}

    # Check x_true posterior for the 3rd point (index 2)
    # We expect it to shift from 7.0 (obs) towards 7.1 (true)
    # because y_obs corresponds to 7.1.
    x_true_2_mean = means["x_true[2]"]
    assert x_true_2_mean > xc_obs[2]

    # Also check K is reasonable
    k_mean = means["K"]
    assert 6.8 < k_mean < 7.2


def test_partial_axis_uses_its_own_well_scale_not_x_sigma() -> None:
    """`omega` is one well's repeatability, `tau` the group truth's spread.

    Reusing `x_sigma` for both let a well wander by `tau + omega`. On a plate
    whose replicate columns genuinely differ (E08: 0.27-0.30 pH within a
    column) a measured `x_sigma` of 0.16 licensed an inferred `omega` of 0.45,
    so `partial` degenerated to `free` and K's interval described per-well
    scatter rather than replicate sharing. Raising `x_sigma` must therefore move
    `tau` and leave `omega` near its own prior.
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]
    import pymc as pm  # type: ignore[import-untyped]  # ruff: ignore[import-outside-top-level]

    from clophfit.fitting.bayes import axis as ax  # ruff: ignore[import-outside-top-level]

    create_x_true_pooled = ax.create_x_true_pooled

    x = np.array([6.0, 6.0, 6.0, 7.0, 7.0, 7.0])
    groups = np.array([0, 0, 0, 1, 1, 1])

    def sampled_sd(x_sigma: float) -> tuple[float, float]:
        with pm.Model():
            create_x_true_pooled(
                x, pool="partial", x_sigma=x_sigma, groups=groups, name="xt"
            )
            trace = pm.sample(
                draws=200, tune=200, chains=2, cores=1,
                progressbar=False, random_seed=0,
            )  # fmt: skip
        post = trace.posterior
        tau = float(np.median(np.asarray(post["xt_group_sd"].values)))
        omega = float(np.median(np.asarray(post["xt_well_sd"].values)))
        return tau, omega

    tau_small, omega_small = sampled_sd(0.05)
    tau_large, omega_large = sampled_sd(0.30)
    # tau follows the caller's scale ...
    assert tau_large > 2.0 * tau_small
    # ... omega does not: it keeps its own, much smaller, prior either way
    assert omega_large < 2.5 * omega_small
    assert omega_large < 0.20
    assert ax._DEFAULT_WELL_DEVIATION_SIGMA < 0.10  # ruff: ignore[private-member-access]


def test_partial_anchored_pulls_each_well_toward_its_own_listed_value() -> None:
    """`partial-anchored` learns how much a well should follow its own reading.

    Plain `partial` puts the well's deviation in an arbitrary direction: only
    the group's mean of the recorded values enters, so a well whose reading is
    off by delta is placed exactly like its siblings. `partial-anchored` adds
    `lambda * (x_listed - group_truth)` with `lambda` sampled on (0, 1), so
    lambda = 0 reproduces `partial` and lambda = 1 puts the well on its own
    value. Two wells of one group are given clearly different listed values and
    the model is asked where it puts them: the posterior mean of the well that
    reads high must sit above the group's truth, and the reverse for the well
    that reads low, with lambda strictly inside (0, 1).
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]
    import pymc as pm  # ruff: ignore[import-outside-top-level]

    from clophfit.fitting.bayes import axis as ax  # ruff: ignore[import-outside-top-level]

    create_x_true_pooled = ax.create_x_true_pooled
    # one group of three wells; the first two read 0.3 pH apart from the third
    x = np.array([7.60, 7.90, 7.75])
    groups = np.array([0, 0, 0])
    with pm.Model():
        xt = create_x_true_pooled(
            x, pool="partial-anchored", x_sigma=0.10, groups=groups, name="xt"
        )
        pm.Deterministic("x_well", xt)
        trace = pm.sample(
            draws=400, tune=400, chains=2, cores=1, progressbar=False, random_seed=0
        )
    post = trace.posterior
    lam = np.asarray(post["xt_anchor"].values).ravel()
    assert lam.min() >= 0.0
    assert lam.max() <= 1.0
    assert 0.02 < np.median(lam) < 0.98, "anchoring pinned at a boundary"
    well = np.asarray(post["x_well"].values).reshape(-1, 3)
    group_truth = float(np.median(well.mean(axis=1)))
    # the well that reads high is placed above the group truth, the low one below
    assert np.median(well[:, 1]) > group_truth > np.median(well[:, 0])


def test_vanthoff_coordinate_uses_the_equilibrated_temperature() -> None:
    """The label stays the setpoint; the axis uses what the chamber reached.

    A note names its blocks by the temperature the protocol asked for, and every
    table keys on that. On the E2GFP plate the chamber settled at 29.50, 34.37 and
    39.30 for setpoints of 30, 35 and 40 - 0.5 to 0.7 C below, which is the same
    order as every other systematic in that analysis. Keeping the note's nominal
    values and reading the equilibrated ones from the export lets the archived
    notes reanalyse unchanged.
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]

    from clophfit.fitting.spectral import (  # ruff: ignore[import-outside-top-level]
        _vanthoff_coordinates,  # ruff: ignore[import-private-name]
    )

    groups = {
        "x 30.0": ("30.0", None, None, True, None),
        "x 40.0": ("40.0", None, None, True, None),
    }
    label_only, _ = _vanthoff_coordinates(groups)  # type: ignore[arg-type]
    measured, _ = _vanthoff_coordinates(
        groups,  # type: ignore[arg-type]
        {"30.0": 29.5, "40.0": 39.3},
    )
    # the coordinate is centred, so compare the spread between the two
    # temperatures rather than either value on its own
    setpoints = 1000.0 / 303.15 - 1000.0 / 313.15
    settled = 1000.0 / 302.65 - 1000.0 / 312.45
    assert np.isclose(label_only["30.0"] - label_only["40.0"], setpoints, atol=1e-9)
    assert np.isclose(measured["30.0"] - measured["40.0"], settled, atol=1e-9)
    # 1000/T is convex, so lowering both temperatures does not simply widen the
    # span - which is why the comparison has to be the exact arithmetic above and
    # not an argument about signs
    assert not np.isclose(settled, setpoints, atol=1e-6)
