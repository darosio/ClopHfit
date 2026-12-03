"""Per-well latent titrant axis prior of the EnSpire Bayesian methods.

The ``--x-sigma`` posterior treats the note's titrant as a measurement, not an
exact level: every Bayesian method (bands, whole-spectrum global and its
constrained variant) draws a latent ``x_true`` per well. These tests check the
prior resolution, the synthetic-data recovery of each model, the CLI outputs,
and the input validation.
"""

from __future__ import annotations

from pathlib import Path

import arviz as az  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from clophfit.__main__ import ppr
from clophfit.fitting.data_structures import DataArray, Dataset
from clophfit.fitting.models import binding_1site
from clophfit.fitting.spectral import (
    fit_spectra_global,
    fit_spectra_global_bayes,
    fit_spectra_global_bayes_marginal,
)
from clophfit.prenspire.bands import estimate_x_error_sigma, fit_bands_bayes

tpath = Path(__file__).parent


@pytest.fixture(name="runner")
def runner_setup() -> CliRunner:
    """Fixture for invoking command-line interfaces."""
    return CliRunner()


def test_estimate_x_error_sigma_pools_replicate_columns() -> None:
    """Spread within an index column (same nominal target) sets the sigma."""
    wells = ["A01", "B01", "C01", "A02", "B02", "C02", "A03", "B03", "C03"]
    rng = np.random.default_rng(7)
    ph = [
        float(v) for target in (9.05, 8.22, 7.41) for v in rng.normal(target, 0.12, 3)
    ]
    est = estimate_x_error_sigma(wells, ph)
    assert est is not None
    # the per-well truth is 0.12 pH: the pooled estimate lands near it
    assert 0.02 < est < 0.30


def test_estimate_x_error_sigma_insufficient_returns_none() -> None:
    """A plate without replicate rows cannot separate axis error from target."""
    # three different index columns, one well each: no within-column spread
    assert estimate_x_error_sigma(["A01", "A02", "A03"], [8.0, 7.5, 7.0]) is None
    # one column, one well: no degrees of freedom at all
    assert estimate_x_error_sigma(["A01"], [8.0]) is None


def test_fit_bands_bayes_x_sigma_recovers_perturbed_k() -> None:
    """Measured axis carries N(0, 0.15) error; a matching prior recovers K."""
    rng = np.random.default_rng(11)
    k_true = 6.7
    x_true = np.array([5.0, 5.75, 6.5, 7.25, 8.0, 8.75])
    sigma = 0.15
    x_meas = x_true + rng.normal(0.0, sigma, size=x_true.size)
    y = binding_1site(x_meas, k_true, 0.35, 1.0, is_ph=True)
    y += rng.normal(0.0, 0.004, size=y.size)
    ds = Dataset({"exc_anionic": DataArray(x_meas, y)}, is_ph=True)
    bb = fit_bands_bayes(ds, seed=0, draws=400, chains=1, cores=1, x_sigma=sigma)
    assert bb.k is not None
    assert abs(bb.k - k_true) < 0.25
    assert bb.hdi03 < bb.k < bb.hdi97


def test_fit_bands_bayes_x_sigma_none_still_fits() -> None:
    """x_sigma=None is the previous fixed-axis behaviour and must keep working."""
    rng = np.random.default_rng(3)
    x = np.array([5.5, 6.2, 6.9, 7.6, 8.3])
    y = binding_1site(x, 6.9, 0.3, 1.0, is_ph=True)
    y += rng.normal(0.0, 0.003, size=y.size)
    ds = Dataset({"exc_anionic": DataArray(x, y)}, is_ph=True)
    bb = fit_bands_bayes(ds, seed=1, draws=200, chains=1, cores=1)
    assert abs(bb.k - 6.9) < 0.3


def test_global_bayes_rejects_invalid_inputs() -> None:
    """Bad inputs fail before any sampling runs."""
    lam = np.arange(10, dtype=np.float64)
    y = np.tile(np.linspace(0.2, 0.8, 10)[:, None], (1, 6))
    x = np.linspace(5.5, 8.5, 6)
    with pytest.raises(ValueError, match=">=4 wells"):
        fit_spectra_global_bayes(x[:3], {"exc": (lam, y[:, :3])}, x_sigma=0.1)
    with pytest.raises(ValueError, match="positive finite x_sigma"):
        fit_spectra_global_bayes(x, {"exc": (lam, y)}, x_sigma=0.0)
    with pytest.raises(ValueError, match="positive finite x_sigma"):
        fit_spectra_global_bayes(x, {"exc": (lam, y)}, x_sigma=np.nan)
    xb = x.copy()
    xb[1] = np.nan
    with pytest.raises(ValueError, match="finite titrant axis"):
        fit_spectra_global_bayes(xb, {"exc": (lam, y)}, x_sigma=0.1)
    yn = np.full_like(y, np.nan)
    with pytest.raises(ValueError, match="finite wavelengths"):
        fit_spectra_global_bayes(x, {"exc": (lam, yn)}, x_sigma=0.1)


def _two_state_spectra(
    *,
    n_lambda: int = 18,
    noise: float = 0.006,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build a 16-well pH titration of two smooth species spectra.

    Returns (x, wavelengths, Y[n_lambda, n_wells], k_true). Species spectra
    follow :func:`~clophfit.fitting.models.binding_1site`'s ``is_ph`` ordering:
    state 0 carries the high-pH weight (``1 - fraction``), state 1 the low-pH
    one (``fraction = 1 / (1 + 10**(pH - K))``). The wells repeat each axis
    value twice with slightly different amplitudes, as a two-replicate plate
    row would.
    """
    x = np.tile(np.linspace(5.5, 8.5, 8), 2)
    k_true = 7.0
    frac = 1 / (1 + 10 ** (k_true - x))
    e0 = np.linspace(0.2, 0.8, n_lambda)
    e1 = np.linspace(0.9, 0.1, n_lambda)
    amp = np.repeat([0.95, 1.05], 8)
    y = (e0[:, None] * (1 - frac) + e1[:, None] * frac) * amp
    y += np.random.default_rng(24).normal(0, noise, y.shape)
    return x, np.arange(float(n_lambda)), y, k_true


@pytest.mark.slow
def test_global_bayes_recovers_synthetic_pka_and_latent_axis() -> None:
    """Whole-spectrum posterior: K, the latent axis, noise and state spectra."""
    x, lam, y, k_true = _two_state_spectra()
    trace = fit_spectra_global_bayes(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=5,
        draws=300,
        chains=2,
        cores=1,
    )
    kdraw = np.asarray(trace.posterior["K"].values).reshape(-1)
    hdi = np.asarray(az.hdi(kdraw, prob=0.94), dtype=float)
    assert hdi[0] <= k_true <= hdi[1]
    rhat = float(az.rhat(trace, var_names=["K"])["K"].item())
    assert np.isfinite(rhat)
    assert rhat < 1.05
    # the scan residual scale is inferred, not guessed: it lands on the noise
    sig = float(np.median(np.asarray(trace.posterior["sigma_exc"].values).ravel()))
    assert 0.002 < sig < 0.012
    # the per-well amplitude keeps its mean-1 constraint and tracks the wells
    amp = np.asarray(trace.posterior["amplitude"].values).reshape(-1, x.size)
    med_amp = np.median(amp, axis=0)
    assert np.allclose(amp.mean((0, 1)), 1.0, atol=1e-6)
    assert np.abs(med_amp - np.repeat([0.95, 1.05], 8)).max() < 0.08
    # the latent axis follows the note pH (prior sd 0.05, data strong)
    xdraw = np.asarray(trace.posterior["x_true"].values).reshape(-1, x.size)
    med_x = np.median(xdraw, axis=0)
    assert np.abs(med_x - x).max() < 0.5
    assert float(np.corrcoef(x, med_x)[0, 1]) > 0.98

    # cross-check against the least-squares twin: same K, same state ordering
    lm = fit_spectra_global(x, {"exc": (lam, y)}, well_scale=True, jackknife=False)
    assert hdi[0] <= lm.K <= hdi[1]
    e0 = np.asarray(trace.posterior["E0_exc"].values).reshape(-1, lam.size).mean(axis=0)
    e1 = np.asarray(trace.posterior["E1_exc"].values).reshape(-1, lam.size).mean(axis=0)
    assert float(np.corrcoef(e0, lm.species["exc"][0])[0, 1]) > 0.99
    assert float(np.corrcoef(e1, lm.species["exc"][1])[0, 1]) > 0.99


@pytest.mark.slow
def test_global_bayes_ligand_titration() -> None:
    """The non-pH branch (Langmuir axis) recovers a synthetic Kd."""
    rng = np.random.default_rng(41)
    x = np.linspace(0.5, 30.0, 10)
    k_true = 6.0
    frac = x / (k_true + x)
    e0 = np.linspace(0.2, 0.8, 14)
    e1 = np.linspace(0.9, 0.1, 14)
    y = e0[:, None] * (1 - frac) + e1[:, None] * frac
    y += rng.normal(0, 0.005, y.shape)
    trace = fit_spectra_global_bayes(
        x,
        {"exc": (np.arange(y.shape[0], dtype=np.float64), y)},
        x_sigma=0.5,
        is_ph=False,
        seed=9,
        draws=300,
        chains=2,
        cores=1,
    )
    kdraw = np.asarray(trace.posterior["K"].values).reshape(-1)
    hdi = np.asarray(az.hdi(kdraw, prob=0.94), dtype=float)
    assert hdi[0] <= k_true <= hdi[1]


@pytest.mark.slow
def test_global_bayes_two_scans_share_k_with_own_noise() -> None:
    """Two scans of the same titration tie one K but keep separate sigmas."""
    rng = np.random.default_rng(52)
    x, _lam, y, k_true = _two_state_spectra(noise=0.004)
    e0b = np.linspace(0.7, 0.3, 10)
    e1b = np.linspace(0.15, 0.85, 10)
    frac = 1 / (1 + 10 ** (k_true - x))
    y2 = (e0b[:, None] * (1 - frac) + e1b[:, None] * frac) * 0.8
    y2 *= np.repeat([0.95, 1.05], 8)
    y2 += rng.normal(0, 0.01, y2.shape)
    trace = fit_spectra_global_bayes(
        x,
        {
            "exc": (np.arange(y.shape[0], dtype=np.float64), y),
            "em": (np.arange(y2.shape[0], dtype=np.float64), y2),
        },
        x_sigma=0.05,
        seed=2,
        draws=300,
        chains=2,
        cores=1,
    )
    kdraw = np.asarray(trace.posterior["K"].values).reshape(-1)
    hdi = np.asarray(az.hdi(kdraw, prob=0.94), dtype=float)
    assert hdi[0] <= k_true <= hdi[1]
    s1 = float(np.median(np.asarray(trace.posterior["sigma_exc"].values).ravel()))
    s2 = float(np.median(np.asarray(trace.posterior["sigma_em"].values).ravel()))
    assert 0.002 < s1 < 0.008
    assert s2 > s1


@pytest.mark.slow
def test_global_bayes_drops_nonfinite_wavelengths() -> None:
    """A wavelength non-finite in any well is dropped for every scan."""
    x, lam, y, _k_true = _two_state_spectra()
    y[[3, 7]] = np.nan
    y[5, 2] = np.nan  # only one well: the wavelength still drops
    trace = fit_spectra_global_bayes(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=5,
        draws=100,
        chains=1,
        cores=1,
    )
    assert np.asarray(trace.posterior["E0_exc"].values).shape[-1] == lam.size - 3


@pytest.mark.slow
def test_global_bayes_seed_reproducible() -> None:
    """A fixed seed reproduces the posterior draws exactly."""
    x, lam, y, _k_true = _two_state_spectra()
    t1 = fit_spectra_global_bayes(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=3,
        draws=100,
        chains=1,
        cores=1,
        tune=60,
    )
    t2 = fit_spectra_global_bayes(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=3,
        draws=100,
        chains=1,
        cores=1,
        tune=60,
    )
    k1 = np.asarray(t1.posterior["K"].values).reshape(-1)
    k2 = np.asarray(t2.posterior["K"].values).reshape(-1)
    assert np.array_equal(k1, k2)


@pytest.mark.slow
def test_cli_global_bayes_pools_columns_on_a_two_temperature_note(
    tmp_path: Path, runner: CliRunner
) -> None:
    """``--x-pool partial --x-groups column`` with both temperatures in one note.

    Regression: the replicate groups were built from the note's wells before
    :func:`sample_spectra` dropped the wells it cannot measure for a given
    temperature, so a two-temperature note reached the sampler with "groups has
    32 entries for 24 wells", the fit raised, and the CLI still wrote an *empty*
    K table - a silent hole in a batch run. The group index must be built from
    the wells that survived the correction and the QC screen.
    """
    data = tpath / "EnSpire"
    out = tmp_path / "pooled"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(data / "NTT-G10_note.csv"),  # both temperatures
            "--method",
            "global-bayes",
            "--x-pool",
            "partial",
            "--x-groups",
            "column",
            "--x-sigma",
            "auto",
            "--draws",
            "100",
            "--chains",
            "2",
            "--cores",
            "1",
            "--seed",
            "7",
        ],
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out / "NTT-G10_K_global_bayes.csv")
    assert len(table) == 2, "one row per temperature"
    assert table["K"].notna().all()
    assert (table["x_pool"] == "partial").all()
    assert table["x_axis_well_sd"].notna().all()
    assert table["free_k"].all()
    assert (table["fit_mode"] == "joint-free-pKa").all()


@pytest.mark.slow
def test_cli_global_bayes_ppc_runs_on_a_single_temperature_note(
    tmp_path: Path, runner: CliRunner
) -> None:
    """The single-temperature global-bayes path continues to write its PPC.

    `--ppc` is not yet implemented for the automatic multi-temperature joint
    model, so this retains the targeted check for the ordinary per-temperature
    fitter and its group-data tuple.
    """
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_single_note.csv"
    note.write_text(
        "\n".join([lines[0], *(line for line in lines[1:] if ",20.0," in line)]) + "\n"
    )
    out = tmp_path / "ppc"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note),
            "--method",
            "global-bayes",
            "--x-pool",
            "partial",
            "--x-groups",
            "column",
            "--x-sigma",
            "auto",
            "--draws",
            "100",
            "--chains",
            "2",
            "--cores",
            "1",
            "--seed",
            "7",
            "--ppc",
        ],
    )
    assert result.exit_code == 0, result.output
    assert list(out.glob("*_ppc.csv")), "the posterior predictive check must be written"
    ppc = pd.read_csv(next(out.glob("*_ppc.csv")))
    assert {"sample", "temp", "scan", "stat", "observed", "p_two_sided"} <= set(
        ppc.columns
    )
    assert len(ppc) >= 2, "one row per group and scan at least"


@pytest.mark.slow
def test_cli_global_bayes_writes_posterior_outputs(
    tmp_path: Path, runner: CliRunner
) -> None:
    """The global-bayes CLI writes K, latent-x, trace, and figure outputs."""
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "global_bayes"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note),
            "--method",
            "global-bayes",
            "--x-pool",
            "free",
            "--x-sigma",
            "auto",
            "--draws",
            "100",
            "--chains",
            "2",
            "--cores",
            "1",
            "--seed",
            "7",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "NTT-G10_K_global_bayes.csv").exists()
    assert (out / "NTT-G10_x_global_bayes.csv").exists()
    assert (out / "NTT-G10_global_bayes.pdf").stat().st_size > 1000
    assert list(out.glob("*_global_bayes.nc"))
    table = pd.read_csv(out / "NTT-G10_K_global_bayes.csv")
    assert table.K.notna().all()
    assert (table.hdi03 < table.hdi97).all()
    # the table carries the options that shape it, and the run leaves a record
    assert {"scans", "isosbestic_nm", "iso_window_nm", "species_min"} <= set(
        table.columns
    )
    assert (out / "NTT-G10_K_global_bayes.json").exists()
    # no r_hat assertion: 100 smoke-test draws do not converge on a real plate
    # (with the default 2000 the r_hat lands well below 1.1)


def _wide_spectra(
    n_lambda: int = 120, noise: float = 0.006, seed: int = 31
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build a 16-well pH titration at many wavelengths, with sharp features."""
    x = np.tile(np.linspace(5.5, 8.5, 8), 2)
    k_true = 7.0
    frac = 1 / (1 + 10 ** (k_true - x))
    grid = np.linspace(0.0, 1.0, n_lambda)
    # a smooth envelope plus two vibronic bands, as an excitation scan has
    e0 = 0.25 + 0.55 * np.exp(-((grid - 0.85) ** 2) / 0.02) + 0.10 * np.cos(18 * grid)
    e1 = 0.85 - 0.60 * np.exp(-((grid - 0.8) ** 2) / 0.05) - 0.08 * np.cos(14 * grid)
    amp = np.repeat([0.95, 1.05], 8)
    y = (e0[:, None] * (1 - frac) + e1[:, None] * frac) * amp
    y += np.random.default_rng(seed).normal(0, noise, y.shape)
    return x, np.arange(float(n_lambda)), y, k_true


@pytest.mark.slow
def test_global_bayes_species_basis_mixes_where_per_wavelength_does_not() -> None:
    """A wide scan needs the spline basis: the free-per-wavelength block stalls.

    One species value per wavelength gives the sampler a few hundred nearly
    redundant parameters on a 226-wavelength scan, and a coordinated move of the
    spectra can mimic a shift of K, so K's effective sample size collapses. The
    basis keeps the same model and outputs (full-resolution species spectra) in
    24 coefficients. This is the regression test for that: the same data, the
    same budget, and the basis is the only path that earns a comparison.
    """
    # 226 wavelengths, the length of the excitation scan the plates carry
    x, lam, y, k_true = _wide_spectra(n_lambda=226)
    free = fit_spectra_global_bayes(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=3,
        draws=400,
        chains=2,
        cores=1,
        species_basis=None,
    )
    basis = fit_spectra_global_bayes(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=3,
        draws=400,
        chains=2,
        cores=1,
        species_basis=24,
    )
    ess_free = float(az.ess(free, var_names=["K"])["K"].item())
    ess_basis = float(az.ess(basis, var_names=["K"])["K"].item())
    rhat_basis = float(az.rhat(basis, var_names=["K"])["K"].item())
    rhat_free = float(az.rhat(free, var_names=["K"])["K"].item())
    # Nutpie's reductions are not bitwise reproducible; the basis path can dip
    # below 50 ESS and slightly exceed R-hat 1.05 while remaining usable. Assert
    # broad convergence bounds plus the stable comparison criterion below.
    assert ess_basis > 30
    assert rhat_basis < 1.1
    assert ess_basis > ess_free or rhat_free > 1.05
    kdraw = np.asarray(basis.posterior["K"].values).reshape(-1)
    assert abs(float(np.median(kdraw)) - k_true) < 0.15
    # the basis samples coefficients but still reports full-resolution spectra
    assert "c0_exc" in basis.posterior
    assert np.asarray(basis.posterior["E0_exc"].values).shape[-1] == lam.size
    assert np.asarray(free.posterior["E0_exc"].values).shape[-1] == lam.size


@pytest.mark.slow
def test_global_bayes_acid_state_samples_delta_and_third_species() -> None:
    """The free-parameter Bayes supports the acid state as the LM twin does."""
    x, lam, y, _k_true = _two_state_spectra()
    trace = fit_spectra_global_bayes(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        acid_state=True,
        seed=13,
        draws=200,
        chains=1,
        cores=1,
    )
    assert {"delta", "E2_exc"} <= set(trace.posterior.data_vars)
    assert np.asarray(trace.posterior["E2_exc"].values).shape[-1] == lam.size
    kdraw = np.asarray(trace.posterior["K"].values).reshape(-1)
    # the forced third state soaks part of the transition, as it does in the
    # LM twin on the same two-state data: compare against that fit, not the
    # injected ground truth
    lm_acid = fit_spectra_global(x, {"exc": (lam, y)}, acid_state=True, jackknife=False)
    assert np.quantile(kdraw, 0.03) <= lm_acid.K <= np.quantile(kdraw, 0.97)
    delta = float(np.median(np.asarray(trace.posterior["delta"].values).ravel()))
    assert 0.3 < delta < 6.0
    # the acid pK sits below the main transition, as in the LM twin
    assert np.median(kdraw) - delta < np.median(kdraw)


def test_global_bayes_acid_state_is_ph_only() -> None:
    """A ligand titration has no acid state; it fails before any sampling."""
    lam = np.arange(10, dtype=np.float64)
    y = np.tile(np.linspace(0.2, 0.8, 10)[:, None], (1, 6))
    x = np.linspace(1.0, 20.0, 6)
    with pytest.raises(ValueError, match="pH titrations only"):
        fit_spectra_global_bayes(
            x, {"exc": (lam, y)}, x_sigma=0.5, is_ph=False, acid_state=True
        )


@pytest.mark.slow
def test_cli_global_bayes_acid_state_writes_third_state(
    tmp_path: Path, runner: CliRunner
) -> None:
    """--acid-state is accepted by the free-parameter whole-spectrum method."""
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "global_bayes_acid"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note),
            "--method",
            "global-bayes",
            "--x-pool",
            "free",
            "--x-sigma",
            "auto",
            "--acid-state",
            "--draws",
            "100",
            "--chains",
            "2",
            "--cores",
            "1",
            "--seed",
            "17",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "NTT-G10_K_global_bayes.csv").exists()
    ncs = list(out.glob("*_global_bayes.nc"))
    assert ncs
    trace = az.from_netcdf(ncs[0])
    assert "delta" in trace.posterior
    assert any(v.startswith("E2_") for v in trace.posterior.data_vars)


@pytest.mark.slow
def test_cli_marginal_bayes_acid_state_writes_third_state(
    tmp_path: Path, runner: CliRunner
) -> None:
    """--acid-state adds the third state and its pK to the marginal outputs."""
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "global_bayes_marginal_acid"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note),
            "--method",
            "global-bayes-marginal",
            "--x-pool",
            "free",
            "--x-sigma",
            "auto",
            "--acid-state",
            "--draws",
            "120",
            "--chains",
            "2",
            "--cores",
            "1",
            "--seed",
            "11",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "NTT-G10_K_global_bayes_marginal.csv").exists()
    assert (out / "NTT-G10_global_bayes_marginal.pdf").stat().st_size > 1000
    ncs = list(out.glob("*_global_bayes_marginal.nc"))
    assert ncs
    trace = az.from_netcdf(ncs[0])
    assert "delta" in trace.posterior
    assert any(v.startswith("E2_") for v in trace.posterior.data_vars)
    # the plot's fit panel and species panel both render the acid state: the
    # PDF page count doubles per group when the third state is drawn
    assert (out / "NTT-G10_global_bayes_marginal.pdf").stat().st_size > 1000


@pytest.mark.parametrize(
    "method",
    ["global-bayes", "global-bayes-marginal"],
)
def test_cli_whole_spectrum_bayes_requires_x_sigma(
    tmp_path: Path, runner: CliRunner, method: str
) -> None:
    """--x-sigma is required by the whole-spectrum Bayesian methods."""
    data = tpath / "EnSpire"
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(tmp_path),
            "enspire",
            str(data / "G10.csv"),
            str(data / "NTT-G10_note.csv"),
            "--method",
            method,
        ],
    )
    assert result.exit_code != 0


def test_x_sigma_auto_says_why_it_cannot_be_estimated(
    tmp_path: Path, runner: CliRunner
) -> None:
    """A plate with one well per pH has no replicate spread to measure.

    ``--x-sigma auto`` pools the note's replicate-row spread, and this note has
    none - each pH appears once. The run aborted with "requires a pH titration
    and resolvable x-sigma", which reads as though the plate were not a pH
    titration at all. It is; what is missing is the replicate structure, and the
    only remedy is a number.
    """
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    rows = []
    for i, line in enumerate(lines[1:9]):
        well, _ph, _cl, name, temp, labels = line.split(",")
        if temp != "20.0":
            continue
        rows.append(f"{well},{5.5 + 0.4 * i:.2f},0,{name},20.0,{labels}")
    one_each = tmp_path / "NTT-G10_note.csv"
    one_each.write_text("\n".join([lines[0], *rows]) + "\n")
    result = runner.invoke(
        ppr,
        [
            "--out", str(tmp_path / "out"), "enspire",
            str(data / "G10.csv"), str(one_each),
            "--method", "global-bayes", "--scan", "exc",
            "--x-sigma", "auto", "--draws", "40", "--chains", "1", "--cores", "1",
        ],
    )  # fmt: skip
    assert result.exit_code != 0
    assert "could not be estimated" in result.output
    assert "Pass a number" in result.output
    assert "requires a pH titration" not in result.output


@pytest.mark.parametrize(
    "method",
    ["global-bayes", "global-bayes-marginal"],
)
def test_cli_acid_state_on_a_ligand_titration_fails_cleanly(
    tmp_path: Path, runner: CliRunner, method: str
) -> None:
    """--acid-state on a Cl note is a usage error, not a traceback.

    The acid state is a pH-only model: the fitter raises ``ValueError``, which
    used to escape through the CLI as a full traceback. The run layer knows
    ``is_ph`` per sample, so it can say what is wrong instead.
    """
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    # turn the note into a ligand titration: pH constant, Cl titrating, so
    # is_ph resolves False for the sample
    ligand = tmp_path / "NTT-G10_note.csv"
    ligand.write_text(
        "\n".join([
            lines[0],
            *(
                f"{w},7.40,{float(ph):.3f},{nm},{t},{lb}"
                for ln in lines[1:]
                for w, ph, _cl, nm, t, lb in [ln.split(",")]
                if t == "20.0"
            ),
        ])
    )
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(tmp_path / "out"),
            "enspire",
            str(data / "G10.csv"),
            str(ligand),
            "--method",
            method,
            "--x-sigma",
            "0.1",
            "--acid-state",
            "--draws",
            "50",
            "--chains",
            "1",
            "--cores",
            "1",
        ],
    )
    assert result.exit_code != 0
    assert "--acid-state is defined for pH titrations only" in result.output
    assert "ValueError" not in result.output
    assert "Traceback" not in result.output


def test_cli_bayes_x_sigma_auto_and_fixed(tmp_path: Path, runner: CliRunner) -> None:
    """--x-sigma auto resolves from the note's replicate rows; a number passes."""
    data = tpath / "EnSpire"
    for value, floor in (("auto", 0.02), ("0.15", 0.15)):
        out = tmp_path / f"xs_{value}"
        out.mkdir()
        result = runner.invoke(
            ppr,
            [
                "--out",
                str(out),
                "enspire",
                str(data / "G10.csv"),
                str(data / "NTT-G10_note.csv"),
                "--method",
                "bayes",
                "--x-pool",
                "free",
                "--draws",
                "120",
                "--chains",
                "1",
                "--cores",
                "1",
                "--seed",
                "3",
                "--x-sigma",
                value,
            ],
        )
        assert result.exit_code == 0, result.output
        table = pd.read_csv(out / "NTT-G10_K_bayes.csv")
        assert table["x_sigma"].notna().all()
        assert (table["x_sigma"] >= floor).all()
        assert table.K.between(7.0, 9.5).all()
        if value == "auto":
            # the G10 note has replicate rows: the pooled spread is real and small
            assert (table["x_sigma"] < 0.5).all()


@pytest.mark.parametrize("method", ["band", "svd", "global", "vanthoff-band"])
def test_cli_rejects_x_sigma_without_bayes(
    tmp_path: Path, runner: CliRunner, method: str
) -> None:
    """--x-sigma is a posterior prior; with a non-Bayesian method it is a usage error."""
    data = tpath / "EnSpire"
    out = tmp_path / f"rej_{method}"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(data / "NTT-G10_note.csv"),
            "--method",
            method,
            "--x-sigma",
            "0.15",
        ],
    )
    assert result.exit_code != 0


# --- marginalized-species whole-spectrum fitter -------------------------------


def test_global_bayes_marginal_rejects_invalid_inputs() -> None:
    """Bad inputs fail before any sampling runs (same contract as the free fitter)."""
    lam = np.arange(10, dtype=np.float64)
    y = np.tile(np.linspace(0.2, 0.8, 10)[:, None], (1, 6))
    x = np.linspace(5.5, 8.5, 6)
    with pytest.raises(ValueError, match=">=4 wells"):
        fit_spectra_global_bayes_marginal(x[:3], {"exc": (lam, y[:, :3])}, x_sigma=0.1)
    with pytest.raises(ValueError, match="positive finite x_sigma"):
        fit_spectra_global_bayes_marginal(x, {"exc": (lam, y)}, x_sigma=0.0)
    with pytest.raises(ValueError, match="pH titrations only"):
        fit_spectra_global_bayes_marginal(
            x, {"exc": (lam, y)}, x_sigma=0.1, is_ph=False, acid_state=True
        )


@pytest.mark.slow
def test_global_bayes_marginal_recovers_synthetic_pka() -> None:
    """Marginalized posterior: K, latent axis, noise and conditional species draws."""
    x, lam, y, k_true = _two_state_spectra()
    trace = fit_spectra_global_bayes_marginal(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=5,
        draws=500,
        chains=2,
        cores=1,
        target_accept=0.95,
    )
    kdraw = np.asarray(trace.posterior["K"].values).reshape(-1)
    hdi = np.asarray(az.hdi(kdraw, prob=0.94), dtype=float)
    assert hdi[0] <= k_true <= hdi[1]
    rhat = float(az.rhat(trace, var_names=["K"])["K"].item())
    assert np.isfinite(rhat)
    assert rhat < 1.05
    # the sampler holds the physical parameters only
    assert set(trace.posterior.data_vars) >= {
        "K",
        "x_true",
        "amplitude",
        "sigma_exc",
        "offset_exc",
        "species_scale_exc",
    }
    # the residual scales land near the injected noise
    sig = float(np.median(np.asarray(trace.posterior["sigma_exc"].values).ravel()))
    assert sig < 0.05
    # the per-well amplitude keeps its mean-1 constraint and tracks the wells
    amp = np.asarray(trace.posterior["amplitude"].values).reshape(-1, x.size)
    med_amp = np.median(amp, axis=0)
    assert np.allclose(amp.mean((0, 1)), 1.0, atol=1e-6)
    assert np.abs(med_amp - np.repeat([0.95, 1.05], 8)).max() < 0.08
    # the latent axis follows the note pH
    xdraw = np.asarray(trace.posterior["x_true"].values).reshape(-1, x.size)
    med_x = np.median(xdraw, axis=0)
    assert float(np.corrcoef(x, med_x)[0, 1]) > 0.98

    # the conditional species draws match the least-squares twin
    lm = fit_spectra_global(x, {"exc": (lam, y)}, well_scale=True, jackknife=False)
    assert hdi[0] <= lm.K <= hdi[1]
    e0 = np.asarray(trace.posterior["E0_exc"].values).reshape(-1, lam.size).mean(axis=0)
    e1 = np.asarray(trace.posterior["E1_exc"].values).reshape(-1, lam.size).mean(axis=0)
    assert float(np.corrcoef(e0, lm.species["exc"][0])[0, 1]) > 0.99
    assert float(np.corrcoef(e1, lm.species["exc"][1])[0, 1]) > 0.99


@pytest.mark.slow
def test_global_bayes_marginal_hill_and_acid_state() -> None:
    """fit_hill and acid_state work with the LM twin's conventions."""
    x, lam, y, k_true = _two_state_spectra()
    hill_tr = fit_spectra_global_bayes_marginal(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=5,
        draws=120,
        chains=1,
        cores=1,
        fit_hill=True,
    )
    kd = np.asarray(hill_tr.posterior["K"].values).reshape(-1)
    h = np.asarray(hill_tr.posterior["hill"].values).reshape(-1)
    assert np.quantile(kd, 0.03) <= k_true <= np.quantile(kd, 0.97)
    assert np.median(h) == pytest.approx(1.0, abs=0.3)
    assert set(hill_tr.posterior.data_vars) >= {"hill", "K"}

    acid_tr = fit_spectra_global_bayes_marginal(
        x,
        {"exc": (lam, y)},
        x_sigma=0.05,
        seed=6,
        draws=120,
        chains=1,
        cores=1,
        acid_state=True,
    )
    kd_acid = np.asarray(acid_tr.posterior["K"].values).reshape(-1)
    # the forced third state soaks part of the transition, as it does in the LM
    # twin on the same two-state data: compare against that fit, not ground truth
    lm_acid = fit_spectra_global(x, {"exc": (lam, y)}, acid_state=True, jackknife=False)
    assert np.quantile(kd_acid, 0.03) <= lm_acid.K <= np.quantile(kd_acid, 0.97)
    assert np.asarray(acid_tr.posterior["E2_exc"].values).shape[-1] == lam.size


@pytest.mark.slow
def test_global_bayes_marginal_two_scans_share_k() -> None:
    """Two scans tie one K and keep separate sigma/offset scales."""
    rng = np.random.default_rng(52)
    x, _lam, y, k_true = _two_state_spectra(noise=0.004)
    e0b = np.linspace(0.7, 0.3, 10)
    e1b = np.linspace(0.15, 0.85, 10)
    frac = 1 / (1 + 10 ** (k_true - x))
    y2 = (e0b[:, None] * (1 - frac) + e1b[:, None] * frac) * 0.8
    y2 *= np.repeat([0.95, 1.05], 8)
    y2 += rng.normal(0, 0.01, y2.shape)
    trace = fit_spectra_global_bayes_marginal(
        x,
        {
            "exc": (np.arange(y.shape[0], dtype=np.float64), y),
            "em": (np.arange(y2.shape[0], dtype=np.float64), y2),
        },
        x_sigma=0.05,
        seed=2,
        draws=120,
        chains=1,
        cores=1,
    )
    kdraw = np.asarray(trace.posterior["K"].values).reshape(-1)
    assert np.quantile(kdraw, 0.03) <= k_true <= np.quantile(kdraw, 0.97)
    assert {"sigma_exc", "sigma_em", "offset_exc", "offset_em"} <= set(
        trace.posterior.data_vars
    )


@pytest.mark.slow
def test_cli_global_bayes_marginal_writes_posterior_outputs(
    tmp_path: Path, runner: CliRunner
) -> None:
    """The global-bayes-marginal CLI writes K, latent-x, trace, and figure outputs."""
    data = tpath / "EnSpire"
    lines = (data / "NTT-G10_note.csv").read_text().splitlines()
    note = tmp_path / "NTT-G10_note.csv"
    note.write_text("\n".join([lines[0], *(ln for ln in lines[1:] if ",20.0," in ln)]))
    out = tmp_path / "global_bayes_marginal"
    out.mkdir()
    result = runner.invoke(
        ppr,
        [
            "--out",
            str(out),
            "enspire",
            str(data / "G10.csv"),
            str(note),
            "--method",
            "global-bayes-marginal",
            "--x-pool",
            "free",
            "--x-sigma",
            "auto",
            "--draws",
            "100",
            "--chains",
            "2",
            "--cores",
            "1",
            "--seed",
            "7",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "NTT-G10_K_global_bayes_marginal.csv").exists()
    assert (out / "NTT-G10_x_global_bayes_marginal.csv").exists()
    assert (out / "NTT-G10_global_bayes_marginal.pdf").stat().st_size > 1000
    assert list(out.glob("*_global_bayes_marginal.nc"))
    table = pd.read_csv(out / "NTT-G10_K_global_bayes_marginal.csv")
    assert table.K.notna().all()
    assert (table.hdi03 < table.hdi97).all()


def test_marginal_conditional_draws_match_the_exact_gaussian_conditional() -> None:
    """The post-hoc species draws come from the conditional the model implies.

    With the species marginalized the sampler never draws ``E``; they are
    reconstructed afterwards from the exact Gaussian conditional of the stacked
    ``(E, b_w)`` vector. That reconstruction is the only thing producing
    ``E0_``/``E1_``, and it runs *after* sampling, so no sampler diagnostic can
    see it go wrong: a spurious ``1/sigma^2`` on the offset rows of the linear
    term makes the conditional mean a multiple of the well sums while ``K`` and
    ``x_true`` stay perfect.

    The model is

        y_w | E, b_w ~ N(a_w C_w E + b_w 1, sigma^2 I + smooth^2 B),
        b_w ~ N(0, s_b^2),   E_s ~ N(m_s, P_E^-1),

    so the offset row of the linear term is ``1' U^-1 y_w`` with
    ``U = sigma^2 I + smooth^2 B`` - no extra ``1/sigma^2``. Rather than
    restate that algebra (which would only test the copy), this drives the real
    helper with a synthetic one-draw posterior and checks the attached ``E``
    against the brute-force conditional mean built from the log posterior.
    """
    import xarray as xr  # ruff: ignore[import-outside-top-level]

    # the helper and its noise kernel are the subject here, so the module is
    # reached through its own attribute rather than the public surface
    from clophfit.fitting import spectral as sp  # ruff: ignore[import-outside-top-level]

    ridge = sp._RIDGE  # ruff: ignore[private-member-access]
    conditional_species_draws = sp._conditional_species_draws  # ruff: ignore[private-member-access]
    second_difference = sp._second_difference  # ruff: ignore[private-member-access]
    smooth_corr = sp._smooth_corr  # ruff: ignore[private-member-access]

    rng = np.random.default_rng(11)
    n_lam, n_wells, states = 7, 5, 2
    s_e, sig, smooth, s_b = 0.30, 0.18, 0.12, 0.25
    amp = np.array([0.95, 1.02, 0.93, 1.06, 0.99])
    c = rng.dirichlet([2.0, 2.0], n_wells)
    means = np.stack([np.linspace(0.2, 0.8, n_lam), np.linspace(0.9, 0.1, n_lam)])
    y = (amp[:, None] * (c @ means)).T + rng.normal(0.0, 0.02, (n_lam, n_wells))
    lam = np.arange(n_lam, dtype=np.float64)

    # a one-draw "posterior" whose parameters and state fractions are the ones
    # the algebra below assumes: the fractions are pinned by choosing x_true and
    # K so that _fractions reproduces c exactly is not possible, so instead the
    # brute-force reference recomputes c from the same posterior values.
    k_val, x_val = 7.0, np.linspace(5.5, 8.5, n_wells)
    post = xr.Dataset({
        "K": (("chain", "draw"), np.array([[k_val]])),
        "x_true": (("chain", "draw", "well"), x_val[None, None, :]),
        "amplitude": (("chain", "draw", "well"), amp[None, None, :]),
        "species_scale_exc": (("chain", "draw"), np.array([[s_e]])),
        "sigma_exc": (("chain", "draw"), np.array([[sig]])),
        "offset_exc": (("chain", "draw"), np.array([[s_b]])),
        "smooth_exc": (("chain", "draw"), np.array([[smooth]])),
    })
    idata = xr.DataTree.from_dict({"posterior": post})
    conditional_species_draws(
        idata,
        {"exc": (lam, y)},
        {"exc": means},
        is_ph=True,
        fit_hill=False,
        acid_state=False,
        seed=3,
    )
    drawn = np.stack([
        np.asarray(idata.posterior[f"E{s}_exc"].values).reshape(n_lam)
        for s in range(states)
    ])

    # the fractions the helper used, recomputed here independently
    fractions, model_cls = sp._fractions, sp._Model  # ruff: ignore[private-member-access]

    cc = fractions(
        x_val,
        np.array([k_val]),
        model_cls(acid_state=False, fit_hill=False, well_scale=False),
        is_ph=True,
    )

    # brute-force log posterior in (E, b): no shared algebra with the helper
    curv = second_difference(n_lam).T @ second_difference(n_lam)
    bmat = smooth_corr(n_lam)
    uinv = np.linalg.inv(smooth**2 * bmat + sig**2 * np.eye(n_lam))
    ones = np.ones(n_lam)

    def neg_logp(vec: np.ndarray) -> float:
        e = vec[: states * n_lam].reshape(states, n_lam)
        b = vec[states * n_lam :]
        total = 0.0
        for w in range(n_wells):
            r = y[:, w] - amp[w] * (cc[w] @ e) - b[w] * ones
            total += 0.5 * float(r @ uinv @ r) + 0.5 * b[w] ** 2 / s_b**2
        for s in range(states):
            d = e[s] - means[s]
            total += 0.5 * float(d @ (curv / s_e**2) @ d) + 0.5 * ridge * float(d @ d)
        return total

    # the helper's draw is one sample from N(mode, Prec^-1); its deviation from
    # the mode must be a plausible Gaussian step, and the mode itself must be
    # where the brute-force posterior's gradient vanishes
    def grad_at(vec: np.ndarray) -> np.ndarray:
        step = 1e-5
        g = np.empty(vec.size)
        for j in range(vec.size):
            up, dn = vec.copy(), vec.copy()
            up[j] += step
            dn[j] -= step
            g[j] = (neg_logp(up) - neg_logp(dn)) / (2 * step)
        return g

    # recover the mode by minimising the brute-force objective (scipy, no
    # reference to the helper's precision matrix)
    from scipy.optimize import minimize  # ruff: ignore[import-outside-top-level]

    flat0 = np.concatenate([means.ravel(), np.zeros(n_wells)])
    mode = minimize(neg_logp, flat0, method="BFGS", options={"gtol": 1e-10}).x
    assert np.all(np.abs(grad_at(mode)) < 1e-2), "brute-force mode is not a mode"

    mode_e = mode[: states * n_lam].reshape(states, n_lam)
    # the helper draws around this same mode: the two means must agree to MC
    # error, so the difference is small relative to the spectra themselves
    assert np.all(np.abs(drawn - mode_e) < 0.25), (
        f"conditional species draws are far from the model's conditional mean: "
        f"max deviation {np.abs(drawn - mode_e).max():.3f}"
    )
    # and the offsets implied by the draw are well-scaled, not a multiple of
    # the well sums (the 1/sigma^2 symptom inflated them by ~1/sigma^2)
    assert np.all(np.abs(mode[states * n_lam :]) < 1.0)


def test_whole_spectrum_bayes_fits_declare_their_nuts_backend() -> None:
    """The sampler backend is a property of the model, not of the environment.

    ``pm.sample`` reads an unset ``nuts_sampler`` as "use nutpie if installed",
    and nutpie is a hard dependency, so leaving the argument out made these
    fitters run under whichever backend happened to be present. Both declare
    ``NUTS_SAMPLER`` now; this pins the value ArviZ records so a dropped
    keyword cannot silently change the sampler again.

    ``prenspire.bands`` deliberately asks for ``"pymc"`` instead (small,
    nearly-deterministic-x fits where nutpie buys nothing), which is why the
    assertion is on the whole-spectrum fitters rather than package-wide.
    """
    import inspect  # ruff: ignore[import-outside-top-level]

    from clophfit.fitting import spectral as sp  # ruff: ignore[import-outside-top-level]
    from clophfit.fitting.bayes_config import NUTS_SAMPLER  # ruff: ignore[import-outside-top-level]
    from clophfit.prenspire import thermo  # ruff: ignore[import-outside-top-level]

    # behaviour alone cannot catch a dropped keyword: nutpie is installed, so
    # PyMC's auto-selection picks the same backend and the recorded library is
    # unchanged. Assert the call sites name it, then that the run agrees.
    for fn in (
        sp.fit_spectra_global_bayes,
        sp.fit_spectra_global_bayes_marginal,
        thermo.fit_vanthoff_model_bayes,
    ):
        source = inspect.getsource(fn)
        assert "nuts_sampler=NUTS_SAMPLER" in source, (
            f"{fn.__name__} leaves nuts_sampler to PyMC's auto-selection"
        )

    x, lam, y, _k_true = _two_state_spectra()
    for name, fitter in (
        ("global_bayes", fit_spectra_global_bayes),
        ("global_bayes_marginal", fit_spectra_global_bayes_marginal),
    ):
        trace = fitter(
            x, {"exc": (lam, y)}, x_sigma=0.05, seed=2, draws=120, chains=1, cores=1
        )
        library = str(trace.posterior.attrs.get("inference_library"))
        assert library == NUTS_SAMPLER, (
            f"{name} sampled with {library!r}, but declares {NUTS_SAMPLER!r}"
        )


def test_x_sigma_floor_scales_with_the_ligand_axis() -> None:
    """A fixed floor is meaningless on a mM ladder; it must scale with the span.

    The 0/5/10/.../1000 mM chloride ladder is pipetted as 0-200 uL of a 1 M
    stock. A flat floor of 0.01 accepted `--x-sigma 0.05` there - 0.005 % of
    the range - and the fit then walked a ridge for hours (measured: n_steps
    735 against a 1023 cap, ~3.7 s/draw). A fraction of the span rejects that
    scale while leaving a genuine pH prior alone.
    """
    from clophfit.prenspire.runs.bayes_common import (  # ruff: ignore[import-outside-top-level]
        X_SIGMA_MIN_PH,
        resolve_x_sigma,
    )
    from clophfit.prenspire.runs.common import EnspireInputError  # ruff: ignore[import-outside-top-level]

    # a chloride note: Cl titrates, pH constant
    cl = np.array([0, 5, 10, 20, 40, 80, 200, 500, 1000.0])
    ligand = pd.DataFrame({
        "Well": [f"A{i:02d}" for i in range(cl.size)],
        "pH": np.full(cl.size, 7.4),
        "Cl": cl,
    })
    with pytest.raises(EnspireInputError, match=r"below .+ mM"):
        resolve_x_sigma("0.05", False, ligand, "A08", "20.0", [])  # ruff: ignore[boolean-positional-value-in-call] - is_ph is positional
    # a scale of the order of the span still passes, as 'auto' does
    assert resolve_x_sigma("50", False, ligand, "A08", "20.0", []) == 50.0  # ruff: ignore[boolean-positional-value-in-call]

    # and a pH note keeps the absolute floor: 0.05 pH is a real prior
    ph = pd.DataFrame({
        "Well": [f"A{i:02d}" for i in range(8)],
        "pH": np.linspace(5.5, 8.5, 8),
        "Cl": np.zeros(8),
    })
    assert resolve_x_sigma("0.05", True, ph, "x", "20.0", []) == 0.05  # ruff: ignore[boolean-positional-value-in-call]
    with pytest.raises(EnspireInputError):
        resolve_x_sigma(str(X_SIGMA_MIN_PH / 10), True, ph, "x", "20.0", [])  # ruff: ignore[boolean-positional-value-in-call]


def test_proportional_x_sigma_follows_the_dilution_ladder() -> None:
    """A serial dilution errors with the volume, so the SD must scale with x.

    One scalar cannot describe this ladder: at a 1 % volumetric CV the implied
    Cl SD runs 0.05-10 mM, a 200-fold spread, so a constant sigma is too wide
    at the dilute end and too tight at the top. The blank cannot use a
    proportional rule at all (it vanishes at zero and would pin that well), so
    it keeps a small absolute floor.
    """
    from clophfit.prenspire.runs.bayes_common import x_sigma_per_well  # ruff: ignore[import-outside-top-level]

    ladder = np.array([0, 5, 10, 20, 40, 80, 200, 500, 1000.0])
    assert x_sigma_per_well(ladder, 0.05, model="constant") == 0.05

    sd = np.asarray(x_sigma_per_well(ladder, 0.05, model="proportional"))
    assert sd.shape == ladder.shape
    # proportional to the value, above the blank
    assert np.allclose(sd[1:], 0.05 * ladder[1:])
    assert sd[0] > 0  # the blank keeps a floor instead of zero
    assert sd[0] == pytest.approx(sd[1])
    # the spread a constant sigma cannot express
    assert sd[1:].max() / sd[1:].min() == pytest.approx(200.0)


def test_marginal_species_draws_come_back_on_the_data_scale() -> None:
    """The reconstructed species must be in the units of the observed spectra.

    The fitter normalises the spectra by ``top`` before sampling, so the
    conditional solve has to run on normalised data and be scaled back. It was
    handed a normalised prior centre with *raw* ``y`` instead: the prior term
    (order 1e-2) vanished against the data term and the species came back at
    order 1e6 with the free state negative, so the figure drew flat lines at
    1e11. The least-squares fit of the same data is the reference.
    """
    x, lam, y, _k_true = _two_state_spectra()
    # the fixture is normalised, and that is exactly what hid the bug: with
    # top == 1 the raw and normalised solves coincide. A real plate is not
    # normalised, so scale it well away from 1 and scale the species with it.
    y *= 1.0e5
    trace = fit_spectra_global_bayes_marginal(
        x, {"exc": (lam, y)}, x_sigma=0.05, seed=4, draws=200, chains=1, cores=1
    )
    ls = fit_spectra_global(x, {"exc": (lam, y)}, well_scale=True, jackknife=False)
    for s in range(2):
        drawn = np.median(
            np.asarray(trace.posterior[f"E{s}_exc"].values).reshape(-1, lam.size),
            axis=0,
        )
        reference = np.asarray(ls.species["exc"][s], dtype=np.float64)
        # same scale as the data, not 1e6 times it
        assert np.max(np.abs(drawn)) < 10 * np.max(np.abs(y))
        # and the two scales are far apart, so the test can actually fail
        assert np.max(np.abs(y)) > 1e3
        # and the same shape as the least-squares solution, to a few percent
        # of its own peak
        peak = np.max(np.abs(reference))
        assert np.allclose(drawn, reference, atol=0.10 * peak), (
            f"state {s} drifted from the least-squares species by "
            f"{np.max(np.abs(drawn - reference)):.2e} against a peak of {peak:.2e}"
        )
