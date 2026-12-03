"""
Clophfit: Fitting of Cl- binding and pH titration curves.

This module provides a comprehensive suite of tools for analyzing titration data,
particularly for chloride binding and pH titration experiments common in biochemistry,
such as those involving fluorescent probes.

Core Functionality:
-------------------
1.  **Data Modeling**: Implements a 1-site binding model suitable for both
    ligand concentration and pH titrations.

2.  **Spectral Data Processing**:
    -   Processes raw spectral data (e.g., from fluorescence spectroscopy).
    -   Offers two methods for data reduction:

        -   Singular Value Decomposition (SVD) to extract the most significant
            spectral component.
        -   Band integration over a specified wavelength range.

3.  **Curve Fitting**: Provides three distinct fitting backends to determine the
    dissociation constant (K) and other parameters:

    -   **Least-Squares (LM)**: Utilizes the `lmfit` library for robust non-linear
        least-squares minimization. Supports iterative reweighting and outlier
        removal.
    -   **Orthogonal Distance Regression (ODR)**: Employs `odrpack` to account
        for uncertainties in both x and y variables, which is crucial when x-values
        (e.g., pH measurements) have errors.
    -   **Bayesian Modeling (PyMC)**: Implements a hierarchical Bayesian model
        using `pymc`. This approach is powerful for:

        -   Quantifying parameter uncertainties as full posterior distributions.
        -   Modeling errors in x-values as latent variables.
        -   Sharing information between multiple experiments (hierarchical fitting)
            to obtain more robust parameter estimates.

4.  **Result Visualization**: Includes extensive plotting functions to visualize:
    -   Raw and processed spectra.
    -   Fitted curves with confidence intervals.
    -   Diagnostic plots for SVD and Bayesian analyses (e.g., corner plots).
"""


# --- Data Structures for Fit Results ---
# TODO: from gemini

from __future__ import annotations

import copy
import logging
import os
import typing

import lmfit  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from lmfit import Parameters
from lmfit.minimizer import Minimizer  # type: ignore[import-untyped]
from matplotlib import figure

from clophfit.fitting.data_structures import DataArray, Dataset
from clophfit.fitting.errors import InsufficientDataError
from clophfit.fitting.models import ACID_SCALE, binding_1site, kd_bounds
from clophfit.fitting.plotting import (
    COLOR_MAP,
    PlotParameters,
    _create_spectra_canvas,
    plot_autovalues,
    plot_autovectors,
    plot_emcee_k_on_ax,
    plot_fit,
    plot_pca,
    plot_spectra,
    plot_spectra_distributed,
)
from clophfit.fitting.utils import (
    OUTLIER_METHODS,
    bonferroni_threshold,
    cap_by_min_keep,
    parse_remove_outliers,
    reweight_from_residuals,
    robust_z_scores,
    studentized_scores,
)

from .data_structures import FitResult, SpectraGlobResults

if typing.TYPE_CHECKING:
    from lmfit.minimizer import MinimizerResult

    from clophfit.clophfit_types import ArrayF, ArrayMask


# --- Globals ---
N_BOOT = 20  # To compute fill_between uncertainty.

EMCEE_STEPS = 1800

logger = logging.getLogger(__name__)


# ---- Helpers ----


def _acid_point(ds: Dataset) -> float:
    """Most acidic nominal x of the dataset (the step the acid factor multiplies)."""
    return float(min(np.min(da.xc) for da in ds.values()))


def _binding_1site_residuals(params: Parameters, ds: Dataset) -> ArrayF:
    """Compute concatenated residuals for multiple datasets for lmfit.

    Optimized version with reduced dictionary lookups and vectorized operations.
    """
    is_ph = ds.is_ph
    K = params["K"].value  # Extract once to avoid repeated access  # ruff: ignore[non-lowercase-variable-in-function]

    # Pre-allocate lists for better performance
    residuals_list: list[ArrayF] = []

    acid = _acid_point(ds) if ACID_SCALE in params else None
    for lbl, da in ds.items():
        # Get parameter values once per label
        S0 = params[f"S0_{lbl}"].value  # ruff: ignore[non-lowercase-variable-in-function]
        S1 = params[f"S1_{lbl}"].value  # ruff: ignore[non-lowercase-variable-in-function]

        # Compute model and residuals in one go
        model = binding_1site(da.x, K, S0, S1, is_ph=is_ph)
        if acid is not None:
            model = np.where(da.x == acid, model * params[ACID_SCALE].value, model)
        weight = 1 / da.y_err if da.y_err.size > 0 else np.ones_like(da.y)
        residuals_list.append(weight * (da.y - model))

    return np.concatenate(residuals_list)


def _outlier_keep_mask(
    ds: Dataset, result: MinimizerResult, remove_outliers: str
) -> ArrayMask:
    """Score residuals and return the keep-mask for the whole dataset.

    Parameters
    ----------
    ds : Dataset
        The dataset that was fitted, in the same order as ``result.residual``.
    result : MinimizerResult
        The fit to screen, supplying residuals and (for ``studentized``) the
        Jacobian.
    remove_outliers : str
        Spec of the form ``"method:threshold:min_keep"``.

    Returns
    -------
    ArrayMask
        Boolean mask over the concatenated points, False where a point is
        rejected.

    Raises
    ------
    ValueError
        If the spec names a method outside :data:`OUTLIER_METHODS`.
    """
    method_name, threshold, min_keep = parse_remove_outliers(remove_outliers)
    if method_name not in OUTLIER_METHODS:
        msg = (
            f"Unknown outlier method {method_name!r}; "
            f"expected one of {sorted(OUTLIER_METHODS)}."
        )
        raise ValueError(msg)
    keep = np.ones(sum(len(da.y) for da in ds.values()), dtype=bool)

    if method_name == "studentized":
        # Leverage is a property of the whole design, so this is scored once
        # over the full residual vector rather than per label.
        jac = getattr(result, "jac", None)
        if jac is None:
            jac = _residual_jacobian(ds, result.params)
        scores, dof = studentized_scores(result.residual, jac)
        cutoff = bonferroni_threshold(len(scores), dof, alpha=threshold)
        start_idx = 0
        for da in ds.values():
            end_idx = start_idx + len(da.y)
            sl = slice(start_idx, end_idx)
            keep[sl] &= ~cap_by_min_keep(scores[sl] > cutoff, scores[sl], min_keep)
            start_idx = end_idx
        return keep

    # MAD: raw residuals, scored per label since the scale differs by channel.
    raw_residuals = _raw_residuals_by_label(ds, result.params)
    start_idx = 0
    for lbl, da in ds.items():
        end_idx = start_idx + len(da.y)
        scores = robust_z_scores(raw_residuals[lbl])
        keep[start_idx:end_idx] &= ~cap_by_min_keep(
            scores > threshold, scores, min_keep
        )
        start_idx = end_idx
    return keep


def _residual_jacobian(ds: Dataset, params: Parameters) -> ArrayF:
    """Finite-difference Jacobian of the weighted residuals w.r.t. varying params.

    ``MinimizerResult.jac`` is only populated when the least-squares solver
    converges, so this recomputes it when that attribute is missing.
    """
    names = [name for name, par in params.items() if par.vary]
    base = _binding_1site_residuals(params, ds)
    jac = np.empty((base.size, len(names)), dtype=float)
    for j, name in enumerate(names):
        shifted = params.copy()
        value = shifted[name].value
        step = 1e-6 * max(abs(value), 1.0)
        shifted[name].set(value=value + step)
        jac[:, j] = (_binding_1site_residuals(shifted, ds) - base) / step
    return jac


def _raw_residuals_by_label(ds: Dataset, params: Parameters) -> dict[str, ArrayF]:
    """Compute unweighted ``y - model`` residuals, keyed by label.

    Outlier screening uses these rather than the weighted residuals lmfit
    minimizes, so that the scale is estimated from the data itself instead of
    from the assumed ``y_err``.
    """
    k = params["K"].value
    acid = _acid_point(ds) if ACID_SCALE in params else None
    out: dict[str, ArrayF] = {}
    for lbl, da in ds.items():
        model = binding_1site(
            da.x,
            k,
            params[f"S0_{lbl}"].value,
            params[f"S1_{lbl}"].value,
            is_ph=ds.is_ph,
        )
        if acid is not None:
            model = np.where(da.x == acid, model * params[ACID_SCALE].value, model)
        out[lbl] = da.y - model
    return out


def _build_params_1site(ds: Dataset, *, acid_scale: bool = False) -> lmfit.Parameters:
    """Initialize lmfit Parameters for a 1-site model from a Dataset.

    Parameters
    ----------
    ds : Dataset
        Labels to fit with one shared K.
    acid_scale : bool
        Also add :data:`ACID_SCALE`, the factor on the most acidic step
        (start 1, bounded to 0.2-2).

    Returns
    -------
    lmfit.Parameters
        K, a plateau pair per label, and the acid factor when requested.

    Raises
    ------
    ValueError
        If *acid_scale* is requested for a ligand titration.
    """
    if acid_scale and not ds.is_ph:
        msg = "acid_scale applies to pH titrations only"
        raise ValueError(msg)
    params = Parameters()
    if ds.is_ph:
        params.add("K", min=3, max=11)
    else:
        lo, hi = kd_bounds(max(float(np.nanmax(da.x)) for da in ds.values()))
        params.add("K", min=lo, max=hi)

    # Pre-allocate numpy array for better performance
    k_initial_guesses = np.empty(len(ds))

    for i, (lbl, da) in enumerate(ds.items()):
        params.add(f"S0_{lbl}", value=da.y[0])
        params.add(f"S1_{lbl}", value=da.y[-1])
        # Vectorized computation of target and halfway point
        target_y = (da.y[0] + da.y[-1]) * 0.5
        halfway_idx = np.argmin(np.abs(da.y - target_y))
        k_initial_guesses[i] = da.x[halfway_idx]

    params["K"].value = np.mean(k_initial_guesses)
    if acid_scale:
        params.add(ACID_SCALE, value=1.0, min=0.2, max=2.0)
    return params


# ---- Weight estimation ----


def weight_da(da: DataArray, *, is_ph: bool) -> bool:
    """Estimate initial weights for a DataArray by fitting it individually.

    The standard error of the residuals from this initial fit is used as
    the uncertainty (``y_err``) for subsequent weighted fits.

    Parameters
    ----------
    da : DataArray
        The data array to be weighted.
    is_ph : bool
        Whether the titration is pH-based.

    Returns
    -------
    bool
        True if the weighting fit was successful, False otherwise.
    """
    ds = Dataset.from_da(da, is_ph=is_ph)
    params = _build_params_1site(ds)
    if len(params) > len(da.y):
        # Not enough data points to fit; assign default error
        da.y_err = np.ones_like(da.xc)
        return False
    mr = lmfit.minimize(_binding_1site_residuals, params, args=(ds,))
    # Calculate residuals SEM
    sem = float(np.std(mr.residual, ddof=1) / np.sqrt(len(mr.residual)))
    da.y_err = np.full_like(da.yc, sem if np.isfinite(sem) and sem > 0 else 1.0)
    return True


def weight_multi_ds_titration(ds: Dataset) -> None:
    """Assign weights to all DataArrays within a Dataset.

    Iterates through each `DataArray` in the `Dataset`, calling `weight_da`
    to estimate `y_err`. For any `DataArray` where weighting fails (e.g., due
    to insufficient data), a fallback error is assigned based on the errors
    from successfully fitted arrays.

    Optimized version with reduced set operations and memory allocations.
    """
    failed_labels = []
    successful_max_yerr = -np.inf

    # Single pass: weight and track failures/successes
    for lbl, da in ds.items():
        if not weight_da(da, is_ph=ds.is_ph):
            failed_labels.append(lbl)
        else:
            # Track maximum error from successful fits
            max_err = np.max(da.y_err).item()
            successful_max_yerr = max(successful_max_yerr, max_err)

    # Assign fallback error to failed labels
    if failed_labels and successful_max_yerr > -np.inf:
        fallback_error = successful_max_yerr * 10
        for lbl in failed_labels:
            ds[lbl].y_err = np.full_like(ds[lbl].xc, fallback_error)


def analyze_spectra(
    spectra: pd.DataFrame, *, is_ph: bool, band: tuple[int, int] | None = None
) -> FitResult:
    """Analyze spectra titration, fit the data, and plot the results.

    This function performs either Singular Value Decomposition (SVD) or
    integrates spectra over a specified band.

    Parameters
    ----------
    spectra : pd.DataFrame
        The DataFrame containing spectra (one spectrum for each column).
    is_ph : bool
        Whether the x-axis represents pH.
    band : tuple[int, int] | None
        If provided, use the 'band' integration method. Otherwise, use 'svd'.

    Returns
    -------
    FitResult
        An object containing the fit results and the summary plot.

    Raises
    ------
    ValueError
        If the band parameters are not in the spectra's index when the band
        method is used.

    Notes
    -----
    Creates plots of spectra, principal component vectors, singular values, fit
    of the first principal component and PCA for SVD; only of spectra and fit
    for Band method.
    """
    y_offset = 1.0
    x = spectra.columns.to_numpy()
    fig, (ax1, ax2, ax3, ax4, ax5) = _create_spectra_canvas()
    plot_spectra(ax1, spectra, PlotParameters(is_ph))
    if band is None:  # SVD
        threshold = int(len(spectra) * 0.5)
        spectra = spectra.dropna(axis=1, thresh=threshold)
        spectra = spectra.dropna(axis=0)
        ddf = spectra.sub(spectra.iloc[:, 0], axis=0)
        u, s, v = np.linalg.svd(ddf.to_numpy(dtype=np.float64))
        ds = Dataset({"default": DataArray(x, v[0, :] + y_offset)}, is_ph=is_ph)
        plot_autovectors(ax2, spectra.index, u)
        plot_autovalues(ax3, s[:])  # don't plot last auto-values?
        plot_pca(ax5, v, x, PlotParameters(is_ph))
        ylabel = "First Principal Component"
        ylabel_color = COLOR_MAP(0)
    else:  # Band integration
        ini, fin = band
        if ini not in spectra.index and fin not in spectra.index:
            msg = f"Band parameters ({ini}, {fin}) are not in the spectra's index."
            raise ValueError(msg)
        y = np.array([
            spectra.iloc[:, i].loc[ini:fin].sum() for i in range(spectra.shape[1])
        ])
        y /= np.abs(y).max() / 10
        ds = Dataset.from_da(DataArray(x, y), is_ph=is_ph)
        ylabel = "Integrated Band Fluorescence"
        ylabel_color = (0.0, 0.0, 0.0, 1.0)

    weight_multi_ds_titration(ds)
    fit_result = fit_binding_glob(ds)
    result = fit_result.result
    mini = fit_result.mini
    fit_params = result.params if result else Parameters()
    plot_fit(ax4, ds, fit_params, nboot=N_BOOT, pp=PlotParameters(is_ph))
    ax4.set_ylabel(ylabel, color=ylabel_color)
    return FitResult(fig, result, mini=mini, dataset=ds)


def analyze_spectra_glob(
    titration: dict[str, pd.DataFrame],
    ds: Dataset,
    dbands: dict[str, tuple[int, int]] | None = None,
) -> SpectraGlobResults:
    """Analyze multi-label spectra visualize the results."""
    _gap_ = 1
    dbands = dbands or {}
    labels_svd = titration.keys() - dbands.keys()
    labels_bands = titration.keys() - labels_svd
    if len(labels_svd) > 1:
        prev_max = 0
        adjusted_list: list[pd.DataFrame] = []
        for lbl in labels_svd:
            spectra_adjusted = titration[lbl].copy()
            spectra_adjusted.index += prev_max - spectra_adjusted.index.min() + _gap_
            prev_max = spectra_adjusted.index.max()
            adjusted_list.append(spectra_adjusted)
        spectra_merged = pd.concat(adjusted_list)
        svd = analyze_spectra(spectra_merged, is_ph=ds.is_ph)
        ds_svd = ds.copy(labels_svd)
        weight_multi_ds_titration(ds_svd)
        f_res = fit_binding_glob(ds_svd)
        fig = _plot_spectra_glob_emcee(titration, ds_svd, f_res)
        gsvd = FitResult(fig, f_res.result, mini=f_res.mini)
    else:
        svd, gsvd = None, None

    if len(labels_bands) > 1:
        ds_bands = ds.copy(labels_bands)
        weight_multi_ds_titration(ds_bands)
        f_res = fit_binding_glob(ds_bands)
        fig = _plot_spectra_glob_emcee(titration, ds_bands, f_res, dbands)
        bands = FitResult(fig, f_res.result, mini=f_res.mini)
    else:
        bands = None

    return SpectraGlobResults(svd, gsvd, bands)


def _plot_spectra_glob_emcee(
    titration: dict[str, pd.DataFrame],
    ds: Dataset,
    f_res: FitResult,
    dbands: dict[str, tuple[int, int]] | None = None,
) -> figure.Figure:
    fig, (ax1, ax2, ax3, ax4, ax5) = _create_spectra_canvas()
    fig.delaxes(ax1)
    fig.delaxes(ax2)
    fig.delaxes(ax3)
    pparams = PlotParameters(ds.is_ph)
    tit_filtered = {k: spec for k, spec in titration.items() if k in ds}
    plot_spectra_distributed(fig, tit_filtered, pparams, dbands)
    fit_params = f_res.result.params if f_res.result else Parameters()
    plot_fit(ax4, ds, fit_params, nboot=N_BOOT, pp=pparams)
    if f_res.mini is not None:
        workers = int(os.environ.get("CLOPHFIT_EMCEE_WORKERS", "4"))
        result_emcee = f_res.mini.emcee(
            steps=EMCEE_STEPS * 3,
            workers=workers,
            burn=100,
            nwalkers=30,
            progress=False,
        )
        plot_emcee_k_on_ax(ax5, result_emcee)
    return fig


# ---- Unified LM fitting function ----


def fit_binding_glob(  # ruff: ignore[too-many-arguments]
    ds: Dataset,
    *,
    method: str = "lm",
    reweight: str | None = None,
    remove_outliers: str | None = None,
    max_iter: int = 15,
    tol: float = 0.01,
    scale_covar: bool = True,
    acid_scale: bool = False,
) -> FitResult:
    r"""Analyze multi-label titration datasets and visualize the results.

    Unified fitting function that supports standard least-squares and robust
    fitting with optional iterative reweighting and outlier detection.

    Parameters
    ----------
    ds : Dataset
        Input dataset with *x*, *y*, and *y_err* for each label.
    method : str
        Fitting method: ``"lm"`` (default) for standard least-squares or
        ``"huber"`` for Huber-loss robust fitting (reduces outlier influence).
    reweight : str | None
        Reweighting strategy to apply **after** each residual evaluation:

        * ``"irls"`` - iteratively reweighted least-squares (uniform
          scale per label from MA-residual).

        Default is ``None`` (no reweighting).
    remove_outliers : str | None
        Outlier-removal specification of the form ``"method:threshold:min_keep"``,
        where *min_keep* is the minimum number of points to retain per label.
        Two methods are available:

        * ``"mad"`` - robust z-score from the median and MAD of the raw
          residuals, scored per label (default threshold 3.5).
        * ``"studentized"`` - externally studentized residuals with a
          Bonferroni-corrected Student-t cutoff, scored over the whole design
          so that leverage is accounted for.  Here *threshold* is the
          family-wise alpha (default 0.05), not a score cutoff.

        The two numbers are on different scales and are not interchangeable.
        Default is ``None``.
    max_iter : int
        Maximum number of iterations for iterative procedures (reweighting).
        Default is 15.
    tol : float
        Convergence tolerance on the reduced chi-squared.  The loop stops when
        the improvement drops below this value.  Default is 0.01.
    scale_covar : bool
        Whether to scale the covariance matrix.  Default is ``True``.
    acid_scale : bool
        pH titrations: multiply every label's model at the most acidic step by
        one free factor (:data:`ACID_SCALE`), for the loss of emission at the
        last acid addition. Default is ``False``.

    Returns
    -------
    FitResult
        An object containing the fit results, plot figure, minimizer, and
        dataset copy.

    Raises
    ------
    InsufficientDataError
        If there are not enough data points for the number of parameters.

    Notes
    -----
    Parameter uncertainties are scaled by :math:`\\sqrt{\\chi^2_\\nu}` via
    lmfit's Minimizer(scale_covar=True), which improves coverage when errors
    are underestimated.

    Residuals returned are WEIGHTED (weight * (observed - predicted)) where
    weight = 1/y_err.  This is appropriate for heteroscedastic data where
    different observations have different uncertainties.
    """
    # Guard the empty case *before* the starts are read off the arrays: a label
    # with no points after the screen used to reach `da.y[0]` and surface as
    # `IndexError: index 0 is out of bounds for axis 0 with size 0`, which the
    # callers' `except InsufficientDataError` could not catch. A band whose
    # every point was dropped is a fit with nothing to fit, not a crash.
    total_len = sum(len(da.y) for da in ds.values())
    if total_len == 0:
        msg = (
            "Not enough data points for the number of parameters: every label is empty."
        )
        raise InsufficientDataError(msg)
    params = _build_params_1site(ds, acid_scale=acid_scale)
    if len(params) > total_len:
        msg = "Not enough data points for the number of parameters."
        raise InsufficientDataError(msg)

    mini = Minimizer(
        _binding_1site_residuals,
        params,
        fcn_args=(ds,),
        scale_covar=scale_covar,
    )
    minimize_kwargs: dict[str, str] = {"method": "least_squares"}
    if method == "huber":
        minimize_kwargs["loss"] = "huber"

    # Iterative reweighting loop
    ds_working: Dataset = ds
    result = mini.minimize(**minimize_kwargs)
    if reweight is not None and result is not None:
        resid_var = result.redchi
        for _i in range(max_iter):
            ds_working = reweight_from_residuals(ds_working, result.residual)

            mini = Minimizer(
                _binding_1site_residuals,
                _build_params_1site(ds_working, acid_scale=acid_scale),
                fcn_args=(ds_working,),
                scale_covar=scale_covar,
            )
            new_res = mini.minimize(**minimize_kwargs)
            if new_res is None or new_res.redchi == 0:
                result = new_res
                break
            if resid_var - new_res.redchi < tol:
                result = new_res
                break
            resid_var = new_res.redchi
            result = new_res

    # Outlier masking
    if remove_outliers is not None and result is not None:
        combined_mask = _outlier_keep_mask(ds_working, result, remove_outliers)
        ds_filtered = copy.deepcopy(ds_working)
        ds_filtered.apply_mask(combined_mask)
        ds_working = ds_filtered
        params = _build_params_1site(ds_working, acid_scale=acid_scale)
        mini = Minimizer(
            _binding_1site_residuals,
            params,
            fcn_args=(ds_working,),
            scale_covar=scale_covar,
        )
        result = mini.minimize(**minimize_kwargs)

    fig = figure.Figure()
    ax = fig.add_subplot(111)
    fit_params = result.params if result else Parameters()
    plot_fit(
        ax, ds_working, fit_params, nboot=N_BOOT, pp=PlotParameters(ds_working.is_ph)
    )
    return FitResult(fig, result, mini=mini, dataset=copy.deepcopy(ds_working))


# ---- Legacy helper ----


# ---- Public API ----

__all__ = [
    "ACID_SCALE",
    # Helpers
    "_binding_1site_residuals",
    "_build_params_1site",
    # Spectral analysis
    "analyze_spectra",
    "analyze_spectra_glob",
    # Fitting
    "fit_binding_glob",
    # Weight estimation
    "weight_da",
    "weight_multi_ds_titration",
]
