"""Core data structures in `clophfit`.

Classes:
--------
- DataArray: Represents matched `x`, `y`, and optional `w` arrays.
- Dataset: Extends `dict` to store `DataArray` as key-value pairs, with optional
  support for pH-specific datasets.
"""

from __future__ import annotations

import copy
import warnings
from collections import UserDict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from uncertainties import ufloat  # type: ignore[import-untyped]

from clophfit.fitting.model_validation import (
    STUDENT_T_NU,
    residuals_from_fit_results,
    residuals_from_multifit,
    robust_likelihood_from_trace,
    robust_settings_from_trace,
)
from clophfit.fitting.models import binding_1site

from .errors import InvalidDataError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    import xarray as xr
    from lmfit import Parameters  # type: ignore[import-untyped]
    from lmfit.minimizer import (  # type: ignore[import-untyped]
        Minimizer,
        MinimizerResult,
    )
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from odrpack import OdrResult

    from clophfit.clophfit_types import ArrayF, ArrayMask


@dataclass
class DataArray:
    """Represent matched `x`, `y`, and optional `w` (weight) arrays.

    Parameters
    ----------
    xc : ArrayF
        x at creation.
    yc : ArrayF
        y at creation.
    x_errc : ArrayF, optional
        x_err at creation.
    y_errc : ArrayF, optional
        y_err at creation.
    """

    xc: ArrayF
    yc: ArrayF
    x_errc: ArrayF = field(init=True, default_factory=lambda: np.array([]))
    y_errc: ArrayF = field(init=True, default_factory=lambda: np.array([]))
    _mask: ArrayMask = field(init=False)

    def __post_init__(self) -> None:
        """Ensure the x and y arrays are of equal length after initialization."""
        self._validate_lengths()
        self._validate_yerrc_lengths()
        self._validate_xerrc_lengths()
        self._mask = ~np.isnan(self.yc)

    def _validate_lengths(self) -> None:
        """Validate that xc and yc have the same length."""
        if len(self.xc) != len(self.yc):
            msg = "Length of 'xc' and 'yc' must be equal."
            raise InvalidDataError(msg)

    def _validate_yerrc_lengths(self) -> None:
        """Validate that xc and wc have the same length."""
        if self.y_errc.size > 0 and len(self.xc) != len(self.y_errc):
            msg = "Length of 'xc' and 'y_errc' must be equal."
            raise InvalidDataError(msg)

    def _validate_xerrc_lengths(self) -> None:
        """Validate that xc and wc have the same length."""
        if self.x_errc.size > 0 and len(self.xc) != len(self.x_errc):
            msg = "Length of 'xc' and 'x_errc' must be equal."
            raise InvalidDataError(msg)

    @property
    def mask(self) -> ArrayMask:
        """Mask."""
        return self._mask

    @mask.setter
    def mask(self, mask: ArrayMask) -> None:
        """Only boolean where yc is not nan are considered."""
        self._mask = mask & ~np.isnan(self.yc)

    def mask_steps(self, steps: Iterable[int]) -> None:
        """Exclude the given step indices from the fit, in place.

        Masks positions in the original (unmasked) array while preserving any
        existing mask. Out-of-range indices are ignored.

        Parameters
        ----------
        steps : Iterable[int]
            Step indices to mask out (e.g. ``[0, 6]`` for the pH extremes).
        """
        m = self.mask.copy()
        for s in steps:
            if 0 <= int(s) < m.size:
                m[int(s)] = False
        self.mask = m

    @property
    def x(self) -> ArrayF:
        """Masked x."""
        return self.xc[self.mask]

    @property
    def y(self) -> ArrayF:
        """Masked y."""
        return self.yc[self.mask]

    @property
    def y_err(self) -> ArrayF:
        """Masked y_err."""
        if self.y_errc.size == 0:
            self.y_errc = np.ones_like(self.yc, dtype=np.float64)
        return self.y_errc[self.mask]

    @y_err.setter
    def y_err(self, y_errc: ArrayF) -> None:
        """Set y_err and validate its length."""
        if y_errc.ndim == 0:
            y_errc = np.ones_like(self.yc, dtype=np.float64) * float(y_errc)
        self.y_errc = y_errc
        self._validate_yerrc_lengths()

    @property
    def x_err(self) -> ArrayF:
        """Masked x_err.

        NB: absent x errors materialize as +-1 - the ODR and MCMC paths
        weight and prior off that. Whether an array genuinely exists is
        ``x_errc.size``; figures must gate on that, not on this property,
        or x-error-free spectra draw caplines a full unit off every point.
        """
        if self.x_errc.size == 0:
            self.x_errc = np.ones_like(self.xc, dtype=np.float64)
        return self.x_errc[self.mask]

    @x_err.setter
    def x_err(self, x_errc: ArrayF) -> None:
        """Set x_err and validate its length."""
        if x_errc.ndim == 0:
            x_errc = np.ones_like(self.xc, dtype=np.float64) * float(x_errc)
        self.x_errc = x_errc
        self._validate_xerrc_lengths()


class Dataset(UserDict[str, DataArray]):
    """A dictionary-like container for storing `DataArray`.

    Parameters
    ----------
    data : dict[str, DataArray]
        Maps keys to `DataArray` instances.
    is_ph : bool
    """

    is_ph: bool = False
    """Indicates whether `x` values represent pH. Default is False."""

    def __init__(self, data: dict[str, DataArray], *, is_ph: bool = False) -> None:
        super().__init__(data or {})
        self.is_ph = is_ph

    def __repr__(self) -> str:  # pragma: no cover - formatting utility
        """Readable, concise summary of the dataset with rounded values."""

        def _fmt_arr(
            a: list[float] | np.ndarray, max_items: int = 6, prec: int = 3
        ) -> str:
            arr = np.asarray(a)
            if arr.size == 0:
                return "[]"
            # Numeric rounding for float/int
            if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(
                arr.dtype, np.integer
            ):
                arr = np.round(arr.astype(float), prec)

                def fmt(v: float) -> str:
                    return f"{v:g}"

            if arr.size <= max_items:
                return "[" + ", ".join(fmt(v) for v in arr.tolist()) + "]"
            head = arr[: max_items - 2].tolist()
            tail = arr[-2:].tolist()
            return (
                "["
                + ", ".join(fmt(v) for v in head)
                + ", ..., "
                + ", ".join(fmt(v) for v in tail)
                + "]"
            )

        def _fmt_mask(m: ArrayMask, max_items: int = 12) -> str:
            if m.size == 0:
                return "[]"
            arr = m.astype(int)
            if arr.size <= max_items:
                return "[" + ", ".join(str(int(v)) for v in arr.tolist()) + "]"
            head = arr[: max_items - 2].tolist()
            tail = arr[-2:].tolist()
            return (
                "["
                + ", ".join(str(int(v)) for v in head)
                + ", ..., "
                + ", ".join(str(int(v)) for v in tail)
                + "]"
            )

        header = f"Dataset(is_ph={self.is_ph})"
        if len(self) == 0:
            return header
        lines = [header]
        for lbl, da in self.items():
            try:
                lines.extend((
                    f"  - {lbl}:",
                    f"        x={_fmt_arr(getattr(da, 'xc', np.array([])))}",
                    f"        y={_fmt_arr(getattr(da, 'yc', np.array([])))}",
                    f"        mask={_fmt_mask(da.mask)}",
                    f"        x_err={_fmt_arr(getattr(da, 'x_errc', np.array([])))}",
                    f"        y_err={_fmt_arr(getattr(da, 'y_errc', np.array([])))}",
                ))
            except Exception:  # ruff: ignore[blind-except] - never crash on repr
                lines.append(f"  - {lbl}: <unavailable>")
        return "\n".join(lines)

    @classmethod
    def from_da(
        cls, da: DataArray | list[DataArray], *, is_ph: bool = False
    ) -> Dataset:
        """Alternative constructor to create Dataset from a list of DataArray.

        Parameters
        ----------
        da : DataArray | list[DataArray]
            The DataArray objects to populate the dataset.
        is_ph : bool
            Indicate if x values represent pH (default is False).

        Returns
        -------
        Dataset
            The constructed Dataset object.
        """
        if not da:
            return cls({})
        if isinstance(da, list):
            data = {str(i): da_item for i, da_item in enumerate(da)}
        elif isinstance(da, DataArray):
            data = {"default": da}
        return cls(data, is_ph=is_ph)

    def apply_mask(self, combined_mask: ArrayMask) -> None:
        """Correctly distribute and apply the combined mask across all DataArrays.

        Parameters
        ----------
        combined_mask : ArrayMask
            Boolean array where True keeps the data point, and False masks it out.

        Raises
        ------
        ValueError
            If the length of the combined_mask does not match the total number of data points.
        """
        if combined_mask.size != sum(len(da.y) for da in self.values()):
            msg = "Length of combined_mask must match the total number of data points."
            raise ValueError(msg)
        start_idx = 0
        for da in self.values():
            end_idx = start_idx + len(da.y)
            da.mask[da.mask] &= combined_mask[start_idx:end_idx]
            start_idx = end_idx

    def mask_label_steps(self, label: str, steps: Iterable[int]) -> None:
        """Exclude step indices for one label's DataArray, in place.

        Drops a known-bad measurement region on a single channel without
        touching the others — e.g. the extreme-pH endpoints on a noisy,
        boosted-gain label::

            ds.mask_label_steps("1", [0, 6])

        Parameters
        ----------
        label : str
            Label key into the dataset.
        steps : Iterable[int]
            Step indices to mask out.

        Raises
        ------
        KeyError
            If *label* is not present in the dataset.
        """
        if label not in self:
            msg = f"Label {label!r} not in dataset; have {list(self)}."
            raise KeyError(msg)
        self[label].mask_steps(steps)

    def copy(self, keys: list[str] | set[str] | None = None) -> Dataset:
        """Return a copy of the Dataset.

        If keys are provided, only data associated with those keys are copied.

        Parameters
        ----------
        keys : list[str] | set[str] | None
            List of keys to include in the copied dataset. If None (default),
            copies all data.

        Returns
        -------
        Dataset
            A copy of the dataset.

        Raises
        ------
        KeyError
            If a provided key does not exist in the Dataset.
        """
        if keys is None:
            return copy.deepcopy(self)
        copied = Dataset({}, is_ph=self.is_ph)
        for key in keys:
            if key in self:
                copied[key] = copy.deepcopy(self[key])
            else:
                msg = f"No such key: '{key}' in the Dataset."
                raise KeyError(msg)
        return copied

    def clean_data(self, n_params: int) -> None:
        """Remove too small datasets."""
        for key in list(
            self.keys()
        ):  # list() is used to avoid modifying dict during iteration
            if n_params > len(self[key].y):
                warnings.warn(
                    f"Removing key '{key}' from Dataset: number of parameters "
                    f"({n_params}) exceeds number of data points ({len(self[key].y)}).",
                    stacklevel=2,
                )
                del self[key]

    def concatenate_data(self) -> tuple[ArrayF, ArrayF, ArrayF, ArrayF]:
        """Concatenate x, y, x_err, and y_err across all datasets.

        Optimized version with pre-allocation for better memory efficiency.
        """
        if not self:
            # Return empty arrays for empty dataset
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty, empty

        # Pre-calculate total length for efficient allocation
        total_length = sum(len(v.y) for v in self.values())

        # Pre-allocate arrays
        x_data = np.empty(total_length, dtype=np.float64)
        y_data = np.empty(total_length, dtype=np.float64)
        x_err = np.empty(total_length, dtype=np.float64)
        y_err = np.empty(total_length, dtype=np.float64)

        # Fill arrays using slicing instead of concatenation
        offset = 0
        for v in self.values():
            length = len(v.y)
            end_idx = offset + length
            x_data[offset:end_idx] = v.x
            y_data[offset:end_idx] = v.y
            x_err[offset:end_idx] = v.x_err
            y_err[offset:end_idx] = v.y_err
            offset = end_idx

        return x_data, y_data, x_err, y_err

    def export(self, filep: str | Path) -> None:
        """Export this dataset into a csv file."""
        fp = Path(filep)
        for lbl, da in self.items():
            data: dict[str, ArrayF | ArrayMask] = {"xc": da.xc, "yc": da.yc}
            if da.x_errc.size > 0:
                data["x_errc"] = da.x_errc
            if da.y_errc.size > 0:
                data["y_errc"] = da.y_errc
            data["mask"] = da.mask
            pd.DataFrame(data).to_csv(fp.with_stem(f"{fp.stem}_{lbl}"), index=False)

    def plot(
        self,
        *,
        title: str | None = None,
        ax: Axes | None = None,
        colors: dict[str, str] | None = None,
    ) -> Figure:
        """Plot the dataset with error bars.

        Parameters
        ----------
        title : str | None
            Plot title.
        ax : Axes | None
            Axes to plot on. If None, creates a new figure.
        colors : dict[str, str] | None
            Optional dictionary mapping labels to matplotlib color strings.
            Defaults to {"1": "tab:blue", "2": "tab:orange", "0": "tab:blue"}.

        Returns
        -------
        Figure
            The figure containing the plot.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            fig = cast("Figure", ax.get_figure())

        if colors is None:
            colors = {"1": "tab:blue", "2": "tab:orange", "0": "tab:blue"}

        for label, da in self.items():
            color = colors.get(label)
            ax.errorbar(
                da.x,
                da.y,
                yerr=da.y_err,
                xerr=da.x_err if da.x_errc.size > 0 else False,
                fmt="o",
                label=f"{label} data",
                color=color,
                capsize=3,
                alpha=0.8,
            )
            # Plot masked points
            if not np.all(da.mask):
                ax.plot(
                    da.xc[~da.mask],
                    da.yc[~da.mask],
                    "x",
                    color=color,
                    markersize=10,
                    alpha=0.5,
                    label=f"{label} masked",
                )
        ax.set_xlabel("pH" if self.is_ph else "[Cl] (mM)")
        ax.set_ylabel("Signal")
        if title:
            ax.set_title(title)
        ax.legend(loc="best", fontsize="small")
        ax.grid(visible=True, alpha=0.3)
        return fig


# --- Data Structures for Fit Results ---
@dataclass
class _Result:
    """Expose lmfit-like attributes."""

    params: Parameters
    residual: ArrayF = field(default_factory=lambda: np.array([]))
    redchi: float = 0.0
    success: bool = True


class _ResidualSettings(NamedTuple):
    """Resolved settings for building a canonical residual table."""

    binding_function: Callable[..., object]
    robust: bool
    student_t_nu: float
    residual_likelihood: str | None


class ResidualsMixin:
    """Shared canonical-residual accessor for fit-result containers.

    Subclasses must implement :meth:`residual_table`. They may add extra
    keyword-only parameters to it (``FitResult`` adds ``well``).
    """

    @cached_property
    def residuals(self) -> pd.DataFrame:
        """Canonical per-observation residual table for this fit.

        Lazily computed, cached, and returned in the schema shared across the
        package (``clophfit.fitting.model_validation.RESIDUAL_TABLE_COLUMNS``:
        ``raw_res``, ``yhat``, ``sigma``, ``std_res``, …). Robustness is
        auto-detected. Use :meth:`residual_table` to override the model or the
        robust settings.
        """
        return self.residual_table()

    def residual_table(self) -> pd.DataFrame:
        """Compute the canonical residual table. Implemented by subclasses."""
        raise NotImplementedError

    @staticmethod
    def _resolve_residual_settings(
        trace: object,
        *,
        binding_function: Callable[..., object] | None = None,
        robust: bool | None = None,
        student_t_nu: float | None = None,
    ) -> _ResidualSettings:
        """Resolve model and standardization settings for a residual table.

        Parameters
        ----------
        trace : object
            PyMC trace to auto-detect robustness from, or ``None`` for a
            classical fit (which resolves to Normal standardization).
        binding_function : Callable[..., object] | None
            Model evaluated for ``yhat``; defaults to ``binding_1site``.
        robust : bool | None
            Force the Student-t standardization of ``std_res``. ``None``
            auto-detects from *trace*.
        student_t_nu : float | None
            Student-t degrees of freedom. ``None`` uses the detected/default.

        Returns
        -------
        _ResidualSettings
            The resolved binding function, robust flag, nu, and likelihood label.
        """
        bfunc = binding_1site if binding_function is None else binding_function
        residual_likelihood: str | None = None
        if robust is None:
            residual_likelihood = robust_likelihood_from_trace(trace)
            robust, detected_nu = robust_settings_from_trace(trace)
            if student_t_nu is None:
                student_t_nu = detected_nu
        if student_t_nu is None:
            student_t_nu = STUDENT_T_NU
        return _ResidualSettings(bfunc, robust, student_t_nu, residual_likelihood)


@dataclass
class FitResult(ResidualsMixin):
    """Result container of a fitting procedure."""

    figure: Figure | None = None
    """Matplotlib figure visualizing the fit, if generated."""
    result: MinimizerResult | _Result | None = None
    """Backend-agnostic fit result exposing a .params attribute along with
    residual, redchi, and success fields (as in lmfit). For lmfit this is a
    MinimizerResult."""
    mini: Minimizer | None = None
    """The lmfit ``Minimizer`` object (for ``conf_interval``, ``emcee``,
    ``userargs``). ``None`` for non-lmfit backends."""
    trace: xr.DataTree | None = None
    """The PyMC posterior trace. ``None`` for non-PyMC backends."""
    odr: OdrResult | None = None
    """The odrpack output (``res_var``, outlier detection). ``None`` for
    non-ODR backends."""
    dataset: Dataset | None = None
    """Dataset used for the fit (typically a deep copy of the input dataset)."""

    def pprint(self) -> str:
        """Provide a brief summary of the fit, focusing on the K value."""
        if not self.result or "K" not in self.result.params:
            return "Fit result is invalid or does not contain a 'K' parameter."
        k_param = self.result.params["K"]
        k_val = k_param.value
        k_err = k_param.stderr
        if k_err:
            k_ufloat = ufloat(k_val, k_err)
            return f"K = {k_ufloat:.2u}"
        return f"K = {k_val:.3g} (no uncertainty available)"

    def is_valid(self) -> bool:
        """Whether a figure, a result, and at least one backend object exist."""
        return (
            self.figure is not None
            and self.result is not None
            and (
                self.mini is not None or self.trace is not None or self.odr is not None
            )
        )

    def residual_table(
        self,
        *,
        binding_function: Callable[..., object] | None = None,
        robust: bool | None = None,
        student_t_nu: float | None = None,
        outlier_threshold: float = 3.0,
        well: str = "",
    ) -> pd.DataFrame:
        """Compute the canonical residual table with explicit settings.

        Parameters
        ----------
        binding_function : Callable[..., object] | None
            Model to evaluate the prediction; defaults to ``binding_1site``.
        robust : bool | None
            Force the robust standardization of ``std_res``. ``None``
            auto-detects from the trace.
        student_t_nu : float | None
            Student-t degrees of freedom for the robust score. ``None`` uses the
            detected/default value.
        outlier_threshold : float
            Threshold for the ``is_residual_outlier`` flag.
        well : str
            Value placed in the ``well`` column (single-fit label).

        Returns
        -------
        pd.DataFrame
            The canonical residual table (see :attr:`residuals`).
        """
        settings = self._resolve_residual_settings(
            self.trace,
            binding_function=binding_function,
            robust=robust,
            student_t_nu=student_t_nu,
        )
        return residuals_from_fit_results(
            {well: self},
            trace_id="",
            binding_function=settings.binding_function,
            robust=settings.robust,
            student_t_nu=settings.student_t_nu,
            outlier_threshold=outlier_threshold,
            trace=self.trace,
            residual_likelihood=settings.residual_likelihood,
        )


@dataclass
class MultiFitResult(ResidualsMixin):
    """Container for multi-well Bayesian results.

    Parameters
    ----------
    trace : xr.DataTree
        Shared PyMC trace from the multi-well fit.
    results : dict[str, FitResult]
        Per-well fit results reconstructed from the shared trace.
    """

    trace: xr.DataTree
    results: dict[str, FitResult]

    def __getattr__(self, name: str) -> object:
        """Delegate trace attributes for convenient compatibility."""
        return getattr(self.trace, name)

    def residual_table(
        self,
        *,
        binding_function: Callable[..., object] | None = None,
        robust: bool | None = None,
        student_t_nu: float | None = None,
        outlier_threshold: float = 3.0,
    ) -> pd.DataFrame:
        """Compute the canonical multi-well residual table with explicit settings.

        Parameters
        ----------
        binding_function : Callable[..., object] | None
            Model to evaluate; defaults to ``binding_1site``.
        robust : bool | None
            Force robust standardization of ``std_res`` (``None`` auto-detects).
        student_t_nu : float | None
            Student-t degrees of freedom (``None`` uses detected/default).
        outlier_threshold : float
            Threshold for the ``is_residual_outlier`` flag.

        Returns
        -------
        pd.DataFrame
            The canonical residual table (see :attr:`residuals`).
        """
        settings = self._resolve_residual_settings(
            self.trace,
            binding_function=binding_function,
            robust=robust,
            student_t_nu=student_t_nu,
        )
        return residuals_from_multifit(
            self,
            trace_id="",
            binding_function=settings.binding_function,
            robust=settings.robust,
            student_t_nu=settings.student_t_nu,
            outlier_threshold=outlier_threshold,
            residual_likelihood=settings.residual_likelihood,
        )


@dataclass
class SpectraGlobResults:
    """A dataclass representing the results of both svd and bands fits."""

    svd: FitResult | None = field(default=None)
    """The `FitResult` object representing the outcome of the concatenated svd
    fit, or `None` if the svd fit was not performed."""
    gsvd: FitResult | None = field(default=None)
    """The `FitResult` object representing the outcome of the global svd fit,
    or `None` if the svd fit was not performed."""
    bands: FitResult | None = field(default=None)
    """The `FitResult` object representing the outcome of the bands fit, or
    `None` if the bands fit was not performed."""


# Smallest variance the weighting can divide by without overflowing; the point
# is to exclude zero, not to impose a scale.
_VAR_FLOOR = 1e-12


def compute_noise_variance(
    y: ArrayF,
    sigma_floor: float | ArrayF,
    gain: float = 1.0,
    alpha: float = 0.0,
) -> ArrayF:
    r"""Compute heteroscedastic noise variance from detector physics.

    ``var = floor^2 + gain * max(y, 0) + (alpha * y)^2``

    Parameters
    ----------
    y : ArrayF
        Signal values.
    sigma_floor : float | ArrayF
        Baseline noise floor (scalar or per-point array).
    gain : float
        Poisson shot-noise scaling factor.  Pass ``0`` to disable the
        Poisson term entirely.
    alpha : float
        Proportional error coefficient.  Pass ``0`` to disable the
        proportional term.

    Returns
    -------
    ArrayF
        Variance array, clipped only away from zero so downstream weighting
        cannot divide by it.

    Notes
    -----
    The clip used to be at ``1.0``, which silently discarded any genuine
    variance below it. A read-noise floor under one count is ordinary on the
    second label -- measured floors here run from 0.17 to 4.04 -- so on seven
    of eleven plates the returned sigma was 1.0 rather than the floor, an
    inflation of up to 5.9x that no diagnostic reported. The clip exists to
    avoid division by zero, and for that a tiny positive number suffices.
    """
    floor_val = np.asarray(sigma_floor, dtype=float)
    poisson = gain * np.maximum(y, 0.0)
    var = floor_val**2 + poisson + (alpha * y) ** 2
    return np.asarray(np.maximum(_VAR_FLOOR, var), dtype=np.float64)


@dataclass(frozen=True)
class NoiseModelParams:
    """Noise model parameters for a single label.

    Attributes
    ----------
    sigma_floor : float
        Baseline read-noise floor.
    gain : float
        Poisson shot-noise scaling factor.  Pass ``0`` to disable the
        Poisson term.
    alpha : float
        Proportional error coefficient.  Pass ``0`` to disable the
        proportional term.
    sigma_ph : float
        pH-pipetting noise (std dev in pH units).  Pass ``0`` to
        disable the pH-dependent term.
    """

    sigma_floor: float
    gain: float = 0.0
    alpha: float = 0.0
    sigma_ph: float = 0.0

    def compute_y_err(
        self,
        y: ArrayF,
        dS_dph: ArrayF | None = None,  # ruff: ignore[invalid-argument-name]
    ) -> ArrayF:
        """Compute per-point error from the noise model.

        ``sigma = sqrt(floor^2 + gain * max(y, 0) + (alpha * y)^2 + (sigma_ph * dS/dpH)^2)``

        Parameters
        ----------
        y : ArrayF
            Signal values.
        dS_dph : ArrayF | None
            Per-point derivative ``∂S/∂pH``.  If ``None`` (or
            *sigma_ph* is 0), the pH-dependent term is disabled.

        Returns
        -------
        ArrayF
            Per-point error estimate.
        """
        var = compute_noise_variance(y, self.sigma_floor, self.gain, self.alpha)
        if self.sigma_ph > 0 and dS_dph is not None:
            var += (self.sigma_ph * dS_dph) ** 2
        return np.sqrt(var)


class PlateNoiseModel(UserDict[str, NoiseModelParams]):
    """Container for noise parameters of all labels on a plate.

    Behaves like a dictionary mapping label names to NoiseModelParams,
    but provides convenient properties to extract individual parameters
    and apply the noise model to a Dataset.
    """

    @property
    def sigma_floor(self) -> dict[str, float]:
        """The baseline noise floor per label."""
        return {lbl: params.sigma_floor for lbl, params in self.data.items()}

    @property
    def gain(self) -> dict[str, float]:
        """The Poisson shot-noise scaling factor per label."""
        return {lbl: params.gain for lbl, params in self.data.items()}

    @property
    def alpha(self) -> dict[str, float]:
        """The proportional error coefficient per label."""
        return {lbl: params.alpha for lbl, params in self.data.items()}

    def apply_to(
        self,
        ds: Dataset,
        slopes: dict[str, ArrayF] | None = None,
    ) -> Dataset:
        """Apply noise model to a single Dataset in-place on a deep copy.

        Parameters
        ----------
        ds : Dataset
            Dataset to update.
        slopes : dict[str, ArrayF] | None
            Per-label ``∂S/∂pH`` arrays.  If *sigma_ph* > 0 on any
            label, these are required for the pH-dependent term.

        Returns
        -------
        Dataset
            Deep copy of *ds* with ``y_errc`` assigned from this noise model.
        """
        updated_ds = copy.deepcopy(ds)
        for lbl, da in updated_ds.items():
            if lbl in self.data:
                ds_dph = slopes.get(lbl) if slopes else None
                da.y_errc = self.data[lbl].compute_y_err(da.yc, ds_dph)
        return updated_ds

    def apply_to_plate(
        self,
        datasets: dict[str, Dataset],
        plate_slopes: dict[str, dict[str, ArrayF]] | None = None,
    ) -> dict[str, Dataset]:
        """Apply noise model to every Dataset in a plate.

        Parameters
        ----------
        datasets : dict[str, Dataset]
            Plate datasets keyed by well.
        plate_slopes : dict[str, dict[str, ArrayF]] | None
            Per-well per-label ``∂S/∂pH`` arrays, keyed ``[well][label]``.
            Required if *sigma_ph* > 0 on any label.

        Returns
        -------
        dict[str, Dataset]
            New dict with the noise model applied to each dataset.
        """
        return {
            well: self.apply_to(
                ds, slopes=plate_slopes.get(well) if plate_slopes else None
            )
            for well, ds in datasets.items()
        }
