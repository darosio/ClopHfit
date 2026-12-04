"""Whole-spectrum global fit of a two-state titration (variable projection).

A titration of a two-state probe measured as spectra obeys a bilinear model: every spectrum is a
mixture of two species spectra weighted by the fraction of each state,

    Y_j(lambda, w) = E_j0(lambda) (1 - f(x_w)) + E_j1(lambda) f(x_w),

for each label (scan) j, well w and titrant value x_w, with f the single-site binding fraction
(Henderson-Hasselbalch for pH). Given K (and optionally the Hill slope), the species spectra are
the solution of a linear least-squares problem, so they are eliminated (variable projection,
Golub & Pereyra 1973) and only K is fitted nonlinearly. This joins the two older readouts:

- band averaging (:mod:`clophfit.prenspire.bands`) uses a few windows with a shared K;
- SVD (:func:`clophfit.fitting.core.analyze_spectra`) projects on one principal component.

Here every wavelength of every label enters, each label weighted by its own residual variance, and
the fitted species spectra are returned so that they can be checked against the expected neutral
and anionic chromophore spectra. When pure-state reference spectra are known, fixing E turns the
fit into the classical unmixing of the 1995 SPETTRI programs.

Neighbouring wavelengths of one spectrum share their errors (pipetting, lamp and gain drift act on
the whole spectrum), so the covariance from the Jacobian treats far too many points as independent.
The standard error reported is therefore the delete-one-well jackknife, with the naive value kept
for comparison.

The species spectra are not principal components: for each trial K the fractions C(K) are fixed and
E is the ordinary least-squares solution of Y = C E (with the per-well amplitude, alternating with
it). SVD enters only as a diagnostic, on the residual matrix.

``acid_state`` adds a third state with its own pK below K. On the IBF plates it is not supported:
the well amplitudes are low (median 0.90) in each plate's most acidic column whatever its pH (5.1-5.8),
while on ten-column plates pH 5.4 and 4.7 are not dim; only below pH ~4.5 do they collapse
(denaturation). That points to the last titration step rather than a protonation equilibrium, so the
default stays two states with a per-well amplitude, which keeps K within 0.02 pH (median) of the fit
without that column and limits the shift on a denatured plate to 0.13 pH (1.34 without it).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import pymc as pm  # type: ignore[import-untyped]
import pytensor.tensor as pt
import xarray as xr
from scipy.constants import R
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.special import logsumexp
from scipy.stats import chi2

from clophfit.clophfit_types import ArrayF
from clophfit.fitting.bayes import XPool, create_x_true_pooled
from clophfit.fitting.bayes_config import NUTS_SAMPLER
from clophfit.fitting.models import binding_1site, kd_bounds
from clophfit.fitting.thermo import vanthoff_weights

SpeciesInit = Literal["edges", "iterated", "prefit"]

if TYPE_CHECKING:
    from collections.abc import Sequence

    import arviz as az  # type: ignore[import-untyped]
    from numpy.typing import ArrayLike


_GRID_POINTS = 61
_MIN_BASIS = 8  # a cubic spline basis needs a handful of coefficients to bend
_DELTA_MIN, _DELTA_MAX = 0.3, 6.0
_WEIGHT_PASSES = 3
_AMPLITUDE_ITERATIONS = 50
_AMPLITUDE_TOL = 1e-7
_MIN_GLOBAL_WELLS = 4
_MIN_GLOBAL_TEMPS = 2
#: Prior SD of a free per-temperature constant, in pH (pKa) or log10 Kd units.
#: Weak on purpose: it centres the sampler on that temperature's least-squares
#: K so a two-temperature pair does not wander apart while it explores, and it
#: lets the data move K where the data disagree.
_FREE_K_SD = 1.0


@dataclass(frozen=True)
class SpectralFit:
    """Result of :func:`fit_spectra_global`.

    Attributes
    ----------
    K : float
        pKa (pH titration) or Kd (ligand titration).
    se : float
        Delete-one-well jackknife standard error of K.
    se_naive : float
        Standard error from the Jacobian, treating every wavelength as independent (too small).
    hill : float
        Hill slope (1 unless fitted).
    k_acid, se_acid : float
        pK2 of the acid state and its jackknife error (nan without ``acid_state``).
    species : dict[str, ArrayF]
        Per label, the species spectra, shape (n_states, n_lambda), in the order of
        :func:`~clophfit.fitting.models.binding_1site`'s S0 and S1: for pH the deprotonated
        (basic) then the protonated (acidic) state, then the acid state if fitted; for a ligand the
        free then the bound state.
    wavelengths : dict[str, ArrayF]
        Per label, the wavelengths used.
    rms : dict[str, float]
        Per label, the residual root-mean-square (the label's weight is its inverse square).
    residual_sv : ArrayF
        Singular values of the weighted residual matrix (wells x all wavelengths). A first value
        well above the others points to a third species or a drift the two-state model misses.
    n_wells : int
        Wells used.
    well_scale : ArrayF
        Fitted per-well amplitudes (all 1 unless ``well_scale`` was requested).
    kept : np.ndarray
        Wells kept by the well screen, all True when it was off.
    residuals : dict[str, ArrayF]
        Per label, the wavelength-by-well residual matrix
        ``E_s(lambda, w) = F_s_obs(lambda, w) - F_s_model(lambda, w)``, shape
        ``(n_lambda, n_wells)``.
    well_rms : dict[str, ArrayF]
        Per label, the per-well root-mean-square residual trace across
        wavelengths, ``R_s(w) = sqrt(mean_lambda E_s(lambda, w)**2)``, shape
        ``(n_wells,)``.
    sigma : dict[str, float]
        Per label, the residual scale the fit used, so a consumer can standardize
        ``residuals`` (``z = E_s / sigma_s``) and run the tests in
        :mod:`clophfit.fitting.residual_tests` on it.
    se_boot : float
        Well-cluster bootstrap standard error of K (resampling entire wells
        with all their scans and wavelengths kept together; ``nan`` when
        ``n_boot == 0``).
    ci_boot : tuple[float, float]
        95 % percentile interval ``(q025, q975)`` from the well-cluster
        bootstrap (``(nan, nan)`` when ``n_boot == 0``).
    """

    K: float
    se: float
    se_naive: float
    hill: float
    k_acid: float
    se_acid: float
    species: dict[str, ArrayF]
    wavelengths: dict[str, ArrayF]
    rms: dict[str, float]
    residual_sv: ArrayF
    n_wells: int
    well_scale: ArrayF
    kept: np.ndarray
    """Wells kept by the well screen, all True when it was off."""
    residuals: dict[str, ArrayF]
    well_rms: dict[str, ArrayF]
    sigma: dict[str, float]
    se_boot: float = np.nan
    ci_boot: tuple[float, float] = (np.nan, np.nan)


@dataclass(frozen=True)
class GlobalVanthoffFit:
    """Shared thermodynamic fit to temperature-specific whole spectra."""

    a: float
    b: float
    se_a: float
    se_b: float
    k_by_temp: dict[str, tuple[float, float]]
    fits: dict[str, SpectralFit]
    dh_j_mol: float
    ds_j_molk: float


_VanthoffGroup = tuple[
    str, ArrayF, Mapping[str, tuple[ArrayF, ArrayF]], bool, SpectralFit
]


def _vanthoff_groups(
    groups: Mapping[str, _VanthoffGroup],
) -> bool:
    """Validate a van't Hoff group set and report whether it is a pH titration."""
    if len({group[0] for group in groups.values()}) < _MIN_GLOBAL_TEMPS:
        msg = "a global van't Hoff fit needs at least two temperatures"
        raise ValueError(msg)
    if len({group[3] for group in groups.values()}) != 1:
        msg = "a global van't Hoff fit cannot mix pH and ligand axes"
        raise ValueError(msg)
    return next(iter(groups.values()))[3]


def _vanthoff_coordinates(
    groups: Mapping[str, _VanthoffGroup],
    temperatures: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], float]:
    """Per-temperature 1000/T coordinate and its centre (the mean temperature).

    ``temperatures`` maps a group's setpoint label to the temperature the chamber
    actually settled at, which is what the van't Hoff axis needs; the label itself
    stays the setpoint, because that is what the note names and what every table
    keys on. Without it the label is used, which is right only when the chamber
    reached its setpoint.
    """
    values = {
        temp: 1000.0 / ((temperatures or {}).get(temp, float(temp)) + 273.15)
        for temp, *_ in groups.values()
    }
    center = float(np.mean(list(values.values())))
    return {temp: value - center for temp, value in values.items()}, center


def _vanthoff_start(
    groups: Mapping[str, _VanthoffGroup],
    coordinate: Mapping[str, float],
    *,
    is_ph: bool,
) -> tuple[float, float]:
    """Least-squares (intercept, slope) of the initial K against temperature."""
    start_pk = {
        temp: (fit.K if is_ph else float(np.log10(fit.K)))
        for temp, _x, _spectra, _kind, fit in groups.values()
    }
    temps = sorted(start_pk, key=float)
    slope, intercept = np.polyfit(
        [coordinate[temp] for temp in temps],
        [start_pk[temp] for temp in temps],
        deg=1,
    )
    return float(intercept), float(slope)


def _vanthoff_free_k_centre(
    groups: Mapping[str, _VanthoffGroup],
    temp: str,
    *,
    is_ph: bool,
) -> float:
    """Return that temperature's own least-squares K, in log10 units."""
    for group_temp, _x, _spectra, _kind, fit in groups.values():
        if group_temp == temp:
            k = float(fit.K)
            return k if is_ph else float(np.log10(k))
    msg = f"no group carries temperature {temp!r}"
    raise ValueError(msg)


def _vanthoff_thermo(
    a: float,
    b: float,
    center: float,
    *,
    is_ph: bool,
) -> tuple[float, float]:
    """DH [J/mol] and dS [J/(mol K)] of ``pk = a + b * (1000/T - center)``."""
    sign = 1.0 if is_ph else -1.0
    dh = sign * np.log(10.0) * R * b * 1000.0
    ds = -sign * np.log(10.0) * R * (a - b * center)
    return float(dh), float(ds)


def fit_spectra_vanthoff_global(
    groups: Mapping[str, _VanthoffGroup],
    *,
    well_scale: bool = True,
    temperatures: Mapping[str, float] | None = None,
) -> GlobalVanthoffFit:
    """Jointly fit whole-spectrum titrations with one van't Hoff relation.

    Species spectra are projected separately for each temperature, while the
    thermodynamic coefficients are shared across all temperatures. With
    ``well_scale=False``, the fit uses absolute signal amplitudes to identify K;
    with ``well_scale=True``, each well gets a free amplitude. For a dark-bound
    titration, a free amplitude can absorb the concentration-dependent signal
    decline and make K unidentifiable unless the spectra also change shape.
    """
    is_ph = _vanthoff_groups(groups)
    coordinate, center = _vanthoff_coordinates(groups, temperatures)
    rows = list(groups.items())
    y_by_key: dict[str, dict[str, ArrayF]] = {}
    for key, (_temp, x, spectra, _is_ph, _fit) in rows:
        xa = np.asarray(x, dtype=np.float64)
        y_by_key[key] = {}
        for label, (_lam, values) in spectra.items():
            ya = np.asarray(values, dtype=np.float64)
            good = np.all(np.isfinite(ya), axis=1)
            if good.any():
                y_by_key[key][label] = ya[good]
        if xa.size < _MIN_GLOBAL_WELLS or not y_by_key[key]:
            msg = f"{key} has too few usable wells or spectra"
            raise ValueError(msg)

    start = _vanthoff_start(groups, coordinate, is_ph=is_ph)
    model = _Model(acid_state=False, fit_hill=False, well_scale=well_scale)

    def residual(theta: ArrayF) -> ArrayF:
        a, b = (float(v) for v in theta)
        parts: list[ArrayF] = []
        for key, (temp, x, _spectra, _is_ph, _fit) in rows:
            pk = a + b * coordinate[temp]
            k = pk if is_ph else 10.0**pk
            fractions = _fractions(
                np.asarray(x, dtype=np.float64),
                np.asarray([k]),
                model,
                is_ph=is_ph,
            )
            _, errors, _ = _project(
                fractions,
                list(y_by_key[key].values()),
                well_scale=well_scale,
            )
            parts.extend(error.ravel() for error in errors)
        return np.concatenate(parts)

    result = least_squares(residual, np.asarray(start, dtype=np.float64), x_scale="jac")
    a, b = (float(v) for v in result.x)
    jac = np.asarray(result.jac, dtype=np.float64)
    dof = max(result.fun.size - 2, 1)
    covariance = np.linalg.pinv(jac.T @ jac) * float(result.fun @ result.fun) / dof
    se_a, se_b = (float(np.sqrt(max(covariance[i, i], 0.0))) for i in range(2))
    dh, ds = _vanthoff_thermo(a, b, center, is_ph=is_ph)
    fits: dict[str, SpectralFit] = {}
    k_by_temp: dict[str, tuple[float, float]] = {}
    for key, (temp, x, _spectra, _is_ph, initial) in rows:
        pk = a + b * coordinate[temp]
        se_pk = float(
            np.sqrt(
                max(
                    covariance[0, 0]
                    + 2.0 * coordinate[temp] * covariance[0, 1]
                    + coordinate[temp] ** 2 * covariance[1, 1],
                    0.0,
                )
            )
        )
        k = pk if is_ph else 10.0**pk
        se = se_pk if is_ph else k * np.log(10.0) * se_pk
        fractions = _fractions(
            np.asarray(x, dtype=np.float64), np.asarray([k]), model, is_ph=is_ph
        )
        species, _residuals, well_scales = _project(
            fractions,
            list(y_by_key[key].values()),
            well_scale=well_scale,
        )
        labels = list(y_by_key[key])
        fits[key] = replace(
            initial,
            K=k,
            se=se,
            species=dict(zip(labels, species, strict=True)),
            well_scale=well_scales,
        )
        k_by_temp[temp] = (k, se)
    return GlobalVanthoffFit(a, b, se_a, se_b, k_by_temp, fits, dh, ds)


def _mean_replicate_groups(
    groups: Mapping[str, _VanthoffGroup],
    strata: Mapping[str, Sequence[object]],
) -> dict[str, _VanthoffGroup]:
    """Average replicate spectra within each stratum (nominal titrant level)."""
    averaged: dict[str, _VanthoffGroup] = {}
    for key, (temp, x, spectra, is_ph, initial) in groups.items():
        labels = np.asarray(list(strata[key]), dtype=object)
        if labels.size != x.size:
            msg = f"strata for {key} has {labels.size} labels for {x.size} wells"
            raise ValueError(msg)
        buckets = [np.flatnonzero(labels == label) for label in dict.fromkeys(labels)]
        x_mean = np.asarray([np.mean(x[idx]) for idx in buckets], dtype=np.float64)
        mean_spectra = {
            scan: (
                lam,
                np.column_stack([np.mean(y[:, idx], axis=1) for idx in buckets]),
            )
            for scan, (lam, y) in spectra.items()
        }
        averaged[key] = (
            temp,
            x_mean,
            mean_spectra,
            is_ph,
            replace(initial, n_wells=len(buckets)),
        )
    return averaged


def fit_spectra_vanthoff_global_boot(  # ruff: ignore[too-many-arguments]
    groups: Mapping[str, _VanthoffGroup],
    *,
    n_boot: int,
    seed: int = 0,
    strata: Mapping[str, Sequence[object]] | None = None,
    average_repeats: bool = False,
    well_scale: bool = True,
) -> tuple[GlobalVanthoffFit, dict[str, ArrayF], ArrayF]:
    """Bootstrap the joint van't Hoff fit by resampling whole wells.

    The independent unit is the well, not the wavelength: each replicate
    resamples entire wells with replacement, within every temperature group,
    and refits the pooled parameters (a, b). ``strata`` holds the per-well
    stratum label (e.g. the plate column) for each group key, keeping every
    replicate spanning the whole titration axis; a key absent from ``strata``
    is pooled. A replicate leaving a group with fewer than four distinct
    wells is discarded.

    The interval is the spread of the bootstrap K values, not the naive
    covariance: the naive scale is the pooled residual sum of squares, so one
    broken well inflates the error of every temperature at once.

    Parameters
    ----------
    groups : Mapping[str, _VanthoffGroup]
        Temperature groups as in :func:`fit_spectra_vanthoff_global`.
    n_boot : int
        Number of bootstrap replicates.
    seed : int
        Seed, so the interval reproduces run to run.
    strata : Mapping[str, Sequence[object]] | None
        Group key to per-well stratum labels, e.g. the plate column.
    average_repeats : bool
        Average spectra within each stratum before each fit; requires ``strata``.
    well_scale : bool
        Fit a free amplitude per well. Disable when protein amounts are controlled
        and absolute signal carries information about K.

    Returns
    -------
    tuple[GlobalVanthoffFit, dict[str, ArrayF], ArrayF]
        The point estimate, K draws per group key, and the bootstrap draws of
        enthalpy in J/mol. Each replicate that passes the well-count check
        contributes one enthalpy draw; empty when none were usable.

    Raises
    ------
    ValueError
        If ``average_repeats`` is true and ``strata`` is not provided.
    """
    if average_repeats and strata is None:
        msg = "averaging repeats requires strata identifying nominal titrant levels"
        raise ValueError(msg)
    best_groups = (
        _mean_replicate_groups(groups, strata) if average_repeats and strata else groups
    )
    best = fit_spectra_vanthoff_global(best_groups, well_scale=well_scale)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {key: [] for key in groups}
    dh_draws: list[float] = []
    for _ in range(n_boot):
        resampled: dict[str, _VanthoffGroup] = {}
        sampled_strata: dict[str, Sequence[object]] = {}
        for key, (temp, x, spectra, is_ph, fit) in groups.items():
            if strata is not None and (labels := strata.get(key)) is not None:
                lab = np.asarray(list(labels), dtype=object)
                if lab.size != x.size:
                    # a note can name more wells than the export measures (blank
                    # plate rows are dropped); an unaligned stratum would index
                    # past the spectra and silently resample the wrong wells
                    msg = f"strata for {key} has {lab.size} labels for {x.size} wells"
                    raise ValueError(msg)
                buckets = [np.flatnonzero(lab == b) for b in dict.fromkeys(lab)]
                buckets = [b for b in buckets if b.size]
            else:
                buckets = [np.arange(x.size)]
            idx = np.concatenate([
                rng.choice(b, size=b.size, replace=True) for b in buckets
            ])
            if np.unique(idx).size < _MIN_GLOBAL_WELLS:
                break
            if strata is not None and key in strata:
                sampled_strata[key] = np.asarray(list(strata[key]), dtype=object)[idx]
            resampled[key] = (
                temp,
                x[idx],
                {label: (lam, y[:, idx]) for label, (lam, y) in spectra.items()},
                is_ph,
                fit,
            )
        else:
            fit_groups = (
                _mean_replicate_groups(resampled, sampled_strata)
                if average_repeats and strata
                else resampled
            )
            result = fit_spectra_vanthoff_global(fit_groups, well_scale=well_scale)
            dh_draws.append(result.dh_j_mol)
            for key, (temp, _x, _spectra, _is_ph, _fit) in groups.items():
                draws[key].append(result.k_by_temp[temp][0])
    return (
        best,
        {key: np.asarray(vals, dtype=np.float64) for key, vals in draws.items()},
        np.asarray(dh_draws, dtype=np.float64),
    )


def _nuts_sampler_kwargs(
    sampler: str,
    explicit: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Sampler settings for the joint pH model, defaulting to a low-rank mass matrix.

    The joint model's posterior is a narrow ridge: the two temperatures' K are
    nearly redundant with the shared well loading, and each whole scan adds two
    species blocks whose coefficients trade off against the fraction. With
    nutpie's diagonal mass matrix the sampler needed 12 gradient evaluations per
    draw on average and hit the tree-depth cap constantly, so few draws were
    effectively independent. A low-rank mass matrix fits that ridge.

    Measured on the A11 pKa joint fit (two temperatures, two whole scans,
    ``species_min=0``, partial-anchored axis):

    =========================  ========  ========  =======
    adaptation                 max R-hat  min ESS   cost
    =========================  ========  ========  =======
    ``diag``, 1000 x 2          1.076        38      63 s
    ``low_rank``, 1000 x 2      1.015       231     114 s
    ``low_rank``, 2000 x 4      1.000      5079     190 s
    =========================  ========  ========  =======

    K is unchanged between them (7.843 against 7.844 pH at 20 C), so this is a
    sampler choice, not a model change. The single-scan fit improves too (bulk
    ESS 151 to 729 at 1000 x 2, and faster, because trajectories stop hitting
    the cap). The setting is nutpie's, so it is only passed to that backend; an
    explicit ``sampler_kwargs`` always wins.
    """
    kwargs = dict(explicit or {})
    if sampler == "nutpie" and "adaptation" not in kwargs:
        kwargs["adaptation"] = "low_rank"
    return kwargs


def fit_spectra_vanthoff_global_bayes(  # ruff: ignore[too-many-arguments, too-many-statements, too-many-branches, complex-structure]
    groups: Mapping[str, _VanthoffGroup],
    *,
    x_sigmas: Mapping[str, float],
    species_basis: int | None = 24,
    species_min: float | None = None,
    x_pool: XPool = "free",
    x_groups: Mapping[str, Sequence[int]] | None = None,
    well_keys: Mapping[str, Sequence[str]] | None = None,
    temperatures: Mapping[str, float] | None = None,
    free_k: bool = False,
    sampler_kwargs: Mapping[str, Any] | None = None,
    seed: int = 0,
    draws: int = 1000,
    chains: int = 4,
    cores: int | None = None,
    target_accept: float = 0.9,
) -> az.InferenceData:
    """Sample a joint raw-spectrum model across temperatures.

    ``species_basis`` gives the species spectra a clamped cubic B-spline basis
    instead of one free value per wavelength. It is not a convenience: two
    temperatures of a 226-wavelength scan sample ~900 nearly redundant species
    values at full resolution and the sampler does not move (bulk ESS of K in
    the single digits at 2000 x 4), while 24 coefficients reach the hundreds.
    ``None`` restores the historical parameterization.

    ``species_min`` bounds every species spectrum below, in normalized units.
    Unlike the whole-spectrum fitters, where a floor can only censor the draws
    after sampling (the species are integrated out), here it enters the model:
    the coefficients are drawn from a truncated prior on a B-spline basis that
    keeps the partition of unity, so a non-negative coefficient vector gives a
    non-negative spectrum exactly and the posterior is the constrained one.
    ``None`` leaves the species unbounded.

    ``x_pool`` and ``x_groups`` shape the latent titrant axis exactly as they do
    for the single-temperature fits: ``free`` gives every well its own truth,
    ``shared`` gives the wells of one replicate group a single one, and
    ``partial`` shares a group truth while inferring how far a well may still
    deviate. The pooled structures matter more here than there, because the
    well's pH is a property of the well and is measured once per temperature -
    a freely moving axis at two temperatures can absorb a loading difference and
    show up as a spurious slope.

    ``well_keys`` names the wells of each temperature group, in the order its
    spectra are stacked. The protein factor is one draw per *well*, so the
    groups must be aligned by label: the notes of this campaign list the same
    wells in the same order at every temperature, but relying on that would
    silently permute the loading across wells - and, through it, bend the van't
    Hoff slope - for any note that did not. A missing or duplicated label raises
    instead of fitting a different model.

    ``free_k`` replaces the van't Hoff line with one free constant per
    temperature, each with a weak prior centred on that temperature's own
    least-squares K, and derives ``A``, ``B``, ``dH`` and ``dS`` from the draws
    afterwards (:func:`clophfit.fitting.thermo.vanthoff_thermo`). The two
    temperatures then exchange only what they physically share - the wells and
    their protein factor - while the per-temperature pH axis and pKa stay free.
    At two temperatures this is a reparameterisation of the line, not a weaker
    model; from three on, the line through the per-temperature estimates is a
    fit with a residual that can be tested. An ``A``/``B`` pair is still
    written, so every consumer of the trace reads the same variables.
    """
    is_ph = _vanthoff_groups(groups)
    if set(groups) - set(x_sigmas):
        msg = "an x-axis uncertainty is required for every temperature group"
        raise ValueError(msg)
    temp_coordinate, mean_inv = _vanthoff_coordinates(groups, temperatures)
    prepared: dict[
        str, tuple[ArrayF, dict[str, tuple[ArrayF, ArrayF]], SpectralFit]
    ] = {}
    for key, (_temp, x, spectra, _kind, initial) in groups.items():
        xa, clean = _clean_spectra(x, spectra, x_sigma=x_sigmas[key])
        prepared[key] = (xa, clean, initial)
    start_temps = sorted(temp_coordinate, key=float)
    a_start, b_start = _vanthoff_start(groups, temp_coordinate, is_ph=is_ph)
    a_bounds = (3.0, 13.0) if is_ph else (-4.0, 8.0)
    with pm.Model():
        if free_k:
            # One constant per temperature instead of a line. At two
            # temperatures the two parameterisations are the same model; the
            # difference is that here K is a parameter and the line is derived,
            # which is what the two runs physically share (wells and loading)
            # and not what they do not (pH axis, pKa).
            k_log10 = {}
            for temp in start_temps:
                k_centre = _vanthoff_free_k_centre(groups, temp, is_ph=is_ph)
                k_log10[temp] = pm.Truncated(
                    f"log10K_{temp}",
                    pm.Normal.dist(mu=k_centre, sigma=_FREE_K_SD),
                    lower=a_bounds[0],
                    upper=a_bounds[1],
                )
            centred = np.array([temp_coordinate[temp] for temp in start_temps])
            w, w0 = vanthoff_weights(centred, mean_inv)
            vector = pt.stack([k_log10[temp] for temp in start_temps])
            # A is the constant at the mean inverse temperature, B the slope of
            # the least-squares line through the per-temperature draws, so the
            # dH/dS formulas below are shared with the van't Hoff branch.
            a = pm.Deterministic(
                "A",
                pt.dot(vector, w) * mean_inv + pt.dot(vector, w0),  # type: ignore[no-untyped-call]
            )
            b = pm.Deterministic("B", pt.dot(vector, w))  # type: ignore[no-untyped-call]
            kp_by_temp = dict(k_log10)
        else:
            a = pm.Uniform("A", lower=a_bounds[0], upper=a_bounds[1], initval=a_start)
            b = pm.Normal("B", mu=b_start, sigma=20.0, initval=b_start)
            kp_by_temp = {temp: a + b * temp_coordinate[temp] for temp in start_temps}
        for temp in start_temps:
            k_parameter = kp_by_temp[temp]
            k = (
                k_parameter if is_ph else pt.power(10.0, k_parameter)  # type: ignore[no-untyped-call]
            )
            pm.Deterministic(f"K_{temp}", k)
        # One protein factor per well, shared by every temperature: the wells
        # of a sample are the same aliquots measured at each temperature, so a
        # fresh draw per temperature would let a loading difference pose as a
        # van't Hoff slope. `shared_index` maps every group onto the common well
        # axis *by label* where the labels are known, because the wells need
        # not be listed in the same order at each temperature.
        if well_keys is None:
            n_wells = max(prepared[key][0].size for key in groups)
            shared_index = {key: np.arange(prepared[key][0].size) for key in groups}
        else:
            canonical = list(well_keys[next(iter(groups))])
            if len(set(canonical)) != len(canonical):
                msg = f"a well label repeats within one temperature group: {canonical}"
                raise ValueError(msg)
            position = {well: i for i, well in enumerate(canonical)}
            n_wells = len(canonical)
            shared_index = {}
            for key in groups:
                labels = list(well_keys[key])
                if len(labels) != prepared[key][0].size:
                    msg = (
                        f"group {key!r} carries {prepared[key][0].size} wells but "
                        f"{len(labels)} well labels"
                    )
                    raise ValueError(msg)
                try:
                    shared_index[key] = np.array(
                        [position[well] for well in labels], dtype=int
                    )
                except KeyError as missing:
                    msg = (
                        f"group {key!r} lists well {missing.args[0]!r}, which the "
                        "other temperatures of this sample do not: the shared "
                        "protein factor needs the same aliquots at every "
                        "temperature"
                    )
                    raise ValueError(msg) from missing
        amp_raw_shared = pm.LogNormal(
            "amplitude_raw", mu=0.0, sigma=0.25, shape=n_wells
        )
        amplitude_shared = pm.Deterministic(
            "amplitude",
            amp_raw_shared / pt.mean(amp_raw_shared),  # type: ignore[no-untyped-call]
        )
        for key, (temp, _x, _spectra, _kind, _fit) in groups.items():
            xa, clean, initial = prepared[key]
            sigma_x = x_sigmas[key]
            x_true = create_x_true_pooled(
                xa,
                pool=x_pool,
                x_sigma=sigma_x,
                groups=None if x_groups is None else x_groups.get(key),
                name=f"x_true_{key}",
            )
            kp = kp_by_temp[temp]
            kt = kp if is_ph else pt.power(10.0, kp)  # type: ignore[no-untyped-call]
            fraction = (
                pm.math.sigmoid(np.log(10.0) * (kt - x_true))
                if is_ph
                else pt.maximum(x_true, 1e-8) / (pt.maximum(x_true, 1e-8) + kt)
            )
            f = fraction[:, None]
            # this temperature's view of the shared well axis, named per group
            # so the trace keeps the per-temperature columns the figures read
            amplitude = pm.Deterministic(
                f"amplitude_{key}",
                amplitude_shared[shared_index[key]],
            )
            for label, (_lam, values) in clean.items():
                safe = f"{key}_{label}".replace(" ", "_").replace("-", "_")
                y = np.asarray(values, dtype=np.float64)
                scale = max(initial.rms.get(label, 0.0), 1e-6) * 5.0
                # One value per wavelength gives ~900 nearly redundant
                # parameters across two temperatures, which is the regime the
                # single-temperature fitter already escaped with a spline basis:
                # there the free-parameter posterior never moved (bulk ESS of K
                # below 15) while 24 coefficients reached the hundreds. The same
                # basis, and the same rule for when it is usable, apply here.
                n_lam = y.shape[0]
                n_coef = int(species_basis) if species_basis is not None else 0
                if _MIN_BASIS <= n_coef < n_lam:
                    # Non-negative species: the un-orthonormalised B-spline has
                    # the partition of unity, so a non-negative coefficient
                    # vector gives a non-negative spectrum exactly. A Gaussian
                    # coefficient prior with a derived lower bound is the
                    # cheapest way to enforce that inside NUTS; it is a
                    # truncated prior, not a censored draw, so the posterior is
                    # the constrained one rather than a projection of the
                    # unconstrained fit.
                    basis = (
                        _species_basis_raw(n_lam, n_coef)
                        if species_min is not None
                        else _species_basis(n_lam, n_coef)
                    )
                    states = []
                    for state, prefix in ((0, "E0"), (1, "E1")):
                        # `basis.T @ spectrum` is the coefficient vector only
                        # for an orthonormal basis. On the raw B-spline the
                        # coefficients are weights, not values, and projecting
                        # that way reconstructed the species 650x worse (rms
                        # 0.45 against 0.0007) while overshooting its amplitude
                        # 8x - the fit then collapsed to K 3.2 against 8.2. The
                        # least-squares solve is the correct centre for either
                        # basis.
                        centre = np.asarray(
                            np.linalg.lstsq(
                                basis, initial.species[label][state], rcond=None
                            )[0]
                        )
                        if species_min is not None:
                            # The bound belongs on the *spectrum*, not on the
                            # coefficients: a coefficient is a spline weight, not
                            # a value at a wavelength, and on this plate the
                            # optimal weights reach 2.15 for a spectrum peaking
                            # at 0.5. Clipping the weights at species_min instead
                            # drove every spectrum to a flat positive offset and
                            # K collapsed to 3.25 against 8.2. With the partition
                            # of unity, `c >= 0` already guarantees `B c >= 0`,
                            # so a zero floor needs no bound on the weights at
                            # all; a positive floor does, scaled back through the
                            # basis' own column norms.
                            lower = (
                                0.0
                                if species_min <= 0
                                else float(
                                    species_min
                                    / max(float(np.max(basis.sum(axis=0))), 1e-12)
                                )
                            )
                            coef = pm.Truncated(
                                f"c{state}_{safe}",
                                pm.Normal.dist(mu=centre, sigma=scale),
                                lower=lower,
                                shape=basis.shape[1],
                            )
                        else:
                            coef = pm.Normal(
                                f"c{state}_{safe}",
                                mu=centre,
                                sigma=scale,
                                shape=basis.shape[1],
                            )
                        states.append(
                            pm.Deterministic(
                                f"{prefix}_{safe}",
                                pt.dot(  # type: ignore[no-untyped-call]
                                    pt.as_tensor(basis), coef
                                ),
                            )
                        )
                    state0, state1 = states
                else:
                    state0 = pm.Normal(
                        f"E0_{safe}",
                        mu=initial.species[label][0],
                        sigma=scale,
                        shape=n_lam,
                    )
                    state1 = pm.Normal(
                        f"E1_{safe}",
                        mu=initial.species[label][1],
                        sigma=scale,
                        shape=n_lam,
                    )
                noise = pm.HalfNormal(f"sigma_{safe}", sigma=scale)
                mu = amplitude[:, None] * (
                    (1.0 - f) * state0[None, :] + f * state1[None, :]
                )
                pm.Normal(
                    f"obs_{safe}",
                    mu=mu,
                    sigma=noise,
                    observed=y.T,
                )
        dh_sign = 1.0 if is_ph else -1.0
        pm.Deterministic("dH_J_mol", dh_sign * np.log(10.0) * R * b * 1000.0)
        pm.Deterministic(
            "dS_J_molK",
            -dh_sign * np.log(10.0) * R * (a - b * mean_inv),
        )
        return pm.sample(
            draws=draws,
            tune=max(draws // 2, 100),
            chains=chains,
            cores=cores,
            random_seed=seed,
            target_accept=target_accept,
            # no ``init=``: it exists to steer PyMC's own initialisation, and
            # NUTS_SAMPLER ignores it (PyMC warns, nutpie uses its own). Passing
            # it would suggest a control the backend does not honour.
            nuts_sampler=NUTS_SAMPLER,
            nuts_sampler_kwargs=_nuts_sampler_kwargs(NUTS_SAMPLER, sampler_kwargs),
            progressbar=False,
            return_inferencedata=True,
        )


def _fractions(x: ArrayF, theta: ArrayF, model: _Model, *, is_ph: bool) -> ArrayF:
    """Fraction of each state per well: columns S0, S1 (and the acid state).

    ``theta`` is ``[K, (delta), (hill)]``. With an acid state the titration is sequential and
    diprotic: deprotonated <-> protonated (pK1 = K, Hill slope) <-> acid state (pK2 = K - delta).
    """
    k = float(theta[0])
    hill = float(theta[-1]) if model.fit_hill else 1.0
    if not model.acid_state:
        f = np.asarray(
            binding_1site(x, k, 0.0, 1.0, is_ph=is_ph, hill=hill), dtype=np.float64
        )
        return np.column_stack([1.0 - f, f])
    k2 = k - float(theta[1])
    ln10 = np.log(10.0)
    logs = np.column_stack([
        np.zeros_like(x),
        hill * (k - x) * ln10,
        (hill * (k - x) + (k2 - x)) * ln10,
    ])
    return np.asarray(
        np.exp(logs - logsumexp(logs, axis=1, keepdims=True)), dtype=np.float64
    )


@dataclass(frozen=True)
class _Model:
    acid_state: bool
    fit_hill: bool
    well_scale: bool
    species_floor: float | None = None


def _species_solve(cs: ArrayF, y: ArrayF, floor: float | None) -> ArrayF:
    """Species spectra for one scan, optionally bounded below by ``floor``.

    ``y`` is ``(n_lambda, n_wells)`` and ``cs`` is ``(n_wells, n_state)``; each
    wavelength is an independent small least-squares solve, so a lower bound is
    applied per wavelength. The bound is shifted into the data
    (``y - floor * rowsum(cs)`` equals ``cs @ (e - floor)``), which leaves a
    plain non-negativity problem: with two states its exact solution is the
    unconstrained one where both coefficients are non-negative, and at the
    boundary of the offending coefficient otherwise - the problem is a convex
    quadratic, so no iteration is needed and the whole scan stays vectorised.
    More states than two fall back to scipy's active-set solver, one call per
    wavelength.
    """
    if floor is None:
        return np.asarray(np.linalg.lstsq(cs, y.T, rcond=None)[0])
    target = y.T - floor * np.sum(cs, axis=1)[:, None]
    n_state = cs.shape[1]
    if n_state != 2:  # ruff: ignore[magic-value-comparison]
        from scipy.optimize import nnls  # ruff: ignore[import-outside-top-level]

        out = np.empty((n_state, target.shape[1]))
        for j in range(target.shape[1]):
            out[:, j] = nnls(cs, target[:, j])[0]
        return out + floor
    x = np.asarray(np.linalg.lstsq(cs, target, rcond=None)[0])
    # a coefficient below the bound pins that state to it and the other one is
    # refitted alone; where both are below, the corner is the optimum
    bad0, bad1 = x[0] < 0.0, x[1] < 0.0
    both = bad0 & bad1
    only0 = bad0 & ~both
    only1 = bad1 & ~both
    d0 = float(cs[:, 0] @ cs[:, 0])
    d1 = float(cs[:, 1] @ cs[:, 1])
    if only0.any():
        x[0, only0] = 0.0
        x[1, only0] = np.maximum(
            (cs[:, 1] @ target[:, only0]) / d1 if d1 > 0.0 else 0.0, 0.0
        )
    if only1.any():
        x[1, only1] = 0.0
        x[0, only1] = np.maximum(
            (cs[:, 0] @ target[:, only1]) / d0 if d0 > 0.0 else 0.0, 0.0
        )
    x[:, both] = 0.0
    return x + floor


def _project(
    c: ArrayF,
    spectra: Sequence[ArrayF],
    *,
    well_scale: bool = False,
    sigma: Sequence[float] | None = None,
    floor: float | None = None,
) -> tuple[list[ArrayF], list[ArrayF], ArrayF]:
    """Species spectra and residuals per label, and the well scales, at fixed state fractions ``c``.

    Without ``well_scale`` the species spectra are one linear least-squares solve. With it, each
    well also gets an amplitude s_w (the protein amount actually in the well, mean 1) shared by all
    labels; the model ``s_w C_w E`` is then bilinear and is solved by alternating least squares.
    ``floor`` bounds every species spectrum below (see :func:`_species_solve`); ``None`` leaves the
    solve unconstrained.
    """
    w = np.ones(len(spectra)) if sigma is None else 1 / np.asarray(sigma) ** 2
    scale = np.ones(c.shape[0])
    for _ in range(_AMPLITUDE_ITERATIONS if well_scale else 1):
        cs = c * scale[:, None]
        species = [_species_solve(cs, y, floor) for y in spectra]
        if not well_scale:
            break
        model = [c @ e for e in species]  # (n_wells, n_lambda) before scaling
        num = sum(
            wj * np.sum(m * y.T, axis=1)
            for wj, m, y in zip(w, model, spectra, strict=True)
        )
        den = sum(wj * np.sum(m * m, axis=1) for wj, m in zip(w, model, strict=True))
        new = np.asarray(num / den, dtype=np.float64)
        new /= new.mean()
        converged = np.max(np.abs(new - scale)) < _AMPLITUDE_TOL
        scale = new
        if converged:
            break
    cs = c * scale[:, None]
    species = [_species_solve(cs, y, floor) for y in spectra]
    residuals = [y.T - cs @ e for y, e in zip(spectra, species, strict=True)]
    return species, residuals, scale


def _k_bounds(x: ArrayF, *, is_ph: bool) -> tuple[float, float]:
    """Fitted range for ``K``: a pH window, else the package's ``kd_bounds``.

    The ligand branch defers to :func:`~clophfit.fitting.models.kd_bounds` so
    this fitter and the LM, ODR and PyMC backends share one ``Kd`` support
    (``KD_MIN`` to ``KD_MAX_FACTOR * x_max``). A locally invented range would
    make the whole-spectrum posteriors incomparable with those fits on the
    same plate, since the Uniform bound *is* part of the prior.
    """
    if is_ph:
        return float(x.min() - 1.0), float(x.max() + 1.0)
    return kd_bounds(float(x.max()))


def _solve(
    x: ArrayF,
    spectra: Sequence[ArrayF],
    model: _Model,
    *,
    is_ph: bool,
    theta0: ArrayF | None = None,
) -> tuple[ArrayF, float, list[float]]:
    """Best ``theta``, the naive standard error of K, and the per-label weights used."""
    lo, hi = _k_bounds(x, is_ph=is_ph)
    grid = (
        np.linspace(lo, hi, _GRID_POINTS)
        if is_ph
        else np.geomspace(lo, hi, _GRID_POINTS)
    )
    lower, upper, start = [lo], [hi], [float(np.median(grid))]
    if model.acid_state:
        lower, upper, start = [*lower, _DELTA_MIN], [*upper, _DELTA_MAX], [*start, 1.5]
    if model.fit_hill:
        lower, upper, start = [*lower, 0.2], [*upper, 5.0], [*start, 1.0]
    theta = np.asarray(theta0 if theta0 is not None else start, dtype=np.float64)
    sigma = [1.0] * len(spectra)
    se = np.nan
    n_par = (
        len(spectra) * (3 if model.acid_state else 2)
        + theta.size
        + (x.size - 1 if model.well_scale else 0)
    )
    for _ in range(_WEIGHT_PASSES):

        def resid(th: ArrayF, s: list[float] = sigma) -> ArrayF:
            c = _fractions(x, th, model, is_ph=is_ph)
            _, res, _ = _project(
                c,
                spectra,
                well_scale=model.well_scale,
                sigma=s,
                floor=model.species_floor,
            )
            return np.concatenate([
                (r / sj).ravel() for r, sj in zip(res, s, strict=True)
            ])

        if theta0 is None:
            trial = theta.copy()
            ssr = []
            for g in grid:
                trial[0] = g
                ssr.append(float(np.sum(resid(trial) ** 2)))
            theta[0] = grid[int(np.argmin(ssr))]
        fit = least_squares(resid, theta, bounds=(lower, upper), x_scale="jac")
        theta = np.asarray(fit.x, dtype=np.float64)
        c = _fractions(x, theta, model, is_ph=is_ph)
        _, res, _ = _project(
            c,
            spectra,
            well_scale=model.well_scale,
            sigma=sigma,
            floor=model.species_floor,
        )
        sigma = [float(np.sqrt(np.sum(r**2) / max(r.size - n_par, 1))) for r in res]
        jac = np.asarray(fit.jac, dtype=np.float64)
        cov = (
            np.linalg.pinv(jac.T @ jac)
            * float(np.sum(fit.fun**2))
            / max(fit.fun.size - n_par, 1)
        )
        se = float(np.sqrt(cov[0, 0]))
    return theta, se, sigma


def posterior_predictive_check(
    idata: Any,  # ruff: ignore[any-type]
    spectra: Mapping[str, tuple[ArrayF, ArrayF]],
    *,
    is_ph: bool = True,
    draws: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    r"""Compare simulated replicates of the fit with the data it was fitted to.

    A posterior that describes the data must also be able to generate it. For a
    sample of posterior draws this simulates each scan from the fitted model -
    :math:`y = s_w \\sum_s f_s(x_w) E_s(lambda) + N(0, sigma)` - and compares two
    statistics of the observed residual with the distribution of the same statistic
    under the replicates:

    ``rms``
        Root-mean-square residual per wavelength, pooled. It is the scale check: if
        the observed value sits far above the replicates the noise model is too
        tight, far below and it is too loose.
    ``lag1``
        Lag-1 autocorrelation of the residual along wavelength, averaged over wells.
        It is the shape check: independent per-wavelength noise predicts near zero,
        and a systematic misspecification - a third species, a wavelength-dependent
        gain, a scan artefact - leaves correlation the model does not allow for.

    Both are computed against the same model prediction for the observed data and
    for each replicate, so the comparison is like for like, and reported as a
    two-sided Bayesian p-value: the fraction of replicates whose statistic is at
    least as extreme.

    Parameters
    ----------
    idata : Any
        Posterior of :func:`fit_spectra_global_bayes` or its marginalized twin, with
        ``E*_<scan>``, ``x_true``, ``amplitude`` and ``sigma_<scan>``.
    spectra : Mapping[str, tuple[ArrayF, ArrayF]]
        The scans the fit consumed, ``(wavelengths, Y[n_lambda, n_wells])``.
    is_ph : bool
        pH titration or ligand binding; it selects the titration curve.
    draws : int
        Posterior draws simulated; more makes the p-value finer at linear cost.
    seed : int
        Seed of the replicate noise, so the check reproduces.

    Returns
    -------
    pd.DataFrame
        One row per scan with ``rms`` and ``lag1``: the observed statistic, the
        replicate mean and 94 % interval, and the two-sided p-value.
    """
    post = idata.posterior
    chains, ndraw = int(post.sizes["chain"]), int(post.sizes["draw"])

    def flat(name: str) -> np.ndarray:
        arr = np.asarray(post[name].values, dtype=np.float64)
        return arr.reshape(chains * ndraw, *arr.shape[2:])

    total = chains * ndraw
    take = np.linspace(0, total - 1, min(draws, total)).astype(int)
    k = flat("K")[take]
    x = flat("x_true")[take]
    amp = flat("amplitude")[take]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for name, (_lam, values) in spectra.items():
        y = np.asarray(values, dtype=np.float64).T  # (n_wells, n_lambda)
        states = [
            flat(var)[take]
            for var in sorted(
                v for v in post.data_vars if v.endswith(f"_{name}") and v[0] == "E"
            )
        ]
        sigma = flat(f"sigma_{name}")[take]
        obs: list[tuple[float, float]] = []
        rep: list[tuple[float, float]] = []
        for i in range(len(take)):
            frac_basic = np.asarray(
                binding_1site(x[i], k[i], 1.0, 0.0, is_ph=is_ph), dtype=np.float64
            )
            frac = np.column_stack([frac_basic, 1.0 - frac_basic])
            species = np.vstack([states[s][i] for s in range(len(states))])
            mu = amp[i][:, None] * (frac @ species)
            for target, sample in (
                (obs, y),
                (rep, mu + rng.normal(0.0, sigma[i], mu.shape)),
            ):
                resid = sample - mu
                target.append((
                    float(np.sqrt(np.mean(resid**2))),
                    float(np.mean([_lag1(resid[w]) for w in range(resid.shape[0])])),
                ))
        for j, stat in enumerate(("rms", "lag1")):
            obs_v = float(np.mean([o[j] for o in obs]))
            rep_v = np.array([r[j] for r in rep])
            lo, hi = np.quantile(rep_v, [0.03, 0.97])
            share = float(np.mean(rep_v >= obs_v))
            rows.append({
                "scan": name,
                "stat": stat,
                "observed": obs_v,
                "rep_mean": float(np.mean(rep_v)),
                "rep_lo": float(lo),
                "rep_hi": float(hi),
                "p_two_sided": float(min(1.0, 2.0 * min(share, 1.0 - share))),
                "draws": len(take),
            })
    return pd.DataFrame(rows)


def _lag1(values: ArrayF) -> float:
    """Lag-1 autocorrelation of one residual trace, zero when it is degenerate."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 3:  # ruff: ignore[magic-value-comparison]
        return 0.0
    v -= v.mean()
    den = float(v @ v)
    return float(v[:-1] @ v[1:] / den) if den > 0.0 else 0.0


def paired_delta(
    value_a: float,
    value_b: float,
    replicates_a: ArrayLike,
    replicates_b: ArrayLike,
    *,
    z: float = 1.96,
) -> dict[str, float]:
    """Difference of two estimates that came from the same replicates.

    Two scans of one plate are not two experiments: they see the same wells, the
    same preparation and the same pipetting, so their K values are correlated and
    the variance of their difference is *not* the sum of the variances. With
    paired replicates (each delete-one-well refit gives one value per scan, or
    each bootstrap draw gives one per scan) the correlation is preserved by
    construction, and

        Var(a - b) = Var(a) + Var(b) - 2 Cov(a, b)

    is estimated directly from the paired differences. Quoting the individual
    errors in quadrature would overstate the difference by about
    ``1 / sqrt(1 - rho)`` - a factor 2-3 at the rho these plates show.

    Parameters
    ----------
    value_a : float
        The first reported estimate (the fit's own K, not a replicate mean).
    value_b : float
        The second reported estimate, from the other scan of the same wells.
    replicates_a : ArrayLike
        Replicate estimates of the first scan.
    replicates_b : ArrayLike
        Replicate estimates of the second scan, in the same order: replicate ``i``
        of ``a`` and of ``b`` must come from the same resampled or deleted unit.
    z : float
        Width of the returned interval, in standard errors (1.96 = 95 %).

    Returns
    -------
    dict[str, float]
        ``delta`` (``value_a - value_b``), ``se_paired`` and ``ci_lo``/``ci_hi``
        from the paired differences, ``se_independent`` (the quadrature sum that
        would be wrong), ``rho`` (the replicate-level correlation) and ``n``.
        ``se_paired`` is ``nan`` when fewer than three replicates are given.

    Raises
    ------
    ValueError
        If the two replicate sequences differ in length.
    """
    a = np.asarray(replicates_a, dtype=np.float64)
    b = np.asarray(replicates_b, dtype=np.float64)
    if a.size != b.size:
        msg = f"paired replicates must have the same length, got {a.size} and {b.size}"
        raise ValueError(msg)
    delta = float(value_a - value_b)
    n = int(a.size)
    out = {
        "delta": delta,
        "se_paired": float("nan"),
        "ci_lo": float("nan"),
        "ci_hi": float("nan"),
        "se_independent": float("nan"),
        "rho": float("nan"),
        "n": float(n),
    }
    if n < 3:  # ruff: ignore[magic-value-comparison] - two replicates cannot give a covariance
        return out
    d = a - b
    se_paired = float(np.std(d, ddof=1))
    se_ind = float(np.sqrt(np.var(a, ddof=1) + np.var(b, ddof=1)))
    rho = float(np.corrcoef(a, b)[0, 1])
    out.update({
        "se_paired": se_paired,
        "ci_lo": delta - z * se_paired,
        "ci_hi": delta + z * se_paired,
        "se_independent": se_ind,
        "rho": rho,
    })
    return out


def observed_fraction(
    fit: SpectralFit,
    spectra: Mapping[str, tuple[ArrayF, ArrayF]],
    *,
    is_ph: bool = True,
    n_grid: int = 401,
) -> ArrayF | None:
    """Report the observed fraction of the state the titrant grows, one value per well.

    Thin wrapper over :func:`observed_fraction_from_species` that takes the
    species of a least-squares fit; see that function for the model.

    On a pH titration that state is the deprotonated, anionic (basic) one - the
    one that rises with pH, and the form that fluoresces - and on a ligand
    titration it is the bound one, which rises with the titrant. The fit's
    ``species[1]`` is the *protonated* (or bound) state, so on a pH titration the
    two are complements: reporting ``species[1]``'s share and calling it the basic
    fraction is exactly the confusion between f_basic and f_neutral that this
    function has to avoid.

    One fraction explains every scan of a well: the per-scan amplitude is a free
    scale (a well's amount times each scan's response), so the fraction is fixed
    by shape alone, and a well that is merely bright or dim in one scan is not
    mistaken for a well that is protonated. For each well the fraction is the
    grid value minimising the summed least-squares over its contributing scans,
    and what is reported is that value - one point per well on the titration.

    Parameters
    ----------
    fit : SpectralFit
        The whole-spectrum fit; its per-scan species form each scan's basis.
    spectra : Mapping[str, tuple[ArrayF, ArrayF]]
        The scans the fit consumed, as ``(wavelengths, Y[n_lambda, n_wells])``.
        Only the label and the data are read, in whatever well order the fit
        saw them.
    is_ph : bool
        pH titration (report the deprotonated anionic state) or ligand binding
        (report the bound state). The two are complements of each other, so this
        decides which share is returned.
    n_grid : int
        Number of fraction values searched, from 1e-3 to 1 - 1e-3.

    Returns
    -------
    ArrayF | None
        The fraction per well, same well order as the data; ``None`` when no data
        label matches the fit's species, so a caller can skip its marker.
    """
    return observed_fraction_from_species(
        fit.species, spectra, is_ph=is_ph, n_grid=n_grid
    )


def observed_fraction_from_species(
    species: Mapping[str, ArrayF],
    spectra: Mapping[str, tuple[ArrayF, ArrayF]],
    *,
    is_ph: bool = True,
    n_grid: int = 401,
) -> ArrayF | None:
    """Observed per-well fraction of the state the titrant grows, from any species pair.

    The same unmixing :func:`observed_fraction` does, but taking the two species
    spectra directly instead of reading them off a :class:`SpectralFit`, so the
    posterior median spectra of a Bayesian fit can use it unchanged. ``species``
    maps a scan label to an array of shape ``(2, n_lambda)``: row 0 is the state
    present without the titrant (deprotonated on a pH plate, free on a ligand
    one) and row 1 the occupied one, the order both fitters use.

    Parameters
    ----------
    species : Mapping[str, ArrayF]
        Per scan label, the two species spectra, shape ``(2, n_lambda)``.
    spectra : Mapping[str, tuple[ArrayF, ArrayF]]
        Per scan label, ``(wavelengths, Y[n_lambda, n_wells])`` in the well order
        the caller wants the fractions in.
    is_ph : bool
        pH titration (report the deprotonated anionic state) or ligand binding
        (report the bound state).
    n_grid : int
        Number of fraction values searched, from 1e-3 to 1 - 1e-3.

    Returns
    -------
    ArrayF | None
        One fraction per well, or ``None`` when no label matches.
    """
    labels = [label for label in spectra if label in species]
    if not labels:
        return None
    n_w = min(
        np.asarray(data[1], dtype=np.float64).shape[1] for data in spectra.values()
    )
    frac = np.linspace(1e-3, 1.0 - 1e-3, n_grid)
    cost = np.zeros((n_grid, n_w), dtype=np.float64)
    for label in labels:
        basic = np.asarray(species[label][0], dtype=np.float64)
        delta = np.asarray(species[label][1] - species[label][0], dtype=np.float64)
        y = np.asarray(spectra[label][1], dtype=np.float64)[:, :n_w]
        a = basic @ y
        b = delta @ y
        c0 = float(basic @ basic)
        c1 = float(basic @ delta)
        c2 = float(delta @ delta)
        norm_sq = np.sum(y**2, axis=0)
        cc = c0 + frac * (2.0 * c1 + frac * c2)
        num = (a[None, :] + frac[:, None] * b[None, :]) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            scan_cost = np.abs(norm_sq[None, :]) - num / cc[:, None]
        cost += np.where(np.isfinite(scan_cost), scan_cost, np.inf)
    if not np.isfinite(cost).any():
        return None
    best = np.argmin(cost, axis=0)
    # ``frac`` weights species[1], the protonated state on a pH titration and the
    # bound state on a ligand one; the reported share is the state the titrant
    # grows, so the pH case takes the complement
    return frac[best] if not is_ph else 1.0 - frac[best]


def _bootstrap_wells(  # ruff: ignore[too-many-arguments]
    x: ArrayF,
    spectra: Sequence[ArrayF],
    model: _Model,
    *,
    theta0: ArrayF,
    is_ph: bool,
    n_boot: int,
    seed: int,
    strata: Sequence[object] | None = None,
) -> tuple[float, tuple[float, float]]:
    """Bootstrap K by resampling whole wells, never single wavelengths.

    The observations of a titration are the wells, not the pixels. Every well
    contributes one spectrum per scan, all measured on one preparation at one
    target value, and the wavelengths of a spectrum share their error (lamp
    drift, pipetting, focus). Resampling single wavelengths multiplies the
    apparent sample size by a few hundred and shrinks the interval with it - the
    same mistake the Jacobian makes, and the reason the naive standard error of
    these fits comes out orders of magnitude too small.

    A draw takes wells with replacement; all scans and all wavelengths of a drawn
    well move together. ``strata`` keeps the design intact: resampling inside a
    plate column keeps every replicate spanning the whole titration axis, which
    is what makes the resampled fit identifiable.

    Replicates start from the best fit, so each is one short least-squares solve
    rather than a fresh grid search.

    Parameters
    ----------
    x : ArrayF
        Titrant value per well, already screened.
    spectra : Sequence[ArrayF]
        One ``(n_lambda, n_wells)`` matrix per label.
    model : _Model
        The model the fit used.
    theta0 : ArrayF
        Best-fit parameters, the starting point of every replicate.
    is_ph : bool
        pH titration (else ligand binding).
    n_boot : int
        Number of replicates.
    seed : int
        Seed, so the interval reproduces.
    strata : Sequence[object] | None
        Optional stratum label per well; ``None`` resamples all wells as one pool.

    Returns
    -------
    tuple[float, tuple[float, float]]
        Standard deviation of the bootstrap K values and their 2.5/97.5
        percentiles; ``(nan, (nan, nan))`` when fewer than two replicates were
        usable.
    """
    rng = np.random.default_rng(seed)
    n_wells = x.size
    if strata is None:
        groups = [np.arange(n_wells)]
    else:
        labels = np.asarray(list(strata), dtype=object)
        groups = [np.flatnonzero(labels == key) for key in dict.fromkeys(labels)]
        groups = [g for g in groups if g.size]
    draws: list[float] = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=g.size, replace=True) for g in groups])
        if np.unique(idx).size < _MIN_GLOBAL_WELLS:
            continue
        theta, *_ = _solve(
            x[idx], [y[:, idx] for y in spectra], model, is_ph=is_ph, theta0=theta0
        )
        draws.append(float(theta[0]))
    if len(draws) < 2:  # ruff: ignore[magic-value-comparison] - two draws are the minimum for a standard deviation
        return float("nan"), (float("nan"), float("nan"))
    values = np.asarray(draws, dtype=np.float64)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return float(np.std(values, ddof=1)), (float(lo), float(hi))


def fit_spectra_global(  # ruff: ignore[too-many-arguments]
    x: ArrayF,
    spectra: Mapping[str, tuple[ArrayF, ArrayF]],
    *,
    is_ph: bool = True,
    fit_hill: bool = False,
    well_scale: bool = False,
    acid_state: bool = False,
    screen: float | None = None,
    species_min: float | None = None,
    jackknife: bool = True,
    n_boot: int = 0,
    seed: int = 0,
    strata: Sequence[object] | None = None,
) -> SpectralFit:
    """Fit K to whole spectra of one or more labels, species spectra eliminated linearly.

    Parameters
    ----------
    x : ArrayF
        Titrant value (pH or concentration) per well.
    spectra : Mapping[str, tuple[ArrayF, ArrayF]]
        Label to ``(wavelengths, Y)`` with ``Y`` of shape (n_lambda, n_wells), already corrected
        per well (buffer subtracted). Wavelengths holding a
        non-finite value in any well are dropped.
    is_ph : bool
        pH titration (Henderson-Hasselbalch) or ligand binding.
    fit_hill : bool
        Also fit the Hill slope (bounded to 0.2-5).
    well_scale : bool
        Give each well a free amplitude shared by its labels (protein amount, mean 1). Use it to
        absorb what is left of the
        well-to-well amount error.
    acid_state : bool
        Add a third state below the main transition (pH titrations only): sequential
        deprotonated <-> protonated <-> acid state with pK2 < K, its spectrum solved like the
        others. It models a change of brightness or colour at the acid end that a two-state
        model can only push into the well amplitudes (see the module notes on the IBF plates).
    screen : float | None
        Family-wise level of the well screen, e.g. ``0.05``: fit once, flag the wells whose
        standardized whole-spectrum residual is beyond the chi-square cutoff (Bonferroni over
        wells, see :func:`_well_screen`), refit on the rest, and report which wells were kept
        in :attr:`SpectralFit.kept`. ``None`` keeps every well - the band path screens single
        (well, band) points by default, this fit does not screen at all, and a comparison
        across the two must say which is which.
    species_min : float | None
        Lower bound on every species spectrum, per wavelength. ``0`` is the
        physical choice for fluorescence - a pure species cannot emit negative
        counts, and the unconstrained solve will use a dark species as a free
        direction when a band's shape does not fit (on the L8 A08 plate the
        anionic species of the emission-420 scan dipped to -8 % of its own peak
        around 499 nm). ``None`` leaves the solve unconstrained, which is what
        every number produced before this option existed used; a small negative
        floor keeps buffer-subtraction noise unclipped. The bound makes the
        species solve a constrained least squares, so K is no longer the exact
        linear projection - on A08 it moved by 0.05 sigma.
    jackknife : bool
        Compute the delete-one-well jackknife standard error (one refit per well).
    n_boot : int
        Number of hierarchical well-cluster bootstrap replicates (0 disables).
        Each bootstrap draw resamples entire wells with replacement so all
        scans and all wavelengths of a resampled well stay coupled.
    seed : int
        Random seed for the well-cluster bootstrap.
    strata : Sequence[object] | None
        Optional stratum label per well (e.g. plate column ``01..08``). When
        given, wells are resampled with replacement within each stratum so
        every bootstrap replicate spans the full titration design.

    Returns
    -------
    SpectralFit
        K, its errors, the species spectra and residual diagnostics.

    Raises
    ------
    ValueError
        With fewer than four wells, no usable wavelength, or an acid state on a ligand titration.
    """
    if acid_state and not is_ph:
        msg = "the acid state is defined for pH titrations only"
        raise ValueError(msg)
    model = _Model(
        acid_state=acid_state,
        fit_hill=fit_hill,
        well_scale=well_scale,
        species_floor=species_min,
    )
    xa = np.asarray(x, dtype=np.float64)
    if xa.size < _MIN_GLOBAL_WELLS:
        msg = "a global spectral fit needs at least four wells"
        raise ValueError(msg)
    labels, lams, ys = [], [], []
    for label, (lam, y) in spectra.items():
        ya = np.asarray(y, dtype=np.float64)
        ok = np.all(np.isfinite(ya), axis=1)
        if ok.any():
            labels.append(label)
            lams.append(np.asarray(lam, dtype=np.float64)[ok])
            ys.append(ya[ok])
    if not ys:
        msg = "no wavelength is finite in every well"
        raise ValueError(msg)
    theta, se_naive, sigma = _solve(xa, ys, model, is_ph=is_ph)
    kept = np.ones(xa.size, dtype=bool)
    if screen is not None:
        # the screen is judged on the UNCONSTRAINED projection even when the
        # species are bounded: its cutoff was calibrated on that residual, and a
        # constrained solve cannot fit as closely, so screening the bounded fit
        # would silently change which wells are called broken
        c = _fractions(xa, theta, model, is_ph=is_ph)
        _, res, _ = _project(c, ys, well_scale=well_scale, sigma=sigma, floor=None)
        kept = _well_screen(res, sigma, alpha=screen)
        if not kept.all():
            xa = xa[kept]
            # ys are (wavelength, well): the kept wells are columns
            ys = [y[:, kept] for y in ys]
            theta, se_naive, sigma = _solve(xa, ys, model, is_ph=is_ph)
    c = _fractions(xa, theta, model, is_ph=is_ph)
    species, res, scale = _project(
        c, ys, well_scale=well_scale, sigma=sigma, floor=species_min
    )
    weighted = np.hstack([r / s for r, s in zip(res, sigma, strict=True)])
    # res[j] has shape (n_wells, n_lambda); store (n_lambda, n_wells) and R_s(w)
    resid_by_label = {
        label: np.asarray(r.T, dtype=np.float64)
        for label, r in zip(labels, res, strict=True)
    }
    well_rms_by_label = {
        label: np.asarray(np.sqrt(np.mean(r**2, axis=1)), dtype=np.float64)
        for label, r in zip(labels, res, strict=True)
    }
    se = se_acid = np.nan
    if jackknife:
        thetas = []
        for i in range(xa.size):
            keep = np.arange(xa.size) != i
            ti, *_ = _solve(
                xa[keep], [y[:, keep] for y in ys], model, is_ph=is_ph, theta0=theta
            )
            thetas.append(ti)
        tj = np.asarray(thetas)
        k1 = tj[:, 0]
        se = float(np.sqrt((k1.size - 1) / k1.size * np.sum((k1 - k1.mean()) ** 2)))
        if acid_state:
            k2 = tj[:, 0] - tj[:, 1]
            se_acid = float(
                np.sqrt((k2.size - 1) / k2.size * np.sum((k2 - k2.mean()) ** 2))
            )
    se_boot = np.nan
    ci_boot = (np.nan, np.nan)
    if n_boot > 0:
        se_boot, ci_boot = _bootstrap_wells(
            xa,
            ys,
            model,
            theta0=theta,
            is_ph=is_ph,
            n_boot=n_boot,
            seed=seed,
            strata=(
                None
                if strata is None
                else [str(v) for v in np.asarray(list(strata), dtype=object)[kept]]
            ),
        )
    return SpectralFit(
        K=float(theta[0]),
        se=se,
        se_naive=se_naive,
        hill=float(theta[-1]) if fit_hill else 1.0,
        k_acid=float(theta[0] - theta[1]) if acid_state else np.nan,
        se_acid=se_acid,
        species=dict(zip(labels, species, strict=True)),
        wavelengths=dict(zip(labels, lams, strict=True)),
        rms=dict(zip(labels, sigma, strict=True)),
        residual_sv=np.linalg.svd(weighted, compute_uv=False),
        n_wells=int(xa.size),
        well_scale=scale,
        kept=kept,
        residuals=resid_by_label,
        sigma=dict(zip(labels, sigma, strict=True)),
        well_rms=well_rms_by_label,
        se_boot=se_boot,
        ci_boot=ci_boot,
    )


def _edge_species_prior(
    clean: Mapping[str, tuple[np.ndarray, np.ndarray]],
    x: ArrayF,
    *,
    is_ph: bool,
    states: int,
    edge_frac: float = 0.25,
) -> dict[str, np.ndarray] | None:
    """Species spectra read off the titrant ends, without any fit.

    The prior mean of the species must not come from a least-squares fit on the
    *recorded* axis. That axis is exactly the one the latent model treats as
    noisy - a drifting electrode, an unverified pipetted concentration - so a
    prefit makes the prior inherit the bias the pooled axis exists to remove: on
    a synthetic plate whose replicate rows share one fraction but carry an axis
    off by 0.6, the least-squares fit reads 7.196 against a truth of 7.400, and a
    prior centred there caps what pooling can recover (7.344 instead of 7.40).

    The wells at the ends of the ladder are nearly pure, so their mean spectrum is
    an anchored but fit-free guess: ``state 0`` from the high-x end for a pH
    titration (deprotonated, anionic) or the low-x end for a ligand one (free),
    ``state 1`` from the other end. A three-state (acid) model has no pure well for
    its middle state, so it keeps the prefit prior and this returns ``None``.

    Measured, and it is not a cure. Parameter recovery with 12-15 synthetic
    plates at 4 chains x 2000 draws, truth K 7.400:

    =============  ==============  ======================
    prior centre   clean axis      axis off by 0.3 per row
    ==============  ==============  ======================
    prefit (default) -0.0035        -0.0278
    edges            +0.0804        -0.0053
    iterated         +0.0531        -0.0210
    ==============  ==============  ======================

    The edge mean is contaminated - the "most acidic" well is still a few per cent
    of the other species - and that contamination pulls K up by about 0.08 whether
    or not the axis is wrong. On a poisoned axis that upward pull happens to cancel
    the downward bias of the prefit, which is a coincidence and not something to
    rely on: its coverage there is fine, but on a clean axis it covers the truth
    0 of 15 times. Widening the prior (5x -> 20x the residual rms) makes both
    centres worse (-0.040 and -0.033), so the centre, not the width, is what
    matters.

    The conclusion is that the prior centre is not the lever: the residual bias
    under a 2.5 sigma axis offset is a property of the model at that offset, and
    the honest response to a badly recorded axis is to record it properly (calibrate
    the electrode, verify the concentration), not to hope a latent axis absorbs it.
    The prefit therefore stays the default, being right where the axis is right,
    which is the ordinary case; ``"edges"`` and ``"iterated"`` remain for studies
    that expect a contaminated axis.

    Parameters
    ----------
    clean : Mapping[str, tuple[np.ndarray, np.ndarray]]
        Per label, ``(wavelengths, Y[n_lambda, n_wells])`` as the fit receives it.
    x : ArrayF
        Titrant value per well.
    is_ph : bool
        pH titration or ligand binding; it decides which end is which state.
    states : int
        Number of species; anything but two falls back to the prefit.
    edge_frac : float
        Share of the wells counted as one end, at least two wells.

    Returns
    -------
    dict[str, np.ndarray] | None
        Per label a ``(states, n_lambda)`` prior mean, or ``None`` when the ends
        cannot carry it.
    """
    if states != 2 or x.size < 4:  # ruff: ignore[magic-value-comparison]
        return None
    order = np.argsort(np.asarray(x, dtype=np.float64), kind="stable")
    n_edge = max(2, round(edge_frac * x.size))
    low, high = order[:n_edge], order[-n_edge:]
    out: dict[str, np.ndarray] = {}
    for name, (_lam, values) in clean.items():
        ya = np.asarray(values, dtype=np.float64)

        with np.errstate(invalid="ignore"):
            acidic = np.nanmean(ya[:, low], axis=1)
            basic = np.nanmean(ya[:, high], axis=1)
        # state 0/1 follow _fractions: for a pH titration state 1 is the protonated
        # species (its weight is f = 1/(1+10^(x-K))), so it sits at the LOW-x end;
        # for a ligand, state 1 is the bound species, so it sits at the HIGH-x end
        prior = np.vstack([basic, acidic]) if is_ph else np.vstack([acidic, basic])
        if not np.all(np.isfinite(prior)):
            return None
        out[name] = prior
    return out


def _clean_spectra(
    x: ArrayF,
    spectra: Mapping[str, tuple[ArrayF, ArrayF]],
    *,
    x_sigma: float,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Validate the inputs and drop wavelengths non-finite in any well.

    Parameters
    ----------
    x : ArrayF
        Titrant value (pH or concentration) per well.
    spectra : Mapping[str, tuple[ArrayF, ArrayF]]
        Label to ``(wavelengths, Y)`` with ``Y`` of shape (n_lambda, n_wells),
        already corrected per well.
    x_sigma : float
        Prior SD of each well's latent axis value.

    Returns
    -------
    tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]
        The validated titrant axis and, per label, the cleaned
        ``(wavelengths, Y)`` pair with non-finite wavelengths dropped.

    Raises
    ------
    ValueError
        With fewer than four wells, a non-finite or non-positive ``x_sigma``,
        non-finite ``x``, or no scan with finite wavelengths.
    """
    xa = np.asarray(x, dtype=np.float64)
    if xa.size < _MIN_GLOBAL_WELLS or not np.isfinite(x_sigma) or x_sigma <= 0:
        msg = "global Bayes needs >=4 wells and a positive finite x_sigma"
        raise ValueError(msg)
    if not np.isfinite(xa).all():
        msg = "global Bayes needs a finite titrant axis"
        raise ValueError(msg)
    clean: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (lam, values) in spectra.items():
        y = np.asarray(values, dtype=np.float64)
        keep = np.all(np.isfinite(y), axis=1)
        if keep.any():
            clean[name] = (np.asarray(lam, dtype=np.float64)[keep], y[keep])
    if not clean:
        msg = "global Bayes needs at least one scan with finite wavelengths"
        raise ValueError(msg)
    return xa, clean


def fit_spectra_global_bayes(  # ruff: ignore[too-many-arguments]
    x: ArrayF,
    spectra: Mapping[str, tuple[ArrayF, ArrayF]],
    *,
    x_sigma: float,
    is_ph: bool = True,
    acid_state: bool = False,
    x_sigma_wells: ArrayF | None = None,
    species_basis: int | None = 24,
    species_min: float | None = None,
    x_pool: XPool = "free",
    x_groups: Sequence[int] | None = None,
    species_init: SpeciesInit = "prefit",
    species_prior_scale: float = 5.0,
    seed: int = 0,
    draws: int = 2000,
    chains: int = 2,
    cores: int | None = None,
    target_accept: float = 0.9,
    tune: int | None = None,
) -> az.InferenceData:
    """Bayesian whole-spectrum global fit with per-well latent titrant values.

    This experimental counterpart to :func:`fit_spectra_global` retains its
    mixture model and per-well amplitude: two species spectra, or three with
    ``acid_state``. Species spectra are nuisance parameters; scan-specific
    Gaussian residual scales are inferred jointly. Wavelength residuals are
    conditionally independent within each scan, an approximation that must be
    considered when interpreting posterior widths.

    The priors are seeded from a :func:`fit_spectra_global` run: ``E0``/``E1``
    (and ``E2``) are centered on the projected species spectra with a width of
    five residual RMS, a mild empirical-Bayes reuse of the same data (constant
    across ``K``, so the shape of the ``K`` posterior is not affected; the
    species draws are systematically a little narrow). Species state ordering
    follows :func:`~clophfit.fitting.models.binding_1site`'s convention: for
    ``is_ph=True`` state 1 carries the *low-pH* weight ``1 / (1 + 10**(pH -
    K))``, hence ``fraction = sigmoid(ln10 * (K - x_true))`` and ``E0`` tracks
    the high-pH spectrum.

    ``acid_state`` adds a third state below the main transition with the
    conventions of the least-squares twin (:func:`fit_spectra_global`): the
    sequential diprotic softmax of :func:`_fractions_rows`, a sampled
    ``delta`` so that ``pK2 = K - delta``, and its own ``E2_label`` species
    spectra, seeded from the acid-state least-squares solution. It is the
    same model the marginalized version samples
    (:func:`fit_spectra_global_bayes_marginal`), here with the species
    spectra kept as free parameters; the traces stay drop-in comparable.

    Input validation is the helper's (:func:`_clean_spectra`): fewer than
    four wells, a non-finite or non-positive ``x_sigma``, a non-finite
    ``x``, or no scan with finite wavelengths raise ``ValueError``.

    Parameters
    ----------
    x : ArrayF
        Titrant value (pH or concentration) per well.
    spectra : Mapping[str, tuple[ArrayF, ArrayF]]
        Label to ``(wavelengths, Y)`` with ``Y`` of shape (n_lambda, n_wells),
        already corrected per well; wavelengths holding a non-finite value in
        any well are dropped.
    x_sigma : float
        Prior SD of each well's latent axis value: ``x_true ~ N(x, x_sigma)``.
    is_ph : bool
        Henderson-Hasselbalch (pH) or Langmuir (ligand) titration axis.
    acid_state : bool
        Add the third (acid) state, as in the least-squares twin. pH
        titrations only; a ligand titration raises ``ValueError``.
    x_sigma_wells : ArrayF | None
        Per-well prior SD overriding ``x_sigma``, used when the wells' axis
        error is not constant - a serial dilution errors proportionally, so its
        ladder has a 200-fold spread and one scalar is wrong at both ends.
        ``None`` keeps the scalar (the pH case). Only the ``free`` axis uses it.
    species_basis : int | None
        Coefficients of the clamped cubic B-spline basis the species spectra
        are sampled in, or ``None`` for one free value per wavelength (the
        historical parameterization). The basis is not a convenience: with one
        parameter per wavelength the species block is ~450-dimensional on a
        226-wavelength scan, the K posterior moves by fewer than 15 effective
        draws at 2000 draws, and no budget tested recovers it, because a
        coordinated move of the spectra can mimic a shift of K. At 24
        coefficients the same model reaches bulk ESS of a few hundred and
        reproduces the least-squares species to within the residual scale.
        ``E0_``/``E1_``/``E2_`` are still written at full wavelength
        resolution, so the outputs are unchanged.
    species_min : float | None
        Censor the *reported* species draws at this value (see
        :func:`_censor_species_draws`). It runs after sampling, so the posterior
        of ``K``, of the latent axis and of the noise scales is exactly the
        unconstrained one - a hard bound on a sampled species is a truncated
        prior, which is a different model, and this is not that. ``0`` is the
        physical floor for fluorescence; ``None`` leaves the draws untouched.
    x_pool : XPool
        How the wells' latent titrant axis is pooled across replicate wells
        (see :func:`~clophfit.fitting.bayes.create_x_true_pooled`): ``"free"``
        gives every well its own ``x_true ~ N(x, x_sigma)``; ``"shared"`` gives
        the wells of one replicate group a single truth; ``"partial"`` lets the
        group share a truth and infers how far a well may still deviate.
    x_groups : Sequence[int] | None
        Replicate-group index per well, from
        :func:`~clophfit.fitting.bayes.well_groups`; required by ``"shared"`` and
        ``"partial"``.
    species_init : SpeciesInit
        Where the species prior's *centre* comes from: ``"prefit"`` (the
        least-squares species, the default), ``"edges"`` (the mean spectrum at each
        end of the ladder, fit-free) or ``"iterated"`` (one pass with ``"edges"``,
        then re-seed from that posterior). See :func:`_edge_species_prior` for the
        measured recovery table: none of them is uniformly right, and the prefit is
        the one that is right when the recorded axis is.
    species_prior_scale : float
        Width of the species prior, in units of the least-squares residual rms.
        Widening it makes recovery worse at both prior centres (-0.040 and -0.033
        against -0.028 at the default 5), so it is exposed for study rather than
        tuned.
    seed : int
        Random seed; a fixed seed reproduces the posterior.
    draws : int
        Posterior draws per chain.
    chains : int
        Number of NUTS chains.
    cores : int | None
        Chain parallelism; None chains in parallel.
    target_accept : float
        NUTS target acceptance, for better mixing at the price of step size.
    tune : int | None
        Tuning draws; None keeps ``draws // 2``.


    Returns
    -------
    az.InferenceData
        Posterior draws for ``K``, the latent axis per well, the per-well
        amplitude and the reconstructed species spectra and noise scales
        for each scan, plus ``delta`` with an acid state, with the
        log-likelihood attached so the comparison scripts can compute elpd
        across methods.

    Raises
    ------
    ValueError
        With fewer than four wells, no usable wavelength, a non-finite or
        non-positive ``x_sigma``, or an acid state on a ligand titration.
    """
    xa, clean = _clean_spectra(x, spectra, x_sigma=x_sigma)
    if acid_state and not is_ph:
        msg = "the acid state is defined for pH titrations only"
        raise ValueError(msg)
    init = fit_spectra_global(
        xa, clean, is_ph=is_ph, acid_state=acid_state, well_scale=True, jackknife=False
    )
    lo, hi = _k_bounds(xa, is_ph=is_ph)
    states = 3 if acid_state else 2
    # Seed the chains from the least-squares solution, as the marginalized
    # twin does: the pK of the acid state is only identified relative to K.
    edge_prior = (
        _edge_species_prior(clean, xa, is_ph=is_ph, states=3 if acid_state else 2)
        if species_init in {"edges", "iterated"}
        else None
    )
    if species_init == "iterated":
        # one pass on the pooled axis with the fit-free prior, then re-seed the
        # species from THAT posterior: the prior is then free of the recorded axis
        # without being a raw average of near-pure wells
        first = fit_spectra_global_bayes(
            x,
            spectra,
            x_sigma=x_sigma,
            is_ph=is_ph,
            acid_state=acid_state,
            species_basis=species_basis,
            x_pool=x_pool,
            x_groups=x_groups,
            species_init="edges",
            seed=seed,
            draws=max(draws // 2, 200),
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            tune=tune,
        )
        edge_prior = {
            name: np.median(
                np.stack([
                    np.asarray(first.posterior[f"E{s}_{name}"].values)
                    for s in range(3 if acid_state else 2)
                ]),
                axis=(1, 2),
            )
            for name in clean
        }
    theta_start = {"K": float(np.clip(init.K, lo + 1e-9, hi - 1e-9))}
    if acid_state:
        theta_start["delta"] = float(
            np.clip(init.K - init.k_acid, _DELTA_MIN + 1e-9, _DELTA_MAX - 1e-9)
        )
    with pm.Model():
        k = pm.Uniform("K", lower=lo, upper=hi)
        delta = (
            pm.Uniform("delta", lower=_DELTA_MIN, upper=_DELTA_MAX)
            if acid_state
            else None
        )
        x_true = create_x_true_pooled(
            xa,
            pool=x_pool,
            x_sigma=x_sigma,
            groups=x_groups,
            x_sigma_wells=x_sigma_wells,
        )
        fraction = _fractions_rows(
            k, delta, None, x_true, is_ph=is_ph, acid_state=acid_state
        )
        amp_raw = pm.LogNormal("amplitude_raw", mu=0.0, sigma=0.25, shape=xa.size)
        amplitude = pm.Deterministic(
            "amplitude",
            amp_raw / pt.mean(amp_raw),  # type: ignore[no-untyped-call]
        )
        for name, (_lam, y) in clean.items():
            species = edge_prior[name] if edge_prior is not None else init.species[name]
            resid_scale = max(init.rms[name], 1e-6)
            n_lam = y.shape[0]
            n_coef = int(species_basis) if species_basis is not None else 0
            use_basis = _MIN_BASIS <= n_coef < n_lam
            if use_basis:
                basis = _species_basis(n_lam, n_coef)
                e_states = [
                    pm.Deterministic(
                        f"E{s}_{name}",
                        pt.dot(  # type: ignore[no-untyped-call]
                            pt.as_tensor(basis),
                            pm.Normal(
                                f"c{s}_{name}",
                                mu=np.asarray(basis.T @ species[s], dtype=np.float64),
                                sigma=species_prior_scale * resid_scale,
                                shape=basis.shape[1],
                            ),
                        ),
                    )
                    for s in range(states)
                ]
            else:
                e_states = [
                    pm.Normal(
                        f"E{s}_{name}",
                        mu=species[s],
                        sigma=species_prior_scale * resid_scale,
                        shape=n_lam,
                    )
                    for s in range(states)
                ]
            # fraction's columns are the states, so the mixture is one dot
            m_stack = pt.stack(e_states)
            sigma = pm.HalfNormal(f"sigma_{name}", sigma=2 * resid_scale)
            mu = amplitude[:, None] * pt.dot(fraction, m_stack)  # type: ignore[no-untyped-call]
            pm.Normal(f"obs_{name}", mu=mu, sigma=sigma, observed=y.T)
        # The least-squares K starts the chains (clipped into the Uniform's
        # interior, a bound-hugging least-squares K would start NUTS on an edge).
        # It passes as pm.sample(initvals=...), sampler-level, not as a model
        # initval: posterior machinery (log-likelihood computation) rejects a
        # graph with non-default rvs_to_initial_values under the nutpie backend.
        idata = pm.sample(
            draws,
            tune=draws // 2 if tune is None else tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            random_seed=seed,
            initvals=theta_start,
            nuts_sampler=NUTS_SAMPLER,
            return_inferencedata=True,
            progressbar=False,
        )
        pm.compute_log_likelihood(idata)  # for elpd comparisons across methods
        if species_min is not None:
            _censor_species_draws(idata, floor=species_min)
        return idata


_RIDGE = 4.0  # precision of the level/linear drift: drift SD ~0.5 in normalized units


def _censor_species_draws(idata: az.InferenceData, *, floor: float) -> None:
    """Censor the reported species draws at ``floor``, in place.

    This is a *reporting* projection, not a posterior: it runs after sampling, so
    the draws of K, of the latent titrant axis, of the amplitudes and of the noise
    scales are exactly the unconstrained ones. It has to be that way - in the
    marginalized model the species are integrated out, so a hard lower bound on
    them cannot enter the likelihood without becoming a different model (a
    truncated Gaussian), which is a method of its own and not a floor.

    Censoring rather than re-solving keeps each model's own species scale: the
    draws already carry the prior's shrinkage toward the least-squares species and
    the spline's smoothness, and a fresh bounded least-squares solve would throw
    both away. The cost is that the result is a censored draw, not the mean of a
    truncated posterior - the flat run at the floor in a plot is exactly that.
    """
    post = idata.posterior
    for var in list(post.data_vars):
        # species are stored as E0_<scan>, E1_<scan> (and E2_ with an acid state)
        is_species = var.startswith("E") and var[1:2].isdigit() and var[2:3] == "_"
        if is_species:
            da = post[var]
            post[var] = xr.DataArray(
                np.maximum(np.asarray(da.values), floor),
                dims=da.dims,
                coords=da.coords,
            )


def _well_screen(
    residuals: Sequence[np.ndarray], sigma: Sequence[float], *, alpha: float = 0.05
) -> np.ndarray:
    """Flag wells whose whole-spectrum residual is larger than the scan's noise.

    The band path screens individual (well, band) points with a studentized
    residual. A whole-spectrum fit has no such points: every well contributes a
    spectrum, so the analogue is a *well* whose standardized residual norm is
    beyond what the scan's own residual scale predicts. The statistic is the
    squared norm of a well's residuals divided by a robust scale, which is
    chi-square with as many degrees of freedom as that well has wavelengths; a
    well is dropped when it is in that tail at ``alpha`` **and** above three
    times the plate's median statistic, so a clean plate does not lose a well to
    the nominal level alone (the shared species spectra eat a few degrees of
    freedom).

    Parameters
    ----------
    residuals : Sequence[np.ndarray]
        Per scan, the ``(n_wells, n_lambda)`` residual matrix of a first fit.
    sigma : Sequence[float]
        Per scan, the residual scale of that fit, used as a floor for the robust
        scale (never as the scale itself: a broken well inflates it and
        standardizes itself away).
    alpha : float
        Family-wise level of the chi-square tail, e.g. 0.05.

    Returns
    -------
    np.ndarray
        Boolean mask of the wells to keep.
    """
    # The scale must be robust, not the fitted one: the residual scale is
    # estimated from all the wells, so a broken well inflates it and standardizes
    # itself away (masking). The median absolute residual does not move for one
    # bad well in thirty, and 1.4826 x MAD is the Gaussian-consistent scale.
    d2 = np.zeros(len(residuals[0]))
    dof = 0
    for res, sd in zip(residuals, sigma, strict=True):
        robust = 1.4826 * float(np.median(np.abs(res)))
        scale = max(min(robust, sd), 1e-12)
        d2 += np.sum((res / scale) ** 2, axis=1)
        dof += res.shape[1]
    d2 /= len(residuals)
    cutoff = float(chi2.ppf(1.0 - alpha, max(dof, 1)))
    # Two conditions, both conservative: the well must be in the chi-square tail
    # *and* stand out from the plate's own wells (three times the median d2), so a
    # clean plate with the shared species eating a few degrees of freedom does not
    # lose a well to the nominal alpha alone.
    keep = (d2 <= cutoff) | (d2 <= 3.0 * float(np.median(d2)))
    minimum = max(6, len(d2) // 2)
    if int(keep.sum()) < minimum:  # a screen that eats the plate is not a screen
        order = np.argsort(d2)
        keep = np.zeros_like(keep)
        keep[order[:minimum]] = True
    return keep


def _species_basis(n_lam: int, n_coef: int) -> np.ndarray:
    """Return an orthonormal clamped cubic B-spline design matrix (n_lam, n_coef).

    The species spectra of a fluorescence titration are smooth, so sampling one
    value per wavelength gives the sampler hundreds of nearly redundant
    parameters: on the 226-wavelength excitation scan the free-parameter
    posterior does not move (bulk ESS of K below 15 at any usable budget), while
    a 24-coefficient basis reaches an ESS in the hundreds. Clamped cubic knots
    keep the first and last wavelength exact, which a Fourier basis does not: the
    scan ends inside the anionic band and a truncated cosine fit rings there.

    Columns are orthonormalized so a Normal prior of width ``w`` on the
    coefficients induces the same ``w`` per wavelength that the per-wavelength
    parameterization used. That orthonormalisation costs the partition of unity,
    so a non-negative coefficient vector no longer implies a non-negative
    spectrum - see :func:`_species_basis_raw` when that property is wanted.
    """
    degree = 3
    grid = np.linspace(0.0, 1.0, n_lam)
    n_inner = max(n_coef - degree - 1, 1)
    inner = np.linspace(0.0, 1.0, n_inner + 2)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])
    design = BSpline.design_matrix(grid, knots, degree).toarray()
    basis, _ = np.linalg.qr(design)
    return np.asarray(basis, dtype=np.float64)


def _species_basis_raw(n_lam: int, n_coef: int) -> np.ndarray:
    """Build the clamped cubic B-spline design matrix, un-orthonormalised.

    Unlike :func:`_species_basis` this keeps the partition of unity: the columns
    are the B-spline basis functions, each non-negative and summing to one at
    every wavelength. That property is what makes a non-negativity constraint
    expressible at all - a non-negative coefficient vector then gives a
    non-negative spectrum exactly, with no projection afterwards - so it is the
    basis to use when the species must be bounded below.

    The cost is that the prior width is no longer uniform per wavelength: a
    coefficient controls the spectrum near its own knot, and the ends are
    controlled by one coefficient each while an interior stretch is shared by
    four. A Normal prior on the coefficients is therefore a smoothness prior of
    a different shape than the orthonormal basis gives, which is why the default
    stays orthonormal and this one is opt-in.

    Parameters
    ----------
    n_lam : int
        Number of wavelengths.
    n_coef : int
        Number of basis functions.

    Returns
    -------
    np.ndarray
        ``(n_lam, n_coef)`` design matrix, non-negative with rows summing to 1.
    """
    degree = 3
    grid = np.linspace(0.0, 1.0, n_lam)
    n_inner = max(n_coef - degree - 1, 1)
    inner = np.linspace(0.0, 1.0, n_inner + 2)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])
    return np.asarray(BSpline.design_matrix(grid, knots, degree).toarray(), np.float64)


def _as_tensor(value: object) -> pm.math.TensorVariable:
    """Wrap ``value`` as a typed pytensor variable (type checker pacifier)."""
    return pt.as_tensor_variable(
        value  # type: ignore[arg-type, unused-ignore]
    )


_SMOOTH_RHO = 10.0  # for the per-well smooth-noise correlation (see below)


def _smooth_corr(n: int) -> np.ndarray:
    """Unit-normalized smooth error correlation along wavelength.

    ``Sigma = inv(SMOOTH_RHO D'D + I)``: level and linear drifts have unit
    SD, higher-order shapes are shrunk, so ``smooth`` amplitude draws scale
    the whole block and cover slowly varying per-well residuals (an AR(1) or
    offset-sized error) without touching the shared species spectra.
    """
    d2 = _second_difference(n)
    return np.linalg.inv(_SMOOTH_RHO * (d2.T @ d2) + np.eye(n))


def _second_difference(n: int) -> np.ndarray:
    """Build the (n-2, n) second-difference matrix; a smooth spectrum has tiny rows."""
    d2 = np.zeros((n - 2, n))
    for i in range(n - 2):
        d2[i, i : i + 3] = (1.0, -2.0, 1.0)
    return d2


def posterior_residual_diagnostics(
    trace: object,
    spectra: Mapping[str, tuple[ArrayF, ArrayF]],
    *,
    is_ph: bool = True,
) -> dict[str, dict[str, float]]:
    """Rank and scale of a whole-spectrum Bayes fit's residual, post hoc.

    ``sv_ratio`` is the ratio of the first two singular values of the
    standardized residual matrix (wells x wavelengths). It is a *structure*
    diagnostic, not a fit statistic: O(1) means the leftover is noise, much
    larger means one coherent direction survives - a third species, a wavelength
    drift, a well-correlated artefact - so it says where the two-state model is
    inadequate, never how well it fits. ``rms_std`` is the scale half (RMS of the
    same matrix; 1 means the residual matches the model's own noise).

    Works on both whole-spectrum parameterizations: the free-species fit stores
    spline coefficients (``c0_``/``c1_``), the marginalized one attaches the
    species draws (``E0_``/``E1_``). The mean is rebuilt at the posterior median
    of each parameter, so this runs on a saved trace without refitting.

    Parameters
    ----------
    trace : object
        Posterior of :func:`fit_spectra_global_bayes` or its marginalized twin.
    spectra : Mapping[str, tuple[ArrayF, ArrayF]]
        The scans the fit consumed, ``(wavelengths, Y[n_lambda, n_wells])``.
    is_ph : bool
        pH titration (else ligand binding).

    Returns
    -------
    dict[str, dict[str, float]]
        Per scan: ``sv_ratio``, ``rms_std`` and ``n_lam``.

    Raises
    ------
    ValueError
        When the trace carries neither the coefficients nor the species draws,
        or the fit used the acid state, whose three-state fractions this helper
        does not reimplement.
    """
    post = trace.posterior  # type: ignore[attr-defined]
    if "delta" in post:
        msg = (
            "the acid state's three-state fractions are not reimplemented here; "
            "read sv_ratio from the least-squares fit of the same plate instead"
        )
        raise ValueError(msg)

    def med(name: str) -> np.ndarray:
        vals = np.asarray(post[name].values)
        return np.median(vals.reshape(-1, *vals.shape[2:]), axis=0)

    k = float(np.mean(np.atleast_1d(med("K"))))
    n_wells = int(np.asarray(next(iter(spectra.values()))[1]).shape[1])
    # the pooled axis stores several `x_true_*` companions (`_group_z`,
    # `_well_sd`, `_anchor`, ...); the axis itself is the one with one value per
    # well, so pick by name suffix and length, never by prefix alone
    axis = None
    for cand_name in (v for v in post.data_vars if str(v).startswith("x_true")):
        tail = str(cand_name).removeprefix("x_true")
        if any(key in tail for key in ("_group", "_well", "_anchor", "_sd", "_z")):
            continue
        cand = np.asarray(med(cand_name))
        if cand.ndim == 1 and cand.size == n_wells:
            axis = cand
            break
    if axis is None:
        msg = f"no per-well x_true in the trace for {n_wells} wells"
        raise ValueError(msg)
    amp = np.atleast_1d(med("amplitude"))
    # the basic fraction on pH (species order: deprotonated, protonated) and the
    # free fraction on a ligand axis (species order: free, bound)
    frac = 1.0 / (1.0 + 10.0 ** (k - axis)) if is_ph else k / (k + np.abs(axis))
    rows = np.vstack([frac, 1.0 - frac]).T

    out: dict[str, dict[str, float]] = {}
    for name, (lam, y) in spectra.items():
        n_lam = np.asarray(lam).size
        if f"E0_{name}" in post:
            # the marginalized fitter attaches the species draws, already at full
            # wavelength resolution
            species = np.vstack([med(f"E{s}_{name}") for s in range(2)])
        elif f"c0_{name}" in post:
            basis = _species_basis(n_lam, np.asarray(post[f"c0_{name}"]).shape[-1])
            species = np.vstack([basis @ med(f"c{s}_{name}") for s in range(2)])
        else:
            msg = f"trace has no species draws for scan {name!r}"
            raise ValueError(msg)
        sigma = float(med(f"sigma_{name}"))
        mu = amp[:, None] * (rows @ species)
        resid = (np.asarray(y, dtype=float).T - mu) / sigma
        sv = np.linalg.svd(resid, compute_uv=False)
        # the same two tests the least-squares path gets, on the same ordering:
        # along wavelength within each well, wells concatenated (Fortran order)
        from scipy.stats import kstest  # ruff: ignore[import-outside-top-level]

        from clophfit.fitting.residual_tests import (  # ruff: ignore[import-outside-top-level]
            ljung_box,
            reduced_chi2,
        )

        flat = resid.ravel(order="F")
        # species coefficients (two states) + one amplitude per well + sigma
        n_species = (
            np.asarray(post[f"c0_{name}"]).shape[-1] if f"c0_{name}" in post else n_lam
        )
        n_params = 2 * n_species + int(amp.size) + 1
        chi = reduced_chi2(flat, n_params)
        lb = ljung_box(flat, max_lag=10)
        ks = kstest(flat, "norm")
        out[name] = {
            "sv_ratio": float(sv[0] / sv[1])
            if sv.size > 1 and sv[1] > 0
            else float("nan"),
            "rms_std": float(np.sqrt(np.mean(resid**2))),
            "n_lam": int(n_lam),
            "chi2_per_dof": chi["chi2_per_dof"],
            "chi2_p": chi["p"],
            "lb_p_wavelength": lb["p"],
            "lb_max_abs_rho": lb["max_abs_rho"],
            "ks_p": float(ks.pvalue),
        }
    return out


def _fractions_rows(  # ruff: ignore[too-many-arguments]
    k: pm.math.TensorVariable,
    delta: pm.math.TensorVariable | float | None,
    hill: pm.math.TensorVariable | float | None,
    axis: pm.math.TensorVariable,
    *,
    is_ph: bool,
    acid_state: bool,
) -> pm.math.TensorVariable:
    """Symbolic state-fraction rows (columns S0..): the pytensor twin of ``_fractions``.

    As there, ``hill`` stays 1 and ``delta`` unused outside the branches that
    need them; the acid-state columns are the sequential diprotic softmax.
    The parameters are pytensor variables inside the model, floats for the
    plain-function path.
    """
    ln10 = np.log(10.0)
    if not acid_state:
        h = 1.0 if hill is None else hill
        if is_ph:
            f = pm.math.sigmoid(h * ln10 * (k - axis))
        else:
            ratio = (axis / k) ** h
            f = ratio / (1 + ratio)
        return pt.stack([1 - f, f], axis=1)
    if delta is None:
        msg = "the acid state needs a delta"
        raise ValueError(msg)
    h = 1.0 if hill is None else hill
    k2 = k - delta
    logs = pt.stack(
        [
            pt.zeros_like(axis),  # type: ignore[no-untyped-call]
            h * (k - axis) * ln10,
            (h * (k - axis) + (k2 - axis)) * ln10,
        ],
        axis=1,
    )
    mx = pt.max(logs, axis=1, keepdims=True)  # type: ignore[no-untyped-call]
    ex = pt.exp(logs - mx)
    return ex / pt.sum(ex, axis=1, keepdims=True)  # type: ignore[no-untyped-call]


def _conditional_species_draws(  # ruff: ignore[too-many-arguments, too-many-statements]
    idata: az.InferenceData,
    clean: dict[str, tuple[np.ndarray, np.ndarray]],
    means: dict[str, np.ndarray],
    *,
    is_ph: bool,
    fit_hill: bool,
    acid_state: bool,
    seed: int,
    scale: float = 1.0,
) -> None:
    """Reconstruct conditional species-spectrum draws and attach them in place.

    With the species spectra marginalized out of the likelihood the sampler
    never draws them; for each posterior draw this draws once from the exact
    Gaussian conditional of the stacked ``(E_0..E_{S-1}, b_w)`` vector given
    all wells (the species prior is centered on ``means``), with the
    per-well ``smooth`` residuals integrated out of ``(E, b)``'s likelihood
    block. The species spectra stay available to the plots and downstream
    checks exactly as in the free-parameter version.

    ``clean``, ``means`` and the trace's noise scales must all be in the same
    units. The fitter normalises the spectra by ``top`` before sampling, so it
    passes the normalised data here and converts the result back with
    ``scale``: mixing a normalised ``means`` with raw ``y`` made the prior term
    (order 1e-2) vanish against the data term, and the reconstructed species
    came back order 1e6, with the free state negative.
    """
    post = idata.posterior
    chains, ndraws = post.dims["chain"], post.dims["draw"]

    def flat(v: str) -> np.ndarray:
        arr = np.asarray(post[v].values)
        return arr.reshape(chains * ndraws, *arr.shape[2:])

    k_draws = flat("K")
    delta_draws = flat("delta") if acid_state else np.zeros_like(k_draws)
    hill_draws = flat("hill") if fit_hill else np.ones_like(k_draws)
    x_draws = flat("x_true")
    amp = flat("amplitude")
    n_wells = x_draws.shape[1]
    total = x_draws.shape[0]
    model = _Model(acid_state=acid_state, fit_hill=fit_hill, well_scale=False)
    rng = np.random.default_rng(seed + 1)
    for name, (_lam, y_raw) in clean.items():
        # solve in the sampler's normalised units; ``means`` and the noise
        # scales are normalised too, so ``y`` has to be
        y = y_raw / scale
        n_lam = y.shape[0]
        curv = _second_difference(n_lam).T @ _second_difference(n_lam)
        bmat = _smooth_corr(n_lam)
        ones_l = np.ones(n_lam)
        s_e = flat(f"species_scale_{name}")
        sig = flat(f"sigma_{name}")
        s_b = flat(f"offset_{name}")
        smooth = flat(f"smooth_{name}")
        states = 3 if acid_state else 2
        out = np.empty((total, states, n_lam))
        for i in range(total):
            theta = [float(k_draws[i])]
            if acid_state:
                theta.append(float(delta_draws[i]))
            if fit_hill:
                theta.append(float(hill_draws[i]))
            c = _fractions(x_draws[i], np.asarray(theta), model, is_ph=is_ph)
            # exact Gaussian conditional of (E stacked, per-well offsets b_w):
            # y_w | E, b_w ~ N(..., sigma^2 I + smooth^2 B) per well, so the
            # likelihood terms use that block's inverse instead of 1/sigma^2
            prec_e = curv / s_e[i] ** 2 + _RIDGE * np.eye(n_lam)
            uinv = np.linalg.inv(smooth[i] ** 2 * bmat + sig[i] ** 2 * np.eye(n_lam))
            one_u = uinv @ ones_l
            prec = np.zeros((states * n_lam + n_wells, states * n_lam + n_wells))
            gmat = np.einsum("w,ws,wt->st", amp[i] ** 2, c, c)
            prec[: states * n_lam, : states * n_lam] = np.kron(np.eye(states), prec_e)
            prec[: states * n_lam, : states * n_lam] += np.kron(gmat, uinv)
            for w in range(n_wells):
                a_c = amp[i][w] * c[w]  # (S,)
                for s in range(states):
                    prec[s * n_lam : (s + 1) * n_lam, states * n_lam + w] = (
                        a_c[s] * one_u
                    )
                    prec[states * n_lam + w, s * n_lam : (s + 1) * n_lam] = (
                        a_c[s] * one_u
                    )
                prec[states * n_lam + w, states * n_lam + w] = 1.0 / s_b[
                    i
                ] ** 2 + float(one_u.sum())
            prec[np.diag_indices(states * n_lam + n_wells)] += 1e-9
            rhs = np.zeros(states * n_lam + n_wells)
            auy = (uinv @ y) * amp[i]  # (n_lam, n_wells)
            for s in range(states):
                rhs[s * n_lam : (s + 1) * n_lam] = (
                    prec_e @ means[name][s] + auy @ c[:, s]
                )
            # the offset rows carry 1' U^-1 y_w, the same U^-1 the precision
            # block above uses: beta = Prec^-1 rhs, so the data term contributes
            # 1'U^-1 y_w to the offset row and 1'U^-1 1 to its diagonal. A
            # further 1/sigma^2 makes the mean a multiple of the well sums (
            # verified against the exact conditional: b came out ~10^4x too
            # large), which corrupts E0_/E1_/E2_ while leaving K and x_true
            # untouched - it is a post-hoc draw, invisible to every diagnostic.
            rhs[states * n_lam :] = (uinv @ y).sum(axis=0)
            chol = np.linalg.cholesky(prec)
            step = np.linalg.solve(chol, rhs) + rng.standard_normal(chol.shape[0])
            draw = np.linalg.solve(chol.T, step)
            out[i] = draw[: states * n_lam].reshape(states, n_lam)
        for s in range(states):
            post[f"E{s}_{name}"] = xr.DataArray(
                out.reshape(chains, ndraws, states, n_lam)[:, :, s, :] * scale,
                dims=("chain", "draw", f"lambda_{name}"),
            )


def _joint_marginal_logp(  # ruff: ignore[too-many-arguments]
    y_flat: pm.math.TensorVariable,
    mu_flat: pm.math.TensorVariable,
    q_wells: pm.math.TensorVariable,
    inwell: pm.math.TensorVariable,
    prec_e: pm.math.TensorVariable,
    *,
    states: int,
    n_wells: int,
    n_lam: int,
) -> pm.math.TensorVariable:
    """Exact log density of the stacked-wells marginal Gaussian.

    The marginal covariance over all wells' wavelengths is
    ``kron(U U', Sigma_E) + kron(I_wells, inwell)`` with ``U = q_wells`` of
    rank <= ``states``, i.e. ``A + W M W'`` with ``A = kron(I, inwell)`` and
    ``M = kron(I_states, Sigma_E)``; by the matrix determinant lemma the
    quadratic form and log determinant reduce to per-well and
    ``(states n_lam)``-sized algebra instead of one dense
    ``(n_wells n_lam)^3`` factorization. ``prec_e`` is ``Sigma_E^{-1}``.
    """
    n_eff = n_wells * n_lam
    jit = _as_tensor(np.eye(n_lam)) * 1e-9  # keeps the cholesky finite
    chol_in = pt.linalg.cholesky(inwell + jit)
    eye_l = _as_tensor(np.eye(n_lam))
    inwell_inv = pt.linalg.solve_triangular(
        pt.transpose(chol_in),  # type: ignore[no-untyped-call,unused-ignore]
        pt.linalg.solve_triangular(chol_in, eye_l, lower=True),  # type: ignore[no-untyped-call,unused-ignore]
        lower=False,
    )  # type: ignore[no-untyped-call,unused-ignore]
    chol_pe = pt.linalg.cholesky(prec_e + jit)
    logdet_pe = 2 * pt.sum(
        pt.log(pt.diagonal(chol_pe, axis1=-2, axis2=-1))  # type: ignore[no-untyped-call,unused-ignore]
    )  # type: ignore[no-untyped-call,unused-ignore]
    resid = (y_flat - mu_flat).reshape((n_wells, n_lam))
    al = pt.linalg.solve_triangular(
        chol_in,
        pt.transpose(resid),  # type: ignore[no-untyped-call,unused-ignore]
        lower=True,
    )  # type: ignore[no-untyped-call,unused-ignore]
    quad = pt.sum(al**2)  # type: ignore[no-untyped-call,unused-ignore]
    ra = pt.linalg.solve_triangular(
        pt.transpose(chol_in),  # type: ignore[no-untyped-call,unused-ignore]
        al,  # type: ignore[no-untyped-call,unused-ignore]
        lower=False,
    )  # type: ignore[no-untyped-call,unused-ignore]  # inwell^{-1} r
    z = pt.dot(
        pt.transpose(q_wells),  # type: ignore[no-untyped-call,unused-ignore]
        pt.transpose(ra),  # type: ignore[no-untyped-call,unused-ignore]
    )  # type: ignore[no-untyped-call,unused-ignore]
    gg = pt.dot(
        pt.transpose(q_wells),  # type: ignore[no-untyped-call,unused-ignore]
        q_wells,  # type: ignore[no-untyped-call,unused-ignore]
    )  # type: ignore[no-untyped-call,unused-ignore]
    qmat = (
        pt.eye(states)[:, None, :, None] * prec_e[None, :, None, :]  # type: ignore[no-untyped-call,unused-ignore]
        + gg[:, None, :, None] * inwell_inv[None, :, None, :]
    ).reshape((states * n_lam, states * n_lam))
    chol_q = pt.linalg.cholesky(qmat + _as_tensor(np.eye(states * n_lam)) * 1e-9)
    alpha_q = pt.linalg.solve_triangular(
        chol_q,
        z.reshape((states * n_lam, 1)),  # type: ignore[no-untyped-call,unused-ignore]
        lower=True,
    )  # type: ignore[no-untyped-call,unused-ignore]
    quad -= pt.sum(alpha_q**2)  # type: ignore[no-untyped-call,unused-ignore]
    logdet_in = 2 * pt.sum(
        pt.log(pt.diagonal(chol_in, axis1=-2, axis2=-1))  # type: ignore[no-untyped-call,unused-ignore]
    )  # type: ignore[no-untyped-call,unused-ignore]
    logdet_q = 2 * pt.sum(
        pt.log(pt.diagonal(chol_q, axis1=-2, axis2=-1))  # type: ignore[no-untyped-call,unused-ignore]
    )  # type: ignore[no-untyped-call,unused-ignore]
    # log|cov| = n_wells log|inwell| - S log|P_E| + log|Q|
    logdet = n_wells * logdet_in - states * logdet_pe + logdet_q
    return -0.5 * (quad + logdet + n_eff * np.log(2 * np.pi))  # type: ignore[no-untyped-call,unused-ignore]


def fit_spectra_global_bayes_marginal(  # ruff: ignore[too-many-arguments]
    x: ArrayF,
    spectra: Mapping[str, tuple[ArrayF, ArrayF]],
    *,
    x_sigma: float,
    is_ph: bool = True,
    fit_hill: bool = False,
    acid_state: bool = False,
    x_sigma_wells: ArrayF | None = None,
    species_min: float | None = None,
    x_pool: XPool = "free",
    x_groups: Sequence[int] | None = None,
    species_init: SpeciesInit = "prefit",
    species_prior_scale: float = 5.0,
    seed: int = 0,
    draws: int = 2000,
    chains: int = 2,
    cores: int | None = None,
    target_accept: float = 0.9,
    tune: int | None = None,
) -> az.InferenceData:
    """Bayesian whole-spectrum global fit with the species spectra marginalized.

    The same generative model as :func:`fit_spectra_global_bayes` - two-state
    mixture, per-well amplitude, latent titrant axis - but the species spectra
    are eliminated analytically instead of sampled: they carry a Gaussian
    prior centered on the least-squares species spectra with a smooth
    covariance (second-difference precision scaled by ``species_scale``, the
    level/linear drift variance fixed), and, being linear in the likelihood,
    integrate out exactly. Because the species spectra are shared by every
    well, the exact marginal couples all wells: each scan contributes one
    multivariate Gaussian over all wells' wavelengths with cross-well blocks
    ``a_w a_w' (C_w . C_w') Sigma_E``, so the sampler holds a handful of
    physical parameters (``K``, ``x_true``, ``amplitude``, per-scan ``sigma``
    and ``offset`` scales) instead of two 30-60 dimensional species vectors
    per scan, removing the strongly correlated posterior geometry of the
    free-parameter version.


    The latent axis takes the same ``x_pool`` structure as the free-species fit:
    ``"free"`` gives every well its own truth, ``"shared"`` gives the wells of one
    replicate group a single one, and ``"partial"`` shares a group truth while
    inferring how far a well may deviate.

    Two refinements against :func:`fit_spectra_global_bayes`:

    - the species covariance is a smoothness prior with a data-free shape;
      the centering on the least-squares species spectra is the same
      documented empirical-Bayes reuse the free-parameter version makes, and
      it is what keeps the mean structure - and with it ``K`` - identified
      despite the per-well amplitude;
    - per-well noise is a two-component covariance: white ``sigma`` plus a
      wavelength-correlated ``smooth`` block (``inv(RHO D'D + I)``), plus an
      ``offset`` scale per scan contributing an ``s_b^2 * J`` block. Those
      give the sampler somewhere to put systematically shaped residuals - the
      correlated-along-wavelength errors noted in the module docstring -
      instead of letting the shared species spectra absorb them. Coverage
      testing with AR(1) wavelength noise (the evaluation is in the method-sweep
      summary, not in the package)
      shows the free-parameter version undercovers there (0.30-0.85 observed
      95% coverage) and the noise model here directly targets that failure;
      the marginalized fitter itself still undercovers in the same sweep
      (0.25-0.70)
      - so verify coverage for a new data regime with the benchmark before
      trusting the intervals.

    ``fit_hill`` and ``acid_state`` are supported with the same conventions as
    the least-squares twin (:func:`fit_spectra_global`; the acid state is
    pH-only). The conditional species draws are reconstructed post hoc and
    attached as ``E0_label``/``E1_label`` (``E2_label`` with an acid state) so
    the output is drop-in compatible.

    No ``log_likelihood`` group is attached (the likelihood is a potential);
    for elpd comparisons use the free-parameter version.
    """
    xa, clean = _clean_spectra(x, spectra, x_sigma=x_sigma)
    init = fit_spectra_global(
        xa,
        clean,
        is_ph=is_ph,
        fit_hill=fit_hill,
        acid_state=acid_state,
        well_scale=True,
        jackknife=False,
    )
    lo, hi = _k_bounds(xa, is_ph=is_ph)
    top = max(float(np.max(np.abs(values))) for _lam, values in clean.values())
    edge_prior = (
        _edge_species_prior(clean, xa, is_ph=is_ph, states=2)
        if species_init in {"edges", "iterated"}
        else None
    )
    if species_init == "iterated":
        # as in the free-species fitter: one pooled-axis pass, then re-seed
        first = fit_spectra_global_bayes_marginal(
            x,
            spectra,
            x_sigma=x_sigma,
            is_ph=is_ph,
            fit_hill=fit_hill,
            acid_state=acid_state,
            x_pool=x_pool,
            x_groups=x_groups,
            species_init="edges",
            seed=seed,
            draws=max(draws // 2, 200),
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            tune=tune,
        )
        edge_prior = {
            name: np.median(
                np.stack([
                    np.asarray(first.posterior[f"E{s}_{name}"].values)
                    for s in range(3 if acid_state else 2)
                ]),
                axis=(1, 2),
            )
            * top
            for name in clean
        }
    species_mean = {
        name: (
            np.asarray(
                edge_prior[name] if edge_prior is not None else init.species[name],
                dtype=np.float64,
            )
            / top
        )
        for name in clean
    }
    theta_start: dict[str, float] = {"K": float(np.clip(init.K, lo + 1e-9, hi - 1e-9))}
    if acid_state:
        if not is_ph:
            msg = "the acid state is defined for pH titrations only"
            raise ValueError(msg)
        theta_start["delta"] = float(
            np.clip(init.K - init.k_acid, _DELTA_MIN + 1e-9, _DELTA_MAX - 1e-9)
        )
    if fit_hill:
        theta_start["hill"] = float(np.clip(init.hill, 0.2, 5.0))
    with pm.Model():
        k = pm.Uniform("K", lower=lo, upper=hi)
        delta = (
            pm.Uniform("delta", lower=_DELTA_MIN, upper=_DELTA_MAX)
            if acid_state
            else None
        )
        hill = pm.Uniform("hill", lower=0.2, upper=5.0) if fit_hill else None
        x_true = create_x_true_pooled(
            xa,
            pool=x_pool,
            x_sigma=x_sigma,
            groups=x_groups,
            x_sigma_wells=x_sigma_wells,
        )
        amp_raw = pm.LogNormal("amplitude_raw", mu=0.0, sigma=0.25, shape=xa.size)
        amplitude = pm.Deterministic(
            "amplitude",
            amp_raw / pt.mean(amp_raw),  # type: ignore[no-untyped-call]
        )
        fraction = _fractions_rows(
            k, delta, hill, x_true, is_ph=is_ph, acid_state=acid_state
        )
        states = 3 if acid_state else 2
        for name, (_lam, values) in clean.items():
            n_lam = values.shape[0]
            n_eff = xa.size * n_lam
            rms = max(float(init.rms[name]) / top, 1e-6)
            sb = pm.HalfNormal(f"offset_{name}", sigma=2 * rms)
            sigma = pm.HalfNormal(f"sigma_{name}", sigma=2 * rms)
            s_e = pm.HalfNormal(
                f"species_scale_{name}", sigma=species_prior_scale * rms
            )
            smooth = pm.HalfNormal(f"smooth_{name}", sigma=5 * rms)
            curv = pt.as_tensor_variable(
                _second_difference(n_lam).T @ _second_difference(n_lam)
            )
            bmat = _as_tensor(_smooth_corr(n_lam))
            prec_e = curv / s_e**2 + _RIDGE * pt.eye(n_lam)  # type: ignore[no-untyped-call,unused-ignore]
            m_stack = pt.stack([
                _as_tensor(species_mean[name][s]) for s in range(states)
            ])  # type: ignore[no-untyped-call,unused-ignore]
            mu_flat = (
                amplitude[:, None] * pt.dot(fraction, m_stack)  # type: ignore[no-untyped-call]
            ).reshape((n_eff,))
            y_flat = _as_tensor((values / top).T).reshape((n_eff,))
            q_wells = amplitude[:, None] * fraction  # a_w C_w, rank <= S
            inwell = (
                sigma**2 * _as_tensor(np.eye(n_lam))
                + sb**2 * _as_tensor(np.ones((n_lam, n_lam)))
                + smooth**2 * bmat
            )
            logp = _joint_marginal_logp(
                y_flat,
                mu_flat,
                q_wells,
                inwell,
                prec_e,
                states=states,
                n_wells=xa.size,
                n_lam=n_lam,
            )
            pm.Potential(f"y_{name}", logp)
        idata = pm.sample(
            draws,
            tune=draws // 2 if tune is None else tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            random_seed=seed,
            initvals=theta_start,
            nuts_sampler=NUTS_SAMPLER,
            return_inferencedata=True,
            progressbar=False,
        )
    _conditional_species_draws(
        idata,
        clean,
        species_mean,
        is_ph=is_ph,
        fit_hill=fit_hill,
        acid_state=acid_state,
        seed=seed,
        scale=top,
    )
    if species_min is not None:
        _censor_species_draws(idata, floor=species_min)
    return idata
