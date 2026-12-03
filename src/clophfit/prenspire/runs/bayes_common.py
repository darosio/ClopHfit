"""Helpers shared by the Bayesian runs: x-sigma, isosbestic choice, posterior screens."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from clophfit.prenspire import (
    EnspireFile,
    bands as bands_module,
)
from clophfit.prenspire.spectral_run import (
    isosbestic_by_group,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

    from clophfit.clophfit_types import ArrayF


from clophfit.prenspire.runs.common import EnspireInputError, EnspireMessage

#: Screening floors for a posterior, not convergence criteria: they catch a
#: posterior that is visibly unhealthy, and passing them proves nothing.
_RHAT_SCREEN = 1.01
_ESS_BULK_SCREEN = 400.0
_BFMI_SCREEN = 0.3
#: share of trajectories hitting the depth cap before the geometry is suspect
_TREEDEPTH_SCREEN = 0.2


# Prior SD floor for --x-sigma. On a pH axis it is an absolute pH: strictly
# positive, and small enough to keep the posterior honest instead of smearing
# every point onto its plateau. On a ligand axis the same number is *meaningsless* -
# a chloride ladder built by diluting a 1 M stock runs 0-1000 mM, where 0.01 mM
# pins the latent axis to four significant figures and the geometry collapses
# (measured on A08 Cl: n_steps 735 of a 1023 cap, 3745 ms/draw, so the defaults
# would need hours per plate). The floor there is a fraction of the axis span
# instead, which is also how the error in a serial dilution actually scales.
X_SIGMA_MIN_PH = 0.01
#: Fraction of the ligand axis span below which --x-sigma is refused. A pipette
#: error is proportional to the volume dispensed, so the error differs across a
#: geometric ladder; this floor only rejects a scale that cannot mean anything,
#: it does not assert the right one.
#:
#: Kept deliberately low. On A08 Cl the recorded axis spans 0-1000 mM and a
#: `--x-sigma 0.2` - 0.02 % of the span - still sampled cleanly (R-hat 1.006,
#: ESS 895, 0 divergences) because the likelihood pulls the well SDs to about
#: 20 % of each recorded value regardless of the prior: 0.46 mM at the blank
#: rising to 180 mM at 1000 mM. So the prior is a loose ceiling here, not the
#: thing setting the scale, and a strict floor would reject working values
#: (2 % also rejects `auto`, which resolves to 0.02 mM on this note). This
#: exists to catch a units mistake, not to police the axis model.
X_SIGMA_MIN_SPAN_FRACTION = 1e-4


def _diag_number(diag: Mapping[str, object], key: str) -> float | None:
    """Read one screening number, or ``None`` when the sampler did not record it."""
    value = diag.get(key)
    if value is None:
        return None
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def posterior_interval_pass(diag: Mapping[str, object]) -> bool:
    """Whether the interval policy's four sampler floors all pass.

    A missing diagnostic is not evidence of a passing value. Maximum tree depth
    is reported separately as a sampler warning; the manuscript's interval
    policy is divergences, R-hat, bulk ESS and BFMI.
    """
    divergences = _diag_number(diag, "n_divergences")
    rhat = _diag_number(diag, "rhat_max")
    ess = _diag_number(diag, "ess_bulk_min")
    bfmi = _diag_number(diag, "bfmi")
    return (
        divergences is not None
        and divergences <= 0.0
        and rhat is not None
        and rhat < _RHAT_SCREEN
        and ess is not None
        and ess > _ESS_BULK_SCREEN
        and bfmi is not None
        and bfmi > _BFMI_SCREEN
    )


def posterior_screen(  # ruff: ignore[complex-structure]
    diag: Mapping[str, object],
) -> str:
    """Report interval-screen failures separately from tree-depth warnings.

    The interval policy's four screening floors are no divergences, rank R-hat
    below 1.01, bulk ESS above 400 and BFMI above 0.3. Reaching maximum tree
    depth is still printed as a warning because it can signal costly geometry,
    but by itself it does not fail the interval policy.
    """
    failures: list[str] = []
    divergences = _diag_number(diag, "n_divergences")
    if divergences is None:
        failures.append("divergence count unavailable")
    elif divergences > 0:
        failures.append(f"{divergences:.0f} divergences")
    rhat = _diag_number(diag, "rhat_max")
    if rhat is None:
        failures.append("R-hat unavailable")
    elif rhat >= _RHAT_SCREEN:
        failures.append(f"R-hat {rhat:.3f}")
    ess = _diag_number(diag, "ess_bulk_min")
    if ess is None:
        failures.append("bulk ESS unavailable")
    elif ess <= _ESS_BULK_SCREEN:
        failures.append(f"bulk ESS {ess:.0f}")
    bfmi = _diag_number(diag, "bfmi")
    if bfmi is None:
        failures.append("BFMI unavailable")
    elif bfmi <= _BFMI_SCREEN:
        failures.append(f"BFMI {bfmi:.2f}")
    depth = _diag_number(diag, "reached_max_treedepth_frac")
    warnings: list[str] = []
    if depth is not None and depth > _TREEDEPTH_SCREEN:
        warnings.append(f"{100 * depth:.0f}% at max tree depth")
    out = []
    if failures:
        out.append("interval screen failed: " + ", ".join(failures))
    if warnings:
        out.append("sampler warning: " + ", ".join(warnings))
    if not out:
        return ""
    return "  ! " + "; ".join(out)


def posterior_columns(diag: Mapping[str, object]) -> dict[str, object]:
    """Collect the screening numbers as table columns beside the estimate."""
    return {
        "n_divergences": diag.get("n_divergences", np.nan),
        "rhat_max": diag.get("rhat_max", np.nan),
        "ess_bulk_min": diag.get("ess_bulk_min", np.nan),
        "ess_tail_min": diag.get("ess_tail_min", np.nan),
        "bfmi": diag.get("bfmi", np.nan),
        "max_treedepth": diag.get("max_treedepth", np.nan),
        "n_reached_max_treedepth": diag.get("n_reached_max_treedepth", np.nan),
        "reached_max_treedepth_frac": diag.get("reached_max_treedepth_frac", np.nan),
        "sampler": diag.get("sampler", "unknown"),
    }


def shared_isosbestic(
    ef: EnspireFile,
    note: pd.DataFrame,
    isosbestic: float | str | None,
    *,
    buffer: bool,
) -> dict[tuple[str, float], float | None] | None:
    """Resolve ``auto-scale`` into one crossing per (sample, temperature).

    Parameters
    ----------
    ef : EnspireFile
        The parsed EnSpire export.
    note : pd.DataFrame
        The normalised note.
    isosbestic : float | str | None
        The option as parsed: a wavelength, ``"auto"``, ``"auto-scale"`` or
        ``None``.
    buffer : bool
        Subtract the buffer wells before locating the crossings.

    Returns
    -------
    dict[tuple[str, float], float | None] | None
        The per-sample crossings, or ``None`` when the caller should let each
        group locate its own.
    """
    if isinstance(isosbestic, str) and isosbestic == "auto-scale":
        return isosbestic_by_group(ef, note, buffer=buffer)
    return None


def lam_for(
    isosbestic: float | str | None,
    lam_map: dict[tuple[str, float], float | None] | None,
    name: object,
    temp: object,
) -> float | str | None:
    """Pick the crossing to hand to one (sample, temperature) group."""
    if lam_map is None:
        return isosbestic
    return lam_map.get((str(name), float(str(temp))))


#: Words that ask for the axis to stay at the recorded values. Omitting the
#: option does the same; spelling it out is allowed so a caller can be explicit.
_FIXED_AXIS_WORDS = frozenset({"none", "fixed", "off"})


def x_sigma_requests_fixed(value: str | None) -> bool:
    """Whether ``--x-sigma`` was given as a request to keep the axis fixed."""
    return value is not None and value.strip().lower() in _FIXED_AXIS_WORDS


def resolve_x_sigma(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    x_sigma: str | None,
    is_ph: bool,  # ruff: ignore[boolean-type-hint-positional-argument]
    one: object,
    name: str,
    t: str,
    messages: list[EnspireMessage],
    *,
    x_sigma_model: str = "constant",
) -> float | None:
    """Resolve ``--x-sigma`` for one (sample, temperature) bayes fit.

    ``None`` leaves the axis fixed at the note values. ``auto`` pools the
    note's replicate-row spread per index column (rows A-C and D-F are the
    same nominal targets at their temperature) into the prior sigma - on the
    pH axis for a pH titration, on the Cl column (mM) for a ligand one; a
    number passes through after bounds checking, in the axis's units.
    """
    if x_sigma is None:
        return None
    one = cast("pd.DataFrame", one)
    xcol = "pH" if is_ph else "Cl"
    if x_sigma_requests_fixed(x_sigma):
        # the axis stays at the recorded values; this is what omitting the
        # option does, and saying so is friendlier than a parse error when the
        # caller wants to be explicit about it
        return None
    if x_sigma.strip().lower() == "auto":
        sigma = bands_module.estimate_x_error_sigma(one["Well"], one[xcol])
        if sigma is None:
            messages.append(
                EnspireMessage(
                    "warning",
                    f"warning: {name} at {t}: fewer than two index columns with two "
                    "or more replicates; using a fixed axis (note values)",
                )
            )
            return None
        return sigma
    try:
        sigma = float(x_sigma)
    except ValueError:
        msg = (
            "--x-sigma must be 'auto', a number (e.g. 0.15), or 'none' to keep "
            "the axis fixed at the recorded values - which is also what "
            "omitting the option does"
        )
        raise EnspireInputError(msg) from None
    if sigma < X_SIGMA_MIN_PH:
        units = "pH" if is_ph else "mM"
        msg = (
            f"--x-sigma must be >= {X_SIGMA_MIN_PH} {units}, or 'auto', or "
            "'none' for a fixed axis"
        )
        raise EnspireInputError(msg)
    if not is_ph:
        axis = one[xcol].to_numpy(dtype=np.float64)
        span = float(axis.max() - axis.min()) if axis.size else 0.0
        if x_sigma_model == "proportional":
            # proportional scales the SD with each well, so sigma is a *fraction*
            # of the value and comparing it with a mM floor is a category error:
            # 0.05 here means 5 %, which is a perfectly sane prior
            floor = X_SIGMA_MIN_SPAN_FRACTION
            if span > 0 and sigma < floor:
                msg = (
                    f"--x-sigma {sigma:g} is a fraction of each well's own value "
                    f"under --x-sigma-model proportional, so it is below the "
                    f"{floor:.0%} floor; pass e.g. 0.05 for 5 %"
                )
                raise EnspireInputError(msg)
        elif span > 0:
            floor = X_SIGMA_MIN_SPAN_FRACTION * span
            if sigma < floor:
                msg = (
                    f"--x-sigma {sigma:g} mM is below {floor:.3g} mM, i.e. "
                    f"{X_SIGMA_MIN_SPAN_FRACTION:.0%} of this sample's "
                    f"{axis.min():g}-{axis.max():g} mM ligand range. A prior that "
                    f"tight pins the latent axis and leaves NUTS walking a ridge; "
                    f"use 'auto' (the replicate-row spread) or a larger number"
                )
                raise EnspireInputError(msg)
    return sigma


def missing_x_sigma_message(
    method_name: str,
    x_sigma: str | None,
    is_ph: bool,  # ruff: ignore[boolean-type-hint-positional-argument]
    name: object,
    temp: object,
) -> str:
    """Say precisely why a whole-spectrum posterior has no axis scale.

    Three causes used to share one sentence - "requires a pH titration and
    resolvable x-sigma" - which read as though the plate were not a pH titration
    even when it was, and gave no remedy. They need different answers: pass
    ``--x-sigma`` at all, use a method that fits a ligand axis, or supply a
    number because ``auto`` had no replicate spread to measure (a note with one
    well per pH has none, e.g. the A09 ``dilution3`` plate).
    """
    if x_sigma is None:
        return (
            f"--method {method_name} needs --x-sigma ('auto' or a titrant-axis "
            "SD): the whole-spectrum posterior samples a latent axis"
        )
    if not is_ph:
        return (
            f"--method {method_name} fits a pH titration, and {name} at {temp} "
            "is a ligand titration"
        )
    return (
        f"--x-sigma auto could not be estimated for {name} at {temp}: the note "
        "needs two index columns with two or more replicate wells to measure "
        "the axis spread. Pass a number instead (e.g. --x-sigma 0.1 pH)"
    )


def x_sigma_per_well(
    x: ArrayF, sigma: float, *, model: str | None = None
) -> float | ArrayF:
    """Per-well prior SD on the latent axis.

    A pipette dispenses a *volume*, so the concentration error of a serial
    dilution is proportional to the volume, not constant: the ladder
    0/5/10/20/40/80/200/500/1000 mM is prepared by pipetting
    0/1/2/4/8/16/40/100/200 uL of a 1 M stock into 200 uL, and at a 1 %
    volumetric CV the implied Cl SD runs 0.05 to 10 mM - a 200-fold spread
    that one scalar ``--x-sigma`` cannot express. Treating it as constant is
    wrong in both directions: a scale wide enough for the 1000 mM well is
    200x too wide for the 5 mM one, and one tight enough for the dilute end
    is 200x too tight at the top.

    Parameters
    ----------
    x : ArrayF
        Recorded titrant value per well, in the axis's own units.
    sigma : float
        The resolved ``--x-sigma``. ``auto``/a number is used as given.
    model : str | None
        ``None`` or ``"constant"`` returns a scalar (the historical behaviour,
        and the right choice for a pH axis where the electrode error is
        absolute). ``"proportional"`` returns ``sigma * x`` per well.

    Returns
    -------
    float | ArrayF
        ``sigma`` itself for a constant model, else an array per well. A well
        recorded at zero keeps a small absolute floor: a proportional error
        vanishes there, which would pin that well instead of letting the
        blank's own uncertainty show.

    Raises
    ------
    EnspireInputError
        For a ``model`` other than ``"constant"``, ``"proportional"`` or ``None``.

    """
    import numpy as np  # ruff: ignore[import-outside-top-level]  - local: keep the module import-light

    xa = np.asarray(x, dtype=np.float64)
    if model is None or model == "constant":
        return sigma
    if model != "proportional":
        msg = f"unknown x_sigma model {model!r}; use 'constant' or 'proportional'"
        raise EnspireInputError(msg)
    sd = np.abs(sigma) * np.abs(xa)
    # a proportional SD is zero at the blank; give it the same floor the
    # smallest non-zero well would have, so the zero point is not pinned
    positive = sd[sd > 0]
    floor = float(positive.min()) if positive.size else X_SIGMA_MIN_PH
    return np.asarray(np.maximum(sd, floor), dtype=np.float64)
