"""Joint whole-spectrum van't Hoff least-squares runs."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import arviz as az  # type: ignore[import-untyped]
import numpy as np
import pandas as pd

from clophfit.fitting.bayes import well_groups
from clophfit.fitting.model_validation import trace_diagnostics
from clophfit.fitting.spectral import (
    fit_spectra_vanthoff_global,
    fit_spectra_vanthoff_global_bayes,
    fit_spectra_vanthoff_global_boot,
)
from clophfit.fitting.thermo import LINE_TEST_TEMPS
from clophfit.prenspire import EnspireFile, Note
from clophfit.prenspire.figures import (
    plot_global_temperature_panels,
    plot_residual_panels,
    species_crossing,
)
from clophfit.prenspire.provenance import write_provenance
from clophfit.prenspire.runs.bayes_common import (
    posterior_columns,
    posterior_interval_pass,
    posterior_screen,
    resolve_x_sigma,
)
from clophfit.prenspire.runs.common import (
    EnspireMessage,
    EnspireRunError,
    EnspireRunResult,
    _snapshot,
    _written_since,
)
from clophfit.prenspire.spectral_run import FitPanel, fit_titrations_spectral

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_MIN_TEMPERATURES = 2
#: More whole scans per well than this makes the joint pH sampler very hard.
_SINGLE_SCAN = 1
_MIN_BOOT_DRAWS = 2


class GlobalVanthoffSummary(NamedTuple):
    """One thermodynamic whole-spectrum estimate at one temperature."""

    sample: str
    temp: str
    K: float
    se: float
    dh_j_mol: float
    ds_j_molk: float
    n: int


def _prepare(  # ruff: ignore[too-many-arguments]
    ef: EnspireFile,
    note_fp: Path,
    out_dir: Path,
    *,
    buffer: bool,
    scans: tuple[str, ...],
    isosbestic: float | str | None,
    iso_band: float,
    species_min: float | None,
    qc: float | None,
    well_scale: bool = True,
) -> tuple[
    Mapping[Path, tuple[int, int]],
    pd.DataFrame,
    str,
    dict[str, list[tuple[str, FitPanel]]],
    pd.DataFrame,
]:
    """Fit every temperature, then group the panels by their sample."""
    before = _snapshot(out_dir)
    note = Note(note_fp).note
    spectral = fit_titrations_spectral(
        ef,
        note,
        buffer=buffer,
        bands=tuple(scans) if scans else ("exc_anionic",),
        isosbestic=isosbestic,
        iso_band=iso_band,
        species_min=species_min,
        qc=qc,
        well_scale=well_scale,
    )
    by_sample: dict[str, list[tuple[str, FitPanel]]] = {}
    for key, panel in spectral.panels.items():
        sample = panel.title.rsplit(" at ", 1)[0]
        by_sample.setdefault(sample, []).append((key, panel))
    return (
        before,
        note,
        note_fp.name.removesuffix("_note.csv"),
        by_sample,
        spectral.table,
    )


def _panel_temperatures(entries: Sequence[tuple[str, Any]]) -> dict[str, float]:
    """Setpoint label to the temperature the chamber actually settled at.

    The label is what the note names and what every table keys on, so it stays;
    this is the number the van't Hoff coordinate needs, and on plates whose
    chamber fell short of its setpoint (29.50 for 30, 34.37 for 35, 39.30 for 40
    on the E2GFP plate) the two are not the same.
    """
    out: dict[str, float] = {}
    for _key, panel in entries:
        temp = panel.title.rsplit(" at ", 1)[-1]
        measured = getattr(panel, "t_measured", None)
        out[temp] = float(measured) if measured is not None else float(temp)
    return out


def _enough_temperatures(
    entries: list[tuple[str, FitPanel]],
    message: str,
    messages: list[EnspireMessage],
) -> bool:
    """Record ``message`` and skip the sample unless two temperatures fitted."""
    temps = {panel.title.rsplit(" at ", 1)[-1] for _, panel in entries}
    if len(temps) < _MIN_TEMPERATURES:
        messages.append(EnspireMessage("note", message))
        return False
    return True


def _sample_inputs(  # ruff: ignore[too-many-arguments]
    note: pd.DataFrame,
    sample: str,
    entries: list[tuple[str, FitPanel]],
    *,
    require_x_sigma: bool,
    x_sigma: str | None,
    messages: list[EnspireMessage],
) -> tuple[dict[str, tuple[str, Any, Any, bool, Any]], dict[str, float]]:
    """Per-panel inputs for the joint fit and, when requested, x-axis SDs."""
    inputs: dict[str, Any] = {}
    x_sigmas: dict[str, float] = {}
    for key, panel in entries:
        temp = panel.title.rsplit(" at ", 1)[-1]
        group_note = note[
            (note["Name"].astype(str) == sample)
            & np.isclose(note["Temp"].astype(float), float(temp))
        ]
        is_ph = bool(group_note["pH"].nunique() > group_note["Cl"].nunique())
        if require_x_sigma:
            sigma = resolve_x_sigma(x_sigma, is_ph, group_note, sample, temp, messages)
            if sigma is None:
                msg = (
                    "the multi-temperature --method global-bayes fit requires --x-sigma "
                    "(auto or a titrant-axis SD)"
                )
                raise EnspireRunError(msg)
            x_sigmas[key] = sigma
        inputs[key] = (temp, panel.x, panel.spectra, is_ph, panel.fit)
    return inputs, x_sigmas


def _isosbestic_points(
    trace: object, entries: Sequence[Any]
) -> dict[str, float | None]:
    """Locate the crossing of the fitted species spectra, per temperature.

    The same quantity the panels mark and the isosbestic table records, taken
    from the posterior so the console and the figure cannot disagree.

    Parameters
    ----------
    trace : object
        The joint posterior.
    entries : Sequence[Any]
        The ``(key, panel)`` pairs of one sample.

    Returns
    -------
    dict[str, float | None]
        Temperature label to crossing [nm], ``None`` where the scans have none.
    """
    post = trace.posterior  # type: ignore[attr-defined]
    out: dict[str, float | None] = {}
    for key, panel in entries:
        temp = panel.title.rsplit(" at ", 1)[-1]
        safe = f"{key}_excitation".replace(" ", "_").replace("-", "_")
        if f"E0_{safe}" not in post:
            continue
        lam = np.asarray(panel.spectra["excitation"][0], dtype=np.float64)
        med = {
            state: np.median(
                np.asarray(post[f"E{state}_{safe}"].values).reshape(-1, lam.size),
                axis=0,
            )
            for state in (0, 1)
        }
        out[temp] = species_crossing(lam, med[0], med[1])
    return out


def _temperature_center(temps: Sequence[str]) -> float:
    """Mean 1000/T across the fitted temperatures."""
    return float(np.mean([1000.0 / (float(temp) + 273.15) for temp in temps]))


def _new_thermo(  # ruff: ignore[too-many-arguments]
    *,
    is_ph: bool,
    a: float,
    b: float,
    center: float,
    enthalpy: float,
    enthalpy_interval: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Build the per-sample thermodynamics block drawn by the panel figure."""
    thermo: dict[str, Any] = {
        "temps": [],
        "constants": [],
        "errors": [],
        "is_ph": is_ph,
        "a": a,
        "b": b,
        "inverse_temperature_center": center,
        "enthalpy": enthalpy,
    }
    if enthalpy_interval is not None:
        thermo["lower_errors"] = []
        thermo["upper_errors"] = []
        thermo["enthalpy_interval"] = enthalpy_interval
    return thermo


def _warn_on_several_scans(
    sample: str, n_scans: int, messages: list[EnspireMessage]
) -> None:
    """Warn that fitting more than one whole scan per well is hard on the sampler.

    Not a refusal: several whole scans of one well are a legitimate model, each
    with its own species block and noise. But the joint pH sampler gets much
    harder with each one. On A11 pKa at 4000 x 4 the two-scan fit failed its
    interval screen (R-hat 1.6, bulk ESS 7) where the excitation scan alone
    mixed cleanly (bulk ESS ~170 at 500 x 2), and that is worth saying before
    minutes of sampling rather than after.
    """
    if n_scans <= _SINGLE_SCAN:
        return
    messages.append(
        EnspireMessage(
            "warning",
            f"vanthoff-global-bayes: {sample} is fitted from {n_scans} whole scans "
            "per temperature; each adds two species blocks and its own noise to the "
            "joint sampler, and mixing degrades sharply (on A11 pKa the two-scan fit "
            "failed its screen at 4000 x 4 where the excitation scan alone mixed "
            "cleanly). Use --scan exc unless the second readout is needed; with "
            "several scans the free axis (--x-pool free) also samples far better "
            "than the anchored one (bulk ESS 4810 against 7 at 4000 x 4)",
        )
    )


def _finish(  # ruff: ignore[too-many-arguments]
    *,
    ef: EnspireFile,
    note_fp: Path,
    out_dir: Path,
    stem: str,
    before: Mapping[Path, tuple[int, int]],
    method: str,
    by_sample: Mapping[str, list[tuple[str, FitPanel]]],
    all_panels: list[FitPanel],
    table: pd.DataFrame,
    provenance: Mapping[str, object] | None,
    messages: list[EnspireMessage],
    thermodynamics: Mapping[str, Mapping[str, Any]],
    posterior_k: Mapping[str, Mapping[str, np.ndarray]] | None,
    posterior_x: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    posterior_x_span: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    correct_loading: bool = False,
    posterior_label: str = "94% posterior interval",
    residual_plots: bool = False,
) -> EnspireRunResult[GlobalVanthoffSummary]:
    """Write the table, provenance and per-sample panels of one run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{stem}_K_{method}.csv", index=False)
    write_provenance(
        out_dir / f"{stem}_K_{method}.json",
        inputs={"data": str(ef.file), "note": str(note_fp)},
        options=provenance,
        outputs=[
            f"{stem}_K_{method}.csv",
            *[
                f"{stem}_{sample}_{method}_panels.pdf"
                for sample in sorted(by_sample)
                if any(
                    panel.title.rsplit(" at ", 1)[0] == sample for panel in all_panels
                )
            ],
        ],
    )
    for sample in sorted(by_sample):
        panels = [
            panel for panel in all_panels if panel.title.rsplit(" at ", 1)[0] == sample
        ]
        if not panels:
            continue
        posterior = posterior_k.get(sample) if posterior_k is not None else None
        if posterior is not None and not posterior:
            posterior = None
        plot_global_temperature_panels(
            out_dir / f"{stem}_{sample}_{method}_panels.pdf",
            panels,
            thermodynamics=thermodynamics.get(sample),
            posterior_k=posterior,
            posterior_x=None if posterior_x is None else posterior_x.get(sample),
            posterior_x_span=(
                None if posterior_x_span is None else posterior_x_span.get(sample)
            ),
            correct_loading=correct_loading,
            interval_label=posterior_label if posterior is not None else "jackknife",
        )
        if residual_plots:
            for panel in panels:
                plot_residual_panels(
                    out_dir / f"{stem}_{panel.file_key}_{method}_residuals.pdf",
                    panel.spectra,
                    panel.fit,
                    panel.wells or (),
                    panel.x,
                    title=panel.title,
                )
    return EnspireRunResult(
        written=_written_since(out_dir, before),
        table=table,
        summaries=(),
        messages=tuple(messages),
    )


def _wells_by_key(
    note: pd.DataFrame,
    entries: Sequence[tuple[str, FitPanel]],
) -> dict[str, list[str]]:
    """Panel key to the wells the panel still holds, in panel column order.

    The panel carries the wells its spectra actually hold, which is the only list
    that can be indexed against those spectra: a note may name wells the export
    does not measure (blank plate rows are dropped), and the fit's ``kept`` mask
    is as long as the spectra, not as the note. Older panels without ``wells``
    fall back to the note, trimmed by ``kept`` when the lengths allow it.
    """
    samples_note = note[note["Name"] != "buffer"]
    all_by_key: dict[str, list[str]] = {}
    for (name, temp), group in samples_note.groupby(
        ["Name", "Temp"], sort=True, dropna=False
    ):
        all_by_key[f"{name} {temp}"] = group.drop_duplicates("Well")["Well"].tolist()
    out: dict[str, list[str]] = {}
    for key, panel in entries:
        if panel.wells:
            out[key] = list(panel.wells)
            continue
        wells = all_by_key.get(key)
        if wells is None:
            continue
        kept = np.asarray(panel.fit.kept, dtype=bool)
        if kept.size == len(wells):
            wells = [w for w, k in zip(wells, kept, strict=True) if k]
        out[key] = wells
    return out


def run_vanthoff_global(  # ruff: ignore[too-many-arguments]
    ef: EnspireFile,
    note_fp: Path,
    out_dir: Path,
    *,
    buffer: bool,
    scans: tuple[str, ...] = (),
    isosbestic: float | str | None = None,
    iso_band: float = 3.0,
    species_min: float | None = None,
    qc: float | None = None,
    n_boot: int = 0,
    strata: str = "none",
    average_repeats: bool = False,
    well_scale: bool = True,
    residual_plots: bool = False,
    provenance: Mapping[str, object] | None = None,
) -> EnspireRunResult[GlobalVanthoffSummary]:
    """Jointly fit raw spectra across temperatures with a van't Hoff K(T).

    ``residual_plots`` writes a residual figure per temperature, per sample.

    ``qc`` drops, per temperature, the wells the robust screen names before
    the joint fit. ``n_boot > 0`` replaces the naive K covariance - scaled by
    the pooled residual sum of squares, so one broken well inflates every
    temperature at once - with a well-cluster bootstrap of the shared (a, b);
    ``strata="column"`` keeps each replicate spanning the whole titration
    axis. ``well_scale=False`` is appropriate only when protein amount is
    controlled: absolute signal then informs K rather than being absorbed by a
    free per-well amplitude.
    """
    before, note, stem, by_sample, spectral_table = _prepare(
        ef,
        note_fp,
        out_dir,
        buffer=buffer,
        scans=scans,
        isosbestic=isosbestic,
        iso_band=iso_band,
        species_min=species_min,
        qc=qc,
        well_scale=well_scale,
    )
    rows: list[dict[str, object]] = []
    messages: list[EnspireMessage] = []
    all_panels: list[FitPanel] = []
    thermo_data: dict[str, dict[str, Any]] = {}
    posterior_k: dict[str, dict[str, np.ndarray]] = {}
    if qc is not None and "qc_dropped" in spectral_table.columns:
        for row in spectral_table[spectral_table["subset"] == "all"].itertuples(
            index=False
        ):
            gone = str(row.qc_dropped)
            if gone and gone != "-":
                messages.append(
                    EnspireMessage(
                        "info",
                        f"qc: {row.sample} at {row.temp}: dropped {gone}",
                    )
                )
    all_entries = [entry for entries in by_sample.values() for entry in entries]
    wells_by_key = _wells_by_key(note, all_entries)
    strata_labels = (
        {key: [str(w)[1:] for w in wells] for key, wells in wells_by_key.items()}
        if strata == "column"
        else None
    )
    for sample, entries in sorted(by_sample.items()):
        if not _enough_temperatures(
            entries,
            f"vanthoff-global: {sample} has fewer than two fitted temperatures; "
            "the joint fit was skipped",
            messages,
        ):
            continue
        temperatures = _panel_temperatures(entries)
        inputs, _x_sigmas = _sample_inputs(
            note,
            sample,
            entries,
            require_x_sigma=False,
            x_sigma=None,
            messages=messages,
        )
        result = fit_spectra_vanthoff_global(
            inputs,
            well_scale=well_scale,
            temperatures=temperatures,
        )
        k_draws: dict[str, np.ndarray] = {}
        dh_draws = np.asarray([], dtype=np.float64)
        if n_boot > 0 or average_repeats:
            result, draws, dh_draws = fit_spectra_vanthoff_global_boot(
                inputs,
                n_boot=n_boot,
                strata=strata_labels,
                average_repeats=average_repeats,
                well_scale=well_scale,
            )
            k_draws = {
                key: vals for key, vals in draws.items() if vals.size >= _MIN_BOOT_DRAWS
            }
        dh_lo = dh_hi = np.nan
        if dh_draws.size >= _MIN_BOOT_DRAWS:
            dh_lo, dh_hi = (float(v) for v in np.quantile(dh_draws, [0.03, 0.97]))
        center = _temperature_center([
            panel.title.rsplit(" at ", 1)[-1] for _key, panel in entries
        ])
        thermo_data.setdefault(
            sample,
            _new_thermo(
                is_ph=inputs[entries[0][0]][3],
                a=result.a,
                b=result.b,
                center=center,
                enthalpy=result.dh_j_mol / 1000.0,
            ),
        )
        for key, panel in entries:
            temp = panel.title.rsplit(" at ", 1)[-1]
            fit = result.fits[key]
            k, se = result.k_by_temp[temp]
            lo = hi = np.nan
            vals = k_draws.get(key)
            if vals is not None:
                lo, hi = (float(v) for v in np.quantile(vals, [0.03, 0.97]))
                k = float(np.median(vals))
                se = float((hi - lo) / (2.0 * 1.96))
            rows.append({
                "sample": sample,
                "temp": temp,
                "K": k,
                "se": se,
                **({"hdi03": lo, "hdi97": hi} if n_boot > 0 else {}),
                "dH_J_mol": result.dh_j_mol,
                "dH_kJ_mol": result.dh_j_mol / 1000.0,
                **(
                    {
                        "dH_hdi03_J_mol": dh_lo,
                        "dH_hdi97_J_mol": dh_hi,
                        "dH_hdi03_kJ_mol": dh_lo / 1000.0,
                        "dH_hdi97_kJ_mol": dh_hi / 1000.0,
                    }
                    if n_boot > 0
                    else {}
                ),
                "dS_J_molK": result.ds_j_molk,
                "A": result.a,
                "B_per_1000_invK": result.b,
                "n": fit.n_wells,
                "scans": ";".join(panel.spectra),
            })
            panel_fit = panel.fit if average_repeats else fit
            all_panels.append(replace(panel, fit=replace(panel_fit, K=k, se=se)))
            thermo_data[sample]["temps"].append(temp)
            thermo_data[sample]["constants"].append(k)
            thermo_data[sample]["errors"].append(se)
            if vals is not None:
                posterior_k.setdefault(sample, {})[temp] = vals
                messages.append(
                    EnspireMessage(
                        "info",
                        f"{sample} at {temp}: global K median {k:.3f}, "
                        f"94% interval [{lo:.3f}, {hi:.3f}] (well bootstrap); "
                        f"dH {result.dh_j_mol / 1000:.1f} kJ/mol, "
                        f"94% bootstrap interval [{dh_lo / 1000:.1f}, "
                        f"{dh_hi / 1000:.1f}] kJ/mol",
                    )
                )
            else:
                label = "pKa" if inputs[key][3] else "Kd"
                messages.append(
                    EnspireMessage(
                        "info",
                        f"{sample} at {temp}: global {label} {fit.K:.3f} +/- "
                        f"{fit.se:.3f}; dH {result.dh_j_mol / 1000:.1f} kJ/mol",
                    )
                )
    return _finish(
        ef=ef,
        note_fp=note_fp,
        out_dir=out_dir,
        stem=stem,
        before=before,
        method="vanthoff_global_mean" if average_repeats else "vanthoff_global",
        by_sample=by_sample,
        all_panels=all_panels,
        table=pd.DataFrame(rows),
        provenance=provenance,
        messages=messages,
        thermodynamics=thermo_data,
        posterior_k=posterior_k or None,
        posterior_label="94% bootstrap interval"
        if n_boot > 0
        else "94% posterior interval",
        residual_plots=residual_plots,
    )


def run_vanthoff_global_bayes(  # ruff: ignore[too-many-arguments, too-many-statements]
    ef: EnspireFile,
    note_fp: Path,
    out_dir: Path,
    *,
    buffer: bool,
    x_sigma: str | None,
    seed: int,
    draws: int,
    chains: int,
    cores: int | None,
    target_accept: float | None,
    scans: tuple[str, ...] = (),
    isosbestic: float | str | None = None,
    iso_band: float = 3.0,
    species_min: float | None = None,
    residual_plots: bool = False,
    correct_loading: bool = False,
    x_pool: str = "free",
    x_groups: str = "column",
    free_k: bool | None = None,
    sample_filter: Sequence[str] | None = None,
    output_method: str = "vanthoff_global_bayes",
    provenance: Mapping[str, object] | None = None,
) -> EnspireRunResult[GlobalVanthoffSummary]:
    """Sample the joint raw-spectrum model and write its summary.

    ``residual_plots`` writes, per sample and temperature, the per-well
    amplitude the fit inferred - the ``well_scale`` the whole-spectrum model
    shares with the quenching one, one number per well and free per
    temperature.

    ``free_k`` drops the van't Hoff line in favour of one free pKa per
    temperature, deriving dH and dS from those draws. ``None`` decides per
    sample: on for three or more temperatures, where the line is a testable
    constraint, and off for a two-temperature pair, where the two
    parameterisations are the same two-parameter model and the line is the
    more efficient way to write it. ``sample_filter`` restricts a call to named
    samples; the CLI uses it to send only the multi-temperature samples here.
    ``output_method`` selects the artifact suffix; the public CLI uses
    ``global_bayes_joint`` so a free-K fit is not named as a van't Hoff alias.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    before, note, stem, by_sample, _spectral_table = _prepare(
        ef,
        note_fp,
        out_dir,
        buffer=buffer,
        scans=scans,
        isosbestic=isosbestic,
        iso_band=iso_band,
        species_min=species_min,
        qc=None,
    )
    messages: list[EnspireMessage] = []
    rows: list[dict[str, object]] = []
    all_panels: list[FitPanel] = []
    thermo_data: dict[str, dict[str, Any]] = {}
    posterior_k: dict[str, dict[str, np.ndarray]] = {}
    pooled_x: dict[str, dict[str, np.ndarray]] = {}
    isosbestic_points: dict[str, dict[str, float | None]] = {}
    pooled_x_span: dict[str, dict[str, np.ndarray]] = {}
    for sample, entries in sorted(by_sample.items()):
        if sample_filter is not None and sample not in set(sample_filter):
            continue
        if not _enough_temperatures(
            entries,
            f"vanthoff-global-bayes: {sample} needs at least two fitted "
            "temperatures; skipped",
            messages,
        ):
            continue
        temperatures = _panel_temperatures(entries)
        inputs, x_sigmas = _sample_inputs(
            note,
            sample,
            entries,
            require_x_sigma=True,
            x_sigma=x_sigma,
            messages=messages,
        )
        _warn_on_several_scans(sample, len(inputs[entries[0][0]][2]), messages)
        joint = fit_spectra_vanthoff_global(inputs, temperatures=temperatures)
        pool_groups = {
            key: well_groups(list(panel.wells or ())) if x_groups == "column" else None
            for key, panel in entries
        }
        # two temperatures cannot test a line they are equivalent to; three or
        # more can, so the line is only imposed where it is a claim
        free_k_used = len(entries) >= LINE_TEST_TEMPS if free_k is None else free_k
        trace = fit_spectra_vanthoff_global_bayes(
            inputs,
            x_sigmas=x_sigmas,
            well_keys={key: list(panel.wells or ()) for key, panel in entries},
            species_min=species_min,
            x_pool=cast("Any", x_pool),
            temperatures=temperatures,
            x_groups=cast("Any", pool_groups),
            free_k=free_k_used,
            seed=seed,
            draws=draws,
            chains=chains,
            cores=cores,
            target_accept=target_accept or 0.9,
        )
        temps = sorted(
            {panel.title.rsplit(" at ", 1)[-1] for _key, panel in entries},
            key=float,
        )
        posterior_k[sample] = {
            temp: np.asarray(trace.posterior[f"K_{temp}"].values).reshape(-1)
            for temp in temps
        }
        # the axis each temperature's wells were actually placed at: under
        # --x-pool shared this is one value per replicate group, not the note's
        # per-well pH, and the fraction panel must plot the axis the fit used
        pooled_x[sample] = {}
        pooled_x_span[sample] = {}
        for entry_key, pref_panel in entries:
            entry_temp = pref_panel.title.rsplit(" at ", 1)[-1]
            # exact name: `x_true_<key>_group_z` and `_group_sd` also start with
            # `x_true_<key>`, and the group vector is not the per-well axis
            axis = None
            exact = f"x_true_{entry_key}"
            if exact in trace.posterior:
                vals = np.asarray(trace.posterior[exact].values)
                flat = vals.reshape(-1, vals.shape[-1])
                axis = np.median(flat, axis=0)
                lo, hi = np.quantile(flat, [0.03, 0.97], axis=0)
                pooled_x_span[sample][entry_temp] = np.vstack([
                    axis - lo,
                    hi - axis,
                ])
            if axis is None:
                continue
            # `create_x_true_pooled` already returns one value per well, having
            # broadcast the group's truth to its members - a 24-long vector on
            # this plate, not an 8-long one. Nothing to expand here; the guard
            # only catches a model that ever returns the group vector itself.
            panel_wells = list(pref_panel.wells or ())
            if axis.size == len(panel_wells) or not panel_wells:
                pooled_x[sample][entry_temp] = axis
            else:
                idx = well_groups(panel_wells)
                pooled_x[sample][entry_temp] = axis[np.clip(idx, 0, axis.size - 1)]
        dh = np.asarray(trace.posterior["dH_J_mol"].values).reshape(-1)
        ds = np.asarray(trace.posterior["dS_J_molK"].values).reshape(-1)
        thermo_data[sample] = _new_thermo(
            is_ph=inputs[entries[0][0]][3],
            a=float(np.median(np.asarray(trace.posterior["A"].values))),
            b=float(np.median(np.asarray(trace.posterior["B"].values))),
            center=_temperature_center(temps),
            enthalpy=float(np.median(dh)) / 1000.0,
            enthalpy_interval=(
                float(np.quantile(dh, 0.03)) / 1000.0,
                float(np.quantile(dh, 0.97)) / 1000.0,
            ),
        )
        # Keep the paired posterior draws for the joint dH-dS density panel.
        thermo_data[sample]["enthalpy_draws_kj"] = dh / 1000.0
        thermo_data[sample]["entropy_draws"] = ds
        thermo_data[sample]["free_k"] = bool(free_k_used)
        # The sampler's own verdict, alongside the estimate: every other
        # Bayesian method writes it, and without it a reader cannot tell a
        # converged interval from a chain that never moved.
        # exact names: the screen must summarise what the table reports, not
        # every variable whose name happens to contain the pattern. ArviZ's
        # substring matching made "A" match amplitude_* and every x_true_*_anchor,
        # so an ill-mixed auxiliary blocked a clean K. The latent-axis
        # hyperparameters are summarised separately and reported as such.
        diag = trace_diagnostics(
            trace,
            summary_var_names=[
                *(f"K_{temp}" for temp in temps),
                "dH_J_mol",
                "dS_J_molK",
            ],
            summary_filter_vars=None,
        )
        axis_diag = trace_diagnostics(
            trace,
            summary_var_names=["^x_true_.*_(group_sd|well_sd|anchor)$"],
            summary_filter_vars="regex",
        )
        screen_message = posterior_screen(diag)
        screen_pass = posterior_interval_pass(diag)
        thermo_data[sample]["screen_pass"] = screen_pass
        thermo_data[sample]["screen_message"] = screen_message
        isosbestic_points[sample] = _isosbestic_points(trace, entries)
        fitted: dict[str, Any] = {}
        for key, panel in entries:
            temp = panel.title.rsplit(" at ", 1)[-1]
            draws_k = np.asarray(trace.posterior[f"K_{temp}"].values).reshape(-1)
            lo, median, hi = (float(v) for v in np.quantile(draws_k, [0.03, 0.5, 0.97]))
            well_sd_name = f"x_true_{key}_well_sd"
            x_axis_well_sd = (
                float(np.median(np.asarray(trace.posterior[well_sd_name].values)))
                if well_sd_name in trace.posterior
                else np.nan
            )
            rows.append({
                "sample": sample,
                "temp": temp,
                "K": median,
                "hdi03": lo,
                "hdi97": hi,
                "dH_J_mol": float(np.median(dh)),
                "dH_kJ_mol": float(np.median(dh)) / 1000.0,
                "dH_hdi03": float(np.quantile(dh, 0.03)),
                "dH_hdi97": float(np.quantile(dh, 0.97)),
                "dS_J_molK": float(np.median(ds)),
                "dS_hdi03": float(np.quantile(ds, 0.03)),
                "dS_hdi97": float(np.quantile(ds, 0.97)),
                "x_sigma": x_sigmas[key],
                "x_pool": x_pool,
                "x_axis_well_sd": x_axis_well_sd,
                "n": panel.fit.n_wells,
                "free_k": bool(free_k_used),
                "screen_pass": screen_pass,
                "screen_message": screen_message,
                "axis_rhat_max": axis_diag.get("rhat_max", np.nan),
                "axis_ess_bulk_min": axis_diag.get("ess_bulk_min", np.nan),
                "r_hat": float(az.rhat(trace, var_names=[f"K_{temp}"])[f"K_{temp}"]),
                "ess_bulk": float(az.ess(trace, var_names=[f"K_{temp}"])[f"K_{temp}"]),
                **posterior_columns(diag),
            })
            thermo_data[sample]["temps"].append(temp)
            thermo_data[sample]["constants"].append(median)
            thermo_data[sample]["errors"].append((hi - lo) / (2.0 * 1.96))
            thermo_data[sample]["lower_errors"].append(median - lo)
            thermo_data[sample]["upper_errors"].append(hi - median)
            species = {}
            for label in panel.spectra:
                safe = f"{key}_{label}".replace(" ", "_").replace("-", "_")
                species[label] = np.stack([
                    np.median(
                        np.asarray(
                            trace.posterior[f"E{state}_{safe}"].values,
                            dtype=np.float64,
                        ).reshape(-1, np.asarray(panel.spectra[label][1]).shape[0]),
                        axis=0,
                    )
                    for state in range(2)
                ])
            amplitude = np.asarray(
                trace.posterior[f"amplitude_{key}"].values, dtype=np.float64
            ).reshape(-1, panel.fit.n_wells)
            posterior_fit = replace(
                joint.fits[key],
                K=median,
                se=(hi - lo) / (2.0 * 1.96),
                species=species,
                well_scale=np.median(amplitude, axis=0),
            )
            fitted[key] = replace(panel, fit=posterior_fit)
            all_panels.append(fitted[key])
        trace.to_netcdf(out_dir / f"{stem}_{sample}_{output_method}.nc")
        if residual_plots:
            _write_joint_residuals(
                out_dir / f"{stem}_{sample}_{output_method}_residuals.pdf",
                sample=sample,
                fitted=fitted,
                trace=trace,
                pooled_x=pooled_x.get(sample, {}),
                pooled_x_span=pooled_x_span.get(sample, {}),
            )
        for temp in temps:
            draws_k = np.asarray(trace.posterior[f"K_{temp}"].values).reshape(-1)
            # The sampler's verdict belongs on the console line, not only in
            # the table: an unconverged interval reads exactly like a converged
            # one unless the screen is printed beside it.
            rhat_k = float(az.rhat(trace, var_names=[f"K_{temp}"])[f"K_{temp}"])
            ess_k = float(az.ess(trace, var_names=[f"K_{temp}"])[f"K_{temp}"])
            screen_text = screen_message if temp == temps[0] else ""
            iso_nm = isosbestic_points.get(sample, {}).get(temp)
            iso_txt = "" if iso_nm is None else f"isosbestic {iso_nm:.1f} nm, "
            messages.append(
                EnspireMessage(
                    "info",
                    f"{sample} at {temp}: {iso_txt}global K median "
                    f"{np.median(draws_k):.3f}, 94% interval "
                    f"[{np.quantile(draws_k, 0.03):.3f}, "
                    f"{np.quantile(draws_k, 0.97):.3f}], "
                    f"R-hat {rhat_k:.3f}, ESS {ess_k:.0f}{screen_text}",
                )
            )
    return _finish(
        ef=ef,
        note_fp=note_fp,
        out_dir=out_dir,
        stem=stem,
        before=before,
        method=output_method,
        by_sample=by_sample,
        all_panels=all_panels,
        table=pd.DataFrame(rows),
        provenance=provenance,
        messages=messages,
        thermodynamics=thermo_data,
        posterior_k=posterior_k,
        posterior_x=pooled_x,
        posterior_x_span=pooled_x_span,
        correct_loading=correct_loading,
    )


def _write_joint_residuals(  # ruff: ignore[too-many-arguments]
    path: Path,
    *,
    sample: str,
    fitted: Mapping[str, Any],
    trace: object,
    pooled_x: Mapping[str, np.ndarray],
    pooled_x_span: Mapping[str, np.ndarray],
) -> Path:
    """Write the joint fit's shared panels and one residual page per temperature.

    The loading is one draw per well for the whole run and the wells are the
    same aliquots at each temperature, so drawing that panel per temperature
    repeats an identical picture. :func:`plot_joint_residual_panels` puts it,
    and each temperature's latent axis, on a first page, then one residual page
    per temperature.
    """
    from clophfit.prenspire.figures import (  # ruff: ignore[import-outside-top-level]
        plot_joint_residual_panels,
    )

    post = trace.posterior  # type: ignore[attr-defined]
    entries = list(fitted.items())
    first_key, first_panel = entries[0]
    wells = list(first_panel.wells or ())
    # every temperature's view of the shared loading is the same variable, so
    # the first group's draws give its posterior and interval
    amp_draws = np.asarray(
        post[f"amplitude_{first_key}"].values, dtype=np.float64
    ).reshape(-1, len(wells))
    amplitude = np.median(amp_draws, axis=0)
    amplitude_span = np.vstack([
        amplitude - np.quantile(amp_draws, 0.03, axis=0),
        np.quantile(amp_draws, 0.97, axis=0) - amplitude,
    ])
    axis_by_temp = {}
    for _key, panel in entries:
        # the pooled axis is keyed by temperature, not by the panel's group key:
        # the figure labels its lanes with the temperature
        temp = panel.title.rsplit(" at ", 1)[-1]
        median = np.asarray(pooled_x.get(temp, np.empty(0)), dtype=np.float64)
        span = np.asarray(pooled_x_span.get(temp, np.empty((2, 0))), dtype=np.float64)
        if median.size == len(wells) and span.shape == (2, len(wells)):
            axis_by_temp[temp] = (median, span)
    rows = [
        (
            panel.title.rsplit(" at ", 1)[-1],
            panel.spectra,
            panel.fit,
            panel.wells or (),
            panel.x,
        )
        for _key, panel in entries
    ]
    return plot_joint_residual_panels(
        path,
        title=sample,
        wells=wells,
        amplitude=amplitude,
        amplitude_span=amplitude_span,
        axis_by_temp=axis_by_temp,
        rows=rows,
    )
