"""Chloride ladder → :mod:`clophfit.fitting.quench`, from an EnSpire note.

The whole-spectrum fitters read hundreds of wavelengths per well. Static
quenching does not deform a spectrum - it scales all three channels by one
common factor - so the quenching model only needs one amplitude per channel
per well. This module reduces a note to that ladder, using the same band
windows and the same blank/buffer correction as the band path, so a comparison
between the two fits the same wells.

The ladder need not be a full grid: conditions may carry two wells or three, as
a plate often does. The cube is padded to the widest condition and a mask
records which cells are real, so the model fits the wells that exist and the
padding contributes no residual. Wells are grouped by their recorded chloride,
in the order the note lists them.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from clophfit.fitting.quench import MIN_TEMPS, QuenchData, pipette_volume_sd
from clophfit.prenspire import bands as bands_module
from clophfit.prenspire.runs.common import EnspireRunError
from clophfit.prenspire.spectral_run import sample_spectra

if TYPE_CHECKING:
    from collections.abc import Sequence

    from clophfit.clophfit_types import ArrayF
    from clophfit.fitting.quench import VanthoffQuenchData
    from clophfit.prenspire.prenspire import EnspireFile

_QUENCH_CHANNELS: tuple[tuple[str, str], ...] = (
    ("exc_anionic", "excitation"),
    ("em_exc420", "emission 420"),
)

#: Channels whose bound state still emits, so their amplitude must not vanish
#: at saturation. The 278 nm-excited scan is the one: its EGFP band quenches but
#: the bound protein emits from a red-shifted shape, and forcing one amplitude
#: returns Kd 15.4 mM against 12.8-14.6 from the clean channels.
_BOUND_EMITTING = ("em_exc278",)

#: Window used for a channel that carries a bound-state signal. Reading the
#: 278 nm scan above 450 nm keeps the EGFP band and drops the protein/medium
#: tryptophan emission at 337 nm, which does not quench at all.
_BOUND_WINDOW = (450.0, 700.0)


def bound_channel_indices(channels: Sequence[tuple[str, str]]) -> tuple[int, ...]:
    """Positions of the channels whose bound state emits in its own right.

    Parameters
    ----------
    channels : Sequence[tuple[str, str]]
        The ``(band, scan)`` readouts the ladder was built from.

    Returns
    -------
    tuple[int, ...]
        Indices into that sequence, for ``fit_quench_bayes(bound_channels=...)``.
    """
    return tuple(
        i for i, (band, _scan) in enumerate(channels) if band in _BOUND_EMITTING
    )


def quench_ladder(
    ef: EnspireFile,
    note: pd.DataFrame,
    *,
    temp: str | float,
    buffer: bool = True,
    channels: Sequence[tuple[str, str]] = _QUENCH_CHANNELS,
) -> tuple[QuenchData, tuple[str, ...], dict[str, tuple[ArrayF, ArrayF]]]:
    """Reduce one sample and temperature to a chloride ladder.

    Parameters
    ----------
    ef : EnspireFile
        The parsed EnSpire export.
    note : pd.DataFrame
        Normalised note with ``Well``, ``Cl``, ``Name`` and ``Temp``.
    temp : str | float
        The temperature selecting the labels.
    buffer : bool
        Subtract the buffer wells of the same plate column, as the band path
        does.
    channels : Sequence[tuple[str, str]]
        Which ``(band, scan)`` readouts enter the ladder. Defaults to
        ``_QUENCH_CHANNELS``; ``--scan`` narrows it, and every entry must be one
        the model can use - the 278 nm-excited emission scan is deliberately
        not among them.

    Returns
    -------
    QuenchData
        ``(condition, replicate, channel)`` amplitudes with the zero-chloride
        condition first.
    tuple[str, ...]
        The well labels in the cube's own ``(condition, replicate)`` order.
    dict[str, tuple[ArrayF, ArrayF]]
        The whole scans behind the windows, as ``sample_spectra`` returns them,
        reordered to the cube's wells, for the spectra panel.

    Raises
    ------
    EnspireRunError
        When a channel is missing, no well carries zero chloride, or the
        replicates are not a full grid.
    """
    one = note[np.isclose(note["Temp"].astype(float), float(temp))]
    one = one.drop_duplicates("Well")
    if one.empty:
        msg = f"no wells at {temp} for this sample"
        raise EnspireRunError(msg)
    wells = one["Well"].tolist()
    conc = one["Cl"].to_numpy(dtype=np.float64)
    if not np.any(np.isclose(conc, 0.0)):
        msg = (
            "the quenching model needs a zero-chloride control: its replicates "
            "are what identify the protein-loading spread"
        )
        raise EnspireRunError(msg)
    if not np.any(conc > 0.0):
        # a pH plate carries no chloride ladder: every well is at Cl = 0. Say so
        # here, with the two methods that can fit it, rather than letting the
        # ladder walk into an IndexError on conc[1] further down.
        msg = (
            "the quenching model needs a chloride ladder, and this note has no "
            "well above zero chloride; use --method global-bayes for a pH "
            "titration"
        )
        raise EnspireRunError(msg)
    # the same readouts the band path uses, so the two methods fit the same
    # wells: the chloride-specific excitation window plus the two emission
    # scans, each read over its own validated window
    readouts = {
        r.name: bands_module.Readout(
            r.name,
            r.label,
            *_BOUND_WINDOW if r.name in _BOUND_EMITTING else (r.lo, r.hi),
        )
        for r in bands_module.classify(ef, str(temp), is_ph=False)
        if r.name in {name for name, _ in channels}
    }
    missing = [b for b, _ in channels if b not in readouts]
    if missing:
        msg = (
            f"the quenching model needs the channels "
            f"{sorted(b for b, _ in channels)}; this export offers "
            f"{sorted(readouts)} (missing {missing})"
        )
        raise EnspireRunError(msg)
    blanks = (
        note[
            np.isclose(note["Temp"].astype(float), float(temp))
            & (note["Name"].astype(str).str.lower() == "buffer")
        ]
        if buffer
        else None
    )
    columns: list[np.ndarray] = []
    for band, _scan in channels:
        values = bands_module.band_values(ef, readouts[band], wells)
        if blanks is not None and not blanks.empty:
            blank_values = bands_module.band_values(
                ef, readouts[band], blanks["Well"].tolist()
            )
            values = bands_module.subtract_buffer(values, blank_values)
        columns.append(values.to_numpy(dtype=np.float64))
    y = np.stack(columns, axis=-1)

    # the ladder need not be a full grid: a plate can carry two wells at one
    # condition and three at another. Pad to the widest condition and record
    # which cells are real, so the model fits only the wells that exist.
    levels, counts = np.unique(conc, return_counts=True)
    n_rep = int(counts.max())
    cube = np.zeros((levels.size, n_rep, y.shape[1]), dtype=np.float64)
    present = np.zeros((levels.size, n_rep), dtype=np.float64)
    ordered: list[str] = []
    for i, level in enumerate(levels):
        rows = np.flatnonzero(np.isclose(conc, level))
        cube[i, : rows.size] = y[rows]
        present[i, : rows.size] = 1.0
        ordered.extend(wells[j] for j in rows)
        ordered.extend([""] * (n_rep - rows.size))
    ladder = QuenchData(
        y=cube,
        conc=levels,
        channel_names=tuple(b for b, _ in channels),
        present=present,
    )
    # the whole scans, so the figure can show what the windows were taken from
    scans, scan_wells, _x, _peaks = sample_spectra(
        ef,
        wells,
        conc,
        str(temp),
        is_ph=False,
        buffer_wells=[] if blanks is None else blanks["Well"].tolist(),
        bands=tuple(b for b, _ in channels),
    )
    if scan_wells:
        # keep one column per ladder slot, padding with NaN where the ladder has
        # a hole: the figure indexes the spectra by (condition, replicate)
        # position, so a dropped column would shift every later well
        position = {w: i for i, w in enumerate(scan_wells)}
        order_idx = [position.get(w) for w in ordered]
        spectra = {}
        for name, (lam, vals) in scans.items():
            arr = np.asarray(vals, dtype=np.float64)
            out = np.full((arr.shape[0], len(order_idx)), np.nan)
            for j, src in enumerate(order_idx):
                if src is not None:
                    out[:, j] = arr[:, src]
            spectra[name] = (np.asarray(lam, dtype=np.float64), out)
    else:
        spectra = {}
    # in (condition, replicate) order, the same order the cube uses
    return ladder, tuple(ordered), spectra


#: Columns a ``cl_u.csv`` must carry: one row per chloride condition.
U_FILE_COLUMNS = ("Cl", "u_vol")
#: How closely a ``cl_u.csv`` must match the note's ladder. Not exact: a note
#: written from the 200 uL salt volume and a table from the 202 uL final volume
#: differ by a constant 0.99, and that 1 % is below the uncertainty the table
#: is describing, so demanding equality would reject a correct file.
REL_TOL = 0.02
#: Below this a reference amplitude counts as zero and is not divided by.
_ZERO_TOL = 1e-12
#: One channel cannot corroborate the per-well loading factor.
_MIN_CHANNELS = 2
#: A dH interval wider than this means the slope came from the prior.
_WIDE_DH_KJ = 50.0
#: Total assay volume and stock the ladder was prepared from. A note that
#: states neither gets these, the A08 verification plate's design.
DEFAULT_TOTAL_UL = 202.0
DEFAULT_STOCK_MM = 1000.0


def read_u_vol(path: Path, conc: ArrayF) -> ArrayF:
    """Read a per-condition volumetric uncertainty table.

    The ladder's concentrations are prepared from one stock by dispensing a
    volume, so their errors are not independent: the stock's own error is one
    shared parameter, and only the dispensing part belongs here.

    The file needs a ``Cl`` column and a ``u_vol`` column in mM::

        Cl, u_vol
        0, 0
        4.95, 0.248
        9.90, 0.248
        ...

    Parameters
    ----------
    path : Path
        The CSV to read.
    conc : ArrayF
        The ladder's conditions, to align the table against.

    Returns
    -------
    ArrayF
        ``(n_conc,)`` volumetric SD in mM, aligned to ``conc``.

    Raises
    ------
    EnspireRunError
        When the file is unreadable, lacks a column, or does not cover the
        ladder exactly.
    """
    try:
        table = pd.read_csv(path)
    except (OSError, ValueError) as err:
        msg = f"could not read the uncertainty table {path}: {err}"
        raise EnspireRunError(msg) from err
    missing = [c for c in U_FILE_COLUMNS if c not in table.columns]
    if missing:
        msg = (
            f"{path} needs the columns {list(U_FILE_COLUMNS)} "
            f"(missing {missing}); it has {list(table.columns)}"
        )
        raise EnspireRunError(msg)
    have = table["Cl"].to_numpy(dtype=np.float64)
    values = table["u_vol"].to_numpy(dtype=np.float64)
    order = np.argsort(have, kind="stable")
    have, values = have[order], values[order]
    if have.shape != conc.shape or not np.allclose(have, conc, rtol=REL_TOL):
        msg = (
            f"{path} covers chloride {have.min():g}-{have.max():g} mM in "
            f"{have.size} rows, but this ladder has {conc.size} conditions "
            f"{conc.min():g}-{conc.max():g} mM (they must agree to {REL_TOL:.0%})"
        )
        raise EnspireRunError(msg)
    if np.any(values < 0) or not np.isfinite(values).all():
        msg = f"{path} has a negative or non-finite u_vol"
        raise EnspireRunError(msg)
    return np.asarray(values, dtype=np.float64)


def resolve_u_vol(
    path: Path | None, conc: ArrayF, *, total_ul: float, stock_mmol: float
) -> ArrayF:
    """Take the volumetric SD from a file when given, else from the design.

    Parameters
    ----------
    path : Path | None
        An explicit ``cl_u.csv``; ``None`` derives the vector.
    conc : ArrayF
        The ladder's conditions, mM.
    total_ul : float
        Final assay volume, uL, for the derived vector.
    stock_mmol : float
        Stock concentration, mM, for the derived vector.

    Returns
    -------
    ArrayF
        Absolute volumetric SD per condition, mM.
    """
    if path is not None:
        return read_u_vol(path, conc)
    return pipette_volume_sd(conc, stock_mmol=stock_mmol, total_ul=total_ul)


class QuenchRun(NamedTuple):
    """One sample's quenching fit, ready to report."""

    sample: str
    temp: str
    table: pd.DataFrame
    trace: object
    u_vol: ArrayF
    channels: tuple[str, ...]
    ladder: QuenchData | None = None
    """The amplitudes the fit consumed, for the residual figure."""
    wells: tuple[str, ...] = ()
    """Replicate well labels in the ladder's own (condition, replicate) order."""


def run_quench_bayes(  # ruff: ignore[too-many-arguments]
    ef: EnspireFile,
    note_fp: Path,
    out_dir: Path,
    *,
    u_file: Path | None,
    buffer: bool,
    seed: int,
    draws: int,
    chains: int,
    cores: int | None,
    target_accept: float | None,
    spectra: bool = False,
    residual_plots: bool = False,
    scans: Sequence[str] = (),
    total_ul: float = DEFAULT_TOTAL_UL,
    stock_mmol: float = DEFAULT_STOCK_MM,
    pip_file: Path | None = None,
    protein_hierarchy: str = "well",
    sample_filter: Sequence[str] | None = None,
) -> list[QuenchRun]:
    """Fit every sample's chloride ladder and write one trace per fit.

    Parameters
    ----------
    ef : EnspireFile
        The parsed export.
    note_fp : Path
        The note describing wells, chloride and samples.
    out_dir : Path
        Where the traces go.
    u_file : Path | None
        A ``cl_u.csv`` with the per-condition volumetric uncertainty; ``None``
        derives it from the dilution design.
    buffer : bool
        Subtract the buffer well of the same plate column.
    seed : int
        NUTS seed.
    draws : int
        Posterior draws per chain.
    chains : int
        NUTS chains.
    cores : int | None
        Chain parallelism.
    target_accept : float | None
        NUTS target acceptance; ``None`` keeps the model's default.
    spectra : bool
        Fit the full-resolution variant instead of one amplitude per channel.
    residual_plots : bool
        Write ``<stem>_<sample>_<temp>_residuals.pdf``: the ladder against the
        posterior curve, the per-well protein factors, how far the latent
        chloride moved from nominal against the supplied uncertainty, and the
        residuals.
    scans : Sequence[str]
        Which scans the model reads (``exc``/``em420``/``em278``); empty keeps
        the default pair. ``em278`` alone is refused - see
        :func:`channels_for_scans`.
    total_ul : float
        Final assay volume, uL, for the derived uncertainty.
    stock_mmol : float
        Stock concentration, mM, for the derived uncertainty.
    pip_file : Path | None
        A per-condition pipette inaccuracy bound, in the same ``Cl,value``
        shape as ``cl_u.csv``; ``None`` omits the term.
    protein_hierarchy : str
        ``"well"`` (default) or ``"row"``, see
        :func:`clophfit.fitting.quench.fit_quench_bayes`.
    sample_filter : Sequence[str] | None
        Optional sample names to fit; the automatic CLI uses this to keep the
        single-temperature runner off samples routed to the joint model.

    Returns
    -------
    list[QuenchRun]
        One entry per (sample, temperature) fitted.

    Raises
    ------
    EnspireRunError
        When no sample offers a usable chloride ladder.
    """
    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        SpectrumLadder,
        fit_quench_bayes,
        fit_quench_spectra_bayes,
    )

    note = pd.read_csv(note_fp)
    stem = Path(note_fp).name.removesuffix("_note.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: list[QuenchRun] = []
    pages: list[Any] = []
    samples = note[note["Name"].astype(str).str.lower() != "buffer"]
    if sample_filter is not None:
        samples = samples[samples["Name"].astype(str).isin(set(sample_filter))]
    chosen = channels_for_scans(scans)
    if len(chosen) < _MIN_CHANNELS:
        warnings.warn(
            "the quenching model fits fewer than two channels, so nothing "
            "corroborates the per-well protein factor and Kd is not "
            "identified independently: on A08 Cl the excitation scan alone "
            "gives Kd 10.8 mM against 13.1 with both channels",
            UserWarning,
            stacklevel=2,
        )
    for (name, temp), group in samples.groupby(["Name", "Temp"], sort=True):
        ladder, ladder_wells, scan_spectra = quench_ladder(
            ef,
            group,
            temp=str(temp),
            buffer=buffer,
            channels=chosen,
        )
        u_vol = resolve_u_vol(
            u_file, ladder.conc, total_ul=total_ul, stock_mmol=stock_mmol
        )
        pip_accuracy = None if pip_file is None else read_u_vol(pip_file, ladder.conc)
        kd_center = float(np.sqrt(ladder.conc[1] * ladder.conc[-1]))
        accept = 0.9 if target_accept is None else target_accept
        if spectra:
            trace = fit_quench_spectra_bayes(
                SpectrumLadder(
                    y=ladder.y,
                    conc=ladder.conc,
                    wavelength=np.arange(ladder.y.shape[-1], dtype=np.float64),
                ),
                u_vol=u_vol,
                kd_center=kd_center,
                seed=seed,
                draws=draws,
                chains=chains,
                cores=cores,
                target_accept=accept,
            )
        else:
            trace = fit_quench_bayes(
                ladder,
                u_vol=u_vol,
                pip_accuracy=pip_accuracy,
                protein_hierarchy=protein_hierarchy,
                kd_center=kd_center,
                bound_channels=bound_channel_indices(chosen),
                seed=seed,
                draws=draws,
                chains=chains,
                cores=cores,
                target_accept=accept,
            )
        key = f"{name}_{str(temp).replace('.', 'p')}"
        trace.to_netcdf(out_dir / f"{key}_quench_bayes.nc")
        post = trace.posterior
        kd = np.asarray(post["Kd"].values).ravel()
        spread = np.asarray(post["sigma_protein"].values).ravel()
        lo, hi = (float(v) for v in np.quantile(kd, [0.03, 0.97]))
        table = pd.DataFrame([
            {
                "sample": name,
                "temp": temp,
                "Kd": float(np.median(kd)),
                "hdi03": lo,
                "hdi97": hi,
                "sigma_protein": float(np.median(spread)),
                "n_conc": ladder.n_conc,
                "n_rep": ladder.n_rep,
                "n_channel": ladder.n_channel,
            }
        ])
        pages.append((str(name), str(temp), ladder, trace, ladder_wells, scan_spectra))
        if residual_plots:
            _plot_quench_residuals(
                out_dir / f"{stem}_{key}_residuals.pdf",
                title=f"{name} at {temp}",
                ladder=ladder,
                trace=trace,
                u_vol=u_vol,
                wells=ladder_wells,
                per_channel=_fraction_per_channel(
                    ladder,
                    np.median(
                        np.asarray(post["protein_factor"].values).reshape(
                            -1, ladder.n_conc, ladder.n_rep
                        ),
                        axis=0,
                    ),
                ),
            )
        runs.append(
            QuenchRun(
                sample=str(name),
                temp=str(temp),
                table=table,
                trace=trace,
                u_vol=u_vol,
                channels=ladder.channel_names,
                ladder=ladder,
                wells=ladder_wells,
            )
        )
    if not runs:
        msg = (
            "no sample offered a chloride ladder the quenching model can use; "
            "it needs replicate columns and a zero-chloride control"
        )
        raise EnspireRunError(msg)
    _write_quench_figure(out_dir / f"{stem}_quench_bayes.pdf", pages)
    return runs


def _write_quench_figure(
    path: Path,
    pages: Sequence[
        tuple[str, str, QuenchData, object, tuple[str, ...], dict[str, Any]]
    ],
) -> Path:
    """Write every fitted (sample, temperature) into one multi-page figure."""
    import arviz as az  # type: ignore[import-untyped]  # ruff: ignore[import-outside-top-level]
    from matplotlib.backends.backend_pdf import (  # ruff: ignore[import-outside-top-level]
        PdfPages,
    )

    from clophfit.prenspire.figures import (  # ruff: ignore[import-outside-top-level]
        plot_quench_summary,
    )

    with PdfPages(path) as pdf:
        for row, (name, temp, ladder, trace, label_wells, scan_spectra) in enumerate(
            pages
        ):
            post = trace.posterior  # type: ignore[attr-defined]
            kd = np.asarray(post["Kd"].values).ravel()
            diagnostics = {
                "rhat": float(az.rhat(trace, var_names=["Kd"])["Kd"]),
                "ess": float(az.ess(trace, var_names=["Kd"])["Kd"]),
            }
            plot_quench_summary(
                path,
                title=f"{name} at {temp}",
                conc=ladder.conc,
                q_obs=_observed_fraction(
                    ladder,
                    np.median(
                        np.asarray(post["protein_factor"].values).reshape(
                            -1, ladder.n_conc, ladder.n_rep
                        ),
                        axis=0,
                    ),
                ),
                kd=kd,
                sigma_protein=np.asarray(post["sigma_protein"].values).ravel(),
                x_true=np.asarray(post["x_true"].values).reshape(
                    -1, ladder.n_conc, ladder.n_rep
                ),
                per_channel=_fraction_per_channel(
                    ladder,
                    np.median(
                        np.asarray(post["protein_factor"].values).reshape(
                            -1, ladder.n_conc, ladder.n_rep
                        ),
                        axis=0,
                    ),
                ),
                wells=label_wells,
                spectra=scan_spectra,
                diagnostics=diagnostics,
                pdf=pdf,
                row=row,
                n_rows=len(pages),
            )
    return path


def _fraction_per_channel(ladder: QuenchData, protein: ArrayF | None = None) -> ArrayF:
    """Unquenched fraction from each channel on its own.

    The shared fraction is what the model fits; these are what each channel would
    give alone. Where they separate for a well, that well's fraction is not
    corroborated and the protein factor is carrying the difference.

    The same two corrections as the shared fraction apply, per channel: the
    reference is that channel's own zero-chloride cell of the well's row, and
    ``protein`` divides out the ladder well's loading (see
    :func:`_observed_fraction`).
    """
    y = np.asarray(ladder.y, dtype=np.float64)
    if y.shape[-1] == 0:
        return np.zeros((1, *y.shape[:2]))
    # a padded cell is not a measurement: average the zero-chloride reference
    # over the wells that exist, and mark the padding NaN so the figure can
    # skip it instead of drawing a point at the axis edge
    present = (
        np.ones(y.shape[:2], dtype=bool)
        if ladder.present is None
        else np.asarray(ladder.present, dtype=bool)
    )
    group = (
        y[0][present[0]].mean(axis=0)
        if present[0].any()
        else np.ones(y.shape[-1], dtype=np.float64)
    )
    prof = None if protein is None else np.asarray(protein, dtype=np.float64)
    ratio = (
        None
        if prof is None
        else np.where(prof > 0, prof[:1] / np.maximum(prof, _ZERO_TOL), 1.0)
    )
    out = np.full((y.shape[-1], y.shape[0], y.shape[1]), np.nan)
    for k in range(y.shape[-1]):
        # the row's own control cell for this channel, falling back to the group
        # mean when the row has no control well
        ref = np.asarray(y[0, :, k], dtype=np.float64)
        ref = np.where(np.isfinite(ref), ref, group[k])
        scale = np.where(np.abs(ref) > _ZERO_TOL, ref, 1.0)
        vals = y[:, :, k] / scale[None, :]
        if ratio is not None:
            vals *= ratio
        out[k][present] = vals[present]
    return np.asarray(out, dtype=np.float64)


def _observed_fraction(ladder: QuenchData, protein: ArrayF | None = None) -> ArrayF:
    """Unquenched fraction per well, free of that well's protein amount.

    A well is the same aliquot at every chloride condition, so its own
    zero-chloride amplitude is the natural reference: dividing by it removes that
    well's protein amount, its path length and the per-channel brightness at
    once, leaving the fraction the model fits. The earlier version divided by the
    *mean* of the zero-chloride wells, so every point still carried its own well's
    loading deviation from that mean - the 3-5 % spread the model reports as
    ``sigma_protein`` - and a well that was simply loaded higher sat off the
    fitted curve as if the fit were worse than it is. The docstring already
    promised the per-well reference; the code now does it.

    Parameters
    ----------
    ladder : QuenchData
        ``(condition, replicate, channel)`` amplitudes.
    protein : ArrayF | None
        ``(n_conc, n_rep)`` fitted protein factor, when the caller wants the
        plotted fraction corrected for each ladder well's own loading. A ladder
        well is a different well from the controls of its row, so without this the
        ratio carries that well's loading: on NTT at 37 C the 5-20 mM wells carry
        factors 1.03-1.21 and sat above the curve by 0.14. ``None`` leaves the
        raw ratio.

    Returns
    -------
    ArrayF
        ``(n_conc, n_rep)`` unquenched fraction, NaN in padding cells.
    """
    y = np.asarray(ladder.y, dtype=np.float64)
    if y.shape[-1] == 0:
        return np.zeros(y.shape[:2])
    present = (
        np.ones(y.shape[:2], dtype=bool)
        if ladder.present is None
        else np.asarray(ladder.present, dtype=bool)
    )
    ref = np.asarray(y[0], dtype=np.float64)
    group = (
        y[0][present[0]].mean(axis=0)
        if present[0].any()
        else np.ones(y.shape[-1], dtype=np.float64)
    )
    ref = np.where(np.isfinite(ref), ref, group[None, :])
    safe = np.where(np.abs(ref) > _ZERO_TOL, ref, 1.0)
    out = (y / safe[None, :, :]).mean(axis=-1)
    if protein is not None:
        # A ladder well is a DIFFERENT well from the zero-chloride wells of its
        # row, so dividing by the row's control still leaves that well's own
        # loading in the ratio. The model has estimated it: multiply by the
        # control's factor over the well's own, which is exactly the ratio of
        # loadings the measurement carries. Without this the wells loaded above
        # the controls (5-20 mM on NTT at 37 C: factors 1.03-1.21) sit above the
        # fitted curve by their loading.
        prof = np.asarray(protein, dtype=np.float64)
        ratio = np.where(prof > 0, prof[:1] / np.maximum(prof, _ZERO_TOL), 1.0)
        out *= ratio
    return np.asarray(np.where(present, out, np.nan), dtype=np.float64)


def _plot_quench_residuals(  # ruff: ignore[too-many-arguments]
    path: Path,
    *,
    title: str,
    ladder: QuenchData,
    trace: object,
    u_vol: ArrayF,
    temp_index: int | None = None,
    wells: Sequence[str] = (),
    per_channel: np.ndarray | None = None,
    background: np.ndarray | None = None,
) -> Path:
    """Draw the quenching fit's four diagnostic panels."""
    from clophfit.prenspire.figures import (  # ruff: ignore[import-outside-top-level]
        plot_quench_panels,
    )

    post = trace.posterior  # type: ignore[attr-defined]

    def pick(name: str, shape: tuple[int, ...], *, per_temp: bool) -> np.ndarray:
        """One temperature's draws, or the shared posterior as it stands.

        ``protein_factor`` and ``x_true`` are shared across temperatures by
        design - the wells are the same aliquots and the ladder was dispensed
        once - so neither is sliced; only a variable the model gives a
        temperature axis (``unquenched_fraction``) would be.
        """
        arr = np.asarray(post[name].values)
        if temp_index is not None and per_temp:
            arr = arr[:, :, temp_index, ...]
        return arr.reshape(shape)

    # the joint model carries a Kd per temperature; the single-temperature
    # fitter carries one
    name = "Kd_T" if "Kd_T" in post else "Kd"
    kd = np.asarray(post[name].values)
    if temp_index is not None and kd.ndim > 1:
        kd = kd[..., temp_index]
    kd = kd.reshape(-1)
    return plot_quench_panels(
        path,
        title=title,
        conc=ladder.conc,
        protein=pick(
            "protein_factor", (-1, ladder.n_conc, ladder.n_rep), per_temp=False
        ),
        q_obs=_observed_fraction(
            ladder,
            np.median(
                pick(
                    "protein_factor", (-1, ladder.n_conc, ladder.n_rep), per_temp=False
                ),
                axis=0,
            ),
        ),
        kd=np.asarray(kd).ravel(),
        x_true=pick("x_true", (-1, ladder.n_conc, ladder.n_rep), per_temp=False),
        sigma_protein=np.asarray(post["sigma_protein"].values).ravel(),
        u_vol=u_vol,
        wells=wells,
        background=None
        if background is None
        else np.asarray(background, dtype=np.float64).ravel(),
        per_channel=per_channel,
    )


#: Which ``--scan`` name each quench band belongs to.
_SCAN_OF_BAND = {
    "exc_anionic": "exc",
    "em_exc420": "em420",
    "em_exc278": "em278",
}


def channels_for_scans(scans: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Map ``--scan`` names to the readouts the quenching model can use.

    Parameters
    ----------
    scans : Sequence[str]
        The scans the caller asked for (``exc``, ``em420``, ``em278``), or an
        empty sequence for the default pair.

    Returns
    -------
    tuple[tuple[str, str], ...]
        The matching ``(band, scan)`` readouts, in the model's own order.

    Raises
    ------
    EnspireRunError
        When the named scans leave the model nothing to fit. The 278 nm-excited
        scan is excluded on purpose - its 337 nm tryptophan band does not
        quench - so asking for it alone cannot work.
    """
    if not scans:
        return _QUENCH_CHANNELS
    wanted = set(scans)
    keep = tuple(
        entry
        for entry in (*_QUENCH_CHANNELS, ("em_exc278", "emission 278"))
        if _SCAN_OF_BAND[entry[0]] in wanted
    )
    if not keep:
        msg = (
            f"--scan {'/'.join(sorted(wanted))} leaves the quenching model "
            "nothing to fit: it reads the excitation, 420 nm-excited and "
            "278 nm-excited emission scans"
        )
        raise EnspireRunError(msg)
    return keep


def run_vanthoff_quench_bayes(  # ruff: ignore[too-many-arguments, too-many-statements]
    ef: EnspireFile,
    note_fp: Path,
    out_dir: Path,
    *,
    u_file: Path | None,
    buffer: bool,
    seed: int,
    draws: int,
    chains: int,
    cores: int | None,
    target_accept: float | None,
    scans: Sequence[str] = (),
    residual_plots: bool = False,
    total_ul: float = DEFAULT_TOTAL_UL,
    pip_file: Path | None = None,
    protein_hierarchy: str = "well",
    stock_mmol: float = DEFAULT_STOCK_MM,
    free_k: bool = True,
    sample_filter: Sequence[str] | None = None,
    output_suffix: str = "vanthoff_quench_bayes",
) -> pd.DataFrame:
    """Fit every sample's chloride ladders jointly across its temperatures.

    The wells of a replicate are one protein aliquot measured at each
    temperature, so ``p`` is shared across them and only the Kd is tied by the
    van't Hoff relation - see
    :func:`clophfit.fitting.quench.fit_vanthoff_quench_bayes`, which also
    records why two temperatures cannot identify an enthalpy.

    ``free_k`` is the model the table reports: one Kd per temperature, with dH
    derived from those draws. At a pair of temperatures the line is the same
    two-parameter model, so the Kd is unaffected; what differs is that nothing
    is assumed about the spacing of the temperatures. ``free_k=False`` restores
    the van't Hoff relation for comparison.

    Parameters
    ----------
    ef : EnspireFile
        The parsed export.
    note_fp : Path
        The note describing wells, chloride, samples and temperatures.
    out_dir : Path
        Where the trace and the figure go.
    u_file : Path | None
        A ``cl_u.csv``; ``None`` derives the volumetric uncertainty.
    buffer : bool
        Subtract the buffer well of the same plate column.
    seed : int
        NUTS seed.
    draws : int
        Posterior draws per chain.
    chains : int
        NUTS chains.
    cores : int | None
        Chain parallelism.
    target_accept : float | None
        NUTS target acceptance; ``None`` keeps the model's default.
    scans : Sequence[str]
        Which scans the model reads (``exc``/``em420``); empty keeps the pair.
    residual_plots : bool
        Write ``<stem>_<sample>_vanthoff_quench_bayes_residuals.pdf``: per
        temperature, the same four diagnostics the single-temperature fit
        writes.
    total_ul : float
        Final assay volume, uL, for the derived uncertainty.
    pip_file : Path | None
        A per-condition pipette inaccuracy bound, in the same ``Cl,value``
        shape as ``cl_u.csv``; ``None`` omits the term.
    protein_hierarchy : str
        ``"well"`` (default) or ``"row"``, see
        :func:`clophfit.fitting.quench.fit_quench_bayes`.
    stock_mmol : float
        Stock concentration, mM, for the derived uncertainty.
    free_k : bool
        Free one Kd per temperature instead of tying the temperatures with a
        van't Hoff line; ``dH`` is then derived from the Kd draws. The default,
        because at a pair the two parameterisations are the same model.
    sample_filter : Sequence[str] | None
        Optional sample names to fit when the note also contains samples handled
        by a different temperature mode.
    output_suffix : str
        Trace and joint-figure suffix; the automatic CLI uses
        ``quench_bayes_joint`` instead of a van't Hoff alias.

    Returns
    -------
    pd.DataFrame
        One row per (sample, temperature) with its Kd and the shared
        thermodynamic pair.

    Raises
    ------
    EnspireRunError
        When a sample carries fewer than two usable temperatures, or its
        ladders do not share a chloride grid.
    """
    import arviz as az  # ruff: ignore[import-outside-top-level]  # type: ignore[import-untyped]

    from clophfit.fitting.model_validation import (  # ruff: ignore[import-outside-top-level]
        trace_diagnostics,
    )
    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        VanthoffQuenchData,
        fit_vanthoff_quench_bayes,
    )
    from clophfit.prenspire.runs.bayes_common import (  # ruff: ignore[import-outside-top-level]
        posterior_columns,
        posterior_interval_pass,
        posterior_screen,
    )

    note = pd.read_csv(note_fp)
    stem = Path(note_fp).name.removesuffix("_note.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    channels = channels_for_scans(scans)
    samples = note[note["Name"].astype(str).str.lower() != "buffer"]
    if sample_filter is not None:
        samples = samples[samples["Name"].astype(str).isin(set(sample_filter))]
    rows: list[dict[str, object]] = []
    for name, group in samples.groupby("Name", sort=True):
        ladders: list[Any] = []
        temps: list[str] = []
        scans_by_temp: list[dict[str, Any]] = []
        wells_by_temp: list[tuple[str, ...]] = []
        for temp in sorted(group["Temp"].unique()):
            ladder, temp_wells, temp_spectra = quench_ladder(
                ef,
                group,
                temp=str(temp),
                buffer=buffer,
                channels=channels,
            )
            ladders.append(ladder)
            scans_by_temp.append(temp_spectra)
            wells_by_temp.append(temp_wells)
            temps.append(str(temp))
        if len(ladders) < MIN_TEMPS:
            msg = (
                f"{name} has {len(temps)} temperature(s); a joint van't Hoff "
                "fit needs at least two"
            )
            raise EnspireRunError(msg)
        grid = ladders[0].conc
        if any(not np.allclose(one.conc, grid) for one in ladders[1:]):
            msg = (
                f"{name}'s temperatures do not share a chloride grid; the "
                "joint model needs the same conditions at each"
            )
            raise EnspireRunError(msg)
        u_vol = resolve_u_vol(u_file, grid, total_ul=total_ul, stock_mmol=stock_mmol)
        pip_accuracy = None if pip_file is None else read_u_vol(pip_file, grid)
        data = VanthoffQuenchData(
            y=np.stack([one.y for one in ladders], axis=0),
            conc=grid,
            temps=tuple(temps),
            channel_names=ladders[0].channel_names,
            present=(None if ladders[0].present is None else ladders[0].present),
        )
        free_k_used = bool(free_k)
        trace = fit_vanthoff_quench_bayes(
            data,
            u_vol=u_vol,
            pip_accuracy=pip_accuracy,
            protein_hierarchy=protein_hierarchy,
            free_k=free_k_used,
            seed=seed,
            draws=draws,
            chains=chains,
            cores=cores,
            target_accept=0.99 if target_accept is None else target_accept,
        )
        trace.to_netcdf(out_dir / f"{stem}_{name}_{output_suffix}.nc")
        diag = trace_diagnostics(
            trace,
            summary_var_names=[
                "A",
                "B",
                "log10Kd_T" if free_k_used else "Kd_T",
            ],
        )
        screen_message = posterior_screen(diag)
        screen_pass = posterior_interval_pass(diag)
        _write_vanthoff_quench_figure(
            out_dir / f"{stem}_{name}_{output_suffix}.pdf",
            name=str(name),
            data=data,
            ladders=ladders,
            trace=trace,
            screen_pass=screen_pass,
            screen_message=screen_message,
            spectra=scans_by_temp[0],
            wells=wells_by_temp[0],
            residual_plots=residual_plots,
            u_vol=u_vol,
            out_dir=out_dir,
            stem=stem,
            output_suffix=output_suffix,
        )
        dh = np.asarray(trace.posterior["dH_J_mol"].values).ravel()
        ds = np.asarray(trace.posterior["dS_J_molK"].values).ravel()
        kd_t = np.asarray(trace.posterior["Kd_T"].values).reshape(-1, len(temps))
        # Preserve a failed sampler screen as a diagnostic; do not silently
        # substitute independent fits, which use a different model.
        divergences = int(np.sum(np.asarray(trace.sample_stats["diverging"].values)))
        ess = float(az.ess(trace, var_names=["A"])["A"])
        for k, temp in enumerate(temps):
            kd = kd_t[:, k]
            rows.append({
                "sample": name,
                "temp": temp,
                "Kd": float(np.median(kd)),
                "hdi03": float(np.quantile(kd, 0.03)),
                "hdi97": float(np.quantile(kd, 0.97)),
                "dH_kJ_mol": float(np.median(dh)) / 1000.0,
                "dH_kJ_lo": float(np.quantile(dh, 0.03)) / 1000.0,
                "dH_kJ_hi": float(np.quantile(dh, 0.97)) / 1000.0,
                "dS_J_molK": float(np.median(ds)),
                "dS_hdi03": float(np.quantile(ds, 0.03)),
                "dS_hdi97": float(np.quantile(ds, 0.97)),
                "n_conc": data.n_conc,
                "n_rep": data.n_rep,
                "n_channel": data.n_channel,
                "free_k": bool(free_k_used),
                "screen_pass": screen_pass,
                "screen_message": screen_message,
                "r_hat": float(az.rhat(trace, var_names=["A"])["A"]),
                "ess_bulk": ess,
                "n_div": divergences,
                **posterior_columns(diag),
            })
            print(
                f"{name} at {temp}: Kd {np.median(kd):.2f} mM "
                f"[{np.quantile(kd, 0.03):.2f}, {np.quantile(kd, 0.97):.2f}]"
            )
        dh_lo = float(np.quantile(dh, 0.03)) / 1000.0
        dh_hi = float(np.quantile(dh, 0.97)) / 1000.0
        print(
            f"{name}: dH {np.median(dh) / 1000:.1f} kJ/mol "
            f"[{dh_lo:.1f}, {dh_hi:.1f}]{screen_message}"
        )
        if dh_hi - dh_lo > _WIDE_DH_KJ:
            print(
                f"  ! the dH interval spans {dh_hi - dh_lo:.0f} kJ/mol: the "
                "temperatures do not separate the Kd posteriors, so the slope "
                "is prior-dominated and dH is not a measurement here"
            )
    return pd.DataFrame(rows)


def _write_vanthoff_quench_figure(  # ruff: ignore[too-many-arguments]
    path: Path,
    *,
    name: str,
    data: VanthoffQuenchData,
    ladders: Sequence[Any],
    trace: object,
    screen_pass: bool,
    screen_message: str,
    spectra: dict[str, Any],
    wells: Sequence[str],
    u_vol: ArrayF,
    residual_plots: bool,
    out_dir: Path,
    stem: str,
    output_suffix: str,
) -> Path:
    """Write a joint quench figure and residuals under the selected output suffix."""
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire.figures import (  # ruff: ignore[import-outside-top-level]
        plot_quench_joint_residuals,
        plot_vanthoff_quench,
    )

    post = trace.posterior  # type: ignore[attr-defined]
    post = trace.posterior  # type: ignore[attr-defined]
    prof = np.median(
        np.asarray(post["protein_factor"].values).reshape(-1, data.n_conc, data.n_rep),
        axis=0,
    )
    q_obs = np.stack([_observed_fraction(one, prof) for one in ladders], axis=0)
    kd_t = np.asarray(post["Kd_T"].values).reshape(-1, len(ladders))
    plot_vanthoff_quench(
        path,
        title=name,
        conc=ladders[0].conc,
        temps=[str(t) for t in data.temps],
        q_obs=q_obs,
        kd_t=kd_t,
        enthalpy=np.asarray(post["dH_J_mol"].values).ravel(),
        entropy=np.asarray(post["dS_J_molK"].values).ravel(),
        spectra=spectra,
        wells=wells,
        a_draws=np.asarray(post["A"].values).ravel(),
        b_draws=np.asarray(post["B"].values).ravel(),
        sigma_protein=np.asarray(post["sigma_protein"].values).ravel(),
        x_true=np.asarray(post["x_true"].values).reshape(
            -1, ladders[0].n_conc, ladders[0].n_rep
        ),
        free_k="log10Kd_T" in post,
        screen_pass=screen_pass,
        screen_message=screen_message,
    )
    plt.close("all")
    if residual_plots:
        # one figure per sample: the loading and the chloride axis are shared by
        # the temperatures, so they are drawn once and each temperature adds its
        # own ladder and residual row
        residual_suffix = (
            "vanthoff_residuals"
            if output_suffix == "vanthoff_quench_bayes"
            else f"{output_suffix}_residuals"
        )
        plot_quench_joint_residuals(
            out_dir / f"{stem}_{name}_{residual_suffix}.pdf",
            title=str(name),
            conc=ladders[0].conc,
            temps=[str(t) for t in data.temps],
            protein=np.asarray(post["protein_factor"].values).reshape(
                -1, data.n_conc, data.n_rep
            ),
            sigma_protein=np.asarray(post["sigma_protein"].values).ravel(),
            x_true=np.asarray(post["x_true"].values).reshape(
                -1, data.n_conc, data.n_rep
            ),
            kd_t=np.asarray(post["Kd_T"].values).reshape(-1, len(ladders)),
            q_obs=np.stack([_observed_fraction(one, prof) for one in ladders], axis=0),
            u_vol=u_vol,
            wells=wells,
            background=(
                None
                if "background" not in post
                else np.asarray(post["background"].values).ravel()
            ),
            per_channel=np.stack(
                [_fraction_per_channel(one, prof) for one in ladders], axis=0
            ),
        )
    return path
