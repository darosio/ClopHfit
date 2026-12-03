"""Band runs: fit a note's titrations from named spectral windows and share K."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np

from clophfit.prenspire import (
    EnspireFile,
    Note,
    bands as bands_module,
)
from clophfit.prenspire.plot_style import cl_colors
from clophfit.prenspire.provenance import write_provenance
from clophfit.prenspire.spectral_run import sample_spectra, scan_name

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import pandas as pd


from clophfit.prenspire.runs.common import EnspireMessage, EnspireRunResult


class BandSummary(NamedTuple):
    """The shared-K line reported for one sample at one temperature."""

    sample: Any
    temp: Any
    K: Any
    lo: Any
    hi: Any
    n: Any
    dropped: Any


def _plot_band_panels(  # ruff: ignore[too-many-arguments]
    ef: EnspireFile,
    note: pd.DataFrame,
    samples: Mapping[str, bands_module.Sample],
    path: Path,
    *,
    buffer: bool,
    isosbestic: float | str | None,
) -> None:
    """Pair each band's titration fit with the spectra and windows it used."""
    groups: list[
        tuple[
            str,
            bands_module.Sample,
            dict[str, tuple[np.ndarray, np.ndarray]],
            dict[str, list[Any]],
        ]
    ] = []
    for title, sample in samples.items():
        name, temp = title.rsplit(" ", 1)
        x = next(iter(sample.data.values()))[0]
        plate = note[np.isclose(note["Temp"].astype(float), float(temp))]
        buffer_wells = (
            plate[plate["Name"] == "buffer"]["Well"].astype(str).tolist()
            if buffer
            else []
        )
        spectra, _wells, _used_x, _peaks = sample_spectra(
            ef,
            sample.wells,
            x,
            temp,
            is_ph=sample.is_ph,
            buffer_wells=buffer_wells,
            bands=tuple(sample.data),
            isosbestic=isosbestic,
        )
        readouts = bands_module.classify(ef, temp, is_ph=sample.is_ph)
        windows: dict[str, list[Any]] = {}
        for readout in readouts:
            if readout.name in sample.data:
                key = scan_name(ef, readout.label)
                windows.setdefault(key, []).append(readout)
        groups.append((f"{name} at {temp} °C", sample, spectra, windows))

    max_scans = max((len(row[2]) for row in groups), default=0)
    fig, axes = plt.subplots(
        len(groups),
        max_scans + 1,
        figsize=(4.2 * max_scans + 5.2, 3.8 * len(groups)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, (title, sample, spectra, windows) in enumerate(groups):
        x = next(iter(sample.data.values()))[0]
        colors = cl_colors(x) if not sample.is_ph else ("#4c72b0",) * len(x)
        for col, (scan, (lam, values)) in enumerate(spectra.items()):
            ax = axes[row, col]
            for i in range(values.shape[1]):
                ax.plot(lam, values[:, i], color=colors[i], alpha=0.22, lw=0.8)
            for level in np.unique(x):
                idx = x == level
                ax.plot(
                    lam,
                    np.mean(values[:, idx], axis=1),
                    color=colors[int(np.flatnonzero(x == level)[0])],
                    lw=1.4,
                    label=f"{level:g}" if not sample.is_ph else None,
                )
            for readout in windows.get(scan, []):
                ax.axvspan(readout.lo, readout.hi, color="#666666", alpha=0.14)
                ax.text(
                    (readout.lo + readout.hi) / 2,
                    0.97,
                    readout.name,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=7,
                )
            ax.set_title(f"{title}: {scan}", loc="left", fontsize=9)
            ax.set_xlabel("wavelength (nm)")
            ax.set_ylabel("relative signal")
        if not sample.is_ph:
            axes[row, 0].legend(title="Cl (mM)", fontsize=6.5, ncol=2)
        bands_module.plot_sample(axes[row, max_scans], sample, title)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _band_line(r: BandSummary) -> str:
    """Format the console line for one sample's shared K in a band run."""
    return (
        f"{r.sample} at {r.temp}: K {r.K:.3f} [{r.lo:.3f}, {r.hi:.3f}] "
        f"on {r.n} points, {r.dropped} screened out"
    )


def run_bands(  # ruff: ignore[too-many-arguments]
    ef: EnspireFile,
    note_fp: Path,
    out_dir: Path,
    *,
    buffer: bool,
    screen: str | None,
    min_rho: float,
    wanted: Sequence[str],
    isosbestic: float | str | None = None,
    provenance: Mapping[str, object] | None = None,
) -> EnspireRunResult[BandSummary]:
    """Fit a note's titrations from named bands and write the tables and figure.

    Parameters
    ----------
    ef : EnspireFile
        The parsed EnSpire export.
    note_fp : Path
        The note describing wells, titrant and samples.
    out_dir : Path
        Where the tables and the figure go.
    buffer : bool
        Subtract the buffer well of the same plate column.
    screen : str | None
        Point screen, e.g. ``studentized:0.05:5``; None keeps every point.
    min_rho : float
        Monotonicity gate below which a band carries no K.
    wanted : Sequence[str]
        Bands allowed into the shared K.

    isosbestic : float | str | None
        Normalise every well by its signal at the isosbestic point before
        fitting: a wavelength [nm], ``"auto"`` to locate it per group, or
        ``None`` (see :func:`~clophfit.prenspire.spectral_run.plate_isosbestic`).

    provenance : Mapping[str, object] | None
        The options this run was asked for, written beside the tables as JSON
        together with the library version and the input files.

    Returns
    -------
    EnspireRunResult[BandSummary]
        The tables and figure written, the shared-K summaries, and the table.
    """
    note = Note(note_fp)
    fits = bands_module.fit_titrations(
        ef,
        note.note,
        buffer=buffer,
        wanted=wanted,
        min_rho=min_rho,
        screen=screen,
        isosbestic=isosbestic,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = note_fp.name.removesuffix("_note.csv")
    fits.table.to_csv(out_dir / f"{stem}_K.csv", index=False)
    if not fits.screened.empty:
        fits.screened.to_csv(out_dir / f"{stem}_screened.csv", index=False)
    if fits.samples:
        _plot_band_panels(
            ef,
            note.note,
            fits.samples,
            out_dir / f"{stem}_bands.pdf",
            buffer=buffer,
            isosbestic=isosbestic,
        )
    json_path = write_provenance(
        out_dir / f"{stem}_K.json",
        inputs={"data": str(ef.file), "note": str(note_fp)},
        options=provenance,
        outputs=[f"{stem}_K.csv", f"{stem}_bands.pdf"],
    )
    head = fits.table[
        (fits.table.band == "all (shared K)") & (fits.table.subset == "screened")
    ]
    summaries = tuple(
        BandSummary(
            sample=r.sample,
            temp=r.temp,
            K=r.K,
            lo=r.lo,
            hi=r.hi,
            n=r.n,
            dropped=r.dropped,
        )
        for r in head.itertuples()
    )
    written = [out_dir / f"{stem}_K.csv"]
    if not fits.screened.empty:
        written.append(out_dir / f"{stem}_screened.csv")
    if fits.samples:
        written.append(out_dir / f"{stem}_bands.pdf")
    written.append(json_path)
    return EnspireRunResult(
        written=tuple(written),
        table=fits.table,
        summaries=summaries,
        messages=tuple(EnspireMessage("info", _band_line(s)) for s in summaries),
    )
