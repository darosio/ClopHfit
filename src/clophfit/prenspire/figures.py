"""Panel figures for the whole-spectrum fits: the data, the model and the species fraction."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from clophfit.fitting.models import growth_fraction
from clophfit.fitting.spectral import (
    SpectralFit,
    _fractions,
    _Model,
    observed_fraction,
    observed_fraction_from_species,
)
from clophfit.prenspire.plot_style import (
    cl_colors,
    displayed_cl,
    ligand_grid,
    style_ligand_axis,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.backends.backend_pdf import PdfPages

    from clophfit.clophfit_types import ArrayF
    from clophfit.prenspire.spectral_run import FitPanel


#: Above this titrant value the axis is a concentration, not a pH; used only to
#: label a panel, never to fit.
_MAX_PH = 20.0
#: Below this a reference value counts as zero and is not divided by.
_TINY = 1e-12
#: Shortest wavelength the crossing search in a panel accepts [nm]; the protein
#: band below it does not titrate and would supply a crossing of its own.
_CHROMOPHORE_MIN = 400.0
#: States of a two-state fit; a bigger count means an acid state was sampled too,
#: which the fraction panels do not draw (they use the two-state curve).
_TWO_STATES = 2
#: Fraction deviation from the common curve that makes a well worth labelling in
#: the per-well panel. One tenth of the titration is visible by eye in a band.
_OFF_CURVE = 0.10
#: Open markers, one per scan, for the fraction a single scan gives on its own.
#: Filled markers are the fraction all scans share; these are what disagree.
_SCAN_MARKERS = ("s", "^", "D", "v")
#: Posterior draws used for the per-well observed fraction. The unmixing is a
#: grid search per well per draw, and the species spectra are smooth in the
#: posterior, so a thinned hundred and fifty draws pins the interval without
#: paying the whole posterior for it.
_OBS_DRAWS = 150


def _plain_log_label(value: float, _position: str | None) -> str:
    """Label a log-axis tick as a plain decimal (100000, 12.75; never 1e+05)."""
    if value == 0:
        return "0"
    if value >= 1 and value == int(value):
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


#: A K range wider than this ratio (more than one decade) earns a log axis.
_K_LOG_RATIO = 10.0
#: Fewer than this many positive K values gives no usable range to judge.
_K_MIN_POINTS = 2
#: Expected rank of a draws-by-temperature posterior matrix.
_POSTERIOR_K_NDIM = 2
#: A joint posterior needs enough points to show a density.
_MIN_JOINT_DRAWS = 10
#: Points on the ridge density grid; fine enough that a smooth kernel, not
#: the grid, sets the visual width.
_RIDGE_GRID = 512
#: Fewest temperatures at which the relation panel is drawn square.
_SQUARE_THERMO_TEMPS = 3
#: Height of the K ridge pane per temperature, in titration-row units. About
#: 0.7 in of lane spacing on a 3.6 in row: enough for a readable ridge and a
#: label, without the tall narrow strip six lanes made at 0.32.
_RIDGE_ROW_PER_TEMP = 0.20
#: Peak ridge height, in lane units. Below 1 so adjacent temperature lanes do
#: not merge; the ridge grows upward from its own baseline only.
_RIDGE_HEIGHT = 0.62
#: Standardized-residual cut marked on the quantile panel; 3 is the band a normal
#: interval assumes, and the fraction beyond it is what the panel reports.
_Z_CUT = 3.0
#: Smallest sample that can carry a sample skewness or excess kurtosis.
_MIN_SKEW_POINTS = 3
_MIN_KURTOSIS_POINTS = 4


def _k_scale(values: ArrayF) -> str:
    """Log for K only when it spans >1 decade; narrow ranges read better linear."""
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size < _K_MIN_POINTS:
        return "linear"
    return "log" if float(vals.max() / vals.min()) > _K_LOG_RATIO else "linear"


def plot_global_panels(  # ruff: ignore[too-many-arguments, too-many-statements, complex-structure, too-many-branches]
    path: Path,
    spectra: Mapping[str, tuple[Any, Any]],
    x: ArrayF,
    fit: SpectralFit,
    *,
    title: str,
    iso_nm: float | None = None,
    peaks: Mapping[str, float] | None = None,
) -> Path:
    """Draw the data, the model and the species fraction of one whole-spectrum fit.

    The species-only figure that accompanied this fit says what the fit found but
    not whether it describes the data. These three do: the measured spectra and
    the model drawn on the same scale, and the fraction of the basic state per
    well against the fitted curve. Every quantity a panel draws carries one
    shared constant - the division of its scan by its peak (``peaks``,
    returned by ``sample_spectra``), on top of the well reference that already
    divided both the data and the species (the excitation value at the shared
    crossing, applied by ``sample_spectra``). So each panel shows the scan in
    its own measured units - the excitation family passes through 1.0 there when
    that reference was applied - and
    the species sit on the data scale by construction, because they were fit
    on those data and are rescaled by the same constant.

    The observed fraction is one per well, shared across scans
    (:func:`observed_fraction`): the per-scan amplitude of a well is a free
    scale, so unmixing the scans separately would trade it into the fraction.

    Parameters
    ----------
    path : Path
        Where to write the figure (``.pdf`` or ``.png``, by suffix).
    spectra : Mapping[str, tuple[Any, Any]]
        The scans the fit consumed, as ``sample_spectra`` returned them.
    x : ArrayF
        Titrant value per well.
    fit : SpectralFit
        The fit on exactly those spectra.
    title : str
        Panel-group title, usually "<sample> at <temperature>".

    iso_nm : float | None
        The shared crossing [nm]; only the first panel marks it, as the
        wavelength the fit divided every scan by. ``None`` falls back to each
        scan's own species crossing.

    peaks : Mapping[str, float] | None
        The peak that ``sample_spectra`` divided each scan by (its 4th return
        value). Each panel multiplies data, model and species by it to restore
        the scan's measured units; ``None`` draws the panels as given.

    Returns
    -------
    Path
        The path of the figure that was written.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]
    from matplotlib import colormaps  # ruff: ignore[import-outside-top-level]
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize  # ruff: ignore[import-outside-top-level]

    # a scan with no signal above the buffer (the 420 nm emission of some 2013
    # exports) cannot carry a crossing, a species pair or a fraction: drawing it
    # divides by a species value that is zero and reports a crossing at the edge
    # of its window. Those scans are dropped from the figure, not from the fit.
    tops = {
        name: float(np.nanmax(np.abs(np.asarray(y, dtype=np.float64))))
        for name, (_lam, y) in spectra.items()
        if name in fit.species
    }
    topmost = max(tops.values()) if tops else 0.0
    scans = [
        name
        for name in spectra
        if name in fit.species and topmost > 0 and tops[name] > 0.05 * topmost
    ]
    if not scans:
        return path
    is_ph = float(np.nanmax(x)) < _MAX_PH
    # the fit's species[1] is the protonated (or bound) state, so this weight and
    # (1 - f_acid) rebuild the model exactly as _fractions does
    f_acid = 1.0 / (1.0 + 10.0 ** (x - fit.K)) if is_ph else x / (x + fit.K)
    # one convention for the drawn fraction: the state the titrant grows - the
    # deprotonated anionic (basic) state on a pH titration, the bound state on a
    # ligand one. Calling the protonated share "basic" swaps f_basic for f_neutral.
    basic_label = "basic (anionic) state" if is_ph else "unbound state"
    acid_label = "acidic (protonated) state" if is_ph else "bound state"
    frac_ylabel = (
        "fraction of the basic (anionic) state"
        if is_ph
        else "fraction of the bound state"
    )
    frac_title = (
        "basic (anionic) fraction, one per well"
        if is_ph
        else "bound fraction, one per well"
    )
    grid = (
        np.linspace(float(np.nanmin(x)) - 0.2, float(np.nanmax(x)) + 0.2, 200)
        if is_ph
        else ligand_grid(x)
    )

    def curve(k: float) -> ArrayF:
        """Share of the state the titrant grows at one K, on the panel's grid."""
        if is_ph:
            # anionic: 0 at low pH, 1 at high pH, the mirror of the neutral share
            ratio = 10.0 ** (grid - k)
            return ratio / (1.0 + ratio)
        return grid / (grid + k)

    fig, axes = plt.subplots(
        1,
        len(scans) + 1,
        figsize=(4.3 * (len(scans) + 1), 3.9),
        squeeze=False,
        constrained_layout=True,
    )
    if is_ph:
        cmap = colormaps["coolwarm_r"]
        norm = Normalize(float(np.nanmin(x)), float(np.nanmax(x)))
        sample_colors = [cmap(norm(value)) for value in x]
        scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cbar_label = "pH"
    else:
        levels = np.unique(x)
        palette = cl_colors(levels)
        color_by_level = dict(zip(levels.tolist(), palette, strict=True))
        sample_colors = [color_by_level[value] for value in x]
        cmap = ListedColormap([color_by_level[value] for value in levels])
        norm = BoundaryNorm(np.arange(levels.size + 1) - 0.5, cmap.N)
        scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar.set_array([])
        cbar_label = "Cl (mM)"
    for col, label in enumerate(scans):
        lam, y = spectra[label]
        lam = np.asarray(lam, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        species = np.asarray(fit.species[label], dtype=np.float64)
        model = np.asarray(fit.well_scale)[None, :] * (
            (1 - f_acid)[None, :] * species[0][:, None]
            + f_acid[None, :] * species[1][:, None]
        )
        diff = species[0] - species[1]
        if iso_nm is not None:
            iso = float(iso_nm)
        else:
            zero = [
                float(
                    lam[i] + (lam[i + 1] - lam[i]) * diff[i] / (diff[i] - diff[i + 1])
                )
                for i in range(lam.size - 1)
                if diff[i] * diff[i + 1] < 0 and lam[i] > _CHROMOPHORE_MIN
            ]
            iso = max(zero) if zero else float(lam[int(np.argmin(np.abs(diff)))])
        # one shared constant per panel: the peak this scan was divided by
        # (``peaks``, straight from ``sample_spectra``). When the fit also divided
        # every scan by its excitation value at the crossing
        # (--normalise-isosbestic), multiplying by that peak restores the well's own
        # a.u. scale; when it did not, the peak division is all there was. Data,
        # model and species all carry the same constant, so the species stay on the
        # data scale by construction instead of being rescaled onto the scale of
        # some other scan.
        m = float(peaks[label]) if peaks is not None and label in peaks else 1.0
        ax = axes[0][col]
        for i in range(ya.shape[1]):
            ax.plot(lam, m * ya[:, i], color=sample_colors[i], lw=0.9, alpha=0.45)
            ax.plot(lam, m * model[:, i], color="k", lw=0.6, ls="--", alpha=0.35)
        ax.plot(lam, m * species[0], color="#2a6f97", lw=2.0, label=basic_label)
        ax.plot(
            lam,
            m * species[1],
            color="#d1495b",
            lw=2.0,
            label=acid_label,
        )
        if col == 0:
            # the crossing belongs to the excitation scan: it is the wavelength the
            # fit divided every scan by, not a feature of an emission window. Only
            # claim a divisor when one was actually applied (--normalise-isosbestic);
            # otherwise the line just marks where the two fitted species cross.
            ax.axvline(iso, color="k", lw=0.8, ls=":")
            what = "shared divisor" if iso_nm is not None else "species cross at"
            ax.set_title(
                f"{label}: {fit.n_wells} wells, {what} {iso:.1f} nm",
                fontsize=9.5,
                loc="left",
            )
        else:
            ax.set_title(f"{label}: {fit.n_wells} wells", fontsize=9.5, loc="left")
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
        ax.set_xlabel("wavelength (nm)")
        # Without --normalise-isosbestic the panel is the well's own measurement:
        # sample_spectra only divided it by the scan peak, and multiplying back
        # restores the a.u. it was recorded in. With the normalisation the fit has
        # divided every well by its crossing value, so what the peak multiplies back
        # is a ratio, not the measured a.u. - and the axis says so.
        ax.set_ylabel(
            "Fluorescence (a.u.)" if iso_nm is None else "signal / well reference"
        )
    axf = axes[0][-1]
    # one observed fraction per well, across all of its scans: the per-scan
    # amplitude of a well is a free scale, taken out before the fraction is
    # read, so a well that is merely bright or dim in one scan is not mistaken
    # for a well that is protonated
    obs = observed_fraction(
        fit, {label: spectra[label] for label in scans}, is_ph=is_ph
    )
    if obs is not None:
        if is_ph:
            axf.plot(
                x,
                obs,
                "o",
                ms=3.2,
                mec="none",
                color="#2a6f97",
                alpha=0.8,
                label="observed, one per well (all scans)",
            )
        else:
            axf.scatter(
                displayed_cl(x),
                obs,
                s=11,
                c=sample_colors,
                edgecolors="none",
                alpha=0.8,
                label="observed, one per well (all scans)",
            )
    band = 1.96 * fit.se
    axf.fill_between(
        grid,
        curve(fit.K + band),
        curve(fit.K - band),
        color="#d1495b",
        alpha=0.18,
        lw=0,
        label=f"K {fit.K:.3f} +/- {band:.3f} (1.96 sigma, jackknife)",
    )
    axf.plot(grid, curve(fit.K), color="#d1495b", lw=1.6, label="fitted curve")
    if is_ph:
        axf.set_xlabel("pH")
    else:
        style_ligand_axis(axf)
        axf.set_xlabel("titrant")
    axf.set_ylabel(frac_ylabel)
    axf.set_title(frac_title, fontsize=9.5, loc="left")
    axf.legend(fontsize=7, frameon=False)
    colorbar = fig.colorbar(
        scalar,
        ax=[axes[0][c] for c in range(len(scans))],
        fraction=0.02,
        pad=0.01,
        label=cbar_label,
    )
    if not is_ph:
        colorbar.set_ticks(np.arange(levels.size).tolist())
        colorbar.set_ticklabels([f"{value:g}" for value in levels])
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _residual_figure(  # ruff: ignore[too-many-statements]
    spectra: Mapping[str, tuple[Any, Any]],
    fit: SpectralFit,
    wells: Sequence[str],
    x: ArrayF,
    *,
    title: str,
) -> Any:  # ruff: ignore[any-type] - the matplotlib Figure type is not imported at runtime
    """Draw what the whole-spectrum fit left behind, per scan.

    Three questions the fit's K does not answer on its own: where the residual
    sits (a heatmap over wavelength and well), whether its distribution is the
    Gaussian the standard errors assume (histogram and normal quantile plot), and
    how large it is relative to each scan's own signal. Every panel is the
    standardized residual ``E(lambda, w) / rms_scan``, so the rows are comparable
    and the +-3 band is the one an interval assumes.

    Wavelengths within a spectrum are correlated and the wells share a plate, so
    the distribution panels are descriptive: they say how far the residuals are
    from normal, not that an independence test on them would be valid.

    Parameters
    ----------
    spectra : Mapping[str, tuple[Any, Any]]
        The scans the fit consumed, as ``sample_spectra`` returned them.
    fit : SpectralFit
        The fit on exactly those spectra.
    wells : Sequence[str]
        Well label per column of every scan's residual matrix.
    x : ArrayF
        Titrant value per well, for the per-well panel's ordering.
    title : str
        Panel title, usually "<sample> at <temperature>".

    Returns
    -------
    Any
        The figure, or ``None`` when the fit holds no residual for these scans.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]
    from matplotlib import colormaps  # ruff: ignore[import-outside-top-level]
    from matplotlib.colors import Normalize  # ruff: ignore[import-outside-top-level]

    scans = [name for name in spectra if name in fit.residuals]
    if not scans:
        return None
    xa = np.asarray(x, dtype=np.float64)
    order = np.argsort(xa)
    fig, axes = plt.subplots(
        3,
        len(scans),
        figsize=(4.3 * len(scans), 9.6),
        squeeze=False,
        constrained_layout=True,
    )
    cmap = colormaps["coolwarm"]
    norm = Normalize(-3.0, 3.0)
    for col, scan in enumerate(scans):
        lam, y = spectra[scan]
        lam = np.asarray(lam, dtype=np.float64)
        resid = np.asarray(fit.residuals[scan], dtype=np.float64)
        sigma = float(fit.rms[scan])
        z = resid / sigma if sigma > 0 else resid
        zz = z[:, order]
        ax = axes[0][col]
        mesh = ax.pcolormesh(
            lam,
            np.arange(zz.shape[1]),
            np.ma.masked_invalid(zz.T),
            cmap=cmap,
            norm=norm,
            shading="nearest",
        )
        tick = np.unique(
            np.linspace(0, zz.shape[1] - 1, min(8, zz.shape[1])).astype(int)
        )
        ax.set_yticks(tick)
        ax.set_yticklabels(
            [str(wells[order[int(i)]]) for i in tick],
            fontsize=7,
        )
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("well, in titrant order")
        sig_rms = float(np.sqrt(np.mean(np.asarray(y, dtype=np.float64) ** 2)))
        rel = sigma / sig_rms if sig_rms > 0 else float("nan")
        ax.set_title(
            f"{scan}: rms {sigma:.3g} ({100 * rel:.1f} % of signal)",
            fontsize=9,
            loc="left",
        )
        axf = axes[1][col]
        flat = z.ravel()
        flat = flat[np.isfinite(flat)]
        axf.hist(flat, bins=60, density=True, color="#2a6f97", alpha=0.7)
        grid = np.linspace(-4, 4, 400)
        axf.plot(
            grid,
            np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi),
            "k--",
            lw=1.0,
            label="N(0, 1)",
        )
        axf.set_xlim(-4, 4)
        axf.set_xlabel("standardized residual")
        axf.set_ylabel("density")
        axf.set_title(
            f"sd {np.std(flat, ddof=1):.2f}  skew {_skew(flat):+.2f}  "
            f"exkurt {_excess_kurtosis(flat):+.2f}",
            fontsize=8.5,
            loc="left",
        )
        axf.legend(fontsize=7, frameon=False)
        axq = axes[2][col]
        q = np.sort(flat)
        n = q.size
        theo = np.sqrt(2) * _erfinv(2 * (np.arange(1, n + 1) - 0.5) / n - 1)
        axq.plot(theo, q, ".", ms=2.5, color="#d1495b")
        lim = float(np.nanmax(np.abs(q))) if q.size else 3.0
        lim = max(3.0, min(lim, 8.0))
        axq.plot([-lim, lim], [-lim, lim], "k--", lw=0.9)
        axq.set_xlim(-lim, lim)
        axq.set_ylim(-lim, lim)
        axq.set_xlabel("normal quantile")
        axq.set_ylabel("residual quantile")
        frac = float(np.mean(np.abs(flat) > _Z_CUT)) if flat.size else float("nan")
        axq.set_title(
            f"|z| > 3 in {100 * frac:.1f} % of points", fontsize=8.5, loc="left"
        )
    colorbar = fig.colorbar(
        mesh, ax=[axes[0][c] for c in range(len(scans))], fraction=0.03, pad=0.01
    )
    colorbar.set_label("standardized residual")
    fig.suptitle(
        f"{title}: residuals of a {fit.n_wells}-well fit (descriptive; "
        "wavelengths are correlated)",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    return fig


def plot_residual_panels(  # ruff: ignore[too-many-arguments]
    path: Path,
    spectra: Mapping[str, tuple[Any, Any]],
    fit: SpectralFit,
    wells: Sequence[str],
    x: ArrayF,
    *,
    title: str,
) -> Path:
    """Write one temperature's residual figure to ``path``.

    See :func:`_residual_figure`, which builds it; the joint fit writes several
    of them into one document through :func:`plot_joint_residual_panels`.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]

    fig = _residual_figure(spectra, fit, wells, x, title=title)
    if fig is None:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_joint_residual_panels(  # ruff: ignore[too-many-arguments]
    path: Path,
    *,
    title: str,
    wells: Sequence[str],
    amplitude: np.ndarray,
    amplitude_span: np.ndarray,
    axis_by_temp: Mapping[str, tuple[np.ndarray, np.ndarray]],
    rows: Sequence[
        tuple[str, Mapping[str, tuple[Any, Any]], SpectralFit, Sequence[str], ArrayF]
    ],
    interval_label: str = "94% posterior",
) -> Path:
    """Write a joint fit's residuals: shared panels once, then one page per temperature.

    The wells of a plate are the same aliquots at every temperature, so the
    whole-spectrum joint model infers **one** amplitude per well for the whole
    run. Drawing that panel once per temperature, as the per-temperature
    residual figure does, repeats an identical picture and implies it belongs to
    the page it sits on. The first page therefore carries what the temperatures
    share - the per-well loading, and each temperature's latent axis on one
    common scale - and each temperature then gets its own residual page.

    Parameters
    ----------
    path : Path
        Where to write the document.
    title : str
        Sample name.
    wells : Sequence[str]
        Well label per entry of ``amplitude``.
    amplitude : np.ndarray
        ``(n_well,)`` shared relative protein factor, posterior median.
    amplitude_span : np.ndarray
        ``(2, n_well)`` lower and upper errors of ``amplitude``.
    axis_by_temp : Mapping[str, tuple[np.ndarray, np.ndarray]]
        Temperature label to ``(median, span)`` of that temperature's latent
        titrant per well; ``span`` is ``(2, n_well)``.
    rows : Sequence[tuple[str, Mapping[str, tuple[Any, Any]], SpectralFit, Sequence[str], ArrayF]]
        ``(temperature, spectra, fit, wells, titrant)`` per fitted temperature.
    interval_label : str
        What the amplitude error bars are, for the axis label.

    Returns
    -------
    Path
        The path of the document that was written.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]
    from matplotlib.backends.backend_pdf import (  # ruff: ignore[import-outside-top-level]
        PdfPages,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        fig, axes = plt.subplots(
            1, 2, figsize=(11.0, 4.2), squeeze=False, constrained_layout=True
        )
        amp_ax, axis_ax = axes[0]
        # column order, as the quench figure has it: the replicates of one
        # solution sit together and the panel reads like the plate
        order = _well_column_order(wells)
        x_pos = np.arange(order.size)
        span = np.asarray(amplitude_span, dtype=np.float64)
        amp = np.asarray(amplitude, dtype=np.float64)[order]
        _draw_well_loading(
            amp_ax,
            wells=[wells[i] for i in order],
            median=amp,
            lower=amp - span[0][order],
            upper=amp + span[1][order],
            # compact: on a single row a long title runs off the figure edge,
            # and the sample name is on the file and the per-temperature pages
            title=f"shared loading: one factor per well ({interval_label})",
            xlabel="well, grouped by plate column",
        )
        colours = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]
        # the axis panel reads in titrant order, not in loading order: the
        # question is how far each temperature's axis moved, and sorting by
        # loading turns that into a sawtooth
        first_median = np.asarray(
            next(iter(axis_by_temp.values()))[0], dtype=np.float64
        )
        axis_order = np.argsort(first_median, kind="stable")
        for i, (temp, (median, spread)) in enumerate(axis_by_temp.items()):
            med = np.asarray(median, dtype=np.float64)[axis_order]
            err = np.asarray(spread, dtype=np.float64)[:, axis_order]
            axis_ax.errorbar(
                x_pos,
                med,
                yerr=err,
                fmt="o-",
                ms=3,
                lw=0.8,
                capsize=1.2,
                color=colours[i % len(colours)],
                label=f"{temp} °C",
            )
        axis_ax.set_xticks(x_pos)
        axis_ax.set_xticklabels(
            [str(wells[i]) for i in axis_order], rotation=90, fontsize=6
        )
        axis_ax.set_xlabel("well, in titrant order")
        axis_ax.set_ylabel("latent titrant")
        axis_ax.set_title(
            "latent axis: one per temperature (the buffer moves, the wells do not)",
            fontsize=9,
            loc="left",
        )
        axis_ax.legend(fontsize=7, frameon=False, ncol=2)
        # no figure-level title: the left panel's carries the sample name, and
        # a second one on the same single row collided with it
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        for temp, spectra, fit, row_wells, x in rows:
            page = _residual_figure(
                spectra, fit, row_wells, x, title=f"{title} at {temp}"
            )
            if page is None:
                continue
            pdf.savefig(page, bbox_inches="tight")
            plt.close(page)
    return path


def _skew(values: ArrayF) -> float:
    """Sample skewness, zero for a degenerate sample."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < _MIN_SKEW_POINTS:
        return 0.0
    sd = v.std(ddof=1)
    return 0.0 if sd == 0 else float(np.mean(((v - v.mean()) / sd) ** 3))


def _excess_kurtosis(values: ArrayF) -> float:
    """Sample excess kurtosis, zero for a degenerate sample."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < _MIN_KURTOSIS_POINTS:
        return 0.0
    sd = v.std(ddof=1)
    return 0.0 if sd == 0 else float(np.mean(((v - v.mean()) / sd) ** 4) - 3.0)


def _erfinv(y: ArrayF) -> ArrayF:
    """Inverse error function, vectorized and dependency-free."""
    from scipy.special import erfinv  # ruff: ignore[import-outside-top-level]

    return np.asarray(erfinv(np.asarray(y, dtype=np.float64)), dtype=np.float64)


def _side_panel_rows(name: str, n_temp_rows: int) -> float:
    """Height of one side diagnostic, in units of one titration row.

    A thermodynamic pane asks for slightly more than one row when the figure
    has three or more temperatures (where it is drawn square), and for exactly
    one row otherwise. The K ridge pane asks for 0.62 row per temperature, which
    is a little more than one lane unit, so six lanes do not compress into a
    strip. The gridspec renormalises these to the space available, so the
    thermodynamic panes stay no taller than a titration row.
    """
    if name == "k_posterior":
        return max(1.0, _RIDGE_ROW_PER_TEMP * n_temp_rows)
    if name == "thermo" and n_temp_rows >= _SQUARE_THERMO_TEMPS:
        return 1.15
    return 1.0


def plot_global_temperature_panels(  # ruff: ignore[complex-structure, too-many-arguments, too-many-branches, too-many-statements]
    path: Path,
    groups: Sequence[FitPanel],
    *,
    pdf: PdfPages | None = None,
    thermodynamics: Mapping[str, Any] | None = None,
    posterior_k: Mapping[str, ArrayF] | None = None,
    posterior_x: Mapping[str, ArrayF] | None = None,
    posterior_x_span: Mapping[str, ArrayF] | None = None,
    interval_label: str = "jackknife",
    correct_loading: bool = False,
) -> Path:
    """Draw temperature rows, with optional shared thermodynamics and posterior."""
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]
    from matplotlib import gridspec  # ruff: ignore[import-outside-top-level]
    from matplotlib.colors import BoundaryNorm, ListedColormap  # ruff: ignore[import-outside-top-level]
    from matplotlib.ticker import FuncFormatter  # ruff: ignore[import-outside-top-level]

    drawable: list[tuple[Any, list[str], bool]] = []
    for group in groups:
        spectra = group.spectra
        tops = {
            scan: float(np.nanmax(np.abs(np.asarray(values, dtype=np.float64))))
            for scan, (_lam, values) in spectra.items()
            if scan in group.fit.species
        }
        topmost = max(tops.values(), default=0.0)
        scans = [
            scan
            for scan in spectra
            if scan in group.fit.species and topmost > 0 and tops[scan] > 0.05 * topmost
        ]
        if scans:
            drawable.append((group, scans, float(np.nanmax(group.x)) < _MAX_PH))
    if not drawable:
        return path

    columns = max(len(scans) for _group, scans, _is_ph in drawable) + 1
    thermo_draws = (
        thermodynamics is not None
        and "enthalpy_draws_kj" in thermodynamics
        and "entropy_draws" in thermodynamics
    )
    side_panels = [
        name
        for name, present in (
            ("thermo", thermodynamics is not None),
            ("k_posterior", posterior_k is not None),
            ("thermo_joint", thermo_draws),
        )
        if present
    ]
    extra = int(bool(side_panels))
    fig = plt.figure(
        figsize=(4.0 * columns + 3.8 * extra, 3.6 * len(drawable)),
        constrained_layout=True,
    )
    layout = fig.add_gridspec(
        len(drawable),
        columns + extra,
        width_ratios=(*([1.0] * columns), *([0.85] * extra)),
    )
    axes = np.array([
        [fig.add_subplot(layout[row, col]) for col in range(columns)]
        for row in range(len(drawable))
    ])
    side_axes: dict[str, Any] = {}
    if side_panels:
        # Height ratios are in titration-row units: a thermodynamic pane asks
        # for one row, the K ridges for about 0.62 row per temperature. A pane
        # never gets more height than one titration row, so it cannot dominate
        # them; the ridges get the rest because their labels need it.
        n_temp_rows = len(drawable)
        unit = {name: _side_panel_rows(name, n_temp_rows) for name in side_panels}
        side = gridspec.GridSpecFromSubplotSpec(
            len(side_panels),
            1,
            subplot_spec=layout[:, columns],
            height_ratios=[unit[name] for name in side_panels],
            hspace=0.45,
        )
        side_axes = {
            name: fig.add_subplot(side[row, 0]) for row, name in enumerate(side_panels)
        }
    thermo_ax = side_axes.get("thermo")
    posterior_ax = side_axes.get("k_posterior")
    thermo_joint_ax = side_axes.get("thermo_joint")
    if thermo_ax is not None and len(drawable) >= _SQUARE_THERMO_TEMPS:
        # with three or more temperatures the relation panel has room to be
        # square, the shape the per-temperature panels have
        thermo_ax.set_box_aspect(1)
    if thermo_joint_ax is not None:
        # the dH-dS cloud is a two-dimensional distribution: a square pane keeps
        # its axes in the same units per inch and stops it looking like a strip
        thermo_joint_ax.set_box_aspect(1)
    for row, (group, scans, is_ph) in enumerate(drawable):
        x = np.asarray(group.x, dtype=np.float64)
        fit = group.fit
        ax_row = axes[row]
        f_acid = 1.0 / (1.0 + 10.0 ** (x - fit.K)) if is_ph else x / (x + fit.K)
        grid = (
            np.linspace(float(np.nanmin(x)) - 0.2, float(np.nanmax(x)) + 0.2, 200)
            if is_ph
            else ligand_grid(x)
        )

        def fraction(
            k: float,
            *,
            grid: ArrayF = grid,
            is_ph: bool = is_ph,
            hill: float = fit.hill,
        ) -> ArrayF:
            if is_ph:
                ratio = 10.0 ** (grid - k)
                return ratio / (1.0 + ratio)
            ligand = np.power(np.maximum(grid, 0.0), hill)
            return np.asarray(ligand / (ligand + k**hill), dtype=np.float64)

        color_by_well: list[str] | list[tuple[float, float, float, float]]
        if is_ph:
            color_by_well = ["#4c72b0"] * len(x)
            scalar = None
        else:
            levels = np.unique(x)
            level_colors = cl_colors(levels)
            color_map = dict(zip(levels.tolist(), level_colors, strict=True))
            color_by_well = [color_map[value] for value in x]
            cmap = ListedColormap(level_colors)
            norm = BoundaryNorm(np.arange(levels.size + 1) - 0.5, cmap.N)
            scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            scalar.set_array([])

        for col, scan in enumerate(scans):
            ax = ax_row[col]
            lam, observed = group.spectra[scan]
            lam = np.asarray(lam, dtype=np.float64)
            observed = np.asarray(observed, dtype=np.float64)
            species = np.asarray(fit.species[scan], dtype=np.float64)
            scale = (
                float(group.peaks[scan])
                if group.peaks is not None and scan in group.peaks
                else 1.0
            )
            model = np.asarray(fit.well_scale)[None, :] * (
                (1.0 - f_acid)[None, :] * species[0][:, None]
                + f_acid[None, :] * species[1][:, None]
            )
            # Each well carries its own protein amount, and `model` applies it
            # while `observed` is the raw measurement. Drawing both raw makes a
            # well that holds more protein look like a well at a different pH:
            # on E08 the loading spans 0.67-1.12, so two wells differ by 1.67x
            # in every curve regardless of titrant. Dividing the observation by
            # the same scale puts the two on one footing, which is what makes
            # the crossing read as one point instead of a smear.
            well_scale = np.asarray(fit.well_scale, dtype=np.float64)
            normalise = bool(correct_loading) and well_scale.size == observed.shape[1]
            for well in range(observed.shape[1]):
                shown = observed[:, well]
                if normalise:
                    shown /= well_scale[well]
                ax.plot(
                    lam,
                    scale * shown,
                    color=color_by_well[well],
                    lw=0.8,
                    alpha=0.35,
                )
                drawn_model = model[:, well].copy()
                if normalise:
                    # the model already carries the well scale; dividing it too
                    # puts the dashed curve on the same footing as the solid
                    drawn_model /= well_scale[well]
                ax.plot(lam, scale * drawn_model, "k--", lw=0.45, alpha=0.25)
            ax.plot(lam, scale * species[0], color="#2a6f97", lw=1.8, label="free")
            ax.plot(lam, scale * species[1], color="#d1495b", lw=1.8, label="bound")
            # the crossing of the two species spectra is the isosbestic point:
            # at that wavelength every well reads the same whatever its titrant,
            # which is what makes it usable as a per-well reference. Located per
            # temperature, because it moves with the spectra.
            crossing = species_crossing(lam, scale * species[0], scale * species[1])
            if crossing is not None:
                ax.axvline(crossing, color="k", lw=0.7, ls=":")
                ax.annotate(
                    f"{crossing:.1f} nm",
                    (crossing, 1.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(3, -10),
                    textcoords="offset points",
                    fontsize=6.5,
                    rotation=90,
                    va="top",
                )
            temp = group.title.rsplit(" at ", 1)[-1]
            title = f"{temp} °C: {scan}"
            if crossing is not None:
                title += f" (isosbestic {crossing:.1f} nm)"
            ax.set_title(title, loc="left", fontsize=9)
            ax.set_xlabel("wavelength (nm)")
            ax.set_ylabel("Fluorescence (a.u.)")
            ax.legend(fontsize=6.5, frameon=False, loc="upper left")

        if not is_ph and scalar is not None:
            cbar = fig.colorbar(
                scalar,
                ax=list(ax_row[: len(scans)]),
                fraction=0.02,
                pad=0.01,
                label="Cl (mM)",
            )
            cbar.set_ticks(np.arange(levels.size).tolist())
            cbar.set_ticklabels([f"{value:g}" for value in levels])
        for ax in ax_row[len(scans) : columns - 1]:
            ax.set_visible(False)

        axf = ax_row[-1]
        observed_fraction_values = observed_fraction(
            fit, {scan: group.spectra[scan] for scan in scans}, is_ph=is_ph
        )
        # Where the fit carried a posterior, the panel reports *it*: the LM
        # jackknife it is otherwise drawn from is a different estimate, and on a
        # pooled-axis run the note's pH is not even the axis the fit used.
        temp_key = group.title.rsplit(" at ", 1)[-1]
        post_k = None if posterior_k is None else posterior_k.get(temp_key)
        post_x = None if posterior_x is None else posterior_x.get(temp_key)
        if post_k is not None:
            fit = replace(
                fit,
                K=float(np.median(post_k)),
                se=float((np.quantile(post_k, 0.97) - np.quantile(post_k, 0.03)) / 2.0),
            )
        if observed_fraction_values is not None:
            if is_ph:
                span = (
                    None if posterior_x_span is None else posterior_x_span.get(temp_key)
                )
                if span is not None and np.size(span):
                    # the latent pH is inferred, so a well's position on this
                    # axis is itself uncertain: show that interval instead of
                    # pinning each well to a median it does not have
                    axf.errorbar(
                        x if post_x is None else post_x,
                        observed_fraction_values,
                        xerr=np.asarray(span),
                        fmt="o",
                        ms=3,
                        color="#2a6f97",
                        ecolor="#a9c4dd",
                        elinewidth=1.0,
                        capsize=1.5,
                    )
                else:
                    axf.plot(
                        x if post_x is None else post_x,
                        observed_fraction_values,
                        "o",
                        color="#2a6f97",
                        ms=3,
                    )
            else:
                axf.scatter(
                    displayed_cl(x),
                    observed_fraction_values,
                    c=color_by_well,
                    s=14,
                    edgecolors="none",
                )
        interval = 1.96 * fit.se
        axf.fill_between(
            grid,
            fraction(fit.K + interval),
            fraction(fit.K - interval),
            color="#d1495b",
            alpha=0.18,
            lw=0,
            label=(
                f"K {fit.K:.3f} +/- {interval:.3f} "
                f"({'94% posterior' if post_k is not None else interval_label})"
            ),
        )
        axf.plot(grid, fraction(fit.K), color="#d1495b", lw=1.5, label="fitted curve")
        if not is_ph:
            style_ligand_axis(axf)
            axf.set_xlabel("Cl (mM)")
        else:
            axf.set_xlabel("pH")
        axf.set_ylabel(
            "fraction of bound state" if not is_ph else "fraction of basic state"
        )
        axf.set_title(
            "per-well fraction" if post_x is None else "per-well fraction, pooled axis",
            loc="left",
            fontsize=9,
        )
        axf.legend(fontsize=6.5, frameon=False)

    sample_name = drawable[0][0].title.rsplit(" at ", 1)[0]
    if thermodynamics is not None and thermo_ax is not None:
        temps = list(thermodynamics["temps"])
        constants = np.asarray(thermodynamics["constants"], dtype=np.float64)
        errors = np.asarray(thermodynamics["errors"], dtype=np.float64)
        inv = np.asarray([1000.0 / (float(t) + 273.15) for t in temps])
        is_ph = bool(thermodynamics["is_ph"])
        a = float(thermodynamics["a"])
        b = float(thermodynamics["b"])
        center = float(thermodynamics["inverse_temperature_center"])
        yerr = errors
        if "lower_errors" in thermodynamics and "upper_errors" in thermodynamics:
            yerr = np.vstack([
                np.asarray(thermodynamics["lower_errors"], dtype=np.float64),
                np.asarray(thermodynamics["upper_errors"], dtype=np.float64),
            ])
        thermo_ax.errorbar(
            inv,
            constants,
            yerr=yerr,
            fmt="o",
            color="k",
            label="per-temperature posterior",
        )
        line = np.linspace(float(inv.min()), float(inv.max()), 100)
        value = a + b * (line - center)
        free_k = bool(thermodynamics.get("free_k", False))
        thermo_ax.plot(
            line,
            value if is_ph else 10.0**value,
            "--k" if free_k else "-k",
            lw=1,
            label="derived linear summary" if free_k else "van't Hoff line",
        )
        thermo_ax.set_title("Free-K summary" if free_k else "van't Hoff fit")
        thermo_ax.set_xlabel("1000 / T (1/K)")
        thermo_ax.set_ylabel("pKa" if is_ph else "Kd (mM)")
        if not is_ph and _k_scale(constants) == "log":
            thermo_ax.set_yscale("log")
            thermo_ax.yaxis.set_major_formatter(FuncFormatter(_plain_log_label))
        interval = thermodynamics.get("enthalpy_interval")
        enthalpy = float(thermodynamics["enthalpy"])
        if interval is not None:
            low, high = interval
            thermo_ax.text(
                0.04,
                0.96,
                f"ΔH {enthalpy:.1f} [{low:.1f}, {high:.1f}] kJ/mol",
                transform=thermo_ax.transAxes,
                va="top",
                fontsize=8,
            )
        else:
            thermo_ax.text(
                0.04,
                0.96,
                f"ΔH {enthalpy:.1f} kJ/mol",
                transform=thermo_ax.transAxes,
                va="top",
                fontsize=8,
            )
        # the loading spread is the wells panel's number, not this one's; drawing
        # it here collided with the legend in a half-height pane
        thermo_ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    if posterior_k is not None and posterior_ax is not None:
        temps = sorted(posterior_k)
        samples = {
            t: np.asarray(posterior_k[t], dtype=np.float64).ravel() for t in temps
        }
        n_draw = min(v.size for v in samples.values())
        _draw_temperature_k_posteriors(
            posterior_ax,
            np.stack([samples[t][:n_draw] for t in temps], axis=1),
            temps,
            axis_label="pKa"
            if bool(thermodynamics and thermodynamics["is_ph"])
            else "K",
        )
    if thermo_joint_ax is not None and thermodynamics is not None:
        _draw_thermodynamic_posterior(
            thermo_joint_ax,
            np.asarray(thermodynamics["enthalpy_draws_kj"], dtype=np.float64),
            np.asarray(thermodynamics["entropy_draws"], dtype=np.float64),
        )
    if thermodynamics is not None and thermodynamics.get("screen_pass") is False:
        fig.suptitle(
            f"{sample_name} — INTERVAL SCREEN FAILED",
            fontsize=11,
            x=0.01,
            ha="left",
            color="#A51C30",
        )
    else:
        fig.suptitle(sample_name, fontsize=11, x=0.01, ha="left")
    if thermodynamics is not None and thermodynamics.get("screen_message"):
        fig.text(
            0.99,
            0.995,
            str(thermodynamics["screen_message"]).strip(" !"),
            ha="right",
            va="top",
            fontsize=7.5,
            color="#A51C30"
            if thermodynamics.get("screen_pass") is False
            else "#8A5A00",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if pdf is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    else:
        pdf.savefig(fig, bbox_inches="tight")  # type: ignore[no-untyped-call]
    plt.close(fig)
    return path


@dataclass(frozen=True)
class BayesPanelGroup:
    """One (sample, temperature) group of a whole-spectrum Bayesian fit.

    What :func:`plot_global_bayes_panels` needs in order to draw a group: the data
    the fit consumed, the titrant recorded in the note, and the posterior.
    Nothing is re-read from the note or the export here, so the figure cannot
    disagree with the fit about which wells or which scans were used.

    Attributes
    ----------
    label : str
        Group title, e.g. ``"NTT-B11 at 20.0"``.
    is_ph : bool
        pH titration (else a ligand one).
    wells : Sequence[str]
        Well labels, in the order the fit saw them.
    x_note : ArrayF
        Titrant value recorded in the note, one per well.
    spectra : Mapping[str, tuple[ArrayF, ArrayF]]
        Per scan label, ``(wavelengths, Y[n_lambda, n_wells])`` exactly as the fit
        consumed them (buffer-subtracted, and divided by the scan peak and by the
        isosbestic reference when those were asked for).
    trace : Any
        The ``arviz.InferenceData`` the fit returned.
    peaks : Mapping[str, float] | None
        The constant :func:`sample_spectra` divided each scan by, used to restore
        the scan's own units; ``None`` draws the panels as fitted.
    """

    label: str
    is_ph: bool
    wells: Sequence[str]
    x_note: ArrayF
    spectra: Mapping[str, tuple[ArrayF, ArrayF]]
    trace: Any
    peaks: Mapping[str, float] | None = None


def _draws(trace: Any, name: str) -> ArrayF:  # ruff: ignore[any-type]
    """Posterior draws of one variable, chains and draws flattened together.

    The two leading dimensions are dropped, so a scalar variable comes back as
    ``(n_draws,)`` and ``x_true`` as ``(n_draws, n_wells)``.
    """
    values = np.asarray(trace.posterior[name].values, dtype=np.float64)
    return values.reshape((-1, *values.shape[2:]))


def _band(
    draws: ArrayF, axis: int = 0, prob: float = 0.94
) -> tuple[ArrayF, ArrayF, ArrayF]:
    """Median and central ``prob`` interval of the draws along ``axis``.

    Returns ``(median, lo, hi)``, each with the reduced shape. The interval is
    the quantile pair, not an HDI: it is the one the console line and the K table
    already quote, so a panel and its table cannot disagree.
    """
    tail = (1.0 - prob) / 2.0

    def q(p: float) -> ArrayF:
        return np.asarray(np.quantile(draws, p, axis=axis), dtype=np.float64)

    return q(0.5), q(tail), q(1.0 - tail)


def _row_palette(rows: Sequence[str]) -> dict[str, str]:
    """Colour per plate row, Okabe-Ito, assigned in sorted label order.

    Row letters are what a plate makes comparable (three replicate ladders read
    together), so the panels colour by row rather than by well: a row that sits
    off the curve shows up as one colour leaving the band.
    """
    palette = (
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#CC79A7",
        "#56B4E9",
        "#D55E00",
        "#F0E442",
        "#000000",
    )
    return {row: palette[i % len(palette)] for i, row in enumerate(sorted(set(rows)))}


def _titrant_grid(x: ArrayF, *, is_ph: bool, n: int = 200) -> ArrayF:
    """Axis to draw a titration curve on, padded past the wells on both ends.

    A pH axis is linear and padded by 0.2; a ligand axis spans two and a half
    decades around the data on a log scale, wide enough that a Kd below the
    lowest measured concentration still shows its curvature.
    """
    if is_ph:
        return np.linspace(float(np.nanmin(x)) - 0.2, float(np.nanmax(x)) + 0.2, n)
    return ligand_grid(x, n=n)


def _ligand_scale(ax: Any) -> None:  # ruff: ignore[any-type]
    """Log axis for a ligand titration, with true zero displayed at 0.5 mM."""
    style_ligand_axis(ax)


def _fraction_legend(ax: Any, scans: Sequence[str]) -> None:  # ruff: ignore[any-type]
    """Legend of the fraction panel: rows as colours, marker shape as the readout.

    Filled markers are the fraction every scan shares; with more than one scan the
    open shapes name which scan gave that fraction on its own, so a separation
    between a filled and an open marker of the same colour says the scans disagree
    about that well.
    """
    from matplotlib.lines import Line2D  # ruff: ignore[import-outside-top-level]

    handles, labels = ax.get_legend_handles_labels()
    if len(scans) > 1:
        handles.append(Line2D([], [], marker="o", ls="none", color="0.3", ms=4))
        labels.append("all scans (shared)")
        for scan, marker in zip(scans, _SCAN_MARKERS, strict=False):
            handles.append(
                Line2D([], [], marker=marker, ls="none", mfc="none", mec="0.3", ms=4)
            )
            labels.append(f"{scan} only")
    ax.legend(handles, labels, fontsize=6.2, frameon=False, loc="upper left")


def _state_label(state: int, *, is_ph: bool) -> str:
    """Name of a species state as the model indexes it (0 = without the titrant)."""
    if is_ph:
        return "anionic (basic) state" if state == 0 else "protonated (acidic) state"
    return "free state" if state == 0 else "bound state"


def _fraction_ylabel(*, is_ph: bool) -> str:
    """Axis label for the fraction panels."""
    return (
        "fraction of the basic (anionic) state"
        if is_ph
        else "fraction of the bound state"
    )


def _fraction_title(stem: str, *, is_ph: bool, n_states: int) -> str:
    """Panel title, flagging the two-state curve when a third state was fitted."""
    kind = "basic (anionic)" if is_ph else "bound"
    suffix = (
        ""
        if n_states <= _TWO_STATES
        else " (two-state curve; a third state was fitted)"
    )
    return f"{stem}: {kind}{suffix}"


def species_crossing(lam: ArrayF, basic: ArrayF, acid: ArrayF) -> float | None:
    """Wavelength [nm] where the two species spectra cross, or ``None``.

    The highest crossing above the chromophore region, i.e. the isosbestic
    point, as :func:`plot_global_panels` locates it. Interpolated linearly
    between the two bracketing points of the measured grid.
    """
    diff = np.asarray(basic, dtype=np.float64) - np.asarray(acid, dtype=np.float64)
    crossings = [
        float(lam[i] + (lam[i + 1] - lam[i]) * diff[i] / (diff[i] - diff[i + 1]))
        for i in range(lam.size - 1)
        if diff[i] * diff[i + 1] < 0 and lam[i] > _CHROMOPHORE_MIN
    ]
    return max(crossings) if crossings else None


def _trace_stat(trace: Any, what: str) -> float | None:  # ruff: ignore[any-type]
    """R-hat or bulk ESS of K from the trace, or ``None`` when arviz cannot say."""
    try:
        import arviz as az  # type: ignore[import-untyped]  # ruff: ignore[import-outside-top-level]

        # a degenerate (zero-variance) trace makes arviz divide by zero; that says
        # nothing a reader of the figure needs, and the seed keeps it reproducible
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            summary = (
                az.rhat(trace, var_names=["K"])
                if what == "rhat"
                else az.ess(trace, var_names=["K"])
            )
        return float(summary["K"].item())
    except (ImportError, KeyError, AttributeError, TypeError):
        return None


def plot_global_bayes_panels(
    path: Path,
    groups: Sequence[BayesPanelGroup],
) -> Path:
    """Draw the data, the posterior model and the per-well species fraction.

    One row per (sample, temperature) group, left to right:

    * one panel per scan - every well's measured spectrum under the
      posterior-median model, the two species spectra with their 94 % bands, and
      the wavelength at which the species cross;
    * **fraction per well** - the titration curve at the posterior-median K and
      one point per well at *that well's own* latent titrant value: the fraction
      with its 94 % interval vertically, the axis with its own 94 % interval
      horizontally, coloured by plate row. Which wells sit off the curve, and is
      it because their recorded axis moved? No correction is applied - the point
      is where the posterior puts the well - and the panel needs no separate
      "latent axis" view, because a well whose recorded axis was off shows as a
      bar that does not cover the curve, and the value recorded in the note is a
      tick at the same fraction, with a hairline joining it to the marker: the
      length of that hairline is the axis correction the posterior asked for.
      When the fit used more than one scan,
      the filled markers are the fraction all scans share (the per-scan amplitude
      is free, so a bright well is not a protonated one) and the open ones - one
      shape per scan - are the fraction each scan gives on its own: where they
      separate, the shared model is being asked for a fraction the scans do not
      agree on;
    * **K posterior** - histogram with median, 94 % interval, R-hat and bulk ESS.

    Parameters
    ----------
    path : Path
        Where to write the figure (``.pdf`` or ``.png``, by suffix).
    groups : Sequence[BayesPanelGroup]
        One entry per (sample, temperature) group, in the order to draw them.

    Returns
    -------
    Path
        The path of the figure that was written; ``path`` unchanged when there
        was nothing to draw.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]

    n_scans = max((len(group.spectra) for group in groups), default=0)
    if not groups or n_scans == 0:
        return path
    ncols = n_scans + 2
    fig, axes = plt.subplots(
        len(groups),
        ncols,
        figsize=(3.9 * ncols, 4.3 * len(groups)),
        squeeze=False,
        constrained_layout=True,
        # the K posterior is a histogram, not a titration: it gets a narrower
        # column and is drawn square (set_box_aspect below), so it reads as an
        # inset next to the panels that carry the titration
        gridspec_kw={"width_ratios": [*([1.0] * n_scans), 1.0, 0.7]},
    )
    for row, group in enumerate(groups):
        _draw_group(axes[row], group, n_scans=n_scans)
    fig.suptitle("whole-spectrum Bayesian fit", fontsize=10, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _observed_with_interval(
    group: BayesPanelGroup,
    e_draws: Mapping[str, Mapping[int, ArrayF]],
    *,
    is_ph: bool,
    scans: Sequence[str] | None = None,
) -> tuple[ArrayF, ArrayF, ArrayF]:
    """Observed fraction of every well, with the 94 % interval of its own unmixing.

    Each well's spectra are unmixed against a thinned set of posterior species
    draws (:data:`_OBS_DRAWS`), so the marker carries the uncertainty the species
    spectra bring, not just the posterior of the axis. ``scans`` restricts the
    unmixing to a subset: left out, every scan of the group votes for one shared
    fraction, and the per-scan amplitude absorbs each scan's own scale; given one
    scan, that scan alone fixes the fraction, which is the independent estimate
    the shared one can be compared with.

    Returns ``(median, lo, hi)`` per well; all ``nan`` when no scan matches.
    """
    use = list(e_draws) if scans is None else [s for s in scans if s in e_draws]
    if not use:
        empty = np.full(len(group.wells), np.nan)
        return empty, empty, empty
    first = e_draws[use[0]]
    total = int(np.asarray(first[0]).shape[0])
    pick = np.linspace(0, total - 1, min(_OBS_DRAWS, total)).astype(int)
    spectra = {scan: group.spectra[scan] for scan in use}
    per_draw: list[ArrayF] = []
    for i in pick.tolist():
        species = {
            scan: np.stack([e_draws[scan][0][i], e_draws[scan][1][i]]) for scan in use
        }
        observed = observed_fraction_from_species(species, spectra, is_ph=is_ph)
        if observed is None:
            break
        per_draw.append(np.asarray(observed, dtype=np.float64))
    if not per_draw:
        empty = np.full(len(group.wells), np.nan)
        return empty, empty, empty
    return _band(np.asarray(per_draw), axis=0)


def _draw_group(  # ruff: ignore[complex-structure, too-many-branches, too-many-statements]
    ax_row: Sequence[Any],
    group: BayesPanelGroup,
    *,
    n_scans: int,
) -> None:
    """Fill one group's row of panels: scans, two fractions, latent axis, K."""
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]
    from matplotlib import colormaps  # ruff: ignore[import-outside-top-level]
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize  # ruff: ignore[import-outside-top-level]

    is_ph = bool(group.is_ph)
    xname = "pH" if is_ph else "titrant"
    posterior = group.trace.posterior
    n_wells = len(group.wells)
    k_draws = _draws(group.trace, "K")
    x_draws = _draws(group.trace, "x_true")
    x_med, x_lo, x_hi = _band(x_draws, axis=0)
    amp_med = (
        np.median(_draws(group.trace, "amplitude"), axis=0)
        if "amplitude" in posterior
        else np.ones(n_wells)
    )
    scans = list(group.spectra)
    first_scan = scans[0]
    n_states = _TWO_STATES + (1 if f"E2_{first_scan}" in posterior else 0)
    e_med: dict[str, dict[int, ArrayF]] = {}
    e_lo: dict[str, dict[int, ArrayF]] = {}
    e_hi: dict[str, dict[int, ArrayF]] = {}
    e_draws: dict[str, dict[int, ArrayF]] = {}
    for scan in group.spectra:
        for state in range(n_states):
            draws = _draws(group.trace, f"E{state}_{scan}")
            e_draws.setdefault(scan, {})[state] = draws
            med, lo, hi = _band(draws)
            e_med.setdefault(scan, {})[state] = med
            e_lo.setdefault(scan, {})[state] = lo
            e_hi.setdefault(scan, {})[state] = hi
    rows = [str(well)[0] for well in group.wells]
    palette = _row_palette(rows)
    if is_ph:
        cmap = colormaps["coolwarm_r"]
        norm = Normalize(float(np.nanmin(x_med)), float(np.nanmax(x_med)))
        spectral_colors = [cmap(norm(value)) for value in x_med]
        scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cbar_label = f"latent {xname}"
    else:
        levels = np.unique(group.x_note)
        level_colors = cl_colors(levels)
        color_by_level = dict(zip(levels.tolist(), level_colors, strict=True))
        spectral_colors = [color_by_level[value] for value in group.x_note]
        cmap = ListedColormap(level_colors)
        norm = BoundaryNorm(np.arange(levels.size + 1) - 0.5, cmap.N)
        scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar.set_array([])
        cbar_label = "Cl (mM)"
    k_med = float(np.median(k_draws))
    # observed fraction of every well: its own spectra unmixed against a thinned
    # set of posterior species draws, so the marker carries the unmixing's own
    # uncertainty instead of pretending the species are known exactly
    f_obs_med, f_obs_lo, f_obs_hi = _observed_with_interval(group, e_draws, is_ph=is_ph)
    f_grow_med = growth_fraction(x_med, k_med, is_ph=is_ph)
    if n_states > _TWO_STATES:
        delta_med = float(np.median(_draws(group.trace, "delta")))
        fractions = _fractions(
            x_med,
            np.array([k_med, delta_med]),
            _Model(acid_state=True, fit_hill=False, well_scale=True),
            is_ph=is_ph,
        )
    else:
        # state 1 is occupied (protonated on pH, bound on ligand)
        occupied = 1.0 - f_grow_med if is_ph else f_grow_med
        fractions = np.column_stack([1.0 - occupied, occupied])
    grid = _titrant_grid(x_med, is_ph=is_ph)
    c_med, c_lo, c_hi = _band(
        growth_fraction(grid[None, :], k_draws[:, None], is_ph=is_ph), axis=0
    )

    # --- one panel per scan: data, posterior-median model, species ------------
    for col, (scan, (lam, values)) in enumerate(group.spectra.items()):
        ax = ax_row[col]
        wavelengths = np.asarray(lam, dtype=np.float64)
        meas = np.asarray(values, dtype=np.float64)
        model = amp_med[None, :] * sum(
            fractions[:, state][None, :] * e_med[scan][state][:, None]
            for state in range(n_states)
        )
        m = (
            float(group.peaks[scan])
            if group.peaks is not None and scan in group.peaks
            else 1.0
        )
        for i in range(meas.shape[1]):
            ax.plot(
                wavelengths,
                m * meas[:, i],
                color=spectral_colors[i],
                lw=0.8,
                alpha=0.4,
            )
            ax.plot(wavelengths, m * model[:, i], color="k", lw=0.5, ls="--", alpha=0.3)
        for state, colour in ((0, "#2a6f97"), (1, "#d1495b")):
            ax.plot(
                wavelengths,
                m * e_med[scan][state],
                color=colour,
                lw=1.8,
                label=_state_label(state, is_ph=is_ph),
            )
            ax.fill_between(
                wavelengths,
                m * e_lo[scan][state],
                m * e_hi[scan][state],
                color=colour,
                alpha=0.15,
                lw=0,
            )
        crossing = species_crossing(wavelengths, e_med[scan][0], e_med[scan][1])
        if crossing is not None:
            ax.axvline(crossing, color="k", lw=0.7, ls=":")
            ax.annotate(
                f"{crossing:.1f} nm",
                (crossing, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(3, -10),
                textcoords="offset points",
                fontsize=6.5,
                rotation=90,
                va="top",
            )
        prefix = f"{group.label}, " if col == 0 else ""
        ax.set_title(f"{prefix}{scan}: {n_wells} wells", fontsize=9, loc="left")
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("signal" if group.peaks is None else "Fluorescence (a.u.)")
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    plt.colorbar(
        scalar,
        ax=list(ax_row[:n_scans]),
        fraction=0.02,
        pad=0.01,
        label=cbar_label,
    )

    # --- fraction per well: shared across the scans, and each scan on its own --
    ax = ax_row[n_scans]
    ax.fill_between(grid, c_lo, c_hi, color="#d1495b", alpha=0.12, lw=0)
    ax.plot(grid, c_med, color="#d1495b", lw=1.4, label="common curve, median K")
    # one fraction per well from all scans together: the per-scan amplitude is a
    # free scale, so a well that is bright in one scan is not mistaken for a
    # protonated one
    for row_label in sorted(set(rows)):
        pick = np.array([r == row_label for r in rows])
        ax.errorbar(
            x_med[pick],
            f_obs_med[pick],
            xerr=np.vstack([(x_med - x_lo)[pick], (x_hi - x_med)[pick]]),
            yerr=np.vstack([
                (f_obs_med - f_obs_lo)[pick],
                (f_obs_hi - f_obs_med)[pick],
            ]),
            fmt="o",
            ms=3.6,
            capsize=0,
            lw=0.7,
            color=palette[row_label],
            alpha=0.9,
            label=f"row {row_label}",
        )
    # the value recorded in the note, as a tick at the same fraction: the gap
    # between the tick and the marker is the axis correction the posterior asked
    # for, drawn rather than applied
    note_x = np.asarray(group.x_note, dtype=np.float64)
    note_plot_x = note_x if is_ph else displayed_cl(note_x)
    ax.plot(
        note_plot_x,
        f_obs_med,
        "|",
        ms=4.6,
        mew=0.8,
        ls="none",
        color="0.45",
        label=f"note {xname}",
    )
    for i in range(n_wells):
        ax.plot(
            [note_plot_x[i], x_med[i]],
            [f_obs_med[i], f_obs_med[i]],
            color="0.75",
            lw=0.5,
            zorder=0,
        )
    # with more than one scan, every scan can also be unmixed alone: where two
    # scans disagree about a well the model is being asked to share a fraction
    # that the data do not, and these markers are where that shows
    for scan, marker in zip(scans, _SCAN_MARKERS, strict=False):
        med, _lo, _hi = _observed_with_interval(
            group, e_draws, is_ph=is_ph, scans=[scan]
        )
        for row_label in sorted(set(rows)):
            pick = np.array([r == row_label for r in rows])
            ax.plot(
                x_med[pick],
                med[pick],
                marker,
                ms=3.2,
                mfc="none",
                mew=0.7,
                ls="none",
                color=palette[row_label],
                alpha=0.9,
            )
    off = np.abs(f_obs_med - f_grow_med) > _OFF_CURVE
    for i in np.flatnonzero(off).tolist():
        ax.annotate(
            str(group.wells[i]),
            (float(x_med[i]), float(f_obs_med[i])),
            textcoords="offset points",
            xytext=(3, 3),
            fontsize=5.5,
            color=palette[rows[i]],
        )
    ax.set_title(
        _fraction_title("fraction per well", is_ph=is_ph, n_states=n_states)
        + f"; {int(off.sum())} off the curve",
        fontsize=9,
        loc="left",
    )
    ax.set_xlabel(f"latent {xname} (94 % interval)")
    ax.set_ylabel(_fraction_ylabel(is_ph=is_ph))
    ax.set_ylim(-0.03, 1.03)
    if not is_ph:
        _ligand_scale(ax)
    _fraction_legend(ax, scans)

    # --- K posterior ----------------------------------------------------------
    ax = ax_row[n_scans + 1]
    rhat = _trace_stat(group.trace, "rhat")
    ess = _trace_stat(group.trace, "ess")
    _draw_k_histogram(
        ax,
        k_draws,
        label="pKa" if is_ph else "Kd",
        diagnostics=None
        if rhat is None or ess is None
        else {"R-hat": (rhat, ".3f"), "ESS": (ess, ".0f")},
    )
    ax.set_box_aspect(1)
    ax.set_anchor("C")  # square and centred in its (narrower) column


def _draw_quench_ladder(
    ladder_ax: Axes,
    *,
    conc: ArrayF,
    kd: np.ndarray,
    q_obs: np.ndarray,
) -> None:
    """Draw the unquenched-fraction ladder: the wells over the posterior curve."""
    grid = np.logspace(np.log10(max(conc[1], 1e-3) / 3), np.log10(conc[-1] * 1.5), 200)
    med_kd = float(np.median(kd))
    curves = med_kd / (med_kd + grid)
    lo, hi = np.quantile(
        kd[:, None] / (kd[:, None] + grid[None, :]), [0.03, 0.97], axis=0
    )
    ladder_ax.fill_between(grid, lo, hi, color="C0", alpha=0.15, lw=0)
    ladder_ax.plot(grid, curves, "-C0", lw=1.4, label="posterior median")
    # a ragged ladder has fewer wells at some conditions, and a padded slot is
    # NaN: plot only the cells that were measured
    for i, c in enumerate(conc[1:]):
        live = np.isfinite(q_obs[i + 1])
        if live.any():
            ladder_ax.plot(
                np.full(int(live.sum()), displayed_cl(np.array([c]))[0]),
                q_obs[i + 1][live],
                "o",
                ms=5,
                color="C1",
                alpha=0.85,
            )
    ctrl_live = np.isfinite(q_obs[0])
    ladder_ax.plot(
        np.full(int(ctrl_live.sum()), displayed_cl(np.array([conc[0]]))[0]),
        q_obs[0][ctrl_live],
        "o",
        ms=5,
        color="C2",
        label="zero-Cl control",
    )
    ladder_ax.plot([], [], "o", color="C1", label="ladder wells")
    # zero has no place on a log axis: draw it at the shared display position
    # (0.5) so the controls sit on the curve, as every other chloride figure does
    style_ligand_axis(ladder_ax)
    ladder_ax.set_xlabel("chloride (mM)")
    ladder_ax.set_ylabel("unquenched fraction")
    ladder_ax.set_title(
        f"Kd {med_kd:.2f} mM, 94% [{np.quantile(kd, 0.03):.2f}, "
        f"{np.quantile(kd, 0.97):.2f}]"
    )
    ladder_ax.legend(fontsize=8)


def _well_column_order(wells: Sequence[str]) -> np.ndarray:
    """Order wells by plate column, keeping each column's replicates together.

    The EnSpire notes lay one temperature out as replicate rows of one nominal
    target series, so ``A04``/``B04``/``C04`` are three wells of the same
    solution. Sorting on the column number therefore groups the replicates of a
    level - and the zero-chloride controls, which sit in the first columns -
    instead of scattering them across the panel. Wells without a trailing
    number keep their listed order after the numbered ones.
    """

    def key(item: tuple[int, str]) -> tuple[int, int, str]:
        _index, label = item
        digits = "".join(ch for ch in label if ch.isdigit())
        return (0, int(digits), label) if digits else (1, 0, label)

    labels = [str(well) for well in wells]
    return np.asarray(
        [index for index, _label in sorted(enumerate(labels), key=key)], dtype=int
    )


def _draw_well_loading(  # ruff: ignore[too-many-arguments]
    ax: Axes,
    *,
    wells: Sequence[str],
    median: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    title: str,
    controls: np.ndarray | None = None,
    xlabel: str = "well, grouped by plate column",
) -> None:
    """Draw one loading estimate per well, in the order the caller gives.

    The wells are drawn *in the caller's order* and labelled in that same
    order. Sorting the tick labels while leaving the points where they were is
    how this panel came to claim "sorted by fitted factor" while showing plate
    order with permuted names: every label but the first was attached to another
    well's factor.

    ``controls`` marks the wells whose loading spread *is* ``sigma_protein``;
    they are drawn green and their spread is shaded.
    """
    med = np.asarray(median, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    if not (med.size == lo.size == hi.size):
        msg = f"loading arrays differ in length: {med.size}, {lo.size}, {hi.size}"
        raise ValueError(msg)
    xpos = np.arange(med.size)
    mask = (
        np.zeros(med.size, dtype=bool)
        if controls is None
        else np.asarray(controls, dtype=bool).ravel()
    )
    if mask.size != med.size:
        msg = f"controls has {mask.size} entries for {med.size} wells"
        raise ValueError(msg)
    colours = ["C2" if is_control else "C0" for is_control in mask]
    ax.errorbar(
        xpos,
        med,
        yerr=np.vstack([med - lo, hi - med]),
        fmt="o",
        ms=4,
        capsize=1.5,
        ls="none",
        ecolor="0.6",
    )
    ax.scatter(xpos, med, c=colours, s=22, zorder=3)
    ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
    if mask.any():
        ctrl = med[mask]
        ax.axhspan(
            ctrl.mean() * np.exp(-float(np.std(np.log(ctrl)))),
            ctrl.mean() * np.exp(float(np.std(np.log(ctrl)))),
            color="C2",
            alpha=0.10,
            lw=0,
            label=f"control spread ({ctrl.size} well{'' if ctrl.size == 1 else 's'})",
        )
        ax.legend(fontsize=7, frameon=False)
    if wells and len(wells) == med.size:
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(w) for w in wells], rotation=90, fontsize=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("relative protein factor")
    # one title, left: `set_title(..., loc="left")` after a centred title adds a
    # second artist instead of moving the first
    ax.set_title(title, loc="left", fontsize=9)


def _draw_quench_protein(
    protein_ax: Axes,
    *,
    protein: np.ndarray,
    sigma_protein: np.ndarray,
    q_obs: np.ndarray,
    wells: Sequence[str],
) -> None:
    """Draw the per-well relative protein factor, with the zero-chloride spread."""
    _n_conc, n_rep = q_obs.shape
    med_p = np.median(protein, axis=0)
    plo, phi = np.quantile(protein, [0.03, 0.97], axis=0)
    flat_med = med_p.ravel()
    # The controls are the *live* cells of the zero-chloride condition, not the
    # first n_rep slots: a ragged ladder has a hole in that row, and padding can
    # sit anywhere in it. `ctrl_mask` is the only definition that survives both.
    ctrl_mask = np.zeros(flat_med.size, dtype=bool)
    ctrl_mask[:n_rep] = np.isfinite(q_obs[0])
    sig = float(np.median(sigma_protein))
    _draw_well_loading(
        protein_ax,
        wells=list(wells)[: flat_med.size],
        median=flat_med,
        lower=plo.ravel(),
        upper=phi.ravel(),
        controls=ctrl_mask,
        title=(
            f"protein loading: sigma = {sig:.4f} "
            f"({100 * sig:.1f} % CV), 94% "
            f"[{np.quantile(sigma_protein, 0.03):.4f}, "
            f"{np.quantile(sigma_protein, 0.97):.4f}]"
        ),
        xlabel="well, in ladder order (0 mM first, controls green)",
    )


def _draw_quench_chloride(
    conc_ax: Axes,
    *,
    conc: ArrayF,
    x_true: np.ndarray,
    u_vol: ArrayF,
) -> None:
    """Draw how far each well's latent chloride moved from its nominal value."""
    n_rep = x_true.shape[-1]
    shift = (np.median(x_true, axis=0) - conc[:, None]).ravel()
    nominal = np.repeat(conc, n_rep)
    # the uncertainty is per condition, so draw it as a band, not one slab:
    # u_vol spans two orders of magnitude across a dilution ladder
    band_u = np.repeat(np.asarray(u_vol, dtype=float), n_rep)
    draw_x = np.maximum(nominal, conc[1] / 10)
    order = np.argsort(draw_x)
    conc_ax.fill_between(
        draw_x[order],
        -band_u[order],
        band_u[order],
        color="0.85",
        alpha=0.7,
        label="supplied u_vol",
    )
    conc_ax.axhline(0.0, color="0.5", lw=0.8)
    conc_ax.scatter(draw_x, shift, s=24, color="C3", zorder=3)
    floor = float(np.max(u_vol[1:])) if u_vol.size > 1 else float(np.max(u_vol))
    conc_ax.set_xscale("log")
    conc_ax.set_xlabel("nominal chloride (mM); the blank is drawn at the axis floor")
    conc_ax.set_ylabel("latent - nominal (mM)")
    conc_ax.set_title(
        f"chloride: max |shift| {np.max(np.abs(shift)):.2f} mM "
        f"against a {floor:.2f} mM uncertainty"
    )
    conc_ax.legend(fontsize=8)


def _draw_quench_residual(  # ruff: ignore[too-many-arguments] - one input per panel quantity
    resid_ax: Axes,
    *,
    conc: ArrayF,
    kd: np.ndarray,
    x_true: np.ndarray,
    q_obs: np.ndarray,
    background: np.ndarray | None,
    protein: np.ndarray,
    per_channel: np.ndarray | None,
    wells: Sequence[str],
) -> None:
    """Draw observed minus fitted unquenched fraction, naming the worst wells."""
    n_conc, n_rep = q_obs.shape
    # Compare like with like. `q_obs` is a ratio of raw amplitudes, so it still
    # carries the plate background: at saturation it tends to b/S0 rather than
    # zero - about 0.05 on this plate - and the whole curve sits above the
    # background-free model by an amount that grows as the signal falls. Taking
    # that difference would book a systematic offset as model error at every
    # well, every point positive and the rms meaningless.
    #
    # The model's own background is in the trace, so the fitted *amplitude* is
    # what to normalise: (q * A + b) / (A + b), the same construction the
    # observation is built from.
    kd_med = float(np.median(kd))
    x_med = np.median(x_true, axis=0)
    fitted_q = kd_med / (kd_med + x_med)
    # the model's amplitude is per channel and its background per channel; the
    # observation is a channel mean ratio, so the two are folded into one
    # scalar offset per well: b over the mean signal the well would have at
    # zero chloride
    if background is not None and np.size(background):
        bg_med = float(np.median(background))
        amp_med = float(np.median(protein))
        denom = amp_med + bg_med
        frac_bg = bg_med / (denom if abs(denom) > _TINY else 1.0)
    else:
        frac_bg = 0.0
    model_q = fitted_q * (1.0 - frac_bg) + frac_bg
    resid = q_obs - model_q
    for j, c in enumerate(conc[1:]):
        live = np.isfinite(resid[j + 1])
        if live.any():
            resid_ax.plot(
                np.full(int(live.sum()), displayed_cl(np.array([c]))[0]),
                resid[j + 1][live],
                "o",
                ms=5,
                color="C4",
            )
    resid_ax.plot(
        np.full(int(np.isfinite(resid[0]).sum()), displayed_cl(np.array([conc[0]]))[0]),
        np.asarray(resid[0])[np.isfinite(resid[0])],
        "o",
        ms=5,
        color="C2",
    )
    if per_channel is not None:
        # each channel against the same curve: where they separate, the single
        # mean ratio is what is off, not the model
        for k in range(per_channel.shape[0]):
            resid_ax.plot(
                displayed_cl(np.repeat(conc, n_rep)),
                (per_channel[k] - model_q).ravel(),
                "s",
                mfc="none",
                mec=f"C{k}",
                ms=3.5,
                mew=0.5,
                ls="none",
                alpha=0.7,
                label=f"channel {k}",
            )
    resid_ax.axhline(0.0, color="0.5", lw=0.8)
    resid_ax.axhspan(-0.02, 0.02, color="0.85", alpha=0.6)
    # label the wells that sit off the line, so a panel can be acted on: an
    # unlabelled point says a well is wrong but not which one
    flat_resid = resid.ravel()
    flat_conc = np.repeat(conc, n_rep)
    flat_wells = list(wells) if wells else [""] * n_conc * n_rep
    finite = np.isfinite(flat_resid)
    worst = np.argsort(-np.abs(np.where(finite, flat_resid, 0.0)))[:4]
    # replicate wells share a chloride value, so their labels would land on top
    # of each other: alternate the vertical offset by position within the group
    seen_at: dict[float, int] = {}
    for j in worst:
        if not finite[j] or not flat_wells[j]:
            continue
        level = float(flat_conc[j])
        rank = seen_at.get(level, 0)
        seen_at[level] = rank + 1
        resid_ax.annotate(
            flat_wells[j],
            (displayed_cl(np.array([level]))[0], flat_resid[j]),
            textcoords="offset points",
            xytext=(5, 4 + 9 * rank),
            fontsize=6.5,
            color="0.25",
        )
    style_ligand_axis(resid_ax)
    resid_ax.set_xlabel("chloride (mM)")
    resid_ax.set_ylabel("observed - fitted unquenched fraction")
    rms = float(np.sqrt(np.nanmean(resid**2)))
    resid_ax.set_title(f"residual: rms {rms:.4f}, worst wells labelled")
    if per_channel is not None:
        resid_ax.legend(fontsize=6, loc="upper right", ncol=2)


def plot_quench_panels(  # ruff: ignore[too-many-arguments]
    path: Path,
    *,
    title: str,
    conc: ArrayF,
    protein: np.ndarray,
    q_obs: np.ndarray,
    kd: np.ndarray,
    x_true: np.ndarray,
    sigma_protein: np.ndarray,
    u_vol: ArrayF,
    wells: Sequence[str] = (),
    background: np.ndarray | None = None,
    per_channel: np.ndarray | None = None,
) -> Path:
    """Draw what the chloride quenching fit found, and what it did not.

    Four panels answer the questions a single Kd does not:

    - the ladder: the observed unquenched fraction per well against chloride,
      over the posterior's curve with its 94 % band. Points off the curve are
      wells whose chloride or protein the model had to move.
    - protein loading: the posterior relative protein factor per well, with the
      zero-chloride controls highlighted. Their spread *is* ``sigma_protein``:
      three wells inform it, so it is reported with an interval, not as a
      number.
    - chloride: how far each well's latent concentration moved from nominal,
      against the volumetric uncertainty the caller supplied. A shift much
      larger than ``u_vol`` means the model is using the axis to absorb a
      misfit rather than to describe a real pipetting error.
    - residuals: the standardized residual of the two measured channels against
      chloride, so a systematic shape (a saturating top, a compressed bottom)
      shows up where the quench curve cannot hide it.

    Parameters
    ----------
    path : Path
        Where to write the figure.
    title : str
        Panel title, usually "<sample> at <temperature>".
    conc : ArrayF
        ``(n_conc,)`` nominal chloride, mM.
    protein : np.ndarray
        ``(n_draw, n_conc, n_rep)`` relative protein factor draws.
    q_obs : np.ndarray
        ``(n_conc, n_rep)`` observed unquenched fraction, per well.
    kd : np.ndarray
        ``(n_draw,)`` dissociation constant draws, mM.
    x_true : np.ndarray
        ``(n_draw, n_conc, n_rep)`` latent chloride draws.
    sigma_protein : np.ndarray
        ``(n_draw,)`` protein-spread draws.
    u_vol : ArrayF
        ``(n_conc,)`` volumetric SD the fit was given, mM.
    wells : Sequence[str]
        Well label per (condition, replicate) slot, so the residual panel can
        name the wells that sit off the line rather than only marking them.
    background : np.ndarray | None
        ``(n_draw,)`` channel background the fit inferred, so the residual can
        be taken against a model carrying the same offset the observations do.
        ``None`` treats the background as zero.
    per_channel : np.ndarray | None
        ``(n_channel, n_conc, n_rep)`` fraction from each channel on its own.
        Shown as a second residual panel: the channels have different
        backgrounds and amplitudes, so a mean ratio can sit off the curve for
        reasons no single ``q`` describes, and the per-channel view is what
        says whether the fit is wrong or the diagnostic is.

    Returns
    -------
    Path
        The path of the figure that was written.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), constrained_layout=True)
    ladder_ax, protein_ax, conc_ax, resid_ax = axes.ravel()
    _draw_quench_ladder(ladder_ax, conc=conc, kd=kd, q_obs=q_obs)
    _draw_quench_protein(
        protein_ax,
        protein=protein,
        sigma_protein=sigma_protein,
        q_obs=q_obs,
        wells=wells,
    )
    _draw_quench_chloride(conc_ax, conc=conc, x_true=x_true, u_vol=u_vol)
    _draw_quench_residual(
        resid_ax,
        conc=conc,
        kd=kd,
        x_true=x_true,
        q_obs=q_obs,
        background=background,
        protein=protein,
        per_channel=per_channel,
        wells=wells,
    )
    fig.suptitle(f"{title}: chloride quenching")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_quench_joint_residuals(  # ruff: ignore[too-many-arguments]
    path: Path,
    *,
    title: str,
    conc: ArrayF,
    temps: Sequence[str],
    protein: np.ndarray,
    sigma_protein: np.ndarray,
    x_true: np.ndarray,
    kd_t: np.ndarray,
    q_obs: np.ndarray,
    u_vol: ArrayF,
    wells: Sequence[str] = (),
    background: np.ndarray | None = None,
    per_channel: np.ndarray | None = None,
) -> Path:
    """Draw a joint chloride fit's residuals: shared panels once, then per temperature.

    The protein loading and the chloride axis are the same at every temperature
    (the wells are one aliquot set and the ladder was dispensed once), so they
    sit in one top row. Each temperature then gets its own row: the ladder over
    its Kd curve, and the residual of that temperature's reads. Drawing the
    shared panels once per temperature, as the single-temperature figure does,
    showed two identical panels and left the reader to infer that they were
    shared.

    Parameters
    ----------
    path : Path
        Where to write the figure.
    title : str
        Sample name.
    conc : ArrayF
        ``(n_conc,)`` nominal chloride, mM.
    temps : Sequence[str]
        Temperature label per row, in the order of ``kd_t`` and ``q_obs``.
    protein : np.ndarray
        ``(n_draw, n_conc, n_rep)`` relative protein factor, shared.
    sigma_protein : np.ndarray
        ``(n_draw,)`` protein-spread draws.
    x_true : np.ndarray
        ``(n_draw, n_conc, n_rep)`` latent chloride, shared.
    kd_t : np.ndarray
        ``(n_draw, n_temp)`` Kd draws, one column per temperature.
    q_obs : np.ndarray
        ``(n_temp, n_conc, n_rep)`` observed unquenched fraction.
    u_vol : ArrayF
        ``(n_conc,)`` volumetric SD the fit was given, mM.
    wells : Sequence[str]
        Well label per (condition, replicate) slot.
    background : np.ndarray | None
        Channel background draws, as in :func:`plot_quench_panels`.
    per_channel : np.ndarray | None
        ``(n_temp, n_channel, n_conc, n_rep)`` fraction from each channel.

    Returns
    -------
    Path
        The path of the figure that was written.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]

    n_temp = len(temps)
    fig = plt.figure(figsize=(12.0, 4.0 * (n_temp + 1)), constrained_layout=True)
    grid = fig.add_gridspec(n_temp + 1, 2)
    protein_ax = fig.add_subplot(grid[0, 0])
    conc_ax = fig.add_subplot(grid[0, 1])
    _draw_quench_protein(
        protein_ax,
        protein=protein,
        sigma_protein=sigma_protein,
        q_obs=q_obs[0],
        wells=wells,
    )
    _draw_quench_chloride(conc_ax, conc=conc, x_true=x_true, u_vol=u_vol)
    for k, temp in enumerate(temps):
        ladder_ax = fig.add_subplot(grid[k + 1, 0])
        resid_ax = fig.add_subplot(grid[k + 1, 1])
        kd = kd_t[:, k]
        _draw_quench_ladder(ladder_ax, conc=conc, kd=kd, q_obs=q_obs[k])
        ladder_ax.set_title(f"{temp} C: {ladder_ax.get_title()}")
        _draw_quench_residual(
            resid_ax,
            conc=conc,
            kd=kd,
            x_true=x_true,
            q_obs=q_obs[k],
            background=background,
            protein=protein,
            per_channel=None if per_channel is None else per_channel[k],
            wells=wells,
        )
        resid_ax.set_title(f"{temp} C: {resid_ax.get_title()}")
    fig.suptitle(
        f"{title}: chloride quenching; protein loading and chloride axis are "
        "shared by both temperatures"
    )
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_quench_summary(  # ruff: ignore[too-many-arguments]
    path: Path,
    *,
    title: str,
    conc: ArrayF,
    q_obs: np.ndarray,
    kd: np.ndarray,
    sigma_protein: np.ndarray,
    spectra: Mapping[str, tuple[Any, Any]] | None = None,
    wells: Sequence[str] = (),
    x_true: np.ndarray | None = None,
    per_channel: np.ndarray | None = None,
    diagnostics: Mapping[str, float] | None = None,
    pdf: PdfPages | None = None,
    row: int = 0,
    n_rows: int = 1,
) -> Path:
    """Draw one sample's quenching fit in the layout of the whole-spectrum figure.

    One row per (sample, temperature), left to right:

    * one panel per scan - every well's measured spectrum, coloured by plate
      row, so the windows the amplitudes were read from are visible;
    * **titration** - every well's observed unquenched fraction under the
      posterior-median curve and its 94 % band, coloured by plate row. Each
      well is drawn at its own latent chloride with that value's 94 %
      interval, and the note's recorded value is a tick at the same fraction
      joined by a hairline: the length of that hairline is the axis correction
      the posterior asked for - which is the per-condition chloride posterior,
      in the panel where it matters rather than in one of its own. When the fit
      used more than one channel, the fraction each channel gives alone is an
      open marker: where those separate, the well's shared fraction is not
      corroborated;
    * **Kd posterior** - histogram, median, 94 % interval and the sampler's
      diagnostics, exactly as the whole-spectrum figure's last panel.

    Protein loading is left to :func:`plot_quench_panels`, which reports it
    with the rest of the fit's diagnostics; it is not repeated here.

    Parameters
    ----------
    path : Path
        Where to write the figure.
    title : str
        Panel group title, usually "<sample> at <temperature>".
    conc : ArrayF
        ``(n_conc,)`` nominal chloride, mM.
    q_obs : np.ndarray
        ``(n_conc, n_rep)`` observed unquenched fraction from the shared
        channels, per well.
    kd : np.ndarray
        ``(n_draw,)`` dissociation constant draws, mM.
    sigma_protein : np.ndarray
        ``(n_draw,)`` protein-spread draws. Used for the panel title only.
    spectra : Mapping[str, tuple[Any, Any]] | None
        Scan name to ``(wavelength, values[n_lambda, n_well])``, already in the
        ladder's well order.
    wells : Sequence[str]
        Well label per replicate, for the row colouring and the legend.
    x_true : np.ndarray | None
        ``(n_draw, n_conc, n_rep)`` latent chloride, for the horizontal
        intervals and the axis-correction hairline.
    per_channel : np.ndarray | None
        ``(n_channel, n_conc, n_rep)`` fraction from each channel alone.
    diagnostics : Mapping[str, float] | None
        ``rhat``/``ess``-style numbers to print on the posterior panel.
    pdf : PdfPages | None
        An open writer to append to, so a note's samples share one file.
    row : int
        Which row of the figure this group occupies (temperatures stack).
    n_rows : int
        How many rows the figure has.

    Returns
    -------
    Path
        The path of the figure that was written.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]

    n_rep = q_obs.shape[1]
    scans = list(spectra) if spectra else []
    n_left = max(len(scans), 1)
    fig = plt.figure(
        figsize=(4.2 * (n_left + 2), 4.2 * n_rows), constrained_layout=True
    )
    gs = fig.add_gridspec(
        n_rows, n_left + 2, width_ratios=(*([1.0] * n_left), 1.35, 0.85)
    )
    axes = [fig.add_subplot(gs[row, k]) for k in range(n_left + 2)]
    spectrum_axes, ladder_ax, kd_ax = axes[:-2], axes[-2], axes[-1]

    for ax, name in zip(spectrum_axes, scans, strict=False):
        _draw_spectra(
            ax,
            {name: spectra[name]},  # type: ignore[index]
            conc,
            n_rep=n_rep,
            title="",
        )
    if not scans:
        spectrum_axes[0].axis("off")

    _draw_titration(
        ladder_ax,
        conc,
        q_obs,
        kd,
        x_true=x_true,
        per_channel=per_channel,
        wells=wells,
        title=f"{title}, chloride: {n_rep} replicates",
    )

    med_kd = float(np.median(kd))
    klo, khi = np.quantile(kd, [0.03, 0.97])
    kd_ax.hist(kd, bins=40, color="0.72")
    kd_ax.axvline(med_kd, color="k", lw=1)
    kd_ax.axvspan(klo, khi, color="orange", alpha=0.25)
    extra = ""
    if diagnostics:
        parts = [
            f"{name} {value:.3f}" if "rhat" in name else f"{name} {value:.0f}"
            for name, value in diagnostics.items()
        ]
        extra = "\n" + ", ".join(parts)
    sig = float(np.median(sigma_protein))
    kd_ax.set_title(
        f"Kd {med_kd:.3f} [{klo:.3f}, {khi:.3f}]{extra}\n"
        f"protein spread {sig:.4f} ({100 * sig:.1f} % CV)",
        fontsize=9,
    )
    kd_ax.set_xlabel("Kd (mM)")
    kd_ax.set_ylabel("draw count")

    if pdf is None:
        fig.savefig(path, bbox_inches="tight")
    else:
        pdf.savefig(fig, bbox_inches="tight")  # type: ignore[no-untyped-call]
    plt.close(fig)
    return path


def plot_vanthoff_quench(  # ruff: ignore[too-many-arguments, too-many-statements]
    path: Path,
    *,
    title: str,
    conc: ArrayF,
    temps: Sequence[str],
    q_obs: np.ndarray,
    kd_t: np.ndarray,
    enthalpy: np.ndarray,
    entropy: np.ndarray,
    a_draws: np.ndarray,
    b_draws: np.ndarray,
    sigma_protein: np.ndarray,
    spectra: Mapping[str, tuple[Any, Any]] | None = None,
    wells: Sequence[str] = (),
    x_true: np.ndarray | None = None,
    free_k: bool = False,
    screen_pass: bool | None = None,
    screen_message: str = "",
    pdf: PdfPages | None = None,
) -> Path:
    """Draw a joint van't Hoff quenching fit: one row per temperature, plus dH.

    The first columns are the scans, then one titration panel per temperature -
    the wells at their own latent chloride under the curve of *that*
    temperature's Kd, which is tied to the others by ``pKd(T) = A + B(1/T-m)``
    - then the shared thermodynamic pair.

    The van't Hoff panel is the point of the joint fit: each temperature's Kd
    appears once, at its own ``1/T``, with the posterior median line and the
    94 % band of the relation, so the reader sees directly whether the
    temperatures separate at all. Two neighbouring temperatures whose
    intervals overlap cannot measure an enthalpy, and the panel shows that
    rather than asserting it.

    Parameters
    ----------
    path : Path
        Where to write the figure.
    title : str
        Figure title, usually the sample name.
    conc : ArrayF
        ``(n_conc,)`` nominal chloride, mM.
    temps : Sequence[str]
        Temperature label per row.
    q_obs : np.ndarray
        ``(n_temp, n_conc, n_rep)`` observed unquenched fraction.
    kd_t : np.ndarray
        ``(n_draw, n_temp)`` Kd draws.
    enthalpy : np.ndarray
        ``(n_draw,)`` enthalpy draws, J/mol.
    entropy : np.ndarray
        ``(n_draw,)`` entropy draws, J/mol/K.
    a_draws : np.ndarray
        ``(n_draw,)`` intercept of ``pKd = A + B (1/T - m)``, log10 units.
    b_draws : np.ndarray
        ``(n_draw,)`` slope of that line.
    sigma_protein : np.ndarray
        ``(n_draw,)`` protein-spread draws.
    spectra : Mapping[str, tuple[Any, Any]] | None
        Scan name to ``(wavelength, values)``.
    wells : Sequence[str]
        Well label per replicate.
    x_true : np.ndarray | None
        ``(n_draw, n_conc, n_rep)`` latent chloride. The ladder was dispensed
        once, so one axis serves every temperature and this is not indexed by
        temperature.
    free_k : bool
        Show the linear relation as a derived summary rather than a constraint
        imposed on the per-temperature Kd posteriors.
    screen_pass : bool | None
        Whether the trace passed the interval policy's sampler screen; a failed
        interval is labeled on the figure, not just in the table.
    screen_message : str
        Diagnostic warning or screen failure to display beside the figure title.
    pdf : PdfPages | None
        An open writer to append to.

    Returns
    -------
    Path
        The path of the figure that was written.
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]

    n_temp = len(temps)
    n_rep = q_obs.shape[2]
    scans = list(spectra) if spectra else []
    n_left = max(len(scans), 1)
    fig = plt.figure(
        figsize=(4.2 * (n_left + 3), 4.2 * n_temp), constrained_layout=True
    )
    # scans and titrations occupy the temperature rows; the right side is three
    # readable summaries: the temperature relation, per-temperature Kd ridges,
    # and the joint enthalpy/entropy posterior.
    gs = fig.add_gridspec(n_temp, n_left + 2)

    for r in range(n_temp):
        if scans:
            for k, name in enumerate(scans):
                _draw_spectra(
                    fig.add_subplot(gs[r, k]),
                    {name: spectra[name]},  # type: ignore[index]
                    conc,
                    n_rep=n_rep,
                    title=f"{temps[r]} C",
                )
        else:
            fig.add_subplot(gs[r, 0]).axis("off")
        _draw_titration(
            fig.add_subplot(gs[r, n_left]),
            conc,
            q_obs[r],
            kd_t[:, r],
            x_true=x_true,
            per_channel=None,
            wells=wells,
            title=f"{temps[r]} C",
        )

    side_units = {
        "thermo": _side_panel_rows("thermo", n_temp),
        "k_posterior": _side_panel_rows("k_posterior", n_temp),
        "thermo_joint": _side_panel_rows("thermo_joint", n_temp),
    }
    side_span = min(n_temp, max(1, math.ceil(sum(side_units.values()) - 1e-9)))
    side = gs[0:side_span, -1].subgridspec(
        3,
        1,
        height_ratios=list(side_units.values()),
        hspace=0.45,
    )
    vh_ax = fig.add_subplot(side[0, 0])
    kelvin = np.array([float(t) + 273.15 for t in temps])
    inv = 1.0 / kelvin
    xs = inv * 1000.0
    meds = np.array([float(np.median(kd_t[:, k])) for k in range(n_temp)])
    qts = np.array([np.quantile(kd_t[:, k], [0.03, 0.97]) for k in range(n_temp)])
    # K, not log K: the panel is read against the Kd values the table reports
    # and the reference van't Hoff figure plots the same quantity
    vh_ax.errorbar(
        xs,
        meds,
        yerr=np.vstack([meds - qts[:, 0], qts[:, 1] - meds]),
        fmt="o",
        color="k",
        capsize=2,
        label="Kd per temperature",
    )
    m_inv = float(np.mean(inv))
    span = max(inv.max() - inv.min(), 1e-6)
    grid_ext = np.linspace(inv.min() - span, inv.max() + span, 100)
    fitted = 10.0 ** (a_draws[:, None] + b_draws[:, None] * (grid_ext[None, :] - m_inv))
    vh_ax.plot(
        grid_ext * 1000.0,
        np.median(fitted, axis=0),
        "--k" if free_k else "-k",
        lw=1.0,
        label="derived linear summary" if free_k else "van't Hoff relation",
    )
    for k, t in enumerate(temps):
        vh_ax.annotate(
            f"{t} C",
            (xs[k], meds[k]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
        )
    dh_kj = enthalpy / 1000.0
    vh_ax.set_xlabel("1000 / T  (1/K)")
    vh_ax.set_ylabel("Kd (mM)")
    # dH carries the title, as the whole-spectrum van't Hoff figure writes it:
    # the enthalpy is the panel's answer, not an annotation beside the line
    relation_title = "Free-K linear summary" if free_k else "Van't Hoff relation"
    vh_ax.set_title(
        f"{relation_title}\n\u0394H = {np.median(dh_kj):.1f} "
        f"[{np.quantile(dh_kj, 0.03):.1f}, {np.quantile(dh_kj, 0.97):.1f}] kJ/mol",
        fontsize=9,
    )
    # loading spread belongs to the shared panels, not to the relation pane: in
    # a half-height pane the inline text collided with the legend
    vh_ax.legend(fontsize=6, frameon=False, loc="lower right")
    kd_ax = fig.add_subplot(side[1, 0])
    _draw_temperature_k_posteriors(kd_ax, kd_t, temps, axis_label="Kd (mM)")
    thermo_ax = fig.add_subplot(side[2, 0])
    _draw_thermodynamic_posterior(thermo_ax, dh_kj, entropy)
    if n_temp >= _SQUARE_THERMO_TEMPS:
        vh_ax.set_box_aspect(1)
    thermo_ax.set_box_aspect(1)
    status = " — INTERVAL SCREEN FAILED" if screen_pass is False else ""
    # the loading spread belongs to the sample as a whole, so it goes in the
    # title rather than into a half-height pane where it collided with the legend
    fig.suptitle(
        f"{title}: joint chloride quenching over temperature{status}; "
        f"protein spread {np.median(sigma_protein):.3f}"
    )
    if screen_message:
        fig.text(
            0.99,
            0.995,
            screen_message.strip(" !"),
            ha="right",
            va="top",
            fontsize=7,
            color="#A51C30" if screen_pass is False else "#8A5A00",
        )
    if pdf is None:
        fig.savefig(path, bbox_inches="tight")
    else:
        pdf.savefig(fig, bbox_inches="tight")  # type: ignore[no-untyped-call]
    plt.close(fig)
    return path


# --- building blocks shared by the quench figures ---------------------------
#
# plot_quench_summary and plot_vanthoff_quench draw the same three things - the
# measured spectra, the titration with its per-well latent axis, and the Kd
# posterior - so they take them from here rather than each carrying a copy.
# The copies had already drifted once (a log axis in one and not the other).


def _draw_spectra(
    ax: object,
    spectra: Mapping[str, tuple[Any, Any]],
    conc: ArrayF,
    *,
    n_rep: int,
    title: str,
) -> None:
    """Draw every well's measured scan, coloured by chloride level."""
    colours = cl_colors(conc)
    for name, (lam, values) in spectra.items():
        lam_arr = np.asarray(lam, dtype=np.float64)
        vals = np.asarray(values, dtype=np.float64)
        for i in range(len(conc)):
            for r in range(n_rep):
                flat = i * n_rep + r
                if flat >= vals.shape[1]:
                    continue
                ax.plot(  # type: ignore[attr-defined]
                    lam_arr, vals[:, flat], color=colours[i], lw=0.65, alpha=0.8
                )
        for i in range(len(conc)):
            ax.plot([], [], color=colours[i], lw=1.2, label=f"{conc[i]:g}")  # type: ignore[attr-defined]
        ax.set_xlabel("wavelength (nm)")  # type: ignore[attr-defined]
        ax.set_ylabel("fluorescence (a.u.)")  # type: ignore[attr-defined]
        ax.set_title(f"{title}: {name}", fontsize=9)  # type: ignore[attr-defined]
        ax.legend(fontsize=6, ncol=2, loc="upper right")  # type: ignore[attr-defined]


def _draw_titration(  # ruff: ignore[too-many-arguments]
    ax: object,
    conc: ArrayF,
    q_obs: np.ndarray,
    kd: np.ndarray,
    *,
    x_true: np.ndarray | None,
    per_channel: np.ndarray | None,
    wells: Sequence[str],
    title: str,
    show_kd: bool = True,
) -> None:
    """Draw one temperature's wells against the posterior curve.

    Each well sits at its own latent chloride with that value's 94 % interval
    as a horizontal bar; the recorded value is a tick joined by a hairline, so
    the bar length is the axis correction the posterior asked for.
    """
    n_conc, n_rep = q_obs.shape
    colours = cl_colors(conc)
    # one label per *replicate*, not per condition: `wells` is the flattened
    # (condition, replicate) list, so the first n_rep entries are the plate rows
    row_letters = (
        [w[0] if w else "?" for w in wells[:n_rep]] if wells else ["?"] * n_rep
    )
    med_kd = float(np.median(kd))
    grid = ligand_grid(conc)
    lo, hi = np.quantile(
        kd[:, None] / (kd[:, None] + grid[None, :]), [0.03, 0.97], axis=0
    )
    ax.fill_between(grid, lo, hi, color="C3", alpha=0.16, lw=0)  # type: ignore[attr-defined]
    label = (
        f"Kd {med_kd:.2f} [{np.quantile(kd, 0.03):.2f}, {np.quantile(kd, 0.97):.2f}]"
        if show_kd
        else "posterior median, 94 % band"
    )
    ax.plot(grid, med_kd / (med_kd + grid), "-C3", lw=1.3, label=label)  # type: ignore[attr-defined]
    for i in range(n_conc):
        shown = displayed_cl(np.full(n_rep, conc[i]))
        # a padded cell has no measurement: drop it rather than drawing a point
        live = np.isfinite(q_obs[i])
        if not live.any():
            continue
        shown = shown[live]
        err = None
        if x_true is not None:
            xl, xh = np.quantile(x_true[:, i, :], [0.03, 0.97], axis=0)
            xl, xh = xl[live], xh[live]
            err = np.vstack([np.maximum(shown - xl, 0), np.maximum(xh - shown, 0)])
        ax.errorbar(  # type: ignore[attr-defined]
            shown,
            q_obs[i][live],
            xerr=err,
            fmt="o",
            ms=4.5,
            capsize=1.2,
            ecolor=colours[i],
            mfc=colours[i],
            mec="0.25",
            mew=0.4,
            zorder=3,
            label=f"row {row_letters[i]}"
            if i < n_rep and row_letters[i] != "?"
            else None,
        )
        ax.plot(shown, q_obs[i][live], "|", ms=9, color="0.25", mew=0.8)  # type: ignore[attr-defined]
    if per_channel is not None:
        for k in range(per_channel.shape[0]):
            ax.plot(  # type: ignore[attr-defined]
                displayed_cl(np.repeat(conc, n_rep)),
                per_channel[k].ravel(),
                "s",
                mfc="none",
                mec="0.45",
                ms=4,
                mew=0.5,
                ls="none",
                label=f"channel {k} only",
            )
    style_ligand_axis(ax)
    ax.set_xlabel("latent chloride (mM, 94 % interval)")  # type: ignore[attr-defined]
    ax.set_ylabel("unquenched fraction")  # type: ignore[attr-defined]
    ax.set_title(title, fontsize=9)  # type: ignore[attr-defined]
    ax.legend(fontsize=6.5, loc="best")  # type: ignore[attr-defined]


def _draw_k_histogram(
    ax: object,
    k: np.ndarray,
    *,
    label: str,
    diagnostics: Mapping[str, tuple[float, str]] | None = None,
) -> None:
    """Draw one parameter's posterior with its median, 94 % band and diagnostics.

    The single-parameter view the whole-spectrum and quench figures both use:
    where the posterior sits, how wide it is, and whether the sampler can be
    trusted to have drawn it.

    Parameters
    ----------
    ax : object
        Axes to draw into.
    k : np.ndarray
        Draws of the parameter.
    label : str
        Axis label, e.g. ``pKa`` or ``Kd``.
    diagnostics : Mapping[str, tuple[float, str]] | None
        ``(value, format spec)`` per label to print, e.g.
        ``{"R-hat": (1.019, ".3f"), "ESS": (257, ".0f")}``. Both the label and
        the precision are the caller's: the same statistic is spelled and
        rounded differently in a console line and a panel title, and the panel
        must not silently rename or re-round it.
    """
    lo, hi = (float(v) for v in np.quantile(k, [0.03, 0.97]))
    med = float(np.median(k))
    ax.hist(k, bins=35, color="0.72")  # type: ignore[attr-defined]
    ax.axvline(med, color="black", lw=1)  # type: ignore[attr-defined]
    ax.axvspan(lo, hi, color="orange", alpha=0.25)  # type: ignore[attr-defined]
    title = f"K {med:.3f} [{lo:.3f}, {hi:.3f}]"
    if diagnostics:
        parts = [
            f"{name} {value:{spec}}" for name, (value, spec) in diagnostics.items()
        ]
        title += "\n" + ", ".join(parts)
    ax.set_title(title, fontsize=9, loc="left")  # type: ignore[attr-defined]
    ax.set_xlabel(label)  # type: ignore[attr-defined]
    ax.set_ylabel("draw count")  # type: ignore[attr-defined]


def _ridge_density(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian kernel density of one posterior on a fixed grid.

    A histogram of a few hundred draws reads as a comb of discrete steps at
    figure size, which says more about the bin width than about the posterior.
    The density is therefore smoothed with a Gaussian whose width follows
    Silverman's rule, so a narrow posterior stays narrow and a wide one stays
    wide instead of acquiring the same visual width from a fixed kernel.

    Parameters
    ----------
    samples : np.ndarray
        ``(n_draw,)`` draws of the quantity, in plotting coordinates.
    grid : np.ndarray
        Monotone grid of at least two points on which to evaluate it.

    Returns
    -------
    np.ndarray
        Non-negative density on ``grid``, normalized to a peak of 1. Zero
        outside the sampled range, so the ridge closes at both ends instead of
        running to the panel edge.

    Raises
    ------
    ValueError
        With fewer than two finite draws or a degenerate grid.
    """
    from scipy.ndimage import gaussian_filter1d  # ruff: ignore[import-outside-top-level]

    values = np.asarray(samples, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    nodes = np.asarray(grid, dtype=np.float64).ravel()
    if values.size < _MIN_JOINT_DRAWS or nodes.size < 2:  # ruff: ignore[magic-value-comparison] - a line needs 2
        msg = (
            "a posterior ridge needs at least "
            f"{_MIN_JOINT_DRAWS} finite draws and two grid points, got "
            f"{values.size} and {nodes.size}"
        )
        raise ValueError(msg)
    step = float(nodes[1] - nodes[0])
    edges = np.concatenate([[nodes[0] - step / 2], nodes + step / 2])
    counts, _ = np.histogram(values, bins=edges)
    q25, q75 = np.quantile(values, [0.25, 0.75])
    spread = float(np.std(values))
    iqr = float(q75 - q25)
    # Silverman's rule, falling back to the SD when the interquartile range is
    # zero (a posterior narrower than the grid step would divide by zero)
    scale = min(spread, iqr / 1.34) if iqr > 0 else spread
    bandwidth = 0.9 * scale * values.size ** (-0.2) if scale > 0 else 3.0 * step
    smooth = gaussian_filter1d(
        counts.astype(np.float64),
        sigma=max(bandwidth / step, 1.0),
        mode="constant",
    )
    peak = float(np.max(smooth))
    return smooth / peak if peak > 0 else smooth


def _draw_temperature_k_posteriors(
    ax: object,
    draws: np.ndarray,
    temps: Sequence[str],
    *,
    axis_label: str,
) -> None:
    """Draw one upper-half posterior ridge per temperature, with median and HDI.

    Each lane is a half violin: the smoothed posterior rises *above* its
    temperature's baseline and nothing is drawn below it, so a stack of
    temperatures reads as a ridgeline plot rather than as a row of symmetric
    blobs. All lanes share one K axis and one draw density, so the widths are
    comparable; the dot is the median and the line at the baseline is the 94 %
    interval.
    """
    values = np.asarray(draws, dtype=np.float64)
    if values.ndim != _POSTERIOR_K_NDIM or values.shape[1] != len(temps):
        msg = f"draws must be (n_draw, n_temp), got {values.shape} for {len(temps)} temperatures"
        raise ValueError(msg)
    if not values.size or not np.isfinite(values).all():
        msg = "posterior K draws must be finite and non-empty"
        raise ValueError(msg)
    is_log = _k_scale(values.ravel()) == "log"
    coordinate = np.log10(values) if is_log else values
    lo_axis = float(np.min(coordinate))
    hi_axis = float(np.max(coordinate))
    span = max(hi_axis - lo_axis, 1e-9)
    grid = np.linspace(lo_axis - 0.08 * span, hi_axis + 0.08 * span, _RIDGE_GRID)
    grid_display = np.power(10.0, grid) if is_log else grid
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]
    for i, _temp in enumerate(temps):
        lane = len(temps) - i - 1
        color = colors[i % len(colors)]
        ridge = _ridge_density(coordinate[:, i], grid) * _RIDGE_HEIGHT
        # upper half only: the baseline is the temperature's own lane
        ax.fill_between(  # type: ignore[attr-defined]
            grid_display,
            lane,
            lane + ridge,
            color=color,
            alpha=0.38,
            lw=0,
        )
        # the baseline is grey so the coloured 94 % segment on top of it shows
        # its extent; in the lane's own colour the two lines merged
        ax.plot(  # type: ignore[attr-defined]
            [grid_display[0], grid_display[-1]],
            [lane, lane],
            color="0.72",
            lw=0.7,
            zorder=1,
        )
        lo, median, hi = np.quantile(values[:, i], [0.03, 0.5, 0.97])
        ax.plot([lo, hi], [lane, lane], color=color, lw=1.8, zorder=3)  # type: ignore[attr-defined]
        ax.scatter(  # type: ignore[attr-defined]
            [median],
            [lane],
            color=color,
            edgecolor="white",
            linewidth=0.6,
            s=22,
            zorder=4,
        )
    if is_log:
        from matplotlib.ticker import FuncFormatter  # ruff: ignore[import-outside-top-level]

        ax.set_xscale("log")  # type: ignore[attr-defined]
        ax.xaxis.set_major_formatter(FuncFormatter(_plain_log_label))  # type: ignore[attr-defined]
    ax.set_yticks(np.arange(len(temps)))  # type: ignore[attr-defined]
    ax.set_yticklabels([f"{temp} °C" for temp in reversed(temps)])  # type: ignore[attr-defined]
    # room above the top lane for its ridge, and a little below the bottom one
    ax.set_ylim(-0.1, len(temps) - 1 + _RIDGE_HEIGHT + 0.18)  # type: ignore[attr-defined]
    ax.set_xlabel(axis_label)  # type: ignore[attr-defined]
    # the key sits in the title: inside a short panel it landed on the lowest
    # temperature's baseline
    ax.set_title(  # type: ignore[attr-defined]
        "Per-temperature posterior (dot median, line 94%)", fontsize=8
    )


def _draw_thermodynamic_posterior(
    ax: object,
    enthalpy_kj: np.ndarray,
    entropy: np.ndarray,
) -> None:
    """Draw the joint dH-dS posterior as a binned density, not separate marginals.

    dH and dS are strongly correlated because both are derived from the same
    van't Hoff coefficients. A hexagonal density plot is rank-tolerant (unlike a
    Gaussian KDE when the cloud is nearly one-dimensional) and shows that
    covariance without smoothing it into a misleading two-dimensional blob.
    """
    dh = np.asarray(enthalpy_kj, dtype=np.float64).ravel()
    ds = np.asarray(entropy, dtype=np.float64).ravel()
    live = np.isfinite(dh) & np.isfinite(ds)
    dh, ds = dh[live], ds[live]
    if dh.size < _MIN_JOINT_DRAWS:
        msg = (
            f"joint thermodynamic posterior needs at least {_MIN_JOINT_DRAWS} draws, "
            f"got {dh.size}"
        )
        raise ValueError(msg)
    corr = float(np.corrcoef(dh, ds)[0, 1])
    ax.hexbin(  # type: ignore[attr-defined]
        dh,
        ds,
        gridsize=32,
        mincnt=1,
        bins="log",
        cmap="Blues",
        linewidths=0.0,
    )
    dh_q = np.quantile(dh, [0.03, 0.5, 0.97])
    ds_q = np.quantile(ds, [0.03, 0.5, 0.97])
    # Dotted marginal bounds and the median cross describe projections of the
    # joint cloud; they are not a rectangular joint credible region.
    for value in (dh_q[0], dh_q[2]):
        ax.axvline(value, color="#4C78A8", alpha=0.55, lw=0.7, ls=":")  # type: ignore[attr-defined]
    for value in (ds_q[0], ds_q[2]):
        ax.axhline(value, color="#F58518", alpha=0.55, lw=0.7, ls=":")  # type: ignore[attr-defined]
    ax.scatter([dh_q[1]], [ds_q[1]], marker="x", color="black", s=28, zorder=4)  # type: ignore[attr-defined]
    ax.set_xlabel("ΔH (kJ/mol)")  # type: ignore[attr-defined]
    ax.set_ylabel("ΔS (J/mol/K)")  # type: ignore[attr-defined]
    # the 94 % bounds are the dotted lines; the numbers live in the K table, and
    # printing them here made the text collide with the axis in a small pane
    ax.set_title(f"dH-dS posterior (r = {corr:+.2f})", fontsize=8)  # type: ignore[attr-defined]


def plot_posterior_residuals(  # ruff: ignore[too-many-arguments]
    path: Path,
    *,
    title: str,
    spectra: Mapping[str, tuple[Any, Any]],
    wells: Sequence[str],
    trace: object,
    is_ph: bool,
) -> Path:
    """Draw the residual a posterior leaves, per scan, against chloride or pH.

    One panel per scan: the standardized residual of every well's measured
    spectrum against the posterior-median model, with the median per condition
    overlaid so a systematic shape - a compressed top, a well the model cannot
    reach - is visible where the fit's single number cannot show it.

    Parameters
    ----------
    path : Path
        Where to write the figure.
    title : str
        Figure title, usually "<sample> at <temperature>".
    spectra : Mapping[str, tuple[Any, Any]]
        Scan name to ``(wavelength, values[n_lambda, n_well])``.
    wells : Sequence[str]
        Well label per column of every scan.
    trace : object
        The posterior; ``x_true``, the ``E{state}_`` spectra and ``amplitude``
        are read from it.
    is_ph : bool
        pH titration (else a ligand one).


    Returns
    -------
    Path
        The path of the figure that was written.

    Notes
    -----
    The residual is taken against the posterior *median* of every parameter,
    which is what the fit's other figures show: it answers "how far is this
    well from the line", not "what is the spread of the posterior predictive".
    """
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]

    post = trace.posterior  # type: ignore[attr-defined]
    scans = [name for name in spectra if f"E0_{name}" in post]
    if not scans:
        scans = list(spectra)
    n = max(len(scans), 1)
    fig, axes = plt.subplots(
        1, n, figsize=(4.6 * n, 3.8), squeeze=False, constrained_layout=True
    )
    x_med = np.median(np.asarray(post["x_true"].values).reshape(-1, len(wells)), axis=0)
    amp = np.median(
        np.asarray(post["amplitude"].values).reshape(-1, len(wells)), axis=0
    )
    k_draws = np.asarray(post["K"].values).reshape(-1)
    k_med = float(np.median(k_draws))
    for ax, name in zip(axes[0], scans, strict=False):
        lam, values = spectra[name]
        y = np.asarray(values, dtype=np.float64)
        e0 = np.median(
            np.asarray(post[f"E0_{name}"].values).reshape(-1, len(lam)), axis=0
        )
        e1 = np.median(
            np.asarray(post[f"E1_{name}"].values).reshape(-1, len(lam)), axis=0
        )
        frac = (
            1.0 / (1.0 + 10.0 ** (x_med - k_med)) if is_ph else x_med / (k_med + x_med)
        )
        shape = (1 - frac)[:, None] * e0[None, :] + frac[:, None] * e1[None, :]
        model = amp[:, None] * shape  # (n_wells, n_lam)
        resid = y.T - model
        rms = float(np.sqrt(np.mean(resid**2))) or 1.0
        z = resid / rms
        for i in range(len(wells)):
            ax.plot(np.asarray(lam), z[i], lw=0.5, alpha=0.35)
        ax.plot(np.asarray(lam), np.median(z, axis=0), "-k", lw=1.2)
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.axhspan(-3.0, 3.0, color="0.85", alpha=0.5)
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("standardized residual")
        ax.set_title(f"{name}: rms {rms:.4g}", fontsize=9)
    fig.suptitle(f"{title}: posterior-median residuals")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
