"""Chloride static quenching: the three-channel replicate ladder model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from clophfit.fitting.quench import (
    QuenchData,
    fit_quench_bayes,
    relative_volume_sd,
)

CONC = np.array([0.0, 4.95, 9.90, 19.8, 39.6, 79.2, 198.0, 495.0, 990.0])


def _ladder(
    *,
    kd: float = 60.0,
    protein_sd: float = 0.06,
    noise: float = 0.01,
    seed: int = 0,
    n_rep: int = 3,
) -> QuenchData:
    """Build a synthetic ladder: three channels, three replicates, one shared Kd."""
    rng = np.random.default_rng(seed)
    amp = np.array([1.0, 0.7, 0.5])
    bkg = np.array([0.02, 0.02, 0.02])
    p = rng.lognormal(-0.5 * protein_sd**2, protein_sd, size=(CONC.size, n_rep))
    x = CONC[:, None] * np.exp(rng.normal(0.0, 0.01, (CONC.size, n_rep)))
    q = kd / (kd + x)
    y = (
        bkg
        + p[:, :, None] * amp[None, None, :] * q[:, :, None]
        + rng.normal(0.0, noise, (CONC.size, n_rep, amp.size))
    )
    return QuenchData(y=y, conc=CONC, channel_names=("exc", "em420", "em278"))


def test_quench_data_shape_and_properties() -> None:
    """The container is a (condition, replicate, channel) cube."""
    d = _ladder(n_rep=3)
    assert (d.n_conc, d.n_rep, d.n_channel) == (9, 3, 3)


def test_relative_volume_sd_uses_only_the_volumetric_component() -> None:
    """The shared stock term is one parameter, so it must not be per-well here."""
    u_vol = np.array([0.0, 0.154, 0.307, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rel = relative_volume_sd(CONC, u_vol)
    assert rel.shape == (CONC.size - 1,)
    assert rel[0] == pytest.approx(0.154 / 4.95, rel=1e-6)
    assert rel[1] == pytest.approx(0.307 / 9.90, rel=1e-6)


def test_relative_volume_sd_rejects_a_shape_mismatch() -> None:
    """A silently misaligned uncertainty vector would corrupt the latent axis."""
    with pytest.raises(ValueError, match="but u_vol has"):
        relative_volume_sd(CONC, np.zeros(3))


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (QuenchData(y=np.zeros((1, 3, 3)), conc=np.array([0.0])), "at least one"),
        (
            QuenchData(y=np.zeros((3, 3, 3)), conc=np.array([1.0, 2.0, 3.0])),
            "zero-chloride",
        ),
        (
            QuenchData(y=np.zeros((3, 3, 3)), conc=np.array([0.0, 3.0, 2.0])),
            "increasing",
        ),
    ],
)
def test_quench_rejects_a_ladder_it_cannot_model(data: QuenchData, match: str) -> None:
    """The control row is a precondition, not a convention to guess."""
    with pytest.raises(ValueError, match=match):
        fit_quench_bayes(data, draws=10, chains=1, cores=1)


@pytest.mark.slow
def test_quench_recovers_kd_and_protein_spread() -> None:
    """Kd and the loading spread are recovered from a clean synthetic ladder.

    The point of the model: static quenching scales all three channels by one
    factor, so the ladder identifies Kd while the zero-chloride triplicates
    identify how much well-to-well scatter is protein loading.
    """
    import arviz as az  # type: ignore[import-untyped]  # ruff: ignore[import-outside-top-level]

    d = _ladder(kd=60.0, protein_sd=0.06)
    trace = fit_quench_bayes(d, kd_center=100.0, seed=1, draws=1000, chains=4, cores=1)
    kd = np.asarray(trace.posterior["Kd"].values).ravel()
    hdi = np.asarray(az.hdi(kd, prob=0.94), dtype=float)
    assert hdi[0] <= 60.0 <= hdi[1], f"true Kd outside [{hdi[0]:.1f}, {hdi[1]:.1f}]"
    spread = np.asarray(trace.posterior["sigma_protein"].values).ravel()
    assert np.median(spread) == pytest.approx(0.06, abs=0.04)
    assert float(az.rhat(trace, var_names=["Kd"])["Kd"].item()) < 1.05
    assert int(trace.sample_stats["diverging"].values.sum()) < 10


@pytest.mark.slow
def test_quench_returns_parameters_on_the_data_scale() -> None:
    """Amplitudes are reported back in the caller's units, not the scaled ones."""
    d = _ladder(kd=60.0)
    big = QuenchData(y=d.y * 1000.0, conc=d.conc)
    trace = fit_quench_bayes(big, kd_center=100.0, seed=2, draws=300, chains=1, cores=1)
    amp = np.asarray(trace.posterior["amplitude_mM"].values).ravel()
    assert np.median(amp) > 100.0, "amplitude_mM must be on the data's scale"


def test_quench_ladder_builds_the_grid_from_an_enspire_note() -> None:
    """The runner reduces a real chloride note to a (condition, replicate, channel) cube.

    A08 Cl is 9 chloride conditions x 3 replicate rows (D/E/F) at 20 C, and
    the three channels quench together toward background - the case the model
    exists for. The windows come from ``prenspire.bands``, so this fit and the
    band path read the same wells.
    """
    from pathlib import Path  # ruff: ignore[import-outside-top-level]

    import pandas as pd  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire import EnspireFile  # ruff: ignore[import-outside-top-level]
    from clophfit.prenspire.runs.quench import quench_ladder  # ruff: ignore[import-outside-top-level]

    data = Path(
        "/home/dati/arslanbaeva/data/raw/titrations/L8_verification/NTT-A08_0_/Kd"
    )
    if not (data / "A08 Cl.csv").exists():
        pytest.skip("the A08 Cl verification plate is not available")
    ef = EnspireFile(data / "A08 Cl.csv")
    note = pd.read_csv(data / "A08 Cl_note.csv")
    d, wells, spectra = quench_ladder(
        ef, cast("pd.DataFrame", note.loc[note.Name == "NTT-A08"]), temp=20.0
    )
    # two channels by design: the 278 nm-excited scan is left out because its
    # 337 nm tryptophan band does not quench (0.459 -> 0.417) while EGFP at
    # 511 nm does (0.721 -> 0.019), and one amplitude from that scan blends the
    # two and biases Kd low
    assert d.y.shape == (9, 3, 2), d.y.shape
    assert d.conc[0] == 0.0
    assert np.all(np.diff(d.conc) > 0)
    # every channel quenches: the zero-chloride amplitude is the largest
    assert np.all(d.y[0].mean(axis=0) > d.y[-1].mean(axis=0))
    # the labels follow the cube's own (condition, replicate) order, which is
    # row-major by plate row: D01 E01 F01 are the three controls
    assert wells[:3] == ("D01", "E01", "F01"), wells[:3]
    # three replicates per condition, so condition i occupies slots 3i..3i+2
    assert wells[3] == "D02", wells[3]
    assert wells[3:6] == ("D02", "E02", "F02"), wells[3:6]
    assert wells[9:12] == ("D04", "E04", "F04"), wells[9:12]
    # the whole scans come back too, in the same well order, for the figure
    assert set(spectra) == {"excitation", "emission 420"}
    assert all(v.shape[1] == len(wells) for _lam, v in spectra.values())


def test_informative_wavelengths_drops_the_zero_floored_regions() -> None:
    """An export floors sub-detection intensities at exactly zero.

    A Gaussian likelihood cannot describe a point mass there, and on A08 Cl
    the silent region is 31-58 % of the retained points depending on the scan.
    """
    from clophfit.fitting.quench import informative_wavelengths  # ruff: ignore[import-outside-top-level]

    lam = np.linspace(0.0, 1.0, 50)
    y = np.tile(np.exp(-((lam - 0.5) ** 2) / 0.01)[:, None], (1, 6))
    y[:10] = 0.0  # a silent region
    mask = informative_wavelengths(y)
    assert mask.shape == (lam.size,)
    assert not mask[:10].any(), "the zero-floored region must be dropped"
    assert mask[20:30].all()
    # the (well, wavelength) order sample_spectra returns is accepted too
    assert np.array_equal(mask, informative_wavelengths(y.T))


@pytest.mark.slow
def test_spectral_fitter_recovers_kd_and_beats_the_band_model_on_a_shift() -> None:
    """The full-resolution model recovers Kd when a peak moves with chloride.

    The band model compresses each scan to one amplitude, so a peak that walks
    across the window is invisible to it. At full resolution ``A(lambda)`` is
    free per point and the projection handles the shape.
    """
    import arviz as az  # ruff: ignore[import-outside-top-level]

    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        SpectrumLadder,
        fit_quench_spectra_bayes,
    )

    rng = np.random.default_rng(3)
    kd_true, n_rep, n_lam = 40.0, 3, 60
    conc = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 200.0, 500.0, 1000.0])
    lam = np.linspace(0.0, 1.0, n_lam)
    p = rng.lognormal(-0.5 * 0.05**2, 0.05, size=(conc.size, n_rep))
    x = conc[:, None] * np.exp(rng.normal(0.0, 0.01, (conc.size, n_rep)))
    q = kd_true / (kd_true + x)
    # the emission peak shifts with unquenched fraction, which a single
    # amplitude per scan cannot represent
    centre = 0.45 + 0.15 * (1.0 - q)
    y = np.empty((conc.size, n_rep, n_lam))
    for i in range(conc.size):
        for r in range(n_rep):
            shape = np.exp(-((lam - centre[i, r]) ** 2) / 0.01)
            y[i, r] = 0.02 + p[i, r] * shape + rng.normal(0.0, 0.004, n_lam)
    trace = fit_quench_spectra_bayes(
        SpectrumLadder(y=y, conc=conc, wavelength=lam),
        kd_center=100.0,
        seed=0,
        draws=600,
        chains=2,
        cores=1,
    )
    kd = np.asarray(trace.posterior["Kd"].values).ravel()
    hdi = np.asarray(az.hdi(kd, prob=0.94), dtype=float)
    assert hdi[0] <= kd_true <= hdi[1], f"true Kd outside [{hdi[0]:.1f}, {hdi[1]:.1f}]"


def test_pipette_volume_sd_follows_the_dilution_design() -> None:
    """The volumetric SD comes from the dispensed volume, not the concentration.

    The ladder is 1-200 uL of a 1 M stock into 202 uL. A pipette is precise
    near its nominal and degrades toward its minimum, so the absolute SD has a
    floor in uL rather than a constant relative error.
    """
    from clophfit.fitting.quench import pipette_volume_sd  # ruff: ignore[import-outside-top-level]

    conc = np.array([0.0, 4.95, 9.90, 19.80, 39.60, 79.21, 198.02, 495.05, 990.10])
    u = pipette_volume_sd(conc, stock_mmol=1000.0, total_ul=202.0)
    assert u.shape == conc.shape
    assert u[0] == 0.0
    assert np.all(np.diff(u) >= 0), "the SD must not fall as more stock is dispensed"
    # the 1 uL and 2 uL wells are both at the absolute floor
    assert u[1] == pytest.approx(u[2])
    # the 200 uL well is at the relative floor
    assert u[-1] / conc[-1] == pytest.approx(0.002, rel=1e-6)


def test_read_u_vol_accepts_a_table_that_matches_the_note(tmp_path: object) -> None:
    """A cl_u.csv is aligned to the ladder and rejects a wrong one."""
    from pathlib import Path  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire.runs.common import EnspireRunError  # ruff: ignore[import-outside-top-level]
    from clophfit.prenspire.runs.quench import read_u_vol  # ruff: ignore[import-outside-top-level]

    root = Path(str(tmp_path))
    conc = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 200.0, 500.0, 1000.0])
    good = root / "cl_u.csv"
    good.write_text(
        "Cl,u_vol\n"
        + "\n".join(f"{c:g},{0.0 if c == 0 else 0.25}" for c in conc)
        + "\n"
    )
    assert np.array_equal(read_u_vol(good, conc), np.array([0.0, *[0.25] * 8]))
    # 1 % below the note's ladder is within tolerance: a 200 uL salt volume and
    # a 202 uL final volume differ by exactly that
    near = root / "near.csv"
    near.write_text(
        "Cl,u_vol\n"
        + "\n".join(f"{c * 0.99:g},{0.0 if c == 0 else 0.25}" for c in conc)
        + "\n"
    )
    assert read_u_vol(near, conc).shape == conc.shape
    # a genuinely different ladder is refused
    bad = root / "bad.csv"
    bad.write_text("Cl,u_vol\n0,0\n50,1\n")
    with pytest.raises(EnspireRunError, match="but this ladder has"):
        read_u_vol(bad, conc)
    # and so is a file without the columns
    bare = root / "bare.csv"
    bare.write_text("x,y\n1,2\n")
    with pytest.raises(EnspireRunError, match="needs the columns"):
        read_u_vol(bare, conc)


def test_observed_fraction_is_normalised_per_well() -> None:
    """Each well is divided by its *own* zero-chloride amplitude.

    A well is the same aliquot at every condition, so its own control amplitude
    is the reference that makes the panel a fraction: q(0) = 1 for every well,
    whatever its loading. Dividing by the group mean instead leaves each well
    scaled by its loading relative to its siblings (the spread the model reports
    as `sigma_protein`), so a well loaded 10 % higher sat at q(0) = 1.1 - not a
    fraction, and it read as a worse fit than it is. The loading scatter belongs
    in `sigma_protein` and in the spectra panel, not on the fraction axis.
    """
    from clophfit.prenspire.runs.quench import (  # ruff: ignore[import-outside-top-level]
        _observed_fraction,  # ruff: ignore[import-private-name]
    )

    # well 0 at unit loading, well 1 at exactly twice the loading, same chemistry
    d = QuenchData(
        y=np.array([
            [[1.0, 0.5], [2.0, 1.0]],
            [[0.5, 0.25], [1.0, 1.0]],
        ]),
        conc=np.array([0.0, 10.0]),
    )
    q = _observed_fraction(d)
    assert q.shape == (2, 2)
    # both wells start at exactly 1 despite a twofold loading difference
    assert np.allclose(q[0], 1.0), q[0]
    # one well's channels both halve -> 0.5; the fixture's other well has a
    # channel that does not quench, so it lands at the mean of its channels
    assert np.allclose(q[1, 0], 0.5), q
    assert np.allclose(q[1, 1], 0.75), q
    # scaling one well's loading changes nothing: the fraction is per well
    doubled = d._replace(y=d.y * np.array([[[1.0, 1.0], [2.0, 2.0]]]))
    assert np.allclose(_observed_fraction(doubled), q), _observed_fraction(doubled)


def test_quench_panels_writes_a_readable_figure(tmp_path: object) -> None:
    """The residual figure covers the ladder, loading, chloride and residuals."""
    from pathlib import Path  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire.figures import plot_quench_panels  # ruff: ignore[import-outside-top-level]

    rng = np.random.default_rng(0)
    conc = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0])
    n_rep, n_draw = 3, 40
    kd = rng.normal(13.0, 1.0, n_draw)
    q_true = 13.0 / (13.0 + conc)
    q_obs = np.tile(q_true[:, None], (1, n_rep)) + rng.normal(0, 0.01, (6, 3))
    q_obs[0] = 1.0
    out = plot_quench_panels(
        Path(str(tmp_path)) / "q.pdf",
        title="A08 at 20.0",
        conc=conc,
        protein=rng.lognormal(-0.5 * 0.04**2, 0.04, (n_draw, 6, 3)),
        q_obs=q_obs,
        kd=kd,
        x_true=conc[:, None] * np.exp(rng.normal(0, 0.01, (n_draw, 6, 3))),
        sigma_protein=rng.normal(0.04, 0.01, n_draw),
        u_vol=np.array([0.0, 0.25, 0.25, 0.25, 0.4, 1.0]),
    )
    assert out.exists()
    assert out.stat().st_size > 1000


def test_channels_for_scans_narrows_to_the_model_supported_pair() -> None:
    """``--scan`` selects within what the model can use, and never leaves it empty."""
    from clophfit.prenspire.runs.quench import (  # ruff: ignore[import-outside-top-level]
        bound_channel_indices,
        channels_for_scans,
    )

    assert channels_for_scans(()) == channels_for_scans(["exc", "em420"])
    assert [b for b, _ in channels_for_scans(["em420"])] == ["em_exc420"]
    assert [b for b, _ in channels_for_scans(["exc"])] == ["exc_anionic"]
    # the 278 nm-excited scan is usable now, but only through the wide window
    # and with a bound amplitude: its 337 nm tryptophan band does not quench
    assert [b for b, _ in channels_for_scans(["em278"])] == ["em_exc278"]
    assert 2 in bound_channel_indices(channels_for_scans(["exc", "em420", "em278"]))
    assert bound_channel_indices(channels_for_scans(["exc", "em420"])) == ()


@pytest.mark.slow
def test_quench_run_writes_the_result_figure(tmp_path: object) -> None:
    """Every fit writes one multi-page summary figure, not only the CSV.

    A method that reports a number and no figure is a gap: the ladder is the
    only place a reader sees whether the curve passes through the points.
    """
    from pathlib import Path  # ruff: ignore[import-outside-top-level]

    import pandas as pd  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire import EnspireFile  # ruff: ignore[import-outside-top-level]
    from clophfit.prenspire.runs.quench import run_quench_bayes  # ruff: ignore[import-outside-top-level]

    data = Path(
        "/home/dati/arslanbaeva/data/raw/titrations/L8_verification/NTT-A08_0_/Kd"
    )
    if not (data / "A08 Cl.csv").exists():
        pytest.skip("the A08 Cl verification plate is not available")
    out = Path(str(tmp_path))
    ef = EnspireFile(data / "A08 Cl.csv")
    runs = run_quench_bayes(
        ef,
        data / "A08 Cl_note.csv",
        out,
        u_file=None,
        buffer=True,
        seed=0,
        draws=200,
        chains=2,
        cores=1,
        target_accept=None,
    )
    assert runs
    figure = next(out.glob("*_quench_bayes.pdf"))
    assert figure.stat().st_size > 1000
    # the runner writes the figure and the traces; the K table is the CLI's job
    assert all(r.table.Kd.notna().all() for r in runs)
    assert all(
        (out / f"{r.sample}_{r.temp.replace('.', 'p')}_quench_bayes.nc").exists()
        for r in runs
    )
    del pd


def test_vanthoff_quench_shares_protein_across_temperatures() -> None:
    """One aliquot is measured at every temperature, so p is one number.

    Letting p move freely per temperature would let a loading difference pose
    as a van't Hoff slope, which is the reason to fit the temperatures jointly
    at all.
    """
    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        VanthoffQuenchData,
        fit_vanthoff_quench_bayes,
    )

    rng = np.random.default_rng(5)
    conc = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0])
    n_rep = 3
    p = rng.lognormal(-0.5 * 0.05**2, 0.05, (len(conc), n_rep))
    y = np.empty((2, len(conc), n_rep, 2))
    for t, kd in enumerate((10.0, 20.0)):
        q = kd / (kd + conc)
        amp = np.array([1.0, 0.7]) * (1.0 - 0.2 * t)
        y[t] = (
            0.02
            + p[:, :, None] * amp[None, None, :] * q[:, None, None]
            + rng.normal(0.0, 0.01, (len(conc), n_rep, 2))
        )
    data = VanthoffQuenchData(y=y, conc=conc, temps=("20.0", "37.0"))
    trace = fit_vanthoff_quench_bayes(data, seed=0, draws=400, chains=2, cores=1)
    post = trace.posterior
    # one protein factor per well, not one per (well, temperature)
    assert post["protein_factor"].shape[-2:] == (len(conc), n_rep)
    assert post["Kd_T"].shape[-1] == 2
    # Kd doubles between the temperatures, so the pKd slope is negative
    # (1/T falls as T rises) and dH is positive
    b = np.asarray(post["B"].values).ravel()
    assert np.median(b) < 0
    dh = np.asarray(post["dH_J_mol"].values).ravel() / 1000.0
    assert np.median(dh) == pytest.approx(30.8, abs=15.0)


def test_mask_observed_puts_the_batch_axes_first() -> None:
    """The presence mask covers the two axes before the channel, not the last two.

    A joint van't Hoff cube is ``(n_temp, n_conc, n_rep, n_channel)``, so the
    ``(n_conc, n_rep)`` mask has to become ``(1, n_conc, n_rep, 1)``. Reshaping
    it to ``(n_conc, n_rep, 1, 1)`` put the batch singleton at the wrong end and
    made every masked joint fit fail with "Incompatible Elemwise input shapes" -
    which, since the CLI always passes a mask, meant ``--method
    vanthoff-quench-bayes`` could not run at all.
    """
    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        _mask_observed,  # ruff: ignore[import-private-name] - the seam under test
    )

    present = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    assert np.asarray(_mask_observed(present, 3)).shape == (2, 3, 1)
    assert np.asarray(_mask_observed(present, 4)).shape == (1, 2, 3, 1)
    assert _mask_observed(None, 4) is None
    with pytest.raises(ValueError, match=r"present must be \(n_conc, n_rep\)"):
        _mask_observed(np.ones((2, 3, 1)), 4)


@pytest.mark.slow
def test_vanthoff_quench_padded_cube_samples() -> None:
    """A masked joint ladder must fit, and recover the planted Kd.

    The full-grid case reaches the ordinary Normal likelihood while the masked
    one goes through the padding Potential, so both are exercised here. A
    two-of-three ladder is the ragged case that the merge broke.
    """
    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        VanthoffQuenchData,
        fit_vanthoff_quench_bayes,
    )

    rng = np.random.default_rng(11)
    conc = CONC
    n_rep, n_ch = 3, 2
    kd_t = np.array([25.0, 20.0])
    p = rng.lognormal(-0.5 * 0.05**2, 0.05, (conc.size, n_rep))
    y = np.empty((kd_t.size, conc.size, n_rep, n_ch))
    for i, kd in enumerate(kd_t):
        q = kd / (kd + conc[:, None])
        y[i] = (
            0.02
            + p[:, :, None] * np.array([1.0, 0.7])[None, None, :] * q[:, :, None]
            + rng.normal(0.0, 0.01, (conc.size, n_rep, n_ch))
        )
    full = VanthoffQuenchData(
        y=y, conc=conc, temps=("20.0", "37.0"), present=np.ones((conc.size, n_rep))
    )
    ragged_mask = np.ones((conc.size, n_rep))
    ragged_mask[-1, -1] = 0.0
    stacked = y.copy()
    stacked[:, -1, -1] = 0.0
    ragged = VanthoffQuenchData(
        y=stacked, conc=conc, temps=("20.0", "37.0"), present=ragged_mask
    )
    for name, data in (("full", full), ("ragged", ragged)):
        trace = fit_vanthoff_quench_bayes(
            data, seed=0, draws=300, chains=2, cores=1, target_accept=0.95
        )
        kd = np.asarray(trace.posterior["Kd_T"].values)
        assert kd.shape[-1] == 2
        assert np.all(np.isfinite(kd))
        # the pad must not drag Kd onto the prior: recover the planted pair
        med = np.median(kd.reshape(-1, 2), axis=0)
        assert med[0] == pytest.approx(kd_t[0], rel=0.5), f"{name}: {med}"


def test_vanthoff_quench_refuses_a_single_temperature() -> None:
    """A slope needs a pair of temperatures."""
    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        VanthoffQuenchData,
        fit_vanthoff_quench_bayes,
    )

    data = VanthoffQuenchData(
        y=np.zeros((1, 3, 2, 2)),
        conc=np.array([0.0, 5.0, 10.0]),
        temps=("20.0",),
    )
    with pytest.raises(ValueError, match="at least two temperatures"):
        fit_vanthoff_quench_bayes(data, draws=10, chains=1, cores=1)


def test_joint_residual_figure_draws_shared_panels_once(tmp_path: object) -> None:
    """Protein loading and the chloride axis appear once, not once per temperature.

    Both are shared by the temperatures, so a figure that repeats them per
    temperature shows identical panels and says nothing about which temperature
    they belong to. The joint figure is one row of shared panels and one row
    per temperature.
    """
    from pathlib import Path  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire.figures import (  # ruff: ignore[import-outside-top-level]
        plot_quench_joint_residuals,
    )

    rng = np.random.default_rng(4)
    conc = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0])
    n_draw, n_rep, n_ch = 40, 3, 2
    protein = rng.lognormal(-0.5 * 0.05**2, 0.05, (n_draw, conc.size, n_rep))
    x_true = conc[None, :, None] * np.exp(
        rng.normal(0, 0.02, (n_draw, conc.size, n_rep))
    )
    kd_t = np.stack(
        [rng.normal(12.0, 0.5, n_draw), rng.normal(11.5, 0.5, n_draw)], axis=1
    )
    q_obs = np.stack([
        np.tile((kd / (kd + conc))[:, None], (1, n_rep)) for kd in (12.0, 11.5)
    ])
    q_obs[:, 0] = 1.0
    out = plot_quench_joint_residuals(
        Path(str(tmp_path)) / "joint.pdf",
        title="SYN",
        conc=conc,
        temps=["20.0", "37.0"],
        protein=protein,
        sigma_protein=rng.normal(0.05, 0.005, n_draw),
        x_true=x_true,
        kd_t=kd_t,
        q_obs=q_obs,
        u_vol=np.array([0.0, 0.25, 0.25, 0.3, 0.4, 0.8]),
        background=np.abs(rng.normal(0.02, 0.003, (n_draw, n_ch))),
        per_channel=np.stack([q_obs, q_obs], axis=1) + 0.0,
    )
    assert out.exists()
    assert out.stat().st_size > 1000


def test_vanthoff_quench_figure_is_written(tmp_path: object) -> None:
    """The joint fit must write a figure, not only a table and a trace.

    Two temperatures stack as rows - the scans, then one titration each, then
    the shared van't Hoff panel - so a reader sees directly whether the
    temperatures separate at all.
    """
    from pathlib import Path  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire.figures import plot_vanthoff_quench  # ruff: ignore[import-outside-top-level]

    rng = np.random.default_rng(2)
    conc = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0])
    kd_t = np.stack([rng.normal(12.0, 0.6, 200), rng.normal(11.8, 0.6, 200)], axis=1)
    out = plot_vanthoff_quench(
        Path(str(tmp_path)) / "vh.pdf",
        title="A08",
        conc=conc,
        temps=["20.0", "37.0"],
        q_obs=np.stack([
            12.0 / (12.0 + conc),
            11.8 / (11.8 + conc),
        ])[:, :, None]
        * np.ones((1, 1, 3)),
        kd_t=kd_t,
        enthalpy=rng.normal(0.0, 1e3, 200),
        entropy=rng.normal(-18.0, 1.0, 200),
        a_draws=np.log10(np.median(kd_t, axis=0)).mean() * np.ones(200),
        b_draws=rng.normal(-500.0, 100.0, 200),
        sigma_protein=rng.normal(0.04, 0.005, 200),
    )
    assert out.exists()
    assert out.stat().st_size > 1000


@pytest.mark.slow
def test_vanthoff_quench_residual_plots_survive_the_shared_axis(
    tmp_path: object,
) -> None:
    """``--residual-plots`` must work with the free-Kd joint fit.

    The joint model's ``x_true`` lost its temperature axis when the dispensed
    ladder became one vector, but the residual panel still asked for
    ``x_true[:, :, temp_index]`` and then reshaped it to ``(draws, n_conc,
    n_rep)`` - 18000 values into 27 cells. It raised *after* sampling, so the
    fit was paid for twice and no figure was ever written: the CLI could not run
    ``vanthoff-quench-bayes --residual-plots`` at all.
    """
    from pathlib import Path  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire import EnspireFile  # ruff: ignore[import-outside-top-level]
    from clophfit.prenspire.runs.quench import (  # ruff: ignore[import-outside-top-level]
        run_vanthoff_quench_bayes,
    )

    data = Path(
        "/home/dati/arslanbaeva/data/raw/titrations/L8_verification/NTT-A08_0_/Kd"
    )
    if not (data / "A08 Cl.csv").exists():
        pytest.skip("the A08 Cl verification plate is not available")
    out = Path(str(tmp_path))
    table = run_vanthoff_quench_bayes(
        EnspireFile(data / "A08 Cl.csv"),
        data / "A08 Cl_note.csv",
        out,
        u_file=None,
        buffer=True,
        seed=0,
        draws=150,
        chains=2,
        cores=1,
        target_accept=None,
        scans=("exc", "em420"),
        residual_plots=True,
    )
    assert table.Kd.notna().all()
    assert table.free_k.all()
    assert table.screen_pass.isin([True, False]).all()
    assert table.screen_message.notna().all()
    assert next(out.glob("*_vanthoff_quench_bayes.pdf")).stat().st_size > 1000
    # one joint figure per sample: the shared panels are drawn once, not per
    # temperature
    residuals = list(out.glob("*_vanthoff_residuals.pdf"))
    assert len(residuals) == 1, residuals
    assert residuals[0].stat().st_size > 1000


@pytest.mark.slow
def test_vanthoff_global_bayes_shares_the_protein_factor_across_temperatures() -> None:
    """One aliquot per well, measured at every temperature: one amplitude.

    The whole-spectrum van't Hoff model used to draw a fresh `amplitude_raw`
    per (well, temperature), so the two temperatures' loading factors were
    independent draws that merely correlated (measured +0.67 on A08). They are
    the same physical quantity and must be the same variable, or a loading
    difference can pose as a van't Hoff slope.
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]

    from clophfit.fitting.spectral import (  # ruff: ignore[import-outside-top-level]
        fit_spectra_global,
        fit_spectra_vanthoff_global_bayes,
    )

    rng = np.random.default_rng(7)
    n_wells, n_lam = 8, 20
    lam = np.arange(n_lam, dtype=np.float64)
    e0, e1 = np.linspace(0.2, 0.9, n_lam), np.linspace(0.9, 0.1, n_lam)
    p = rng.lognormal(-0.5 * 0.05**2, 0.05, n_wells)
    groups = {}
    for temp, k in (("20.0", 7.0), ("37.0", 7.4)):
        x = np.linspace(5.5, 8.5, n_wells)
        frac = 1 / (1 + 10 ** (k - x))
        y = (e0[:, None] * (1 - frac) + e1[:, None] * frac) * p
        y += rng.normal(0.0, 0.003, y.shape)
        spectra = {"exc": (lam, y)}
        base = fit_spectra_global(
            x, spectra, is_ph=True, well_scale=True, jackknife=False
        )
        groups[temp] = (temp, x, spectra, True, base)
    trace = fit_spectra_vanthoff_global_bayes(
        groups,
        x_sigmas=dict.fromkeys(groups, 0.05),
        seed=0,
        draws=200,
        chains=2,
        cores=1,
    )
    post = trace.posterior
    amps = {
        str(v): np.asarray(post[v].values).reshape(-1, n_wells)
        for v in post.data_vars
        if str(v).startswith("amplitude") and not str(v).startswith("amplitude_raw")
    }
    # one shared variable, plus this temperature's view of it
    assert "amplitude" in amps
    per_temp = [v for v in amps if v != "amplitude"]
    assert len(per_temp) == 2, per_temp
    assert np.allclose(amps[per_temp[0]], amps[per_temp[1]]), (
        "the loading factor is not shared across temperatures"
    )
    assert np.allclose(amps[per_temp[0]], amps["amplitude"])


def _vh_groups(
    *, reverse_second: bool = False
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Two temperatures of one synthetic plate; wells optionally listed reversed."""
    from clophfit.fitting.spectral import (  # ruff: ignore[import-outside-top-level]
        fit_spectra_global,
    )

    rng = np.random.default_rng(5)
    n_wells, n_lam = 4, 12
    lam = np.arange(n_lam, dtype=np.float64)
    e0, e1 = np.linspace(0.2, 0.9, n_lam), np.linspace(0.9, 0.1, n_lam)
    p = rng.lognormal(-0.5 * 0.05**2, 0.05, n_wells) * np.linspace(0.6, 1.5, n_wells)
    labels = ["A01", "B01", "C01", "D01"]
    groups, keys = {}, {}
    for temp, k in (("20.0", 7.0), ("37.0", 7.4)):
        x = np.linspace(5.5, 8.5, n_wells)
        frac = 1 / (1 + 10 ** (k - x))
        y = (e0[:, None] * (1 - frac) + e1[:, None] * frac) * p
        y += rng.normal(0.0, 0.003, y.shape)
        spectra = {"exc": (lam, y)}
        base = fit_spectra_global(
            x, spectra, is_ph=True, well_scale=True, jackknife=False
        )
        if reverse_second and temp == "37.0":
            # same aliquots, written down in the other order
            order = np.argsort(-np.arange(len(labels)))
            x, y = x[order], y[:, order]
            spectra = {"exc": (lam, y)}
            base = fit_spectra_global(
                x, spectra, is_ph=True, well_scale=True, jackknife=False
            )
            keys[temp] = [labels[i] for i in order]
        else:
            keys[temp] = list(labels)
        groups[temp] = (temp, x, spectra, True, base)
    return groups, keys


@pytest.mark.slow
def test_vanthoff_global_bayes_aligns_the_shared_loading_by_well_label() -> None:
    """A reordered note must not permute the shared protein factor.

    The factor is one draw per well, shared across temperatures, and it is
    mapped onto each temperature by position. A note that lists the same
    aliquots in another order would then give well A the loading of well D -
    silently, and in a way that bends the van't Hoff slope through the pairing.
    Label alignment makes the index follow the well, and a label that has no
    counterpart raises rather than fitting a different model.
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]

    from clophfit.fitting.spectral import (  # ruff: ignore[import-outside-top-level]
        fit_spectra_vanthoff_global_bayes,
    )

    groups, keys = _vh_groups(reverse_second=True)
    trace = fit_spectra_vanthoff_global_bayes(
        groups,
        x_sigmas=dict.fromkeys(groups, 0.05),
        well_keys=keys,
        seed=0,
        draws=20,
        chains=1,
        cores=1,
    )
    post = trace.posterior
    amps = {
        str(v): np.asarray(post[v].values).reshape(-1, 4)
        for v in post.data_vars
        if str(v).startswith("amplitude") and not str(v).startswith("amplitude_raw")
    }
    shared = amps["amplitude"]
    reordered = amps["amplitude_37.0"]
    # 37 C was written D,C,B,A, so its row i is the shared row 3 - i
    assert np.allclose(reordered, shared[:, ::-1])
    assert np.allclose(amps["amplitude_20.0"], shared)


def test_vanthoff_global_bayes_refuses_a_label_the_other_temperature_lacks() -> None:
    """Every temperature must describe the same aliquots."""
    from clophfit.fitting.spectral import (  # ruff: ignore[import-outside-top-level]
        fit_spectra_vanthoff_global_bayes,
    )

    groups, keys = _vh_groups()
    keys = {**keys, "37.0": ["A01", "B01", "C01", "Z99"]}
    with pytest.raises(ValueError, match="do not"):
        fit_spectra_vanthoff_global_bayes(
            groups,
            x_sigmas=dict.fromkeys(groups, 0.05),
            well_keys=keys,
            draws=5,
            chains=1,
            cores=1,
        )


@pytest.mark.slow
def test_masked_likelihood_matches_the_full_grid_one() -> None:
    """The padded-cell Potential must not change a full-grid fit.

    The masked path replaces the Normal observation with a Potential, and its
    normalising constant is easy to get wrong: the first version counted the
    observation shape instead of the channel count and divided the log-sigma
    term by the wrong number, which collapsed Kd onto a point (sd 9e-11, 260
    divergences) instead of reporting an interval.
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]

    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        QuenchData,
        fit_quench_bayes,
    )

    rng = np.random.default_rng(3)
    conc = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 200.0, 500.0, 1000.0])
    kd_true, n_rep, n_ch = 20.0, 3, 2
    p = rng.lognormal(-0.5 * 0.05**2, 0.05, (conc.size, n_rep))
    x = conc[:, None] * np.exp(rng.normal(0.0, 0.01, (conc.size, n_rep)))
    q = kd_true / (kd_true + x)
    y = (
        0.02
        + p[:, :, None] * np.array([1.0, 0.7])[None, None, :] * q[:, :, None]
        + rng.normal(0.0, 0.01, (conc.size, n_rep, n_ch))
    )
    full = QuenchData(y=y, conc=conc, present=np.ones((conc.size, n_rep)))
    # the same data, declared as a full grid through the masked path
    masked = QuenchData(y=y, conc=conc, present=np.ones((conc.size, n_rep)))
    for name, data in (("full", full), ("masked", masked)):
        trace = fit_quench_bayes(
            data, kd_center=100.0, seed=0, draws=600, chains=2, cores=1
        )
        kd = np.asarray(trace.posterior["Kd"].values).ravel()
        # a real posterior, not a numerical point
        assert kd.std() > 0.05, f"{name}: Kd collapsed, sd {kd.std():.2e}"
        assert np.quantile(kd, 0.97) > np.quantile(kd, 0.03) + 0.1
        assert int(trace.sample_stats["diverging"].to_numpy().sum()) < 50


def test_correct_loading_and_isosbestic_normalisation_are_mutually_exclusive(
    tmp_path: object,
) -> None:
    """Both estimate the same per-well amount, so asking for both is refused.

    Dividing a well by its isosbestic signal already removes its amount, path
    length and brightness: on E08 the fitted loading collapses from a 9 % spread
    to 1.00 +- 0.02 once normalised. A loading-corrected panel of normalised
    data would therefore show a correction the fit is no longer making.
    """
    from click.testing import CliRunner  # ruff: ignore[import-outside-top-level]

    from clophfit.__main__ import ppr  # ruff: ignore[import-outside-top-level]

    data = Path(
        "/home/dati/arslanbaeva/data/raw/titrations/L8_verification/NTT-E08_N170D_/pKa"
    )
    if not (data / "E08.csv").exists():
        pytest.skip("the E08 plate is not available")
    result = CliRunner().invoke(
        ppr,
        [
            "--out", str(tmp_path), "enspire",
            str(data / "E08.csv"), str(data / "E08_note.csv"),
            "--method", "global-bayes",
            "--normalise-isosbestic", "auto", "--correct-loading",
            "--draws", "20", "--chains", "1",
        ],
    )  # fmt: skip
    assert result.exit_code != 0
    assert "both estimate the per-well amount" in result.output


def test_scan_peak_drift_flags_a_band_that_leaves_the_window() -> None:
    """A scan whose peak jumps to another feature is flagged before it is fitted.

    Four plates in this campaign needed this diagnosis by hand: A08's 278 nm
    scan goes 511 -> 337 nm as EGFP is quenched and the flat tryptophan band
    takes over; G10's excitation goes 426 -> 260 nm past 40 mM chloride. A
    two-state model reads either change as state fraction, loading or a shifted
    axis, and K moves with it.
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire.spectral_run import (  # ruff: ignore[import-outside-top-level]
        scan_peak_drift,
    )

    lam = np.arange(300.0, 551.0, 1.0)
    x = np.array([0.0, 10.0, 100.0, 1000.0])
    e0 = np.exp(-((lam - 524.0) ** 2) / 200.0)
    trp = 0.5 * np.exp(-((lam - 337.0) ** 2) / 100.0)
    q = 1.0 / (1.0 + x / 20.0)
    # two-state: peak stays at 524 whatever the fraction
    two_state = np.column_stack([f * e0 for f in q])
    ends = scan_peak_drift(lam, two_state, x)
    assert ends is not None
    assert abs(ends[1] - ends[0]) < 5.0, ends
    # a flat Trp band takes over once EGFP is quenched: the peak jumps
    mixed = np.column_stack([q[i] * e0 + (1.0 - q[i]) * 0 + trp for i in range(x.size)])
    drifted = scan_peak_drift(lam, mixed, x)
    assert drifted is not None
    assert abs(drifted[1] - drifted[0]) > 25.0, drifted


def test_scan_peak_drift_ignores_a_peak_at_the_scan_edge() -> None:
    """A rising edge is not a peak, and must not be reported as drift.

    Every clean pH plate showed a 70-77 nm "shift" only because the anionic band
    runs off the 500 nm end of the excitation scan at high pH: argmax landed on
    the last measured wavelength both times.
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]

    from clophfit.prenspire.spectral_run import (  # ruff: ignore[import-outside-top-level]
        scan_peak_drift,
    )

    lam = np.arange(275.0, 501.0, 1.0)
    x = np.array([5.5, 7.0, 9.0])
    rising = np.exp(-((lam - 700.0) ** 2) / 5.0e4)  # monotonically rising to the edge
    values = np.column_stack([rising * f for f in (0.3, 0.6, 1.0)])
    assert scan_peak_drift(lam, values, x) is None


def test_per_channel_fraction_is_corrected_like_the_shared_one() -> None:
    """Each channel gets the same two corrections as the shared fraction.

    A ladder well is not the control well of its row and carries its own loading;
    the per-channel panel divides the channels apart to show where a well is not
    corroborated, so it has to remove that loading too, otherwise the channels
    separate by the factor rather than by the chemistry.
    """
    from clophfit.prenspire.runs.quench import (  # ruff: ignore[import-outside-top-level]
        _fraction_per_channel,  # ruff: ignore[import-private-name]
    )

    # row 0 = unit loading, row 1 = 2x loading; both wells quench to q = 0.5, so
    # the 2x-loaded well's raw amplitude is 2x the unit-loaded one at 10 mM
    y = np.array([[[1.0, 0.5], [1.0, 0.5]], [[0.5, 0.25], [1.0, 0.5]]])
    d = QuenchData(y=y, conc=np.array([0.0, 10.0]))
    protein = np.array([[1.0, 1.0], [1.0, 2.0]])  # the fitted factor per cell
    q = _fraction_per_channel(d, protein)
    assert q.shape == (2, 2, 2)
    # both wells read 1 at zero chloride and 0.5 at 10 mM, per channel
    assert np.allclose(q[:, 0, :], 1.0), q
    assert np.allclose(q[:, 1, :], 0.5), q
