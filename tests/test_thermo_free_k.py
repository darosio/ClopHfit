"""Shared loading, one dispensed chloride axis, one free Kd per temperature.

The joint quench fit said what the two temperatures shared with a van't Hoff
line and drew a separate latent chloride ladder per temperature. Both are wrong
for this assay: the wells are the same aliquots read at each temperature, and
the ladder was dispensed once. What the plate shares is the protein loading and
the axis; what it does not share is the Kd, which is the quantity being
measured. These tests pin that, the derived dH and the refusal of a model with
no slope.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from clophfit.fitting.thermo import (
    R_GAS,
    vanthoff_linearity,
    vanthoff_thermo,
    vanthoff_weights,
)

LN10_R = math.log(10.0) * R_GAS
CONC = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0])


def _two_points(
    k1: float, k2: float, t1: float = 20.0, t2: float = 37.0, *, is_ph: bool = True
) -> float:
    """Return the two-point dH of a constant pair, in J/mol, to check the draws."""
    u1, u2 = 1.0 / (t1 + 273.15), 1.0 / (t2 + 273.15)
    sign = 1.0 if is_ph else -1.0
    return sign * LN10_R * (k2 - k1) / (u2 - u1)


def test_vanthoff_thermo_uses_the_axis_sign() -> None:
    """A pKa pair and a Kd pair with the same shape carry opposite signs.

    The fitted object differs between the axes: a pKa is already a logarithm,
    and the tabulated enthalpy of the two families is defined with opposite
    sign conventions. Using the chloride form on a pKa pair returns -46 kJ/mol
    where the truth is +46, which is the mistake this module exists to make
    impossible.
    """
    temps = np.array([20.0, 37.0])
    inv = 1.0 / (temps + 273.15)
    centred = inv - inv.mean()
    # pKa falls by 0.45 as the temperature rises
    k_ph = np.array([[7.70, 7.25]])
    _slope, _intercept, dh_ph, ds_ph = vanthoff_thermo(
        k_ph, centred=centred, mean_coordinate=float(inv.mean()), is_ph=True
    )
    assert float(dh_ph[0]) == pytest.approx(_two_points(7.70, 7.25), rel=1e-12)
    assert float(dh_ph[0]) > 0.0
    assert float(ds_ph[0]) != 0.0
    # the same numbers read as log10 Kd carry the chloride sign
    _s, _i, dh_cl, _ds = vanthoff_thermo(
        k_ph, centred=centred, mean_coordinate=float(inv.mean()), is_ph=False
    )
    assert float(dh_cl[0]) == pytest.approx(-float(dh_ph[0]), rel=1e-12)


def test_vanthoff_thermo_scale_is_the_coordinate_unit() -> None:
    """A coordinate in 1000/T needs scale=1000, or dH is a thousand times off."""
    temps = np.array([20.0, 37.0])
    inv = 1.0 / (temps + 273.15)
    k = np.array([[7.70, 7.25]])
    plain = vanthoff_thermo(
        k, centred=inv - inv.mean(), mean_coordinate=float(inv.mean()), is_ph=True
    )
    per_kilo = vanthoff_thermo(
        k,
        centred=1000.0 * (inv - inv.mean()),
        mean_coordinate=float(1000.0 * inv.mean()),
        is_ph=True,
        scale=1000.0,
    )
    assert float(per_kilo[2][0]) == pytest.approx(float(plain[2][0]), rel=1e-12)
    assert float(per_kilo[3][0]) == pytest.approx(float(plain[3][0]), rel=1e-12)


def test_vanthoff_thermo_needs_two_temperatures() -> None:
    """One temperature defines no slope, and the failure is explicit."""
    with pytest.raises(ValueError, match="at least two temperatures"):
        vanthoff_weights(np.array([0.0]), mean_coordinate=0.0)
    with pytest.raises(ValueError, match="at least two temperatures"):
        vanthoff_thermo(
            np.array([7.4]), centred=np.array([0.0]), mean_coordinate=0.0, is_ph=True
        )


def test_vanthoff_thermo_matches_a_least_squares_line() -> None:
    """With three points on a line the derived pair is that line's pair."""
    inv = 1.0 / (np.array([15.0, 25.0, 37.0]) + 273.15)
    centred = inv - inv.mean()
    slope_true = 2400.0  # pKa per unit 1/T
    intercept_true = 0.60
    k = (intercept_true + slope_true * inv)[None, :]
    slope, intercept, dh, ds = vanthoff_thermo(
        k, centred=centred, mean_coordinate=float(inv.mean()), is_ph=True
    )
    assert float(slope[0]) == pytest.approx(slope_true, rel=1e-9)
    assert float(intercept[0]) == pytest.approx(intercept_true, rel=1e-9)
    assert float(dh[0]) == pytest.approx(LN10_R * slope_true, rel=1e-9)
    assert float(ds[0]) == pytest.approx(-LN10_R * intercept_true, rel=1e-9)


def test_vanthoff_linearity_accepts_a_line_and_rejects_a_curve() -> None:
    """Test whether pKa against 1/T actually lies on a line.

    At two temperatures a line through the pKa is the same two-parameter model
    as the pair of free values, so the relation can only be *assumed*. From four
    temperatures on it leaves n - 2 degrees of freedom, and this test is what
    turns "we assumed linear" into "it holds" or "it does not".
    """
    temps = np.array([15.0, 20.0, 25.0, 30.0, 35.0, 40.0])
    inv = 1.0 / (temps + 273.15)
    pka = 6.90 + 2400.0 * (inv - inv.mean())
    sd = np.full(temps.size, 0.008)
    on_line = vanthoff_linearity(pka, sd, temps, is_ph=True)
    assert on_line.dof == 4
    assert on_line.chi2 == pytest.approx(0.0, abs=1e-18)
    assert on_line.p == pytest.approx(1.0, abs=1e-9)
    # ln10 R 2400 J/mol, the same number the draw-based algebra gives
    assert on_line.dh_j_mol == pytest.approx(LN10_R * 2400.0, rel=1e-9)
    # one temperature 5 sd off the line: a coherent residual, as a third species
    # or a drifting pH axis would produce
    bent = pka.copy()
    bent[2] += 5.0 * sd[2]
    curved = vanthoff_linearity(bent, sd, temps, is_ph=True)
    # the line absorbs part of one point's offset, so chi2 is 25 * (1 - leverage)
    assert curved.chi2 > 15.0
    assert curved.p < 0.01
    assert curved.dof == 4


def test_vanthoff_linearity_weights_by_the_stated_uncertainty() -> None:
    """A point with a wide interval must not drag the slope."""
    temps = np.array([15.0, 25.0, 35.0, 40.0])
    1.0 / (temps + 273.15)
    pka = np.full(temps.size, 6.9)
    tight = np.full(temps.size, 0.005)
    loose = tight.copy()
    loose[2] = 0.5
    offset = pka.copy()
    offset[2] += 0.3  # 0.6 sd if it were tight, 0.0006 if loose
    a = vanthoff_linearity(offset, tight, temps, is_ph=True)
    b = vanthoff_linearity(offset, loose, temps, is_ph=True)
    # the offset no longer drags the slope, and it no longer counts as a residual
    assert abs(b.dh_j_mol) < abs(a.dh_j_mol)
    assert b.chi2 < 1.0
    assert a.chi2 > 100.0
    # and with one of four points discarded the slope is less well pinned
    assert b.dh_sd_j_mol > a.dh_sd_j_mol


def test_vanthoff_linearity_needs_four_temperatures_for_a_test() -> None:
    """Two points define a line, so there is nothing left to test."""
    with pytest.raises(ValueError, match="at least three temperatures"):
        vanthoff_linearity(
            np.array([7.0, 7.2]),
            np.array([0.01, 0.01]),
            np.array([20.0, 37.0]),
            is_ph=True,
        )


def test_vanthoff_linearity_rejects_a_bad_uncertainty() -> None:
    """A zero SD is an infinite weight, which is never meant."""
    with pytest.raises(ValueError, match="positive, finite"):
        vanthoff_linearity(
            np.array([7.0, 7.1, 7.2]),
            np.array([0.01, 0.0, 0.01]),
            np.array([20.0, 30.0, 37.0]),
            is_ph=True,
        )


def _quench_cube(
    kd_t: np.ndarray, conc: np.ndarray, *, seed: int = 11, noise: float = 0.008
) -> np.ndarray:
    """Two channels, three replicates, one loading per well across temperatures."""
    rng = np.random.default_rng(seed)
    n_rep, n_ch = 3, 2
    p = rng.lognormal(-0.5 * 0.05**2, 0.05, (conc.size, n_rep))
    y = np.empty((kd_t.size, conc.size, n_rep, n_ch))
    for i, kd in enumerate(kd_t):
        q = kd / (kd + conc[:, None])
        amp = np.array([1.0, 0.7]) * (1.0 - 0.15 * i)
        y[i] = (
            0.02
            + p[:, :, None] * amp[None, None, :] * q[:, :, None]
            + rng.normal(0.0, noise, (conc.size, n_rep, n_ch))
        )
    return y


def test_least_squares_kd_centre_recovers_a_planted_value() -> None:
    """The prior centre is the right order of magnitude, which is its whole job."""
    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        _ls_log10_kd,  # ruff: ignore[import-private-name] - the seam under test
    )

    kd_t = np.array([25.0, 12.0])
    y = _quench_cube(kd_t, CONC, noise=0.001)
    got = _ls_log10_kd(y, CONC, None)
    assert np.allclose(got, np.log10(kd_t), atol=0.1)


def test_free_kd_quench_shares_one_chloride_axis_and_derives_dh() -> None:
    """One ladder, one axis; dH comes from the Kd draws, not from a fitted line.

    The dispensed ladder is a property of the plate, not of the read: the same
    wells are measured at both temperatures, so a per-temperature axis lets a
    pipetting difference pose as a Kd difference.
    """
    from clophfit.fitting.quench import (  # ruff: ignore[import-outside-top-level]
        VanthoffQuenchData,
        fit_vanthoff_quench_bayes,
    )

    kd_t = np.array([25.0, 20.0])
    data = VanthoffQuenchData(
        y=_quench_cube(kd_t, CONC), conc=CONC, temps=("20.0", "37.0")
    )
    trace = fit_vanthoff_quench_bayes(
        data, free_k=True, seed=0, draws=300, chains=2, cores=1, target_accept=0.95
    )
    post = trace.posterior
    # one axis for every temperature: (chain, draw, n_conc, n_rep)
    assert post["x_true"].shape[-2:] == (CONC.size, data.n_rep)
    assert post["x_true"].ndim == 4
    assert "log10Kd_T" in post
    kd = np.median(np.asarray(post["Kd_T"].values).reshape(-1, kd_t.size), axis=0)
    assert kd[0] == pytest.approx(kd_t[0], rel=0.4)
    assert kd[1] == pytest.approx(kd_t[1], rel=0.4)
    # A and B describe the least-squares line through the draws, so every
    # consumer of the trace keeps reading the same variables
    assert post["A"].ndim == 2
    assert post["B"].ndim == 2
    dh = np.asarray(post["dH_J_mol"].values).ravel()
    two_point = _two_points(np.log10(kd[0]), np.log10(kd[1]), is_ph=False)
    lo, hi = np.quantile(dh, [0.03, 0.97])
    # the relation holds by construction; it must fall inside its own interval
    assert lo <= two_point <= hi
    # and the (dH, dS) pair has to describe the same reaction as Kd itself:
    # dH - T dS = -R T ln(Kd / 1 mM) at 20 C. A sign slip in dS alone (the
    # quench model used the pH branch) leaves Kd and dH untouched and breaks
    # only this identity, so it is the check that catches it.
    ds = np.asarray(post["dS_J_molK"].values).ravel()
    t_ref = 20.0 + 273.15
    kd_ref = np.median(np.asarray(post["Kd_T"].values).reshape(-1, 2)[:, 0])
    gibbs = float(np.median(dh)) - t_ref * float(np.median(ds))
    assert gibbs == pytest.approx(-8.314462618 * t_ref * np.log(kd_ref), rel=0.05), (
        f"dH - T dS = {gibbs:.0f} J/mol, -RT ln(Kd/mM) = {-8.314462618 * t_ref * np.log(kd_ref):.0f}"
    )


def test_free_kd_quench_refuses_one_temperature() -> None:
    """A single temperature defines no slope to derive."""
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
        fit_vanthoff_quench_bayes(data, free_k=True, draws=10, chains=1, cores=1)


def _ph_groups(k1: float = 7.0, k2: float = 7.4) -> dict[str, Any]:
    """Two temperatures of one synthetic pH plate, with per-temperature LS fits."""
    from clophfit.fitting.spectral import (  # ruff: ignore[import-outside-top-level]
        fit_spectra_global,
    )

    rng = np.random.default_rng(7)
    n_wells, n_lam = 8, 20
    lam = np.arange(n_lam, dtype=np.float64)
    e0, e1 = np.linspace(0.2, 0.9, n_lam), np.linspace(0.9, 0.1, n_lam)
    p = rng.lognormal(-0.5 * 0.05**2, 0.05, n_wells)
    groups = {}
    for temp, k in (("20.0", k1), ("37.0", k2)):
        x = np.linspace(5.5, 8.5, n_wells)
        frac = 1 / (1 + 10 ** (k - x))
        y = (e0[:, None] * (1 - frac) + e1[:, None] * frac) * p
        y += rng.normal(0.0, 0.003, y.shape)
        spectra = {"exc": (lam, y)}
        groups[temp] = (
            temp,
            x,
            spectra,
            True,
            fit_spectra_global(
                x, spectra, is_ph=True, well_scale=True, jackknife=False
            ),
        )
    return groups


@pytest.mark.slow
def test_free_k_ph_frees_the_pka_and_keeps_the_loading_shared() -> None:
    """pH: one pKa per temperature, one loading per well across the two reads.

    The pH axis differs between the two reads (the buffer's pH moves with
    temperature) and so does the pKa, so both are free; the wells and their
    protein factor are shared. At a pair this is the same two-parameter model as
    the line, which is what the 0.007 % agreement on real plates measures.
    """
    from clophfit.fitting.spectral import (  # ruff: ignore[import-outside-top-level]
        fit_spectra_vanthoff_global_bayes,
    )

    groups = _ph_groups(7.0, 7.4)
    trace = fit_spectra_vanthoff_global_bayes(
        groups,
        x_sigmas=dict.fromkeys(groups, 0.05),
        free_k=True,
        seed=0,
        draws=200,
        chains=2,
        cores=1,
    )
    post = trace.posterior
    med = {
        temp: float(np.median(np.asarray(post[f"K_{temp}"].values)))
        for temp in ("20.0", "37.0")
    }
    assert med["20.0"] == pytest.approx(7.0, abs=0.25)
    assert med["37.0"] == pytest.approx(7.4, abs=0.25)
    # free pKa's are parameters, so the line through them is derived
    assert "log10K_20.0" in post
    assert "A" in post
    assert "B" in post
    dh = np.asarray(post["dH_J_mol"].values).ravel()
    two_point = _two_points(med["20.0"], med["37.0"])
    lo, hi = np.quantile(dh, [0.03, 0.97])
    assert lo <= two_point <= hi
    # the pH branch of the algebra: dH - T dS = +ln10 R T pKa(T)
    ds = np.asarray(post["dS_J_molK"].values).ravel()
    t_ref = 20.0 + 273.15
    gibbs = float(np.median(dh)) - t_ref * float(np.median(ds))
    assert gibbs == pytest.approx(LN10_R * t_ref * med["20.0"], rel=0.05), (
        f"dH - T dS = {gibbs:.0f} J/mol, ln10 R T pKa = {LN10_R * t_ref * med['20.0']:.0f}"
    )
    # the loading is still one variable per well, not one per (well, temperature)
    amps = {
        str(v): np.asarray(post[v].values).reshape(-1, 8)
        for v in post.data_vars
        if str(v).startswith("amplitude") and not str(v).startswith("amplitude_raw")
    }
    assert np.allclose(amps["amplitude_20.0"], amps["amplitude_37.0"])
