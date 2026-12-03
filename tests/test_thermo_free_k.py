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

import numpy as np
import pytest

from clophfit.fitting.thermo import R_GAS, vanthoff_thermo, vanthoff_weights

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
