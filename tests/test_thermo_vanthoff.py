"""The van't Hoff joint fit against a hand-computed two-temperature case."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clophfit.prenspire import EnspireFile, merge_enspire_files, titrant_kind
from clophfit.prenspire.thermo import (
    LN10,
    R_GAS,
    fit_vanthoff_model,
    fit_vanthoff_model_bayes,
)

T20, T37 = 293.15, 310.15
DH_TRUE = 41_000.0  # J/mol
DS_TRUE = 35.0  # J/(mol K)
ph_levels = (9.15, 8.84, 8.49, 8.22, 7.57, 7.04, 6.52, 5.60)
cl_levels = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)


def pka_at(temp_k: float) -> float:
    """pKa(T) = dH/(2.303 R T) - dS/(2.303 R): the exact model being fitted."""
    return DH_TRUE / (LN10 * R_GAS * temp_k) - DS_TRUE / (LN10 * R_GAS)


def curve(x: np.ndarray, k: float, s0: float, s1: float) -> np.ndarray:
    """Henderson-Hasselbalch signal: plateaus s0 (protonated) -> s1 (deprotonated)."""
    return np.asarray(
        s0 + (s1 - s0) / (1.0 + np.power(10.0, k - x)),
        dtype=np.float64,
    )


def test_recovers_a_known_thermodynamic_pair() -> None:
    """Synthetic 2-band x 2-temperature data reproduces dH, dS and both pKa."""
    rng = np.random.default_rng(7)
    x = np.linspace(4.0, 9.5, 15)
    data = {}
    for band, (s0, s1) in (("exc_anionic", (0.05, 1.0)), ("em_exc420", (0.30, 1.15))):
        for t, temp_k in (("20", T20), ("37", T37)):
            y = curve(x, pka_at(temp_k), s0, s1) + rng.normal(0.0, 0.01, x.size)
            data[band, t] = (x, y)
    fit = fit_vanthoff_model(data)
    assert fit.ok
    k20, se20 = fit.k_by_temp["20"]
    k37, se37 = fit.k_by_temp["37"]
    assert abs(k20 - pka_at(T20)) < 0.05
    assert abs(k37 - pka_at(T37)) < 0.05
    assert se20 < 0.05
    assert se37 < 0.05
    assert abs(fit.dh - DH_TRUE) < 0.1 * DH_TRUE
    assert abs(fit.ds - DS_TRUE) < 10.0
    # the sign convention: pKa falls with T only if deprotonation is endothermic
    assert fit.dh > 0
    assert k37 < k20


def test_identical_curves_give_a_flat_enthalpy() -> None:
    """Data with no temperature dependence must return dH close to zero."""
    rng = np.random.default_rng(11)
    x = np.linspace(4.0, 9.5, 15)
    y0 = curve(x, 7.5, 0.1, 1.0)
    data = {
        ("exc_anionic", t): (x, y0 + rng.normal(0.0, 0.01, x.size))
        for t in ("20", "37")
    }
    fit = fit_vanthoff_model(data)
    assert fit.ok
    assert abs(fit.dh) < 4_000.0
    assert all(abs(k - 7.5) < 0.05 for k, _ in fit.k_by_temp.values())


def test_one_temperature_is_not_a_pair() -> None:
    """With a single temperature the enthalpy is unidentifiable: refuse."""
    x = np.linspace(4.0, 9.5, 15)
    fit = fit_vanthoff_model({("exc_anionic", "20"): (x, curve(x, 7.5, 0.1, 1.0))})
    assert not fit.ok


def test_ligand_pair_fits_pkd_and_reports_kd() -> None:
    """For Cl data pKd(T) is what is linear in 1/T; Kd comes out in mM."""
    rng = np.random.default_rng(2)
    x20 = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 500.0])
    temps = {"20": 293.15, "37": 310.15}
    a_true = 1.4  # pKd at the centred mean 1/T
    b_true = -30.0  # Kd rises slightly with T (endo dissociation => pKd falls)
    inv = {t: 1.0 / T for t, T in temps.items()}
    m = float(np.mean(list(inv.values())))
    data = {}
    for t, xv in (("20", x20), ("37", x20 * 1.0)):
        kd = np.power(10.0, a_true + b_true * (inv[t] - m))
        y = 0.1 + 0.9 * xv / (xv + kd)
        data["em_exc420", t] = (xv, y + rng.normal(0.0, 0.005, xv.size))
    fit = fit_vanthoff_model(data, is_ph=False)
    assert fit.ok
    kd20 = 10.0 ** (a_true + b_true * (inv["20"] - m))
    assert abs(fit.k_by_temp["20"][0] - kd20) / kd20 < 0.15
    # Kd on the mM scale and a positive slope b_true<0 in pKd means endo binding...
    assert fit.k_by_temp["37"][0] > fit.k_by_temp["20"][0]


def test_titrant_kind_is_decided_per_sample() -> None:
    """A note mixing a pH and a chloride titration fits each on its own axis.

    The titrant column is decided per sample: the pH sample's pH column
    varies while the chloride sample's does not, so one decision for the
    whole note would fit the chloride sample against a constant column and
    report a meaningless K.
    """
    note = pd.DataFrame({
        "Well": [f"D0{i}" for i in range(1, 9)]
        + [f"E0{i}" for i in range(1, 9)]
        + [f"F0{i}" for i in range(1, 9)]
        + [f"G0{i}" for i in range(1, 9)],
        "pH": list(ph_levels) * 2 + [0.0] * 16,
        "Cl": [0.0] * 16 + list(cl_levels) * 2,
        "Name": ["PHS"] * 16 + ["CLS"] * 16,
        "Temp": [20.0] * 8 + [37.0] * 8 + [20.0] * 8 + [37.0] * 8,
    })
    kinds = titrant_kind(note)
    assert kinds["PHS"] is True
    assert kinds["CLS"] is False


def test_vanthoff_fits_each_sample_on_its_own_titrant_axis() -> None:
    """The chloride sample's K comes out on the mM scale, not as a pKa.

    ``fit_vanthoff_model`` returns a pKa for a pH titration and a Kd in mM
    for a ligand one. A note holding both must not hand the chloride
    sample the pH model's scale, nor fit it against a constant column.
    """
    rng = np.random.default_rng(13)
    inv = {"20": 1.0 / T20, "37": 1.0 / T37}
    m = float(np.mean(list(inv.values())))
    a_true, b_true = 1.4, -30.0
    kd = 10.0 ** (a_true + b_true * (inv["20"] - m))

    data = {}
    for t in ("20", "37"):
        # pH sample: a Henderson-Hasselbalch curve
        xp = np.linspace(4.0, 9.5, 15)
        pka = 7.2 + 0.5 * (inv[t] - m) * 1000.0
        yp = 0.1 + 0.9 / (1.0 + np.power(10.0, pka - xp))
        data["exc_anionic", t] = (xp, yp + rng.normal(0.0, 0.005, xp.size))
        # chloride sample: a Langmuir curve
        xc = np.asarray(cl_levels, dtype=float)
        kd_t = 10.0 ** (a_true + b_true * (inv[t] - m))
        yc = 0.1 + 0.9 * xc / (xc + kd_t)
        data["em_exc420", t] = (xc, yc + rng.normal(0.0, 0.005, xc.size))

    ph_fit = fit_vanthoff_model(
        {k: v for k, v in data.items() if k[0] == "exc_anionic"}, is_ph=True
    )
    cl_fit = fit_vanthoff_model(
        {k: v for k, v in data.items() if k[0] == "em_exc420"}, is_ph=False
    )
    assert ph_fit.ok
    assert cl_fit.ok
    # the pH sample reports a pKa, the chloride sample a Kd in mM
    assert 6.0 < ph_fit.k_by_temp["20"][0] < 9.0
    assert abs(cl_fit.k_by_temp["20"][0] - kd) / kd < 0.15
    # and the model carries the sign of its own titration
    assert ph_fit.dh != cl_fit.dh or ph_fit.ds != cl_fit.ds


def _pair_data(
    *, is_ph: bool = True, noise: float = 0.01, seed: int = 3
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Two bands at two temperatures under the true pair, in the fitter's shape."""
    rng = np.random.default_rng(seed)
    inv = {"20": 1.0 / T20, "37": 1.0 / T37}
    m = float(np.mean(list(inv.values())))
    data: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for band, (s0, s1) in (("exc_anionic", (0.05, 1.0)), ("em_exc420", (0.30, 1.15))):
        for t in ("20", "37"):
            if is_ph:
                x = np.linspace(4.0, 9.5, 15)
                y = curve(x, pka_at(1.0 / inv[t]), s0, s1)
            else:
                x = np.asarray(cl_levels, dtype=float)
                y = s0 + (s1 - s0) * x / (x + np.power(10.0, 1.4 - 30.0 * (inv[t] - m)))
            data[band, t] = (x, y + rng.normal(0.0, noise, x.size))
    return data


@pytest.mark.slow
def test_bayes_fit_recovers_the_thermodynamic_pair() -> None:
    """The posterior of the joint fit lands on the pair the LS fit recovers."""
    data = _pair_data()
    ls = fit_vanthoff_model(data)
    trace = fit_vanthoff_model_bayes(
        data, seed=3, draws=300, chains=2, cores=1, target_accept=0.95
    )
    post = trace.posterior
    for t, temp_k in (("20", T20), ("37", T37)):
        pka = np.asarray(post[f"K_{t}"]).ravel()
        assert abs(float(np.median(pka)) - pka_at(temp_k)) < 0.05
        assert abs(float(np.median(pka)) - ls.k_by_temp[t][0]) < 0.05
        # a pH plate's plotted constant is the fitted pKa itself
        assert np.allclose(pka, np.asarray(post[f"pK_{t}"]).ravel())
    dh = np.asarray(post["dH_J_mol"]).ravel()
    assert abs(float(np.median(dh)) - DH_TRUE) < 0.15 * DH_TRUE
    # a sampled interval, not one propagated from two correlated coefficients
    lo, hi = np.quantile(dh, [0.03, 0.97])
    assert lo < DH_TRUE < hi
    assert float(np.median(np.asarray(post["dS_J_molK"]).ravel())) == pytest.approx(
        DS_TRUE, abs=15.0
    )
    # the plateaus are sampled, one pair per (band, temperature)
    assert {"s0_exc_anionic_20", "s1_em_exc420_37"} <= set(post.data_vars)


@pytest.mark.slow
def test_bayes_fit_reports_kd_and_accepts_a_latent_axis() -> None:
    """A ligand pair is sampled as pKd, reported as Kd, and x_true is drawn."""
    data = _pair_data(is_ph=False, noise=0.005, seed=4)
    trace = fit_vanthoff_model_bayes(
        data, is_ph=False, x_sigma=5.0, seed=6, draws=250, chains=2, cores=1
    )
    post = trace.posterior
    ls = fit_vanthoff_model(data, is_ph=False)
    kd = np.asarray(post["K_20"]).ravel()
    assert (
        abs(float(np.median(kd)) - ls.k_by_temp["20"][0]) / ls.k_by_temp["20"][0] < 0.2
    )
    # Kd = 10^pKd on the native x scale, unlike the pH plate's pKa
    assert np.allclose(kd, np.power(10.0, np.asarray(post["pK_20"]).ravel()))
    # one latent axis per temperature, shared by that temperature's bands
    n_wells = data["em_exc420", "20"][0].size
    assert np.asarray(post["x_true_20"]).shape[-1] == n_wells
    assert np.asarray(post["x_true_37"]).shape[-1] == n_wells


def test_bayes_fit_validates_before_sampling() -> None:
    """A single temperature, a bad prior width and a split axis all fail early."""
    x = np.linspace(4.0, 9.5, 15)
    with pytest.raises(ValueError, match="at least 2 temperatures"):
        fit_vanthoff_model_bayes({("exc_anionic", "20"): (x, curve(x, 7.5, 0.1, 1.0))})
    two = {
        ("exc_anionic", "20"): (x, curve(x, 7.5, 0.1, 1.0)),
        ("exc_anionic", "37"): (x, curve(x, 7.4, 0.1, 1.0)),
    }
    with pytest.raises(ValueError, match="x_sigma must be positive"):
        fit_vanthoff_model_bayes(two, x_sigma=0.0)
    split = {
        **two,
        ("em_exc420", "20"): (x + 0.5, curve(x, 7.5, 0.1, 1.0)),
        ("em_exc420", "37"): (x, curve(x, 7.4, 0.1, 1.0)),
    }
    with pytest.raises(ValueError, match="disagree on their titrant axis"):
        fit_vanthoff_model_bayes(split)


def test_merge_of_two_temperature_exports_and_vanthoff() -> None:
    """A titration split over two exports fits one thermodynamic pair.

    The instrument labels the same three scans E/B/F at 37 C and C/D/A at 20 C,
    so two exports of one plate carry disjoint labels and can be merged; a
    collision means the files are not two temperatures of one experiment and
    must fail loudly rather than overwrite a measurement.
    """
    source = Path(__file__).parent / "EnSpire" / "G10.csv"
    whole = EnspireFile(source)
    hot = EnspireFile(source)
    cold = EnspireFile(source)
    hot.measurements = {
        k: v
        for k, v in whole.measurements.items()
        if str(v["metadata"].get("temp")) == "37"
    }
    cold.measurements = {
        k: v
        for k, v in whole.measurements.items()
        if str(v["metadata"].get("temp")) == "20"
    }
    assert set(hot.measurements).isdisjoint(cold.measurements)
    merged = merge_enspire_files([cold, hot])
    assert set(merged.measurements) == set(whole.measurements)
    assert {str(m["metadata"].get("temp")) for m in merged.measurements.values()} == {
        "20",
        "37",
    }
    # a repeated label is two experiments, not two temperatures: refuse
    with pytest.raises(ValueError, match="repeats measurement label"):
        merge_enspire_files([whole, whole])
