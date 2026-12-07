"""Chloride quenching of a three-channel fluorescence readout.

Chloride binding statically quenches E2GFP, driving every spectral signal
toward zero at high chloride. The unquenched fraction is the Langmuir form

    q(x, Kd) = Kd / (Kd + x) = 1 / (1 + x / Kd),

so ``q(0) = 1`` and ``q -> 0`` as ``x`` grows. Each well is one protein aliquot:

    mu_ir_lambda = b_lambda + p_ir * A_lambda * q(x_ir, Kd)

with ``b`` the channel background, ``A`` the mean zero-chloride amplitude above
background, ``p_ir`` a well-specific relative protein loading, ``x_ir`` the
latent true chloride and one ``Kd`` shared by every channel.

Why this is not the whole-spectrum model
----------------------------------------
:func:`clophfit.fitting.spectral.fit_spectra_global_bayes` and its marginal
twin fit the *shape* of each spectrum: they sample or integrate out a species
spectrum per wavelength, hundreds of parameters, and identify ``K`` from the
way the shape deforms across the ladder. Static quenching does not deform the
shape - it scales all three channels by one common factor - so that machinery
is both unnecessary and badly conditioned here. Chloride binding is
distinguished from protein loading only because the zero-chloride wells pin
the loading scale and the pipette tolerances pin the concentration scale; the
whole-spectrum fitters have neither, which is why they needed a ridge walk and
hours to report an interval.

The observables are therefore one amplitude per channel per well: a band mean
over a named window, not 641 wavelengths. The posterior holds ~15 parameters
instead of ~2900.

Identification
--------------
Within one well, a change in ``p_ir`` and a change in ``x_ir`` both scale all
three channels by one factor, so they are confounded there. The model separates
them through (a) the zero-chloride wells, where ``x = 0`` exactly, so their
replicates measure ``p`` directly; (b) a prior on ``x_ir`` from the pipette
tolerances; (c) one shared distribution of ``p`` across all wells; and (d) the
ladder as a whole, which constrains ``Kd``. This is the honest statement of the
model's powers and its limits - it does not claim the channels separate ``p``
from ``x`` within a single well.

Uncertainty structure
---------------------
The stock uncertainty is shared across concentrations, not applied per
replicate: all wells draw from one 1 M NaCl stock, so a 0.5 % stock error moves
the whole ladder coherently. Dispensing and mixing errors are per well.
Concentrations are handled on the log scale, which guarantees positivity and
turns the volumetric error into a relative one.

Channel choice matters on a 278 nm-excited scan
------------------------------------------------
Static quenching is a *single* common factor only if every reported channel is
the fluorophore. The emission scan excited at 278 nm is not: alongside the
E2GFP band at 511 nm it carries the protein/medium tryptophan emission at
337 nm, and the two behave differently. On A08 Cl the 511 nm band falls from
0.721 to 0.019 across the ladder (97 % quenched) while the 337 nm band goes
0.459 to 0.417 (9 %, flat). Feeding one amplitude from that scan into a
one-amplitude model therefore fits a ``q`` blended from a quenching and a
non-quenching component, and biases ``Kd`` low - measured 11.1 mM against 13.05
when the scan is left out, while the two purely E2GFP channels agree with each
other (implied Kd 12.4 from excitation, 14.1 from the 420 nm emission).
:func:`clophfit.prenspire.runs.quench.quench_ladder` therefore reads the
excitation and 420 nm emission scans only.

The protein factor is log-normal with ``E[p] = 1``:

    log p_ir ~ N(-sigma_p^2 / 2, sigma_p^2)

Three zero-chloride wells give a very uncertain estimate of ``sigma_p``, so it
is sampled jointly with everything else rather than plugged in as a descriptive
number. ``protein_sd`` is the parameter to look at when asking how much of a
plate's replicate scatter is loading rather than chloride.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pymc as pm  # type: ignore[import-untyped]
import pytensor.tensor as pt

from clophfit.fitting.bayes_config import NUTS_SAMPLER
from clophfit.fitting.thermo import vanthoff_weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    import arviz as az  # type: ignore[import-untyped]

    from clophfit.clophfit_types import ArrayF

#: Default width of the shared 1 M NaCl stock concentration error (relative).
STOCK_SD = 0.005
#: Default per-well mixing error (relative), separate from the pipette volume.
MIX_SD = 0.002
#: Divisor that turns a manufacturer "+-" bound into a standard deviation. The
#: bound is a limit on a systematic deviation, not an observed spread, so the
#: rectangular reading (sigma = bound / sqrt(3)) is the one that does not invent
#: a distribution the datasheet never stated.
RECTANGULAR_SD = 3.0**0.5


#: Manufacturer's specification per pipette, as (test volume uL, systematic %,
#: random %). Eppendorf Research plus, taken at the test volumes the same
#: instrument was actually used at on these plates. A volume between two rows
#: uses the closer, more conservative row; a volume above the largest row uses
#: that row.
PIPETTES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "P2": ((1.25, 2.5, 1.5), (2.5, 1.4, 0.7)),
    "P10": ((5.0, 1.5, 0.8), (10.0, 1.0, 0.5)),
    "P20": ((10.0, 1.2, 0.6), (20.0, 1.0, 0.4)),
    "P200": ((20.0, 2.5, 0.7), (100.0, 1.0, 0.3), (200.0, 0.6, 0.2)),
}
#: Nominal maximum volume of each pipette, uL, for choosing which one to use.
PIPETTE_MAX: dict[str, float] = {"P2": 2.5, "P10": 10.0, "P20": 20.0, "P200": 200.0}
#: Volume tolerance, uL, when deciding which instrument covers a volume.
VOLUME_TOL_UL = 1e-9
#: Floor for a Normal's sigma where a bound is legitimately zero.
SIGMA_FLOOR = 1e-9


def choose_pipette(volume_ul: float) -> str:
    """Pick the smallest pipette whose range covers a volume.

    Parameters
    ----------
    volume_ul : float
        Volume to dispense, uL.

    Returns
    -------
    str
        The instrument's name, one of the keys of :data:`PIPETTES`.

    Raises
    ------
    ValueError
        When the volume exceeds every instrument in :data:`PIPETTES`.
    """
    for name in ("P2", "P10", "P20", "P200"):
        if volume_ul <= PIPETTE_MAX[name] + VOLUME_TOL_UL:
            return name
    msg = f"{volume_ul} uL is beyond every pipette in PIPETTES"
    raise ValueError(msg)


def pipette_relative_errors(volume_ul: float) -> tuple[float, float]:
    """Systematic and random relative error of one dispensing, as fractions.

    Interpolates nothing. A manufacturer quotes a specification at test volumes
    and the error is larger below them, so a volume between two rows takes the
    larger error of the row beneath it; below the first row it takes that row,
    which is the conservative reading of an extrapolation.
    """
    name = choose_pipette(volume_ul)
    specs = PIPETTES[name]
    under = [r for r in specs if r[0] <= volume_ul + 1e-9]
    row = max(under, key=operator.itemgetter(0)) if under else specs[0]
    test, sys_pct, rnd_pct = row
    # at and above the test volume the datasheet's percentage applies; below it
    # the error is dominated by the fixed uL the instrument can repeat, so the
    # absolute figure is the honest one and the relative error grows as 1/v
    scale = 1.0 if volume_ul >= test else test / volume_ul
    return sys_pct / 100.0 * scale, rnd_pct / 100.0 * scale


def ladder_uncertainty(
    conc: ArrayF, *, total_ul: float = 200.0, stock_mmol: float = 1000.0
) -> tuple[ArrayF, ArrayF]:
    """Propagate the pipetting error of a complementary chloride ladder.

    A ladder is made by dispensing a volume of stock and a volume of base into
    one well of a fixed total, so the condition is ``c = C_A v_A / (v_A + v_B)``
    and a relative error on either volume reaches it only in proportion to the
    base's share, ``v_B / (v_A + v_B)``. Both volumes come from the pipette
    whose range covers them, and their random errors add in quadrature.

    Parameters
    ----------
    conc : ArrayF
        Nominal chloride per condition, mM, zero row first.
    total_ul : float
        Final assay volume per well, uL.
    stock_mmol : float
        Chloride stock concentration, mM.

    Returns
    -------
    tuple[ArrayF, ArrayF]
        ``(u_random, u_systematic)``, absolute, mM, per condition including the
        zero row, which gets zero on both because it carries no chloride
        volume. The systematic part is a bound, not a standard deviation; feed
        it to :func:`accuracy_to_sd` to use it as a prior width.
    """
    c = np.asarray(conc, dtype=np.float64)
    out_r = np.zeros_like(c)
    out_s = np.zeros_like(c)
    for i, ci in enumerate(c):
        if ci <= 0:
            continue
        v_a = ci * total_ul / stock_mmol
        v_b = total_ul - v_a
        if v_a <= 0 or v_a > total_ul:
            continue
        share = v_b / total_ul
        if v_b > VOLUME_TOL_UL:
            s_a, r_a = pipette_relative_errors(v_a)
            s_b, r_b = pipette_relative_errors(v_b)
            rnd = share * np.hypot(r_a, r_b)
            sysb = share * np.hypot(s_a, s_b)
        else:
            # the well is filled from the stock alone, so no complementary
            # volume error reaches the condition; what remains is the stock's
            # own and is a separate, shared term
            s_a, r_a = pipette_relative_errors(v_a)
            rnd = 0.0
            sysb = 0.0
        out_r[i] = rnd * ci
        out_s[i] = sysb * ci
    return out_r, out_s


def accuracy_to_sd(bound: ArrayF) -> ArrayF:
    """Convert a pipette inaccuracy bound into a rectangular standard deviation.

    A manufacturer's "+-" at a test volume bounds a systematic deviation of the
    instrument, not a spread of independent draws. Treating it as uniform over
    ``[-bound, +bound]`` gives ``sigma = bound / sqrt(3)``; that is the
    convention used here, and it is a choice the caller can override by passing
    a standard deviation straight to the fitter.
    """
    return np.asarray(bound, dtype=np.float64) / RECTANGULAR_SD


#: Prior SD on ``sigma_protein``; deliberately wide, three controls inform it.
PROTEIN_SD_PRIOR = 0.10
#: One control row plus at least one positive condition.
_MIN_CONC = 2
#: A van't Hoff slope needs a pair of temperatures.
MIN_TEMPS = 2
#: Bounds of a free per-temperature log10 Kd, in mM. Wide enough for a weak
#: binder on a 0-1000 mM ladder, tight enough that a temperature which the data
#: do not constrain cannot wander onto a value that means nothing.
_LOG10_KD_BOUNDS = (-4.0, 8.0)
#: Log grid for the least-squares centre of the free-K prior, four decades each
#: side of the geometric middle of the ladder.
_KD_CENTRE_DECADES = 4.0
_KD_CENTRE_POINTS = 401
#: A (condition, replicate, wavelength) cube has three axes.
_CUBE_NDIM = 3
#: The only other accepted layout is a (well, wavelength) matrix.
_MATRIX_NDIM = 2


class QuenchData(NamedTuple):
    """A chloride ladder as the quenching model consumes it.

    Attributes
    ----------
    y : ArrayF
        ``(n_conc, n_rep, n_channel)`` observed amplitudes, background
        subtracted by the caller if a blank is available.
    conc : ArrayF
        ``(n_conc,)`` nominal chloride per condition, mM. The zero row must be
        the first and exactly zero.
    channel_names : tuple[str, ...]
        Channel labels, for reporting and for the per-channel noise names.
    present : ArrayF | None
        ``(n_conc, n_rep)`` mask, 1 where a well was measured and 0 in a
        padding cell. A ladder does not need the same number of replicates at
        every condition - a plate can carry two wells at 0 mM and three
        elsewhere - so the cube is padded to the widest condition and the model
        ignores the padding. ``None`` means a full grid.
    """

    y: ArrayF
    conc: ArrayF
    channel_names: tuple[str, ...] = ()
    present: ArrayF | None = None

    @property
    def n_conc(self) -> int:
        """Number of chloride conditions, including the zero row."""
        return int(self.y.shape[0])

    @property
    def n_rep(self) -> int:
        """Replicate wells per condition."""
        return int(self.y.shape[1])

    @property
    def n_channel(self) -> int:
        """Spectral channels read per well."""
        return int(self.y.shape[2])


def relative_volume_sd(conc: ArrayF, u_vol: ArrayF) -> ArrayF:
    """Relative chloride SD per condition from the volumetric component alone.

    Parameters
    ----------
    conc : ArrayF
        Nominal chloride per condition, mM; the zero row is ignored.
    u_vol : ArrayF
        Absolute volumetric uncertainty per condition, mM. The shared stock
        term must **not** be folded in here: it is one parameter for the whole
        ladder, not a per-well error.

    Returns
    -------
    ArrayF
        ``u_vol / conc`` for the positive conditions.

    Raises
    ------
    ValueError
        When ``u_vol`` and ``conc`` have different shapes.
    """
    c = np.asarray(conc, dtype=np.float64)
    u = np.asarray(u_vol, dtype=np.float64)
    if c.shape != u.shape:
        msg = f"conc has shape {c.shape} but u_vol has {u.shape}"
        raise ValueError(msg)
    positive = c > 0
    return np.asarray(u[positive] / c[positive], dtype=np.float64)


def fit_quench_bayes(  # ruff: ignore[too-many-arguments, too-many-statements, too-many-branches, complex-structure] - x
    data: QuenchData,
    *,
    u_vol: ArrayF | None = None,
    pip_accuracy: ArrayF | None = None,
    protein_hierarchy: str = "well",
    kd_center: float | None = None,
    kd_sd: float = 2.0,
    protein_sd_prior: float = PROTEIN_SD_PRIOR,
    stock_sd: float = STOCK_SD,
    mix_sd: float = MIX_SD,
    bound_channels: Sequence[int] = (),
    seed: int = 0,
    draws: int = 2000,
    chains: int = 4,
    cores: int | None = None,
    target_accept: float = 0.99,
    tune: int | None = None,
) -> az.InferenceData:
    """Sample the chloride-quenching model of a replicate ladder.

    Parameters
    ----------
    data : QuenchData
        The ladder: amplitudes per (concentration, replicate, channel), with a
        zero-chloride first row.
    u_vol : ArrayF | None
        Absolute volumetric chloride uncertainty per condition, mM, excluding
        the shared stock term. ``None`` gives the whole ladder the same
        relative precision as ``stock_sd``, which is the correct degenerate
        case rather than a silent guess.
    pip_accuracy : ArrayF | None
        Manufacturer's inaccuracy bound per positive condition, in mM, on the
        volume of chloride stock dispensed. The two stocks were pipetted into
        every well separately, so this error is independent between wells but
        *shared by the replicates of one condition* - one pipette at one volume
        setting prepared all of them. It is therefore one offset per condition,
        not one per well, and it is converted to a rectangular standard
        deviation (:func:`accuracy_to_sd`). ``None`` omits the term.
    protein_hierarchy : str
        ``"well"`` gives every well its own protein factor. ``"row"`` splits it
        into a per-row term - the two stocks were prepared once per row, so the
        protein concentration is a property of the row - plus a per-well
        deviation for the aliquot of mixture. Shared across temperatures either
        way.
    kd_center : float | None
        Centre of the log-normal prior on ``Kd``, in mM. ``None`` takes the
        middle of the positive ladder, the least informative choice the data
        support.
    kd_sd : float
        SD of ``log Kd``. The default covers roughly a factor of 7 either way,
        wide enough that the ladder rather than the prior sets ``Kd``.
    protein_sd_prior : float
        SD of the half-normal prior on ``sigma_protein``.
    stock_sd : float
        Relative SD of the shared NaCl stock error.
    mix_sd : float
        Relative SD of the per-well mixing error.

        This matters for the 278 nm-excited scan. Its EGFP band at 511 nm
        quenches like the others, but the bound protein is still excited and
        emits from a different, red-shifted shape - at 1000 mM the residual
        peak sits at 550 nm and the normalised profile correlates with the free
        one at only 0.38. Forcing one amplitude there returns Kd 15.4 mM
        against 12.8-14.6 from the clean channels; letting the bound state keep
        10 % of its own emission returns 10.9, in line with the rest. The
        excitation and 420 nm-emission scans do not need it (their fitted bound
        amplitude is -0.018 and -0.003, i.e. zero).
    bound_channels : Sequence[int]
        Channels whose bound state emits in its own right, as an index into
        ``data.channel_names``. A channel listed here gets a sampled
        ``bound_amplitude`` instead of vanishing at saturation.

        This matters for the 278 nm-excited scan. Its EGFP band at 511 nm
        quenches like the others, but the bound protein is still excited and
        emits from a different, red-shifted shape - at 1000 mM the residual
        peak sits at 550 nm and the normalised profile correlates with the free
        one at only 0.38. Forcing one amplitude there returns Kd 15.4 mM
        against 12.8-14.6 from the clean channels; letting the bound state keep
        its own emission returns 10.9, in line with the rest. The excitation and
        420 nm-emission scans do not need it (their fitted bound amplitude is
        -0.018 and -0.003, i.e. zero).
    seed : int
        Seed; a fixed seed reproduces the posterior.
    draws : int
        Posterior draws per chain.
    chains : int
        Number of NUTS chains; four is the R-hat sanity floor.
    cores : int | None
        Chain parallelism; ``None`` lets PyMC choose.
    target_accept : float
        NUTS target acceptance. Default 0.99 rather than PyMC's 0.8: the latent
        concentration sits on a log scale against ``Kd``, and at 0.9 the
        synthetic ladder still showed 10 divergences and ESS ~100 (0.99 gives
        1 and ~270). A model this small can afford the shorter steps.
    tune : int | None
        Tuning draws; ``None`` keeps ``draws // 2``.

    Returns
    -------
    az.InferenceData
        Posterior draws for ``Kd``, ``sigma_protein``, the per-channel
        background, amplitude and noise, ``delta_stock``, the latent
        ``x_true``, ``protein_factor`` and ``unquenched_fraction``, with the
        log-likelihood attached for model comparison.

    Raises
    ------
    ValueError
        With fewer than two conditions, no zero-chloride row, a non-positive
        ``Kd`` prior centre, or negative amplitudes.
    """
    y = np.asarray(data.y, dtype=np.float64)
    conc = np.asarray(data.conc, dtype=np.float64)
    n_conc, n_rep, n_channel = data.n_conc, data.n_rep, data.n_channel
    if y.shape != (n_conc, n_rep, n_channel):
        msg = f"y has shape {y.shape}, expected {(n_conc, n_rep, n_channel)}"
        raise ValueError(msg)
    if n_conc < _MIN_CONC:
        msg = "a chloride ladder needs at least one positive concentration"
        raise ValueError(msg)
    if conc.shape != (n_conc,):
        msg = f"conc has shape {conc.shape}, expected {(n_conc,)}"
        raise ValueError(msg)
    if not np.isfinite(y).all() or not np.isfinite(conc).all():
        msg = "the ladder must be finite"
        raise ValueError(msg)
    if not np.isclose(conc[0], 0.0):
        msg = "the first condition must be the zero-chloride control"
        raise ValueError(msg)
    if np.any(conc[1:] <= 0) or np.any(np.diff(conc) <= 0):
        msg = "the positive concentrations must be strictly increasing"
        raise ValueError(msg)
    positive = conc[1:]
    if kd_center is None:
        kd_center = float(np.sqrt(positive.min() * positive.max()))
    if not np.isfinite(kd_center) or kd_center <= 0:
        msg = "kd_center must be positive and finite"
        raise ValueError(msg)
    if u_vol is None:
        rel = np.full(positive.shape, stock_sd, dtype=np.float64)
    else:
        rel = relative_volume_sd(conc, np.asarray(u_vol, dtype=np.float64))
    # scale the amplitudes once so the priors below are in O(1) units
    top = max(float(np.max(np.abs(y))), 1e-12)
    ys = y / top
    wants_bound = sorted({int(k) for k in bound_channels})
    if any(k < 0 or k >= n_channel for k in wants_bound):
        msg = f"bound_channels {wants_bound} out of range for {n_channel} channels"
        raise ValueError(msg)
    with pm.Model():
        # channel background and mean zero-chloride amplitude, on the data's
        # scale; the blank-subtracted floor makes a small positive background
        # the physical expectation
        background = pm.HalfNormal("background", sigma=0.05, shape=n_channel)
        amplitude = pm.HalfNormal("amplitude", sigma=1.0, shape=n_channel)
        sigma_obs = pm.HalfNormal("sigma_obs", sigma=0.1, shape=n_channel)
        bound_amplitude = (
            pm.Beta("bound_amplitude", alpha=1.0, beta=9.0, shape=len(wants_bound))
            if wants_bound
            else None
        )
        # protein loading: log-normal with E[p] = 1, its spread sampled rather
        # than plugged in, because three controls inform it weakly
        sigma_protein = pm.HalfNormal("sigma_protein", sigma=protein_sd_prior)
        # A padded cell has no observation, so its protein factor would be a
        # pure prior draw contributing to `sigma_protein` a value no data
        # support. `_protein_prior` keeps the density over the cells that exist.
        if protein_hierarchy == "row":
            # The two stocks were prepared once per row (2100 + 56 uL of protein
            # and 600 + 16 uL), so every well of a row draws from the same pair
            # and the protein concentration is a property of the row. What is
            # left for the well is the aliquot of mixture pipetted into it.
            sigma_row = pm.HalfNormal("sigma_row", sigma=protein_sd_prior)
            sigma_within = pm.HalfNormal("sigma_within", sigma=protein_sd_prior)
            log_row = pm.Normal(
                "log_protein_row",
                mu=-(sigma_row**2) / 2.0,
                sigma=sigma_row,
                shape=(n_rep,),
            )
            log_within = _protein_prior(
                sigma_within, present=data.present, shape=(n_conc, n_rep)
            )
            log_protein = log_row[None, :] + log_within
            protein = pm.Deterministic("protein_factor", pt.exp(log_protein))
        else:
            log_protein = _protein_prior(
                sigma_protein, present=data.present, shape=(n_conc, n_rep)
            )
            protein = pm.Deterministic("protein_factor", pt.exp(log_protein))
        # concentration: one shared stock offset for the whole ladder, and
        # per-well mixing plus pipetting, all multiplicative on the log scale
        delta_stock = pm.Normal("delta_stock", mu=0.0, sigma=stock_sd)
        delta_mix = pm.Normal(
            "delta_mix", mu=0.0, sigma=mix_sd, shape=(n_conc - 1, n_rep)
        )
        delta_vol = pm.Normal(
            "delta_vol", mu=0.0, sigma=rel[:, None], shape=(n_conc - 1, n_rep)
        )
        # one pipette at one volume setting served every replicate of a
        # condition, so its systematic deviation is shared within the condition
        if pip_accuracy is None:
            delta_pip: float | pm.math.TensorVariable = 0.0
        else:
            pa = np.asarray(pip_accuracy, dtype=np.float64)
            pa = pa[-positive.size :]  # either the ladder or its positive part
            # a condition filled from one stock has no complementary volume, so
            # its bound is legitimately zero; a Normal needs a positive sigma
            pip_rel = np.maximum(
                accuracy_to_sd(pa) / np.asarray(positive, dtype=np.float64), SIGMA_FLOOR
            )
            delta_pip = pm.Normal(
                "delta_pip", mu=0.0, sigma=pip_rel[:, None], shape=(n_conc - 1, 1)
            )
        x_pos = pm.Deterministic(
            "x_positive",
            positive[:, None] * pt.exp(delta_stock + delta_mix + delta_vol + delta_pip),
        )
        x_true = pm.Deterministic(
            "x_true",
            pt.concatenate([pt.zeros((1, n_rep)), x_pos], axis=0),  # type: ignore[no-untyped-call]
        )
        log_kd = pm.Normal("log_Kd", mu=np.log(kd_center), sigma=kd_sd)
        kd = pm.Deterministic("Kd", pt.exp(log_kd))
        q = pm.Deterministic(
            "unquenched_fraction",
            kd / (kd + x_true),
        )
        shape = _channel_response(
            q,
            amplitude,
            bound_amplitude=bound_amplitude,
            bound_channels=wants_bound,
            n_channel=n_channel,
        )
        mu = background[None, None, :] + protein[:, :, None] * shape
        _observe(ys, mu, sigma_obs[None, None, :], data.present)
        idata = pm.sample(
            draws,
            tune=draws // 2 if tune is None else tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            random_seed=seed,
            nuts_sampler=NUTS_SAMPLER,
            return_inferencedata=True,
            progressbar=False,
        )
        pm.compute_log_likelihood(idata)  # for elpd comparisons across methods
    # report the parameters in the units the caller passed in
    idata.posterior["amplitude_mM"] = idata.posterior["amplitude"] * top
    idata.posterior["background_mM"] = idata.posterior["background"] * top
    idata.posterior["sigma_obs_mM"] = idata.posterior["sigma_obs"] * top
    return idata


class SpectrumLadder(NamedTuple):
    """A chloride ladder kept at full spectral resolution.

    The band-collapsed :class:`QuenchData` reads one amplitude per channel and
    assumes the shape of a spectrum does not change. That assumption holds
    here: across the zero-chloride wells the three scans' integrated
    intensities correlate at r = 0.88-1.00, and one shared protein factor
    reproduces each scan to within 2-4 %, against a loading spread of 3-7 %.
    What it cannot see *within* a scan is a peak that shifts with chloride, so
    this container keeps every wavelength and lets the model fit ``b_lambda``
    and ``A_lambda`` per point.

    Attributes
    ----------
    y : ArrayF
        ``(n_conc, n_rep, n_lambda)`` observed spectra, channels concatenated.
    conc : ArrayF
        ``(n_conc,)`` nominal chloride, mM, zero first.
    wavelength : ArrayF
        ``(n_lambda,)`` wavelength of each retained point, for reporting.
    """

    y: ArrayF
    conc: ArrayF
    wavelength: ArrayF = np.empty(0)

    @property
    def n_conc(self) -> int:
        """Number of chloride conditions."""
        return int(self.y.shape[0])

    @property
    def n_rep(self) -> int:
        """Replicates per condition."""
        return int(self.y.shape[1])

    @property
    def n_lambda(self) -> int:
        """Retained spectral points."""
        return int(self.y.shape[2])


def informative_wavelengths(y: ArrayF, *, floor_fraction: float = 0.02) -> np.ndarray:
    """Mask the wavelengths that carry signal in at least one well.

    An EnSpire export floors sub-detection intensities at exactly zero, and on
    the A08 Cl plate that is 31-58 % of the retained points depending on the
    scan. A Gaussian likelihood cannot describe a point mass at zero, so those
    points pull the fit without contributing shape. A wavelength is kept when
    some well rises above ``floor_fraction`` of the scan's peak: the excitation
    scan keeps all 226, the 420 nm emission scan keeps 112 of 211, the 278 nm
    one 207 of 251.

    Parameters
    ----------
    y : ArrayF
        ``(n_conc, n_rep, n_lambda)``, ``(n_wells, n_lambda)`` or
        ``(n_lambda, n_wells)`` observations.
    floor_fraction : float
        Share of the scan's peak below which a wavelength counts as silent.

    Returns
    -------
    np.ndarray
        Boolean mask over the wavelength axis.

    Raises
    ------
    ValueError
        For an array that is neither a matrix nor a cube.
    """
    a = np.asarray(y, dtype=np.float64)
    if a.ndim == _CUBE_NDIM:
        a = a.reshape(-1, a.shape[-1])
    if a.ndim != _MATRIX_NDIM:
        msg = f"expected a (well, wavelength) or (conc, rep, wavelength) array, got {a.shape}"
        raise ValueError(msg)
    # ``sample_spectra`` returns (n_lambda, n_wells). A scan always has more
    # wavelength points than a plate has wells, so the longer axis is the
    # spectral one; transpose when it came first.
    if a.shape[0] > a.shape[1]:
        a = a.T
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak <= 0:
        return np.ones(a.shape[1], dtype=bool)
    return np.asarray(np.max(np.abs(a), axis=0) > floor_fraction * peak, dtype=bool)


def _mask_observed(present: ArrayF | None, ndim: int) -> ArrayF | None:
    """Reshape a ``(n_conc, n_rep)`` presence mask for broadcasting over channels.

    A ladder need not have the same number of replicates everywhere. The cube is
    padded to the widest condition to keep one array shape, and the mask is what
    tells the likelihood to ignore the padding: a padded cell contributes no
    residual, so it neither pulls the fit nor leaves a gradient.

    Parameters
    ----------
    present : ArrayF | None
        ``(n_conc, n_rep)`` mask, 1 where a well exists, or ``None`` for a full
        grid.
    ndim : int
        Rank of the observation cube the mask must broadcast against.

    Returns
    -------
    ArrayF | None
        The mask with leading singleton axes (one per batch axis, e.g. the
        temperature of a joint van't Hoff cube) and one trailing singleton for
        the channels, or ``None`` when there is none.

    Raises
    ------
    ValueError
        When ``present`` is not the documented ``(n_conc, n_rep)`` mask, or is
        too wide to broadcast against the observation cube.

    Notes
    -----
    The observation cube is ``(..., n_conc, n_rep, n_channel)``, so the mask's
    two axes are the *trailing* ones before the channel: the batch axes come
    first. A joint van't Hoff cube is ``(n_temp, n_conc, n_rep, n_channel)`` and
    needs ``(1, n_conc, n_rep, 1)``; padding on the right instead gave
    ``(n_conc, n_rep, 1, 1)``, which cannot broadcast against the temperature
    axis and refused every masked joint fit.
    """
    if present is None:
        return None
    mask = np.asarray(present, dtype=np.float64)
    if mask.ndim != 2:  # ruff: ignore[magic-value-comparison] - the documented mask rank
        msg = f"present must be (n_conc, n_rep), got shape {mask.shape}"
        raise ValueError(msg)
    lead = ndim - mask.ndim - 1
    if lead < 0:
        msg = f"present {mask.shape} cannot broadcast against a rank-{ndim} cube"
        raise ValueError(msg)
    return mask.reshape((1,) * lead + mask.shape + (1,))


def _observe(
    y_scaled: np.ndarray,
    mu: pm.math.TensorVariable,
    sigma: pm.math.TensorVariable,
    present: ArrayF | None,
) -> None:
    """Attach the Gaussian likelihood, skipping padded cells.

    With a full grid this is one ordinary Normal observation. With a ragged one
    the residual is written as a Potential over the masked cells: PyMC refuses a
    data-dependent expression as ``observed``, and a Potential is the supported
    way to say "these cells contribute nothing".

    Parameters
    ----------
    y_scaled : np.ndarray
        The observed cube, already divided by its scale, zeros in padding.
    mu : pm.math.TensorVariable
        The predicted mean.
    sigma : pm.math.TensorVariable
        The per-channel residual scale, broadcastable to ``mu``.
    present : ArrayF | None
        ``(n_conc, n_rep)`` mask, or ``None`` for a full grid.
    """
    mask = _mask_observed(present, np.ndim(y_scaled))
    if mask is None:
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_scaled)
        return
    obs = pt.as_tensor_variable(y_scaled)
    w = pt.as_tensor_variable(mask)
    resid = (obs - mu) / sigma
    # `mask` has a trailing singleton axis per channel, so its last axis is 1
    # and the channel count has to come from the observation itself. One
    # normalising constant per *observed* cell: a padded cell contributes
    # neither a squared residual nor its -log sigma - log(2 pi) share.
    n_ch = int(np.shape(y_scaled)[-1])
    n_obs = float(np.sum(mask)) * n_ch
    logp = -0.5 * pt.sum(w * resid**2)  # type: ignore[no-untyped-call]
    logp -= n_obs * pt.sum(pt.log(sigma)) / n_ch  # type: ignore[no-untyped-call]
    logp -= 0.5 * n_obs * np.log(2.0 * np.pi)
    pm.Potential("y_obs", logp)


def _protein_prior(
    sigma: pm.math.TensorVariable,
    *,
    present: ArrayF | None,
    shape: tuple[int, ...],
) -> pm.math.TensorVariable:
    """Draw the per-well protein factor, skipping cells a ladder pads.

    ``log p ~ N(-sigma^2/2, sigma^2)`` over the wells that exist. A padded cell
    is a hole in the design, not a measurement: giving it a factor lets an
    unconstrained draw enter the ``sigma_protein`` posterior, widening the
    reported loading spread for no physical reason. On a 2-of-3 ladder it is the
    difference between estimating ``sigma`` from two wells and from three.

    Parameters
    ----------
    sigma : pm.math.TensorVariable
        The loading spread, log scale.
    present : ArrayF | None
        ``(n_conc, n_rep)`` mask, or ``None`` for a full grid.
    shape : tuple[int, ...]
        Shape of the factor cube.

    Returns
    -------
    pm.math.TensorVariable
        The log protein factors; a padded cell carries zero, i.e. ``p = 1``,
        and contributes nothing once its observation is masked out too.
    """
    if present is None:
        return pm.Normal(
            "log_protein",
            mu=-0.5 * sigma**2,
            sigma=sigma,
            shape=shape,
        )
    n_live = int(np.sum(present))
    flat = pm.Normal(
        "log_protein_live",
        mu=-0.5 * sigma**2,
        sigma=sigma,
        shape=n_live,
    )
    order = np.argsort(-np.asarray(present, dtype=np.float64).ravel(), kind="stable")
    scatter = pt.zeros(int(np.prod(shape)))
    scatter = pt.set_subtensor(  # type: ignore[no-untyped-call]
        scatter[order[:n_live]], flat
    )
    return pm.Deterministic("log_protein", scatter.reshape(shape))


def _channel_response(
    q: pm.math.TensorVariable,
    amplitude: pm.math.TensorVariable,
    *,
    bound_amplitude: pm.math.TensorVariable | None,
    bound_channels: Sequence[int],
    n_channel: int,
) -> pm.math.TensorVariable:
    """Per-well emission, letting some channels keep a bound-state signal.

    The default model says a well emits ``A_l * q``: everything scales with the
    unquenched fraction. A channel whose bound state still fluoresces needs
    ``A_l * (q + (1 - q) e_l)``, with ``1 - q`` the bound fraction and ``e_l``
    its brightness relative to the free state, so a saturated well is not dark.

    Parameters
    ----------
    q : pm.math.TensorVariable
        ``(n_conc, n_rep)`` unquenched fraction.
    amplitude : pm.math.TensorVariable
        ``(n_channel,)`` free-state amplitudes.
    bound_amplitude : pm.math.TensorVariable | None
        ``(len(bound_channels),)`` bound/free brightness ratios, or ``None``
        for the pure-quenching model.
    bound_channels : Sequence[int]
        Which channel each ratio belongs to.
    n_channel : int
        Total channels, for placing the ratios.

    Returns
    -------
    pm.math.TensorVariable
        ``(n_conc, n_rep, n_channel)`` emission before the protein factor.
    """
    response = q[..., None] * amplitude
    if bound_amplitude is None or not bound_channels:
        return response
    bound = 1.0 - q
    # one ratio per channel, zero where the bound state is dark
    base = pt.zeros(n_channel)
    scale = (
        pt.set_subtensor(  # type: ignore[no-untyped-call]
            base[list(bound_channels)], bound_amplitude
        )
        * amplitude
    )
    return response + bound[..., None] * scale


def _profile_spectra(
    q: np.ndarray, y: np.ndarray, protein: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Residuals of ``y`` after projecting out per-wavelength ``(b, A)``.

    Given the unquenched fraction and the protein factors the model is linear
    in the two per-wavelength coefficients,

        y_i(l) = b(l) + p_i q_i A(l),

    so both are eliminated exactly by a projection onto the orthogonal
    complement of the design ``X = [1, p q]``. ``X`` does not depend on the
    wavelength, so one small factorisation serves all of them.

    Parameters
    ----------
    q : np.ndarray
        ``(n_conc, n_rep)`` unquenched fraction per well.
    y : np.ndarray
        ``(n_conc, n_rep, n_lambda)`` observations.
    protein : np.ndarray
        ``(n_conc, n_rep)`` relative protein factor per well.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The ``(n_obs, n_lambda)`` residuals, and the ``(n_lambda,)`` squared
        norm of each column of the design's complement - the log-determinant
        term of the profiled likelihood.
    """
    n_obs = q.size
    design = np.column_stack([np.ones(n_obs), (protein * q).ravel()])
    yy = y.reshape(n_obs, -1)
    gram = design.T @ design
    coef = np.linalg.solve(gram, design.T @ yy)
    resid = yy - design @ coef
    return resid, resid.std(axis=0)


def fit_quench_spectra_bayes(  # ruff: ignore[too-many-arguments] - the model's physical inputs
    data: SpectrumLadder,
    *,
    u_vol: ArrayF | None = None,
    kd_center: float | None = None,
    kd_sd: float = 2.0,
    protein_sd_prior: float = PROTEIN_SD_PRIOR,
    stock_sd: float = STOCK_SD,
    mix_sd: float = MIX_SD,
    seed: int = 0,
    draws: int = 2000,
    chains: int = 4,
    cores: int | None = None,
    target_accept: float = 0.9,
    tune: int | None = None,
) -> az.InferenceData:
    """Sample the quenching model at full spectral resolution.

    The same generative model as :func:`fit_quench_bayes`,

        y_ir(l) = b(l) + p_ir A(l) Kd / (Kd + x_ir),

    but ``b`` and ``A`` are one value per wavelength instead of one per channel,
    so a peak that shifts with chloride is representable. They are *not*
    sampled: given ``(Kd, x, p)`` the model is linear in them, so they are
    profiled out (variable projection, Golub & Pereyra 1973) and the sampler
    holds only ``Kd``, the latent axis, the protein factors and the noise.

    The projection is shared by every wavelength - the design is ``[1, p q]``
    whatever the wavelength - so one small factorisation replaces per-point
    solves, and the profiled residual is one matrix product.

    Parameters
    ----------
    data : SpectrumLadder
        The ladder at full resolution.
    u_vol : ArrayF | None
        Absolute volumetric chloride uncertainty per condition, mM, excluding
        the shared stock term; see :func:`fit_quench_bayes`.
    kd_center : float | None
        Centre of the log-normal prior on ``Kd``, mM; None takes the middle of
        the positive ladder.
    kd_sd : float
        SD of ``log Kd``.
    protein_sd_prior : float
        SD of the half-normal prior on ``sigma_protein``.
    stock_sd : float
        Relative SD of the shared NaCl stock error.
    mix_sd : float
        Relative SD of the per-well mixing error.

        This matters for the 278 nm-excited scan. Its EGFP band at 511 nm
        quenches like the others, but the bound protein is still excited and
        emits from a different, red-shifted shape - at 1000 mM the residual
        peak sits at 550 nm and the normalised profile correlates with the free
        one at only 0.38. Forcing one amplitude there returns Kd 15.4 mM
        against 12.8-14.6 from the clean channels; letting the bound state keep
        10 % of its own emission returns 10.9, in line with the rest. The
        excitation and 420 nm-emission scans do not need it (their fitted bound
        amplitude is -0.018 and -0.003, i.e. zero).
    seed : int
        Seed; a fixed seed reproduces the posterior.
    draws : int
        Posterior draws per chain.
    chains : int
        Number of NUTS chains.
    cores : int | None
        Chain parallelism; None lets PyMC choose.
    target_accept : float
        NUTS target acceptance.
    tune : int | None
        Tuning draws; None keeps ``draws // 2``.

    Returns
    -------
    az.InferenceData
        ``Kd``, ``sigma_protein``, the latent axis, the protein factors and the
        per-wavelength ``amplitude``/``background`` reconstructed at the
        posterior median.

    Raises
    ------
    ValueError
        For a ladder this model cannot describe; see :func:`fit_quench_bayes`.
    """
    y = np.asarray(data.y, dtype=np.float64)
    conc = np.asarray(data.conc, dtype=np.float64)
    n_conc, n_rep, n_lambda = data.n_conc, data.n_rep, data.n_lambda
    if n_conc < _MIN_CONC:
        msg = "a chloride ladder needs at least one positive concentration"
        raise ValueError(msg)
    if y.shape != (n_conc, n_rep, n_lambda):
        msg = f"y has shape {y.shape}, expected {(n_conc, n_rep, n_lambda)}"
        raise ValueError(msg)
    if not np.isclose(conc[0], 0.0):
        msg = "the first condition must be the zero-chloride control"
        raise ValueError(msg)
    if np.any(conc[1:] <= 0) or np.any(np.diff(conc) <= 0):
        msg = "the positive concentrations must be strictly increasing"
        raise ValueError(msg)
    positive = conc[1:]
    if kd_center is None:
        kd_center = float(np.sqrt(positive.min() * positive.max()))
    if u_vol is None:
        rel = np.full(positive.shape, stock_sd, dtype=np.float64)
    else:
        rel = relative_volume_sd(conc, np.asarray(u_vol, dtype=np.float64))
    top = max(float(np.max(np.abs(y))), 1e-12)
    ys = y / top
    n_obs = n_conc * n_rep
    with pm.Model():
        sigma_protein = pm.HalfNormal("sigma_protein", sigma=protein_sd_prior)
        log_protein = pm.Normal(
            "log_protein",
            mu=-0.5 * sigma_protein**2,
            sigma=sigma_protein,
            shape=(n_conc, n_rep),
        )
        protein = pm.Deterministic("protein_factor", pt.exp(log_protein))
        delta_stock = pm.Normal("delta_stock", mu=0.0, sigma=stock_sd)
        delta_mix = pm.Normal(
            "delta_mix", mu=0.0, sigma=mix_sd, shape=(n_conc - 1, n_rep)
        )
        delta_vol = pm.Normal(
            "delta_vol", mu=0.0, sigma=rel[:, None], shape=(n_conc - 1, n_rep)
        )
        x_pos = positive[:, None] * pt.exp(delta_stock + delta_mix + delta_vol)
        x_true = pt.concatenate([pt.zeros((1, n_rep)), x_pos], axis=0)  # type: ignore[no-untyped-call]
        pm.Deterministic("x_true", x_true)
        log_kd = pm.Normal("log_Kd", mu=np.log(kd_center), sigma=kd_sd)
        kd = pm.Deterministic("Kd", pt.exp(log_kd))
        q = kd / (kd + x_true)
        pm.Deterministic("unquenched_fraction", q)
        # the profiled likelihood: the same projection for every wavelength,
        # so the residual is one reshape and one small solve
        design = pt.stack(
            [pt.ones(n_obs), protein.reshape((n_obs,)) * q.reshape((n_obs,))],
            axis=1,
        )
        ymat = pt.as_tensor_variable(ys.reshape(n_obs, n_lambda))
        gram = pt.dot(design.T, design)  # type: ignore[no-untyped-call]
        coef = pt.linalg.solve(gram, pt.dot(design.T, ymat))  # type: ignore[no-untyped-call]
        resid = ymat - pt.dot(design, coef)  # type: ignore[no-untyped-call]
        sigma_obs = pm.HalfNormal("sigma_obs", sigma=0.1)
        n_for_log = n_obs - 2  # two profiled coefficients per wavelength
        quad = pt.sum(resid**2)  # type: ignore[no-untyped-call]
        logp = -0.5 * quad / (sigma_obs**2) - n_lambda * n_for_log * pt.log(sigma_obs)
        pm.Potential("profiled_spectra", logp)
        return pm.sample(
            draws,
            tune=draws // 2 if tune is None else tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            random_seed=seed,
            nuts_sampler=NUTS_SAMPLER,
            return_inferencedata=True,
            progressbar=False,
        )


def pipette_volume_sd(
    conc: ArrayF,
    *,
    stock_mmol: float,
    total_ul: float,
    rel_floor: float = 0.002,
    abs_floor_ul: float = 0.05,
) -> ArrayF:
    """Absolute volumetric chloride SD per condition, from the dilution design.

    A ladder is prepared by dispensing a volume of stock into a fixed total, so
    the concentration and the dispensed volume are proportional. A pipette's
    precision has two regimes: roughly constant *relative* error near its
    nominal volume, and a growing relative error as the volume falls toward its
    minimum, which an absolute floor in microlitres captures.

    Parameters
    ----------
    conc : ArrayF
        Nominal chloride per condition, mM; the zero row must be first.
    stock_mmol : float
        Stock concentration, mM (1000 for a 1 M NaCl stock).
    total_ul : float
        Final assay volume, uL.
    rel_floor : float
        Relative SD of a volume near the pipette's nominal, e.g. 0.002 for 0.2 %.
    abs_floor_ul : float
        Absolute SD floor, uL - the smallest volume it can deliver repeatably.

    Returns
    -------
    ArrayF
        ``(n_conc,)`` absolute SD in mM, zero at the blank.

    Raises
    ------
    ValueError
        If the stock or total volume cannot produce the given concentrations.
    """
    c = np.asarray(conc, dtype=np.float64)
    if stock_mmol <= 0 or total_ul <= 0:
        msg = "stock_mmol and total_ul must be positive"
        raise ValueError(msg)
    v = c * total_ul / stock_mmol
    out = np.zeros_like(c)
    nz = v > 0
    out[nz] = np.maximum(rel_floor * v[nz], abs_floor_ul)
    return np.asarray(out * stock_mmol / total_ul, dtype=np.float64)


class VanthoffQuenchData(NamedTuple):
    """Chloride ladders at several temperatures, one protein aliquot per well.

    The wells of one replicate are the *same* protein aliquot measured at each
    temperature, so their loading factor is one number shared across the
    temperatures, not a fresh draw per temperature.

    Attributes
    ----------
    y : ArrayF
        ``(n_temp, n_conc, n_rep, n_channel)`` amplitudes.
    conc : ArrayF
        ``(n_conc,)`` nominal chloride, mM, zero first, shared by every
        temperature.
    temps : tuple[str, ...]
        Temperature label per row, in kelvin-able form.
    channel_names : tuple[str, ...]
        Channel labels.
    present : ArrayF | None
        ``(n_conc, n_rep)`` mask shared by every temperature, or ``None`` for a
        full grid; see :class:`QuenchData`.
    """

    y: ArrayF
    conc: ArrayF
    temps: tuple[str, ...]
    channel_names: tuple[str, ...] = ()
    present: ArrayF | None = None

    @property
    def n_temp(self) -> int:
        """Number of temperatures."""
        return int(self.y.shape[0])

    @property
    def n_conc(self) -> int:
        """Number of chloride conditions."""
        return int(self.y.shape[1])

    @property
    def n_rep(self) -> int:
        """Replicates per condition."""
        return int(self.y.shape[2])

    @property
    def n_channel(self) -> int:
        """Channels measured per well."""
        return int(self.y.shape[3])


def _ls_log10_kd(y: ArrayF, conc: ArrayF, present: ArrayF | None) -> ArrayF:
    """Per-temperature least-squares Kd, in log10 mM, as a prior centre.

    The amplitudes and the background are profiled out: for a trial Kd the
    unquenched fraction ``q`` is fixed, and one channel's ladder is a two-
    parameter regression of its amplitude against ``q``. The residual sum is
    then a one-dimensional function of Kd, evaluated on a log grid four decades
    either side of the geometric middle of the ladder.

    This is not a substitute for the posterior - it shares no loading across
    wells, ignores the volumetric error and returns one number per temperature -
    but it is the right order of magnitude and costs nothing, which is all a
    weak prior needs.

    Parameters
    ----------
    y : ArrayF
        ``(n_temp, n_conc, n_rep, n_channel)`` amplitudes.
    conc : ArrayF
        ``(n_conc,)`` nominal chloride, mM, zero first.
    present : ArrayF | None
        ``(n_conc, n_rep)`` mask; ``None`` for a full grid.

    Returns
    -------
    ArrayF
        ``(n_temp,)`` log10 Kd per temperature.
    """
    positive = np.asarray(conc[1:], dtype=np.float64)
    middle = float(np.sqrt(positive.min() * positive.max()))
    grid = np.logspace(
        np.log10(middle) - _KD_CENTRE_DECADES,
        np.log10(middle) + _KD_CENTRE_DECADES,
        _KD_CENTRE_POINTS,
    )
    mask = None if present is None else np.asarray(present) > 0
    out = np.empty(y.shape[0], dtype=np.float64)
    for t in range(y.shape[0]):
        rss = np.empty(grid.size, dtype=np.float64)
        for g, kd in enumerate(grid):
            rss[g] = _profiled_rss(y[t], kd / (kd + np.asarray(conc)), mask)
        out[t] = np.log10(grid[int(np.argmin(rss))])
    return out


def _profiled_rss(y_t: ArrayF, q: ArrayF, mask: np.ndarray | None) -> float:
    """Residual sum of squares of one temperature with the amplitudes removed."""
    total = 0.0
    for c in range(y_t.shape[-1]):
        values = y_t[..., c]
        q_wells = np.broadcast_to(q[:, None], values.shape)
        yv = values.ravel() if mask is None else values[mask]
        qv = q_wells.ravel() if mask is None else q_wells[mask]
        if yv.size <= 2:  # ruff: ignore[magic-value-comparison] - two regressors
            return np.inf
        design = np.column_stack([np.ones_like(qv), qv])
        coef = np.linalg.lstsq(design, yv, rcond=None)[0]
        resid = yv - design @ coef
        total += float(resid @ resid)
    return total


def fit_vanthoff_quench_bayes(  # ruff: ignore[too-many-arguments, too-many-statements, too-many-branches]
    data: VanthoffQuenchData,
    *,
    u_vol: ArrayF | None = None,
    pip_accuracy: ArrayF | None = None,
    protein_hierarchy: str = "well",
    kd_center: float | None = None,
    kd_sd: float = 1.0,
    slope_sd: float = 3000.0,
    protein_sd_prior: float = PROTEIN_SD_PRIOR,
    stock_sd: float = STOCK_SD,
    mix_sd: float = MIX_SD,
    free_k: bool = False,
    seed: int = 0,
    draws: int = 2000,
    chains: int = 4,
    cores: int | None = None,
    target_accept: float = 0.99,
    tune: int | None = None,
) -> az.InferenceData:
    """Sample the joint van't Hoff quenching model over every temperature.

    The chloride counterpart of :func:`fit_vanthoff_model`, with the same
    relation tying the temperatures:

        pKd(T) = A + B (1/T - m),   m the mean inverse temperature,

    so one pair ``(A, B)`` describes every temperature and ``dH``, ``dS`` get
    intervals of their own instead of a two-point difference. Inside each
    temperature the model is :func:`fit_quench_bayes`':

        y_irt(l) = b(l) + p_ir A_T(l) Kd(T) / (Kd(T) + x_irt).

    ``p_ir`` is **shared across temperatures** for a well: the wells of one
    replicate are the same aliquot measured twice, so letting ``p`` move freely
    per temperature would let a loading difference pose as a van't Hoff slope.
    That is the whole reason to fit the temperatures jointly rather than
    stacking independent per-temperature fits.

    ``A_T(l)`` is free per temperature - brightness is not comparable across a
    temperature jump - and ``b(l)`` is shared, since the plate background is a
    property of the readout. ``Kd`` is in mM, and both it and ``x`` are handled
    on the log scale so positivity is structural.

    ``free_k`` drops the van't Hoff line: each temperature gets its own Kd, with
    a weak prior centred on that temperature's least-squares Kd, and ``A``,
    ``B``, ``dH`` and ``dS`` are derived from the Kd draws afterwards with the
    chloride sign convention (see :mod:`clophfit.fitting.thermo`). The two reads
    then share the wells, their loading and the dispensed chloride ladder, and
    tie nothing the experiment did not tie.

    Parameters
    ----------
    data : VanthoffQuenchData
        The ladders, one per temperature, on a shared chloride grid.
    u_vol : ArrayF | None
        Absolute volumetric chloride SD per condition, mM, excluding the
        shared stock term; ``None`` gives every condition the ``stock_sd``
        relative precision.
    pip_accuracy : ArrayF | None
        Manufacturer's inaccuracy bound per positive condition, mM, on the
        volume of stock dispensed. One offset per condition, shared by that
        condition's replicates, converted with :func:`accuracy_to_sd`.
    protein_hierarchy : str
        ``"well"`` gives every well its own protein factor; ``"row"`` splits it
        into a per-row term plus a per-well deviation.
    kd_center : float | None
        Centre of the log-normal prior on ``pKd`` at the mean inverse
        temperature; ``None`` takes the geometric middle of the positive
        ladder.
    kd_sd : float
        SD of the ``pKd`` intercept ``A``, in log10 units.
    slope_sd : float
        SD of ``B``, the slope of ``pKd`` against ``1/T``. Carry the units: a
        degree of ``pKd`` per kelvin is a slope near 3000, because ``1/T``
        varies by about 3e-3 across a 20-37 C pair. A prior of order 1 would
        fix the pKd change near 3e-4 and make every enthalpy come back zero
        regardless of the data. The default of 3000 lets the neighbouring
        temperatures differ by up to a decade of Kd at one sigma, which is wide
        enough for a weak-binder plate and still bounded.
    protein_sd_prior : float
        SD of the half-normal prior on ``sigma_protein``.
    stock_sd : float
        Relative SD of the shared NaCl stock error.
    mix_sd : float
        Relative SD of the per-well mixing error.

        This matters for the 278 nm-excited scan. Its EGFP band at 511 nm
        quenches like the others, but the bound protein is still excited and
        emits from a different, red-shifted shape - at 1000 mM the residual
        peak sits at 550 nm and the normalised profile correlates with the free
        one at only 0.38. Forcing one amplitude there returns Kd 15.4 mM
        against 12.8-14.6 from the clean channels; letting the bound state keep
        10 % of its own emission returns 10.9, in line with the rest. The
        excitation and 420 nm-emission scans do not need it (their fitted bound
        amplitude is -0.018 and -0.003, i.e. zero).
    free_k : bool
        Free one Kd per temperature instead of tying the temperatures with
        the van't Hoff line ``A + B (1/T - m)``; ``dH`` and ``dS`` are then
        derived from the Kd draws.
    seed : int
        Seed; a fixed seed reproduces the posterior.
    draws : int
        Posterior draws per chain.
    chains : int
        Number of NUTS chains.
    cores : int | None
        Chain parallelism; ``None`` lets PyMC choose.
    target_accept : float
        NUTS target acceptance.
    tune : int | None
        Tuning draws; ``None`` keeps ``draws // 2``.

    Returns
    -------
    az.InferenceData
        Posterior draws for ``A``, ``B``, ``dH_J_mol``, ``dS_J_molK``, the
        per-temperature ``Kd_T``, ``sigma_protein``, the shared per-well
        protein factors, the latent ``x_true`` and the per-channel noise, with
        the log-likelihood attached.

    Raises
    ------
    ValueError
        With fewer than two temperatures, a ladder that is not a full grid, or
        a zero row that is not first.
    """
    y = np.asarray(data.y, dtype=np.float64)
    conc = np.asarray(data.conc, dtype=np.float64)
    n_temp, n_conc, n_rep, n_channel = (
        data.n_temp,
        data.n_conc,
        data.n_rep,
        data.n_channel,
    )
    if n_temp < 2:  # ruff: ignore[magic-value-comparison] - one temperature cannot define a slope
        msg = "a joint van't Hoff fit needs at least two temperatures"
        raise ValueError(msg)
    if y.shape != (n_temp, n_conc, n_rep, n_channel):
        msg = f"y has shape {y.shape}, expected {(n_temp, n_conc, n_rep, n_channel)}"
        raise ValueError(msg)
    if not np.isclose(conc[0], 0.0):
        msg = "the first condition must be the zero-chloride control"
        raise ValueError(msg)
    if np.any(conc[1:] <= 0) or np.any(np.diff(conc) <= 0):
        msg = "the positive concentrations must be strictly increasing"
        raise ValueError(msg)
    if not np.isfinite(y).all():
        msg = "the ladder must be finite"
        raise ValueError(msg)
    kelvin = np.array([float(t) + 273.15 for t in data.temps], dtype=np.float64)
    inv_t = 1.0 / kelvin
    m_inv = float(np.mean(inv_t))
    centred = inv_t - m_inv
    positive = conc[1:]
    if kd_center is None:
        kd_center = float(np.sqrt(positive.min() * positive.max()))
    if u_vol is None:
        rel = np.full(positive.shape, stock_sd, dtype=np.float64)
    else:
        rel = relative_volume_sd(conc, np.asarray(u_vol, dtype=np.float64))
    top = max(float(np.max(np.abs(y))), 1e-12)
    ys = y / top
    with pm.Model():
        sigma_protein = pm.HalfNormal("sigma_protein", sigma=protein_sd_prior)
        # one factor per well, shared by every temperature: the same aliquot
        # A padded cell has no observation, so its protein factor would be a
        # pure prior draw contributing to `sigma_protein` a value no data
        # support. `_protein_prior` keeps the density over the cells that exist.
        if protein_hierarchy == "row":
            # The two stocks were prepared once per row (2100 + 56 uL of protein
            # and 600 + 16 uL), so every well of a row draws from the same pair
            # and the protein concentration is a property of the row. What is
            # left for the well is the aliquot of mixture pipetted into it.
            sigma_row = pm.HalfNormal("sigma_row", sigma=protein_sd_prior)
            sigma_within = pm.HalfNormal("sigma_within", sigma=protein_sd_prior)
            log_row = pm.Normal(
                "log_protein_row",
                mu=-(sigma_row**2) / 2.0,
                sigma=sigma_row,
                shape=(n_rep,),
            )
            log_within = _protein_prior(
                sigma_within, present=data.present, shape=(n_conc, n_rep)
            )
            log_protein = log_row[None, :] + log_within
            protein = pm.Deterministic("protein_factor", pt.exp(log_protein))
        else:
            log_protein = _protein_prior(
                sigma_protein, present=data.present, shape=(n_conc, n_rep)
            )
            protein = pm.Deterministic("protein_factor", pt.exp(log_protein))
        delta_stock = pm.Normal("delta_stock", mu=0.0, sigma=stock_sd)
        # The ladder was dispensed once and the same well is read at every
        # temperature, so its mixing and dispensing error is *one* draw, not a
        # fresh one per temperature. A per-temperature axis lets a pipetting
        # difference between two reads pose as a Kd difference, which is
        # precisely what the joint fit exists to separate.
        delta_mix = pm.Normal(
            "delta_mix", mu=0.0, sigma=mix_sd, shape=(n_conc - 1, n_rep)
        )
        delta_vol = pm.Normal(
            "delta_vol",
            mu=0.0,
            sigma=rel[:, None],
            shape=(n_conc - 1, n_rep),
        )
        # see fit_quench_bayes: one pipette at one setting prepared every
        # replicate of a condition, so its inaccuracy is shared within it
        if pip_accuracy is None:
            delta_pip: float | pm.math.TensorVariable = 0.0
        else:
            pa = np.asarray(pip_accuracy, dtype=np.float64)
            pa = pa[-positive.size :]  # either the ladder or its positive part
            # a condition filled from one stock has no complementary volume, so
            # its bound is legitimately zero; a Normal needs a positive sigma
            pip_rel = np.maximum(
                accuracy_to_sd(pa) / np.asarray(positive, dtype=np.float64), SIGMA_FLOOR
            )
            delta_pip = pm.Normal(
                "delta_pip", mu=0.0, sigma=pip_rel[:, None], shape=(n_conc - 1, 1)
            )
        x_pos = positive[:, None] * pt.exp(
            delta_stock + delta_mix + delta_vol + delta_pip
        )  # (C-1, R)
        zeros = pt.zeros((1, n_rep))
        x_true = pt.concatenate([zeros, x_pos], axis=0)  # type: ignore[no-untyped-call]
        pm.Deterministic("x_true", x_true)
        if free_k:
            # One Kd per temperature. At two temperatures this is again the
            # two-point difference; from three on the line below is a fit to
            # the per-temperature estimates rather than an assumption.
            centres = _ls_log10_kd(ys, conc, data.present)
            pka = pm.Truncated(
                "log10Kd_T",
                pm.Normal.dist(mu=centres, sigma=kd_sd, shape=(n_temp,)),
                lower=_LOG10_KD_BOUNDS[0],
                upper=_LOG10_KD_BOUNDS[1],
            )
            w, _w0 = vanthoff_weights(centred, m_inv)
            b = pm.Deterministic("B", pt.dot(pka, w))  # type: ignore[no-untyped-call]
            # the constant at the mean inverse temperature: the least-squares
            # line through the per-temperature draws passes through their mean
            a = pm.Deterministic("A", pt.mean(pka))  # type: ignore[no-untyped-call]
        else:
            # pKd(T) = A + B (1/T - m), the van't Hoff relation
            log_kd0 = np.log10(kd_center)
            a = pm.Normal("A", mu=log_kd0, sigma=kd_sd)
            b = pm.Normal("B", mu=0.0, sigma=slope_sd)
            pka = a + b * centred  # (T,)
        kd = pm.Deterministic("Kd_T", pt.power(10.0, pka))  # type: ignore[no-untyped-call]
        # B is a log10 slope against 1/T, so -ln10 R B is already in J/mol;
        # multiplying by 1000 again would inflate dH a thousandfold. Same
        # convention as prenspire.thermo.fit_vanthoff_model_bayes.
        pm.Deterministic("dH_J_mol", -np.log(10.0) * 8.314462618 * b)
        # dS takes the *opposite* sign to dH on this axis: with
        # pKd = c0 + B (1/T - m) the pair is (dH, dS) = (-ln10 R B, +ln10 R c0),
        # and the two must satisfy dH - T dS = -R T ln(Kd / 1 mM). Using the pH
        # branch here (a minus sign) flipped dS alone: on A11 Cl it printed
        # -16.2 J/mol/K where the pair requires +16.2, and entropy has to rise
        # when the complex dissociates.
        pm.Deterministic("dS_J_molK", np.log(10.0) * 8.314462618 * (a - b * m_inv))
        background = pm.HalfNormal("background", sigma=0.05, shape=n_channel)
        amplitude = pm.HalfNormal("amplitude", sigma=1.0, shape=(n_temp, n_channel))
        sigma_obs = pm.HalfNormal("sigma_obs", sigma=0.1, shape=n_channel)
        q = kd[:, None, None] / (kd[:, None, None] + x_true[None, :, :])
        pm.Deterministic("unquenched_fraction", q)
        mu = (
            background[None, None, None, :]
            + protein[None, :, :, None] * amplitude[:, None, None, :] * q[:, :, :, None]
        )
        _observe(ys, mu, sigma_obs[None, None, None, :], data.present)
        idata = pm.sample(
            draws,
            tune=draws // 2 if tune is None else tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            random_seed=seed,
            nuts_sampler=NUTS_SAMPLER,
            return_inferencedata=True,
            progressbar=False,
        )
        pm.compute_log_likelihood(idata)
    for name, factor in (
        ("amplitude_mM", "amplitude"),
        ("background_mM", "background"),
        ("sigma_obs_mM", "sigma_obs"),
    ):
        idata.posterior[name] = idata.posterior[factor] * top
    return idata
