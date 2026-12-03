"""Enthalpy and entropy from a set of per-temperature equilibrium constants.

A joint fit across temperatures can describe the constants in two ways:

- one van't Hoff line, ``log10 K(T) = A + B (u - m)`` with ``u = 1/T`` (or
  ``1000/T``), two parameters for the whole set;
- one free constant per temperature, with ``dH`` and ``dS`` derived from those
  draws afterwards.

The second is what this module supports. At two temperatures it is
exactly the two-point difference - two constants in, two parameters out, no
constraint given up - and at three or more it is an ordinary least-squares line
through the per-temperature estimates, so the line's own misfit is visible and
can be tested instead of being assumed. At one temperature the slope does not
exist and the algebra below raises.

Sign and units are the trap this module exists to centralise: the fitted
constant is a pKa on the pH axis and a Kd in mM on the chloride axis, so the
same two-point difference carries opposite signs and the tabulated dH of the two
families have opposite sign conventions (see ``wiki/subsystems/dh-conventions``
on the manuscript side). Both are applied here, once:

=========  ==================  ==============================
axis       fitted constant     ``dH``
=========  ==================  ==============================
pH         pKa                 ``+ln10 R d(pKa)/d(1/T)``
chloride   pKd = log10(Kd/mM)  ``-ln10 R d(pKd)/d(1/T)``
=========  ==================  ==============================

``scale`` carries the coordinate's unit - 1000 when the caller works in
``1000/T``, 1 when it works in ``1/T`` - because forgetting it is a factor of a
thousand in J/mol. ``dS`` is the zero-coordinate intercept of the line, so it
carries no scale factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import chi2 as chi2_dist

if TYPE_CHECKING:
    from clophfit.clophfit_types import ArrayF

#: Molar gas constant, J mol-1 K-1.
R_GAS = 8.314462618
#: Fewest temperatures at which a van't Hoff line is a testable claim rather
#: than the same two-parameter model written another way. At two temperatures
#: the line and the pair of free constants are the same fit; from three on the
#: line leaves residuals, and with four or more those residuals have degrees of
#: freedom to be tested against.
LINE_TEST_TEMPS = 3


def vanthoff_weights(
    centred: ArrayF,
    mean_coordinate: float,
) -> tuple[ArrayF, ArrayF]:
    """Least-squares weights of a slope and of a zero-coordinate intercept.

    With ``u`` zero-centred, the line ``k = A + B u`` through n points has
    ``B = sum(u_i k_i) / sum(u_i^2)`` and its intercept at the *uncentred*
    coordinate origin is ``c0 = A - B m`` with ``m`` the centre. Both are linear
    in the ``k`` draws, so they are returned as one vector each and can be
    applied to a whole posterior at once - or to the symbolic draws inside a
    PyMC model, which is why they are plain numbers.

    Parameters
    ----------
    centred : ArrayF
        ``(n_temp,)`` coordinates with their mean already subtracted.
    mean_coordinate : float
        The mean that was subtracted, in the coordinate's own unit.

    Returns
    -------
    tuple[ArrayF, ArrayF]
        ``(w, w0)`` with ``slope = w @ k`` and ``intercept = w0 @ k``.

    Raises
    ------
    ValueError
        With fewer than two temperatures, or when the coordinates cannot define
        a line (a single repeated temperature).
    """
    u = np.asarray(centred, dtype=np.float64)
    if u.size < 2:  # ruff: ignore[magic-value-comparison] - one point has no slope
        msg = "a van't Hoff slope needs at least two temperatures"
        raise ValueError(msg)
    sxx = float(u @ u)
    if not np.isfinite(sxx) or sxx <= 0.0:
        msg = "the temperatures coincide; their inverse values cannot define a slope"
        raise ValueError(msg)
    w = u / sxx
    w0 = np.full(u.shape, 1.0 / u.size, dtype=np.float64) - w * float(mean_coordinate)
    return w, w0


def vanthoff_thermo(
    k_log10: ArrayF,
    *,
    centred: ArrayF,
    mean_coordinate: float,
    is_ph: bool,
    scale: float = 1.0,
) -> tuple[ArrayF, ArrayF, ArrayF, ArrayF]:
    """Slope, intercept, dH and dS from per-temperature log10-K draws.

    Parameters
    ----------
    k_log10 : ArrayF
        ``(..., n_temp)`` draws of the fitted constant in log10 units: pKa on
        the pH axis, ``log10(Kd/mM)`` on the chloride axis.
    centred : ArrayF
        ``(n_temp,)`` inverse temperatures with their mean subtracted.
    mean_coordinate : float
        The subtracted mean, in the caller's unit (``1/T`` or ``1000/T``).
    is_ph : bool
        Which axis the constant belongs to; it sets the sign of both derived
        quantities.
    scale : float
        ``1000`` when ``centred`` is in ``1000/T``, ``1`` when it is in ``1/T``.
        It multiplies the slope only, never the intercept.

    Returns
    -------
    tuple[ArrayF, ArrayF, ArrayF, ArrayF]
        ``(slope, intercept, dH_J_mol, dS_J_molK)``, each with the shape of
        ``k_log10`` without its last axis.

    Raises
    ------
    ValueError
        With fewer than two temperatures, a degenerate coordinate, or draws
        whose last axis does not match the coordinate.
    """
    k = np.asarray(k_log10, dtype=np.float64)
    w, w0 = vanthoff_weights(centred, mean_coordinate)
    if k.shape[-1] != w.size:
        msg = f"k_log10 has {k.shape[-1]} temperatures for {w.size} coordinates"
        raise ValueError(msg)
    sign = 1.0 if is_ph else -1.0
    ln10_r = math.log(10.0) * R_GAS
    slope = k @ w
    intercept = k @ w0
    return (
        np.asarray(slope, dtype=np.float64),
        np.asarray(intercept, dtype=np.float64),
        np.asarray(sign * ln10_r * float(scale) * slope, dtype=np.float64),
        np.asarray(-sign * ln10_r * intercept, dtype=np.float64),
    )


@dataclass(frozen=True)
class Linearity:
    """The van't Hoff line through measured per-temperature constants, and its test.

    Attributes
    ----------
    dh_j_mol : float
        Enthalpy from the weighted slope, in J/mol, with the axis's sign.
    dh_sd_j_mol : float
        Standard error of ``dh_j_mol`` from the weights alone. It says how well
        the slope is pinned by the supplied intervals; it is not a test of the
        line, which is what ``chi2_p`` is for.
    intercept : float
        The zero-coordinate intercept, in the constants' own units.
    chi2 : float
        Chi-square of the residuals about the line, ``sum w (k - line)^2``.
    dof : int
        ``n - 2``: a line through n points leaves n - 2 degrees of freedom.
    p : float
        Survival function of ``chi2`` at ``dof``. A small value means the
        points are not on a line within their intervals, so the relation does
        not hold and dH is not a single enthalpy.
    """

    dh_j_mol: float
    dh_sd_j_mol: float
    intercept: float
    chi2: float
    dof: int
    p: float


def vanthoff_linearity(
    k_log10: ArrayF,
    sd_log10: ArrayF,
    temperature_c: ArrayF,
    *,
    is_ph: bool,
    scale: float = 1.0,
) -> Linearity:
    """Fit and test a van't Hoff line through measured per-temperature constants.

    The companion of :func:`vanthoff_thermo`: there the constants are posterior
    draws and the line is derived draw by draw; here they are the reported
    estimates with their own uncertainties, and the question is whether the
    relation holds at all. With n temperatures the line leaves n - 2 degrees of
    freedom, so at n >= 4 the residuals can be tested rather than assumed -
    at n = 2 the test is vacuous and the function raises.

    Parameters
    ----------
    k_log10 : ArrayF
        ``(n_temp,)`` constants in log10 units: pKa on the pH axis,
        ``log10(Kd/mM)`` on the chloride axis.
    sd_log10 : ArrayF
        ``(n_temp,)`` standard deviations of the same constants, in the same
        units. They set the weights, so two temperatures reported to very
        different precision do not count equally.
    temperature_c : ArrayF
        ``(n_temp,)`` temperatures in degrees Celsius, as the notes record them.
    is_ph : bool
        Which axis the constants belong to; it sets the sign of dH.
    scale : float
        ``1000`` if the caller wants dH per unit ``1000/T`` (no: the coordinate
        here is always ``1/T``, so this scales the slope's unit only), ``1``
        otherwise.

    Returns
    -------
    Linearity
        dH and its standard error, the intercept, ``chi2``, its degrees of
        freedom and its p-value.

    Raises
    ------
    ValueError
        With fewer than three temperatures, or with shapes that disagree.
    """
    k = np.asarray(k_log10, dtype=np.float64)
    sd = np.asarray(sd_log10, dtype=np.float64)
    temp = np.asarray(temperature_c, dtype=np.float64)
    if not (k.size == sd.size == temp.size):
        msg = (
            f"k, sd and temperature differ in length: {k.size}, {sd.size}, {temp.size}"
        )
        raise ValueError(msg)
    if k.size < LINE_TEST_TEMPS:
        msg = (
            "a van't Hoff line needs at least three temperatures to leave a "
            f"residual to test (got {k.size})"
        )
        raise ValueError(msg)
    if np.any(sd <= 0.0) or not np.all(np.isfinite(sd)):
        msg = "every constant needs a positive, finite standard deviation"
        raise ValueError(msg)
    inv = 1.0 / (temp + 273.15)
    w = 1.0 / sd**2
    sw = float(np.sum(w))
    mean_u = float(np.sum(w * inv) / sw)
    mean_k = float(np.sum(w * k) / sw)
    sxx = float(np.sum(w * (inv - mean_u) ** 2))
    if sxx <= 0.0:
        msg = "the temperatures coincide; their inverse values cannot define a slope"
        raise ValueError(msg)
    slope = float(np.sum(w * (inv - mean_u) * (k - mean_k)) / sxx)
    intercept = mean_k - slope * mean_u
    resid = k - (intercept + slope * inv)
    chi2 = float(np.sum(w * resid**2))
    dof = int(k.size - 2)
    sign = 1.0 if is_ph else -1.0
    dh = sign * math.log(10.0) * R_GAS * float(scale) * slope
    dh_sd = math.log(10.0) * R_GAS * float(scale) / math.sqrt(sxx)
    return Linearity(
        dh_j_mol=dh,
        dh_sd_j_mol=dh_sd,
        intercept=intercept,
        chi2=chi2,
        dof=dof,
        p=float(chi2_dist.sf(chi2, dof)),
    )


__all__ = [
    "LINE_TEST_TEMPS",
    "R_GAS",
    "vanthoff_linearity",
    "vanthoff_thermo",
    "vanthoff_weights",
]
