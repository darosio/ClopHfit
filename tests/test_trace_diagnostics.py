"""The sampler screen summarises the variables it was asked about, not lookalikes."""

from __future__ import annotations

import numpy as np
import xarray as xr

from clophfit.fitting.model_validation import trace_diagnostics
from clophfit.prenspire.runs.bayes_common import x_sigma_requests_fixed


def _trace() -> xr.DataTree:
    """Two variables: one well mixed, one deliberately split across chains."""
    rng = np.random.default_rng(0)
    chain = np.arange(2)[:, None]
    k = rng.normal(size=(2, 400))
    split = rng.normal(0.0, 1e-3, (2, 400)) + 3.0 * chain
    # ArviZ 1.x keeps the posterior in an xarray DataTree group; that object is
    # what az.summary and trace_diagnostics take
    return xr.DataTree.from_dict({
        "/posterior": xr.Dataset({
            "K_20.0": (("chain", "draw"), k),
            "x_true_NTT-A11_20.0_anchor": (("chain", "draw"), split),
        })
    })


def test_exact_names_do_not_sweep_in_lookalikes() -> None:
    """`"A"` must not summarise `amplitude_*` - which is how a clean K failed its screen.

    ArviZ's substring matching made the joint pH screen include every
    `amplitude_*` and `x_true_*_anchor` whenever the caller summarised `A`, so a
    well-mixed K could be reported as failing on an auxiliary variable.
    """
    trace = _trace()
    exact = trace_diagnostics(
        trace, summary_var_names=["K_20.0"], summary_filter_vars=None
    )
    # the old call used the intercept's name, "A", with substring matching
    like = trace_diagnostics(trace, summary_var_names=["A"], summary_filter_vars="like")
    # the exact summary sees only the mixed variable; substring matching on "A"
    # also catches `x_true_NTT-A11_20.0_anchor`, i.e. the sample name's capital
    # "A" dragged an auxiliary variable into the reported screen. That is what
    # made a clean K fail on the real plates
    assert exact["rhat_max"] < 1.05
    assert like["rhat_max"] > 1.2


def test_x_sigma_words_that_ask_for_a_fixed_axis() -> None:
    """`none`/`fixed`/`off` mean "leave the axis at the recorded values"."""
    for value in ("none", " fixed ", "OFF"):
        assert x_sigma_requests_fixed(value)
    for value in (None, "auto", "0.1"):
        assert not x_sigma_requests_fixed(value)
