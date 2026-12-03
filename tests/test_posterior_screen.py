"""The interval screen gates posterior intervals, tree depth is a separate warning."""

from __future__ import annotations

from clophfit.prenspire.runs.bayes_common import (
    posterior_interval_pass,
    posterior_screen,
)


def test_max_tree_depth_warning_does_not_fail_interval_policy() -> None:
    """The interval policy uses four diagnostics; tree depth is reported separately."""
    diag = {
        "n_divergences": 0,
        "rhat_max": 1.004,
        "ess_bulk_min": 1200.0,
        "bfmi": 0.85,
        "reached_max_treedepth_frac": 0.998,
    }
    assert posterior_interval_pass(diag)
    warning = posterior_screen(diag)
    assert "sampler warning" in warning
    assert "interval screen failed" not in warning


def test_missing_or_failed_interval_diagnostic_fails_closed() -> None:
    """An interval is not marked reportable when any required diagnostic fails or is absent."""
    passing = {
        "n_divergences": 0,
        "rhat_max": 1.004,
        "ess_bulk_min": 1200.0,
        "bfmi": 0.85,
    }
    assert posterior_interval_pass(passing)
    for key, value in (
        ("n_divergences", 1),
        ("rhat_max", 1.01),
        ("ess_bulk_min", 400.0),
        ("bfmi", 0.3),
    ):
        failed = {**passing, key: value}
        assert not posterior_interval_pass(failed), key
    incomplete = {key: value for key, value in passing.items() if key != "bfmi"}
    assert not posterior_interval_pass(incomplete)
