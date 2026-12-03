"""Tests for shared EnSpire chloride plot styling."""

from __future__ import annotations

import numpy as np
import pytest

from clophfit.prenspire.plot_style import (
    CL_ZERO_AT,
    cl_colors,
    displayed_cl,
    ligand_grid,
)


def test_chloride_colors_follow_ascending_level_not_input_order() -> None:
    """Palette colors follow concentration order regardless of input order."""
    levels = np.array([0.0, 5.0, 20.0, 100.0])
    ordered = cl_colors(levels)
    shuffled = cl_colors(np.array([20.0, 0.0, 100.0, 5.0]))

    assert shuffled == (ordered[2], ordered[0], ordered[3], ordered[1])
    assert len(set(ordered)) == len(levels)


def test_zero_chloride_has_a_log_axis_display_position() -> None:
    """Zero ligand is drawn at the configured positive log-axis position."""
    assert CL_ZERO_AT == 0.5
    assert displayed_cl(np.array([0.0, 5.0])).tolist() == [0.5, 5.0]
    assert ligand_grid(np.array([0.0, 5.0]))[0] == pytest.approx(0.5)
