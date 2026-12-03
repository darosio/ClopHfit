"""Shared visual conventions for EnSpire chloride titrations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.colors import to_rgba

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

CL_ZERO_AT = 0.5

#: Draw colour per direct readout band (e.g. `exc_anionic`, `em_exc420`).
BAND_COLORS: dict[str, str] = {
    "exc_anionic": "#4c72b0",
    "em_exc420": "#20a387",
}

_CL_COLORS = (
    "#b5d49a",
    "#8fc48f",
    "#62b28b",
    "#409e91",
    "#2c8799",
    "#277295",
    "#285b89",
    "#294477",
    "#252f63",
)


def cl_colors(values: ArrayLike) -> tuple[tuple[float, float, float, float], ...]:
    """Map ascending unique chloride levels onto the reference palette."""
    levels = np.unique(np.asarray(values, dtype=float))
    if levels.size == 1:
        indices = np.array([len(_CL_COLORS) // 2])
    else:
        indices = np.rint(np.linspace(0, len(_CL_COLORS) - 1, levels.size)).astype(int)
    by_level = {
        level: to_rgba(_CL_COLORS[index])
        for level, index in zip(levels, indices, strict=True)
    }
    return tuple(by_level[value] for value in np.asarray(values, dtype=float))


def displayed_cl(values: np.ndarray) -> np.ndarray:
    """Replace true zero by its display-only position on a logarithmic axis."""
    return np.where(np.asarray(values, dtype=float) == 0, CL_ZERO_AT, values)


def ligand_grid(values: np.ndarray, *, n: int = 200) -> np.ndarray:
    """Log-spaced curve grid from the display position for zero through the data."""
    positive = np.asarray(values, dtype=float)
    positive = positive[positive > 0]
    high = max(float(positive.max()) * 1.3, CL_ZERO_AT * 2)
    return np.geomspace(CL_ZERO_AT, high, n)


def style_ligand_axis(ax: object) -> None:
    """Use a logarithmic concentration axis whose left edge includes displayed zero."""
    ax.set_xscale("log")  # type: ignore[attr-defined]
    ax.set_xlim(left=CL_ZERO_AT / 1.5)  # type: ignore[attr-defined]
