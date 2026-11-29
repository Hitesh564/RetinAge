"""One figure style for every stage (static PNGs for the report).

Colours follow a validated categorical order (fixed slots, never cycled), a blue<->red diverging pair
with a gray midpoint, and recessive axes/grids. Text is always ink-coloured, never series-coloured.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: stages run from the CLI and on the cluster
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical slots, in order. Scatter-type plots use at most the first three.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, AQUA = SERIES[:3]
DIVERGING = LinearSegmentedColormap.from_list("rag_div", ["#2a78d6", "#f0efec", "#e34948"])

_STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "legend.labelcolor": INK_2,
    "lines.linewidth": 2.0,
    "font.size": 9.5,
    "font.family": "sans-serif",
    "text.color": INK,
}


def apply_style() -> None:
    plt.rcParams.update(_STYLE)


def save(fig: plt.Figure, path: str | Path, dpi: int = 160) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def footnote(fig: plt.Figure, text: str) -> None:
    """Small muted source/caveat line under the figure."""
    fig.text(0.01, -0.02, text, ha="left", va="top", fontsize=7.5, color=MUTED)
