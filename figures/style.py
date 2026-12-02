"""Shared figure style: Okabe-Ito colour-blind-safe palette, small fonts, recessive axes.

Every figure script imports this, so changing a colour or font here changes all figures.
Colours are assigned by role (fixed per entity across figures), never cycled.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                        # repository root
RES = ROOT / "results"
DATA = ROOT / "data"
OUT = Path(os.environ.get("FIG_OUT", HERE))   # figures are written next to their scripts (FIG_OUT overrides)

# Okabe & Ito (2008)
BLUE, ORANGE, GREEN, PURPLE, VERMIL, SKY, YELLOW = (
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442")
INK, INK2, GRAY, LIGHT, GRID = "#1f1f1f", "#5c5c5c", "#9a9a9a", "#d4d4d4", "#ececec"

# fixed colour per parameter that runs to a limit (used in figs 1, 2, 5)
PARAM_COL = {"Xud": BLUE, "Zw": ORANGE, "CD2": GREEN, "T2n": VERMIL, "K2n": PURPLE, "Yv": SKY}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "font.family": "sans-serif",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.6,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, letter, x=-0.02, y=1.02, fontsize=9):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=fontsize,
            fontweight="bold", color=INK)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    print("wrote", OUT / f"{name}.png")
