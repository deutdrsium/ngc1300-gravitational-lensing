"""Shared typography, dimensions and annotation primitives for the figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.ticker import AutoMinorLocator

SINGLE_COLUMN = 3.54
DOUBLE_COLUMN = 7.20
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
SKY_BLUE = "#56B4E9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "savefig.dpi": 300,
})


def panel_label(ax, label, photo=False):
    if photo:
        photo_text(ax, 0.035, 0.95, label, fontsize=11, fontweight="bold", va="top")
    else:
        ax.text(-0.13, 1.055, label, transform=ax.transAxes, fontsize=10, fontweight="bold")


def photo_text(ax, x, y, text, **kwargs):
    ax.text(x, y, text, transform=ax.transAxes, color="white",
            path_effects=[effects.withStroke(linewidth=1.5, foreground="black", alpha=0.85)],
            **kwargs)


def scale_bar(ax, arcsec, image_width_arcsec):
    fraction = arcsec / image_width_arcsec
    left, y = 0.045, 0.08
    ax.plot([left, left + fraction], [y, y], transform=ax.transAxes, color="white", lw=1.1,
            path_effects=[effects.withStroke(linewidth=2.4, foreground="black", alpha=0.85)])
    photo_text(ax, left + fraction / 2, y + 0.018, f"{arcsec:g}″", ha="center", va="bottom")


def minor_ticks(ax):
    if ax.get_xscale() == "linear":
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if ax.get_yscale() == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator())


def save_figure(fig, directory, stem):
    paths = [Path(directory) / f"{stem}.{suffix}" for suffix in ("pdf", "png")]
    for path in paths:
        fig.savefig(path)
    plt.close(fig)
    return paths
