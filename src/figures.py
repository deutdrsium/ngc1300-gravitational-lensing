"""Course-report figures from renders, measured radii, and exact geodesics."""

import numpy as np
from matplotlib.patches import Arc
from matplotlib.ticker import FixedLocator, FuncFormatter
from PIL import Image

from .physics import (CRITICAL_IMPACT, SOURCE_DISTANCE_PC, einstein_arcsec, exact_deflection,
                      second_order_deflection, weak_deflection)
from .science_style import (BLUE, DOUBLE_COLUMN, GREEN, ORANGE, SKY_BLUE, minor_ticks,
                            panel_label, photo_text, plt, save_figure, scale_bar)


def show_photo(ax, image, label, caption, width_arcsec, bar_arcsec):
    ax.imshow(image, interpolation="antialiased")
    ax.set_axis_off()
    panel_label(ax, label, photo=True)
    photo_text(ax, 0.958, 0.945, caption, ha="right", va="top", fontsize=8)
    scale_bar(ax, bar_arcsec, width_arcsec)


def image_grid(rows, cols, aspect, note):
    photo_height = DOUBLE_COLUMN * rows / cols / aspect
    height = photo_height + 0.19
    fig, axes = plt.subplots(rows, cols, figsize=(DOUBLE_COLUMN, height))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.992, bottom=0.20 / height, wspace=0.016, hspace=0.024)
    fig.text(0.015, 0.078 / height, note, fontsize=6.5, color="0.27", va="center")
    return fig, axes.ravel()


def read_photo(path):
    with Image.open(path) as photo:
        return np.asarray(photo)


def mass_label(mass):
    exponent = int(np.floor(np.log10(mass)))
    coefficient = mass / 10**exponent
    return rf"{coefficient:g}\times10^{{{exponent}}}" if coefficient != 1 else rf"10^{{{exponent}}}"


def angle_label(value):
    return rf"$\theta_\mathrm{{E}} = {value:.2f}$″"


def make_overview(directory, paths, cases, core_output, width_arcsec, zoom_width_arcsec):
    centered, off_axis, control = [cases[key] for key in ("centered", "off_axis", "control")]
    fig, axes = image_grid(2, 2, 6637 / 3787,
                           "Dark centers show remapped and extrapolated sky. Capture shadows are unresolved.")
    panels = [
        ("unlensed", "Unlensed NGC 1300", width_arcsec, 50),
        ("centered", f"Centered lens\n{angle_label(centered['theta_e_arcsec'])}", width_arcsec, 50),
        ("off_axis", f"Off-axis lens  ($u=0.15$)\n{angle_label(off_axis['theta_e_arcsec'])}", width_arcsec, 50),
        ("control_zoom", f"Halfway lens  ($D_\\mathrm{{L}}=9.35$ Mpc)\n"
                         f"{angle_label(control['theta_e_arcsec'])}", zoom_width_arcsec, 5),
    ]
    for ax, label, (key, caption, field, bar) in zip(axes, "ABCD", panels):
        show_photo(ax, read_photo(paths[key]), label, caption, field, bar)
    axes[0].plot(*core_output, marker="+", ms=9, mew=1.0, color=SKY_BLUE)
    return save_figure(fig, directory, "fig1_overview_comparison")


def make_series(directory, cases, center_output, image_scale, sweep):
    note = ("Dashed arcs mark the predicted Einstein radii. Dark centers show remapped and extrapolated sky."
            if sweep == "mass" else "Dark centers show remapped and extrapolated sky. Capture shadows are unresolved.")
    fig, axes = image_grid(2, 2, 6637 / 3787, note)
    for ax, label, case in zip(axes, "ABCD", cases):
        if sweep == "mass":
            parameter = rf"$M={mass_label(case['mass_solar'])}\,M_\odot$"
        else:
            parameter = rf"$D_\mathrm{{L}}={case['lens_distance_pc'] / 1000:g}$ kpc"
        angle = case["theta_e_arcsec"]
        image = read_photo(case["image_path"])
        show_photo(ax, image, label, f"{parameter}\n{angle_label(angle)}", image.shape[1] * image_scale, 50)
        if sweep == "mass":
            diameter = 2 * angle / image_scale
            ax.add_patch(Arc(center_output, diameter, diameter, theta1=16, theta2=84,
                             linestyle=(0, (3, 3)), lw=0.65, color=BLUE, alpha=0.65))
    stem = "fig2_mass_series" if sweep == "mass" else "fig3_distance_series"
    return save_figure(fig, directory, stem)


def make_scaling(directory, series_a, series_b, control):
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.95))
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.21, top=0.87, wspace=0.39)
    mass_ax, distance_ax = axes
    masses = np.geomspace(0.8e8, 1.13e10, 300)
    mass_ax.loglog(masses, einstein_arcsec(masses, 1e4), color=BLUE, lw=1.4,
                   label="Thin-lens theory")
    mass_ax.scatter([case["mass_solar"] for case in series_a],
                    [case["theta_e_measured_arcsec"] for case in series_a],
                    marker="o", s=28, ec=ORANGE, fc="white", linewidth=1.1, zorder=3, label="Rendered peak")
    mass_ax.set(xlabel=r"Lens mass $M$ ($M_\odot$)", ylabel=r"Einstein radius $\theta_\mathrm{E}$ (arcsec)")
    mass_ax.legend(loc="upper left", fontsize=7)
    residual = max(abs(case["theta_e_relative_error"]) for case in series_a) * 100
    mass_ax.text(0.97, 0.07, f"Maximum |residual| = {residual:.2f}%", transform=mass_ax.transAxes, ha="right")

    source_kpc = SOURCE_DISTANCE_PC / 1000
    distances = np.unique(np.r_[np.geomspace(1, source_kpc - 0.1, 500),
                                source_kpc * (1 - np.geomspace(1e-5, 0.25, 200))])
    distance_ax.loglog(distances, einstein_arcsec(1e9, distances * 1000), color=BLUE, lw=1.4,
                       label=r"$10^9\,M_\odot$ theory")
    distant = distances[distances > 200]
    distance_ax.loglog(distant, einstein_arcsec(1e10, distant * 1000), color=GREEN, lw=1.4, ls="--",
                       label=r"$10^{10}\,M_\odot$ theory")
    distance_ax.loglog(distant, einstein_arcsec(1e10, distant * 1000, np.inf),
                       color="0.48", lw=1.1, ls=":", label=r"Distant-source limit ($10^{10}\,M_\odot$)")
    distance_ax.axvline(source_kpc, color="0.5", lw=0.6, zorder=0)
    distance_ax.scatter([case["lens_distance_pc"] / 1000 for case in series_b],
                        [case["theta_e_measured_arcsec"] for case in series_b],
                        marker="o", s=28, ec=ORANGE, fc="white", linewidth=1.1, zorder=3,
                        label=r"Rendered peaks ($10^9\,M_\odot$)")
    distance_ax.scatter(control["lens_distance_pc"] / 1000, control["theta_e_measured_arcsec"],
                        marker="D", s=24, ec=GREEN, fc="white", linewidth=1.1, zorder=3,
                        label="Rendered halfway lens")
    distance_ax.set(xlabel=r"Lens distance $D_\mathrm{L}$ (kpc)", ylim=(0.19, 145),
                    ylabel=r"Einstein radius $\theta_\mathrm{E}$ (arcsec)")
    distance_ax.annotate(r"$D_\mathrm{S}$", (source_kpc, 100), xytext=(-3, 0),
                         textcoords="offset points", ha="right", va="center", color="0.35")
    distance_ax.legend(loc="lower left", fontsize=6.65)
    for ax, label in zip(axes, "AB"):
        panel_label(ax, label)
    return save_figure(fig, directory, "fig4_scaling_validation")


def make_gr(directory, impact_bounds):
    impact = np.geomspace(2.6, 1e6, 360)
    exact = np.array([exact_deflection(ratio) for ratio in impact])
    weak, second = weak_deflection(impact), second_order_deflection(impact)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.82))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.21, top=0.87, wspace=0.40)
    deflection, error = axes
    for values, color, linestyle, label in [
        (exact, "black", "-", "Exact Schwarzschild"),
        (weak, BLUE, "--", r"Weak field ($2r_\mathrm{s}/b$)"),
        (second, ORANGE, ":", "Second order"),
    ]:
        deflection.loglog(impact, values, color=color, ls=linestyle, lw=1.4, label=label)
    deflection.axvline(CRITICAL_IMPACT, color="0.5", lw=0.8)
    deflection.annotate(r"$b_\mathrm{c}/r_\mathrm{s}=2.598$", (CRITICAL_IMPACT, 4.4), xytext=(5, 0),
                        textcoords="offset points", ha="left", va="top", fontsize=7)
    deflection.set_ylabel(r"Deflection angle $\alpha$ (rad)")
    deflection.legend(loc="lower left", fontsize=7)
    error.loglog(impact, np.abs(exact - weak) / exact, color=BLUE, lw=1.4)
    error.axvspan(*impact_bounds, color=SKY_BLUE, alpha=0.28)
    error.set_ylabel("Relative weak-field error")
    error.text(np.sqrt(np.prod(impact_bounds)), 0.44, r"NGC 1300" "\n" r"at $\theta_\mathrm{E}$",
               ha="center", va="top", fontsize=7)
    for ax, label in zip(axes, "AB"):
        ax.set(xlabel=r"Impact parameter $b/r_\mathrm{s}$", xlim=(2.3, 1.2e6))
        ax.xaxis.set_major_locator(FixedLocator([10, 100, 1e3, 1e4, 1e5, 1e6]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: rf"$10^{{{int(np.log10(value))}}}$"))
        minor_ticks(ax)
        panel_label(ax, label)
    return save_figure(fig, directory, "fig5_gr_accuracy")


def make_transit(directory, frames, keyframes, width_arcsec):
    fig, axes = image_grid(2, 3, 16 / 9,
                           "Dark centers show remapped and extrapolated sky. The capture shadow is unresolved.")
    for ax, label, image, info in zip(axes, "ABCDEF", frames, keyframes):
        caption = f"$t={info['time_s']:.2f}$ s\n$u={info['offset_einstein']:.2f}$"
        show_photo(ax, image, label, caption, width_arcsec, 50)
    return save_figure(fig, directory, "fig6_transit_sequence")
