"""Generate the static renders, publication figures, transit videos and metrics."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .figures import make_gr, make_overview, make_scaling, make_series, make_transit
from .lensing import SKY_SEED, SSAA, Renderer, View, cutoff_radii, estimate_sky, find_core, measure_ring
from .physics import (ARCSEC_PER_RAD, CRITICAL_IMPACT, G, PIXEL_SCALE, SOLAR_GM, SOLAR_MASS_KG,
                      SOURCE_DISTANCE_PC, c, einstein_arcsec, exact_deflection, parsec,
                      schwarzschild_radius_m, second_order_deflection, shadow_arcsec, weak_deflection)
from .video import render_transit

PROJECT = Path(__file__).resolve().parents[1]
IMAGE_NAME = "NGC_1300_I_GRB_HST2005.jpg"
CREDIT = "NASA, ESA, and The Hubble Heritage Team (STScI/AURA)"
STATIC_WIDTH = 2400


def save_image(image, path):
    Image.fromarray(image).save(path, compress_level=4)
    return path


def static_case(renderer, center, mass, distance, path, measure=True):
    theta = float(einstein_arcsec(mass, distance))
    native_px = theta / PIXEL_SCALE
    image = renderer.render(center, native_px)
    save_image(image, path)
    image_scale = PIXEL_SCALE * renderer.view.step
    shadow = shadow_arcsec(mass, distance)
    rs_m = schwarzschild_radius_m(mass)
    impact_rs = theta / ARCSEC_PER_RAD * distance * parsec / rs_m
    exact = exact_deflection(impact_rs)
    cutoff = cutoff_radii(center, renderer.source.shape, native_px)
    result = {
        "mass_solar": mass, "lens_distance_pc": distance, "lens_source_distance_pc": SOURCE_DISTANCE_PC - distance,
        "lens_center_native_px": list(center), "image_path": str(path),
        "theta_e_arcsec": theta, "theta_e_native_px": native_px, "theta_e_rendered_px": theta / image_scale,
        "schwarzschild_radius_m": rs_m, "theta_shadow_arcsec": shadow,
        "theta_shadow_native_px": shadow / PIXEL_SCALE, "theta_shadow_rendered_px": shadow / image_scale,
        "border_cutoff_native_px": cutoff,
        "border_cutoff_arcsec": {key: value * PIXEL_SCALE for key, value in cutoff.items()},
        "border_cutoff_rendered_px": {key: value / renderer.view.step for key, value in cutoff.items()},
        "impact_at_einstein_radius_rs": impact_rs,
        "gr_weak_relative_error_at_einstein_radius": float((exact - weak_deflection(impact_rs)) / exact),
        "gr_second_order_relative_error_at_einstein_radius": float(
            (exact - second_order_deflection(impact_rs)) / exact),
    }
    if measure:
        measured_px = measure_ring(image, renderer.view.image_position(center), theta / image_scale)
        measured = measured_px * image_scale
        result.update(theta_e_measured_arcsec=measured, theta_e_measured_rendered_px=measured_px,
                      theta_e_relative_error=measured / theta - 1)
        print(f"  {path.stem}: {measured:7.3f}″ measured, {theta:7.3f}″ theoretical", flush=True)
    return result


def static_images(source, core, sky_mean, sky_std, directory):
    height, width = source.shape[:2]
    view = View.centered(STATIC_WIDTH, round(STATIC_WIDTH * height / width), width, height)
    renderer = Renderer(source, view, sky_mean, sky_std)
    paths = {"unlensed": save_image(renderer.render(core, 0), directory / "ngc1300_unlensed.png")}
    cases = {"centered": static_case(renderer, core, 2e9, 1e4, directory / "overview_centered.png")}
    offset = 0.15 * cases["centered"]["theta_e_native_px"]
    off_axis = (core[0] + offset, core[1])
    cases["off_axis"] = static_case(renderer, off_axis, 2e9, 1e4, directory / "overview_off_axis.png",
                                    measure=False)
    cases["off_axis"]["offset_einstein"] = 0.15
    cases["control"] = static_case(renderer, core, 1e10, SOURCE_DISTANCE_PC / 2,
                                  directory / "intergalactic_control.png")
    series_a = [static_case(renderer, core, mass, 1e4, directory / f"series_a_mass_{mass:.0e}.png")
                for mass in (1e8, 1e9, 4e9, 9e9)]
    series_b = [static_case(renderer, core, 1e9, distance, directory / f"series_b_distance_{distance / 1000:g}kpc.png")
                for distance in (1.5e3, 5e3, 20e3, 80e3)]
    del renderer

    zoom = View.centered(1200, 685, 42 / PIXEL_SCALE, 42 / PIXEL_SCALE * height / width, core)
    zoom_renderer = Renderer(source, zoom, sky_mean, sky_std)
    paths["control_zoom"] = save_image(zoom_renderer.render(core, cases["control"]["theta_e_native_px"]),
                                       directory / "intergalactic_control_zoom.png")
    paths.update({key: Path(case["image_path"]) for key, case in cases.items()})
    return paths, cases, series_a, series_b, view, zoom


def gr_metrics(cases):
    impacts = [case["impact_at_einstein_radius_rs"] for case in cases]
    errors = [case["gr_weak_relative_error_at_einstein_radius"] for case in cases]
    second_errors = [case["gr_second_order_relative_error_at_einstein_radius"] for case in cases]
    reference = 1e6
    exact_reference = exact_deflection(reference)
    return {
        "critical_impact_rs": CRITICAL_IMPACT, "figure_impact_range_rs": [2.6, 1e6],
        "diagnostic_radius": "Einstein radius of each simulated lens",
        "ring_impact_range_rs": [min(impacts), max(impacts)],
        "ring_weak_relative_error_range": [min(errors), max(errors)],
        "ring_second_order_relative_error_range": [min(second_errors), max(second_errors)],
        "weak_relative_error_at_1e4_rs": float(1 - weak_deflection(1e4) / exact_deflection(1e4)),
        "exact_deflection_at_1e6_rs_rad": exact_reference,
        "exact_minus_second_order_at_1e6_rs_rad": float(exact_reference - second_order_deflection(reference)),
    }


def run(image_path, output):
    start = perf_counter()
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise FileNotFoundError(f"{tool} must be installed and on PATH.")
    images, figures, videos = [output / name for name in ("images", "figures", "videos")]
    for directory in (images, figures, videos):
        directory.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(16)
    with Image.open(image_path) as input_image:
        source = np.asarray(input_image.convert("RGB"))
    core = find_core(source)
    sky_mean, sky_std = estimate_sky(source)
    height, width = source.shape[:2]

    print("Rendering static lens cases", flush=True)
    paths, cases, series_a, series_b, view, zoom = static_images(source, core, sky_mean, sky_std, images)
    gr = gr_metrics([*cases.values(), *series_a, *series_b])
    image_scale = PIXEL_SCALE * view.step
    core_output = view.image_position(core)
    print("Building the static and quantitative figures", flush=True)
    figure_paths = [
        *make_overview(figures, paths, cases, core_output, view.width * image_scale,
                       zoom.width * zoom.step * PIXEL_SCALE),
        *make_series(figures, series_a, core_output, image_scale, "mass"),
        *make_series(figures, series_b, core_output, image_scale, "distance"),
        *make_scaling(figures, series_a, series_b, cases["control"]),
        *make_gr(figures, gr["ring_impact_range_rs"]),
    ]

    print("Rendering the 300-frame transit", flush=True)
    keyframes, video = render_transit(videos, source, core, sky_mean, sky_std, cases["centered"])
    figure_paths.extend(make_transit(figures, keyframes, video["keyframes"], video["fov_arcsec"][0]))
    image_paths = [str(path) for path in paths.values()] + [case["image_path"] for case in series_a + series_b]
    artifact_paths = image_paths + [str(path) for path in figure_paths] + [video["clean_path"], video["annotated_path"]]
    for path in map(Path, artifact_paths):
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Missing or empty artifact: {path}")
    metrics_path = output / "metrics.json"
    metrics = {
        "constants": {
            "G_m3_kg_s2": G, "c_m_s": c, "solar_gm_m3_s2": SOLAR_GM,
            "solar_mass_kg": SOLAR_MASS_KG, "parsec_m": parsec, "arcsec_per_radian": ARCSEC_PER_RAD,
        },
        "source": {
            "path": str(image_path), "name": "NGC 1300", "credit": CREDIT, "format": "JPEG",
            "width_px": width, "height_px": height, "mode": "RGB", "bits_per_pixel": 24,
            "pixel_scale_arcsec": PIXEL_SCALE, "fov_arcsec": [width * PIXEL_SCALE, height * PIXEL_SCALE],
            "distance_pc": SOURCE_DISTANCE_PC, "redshift": 0.00526, "core_native_px": list(core),
            "core_static_rendered_px": list(core_output),
        },
        "rendering": {
            "interpolation": "OpenCV INTER_CUBIC", "supersampling_per_axis": SSAA,
            "static_width_px": view.width, "static_height_px": view.height,
            "static_arcsec_per_pixel": image_scale, "control_zoom_width_arcsec": zoom.width * zoom.step * PIXEL_SCALE,
            "sky_seed": SKY_SEED, "sky_mean_rgb_8bit": sky_mean.tolist(), "sky_std_rgb_8bit": sky_std.tolist(),
            "ring_measurement": "Azimuthal mean of rendered RGB luminance, 0.5 px bins and local quadratic peak",
        },
        "series_a": series_a, "series_b": series_b, "control": cases["control"],
        "overview_centered": cases["centered"], "overview_off_axis": cases["off_axis"],
        "max_ring_abs_relative_error": max(abs(case["theta_e_relative_error"])
                                           for case in [*series_a, *series_b, cases["control"], cases["centered"]]),
        "gr_validation": gr, "video": video, "total_render_time_s": perf_counter() - start,
        "output_paths": {
            "images": image_paths, "figures": [str(path) for path in figure_paths],
            "videos": [video["clean_path"], video["annotated_path"]], "metrics": str(metrics_path),
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                            encoding="utf-8")
    print(f"Wrote {len(artifact_paths) + 1} artifacts under {output}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Override the Hubble JPEG path.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs")
    args = parser.parse_args()
    image_path = args.source or PROJECT / "data" / IMAGE_NAME
    if not image_path.is_file():
        parser.error(
            f"Source image not found at {image_path}. "
            "Place NGC_1300_I_GRB_HST2005.jpg under data/ or pass --source <path>."
        )
    run(image_path.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
