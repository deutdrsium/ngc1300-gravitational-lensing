import numpy as np
import pytest

from src.lensing import Renderer, View, cutoff_radii, measure_ring
from src.physics import (CRITICAL_IMPACT, PIXEL_SCALE, SOURCE_DISTANCE_PC, einstein_arcsec, exact_deflection,
                         second_order_deflection, shadow_arcsec, weak_deflection)
from src.video import FRAMES, MINIMUM_OFFSET, transit_positions


def test_einstein_angle():
    coefficient = einstein_arcsec(1, 1)
    assert coefficient == pytest.approx(0.09024, abs=1e-5)
    halfway = SOURCE_DISTANCE_PC / 2
    assert einstein_arcsec(1e10, halfway) == pytest.approx(2.087, abs=0.001)
    assert einstein_arcsec(1e10, halfway) / einstein_arcsec(1e10, halfway, np.inf) == pytest.approx(2**-0.5)
    assert shadow_arcsec(2e9, 1e4) == pytest.approx(0.01026, abs=0.00002)


def test_zero_mass_matches_source():
    rows, cols = np.indices((61, 61))
    image = np.stack([2 * rows + 30, 2 * cols + 40, rows + cols + 20], axis=-1).astype(np.uint8)
    view = View.centered(61, 61, 61, 61)
    result = Renderer(image, view, np.zeros(3), np.zeros(3)).render((30, 30), 0)
    assert np.max(np.abs(image.astype(int) - result)) <= 1


def test_radial_symmetry_and_measured_gaussian_peak():
    rows, cols = np.indices((201, 201))
    profile = 30 + 192 * np.exp(-((rows - 100)**2 + (cols - 100)**2) / (2 * 6**2))
    source = np.repeat(np.rint(profile).astype(np.uint8)[..., None], 3, axis=2)
    view = View.centered(201, 201, 201, 201)
    image = Renderer(source, view, np.full(3, 30), np.zeros(3)).render((100, 100), 40)
    assert np.max(np.abs(image.astype(int) - np.rot90(image))) <= 1
    assert measure_ring(image, (100, 100), 42) == pytest.approx(40, abs=0.35)
    assert image[100, 140, 0] == pytest.approx(222, abs=3)


def test_uniform_surface_brightness():
    source = np.full((81, 81, 3), [90, 112, 135], dtype=np.uint8)
    view = View.centered(81, 81, 81, 81)
    image = Renderer(source, view, [90, 112, 135], np.zeros(3)).render((40, 40), 24)
    np.testing.assert_array_equal(image, source)


def test_outside_rays_get_deterministic_sky_and_report_cutoff():
    source = np.full((81, 81, 3), 155, dtype=np.uint8)
    view = View.centered(81, 81, 81, 81)
    sky = np.array([15, 20, 25])
    renderer = Renderer(source, view, sky, np.ones(3))
    first = renderer.render((40, 40), 25)
    second = renderer.render((40, 40), 25)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first[37:44, 37:44], np.broadcast_to(sky, (7, 7, 3)), atol=3)
    cutoffs = cutoff_radii((40, 40), source.shape, 25)
    assert cutoffs["min"] < cutoffs["area_equivalent"] < cutoffs["max"]
    assert cutoffs["max"] == pytest.approx((np.hypot(40.5, 50) - 40.5) / 2)


def test_exact_deflection_weak_field_and_critical_limit():
    nominal = exact_deflection(1e4)
    assert abs(nominal - weak_deflection(1e4)) < 1e-4
    assert 1 - weak_deflection(1e4) / nominal == pytest.approx(1.473e-4, rel=5e-4)
    distant = exact_deflection(1e6)
    assert distant == pytest.approx(2.000002945248446e-6, abs=1e-15)
    assert abs(distant - second_order_deflection(1e6)) < 1e-16
    assert exact_deflection(CRITICAL_IMPACT * 1.000001) > exact_deflection(CRITICAL_IMPACT * 1.001) + 6
    with pytest.raises(ValueError, match="Scattering rays"):
        exact_deflection(CRITICAL_IMPACT)


def test_transit_uniform_motion_and_impact_parameter():
    view = View.centered(1920, 1080, 6637, 3787)
    core = np.array([3260, 1785])
    einstein_px = 40.347 / PIXEL_SCALE
    positions = transit_positions(core, view, einstein_px)
    assert positions.shape == (FRAMES, 2)
    steps = np.diff(positions, axis=0)
    np.testing.assert_allclose(steps, np.broadcast_to(steps[0], steps.shape), atol=1e-10)
    assert np.all(steps > 0)
    assert np.linalg.norm((positions[0] + positions[-1]) / 2 - core) / einstein_px == pytest.approx(MINIMUM_OFFSET)
    assert positions[0, 0] + einstein_px < view.left
    assert positions[-1, 0] - einstein_px > view.left + view.width * view.step
