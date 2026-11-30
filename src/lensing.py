"""Inverse ray tracing on the native Hubble image and image-domain measurements."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
SSAA = 2
SKY_SEED = 1300


@dataclass(frozen=True)
class View:
    """Image-plane rectangle in native pixels, with square output pixels."""

    width: int
    height: int
    left: float
    top: float
    step: float

    @classmethod
    def centered(cls, width, height, source_width, source_height, center=None):
        step = min(source_width / width, source_height / height)
        if center is None:
            center = (source_width - 1) / 2, (source_height - 1) / 2
        return cls(width, height, center[0] - step * width / 2, center[1] - step * height / 2, step)

    def image_position(self, point):
        return (point[0] - self.left) / self.step - 0.5, (point[1] - self.top) / self.step - 0.5


def estimate_sky(source):
    """Estimate a clipped RGB mean and standard deviation from dark border pixels."""
    border_x = max(1, round(source.shape[1] * 0.04))
    border_y = max(1, round(source.shape[0] * 0.04))
    border = np.concatenate([
        source[:border_y].reshape(-1, 3),
        source[-border_y:].reshape(-1, 3),
        source[border_y:-border_y, :border_x].reshape(-1, 3),
        source[border_y:-border_y, -border_x:].reshape(-1, 3),
    ]).astype(np.float32)
    luminosity = border @ LUMA
    dark = border[luminosity <= np.percentile(luminosity, 55)]
    median = np.median(dark, axis=0)
    sigma = np.maximum(1, 1.4826 * np.median(np.abs(dark - median), axis=0))
    clipped = np.clip(dark, median - 3 * sigma, median + 3 * sigma)
    return clipped.mean(axis=0), clipped.std(axis=0)


def find_core(source):
    """Locate the smoothed nucleus within the middle 20% of the field."""
    height, width = source.shape[:2]
    start_x, stop_x = int(0.4 * width), int(0.6 * width)
    start_y, stop_y = int(0.4 * height), int(0.6 * height)
    luminance = source[start_y:stop_y, start_x:stop_x] @ LUMA
    smooth = cv2.GaussianBlur(luminance, (0, 0), sigmaX=14)
    _, _, _, (peak_x, peak_y) = cv2.minMaxLoc(smooth)
    patch = smooth[peak_y - 4:peak_y + 5, peak_x - 4:peak_x + 5]
    if patch.shape != (9, 9):
        return float(start_x + peak_x), float(start_y + peak_y)
    weights = patch.astype(np.float64) - patch.min() + 1e-12
    offsets = np.arange(-4, 5)
    return (
        float(start_x + peak_x + weights.sum(axis=0) @ offsets / weights.sum()),
        float(start_y + peak_y + weights.sum(axis=1) @ offsets / weights.sum()),
    )


class Renderer:
    """Sample the source at four subpixel positions using bicubic interpolation."""

    def __init__(self, source, view, sky_mean, sky_std, seed=SKY_SEED):
        self.source = source
        self.view = view
        self.x = (view.left + (np.arange(view.width * SSAA, dtype=np.float32) + 0.5)
                  * (view.step / SSAA))[None, :]
        self.y = (view.top + (np.arange(view.height * SSAA, dtype=np.float32) + 0.5)
                  * (view.step / SSAA))[:, None]
        shape = (view.height * SSAA, view.width * SSAA)
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(shape, dtype=np.float32)[..., None]
        self.sky = np.rint(np.clip(sky_mean + noise * sky_std, 0, 255)).astype(np.uint8)
        self.map_x = np.empty(shape, dtype=np.float32)
        self.map_y = np.empty(shape, dtype=np.float32)
        self.factor = np.empty(shape, dtype=np.float32)
        self.outside = np.empty(shape, dtype=bool)
        self.samples = np.empty((*shape, 3), dtype=np.uint8)

    def render(self, center, einstein_px):
        """Trace each image-plane subpixel to beta and conserve RGB surface brightness."""
        if einstein_px:
            offset_x = self.x - center[0]
            offset_y = self.y - center[1]
            np.add(offset_x**2, offset_y**2, out=self.factor)
            np.maximum(self.factor, 1e-12, out=self.factor)
            np.divide(einstein_px**2, self.factor, out=self.factor)
            np.subtract(1, self.factor, out=self.factor)
            np.multiply(self.factor, offset_x, out=self.map_x)
            np.multiply(self.factor, offset_y, out=self.map_y)
            np.add(self.map_x, center[0], out=self.map_x)
            np.add(self.map_y, center[1], out=self.map_y)
        else:
            self.map_x[:] = self.x
            self.map_y[:] = self.y

        height, width = self.source.shape[:2]
        np.less(self.map_x, -0.5, out=self.outside)
        self.outside |= self.map_x > width - 0.5
        self.outside |= self.map_y < -0.5
        self.outside |= self.map_y > height - 0.5
        if einstein_px:
            self.outside |= (offset_x == 0) & (offset_y == 0)
        cv2.remap(self.source, self.map_x, self.map_y, cv2.INTER_CUBIC,
                  dst=self.samples, borderMode=cv2.BORDER_REPLICATE)
        np.copyto(self.samples, self.sky, where=self.outside[..., None])
        return cv2.resize(self.samples, (self.view.width, self.view.height), interpolation=cv2.INTER_AREA)


def cutoff_radii(center, source_shape, einstein_px):
    """Native-pixel radii of the central sky-fill region from the finite source."""
    angles = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    direction_x, direction_y = np.cos(angles), np.sin(angles)
    height, width = source_shape[:2]
    extent_x = np.where(direction_x >= 0, center[0] + 0.5, width - 0.5 - center[0])
    extent_y = np.where(direction_y >= 0, center[1] + 0.5, height - 0.5 - center[1])
    distance_x = extent_x / np.maximum(np.abs(direction_x), 1e-15)
    distance_y = extent_y / np.maximum(np.abs(direction_y), 1e-15)
    border = np.minimum(distance_x, distance_y)
    radii = 2 * einstein_px**2 / (np.hypot(border, 2 * einstein_px) + border)
    return {"min": float(radii.min()), "area_equivalent": float(np.sqrt(np.mean(radii**2))),
            "max": float(radii.max())}


def measure_ring(image, center, expected_px):
    """Find the local peak of the rendered azimuthal mean, in output pixels.

    A broad ±20% search window isolates the nuclear ring from the lensed
    bar and arms. The peak position comes from the image luminance profile.
    """
    width = int(np.ceil(expected_px * 1.23))
    center_x, center_y = center
    left, top = max(0, int(center_x) - width), max(0, int(center_y) - width)
    patch = image[top:int(center_y) + width + 1, left:int(center_x) + width + 1]
    rows, cols = np.ogrid[top:top + patch.shape[0], left:left + patch.shape[1]]
    radius = np.hypot(cols - center_x, rows - center_y)
    bin_width = 0.5
    index = np.floor(radius.ravel() / bin_width).astype(np.intp)
    samples = np.bincount(index)
    totals = np.bincount(index, weights=(patch @ LUMA).ravel())
    valid = samples > 0
    bin_centers = (np.arange(len(samples)) + 0.5) * bin_width
    profile = np.interp(bin_centers, bin_centers[valid], totals[valid] / samples[valid])
    profile = gaussian_filter1d(profile, 0.85)
    search = np.flatnonzero((bin_centers >= 0.8 * expected_px) & (bin_centers <= 1.2 * expected_px))
    peak = search[np.argmax(profile[search])]
    before, value, after = profile[peak - 1:peak + 2]
    curvature = before - 2 * value + after
    offset = np.clip(0.5 * (before - after) / curvature, -0.5, 0.5) if curvature < 0 else 0
    return float(bin_centers[peak] + offset * bin_width)
