"""Render a uniform, off-axis transit and encode two synchronized MP4 streams."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
import json
import math
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .lensing import Renderer, View
from .physics import PIXEL_SCALE

WIDTH, HEIGHT = 1920, 1080
FPS = 30
FRAMES = 300
INCLINATION_DEG = 14
MINIMUM_OFFSET = 0.15
KEYFRAMES = (30, 91, 133, 150, 195, 255)


def transit_positions(core, view, einstein_px):
    """Linear motion on a line with a perpendicular 0.15 Einstein-radius offset."""
    angle = math.radians(INCLINATION_DEG)
    direction = np.array([math.cos(angle), math.sin(angle)])
    normal = np.array([direction[1], -direction[0]])
    closest = np.asarray(core) + MINIMUM_OFFSET * einstein_px * normal
    left, right = view.left, view.left + view.width * view.step
    half_track = (max(closest[0] - left, right - closest[0]) + 1.02 * einstein_px) / direction[0]
    return closest + np.linspace(-half_track, half_track, FRAMES)[:, None] * direction


@contextmanager
def encoder(path):
    args = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "16", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(path),
    ]
    process = subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        yield process.stdin
    except BaseException:
        process.kill()
        raise
    finally:
        process.stdin.close()
        result = process.wait()
    if result:
        raise RuntimeError(f"FFmpeg exited with status {result} while writing {path}")


class TransitHUD:
    """Draw lens parameters, the angular scale and the source credit over the frame."""

    def __init__(self, view, mass_solar, lens_pc, einstein_arcsec):
        from matplotlib import get_data_path

        font_dir = Path(get_data_path()) / "fonts" / "ttf"
        self.heading = ImageFont.truetype(font_dir / "DejaVuSans-Bold.ttf", 26)
        self.body = ImageFont.truetype(font_dir / "DejaVuSans.ttf", 22)
        self.small = ImageFont.truetype(font_dir / "DejaVuSans.ttf", 19)
        self.scale_pixels = round(50 / (PIXEL_SCALE * view.step))
        self.parameters = f"M = {mass_solar / 1e9:g} × 10⁹ M☉    Dₗ = {lens_pc / 1000:g} kpc    θₑ = {einstein_arcsec:.2f}″"

    def draw(self, frame, time_s, offset):
        image = Image.fromarray(frame)
        hud = Image.new("RGBA", (670, 109))
        draw = ImageDraw.Draw(hud)
        draw.rounded_rectangle((0, 0, 669, 108), 10, fill=(10, 15, 24, 182))
        draw.text((20, 13), "NGC 1300  /  LENS TRANSIT", font=self.heading, fill="white")
        draw.text((20, 49), self.parameters, font=self.body, fill="#EEF4FB")
        draw.text((20, 78), f"t = {time_s:05.2f} s    u = {offset:.2f}", font=self.small, fill="#D8E5F0")
        image.paste(hud, (36, 34), hud)

        legend = Image.new("RGBA", (490, 76))
        draw = ImageDraw.Draw(legend)
        draw.rounded_rectangle((0, 0, 489, 75), 10, fill=(10, 15, 24, 182))
        draw.line((20, 28, 20 + self.scale_pixels, 28), fill="white", width=3)
        draw.text((32 + self.scale_pixels, 28), "50″", anchor="lm", font=self.body, fill="white")
        draw.text((20, 48), "Credit: NASA, ESA, Hubble Heritage Team", font=self.small, fill="#D8E5F0")
        image.paste(legend, (36, HEIGHT - 110), legend)
        return image.tobytes()


def probe_video(path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,duration",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    expected = {"codec_name": "h264", "pix_fmt": "yuv420p", "width": WIDTH, "height": HEIGHT,
                "r_frame_rate": f"{FPS}/1", "nb_frames": str(FRAMES)}
    if any(stream[key] != value for key, value in expected.items()):
        raise RuntimeError(f"Unexpected video stream in {path}: {stream}")
    return stream


def extract_keyframes(path):
    selection = "+".join(rf"eq(n\,{index})" for index in KEYFRAMES)
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-vf", f"select={selection}", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ], check=True, capture_output=True)
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(len(KEYFRAMES), HEIGHT, WIDTH, 3)


def render_transit(directory, source, core, sky_mean, sky_std, case):
    started = perf_counter()
    view = View.centered(WIDTH, HEIGHT, source.shape[1], source.shape[0])
    renderer = Renderer(source, view, sky_mean, sky_std)
    einstein_px = case["theta_e_native_px"]
    positions = transit_positions(core, view, einstein_px)
    offsets = np.linalg.norm(positions - core, axis=1) / einstein_px
    hud = TransitHUD(view, case["mass_solar"], case["lens_distance_pc"], case["theta_e_arcsec"])
    clean = directory / "ngc1300_lensing_clean.mp4"
    annotated = directory / "ngc1300_lensing_annotated.mp4"
    with ExitStack() as stack:
        clean_stream = stack.enter_context(encoder(clean))
        annotated_stream = stack.enter_context(encoder(annotated))
        for index, (position, offset) in enumerate(zip(positions, offsets)):
            frame = renderer.render(position, einstein_px)
            clean_stream.write(memoryview(frame).cast("B"))
            annotated_stream.write(hud.draw(frame, index / FPS, offset))
            if (index + 1) % FPS == 0:
                print(f"  Encoded {index + 1}/{FRAMES} frames", flush=True)

    keyframes = [{"frame": index, "time_s": index / FPS, "offset_einstein": float(offsets[index]),
                  "lens_center_native_px": positions[index].tolist()} for index in KEYFRAMES]
    metrics = {
        "clean_path": str(clean), "annotated_path": str(annotated),
        "width_px": WIDTH, "height_px": HEIGHT, "fps": FPS, "frame_count": FRAMES,
        "duration_s": FRAMES / FPS, "render_time_s": perf_counter() - started,
        "fov_arcsec": [WIDTH * PIXEL_SCALE * view.step, HEIGHT * PIXEL_SCALE * view.step],
        "mass_solar": case["mass_solar"], "lens_distance_pc": case["lens_distance_pc"],
        "theta_e_arcsec": case["theta_e_arcsec"], "theta_e_native_px": einstein_px,
        "theta_e_video_px": einstein_px / view.step,
        "theta_shadow_arcsec": case["theta_shadow_arcsec"],
        "theta_shadow_video_px": case["theta_shadow_native_px"] / view.step,
        "inclination_deg": INCLINATION_DEG, "closest_approach_einstein": MINIMUM_OFFSET,
        "closest_sampled_approach_einstein": float(offsets.min()),
        "trajectory_endpoints_native_px": positions[[0, -1]].tolist(),
        "endpoint_offsets_einstein": offsets[[0, -1]].tolist(),
        "encoding": {"crf": 18, "preset": "fast", "faststart": True,
                     "clean_stream": probe_video(clean), "annotated_stream": probe_video(annotated)},
        "keyframes": keyframes,
    }
    return extract_keyframes(clean), metrics
