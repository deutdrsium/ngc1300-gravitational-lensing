# Gravitational Lensing of NGC 1300 by a Foreground Black Hole

Inverse ray-tracing gravitational lensing simulation of a foreground Schwarzschild black hole transiting across the barred spiral galaxy **NGC 1300**, featuring:

- Vectorized point-mass thin-lens inverse ray tracing with $2 \times 2$ supersampling (SSAA) and bicubic interpolation (`OpenCV`) that strictly preserves surface brightness via Liouville's theorem.
- Automatic subpixel galaxy-core localization and clipped dark-sky border background estimation to prevent spurious central border-cutoff artifacts.
- Mass and distance parameter sweeps (Series A & Series B), an intergalactic halfway control lens, and image-domain azimuthal peak ring-radius recovery (`< 0.05%` residual across both sweeps).
- High-precision numerical integration of exact Schwarzschild null-geodesic deflection angles validating weak-field accuracy ($1.49 \times 10^{-5}$ to $3.06 \times 10^{-4}$ at all simulated Einstein radii).
- Dual-stream `1920x1080`, `30 fps`, `10 s` (`300`-frame) H.264 MP4 transit animation pipeline (clean and parameter-annotated).

Source image credit: **NASA, ESA, and The Hubble Heritage Team (STScI/AURA)** (HST/ACS 2005 mosaic of NGC 1300).

## Quick Start

Requires Python 3.10+ (tested on Python 3.12) with `ffmpeg` and `ffprobe` available on `PATH`.

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run unit tests
pytest
```

Place the Hubble NGC 1300 mosaic at `data/NGC_1300_I_GRB_HST2005.jpg` (or pass `--source <path>`), then run the full pipeline:

```bash
python src/run_all.py
# Or with custom paths:
python src/run_all.py --source /path/to/NGC_1300_I_GRB_HST2005.jpg --output-dir outputs
```

Generated outputs under `outputs/` include:
- `images/`: high-resolution static renders (`2400x1369`) for all parameter cases
- `figures/`: six Science-style publication figure pairs (`.pdf` and 300-DPI `.png`)
- `videos/`: clean and annotated `1920x1080` 30 fps H.264 MP4 transit animations
- `metrics.json`: complete quantitative summary and artifact manifest

## Repository Structure

```text
src/
  physics.py        # CODATA constants, Einstein radius, shadow scale, exact Schwarzschild integral
  lensing.py        # Core localization, sky estimation, vectorized 2x SSAA renderer, ring measurement
  science_style.py  # Science-journal figure styling helpers
  figures.py        # Six publication figure builders
  video.py          # Off-axis transit trajectory and dual FFmpeg pipe encoder
  run_all.py        # End-to-end CLI pipeline
tests/
  test_lensing.py   # Automated physics, rendering, and trajectory verification suite
```

## Physical Notes

- Calibrated source parameters: $D_S = 18.7\ \mathrm{Mpc}$ ($z \approx 0.00526$), pixel scale $0.059''/\mathrm{px}$ (FOV $6.53' \times 3.72'$), solar mass via IAU 2015 nominal $GM_\odot$.
- The exact Schwarzschild deflection solver solves the turning-point cubic trigonometrically and applies the singularity-removing substitution $r_{\min}/r = \sin\psi$ with flat-space baseline subtraction and rationalization, achieving $< 10^{-17}\ \mathrm{rad}$ agreement with the 2PN expansion at $b/r_s = 10^6$.
- Across all HST-scale parameter cases, the true black hole capture shadow remains strictly sub-pixel ($\theta_{\mathrm{sh}} \le 0.046'' < 0.8$ native px) and distinct from finite-field border cutoffs.
