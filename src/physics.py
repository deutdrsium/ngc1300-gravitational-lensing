"""Point-mass lens geometry and Schwarzschild deflection in SI units."""

import math

import numpy as np
from scipy.constants import G, c, parsec
from scipy.integrate import quad

SOLAR_GM = 1.3271244e20
SOLAR_MASS_KG = SOLAR_GM / G
ARCSEC_PER_RAD = 180 * 3600 / math.pi
SOURCE_DISTANCE_PC = 18.7e6
PIXEL_SCALE = 5.54 * 60 / 6637
CRITICAL_IMPACT = 3 * math.sqrt(3) / 2


def einstein_arcsec(mass_solar, lens_pc, source_pc=SOURCE_DISTANCE_PC):
    """Einstein angle for Euclidean angular-diameter distances at low redshift."""
    lens_pc = np.asarray(lens_pc, dtype=float)
    mass_solar = np.asarray(mass_solar, dtype=float)
    if np.any((lens_pc <= 0) | (lens_pc >= source_pc)) or np.any(mass_solar < 0):
        raise ValueError("Requires nonnegative mass and 0 < D_L < D_S.")
    distance_factor = (1 - lens_pc / source_pc) / (lens_pc * parsec)
    return ARCSEC_PER_RAD * np.sqrt(4 * SOLAR_GM * mass_solar / c**2 * distance_factor)


def schwarzschild_radius_m(mass_solar):
    return 2 * SOLAR_GM * mass_solar / c**2


def shadow_arcsec(mass_solar, lens_pc):
    return ARCSEC_PER_RAD * CRITICAL_IMPACT * schwarzschild_radius_m(mass_solar) / (lens_pc * parsec)


def weak_deflection(impact_rs):
    return 2 / np.asarray(impact_rs, dtype=float)


def second_order_deflection(impact_rs):
    return weak_deflection(impact_rs) + (15 * math.pi / 16) / np.asarray(impact_rs, dtype=float)**2


def exact_deflection(impact_rs):
    """Return bending in radians for b/r_s above the capture threshold.

    Solve the turning-point cubic for its outer root. Then substitute
    r_min/r = sin(psi) and rationalize the integrand after subtracting
    its flat-space value, avoiding cancellation of two terms near pi.
    """
    if impact_rs <= CRITICAL_IMPACT:
        raise ValueError("Scattering rays require b/r_s > 3 sqrt(3) / 2.")
    root_over_b = (2 / math.sqrt(3)) * math.cos(math.acos(-CRITICAL_IMPACT / impact_rs) / 3)
    rs_over_root = 1 / (impact_rs * root_over_b)

    def excess(psi):
        sine = math.sin(psi)
        correction = rs_over_root * (sine + 1 / (1 + sine))
        root = math.sqrt(1 - correction)
        return correction / (root * (1 + root))

    integral, _ = quad(excess, 0, math.pi / 2, epsabs=1e-14, epsrel=2e-12)
    return 2 * integral
