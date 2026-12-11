"""Stationary cylinder mask and research benchmark's half-cosine velocity ramp."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Cylinder:
    chord: int
    center: np.ndarray
    mask: np.ndarray


def cylinder(diameter, domain, center_x):
    if not isinstance(diameter, (int, np.integer)) or diameter < 12:
        raise ValueError("Diameter must be an integer of at least 12 lattice cells")
    if len(domain) != 2 or any(not np.isfinite(v) or v <= 0 or int(v) != v for v in domain):
        raise ValueError("Domain dimensions must be positive integer multiples of the diameter")
    nx, ny = (int(v)*diameter for v in domain)
    center = np.array([center_x*diameter, ny/2.])
    if not np.isfinite(center).all() or min(*center, nx-center[0], ny-center[1]) < diameter/2 + 3:
        raise ValueError("Leave space for both interpolation nodes around the cylinder")
    y, x = np.ogrid[:ny, :nx]
    xi = .5 + (x + .5 - center[0])/diameter
    eta = (y + .5 - center[1])/diameter
    mask = (xi - .5)**2 + eta**2 <= .25 + 1e-14
    return Cylinder(diameter, center, mask)


def ramp(step, speed, ramp_steps):
    """Analytic far-field velocity and its lattice-time derivative."""
    if step >= ramp_steps:
        return speed, 0.
    phase = np.pi*step/ramp_steps
    return .5*speed*(1-np.cos(phase)), .5*speed*np.pi/ramp_steps*np.sin(phase)
