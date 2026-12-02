"""Hand-made LD19 scans for tests, until W2's simulated LD19 lands.

Ray-casts round legs (circles) and walls (line segments) from the robot at the
LD19's 450 points a turn, with range noise. Robot frame, radians, left-positive.
"""
import math

import numpy as np

from world import Scan

POINTS = 450                 # LD19 at 10 Hz
NOISE = 0.01                 # m, 1 sigma (LD19 datasheet: +-10 mm-ish indoors)
LEG_RADIUS = 0.06            # m: a 12 cm leg


def _hit_circle(c, s, cx, cy, rad):
    b = c * cx + s * cy
    disc = b * b - (cx * cx + cy * cy - rad * rad)
    if disc < 0:
        return math.inf
    t = b - math.sqrt(disc)
    return t if t > 0 else math.inf


def _hit_segment(c, s, x1, y1, x2, y2):
    ex, ey = x2 - x1, y2 - y1
    den = c * ey - s * ex
    if abs(den) < 1e-12:
        return math.inf
    t = (x1 * ey - y1 * ex) / den
    u = (x1 * s - y1 * c) / den
    return t if t > 0 and 0 <= u <= 1 else math.inf


def scan(circles=(), walls=(), t0=0.0, noise=NOISE, seed=0, start=-math.pi, points=POINTS):
    """circles [(x, y, radius)], walls [(x1, y1, x2, y2)] in the robot frame."""
    rng = np.random.default_rng(seed)
    angles = start + np.arange(points) * (2 * math.pi / points)
    ranges = np.full(points, np.nan)
    for k, a in enumerate(angles):
        c, s = math.cos(a), math.sin(a)
        d = min([_hit_circle(c, s, *ci) for ci in circles] +
                [_hit_segment(c, s, *w) for w in walls] + [math.inf])
        if math.isfinite(d) and d <= 12.0:
            ranges[k] = d + rng.normal(0.0, noise)
    angles = (angles + math.pi) % (2 * math.pi) - math.pi
    stamps = t0 + np.arange(points) * (0.1 / points)
    return Scan(t0, angles, ranges, np.full(points, 200.0), stamps)


def person(x, y, heading=0.0, stance=0.25, radius=LEG_RADIUS):
    """Two legs, stance apart side to side, of a person at (x, y) facing heading."""
    ox, oy = -math.sin(heading) * stance / 2, math.cos(heading) * stance / 2
    return [(x + ox, y + oy, radius), (x - ox, y - oy, radius)]


def room(half=4.0):
    """Four walls round the robot."""
    h = half
    return [(-h, -h, h, -h), (h, -h, h, h), (h, h, -h, h), (-h, h, -h, -h)]
