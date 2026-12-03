"""A simulated beacon on the person being followed: a noisy direction to them
that walls don't block, like the RF beacon in the ETH leader-following system
(arXiv 2410.00572). It exists only in the sim, to measure what such a beacon
is worth next to our beacon-free stack (the plan's "what the beacon is worth").

    beacon = SimBeacon(seed=0)
    reading = beacon.poll(t, robot_pose, (x, y))   # a BeaconReading or None

A reading is a bearing in the robot frame (rad, left-positive, 0 = ahead), as
world.Detection's bearing, with sigma, the noise it was drawn with. Optional:
a noisy range (range_sigma), and outliers (multipath: a uniformly wrong
direction now and then).
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from world import wrap_angle


@dataclass
class BeaconReading:
    t: float
    bearing: float                 # rad, robot frame, left-positive
    sigma: float                   # rad, 1 sigma of the noise it was drawn with
    range: Optional[float] = None  # m, when the beacon gives one
    range_sigma: Optional[float] = None


class SimBeacon:
    RATE_HZ = 10.0
    SIGMA = math.radians(10.0)     # direction noise, 1 sigma
    OUTLIER = 0.03                 # chance a reading points anywhere

    def __init__(self, seed=0, rate_hz=RATE_HZ, sigma=SIGMA, outlier=OUTLIER,
                 range_sigma=None, max_range=30.0):
        self.rng = np.random.default_rng(10_000 + seed)
        self.period = 1.0 / rate_hz
        self.sigma, self.outlier = sigma, outlier
        self.range_sigma, self.max_range = range_sigma, max_range
        self._due = 0.0

    def poll(self, t, pose, person_xy):
        """A reading if one is due at time t (else None). pose: the robot's true Pose2D."""
        if t + 1e-9 < self._due:
            return None
        self._due += self.period
        while self._due <= t:              # skip any we fell behind on, keep the phase
            self._due += self.period
        rel = pose.to_robot(person_xy)
        rng = float(np.hypot(*rel))
        if rng > self.max_range:
            return None
        if self.rng.random() < self.outlier:
            bearing = self.rng.uniform(-math.pi, math.pi)
        else:
            bearing = math.atan2(rel[1], rel[0]) + self.sigma * self.rng.normal()
        r = None
        if self.range_sigma is not None:
            r = max(0.0, rng + self.range_sigma * self.rng.normal())
        return BeaconReading(t=t, bearing=wrap_angle(bearing), sigma=self.sigma,
                             range=r, range_sigma=self.range_sigma)
