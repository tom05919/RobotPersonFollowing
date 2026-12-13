"""Follow controller: where the person is -> what the robot should do.

No camera or hardware in here, so it runs the same against the sim
(sim/check_follow.py) and on the Jetson (follow_person.py).
"""
import math
from dataclasses import dataclass


@dataclass
class Target:
    bearing_deg: float      # left of the camera's centre line is positive
    distance_m: float


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class FollowController:
    FOLLOW_DISTANCE = 0.5   # m, the gap it keeps
    TURN_GAIN = 2.0         # deg/s of turn per degree off-centre
    SPEED_GAIN = 0.9        # m/s per metre of gap error
    BRAKE_LOOKAHEAD_S = 0.8 # allow time for the balancing chassis to slow
    RANGE_FILTER_S = 0.35   # smooth the frame-to-frame change in estimated distance
    MAX_SPEED = 0.5         # m/s. The firmware allows 0.8 (world.MAX_SPEED_MPS) and the stack
                            #   uses it; this controller, with its 0.5 m gap, reached a person
                            #   walking up to it at 0.8 (sim come-closer: 0.16 m, they touch at 0.25)
    MAX_REVERSE = 0.2       # m/s backing away from someone too close
    MAX_TURN = 120.0        # deg/s, the firmware's limit
    ACCEL = 0.6             # m/s per second: speeds up no faster than this
    BRAKE = 1.5             # ... slows down no faster than this (sim: 7 deg lean, stops 0.28 m from 0.5 m/s)
    BEARING_STOP = 45.0     # deg: forward speed shrinks to 0 this far off-centre

    def __init__(self):
        self.reset()

    def reset(self):
        self.speed = 0.0
        self.last_range = None
        self.range_rate = 0.0

    def update(self, target, dt):
        """target: Target, or None when the person isn't seen. Returns (m/s, deg/s)."""
        if target is None:
            self.last_range = None
            self.range_rate = 0.0
            wanted, turn = 0.0, 0.0
        else:
            turn = _clamp(self.TURN_GAIN * target.bearing_deg, -self.MAX_TURN, self.MAX_TURN)
            distance = target.distance_m
            if self.last_range is not None and dt > 0:
                # A single jump in box size can imply an impossible closing speed.
                rate = _clamp((distance - self.last_range) / dt, -1.0, 1.0)
                self.range_rate += min(dt / self.RANGE_FILTER_S, 1.0) * (rate - self.range_rate)
            self.last_range = distance
            error = distance - self.FOLLOW_DISTANCE
            if error > 0:
                # Brake earlier if the gap is already shrinking. Reverse only
                # when the current estimate actually puts them inside the gap.
                error = max(0.0, error + self.BRAKE_LOOKAHEAD_S * min(0.0, self.range_rate))
            wanted = _clamp(self.SPEED_GAIN * error,
                            -self.MAX_REVERSE, self.MAX_SPEED)
            wanted *= max(0.0, 1.0 - abs(target.bearing_deg) / self.BEARING_STOP)
        v = self.speed
        if v != 0 and (v * wanted < 0 or abs(wanted) < abs(v)):
            # Slowing down: as hard as BRAKE, and only to 0 in this step if turning round.
            floor = wanted if v * wanted > 0 else 0.0
            self.speed = v - math.copysign(min(abs(v - floor), self.BRAKE * dt), v)
        else:
            step = self.ACCEL * dt
            self.speed += _clamp(wanted - v, -step, step)
        return self.speed, turn
