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
    FOLLOW_DISTANCE = 1.5   # m, the gap it keeps
    TURN_GAIN = 2.0         # deg/s of turn per degree off-centre
    SPEED_GAIN = 1.2        # m/s per metre too far (sim: 0.35 m behind a 0.4 m/s walker)
    MAX_SPEED = 0.5         # m/s, the firmware's limit too
    MAX_REVERSE = 0.2       # m/s backing away from someone too close
    MAX_TURN = 120.0        # deg/s, the firmware's limit
    ACCEL = 0.6             # m/s per second: speeds up no faster than this
    BRAKE = 1.5             # ... slows down no faster than this (sim: 7 deg lean, stops 0.28 m from 0.5 m/s)
    BEARING_STOP = 45.0     # deg: forward speed shrinks to 0 this far off-centre

    def __init__(self):
        self.speed = 0.0

    def reset(self):
        self.speed = 0.0

    def update(self, target, dt):
        """target: Target, or None when the person isn't seen. Returns (m/s, deg/s)."""
        if target is None:
            wanted, turn = 0.0, 0.0
        else:
            turn = _clamp(self.TURN_GAIN * target.bearing_deg, -self.MAX_TURN, self.MAX_TURN)
            wanted = _clamp(self.SPEED_GAIN * (target.distance_m - self.FOLLOW_DISTANCE),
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
