"""Where the robot is: x, y and heading from the telemetry's wheel encoders and
turn gyro, updated with every telemetry row (200 a second).

    from link import RobotLink
    from odometry import Odometry
    odo = Odometry()
    with RobotLink(on_row=odo.update) as robot:
        ...
        print(odo.pose)        # Pose(tick, x_m, y_m, heading_deg, speed_mps, turn_dps)

The frame is fixed where the robot was when the odometry started (or at the
last reset()): x straight ahead, y to the left, heading counter-clockwise seen
from above, all like the drive commands. Distance comes from the encoders,
heading from the turn gyro alone (a balancing robot's wheels slip and rock;
the gyro doesn't care). The wheels give a second heading for comparison
(`wheel_heading_deg`): if the two disagree by more than a few degrees after a
turn, one of WHEEL_RADIUS_M, TRACK_M or the gyro scale is off.

Gyro offset: the raw turn gyro reads about 7.5 standing still, and that drifts
with temperature. Every time the robot stands still with its motors off for
1 s (on the floor before KEY1, or picked up and held still) the offset is
measured again; `calibrated` says whether that has happened yet. It can't be
measured while it balances: the firmware's turn loops then hold the gyro's
reading still, not the robot.

Pure Python, no numpy: tests run anywhere. Called from RobotLink's reader
thread; read `pose` from any thread (it's replaced whole on every row).
"""
import math
import threading
from collections import namedtuple

TICK_S = 0.005                 # one telemetry row per 5 ms control tick
COUNTS_PER_REV = 1320          # encoder counts per wheel turn (app_motor.h, the sim's COUNTS_PER_REV)
WHEEL_RADIUS_M = 0.0335        # GUESS from Yahboom's URDF (sim/balance_car.xml), not measured:
                               # roll the robot 2 m along a tape and compare `travelled_m`
TRACK_M = 0.128                # GUESS: wheel hub centres +/-64 mm (balance_car.xml). Only used
                               # for wheel_heading_deg, the cross-check
M_PER_COUNT = 2 * math.pi * WHEEL_RADIUS_M / COUNTS_PER_REV
GYRO_LSB_PER_DPS = 16.4        # MPU6050 at +/-2000 deg/s (GYRO_LSB_PER_DPS in drive_cmd.c)
GYRO_TURN_SIGN = 1.0           # gyro_turn is + for a left turn (TURN_GYRO_SIGN in drive_cmd.c;
                               # the follow app's closed-loop turns rely on it)
GYRO_TURN_OFFSET = 7.5         # raw reading at rest until measured (TURN_GYRO_OFFSET)

MAX_GAP_TICKS = 40             # a skipped line or two is bridged; a longer gap (reboot,
                               # cable pulled) isn't guessed across
CALIBRATE_TICKS = 200          # 1 s standing still re-measures the gyro offset
STILL_GYRO_RAW = 3.0 * GYRO_LSB_PER_DPS   # "still": turn rate under 3 deg/s...
STILL_COUNTS = 1               # ...and neither wheel moving more than 1 count a tick

Pose = namedtuple("Pose", "tick x_m y_m heading_deg speed_mps turn_dps")


def wrap_deg(a):
    """An angle in degrees, folded into (-180, 180]."""
    a = math.fmod(a, 360.0)
    if a > 180:
        a -= 360
    elif a <= -180:
        a += 360
    return a


class Odometry:
    def __init__(self, gyro_offset=GYRO_TURN_OFFSET):
        self.gyro_offset = gyro_offset
        self.calibrated = False
        self.gaps = 0             # lines skipped and bridged (assumed to move like the next one)
        self.breaks = 0           # longer gaps or a tick going backwards: not bridged
        self._lock = threading.Lock()
        self._last_tick = None
        self._still_sum = 0.0
        self._still_n = 0
        self.reset()

    def reset(self, x_m=0.0, y_m=0.0, heading_deg=0.0):
        """Put the robot at this pose (default: the origin, facing +x). Keeps the gyro offset."""
        with self._lock:
            self._x, self._y = x_m, y_m
            self._heading = math.radians(heading_deg)       # unwrapped
            self._wheel_heading = self._heading
            self.travelled_m = 0.0
            tick = self.pose.tick if hasattr(self, "pose") else None
            self.pose = Pose(tick, x_m, y_m, wrap_deg(heading_deg), 0.0, 0.0)

    @property
    def heading_deg(self):
        """Heading without wrapping: +360 after a full turn left. pose.heading_deg is wrapped."""
        return math.degrees(self._heading)

    @property
    def wheel_heading_deg(self):
        """The heading the wheels say (unwrapped), to compare with heading_deg."""
        return math.degrees(self._wheel_heading)

    def update(self, row):
        """One telemetry row (a dict from link.parse_line). Returns the new pose."""
        with self._lock:
            tick = row["tick"]
            ticks = 1
            if self._last_tick is not None:
                gap = tick - self._last_tick
                if 1 <= gap <= MAX_GAP_TICKS:
                    ticks = gap
                    self.gaps += gap - 1
                else:
                    self.breaks += 1
            self._last_tick = tick

            self._watch_for_still(row)
            dt = ticks * TICK_S
            rate = GYRO_TURN_SIGN * (row["gyro_turn"] - self.gyro_offset) / GYRO_LSB_PER_DPS
            dheading = math.radians(rate) * dt
            if row.get("motors_off"):
                # Lifted, fallen over or out of battery: freewheeling wheels say nothing
                # about the floor. The gyro still sees it being turned.
                left = right = 0.0
            else:
                left = row["encoder_left"] * M_PER_COUNT * ticks
                right = row["encoder_right"] * M_PER_COUNT * ticks
            dist = (left + right) / 2
            mid = self._heading + dheading / 2                # straight line at the mean heading
            self._x += dist * math.cos(mid)
            self._y += dist * math.sin(mid)
            self._heading += dheading
            self._wheel_heading += (right - left) / TRACK_M
            self.travelled_m += abs(dist)
            self.pose = Pose(tick, self._x, self._y, wrap_deg(math.degrees(self._heading)),
                             dist / dt, rate)
            return self.pose

    def _watch_for_still(self, row):
        """Re-measure the gyro offset after CALIBRATE_TICKS still rows with the motors off."""
        still = (row.get("motors_off") == 1
                 and abs(row["gyro_turn"] - self.gyro_offset) < STILL_GYRO_RAW
                 and abs(row["encoder_left"]) <= STILL_COUNTS
                 and abs(row["encoder_right"]) <= STILL_COUNTS)
        if not still:
            self._still_sum, self._still_n = 0.0, 0
            return
        self._still_sum += row["gyro_turn"]
        self._still_n += 1
        if self._still_n >= CALIBRATE_TICKS:
            self.gyro_offset = self._still_sum / self._still_n
            self.calibrated = True
            self._still_sum, self._still_n = 0.0, 0
