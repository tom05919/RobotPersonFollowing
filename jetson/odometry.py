"""Where the robot is: wheel encoders and the turn gyro, integrated from the
200 Hz telemetry into a Pose2D in the odometry frame.

    from link import RobotLink
    from odometry import Odometry
    odo = Odometry()
    with RobotLink(on_row=odo.update) as robot:   # or SimLink(on_row=odo.update)
        ...
        pose = odo.pose          # world.Pose2D: x, y (m), heading (rad, left +), v, omega, pitch
        then = odo.pose_at(t)    # interpolated, for points stamped in the last 2 s

The odometry frame starts where the robot is at the first row: x forward,
y left, heading 0. Nothing in here opens a port or starts a thread, so the
same code runs on the robot, in the sim and in tests.

How it works:
- Heading comes from the turn gyro, not the wheels. A balancing robot's
  wheels scrub and slip when it turns on the spot; the gyro doesn't care.
- The gyro's resting value drifts from power-up to power-up (7.5 raw units
  measured, about 0.46 deg/s: 27 deg a minute if left uncorrected), so it is
  measured again over the first second the robot stands without turning and
  without a Jetson command. Under a Jetson command (state 14) the firmware's
  turn-rate loop holds the gyro's *reading* at its own fixed 7.5, so the
  robot creeps round instead and averaging then would only measure 7.5 back.
  Before KEY1 (motors off) or balancing in the stop state, nothing steers
  by the gyro, so it reads true. Start sending commands after that second.
- While the motors are off (lifted, fallen, low battery) the wheels spin
  freely and say nothing about the floor: only the gyro is used.
- Distance comes from the mean of the two encoders, plus the change in tilt:
  the encoders count the wheels' turn relative to the body, so a body that
  leans forward on a still wheel reads as rolling backward.
- Telemetry lines the firmware skips (gaps in `tick`) are filled in assuming
  the wheels kept the speed of the next line. A gap over MAX_GAP_S, or a tick
  that goes backward (the robot rebooted), is not integrated.

Pass check (plan, stage 1): a 2 m square driven by command ends within 15 cm
and 10 deg of where odometry says it is. jetson/square_test.py runs it.
"""
import math
from collections import deque

from world import Pose2D

TICK = 0.005                         # s per telemetry row (the 200 Hz MPU6050 interrupt)
COUNTS_PER_REV = 1320                # 4 x 11 x 30 (app_motor.h), per wheel turn
WHEEL_RADIUS = 0.0335                # m (sim/balance_car.xml; 67 mm wheels)
M_PER_COUNT = 2 * math.pi * WHEEL_RADIUS / COUNTS_PER_REV
TRACK = 0.161                        # m between tyre centres (balance_car.xml); wheel heading only
GYRO_LSB_PER_DPS = 16.4              # MPU6050 at +/-2000 deg/s
GYRO_REST_DEFAULT = 7.5              # raw turn gyro at rest, measured on three logs
CALIBRATE_ROWS = 200                 # 1 s of standing still to measure the gyro's rest value
CALIBRATE_MIN_ROWS = 40              # ... at least 0.2 s, or keep the default
STILL_COUNTS = 2                     # |left - right| counts per tick that still count as not turning
STILL_DPS = 3.0                      # ... and the gyro under this far from the rest value
STATE_VELOCITY = 14                  # link.STATE_VELOCITY: under a Jetson command
MAX_GAP_S = 0.25                     # longer telemetry gaps aren't integrated
SPEED_FILTER_S = 0.05                # low-pass on v and omega (one count per tick = 3 cm/s)
HISTORY_S = 2.0                      # how far back pose_at() reaches


def wrap(angle):
    """Angle in radians to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class Odometry:
    def __init__(self, gyro_rest=None, gyro_scale=1.0, use_tilt=True,
                 x=0.0, y=0.0, heading=0.0):
        """gyro_rest: raw turn-gyro value at rest; None measures it over the first
        standing second (falls back to GYRO_REST_DEFAULT if the robot moves first).
        gyro_scale: multiplies the gyro's rate; set it from a 10-turn spin if the
        square test shows a heading error that grows with the angle turned.
        use_tilt: add the body's change in tilt to the wheel distance."""
        self.gyro_scale = gyro_scale
        self.use_tilt = use_tilt
        self.gyro_rest = GYRO_REST_DEFAULT if gyro_rest is None else float(gyro_rest)
        self.calibrated = gyro_rest is not None    # True once the rest value is measured or given
        self.gyro_rest_measured = False            # True if it was measured on this run
        self._cal_sum = 0.0
        self._cal_rows = 0
        self.history = deque(maxlen=int(HISTORY_S / TICK) + 1)
        self.reset(x, y, heading)

    def reset(self, x=0.0, y=0.0, heading=0.0):
        """Put the robot at (x, y, heading) from the next row on. Keeps the gyro calibration."""
        self.x, self.y, self.heading = x, y, wrap(heading)
        self.wheel_heading = self.heading     # from the encoders alone, to compare with the gyro
        self.v = self.omega = self.pitch = 0.0
        self.distance = 0.0                   # m driven, forward minus backward
        self.rows = 0
        self.skipped_ticks = 0                # telemetry lines the firmware didn't send
        self.breaks = 0                       # gaps too long to integrate, reboots
        self._last_tick = None
        self._last_pitch = None
        self._cal_time = 0.0                  # s integrated with the default rest value
        self.history.clear()
        self.pose = Pose2D(t=0.0, x=x, y=y, heading=self.heading)

    # ---- one telemetry row -------------------------------------------------
    def update(self, row, t=None):
        """row: telemetry dict (link.COLUMNS). t: its time in your clock (s);
        default the robot's own tick clock. Returns the new Pose2D."""
        tick = row["tick"]
        pitch = math.radians(row["angle_x100"] / 100)
        gyro = row["gyro_turn"]
        left, right = row["encoder_left"], row["encoder_right"]
        if t is None:
            t = tick * TICK
        self.rows += 1

        steps = 1 if self._last_tick is None else tick - self._last_tick
        if self._last_tick is not None and (steps <= 0 or steps * TICK > MAX_GAP_S):
            self.breaks += 1                  # rebooted, or a long silence: start over from here
            steps = 0
            self._last_pitch = pitch
        self._last_tick = tick
        if steps > 1:
            self.skipped_ticks += steps - 1
        if steps == 0:
            if not self.calibrated:
                self._calibrate(gyro, left, right, row)
            return self._publish(t, pitch)

        dt = steps * TICK
        rate = (gyro - self.gyro_rest) / GYRO_LSB_PER_DPS * self.gyro_scale   # deg/s, left +
        dheading = math.radians(rate) * dt
        if not self.calibrated:
            self._cal_time += dt
        if row.get("motors_off"):
            ds = 0.0                          # freewheeling: the gyro still sees it turned
            left = right = 0
        else:
            ds = (left + right) / 2 * M_PER_COUNT * steps
            if self.use_tilt and self._last_pitch is not None:
                ds += WHEEL_RADIUS * (pitch - self._last_pitch)
        self._last_pitch = pitch

        mid = self.heading + dheading / 2     # midpoint rule: exact for arcs
        self.x += ds * math.cos(mid)
        self.y += ds * math.sin(mid)
        self.heading = wrap(self.heading + dheading)
        self.wheel_heading = wrap(self.wheel_heading
                                  + (right - left) * M_PER_COUNT * steps / TRACK)
        self.distance += ds
        if not self.calibrated:               # after integrating, so the correction covers this row
            self._calibrate(gyro, left, right, row)

        k = min(dt / SPEED_FILTER_S, 1.0)
        self.v += k * (ds / dt - self.v)
        self.omega += k * (dheading / dt - self.omega)
        return self._publish(t, pitch)

    __call__ = update                         # so it can be RobotLink(on_row=odo)

    def _publish(self, t, pitch):
        self.pitch = pitch
        self.pose = Pose2D(t=t, x=self.x, y=self.y, heading=self.heading,
                           v=self.v, omega=self.omega, pitch=pitch)
        self.history.append(self.pose)
        return self.pose

    def _calibrate(self, gyro, left, right, row):
        # Balancing, the wheels rock back and forth even when standing, which
        # doesn't turn the robot. Not turning = wheels together, gyro near rest,
        # and no Jetson command (whose turn loop would hide a wrong rest value).
        still = (row.get("state") != STATE_VELOCITY
                 and abs(left - right) <= STILL_COUNTS
                 and abs(gyro - self.gyro_rest) < STILL_DPS * GYRO_LSB_PER_DPS)
        if still:
            self._cal_sum += gyro
            self._cal_rows += 1
            if self._cal_rows >= CALIBRATE_ROWS:
                self._finish_calibration()
        elif self._cal_rows >= CALIBRATE_MIN_ROWS:
            self._finish_calibration()        # it started moving: use what we have
        else:
            self.calibrated = True            # moved straight away: keep the default

    def _finish_calibration(self):
        measured = self._cal_sum / self._cal_rows
        # The rows so far were integrated with the old rest value: take that back.
        # (The rate before calibration counted (gyro - old); it should have been (gyro - new).)
        wrong = math.radians((measured - self.gyro_rest) / GYRO_LSB_PER_DPS * self.gyro_scale)
        self.heading = wrap(self.heading - wrong * self._cal_time)
        self.gyro_rest = measured
        self.gyro_rest_measured = True
        self.calibrated = True

    # ---- looking back -------------------------------------------------------
    def pose_at(self, t):
        """The pose at time t (same clock as update's t), linearly interpolated
        between rows, clamped to the last HISTORY_S. For de-skewing a LiDAR scan
        and tilt-filtering it point by point. None before the first row."""
        h = self.history
        if not h:
            return None
        if t <= h[0].t:
            return h[0]
        if t >= h[-1].t:
            return h[-1]
        lo, hi = 0, len(h) - 1                 # binary search: deque indexing is O(n) at the ends' far side
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if h[mid].t <= t:
                lo = mid
            else:
                hi = mid
        a, b = h[lo], h[hi]
        f = (t - a.t) / (b.t - a.t) if b.t > a.t else 0.0

        def lerp(p, q):
            return p + f * (q - p)
        return Pose2D(t=t, x=lerp(a.x, b.x), y=lerp(a.y, b.y),
                      heading=wrap(a.heading + f * wrap(b.heading - a.heading)),
                      v=lerp(a.v, b.v), omega=lerp(a.omega, b.omega),
                      pitch=lerp(a.pitch, b.pitch))
