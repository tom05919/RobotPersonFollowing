#!/usr/bin/env python3
"""Stage A's check of the odometry: drive a 2 m square by odometry alone and
see how far from the start the robot really ends up.

    python3 jetson/square_test.py           the robot, over the USB cable (Jetson or Mac)
    python3 jetson/square_test.py --sim     the simulation (needs mujoco); prints the true error
    python3 jetson/square_test.py --side 1  a smaller square, in metres

Before: a 2.5 x 2.5 m clear floor. Mark the start with tape: a cross under
the axle and a line along the robot's heading. Switch it on, press KEY1 once
and leave it lying still, then start this: it measures the gyro offset for
a second and then asks you to stand the robot up on the mark (KEY1 again). The square goes forward and to the
LEFT. Ctrl-C stops it; the power switch is the emergency stop, or run
`python3 tools/drive.py --estop` alongside it, as for the step test.

It drives to (side, 0), (side, side), (0, side), back to (0, 0), then turns to
face the way it started. The odometry thinks it is home, so wherever it really
stopped is the odometry's error: measure from the tape cross to the axle, and
the angle between the tape line and the robot. The target (roadmap stage A):
within 15 cm and 10 deg. A log goes to logs/square_test_<time>.csv.
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from link import COLUMNS, RobotLink   # noqa: E402
from odometry import Odometry, wrap_deg   # noqa: E402

SEND_EVERY = 0.05          # s between commands (firmware stops after 0.3 s without one)
SPEED_MPS = 0.25           # cruising speed
MIN_SPEED_MPS = 0.06       # slowest approach (slower and the speed loop barely moves it)
SLOW_DOWN_M = 0.4          # start slowing this far from a corner
ARRIVED_M = 0.02
TURN_DPS = 45.0            # fastest turn on the spot
TURN_GAIN = 2.5            # deg/s of turn command per degree of heading error
FACING_DEG = 2.0           # turned "enough" within this
SETTLE_S = 1.0             # standing still between moves (a balancing robot rocks after a stop)
MOVE_TIMEOUT_S = 20.0
LOG_COLUMNS = COLUMNS + ["x_m", "y_m", "heading_deg", "wheel_heading_deg"]


class Mission:
    """Drive commands from the odometry. link: RobotLink or SimLink;
    wait(seconds) lets time pass (sleep, or advance the sim)."""

    def __init__(self, link, wait, odo, log=None):
        self.link, self.wait, self.odo = link, wait, odo
        self.rows = 0

        def on_row(row):
            odo.update(row)
            self.rows += 1
            if log:
                log(row, odo)
        link.on_row = on_row

    def _send(self, speed, turn):
        if self.link.locked_out:
            raise RuntimeError("A key press latched the robot: stopping.")
        if (self.link.latest or {}).get("motors_off"):
            raise RuntimeError("The motors went off (picked up, fell over or low battery): stopping.")
        self.link.drive(speed, turn)
        self.wait(SEND_EVERY)

    def stand(self, seconds=SETTLE_S):
        for _ in range(round(seconds / SEND_EVERY)):
            self._send(0.0, 0.0)

    def turn_to(self, heading_deg):
        """Turn on the spot to face heading_deg (odometry frame)."""
        for _ in range(round(MOVE_TIMEOUT_S / SEND_EVERY)):
            err = wrap_deg(heading_deg - self.odo.pose.heading_deg)
            if abs(err) < FACING_DEG:
                break
            self._send(0.0, max(-TURN_DPS, min(TURN_DPS, TURN_GAIN * err)))
        else:
            raise RuntimeError(f"didn't face {heading_deg:.0f} deg within {MOVE_TIMEOUT_S:.0f} s")
        self.stand()

    def drive_to(self, x, y):
        """Face (x, y), then drive there, steering at it all the way. Stops on
        arrival or once it has gone past (overshoot shows up in the odometry)."""
        p = self.odo.pose
        self.turn_to(math.degrees(math.atan2(y - p.y_m, x - p.x_m)))
        p = self.odo.pose
        ux, uy = x - p.x_m, y - p.y_m
        length = math.hypot(ux, uy)
        ux, uy = ux / length, uy / length
        for _ in range(round(MOVE_TIMEOUT_S / SEND_EVERY)):
            p = self.odo.pose
            ahead = (x - p.x_m) * ux + (y - p.y_m) * uy      # along the leg, left to go
            if ahead < ARRIVED_M:
                break
            bearing = math.degrees(math.atan2(y - p.y_m, x - p.x_m))
            err = wrap_deg(bearing - p.heading_deg) if ahead > 0.15 else 0.0   # don't chase it up close
            speed = max(MIN_SPEED_MPS, min(SPEED_MPS, SPEED_MPS * ahead / SLOW_DOWN_M))
            self._send(speed, max(-TURN_DPS, min(TURN_DPS, TURN_GAIN * err)))
        else:
            raise RuntimeError(f"didn't reach ({x:.2f}, {y:.2f}) within {MOVE_TIMEOUT_S:.0f} s")
        self.stand()

    def square(self, side, report=print):
        self.odo.reset()
        for x, y in ((side, 0.0), (side, side), (0.0, side), (0.0, 0.0)):
            self.drive_to(x, y)
            p = self.odo.pose
            report(f"  corner ({x:.1f}, {y:.1f}): odometry says ({p.x_m:+.3f}, {p.y_m:+.3f}) m, "
                   f"{p.heading_deg:+.1f} deg")
        self.turn_to(0.0)
        return self.odo.pose


def sim_square(side, report=print):
    """The square in the MuJoCo sim. Returns (odometry pose, true pose), both
    (x m, y m, heading deg) in the start's frame."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))
    from sim_link import SimLink
    link = SimLink()
    odo = Odometry()
    mission = Mission(link, link.advance, odo)
    link.advance(2.0)                                       # let it stand up
    robot = link.robot
    x0, y0, h0 = robot.data.qpos[0], robot.data.qpos[1], robot.heading_deg()
    mission.square(side, report)
    mission.stand()
    c, s = math.cos(math.radians(h0)), math.sin(math.radians(h0))
    dx, dy = robot.data.qpos[0] - x0, robot.data.qpos[1] - y0
    p = odo.pose
    return ((p.x_m, p.y_m, p.heading_deg),
            (c * dx + s * dy, -s * dx + c * dy, wrap_deg(robot.heading_deg() - h0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sim", action="store_true", help="drive the MuJoCo simulation")
    ap.add_argument("--side", type=float, default=2.0, help="side of the square, m (default 2)")
    ap.add_argument("--port", help="serial port (default: find the robot)")
    args = ap.parse_args()

    if args.sim:
        (ox, oy, oh), (tx, ty, th) = sim_square(args.side)
        print(f"\nOdometry: ({ox:+.3f}, {oy:+.3f}) m, {oh:+.1f} deg."
              f"\nTruth:    ({tx:+.3f}, {ty:+.3f}) m, {th:+.1f} deg."
              f"\nError: {math.hypot(tx - ox, ty - oy) * 100:.1f} cm, "
              f"{abs(wrap_deg(th - oh)):.1f} deg (target 15 cm, 10 deg).")
        return 0

    odo = Odometry()
    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / time.strftime("square_test_%Y%m%d_%H%M%S.csv")
    out = log_path.open("w")
    out.write(",".join(LOG_COLUMNS) + "\n")

    def log(row, odo):
        p = odo.pose
        out.write(",".join(str(row.get(c, 0)) for c in COLUMNS)
                  + f",{p.x_m:.4f},{p.y_m:.4f},{p.heading_deg:.2f},{odo.wheel_heading_deg:.2f}\n")

    link = RobotLink(port=args.port)
    mission = Mission(link, time.sleep, odo, log)
    try:
        time.sleep(1.0)
        if not mission.rows:
            print("No telemetry: is the robot on, KEY1 pressed once, the new firmware flashed?")
            return 1
        if link.latest.get("motors_off"):
            print("Measuring the gyro offset: leave the robot lying still...")
            for _ in range(100):
                if odo.calibrated or not link.latest.get("motors_off"):
                    break
                time.sleep(0.1)
        print(f"Gyro offset {odo.gyro_offset:.2f} raw " + ("(measured)." if odo.calibrated else
              "(NOT measured, the default: start this with the robot lying still next time)."))
        print("Stand it up (KEY1 again) and let go; it starts 3 s after it balances...")
        balancing_since = None
        while balancing_since is None or time.monotonic() - balancing_since < 3.0:
            if link.latest.get("motors_off"):
                balancing_since = None
            elif balancing_since is None:
                balancing_since = time.monotonic()
            time.sleep(0.05)
        print(f"Driving a {args.side:.1f} m square, forward and to the left...")
        p = mission.square(args.side)
        print(f"\nDone. The odometry says ({p.x_m:+.3f}, {p.y_m:+.3f}) m, {p.heading_deg:+.1f} deg:"
              f"\nit thinks it is home. Measure the axle's distance from the tape cross and"
              f"\nthe angle to the tape line: that is the odometry's error (target 15 cm, 10 deg)."
              f"\nTravelled {odo.travelled_m:.2f} m; the wheels' heading "
              f"{odo.wheel_heading_deg:+.1f} deg vs the gyro's {odo.heading_deg:+.1f}; "
              f"{odo.gaps} skipped lines.")
        return 0
    except KeyboardInterrupt:
        print("\nCtrl-C: stopping.")
        return 1
    except RuntimeError as e:
        print(f"\n{e}")
        return 1
    finally:
        for _ in range(3):
            link.stop()
            time.sleep(0.05)
        link.close()
        out.close()
        print(f"Log: {log_path}")


if __name__ == "__main__":
    sys.exit(main())
