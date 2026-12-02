#!/usr/bin/env python3
"""Odometry pass check: drive a square by odometry and see how far from the
start the robot really ends (plan stage 1: within 15 cm and 10 deg).

    python3 jetson/square_test.py              the robot (Jetson or Mac, USB cable)
    python3 jetson/square_test.py --sim        the MuJoCo sim; prints the true error too
    python3 jetson/square_test.py --cw         clockwise (run both: errors that cancel
                                               one way add up the other)
    python3 jetson/square_test.py --side 1     a smaller square

On the robot: about 2.5 m x 2.5 m clear floor. Put a strip of tape at the
outside edge of each wheel and a mark on the floor straight ahead (or line the
robot up with a floor seam) before starting. Balance it (KEY1 twice) and leave
it still: the first second measures the gyro's rest value. It drives forward
`side` metres, turns left 90 deg on the spot, and repeats four times, steering
by odometry only, so it believes it ends where it started (it prints where
exactly, usually within 5 cm). Then measure where the axle's centre really is
from the start (between the tape strips: forward and left of it) and how many
degrees it faces off the start direction. Real minus odometry within 15 cm and
10 deg passes; simply measuring the distance from the start is a little
stricter and fine. Ctrl-C stops it; the power switch is the emergency stop. A log goes to
logs/square_test_<time>.csv (telemetry plus the odometry pose on every row).

If it fails: a heading error that's about the same each run (and opposite for
--cw) is the gyro's scale (Odometry(gyro_scale=...)); a corner that's off but a
heading that's right is the wheel size (odometry.WHEEL_RADIUS).
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from link import COLUMNS                 # noqa: E402
from odometry import Odometry, wrap      # noqa: E402

SEND_EVERY = 0.05          # s between commands (the firmware stops 0.3 s after the last)
SPEED = 0.3                # m/s along each side
ACCEL = 0.4                # m/s^2, speeding up
BRAKE = 0.5                # m/s^2, slowing for the corner (keeps the lean small)
TURN_GAIN = 3.0            # deg/s per degree of heading error
TURN_MAX = 60.0            # deg/s on the corners
HEADING_GAIN = 2.0         # deg/s per degree of drift, while driving a side
DONE_DEG = 1.5             # a corner is done within this ...
DONE_S = 0.4               # ... held for this long
SETTLE_S = 1.0             # standing still between moves
LAG_S = 0.6                # the balancing robot keeps rolling this long after a slow-down command
CREEP = 0.08               # m/s, the final approach to a corner
CORNER_M = 0.02            # a side is done within this of its corner
LEG_TIMEOUT_S = 20.0
PASS_M, PASS_DEG = 0.15, 10.0


def drive_square(link, odo, wait, side=2.0, ccw=True, speed=SPEED, say=print):
    """Drive the square by odometry. link: RobotLink or SimLink, with odo
    already receiving its rows. wait(s): lets time pass. Returns the final pose."""
    turn_sign = 1 if ccw else -1

    def hold(seconds):
        for _ in range(round(seconds / SEND_EVERY)):
            link.drive(0.0, 0.0)
            wait(SEND_EVERY)

    def face(target):
        held, spent = 0.0, 0.0
        while held < DONE_S:
            err = math.degrees(wrap(target - odo.heading))
            turn = max(-TURN_MAX, min(TURN_MAX, TURN_GAIN * err))
            link.drive(0.0, turn)
            wait(SEND_EVERY)
            held = held + SEND_EVERY if abs(err) < DONE_DEG else 0.0
            spent += SEND_EVERY
            if spent > LEG_TIMEOUT_S:
                raise RuntimeError(f"corner didn't finish: still {err:.1f} deg off")

    def side_to(x0, y0, heading):
        """Drive along the line from corner (x0, y0) at `heading` to the next corner."""
        ux, uy = math.cos(heading), math.sin(heading)
        v, spent, creeping = 0.0, 0.0, False

        def steer():
            cross = -(odo.x - x0) * uy + (odo.y - y0) * ux       # left of the line +
            aim = heading - math.atan2(cross, 0.5)               # back toward the line
            return max(-TURN_MAX, min(TURN_MAX, HEADING_GAIN * math.degrees(wrap(aim - odo.heading))))

        while True:
            left = side - ((odo.x - x0) * ux + (odo.y - y0) * uy)
            if not creeping:
                # Brake for where it will be once the lean catches up, not where it is.
                ahead = left - max(odo.v, 0.0) * LAG_S
                want = min(speed, math.sqrt(2 * BRAKE * max(ahead, 0.0)))
                v = min(want, v + ACCEL * SEND_EVERY) if want > v else max(want, v - BRAKE * SEND_EVERY)
                if v == 0.0:
                    hold(SETTLE_S)                               # let it come to rest, then fix up
                    creeping = True
                    continue
                link.drive(v, steer())
            else:
                if abs(left) <= CORNER_M:
                    break
                link.drive(math.copysign(CREEP, left), 0.0)
            wait(SEND_EVERY)
            spent += SEND_EVERY
            if spent > LEG_TIMEOUT_S:
                raise RuntimeError(f"side didn't finish: {left:.2f} m to go")

    say("Measuring the gyro at rest: keep the robot still...")
    wait(1.5)          # no commands yet: under one, the firmware's turn loop hides the gyro's rest value
    say(f"  gyro rest {odo.gyro_rest:.2f} raw"
        + ("" if odo.gyro_rest_measured else " (default: the robot moved, or no rows)"))
    corners = [(0.0, 0.0), (side, 0.0), (side, side * turn_sign), (0.0, side * turn_sign)]
    for i in range(4):
        heading = wrap(turn_sign * i * math.pi / 2)
        face(heading)
        hold(SETTLE_S / 2)
        x0, y0 = corners[i]
        side_to(x0, y0, heading)
        hold(SETTLE_S)
        say(f"  side {i + 1}: odometry at x {odo.x:+.3f} y {odo.y:+.3f} m, "
            f"heading {math.degrees(odo.heading):+.1f} deg")
    face(0.0)
    hold(SETTLE_S)
    return odo.pose


class _Truth:
    """The sim robot's true pose relative to where it stood at the start."""
    def __init__(self, robot):
        self.robot = robot
        self.x0, self.y0 = robot.data.qpos[0], robot.data.qpos[1]
        self.h0 = math.radians(robot.heading_deg())

    def now(self):
        dx, dy = self.robot.data.qpos[0] - self.x0, self.robot.data.qpos[1] - self.y0
        c, s = math.cos(-self.h0), math.sin(-self.h0)
        return (c * dx - s * dy, s * dx + c * dy,
                wrap(math.radians(self.robot.heading_deg()) - self.h0))


def run_sim(side=2.0, ccw=True, speed=SPEED, say=print):
    """The square in the sim. Returns (odometry pose, true (x, y, heading)),
    both from where the robot stood when odometry started."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))
    from sim_link import SimLink
    sim = SimLink()
    truth = _Truth(sim.robot)
    odo = Odometry()
    sim.on_row = odo.update
    pose = drive_square(sim, odo, sim.advance, side, ccw, speed, say)
    return pose, truth.now()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sim", action="store_true", help="drive the MuJoCo sim instead")
    ap.add_argument("--cw", action="store_true", help="clockwise (turn right at the corners)")
    ap.add_argument("--side", type=float, default=2.0, help="side length, m (default 2)")
    ap.add_argument("--speed", type=float, default=SPEED, help="m/s along the sides")
    args = ap.parse_args()

    if args.sim:
        pose, (tx, ty, th) = run_sim(args.side, not args.cw, args.speed)
        err = math.hypot(pose.x - tx, pose.y - ty)
        derr = abs(math.degrees(wrap(pose.heading - th)))
        print(f"\nOdometry: x {pose.x:+.3f} y {pose.y:+.3f} m, heading {math.degrees(pose.heading):+.1f} deg")
        print(f"Truth:    x {tx:+.3f} y {ty:+.3f} m, heading {math.degrees(th):+.1f} deg")
        ok = err <= PASS_M and derr <= PASS_DEG
        print(f"Error {err * 100:.1f} cm, {derr:.1f} deg: {'PASS' if ok else 'FAIL'} "
              f"(within {PASS_M * 100:.0f} cm and {PASS_DEG:.0f} deg)")
        sys.exit(0 if ok else 1)

    from link import RobotLink
    logs = Path(__file__).resolve().parent.parent / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"square_test_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    odo = Odometry()
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(COLUMNS + ["odo_x", "odo_y", "odo_heading_deg", "odo_wheel_heading_deg"])

        def on_row(row):
            p = odo.update(row)
            out.writerow([row.get(c, "") for c in COLUMNS]
                         + [f"{p.x:.4f}", f"{p.y:.4f}", f"{math.degrees(p.heading):.2f}",
                            f"{math.degrees(odo.wheel_heading):.2f}"])

        with RobotLink(on_row=on_row) as robot:
            try:
                pose = drive_square(robot, odo, time.sleep, args.side, not args.cw, args.speed)
            finally:
                robot.stop()
    print(f"\nOdometry says: x {pose.x:+.3f} y {pose.y:+.3f} m, heading "
          f"{math.degrees(pose.heading):+.1f} deg (wheels alone: "
          f"{math.degrees(odo.wheel_heading):+.1f} deg).")
    print(f"Skipped telemetry lines: {odo.skipped_ticks}, breaks: {odo.breaks}. Log: {path}")
    print("Now measure: the axle centre's distance from the start mark, and the angle off\n"
          f"the start direction. Pass: within {PASS_M * 100:.0f} cm and {PASS_DEG:.0f} deg.")


if __name__ == "__main__":
    main()
