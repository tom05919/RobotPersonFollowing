#!/usr/bin/env python3
"""Hold a speed for a few seconds and say how much the robot had left at it.
Run it after flashing a new speed limit (firmware/APP/drive_cmd.h), before
follow_person.py is allowed that speed. docs/2026-12-14-how-fast.md has why.

    python3 jetson/speed_test.py                     0.5, 0.55 then 0.6 m/s, on the robot (USB cable)
    python3 jetson/speed_test.py --speeds 0.5,0.55   other speeds, slowest first
    python3 jetson/speed_test.py --sim               the simulation instead (Mac, needs mujoco)

Robot on the floor in a clear hall, balancing (KEY1 twice), on the pack it
will run on. Each speed is its own run straight ahead: about 4 m at 0.6 m/s.
It says how far, then waits for Enter, so you can carry it back or turn it
round first. It ramps up and brakes as the follow stack does, never turns,
and stops for good the moment the motors go off. Ctrl-C stops it; the power
switch is the emergency stop. A log goes to logs/speed_test_<time>.csv.

Per speed it prints what it held and how near the firmware was to three
limits (the numbers are for Normal mode):
- the speed loop's integral, as a share of its clamp. At the clamp the robot
  cannot hold the speed and has nothing left to brake with.
- the encoder sum per tick. Pick_Up() cuts the motors past 50 after a jolt.
- how far it went after the last full-speed command. Past the gap at which
  the LiDAR gate starts to slow it, it reaches what it was slowed for.
It also prints the integral standing still: about 23% with Mid_Angle 0,
near 0 once Mid_Angle is trimmed to the angle the robot stands at.
"""
import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from follow import FollowController                       # noqa: E402
from link import COLUMNS, RobotLink                       # noqa: E402
from odometry import M_PER_COUNT, TICK                    # noqa: E402
from step_test import SEND_EVERY, sim_clock, stop_robot   # noqa: E402

SPEEDS = (0.5, 0.55, 0.6)   # m/s, slowest first: a speed that fails ends the test
HOLD_S = 5.0                # s at each speed; measured over the second half
LISTEN_S = 1.0              # s standing still before the first run
SETTLE_S = 2.0              # s of zero command after braking
# Velocity_PI() in firmware/APP/PID/pid_control.c
VELOCITY_KP = 130.0         # PWM per count of the low-passed encoder sum (Velocity_Kp / 100)
VELOCITY_KI = 0.65          # PWM per count of Encoder_Integral (Velocity_Ki / 100)
ENCODER_FILTER = 0.84       # its low-pass keeps this much of the last tick's value
INTEGRAL_CLAMP = 10000      # 8000 until 2026-12-14
MOTOR_PWM_LIMIT = 2600      # PWM_Limit() in app_control.c
# What passes (docs/2026-12-14-how-fast.md)
INTEGRAL_OK = 0.90          # of the clamp. 0.5 m/s ran at 0.84 on 2026-12-13
ENCODER_SUM_OK = 45         # counts a tick. Pick_Up() acts past 50
STOP_OK_M = 0.68            # m from the last full-speed command: the gap at which the LiDAR gate
                            #   starts to slow the robot (slow_gap, safety.lidar_speed_caps)


@dataclass
class Held:
    asked: float            # m/s
    cmd_mm_s: int           # what the firmware used: less than asked if it clamps lower
    speed: float            # m/s held, second half of the hold
    integral: float         # most of the run, as a share of INTEGRAL_CLAMP
    encoder_sum: int        # most in one tick while driving
    pwm: float              # mean motor PWM, second half of the hold
    stop_m: float           # farthest it got past where the last full-speed command went out
    lean_deg: float         # most it leaned from how it stood
    ended: str              # "" or why the run was cut short

    def problems(self):
        out = [self.ended] if self.ended else []
        if self.cmd_mm_s != round(self.asked * 1000):
            out.append(f"the firmware used {self.cmd_mm_s} mm/s, not {self.asked * 1000:.0f}: "
                       "its limit is lower (DRIVE_SPEED_LIMIT, firmware/APP/drive_cmd.h)")
        if self.integral >= INTEGRAL_OK:
            out.append(f"speed loop's integral at {self.integral:.1%} of its clamp "
                       f"(under {INTEGRAL_OK:.0%} passes)")
        if self.encoder_sum >= ENCODER_SUM_OK:
            out.append(f"encoder sum {self.encoder_sum} in a tick (under {ENCODER_SUM_OK} passes)")
        if self.stop_m >= STOP_OK_M:
            out.append(f"took {self.stop_m:.2f} m to stop (under {STOP_OK_M:.2f} passes)")
        return out

    @property
    def ok(self):
        return not self.problems()

    def __str__(self):
        return (f"asked {self.asked:.2f} m/s  held {self.speed:.2f}  integral {self.integral:5.1%}  "
                f"encoder sum {self.encoder_sum:2d}  motor PWM {self.pwm:4.0f} of {MOTOR_PWM_LIMIT}  "
                f"lean {self.lean_deg:4.1f} deg  stop {self.stop_m:.2f} m   "
                + ("ok" if self.ok else "NOT ok: " + "; ".join(self.problems())))


@dataclass
class Result:
    standing_integral: float    # share of INTEGRAL_CLAMP, before the first run
    standing_deg: float
    runs: list


def integrals(rows):
    """Velocity_PI()'s Encoder_Integral on each row. The telemetry does not
    carry it, but velocity_pwm = KP x low-passed encoder sum - KI x integral."""
    out, smooth = [], None
    for row in rows:
        total = row["encoder_left"] + row["encoder_right"]
        smooth = total if smooth is None else ENCODER_FILTER * smooth + (1 - ENCODER_FILTER) * total
        out.append((VELOCITY_KP * smooth - row["velocity_pwm"]) / VELOCITY_KI)
    return out


def metres(counts):
    """Both encoders' counts added together, as distance along the floor."""
    return counts / 2 * M_PER_COUNT


def room_needed(speed, hold_s=HOLD_S):
    return speed ** 2 / (2 * FollowController.ACCEL) + speed * hold_s + STOP_OK_M


def run(link, wait, speeds=SPEEDS, hold_s=HOLD_S, log=None, ready=None):
    """link: RobotLink or SimLink. wait(seconds): lets time pass. log(row):
    optional, called with every telemetry row. ready(speed): optional, called
    before each run; returns once the way is clear."""
    rows = []

    def on_row(row):
        rows.append(row)
        if log:
            log(row)
    link.on_row = on_row

    wait(LISTEN_S)
    standing = list(rows)
    if not standing:
        print("No telemetry: is the robot on, KEY1 pressed twice, the cable in?")
        return Result(0.0, 0.0, [])
    if standing[-1].get("motors_off"):
        print("The motors are off: stand the robot up and press KEY1 first.")
        return Result(0.0, 0.0, [])
    stance = statistics.median(r["angle_x100"] for r in standing) / 100
    result = Result(statistics.median(integrals(standing)) / INTEGRAL_CLAMP, stance, [])
    print(f"Standing: integral {result.standing_integral:.0%} of its clamp, angle {stance:+.2f} deg.")

    for asked in speeds:
        if ready:
            ready(asked)
        start, checked = len(rows), len(rows)
        first_full = last_full = None
        ended = ""

        def send(speed):
            """One command and SEND_EVERY of waiting. False once the robot has given up."""
            nonlocal checked, ended
            link.drive(speed, 0.0)
            wait(SEND_EVERY)
            new, checked = rows[checked:], len(rows)
            if any(r.get("motors_off") for r in new):
                ended = "motors off (fell, picked up or low battery)"
            elif any(r.get("latched") for r in new):
                ended = "latched (a key press took over)"
            return not ended

        speed, alive = 0.0, True
        while alive and speed < asked:                          # up
            speed = min(asked, speed + FollowController.ACCEL * SEND_EVERY)
            if speed == asked:
                break
            alive = send(speed)
        for _ in range(round(hold_s / SEND_EVERY)):             # hold
            if not alive:
                break
            first_full = len(rows) if first_full is None else first_full
            last_full = len(rows)
            alive = send(asked)
        while alive and speed > 0.0:                            # down
            speed = max(0.0, speed - FollowController.BRAKE * SEND_EVERY)
            alive = send(speed)
        for _ in range(round(SETTLE_S / SEND_EVERY)):
            if not alive:
                break
            alive = send(0.0)

        driving = rows[start:last_full] if last_full else rows[start:]
        window = rows[(first_full + last_full) // 2:last_full] if last_full else []
        after = rows[last_full:] if last_full else []
        counts = [r["encoder_left"] + r["encoder_right"] for r in window]
        past = accumulate(r["encoder_left"] + r["encoder_right"] for r in after)
        held = Held(
            asked=asked,
            cmd_mm_s=max((r.get("cmd_speed", 0) for r in window), default=0),
            speed=metres(sum(counts)) / (len(counts) * TICK) if counts else 0.0,
            integral=max(integrals(rows)[start:], default=0.0) / INTEGRAL_CLAMP,
            encoder_sum=max((abs(r["encoder_left"] + r["encoder_right"]) for r in driving), default=0),
            pwm=statistics.fmean((abs(r["motor_left"]) + abs(r["motor_right"])) / 2 for r in window)
            if window else 0.0,
            stop_m=metres(max(past, default=0)),
            lean_deg=max((abs(r["angle_x100"] / 100 - stance) for r in rows[start:]), default=0.0),
            ended=ended)
        result.runs.append(held)
        print(f"  {held}")
        if not alive:
            link.drive(0.0, 0.0)
            print("Stopped there: nothing faster was tried.")
            break
        if not held.ok:
            print("Stopped there: nothing faster was tried.")
            break
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sim", action="store_true", help="the simulation instead of the robot")
    ap.add_argument("--speeds", default=",".join(map(str, SPEEDS)), help="m/s, slowest first")
    ap.add_argument("--seconds", type=float, default=HOLD_S, help="held at each speed")
    args = ap.parse_args()
    speeds = [float(s) for s in args.speeds.split(",")]

    if args.sim:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))
        from sim_link import SimLink
        link = SimLink()
        link.advance(2.0)                               # let it stand up
        result = run(link, sim_clock(link), speeds, args.seconds)
    else:
        link = RobotLink()
        log_dir = Path(__file__).resolve().parent.parent / "logs"
        log_dir.mkdir(exist_ok=True)
        rows_log = log_dir / time.strftime("speed_test_%Y%m%d_%H%M%S.csv")
        out = rows_log.open("w")
        out.write(",".join(COLUMNS) + "\n")

        def log(row):
            out.write(",".join(str(row.get(c, 0)) for c in COLUMNS) + "\n")

        def ready(speed):
            input(f"Next: {speed:.2f} m/s. It needs {room_needed(speed, args.seconds):.1f} m clear "
                  "straight ahead. Enter to go, Ctrl-C to stop. ")

        try:
            result = run(link, time.sleep, speeds, args.seconds, log, ready)
        except KeyboardInterrupt:
            print("\nCtrl-C: stopping.")
            result = None
        finally:
            stop_robot(link, time.sleep)
            link.close()
            out.close()
            print(f"Log: {rows_log}")
    if result is None or not result.runs:
        return 1
    passed = [r.asked for r in result.runs if r.ok]
    print(f"\n{len(passed)}/{len(speeds)} speeds passed"
          + (f"; fastest {max(passed):.2f} m/s." if passed else "."))
    return 0 if len(passed) == len(speeds) else 1


if __name__ == "__main__":
    sys.exit(main())
