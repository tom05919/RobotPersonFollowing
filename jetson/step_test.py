#!/usr/bin/env python3
"""Drive the robot through speed and turn steps and compare what it did with
what it was asked. Run it before follow_person.py, after flashing the firmware
with the Jetson command.

    python3 jetson/step_test.py         the robot, over the USB cable (Jetson or Mac)
    python3 jetson/step_test.py --sim   the simulation instead (Mac, needs mujoco)

Robot on the floor, about 2 m clear all round, balancing (KEY1 twice). It
moves about 1 m forward and back and turns on the spot. Ctrl-C stops it;
the power switch is the emergency stop. A log goes to logs/step_test_<time>.csv.

First a sign check: a plain 0.5 s "turn left" key command, which doesn't use
the new turn loop. If the gyro reads that turn the wrong way round, the test
stops before any closed-loop turn: a reversed sign would make the turn loop
spin the robot at full push.
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from link import COLUMNS, RobotLink   # noqa: E402

GYRO_REST = 7.5                   # raw turn gyro at rest (TURN_GYRO_OFFSET in the firmware)
GYRO_PER_DPS = 16.4
M_PER_COUNT = 3.14159 * 0.067 / 1320          # wheel circumference / counts per turn
TICK = 0.005
SEND_EVERY = 0.05                 # s between commands (firmware times out after 0.3)
TOLERANCE = 0.20                  # robot within 20% of the target (the design's check)
KEY_LEFT = b"$3,0,0,0,0,0,0,0,0,0#"
KEY_STOP = b"$0,0,0,0,0,0,0,0,0,0#"
# (speed m/s, turn deg/s, seconds). Measured over the second half of each step.
STEPS = [(0.0, 30, 2.0), (0.0, -30, 2.0), (0.0, 60, 2.0), (0.0, -60, 2.0),
         (0.0, 120, 1.5), (0.0, -120, 1.5),
         (0.2, 0, 3.0), (0.0, 0, 2.0), (-0.2, 0, 3.0), (0.0, 0, 2.0),
         (0.3, 0, 2.5), (0.3, 45, 2.0), (0.0, 0, 2.0)]


@dataclass
class StepResult:
    speed: float
    turn: float
    measured_speed: float
    measured_turn: float
    ok: bool

    def __str__(self):
        return (f"asked {self.speed:+.2f} m/s {self.turn:+4.0f} deg/s   got "
                f"{self.measured_speed:+.2f} m/s {self.measured_turn:+6.1f} deg/s   "
                f"{'ok' if self.ok else 'OFF'}")


@dataclass
class Result:
    sign_ok: bool
    steps: list
    timeout_ok: bool = False


def turn_dps(row):
    return (row["gyro_turn"] - GYRO_REST) / GYRO_PER_DPS


def speed_mps(row):
    return (row["encoder_left"] + row["encoder_right"]) / 2 * M_PER_COUNT / TICK


def close(got, want):
    if want == 0:
        return True                                    # standing steps aren't graded
    return abs(got - want) <= TOLERANCE * abs(want)


def sim_clock(sim):
    return sim.advance


def run(link, wait, log=None):
    """link: RobotLink or SimLink. wait(seconds): lets time pass. log(row): optional,
    called with every telemetry row."""
    rows = []

    def on_row(row):
        rows.append(row)
        if log:
            log(row)
    link.on_row = on_row

    def hold(seconds, speed=None, turn=0.0, key=None):
        """Keep sending for `seconds`; returns the rows that arrived meanwhile."""
        start = len(rows)
        for _ in range(round(seconds / SEND_EVERY)):
            if key:
                link.send_key(key)
            elif speed is not None:
                link.drive(speed, turn)
            wait(SEND_EVERY)
        return rows[start:]

    print("Sign check: 0.5 s of the plain 'turn left' key command...")
    hold(1.0)                                           # just listen: robot standing?
    if not rows:
        print("No telemetry: is the robot on, KEY1 pressed twice, the new firmware flashed?")
        return Result(False, [])
    got = hold(0.5, key=KEY_LEFT)
    hold(1.0, key=KEY_STOP)
    rate = sum(turn_dps(r) for r in got) / max(len(got), 1)
    if rate < -2:
        print(f"The gyro says {rate:.0f} deg/s for a LEFT turn: its sign is the other way round.\n"
              "Set TURN_GYRO_SIGN to -1.0f in firmware/APP/drive_cmd.c (and -1.0 in\n"
              "sim/drive_cmd.py), reflash, and run this again. Nothing else was sent.")
        return Result(False, [])
    if rate < 2:
        print(f"The robot hardly turned ({rate:.1f} deg/s). Is it balancing on the floor?")
        return Result(False, [])
    print(f"  ok: left turn read as {rate:+.0f} deg/s.\n")

    results = []
    print("Steps (second half of each step):")
    for speed, turn, seconds in STEPS:
        got = hold(seconds, speed, turn)
        half = got[len(got) // 2:] or got
        ms = sum(speed_mps(r) for r in half) / max(len(half), 1)
        mt = sum(turn_dps(r) for r in half) / max(len(half), 1)
        res = StepResult(speed, turn, ms, mt, close(ms, speed) and close(mt, turn))
        results.append(res)
        print(f"  {res}")
        if rows and rows[-1].get("latched"):
            print("The robot is latched (a key press): stopping.")
            break

    print("\nTimeout: stop sending; the robot should stop by itself within 0.3 s...")
    wait(1.0)
    last = rows[-1] if rows else {}
    timeout_ok = last.get("state") == 0 and last.get("cmd_speed") == 0
    print("  ok: stopped." if timeout_ok else f"  NOT stopped: state {last.get('state')}, "
          f"cmd {last.get('cmd_speed')} mm/s")
    return Result(True, results, timeout_ok)


def stop_robot(link, wait):
    """The stop when the script ends, however it ends. The plain stop key, not
    link.stop(): that is a $V packet, which runs the turn loop, and this also
    runs after a failed sign check."""
    for _ in range(3):
        link.send_key(KEY_STOP)
        wait(0.05)


def main():
    if "--sim" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))
        from sim_link import SimLink
        link = SimLink()
        link.advance(2.0)                               # let it stand up
        result = run(link, sim_clock(link))
    else:
        link = RobotLink()
        log_dir = Path(__file__).resolve().parent.parent / "logs"
        log_dir.mkdir(exist_ok=True)
        rows_log = log_dir / time.strftime("step_test_%Y%m%d_%H%M%S.csv")
        out = rows_log.open("w")
        out.write(",".join(COLUMNS) + "\n")

        def wait(seconds):
            time.sleep(seconds)

        def log(row):
            out.write(",".join(str(row.get(c, 0)) for c in COLUMNS) + "\n")

        try:
            result = run(link, wait, log)
        except KeyboardInterrupt:
            print("\nCtrl-C: stopping.")
            result = None
        finally:
            stop_robot(link, time.sleep)
            link.close()
            out.close()
            print(f"Log: {rows_log}")
    if result is None:
        return 1
    graded = [r for r in result.steps if r.speed or r.turn]
    passed = sum(r.ok for r in graded)
    print(f"\n{passed}/{len(graded)} steps within {TOLERANCE:.0%}; timeout "
          f"{'ok' if result.timeout_ok else 'NOT ok'}.")
    return 0 if result.sign_ok and passed == len(graded) and result.timeout_ok else 1


if __name__ == "__main__":
    sys.exit(main())
