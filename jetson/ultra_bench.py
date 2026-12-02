#!/usr/bin/env python3
"""Bench test for the firmware's ultrasonic stop
(docs/2026-12-02-ultrasonic-stop-bench-test.md).

Streams one $V command at 20 Hz, the way the follow app does, and prints the
ultrasonic reading and the stop's state 5 times a second.

    python3 jetson/ultra_bench.py                   just watch, send nothing
    python3 jetson/ultra_bench.py 0.3               stream 0.3 m/s forward
    python3 jetson/ultra_bench.py -0.15             back up
    python3 jetson/ultra_bench.py 0 60              turn in place at 60 deg/s
    python3 jetson/ultra_bench.py 0.3 --seconds 8   stop sending after 8 s

Robot balancing (KEY1 twice) on the floor. Ctrl-C stops it; the power switch
is the emergency stop.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from link import ULTRA_STATES, RobotLink   # noqa: E402

SEND_EVERY = 0.05     # s; the firmware stops 0.3 s after the last command
PRINT_EVERY = 0.2


def describe(row):
    if row is None:
        return "no telemetry yet"
    if "ultra_state" not in row:
        return "this firmware has no ultrasonic stop (flash the new build)"
    state = ULTRA_STATES[row["ultra_state"]] if 0 <= row["ultra_state"] < len(ULTRA_STATES) else "?"
    return (f"ultrasonic {row['ultrasonic_mm']:5d} mm  stop {state:8s}  "
            f"asked {row['cmd_speed']:+4d} mm/s {row['cmd_turn']:+4d} deg/s  "
            f"wheels {row['encoder_left'] + row['encoder_right']:+4d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("speed", nargs="?", type=float, help="m/s, forward positive (omit to only watch)")
    ap.add_argument("turn", nargs="?", type=float, default=0.0, help="deg/s, left positive")
    ap.add_argument("--seconds", type=float, default=None, help="stop sending after this long")
    ap.add_argument("--port", default=None)
    args = ap.parse_args()

    with RobotLink(args.port) as link:
        start = last_print = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                sending = args.speed is not None and (args.seconds is None or now - start < args.seconds)
                if sending:
                    link.drive(args.speed, args.turn)
                if now - last_print >= PRINT_EVERY:
                    last_print = now
                    print(f"{now - start:6.1f} s  {describe(link.latest)}", flush=True)
                time.sleep(SEND_EVERY)
        except KeyboardInterrupt:
            pass
        finally:
            link.stop()


if __name__ == "__main__":
    main()
