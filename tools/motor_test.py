#!/usr/bin/env python3
"""Record the motor test into logs/motor_<time>.csv (or logs/<name>.csv).

    cd firmware && make flash-motor-test       firmware that runs the test
    python3 tools/motor_test.py [name]         then this; it stops when the test is done
    cd firmware && make flash                  normal firmware back

Lift the robot so both wheels spin freely, switch the power on and press
KEY1 twice. The wheels start 2 s later and step through PWM levels forward,
then backward (about a minute; see Motor_Test() in firmware/APP/app_control.c).
Emergency stop: the power switch. Fit the sim to it: python3 sim/fit_motor.py
"""
import sys
import time
from pathlib import Path

from log_robot import open_port

COLUMNS = ["tick", "phase", "pwm", "encoder_left", "encoder_right", "battery_mv"]
PHASES = {0: "waiting for KEY1", 1: "running", 2: "done"}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else time.strftime("motor_%Y%m%d_%H%M%S")
    out_path = Path(__file__).resolve().parent.parent / "logs" / f"{name}.csv"
    out_path.parent.mkdir(exist_ok=True)
    port = open_port()
    print(f"Recording {port.port} -> {out_path}")
    print("Lift the robot (wheels free), power switch on, press KEY1 twice.\n")

    rows = skipped = bad = 0
    last_tick = phase = None
    warned = set()
    buf = b""
    with out_path.open("w") as out:
        out.write(",".join(COLUMNS) + "\n")
        try:
            while phase != 2:
                buf += port.read(4096)
                *lines, buf = buf.split(b"\n")
                for raw in lines:
                    fields = raw.decode(errors="replace").strip().split(",")
                    if fields[0] == "T" and "normal" not in warned:
                        warned.add("normal")
                        print("This is the normal firmware: run `make flash-motor-test` first.")
                    if fields[0] != "M":
                        continue
                    if len(fields) != len(COLUMNS) + 1 or not all(
                            f.lstrip("-").isdigit() for f in fields[1:]):
                        bad += 1
                        continue
                    values = dict(zip(COLUMNS, map(int, fields[1:])))
                    if last_tick is not None and values["tick"] > last_tick + 1:
                        skipped += values["tick"] - last_tick - 1
                    last_tick = values["tick"]
                    out.write(",".join(fields[1:]) + "\n")
                    rows += 1
                    if values["phase"] != phase:
                        phase = values["phase"]
                        print(f"{rows / 200:5.1f} s  {PHASES.get(phase, phase)}")
                    if values["battery_mv"] < 9600 and "battery" not in warned:
                        warned.add("battery")
                        print(f"Battery reads {values['battery_mv'] / 1000:.1f} V: switch the "
                              "power on (the motors stay off below 9.6 V).")
        except KeyboardInterrupt:
            print("Stopped before the test finished.")
    port.close()
    print(f"\nSaved {rows} lines ({rows / 200:.1f} s) to {out_path}")
    if skipped or bad:
        print(f"{skipped} lines missing, {bad} corrupted.")


if __name__ == "__main__":
    main()
