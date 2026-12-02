#!/usr/bin/env python3
"""Record the robot's telemetry from the USB cable into a CSV file.

    python3 tools/log_robot.py            record until Ctrl-C into logs/robot_<time>.csv
    python3 tools/log_robot.py run1       ... into logs/run1.csv

The firmware sends one line every tick of its 5 ms control loop (see
Telemetry_Send() in firmware/APP/app_control.c). Drive the robot over
Bluetooth (tools/drive.py) while this runs; the USB port can't be shared.
Compare a log with the simulation: python3 sim/compare.py logs/<file>.csv
"""
import glob
import sys
import time
from pathlib import Path

# Telemetry columns and line parsing live with the robot link (jetson/link.py),
# which the Jetson uses too.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jetson"))
from link import COLUMNS, parse_line   # noqa: E402


def open_port():
    import serial
    ports = glob.glob("/dev/cu.wchusbserial*") + glob.glob("/dev/cu.usbserial-*")
    if not ports:
        sys.exit("No robot found: plug in the USB cable (through the USB-A adapter).")
    port = serial.Serial()
    port.port, port.baudrate, port.timeout = ports[0], 230400, 0.2
    port.dtr = False   # DTR/RTS are wired to RESET/BOOT0; keep both idle
    port.rts = False
    port.open()
    port.reset_input_buffer()   # bytes from before the port was set up arrive garbled
    port.readline()             # we joined mid-line; start at the next full one
    return port


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else time.strftime("robot_%Y%m%d_%H%M%S")
    out_path = Path(__file__).resolve().parent.parent / "logs" / f"{name}.csv"
    out_path.parent.mkdir(exist_ok=True)
    port = open_port()
    print(f"Recording {port.port} -> {out_path}")
    print("Ctrl-C to stop.\n")

    rows = skipped = bad = 0
    last_tick, step = None, 1_000_000
    started = last_status = time.monotonic()
    hinted = False
    buf = b""
    with out_path.open("w") as out:
        out.write(",".join(COLUMNS) + "\n")
        try:
            while True:
                buf += port.read(4096)
                *lines, buf = buf.split(b"\n")
                for raw in lines:
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("T,"):
                        if line:
                            print(f"  robot: {line}")   # boot messages etc.
                        continue
                    parsed = parse_line(raw)
                    if parsed is None:
                        bad += 1                        # corrupted line (values keeps the last good one)
                        continue
                    values = parsed
                    if len(values) < len(COLUMNS):      # firmware from before the Jetson command
                        values.update(cmd_speed=0, cmd_turn=0, latched=0)
                    tick = values["tick"]
                    if last_tick is None:
                        first_tick = tick
                    elif tick > last_tick:
                        step = min(step, tick - last_tick)      # TELEMETRY_EVERY
                        skipped += (tick - last_tick) // step - 1
                    last_tick = tick
                    out.write(",".join(str(values[c]) for c in COLUMNS) + "\n")
                    rows += 1
                now = time.monotonic()
                if not rows and not hinted and now - started > 2:
                    hinted = True
                    print("Nothing yet: press KEY1 once on the robot. The control loop, and "
                          "with it the telemetry, starts once the mode is chosen.")
                if rows and now - last_status > 0.5:
                    last_status = now
                    print(f"\r{rows:6d} lines  tilt {values['angle_x100'] / 100:6.1f} deg  "
                          f"motors {'off' if values['motors_off'] else 'ON '}  "
                          f"battery {values['battery_mv'] / 1000:.1f} V  "
                          f"loop {values['latency_us']} us", end="", flush=True)
        except KeyboardInterrupt:
            pass
        except OSError as e:                # SerialException: the USB cable came out
            print(f"\n\nUSB connection lost ({e}); keeping what arrived.")
    port.close()
    seconds = (last_tick - first_tick) * 0.005 if rows else 0
    print(f"\n\nSaved {rows} lines ({seconds:.1f} s) to {out_path}")
    if skipped:
        print(f"{skipped} lines missing ({bad} arrived corrupted, the rest the firmware "
              "skipped because the link was busy).")


if __name__ == "__main__":
    main()
