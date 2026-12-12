"""Talk to the robot over the USB cable: speed/turn commands out, telemetry in.

    from link import RobotLink
    with RobotLink() as robot:          # finds the port (Jetson: /dev/ttyUSB0)
        robot.drive(0.3, 20)            # m/s forward, deg/s left
        print(robot.latest)             # newest telemetry row, a dict

The firmware (firmware/APP/drive_cmd.c) stops the robot 0.3 s after the last
command, so call drive() at least every 0.1 s. This module never repeats a
command by itself: if your loop hangs, the robot stops.

A Bluetooth key press while you're driving latches the robot: it ignores
drive() until your commands pause for 0.3 s. `locked_out` says when.
"""
import glob
import math
import sys
import threading

# Columns of the firmware's "T,..." telemetry line (Telemetry_Send() in
# firmware/APP/app_control.c), after the "T". Older firmware sends fewer:
# the first 15 (before the Jetson command), 18 (before the ultrasonic
# column) or 19 (before the ultrasonic stop); parse_line() leaves the missing columns out of the row.
COLUMNS = [
    "tick",           # 5 ms loop count since power-up (gaps = skipped lines)
    "state",          # g_newcarstate: 0 stop, 1 forward, 2 back, 3 left, 4 right, 5/6 spin left/right, 14 Jetson
    "motors_off",     # 1 = Turn_Off(): tilted past 40 deg, picked up, or low battery
    "angle_x100",     # Angle_Balance (Kalman filter), degrees x 100, forward tilt +
    "gyro_balance",   # Gyro_Balance, raw gyro units (16.4 per deg/s), forward tilt +
    "gyro_turn",      # Gyro_Turn, raw gyro units, left turn + (about +7.5 at rest)
    "encoder_left",   # encoder counts in this 5 ms tick (1320 per wheel turn), forward +
    "encoder_right",
    "balance_pwm",    # Balance_PD() output
    "velocity_pwm",   # Velocity_PI() output
    "turn_pwm",       # Turn_PD() output
    "motor_left",     # PWM sent to the motor (after dead-zone add and +/-2600 limit)
    "motor_right",
    "battery_mv",     # battery voltage, millivolts
    "latency_us",     # interrupt entry -> PWM written, microseconds
    "cmd_speed",      # Jetson command in use, mm/s (0 when not driving)
    "cmd_turn",       # Jetson command in use, deg/s left +
    "latched",        # 1 = a key press is holding off the Jetson's commands
    "ultrasonic_mm",  # g_distance: forward ultrasonic, mm (0 = no sensor or no echo yet;
                      # holds its last reading when nothing echoes)
    "ultra_state",    # firmware ultrasonic stop (firmware/APP/ultra_guard.h), see ULTRA_STATES
]
OLD_COLUMNS = (15, 18, 19)    # column counts of older firmware, still accepted
# ultra_state values: what the firmware does to the Jetson's forward speed.
ULTRA_STATES = ("off", "clear", "slowing", "stopped", "stale")
STATE_VELOCITY = 14
SPEED_LIMIT_MM_S = 500    # firmware clamps to these too (DRIVE_SPEED_LIMIT, DRIVE_TURN_LIMIT)
TURN_LIMIT_DPS = 120
BAUD = 230400
CH340 = (0x1A86, (0x7522, 0x7523))   # the board's USB chip


def velocity_packet(speed_mps, turn_dps):
    """b"$V,<mm/s>,<deg/s>#", rounded and clamped to the firmware's limits."""
    if not (math.isfinite(speed_mps) and math.isfinite(turn_dps)):
        raise ValueError(f"not a number: speed {speed_mps}, turn {turn_dps}")
    mm = max(-SPEED_LIMIT_MM_S, min(SPEED_LIMIT_MM_S, round(speed_mps * 1000)))
    deg = max(-TURN_LIMIT_DPS, min(TURN_LIMIT_DPS, round(turn_dps)))
    return f"$V,{mm},{deg}#".encode()


def parse_line(line):
    """One telemetry line (bytes) -> {column: int}, or None if it isn't one."""
    fields = line.strip().split(b",")
    if not fields or fields[0] != b"T" or len(fields) - 1 not in (*OLD_COLUMNS, len(COLUMNS)):
        return None
    try:
        return dict(zip(COLUMNS, (int(f) for f in fields[1:])))
    except ValueError:
        return None


def find_port():
    """The robot's serial port: the CH340 on Linux, /dev/cu.wchusbserial* on a Mac."""
    if sys.platform == "darwin":
        ports = sorted(glob.glob("/dev/cu.wchusbserial*") + glob.glob("/dev/cu.usbserial-*"))
    else:
        from serial.tools import list_ports
        ports = sorted(p.device for p in list_ports.comports()
                       if p.vid == CH340[0] and p.pid in CH340[1])
    if not ports:
        raise RuntimeError(
            "No robot found. Plug the robot's USB-C port into this computer"
            + (" (Jetson: needs the ch341 driver, see jetson/setup/ch341.sh)."
               if sys.platform != "darwin" else " (through the USB-A adapter)."))
    return ports[0]


class RobotLink:
    def __init__(self, port=None, baud=BAUD, on_row=None):
        """on_row: optional function called with every telemetry row (reader thread)."""
        import serial
        self.port = serial.Serial()
        self.port.port, self.port.baudrate, self.port.timeout = port or find_port(), baud, 0.05
        # DTR/RTS are wired to RESET/BOOT0: keep both idle or the robot reboots.
        self.port.dtr = False
        self.port.rts = False
        self.port.open()
        self.on_row = on_row
        self.latest = None
        self.rows = 0
        self._write_lock = threading.Lock()
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def drive(self, speed_mps, turn_dps):
        self._send(velocity_packet(speed_mps, turn_dps))

    def stop(self):
        self._send(velocity_packet(0.0, 0.0))

    def send_key(self, packet):
        """A Bluetooth-app/drive.py packet, e.g. b"$3,0,0,0,0,0,0,0,0,0#" (turn left).
        Note: one sent while drive() commands are streaming latches the robot."""
        if packet[:2] == b"$V":
            raise ValueError("use drive() for $V speed/turn commands")
        self._send(packet)

    @property
    def locked_out(self):
        return bool(self.latest and self.latest.get("latched"))

    def _send(self, packet):
        with self._write_lock:
            self.port.write(packet)

    def _read_loop(self):
        buf = b""
        while self._running:
            try:
                # What has arrived, or wait (up to the timeout) for one byte.
                # read(4096) would sit out the whole 50 ms timeout every time:
                # the robot sends about 700 bytes in that, so each row, and
                # the pose with it, reached on_row up to 50 ms late.
                buf += self.port.read(self.port.in_waiting or 1)
            except Exception:              # port closed or cable pulled
                if self._running:
                    self.latest = None
                break
            *lines, buf = buf.split(b"\n")
            for line in lines:
                row = parse_line(line)
                if row is None:
                    continue
                self.latest = row
                self.rows += 1
                if self.on_row:
                    self.on_row(row)

    def close(self):
        self._running = False
        self._reader.join(timeout=1)
        self.port.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
