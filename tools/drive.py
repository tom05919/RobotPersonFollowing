#!/usr/bin/env python3
"""Drive the balance car from the keyboard, over Bluetooth (default) or USB.

    python3 tools/drive.py          Bluetooth (BLE) - no cable needed
    python3 tools/drive.py --usb    USB-C cable (through the USB-A adapter)
    python3 tools/drive.py --estop  stop button only, while the Jetson drives: sends
                                    nothing until you press space, then stop

Keys (hold to move, let go to stop):
       Up/Down arrow  forward/back      Left/Right arrow  turn
       ,  .  (the < > keys)  spin in place
       space stop    x quit (sends stop first)

Sends Yahboom's BalanceBot packets ("$<dir>,<spin>,0,0,0,0,0,0,0,0#"). The
firmware parses them in BSP/Bluetooth/app_bluetooth.c -> Protocol(); the
Bluetooth module feeds UART5 and the USB cable feeds USART1 (bsp_usart.c).
The robot keeps doing the last command, so the current command is re-sent
10x per second and stop is always sent on exit.

Terminals only report key presses, not releases. Holding a key makes macOS
repeat it, so "still held" = repeats keep arriving; when they stop we send
stop. Arrow keys are used because holding letters like a/s/e in VS Code
opens the accent menu instead of repeating.

Bluetooth needs permission: run this from VS Code's terminal and click Allow
when macOS asks. Connection details are logged to tools/bluetooth.log.
"""
import asyncio
import glob
import os
import re
import select
import subprocess
import sys
import termios
import time
import tty
from pathlib import Path

LOG = Path(__file__).with_name("bluetooth.log")

# Packet = "$" + 10 comma-separated fields + "#", 21 chars total.
# Field 1: direction ('1' fwd, '2' back, '3' left, '4' right, '0' stop)
# Field 2: spin ('1' spin left, '2' spin right, '0' none).
# Field 4: '2' = turn off auto-reporting; the robot answers "$OK#".
def packet(direction="0", spin="0", autoup="0"):
    return f"${direction},{spin},0,{autoup},0,0,0,0,0,0#".encode()

KEYS = {
    "UP": ("forward", packet("1")),
    "DOWN": ("back", packet("2")),
    "LEFT": ("turn left", packet("3")),
    "RIGHT": ("turn right", packet("4")),
    ",": ("spin left", packet("0", "1")),
    ".": ("spin right", packet("0", "2")),
}
STOP = packet("0")
PING = packet(autoup="2")
ARROWS = {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT"}
KEY_TOKEN = re.compile(r"\x1b[\[O][0-9;]*([A-Za-z])|(.)", re.S)


def parse_keys(data):
    """Split raw terminal input into key names: 'UP', ',', ' ', 'x', ..."""
    return [ARROWS.get(arrow, "") if arrow else ch.lower()
            for arrow, ch in KEY_TOKEN.findall(data)]


def key_repeat_timing():
    """macOS 'Delay until repeat' and 'Key repeat rate', in seconds."""
    def read(name, default):
        try:
            out = subprocess.run(["defaults", "read", "-g", name],
                                 capture_output=True, text=True, check=True).stdout
            return int(out) * 0.015   # stored in units of 15 ms
        except (OSError, ValueError, subprocess.CalledProcessError):
            return default
    return read("InitialKeyRepeat", 0.5), read("KeyRepeat", 0.1)


class HeldKey:
    """Tracks which drive key is held, from key presses + auto-repeats."""

    def __init__(self, repeat_delay, repeat_interval):
        self.first_wait = repeat_delay + 0.15            # gap before repeats start
        self.repeat_wait = max(3 * repeat_interval, 0.12)  # gap between repeats
        self.key = None

    def press(self, key, now):
        if key == self.key:
            self.repeating = True          # an auto-repeat: still held
        else:
            self.key, self.repeating = key, False
        self.last = now

    def held(self, now):
        if self.key is not None:
            wait = self.repeat_wait if self.repeating else self.first_wait
            if now - self.last > wait:
                self.key = None            # repeats stopped: key released
        return self.key

    def release(self):
        self.key = None

# GATT services used by common BLE-serial modules (HM-10/BT05/JDY/HC-08 style
# and Nordic UART). The robot's module bridges one of these to UART5.
UART_SERVICES = {
    "0000ffe0-0000-1000-8000-00805f9b34fb",
    "6e400001-b5a3-f393-e0a9-e50e24dcca9e",
}
PREFERRED_CHARS = [
    "0000ffe1-0000-1000-8000-00805f9b34fb",   # HM-10 style TX/RX
    "6e400002-b5a3-f393-e0a9-e50e24dcca9e",   # Nordic UART RX (we write here)
]
STANDARD_SERVICES = ("00001800", "00001801", "0000180a", "0000180f")


def log(msg):
    with LOG.open("a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


async def control_loop(send, hint="Press KEY1 twice on the robot (Standard Mode, "
                                   "then start), then drive.", more_keys=None, estop=False,
                       fd=None):
    """Move while a drive key is held, stop when it's released or on exit.
    more_keys: a queue.Queue of key names ('UP', ',', ' ', 'x'...) from another
    window, used alongside this terminal (the sim's 3D window).
    estop: stop button only (--estop). Sends nothing until space, then stop. While
    the Jetson is driving, any key packet latches the robot (it ignores the
    Jetson until the Jetson pauses), so the normal mode's 10x-a-second stop
    would hold it still; this mode stays silent until you mean it.
    fd: the terminal to read keys from (default: this one)."""
    if estop:
        print("Stop-only mode: space = STOP (holds the robot while the Jetson drives), "
              "x = quit.\n")
    else:
        print("Keys" + __doc__.split("Keys")[1].split("Sends")[0])
        print(hint + "\n")
    fd = sys.stdin.fileno() if fd is None else fd
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    held = HeldKey(*key_repeat_timing())
    sent, last_send = None, 0.0
    try:
        while True:
            now = time.monotonic()
            keys = []
            if select.select([fd], [], [], 0)[0]:
                keys += parse_keys(os.read(fd, 1024).decode(errors="ignore"))
            while more_keys is not None and not more_keys.empty():
                keys.append(more_keys.get_nowait())
            for key in keys:
                if key == "x":
                    return
                if estop:
                    if key == " ":
                        for _ in range(3):
                            await send(STOP)
                            await asyncio.sleep(0.05)
                        print("\rSTOP sent", end="", flush=True)
                    continue
                if key in KEYS:
                    held.press(key, now)
                elif key == " ":
                    held.release()
            if estop:
                await asyncio.sleep(0.02)
                continue
            key = held.held(now)
            name, current = KEYS[key] if key else ("stopped", STOP)
            # Send right away on a change, otherwise refresh 10x per second.
            if current != sent or now - last_send >= 0.1:
                await send(current)
                if current != sent:
                    print(f"\r{name:<12}", end="", flush=True)
                sent, last_send = current, now
            await asyncio.sleep(0.02)
    finally:
        for _ in range(3):
            await send(STOP)
            await asyncio.sleep(0.05)
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print("\nStopped.")


# ---- Bluetooth ---------------------------------------------------------------

async def pick_device():
    from bleak import BleakScanner

    print("Scanning for Bluetooth devices (5 s)...")
    found = await BleakScanner.discover(timeout=5.0, return_adv=True)
    rows = sorted(found.values(), key=lambda da: -da[1].rssi)
    for d, a in rows:
        log(f"seen {d.address} rssi={a.rssi} name={a.local_name or d.name!r} "
            f"services={a.service_uuids}")

    robots = [d for d, a in rows if UART_SERVICES & {u.lower() for u in a.service_uuids}]
    if len(robots) == 1:
        return robots[0]

    named = [(d, a) for d, a in rows if (a.local_name or d.name)][:15]
    if not named:
        sys.exit("No Bluetooth devices found. Is the robot switched on?")
    print("Couldn't tell which device is the robot. Nearby devices:")
    for i, (d, a) in enumerate(named, 1):
        tag = "  <- serial module" if d in robots else ""
        print(f"  {i:2d}. {a.local_name or d.name:<24} signal {a.rssi} dBm{tag}")
    choice = input("Number of the robot (closest usually = strongest signal): ")
    return named[int(choice) - 1][0]


def find_write_char(services):
    chars = [c for s in services for c in s.characteristics]
    for c in chars:
        log(f"char {c.uuid} props={c.properties} service={c.service_uuid}")
    writable = [c for c in chars
                if {"write", "write-without-response"} & set(c.properties)]
    for uuid in PREFERRED_CHARS:
        for c in writable:
            if c.uuid.lower() == uuid:
                return c
    custom = [c for c in writable if not c.service_uuid.lower().startswith(STANDARD_SERVICES)]
    if custom:
        return custom[0]
    sys.exit("Connected, but found no writable data channel. See tools/bluetooth.log")


async def run_bluetooth():
    from bleak import BleakClient

    device = await pick_device()
    print(f"Connecting to {device.name or device.address}...")
    async with BleakClient(device) as client:
        char = find_write_char(client.services)
        no_resp = "write-without-response" in char.properties
        log(f"using {char.uuid} on {device.address} (write-without-response={no_resp})")

        for c in (c for s in client.services for c in s.characteristics):
            if "notify" in c.properties:
                await client.start_notify(c, lambda _, data: log(f"robot says {data!r}"))

        async def send(data):
            for i in range(0, len(data), 20):   # stay within the smallest BLE packet size
                await client.write_gatt_char(char, data[i:i + 20], response=not no_resp)

        await send(PING)   # robot replies "$OK#" (logged) once KEY1 has started it
        print("Connected over Bluetooth.")
        await control_loop(send, estop=ESTOP)


# ---- USB ---------------------------------------------------------------------

async def run_usb():
    import serial

    ports = glob.glob("/dev/cu.wchusbserial*") + glob.glob("/dev/cu.usbserial-*")
    if not ports:
        sys.exit("No robot found: plug in the USB cable (through the USB-A adapter).")
    port = serial.Serial()
    port.port, port.baudrate, port.timeout = ports[0], 230400, 0
    # DTR/RTS are wired to RESET/BOOT0; keep both idle or the robot reboots.
    port.dtr = False
    port.rts = False
    port.open()
    print(f"Connected to {port.port}")

    async def send(data):
        port.write(data)
        port.read(4096)  # discard firmware debug prints

    try:
        await control_loop(send, estop=ESTOP)
    finally:
        port.close()


ESTOP = "--estop" in sys.argv

if __name__ == "__main__":
    asyncio.run(run_usb() if "--usb" in sys.argv else run_bluetooth())
