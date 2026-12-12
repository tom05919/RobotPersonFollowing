"""Read the LD19 2D LiDAR: bytes in, one Scan per turn out.

    from ld19 import LD19
    with LD19() as lidar:               # finds the kit's CP2102 adapter (10c4:ea60)
        scan = lidar.latest             # newest full turn, or None
        print(lidar.scans, lidar.bad_packets)

    python3 jetson/ld19.py                      # live: scans/s, points/s, range ahead
    python3 jetson/ld19.py --record run.ld19    # ... and save the raw bytes
    python3 jetson/ld19.py --replay run.ld19    # the same printout from a recording

The LD19 only talks: 230400 baud, 8N1, about 375 packets a second. A packet is
47 bytes:

    0x54 0x2C | speed u16 deg/s | start angle u16 0.01 deg |
    12 x (distance u16 mm, strength u8) | end angle u16 0.01 deg |
    timestamp u16 ms (wraps at 30000) | CRC-8 (poly 0x4D) of the 46 bytes before

All numbers are little-endian. A distance of 0 means no return.

Scans from here are world.Scan in the robot frame: the LD19's clockwise angles
are flipped to left-positive and the mounting angle (where the case's arrow
points, left of straight ahead) is added, so 0 is straight ahead. No return is
NaN. jetson/scan.py does the rest of the cleanup (deskew, tilt filter, mask).
Times are this computer's time.monotonic() seconds, mapped from the LD19's
millisecond clock.

No serial port or thread is needed for the parts that matter: PacketReader and
ScanAssembler are pure, so tests and the sim feed them bytes directly
(encode_packet() makes the bytes).
"""
import math
import struct
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from scan import to_robot_frame
from world import Scan

HEADER = 0x54
VER_LEN = 0x2C                      # top 3 bits: packet type 1, low 5: 12 points
POINTS = 12
PACKET_LEN = 47
BAUD = 230400
CP2102 = (0x10C4, (0xEA60,))        # the kit's USB-to-UART adapter
TIMESTAMP_WRAP_MS = 30000
MAX_RANGE_M = 12.0
RECORD_MAGIC = b"LD19REC1"


def _crc_table():
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c << 1) ^ 0x4D) & 0xFF if c & 0x80 else (c << 1) & 0xFF
        table.append(c)
    return bytes(table)


_CRC_TABLE = _crc_table()           # starts 00 4d 9a d7 79 34 e3 ae, as in LDROBOT's SDK


def crc8(data):
    c = 0
    for b in data:
        c = _CRC_TABLE[c ^ b]
    return c


@dataclass(frozen=True)
class Packet:
    speed_dps: int          # turn rate, deg/s (3600 = 10 Hz)
    start_deg: float        # angle of the first point, clockwise from the arrow
    end_deg: float          # angle of the last point
    timestamp_ms: int       # LD19 clock, wraps at 30000
    distances_mm: tuple     # 12 values, 0 = no return
    strengths: tuple        # 12 values, 0-255

    def angles_deg(self):
        """The 12 point angles, 0-360. Spread evenly from start to end; a
        packet that crosses 0 deg has end < start."""
        span = (self.end_deg - self.start_deg) % 360.0
        step = span / (POINTS - 1)
        return [(self.start_deg + i * step) % 360.0 for i in range(POINTS)]

    def step_s(self):
        """Time between two points of this packet (0 if not turning)."""
        span = (self.end_deg - self.start_deg) % 360.0
        if self.speed_dps <= 0:
            return 0.0
        return span / (POINTS - 1) / self.speed_dps


_FORMAT = "<BBHH" + "HB" * POINTS + "HH"     # everything before the CRC


def parse_packet(data):
    """47 bytes -> Packet, or None if the header, length or CRC is wrong."""
    if len(data) != PACKET_LEN or data[0] != HEADER or data[1] != VER_LEN:
        return None
    if crc8(data[:-1]) != data[-1]:
        return None
    f = struct.unpack(_FORMAT, data[:-1])
    pts = f[4:4 + 2 * POINTS]
    return Packet(speed_dps=f[2], start_deg=f[3] / 100.0, end_deg=f[-2] / 100.0,
                  timestamp_ms=f[-1], distances_mm=tuple(pts[0::2]),
                  strengths=tuple(pts[1::2]))


def encode_packet(speed_dps, start_deg, end_deg, timestamp_ms, distances_mm, strengths=None):
    """The 47 bytes the LD19 would send. For tests and the simulated LD19."""
    if strengths is None:
        strengths = [200] * POINTS
    if len(distances_mm) != POINTS or len(strengths) != POINTS:
        raise ValueError(f"need {POINTS} distances and strengths")
    pts = []
    for d, s in zip(distances_mm, strengths):
        pts += [int(d), int(s)]
    body = struct.pack(_FORMAT, HEADER, VER_LEN, int(speed_dps),
                       round(start_deg * 100) % 36000, *pts,
                       round(end_deg * 100) % 36000, int(timestamp_ms) % TIMESTAMP_WRAP_MS)
    return body + bytes([crc8(body)])


class PacketReader:
    """Bytes in any chunks -> Packets. Finds the header again after line noise
    or a dropped byte; counts what it throws away."""

    def __init__(self):
        self.buf = bytearray()
        self.bad_packets = 0        # header found but CRC wrong
        self.skipped_bytes = 0      # bytes before a header

    def feed(self, data):
        self.buf += data
        out = []
        buf = self.buf
        i = 0
        while True:
            j = buf.find(bytes([HEADER, VER_LEN]), i)
            if j < 0:
                # keep a trailing 0x54: it may be the start of the next header
                keep = len(buf) - 1 if buf and buf[-1] == HEADER else len(buf)
                self.skipped_bytes += keep - i
                i = keep
                break
            self.skipped_bytes += j - i
            if len(buf) - j < PACKET_LEN:
                i = j
                break
            packet = parse_packet(bytes(buf[j:j + PACKET_LEN]))
            if packet is None:
                self.bad_packets += 1
                i = j + 1           # not a real header after all: look past it
            else:
                out.append(packet)
                i = j + PACKET_LEN
        del buf[:i]
        return out


class ScanAssembler:
    """Packets -> one Scan per turn. A turn ends when a packet starts at a
    smaller angle than the one before (it has wrapped past 0 deg).

    Point times: the LD19's ms clock is unwrapped and mapped onto this
    computer's clock with the smallest (host - device) offset seen, i.e. the
    packet that arrived with the least delay. A packet's timestamp is taken as
    the time of its first point, and the rest follow at the turn rate. Check
    that on the hardware; a packet lasts 2.7 ms, so the error is small either way.
    """

    RESYNC_S = 1.0          # offset jumped this much: LD19 restarted or cable replugged

    def __init__(self, mount_angle=0.0):
        """mount_angle: rad, where the case's arrow points, left of straight ahead."""
        self.mount_angle = mount_angle
        self._pts = []              # (angle_deg, distance_mm, strength, device_s)
        self._last_start = None
        self._last_ms = None
        self._wraps = 0
        self.offset = None          # host - device, s

    def _device_s(self, ms):
        if self._last_ms is not None and ms < self._last_ms - TIMESTAMP_WRAP_MS // 2:
            self._wraps += 1
        self._last_ms = ms
        return (self._wraps * TIMESTAMP_WRAP_MS + ms) / 1000.0

    def feed(self, packet, host_time):
        """Returns the finished Scan when this packet starts a new turn, else None."""
        dev = self._device_s(packet.timestamp_ms)
        off = host_time - dev
        if self.offset is None or off < self.offset or off > self.offset + self.RESYNC_S:
            self.offset = off
        done = None
        if self._last_start is not None and packet.start_deg < self._last_start and self._pts:
            done = self._finish()
        self._last_start = packet.start_deg
        step = packet.step_s()
        # The LD19 stamps whole milliseconds, coarser than the 0.2 ms gap between
        # packets: never let a packet start before the last one ended.
        if self._pts and dev < self._pts[-1][3] + step:
            dev = self._pts[-1][3] + step
        for i, (a, d, s) in enumerate(zip(packet.angles_deg(), packet.distances_mm,
                                          packet.strengths)):
            self._pts.append((a, d, s, dev + i * step))
        return done

    def _finish(self):
        a, d, s, t = (np.array(c, dtype=float) for c in zip(*self._pts))
        self._pts = []
        ranges = np.where(d > 0, d / 1000.0, np.nan)
        stamps = t + self.offset
        return Scan(t0=float(stamps[0]), angles=to_robot_frame(np.radians(a), self.mount_angle),
                    ranges=ranges, strength=s, stamps=stamps)


def find_port():
    """The LD19's serial port: the CP2102 adapter (cp210x driver on the Jetson)."""
    if sys.platform == "darwin":
        import glob
        ports = sorted(glob.glob("/dev/cu.SLAB_USBtoUART*") + glob.glob("/dev/cu.usbserial-0*"))
    else:
        from serial.tools import list_ports
        ports = sorted(p.device for p in list_ports.comports()
                       if p.vid == CP2102[0] and p.pid in CP2102[1])
    if not ports:
        raise RuntimeError("No LD19 found. Plug its CP2102 adapter (USB ID 10c4:ea60) "
                           "into this computer.")
    return ports[0]


class LD19:
    """Reads the LiDAR on a thread. `latest` is the newest full turn."""

    def __init__(self, port=None, baud=BAUD, on_scan=None, record=None, mount_angle=0.0):
        """mount_angle: rad, where the case's arrow points, left of straight ahead.
        on_scan: optional function called with every Scan (reader thread).
        record: optional path; the raw bytes are saved there with their arrival
        times, for replay()."""
        import serial
        self.port = serial.Serial(port or find_port(), baud, timeout=0.05)
        self.on_scan = on_scan
        self.latest = None
        self.scans = 0
        self.reader = PacketReader()
        self.assembler = ScanAssembler(mount_angle)
        self._rec = None
        if record:
            self._rec = open(record, "wb")
            self._rec.write(RECORD_MAGIC)
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    @property
    def bad_packets(self):
        return self.reader.bad_packets

    def _read_loop(self):
        while self._running:
            try:
                # What has arrived, or wait for one byte: read(4096) would sit
                # out the 50 ms timeout, and a finished turn with it (link.py).
                data = self.port.read(self.port.in_waiting or 1)
            except Exception:              # port closed or cable pulled
                if self._running:
                    self.latest = None
                break
            if data:
                self._handle(data, time.monotonic())

    def _handle(self, data, now):
        if self._rec:
            self._rec.write(struct.pack("<dI", now, len(data)) + data)
        for packet in self.reader.feed(data):
            scan = self.assembler.feed(packet, now)
            if scan is not None:
                self.latest = scan
                self.scans += 1
                if self.on_scan:
                    self.on_scan(scan)

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self.port.close()
        if self._rec:
            self._rec.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_recording(path):
    """Yields (arrival time, bytes) chunks from a file LD19(record=...) wrote."""
    with open(path, "rb") as f:
        if f.read(len(RECORD_MAGIC)) != RECORD_MAGIC:
            raise ValueError(f"{path} is not an LD19 recording")
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            t, n = struct.unpack("<dI", head)
            data = f.read(n)
            if len(data) < n:
                return
            yield t, data


def replay(path, mount_angle=0.0):
    """Yields the Scans in a recording, exactly as the live reader made them."""
    reader, assembler = PacketReader(), ScanAssembler(mount_angle)
    for t, data in read_recording(path):
        for packet in reader.feed(data):
            scan = assembler.feed(packet, t)
            if scan is not None:
                yield scan


def range_ahead(scan, half_width_deg=2.0):
    """Median range within +/- half_width of straight ahead, or NaN."""
    near = np.abs(scan.angles) <= math.radians(half_width_deg)
    r = scan.ranges[near]
    r = r[np.isfinite(r)]
    return float(np.median(r)) if r.size else float("nan")


def summarize(scans):
    """Rate figures for the hardware check: turns/s, points/s, valid share."""
    scans = list(scans)
    if len(scans) < 2:
        return None
    span = scans[-1].t0 - scans[0].t0
    n = sum(s.ranges.size for s in scans[:-1])
    valid = sum(int(np.isfinite(s.ranges).sum()) for s in scans[:-1])
    return {"scans_per_s": (len(scans) - 1) / span, "points_per_s": n / span,
            "valid_share": valid / n if n else 0.0, "range_ahead_m": range_ahead(scans[-1])}


def _print_line(window):
    s = summarize(window)
    if s:
        print(f"{s['scans_per_s']:5.1f} scans/s  {s['points_per_s']:6.0f} points/s  "
              f"{100 * s['valid_share']:3.0f}% returns  ahead {s['range_ahead_m']:.3f} m",
              flush=True)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", help="serial port (default: find the CP2102)")
    p.add_argument("--record", help="save the raw bytes here")
    p.add_argument("--replay", help="read a recording instead of the LiDAR")
    p.add_argument("--mount-deg", type=float, default=-90.0,
                   help="where the case's arrow points, degrees left of straight ahead "
                        "(-90, the arrow points right: seen on the robot, 2026-12-06)")
    p.add_argument("--seconds", type=float, default=0, help="stop after this long (0: Ctrl-C)")
    args = p.parse_args(argv)

    if args.replay:
        window = []
        for scan in replay(args.replay, math.radians(args.mount_deg)):
            window.append(scan)
            if window[-1].t0 - window[0].t0 >= 1.0:
                _print_line(window)
                window = [scan]
        return

    window = []
    lidar = LD19(args.port, record=args.record, on_scan=window.append,
                 mount_angle=math.radians(args.mount_deg))
    start = time.monotonic()
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            time.sleep(1.0)
            batch, window[:] = list(window), window[-1:]
            _print_line(batch)
            if lidar.bad_packets:
                print(f"  {lidar.bad_packets} bad packets so far", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        lidar.close()


if __name__ == "__main__":
    main()
