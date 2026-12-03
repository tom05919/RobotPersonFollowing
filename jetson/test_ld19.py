"""Tests for jetson/ld19.py. No LiDAR needed: synthetic packets, and a
pseudo-terminal stands in for the USB adapter.

    python3 -m unittest jetson/test_ld19.py
"""
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ld19   # noqa: E402

# The example packet in the LD19 development manual.
MANUAL_PACKET = bytes.fromhex(
    "542C6808AB7EE000E4DC00E2D900E5D500E3D300E4D000E9CD00E4CA00E2C700E9C500E5C200E5C000E5BE823A1A50")

SPEED = 3600            # deg/s: 10 turns a second
STEP_DEG = 0.8          # 4,500 points a second


def stream(n_packets, range_mm=lambda a: 2000, start_ms=0, speed=SPEED):
    """Packets as the LD19 sends them: 12 points 0.8 deg apart, back to back."""
    out = []
    for k in range(n_packets):
        start = (k * ld19.POINTS * STEP_DEG) % 360.0
        angles = [(start + i * STEP_DEG) % 360.0 for i in range(ld19.POINTS)]
        ms = start_ms + k * ld19.POINTS * STEP_DEG / speed * 1000.0
        out.append(ld19.encode_packet(speed, start, angles[-1], round(ms),
                                      [range_mm(a) for a in angles]))
    return out


def assemble(packets, t_start=100.0, mount_angle=0.0):
    reader, asm = ld19.PacketReader(), ld19.ScanAssembler(mount_angle)
    scans = []
    for k, raw in enumerate(packets):
        for p in reader.feed(raw):
            s = asm.feed(p, t_start + k * ld19.POINTS * STEP_DEG / SPEED + 0.002)
            if s is not None:
                scans.append(s)
    return scans


class TestPackets(unittest.TestCase):
    def test_manual_example(self):
        self.assertEqual(ld19.crc8(MANUAL_PACKET[:-1]), 0x50)
        p = ld19.parse_packet(MANUAL_PACKET)
        self.assertEqual(p.speed_dps, 2152)
        self.assertAlmostEqual(p.start_deg, 324.27)
        self.assertAlmostEqual(p.end_deg, 334.70)
        self.assertEqual(p.timestamp_ms, 6714)
        self.assertEqual(p.distances_mm[0], 224)
        self.assertEqual(p.strengths[0], 228)
        self.assertEqual(len(p.distances_mm), 12)

    def test_crc_table_matches_ldrobot(self):
        self.assertEqual(ld19._CRC_TABLE[:8], bytes([0x00, 0x4D, 0x9A, 0xD7, 0x79, 0x34, 0xE3, 0xAE]))

    def test_round_trip(self):
        raw = ld19.encode_packet(3600, 350.0, 358.8, 29999, list(range(100, 112)), list(range(12)))
        self.assertEqual(len(raw), ld19.PACKET_LEN)
        p = ld19.parse_packet(raw)
        self.assertEqual(p.distances_mm, tuple(range(100, 112)))
        self.assertEqual(p.strengths, tuple(range(12)))
        self.assertEqual(p.timestamp_ms, 29999)

    def test_angles_cross_zero(self):
        p = ld19.parse_packet(ld19.encode_packet(3600, 355.6, 4.4, 0, [1000] * 12))
        a = p.angles_deg()
        self.assertAlmostEqual(a[0], 355.6)
        self.assertAlmostEqual(a[-1], 4.4, places=6)
        self.assertAlmostEqual((a[1] - a[0]) % 360, 0.8, places=6)
        self.assertAlmostEqual(p.step_s(), 0.8 / 3600)

    def test_rejects_bad(self):
        bad_crc = bytearray(MANUAL_PACKET)
        bad_crc[10] ^= 1
        for raw in (bytes(bad_crc), MANUAL_PACKET[:-1], b"\x55" + MANUAL_PACKET[1:]):
            with self.subTest(raw=raw[:4]):
                self.assertIsNone(ld19.parse_packet(raw))


class TestReader(unittest.TestCase):
    def test_byte_at_a_time_with_noise(self):
        packets = stream(5)
        corrupt = bytearray(packets[2])
        corrupt[20] ^= 0xFF
        data = b"\x00\x54\x13" + packets[0] + b"\x54" + packets[1] + bytes(corrupt) + packets[3] + packets[4]
        reader = ld19.PacketReader()
        got = []
        for b in data:
            got += reader.feed(bytes([b]))
        self.assertEqual([p.start_deg for p in got],
                         [ld19.parse_packet(packets[i]).start_deg for i in (0, 1, 3, 4)])
        self.assertEqual(reader.bad_packets, 1)
        self.assertLess(len(reader.buf), ld19.PACKET_LEN)

    def test_header_bytes_inside_data(self):
        # distances that encode as 0x54 0x2C must not confuse the reader
        raw = ld19.encode_packet(3600, 0, 8.8, 5, [0x2C54] * 12, [0x54] * 12)
        got = ld19.PacketReader().feed(raw + raw)
        self.assertEqual(len(got), 2)
        self.assertEqual(got[0].distances_mm[0], 0x2C54)


class TestScans(unittest.TestCase):
    def test_rate_and_size(self):
        scans = assemble(stream(38 * 4))            # just over 4 turns, from 0 deg
        self.assertEqual(len(scans), 4)             # the fifth is still open
        for s in scans:
            self.assertAlmostEqual(len(s), 450, delta=12)
        summary = ld19.summarize(scans)
        self.assertAlmostEqual(summary["scans_per_s"], 10.0, delta=0.3)
        self.assertAlmostEqual(summary["points_per_s"], 4500, delta=150)
        self.assertEqual(summary["valid_share"], 1.0)

    def test_robot_frame_and_no_return(self):
        # LD19 angles are clockwise: a wall 1 m away at sensor 90 deg is on the right
        def rng(a):
            if 85 <= a <= 95:
                return 1000
            return 0 if 180 <= a <= 200 else 3000
        s = assemble(stream(38 * 3, rng), mount_angle=0.0)[1]
        right = np.abs(s.angles + math.pi / 2) < math.radians(3)
        self.assertTrue(right.any())
        np.testing.assert_allclose(s.ranges[right], 1.0)
        self.assertTrue(np.all(s.angles >= -math.pi) and np.all(s.angles < math.pi))
        # sensor 180-200 deg clockwise = robot 160-180 deg left
        behind = (s.angles > math.radians(162)) & (s.angles < math.radians(178))
        self.assertTrue(np.isnan(s.ranges[behind]).all())
        self.assertAlmostEqual(ld19.range_ahead(s), 3.0)

    def test_mount_angle(self):
        # arrow facing backward: what the LD19 calls 0 is behind the robot
        s = assemble(stream(38 * 3, lambda a: 1000 if a < 3 or a > 357 else 4000),
                     mount_angle=math.pi)[1]
        self.assertAlmostEqual(ld19.range_ahead(s), 4.0)
        behind = np.abs(np.abs(s.angles) - math.pi) < math.radians(2)
        np.testing.assert_allclose(s.ranges[behind], 1.0)

    def test_stamps(self):
        s = assemble(stream(38 * 3))[1]
        d = np.diff(s.stamps)
        self.assertTrue(np.all(d > 0))
        self.assertAlmostEqual(s.stamps[-1] - s.stamps[0], 0.1, delta=0.005)
        self.assertEqual(s.t0, s.stamps[0])
        self.assertAlmostEqual(s.t0, 100.1, delta=0.01)   # on the host clock

    def test_device_clock_wraps(self):
        scans = assemble(stream(38 * 4, start_ms=29_900))
        for s in scans:
            self.assertTrue(np.all(np.diff(s.stamps) > 0))
        self.assertEqual(len(scans), 4)
        self.assertAlmostEqual(scans[-1].t0 - scans[0].t0, 0.3, delta=0.01)


class TestOverPty(unittest.TestCase):
    def test_live_record_and_replay(self):
        master, slave = os.openpty()
        tmp = tempfile.NamedTemporaryFile(suffix=".ld19", delete=False)
        tmp.close()
        got = []
        lidar = ld19.LD19(os.ttyname(slave), record=tmp.name, on_scan=got.append)
        try:
            for raw in stream(38 * 3):
                os.write(master, raw)
                time.sleep(0.0005)
            end = time.monotonic() + 2
            while len(got) < 2 and time.monotonic() < end:
                time.sleep(0.01)
        finally:
            lidar.close()
            os.close(master)
            os.close(slave)
        try:
            self.assertGreaterEqual(len(got), 2)
            self.assertIs(lidar.latest, got[-1])
            again = list(ld19.replay(tmp.name))
            self.assertEqual(len(again), len(got))
            for a, b in zip(again, got):
                np.testing.assert_array_equal(a.angles, b.angles)
                np.testing.assert_array_equal(a.ranges, b.ranges)
                np.testing.assert_array_equal(a.stamps, b.stamps)
        finally:
            os.unlink(tmp.name)

    def test_not_a_recording(self):
        with tempfile.NamedTemporaryFile() as f:
            f.write(b"hello")
            f.flush()
            with self.assertRaises(ValueError):
                list(ld19.replay(f.name))


if __name__ == "__main__":
    unittest.main()
