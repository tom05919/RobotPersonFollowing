"""Tests for jetson/link.py. Runs on the Mac or the Jetson, no robot needed
(a pseudo-terminal stands in for the USB cable).

    python3 -m unittest jetson/test_link.py
"""
import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import link   # noqa: E402

ROW_20 = b"T,1200,14,0,-152,71,8,3,4,500,-20,-35,1800,1870,12400,1710,300,-45,0,812,2\r\n"
ROW_19 = b"T,1200,14,0,-152,71,8,3,4,500,-20,-35,1800,1870,12400,1710,300,-45,0,812\r\n"
ROW_18 = b"T,1200,14,0,-152,71,8,3,4,500,-20,-35,1800,1870,12400,1710,300,-45,0\r\n"
ROW_15 = b"T,23180,0,1,7793,71,8,0,0,7515,0,0,2600,2600,5089,1710\r\n"


def wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class TestPackets(unittest.TestCase):
    def test_packet_format(self):
        self.assertEqual(link.velocity_packet(0.3, -45), b"$V,300,-45#")
        self.assertEqual(link.velocity_packet(0.0, 0.0), b"$V,0,0#")
        self.assertEqual(link.velocity_packet(-0.1234, 12.6), b"$V,-123,13#")

    def test_packet_clamps(self):
        self.assertEqual(link.velocity_packet(9, 999), b"$V,1000,120#")
        self.assertEqual(link.velocity_packet(-9, -999), b"$V,-1000,-120#")

    def test_packet_rejects_nan(self):
        with self.assertRaises(ValueError):
            link.velocity_packet(float("nan"), 0)

    def test_parse_line(self):
        row = link.parse_line(ROW_20)
        self.assertEqual(len(link.COLUMNS), 20)
        self.assertEqual(row["state"], link.STATE_VELOCITY)
        self.assertEqual((row["cmd_speed"], row["cmd_turn"], row["latched"]), (300, -45, 0))
        self.assertEqual(row["ultrasonic_mm"], 812)
        self.assertEqual(link.ULTRA_STATES[row["ultra_state"]], "slowing")
        no_stop = link.parse_line(ROW_19)                 # logs from before the ultrasonic stop
        self.assertEqual(no_stop["ultrasonic_mm"], 812)
        self.assertNotIn("ultra_state", no_stop)
        before = link.parse_line(ROW_18)                  # logs from before the ultrasonic column
        self.assertEqual(before["cmd_speed"], 300)
        self.assertNotIn("ultrasonic_mm", before)
        old = link.parse_line(ROW_15)                     # logs from before the Jetson command
        self.assertEqual(old["angle_x100"], 7793)
        self.assertNotIn("cmd_speed", old)

    def test_parse_line_rejects_junk(self):
        for junk in (b"", b"\r\n", b"$OK#\r\n", b"T,1,2,3\r\n", b"T,1,2,x" + b",0" * 15 + b"\r\n",
                     b"M,1,2,3,4,5,6\r\n", ROW_18[:40], ROW_20.replace(b"\r\n", b",7\r\n")):
            with self.subTest(junk=junk):
                self.assertIsNone(link.parse_line(junk))


class TestRobotLinkOverPty(unittest.TestCase):
    def setUp(self):
        self.master, slave = os.openpty()
        self.slave_name = os.ttyname(slave)
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, slave)
        self.robot = link.RobotLink(self.slave_name)
        self.addCleanup(self.robot.close)

    def read_robot_side(self, n):
        got = b""
        end = time.monotonic() + 2
        while len(got) < n and time.monotonic() < end:
            got += os.read(self.master, n - len(got))
        return got

    def test_drive_sends_packet(self):
        self.robot.drive(0.3, -45)
        self.assertEqual(self.read_robot_side(11), b"$V,300,-45#")
        self.robot.stop()
        self.assertEqual(self.read_robot_side(7), b"$V,0,0#")

    def test_send_key(self):
        self.robot.send_key(b"$3,0,0,0,0,0,0,0,0,0#")
        self.assertEqual(self.read_robot_side(21), b"$3,0,0,0,0,0,0,0,0,0#")
        with self.assertRaises(ValueError):
            self.robot.send_key(b"$V,100,0#")          # use drive() for speed commands

    def test_telemetry_and_latch(self):
        self.assertIsNone(self.robot.latest)
        os.write(self.master, b"some debug print\r\n" + ROW_18)
        self.assertTrue(wait_for(lambda: self.robot.latest is not None))
        self.assertEqual(self.robot.latest["cmd_speed"], 300)
        self.assertFalse(self.robot.locked_out)
        os.write(self.master, ROW_18.replace(b",-45,0\r\n", b",-45,1\r\n"))
        self.assertTrue(wait_for(lambda: self.robot.locked_out))
        self.assertEqual(self.robot.rows, 2)

    def test_line_split_across_reads(self):
        os.write(self.master, ROW_18[:30])
        time.sleep(0.1)
        os.write(self.master, ROW_18[30:])
        self.assertTrue(wait_for(lambda: self.robot.rows == 1))

    def test_a_row_is_handed_on_as_it_arrives(self):
        """The pose and the telemetry watchdog are only as fresh as the reader
        makes them: a row must not sit in the port until a 50 ms read times out."""
        import statistics
        arrived = []
        self.robot.on_row = lambda row: arrived.append(time.perf_counter())
        delays = []
        for k in range(10):
            time.sleep(0.013)                          # not in step with any read timeout
            sent = time.perf_counter()
            os.write(self.master, ROW_18)
            self.assertTrue(wait_for(lambda: len(arrived) == k + 1))
            delays.append(1000 * (arrived[-1] - sent))
        print(f"  row to on_row: median {statistics.median(delays):.1f} ms, worst {max(delays):.1f} ms")
        self.assertLess(statistics.median(delays), 10.0)

    def test_on_row_callback(self):
        got = []
        self.robot.on_row = got.append
        os.write(self.master, ROW_18 * 3)
        self.assertTrue(wait_for(lambda: len(got) == 3))


if __name__ == "__main__":
    unittest.main()
