"""Tests for the Jetson safety rules (jetson/safety.py).

    python3 -m unittest jetson/test_safety.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safety import SafetyGate, SearchTimer, Watchdog, lidar_speed_caps   # noqa: E402
from world import MAX_SPEED_MPS, Command, Scan                           # noqa: E402


def wall_ahead(x, width=1.0, n=21):
    """Points of a wall across the robot's path, x m ahead of the axle."""
    return np.column_stack((np.full(n, x), np.linspace(-width / 2, width / 2, n)))


class TestWatchdog(unittest.TestCase):
    def test_fresh_sources_are_fine(self):
        w = Watchdog(0.0)
        for t in np.arange(0.0, 2.0, 0.05):
            for name in ("telemetry", "scan", "camera"):
                w.feed(name, t)
            self.assertEqual(w.stale(t + 0.01), [])

    def test_each_source_goes_stale_after_its_limit(self):
        for name, limit in Watchdog.DEFAULT_LIMITS.items():
            with self.subTest(source=name):
                w = Watchdog(0.0)
                for other in w.limits:
                    w.feed(other, 10.0)
                late = 10.0 + limit + 0.01
                for other in w.limits:                 # everything else keeps coming
                    if other != name:
                        w.feed(other, late)
                self.assertNotIn(name, w.stale(10.0 + limit - 0.001))
                self.assertEqual(w.stale(late), [name])

    def test_never_fed_counts_from_start(self):
        w = Watchdog(5.0, {"camera": 0.5})
        self.assertEqual(w.stale(5.4), [])
        self.assertEqual(w.stale(5.6), ["camera"])

    def test_unknown_source_is_an_error(self):
        with self.assertRaises(KeyError):
            Watchdog(0.0).feed("sonar", 0.0)


class TestLidarCaps(unittest.TestCase):
    def test_clear_corridor_is_full_speed(self):
        fwd, rev, fgap, rgap = lidar_speed_caps(np.zeros((0, 2)))
        self.assertEqual((fwd, rev), (MAX_SPEED_MPS, MAX_SPEED_MPS))
        self.assertEqual((fgap, rgap), (math.inf, math.inf))

    def test_far_wall_is_full_speed(self):
        fwd, _, fgap, _ = lidar_speed_caps(wall_ahead(2.0))
        self.assertEqual(fwd, MAX_SPEED_MPS)
        self.assertAlmostEqual(fgap, 1.9)

    def test_close_wall_stops_forward_not_reverse(self):
        fwd, rev, _, _ = lidar_speed_caps(wall_ahead(0.25))      # 0.15 m past the front
        self.assertEqual(fwd, 0.0)
        self.assertEqual(rev, MAX_SPEED_MPS)

    def test_slows_in_between(self):
        fwd, _, _, _ = lidar_speed_caps(wall_ahead(0.10 + 0.40))  # gap 0.4
        self.assertAlmostEqual(fwd, 0.25)

    def test_slow_down_is_as_gentle_as_at_half_a_metre_a_second(self):
        """The ceiling went from 0.5 to 1.0 m/s for speed trials (2026-12-14).
        The cap at each gap is what it was (1.25 m/s per m past the stop gap),
        so it brakes no harder for a wall and a robot kept to 0.5 m/s is
        slowed exactly where it was; the ramp just runs on to the new ceiling."""
        for gap, was in ((0.30, 0.125), (0.50, 0.375), (0.59, 0.4875), (0.60, 0.5)):
            self.assertAlmostEqual(lidar_speed_caps(wall_ahead(0.10 + gap))[0], was, msg=gap)
        self.assertAlmostEqual(lidar_speed_caps(wall_ahead(0.10 + 0.84))[0], 0.8)
        self.assertLess(lidar_speed_caps(wall_ahead(0.10 + 0.98))[0], MAX_SPEED_MPS)
        self.assertEqual(lidar_speed_caps(wall_ahead(0.10 + 1.02))[0], MAX_SPEED_MPS)
        self.assertEqual(MAX_SPEED_MPS, 1.0)

    def test_cap_never_rises_as_it_closes_in(self):
        caps = [lidar_speed_caps(wall_ahead(x))[0] for x in np.arange(1.5, 0.1, -0.02)]
        self.assertTrue(all(b <= a for a, b in zip(caps, caps[1:])))
        self.assertEqual(caps[-1], 0.0)

    def test_things_beside_the_corridor_dont_count(self):
        side = np.array([[0.3, 0.25], [0.3, -0.25], [0.0, 0.2]])   # a door frame it fits through
        self.assertEqual(lidar_speed_caps(side)[0], MAX_SPEED_MPS)

    def test_wall_behind_limits_reverse(self):
        _, rev, _, rgap = lidar_speed_caps(wall_ahead(-0.25))
        self.assertEqual(rev, 0.0)
        self.assertAlmostEqual(rgap, 0.15)

    def test_nan_points_ignored(self):
        p = np.array([[np.nan, 0.0], [0.2, np.nan]])
        self.assertEqual(lidar_speed_caps(p)[0], MAX_SPEED_MPS)

    def test_followed_person_skips_the_slow_down_not_the_stop(self):
        legs = np.array([[0.55, 0.08], [0.55, -0.08]])            # gap 0.45: would slow
        self.assertLess(lidar_speed_caps(legs)[0], MAX_SPEED_MPS)
        self.assertEqual(lidar_speed_caps(legs, keep_out=[(0.6, 0.0)])[0], MAX_SPEED_MPS)
        close = np.array([[0.25, 0.08], [0.25, -0.08]])           # gap 0.15: stop anyway
        self.assertEqual(lidar_speed_caps(close, keep_out=[(0.3, 0.0)])[0], 0.0)

    def test_works_with_a_scan(self):
        angles = np.linspace(-math.pi, math.pi, 450, endpoint=False)
        ranges = np.full(450, np.nan)
        ranges[np.abs(angles) < 0.2] = 0.3                        # something 0.3 m ahead
        scan = Scan(0.0, angles, ranges, np.full(450, 200.0), np.zeros(450))
        self.assertEqual(lidar_speed_caps(scan.points())[0], 0.0)


class TestSearchTimer(unittest.TestCase):
    def test_gives_up_after_the_limit_and_stays_given_up(self):
        s = SearchTimer(limit_s=10.0)
        self.assertFalse(s.update(True, 100.0))
        self.assertFalse(s.update(True, 109.9))
        self.assertTrue(s.update(True, 110.0))
        self.assertTrue(s.update(True, 500.0))
        self.assertAlmostEqual(s.elapsed(110.0), 10.0)

    def test_seeing_the_person_resets_it(self):
        s = SearchTimer(limit_s=10.0)
        s.update(True, 0.0)
        self.assertTrue(s.update(True, 11.0))
        self.assertFalse(s.update(False, 12.0))
        self.assertFalse(s.update(True, 13.0))       # a new search starts from zero
        self.assertFalse(s.update(True, 22.9))
        self.assertTrue(s.update(True, 23.0))


class TestSafetyGate(unittest.TestCase):
    def fed_gate(self, t, **kw):
        g = SafetyGate(t, **kw)
        g.on_telemetry({"ultra_state": 1}, t)
        g.on_scan(np.zeros((0, 2)), t)
        g.on_frame(t)
        return g

    def test_passes_a_safe_command_through(self):
        g = self.fed_gate(0.0)
        cmd, why = g.limit(Command(0.4, 30.0), 0.05)
        self.assertEqual((cmd.speed_mps, cmd.turn_dps, why), (0.4, 30.0, []))

    def test_stale_telemetry_stops_everything(self):
        g = self.fed_gate(0.0)
        g.on_scan(np.zeros((0, 2)), 0.2)
        g.on_frame(0.2)
        cmd, why = g.limit(Command(0.4, 30.0), 0.2)
        self.assertEqual((cmd.speed_mps, cmd.turn_dps), (0.0, 0.0))
        self.assertEqual(why, ["stale telemetry"])

    def test_stale_camera_and_scan(self):
        g = self.fed_gate(0.0)
        g.on_telemetry({}, 1.0)
        _, why = g.limit(Command(0.4, 0.0), 1.0)
        self.assertEqual(why, ["stale camera", "stale scan"])

    def test_without_lidar_no_scan_watchdog_or_zone(self):
        g = SafetyGate(0.0, use_scan=False)
        g.on_scan(wall_ahead(0.2), 0.0)                # ignored for the zone
        g.on_telemetry({}, 1.0)
        g.on_frame(1.0)
        cmd, why = g.limit(Command(0.4, 0.0), 1.0)
        self.assertEqual((cmd.speed_mps, why), (0.4, []))

    def test_lidar_caps_forward_but_lets_it_turn_and_back_off(self):
        g = self.fed_gate(0.0)
        g.on_scan(wall_ahead(0.2), 0.0)
        cmd, why = g.limit(Command(0.4, 45.0), 0.05)
        self.assertEqual((cmd.speed_mps, cmd.turn_dps, why), (0.0, 45.0, ["lidar ahead"]))
        cmd, why = g.limit(Command(-0.2, 0.0), 0.05)
        self.assertEqual((cmd.speed_mps, why), (-0.2, []))

    def test_lidar_caps_reverse(self):
        g = self.fed_gate(0.0)
        g.on_scan(wall_ahead(-0.2), 0.0)
        cmd, why = g.limit(Command(-0.2, 0.0), 0.05)
        self.assertEqual((cmd.speed_mps, why), (0.0, ["lidar behind"]))

    def test_mirrors_the_firmware_ultrasonic_stop(self):
        g = self.fed_gate(0.0)
        g.on_telemetry({"ultra_state": 3}, 0.0)
        cmd, why = g.limit(Command(0.3, 10.0), 0.05)
        self.assertEqual((cmd.speed_mps, cmd.turn_dps, why), (0.0, 10.0, ["ultrasonic"]))
        cmd, why = g.limit(Command(-0.1, 0.0), 0.05)
        self.assertEqual(why, [])

    def test_search_time_limit_stops(self):
        g = SafetyGate(0.0, search_limit_s=5.0)
        for t in np.arange(0.0, 6.0, 0.05):
            g.on_telemetry({}, t)
            g.on_scan(np.zeros((0, 2)), t)
            g.on_frame(t)
            cmd, why = g.limit(Command(0.3, 20.0), t, searching=True)
        self.assertEqual((cmd.speed_mps, cmd.turn_dps), (0.0, 0.0))
        self.assertEqual(why, ["search time limit"])
        cmd, why = g.limit(Command(0.3, 20.0), t, searching=False)
        self.assertEqual(why, [])


if __name__ == "__main__":
    unittest.main()
