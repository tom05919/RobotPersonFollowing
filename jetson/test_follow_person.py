"""The follow app's stop rules (follow_person.Follower), with no camera or model.
Commands go to a stand-in robot running the firmware's drive command
(sim/drive_cmd.py), so the latch behaves as on the robot.

    python3 -m unittest jetson/test_follow_person.py
"""
import argparse
import json
import math
import importlib.util
import sys
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jetson"))
sys.path.insert(0, str(ROOT / "sim"))
for name in ("cv2", "ultralytics"):          # not needed for Follower; absent on the Mac
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = types.SimpleNamespace(YOLO=None)
import follow_person                         # noqa: E402
from drive_cmd import DriveCmd               # noqa: E402
from link import velocity_packet             # noqa: E402
from test_geometry import person_box         # noqa: E402

KEY_STOP = "$0,0,0,0,0,0,0,0,0,0#"
W, H = 1280, 720
ME = np.full(512, 1 / np.sqrt(512), dtype=np.float32)   # a made-up OSNet look of the person (unit length)
PERSON = (7, person_box(2.3), ME)                 # whole body in frame, 2.3 m away
LEG = (8, (590.0, person_box(2.3)[1] + 0.5 * (person_box(2.3)[3] - person_box(2.3)[1]),
           630.0, person_box(2.3)[3]), ME)        # YOLO's extra box on one leg
FRAME_S = 0.1


class FakeRobot:
    """Stands in for RobotLink."""

    def __init__(self):
        self.cmd = DriveCmd()
        self.sent = []
        self.unplugged = False
        self.angle, self.motors_off = 0.0, 0       # firmware angle (deg), Turn_Off()

    def drive(self, speed, turn):
        if self.unplugged:
            raise OSError("unplugged")
        self.sent.append((speed, turn))
        self.cmd.on_packet(velocity_packet(speed, turn).decode(), True)

    def stop(self):
        self.drive(0.0, 0.0)

    def press_key(self):                     # the Bluetooth remote or drive.py --estop
        self.cmd.on_packet(KEY_STOP, True)

    def run(self, seconds):
        for _ in range(round(seconds / 0.005)):
            self.cmd.tick()

    @property
    def latest(self):
        return {"latched": int(self.cmd.latched()), "battery_mv": 12000,
                "state": 14 if self.cmd.active() else 0, "angle_x100": round(self.angle * 100),
                "motors_off": self.motors_off, "encoder_left": 0, "encoder_right": 0}

    @property
    def locked_out(self):
        return bool(self.latest["latched"])

    def close(self):
        pass


class TestFollower(unittest.TestCase):
    def setUp(self):
        args = argparse.Namespace(dry_run=False, port=None, hfov=100.0, cam_height=0.4, pitch=0.0)
        self.app = follow_person.Follower(args)
        self.robot = self.app.link = FakeRobot()
        self.frame_id = 0
        self.now = 1000.0                    # the app's clock, moved on FRAME_S per frame
        self.app.clock = lambda: self.now

    def frame(self, people, poll=True):
        """One processed frame, with the page polling /status as it does."""
        if poll:
            self.app.status()
        self.frame_id += 1
        self.now += FRAME_S
        self.app.step(self.frame_id, self.now, people, W, H, FRAME_S, 10.0, tilt_deg=self.app.tilt())
        self.robot.run(FRAME_S)

    def start_following(self):
        self.frame([PERSON])
        x1, y1, x2, y2 = PERSON[1]
        self.assertEqual(self.app.select(self.frame_id, (x1 + x2) / 2, (y1 + y2) / 2)["track_id"], 7)
        self.assertEqual(self.app.start_follow(), {"follow": True})
        for _ in range(5):
            self.frame([PERSON])
        self.assertGreater(self.robot.sent[-1][0], 0, "should be driving towards the person")

    def test_speed_control_caps_what_is_sent(self):
        self.assertEqual(self.app.set_speed(0.3), {"speed_limit": 0.3})
        self.start_following()
        for _ in range(30):
            self.frame([PERSON])
        speeds = [s for s, _ in self.robot.sent]
        print(f"limited to 0.3 m/s, person 2.3 m away: top speed sent {max(speeds):.2f} m/s")
        self.assertAlmostEqual(max(speeds), 0.3)
        self.assertEqual(self.app.status()["speed_limit"], 0.3)

    def test_speed_control_raised_while_following_speeds_up(self):
        self.app.set_speed(0.2)
        self.start_following()
        for _ in range(20):
            self.frame([PERSON])
        self.assertAlmostEqual(self.robot.sent[-1][0], 0.2)
        self.app.set_speed(0.4)
        for _ in range(20):
            self.frame([PERSON])
        self.assertAlmostEqual(self.robot.sent[-1][0], 0.4)

    def test_speed_control_stays_inside_its_range(self):
        low, high = self.app.status()["speed_limit_range"]
        print(f"speed control's range without the stack: {low} to {high} m/s")
        self.assertEqual(high, follow_person.FollowController.MAX_SPEED)
        self.assertEqual(self.app.status()["speed_limit"], high)
        self.assertEqual(self.app.set_speed(9.0), {"speed_limit": high})
        self.assertEqual(self.app.set_speed(0.0), {"speed_limit": low})
        self.assertEqual(self.app.set_speed(-1.0), {"speed_limit": low})
        with self.assertRaises(ValueError):
            self.app.set_speed(float("nan"))
        self.assertEqual(self.app.status()["speed_limit"], low)

    def test_speed_control_moves_in_hundredths(self):
        # 0.05 m/s steps were too coarse to find where the robot stops coping.
        self.assertEqual(self.app.set_speed(0.37), {"speed_limit": 0.37})
        page = follow_person.PAGE.read_text()
        slider = page[page.index('id="speed"') - 40:page.index('id="speed"') + 60]
        print(f"the page's slider: {slider.strip()}")
        self.assertIn('step="0.01"', slider)

    def test_speed_control_over_http(self):
        server = follow_person.ThreadingHTTPServer(("127.0.0.1", 0), follow_person.make_handler(self.app))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/speed"

        def post(body):
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        try:
            self.assertEqual(post(b'{"speed": 0.35}'), (200, {"speed_limit": 0.35}))
            self.assertEqual(self.app.status()["speed_limit"], 0.35)
            for bad in (b'{"speed": "fast"}', b'{}', b'not json', b'{"speed": NaN}'):
                code, answer = post(bad)
                print(f"POST /speed {bad!r}: {code} {answer}")
                self.assertEqual(code, 400)
                self.assertIn("speed", answer["error"])
            self.assertEqual(self.app.status()["speed_limit"], 0.35)
        finally:
            server.shutdown()
            server.server_close()

    def test_keeps_sending_while_person_lost(self):
        self.start_following()
        before = len(self.robot.sent)
        for _ in range(30):
            self.frame([])
        self.assertEqual(len(self.robot.sent) - before, 30, "one command per frame")
        self.assertEqual(self.robot.sent[-1], (0.0, 0.0))

    def test_key_press_while_person_lost_holds(self):
        self.start_following()
        for _ in range(30):                  # 3 s out of view: the robot has stopped
            self.frame([])
        self.robot.press_key()
        self.robot.run(0.01)
        self.frame([])
        self.assertFalse(self.app.follow, "the key press should turn Follow off")
        before = len(self.robot.sent)
        for _ in range(10):                  # the person walks back into view
            self.frame([PERSON])
        self.assertEqual(self.robot.sent[before:], [], "drove again after a stop")

    def test_unplugged_robot_turns_follow_off(self):
        self.start_following()
        self.robot.unplugged = True
        self.frame([PERSON])
        self.assertIsNone(self.app.link)
        self.assertFalse(self.app.follow)
        self.robot = self.app.link = FakeRobot()     # plugged back in, found again
        for _ in range(10):
            self.frame([PERSON])
        self.assertEqual(self.robot.sent, [], "drove off after reconnecting")

    def test_follow_refused_without_robot(self):
        self.app.link = None
        self.frame([PERSON])
        self.app.select(self.frame_id, 640, 500)
        out = self.app.start_follow()
        self.assertFalse(out["follow"])
        self.assertIn("error", out)
        self.assertFalse(self.app.follow)

    def test_page_gone_turns_follow_off(self):
        self.start_following()
        self.app.step(self.frame_id + 1, self.now + 10,
                      [PERSON], W, H, FRAME_S, 10.0)
        self.assertFalse(self.app.follow)

    def test_page_polling_keeps_follow_on(self):
        self.start_following()
        for _ in range(50):
            self.frame([PERSON])
        self.assertTrue(self.app.follow)

    def test_robot_lean_corrected_in_distance(self):
        # 1.5 m away, head out of frame, the robot leaning 6 deg forward as it
        # speeds up: the camera looks 6 deg down. The telemetry's tilt fixes it.
        x1, _, x2, y2 = person_box(1.5, pitch_deg=-6.0)
        leaning = (7, (x1, 0.0, x2, y2), ME)
        self.frame([leaning])
        self.app.select(self.frame_id, (x1 + x2) / 2, y2 - 50)
        self.app.step(2, self.now, [leaning], W, H, FRAME_S, 10.0, tilt_deg=6.0)
        self.assertAlmostEqual(self.app.view["distance_m"], 1.5, delta=0.02)
        self.app.step(3, self.now, [leaning], W, H, FRAME_S, 10.0, tilt_deg=0.0)
        self.assertGreater(self.app.view["distance_m"], 1.8, "no lean correction: should be off")

    def test_unknown_distance_keeps_the_last_one_a_moment(self):
        # Head cut off and feet above the horizon (a big lean the tilt didn't
        # catch, or a bad box): no distance. Keep driving on the last one, not
        # stop dead.
        self.start_following()
        speed = self.robot.sent[-1][0]
        unknown = (7, (600.0, 0.0, 680.0, 350.0), ME)
        for _ in range(5):                   # 0.5 s
            self.frame([unknown])
        self.assertIsNone(follow_person.geometry.distance_m(unknown[1], W, H, 100.0, 0.4, 0.0))
        self.assertGreaterEqual(self.robot.sent[-1][0], speed)
        # The last one, less how far the robot drove since.
        driven = sum(sp for sp, _ in self.robot.sent[-5:]) * FRAME_S
        self.assertAlmostEqual(self.app.view["distance_m"], self.held_distance() - driven, delta=0.07)
        for _ in range(15):                  # 2 s in all: gone stale, it slows
            self.frame([unknown])
        self.assertLess(self.robot.sent[-1][0], speed)

    def test_renumbered_by_the_tracker_keeps_following(self):
        self.start_following()
        speed = self.robot.sent[-1][0]
        renumbered = (12,) + PERSON[1:]
        for _ in range(10):
            self.frame([renumbered])
        self.assertTrue(self.app.view["seen"])
        self.assertGreater(self.robot.sent[-1][0], speed, "should still be speeding up")
        self.assertEqual(self.app.status()["selected"], 12)

    def test_click_on_a_leg_box_selects_the_whole_person(self):
        self.frame([PERSON, LEG])
        x1, y1, x2, y2 = LEG[1]
        self.assertEqual(self.app.select(self.frame_id, (x1 + x2) / 2, (y1 + y2) / 2)["track_id"], 7)
        self.frame([PERSON, LEG])
        self.assertEqual([b for _, b, _ in self.app.shown], [PERSON[1]], "one box for one person")

    def test_clipped_feet_cancel_a_previous_forward_command(self):
        self.start_following()
        right_up_close = (7, (480.0, 0.0, 800.0, float(H)), ME)   # head and feet out of frame
        before = self.robot.sent[-1][0]
        self.frame([right_up_close])
        self.assertLess(self.robot.sent[-1][0], before)
        self.assertIsNone(self.app.view["distance_m"])
        for _ in range(15):
            self.frame([right_up_close])
        self.assertEqual(self.robot.sent[-1][0], 0.0)

    def test_clipped_feet_inside_the_requested_gap_make_it_back_away(self):
        self.start_following()
        self.app.args.pitch = -20  # bottom of the picture meets the floor inside 0.5 m
        for _ in range(15):
            self.frame([(7, (480.0, 0.0, 800.0, float(H)), ME)])
        self.assertLess(self.robot.sent[-1][0], 0, "should be backing away")

    def test_shows_the_aim_it_sees_but_drives_on_pitch(self):
        # Camera aimed 10 deg up, the app told level (--pitch 0). Seeing all of
        # them, the page shows the aim the person implies, for setting --pitch;
        # the distance still goes by --pitch (a leg box can fake that aim).
        x1, y1, x2, y2 = person_box(2.5, pitch_deg=10.0)
        self.frame([(7, (x1, y1, x2, y2), ME)])
        self.app.select(self.frame_id, (x1 + x2) / 2, (y1 + y2) / 2)
        for i in range(40):
            self.frame([(7, person_box(2.5 + 0.02 * (i % 5), pitch_deg=10.0), ME)])
        self.assertAlmostEqual(self.app.status()["aim_seen_deg"], 10.0, delta=0.5)
        x1, _, x2, y2 = person_box(1.0)                        # level camera, head cut off
        self.frame([(7, (x1, 0.0, x2, y2), ME)])
        self.assertAlmostEqual(self.app.view["distance_m"], 1.0, delta=0.02)

    def test_one_leg_inside_the_gap_never_makes_it_drive_at_you(self):
        # Camera level at 0.2 m, person 0.45 m away, one leg boxed (0.22 m wide, hip to
        # feet), for 5 s.
        self.app.args.cam_height = 0.2
        def row(h):
            return max(0.0, H / 2 + follow_person.geometry._focal_px(W, 100.0) * (0.2 - h) / 0.45)
        half = follow_person.geometry._focal_px(W, 100.0) * 0.11 / 0.45
        leg = (9, (640 - half, row(0.85), 640 + half, row(0.0)), ME)
        self.frame([leg])
        self.app.select(self.frame_id, 640, (row(0.85) + row(0.0)) / 2)
        self.app.start_follow()
        for _ in range(50):
            self.frame([leg])
            self.assertAlmostEqual(self.app.view["distance_m"], 0.45, places=2)
        self.assertLessEqual(max(sp for sp, _ in self.robot.sent), 0.0)

    def test_lean_is_measured_from_how_it_stands(self):
        # The firmware reads +3 deg standing still (its IMU sits crooked): that
        # isn't a lean. 1.5 m away, level camera, head cut off.
        x1, _, x2, y2 = person_box(1.5)
        me = (7, (x1, 0.0, x2, y2), ME)
        self.app.step(1, self.now, [me], W, H, FRAME_S, 10.0, tilt_deg=3.0)
        self.app.select(1, (x1 + x2) / 2, y2 - 50)
        for _ in range(30):
            self.now += FRAME_S
            self.app.step(self.frame_id, self.now, [me], W, H, FRAME_S, 10.0, tilt_deg=3.0)
        self.assertAlmostEqual(self.app.view["distance_m"], 1.5, delta=0.03)
        x1, _, x2, y2 = person_box(1.5, pitch_deg=-6.0)        # then it leans 6 deg more
        self.now += FRAME_S
        self.app.step(self.frame_id, self.now, [(7, (x1, 0.0, x2, y2), ME)], W, H, FRAME_S, 10.0,
                      tilt_deg=9.0)
        self.assertAlmostEqual(self.app.view["distance_m"], 1.5, delta=0.05)

    def test_standing_angle_learnt_only_while_balancing(self):
        # Telemetry runs before the motors start and while it's held up: those
        # angles aren't how it stands. Held at 12 deg, then balancing at 2 deg.
        x1, _, x2, y2 = person_box(1.5)
        me = (7, (x1, 0.0, x2, y2), ME)
        self.robot.angle, self.robot.motors_off = 12.0, 1
        self.frame([me])
        self.app.select(self.frame_id, (x1 + x2) / 2, y2 - 50)
        for _ in range(10):
            self.frame([me])
        self.robot.angle, self.robot.motors_off = 2.0, 0
        for _ in range(5):
            self.frame([me])
        self.assertAlmostEqual(self.app.view["lean_deg"], 0.0, delta=0.05)
        self.assertAlmostEqual(self.app.view["distance_m"], 1.5, delta=0.03)

    def test_box_shrinking_at_once_keeps_the_last_distance(self):
        # Every 10th frame only leg boxes, ending above the feet: their distance
        # is off, and no one moves fast enough to shrink their box that much.
        z = 2.3
        whole = (7, person_box(z), ME)
        x1, y1, x2, y2 = whole[1]
        legs_only = (8, (x1 + 10, y1 + 0.45 * (y2 - y1), x2 - 10, y2 - 0.09 * (y2 - y1)), ME)
        self.frame([whole])
        self.app.select(self.frame_id, (x1 + x2) / 2, (y1 + y2) / 2)
        for i in range(30):
            self.frame([legs_only] if i % 10 == 9 else [whole])
            self.assertAlmostEqual(self.app.view["distance_m"], z, delta=0.02, msg=f"frame {i}")

    def held_distance(self):
        return follow_person.geometry.distance_m(PERSON[1], W, H, 100.0, 0.4, 0.0)


if __name__ == "__main__":
    unittest.main()


class FakeLidar:
    """Stands in for ld19.LD19: `latest` and a turn counter."""

    def __init__(self):
        self.scans, self.latest = 0, None

    def put(self, scan):
        self.scans += 1
        self.latest = scan

    def close(self):
        pass


class TestFollowDistance(unittest.TestCase):
    """Closer than about 0.8 m only their legs are in the picture, where looks
    tell people apart worst (seen on the robot 2026-12-11): the stack keeps 1.2 m."""

    def test_the_stack_keeps_1_2_m(self):
        from goals import GoalSelector
        self.assertEqual(GoalSelector.FOLLOW_DISTANCE, 1.2)

    def test_the_option_sets_it(self):
        from goals import GoalSelector
        old = GoalSelector.FOLLOW_DISTANCE
        try:
            follow_person.set_follow_distance(1.5)
            self.assertEqual(GoalSelector.FOLLOW_DISTANCE, 1.5)
        finally:
            GoalSelector.FOLLOW_DISTANCE = old


class TestLookChoice(unittest.TestCase):
    """The app's looks come from appearance.OSNet, made in main()."""

    ARGS = dict(dry_run=False, port=None, hfov=100.0, cam_height=0.4, pitch=0.0)

    def test_uses_the_looks_given(self):
        stub = object()
        app = follow_person.Follower(argparse.Namespace(appearance=stub, **self.ARGS))
        self.assertIs(app.appearance, stub)

    def test_without_one_the_boxes_bring_their_looks(self):
        app = follow_person.Follower(argparse.Namespace(**self.ARGS))
        self.assertIsNone(app.appearance)


def _real_cv2():
    try:
        import cv2
        return hasattr(cv2, "imwrite")
    except ImportError:
        return False


@unittest.skipUnless(_real_cv2(), "needs OpenCV to write the frames")
class TestSessionRecorder(unittest.TestCase):
    """--record: each follow session (Follow on to Follow off) becomes a run folder."""

    def setUp(self):
        import tempfile
        import numpy as np
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name)
        self.image = np.zeros((48, 64, 3), dtype=np.uint8)
        self.rec = follow_person.SessionRecorder(self.runs, {"look": "colour"}, ["tick"])
        self.frame_id = 0

    def tearDown(self):
        self.rec.close()
        self.tmp.cleanup()

    def frame(self, following):
        self.frame_id += 1
        self.rec.frame(self.frame_id, 0.1 * self.frame_id, self.image, [(3, (1.0, 2.0, 30.0, 40.0), 0.9)],
                       25.0, (1.0, 2.0, 30.0, 40.0), following)

    def folders(self):
        return sorted(p for p in self.runs.iterdir() if p.is_dir())

    def test_records_only_while_following(self):
        for following in (False, True, True, False, True):
            self.frame(following)
        self.rec.close()
        runs = self.folders()
        self.assertEqual(len(runs), 2)
        first = min(runs, key=lambda p: int(p.name.rsplit("_", 1)[1]))
        self.assertEqual(len((first / "frames.csv").read_text().splitlines()), 3)   # header + 2
        self.assertEqual(len((first / "lock.csv").read_text().splitlines()), 3)

    def test_run_names_unique_within_a_second(self):
        for following in (True, False, True):
            self.frame(following)
        self.rec.close()
        self.assertEqual(len(self.folders()), 2)

    def test_telemetry_only_while_open(self):
        self.rec.telemetry(0.0, {"tick": 1})       # no run open: dropped
        self.frame(True)
        self.rec.telemetry(0.2, {"tick": 2})
        self.rec.close()
        (run,) = self.folders()
        self.assertEqual(len((run / "telemetry.csv").read_text().splitlines()), 2)  # header + 1

    def test_close_finishes_the_run(self):
        self.frame(True)
        self.frame(True)
        self.assertIsNotNone(self.rec.path)
        self.rec.close()
        self.assertIsNone(self.rec.path)
        (run,) = self.folders()
        import json
        self.assertEqual(json.loads((run / "meta.json").read_text())["frames"], 2)
        self.assertTrue((run / "frames" / "000001.jpg").exists())
        self.assertTrue((run / "frames" / "000002.jpg").exists())


@unittest.skipUnless(_real_cv2(), "needs OpenCV to draw and encode the picture")
class TestPagePainter(unittest.TestCase):
    """The page's picture is drawn and encoded off the frame loop."""

    VIEW = {"fps": 12.0, "command": (0.3, -10.0)}

    def setUp(self):
        import threading
        self.published = []                      # (frame_id, jpeg bytes), in order
        self.arrived = threading.Semaphore(0)
        self.image = np.full((72, 128, 3), 40, dtype=np.uint8)

    def publish(self, frame_id, jpeg):
        self.published.append((frame_id, jpeg))
        self.arrived.release()

    def test_publishes_a_jpeg_of_the_frame_with_its_boxes(self):
        import cv2
        painter = follow_person.PagePainter(self.publish)
        before = self.image.copy()
        painter.put(5, self.image, [(7, (20.0, 10.0, 60.0, 60.0), True)], self.VIEW, True)
        self.assertTrue(self.arrived.acquire(timeout=5), "nothing published within 5 s")
        painter.close()
        (frame_id, jpeg), = self.published
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        print(f"  painter: frame {frame_id}, {len(jpeg)} bytes, picture {picture.shape}")
        self.assertEqual(frame_id, 5)
        self.assertEqual(picture.shape, self.image.shape)
        self.assertGreater(int(np.abs(picture.astype(int) - before).max()), 60)   # the box was drawn
        np.testing.assert_array_equal(self.image, before)                          # on a copy

    def test_a_newer_frame_replaces_one_not_started(self):
        import threading
        gate = threading.Event()
        started = threading.Semaphore(0)

        def slow_publish(frame_id, jpeg):
            started.release()
            gate.wait(5)                         # the page is slow to take this one
            self.publish(frame_id, jpeg)

        painter = follow_person.PagePainter(slow_publish)
        painter.put(1, self.image, [], self.VIEW, False)
        self.assertTrue(started.acquire(timeout=5))
        for frame_id in (2, 3, 4):               # the loop runs on meanwhile
            painter.put(frame_id, self.image, [], self.VIEW, False)
        gate.set()
        for _ in range(2):
            self.assertTrue(self.arrived.acquire(timeout=5))
        painter.close()
        print(f"  painter: put 1-4, published {[f for f, _ in self.published]}, skipped {painter.skipped}")
        self.assertEqual([f for f, _ in self.published], [1, 4])
        self.assertEqual(painter.skipped, 2)

    def test_close_stops_the_thread(self):
        painter = follow_person.PagePainter(self.publish)
        painter.close()
        self.assertFalse(painter.thread.is_alive())


def _yolo_here():
    try:
        import torch                                                   # noqa: F401
        from ultralytics import YOLO
        return YOLO is not None and (ROOT / "models" / "yolo26n.pt").exists()
    except Exception:
        return False

class _SlowGMC:
    """Stands in for Ultralytics' GMC: the answer depends on this frame and
    the one before, as the real one's does, and it takes a while."""
    method = "sparseOptFlow"

    def __init__(self, wait_s=0.0):
        self.wait_s, self.before, self.calls = wait_s, 0.0, 0

    def apply(self, raw_frame, detections=None):
        import time
        time.sleep(self.wait_s)
        if raw_frame is None:
            raise ValueError("no picture")
        self.calls += 1
        warp = np.eye(2, 3)
        warp[0, 2] = float(raw_frame.mean()) - self.before
        self.before = float(raw_frame.mean())
        return warp

    def reset_params(self):
        self.before = 0.0


class TestEarlyGMC(unittest.TestCase):
    """BoT-SORT's camera-motion step runs beside YOLO and gives the tracker the same numbers."""

    def frames(self, n=4):
        return [np.full((6, 8, 3), 10 * k, dtype=np.uint8) for k in range(1, n + 1)]

    def test_the_tracker_gets_the_same_numbers_as_without_it(self):
        plain, early = _SlowGMC(), follow_person.EarlyGMC(_SlowGMC())
        self.addCleanup(early.close)
        for frame in self.frames():
            early.start(frame)
            want, got = plain.apply(frame), early.apply(frame, None)
            print(f"  shift without {want[0, 2]:.1f}, started early {got[0, 2]:.1f}")
            np.testing.assert_array_equal(got, want)
        self.assertEqual((early.early, early.late, early.gmc.calls), (4, 0, 4))

    def test_it_runs_while_the_caller_does_something_else(self):
        import time
        early = follow_person.EarlyGMC(_SlowGMC(wait_s=0.05))
        self.addCleanup(early.close)
        frame = self.frames(1)[0]
        t0 = time.perf_counter()
        early.start(frame)
        started = time.perf_counter() - t0
        time.sleep(0.06)                               # YOLO, say
        t0 = time.perf_counter()
        early.apply(frame)
        waited = time.perf_counter() - t0
        print(f"  start() took {1000 * started:.1f} ms, apply() waited {1000 * waited:.1f} ms for a 50 ms step")
        self.assertLess(started, 0.02)
        self.assertLess(waited, 0.02)

    def test_a_copy_of_the_started_frame_takes_the_early_answer(self):
        """Run again on the same picture GMC would see no motion: the tracker
        would lose its camera-motion step without a word."""
        early = follow_person.EarlyGMC(_SlowGMC())
        self.addCleanup(early.close)
        first, second = self.frames(2)
        early.start(first)
        early.apply(first)
        early.start(second)
        warp = early.apply(second.copy())
        self.assertEqual(warp[0, 2], 10.0)
        self.assertEqual((early.early, early.late, early.gmc.calls), (2, 0, 2))

    def test_a_frame_that_was_not_started_is_done_on_the_spot(self):
        plain, early = _SlowGMC(), follow_person.EarlyGMC(_SlowGMC())
        self.addCleanup(early.close)
        first, second, third = self.frames(3)
        early.start(first)
        np.testing.assert_array_equal(early.apply(first), plain.apply(first))
        np.testing.assert_array_equal(early.apply(second), plain.apply(second))        # never started
        early.start(second)                                                            # started, never asked for
        plain.apply(second)
        np.testing.assert_array_equal(early.apply(third), plain.apply(third))          # another frame
        self.assertEqual((early.early, early.late), (1, 2))

    def test_a_failure_reaches_the_tracker_as_it_did_before(self):
        """Ultralytics catches it there and carries on without camera motion for that frame."""
        early = follow_person.EarlyGMC(_SlowGMC())
        self.addCleanup(early.close)
        early.start(None)
        with self.assertRaises(ValueError):
            early.apply(None)

    def test_the_rest_of_the_gmc_is_still_there(self):
        early = follow_person.EarlyGMC(_SlowGMC())
        self.addCleanup(early.close)
        self.assertEqual(early.method, "sparseOptFlow")
        frame = self.frames(1)[0]
        early.start(frame)
        early.apply(frame)
        early.reset_params()                           # the tracker's reset() calls it
        self.assertEqual(early.gmc.before, 0.0)



@unittest.skipUnless(_yolo_here(), "needs ultralytics, torch and models/yolo26n.pt")
class TestPrepareYolo(unittest.TestCase):
    """The tracker as the app sets it up, on the CPU (the graph needs the Jetson: test_cuda_graph.py)."""

    def track(self, tracker):
        from ultralytics import YOLO
        model = YOLO(str(ROOT / "models" / "yolo26n.pt"))
        kwargs = dict(persist=True, classes=[follow_person.PERSON], tracker=tracker, device="cpu", verbose=False)
        early, graph = follow_person.prepare_yolo(model, kwargs)
        if early is not None:
            self.addCleanup(early.close)
        return model, kwargs, early, graph

    def frames(self, n=5):
        """A textured picture sliding 6 px a frame, as when the camera pans."""
        import cv2
        rng = np.random.default_rng(0)
        texture = cv2.GaussianBlur(rng.integers(0, 255, (H + 64, W + 64, 3), dtype=np.uint8), (0, 0), 3)
        return [np.ascontiguousarray(texture[:H, 6 * k:6 * k + W]) for k in range(n)]

    def test_the_gmc_starts_early_and_the_tracker_takes_its_answers(self):
        model, kwargs, early, graph = self.track(str(ROOT / "jetson" / "botsort_reid.yaml"))
        self.assertIs(model.predictor.trackers[0].gmc, early)
        self.assertIsNone(graph)                       # no CUDA on this computer
        for frame in self.frames():
            early.start(frame)
            result = model.track(frame, **kwargs)[0]
        print(f"  GMC answers ready-made {early.early}, worked out on the spot {early.late}")
        self.assertEqual((early.early, early.late), (5, 0))
        self.assertEqual(follow_person.track_boxes(result), [])

    def test_the_tracker_gets_the_warps_ultralytics_alone_would_give_it(self):
        from ultralytics import YOLO
        tracker = str(ROOT / "jetson" / "botsort_reid.yaml")
        stock = YOLO(str(ROOT / "models" / "yolo26n.pt"))
        model, kwargs, early, _ = self.track(tracker)
        stock.track(np.zeros((H, W, 3), dtype=np.uint8), **kwargs)     # as prepare_yolo does
        warps = {"stock": [], "early": []}

        def recording(apply, name):
            def recorded(raw_frame, detections=None):
                warps[name].append(apply(raw_frame, detections))
                return warps[name][-1]
            return recorded

        stock.predictor.trackers[0].gmc.apply = recording(stock.predictor.trackers[0].gmc.apply, "stock")
        early.apply = recording(early.apply, "early")
        for frame in self.frames():
            stock.track(frame, **kwargs)
            early.start(frame)
            model.track(frame, **kwargs)
        for a, b in zip(warps["stock"], warps["early"]):
            print(f"  shift: Ultralytics alone ({a[0, 2]:+.2f}, {a[1, 2]:+.2f}) px, started early "
                  f"({b[0, 2]:+.2f}, {b[1, 2]:+.2f}) px")
        self.assertEqual(len(warps["early"]), 5)
        np.testing.assert_allclose(warps["early"], warps["stock"], atol=1e-9)
        self.assertLess(warps["stock"][-1][0, 2], -4.0)                # it did see the picture slide

    def test_a_tracker_without_gmc_is_left_alone(self):
        model, kwargs, early, graph = self.track("bytetrack.yaml")
        self.assertIsNone(early)


class TestStackFollower(unittest.TestCase):
    """--controller stack: the LD19's legs, the person filter, map, A*, RMPs."""

    def setUp(self):
        import fake_scan
        self.fake_scan = fake_scan
        self.lidar = FakeLidar()
        args = argparse.Namespace(dry_run=False, port=None, hfov=100.0, cam_height=0.4, pitch=0.0,
                                  controller="stack", condition=3, lidar=self.lidar,
                                  lidar_height=0.3, level_pitch=0.0, lidar_x=0.0, calib=None)
        self.app = follow_person.Follower(args)
        self.robot = self.app.link = FakeRobot()
        self.frame_id, self.tick = 0, 0
        self.now = 1000.0
        self.app.clock = lambda: self.now

    def next_frame(self):
        """The page polls, time moves on a frame, the robot's rows come in (standing still)."""
        self.app.status()
        self.frame_id += 1
        self.now += FRAME_S
        for _ in range(round(FRAME_S / 0.005)):
            self.tick += 1
            self.app._on_row({"tick": self.tick, "angle_x100": 0, "gyro_turn": 7.5,
                              "encoder_left": 0, "encoder_right": 0, "motors_off": 0, "state": 14})

    def frame(self, people, legs_at=(2.3, 0.0)):
        self.next_frame()
        if legs_at is not None:
            self.lidar.put(self.fake_scan.scan(circles=self.fake_scan.person(*legs_at),
                                               t0=self.now - 0.1))
        self.app.step(self.frame_id, self.now, people, W, H, FRAME_S, 10.0, tilt_deg=self.app.tilt())
        self.robot.run(FRAME_S)

    def follow(self):
        self.frame([PERSON])
        x1, y1, x2, y2 = PERSON[1]
        self.app.select(self.frame_id, (x1 + x2) / 2, (y1 + y2) / 2)
        self.assertEqual(self.app.start_follow(), {"follow": True})
        for _ in range(10):
            self.frame([PERSON])

    def test_speed_control_caps_the_stack(self):
        self.app.set_speed(0.3)
        self.follow()
        for _ in range(20):
            self.frame([PERSON])
        speeds = [s for s, _ in self.robot.sent]
        print(f"stack limited to 0.3 m/s, person 2.3 m away: top speed sent {max(speeds):.2f} m/s")
        self.assertEqual(self.app.stack.nav.last, {"direct": True})
        self.assertAlmostEqual(max(speeds), 0.3)

    def top_speed_sent(self):
        self.follow()
        for _ in range(30):
            self.frame([PERSON])
        self.assertEqual(self.app.stack.nav.last, {"direct": True})
        return max(s for s, _ in self.robot.sent)

    def test_speed_control_untouched_is_the_old_limit(self):
        low, high = self.app.status()["speed_limit_range"]
        print(f"speed control with the stack: {low} to {high} m/s, starts at {self.app.status()['speed_limit']}")
        self.assertEqual(high, follow_person.MAX_SPEED_MPS)
        self.assertEqual(self.app.status()["speed_limit"], follow_person.FollowController.MAX_SPEED)
        top = self.top_speed_sent()
        print(f"untouched, person 2.3 m away: top speed sent {top:.2f} m/s")
        self.assertAlmostEqual(top, follow_person.FollowController.MAX_SPEED)

    def test_speed_control_turned_up_goes_past_the_old_limit(self):
        self.assertEqual(self.app.set_speed(0.8), {"speed_limit": 0.8})
        top = self.top_speed_sent()
        print(f"turned up to 0.8 m/s, person 2.3 m away: top speed sent {top:.2f} m/s")
        self.assertGreater(top, follow_person.FollowController.MAX_SPEED + 0.05)
        self.assertLessEqual(top, 0.8)

    def test_a_turn_is_handed_to_the_stack_once(self):
        taken = []
        on_scan = self.app.stack.on_scan
        self.app.stack.on_scan = lambda scan, **kw: (taken.append(scan), on_scan(scan, **kw))[1]
        self.frame([PERSON])
        self.frame([PERSON], legs_at=None)               # no new turn: nothing to take
        self.frame([PERSON])
        print(f"\n    3 frames, 2 new turns: the stack got {len(taken)}")
        self.assertEqual(len(taken), 2)
        self.assertIsNot(taken[0], taken[1])

    def early_frame(self, people, during=lambda: None):
        """A frame as main() runs it: the turn started in its thread first,
        then `during` in place of finding the people, then the step."""
        self.next_frame()
        self.lidar.put(self.fake_scan.scan(circles=self.fake_scan.person(2.3, 0.0), t0=self.now - 0.1))
        tilt = self.app.tilt()
        self.app.start_scan()
        during()
        self.app.step(self.frame_id, self.now, people, W, H, FRAME_S, 10.0, tilt_deg=tilt)

    def slow_scans(self, seconds=0.05):
        """The stack's on_scan, slowed down. -> [(thread name, scan)] as they are taken."""
        taken = []
        on_scan = self.app.stack.on_scan

        def slow(scan, **kw):
            time.sleep(seconds)
            taken.append((threading.current_thread().name, scan))
            return on_scan(scan, **kw)

        self.app.stack.on_scan = slow
        self.addCleanup(self.app.shutdown)
        return taken

    def test_a_turn_started_early_is_taken_in_its_thread_and_not_again(self):
        taken = self.slow_scans()
        for _ in range(3):
            self.early_frame([PERSON])
        print(f"\n    3 frames: turns taken in {[name for name, _ in taken]}, "
              f"waits {self.app.timing['ms_scan']:.1f} ms in the last step")
        self.assertEqual(len(taken), 3)
        self.assertTrue(all(name.startswith("scan") for name, _ in taken), taken)
        self.assertEqual(len({id(scan) for _, scan in taken}), 3)

    def test_the_step_waits_for_a_turn_still_being_taken(self):
        """Following uses this frame's turn: the step must not run ahead of it."""
        self.slow_scans(0.08)
        seen = []
        update = self.app.stack.update
        self.app.stack.update = lambda *a, **kw: (seen.append(self.app.stack.scan), update(*a, **kw))[1]
        self.early_frame([PERSON])
        print(f"\n    the step waited {self.app.timing['ms_scan']:.0f} ms; "
              f"the stack had the turn when it was updated: {seen[0] is not None}")
        self.assertIsNotNone(seen[0])
        self.assertGreater(self.app.timing["ms_scan"], 50)

    def test_the_turn_runs_while_the_people_are_found(self):
        self.slow_scans(0.05)
        self.early_frame([PERSON], during=lambda: time.sleep(0.1))
        print(f"\n    scan 50 ms beside 100 ms of other work: the step waited "
              f"{self.app.timing['ms_scan']:.1f} ms for it")
        self.assertLess(self.app.timing["ms_scan"], 25)

    def test_a_failed_turn_ends_the_step_as_it_did_before(self):
        self.addCleanup(self.app.shutdown)

        def fail(scan, **kw):
            raise ValueError("bad turn")

        self.app.stack.on_scan = fail
        with self.assertRaisesRegex(ValueError, "bad turn"):
            self.early_frame([PERSON])

    def test_a_cleared_map_waits_for_the_turn_being_taken(self):
        """Clearing the map half-way through a turn would be undone by the
        rest of it. Both take the app's lock, so one waits for the other."""
        order = []
        self.slow_scans(0.08)
        on_scan = self.app.stack.on_scan
        self.app.stack.on_scan = lambda scan, **kw: (on_scan(scan, **kw), order.append("turn taken"))[0]
        self.early_frame([PERSON])                       # a map to clear
        order.clear()

        def clear():
            time.sleep(0.02)                             # the turn is under way
            self.app.clear_map()
            order.append("map cleared")

        self.early_frame([PERSON], during=clear)
        print(f"\n    {order}")
        self.assertEqual(order, ["turn taken", "map cleared"])

    def test_shutdown_ends_the_scan_thread(self):
        self.slow_scans(0.01)
        self.early_frame([PERSON])
        self.assertTrue(any(t.name.startswith("scan") for t in threading.enumerate()))
        self.app.shutdown()
        left = [t.name for t in threading.enumerate() if t.name.startswith("scan")]
        print(f"\n    scan threads left after shutdown: {left}")
        self.assertEqual(left, [])

    def test_a_cable_pulled_while_a_turn_is_taken_does_not_end_the_loop(self):
        """The LD19's reader thread sets `latest` to None when the port dies.
        That can happen between two looks at it."""
        scan = self.fake_scan.scan(circles=self.fake_scan.person(2.3, 0.0), t0=self.now)

        class Dying(FakeLidar):
            looks = 0

            @property
            def latest(self):
                self.looks += 1
                return scan if self.looks == 1 else None

            @latest.setter
            def latest(self, value):
                pass

        self.app.lidar = Dying()
        self.app.lidar.scans = 1
        self.frame([PERSON], legs_at=None)
        print(f"\n    the app looked at `latest` {self.app.lidar.looks} time(s); stack has the scan: "
              f"{self.app.stack.scan is not None}")
        self.assertIsNotNone(self.app.stack.scan)
        self.frame([PERSON], legs_at=None)               # and the dead LiDAR is no trouble after

    def test_drives_toward_the_person_on_their_legs(self):
        self.follow()
        self.assertGreater(self.robot.sent[-1][0], 0.1)
        est = self.app.stack.estimate
        self.assertTrue(est.seen)
        self.assertAlmostEqual(est.xy[0], 2.3 + 0.05, delta=0.15)    # legs, not the box

    def test_a_bearing_is_turned_by_how_far_the_robot_turned_since_the_picture(self):
        """A picture is about 0.1 s old by the time it's used. Turning at
        120 deg/s, its bearings are 12 deg off in the direction of the turn,
        which drags their estimate (and the goal) along: the robot spins away.
        So the stack gets each bearing turned to the robot's heading now."""
        from world import Pose2D
        self.follow()
        seen = []
        real = self.app.stack.update

        def spy(t, pose, dt, frame=False, target=None, others=()):
            seen.append(target)
            return real(t, pose, dt, frame=frame, target=target, others=others)
        self.app.stack.update = spy
        turned = math.radians(20.0)
        self.app._pose_at = lambda t: Pose2D(t=t, heading=0.0 if t < self.now else turned)
        self.app.pose = lambda t: Pose2D(t=t, heading=turned)
        self.now += FRAME_S
        self.app.step(self.frame_id + 1, self.now, [PERSON], W, H, FRAME_S, 10.0, taken=self.now)
        straight = seen[-1].bearing
        self.now += FRAME_S
        self.app.step(self.frame_id + 2, self.now, [PERSON], W, H, FRAME_S, 10.0, taken=self.now - 0.1)
        self.assertAlmostEqual(seen[-1].bearing, straight - turned, places=6)

    def test_log_row_matches_the_columns(self):
        self.follow()
        self.assertEqual(len(self.app.log_row(self.now)), len(follow_person.LOG_COLUMNS))
        self.assertEqual(self.app.log_row(self.now)[follow_person.LOG_COLUMNS.index("goal")], "follow")

    def test_log_row_has_how_long_each_step_took(self):
        self.follow()
        row = self.app.log_row(self.now)
        for col in ("ms_lock", "ms_stack"):
            self.assertGreaterEqual(float(row[follow_person.LOG_COLUMNS.index(col)]), 0.0, col)

    def test_top_down_view_reports_direct_steering_then_obstacle_terms(self):
        self.follow()
        self.app.publish_world(self.now)
        self.assertTrue(self.app.feed.latest()["nav"]["direct"])
        for _ in range(5):
            self.lidar.put(self.fake_scan.scan(walls=[(0.8, -0.5, 0.8, 0.5)], t0=self.now))
            self.frame([PERSON], legs_at=None)
        self.app.publish_world(self.now)
        nav = self.app.feed.latest()["nav"]
        self.assertIn("goal", nav)
        self.assertIn("obs_point", nav)

    def test_top_down_view_has_the_person_and_goal(self):
        self.follow()
        self.app.publish_world(self.now)
        snap = self.app.feed.latest()
        self.assertIsNotNone(snap["person"])
        self.assertEqual(snap["goal"]["kind"], "follow")
        self.assertIsNotNone(snap["grid"])

    def test_clear_map_rebuilds_after_follow_stops(self):
        self.follow()
        before = self.app.stack.grid
        self.assertIn("error", self.app.clear_map())
        self.assertIs(self.app.stack.grid, before)
        self.app.stop()

        self.assertIn("message", self.app.clear_map())
        self.assertEqual(self.app.selected, 7)
        for key in ("grid", "route", "goal"):
            self.assertIsNone(self.app.feed.latest()[key])
        self.assertIsNone(self.app.stack.field)

        self.frame([PERSON])
        self.app.publish_world(self.now)
        self.assertIsNotNone(self.app.feed.latest()["grid"])
        self.assertIsNot(self.app.stack.grid, before)

    def test_no_scans_stops_it(self):
        self.follow()
        for _ in range(5):
            self.frame([PERSON], legs_at=None)
        self.assertEqual(self.robot.sent[-1][0], 0.0)
        self.assertIn("stale scan", self.app.stack.reasons)

    def test_stale_picture_at_send_cannot_restart_the_robot(self):
        self.follow()
        self.app.step(self.frame_id + 1, self.now, [PERSON], W, H, FRAME_S, 10.0,
                      taken=self.now - 0.35)
        self.assertEqual(self.robot.sent[-1], (0.0, 0.0))
        self.assertEqual(self.app.stack.nav.speed, 0.0)
        self.assertIn("stale camera", self.app.stack.reasons)
        self.assertAlmostEqual(self.app.timing["send_age_ms"], 350.0)

    def test_telemetry_can_go_stale_during_planning(self):
        self.follow()
        self.app.clock = lambda: self.now + 0.15
        self.app.step(self.frame_id + 1, self.now, [PERSON], W, H, FRAME_S, 10.0)
        self.assertEqual(self.robot.sent[-1], (0.0, 0.0))
        self.assertIn("stale telemetry", self.app.stack.reasons)

    def test_motors_off_cancels_follow_even_in_state_14(self):
        self.follow()
        self.robot.motors_off = 1
        self.frame([PERSON])
        self.assertFalse(self.app.follow)
        self.assertEqual(self.robot.sent[-1], (0.0, 0.0))
        self.robot.motors_off = 0
        self.frame([PERSON])
        self.assertEqual(self.robot.sent[-1], (0.0, 0.0))

    def test_stop_ramps_and_clears(self):
        self.follow()
        self.app.stop()
        self.assertFalse(self.app.follow)
        self.assertEqual(self.robot.sent[-1], (0.0, 0.0))
        sent = len(self.robot.sent)
        self.frame([PERSON])                     # stopped means stopped: nothing more is sent
        self.assertEqual(len(self.robot.sent), sent)
