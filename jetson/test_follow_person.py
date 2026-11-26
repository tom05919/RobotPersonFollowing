"""The follow app's stop rules (follow_person.Follower), with no camera or model.
Commands go to a stand-in robot running the firmware's drive command
(sim/drive_cmd.py), so the latch behaves as on the robot.

    python3 -m unittest jetson/test_follow_person.py
"""
import argparse
import importlib.util
import sys
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jetson"))
sys.path.insert(0, str(ROOT / "sim"))
for name in ("cv2", "ultralytics"):          # not needed for Follower; absent on the Mac
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = types.SimpleNamespace(YOLO=None)
import follow_person                         # noqa: E402
from drive_cmd import DriveCmd               # noqa: E402
from link import velocity_packet             # noqa: E402

KEY_STOP = "$0,0,0,0,0,0,0,0,0,0#"
W, H = 1280, 720
PERSON = (7, (600.0, 300.0, 680.0, 700.0))   # whole body in frame, about 2.3 m away
FRAME_S = 0.1


class FakeRobot:
    """Stands in for RobotLink."""

    def __init__(self):
        self.cmd = DriveCmd()
        self.sent = []
        self.unplugged = False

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
                "state": 14 if self.cmd.active() else 0}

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

    def frame(self, people, poll=True):
        """One processed frame, with the page polling /status as it does."""
        if poll:
            self.app.status()
        self.frame_id += 1
        self.app.step(self.frame_id, time.monotonic(), people, W, H, FRAME_S, 10.0)
        self.robot.run(FRAME_S)

    def start_following(self):
        self.frame([PERSON])
        x1, y1, x2, y2 = PERSON[1]
        self.assertEqual(self.app.select(self.frame_id, (x1 + x2) / 2, (y1 + y2) / 2)["track_id"], 7)
        self.assertEqual(self.app.start_follow(), {"follow": True})
        for _ in range(5):
            self.frame([PERSON])
        self.assertGreater(self.robot.sent[-1][0], 0, "should be driving towards the person")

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
        self.app.step(self.frame_id + 1, time.monotonic() + 10,
                      [PERSON], W, H, FRAME_S, 10.0)
        self.assertFalse(self.app.follow)

    def test_page_polling_keeps_follow_on(self):
        self.start_following()
        for _ in range(50):
            self.frame([PERSON])
        self.assertTrue(self.app.follow)


if __name__ == "__main__":
    unittest.main()
