"""The follow app's side of the talking robot (follow_person.py --voice), through
its real HTTP server and robot_client.RobotClient, with a stand-in robot.

    python3 -m unittest jetson/test_voice_app.py      (needs OpenCV and ultralytics)
"""
import argparse
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jetson"))
sys.path.insert(0, str(ROOT / "sim"))
from test_shirts import PAINT, installed, scene, seen            # noqa: E402

HAVE = installed("cv2") and installed("ultralytics")
if HAVE:
    import follow_person as fp                                    # noqa: E402
    from robot_client import RobotClient, RobotError              # noqa: E402
    from test_follow_person import FakeRobot                      # noqa: E402
    from follow import FollowController                           # noqa: E402
    from goals import GoalSelector                                # noqa: E402
from test_geometry import person_box                              # noqa: E402

W, H, FRAME_S, PITCH = 1280, 720, 0.1, 10.0


def look(seed):
    """A made-up OSNet look: a unit vector, different for each seed."""
    v = np.random.default_rng(seed).normal(size=512)
    return (v / np.linalg.norm(v)).astype(np.float32)


def person(track_id, colour, cx, z=2.3):
    """(track_id, box, look, shirt BGR) of someone z metres away, centred on column cx."""
    return track_id, person_box(z, pitch_deg=PITCH, cx=cx), look(track_id), PAINT[colour]


@unittest.skipUnless(HAVE, "needs OpenCV and ultralytics")
class VoiceAppCase(unittest.TestCase):
    VOICE = True

    def setUp(self):
        args = argparse.Namespace(dry_run=False, port=None, hfov=100.0, cam_height=0.4, pitch=PITCH,
                                  voice=self.VOICE)
        self.app = fp.Follower(args)
        self.robot = self.app.link = FakeRobot()
        self.now, self.frame_id = 1000.0, 0
        self.app.clock = lambda: self.now
        server = ThreadingHTTPServer(("127.0.0.1", 0), fp.make_handler(self.app))
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_address[1]}"
        self.client = RobotClient(self.url)

    def frames(self, people, n=1, page=True):
        """n processed frames of people [person(...), ...], as main() runs them.
        page: the web page is open, polling /status."""
        image = scene(*[(b, paint) for _, b, _, paint in people])
        boxes = [(i, seen(b), lk) for i, b, lk, _ in people]
        for _ in range(n):
            if page:
                self.app.status()
            self.frame_id += 1
            self.now += FRAME_S
            self.app.see_shirts(image, boxes, self.now)
            self.app.step(self.frame_id, self.now, boxes, W, H, FRAME_S, 10.0)
            self.robot.run(FRAME_S)


class TestFollowByShirt(VoiceAppCase):
    RED, BLUE = ("red", 400.0), ("blue", 900.0)

    def two(self):
        return [person(1, *self.RED), person(2, *self.BLUE)]

    def test_follows_the_red_shirt(self):
        self.frames(self.two(), 5)
        self.assertEqual(self.client.follow("red"), {"follow": True, "track_id": 1})
        self.frames(self.two(), 5)
        self.assertEqual(self.app.selected, 1)
        self.assertGreater(self.robot.sent[-1][0], 0, "should be driving towards them")
        self.assertGreater(self.robot.sent[-1][1], 0, "red is on the left: turn left")

    def test_then_switches_to_blue(self):
        self.frames(self.two(), 5)
        self.client.follow("red")
        self.frames(self.two(), 5)
        self.assertEqual(self.client.follow("blue")["track_id"], 2)
        self.frames(self.two(), 5)
        self.assertEqual(self.app.selected, 2)
        self.assertLess(self.robot.sent[-1][1], 0, "blue is on the right: turn right")

    def test_nobody_in_that_colour(self):
        self.frames(self.two(), 5)
        self.assertEqual(self.client.follow("green"), {"follow": False, "code": "no_match"})
        self.assertIsNone(self.app.selected)
        self.frames(self.two(), 3)
        self.assertEqual(self.robot.sent, [], "moved without anyone to follow")

    def test_a_miss_keeps_the_person_it_had(self):
        self.frames(self.two(), 5)
        self.client.follow("red")
        self.frames(self.two(), 3)
        self.assertEqual(self.client.follow("green")["code"], "no_match")
        self.frames(self.two(), 3)
        self.assertEqual((self.app.selected, self.app.follow), (1, True))

    def test_two_reds_asks_then_takes_the_side(self):
        people = [person(1, "red", 400.0), person(2, "red", 900.0)]
        self.frames(people, 5)
        self.assertEqual(self.client.follow("red"), {"follow": False, "code": "several", "matches": 2})
        self.assertIsNone(self.app.selected)
        self.assertEqual(self.client.follow("red", "right")["track_id"], 2)
        self.assertEqual(self.client.follow("red", "left")["track_id"], 1)

    def test_side_picks_among_three(self):
        people = [person(1, "red", 250.0), person(2, "grey", 640.0), person(3, "blue", 1000.0)]
        self.frames(people, 5)
        self.assertEqual(self.client.follow(side="left")["track_id"], 1)
        self.assertEqual(self.client.follow(side="middle")["track_id"], 2)
        self.assertEqual(self.client.follow(side="right")["track_id"], 3)

    def test_follow_me_takes_the_nearest(self):
        people = [person(1, "red", 400.0, z=4.0), person(2, "blue", 900.0, z=1.8)]
        self.frames(people, 5)
        self.assertEqual(self.client.follow()["track_id"], 2)

    def test_empty_room(self):
        self.assertEqual(self.client.follow("red")["code"], "page_closed")
        self.frames([], 3)
        self.assertEqual(self.client.follow("red")["code"], "nobody")

    def test_shirt_out_of_view_asks_them_to_step_back(self):
        self.frames([person(1, "red", 640.0, z=0.5)], 5)
        self.assertEqual(self.client.follow("red")["code"], "unclear")

    def test_unknown_words_are_refused(self):
        self.frames(self.two(), 5)
        for body in ({"colour": "plaid"}, {"side": "above"}, {"colour": ["red"]}):
            with self.subTest(body), self.assertRaises(RobotError):
                self.client._call("/voice/follow", body)
        self.assertIsNone(self.app.selected)


class TestSafety(VoiceAppCase):
    def following_red(self):
        people = [person(1, "red", 640.0)]
        self.frames(people, 5)
        self.assertTrue(self.client.follow("red")["follow"])
        self.frames(people, 3)
        return people

    def test_refused_while_no_page_is_open(self):
        """The page has the Stop button: without it a voice can't start the robot."""
        self.frames([person(1, "red", 640.0)], 5, page=False)
        self.assertEqual(self.client.follow("red"), {"follow": False, "code": "page_closed"})
        self.assertFalse(self.app.follow)

    def test_polling_facts_does_not_stand_in_for_the_page(self):
        people = self.following_red()
        for _ in range(50):                             # the page is closed, the voice program isn't
            self.client.facts()
            self.frames(people, page=False)
        self.assertFalse(self.app.follow, "kept driving with no Stop button anywhere")

    def test_spoken_stop_stops_the_robot(self):
        people = self.following_red()
        self.assertFalse(self.client.stop()["follow"])
        before = len(self.robot.sent)
        self.assertEqual(self.robot.sent[-1], (0.0, 0.0))
        self.frames(people, 5)
        self.assertEqual(self.robot.sent[before:], [], "drove again after a spoken stop")

    def test_the_pages_stop_calls_off_an_order_still_being_tried(self):
        """voice.py keeps trying for 8 s while nobody is in red. Stop ends that too."""
        self.frames([person(1, "blue", 640.0)], 5)
        order = self.client.facts()["stops"]
        self.assertEqual(self.client.follow("red", stops=order)["code"], "no_match")
        for button in (self.app.stop, self.app.clear):
            with self.subTest(button.__name__):
                order = self.client.facts()["stops"]
                button()                                # on the page
                self.frames([person(2, "red", 640.0)], 5)
                self.assertEqual(self.client.follow("red", stops=order), {"follow": False, "code": "stopped_since"})
                self.assertFalse(self.app.follow)
        self.assertTrue(self.client.follow("red", stops=self.client.facts()["stops"])["follow"])

    def test_stop_says_how_many_there_were(self):
        """So voice.py can tell its own stops from the page's."""
        self.frames([person(1, "red", 640.0)], 5)
        before = self.client.facts()["stops"]
        self.assertEqual(self.client.stop()["stops"], before + 1)
        self.assertEqual(self.client.facts()["stops"], before + 1)

    def test_stop_waits_for_a_spoken_follow_to_finish(self):
        """A stop between picking them and setting off was lost: now it comes after both."""
        self.frames([person(1, "red", 640.0)], 5)
        pick, stopping = self.app.pick, threading.Thread(target=self.app.stop)

        def pick_then_someone_presses_stop(colour, side):
            answer = pick(colour, side)
            stopping.start()
            stopping.join(0.2)
            return answer
        self.app.pick = pick_then_someone_presses_stop
        self.client.follow("red")
        stopping.join(2)
        self.assertFalse(self.app.follow, "set off after Stop")

    def test_no_robot_and_latched_say_so(self):
        self.following_red()
        self.robot.press_key()                          # someone on the Bluetooth remote
        self.robot.run(0.01)
        self.assertEqual(self.client.follow("red"), {"follow": False, "code": "latched", "track_id": 1})
        self.app.link = None
        self.assertEqual(self.client.follow("red")["code"], "no_robot")

    def test_only_json_posts(self):
        """A page on another site can post a form here, but not JSON."""
        req = urllib.request.Request(self.url + "/voice/follow", b"{}", {"Content-Type": "text/plain"})
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=2)
        self.assertEqual(e.exception.code, 415)


class TestFacts(VoiceAppCase):
    def test_before_anyone_is_picked(self):
        self.frames([person(1, "red", 640.0)], 4)
        got = self.client.facts()
        self.assertEqual((got["following"], got["locked"], got["people"], got["page_open"]),
                         (False, False, 1, True))
        self.assertIsNone(got["shirt"])

    def test_while_following_and_after_they_leave(self):
        people = [person(1, "red", 640.0)]
        self.frames(people, 5)
        self.client.follow("red")
        self.frames(people, 20)
        got = self.client.facts()
        self.assertEqual((got["following"], got["seen"], got["shirt"]), (True, True, "red"))
        self.assertAlmostEqual(got["distance_m"], 2.3, delta=0.3)
        self.assertAlmostEqual(got["following_s"], 2.0, delta=0.11)
        self.frames([], 15)
        got = self.client.facts()
        self.assertEqual((got["seen"], got["shirt"]), (False, "red"), "forgot what they wore")
        self.assertAlmostEqual(got["unseen_s"], 1.5, delta=0.11)

    def test_the_shirt_name_outlives_a_new_track_number(self):
        red = person(1, "red", 640.0)
        self.frames([red], 5)
        self.client.follow("red")
        self.frames([red], 3)
        self.frames([(9, red[1], red[2], red[3])], 3)            # the tracker renumbered them
        self.assertEqual(self.client.facts()["shirt"], "red")


class TestWithoutVoice(VoiceAppCase):
    VOICE = False

    def test_no_voice_endpoints(self):
        self.frames([person(1, "red", 640.0)], 4)
        for call in (self.client.facts, self.client.follow):
            with self.subTest(call.__name__), self.assertRaises(RobotError):
                call()


@unittest.skipUnless(HAVE, "needs OpenCV and ultralytics")
class TestFollowDistance(unittest.TestCase):
    def test_voice_moves_the_direct_controller_back_and_leaves_the_stack(self):
        self.addCleanup(setattr, FollowController, "FOLLOW_DISTANCE", FollowController.FOLLOW_DISTANCE)
        stack = GoalSelector.FOLLOW_DISTANCE
        self.assertEqual(FollowController.FOLLOW_DISTANCE, 0.5, "the default gap changed")
        fp.set_voice_distance()
        self.assertEqual((FollowController().FOLLOW_DISTANCE, GoalSelector.FOLLOW_DISTANCE),
                         (fp.VOICE_FOLLOW_DISTANCE, stack))


@unittest.skipUnless(HAVE, "needs OpenCV and ultralytics")
class TestRobotClient(unittest.TestCase):
    def test_answers_that_make_no_sense_are_one_error(self):
        """Cut off half-way, not HTTP, nothing, not an answer, or a refusal without a reason."""
        ok = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s"
        for reply in (ok % (50, b'{"follow":'), b"what?\r\n\r\n", b"", ok % (2, b"[]"),
                      ok % (17, b'{"follow": false}')):
            with self.subTest(reply), socket.create_server(("127.0.0.1", 0)) as server:
                def answer():
                    with server.accept()[0] as s:
                        s.recv(4096)
                        s.sendall(reply)
                threading.Thread(target=answer, daemon=True).start()
                with self.assertRaises(RobotError):
                    RobotClient(f"http://127.0.0.1:{server.getsockname()[1]}").follow("red")

    def test_no_app_running(self):
        with self.assertRaises(RobotError) as e:
            RobotClient("http://127.0.0.1:9", timeout=0.5).facts()
        self.assertIn("127.0.0.1:9", str(e.exception))

    def test_sends_the_page_password(self):
        """Ty's copy of the app asks for a password (web_auth.py): Basic, any user name."""
        self.assertIsNone(RobotClient("http://x").headers.get("Authorization"))
        self.assertEqual(RobotClient("http://x", password="pw").headers["Authorization"],
                         "Basic cm9ib3Q6cHc=")                   # robot:pw


if __name__ == "__main__":
    unittest.main()
