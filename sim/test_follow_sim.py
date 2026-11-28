"""The follow app's own logic (jetson/follow_person.py's Follower) follows a
person in the sim through a camera that tilts with the robot, in every
scenario of sim/check_follow.py: walking, renumbering, legs taken for two
people, boxes inside the person, stepping out of view, someone else nearby,
and the camera's aim wrong. About 10 s.

    python3 -m unittest sim/test_follow_sim.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_follow   # noqa: E402


class TestFollowSim(unittest.TestCase):
    def test_every_scenario(self):
        for scenario in check_follow.SCENARIOS:
            with self.subTest(scenario.name):
                r = check_follow.run(scenario)
                self.assertEqual(check_follow.failures(scenario, r), [], scenario.about)


if __name__ == "__main__":
    unittest.main()
