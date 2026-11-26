"""The follow controller (jetson/follow.py) keeps up with a walking stand-in in
the sim (sim/check_follow.py), seen through a camera model.

    python3 -m unittest sim/test_follow_sim.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_follow   # noqa: E402


class TestFollowSim(unittest.TestCase):
    def test_follows_walk_turn_stop(self):
        r = check_follow.run()
        self.assertLess(r["max_tilt"], 30, "fell over")
        self.assertTrue(r["always_seen"], f"lost sight at {r['first_unseen']} s")
        self.assertLess(r["worst_gap_error"], 0.4,
                        f"gap off by {r['worst_gap_error']:.2f} m at {r['worst_gap_time']:.1f} s")
        self.assertLess(abs(r["final_gap"] - 1.5), 0.25, f"ended {r['final_gap']:.2f} m away")


if __name__ == "__main__":
    unittest.main()
