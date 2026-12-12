"""Checks for the battery-pack study: the layouts in sim/check_battery_spots.py,
the tests and cost in sim/balance_metrics.py, and the search and rule in
sim/tune_gains.py. About 10 seconds.

    python3 -m unittest sim/test_battery_pack.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as bs              # noqa: E402
import balance_metrics as bm          # noqa: E402
import check_battery_spots as spots   # noqa: E402
import tune_gains as tg               # noqa: E402

DEFAULTS = (27000, 150, 13000, 65)    # balance_sim's gains: nothing here may change them
OLD_GAINS = (9600, 48, 6200, 31)      # Yahboom's: the robot falls with the Jetson on (2026-12-01)
BARE_KG = 0.836 + 2 * 0.0586          # chassis + wheels (sim/balance_car.xml)


def under_case(jetson_z=0.15, torque=1.0):
    return lambda: spots.build(spots.UNDER, jetson_z, True, torque)


class Untouched(unittest.TestCase):
    """Every test must leave balance_sim's settings as it found them."""

    def tearDown(self):
        self.assertEqual(bm.current_gains(), DEFAULTS, "a test left other gains in balance_sim")
        self.assertEqual(bs.MID_ANGLE, 0, "a test left another Mid_Angle in balance_sim")
        self.assertEqual(bs.CONTROL_LATENCY_STEPS, 2)


class TestLayout(Untouched):
    def test_under_case_stack_stands_on_the_plate(self):
        for jetson_z in (0.15, 0.18):
            parts = spots.layout(spots.UNDER, jetson_z, True)
            kg, centre, size = parts["battery"]
            self.assertEqual(kg, spots.BATTERY_KG)
            self.assertEqual(size, (0.0691, 0.0579, 0.018), "flat, long side front to back")
            self.assertEqual(centre[:2], (0, 0))
            self.assertAlmostEqual(centre[2], spots.PLATE_TOP + spots.PACK_ABOVE_PLATE + 0.009, 9,
                                   f"pack centre {centre[2]} with the Jetson guessed at {jetson_z}")
            self.assertAlmostEqual(parts["jetson"][1][2], jetson_z + spots.HOLDER_LIFT, 9)
            self.assertAlmostEqual(parts["lidar"][1][2], jetson_z + spots.HOLDER_LIFT + spots.LIDAR[1][1], 9)
            holder_kg, holder_centre, holder_size = parts["holder"]
            self.assertEqual(holder_kg, spots.HOLDER_KG)
            self.assertAlmostEqual(holder_size[2], spots.HOLDER_LIFT, 9)
            self.assertAlmostEqual(holder_centre[2] - holder_size[2] / 2, spots.PLATE_TOP, 9, "holder not on the plate")
            self.assertEqual((holder_centre[0], holder_centre[1]), (spots.HOLDER_X, 0))
            self.assertEqual(holder_size[:2], spots.HOLDER_FOOTPRINT)

    def test_stack_numbers_match_the_cad(self):
        # cad/battery_riser.py, 2026-12-12: no floor under the pack, case lifted 19.5 mm (RISER_H),
        # holder about 37 g. Change these with the constants.
        self.assertAlmostEqual(spots.layout(spots.UNDER, 0.15, False)["battery"][1][2], 0.117, 9)
        self.assertAlmostEqual(spots.HOLDER_LIFT, 0.0195, 9)
        self.assertAlmostEqual(spots.HOLDER_KG, 0.037, 9)
        self.assertEqual(spots.layout(spots.UNDER, 0.15, False)["holder"][2], (0.0934, 0.1425, 0.0195))

    def test_another_lift_moves_the_case_not_the_pack(self):
        thin, thick = (spots.layout(spots.UNDER, 0.15, True, lift) for lift in (0.0195, 0.0242))
        self.assertEqual(thin["battery"], thick["battery"])
        self.assertAlmostEqual(thick["jetson"][1][2] - thin["jetson"][1][2], 0.0047, 9)
        self.assertAlmostEqual(thick["holder"][2][2], 0.0242, 9)

    def test_other_spots(self):
        back = spots.layout("back face, low", 0.18, False)["battery"]
        front = spots.layout("front face, low", 0.18, False)["battery"]
        self.assertAlmostEqual(back[1][0], -0.052, 9)
        self.assertAlmostEqual(front[1][0], 0.050, 9)
        for kg, centre, size in (back, front):
            self.assertEqual(size, (0.018, 0.0691, 0.0579), "on edge, long side across")
            self.assertAlmostEqual(centre[2] - size[2] / 2, spots.FACE_BOTTOM, 9)
        lid = spots.layout("on the lid", 0.18, True)
        self.assertAlmostEqual(lid["battery"][1][2], spots.PLATE_TOP + spots.CASE[2] + 0.009, 9)
        self.assertAlmostEqual(lid["lidar"][1][2], 0.18 + spots.LIDAR[1][1] + 0.018, 9, "the LD19 sits on the pack")
        self.assertEqual(list(spots.layout("no battery", 0.15, False)), ["jetson"])
        for spot in spots.SPOTS:                      # only the holder lifts the Jetson
            lift = spots.HOLDER_LIFT if spot == spots.UNDER else 0
            self.assertAlmostEqual(spots.layout(spot, 0.15, False)["jetson"][1][2], 0.15 + lift, 9, spot)

    def test_total_mass_adds_up(self):
        jetson, lidar, pack, holder = spots.JETSON[0], spots.LIDAR[0], spots.BATTERY_KG, spots.HOLDER_KG
        want = {
            ("no battery", False): BARE_KG + jetson,
            ("no battery", True): BARE_KG + jetson + lidar,
            ("back face, low", True): BARE_KG + jetson + lidar + pack,
            ("on the lid", True): BARE_KG + jetson + lidar + pack,
            (spots.UNDER, True): BARE_KG + jetson + lidar + pack + holder,
        }
        for (spot, with_lidar), kg in want.items():
            got = bm.total_mass(spots.build(spot, 0.15, with_lidar, 1.0))
            self.assertAlmostEqual(got, kg, 6, f"{spot}: {got * 1000:.1f} g, expected {kg * 1000:.1f} g")
        self.assertAlmostEqual(want[spots.UNDER, True], 1.583, 3)
        rocking = spots.build(spots.UNDER, 0.15, True, 1.0, dict(backlash_deg=1, mount_hz=6))
        self.assertAlmostEqual(bm.total_mass(rocking), want[spots.UNDER, True] + 0.002, 6,    # + two 1 g rotors
                               "the sprung-mount model lost or gained mass")

    def test_centre_of_mass_and_torque(self):
        robot = spots.build(spots.UNDER, 0.15, True, 0.84)
        chassis = robot.model.body("chassis").id
        parts = list(spots.layout(spots.UNDER, 0.15, True).values()) + [(0.836, (0.002, 0, 0.044), None)]
        height = sum(kg * centre[2] for kg, centre, _ in parts) / sum(kg for kg, _, _ in parts)
        self.assertAlmostEqual(robot.model.body_ipos[chassis][2], height, 6)
        self.assertAlmostEqual(robot.model.actuator_gainprm[0, 0], 0.49 * 0.84, 9)


class TestFirmwareSettings(Untouched):
    def test_sets_and_restores(self):
        with bm.firmware(gains=(1, 2, 3, 4), mid_angle=5, CONTROL_LATENCY_STEPS=4):
            self.assertEqual(bm.current_gains(), (1, 2, 3, 4))
            self.assertEqual((bs.MID_ANGLE, bs.CONTROL_LATENCY_STEPS), (5, 4))
        self.assertEqual(bm.current_gains(), DEFAULTS)

    def test_restores_after_an_error(self):
        with self.assertRaises(ZeroDivisionError):
            with bm.firmware(gains=OLD_GAINS, mid_angle=7):
                1 / 0
        self.assertEqual(bm.current_gains(), DEFAULTS)

    def test_unknown_setting_is_an_error(self):
        with self.assertRaises(AttributeError):
            with bm.firmware(BALANCE_KQ=1):
                pass

    def test_case_settings(self):
        case = spots.Case(spots.UNDER, 0.15, True, 1.0, 0, 4, OLD_GAINS, None, 4)
        self.assertEqual(spots.settings(case), dict(gains=OLD_GAINS, mid_angle=4, CONTROL_LATENCY_STEPS=4))
        self.assertEqual(spots.settings(spots.Case(spots.UNDER, 0.15, True, 1.0)), dict(gains=None, mid_angle=0))


class TestMetrics(Untouched):
    def test_stand_reads_the_imu_offset(self):
        stood = bm.stand(bs.Robot)                     # the bare robot: centre of mass 2 mm ahead, 44 mm up
        balanced = -np.degrees(np.arctan2(0.002, 0.044))
        self.assertAlmostEqual(stood["lean"], balanced, delta=0.5,
                               msg=f"stands at {stood['lean']:.2f} deg, centre of mass is over the axle at {balanced:.2f}")
        self.assertAlmostEqual(stood["reading"] - stood["lean"], -bs.TILT_OFFSET_DEG, delta=0.5,
                               msg=f"reading {stood['reading']:.2f}, lean {stood['lean']:.2f}")

    def test_trim_under_the_case(self):
        mid_angle, lean = spots.trim((spots.UNDER, 0.15, True))
        self.assertIsInstance(mid_angle, int)
        self.assertIn(mid_angle, (3, 4), f"Mid_Angle {mid_angle}, stands at {lean:.2f} deg")
        self.assertLess(abs(lean), 2.0)

    def test_shoves(self):
        with bm.firmware(mid_angle=3):
            none, light, hard, forward, too_hard = (bm.shove(under_case(), dv) for dv in (0.0, 0.2, 0.4, -0.4, 3.0))
            limit = bm.biggest_shove(under_case())
            low_battery = bm.biggest_shove(under_case(torque=0.84))
        text = f"swings: none {none}, 0.2 {light}, 0.4 {hard}, -0.4 {forward}; limit {limit}, low battery {low_battery}"
        self.assertLess(none["swing"], 2.0, text)
        self.assertEqual(none["settle"], 0.0, text)
        self.assertLess(light["swing"], hard["swing"], text)
        self.assertTrue(10 < hard["swing"] < 25 and 10 < forward["swing"] < 25, text)
        self.assertTrue(0 < hard["settle"] < 3, text)
        self.assertIsNone(too_hard, "a 3 m/s shove must knock it over")
        self.assertTrue(0.4 < limit < 0.8, text)
        self.assertLess(low_battery, limit, text)

    def test_drive(self):
        with bm.firmware(mid_angle=3):
            m = bm.drive(under_case())
        self.assertEqual(len(m["step_errors"]), 3)
        self.assertLess(max(m["step_errors"]), 10, f"speed steps off by {m['step_errors']} %")
        self.assertTrue(0.2 < m["brake_dist"] < 0.5 and 2 < m["brake_lean"] < 10, str(m))
        self.assertTrue(30 < m["integral"] < 100, f"integral {m['integral']:.0f}%")
        self.assertLess(m["at_limit"], 5, str(m))
        self.assertLess(m["shake_dps"], 5, f"shake {m['shake_dps']:.1f} deg/s at {m['shake_hz']:.1f} Hz")
        self.assertTrue(1 < m["rock_speed"] < 60 and 0.2 < m["rock_travel"] < 10, str(m))

    def test_same_seed_same_numbers(self):
        with bm.firmware(mid_angle=3):
            first, again, other = (bm.shove(under_case(), 0.4, seed) for seed in (5, 5, 6))
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)

    def test_shake_finds_a_shake(self):
        t = np.arange(800) * bm.TICK_S
        calm = bm.shake(100 * np.sin(2 * np.pi * 1.0 * t), np.zeros(800))
        buzz = bm.shake(100 * np.sin(2 * np.pi * 12.5 * t), np.full(800, bs.PWM_MAX))
        self.assertLess(calm["dps"], 0.5, str(calm))
        self.assertAlmostEqual(buzz["freq"], 12.5, delta=0.3, msg=str(buzz))
        self.assertAlmostEqual(buzz["dps"], 100 / np.sqrt(2) / bs.GYRO_LSB_PER_DPS, delta=0.3, msg=str(buzz))
        self.assertEqual(buzz["limit"], 100.0)


class TestCost(Untouched):
    def test_named_terms(self):
        m = dict(fell=[], swing=15.0, settle=0.8, limit=0.5, step_error=3.0, brake_lean=5.0, brake_dist=0.35,
                 rock_speed=17.0, rock_travel=3.0, integral=65.0, at_limit=1.0, shake_dps=5.0)
        terms = bm.cost_terms(m)
        self.assertEqual(set(terms), {"falls"} | set(bm.COST_SCALES))
        for term, value in terms.items():
            self.assertAlmostEqual(value, 0.0 if term == "falls" else 1.0, 9, term)
        self.assertAlmostEqual(bm.cost(m), len(bm.COST_SCALES), 9)
        self.assertLess(bm.cost(dict(m, limit=0.6)), bm.cost(m), "a bigger shove survived must cost less")
        self.assertGreater(bm.cost(dict(m, shake_dps=40.0)), bm.cost(m) + 5, "a 40 deg/s shake must cost a lot")

    def test_a_fall_outweighs_everything(self):
        fallen = dict(fell=["drive"], swing=1.0, settle=0.1, limit=0.9)
        self.assertGreater(bm.cost(fallen), bm.FALL_COST)
        self.assertEqual(bm.cost_terms(dict(fell=["drive", "shove back"]))["falls"], 2 * bm.FALL_COST)

    def test_ranks_the_old_gains_below_todays(self):
        scores = {}
        for gains in (DEFAULTS, OLD_GAINS):
            with bm.firmware(gains=gains, mid_angle=3):
                m = bm.measure(under_case(), limits=False)
            scores[gains] = (bm.cost(m), m["fell"])
        text = f"today's {scores[DEFAULTS]}, Yahboom's {scores[OLD_GAINS]}"
        self.assertEqual(scores[DEFAULTS][1], [], text)
        self.assertTrue(scores[OLD_GAINS][1], "Yahboom's gains should fall with the Jetson and pack on: " + text)
        self.assertLess(scores[DEFAULTS][0] + bm.FALL_COST, scores[OLD_GAINS][0] + 1e-9, text)


def bowl(target):
    """A made-up cost with one minimum at target (as shares of today's gains)."""
    def score(gain_sets):
        return [float(sum((g / now - t) ** 2 for g, now, t in zip(gains, DEFAULTS, target))) for gains in gain_sets]
    return score


class TestSearch(Untouched):
    def test_same_seed_same_search(self):
        first, again = (tg.search(bowl((0.8, 1.1, 1.3, 0.9)), DEFAULTS, seed=3, n_random=20) for _ in range(2))
        self.assertEqual(first, again)
        self.assertEqual(list(first), list(again), "tried in another order")
        other = tg.search(bowl((0.8, 1.1, 1.3, 0.9)), DEFAULTS, seed=4, n_random=20)
        self.assertNotEqual(list(first)[:21], list(other)[:21], "the seed did not change the candidates")

    def test_finds_the_minimum_inside_the_bounds(self):
        tried = tg.search(bowl((0.8, 1.1, 1.3, 0.9)), DEFAULTS, seed=0, n_random=20)
        best = min(tried, key=tried.get)
        self.assertIn(DEFAULTS, tried, "today's gains must be scored too")
        for got, now, target in zip(best, DEFAULTS, (0.8, 1.1, 1.3, 0.9)):
            self.assertAlmostEqual(got / now, target, delta=0.03, msg=f"best {best}, cost {tried[best]:.5f}")
        for gains in tried:
            for value, now, step in zip(gains, DEFAULTS, tg.GAIN_STEPS):
                self.assertTrue(now * 0.6 - 1e-9 <= value <= now * 1.4 + 1e-9, f"{gains} is outside +/-40%")
                self.assertEqual(value % step, 0, f"{gains} is not on the grid")

    def test_stays_at_the_edge(self):
        tried = tg.search(bowl((2.0, 1.0, 1.0, 0.1)), DEFAULTS, seed=0, n_random=10)
        best = min(tried, key=tried.get)
        self.assertEqual((best[0], best[3]), (37500, 39), f"best {best}")

    def test_raise_penalty(self):
        self.assertEqual(tg.raise_penalty(DEFAULTS, DEFAULTS), 0.0)
        self.assertEqual(tg.raise_penalty((20000, 100, 18000, 90), DEFAULTS), 0.0, "only Balance_Kp/Kd count")
        self.assertAlmostEqual(tg.raise_penalty((32400, 150, 13000, 65), DEFAULTS), 1.0, 9)
        self.assertAlmostEqual(tg.raise_penalty((32400, 180, 13000, 65), DEFAULTS), 2.0, 9)


class TestRule(Untouched):
    CASES = [(z, lidar, torque) for z in (0.15, 0.18) for lidar in (True, False) for torque in (1.0, 0.84)]
    CALM = {"harsh": dict(cost=[9.0, 9.1, 9.2], shake=[0.5, 0.6, 0.5], falls=0)}

    def today(self):          # the guesses move today's cost by 0.3 at each battery level
        return {case: [8.5 + 0.3 * (case[0] == 0.18) + 0.5 * (case[2] < 1) + d for d in (0.0, 0.05, 0.1)]
                for case in self.CASES}

    def shifted(self, by):
        return {case: [c - by for c in costs] for case, costs in self.today().items()}

    def test_a_clear_win_is_recommended(self):
        verdict = tg.decide(self.today(), self.shifted(1.0), self.CALM, self.CALM)
        self.assertTrue(verdict["ok"], verdict)
        self.assertEqual(len(verdict["rows"]), 8)
        self.assertAlmostEqual(verdict["rows"][0][3], 1.0, 9)
        self.assertAlmostEqual(verdict["rows"][0][4], 0.3, 9, "needed = the guesses' spread here")

    def test_a_win_inside_the_spread_is_not(self):
        verdict = tg.decide(self.today(), self.shifted(0.2), self.CALM, self.CALM)
        self.assertFalse(verdict["ok"])
        self.assertIn("8 of 8 grid cases", verdict["grid"])
        self.assertEqual(verdict["harsh"], {})

    def test_one_lost_case_is_enough(self):
        found = self.shifted(1.0)
        found[self.CASES[3]] = [c + 0.9 for c in found[self.CASES[3]]]
        verdict = tg.decide(self.today(), found, self.CALM, self.CALM)
        self.assertFalse(verdict["ok"])
        self.assertIn("1 of 8 grid cases", verdict["grid"])

    def test_noisy_seeds_raise_the_bar(self):
        found = {case: [c - 1.0 + d for c, d in zip(costs, (-0.8, 0.0, 0.8))] for case, costs in self.today().items()}
        self.assertFalse(tg.decide(self.today(), found, self.CALM, self.CALM)["ok"])

    def test_worse_on_a_harsh_model_is_rejected(self):
        for change, word in ((dict(falls=1), "falls"), (dict(cost=[9.5, 9.6, 9.7]), "cost"),
                             (dict(shake=[6.0, 7.0, 8.0]), "shake")):
            harsh = {"harsh": dict(self.CALM["harsh"], **change)}
            verdict = tg.decide(self.today(), self.shifted(1.0), self.CALM, harsh)
            self.assertFalse(verdict["ok"], change)
            self.assertEqual(verdict["grid"], "")
            self.assertIn(word, verdict["harsh"]["harsh"][0])

    def test_a_shake_too_small_to_matter_is_not_worse(self):
        harsh = {"harsh": dict(self.CALM["harsh"], shake=[0.8, 0.9, 0.8])}     # +0.3 deg/s
        self.assertTrue(tg.decide(self.today(), self.shifted(1.0), self.CALM, harsh)["ok"])


class TestStepChecks(Untouched):
    def test_turn_and_speed_steps_with_the_pack_on(self):
        with bm.firmware(mid_angle=3):
            checks = tg.step_checks(under_case())
        self.assertEqual(len(checks), 16)
        for what, asked, got, passed in checks:
            if (what, asked) == ("turn deg/s, 1 s in", 10):     # still settling then: 9.0, on the 10% line
                self.assertAlmostEqual(got, 10, delta=1.5, msg=f"{what}: asked {asked}, got {got:.2f}")
            else:
                self.assertTrue(passed, f"{what}: asked {asked}, got {got:.2f}")


if __name__ == "__main__":
    unittest.main()
