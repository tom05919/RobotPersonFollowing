#!/usr/bin/env python3
"""Search the firmware's four balance gains in the sim for the robot with the
battery pack fitted, and say whether any change is worth making.

    python3 sim/tune_gains.py                        pack under the case (about 6 minutes)
    python3 sim/tune_gains.py --spot "back face, low"
    python3 sim/tune_gains.py --seed 1               another draw of the random candidates

It changes nothing: balance_sim.py's defaults and the firmware stay as they
are. What it prints is in docs/2026-12-12-battery-pack-placement-and-gains.md.

The search. Balance_Kp, Balance_Kd, Velocity_Kp and Velocity_Ki, each within
+/-40% of today's value. Mid_Angle is not searched: it is the tilt reading the
robot stands at, per layout. Candidates are N_RANDOM seeded random draws, then
a pattern search (one gain a step up or down, halving the step when nothing is
better) from the best of them.

The cost of a gain set is the mean of balance_metrics.cost() over the search
cases (Jetson at 150 and 180 mm, full and low battery, LD19 on), plus
raise_penalty(): raising Balance_Kp or Balance_Kd is what made the real robot
shake before (docs/2026-12-01-balance-sim-to-real.md), so it must earn it.
balance_metrics.cost()'s terms: falls, swing and settle (shove recovery from
its stance), shove_limit, step_error (speed steps), brake_lean and brake_dist,
rock_speed and rock_travel (after a stop), integral (speed-loop headroom),
at_limit (time at the PWM limit), shake (gyro above 3 Hz).

The check. The best few are scored again with fresh noise seeds on the whole
grid (LD19 off too), then on harsher models of the hardware (HARSH), which the
plain sim leaves out and where a setting the sim liked has shaken the robot.

The rule (decide()). New gains are recommended only if
  1. in every grid case they beat today's gains by more than the seed-to-seed
     spread and by more than what the guessed numbers (Jetson height, LD19)
     move today's cost at that battery level, and
  2. on every harsh model they fall no more often, cost no more than today's
     gains plus their seed-to-seed spread, and shake no more than today's plus
     that spread or SHAKE_TOLERANCE, whichever is larger.
Otherwise: keep the gains, trim Mid_Angle only.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_metrics as bm          # noqa: E402
import check_battery_spots as spots   # noqa: E402

SEARCH_SPAN = 0.40                    # each gain within +/- this of today's
GAIN_STEPS = (500, 5, 500, 1)         # candidates are rounded to these (Kp, Kd, speed Kp, speed Ki)
N_RANDOM = 96                         # random candidates before the pattern search
PATTERN_STEP = 0.10                   # first pattern step, as a share of today's value
PATTERN_ROUNDS = 12
RAISE_SCALE = 0.20                    # raising Balance_Kp or Kd by this share costs 1.0
SEARCH_SEED = 0                       # gyro-noise seed while searching
FINAL_SEEDS = (1, 2, 3)               # fresh ones for the comparison
TOP = 5                               # candidates taken to the comparison
SHAKE_TOLERANCE = 0.5                 # deg/s above 3 Hz: a tenth of what the real robot shows when calm (2-5)
HEIGHTS, TORQUES = spots.HEIGHTS, spots.TORQUES

# Harsher hardware (balance_sim.build_model()), from sim/fit_drivetrain.py's
# grid. None is measured. The first is about its fit to the 18.5 Hz shake of
# 2026-12-01 (1 deg of gearbox play, soft gears, 2 ms motor lag); the fourth
# adds that fit's rocking case (later ruled out on the robot, kept as a hard
# case); the third is the grid's worst corner. latency_steps 4 applies the PWM
# 4 ms into the 5 ms tick instead of 2.
HARSH = {
    "play 1 deg, soft gears, 2 ms lag": dict(backlash_deg=1, gear_stiffness=4, motor_lag_ms=2),
    "play 3 deg, soft gears, 5 ms lag": dict(backlash_deg=3, gear_stiffness=4, motor_lag_ms=5),
    "play 4 deg, softer gears, 8 ms lag": dict(backlash_deg=4, gear_stiffness=2, motor_lag_ms=8),
    "play 1 deg + case rocking at 6 Hz": dict(backlash_deg=1, gear_stiffness=4, motor_lag_ms=2,
                                              mount_hz=6, mount_zeta=0.05),
    "play 1 deg + 2 ms more loop delay": dict(backlash_deg=1, gear_stiffness=4, motor_lag_ms=2, latency_steps=4),
}


# ---- Candidates -----------------------------------------------------------------

def snap(gains, current):
    """Round to GAIN_STEPS and keep within SEARCH_SPAN of current."""
    out = []
    for value, now, step in zip(gains, current, GAIN_STEPS):
        low, high = np.ceil(now * (1 - SEARCH_SPAN) / step) * step, np.floor(now * (1 + SEARCH_SPAN) / step) * step
        out.append(type(now)(min(max(round(value / step) * step, low), high)))
    return tuple(out)


def random_candidates(current, seed, n):
    rng = np.random.default_rng(seed)
    draws = rng.uniform(1 - SEARCH_SPAN, 1 + SEARCH_SPAN, size=(n, len(current)))
    return [snap(row * current, current) for row in draws]


def raise_penalty(gains, current):
    """Cost for raising Balance_Kp or Balance_Kd above today's: 1.0 per
    RAISE_SCALE of either. Lowering them is free."""
    return float(sum(max(0.0, new / now - 1) for new, now in zip(gains[:2], current[:2])) / RAISE_SCALE)


def search(score, current, seed=0, n_random=N_RANDOM, rounds=PATTERN_ROUNDS):
    """score(list of gain sets) -> list of costs (lower is better). Returns
    {gains: cost} for everything tried, today's gains included. The same seed
    and score give the same result."""
    tried = {}

    def run(candidates):
        new = list(dict.fromkeys(g for g in candidates if g not in tried))
        tried.update(zip(new, score(new)))

    run([tuple(current)] + random_candidates(current, seed, n_random))
    steps = [PATTERN_STEP * value for value in current]
    for _ in range(rounds):
        best = min(tried, key=tried.get)
        before = tried[best]
        around = [snap(best[:i] + (best[i] + sign * steps[i],) + best[i + 1:], current)
                  for i in range(len(best)) for sign in (1, -1)]
        run(around)
        if min(tried.values()) >= before:                 # nothing better: look closer
            steps = [step / 2 for step in steps]
            if all(step < quantum for step, quantum in zip(steps, GAIN_STEPS)):
                break
    return tried


# ---- Scoring on the robot with the pack -------------------------------------------

class Scorer:
    """Runs the tests for gain sets on one spot's robot, in a process pool."""

    def __init__(self, pool, spot):
        self.pool, self.spot = pool, spot
        self.current = bm.current_gains()
        layouts = [(spot, z, lidar) for z in HEIGHTS for lidar in (True, False)]
        self.trims = dict(zip(layouts, pool.map(spots.trim, layouts)))       # (Mid_Angle, lean)

    def cases(self, gains, lidars=(True,), seeds=(SEARCH_SEED,), model=None, limits=True):
        """One Case per Jetson height, battery level, LD19 choice and seed."""
        model = dict(model or {})
        latency = model.pop("latency_steps", None)
        return [spots.Case(self.spot, z, lidar, torque, seed, self.trims[self.spot, z, lidar][0],
                           tuple(gains), tuple(sorted(model.items())) or None, latency, limits)
                for lidar in lidars for z in HEIGHTS for torque in TORQUES for seed in seeds]

    def measure(self, cases):
        return dict(zip(cases, self.pool.map(spots.measure_case, cases)))

    def search_costs(self, gain_sets):
        """The search's cost of each gain set."""
        per_set = [self.cases(gains) for gains in gain_sets]
        results = self.measure([case for cases in per_set for case in cases])
        return [float(np.mean([bm.cost(results[case]) for case in cases])) + raise_penalty(gains, self.current)
                for gains, cases in zip(gain_sets, per_set)]


def by_case(results):
    """{(jetson_z, lidar, torque): [measure() per seed]} from {Case: measure()}."""
    out = {}
    for case, m in results.items():
        out.setdefault((case.jetson_z, case.lidar, case.torque), []).append(m)
    return out


def harsh_summary(results):
    """Per seed, over the cases of one harsh model: mean cost, mean shake
    (deg/s; a fall counts as no reading), and the number of tests fallen in."""
    seeds = sorted({case.seed for case in results})
    rows = {seed: [m for case, m in results.items() if case.seed == seed] for seed in seeds}
    return dict(cost=[float(np.mean([bm.cost(m) for m in rows[seed]])) for seed in seeds],
                shake=[float(np.mean([m["shake_dps"] for m in rows[seed] if "shake_dps" in m] or [np.nan]))
                       for seed in seeds],
                falls=sum(len(m["fell"]) for ms in rows.values() for m in ms))


# ---- The rule ---------------------------------------------------------------------

def decide(current, found, harsh_current, harsh_found):
    """Apply the rule in this file's docstring.
    current, found: {(jetson_z, lidar, torque): [cost per seed]} for today's
    gains and the candidate. harsh_*: {model: harsh_summary()}.
    Returns dict(ok, rows, grid, harsh):
      rows   [(case, today's mean, candidate's mean, gain, needed)] per grid case
      grid   why part 1 of the rule fails ("" if it holds)
      harsh  {model: [why part 2 fails there]}, only the models that fail"""
    means = {case: float(np.mean(costs)) for case, costs in current.items()}
    guess_spread = {torque: float(np.ptp([mean for case, mean in means.items() if case[2] == torque]))
                    for torque in {case[2] for case in means}}
    rows = []
    for case in current:
        gain = means[case] - float(np.mean(found[case]))
        needed = max(float(np.ptp(current[case])), float(np.ptp(found[case])), guess_spread[case[2]])
        rows.append((case, means[case], float(np.mean(found[case])), gain, needed))
    short = [row for row in rows if row[3] <= row[4]]
    grid = ""
    if short:
        worst = min(short, key=lambda row: row[3] - row[4])
        grid = (f"{len(short)} of {len(rows)} grid cases do not beat today's gains by more than the "
                f"spread (worst: gain {worst[3]:+.2f}, needed more than {worst[4]:.2f})")
    harsh = {}
    for model, now in harsh_current.items():
        new, why = harsh_found[model], []
        if new["falls"] > now["falls"]:
            why.append(f"falls in {new['falls']} tests, today's gains in {now['falls']}")
        if np.mean(new["cost"]) > np.mean(now["cost"]) + np.ptp(now["cost"]):
            why.append(f"cost {np.mean(new['cost']):.2f}, today's {np.mean(now['cost']):.2f} "
                       f"(seed spread {np.ptp(now['cost']):.2f})")
        if np.nanmean(new["shake"]) > np.nanmean(now["shake"]) + max(np.ptp(now["shake"]), SHAKE_TOLERANCE):
            why.append(f"shake {np.nanmean(new['shake']):.2f} deg/s, today's {np.nanmean(now['shake']):.2f}")
        if why:
            harsh[model] = why
    return dict(ok=not grid and not harsh, rows=rows, grid=grid, harsh=harsh)


# ---- Turn and speed steps with the pack on ----------------------------------------

def step_checks(make):
    """sim/test_velocity.py's step checks on the robot make() builds, under the
    firmware settings in force: turn-rate and speed steps within 10%, heading
    held within 5 deg. Each turn step is also read 2.5 s in (a small step is
    slow to settle: the wheels stick near zero PWM). Returns [(what, asked,
    got, passed)]."""
    import test_velocity as tv

    def standing():
        robot = make()
        robot.reset()
        for _ in range(2 * tv.TICKS_PER_S):
            robot.tick()
        return robot

    out = []
    for target in (10, 30, 60, 120, -60):                    # test_turn_rate_steps
        rows = tv.drive(standing(), 0, target, 3.0)
        for what, begin in (("turn deg/s, 1 s in", 1.0), ("turn deg/s, 2.5 s in", 2.5)):
            rate = tv.mean(rows, 1, begin, begin + 0.5)
            out.append((what, target, rate, abs(rate - target) < 0.10 * abs(target) and rows[-1][4] < 30))
    for target in (100, 200, 300, 500, -300):                # test_speed_steps
        rows = tv.drive(standing(), target, 0, 2.5)
        speed = tv.mean(rows, 2, 2.0, 2.5) * 1000
        out.append(("speed mm/s, 2 s in", target, speed, abs(speed - target) < 0.10 * abs(target) and rows[-1][4] < 30))
    robot = standing()                                       # test_holds_heading
    start = robot.heading_deg()
    rows = tv.drive(robot, 300, 0, 5.0)
    drift = (rows[-1][3] - start + 180) % 360 - 180
    out.append(("heading drift deg in 5 s at 0.3 m/s", 0, drift, abs(drift) < 5))
    return out


def step_case(case):
    with bm.firmware(**spots.settings(case)):
        return step_checks(spots.maker(case))


# ---- The report -------------------------------------------------------------------

def name(gains):
    return "Kp {} Kd {} speed Kp {} Ki {}".format(*gains)


def spread(values, fmt="{:.2f}"):
    return f"{fmt.format(np.mean(values))} ({fmt.format(np.min(values))} to {fmt.format(np.max(values))})"


def print_metrics(title, results):
    print(f"\n-- {title}")
    for (z, lidar, torque), rows in by_case(results).items():
        fell = sum(len(m["fell"]) for m in rows)
        text = [f"{head} {spots.span([m[key] * scale for m in rows if key in m], fmt)}"
                for head, key, fmt, scale in spots.COLUMNS if any(key in m for m in rows)]
        print(f"  Jetson {z * 1000:.0f} mm, {'LD19' if lidar else 'no LD19'}, {'full' if torque == 1 else 'low '}: "
              + ", ".join(text) + f" | cost {spread([bm.cost(m) for m in rows])}"
              + (f" | FELL in {fell} tests" if fell else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spot", default=spots.UNDER, choices=[s for s in spots.SPOTS])
    parser.add_argument("--seed", type=int, default=0, help="seed of the random candidates")
    parser.add_argument("--random", type=int, default=N_RANDOM, help="number of random candidates")
    parser.add_argument("--rounds", type=int, default=PATTERN_ROUNDS, help="pattern-search rounds")
    args = parser.parse_args()
    with Pool() as pool:
        scorer = Scorer(pool, args.spot)
        current = scorer.current
        kg = bm.total_mass(spots.build(args.spot, HEIGHTS[0], True, 1.0))
        print(f"Spot: {args.spot}. Robot {kg * 1000:.0f} g with the LD19. Today's gains: {name(current)}.")
        for (_, z, lidar), (mid, lean) in scorer.trims.items():
            print(f"  Jetson {z * 1000:.0f} mm, {'LD19' if lidar else 'no LD19'}: stands at {lean:+.1f} deg, Mid_Angle {mid:+d}")

        tried = search(scorer.search_costs, current, args.seed, args.random, args.rounds)
        ranked = sorted(tried, key=tried.get)
        print(f"\n== Search: {len(tried)} gain sets, seed {args.seed}. Search cost (with the penalty for raising "
              f"Balance_Kp/Kd): today's {tried[current]:.2f}, rank {ranked.index(current) + 1}. Best:")
        for gains in ranked[:TOP]:
            print(f"  {tried[gains]:6.2f}  {name(gains)}  (raise penalty {raise_penalty(gains, current):.2f})")
        candidates = [gains for gains in ranked if gains != current][:TOP]

        # Fresh seeds, the whole grid, then the harsh models.
        grid = {gains: scorer.measure(scorer.cases(gains, (True, False), FINAL_SEEDS)) for gains in [current] + candidates}
        harsh = {gains: {model: harsh_summary(scorer.measure(scorer.cases(gains, (True,), FINAL_SEEDS, settings)))
                         for model, settings in HARSH.items()} for gains in [current] + candidates}

        def costs(gains):
            return {case: [bm.cost(m) + raise_penalty(gains, current) for m in rows]
                    for case, rows in by_case(grid[gains]).items()}

        verdicts = {gains: decide(costs(current), costs(gains), harsh[current], harsh[gains]) for gains in candidates}
        mean_cost = {gains: float(np.mean([c for cs in costs(gains).values() for c in cs])) for gains in grid}
        print(f"\n== Comparison on fresh seeds {FINAL_SEEDS}, grid of {len(costs(current))} cases. "
              "Mean cost (with the raise penalty), cases won by more than the spread, harsh models failed")
        print(f"  {mean_cost[current]:6.2f}  today's: {name(current)}")
        for gains in candidates:
            verdict = verdicts[gains]
            print(f"  {mean_cost[gains]:6.2f}  {name(gains)}: clears the spread in "
                  f"{sum(row[3] > row[4] for row in verdict['rows'])} of {len(verdict['rows'])} cases; "
                  f"harsh models failed: {len(verdict['harsh'])} of {len(HARSH)}")
        best = min(candidates, key=lambda gains: (not verdicts[gains]["ok"], mean_cost[gains]))
        verdict = verdicts[best]

        print(f"\n== Today's gains against the best found ({name(best)})")
        print_metrics(f"today's: {name(current)}", grid[current])
        print_metrics(f"best found: {name(best)}", grid[best])
        print("\n-- Cost per grid case, mean of the seeds: today's, best found, gain (+ = best found is better), "
              "the spread it must beat")
        for (z, lidar, torque), now, new, gain, needed in verdict["rows"]:
            print(f"  Jetson {z * 1000:.0f} mm, {'LD19' if lidar else 'no LD19'}, {'full' if torque == 1 else 'low '}: "
                  f"{now:6.2f} {new:6.2f}  gain {gain:+.2f}  needs > {needed:.2f}  {'yes' if gain > needed else 'NO'}")
        print("\n-- Harsh models (LD19 on, both heights, both battery levels): cost and shake as mean "
              "(lowest to highest seed), tests fallen in")
        for model in HARSH:
            for label, gains in (("today's", current), ("best found", best)):
                h = harsh[gains][model]
                print(f"  {model:36s} {label:10s} cost {spread(h['cost'])}, shake {spread(h['shake'])} deg/s, "
                      f"fell in {h['falls']}")

        print("\n== Turn and speed steps with the pack on (sim/test_velocity.py's checks; LD19 on, full battery)")
        step_cases = [spots.Case(args.spot, z, True, 1.0, 0, scorer.trims[args.spot, z, True][0], gains)
                      for gains in (current, best) for z in HEIGHTS]
        for case, checks in zip(step_cases, pool.map(step_case, step_cases)):
            failed = [f"{what}: asked {asked}, got {got:.1f}" for what, asked, got, passed in checks if not passed]
            print(f"  {name(case.gains)}, Jetson {case.jetson_z * 1000:.0f} mm: "
                  + (f"FAILED {'; '.join(failed)}" if failed else "all pass"))
            for what in dict.fromkeys(check[0] for check in checks):
                print(f"      {what}: " + ", ".join(f"{asked} -> {got:.1f}" for w, asked, got, _ in checks if w == what))

        print("\n== Verdict")
        if verdict["ok"]:
            print(f"  The rule is met. Candidate for a robot test: {name(best)}.")
        else:
            print("  Keep today's gains; trim Mid_Angle only. The best found does not meet the rule:")
            for reason in [verdict["grid"]] + [f"{model}: {'; '.join(why)}" for model, why in verdict["harsh"].items()]:
                if reason:
                    print(f"    - {reason}")


if __name__ == "__main__":
    main()
