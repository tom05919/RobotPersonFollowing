#!/usr/bin/env python3
"""Compare places for the Jetson's battery pack on the robot, in the balance
sim, with the firmware's current gains.

    python3 sim/check_battery_spots.py             the tables (about a minute)
    python3 sim/check_battery_spots.py --follow    also the follow scenarios per spot
    python3 sim/check_battery_spots.py --lifts     under the case only: thinner and thicker holders
    mjpython sim/check_battery_spots.py --view "top plate, under case"
                                          live viewer of one layout (or "back face, low")

The pack is the NYI BP016 (3 x 18650, 158.8 g). It is added mass: the robot's
own pack stays lumped in the chassis. For each spot, Jetson payload height (150
and 180 mm, both guesses), with or without the LD19, at full and low battery
(motor torque x0.84) and three gyro-noise seeds, the tests in
sim/balance_metrics.py: shoves, the biggest shove it recovers from, Jetson $V
speed steps, braking, rocking after a stop. Mid_Angle (the firmware's balance
angle) is first set to the angle the robot stands at in the sim, as it should
be on the robot (docs/2026-12-12-battery-pack-placement-and-gains.md).

The sim can't show fast shakes (AGENTS.md), so this only ranks the spots; the
robot test decides.
"""
import sys
from collections import namedtuple
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as bs        # noqa: E402
import balance_metrics as bm    # noqa: E402

# ---- The parts ----------------------------------------------------------------
# The pack, from the seller's listing: MEASURE (weigh it, and check its thickness).
BATTERY_KG = 0.1588
PACK_LONG, PACK_SHORT, PACK_THICK = 0.0691, 0.0579, 0.018      # m
FLAT = (PACK_LONG, PACK_SHORT, PACK_THICK)       # lying flat, long side front to back
ON_EDGE = (PACK_THICK, PACK_LONG, PACK_SHORT)    # against a face: long side across, 57.9 mm tall
JETSON = (0.379, (.103, .0905, .05))             # kg (measured 2026-12-01), box size m
LIDAR = (0.055, (0.0, 0.035), (.054, .046, .035))     # LD19 + bracket: mass, (ahead of, above) the Jetson's CoM, size.
                                                       # Over the Jetson's fan vent (Tom); the W10 notes had it 65 mm ahead

# ---- The chassis, from sim/meshes/body.stl (Yahboom's ROS version) --------------
# Read off the mesh (m, x forward, z above the axle):
#   top plate      x +/-40, y +/-46 mm (80 x 92 mm), 3 mm thick. The mesh has its
#                  top face at 105 mm; PLATE_TOP keeps the 108 mm the earlier
#                  study used (3 mm moves the robot's centre of mass 0.3 mm). MEASURE
#   back face      the rear panel, x = -43 mm, at z 42-54 mm; the plates end at -40
#   front face     x = +41 mm at z 48-54 mm; the ultrasonic bracket sticks out to
#                  +59 mm at z 19-28 mm
# Inside, the mesh has two gaps a pack could look at, and neither takes this one:
#   z 38.5-57.3 mm, between two plates: 18.8 mm high, clear about 54 x 72 mm
#                  between the walls. The pack is 57.9 mm on its short side.
#   z 84.8-102.2 mm, under the top plate: 17.4 mm high. The pack is 18.0 mm.
# The first gap has the size of a 3 x 18650 pack, and the mesh draws no battery,
# so it is probably where the robot's own pack sits. The mesh can't say.
PLATE_TOP = 0.108
BACK_FACE, FRONT_FACE = -0.043, 0.041
FACE_BOTTOM = -0.004            # a pack on a face hangs to 4 mm below the axle, as in the
                                # 2026-12-09 study. It then touches the floor at about 29 deg of tilt
CASE = (0.096, 0.1185, 0.051)   # Jetson tray + lid outside, x forward (cad/enclosure.py)

# ---- The holder under the case (cad/battery_riser.py) ----------------------------
# A frame on the top plate that carries the Jetson tray over the pack. Three
# numbers the rest follows from:
HOLDER_KG = 0.037               # ESTIMATE: 26.4 g printed at 20% infill, 48.0 g solid (the CAD). Weigh it
HOLDER_LIFT = 0.0195            # m the case is lifted: RISER_H there, the 18.0 mm pack + 1.5 mm of foam.
                                # Foam tape under the holder adds its thickness
PACK_ABOVE_PLATE = 0.0          # m from the plate to the pack's underside: no floor, it rests on the plate
HOLDER_X = 0.00136              # m ahead of the case centre: its bounding box, gate included, is
HOLDER_FOOTPRINT = (0.0934, 0.1425)                      # x -45.35..48.08, y +/-71.25 mm (the CAD)
HOLDER_STL = Path(__file__).resolve().parent.parent / "cad" / "out" / "battery_riser_robot.stl"

# Where the pack goes. "Low" on a face means FACE_BOTTOM; only the pack's top
# 12 mm reaches the rear panel, so it would need a bracket or straps round the
# plates. The front is ruled out (ultrasonic sensor, camera) and kept to compare.
SPOTS = {
    "no battery": None,
    "back face, low": BACK_FACE - PACK_THICK / 2,     # pack centre x: -52 mm
    "front face, low": FRONT_FACE + PACK_THICK / 2,   # +50 mm
    "top plate, under case": "under",                 # flat in the holder, on the plate
    "on the lid": "lid",                              # flat on the Jetson case's lid
}
UNDER = "top plate, under case"


def layout(spot, jetson_z, lidar, lift=None):
    """The masses added to the bare robot: {part: (kg, centre (x, y, z) m in
    the chassis frame, box size m)}. jetson_z: the Jetson payload's centre of
    mass above the axle with the case on the plate (a guess: 0.15 or 0.18).
    The pack's place comes from the chassis, never from that guess.
    lift: another holder height to try under the case (default HOLDER_LIFT)."""
    place = SPOTS[spot]
    lift = HOLDER_LIFT if lift is None else lift
    jz = jetson_z + (lift if place == "under" else 0.0)          # the holder lifts the case
    parts = {"jetson": (JETSON[0], (0, 0, jz), JETSON[1])}
    if lidar:      # on the lid, the LD19 sits on the pack: it must see over it
        lz = jz + LIDAR[1][1] + (PACK_THICK if place == "lid" else 0.0)
        parts["lidar"] = (LIDAR[0], (LIDAR[1][0], 0, lz), LIDAR[2])
    if place == "under":
        parts["battery"] = (BATTERY_KG, (0, 0, PLATE_TOP + PACK_ABOVE_PLATE + PACK_THICK / 2), FLAT)
        parts["holder"] = (HOLDER_KG, (HOLDER_X, 0, PLATE_TOP + lift / 2), HOLDER_FOOTPRINT + (lift,))
    elif place == "lid":
        parts["battery"] = (BATTERY_KG, (0, 0, PLATE_TOP + CASE[2] + PACK_THICK / 2), FLAT)
    elif place is not None:
        parts["battery"] = (BATTERY_KG, (place, 0, FACE_BOTTOM + PACK_SHORT / 2), ON_EDGE)
    return parts


def build(spot, jetson_z, lidar, torque, drivetrain=None, lift=None):
    """The robot with the layout bolted on. torque scales the motors (0.84 = a
    low battery). drivetrain: balance_sim.build_model()'s harsher hardware; with
    mount_hz the Jetson (and LD19) rock on the mount, the pack and holder don't."""
    parts = layout(spot, jetson_z, lidar, lift)
    payload = None
    if drivetrain and drivetrain.get("mount_hz"):
        top = [parts.pop(name) for name in ("jetson", "lidar") if name in parts]
        kg = sum(part[0] for part in top)
        payload = (kg * 1000, sum(part[0] * part[1][2] for part in top) / kg * 1000)
    robot = bs.Robot(payload, drivetrain)
    for kg, centre, size in parts.values():
        bs.add_box(robot.model, kg, centre, size)
    robot.model.actuator_gainprm[:, 0] *= torque
    return robot


# ---- One case -------------------------------------------------------------------
# What a worker process needs to run bm.measure() on one robot. gains: None =
# balance_sim's. drivetrain: build()'s, as a tuple of (name, value) pairs so a
# Case can be a dict key. latency_steps: None = balance_sim's CONTROL_LATENCY_STEPS.
Case = namedtuple("Case", "spot jetson_z lidar torque seed mid_angle gains drivetrain latency_steps limits lift",
                  defaults=(0, 0, None, None, None, True, None))


def settings(case):
    """bm.firmware()'s arguments for a case."""
    extra = {} if case.latency_steps is None else {"CONTROL_LATENCY_STEPS": case.latency_steps}
    return dict(gains=case.gains, mid_angle=case.mid_angle, **extra)


def maker(case):
    drivetrain = dict(case.drivetrain) if case.drivetrain else None
    return lambda: build(case.spot, case.jetson_z, case.lidar, case.torque, drivetrain, case.lift)


def trim(args):
    """(spot, jetson_z, lidar[, lift]) -> (Mid_Angle, true lean deg): stand at a
    full battery with Mid_Angle 0 and the current gains, as the robot procedure
    does. Mid_Angle is an int in the firmware (degrees)."""
    spot, jetson_z, lidar, *lift = args
    with bm.firmware(mid_angle=0):
        stood = bm.stand(lambda: build(spot, jetson_z, lidar, 1.0, None, *lift))
    return round(stood["reading"]), stood["lean"]


def measure_case(case):
    with bm.firmware(**settings(case)):
        return bm.measure(maker(case), case.seed, case.limits)


def follow_case(args):
    """(spot, jetson_z) -> sim/check_follow.py's scenarios that fail on that
    robot, each with why (LD19 on, full battery, Mid_Angle trimmed). The camera
    stays where check_follow has it."""
    import check_follow
    from sim_link import SimLink
    spot, jetson_z = args
    bare = check_follow.SimLink
    check_follow.SimLink = lambda: SimLink(build(spot, jetson_z, True, 1.0))
    try:
        with bm.firmware(mid_angle=trim((spot, jetson_z, True))[0]):
            failed = [(s.name, check_follow.failures(s, check_follow.run(s))) for s in check_follow.SCENARIOS]
            return [f"{name} ({'; '.join(bad)})" for name, bad in failed if bad]
    finally:
        check_follow.SimLink = bare


# ---- The tables -----------------------------------------------------------------
HEIGHTS, SEEDS, TORQUES = (0.15, 0.18), (0, 1, 2), (1.0, 0.84)
LIFTS = (HOLDER_LIFT, 0.0212, 0.0242)   # --lifts: this holder, one with a 2 mm floor + foam, the 2026-12-09 riser
COLUMNS = (     # heading, measure() key, format, scale
    ("swing deg", "swing", "{:.0f}", 1), ("settle s", "settle", "{:.1f}", 1), ("biggest shove m/s", "limit", "{:.2f}", 1),
    ("step err %", "step_error", "{:.1f}", 1), ("brake deg", "brake_lean", "{:.1f}", 1),
    ("brake cm", "brake_dist", "{:.0f}", 100), ("rock mm/s", "rock_speed", "{:.0f}", 1),
    ("rock cm", "rock_travel", "{:.1f}", 1), ("integral %", "integral", "{:.0f}", 1),
    ("at limit %", "at_limit", "{:.1f}", 1), ("shake deg/s", "shake_dps", "{:.1f}", 1))


def span(values, fmt="{:.1f}"):
    low, high = fmt.format(min(values)), fmt.format(max(values))
    return low if low == high else f"{low}-{high}"


def study(pool, spots=tuple(SPOTS), lifts=(None,)):
    """Every case of the grid: {(spot, jetson_z, lidar, lift): (Mid_Angle,
    lean)} and {Case: measure()}."""
    layouts = [(s, z, lidar, lift) for s in spots for lift in lifts for z in HEIGHTS for lidar in (True, False)]
    trims = dict(zip(layouts, pool.map(trim, layouts)))
    cases = [Case(s, z, lidar, torque, seed, trims[s, z, lidar, lift][0], lift=lift)
             for s, z, lidar, lift in layouts for torque in TORQUES for seed in SEEDS]
    return trims, dict(zip(cases, pool.map(measure_case, cases)))


def print_ranges(trims, results, side, names):
    """A block per name: the range of each number over the cases side() gives
    that name (side: Case or trims key -> name)."""
    for name in names:
        mine = [v for k, v in trims.items() if side(Case(*k[:3], torque=1.0, lift=k[3])) == name]
        first = next(case for case in results if side(case) == name)
        kg = bm.total_mass(build(first.spot, HEIGHTS[0], True, 1.0, lift=first.lift))
        print(f"\n== {name}: {kg * 1000:.0f} g with the LD19. Stands at "
              f"{span([lean for _, lean in mine])} deg (true tilt), "
              f"Mid_Angle {span([mid for mid, _ in mine], '{:+d}')}")
        for torque in TORQUES:
            rows = [m for case, m in results.items() if side(case) == name and case.torque == torque]
            fell = sum(bool(m["fell"]) for m in rows)
            text = [f"{head} {span([m[key] * scale for m in rows if key in m], fmt)}"
                    for head, key, fmt, scale in COLUMNS]
            print(f"  {'full' if torque == 1 else 'low '} battery: " + ", ".join(text)
                  + f" | cost {span([bm.cost(m) for m in rows])}" + (f" | FELL in {fell} of {len(rows)}" if fell else ""))


def print_verdict(results, side, reference):
    """The cost of each name side() gives, then each one against the reference
    case by case: the same Jetson height, LD19, battery and seed on both sides."""
    def mean_cost(name, **want):
        return np.mean([bm.cost(m) for case, m in results.items()
                        if side(case) == name and all(getattr(case, k) == v for k, v in want.items())])

    names = sorted({side(case) for case in results}, key=mean_cost)
    print("\n== Cost (sim/balance_metrics.py, lower is better), mean of all cases")
    for name in names:
        print(f"  {mean_cost(name):6.2f}  {name}")
    heights = [abs(mean_cost(n, jetson_z=HEIGHTS[0], lidar=lidar, torque=t) - mean_cost(n, jetson_z=HEIGHTS[1], lidar=lidar, torque=t))
               for n in names for lidar in (True, False) for t in TORQUES]
    lidars = [abs(mean_cost(n, jetson_z=z, lidar=True, torque=t) - mean_cost(n, jetson_z=z, lidar=False, torque=t))
              for n in names for z in HEIGHTS for t in TORQUES]
    seeds = [np.ptp([mean_cost(n, jetson_z=z, lidar=lidar, torque=t, seed=seed) for seed in SEEDS])
             for n in names for z in HEIGHTS for lidar in (True, False) for t in TORQUES]
    print(f"  What moves one row's cost: Jetson at 150 or 180 mm {np.mean(heights):.2f} "
          f"(up to {np.max(heights):.2f}), LD19 on or off {np.mean(lidars):.2f} (up to {np.max(lidars):.2f}), "
          f"seed to seed {np.mean(seeds):.2f} (up to {np.max(seeds):.2f})")
    print(f"\n== Each one minus \"{reference}\", same case on both sides (+ = worse than it); mean (lowest to highest)")
    twin = {case[1:5]: case for case in results if side(case) == reference}     # by height, LD19, battery, seed
    for name in names:
        if name == reference:
            continue
        pairs = [(case, twin[case[1:5]]) for case in results if side(case) == name]
        gaps = np.array([bm.cost(results[a]) - bm.cost(results[b]) for a, b in pairs])
        text = [f"cost {gaps.mean():+.2f} ({gaps.min():+.2f} to {gaps.max():+.2f}), worse in {np.sum(gaps > 0)} of {len(gaps)} cases"]
        for head, key, _fmt, scale in COLUMNS:
            d = [(results[a][key] - results[b][key]) * scale for a, b in pairs if key in results[a] and key in results[b]]
            text.append(f"{head} {np.mean(d):+.2f} ({min(d):+.2f} to {max(d):+.2f})")
        print(f"  {name}:\n    " + "\n    ".join(text))


def main():
    with Pool() as pool:
        if "--lifts" in sys.argv:       # how much a thinner holder buys
            def side(case):
                return f"under the case, lifted {(case.lift or HOLDER_LIFT) * 1000:.1f} mm"
            trims, results = study(pool, (UNDER,), LIFTS)
            names = list(dict.fromkeys(side(case) for case in results))
            print_ranges(trims, results, side, names)
            print_verdict(results, side, names[0])
            return
        trims, results = study(pool)
        print_ranges(trims, results, lambda case: case.spot, SPOTS)
        print_verdict(results, lambda case: case.spot, UNDER)
        if "--follow" in sys.argv:
            runs = [(spot, z) for spot in SPOTS for z in HEIGHTS]
            print("\n== Follow scenarios failed, of 13 (sim/check_follow.py, LD19 on, full battery)")
            for (spot, z), failed in zip(runs, pool.map(follow_case, runs)):
                print(f"  {spot}, Jetson {z * 1000:.0f} mm: {', '.join(failed) or 'none'}")


# ---- Viewer -------------------------------------------------------------------
# A layout to look at, stacked on the chassis mesh's top plate. The mesh is
# Yahboom's ROS version: the grey puck above its plate is that version's LiDAR,
# which this robot doesn't have. Under the case, the holder is drawn from
# cad/out/battery_riser_robot.stl (run cad/battery_riser.py first), or as a
# plain box without it. The back face's straps are placeholders.

PACK = (0.1, 0.1, 0.12, 1)
GREEN, LD19_RGBA, ORANGE = (.2, .6, .3, 1), (.15, .15, .15, 1), (1, .55, .1, .45)


def view_layout(spot):
    """[(kg, centre, size, rgba)], mass 0 = drawn only, for the viewer."""
    lift = HOLDER_LIFT if spot == UNDER else 0.0
    case_z = PLATE_TOP + lift + CASE[2] / 2
    lid = PLATE_TOP + lift + CASE[2]
    parts = [
        (JETSON[0], (0, 0, case_z + 0.008), CASE, GREEN),                 # mass a little high: the mast
        (LIDAR[0], (0, 0, lid + 0.0175), (0.0386, 0.0386, 0.035), LD19_RGBA),   # LD19 over the vent
        (0, (0.04, 0, lid + 0.0635), (0.02, 0.018, 0.127), GREEN),        # camera mast, lens 127 mm up
        (0, (0.045, 0, lid + 0.127), (0.02, 0.046, 0.046), LD19_RGBA),    # camera
    ]
    placed = layout(spot, 0.15, False)
    if spot == UNDER:
        parts += [placed["battery"] + (PACK,),
                  placed["holder"] + (None if HOLDER_STL.exists() else ORANGE,)]     # drawn from its STL
    elif spot == "back face, low":
        kg, (x, y, z), size = placed["battery"]
        parts += [
            (kg, (x, y, z), size, PACK),
            (0, (BACK_FACE - 0.001, 0, 0.043), (0.002, 0.08, 0.03), ORANGE),              # back plate (placeholder)
            (0, (x, 0, z + PACK_SHORT / 2 + 0.002), (0.022, 0.073, 0.004), ORANGE),      # straps (placeholder)
            (0, (x, 0, z - PACK_SHORT / 2 - 0.002), (0.022, 0.073, 0.004), ORANGE),
        ]
    return parts


def view(spot):
    """The live viewer with this layout (mjpython on macOS). Mid_Angle is set to
    the angle the robot stands at, as on the robot."""
    import asyncio
    parts = view_layout(spot)

    def make():
        robot = bs.Robot()
        if spot == UNDER and HOLDER_STL.exists():       # draw the printed part (mm, origin on the plate)
            import mujoco
            xml = (bs.MODEL.read_text()
                   .replace('meshdir="meshes"', f'meshdir="{bs.MODEL.parent / "meshes"}"')
                   .replace("</asset>", f'<mesh name="holder" file="{HOLDER_STL}" scale=".001 .001 .001"/></asset>')
                   .replace('<geom class="visual" mesh="body"',
                            f'<geom class="visual" mesh="holder" pos="0 0 {PLATE_TOP}" rgba="1 .55 .1 1"/>'
                            '<geom class="visual" mesh="body"'))
            robot.model = mujoco.MjModel.from_xml_string(xml)
            robot.data = mujoco.MjData(robot.model)
        for kg, centre, size, _ in parts:
            if kg:
                bs.add_box(robot.model, kg, centre, size)
        return robot

    with bm.firmware(mid_angle=0):
        stood = bm.stand(make)
    mid_angle = round(stood["reading"])
    robot = make()
    robot.reset()
    print(f"{spot}: robot {bm.total_mass(robot) * 1000:.0f} g, stands at {stood['lean']:+.1f} deg, "
          f"Mid_Angle {mid_angle:+d}. Orange = the holder (cad/battery_riser.py), or placeholder straps on "
          "the back face. Grey puck on the chassis = the ROS version's LiDAR (not on this robot).")
    with bm.firmware(mid_angle=mid_angle):
        asyncio.run(bs.run_viewer(robot=robot, boxes=[(c, s, rgba) for _, c, s, rgba in parts if rgba]))


if __name__ == "__main__":
    if "--view" in sys.argv:
        view(sys.argv[sys.argv.index("--view") + 1] if len(sys.argv) > sys.argv.index("--view") + 1
             else UNDER)
    else:
        main()
