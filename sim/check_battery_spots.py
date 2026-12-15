#!/usr/bin/env python3
"""Compare places for a battery pack on the robot, in the balance sim, with the
firmware's current gains.

    python3 sim/check_battery_spots.py
    mjpython sim/check_battery_spots.py --view "top plate, under case"
                                          live viewer of one layout (or "back face, low")

For each spot, Jetson payload height (150 and 180 mm, both guesses) and with or
without the LD19, at full and low battery (motor torque x0.84), three tests:
stand still, a 0.4 m/s shove at 6 s, and Jetson $V commands of +0.5 m/s then
-0.5 m/s. Mid_Angle (the firmware's balance angle) is first set to the angle
the robot stands at in the sim, as it should be on the robot (see
docs/2026-12-09-battery-placement.md).

Printed per case: worst tilt after the shove, how full the speed loop's
integral gets while driving (it clamps at INTEGRAL_LIMIT, which caps the speed; W10),
and the share of ticks at the PWM limit. The sim can't show fast shakes
(AGENTS.md), so this only ranks the spots; the robot test decides.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as bs   # noqa: E402

BATTERY = 0.288                                  # kg, 13.8 x 6.2 x 2.1 cm (Tom, 2026-12-09)
JETSON = (0.379, (.103, .0905, .05))             # kg (measured 2026-12-01), box size m
LIDAR = (0.055, (0.0, 0.035), (.054, .046, .035))     # LD19 + bracket: mass, (ahead of, above) the Jetson's CoM, size.
                                                       # Over the Jetson's fan vent (Tom); the W10 notes had it 65 mm ahead
UPRIGHT, FLAT = (.021, .062, .138), (.138, .062, .021)
# Battery centre (x forward, z above the axle, mm) and box. The chassis between
# the motors and its top plate is about 84 x 92 mm (sim/meshes/body.stl), so the
# 138 mm pack can't sit across between the wheels.
SPOTS = {
    "no battery": None,
    "back face, low": (-53.5, 65, UPRIGHT),       # stood up against the back, bottom ~5 mm below the axle
    "front face, low": (52.5, 65, UPRIGHT),       # same at the front (where the ultrasonic sensor is)
    "top plate, under case": "under",             # flat in cad/battery_riser.py under the Jetson case
    "on the lid": "lid",                          # flat on top of the Jetson case
}


add_box = bs.add_box
# cad/battery_riser.py: lifts the case RISER_H; the pack's top presses on the
# tray's underside. Size in the robot frame (x forward), mass printed in PLA.
RISER_H, RISER_KG, RISER_SIZE = 0.0242, 0.055, (0.12, 0.1425, 0.0242)
RISER_STL = Path(__file__).resolve().parent.parent / "cad" / "out" / "battery_riser_robot.stl"


def build(spot, jetson_z, lidar, torque):
    robot = bs.Robot()
    place = SPOTS[spot]
    lift = RISER_H if place == "under" else 0.0
    jz = jetson_z + lift
    add_box(robot.model, JETSON[0], (0, 0, jz), JETSON[1])
    if lidar:
        add_box(robot.model, LIDAR[0], (LIDAR[1][0], 0, jz + LIDAR[1][1]), LIDAR[2])
    if place == "under":
        case_bottom = jz - JETSON[1][2] / 2
        add_box(robot.model, BATTERY, (0, 0, case_bottom - FLAT[2] / 2), FLAT)
        add_box(robot.model, RISER_KG, (-0.012, 0, case_bottom - RISER_H / 2), RISER_SIZE)
    elif place == "lid":
        add_box(robot.model, BATTERY, (0, 0, jz + 0.04 + (0.035 if lidar else 0)), FLAT)
    elif place:
        add_box(robot.model, BATTERY, (place[0] / 1000, 0, place[1] / 1000), place[2])
    robot.model.actuator_gainprm[:, 0] *= torque
    return robot


def run(spot, jetson_z, lidar, torque, test, mid_angle=0, seed=0):
    bs.MID_ANGLE = mid_angle
    robot = build(spot, jetson_z, lidar, torque)
    robot.reset(tilt_deg=2)
    rng = np.random.default_rng(seed)
    update = robot.firmware.update
    robot.firmware.update = lambda a, gb, gt, el, er: update(a, gb + rng.normal(0, 4), gt, el, er)
    chassis = robot.model.body("chassis").id
    mass = robot.model.body_mass[chassis] + 0.117            # + wheels
    tilt, integral, pwm, reading = [], [], [], []
    for i in range(14 * 200):
        t = i * 0.005
        shove = {"push": 0.4, "push back": -0.4}.get(test, 0.0)
        robot.data.xfrc_applied[chassis, 0] = shove * mass / 0.1 if 6 <= t < 6.1 else 0.0
        if test == "drive" and i % 20 == 0 and 4 <= t < 13:
            robot.firmware.receive(b"$V,500,0#" if t < 9 else b"$V,-500,0#")
        row = robot.tick()
        tilt.append(robot.pitch_deg())
        integral.append(abs(robot.firmware.encoder_integral) / bs.INTEGRAL_LIMIT * 100)
        pwm.append(abs(row["motor_left"]))
        reading.append(row["angle_x100"] / 100)
        if abs(tilt[-1]) > 35:
            return None
    rest = slice(400, 1200)
    stance = np.mean(tilt[rest])
    return dict(reading=float(np.mean(reading[rest])), lean=float(stance),
                worst_tilt=float(np.max(np.abs(np.array(tilt[1200:]) - stance))),   # from where it stands
                integral=float(np.max(integral)),
                at_limit=float(np.mean(np.array(pwm) >= bs.PWM_MAX) * 100))


def case(args):
    spot, jetson_z, lidar, torque = args
    stand = run(spot, jetson_z, lidar, 1.0, "still")
    mid = round(stand["reading"])                            # Mid_Angle is an int (degrees)
    return args, mid, stand["lean"], {test: run(spot, jetson_z, lidar, torque, test, mid)
                                      for test in ("still", "push", "push back", "drive")}


def main():
    cases = [(s, z, lidar, t) for s in SPOTS for z in (0.15, 0.18) for lidar in (False, True) for t in (1.0, 0.84)]
    with Pool() as pool:
        results = pool.map(case, cases)
    for spot in SPOTS:
        print(f"\n== {spot}")
        for (s, z, lidar, torque), mid, lean, r in results:
            if s != spot:
                continue
            head = (f"  Jetson {z * 1000:.0f} mm{' +LD19' if lidar else '      '} "
                    f"{'full' if torque == 1 else 'low '}: stands {lean:+4.1f} deg, Mid_Angle {mid:+3d} | ")
            if any(v is None for v in r.values()):
                print(head + "FELL in " + ", ".join(k for k, v in r.items() if v is None))
                continue
            print(head + f"shoves: forward {r['push']['worst_tilt']:4.1f}, back {r['push back']['worst_tilt']:4.1f} deg "
                         f"from its stance | integral driving {r['drive']['integral']:3.0f}%, "
                         f"at PWM limit {r['drive']['at_limit']:.1f}%")


# ---- Viewer -------------------------------------------------------------------
# A layout to look at, stacked on the chassis mesh's top plate. The mesh is
# Yahboom's ROS version: its plate is about 108 mm above the axle, and the grey
# puck above it is that version's LiDAR, which this robot doesn't have. Under
# the case, the riser is drawn from cad/out/battery_riser_robot.stl (run
# cad/battery_riser.py first); the back face's straps are placeholders.

PLATE_TOP = 0.108                          # m above the axle (sim/meshes/body.stl)
CASE = (0.096, 0.1185, 0.051)              # Jetson tray + lid outside, x forward (cad/enclosure.py)
PACK = (0.1, 0.1, 0.12, 1)
GREEN, LD19_RGBA, ORANGE = (.2, .6, .3, 1), (.15, .15, .15, 1), (1, .55, .1, .45)


def view_layout(spot):
    """[(kg, centre, size, rgba)], mass 0 = drawn only, for the viewer."""
    lift = RISER_H if spot == "top plate, under case" else 0.0
    case_z = PLATE_TOP + lift + CASE[2] / 2
    lid = PLATE_TOP + lift + CASE[2]
    parts = [
        (JETSON[0], (0, 0, case_z + 0.008), CASE, GREEN),                 # mass a little high: the mast
        (LIDAR[0], (0, 0, lid + 0.0175), (0.0386, 0.0386, 0.035), LD19_RGBA),   # LD19 over the vent
        (0, (0.04, 0, lid + 0.0635), (0.02, 0.018, 0.127), GREEN),        # camera mast, lens 127 mm up
        (0, (0.045, 0, lid + 0.127), (0.02, 0.046, 0.046), LD19_RGBA),    # camera
    ]
    if spot == "top plate, under case":
        parts += [
            (BATTERY, (0, 0, PLATE_TOP + lift - FLAT[2] / 2), FLAT, PACK),   # its top presses on the tray
            (RISER_KG, (-0.012, 0, PLATE_TOP + lift / 2), RISER_SIZE, None),  # drawn from its STL
        ]
        if not RISER_STL.exists():                                          # no STL: a plain outline
            parts[-1] = parts[-1][:3] + (ORANGE,)
    elif spot == "back face, low":
        parts += [
            (BATTERY, (-0.0535, 0, 0.065), UPRIGHT, PACK),
            (0, (-0.0425, 0, 0.065), (0.002, 0.07, 0.10), ORANGE),       # back plate (placeholder)
            (0, (-0.0535, 0, 0.11), (0.025, 0.066, 0.004), ORANGE),      # straps (placeholder)
            (0, (-0.0535, 0, 0.02), (0.025, 0.066, 0.004), ORANGE),
        ]
    return parts


def view(spot):
    """The live viewer with this layout (mjpython on macOS). Mid_Angle is set to
    the angle the robot stands at, as on the robot."""
    import asyncio
    parts = view_layout(spot)

    def make():
        robot = bs.Robot()
        if spot == "top plate, under case" and RISER_STL.exists():     # draw the printed part
            import mujoco
            xml = (bs.MODEL.read_text()
                   .replace('meshdir="meshes"', f'meshdir="{bs.MODEL.parent / "meshes"}"')
                   .replace("</asset>", f'<mesh name="riser" file="{RISER_STL}" scale=".001 .001 .001"/></asset>')
                   .replace('<geom class="visual" mesh="body"',
                            f'<geom class="visual" mesh="riser" pos="0 0 {PLATE_TOP}" rgba="1 .55 .1 1"/>'
                            '<geom class="visual" mesh="body"'))
            robot.model = mujoco.MjModel.from_xml_string(xml)
            robot.data = mujoco.MjData(robot.model)
        for kg, centre, size, _ in parts:
            if kg:
                add_box(robot.model, kg, centre, size)
        return robot

    bs.MID_ANGLE = 0
    probe = make()
    probe.reset()
    readings = [probe.tick()["angle_x100"] / 100 for _ in range(800)][400:]
    bs.MID_ANGLE = round(float(np.mean(readings)))
    robot = make()
    robot.reset()
    total = robot.model.body_mass[robot.model.body("chassis").id] + 0.117
    print(f"{spot}: robot {total * 1000:.0f} g, stands at {probe.pitch_deg():+.1f} deg, Mid_Angle {bs.MID_ANGLE:+d}. "
          "Orange = the riser (cad/battery_riser.py), or placeholder straps on the back face. "
          "Grey puck on the chassis = the ROS version's LiDAR (not on this robot).")
    asyncio.run(bs.run_viewer(robot=robot, boxes=[(c, s, rgba) for _, c, s, rgba in parts if rgba]))


if __name__ == "__main__":
    if "--view" in sys.argv:
        view(sys.argv[sys.argv.index("--view") + 1] if len(sys.argv) > sys.argv.index("--view") + 1
             else "top plate, under case")
    else:
        main()
