#!/usr/bin/env python3
"""Compare places for a battery pack on the robot, in the balance sim, with the
firmware's current gains.

    python3 sim/check_battery_spots.py

For each spot, Jetson payload height (150 and 180 mm, both guesses) and with or
without the LD19, at full and low battery (motor torque x0.84), three tests:
stand still, a 0.4 m/s shove at 6 s, and Jetson $V commands of +0.5 m/s then
-0.5 m/s. Mid_Angle (the firmware's balance angle) is first set to the angle
the robot stands at in the sim, as it should be on the robot (see
docs/2026-12-09-battery-placement.md).

Printed per case: worst tilt after the shove, how full the speed loop's
integral gets while driving (it clamps at 8000, which caps the speed; W10),
and the share of ticks at the PWM limit. The sim can't show fast shakes
(AGENTS.md), so this only ranks the spots; the robot test decides.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as bs   # noqa: E402

BATTERY = 0.288                                  # kg, 13.8 x 6.2 x 2.1 cm (Tom, 2026-12-09)
JETSON = (0.379, (.103, .0905, .05))             # kg (measured 2026-12-01), box size m
LIDAR = (0.055, (0.065, 0.035), (.054, .046, .035))   # LD19 + bracket: mass, (ahead of, above) the Jetson's CoM, size (W10 notes)
UPRIGHT, FLAT = (.021, .062, .138), (.138, .062, .021)
# Battery centre (x forward, z above the axle, mm) and box. The chassis between
# the motors and its top plate is about 84 x 92 mm (sim/meshes/body.stl), so the
# 138 mm pack can't sit across between the wheels.
SPOTS = {
    "no battery": None,
    "back face, low": (-53.5, 65, UPRIGHT),       # stood up against the back, bottom ~5 mm below the axle
    "front face, low": (52.5, 65, UPRIGHT),       # same at the front (where the ultrasonic sensor is)
    "top plate, under case": "under",             # flat under the Jetson case: lifts it 23 mm
    "on the lid": "lid",                          # flat on top of the Jetson case
}


def add_box(model, mass, pos, size):
    """Bolt a solid box (kg, centre in m, full size in m) rigidly onto the chassis."""
    b = model.body("chassis").id
    m0, c0, i0 = model.body_mass[b], model.body_ipos[b].copy(), model.body_inertia[b].copy()
    c1 = np.array(pos, float)
    lx, ly, lz = size
    i1 = mass / 12 * np.array([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2])
    com = (m0 * c0 + mass * c1) / (m0 + mass)

    def about_com(inertia, m, p):     # parallel axis (diagonal terms only)
        d = p - com
        return inertia + m * np.array([d[1]**2 + d[2]**2, d[0]**2 + d[2]**2, d[0]**2 + d[1]**2])

    model.body_mass[b], model.body_ipos[b] = m0 + mass, com
    model.body_inertia[b] = about_com(i0, m0, c0) + about_com(i1, mass, c1)
    mujoco.mj_setConst(model, mujoco.MjData(model))


def build(spot, jetson_z, lidar, torque):
    robot = bs.Robot()
    place = SPOTS[spot]
    lift = 0.023 if place == "under" else 0.0
    jz = jetson_z + lift
    add_box(robot.model, JETSON[0], (0, 0, jz), JETSON[1])
    if lidar:
        add_box(robot.model, LIDAR[0], (LIDAR[1][0], 0, jz + LIDAR[1][1]), LIDAR[2])
    if place == "under":
        add_box(robot.model, BATTERY, (0, 0, jz - 0.025 - 0.0125), FLAT)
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
        robot.data.xfrc_applied[chassis, 0] = 0.4 * mass / 0.1 if test == "push" and 6 <= t < 6.1 else 0.0
        if test == "drive" and i % 20 == 0 and 4 <= t < 13:
            robot.firmware.receive(b"$V,500,0#" if t < 9 else b"$V,-500,0#")
        row = robot.tick()
        tilt.append(robot.pitch_deg())
        integral.append(abs(robot.firmware.encoder_integral) / 8000 * 100)
        pwm.append(abs(row["motor_left"]))
        reading.append(row["angle_x100"] / 100)
        if abs(tilt[-1]) > 35:
            return None
    rest = slice(400, 1200)
    return dict(reading=float(np.mean(reading[rest])), lean=float(np.mean(tilt[rest])),
                worst_tilt=float(np.max(np.abs(tilt))), integral=float(np.max(integral)),
                at_limit=float(np.mean(np.array(pwm) >= bs.PWM_MAX) * 100))


def case(args):
    spot, jetson_z, lidar, torque = args
    stand = run(spot, jetson_z, lidar, 1.0, "still")
    mid = round(stand["reading"])                            # Mid_Angle is an int (degrees)
    return args, mid, stand["lean"], {test: run(spot, jetson_z, lidar, torque, test, mid)
                                      for test in ("still", "push", "drive")}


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
            print(head + f"worst tilt after shove {r['push']['worst_tilt']:4.1f} deg, integral driving "
                         f"{r['drive']['integral']:3.0f}%, at PWM limit {r['drive']['at_limit']:.1f}%")


if __name__ == "__main__":
    main()
