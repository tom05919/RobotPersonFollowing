#!/usr/bin/env python3
"""Fit the drivetrain effects in balance_sim.build_model() (gearbox play and
stiffness, motor lag, the payload rocking on its mount) to the robot's
standing-still shakes with the Jetson on.

    python3 sim/fit_drivetrain.py              grid search, prints the best fits
    python3 sim/fit_drivetrain.py --targets    only the robot's numbers from the logs

Each log in RUNS was recorded with different gains (balance Kp, Kd, speed Kp,
Ki, and the D term's gyro low-pass, 1.0 = none), hands-off between the given
seconds. From each one this takes the shake's frequency, its size (gyro above
3 Hz, deg/s) and how often the motors sat at the PWM limit. The sim stands
with the same gains, a push at 1 s and gyro noise, and the fit compares the
same three numbers. OLD is the old gains without the payload, which didn't
shake on the robot; the sim must not shake there either.

Found 2026-12-01: run 4 fits well (backlash ~1 deg, a soft drivetrain, ~2 ms
motor lag, payload rocking at ~6 Hz), but the shake can be bistable (a push
starts or stops it), and no setting matched run 6. Measure the mount and the
gearbox play directly and fix them here before trusting a fit.
"""
import csv
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as bs   # noqa: E402

LOGS = Path(__file__).resolve().parent.parent / "logs"
PAYLOAD = (379, 180)          # g (1332 g robot - 953 g without it), mm above the axle (ESTIMATE)
RUNS = {                      # log: (kp, kd, vkp, vki, gyro low-pass), hands-off window s
    "jetson_payload_4": ((27000, 200, 13000, 65, 1.0), (10, 28)),
    "jetson_payload_5": ((27000, 150, 13000, 65, 0.24), (10, 22)),
    "jetson_payload_6": ((27000, 120, 13000, 65, 0.24), (4, 10)),
    "jetson_payload_7": ((27000, 150, 8000, 40, 0.24), (4, 10)),
}
OLD = (9600, 48, 6200, 31, 1.0)
GRID = [dict(backlash_deg=b, gear_stiffness=k, motor_lag_ms=lag, mount_hz=f, mount_zeta=z)
        for b in (1, 2, 3, 4) for k in (2, 4, 6, 10) for lag in (2, 5, 8)
        for f, z in ((0, 0.1), (6, 0.05), (6, 0.2), (9, 0.05), (9, 0.2), (12, 0.05), (12, 0.2))]


def shake(gyro, motor):
    """Frequency (Hz), size (gyro above 3 Hz, deg/s) and % of ticks at the PWM limit."""
    x = np.asarray(gyro, float) - np.mean(gyro)
    fr = np.fft.rfftfreq(len(x), 0.005)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    band = (fr >= 3) & (fr < 50)
    return dict(freq=float(fr[band][power[band].argmax()]),
                dps=float(np.sqrt(power[band].sum() / power[fr > 0].sum()) * x.std() / bs.GYRO_LSB_PER_DPS),
                limit=float((np.abs(motor) >= bs.PWM_MAX).mean() * 100))


def robot_targets():
    out = {}
    for name, (_gains, (start, end)) in RUNS.items():
        rows = list(csv.DictReader(open(LOGS / f"{name}.csv")))
        t0 = float(rows[0]["tick"])
        keep = [r for r in rows if r["motors_off"] == "0" and start <= (float(r["tick"]) - t0) * 0.005 < end]
        out[name] = shake([float(r["gyro_balance"]) for r in keep], [float(r["motor_left"]) for r in keep])
    return out


def sim_shake(gains, drivetrain, payload=PAYLOAD, secs=8, seed=0):
    bs.BALANCE_KP, bs.BALANCE_KD, bs.VELOCITY_KP, bs.VELOCITY_KI, bs.BALANCE_GYRO_LPF = gains
    if payload is None:
        drivetrain = {k: v for k, v in drivetrain.items() if k != "mount_hz"}
    robot = bs.Robot(payload, drivetrain)
    robot.reset(tilt_deg=2)
    rng = np.random.default_rng(seed)
    update = robot.firmware.update
    robot.firmware.update = lambda a, gb, gt, el, er: update(a, gb + rng.normal(0, 4), gt, el, er)
    chassis = robot.model.body("chassis").id
    gyro, motor = [], []
    for i in range(int(secs * 200)):
        robot.data.xfrc_applied[chassis, 0] = 3.0 if 200 <= i < 210 else 0.0   # a light push at 1 s
        row = robot.tick()
        gyro.append(row["gyro_balance"])
        motor.append(row["motor_left"])
        if abs(robot.pitch_deg()) > 35:
            return None                                                         # fell over
    return shake(gyro[-800:], motor[-800:])


def evaluate(drivetrain):
    sims = {name: sim_shake(gains, drivetrain) for name, (gains, _w) in RUNS.items()}
    sims["old"] = sim_shake(OLD, drivetrain, payload=None)
    return drivetrain, sims


def cost(sims, targets):
    total = 0.0
    for name, real in targets.items():
        s = sims[name]
        if s is None:
            total += 5
            continue
        total += (abs(math.log(max(s["freq"], 1) / real["freq"])) + abs(math.log(max(s["dps"], 1) / real["dps"]))
                  + abs(s["limit"] - real["limit"]) / 50)
    old = sims["old"]
    return total + (5 if old is None else max(0.0, old["dps"] - 5) / 5)


def main():
    targets = robot_targets()
    fmt = lambda s: "fell" if s is None else f"{s['dps']:4.0f} deg/s @ {s['freq']:4.1f} Hz, {s['limit']:2.0f}% at limit"
    print("robot:", " | ".join(f"{n[-1]}: {fmt(s)}" for n, s in targets.items()))
    if "--targets" in sys.argv:
        return
    with Pool() as pool:
        results = pool.map(evaluate, GRID)
    results.sort(key=lambda r: cost(r[1], targets))
    for drivetrain, sims in results[:10]:
        print(f"\n{cost(sims, targets):5.2f}  {drivetrain}")
        print("       " + " | ".join(f"{n[-1]}: {fmt(sims[n])}" for n in targets) + f" | old: {fmt(sims['old'])}")


if __name__ == "__main__":
    main()
