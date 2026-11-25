#!/usr/bin/env python3
"""Fit the sim's motor model to a motor test recording.

    python3 sim/fit_motor.py logs/motor_<time>.csv

Record the test with tools/motor_test.py (robot lifted, wheels free). Prints
the wheel speed at each PWM level, fits the numbers below for each wheel and
saves logs/<file>_fit.png (measured vs fitted). Model of one free wheel, the
same one the sim uses:

    J dw/dt = G*u - c*w - b*w - f*sign(w)     while PWM != 0
    J dw/dt =     -       b*w - f*sign(w)     PWM 0: the driver lets it coast
    u = (|pwm| - D) / (2880 - D), 0 below D   (DRIVER_DEAD_ZONE)

G is the stall torque, taken from the motor's datasheet (scaled to the battery
voltage) because a free wheel only shows the other numbers relative to it.
c is the motor's back-EMF braking, b and f the gearbox's friction, J the
wheel plus the gearbox-reflected rotor.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

TICK = 0.005
COUNTS_PER_REV = 1320
PWM_PERIOD = 2880
STALL_TORQUE_12V = 0.471     # N*m, MD520 1:30 datasheet (4.8 kg*cm)
NO_LOAD_RPM_12V = 333        # datasheet
WHEEL_INERTIA = 4.1e-5       # kg*m^2 about the axle, from the URDF (balance_car.xml)
NAMES = ["D", "c", "f", "J", "b"]
START = [1300, 0.0135, 0.005, 3.4e-4, 1e-4]
LOWER = [0, 1e-4, 0, 1e-5, 1e-7]
UPPER = [2400, 0.1, 0.2, 5e-3, 0.05]


def load(path):
    with open(path) as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    rows = [r for r in rows if r["phase"] == 1]
    if not rows:
        sys.exit(f"{path}: the test never ran (phase 1). Battery on, KEY1 pressed twice?")
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    # Fill skipped ticks: PWM held from the line before, speed unknown (NaN).
    ticks = np.arange(d["tick"][0], d["tick"][-1] + 1)
    idx = np.searchsorted(d["tick"], ticks, side="right") - 1
    have = d["tick"][idx] == ticks
    to_rad_s = 2 * math.pi / COUNTS_PER_REV / TICK
    out = {"pwm": d["pwm"][idx], "battery": d["battery_mv"].mean() / 1000}
    for side in ("left", "right"):
        speed = d[f"encoder_{side}"][idx] * to_rad_s
        speed[~have] = np.nan
        out[side] = speed
    return out


def simulate(prm, pwm, G):
    """Mean wheel speed over each tick; tick k's counts come from tick k-1's PWM."""
    D, c, f, J, b = prm
    w, out = 0.0, np.zeros(len(pwm))
    for k in range(1, len(pwm)):
        p = pwm[k - 1]
        drive = 0.0 if p == 0 else math.copysign(max(abs(p) - D, 0) / (PWM_PERIOD - D), p) * G
        lam = (b + (c if p else 0)) / J
        if w == 0 and abs(drive) <= f:            # held by friction
            continue
        s = math.copysign(1, w if w else drive)
        w_inf = (drive - f * s) / J / lam
        e = math.exp(-lam * TICK)
        w1 = w_inf + (w - w_inf) * e
        if w1 * s >= 0:
            out[k] = (w_inf * TICK + (w - w_inf) * (1 - e) / lam) / TICK
            w = w1
        else:                                     # friction stops it within the tick
            t0 = -math.log(w_inf / (w_inf - w)) / lam
            out[k] = (w_inf * t0 + (w - w_inf) * (1 - math.exp(-lam * t0)) / lam) / TICK
            w = 0.0
    return out


def fit(pwm, speed, G):
    ok = ~np.isnan(speed)
    res = least_squares(lambda p: (simulate(p, pwm, G) - speed)[ok], START,
                        bounds=(LOWER, UPPER), x_scale=START, diff_step=1e-3)
    rms = math.sqrt(np.mean(res.fun ** 2))
    return dict(zip(NAMES, res.x)), rms


def levels(pwm):
    """(pwm, rows of its last 0.3 s) for every level held 0.5 s or longer.
    The rows are shifted one tick: that's where the level's encoder counts are."""
    edges = np.flatnonzero(np.diff(pwm)) + 1
    starts, ends = np.r_[0, edges], np.r_[edges, len(pwm)]
    return [(pwm[s], slice(e - 59, e + 1)) for s, e in zip(starts, ends)
            if pwm[s] and e - s >= 100]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    d = load(path)
    G = STALL_TORQUE_12V * d["battery"] / 12
    rpm = 60 / (2 * math.pi)
    print(f"{path}: battery {d['battery']:.2f} V -> stall torque {G:.3f} N*m (datasheet, scaled)\n")

    table = {}                                    # pwm -> [steps up, steps down] speeds
    for p, i in levels(d["pwm"]):
        table.setdefault(p, []).append(
            np.nanmean(np.r_[d["left"][i], d["right"][i]]) * rpm)
    print("Steady wheel speed, rpm (both wheels, last 0.3 s of each level)")
    print(f"{'pwm':>5} | {'forward':^15} | {'backward':^15}")
    print(f"{'':>5} | {'up':>7}{'down':>8} | {'up':>7}{'down':>8}")
    cell = lambda v: f"{v:7.0f}" if v is not None else f"{'':7}"
    for p in sorted({abs(p) for p in table}):
        fwd, back = (table.get(p, []) + [None] * 2)[:2], (table.get(-p, []) + [None] * 2)[:2]
        print(f"{p:5d} | {cell(fwd[0])} {cell(fwd[1])} | {cell(back[0])} {cell(back[1])}")

    fits = {}
    for side in ("left", "right"):
        fits[side], rms = fit(d["pwm"], d[side], G)
        print(f"\n{side} wheel fit (rms error {rms * rpm:.1f} rpm): " +
              ", ".join(f"{k} {v:.4g}" for k, v in fits[side].items()))
    avg = {k: (fits["left"][k] + fits["right"][k]) / 2 for k in NAMES}
    no_load = (G - avg["f"]) / (avg["c"] + avg["b"])
    print(f"\nNo-load speed at full PWM: model {no_load * rpm:.0f} rpm, datasheet "
          f"{NO_LOAD_RPM_12V * d['battery'] / 12:.0f} rpm at this voltage")
    print(f"Spin-up time constant J/(c+b): {avg['J'] / (avg['c'] + avg['b']) * 1000:.0f} ms\n")
    print("For the sim (average of both wheels):")
    print(f"  balance_car.xml  wheel joint:  armature=\"{avg['J'] - WHEEL_INERTIA:.3g}\" "
          f"damping=\"{avg['b']:.3g}\" frictionloss=\"{avg['f']:.3g}\"")
    print(f"                   motors:       gainprm=\"{G:.3g}\" biasprm=\"0 0 -{avg['c']:.3g}\"")
    print(f"  balance_sim.py   DRIVER_DEAD_ZONE = {avg['D']:.0f}")

    plot(d, fits, G, path.with_name(path.stem + "_fit.png"))


def plot(d, fits, G, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rpm = 60 / (2 * math.pi)
    t = np.arange(len(d["pwm"])) * TICK
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    for ax, side in zip(axes[:2], ("left", "right")):
        ax.plot(t, d[side] * rpm, color="#1f4e79", lw=.8, label="measured")
        ax.plot(t, simulate(list(fits[side].values()), d["pwm"], G) * rpm,
                color="#e07b00", lw=1, ls="--", label="fitted model")
        ax.set_ylabel(f"{side} wheel (rpm)")
        ax.grid(alpha=.3)
        ax.legend(loc="upper right")
    axes[1].set_xlabel("time (s)")
    ax = axes[2]
    for side, marker in (("left", "o"), ("right", "s")):
        model = simulate(list(fits[side].values()), d["pwm"], G)
        for p, i in levels(d["pwm"]):
            ax.plot(p, np.nanmean(d[side][i]) * rpm, marker, color="#1f4e79", mfc="none")
            ax.plot(p, np.nanmean(model[i]) * rpm, marker, color="#e07b00", ms=3)
    ax.set_xlabel("PWM (out of 2880)")
    ax.set_ylabel("steady speed (rpm)")
    ax.set_title("blue = measured, orange = model (circles left, squares right)", fontsize=9)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    print(f"\nPlot: {out_path}")


if __name__ == "__main__":
    main()
