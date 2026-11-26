#!/usr/bin/env python3
"""Replay a robot log in the simulation and plot the two together.

    python3 sim/compare.py logs/run1.csv                  first 1 s+ stretch with motors on
    python3 sim/compare.py logs/run1.csv --from 12 --to 30    seconds into the log

Record the log with tools/log_robot.py. The sim starts at the robot's tilt at
that moment and gets the same drive commands (the state column) at the same
ticks, so any difference comes from the model (mass, motors, sensors...), not
from how you drove. Saves logs/run1_vs_sim.png and prints a summary per
command. To make the sim match, change the model's guessed numbers
(balance_car.xml, DRIVER_DEAD_ZONE), not the gains.
"""
import csv
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

import balance_sim as bs
from log_robot import COLUMNS

TICK = 0.005                       # firmware loop period, s
WHEEL_DIAMETER = 0.067             # Diameter_67 in app_motor.h, m


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no data lines.")
    # Logs from before the Jetson command have 15 columns, not 18.
    return {c: np.array([int(r[c]) for r in rows]) for c in COLUMNS if c in rows[0]}


def pick_window(log, t_from, t_to):
    """Index range [i0, i1] of the samples to compare."""
    t = (log["tick"] - log["tick"][0]) * TICK
    if t_from is not None or t_to is not None:
        i0 = int(np.searchsorted(t, t_from or 0))
        i1 = int(np.searchsorted(t, t_to if t_to is not None else t[-1], side="right")) - 1
        return i0, i1
    i = 0
    for off, run in groupby(log["motors_off"]):
        n = len(list(run))
        if not off and t[i + n - 1] - t[i] >= 1.0:
            return i, i + n - 1
        i += n
    sys.exit("No stretch of 1 s or more with the motors on. Use --from/--to.")


def replay(log, i0, i1):
    """Run the sim through the robot's command sequence; returns sim rows at the logged ticks."""
    robot = bs.Robot()
    robot.reset(tilt_deg=log["angle_x100"][i0] / 100 + bs.TILT_OFFSET_DEG,
                filter_age=int(log["tick"][i0]))       # ticks since KEY1 = the filter's age
    ticks = log["tick"][i0:i1 + 1] - log["tick"][i0]
    states = log["state"][i0:i1 + 1]
    rows, j = [], 0
    velocity = bs.STATE_CODES["velocity"]
    for k in range(ticks[-1] + 1):
        while j + 1 < len(ticks) and ticks[j + 1] <= k:
            j += 1
        if states[j] == velocity:     # driven by the Jetson: send the logged command
            robot.firmware.receive(f"$V,{log['cmd_speed'][i0 + j]},"
                                   f"{log['cmd_turn'][i0 + j]}#".encode())
        else:
            if robot.firmware.state == "velocity":
                robot.firmware.drive.reset()
            robot.firmware.state = bs.STATE_NAMES.get(int(states[j]), "stop")
        row = robot.tick()
        if k == ticks[j]:
            rows.append(row)
    return {c: np.array([r[c] for r in rows]) for c in COLUMNS}


def signals(d):
    """Firmware units -> physical units for plotting."""
    counts_to_mps = np.pi * WHEEL_DIAMETER / bs.COUNTS_PER_REV / TICK
    return {
        "tilt (deg)": d["angle_x100"] / 100,
        "wheel speed (m/s)": (d["encoder_left"] + d["encoder_right"]) / 2 * counts_to_mps,
        "turn rate (deg/s)": d["gyro_turn"] / bs.GYRO_LSB_PER_DPS,
        # PID output before the dead-zone jump (turn_pwm cancels in the L/R average)
        "balance + velocity PWM": (d["balance_pwm"] + d["velocity_pwm"]) * (1 - d["motors_off"]),
    }


def wobble_hz(angle, dt):
    """Strongest frequency of the tilt between 1 and 20 Hz: the balance wobble,
    above the slow back-and-forth drift of the speed loop."""
    if len(angle) < 100:
        return float("nan")
    spectrum = np.abs(np.fft.rfft(angle - angle.mean()))
    freqs = np.fft.rfftfreq(len(angle), dt)
    band = (freqs > 1) & (freqs < 20)
    return freqs[band][np.argmax(spectrum[band])]


def summary(t, robot, sim, states):
    dt = np.diff(t, append=t[-1] + (t[1] - t[0]))
    print(f"{'command':<11}{'secs':>6} | {'max tilt deg':>13} | {'mean speed m/s':>15} "
          f"| {'turned deg':>11} | {'wobble Hz':>10}")
    print(f"{'':<17} | {'robot   sim':>13} | {'robot    sim':>15} | {'robot  sim':>11} "
          f"| {'robot  sim':>10}")
    i = 0
    for code, run in groupby(states):
        n = len(list(run))
        s = slice(i, i + n)
        i += n
        if n < 10:                                  # skip blips under 0.1 s
            continue
        cells = []
        for key, fmt in (("tilt (deg)", "{:5.1f}"), ("wheel speed (m/s)", "{:5.2f}"),
                         ("turn rate (deg/s)", "{:5.0f}")):
            vals = []
            for d in (robot, sim):
                x = d[key][s]
                v = (np.abs(x).max() if key.startswith("tilt") else
                     x.mean() if key.startswith("wheel") else (x * dt[s]).sum())
                vals.append(fmt.format(v))
            cells.append("  ".join(vals))
        wob = "  ".join(f"{wobble_hz(d['tilt (deg)'][s], dt[0]):4.1f}" for d in (robot, sim))
        name = bs.STATE_NAMES.get(int(code), f"state {code}")
        print(f"{name:<11}{n * dt[0]:>6.1f} | {cells[0]:>13} | {cells[1]:>15} | {cells[2]:>11} "
              f"| {wob:>10}")


def plot(t, robot, sim, states, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(robot), 1, figsize=(12, 9), sharex=True)
    for ax, key in zip(axes, robot):
        ax.plot(t, robot[key], color="#1f4e79", lw=1.2, label="robot")
        ax.plot(t, sim[key], color="#e07b00", lw=1.2, ls="--", label="sim")
        ax.set_ylabel(key)
        ax.grid(alpha=.3)
        i = 0
        for code, run in groupby(states):           # shade drive commands
            n = len(list(run))
            if code:
                ax.axvspan(t[i], t[min(i + n, len(t) - 1)], color="#999", alpha=.12, lw=0)
                if ax is axes[0]:
                    ax.text(t[i], ax.get_ylim()[1], bs.STATE_NAMES.get(int(code), str(code)),
                            fontsize=8, va="top")
            i += n
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"{out_path.stem.replace('_vs_sim', '')}: robot vs sim "
                 "(grey = drive command held)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        sys.exit(__doc__)
    path = Path(args[0])
    opt = lambda name: float(args[args.index(name) + 1]) if name in args else None
    log = load(path)
    i0, i1 = pick_window(log, opt("--from"), opt("--to"))
    t0 = (log["tick"][i0] - log["tick"][0]) * TICK
    real = {c: v[i0:i1 + 1] for c, v in log.items()}
    sim = replay(log, i0, i1)
    t = (real["tick"] - real["tick"][0]) * TICK + t0
    print(f"Comparing {t[0]:.1f}-{t[-1]:.1f} s of {path} "
          f"(start tilt {real['angle_x100'][0] / 100:.1f} deg)\n")
    robot_sig, sim_sig = signals(real), signals(sim)
    summary(t, robot_sig, sim_sig, real["state"])
    out_path = path.with_name(path.stem + "_vs_sim.png")
    plot(t, robot_sig, sim_sig, real["state"], out_path)
    print(f"\nPlot: {out_path}")


if __name__ == "__main__":
    main()
