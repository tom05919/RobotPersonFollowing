#!/usr/bin/env python3
"""Fit the body's centre of mass and inertia to a balancing log with pushes.

    python3 sim/fit_body.py logs/push1.csv

Record the log with tools/log_robot.py while the robot balances and you tilt
it or tap it, hands off quickly. At a start point every 0.1 s the sim is put
in the robot's state (tilt, tilt rate, wheel speeds) and given the robot's own
logged motor PWM for the next 0.3 s, and its tilt rate and wheel speed are
compared with the robot's. The fit adjusts the unknowns until they agree:

  com_height     centre of mass above the axle, m
  pitch_inertia  body inertia about its centre of mass, pitch axis, kg*m^2
  motor_scale    real motor torque / the model's (stall torque is from the datasheet)
  dead_zone      PWM where the loaded motor starts to push (DRIVER_DEAD_ZONE)

Each stretch's starting wheel speed and tilt may also shift a little: the
encoders count only ~15 per tick and the Kalman tilt lags, and without this
the fit bends the body numbers to explain that noise. The tilt offset (real
tilt minus the robot's Kalman tilt) is the median of the tilt shifts. The
gyro's offset comes from the log: its average, less the tilt's net change.
Stretches the sim can't follow at all (a hand on the robot) are dropped.
Saves logs/<file>_body_fit.png.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import balance_sim as bs
from compare import load

HORIZON = 60          # ticks predicted from each start point (0.3 s)
EVERY = 40            # a start point every 40 ticks (0.2 s)
TICK = 0.005
WHEEL_RADIUS = 0.0335
TRACK = 0.161         # tyre to tyre (Yahboom's MATLAB script: 161.2 mm)
NAMES = ["com_height", "pitch_inertia", "motor_scale", "dead_zone"]
LOWER = np.array([0.01, 3e-4, 0.3, 1000])
UPPER = np.array([0.12, 4.5e-3, 3.0, 1700])   # inertia below Ixx + Izz, or the body is impossible
UNIT = np.array([0.01, 1e-3, 1.0, 1000])      # the fit works in these units so all are near 1
NG = len(NAMES)
SHIFT_LIMIT = (5.0, 8.0)                # per-stretch start shifts: wheel rad/s, tilt deg


class Replay:
    """The sim model, with the unknowns settable and open-loop replay of logged PWM."""

    def __init__(self):
        self.model = m = mujoco.MjModel.from_xml_path(str(bs.MODEL))
        self.data = mujoco.MjData(m)
        self.body = m.body("chassis").id
        self.dofs = [m.joint(n).dofadr[0] for n in ("left_wheel", "right_wheel")]
        self.qadr = [m.joint(n).qposadr[0] for n in ("left_wheel", "right_wheel")]
        self.wheel_inertia = m.body_inertia[m.body("left_wheel").id][1]
        self.base = dict(gain=m.actuator_gainprm[:, 0].copy(), bias=m.actuator_biasprm[:, 2].copy(),
                         armature=m.dof_armature[self.dofs].copy(),
                         damping=m.dof_damping[self.dofs].copy(),
                         friction=m.dof_frictionloss[self.dofs].copy())
        self.current = np.array([m.body_ipos[self.body][2], m.body_inertia[self.body][1], 1.0,
                                 bs.DRIVER_DEAD_ZONE])
        self.dead_zone = bs.DRIVER_DEAD_ZONE

    def set(self, com_height, pitch_inertia, motor_scale, dead_zone):
        """motor_scale multiplies every motor number fitted on free wheels, which is
        what a wrong datasheet stall torque would do."""
        m, b, k = self.model, self.base, motor_scale
        m.body_ipos[self.body][2] = com_height
        m.body_inertia[self.body][1] = pitch_inertia
        m.actuator_gainprm[:, 0] = b["gain"] * k
        m.actuator_biasprm[:, 2] = b["bias"] * k
        m.dof_armature[self.dofs] = k * (b["armature"] + self.wheel_inertia) - self.wheel_inertia
        m.dof_damping[self.dofs] = b["damping"] * k
        m.dof_frictionloss[self.dofs] = b["friction"] * k
        mujoco.mj_setConst(m, self.data)
        self.dead_zone = dead_zone

    def predict(self, obs, starts, tilt_shift, wheel_shift):
        """From each start tick k: put the sim in the robot's state at k (tilt and
        mean wheel speed shifted by the given amounts), apply the robot's PWM with
        the firmware's delay, and return the sim's tilt rate and mean wheel speed
        (rad/s) at ticks k+1..k+HORIZON: len(starts) x HORIZON x 2."""
        m, d = self.model, self.data
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS        # time, qpos, qvel, act
        states = np.empty((len(starts), mujoco.mj_stateSize(m, spec)))
        tilt_shift = np.broadcast_to(tilt_shift, len(starts))
        wheel_shift = np.broadcast_to(wheel_shift, len(starts))
        for j, k in enumerate(starts):
            mujoco.mj_resetData(m, d)
            theta = math.radians(obs["tilt"][k] + tilt_shift[j])
            rate = obs["rate"][k]
            wheels = obs["wheel_start"][k] + wheel_shift[j]  # relative to the body
            absolute = wheels + rate
            d.qpos[2] = WHEEL_RADIUS
            d.qpos[3:7] = [math.cos(theta / 2), 0, math.sin(theta / 2), 0]
            d.qvel[0] = WHEEL_RADIUS * absolute.mean()
            d.qvel[4] = rate
            d.qvel[5] = WHEEL_RADIUS * (absolute[1] - absolute[0]) / TRACK
            d.qvel[self.dofs] = wheels
            mujoco.mj_getState(m, d, states[j], spec)
        steps = np.arange(HORIZON * bs.CONTROL_STEPS)
        tick = steps // bs.CONTROL_STEPS - (steps % bs.CONTROL_STEPS < bs.CONTROL_LATENCY_STEPS)
        pwm = obs["pwm"][np.asarray(starts)[:, None] + tick[None, :]]
        control = (np.sign(pwm) * np.maximum(np.abs(pwm) - self.dead_zone, 0)
                   / (bs.PWM_PERIOD - self.dead_zone))     # motor_driver() with this dead zone
        state, _ = rollout.rollout(m, d, states, control)
        end = state[:, bs.CONTROL_STEPS - 1::bs.CONTROL_STEPS]   # at the end of each tick
        rate = end[:, :, 1 + m.nq + 4]                          # free joint, pitch axis
        angles = end[:, :, [1 + a for a in self.qadr]]
        angles = np.concatenate([np.zeros((len(starts), 1, 2)), angles], 1)
        return np.stack([rate, (np.diff(angles, axis=1) / TICK).mean(2)], 2)


def observations(log):
    """Log -> physical units, plus the start points to use."""
    to_rad_s = 2 * math.pi / bs.COUNTS_PER_REV / TICK
    on = log["motors_off"] == 0
    tilt = log["angle_x100"] / 100
    seconds = (log["tick"][on][-1] - log["tick"][on][0]) * TICK
    gyro_offset = (log["gyro_balance"][on].mean()
                   - bs.GYRO_LSB_PER_DPS * (tilt[on][-1] - tilt[on][0]) / seconds)
    enc = np.stack([log["encoder_left"], log["encoder_right"]], 1) * to_rad_s
    obs = {
        "tilt": tilt,
        "rate": np.radians((log["gyro_balance"] - gyro_offset) / bs.GYRO_LSB_PER_DPS),
        "wheel": enc.mean(1),                                # counts in the tick before
        "wheel_start": (enc + np.roll(enc, -1, 0)) / 2,      # estimate at the tick itself
        "pwm": np.stack([log["motor_left"], log["motor_right"]], 1).astype(float),
        "gyro_offset": gyro_offset,
    }
    n = len(log["tick"])
    ok = on & np.r_[True, np.diff(log["tick"]) == 1]
    # a start needs ticks k-1 .. k+HORIZON all present with the motors on
    good = np.convolve(ok, np.ones(HORIZON + 2, int), "valid") == HORIZON + 2
    obs["starts"] = np.array([k for k in range(1, n - HORIZON - 1, EVERY) if good[k - 1]])
    return obs


def residuals(body, replay, obs, scale, starts, tilt_shift, wheel_shift):
    """Sim minus robot, in units of each signal's spread: one row per start point."""
    replay.set(*body)
    sim = replay.predict(obs, starts, tilt_shift, wheel_shift)
    ahead = np.asarray(starts)[:, None] + np.arange(1, HORIZON + 1)
    return np.concatenate([(sim[:, :, 0] - obs["rate"][ahead]) / scale[0],
                           (sim[:, :, 1] - obs["wheel"][ahead]) / scale[1]], 1)


def fit(replay, obs, scale, starts, body, tilt_shift, wheel_shift):
    """One least-squares fit of the body numbers plus each stretch's two start shifts.
    Each shift touches only its own stretch, so finite differences need NG+2 sims, not 2n+NG."""
    n, rows = len(starts), 2 * HORIZON
    sparsity = lil_matrix((n * rows, NG + 2 * n), dtype=int)
    sparsity[:, :NG] = 1
    for j in range(n):
        sparsity[j * rows:(j + 1) * rows, [NG + j, NG + n + j]] = 1
    fun = lambda x: residuals(x[:NG] * UNIT, replay, obs, scale, starts,
                              x[NG + n:], x[NG:NG + n]).ravel()
    lim_w, lim_t = SHIFT_LIMIT
    lower = np.r_[LOWER / UNIT, np.full(n, -lim_w), np.full(n, -lim_t)]
    upper = np.r_[UPPER / UNIT, np.full(n, lim_w), np.full(n, lim_t)]
    x0 = np.clip(np.r_[body / UNIT, wheel_shift, tilt_shift], lower + 1e-9, upper - 1e-9)
    res = least_squares(fun, x0, jac_sparsity=sparsity, bounds=(lower, upper),
                        loss="soft_l1", f_scale=0.3, diff_step=1e-2)
    return res, res.x[:NG] * UNIT, res.x[NG + n:], res.x[NG:NG + n]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    log = load(path)
    obs = observations(log)
    starts = obs["starts"]
    if len(starts) < 20:
        sys.exit(f"Only {len(starts)} usable stretches; record longer with the motors on.")
    replay = Replay()
    on = log["motors_off"] == 0
    scale = [obs["rate"][on].std(), obs["wheel"][on].std()]
    print(f"{path}: {len(starts)} stretches of 0.3 s, gyro offset {obs['gyro_offset']:.1f} raw")
    print("Fitting (several minutes)...")

    # Fit, drop the stretches the sim can't follow at all (a hand on the robot),
    # fit again, until the same stretches stay. The cut-off is fixed after the
    # first fit, so it can't creep down and drop the big pushes as the fit improves.
    n = len(starts)
    body = replay.current.copy()
    tilt_shift, wheel_shift = np.full(n, bs.TILT_OFFSET_DEG), np.zeros(n)
    keep = np.ones(n, bool)
    cutoff = None
    for _ in range(3):
        res, body, tilt_shift[keep], wheel_shift[keep] = fit(
            replay, obs, scale, starts[keep], body, tilt_shift[keep], wheel_shift[keep])
        per_stretch = np.sqrt((residuals(body, replay, obs, scale, starts,
                                         tilt_shift, wheel_shift) ** 2).mean(1))
        cutoff = cutoff or 3 * np.median(per_stretch)
        new_keep = per_stretch < cutoff
        print(f"  fitted on {keep.sum()} stretches; {(~new_keep).sum()} don't fit (hand on it?)")
        if (new_keep == keep).all():
            break
        keep = new_keep

    jac = res.jac.toarray() if hasattr(res.jac, "toarray") else res.jac
    cov = np.linalg.pinv(jac.T @ jac)[:NG, :NG] * 2 * res.cost / max(len(res.fun) - len(res.x), 1)
    err = np.sqrt(np.diag(cov)) * UNIT
    corr = cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1])
    tilt_offset = np.median(tilt_shift[keep])

    # How well each version predicts from the measured start states (one tilt offset).
    def typical(b, offset):
        r = residuals(b, replay, obs, scale, starts[keep], offset, 0.0)
        return math.sqrt(np.median(r ** 2))
    before = typical(replay.current, bs.TILT_OFFSET_DEG)
    after = typical(body, tilt_offset)
    print(f"\nTypical error from the measured starts (median, in units of the signal's "
          f"spread): model {before:.3f} -> fitted {after:.3f}\n")
    units = {"com_height": ("mm", 1000), "pitch_inertia": ("g*cm^2", 1e7), "motor_scale": ("", 1),
             "dead_zone": ("PWM", 1)}
    print(f"{'':15}{'model':>10}{'fitted':>10}{'+/-':>8}")
    for name, now, new, e in zip(NAMES, replay.current, body, err):
        unit, f = units[name]
        print(f"{name:15}{now * f:10.3g}{new * f:10.3g}{e * f:8.2g}  {unit}")
    print(f"{'tilt_offset':15}{bs.TILT_OFFSET_DEG:10.3g}{tilt_offset:10.3g}"
          f"{tilt_shift[keep].std() / math.sqrt(keep.sum()):8.2g}  deg "
          f"(per stretch it varies by {tilt_shift[keep].std():.2g})")
    print(f"\ncom_height and pitch_inertia move together: correlation {corr:+.2f}. "
          f"The +/- count noise only, not model errors.")

    m = replay.model
    replay.set(*body)
    print("\nFor the sim:")
    print(f"  balance_car.xml  chassis inertial: pos z \"{body[0]:.3g}\", "
          f"diaginertia middle \"{body[1]:.3g}\"")
    if abs(body[2] - 1) > 2 * err[2]:
        print(f"  motors x{body[2]:.2f}: gainprm=\"{m.actuator_gainprm[0, 0]:.3g}\" "
              f"biasprm=\"0 0 {m.actuator_biasprm[0, 2]:.3g}\" "
              f"armature=\"{m.dof_armature[replay.dofs[0]]:.3g}\" "
              f"damping=\"{m.dof_damping[replay.dofs[0]]:.3g}\" "
              f"frictionloss=\"{m.dof_frictionloss[replay.dofs[0]]:.3g}\"")
    print(f"  balance_sim.py   DRIVER_DEAD_ZONE = {body[3]:.0f}, TILT_OFFSET_DEG = {tilt_offset:.2f}, "
          f"GYRO_BALANCE_OFFSET = {obs['gyro_offset']:.0f}")

    plot(replay, obs, body, tilt_offset, starts[keep], path.with_name(path.stem + "_body_fit.png"))


def plot(replay, obs, body, tilt_offset, starts, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the six fitted stretches where the robot moved most (recovering from pushes)
    motion = [np.abs(obs["rate"][k:k + HORIZON]).max() for k in starts]
    picks = sorted(starts[np.argsort(motion)[-6:]])
    replay.set(*replay.current)
    old = replay.predict(obs, picks, bs.TILT_OFFSET_DEG, 0.0)
    replay.set(*body)
    new = replay.predict(obs, picks, tilt_offset, 0.0)
    fig, axes = plt.subplots(2, 6, figsize=(16, 6), sharey="row")
    t = np.arange(1, HORIZON + 1) * TICK
    for col, k in enumerate(picks):
        for row, (key, label) in enumerate((("rate", "tilt rate (deg/s)"),
                                            ("wheel", "wheel speed (rad/s)"))):
            ax = axes[row, col]
            conv = math.degrees(1) if row == 0 else 1
            ax.plot(t, obs[key][k + 1:k + 1 + HORIZON] * conv, color="#1f4e79", lw=1.5, label="robot")
            ax.plot(t, old[col, :, row] * conv, color="#999", lw=1, ls=":", label="sim before")
            ax.plot(t, new[col, :, row] * conv, color="#e07b00", lw=1.2, ls="--", label="sim fitted")
            ax.grid(alpha=.3)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"t = {k * TICK:.1f} s", fontsize=9)
            else:
                ax.set_xlabel("s after start")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Robot vs sim from the same state and PWM: the six biggest movements")
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    print(f"\nPlot: {out_path}")


if __name__ == "__main__":
    main()
