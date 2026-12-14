#!/usr/bin/env python3
"""Balance tests on the sim robot, as numbers, and one cost made from them.
Shared by sim/check_battery_spots.py (which spot) and sim/tune_gains.py (which
gains), so their tables come from the same code.

    import balance_metrics as bm
    make = lambda: bs.Robot((379, 180))            # any way to build a fresh Robot
    with bm.firmware(gains=(27000, 150, 13000, 65), mid_angle=4):
        m = bm.measure(make, seed=0)               # every test below
    print(bm.cost(m), bm.cost_terms(m))

The tests (each starts a fresh robot leaning 2 deg, with gyro noise):

    stand()          stands 6 s: the tilt reading Mid_Angle should be set to
    shove()          a push of a given speed change: swing from its stance, settle time
    biggest_shove()  the largest push it recovers from
    drive()          Jetson $V commands 0.3, 0.5, stop, -0.3 m/s: speed-step
                     error, braking lean and distance, rocking after the stop,
                     speed-integral use, time at the PWM limit, fast shake

Tilt swings are measured from where the robot stands, not from vertical
(docs/2026-12-09-battery-placement.md). The sim can't show fast shakes
(AGENTS.md); shake() only catches the ones it can.
"""
import contextlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as bs            # noqa: E402
from fit_drivetrain import shake    # noqa: E402

TICK_S = 0.005                      # the firmware's loop
FELL_DEG = 35                       # true tilt counted as a fall (as fit_drivetrain.py)
GYRO_NOISE = 4                      # raw gyro units, 1 sigma: GUESS (as fit_drivetrain.sim_shake)
START_TILT_DEG = 2                  # every test starts leaning this far
SHOVE_S = 0.1                       # a shove is a steady force for this long
SEND_EVERY = 20                     # one $V packet per 0.1 s, as the Jetson sends
INTEGRAL_LIMIT = 8000               # Velocity_PI() clamps its integral here (pid_control.c)
SETTLED_DEG = 2.0                   # "settled" = back within this of its stance, for good

GAIN_NAMES = ("BALANCE_KP", "BALANCE_KD", "VELOCITY_KP", "VELOCITY_KI")


def current_gains():
    """(Balance_Kp, Balance_Kd, Velocity_Kp, Velocity_Ki) as balance_sim has them."""
    return tuple(getattr(bs, name) for name in GAIN_NAMES)


@contextlib.contextmanager
def firmware(gains=None, mid_angle=None, **settings):
    """Run a block with these firmware settings, then put the old ones back.
    balance_sim reads its gains from module globals (fit_drivetrain.py sets them
    the same way), so this is how a script tries gains without changing the
    defaults. gains: (Balance_Kp, Balance_Kd, Velocity_Kp, Velocity_Ki).
    settings: any other balance_sim global, e.g. CONTROL_LATENCY_STEPS=4."""
    new = dict(settings)
    if gains is not None:
        new.update(zip(GAIN_NAMES, gains))
    if mid_angle is not None:
        new["MID_ANGLE"] = mid_angle
    old = {name: getattr(bs, name) for name in new}      # AttributeError on a typo
    for name, value in new.items():
        setattr(bs, name, value)
    try:
        yield
    finally:
        for name, value in old.items():
            setattr(bs, name, value)


def total_mass(robot):
    """kg, wheels and anything bolted on included."""
    return float(robot.model.body_mass.sum())


def start(make, seed):
    """A fresh robot from make(), leaning START_TILT_DEG, with gyro noise."""
    robot = make()
    robot.reset(tilt_deg=START_TILT_DEG)
    rng = np.random.default_rng(seed)
    update = robot.firmware.update
    robot.firmware.update = lambda a, gb, gt, el, er: update(a, gb + rng.normal(0, GYRO_NOISE), gt, el, er)
    return robot


def record(robot, secs, before_tick=None):
    """Run for secs. before_tick(robot, t) may push or send a command first.
    Returns arrays per tick, or None if the robot fell:
    tilt (true, deg), reading (the firmware's angle, deg), speed (m/s forward),
    pos (m forward), integral (% of the clamp), pwm (|left motor|), gyro (raw)."""
    out = {key: [] for key in ("tilt", "reading", "speed", "pos", "integral", "pwm", "gyro")}
    for i in range(round(secs / TICK_S)):
        if before_tick:
            before_tick(robot, i * TICK_S)
        row = robot.tick()
        tilt = robot.pitch_deg()
        if abs(tilt) > FELL_DEG:
            return None
        forward = robot.orientation()[0:2, 0]
        out["tilt"].append(tilt)
        out["reading"].append(row["angle_x100"] / 100)
        out["speed"].append(float(robot.data.qvel[0:2] @ forward))
        out["pos"].append(float(robot.data.qpos[0:2] @ forward))
        out["integral"].append(abs(robot.firmware.encoder_integral) / INTEGRAL_LIMIT * 100)
        out["pwm"].append(abs(row["motor_left"]))
        out["gyro"].append(row["gyro_balance"])
    return {key: np.array(values) for key, values in out.items()}


def window(start_s, end_s):
    return slice(round(start_s / TICK_S), round(end_s / TICK_S))


def stand(make, seed=0):
    """Stand 6 s. Over the last 4 s: reading = the firmware's tilt angle (what
    Mid_Angle should be set to), lean = the true tilt, deg. None = fell."""
    r = record(start(make, seed), 6.0)
    if r is None:
        return None
    rest = window(2, 6)
    return dict(reading=float(r["reading"][rest].mean()), lean=float(r["tilt"][rest].mean()))


def shove(make, dv, seed=0, stand_s=5.0, watch_s=6.0):
    """Stand stand_s, then push the robot so it would gain dv m/s (forward +) if
    it were a free mass, and watch for watch_s. Returns swing (deg, worst tilt
    from its own stance) and settle (s after the push until it stays within
    SETTLED_DEG of its stance). None = fell."""
    robot = start(make, seed)
    chassis = robot.model.body("chassis").id
    force = dv * total_mass(robot) / SHOVE_S

    def push(robot, t):
        robot.data.xfrc_applied[chassis, 0] = force if stand_s <= t < stand_s + SHOVE_S else 0.0

    r = record(robot, stand_s + watch_s, push)
    if r is None:
        return None
    stance = r["tilt"][window(2, stand_s)].mean()
    off = np.abs(r["tilt"][window(stand_s, stand_s + watch_s)] - stance)
    unsettled = np.nonzero(off > SETTLED_DEG)[0]
    return dict(swing=float(off.max()),
                settle=float((unsettled[-1] + 1) * TICK_S) if len(unsettled) else 0.0)


SHOVE_RANGE = (0.2, 1.0)            # m/s searched by biggest_shove()
SHOVE_HALVINGS = 6                  # 0.8 / 2^6: to 0.0125 m/s


def biggest_shove(make, direction=1, seed=0):
    """The largest shove (m/s, forward if direction is +1, backward if -1) the
    robot recovers from: it doesn't fall and is settled again 5 s later. Found
    by halving SHOVE_RANGE; 0.0 if it can't take the smallest."""
    def recovers(dv):
        r = shove(make, direction * dv, seed, stand_s=3.0, watch_s=5.0)
        return r is not None and r["settle"] < 4.5

    low, high = SHOVE_RANGE
    if not recovers(low):
        return 0.0
    if recovers(high):
        return high
    for _ in range(SHOVE_HALVINGS):
        mid = (low + high) / 2
        low, high = (mid, high) if recovers(mid) else (low, mid)
    return low


# drive(): seconds at which each Jetson command starts, and its speed (mm/s).
DRIVE_PLAN = ((4.0, 300), (6.0, 500), (8.0, 0), (23.0, -300))
DRIVE_END = 25.0
STEP_ERROR_WINDOW = (1.5, 2.0)      # s after a speed step: where its error is read
BRAKE_WINDOW = (0.0, 3.0)           # s after the stop command
# The robot creeps to rest for up to 9 s after a stop, then rocks steadily (the
# sim's wheels stick and lurch). The 2026-12-09 study read 3-9 s, where whether
# the rocking had started was luck; this reads the steady part.
ROCK_WINDOW = (9.0, 15.0)           # s after the stop command, robot told to stand
SHAKE_WINDOW = (11.0, 15.0)         # s after the stop command: 800 ticks, as fit_drivetrain


def drive(make, seed=0):
    """Stand 4 s, then Jetson commands: 0.3 m/s for 2 s, 0.5 m/s for 2 s, stop
    for 15 s, -0.3 m/s for 2 s. None = fell. Returns:
      step_errors   % off the asked speed, 1.5-2 s after each step (0.3, 0.5, -0.3)
      brake_lean    deg, worst tilt from its stance in the 3 s after the stop
      brake_dist    m travelled after the stop command, at its furthest
      rock_speed    mm/s rms, 9-15 s after the stop
      rock_travel   cm, wheel travel peak to peak in that time
      integral      %, how full the speed loop's integral got (100 = clamped, the speed cap)
      at_limit      % of ticks with the motors at the PWM limit
      shake_dps, shake_hz   gyro motion above 3 Hz (deg/s) and its frequency, standing"""
    def command(robot, t):
        if t >= DRIVE_PLAN[0][0] and round(t / TICK_S) % SEND_EVERY == 0:
            speed = [mm_s for begin, mm_s in DRIVE_PLAN if t >= begin][-1]
            robot.firmware.receive(f"$V,{speed},0#".encode())

    r = record(start(make, seed), DRIVE_END, command)
    if r is None:
        return None
    stance = r["tilt"][window(2, DRIVE_PLAN[0][0])].mean()
    errors = []
    for begin, mm_s in DRIVE_PLAN:
        if mm_s:
            got = r["speed"][window(begin + STEP_ERROR_WINDOW[0], begin + STEP_ERROR_WINDOW[1])].mean() * 1000
            errors.append(float(abs(got - mm_s) / abs(mm_s) * 100))
    stop = next(begin for begin, mm_s in DRIVE_PLAN if mm_s == 0)
    braking = window(stop + BRAKE_WINDOW[0], stop + BRAKE_WINDOW[1])
    rocking = window(stop + ROCK_WINDOW[0], stop + ROCK_WINDOW[1])
    shaking = window(stop + SHAKE_WINDOW[0], stop + SHAKE_WINDOW[1])
    moving = window(DRIVE_PLAN[0][0], DRIVE_END)
    fast = shake(r["gyro"][shaking], r["pwm"][shaking])
    return dict(
        step_errors=errors,
        brake_lean=float(np.abs(r["tilt"][braking] - stance).max()),
        brake_dist=float(r["pos"][braking].max() - r["pos"][braking.start]),
        rock_speed=float(np.sqrt(np.mean(r["speed"][rocking] ** 2)) * 1000),
        rock_travel=float(np.ptp(r["pos"][rocking]) * 100),
        integral=float(r["integral"][moving].max()),
        at_limit=float(np.mean(r["pwm"][window(2, DRIVE_END)] >= bs.PWM_MAX) * 100),
        shake_dps=fast["dps"], shake_hz=fast["freq"])


TEST_SHOVE = 0.4                    # m/s: the shove whose swing is compared (as the 2026-12-09 study)


def measure(make, seed=0, limits=True):
    """Every test on the robot make() builds, under the firmware settings in
    force. Returns one flat dict; "fell" lists the tests it fell in, and their
    numbers are missing. limits=False skips biggest_shove() (most of the time)."""
    out = dict(fell=[])
    driven = drive(make, seed)
    if driven is None:
        out["fell"].append("drive")
    else:
        out.update(driven)
        out["step_error"] = float(np.mean(driven["step_errors"]))
    for name, direction in (("forward", 1), ("back", -1)):
        pushed = shove(make, direction * TEST_SHOVE, seed)
        if pushed is None:
            out["fell"].append(f"shove {name}")
        else:
            out[f"swing_{name}"], out[f"settle_{name}"] = pushed["swing"], pushed["settle"]
        if limits:
            out[f"limit_{name}"] = biggest_shove(make, direction, seed)
    if not out["fell"]:
        out["swing"] = max(out["swing_forward"], out["swing_back"])
        out["settle"] = max(out["settle_forward"], out["settle_back"])
    if limits:
        out["limit"] = min(out["limit_forward"], out["limit_back"])
    return out


# ---- The cost -----------------------------------------------------------------
# One number from measure(): lower is better. Each term is a measured value
# divided by a scale (shove_limit: the scale divided by the value), so 1.0 means "about what the robot does today" (the
# scales are round numbers near the current gains' results with the pack under
# the case, 2026-12-12). All weights are 1; a fall outweighs everything.
FALL_COST = 100.0                   # per test the robot fell in
COST_SCALES = {
    "swing": 15.0,                  # deg: worse of the forward and backward 0.4 m/s shoves
    "settle": 0.8,                  # s:   the same shoves
    "shove_limit": 0.5,             # m/s: this divided by the biggest shove it recovers from
    "step_error": 3.0,              # %:   mean of the three speed steps
    "brake_lean": 5.0,              # deg
    "brake_dist": 0.35,             # m
    "rock_speed": 17.0,             # mm/s rms after a stop
    "rock_travel": 3.0,             # cm
    "integral": 65.0,               # % of the clamp, driving at up to 0.5 m/s
    "at_limit": 1.0,                # % of ticks at the PWM limit
    "shake": 5.0,                   # deg/s above 3 Hz (the robot's calm runs: 2-5; shaking: 35-80)
}


def cost_terms(m):
    """The named terms of cost() for one measure() result."""
    terms = {"falls": FALL_COST * len(m["fell"])}
    keys = {"shake": "shake_dps"}
    for name, scale in COST_SCALES.items():
        if name == "shove_limit":
            if "limit" in m:      # upside down: a bigger shove survived costs less
                terms[name] = scale / max(m["limit"], SHOVE_RANGE[0] / 2)
            continue
        value = m.get(keys.get(name, name))
        if value is not None:
            terms[name] = value / scale
    return terms


def cost(m):
    return float(sum(cost_terms(m).values()))
