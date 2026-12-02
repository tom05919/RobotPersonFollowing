#!/usr/bin/env python3
"""How fast can the robot drive with the Jetson and the LiDAR on? (W10)

The firmware clamps $V commands to 500 mm/s (DRIVE_SPEED_LIMIT). This asks the
sim what happens above that: it lifts the clamp in the sim's copy of
drive_cmd.c only, then for each target speed ramps up like the follow app
(follow.py's ACCEL), holds, and brakes (follow.py's BRAKE), and reports the
speed reached, how much motor PWM was left for balancing, how full the speed
loop's integral was (Velocity_PI clamps Encoder_Integral at 8000), the lean,
and the stopping distance.

    python3 sim/check_top_speed.py                       payload 449 g at 185 mm, 12.5 V
    python3 sim/check_top_speed.py --battery 11.1        weaker motors (half-charged pack)
    python3 sim/check_top_speed.py --payload 379,180     today's payload, no LiDAR
    python3 sim/check_top_speed.py --integral-limit 16000
                                                         what a bigger Encoder_Integral clamp would allow

The answer is the sim's, not the robot's: the model's motors are fitted to one
motor test on free wheels (sim/balance_car.xml), and the drivetrain effects
(gearbox play, payload rocking) are left out. Use it to choose which speeds to
try on the robot (docs/2026-12-02-lidar-mount-power-speed.md), not to raise
the firmware's limit.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as B   # noqa: E402
import drive_cmd         # noqa: E402

ACCEL = 0.6          # m/s per s, follow.py FollowController.ACCEL
BRAKE = 1.5          # m/s per s, follow.py FollowController.BRAKE
SEND_EVERY = 10      # ticks (50 ms), as the Jetson sends
HOLD_S = 3.0
SPEEDS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
# Left for balancing: the share of the motor's usable PWM (driver dead zone to
# PWM_MAX) still free at the held speed. A judgement call, not a measured
# number: below about a third, a brake or a push can run the motors into the
# limit.
MIN_HEADROOM = 0.30
# The speed loop's integral, as a share of its clamp, at the held speed. Near
# 1 the robot can't go faster whatever the motors could do.
MAX_INTEGRAL_USE = 0.95


def headroom(pwm):
    return (B.PWM_MAX - pwm) / (B.PWM_MAX - B.DRIVER_DEAD_ZONE)


def run(target, payload, battery_v, integral_limit=8000):
    """One ramp-hold-brake run. Lifts the sim's speed clamp (and sets the
    integral clamp) only for the run."""
    saved = drive_cmd.DRIVE_SPEED_LIMIT, B.VELOCITY_I_LIMIT
    drive_cmd.DRIVE_SPEED_LIMIT, B.VELOCITY_I_LIMIT = 5000, integral_limit
    try:
        return _run(target, payload, battery_v, integral_limit)
    finally:
        drive_cmd.DRIVE_SPEED_LIMIT, B.VELOCITY_I_LIMIT = saved


def _run(target, payload, battery_v, integral_limit):
    robot = B.Robot(payload)
    robot.model.actuator_gainprm[:, 0] *= battery_v / 12.5   # torque scales with voltage
    robot.reset(tilt_deg=0)
    for _ in range(400):                        # 2 s to settle
        robot.tick()

    def drive(cmd):
        robot.firmware.receive(f"$V,{round(cmd * 1000)},0#".encode())

    out = dict(target=target, fell=False, peak_pwm=0, cruise_pwm=0.0, lean=0.0, integral=0.0,
               speed=0.0, stop_m=0.0, brake_lean=0.0)
    cmd, tick, phase, hold_ticks, cruise = 0.0, 0, "up", 0, []
    stop_start = None
    while True:
        if tick % SEND_EVERY == 0:
            if phase == "up":
                cmd = min(target, cmd + ACCEL * SEND_EVERY * 0.005)
                if cmd >= target:
                    phase = "hold"
            elif phase == "down":
                cmd = max(0.0, cmd - BRAKE * SEND_EVERY * 0.005)
            drive(cmd)
        row = robot.tick()
        tick += 1
        pitch = robot.pitch_deg()
        pwm = max(abs(row["motor_left"]), abs(row["motor_right"]))
        out["peak_pwm"] = max(out["peak_pwm"], pwm)
        if abs(pitch) > 30:
            out["fell"] = True
            break
        if phase == "hold":
            hold_ticks += 1
            if hold_ticks > HOLD_S / 0.005 / 2:          # second half of the hold
                v = robot.data.qvel[0:2] @ robot.orientation()[0:2, 0]
                cruise.append((v, pwm, pitch, abs(robot.firmware.encoder_integral) / integral_limit))
            if hold_ticks >= HOLD_S / 0.005:
                phase, stop_start = "down", robot.data.qpos[:2].copy()
        elif phase == "down":
            out["brake_lean"] = max(out["brake_lean"], abs(pitch))
            v = robot.data.qvel[0:2] @ robot.orientation()[0:2, 0]
            if cmd == 0.0 and abs(v) < 0.02:
                break
            if tick > 40 / 0.005:
                break
    if cruise:
        n = len(cruise)
        out["speed"] = sum(c[0] for c in cruise) / n
        out["cruise_pwm"] = sum(c[1] for c in cruise) / n
        out["lean"] = sum(c[2] for c in cruise) / n
        out["integral"] = max(c[3] for c in cruise)
    if stop_start is not None and not out["fell"]:
        out["stop_m"] = float(((robot.data.qpos[:2] - stop_start) ** 2).sum() ** 0.5)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--payload", default="449,185",
                    help="grams,mm above the axle (default: Jetson stack 379 g at 180 mm + LiDAR and bracket)")
    ap.add_argument("--battery", type=float, default=12.5, help="pack voltage (the motor fit was at 12.5 V)")
    ap.add_argument("--speeds", default=",".join(map(str, SPEEDS)))
    ap.add_argument("--integral-limit", type=int, default=8000,
                    help="Velocity_PI's Encoder_Integral clamp (firmware: 8000)")
    args = ap.parse_args(argv)
    payload = tuple(float(x) for x in args.payload.split(","))
    speeds = [float(s) for s in args.speeds.split(",")]
    print(f"Payload {payload[0]:g} g at {payload[1]:g} mm, battery {args.battery:g} V. "
          f"Ramp {ACCEL} m/s/s, brake {BRAKE} m/s/s, PWM limit {B.PWM_MAX}, "
          f"speed-loop integral clamp {args.integral_limit}.\n")
    print(f"{'asked':>6} {'got':>6} {'cruise PWM':>11} {'left':>6} {'integral':>9} {'lean':>6} {'peak PWM':>9} "
          f"{'brake lean':>11} {'stop':>6}  verdict")
    best = None
    for s in speeds:
        r = run(s, payload, args.battery, args.integral_limit)
        left = headroom(r["cruise_pwm"])
        ok = (not r["fell"] and r["speed"] > 0.9 * s and left >= MIN_HEADROOM
              and r["peak_pwm"] < B.PWM_MAX and r["integral"] < MAX_INTEGRAL_USE)
        if r["fell"]:
            verdict = "FELL"
        elif r["integral"] >= MAX_INTEGRAL_USE:
            verdict = "speed loop's integral clamped" + ("" if r["speed"] > 0.9 * s else ", can't reach it")
        elif r["speed"] < 0.9 * s:
            verdict = "can't reach it"
        elif r["peak_pwm"] >= B.PWM_MAX:
            verdict = "PWM saturates"
        elif left < MIN_HEADROOM:
            verdict = "too little left to balance"
        else:
            verdict = "ok"
        if ok:
            best = s
        if r["fell"]:
            print(f"{s:6.2f} {'-':>6} {'-':>11} {'-':>6} {'-':>9} {'-':>6} {r['peak_pwm']:9.0f} "
                  f"{'-':>11} {'-':>6}  {verdict}")
            continue
        print(f"{s:6.2f} {r['speed']:6.2f} {r['cruise_pwm']:11.0f} {left:6.0%} {r['integral']:9.0%} {r['lean']:5.1f}° "
              f"{r['peak_pwm']:9.0f} {r['brake_lean']:10.1f}° {r['stop_m']:5.2f}m  {verdict}")
    print(f"\nFastest with at least {MIN_HEADROOM:.0%} PWM left for balancing and the integral "
          f"under {MAX_INTEGRAL_USE:.0%} of its clamp: "
          f"{best if best else 'none'} m/s (sim).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
