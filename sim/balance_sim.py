#!/usr/bin/env python3
"""Simulate the balance car in MuJoCo, balanced by a Python copy of the firmware.

    mjpython sim/balance_sim.py           3D viewer; drive from this terminal with
                                          the same keys as tools/drive.py
    python3 sim/balance_sim.py --check    no window: scripted drive, prints results
    python3 sim/balance_sim.py --check --log logs/sim.csv
                                          ... and save it like tools/log_robot.py does
    python3 sim/balance_sim.py --check --payload 350,180
                                          ... with 350 g bolted on 180 mm above the axle
    mjpython sim/balance_sim.py --payload 379,180
                                          the viewer with the Jetson payload (green box)

The robot model is sim/balance_car.xml. Every 5 ms (the MPU6050 interrupt rate)
Firmware.update() runs the same maths as HAL_GPIO_EXTI_Callback() in
firmware/APP/app_control.c in Normal (Standard) mode, so gains changed here
behave like gains changed in the C code. The sensors are idealised: the tilt
angle is the true angle, where the robot uses a Kalman filter.

In the viewer: Backspace resets the robot, Space pauses, Ctrl + right-drag on
the robot pushes it. The viewer needs mjpython on macOS (installed with mujoco).
"""
import asyncio
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).with_name("balance_car.xml")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from log_robot import COLUMNS           # telemetry columns, same as the real robot's
from drive_cmd import DriveCmd, EXIT   # copy of firmware/APP/drive_cmd.c ($V packets)

# g_newcarstate numbers (BSP/myenum.h), for telemetry
STATE_CODES = {"stop": 0, "forward": 1, "back": 2, "left": 3, "right": 4,
               "spin left": 5, "spin right": 6, "velocity": 14}
STATE_NAMES = {code: name for name, code in STATE_CODES.items()}

# ---- Firmware constants (file where each one lives) --------------------------
CONTROL_STEPS = 5                  # 5 ms loop = 5 physics steps (DEFAULT_MPU_HZ 200, mpu6050.c)
COUNTS_PER_REV = 4 * 11 * 30       # EncoderMultiples * Encoder_precision * Reduction_Ratio (app_motor.h)
GYRO_LSB_PER_DPS = 16.4            # MPU6050 raw gyro units at +/-2000 deg/s
GYRO_LSB_PER_RAD_S = 939.8         # the same per rad/s, as Get_Angle() divides (app_control.c)
PWM_PERIOD = 2880                  # TIM8 period (Core/Src/tim.c)
MOTOR_IGNORE_PULSE = 1300          # dead-zone compensation, PWM_Ignore() (app_motor.c)
PWM_MAX = 2600                     # PWM_Limit() in app_control.c
ANGLE_MAX = 40                     # Turn_Off(): motors off beyond +/-40 deg (app_mode.c, app_motor.c)
MID_ANGLE = 0                      # Set_Mid_Angle() for Normal mode
INTEGRAL_LIMIT = 10000             # Encoder_Integral clamp, Velocity_PI() (8000 until 2026-12-14)

# Normal-mode gains: Set_PID() and Set_control_speed() in APP/mode/app_mode.c
BALANCE_KP, BALANCE_KD = 27000, 150
BALANCE_GYRO_LPF = 0.24            # low-pass on the D term's gyro, 10 Hz (pid_control.c)
VELOCITY_KP, VELOCITY_KI = 13000, 65
TURN_KP, TURN_KD = 1700, 20
CAR_TARGET_VELOCITY = 30
CAR_TURN_AMPLITUDE_SPEED = 18

# ---- Hardware the firmware can't see ------------------------------------------
# The motor driver gives the motor nothing below this PWM. MEASURED: 1340 on
# free wheels (sim/fit_motor.py), 1352 balancing (sim/fit_body.py, both push
# tests). The firmware's MOTOR_IGNORE_PULSE (1300) jumps over most of it.
# (The sim brakes at PWM 0; the real driver coasts.)
DRIVER_DEAD_ZONE = 1350
# The robot sets the new PWM about 1.7 ms after reading its sensors (latency_us
# in the telemetry), so the old PWM still drives the first 2 ms of each tick.
CONTROL_LATENCY_STEPS = 2
# Sensor errors. Raw gyro reading while still: MEASURED 71 (robot lying
# still); the Kalman filter learns it, but Balance_PD() uses the raw gyro.
# Real tilt minus the accelerometer's tilt (how crooked the IMU sits): FITTED
# by sim/fit_body.py, -4.9 and -3.7 deg from the two push tests.
GYRO_BALANCE_OFFSET = 71
GYRO_TURN_OFFSET = 7.5             # turn gyro at rest: MEASURED (three logs, robot still)
TILT_OFFSET_DEG = -4.3


class Firmware:
    """Python copy of the 5 ms control loop in firmware/APP/app_control.c (Normal mode)."""

    def __init__(self):
        self.state = "stop"              # g_newcarstate, set by drive packets
        self.drive = DriveCmd()          # Jetson speed/turn commands, APP/drive_cmd.c
        self.encoder_bias = 0.0          # statics inside Velocity_PI()
        self.encoder_integral = 0.0
        self.gyro_filtered = 0.0         # static inside Balance_PD()

    def motors_off(self, angle):         # Turn_Off(), ignoring the battery check
        return angle < -40 or angle > ANGLE_MAX

    def balance_pd(self, angle, gyro):   # Balance_PD(), APP/PID/pid_control.c
        self.gyro_filtered += BALANCE_GYRO_LPF * (gyro - self.gyro_filtered)
        angle_bias = MID_ANGLE - angle
        gyro_bias = 0 - self.gyro_filtered
        return int(-BALANCE_KP / 100 * angle_bias - gyro_bias * BALANCE_KD / 100)

    def velocity_pi(self, encoder_left, encoder_right, angle):   # Velocity_PI()
        movement = {"forward": CAR_TARGET_VELOCITY, "back": -CAR_TARGET_VELOCITY}.get(self.state, 0)
        if self.state == "velocity":
            movement = self.drive.speed_counts()
        encoder_least = 0 - (encoder_left + encoder_right)
        self.encoder_bias *= 0.84                    # first-order low-pass filter
        self.encoder_bias += encoder_least * 0.16
        self.encoder_integral += self.encoder_bias   # integrate to get position
        self.encoder_integral += movement            # driving = moving the target
        self.encoder_integral = max(-INTEGRAL_LIMIT, min(INTEGRAL_LIMIT, self.encoder_integral))
        velocity = (-self.encoder_bias * VELOCITY_KP / 100
                    - self.encoder_integral * VELOCITY_KI / 100)
        if self.motors_off(angle):
            self.encoder_integral = 0
        return int(velocity)

    def turn_pd(self, gyro, angle):                  # Turn_PD()
        if self.state == "velocity":                 # Jetson command: turn-rate loop
            return self.drive.turn_push(gyro, int(self.motors_off(angle)))
        turn_target = {"left": -CAR_TURN_AMPLITUDE_SPEED, "right": CAR_TURN_AMPLITUDE_SPEED,
                       "spin left": -50, "spin right": 50}.get(self.state, 0)
        kd = TURN_KD if self.state in ("forward", "back") else 0   # myTurn_Kd = 0
        return int(turn_target * TURN_KP / 100 + gyro * kd / 100)

    def update(self, angle, gyro_balance, gyro_turn, encoder_left, encoder_right):
        """One tick of HAL_GPIO_EXTI_Callback(). Returns (left, right) PWM."""
        if self.drive.tick() == EXIT and self.state == "velocity":   # DriveCmd_Tick(): time out
            self.state = "stop"
        if self.drive.active():                      # every tick: Protocol() may run a key late
            self.state = "velocity"
        # Kept on self so telemetry can report them, like the firmware's locals/globals.
        self.balance_pwm = balance_pwm = self.balance_pd(angle, gyro_balance)
        self.velocity_pwm = velocity_pwm = self.velocity_pi(encoder_left, encoder_right, angle)
        self.turn_pwm = turn_pwm = self.turn_pd(gyro_turn, angle)
        motor_left = balance_pwm + velocity_pwm + turn_pwm
        motor_right = balance_pwm + velocity_pwm - turn_pwm
        self.motor_left = motor_left = max(-PWM_MAX, min(PWM_MAX, pwm_ignore(motor_left)))
        self.motor_right = motor_right = max(-PWM_MAX, min(PWM_MAX, pwm_ignore(motor_right)))
        if self.motors_off(angle):
            return 0, 0
        return motor_left, motor_right

    def receive(self, packet):
        """One packet from Bluetooth or USB: deal_packet_byte() then Protocol()
        (app_bluetooth.c). The sim is always in Standard mode."""
        if self.drive.on_packet(packet, accept_velocity=True):   # "$V,..." from the Jetson
            return
        state = parse_packet(packet)                 # any other packet sets the state
        if state:
            self.state = state


def pwm_ignore(pulse):                               # PWM_Ignore(), APP/app_motor.c
    if pulse > 0:
        return pulse + MOTOR_IGNORE_PULSE
    if pulse < 0:
        return pulse - MOTOR_IGNORE_PULSE
    return pulse


def parse_packet(packet):
    """Drive state from a "$1,0,0,0,0,0,0,0,0,0#" packet, like Protocol() in app_bluetooth.c."""
    text = packet.decode(errors="ignore")
    if len(text) < 21 or not text.startswith("$"):
        return None
    state = {"1": "forward", "2": "back", "3": "left", "4": "right"}.get(text[1], "stop")
    return {"1": "spin left", "2": "spin right"}.get(text[3], state)


class Kalman:
    """Python copy of KF_X() in firmware/APP/KF/KF.c, the tilt the firmware balances
    on (GET_Angle_Way 2). State: tilt and the gyro's offset, rad and rad/s. Mostly
    integrates the gyro; pulls towards the accelerometer's tilt over ~1.5 s once
    settled (about 10 s after the first KEY1 press, when the 5 ms loop starts)."""
    TS, Q, R = 0.005, 1e-10, 1e-4
    A = np.array([[1, -TS], [0, 1]])

    def __init__(self, tilt=0.0, gyro_offset=0.0, age=0):
        """age: loop ticks the filter has run (its gain shrinks as it settles)."""
        self.x = np.array([tilt, gyro_offset])
        self.p = np.eye(2)                              # where the firmware starts
        for _ in range(min(age, 4000)):                 # settled after ~2000
            self.p = self.covariance(self.p)[0]

    def covariance(self, p):
        p_minus = self.A @ p @ self.A.T + self.Q * np.eye(2)
        gain = p_minus[:, 0] / (p_minus[0, 0] + self.R)
        return (np.eye(2) - np.outer(gain, [1, 0])) @ p_minus, gain

    def update(self, accel_y, accel_z, rate):
        """KF_X(acce_Y, acce_Z, gyro): rate = -gyro_x = Gyro_Balance / 939.8, rad/s."""
        x_minus = self.A @ self.x + [self.TS * rate, 0]
        self.p, gain = self.covariance(self.p)
        self.x = x_minus + gain * (math.atan2(-accel_y, accel_z) - x_minus[0])
        return self.x[0]


class Robot:
    """The MuJoCo model plus the hardware between it and the firmware:
    IMU (through the firmware's Kalman filter) and encoders in firmware
    units, and the motor driver."""

    def __init__(self, payload=None, drivetrain=None, scene=None, assets=None):
        """payload: (grams, mm above the axle) bolted on top, e.g. the Jetson + camera.
        drivetrain: dict of the hardware effects in build_model(); None = the plain model.
        scene: MJCF put in the worldbody beside the robot (walls, people; sim/sim_world.py).
        assets: MJCF put in an <asset> section (meshes and textures the scene uses)."""
        self.model = build_model(drivetrain, payload, scene, assets)
        self.data = mujoco.MjData(self.model)
        if payload and not (drivetrain and drivetrain.get("mount_hz")):
            add_payload(self.model, payload[0] / 1000, payload[1] / 1000)
        # The encoders sit on the motor shafts, so with gearbox play they read the rotors.
        self.encoder_joints = ("left_rotor", "right_rotor") if drivetrain else ("left_wheel", "right_wheel")
        self.firmware = Firmware()
        self.reset()

    def reset(self, tilt_deg=0.0, filter_age=4000):
        """Stand still at tilt_deg (true tilt). filter_age: ticks since the first
        KEY1 press, which sets how settled the Kalman filter is."""
        mujoco.mj_resetData(self.model, self.data)
        half = math.radians(tilt_deg) / 2           # lean forward about the axle
        self.data.qpos[3:7] = [math.cos(half), 0, math.sin(half), 0]
        mujoco.mj_forward(self.model, self.data)
        self.firmware = Firmware()
        self.kalman = Kalman(math.radians(tilt_deg - TILT_OFFSET_DEG),
                             GYRO_BALANCE_OFFSET / GYRO_LSB_PER_RAD_S, filter_age)
        self.counts = self.encoder_counts()
        self.ticks = 0

    def imu_accel(self):
        """Accelerometer in the firmware's axes (Accel_Y, Accel_Z), m/s^2, with the
        IMU sitting TILT_OFFSET_DEG crooked: atan2(-y, z) is the tilt it reports."""
        f = self.data.sensor("accel").data                  # robot frame: x forward, z up
        c, s = math.cos(math.radians(TILT_OFFSET_DEG)), math.sin(math.radians(TILT_OFFSET_DEG))
        return f[0] * c + f[2] * s, f[2] * c - f[0] * s

    def orientation(self):
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, self.data.sensor("orientation").data)
        return rot.reshape(3, 3)

    def pitch_deg(self):
        """Forward tilt in degrees (Angle_Balance: forward positive)."""
        rot = self.orientation()
        return math.degrees(math.atan2(-rot[2, 0], rot[2, 2]))

    def heading_deg(self):
        rot = self.orientation()
        return math.degrees(math.atan2(rot[1, 0], rot[0, 0]))

    def encoder_counts(self):
        # From the joint positions, not the sensors: after mj_step those are 1 ms old.
        return [math.floor(self.data.joint(name).qpos[0] / (2 * math.pi) * COUNTS_PER_REV)
                for name in self.encoder_joints]

    def tick(self):
        """Read sensors, run the firmware once, then simulate 5 ms.
        Returns the telemetry row the real robot would send (see COLUMNS)."""
        gyro = self.data.qvel[3:6]   # rad/s, robot frame: what the gyro reads now (the sensor lags 1 ms)
        gyro_balance = (math.degrees(gyro[1]) * GYRO_LSB_PER_DPS    # pitch rate, forward +
                        + GYRO_BALANCE_OFFSET)
        gyro_turn = (math.degrees(gyro[2]) * GYRO_LSB_PER_DPS        # yaw rate, left turn +
                     + GYRO_TURN_OFFSET)
        counts = self.encoder_counts()
        encoder = [now - before for now, before in zip(counts, self.counts)]
        self.counts = counts
        angle = math.degrees(self.kalman.update(                      # Angle_Balance
            *self.imu_accel(), gyro_balance / GYRO_LSB_PER_RAD_S))
        firmware = self.firmware
        pwm = firmware.update(angle, gyro_balance, gyro_turn, *encoder)
        new_ctrl = [motor_driver(p) for p in pwm]
        for step in range(CONTROL_STEPS):
            if step == CONTROL_LATENCY_STEPS:
                self.data.ctrl[:] = new_ctrl
            mujoco.mj_step(self.model, self.data)
        self.ticks += 1
        return dict(zip(COLUMNS, [
            self.ticks, STATE_CODES[firmware.state], int(firmware.motors_off(angle)),
            int(angle * 100), int(gyro_balance), int(gyro_turn), *encoder,
            firmware.balance_pwm, firmware.velocity_pwm, firmware.turn_pwm,
            firmware.motor_left, firmware.motor_right,
            12000,   # battery: the model's motors are rated at 12 V
            0,       # latency: the sim computes instantly
            firmware.drive.cmd_speed(), firmware.drive.cmd_turn(), firmware.drive.latched(),
            0,       # ultrasonic: the model has no range sensor yet (0 = no reading)
            0,       # ultrasonic stop: off, as on a robot with no sensor plugged in
        ]))


PAYLOAD_SIZE = (.103, .0905, .05)       # the Jetson kit on its stock base, in its case
CHASSIS_TOP = .138                       # top of the chassis box above the axle (balance_car.xml)


def build_model(drivetrain=None, payload=None, scene=None, assets=None):
    """The MuJoCo model, plus hardware effects the plain model leaves out, which
    the robot's 8-19 Hz shakes with the Jetson on point to (drivetrain dict, all
    optional; sim/fit_drivetrain.py fits them to the robot's logs):

      backlash_deg      total gearbox play, at the wheel. The motor (and its
                        encoder) is a separate rotor joint, joined to the wheel
                        by a tendon spring with this dead band.
      gear_stiffness    N*m/rad of that spring once the play is taken up
      gear_damping      N*m*s/rad, the same
      motor_lag_ms      the motor's current lags the PWM (winding inductance)
      mount_hz          the payload rocks on its mount (case, mast) at this
                        frequency, as its own body on a sprung hinge at the
                        chassis top. Needs payload.
      mount_zeta        that hinge's damping ratio

    scene: MJCF elements added to the worldbody (walls, obstacles, people).
    assets: MJCF elements for an extra <asset> section (absolute file paths).
    """
    if not drivetrain and not scene:
        return mujoco.MjModel.from_xml_path(str(MODEL))
    xml = MODEL.read_text().replace('meshdir="meshes"', f'meshdir="{MODEL.parent / "meshes"}"')
    if scene:
        xml = xml.replace('<body name="chassis"', scene + '\n    <body name="chassis"', 1)
    if assets:
        xml = xml.replace("<worldbody>", f"<asset>\n{assets}\n  </asset>\n\n  <worldbody>", 1)
    if not drivetrain:
        return mujoco.MjModel.from_xml_string(xml)
    dt = {**dict(backlash_deg=0.0, gear_stiffness=30.0, gear_damping=0.02, motor_lag_ms=0.0,
                 mount_hz=0.0, mount_zeta=0.1), **drivetrain}
    gear = 'armature="1.27e-3" damping="2.09e-3" frictionloss=".0173"'
    xml = xml.replace(f'<joint type="hinge" axis="0 1 0" {gear}/>',
                      '<joint type="hinge" axis="0 1 0"/>\n    </default>\n'
                      f'    <default class="rotor">\n      <joint type="hinge" axis="0 1 0" {gear}/>')
    extra = ""
    for side, y in (("left", .064), ("right", -.064)):
        extra += (f'<body name="{side}_rotor" pos="0 {y} 0"><joint name="{side}_rotor" class="rotor"/>'
                  '<inertial pos="0 0 0" mass="1e-3" diaginertia="1e-8 1e-8 1e-8"/></body>\n')
    if dt["mount_hz"]:
        mass, height = payload[0] / 1000, payload[1] / 1000
        lx, ly, lz = PAYLOAD_SIZE
        arm = height - CHASSIS_TOP
        pitch_inertia = mass / 12 * (lx**2 + lz**2) + mass * arm**2    # about the hinge
        k = pitch_inertia * (2 * math.pi * dt["mount_hz"]) ** 2
        c = 2 * dt["mount_zeta"] * math.sqrt(k * pitch_inertia)
        extra += (f'<body name="payload" pos="0 0 {CHASSIS_TOP}">'
                  f'<joint name="mount" type="hinge" axis="0 1 0" stiffness="{k}" damping="{c}"/>'
                  f'<inertial pos="0 0 {arm}" mass="{mass}" diaginertia="'
                  f'{mass / 12 * (ly**2 + lz**2)} {mass / 12 * (lx**2 + lz**2)} {mass / 12 * (lx**2 + ly**2)}"/>'
                  '</body>\n')
    xml = xml.replace('<body name="left_wheel"', extra + '      <body name="left_wheel"', 1)
    play = math.radians(dt["backlash_deg"]) / 2
    tendons = "".join(
        f'<fixed name="{side}_gear" springlength="{-play} {play}" stiffness="{dt["gear_stiffness"]}" '
        f'damping="{dt["gear_damping"]}"><joint joint="{side}_wheel" coef="1"/>'
        f'<joint joint="{side}_rotor" coef="-1"/></fixed>' for side in ("left", "right"))
    xml = xml.replace("<actuator>", f"<tendon>{tendons}</tendon>\n  <actuator>")
    lag = f'dyntype="filter" dynprm="{dt["motor_lag_ms"] / 1000}" ' if dt["motor_lag_ms"] else ""
    for side in ("left", "right"):
        xml = xml.replace(f'joint="{side}_wheel" ctrlrange', f'joint="{side}_rotor" {lag}ctrlrange')
    return mujoco.MjModel.from_xml_string(xml)


def add_payload(model, mass, height, size=PAYLOAD_SIZE):
    """Fix a solid box of `mass` kg, centred `height` m above the axle, to the chassis.
    The default size is the Jetson kit on its stock base, in its case."""
    add_box(model, mass, (0, 0, height), size)


def add_box(model, mass, pos, size):
    """Fix a solid box of `mass` kg, centred at pos (m, chassis frame: x forward,
    z up from the axle), full size (x, y, z) m, rigidly to the chassis."""
    body = model.body("chassis").id
    m0, c0, i0 = model.body_mass[body], model.body_ipos[body].copy(), model.body_inertia[body].copy()
    c1 = np.array(pos, float)
    lx, ly, lz = size
    i1 = mass / 12 * np.array([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2])
    total = m0 + mass
    com = (m0 * c0 + mass * c1) / total

    def about_com(inertia, m, pos):     # parallel axis (diagonal terms only)
        d = pos - com
        return inertia + m * np.array([d[1]**2 + d[2]**2, d[0]**2 + d[2]**2, d[0]**2 + d[1]**2])

    model.body_mass[body] = total
    model.body_ipos[body] = com
    model.body_inertia[body] = about_com(i0, m0, c0) + about_com(i1, mass, c1)
    mujoco.mj_setConst(model, mujoco.MjData(model))


def motor_driver(pwm):
    """PWM count -> duty cycle the motor effectively sees, after the driver's dead zone."""
    effective = max(abs(pwm) - DRIVER_DEAD_ZONE, 0) / (PWM_PERIOD - DRIVER_DEAD_ZONE)
    return math.copysign(effective, pwm)


# ---- Scripted check (no window) ----------------------------------------------

def write_log(rows, path):
    """Save telemetry rows as CSV, every tick like the firmware (TELEMETRY_EVERY 1)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as out:
        out.write(",".join(COLUMNS) + "\n")
        for row in rows:
            out.write(",".join(str(row[c]) for c in COLUMNS) + "\n")


def check(log_path=None, payload=None):
    robot = Robot(payload)
    robot.reset(tilt_deg=5)
    rows = []
    plan = [("stop", 3.0), ("forward", 3.0), ("stop", 3.0), ("right", 0.5), ("stop", 2.0),
            ("back", 2.0), ("stop", 3.0), ("spin left", 1.0), ("stop", 2.0)]
    if payload:
        print(f"Payload: {payload[0]:g} g, {payload[1]:g} mm above the axle.")
    print("Starts leaning 5 deg forward, then follows this script:\n")
    print(f"{'command':<11}{'secs':>5}{'max tilt':>10}{'speed':>11}{'turned':>9}{'moved':>9}")
    ok = True
    for state, secs in plan:
        robot.firmware.state = state
        start_xy = robot.data.qpos[:2].copy()
        start_heading = heading = robot.heading_deg()
        turned = max_tilt = 0.0
        for _ in range(round(secs / 0.005)):
            rows.append(robot.tick())
            max_tilt = max(max_tilt, abs(robot.pitch_deg()))
            new = robot.heading_deg()
            turned += (new - heading + 180) % 360 - 180       # unwrap
            heading = new
        speed = robot.data.qvel[0:2] @ robot.orientation()[0:2, 0]   # along heading
        moved = np.linalg.norm(robot.data.qpos[:2] - start_xy)
        print(f"{state:<11}{secs:>5.1f}{max_tilt:>8.1f} deg{speed:>7.2f} m/s{turned:>7.0f} deg"
              f"{moved:>7.2f} m")
        ok &= max_tilt < 30
    print("\nBalanced the whole time." if ok else "\nFELL OVER (tilt went past 30 deg).")
    if log_path:
        write_log(rows, log_path)
        print(f"Saved {log_path}")
    return 0 if ok else 1


# ---- Viewer + keyboard -------------------------------------------------------

async def run_viewer(payload=None, robot=None, boxes=()):
    """robot: a prebuilt Robot (default: Robot(payload)). boxes: things to draw
    on the chassis, each (centre (x, y, z) m, full size m, rgba), chassis frame."""
    import mujoco.viewer
    from drive import control_loop      # same keys, packets and hold-to-drive as the robot

    import queue

    robot = robot or Robot(payload)
    if payload and not boxes:            # its mass is in the chassis: draw it
        boxes = [((0, 0, payload[1] / 1000), PAYLOAD_SIZE, (.2, .6, .3, 1))]
    model, data = robot.model, robot.data
    keys = asyncio.current_task()
    window_keys = queue.Queue()             # keys typed into the 3D window
    glfw_keys = {265: "UP", 264: "DOWN", 263: "LEFT", 262: "RIGHT",
                 44: ",", 46: ".", 32: " ", 88: "x"}

    def on_window_key(keycode):             # runs in the viewer's thread
        if keycode in glfw_keys:
            window_keys.put(glfw_keys[keycode])

    async def send(packet):
        robot.firmware.receive(packet)

    async def physics():
        with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False,
                                          key_callback=on_window_key) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("chassis").id
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.9, -20, 135
            start, last_time = time.perf_counter(), 0.0
            while viewer.is_running():
                if data.time < last_time:              # Backspace in the viewer
                    state = robot.firmware.state
                    robot.reset()
                    robot.firmware.state = state
                    start = time.perf_counter()
                with viewer.lock():
                    while data.time < time.perf_counter() - start:   # keep up with the clock
                        robot.tick()
                last_time = data.time
                chassis = data.body("chassis")
                rot = chassis.xmat.reshape(3, 3)
                viewer.user_scn.ngeom = len(boxes)
                for geom, (centre, size, rgba) in zip(viewer.user_scn.geoms, boxes):
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, np.array(size) / 2,
                                        chassis.xpos + rot @ np.array(centre), chassis.xmat,
                                        np.array(rgba, np.float32))
                viewer.sync()
                await asyncio.sleep(0.01)
        keys.cancel()                                  # window closed: stop reading keys

    sim = asyncio.create_task(physics())
    try:
        await control_loop(send, hint="Type the keys into this terminal or the 3D window, "
                                      "whichever has focus.", more_keys=window_keys)
    except asyncio.CancelledError:
        pass
    sim.cancel()


if __name__ == "__main__":
    def option(name):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None
    payload = option("--payload")
    payload = payload and tuple(float(v) for v in payload.split(","))
    if "--check" in sys.argv:
        sys.exit(check(option("--log"), payload))
    asyncio.run(run_viewer(payload))
