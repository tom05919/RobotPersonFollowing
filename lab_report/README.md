# Lab report source material: beacon-free person following on a balancing robot

Compiled on 2026-12-20 from every chat session about this project, the git
history, the `docs/` notes and the logs on this Mac. It is raw material for
the report, not the report: facts, numbers, reasons, problems and media, in
order.

- **Dates are local (US Eastern).** The chat logs are in UTC; evening work
  shows up there as the next day.
- **Where numbers come from.** "Measured" means robot data, "sim" means
  simulation, and "reported" means a number stated in a session that I didn't
  recompute. Most numbers below were reported in a session and checked there
  against logs.
- **Media:** everything referenced is in [`media/`](media/). The index is at
  the end.

## 0. Sources and gaps

| Source | Span | What it covers |
|---|---|---|
| Claude session "Yahboom self-balancing robot setup" | Nov 18 to Dec 2 | Toolchain, flashing, Bluetooth and USB driving, the MuJoCo twin, motor and push fits, Kalman port |
| Claude sessions "Camera and Jetson Nano enclosures" (2) | Nov 24 to 27 | CAD for the camera, mast and Jetson case |
| Claude session "Carlab perception stack" (+ side chat) | Nov 25 to Dec 1 | Goals, drive interface design, Jetson setup, YOLO, Milestone 1, test day, first follow app fixes |
| Claude session "Robot self-balancing PID tuning" | Dec 1 to 15 | Balance retune with the Jetson on top, battery placement and riser, speed clamp |
| Claude session "Advanced robot tracking algorithms" (+ side chat) | Dec 2 to 15 | Plan from two papers, Ty's PRs, LiDAR, realistic sim, OSNet, every robot test from Dec 6 to 14 |
| Codex (GPT) sessions | Dec 12 to 15 | Hybrid steering, RMP weight tuning, close-pass and U-turn work, flashing the clamp firmware |
| Git | 159 commits: Tom 117, Claude 49 (Ty's W-series branches), Ty 40+1 | What landed when |
| `docs/` | 11 notes + specs and plans | Measured results, written at the time |

**Not available:**
- Ty's own chats, if he used an assistant. His work shows only through his
  commits, PRs and the service he ran on the Jetson.
- Anything done by hand that never reached a chat or a commit.
- One replay video from Dec 15 (`replay_145402.mp4`), which was in a scratch
  folder that has since been cleared.

## 1. Goal and final system

**Goal (Tom, Nov 25):**
1. Detect people on the Jetson.
2. In a web page, click the person to follow.
3. Keep following when they disappear. For example, if they go round a
   corner, go to the corner and look.
4. Avoid obstacles and plan another route instead of stopping.
5. Stretch goal: if the person jumps over the robot, turn round and find them
   behind it.

On Dec 2 this became a research question, in the plan
`docs/superpowers/specs/2026-12-02-beacon-free-following-and-search-plan.md`:
*how much of a beacon-based leader-follower's robustness can a map-based
estimate of the target plus active search win back without the beacon?*

**Hardware at the end:**
- Robot: Yahboom STM32F103 two-wheel balancing robot.
- Compute: Jetson Orin Nano Super 8 GB, JetPack 7.2, 25 W mode.
- Camera: ELP USB camera (no depth) on a printed mast.
- LiDAR: LD19 2D LiDAR.
- Ultrasonic sensor, facing forward.
- Battery pack for the Jetson.
- Total mass: 1636 g on Dec 14 (measured). The bare robot was 953 g.

**Software at the end:**
- **STM32 firmware:**
  - balance (PD), speed (PI) and turn-rate loops at 200 Hz;
  - `$V` speed and turn commands from the Jetson, with a 0.3 s timeout.
- **Jetson pipeline:**
  - YOLO26n, then BoT-SORT, then OSNet-AIN looks and an online "you vs
    them" classifier (identity);
  - a person Kalman filter fusing the camera bearing with LiDAR leg range;
  - a 5 cm LiDAR occupancy map;
  - a goal ladder: follow, predict, trail, search, stop;
  - A* plus Riemannian Motion Policies (RMPs), with direct steering when
    the path is clear;
  - a safety gate.
- **Speed and access:** about 15 to 16 Hz on the robot, served as a
  password-protected web page.

## 2. Timeline

| Date | Milestone | Problems met |
|---|---|---|
| Nov 18 | GCC build of Yahboom firmware on the Mac, first flash from the Mac | Mac didn't see the board (needed USB-A adapter, WCH CH34x driver); bootloader handshake timing |
| Nov 24 | Drive from Mac over Bluetooth and USB (hold-to-move keys); turn per tap 90° → 45° | Robot spun instead of balancing (wheels pick a mode before KEY1); bleak in wrong Python |
| Nov 24 | MuJoCo twin from a URDF, firmware's 5 ms loop copied line by line | The URDF's `base_link.STL` was someone else's robot |
| Nov 24-27 | CAD: camera housing, 127 mm mast, Jetson case | First case didn't fit (sized for bare board, not stock base) |
| Nov 25 | 5 ms telemetry, motor test, two push tests, sim fitted; Kalman filter ported | Flashes failing at random (flaky USB link) |
| Nov 25 | Jetson set up over Tailscale; YOLO26n-seg live at 16-17 fps | Campus Wi-Fi blocks device-to-device; NVIDIA JPEG decoder too slow |
| Nov 26 | Milestone 1 code: `$V` packet, turn-rate loop, stop latch, `link.py`, follow app, web page | CH340 driver missing on the Jetson; port open resets the STM32 |
| Nov 26 | **Test day: the Jetson drives the robot.** 9 of 10 step-test steps pass | Jetson USB-C is device-only; robot spun again (mode menu) |
| Nov 27-Dec 1 | First follow tests; `TargetLock` (follow the person, not the ID), lean-corrected distance | Legs boxed as extra people; new IDs → stall; lean ruined distance |
| Dec 1-2 | Balance retuned for the 379 g payload: final Kp 27000, Kd 150 + 10 Hz gyro filter, speed loop 13000/65, dead zone 1300 | 18.5 Hz shake; sim couldn't reproduce it; the dead zone of 1400 that the sim favoured was the cause |
| Dec 2 | Plan from ETH leader-following + RPF-Search; GitHub repo | |
| Dec 2-3 | Ty's W0-W13 PRs (LD19 driver, map, person filter, A*, RMP, search, safety, sim harness) merged | |
| Dec 6 | LD19 on the robot; first stack test | LiDAR read 90° then 180° off; Jetson rebooted (power) |
| Dec 9 | Battery placement study, printed riser; Ty's always-on web service | |
| Dec 9-10 | Range-drift fix; **realistic sim: real YOLO on rendered people** | Sim had leaked true range and identity |
| Dec 10 | Crossing identity switch and goal jitter fixed in sim (15/15) | |
| Dec 11 | Stack drives the real robot; OSNet replaces colour; online classifier | Still mistakes people; 6 Hz loop; spin at Follow start; losing person up close |
| Dec 11 night | Camera exposure, timestamps, goal hysteresis, camera-bearing/LiDAR-range fusion, measurement logging | Robot's own frame seen by LiDAR as a wall; goal behind robot when close |
| Dec 12 | Hybrid steering (direct when clear), RMP weights tuned; frame rate PR 28 | |
| Dec 12-13 | Combined A* (median 30 → 9.5 ms on Jetson) | |
| Dec 13 | **15.4 Hz while driving; 72 m drive, every re-find the right person** | Search froze the loop 0.4 s every second; Jetson lost power |
| Dec 13 | Search-stall fix; close-pass search (PR 30 + rear-first) | U-shaped corner stall |
| Dec 14 | Camera confirmation for Follow; PR 32 (estimate runaway); leg-guided close-loss look; 1.5× fusion limit; 90 s search; turn along route; trash-can fix | Furniture taken as legs; stuck on a wall; trash can taken as the person |
| Dec 14 | Speed integral clamp 8000 → 10000 (top speed 0.62 → about 0.65-0.69 m/s) | Rough above 0.5 m/s |
| Dec 14-15 | Close-pass direction fix (Codex) deployed; Dec 15 runs (the longest 89 s, top 0.69 m/s) | |

## 3. Bring-up: toolchain, flashing, first driving (Nov 18-24)

**Why change firmware at all:** the final goal was Jetson control of speed
and steering, which needed new firmware, so the project needed its own build.

- **Toolchain.** Yahboom's tools are Windows-only (Keil, FlyMCU). The download
  also had a STM32CubeIDE (HAL) version, which builds with GCC. Setup:
  - Arm GCC 15.3, a Makefile, `stm32flash`, VS Code tasks (build, flash,
    serial monitor);
  - the build is within 0.2% of Yahboom's code size;
  - six files with GBK-encoded comments converted to UTF-8, with a
    byte-identical binary.
- **Problems getting connected:**
  - The Mac saw nothing on USB-C; it needed a USB-A adapter.
  - The board's CH340K (`1a86:7522`) has no macOS driver. Installed WCH's
    DriverKit driver (Tom approved it in System Settings).
  - The bootloader timed out on all four DTR/RTS sequences. The schematic
    (transistors Q4 and Q5 on RESET and BOOT0) gave `rts,-dtr,dtr`, plus a
    100 ms pause after releasing reset.
  - The shipped firmware was backed up (it matches neither of Yahboom's
    downloads); `make restore` puts it back.
- **Driving from the Mac** (`tools/drive.py`):
  - The USB port was fed into the same parser as Bluetooth (about 25 lines).
  - The BLE module is `YahBoom_BL`, characteristic FFE1.
  - Terminals don't report key releases, so hold-to-move uses key-repeat
    timing: stop about 0.1 s after release, a tap moves about 0.5 s. Arrow
    keys, because a held a, s or e opens macOS's accent menu.
  - Turn per tap was about 90°. `Car_Turn_Amplitude_speed` 36 → 18 gave
    about 45°.
- **Recurring gotcha:** with no OLED fitted, turning the wheels before the
  first KEY1 press silently picks another mode (line following spins in
  place). It caused "the robot spins" twice (Nov 24, Nov 26) and again Dec 1.
  **Fix (Dec 1):** firmware locked to Standard mode.

## 4. The simulation and how it evolved

Figure: [`media/00_sim_evolution_strip.jpg`](media/00_sim_evolution_strip.jpg)
(one frame per stage).

### Stage 1 (Nov 24): a digital twin of the balance controller

- **Model:**
  - Yahboom publishes no CAD for this kit. The URDF `STM32-V2-V1.SLDASM` came
    from a student's ROS 2 repo.
  - Its `base_link.STL` was another robot
    ([`media/from_chats/1124_sim_wrong_urdf_mesh_was_another_robot.jpg`](media/from_chats/1124_sim_wrong_urdf_mesh_was_another_robot.jpg)).
    `base_link2.STL` is Yahboom's body, decimated to 25k triangles.
  - Physical numbers from Yahboom's MATLAB LQR script: 1.0 kg, wheel radius
    0.0336 m, track 0.1612 m, centre of mass 38 mm.
- **Controller:** `sim/balance_sim.py` copies the firmware's 5 ms loop line
  by line: balance PD, speed PI, turn PD, dead-zone jump, PWM limits, 40°
  cut-off.
- **First checks (sim vs robot):**
  - forward 0.48 m/s, which is exactly the firmware's speed target;
  - turn tap 54° vs about 45° by eye;
  - old turn speed 128° vs about 90°.

### Stage 2 (Nov 25): fitted to measurements

1. **Telemetry.**
   - Non-blocking CSV every 10 ms, later every 5 ms tick at 230400 baud.
   - The loop takes 1.7 ms of its 5 ms (±5 µs).
   - Gyro offset at rest: 71 raw, about 4.4°/s.
2. **Mass:** 953 g (measured).
3. **Motor test** (`make flash-motor-test`, wheels in the air), fitted with
   `sim/fit_motor.py`:
   - dead zone 1340 of 2880 PWM;
   - top speed 325 rpm;
   - spin-up 95 ms;
   - rotor inertia 1.27e-3 kg·m², 4× the guess;
   - friction 0.017 N·m;
   - left and right within 3%;
   - MuJoCo then within 7 rpm.

   Figure: [`media/01_sim_model_and_fit/motor_test_1_fit.png`](media/01_sim_model_and_fit/motor_test_1_fit.png).
4. **Push tests**, fitted with `sim/fit_body.py`. Every 0.1-0.2 s the sim
   starts in the robot's logged state and plays the robot's own PWM for
   0.3 s; stretches with a hand on the robot are dropped.
   - push_1: 162 s, 18 lines dropped of 32,421.
   - push_2: 74 s, until the cable was tugged out.
   - Prediction error, current model → fitted: 3.46 / 1.21 → 0.39 / 0.37
     (push_1 fit) and 0.99 / 0.46 (push_2 fit). Errors on the recording a
     fit didn't see are still 2.5-6× better.
   - **The fits agree on:** dead zone under load 1352, centre of mass
     42-45 mm, filtered tilt about 4° off true.
   - **They disagree on:** pitch inertia and motor torque (0.3-0.5× the
     datasheet), so those were not used.
5. **Kalman filter port.** Yahboom's `KF_X()` was ported to Python and
   checked against the compiled C: equal to 0.0001°.
   - It mostly integrates the gyro, with a slow accelerometer correction
     (about 1.5 s).

**Limit found:** standing still doesn't match.

| Standing still | Robot | Sim |
|---|---|---|
| Motion | smooth sway at 0.8 Hz | sticks, then lurches, at 0.3 Hz |
| Tilt swing | 0.73° | 1.21° |
| Travel | 2.3 cm | 8.2 cm |

The low-speed friction and dead-zone model is wrong. This later mattered
(section 5).

Figures: [`media/01_sim_model_and_fit/`](media/01_sim_model_and_fit/), with
captions and tables in `docs/figures/sim_fit/README.md`.

### Stage 3 (Nov 26-28): the Jetson interface and the follow app in the sim

- **Drive command:** the sim mirrors the firmware's `$V` command and
  turn-rate loop, so `jetson/link.py` drives the sim or the robot through the
  same calls.
- **`sim/check_follow.py`:** 13 scenarios. The follow app's own logic runs
  through a camera that tilts with the robot.
  - Detections were synthetic boxes with fake colour histograms.
  - The old app failed 10 of 12; the new `TargetLock` app passed 12/12, and
    108 runs never lost or switched person.
- **Found in the sim:** a 6° lean turned 2.4 m into 6.7 m of estimated
  distance.

### Stage 4 (Dec 1-9): payload, drivetrain, LiDAR and battery

- **Payload and drivetrain:**
  - `--payload 379,180` models the Jetson payload.
  - `fit_drivetrain.py` added gearbox play, drivetrain softness, motor lag
    and payload flex. It still couldn't reproduce the robot's shakes (see
    section 5).
- **LD19 over the Jetson vent** (Dec 4): speed tracking and push recovery
  unchanged, so no retune predicted.
  [`media/01_sim_model_and_fit/1204_lidar_over_vent_pid_comparison.png`](media/01_sim_model_and_fit/1204_lidar_over_vent_pid_comparison.png).
- **Battery placement** (`sim/check_battery_spots.py`), see section 9.

### Stage 5 (Dec 2): rooms, a simulated LiDAR and an ablation harness (Ty's W2 and W13)

- **Scenes:** rooms with walls; a simulated LD19 with noise; people as simple
  shapes.
- **`sim/evaluate.py`:** an ablation table across scenes and controller
  conditions:
  - condition 1 = the camera-only app;
  - conditions 2-5 = the stack, adding prediction, map and avoidance, simple
    search and frontier search;
  - `N+beacon` adds a simulated RF beacon.
- **Its flaw:** detections came from ground truth (true range, an identity
  "likeness" that always separates people). So it couldn't show identity or
  range errors.

Results from `logs/complex-following/evaluation.json` (Dec 2, commit
57fe319), successes:

| Condition | Successes | Identity switches | branch-room | bystander | crossing | side-room | through-room | two-doors |
|---|---|---|---|---|---|---|---|---|
| 1 (camera only, no map) | 19/60 | 20 | 0/10 | 9/10 | 10/10 | 0/10 | 0/10 | 0/10 |
| 4 | 30/40 | 0 | 0/10 | - | - | 10/10 | 10/10 | 10/10 |
| 5 (full stack) | 55/60 | 0 | 5/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |

Dec 6 summary over 110 trials (reported):

| What runs | Successes |
|---|---|
| Prediction only | 52 |
| + map and avoidance | 90 |
| + simple search | 100 |
| + frontier search | 105 |

No beacon comparison result was found in the chats or logs; the harness
supports it (`5+beacon` vs `5`).

Videos: [`media/02_stack_sim_dec2/`](media/02_stack_sim_dec2/).

### Stage 6 (Dec 9-10): the real perception stack on rendered pictures

- **Tom's rule:** the sim should be as close to real life as possible: the
  Jetson code should never get more than the camera picture and the models'
  outputs. He also proposed running the real YOLO on the sim's camera instead
  of imitating it.
- **Avatars:** two Microsoft Rocketbox people (MIT licence), posed in
  Blender, with a baked walk cycle.
- **Camera:** rendered in MuJoCo from the robot's camera (1280×720, 100°,
  0.40 m high, tilted up 10°), then JPEG-compressed like the real MJPEG
  stream.
- **YOLO check, 324 renders** (9 distances × 3 directions × 3 facings):

  | Distance | Found |
  |---|---|
  | 0.5 m | 32/36 |
  | 0.75 m | 35/36 |
  | 1-6 m | 252/252 |

  - Confidence 0.86-0.92, box edges within 1-2 px, no false detections.
  - It reproduced the robot's legs-boxed-as-a-second-person bug at 1.0 m.
- **`sim/run_app.py`** runs `follow_person.py`'s own frame loop with real
  YOLO, BoT-SORT and later OSNet, plus the simulated LiDAR and telemetry. It
  runs on the Mac (M1 Pro).
- **First results:**

  | Scenario | Result |
  |---|---|
  | hallway | pass |
  | crossing | **fail: switched to the woman for 11 s** (the robot's real bug, reproduced) |
  | bystander | pass |
  | blind-corner | pass (refound in 3.1 s and 1.4 s) |
  | lookalike | pass |

Images: [`media/from_chats/1210_sim_*`](media/from_chats/). Videos:
[`media/03_rendered_real_stack_sim_dec10/`](media/03_rendered_real_stack_sim_dec10/).

### Stage 7 (Dec 12-14): crowds, close passes, U-turns, clutter, trash cans

- **Crowd scenes** (Codex): 5-6 people, chairs, pillars, walls, simulated
  Jetson latency. Used for the hybrid steering and RMP tuning
  ([`media/04_steering_rmp_dec12/`](media/04_steering_rmp_dec12/)).
- **Close-pass scenes** (Ty, `7ee68c1`, and Codex): walking past the robot
  left and right, fast passes, a jump over the robot
  ([`media/05_close_pass_dec13/`](media/05_close_pass_dec13/)).
- **U-turn, clutter and trash-can scenes**
  ([`media/06_uturn_clutter_dec14/`](media/06_uturn_clutter_dec14/)):
  - U-shaped corner;
  - eight shin-sized posts plus thick-legged chairs, as fake legs for the
    LiDAR;
  - aisle passes;
  - a trash can between the robot and the person.
- **Same lesson again (Dec 14):** a Codex result (U-turn 0/10 → 10/10) had
  used *simulated* detections. Tom required re-running on the actual
  perception stack. Re-run: 7/10 → 10/10, longest stall 14.3 s → 0.4 s,
  6,580 frames through YOLO, BoT-SORT and OSNet. After this, every claimed
  fix was checked on the rendered full-stack sim.

## 5. Balance with the Jetson on top: sim-to-real (Dec 1-2)

**Problem:**
- The robot rocked even standing still.
- With the Jetson and camera on top it oscillated out of control and fell.

**First retune (sim):**

| | Balance Kp | Balance Kd | Speed Kp | Speed Ki | Dead zone |
|---|---|---|---|---|---|
| Old | 9600 | 48 | 6200 | 31 | 1300 |
| Retune | 27000 | 200 | 13000 | 65 | 1400 |

- **On the robot:** it no longer fell, but it shook hard.
- **Payload:** 361 g weighed, then 379 g from the total of 1332 g.

Runs on the robot (reported in the session; figure
[`media/07_robot_tests/1202_balance_tuning_gyro_runs.png`](media/07_robot_tests/1202_balance_tuning_gyro_runs.png)
plots the raw gyro of each):

| Run | Change | Shake | Gyro shake | Motors at full power |
|---|---|---|---|---|
| 4 | Kd 200, no filter, dead zone 1400 | 18.5 Hz | 58°/s | 55% of the time; 37 reversals/s |
| 5 | Kd 150 + 10 Hz low-pass on the gyro for the D term | 8.3 Hz | 40°/s | 0%; 16 reversals/s |
| 6 | Kd 120 + filter | 12.4 Hz | 80°/s | 14-17% |
| 7 | Kd 150 + filter, speed loop 8000/40 | 13.2 Hz | 51-64°/s | 8-17% |
| Clamped | Run 5 gains, mount strapped rigid | 8.0 Hz | 36°/s | 0%: mount flex ruled out |
| **Final** | **Run 5 gains + dead zone back to 1300** | **no shake** | | |

**How it was diagnosed:**
- **Run 4:** the damping term's push swung 3.5× more than the tilt term's
  (±1891 vs ±531 PWM). Hence the gyro filter: about 0.43× gain at 18.5 Hz,
  full gain for the 1-3 Hz rocking.
- **A wrong turn:** a per-term "who feeds the shake" breakdown blamed the
  speed loop (run 7). It was wrong, because it used commanded PWM, not what
  the drivetrain delivered.
- **The sim could not reproduce any of these shakes.** Even with gearbox
  play, motor lag and payload flex added (`sim/fit_drivetrain.py`), the best
  fit reproduced run 4 but not run 6, and its claim of payload rocking at
  6 Hz was disproved by the clamped run.
- **Root cause:** the dead-zone jump of 1400, which the sim had *favoured*,
  overshoots the real dead zone. Each motor reversal kicks the drivetrain.

**Lesson (also in `AGENTS.md`):** don't trust the sim on fast effects. Test
changes to `MOTOR_IGNORE_PULSE` or the balance gains on the robot. Write-up:
`docs/2026-12-01-balance-sim-to-real.md`.

**Final gains:** Kp 27000, Kd 150 with a 10 Hz gyro filter, speed loop
13000/65, dead zone 1300.

**Related fixes the same night:**
- firmware locked to Standard mode;
- the logger no longer crashes on a garbled line;
- the follow-app sim tolerances were loosened (gap 0.4 → 0.5 m), because the
  stiffer upright loop starts about 0.25 s later.

## 6. Milestone 1: the Jetson drives the robot (Nov 25-26)

### Design (`docs/superpowers/specs/2026-11-25-jetson-drive-interface-design.md`)

- **Link:** a USB cable from a Jetson USB-A port to the robot's USB-C
  (CH340, 230400 baud), not Bluetooth. The cable also carries the telemetry
  back.
- **Packet:** `$V,<speed mm/s>,<turn deg/s>#`, limited to ±500 mm/s and
  ±120°/s.
- **Turn-rate loop, not a raw turn push.** Chosen so that "turn 60°/s"
  means the same on any battery or floor. A search needs to turn without
  seeing the person. The firmware compares the commanded rate with the gyro
  (rest offset removed) and caps the output at spin strength.
- **Watchdog:** no `$V` for 0.3 s → stop and balance in place.
- **Stop latch:** any Bluetooth or USB key press makes the robot ignore `$V`
  until the script has been quiet for 0.3 s. `drive.py --estop` stays open as
  a stop button.
- **Python side:**
  - `jetson/link.py`: `drive()` and `stop()`; it never repeats a command, so
    a hung program means a stopped robot.
  - `jetson/follow.py`: the controller.
  - `follow_person.py` with `follow_page.html`: the click-to-follow web page.

### Jetson setup

- **Network:** campus Wi-Fi blocks device-to-device links, so Tailscale.
- **Jetson software:** JetPack 7.2 (R39.2.1), Ubuntu 24.04, Python 3.12,
  CUDA 13.2. PyTorch 2.14 for CUDA 13.0 warns that its builds skip the Orin's
  GPU, but GPU results matched the CPU's at full fp16 speed.
- **First detector:** YOLO26n-seg at 41 ms a frame, 16-17 fps end to end at
  1280×720.
- **Camera viewer:** GStreamer's `decodebin` picks NVIDIA's JPEG decoder,
  which manages only 13 fps at 720p, hence lag. The CPU `jpegdec` keeps up
  at 30 fps.
- **Robot link:** the Jetson kernel had no CH340 driver. A `ch341` module was
  built and patched to leave DTR and RTS alone, so opening the port no longer
  resets the STM32 (`jetson/setup/ch341.sh`). On the Mac, opening the port
  does reset it.
- **Power:** the Jetson takes power only through its barrel jack (its USB-C
  is device mode only). A separate USB-C PD power bank with a 15 V trigger
  cable was recommended.

### Test day (Nov 26), `docs/2026-11-26-test-day.md`

**Problems:**
- The robot spun (mode menu again).
- The Mac's port open reset the robot, so telemetry was missing.
- The robot was plugged into the Jetson's USB-C (device mode); it must go in
  a USB-A port.

**Link check:** connecting didn't reset the robot (tick counter 5973 → 6376),
200 telemetry lines a second, battery 12.45 V.

**Step tests:**
1. **First run:** gyro sign right, all six turn steps within about 1%, stop
   0.3 s after commands end. All four speed steps failed, and the robot
   tried to drive off the table.
2. **On the floor, 9 of 10 steps passed** (`logs/step_test_20261126_200816.csv`;
   figure
   [`media/07_robot_tests/1126_step_test_jetson_drives_robot.png`](media/07_robot_tests/1126_step_test_jetson_drives_robot.png)):

| Step | Asked | Got |
|---|---|---|
| Gyro direction | left turn | +53°/s, correct |
| Turns on the spot | ±30, ±60, ±120°/s | all within about 1% |
| Forward / back | 0.20 / −0.20 m/s | 0.20 / −0.19 m/s |
| Forward | 0.30 m/s | 0.31 m/s |
| Forward while turning | 0.30 m/s at 45°/s | right for 1 s, then pulled off |
| Commands stop | stop within 0.3 s | stopped |

3. **Camera on the robot**, two cables trailing to the desk: turns fine,
   speed steps wobblier.

## 7. Who is the person? Identity, from colour to OSNet

### v1: `TargetLock` with colour (Nov 27-Dec 1)

**Problems on the first follow tests:**
- legs boxed as two people;
- a new ID when close;
- boxes inside the target's box;
- the robot stalling.

**Cause:** in Ultralytics' BoT-SORT, appearance is only compared when the
new box already overlaps the predicted box (IoU ≥ 0.5). A lost track is
dropped after 30 frames (about 3 s), and its ReID vector comes from YOLO's
own features, which aren't trained for identity. The old app followed the
ID, so a new ID meant "gone" and the robot stopped. In the sim it stood still
for 10-11 s with the person 2-3 m away.

**Fix:** `jetson/target_lock.py`, which follows the person, not the ID.
- **Look:** a 28-bin HSV histogram of the middle of the box (24 hue ×
  saturation bins + 4 grey), compared by the Bhattacharyya coefficient.

  | Comparison | Score |
  |---|---|
  | Same person, dimmer light | 0.997 |
  | Legs vs whole person | 0.67 |
  | Same jeans, different shirt | 0.56 |
  | Different clothes | 0.09 |

- **Rules:** merge leg and torso part boxes; a box that first appears
  outside the person's box is someone else for good; a gallery of the click
  look plus 20 recent looks.
- **Distance** (`geometry.py`):
  - subtract the robot's lean;
  - range, not depth along the axis (13-25% short in turns before);
  - the head-to-feet angle;
  - feet, not box height, for legs-only boxes (those read 2× the distance);
  - back off when the feet leave the picture.
- **Physical:** aim the camera about 10° up.
- **Follow distance:** 1.5 m, then 0.5 m (Dec 1), later 1.2 m (Dec 11).

### v2: position plausibility (Dec 10)

- In the realistic sim's crossing scene, the colour check scored the crossing
  woman 0.96 "like him".
- **Fix:** `PersonTracker.plausible()`. A box can carry the person only where
  the filter says they can be.
- **Other crossing fixes:**
  - pedestrian avoidance no longer spins a stopped robot (weight 12 vs facing
    0.02 had turned it away at 120°/s);
  - the bearing comes from the carrying box, not the union box.
- **Result: 15/15** (5 scenes × 3 seeds), before crossing failed 2/3.

### v3: OSNet only (Dec 11), at Tom's insistence

- **Tom's objections:**
  - colour "is a horrible way of telling who is who";
  - position can't decide identity, because the target moves and jumps.
- **Design** (`docs/superpowers/specs/2026-12-11-osnet-look-design.md`):
  - **Model:** OSNet-AIN x1.0, chosen for cross-domain rank-1 70.1% (vs
    59.9% for x0.25 and 66.6% for x1.0).
  - **Speed** on the Jetson: 56 ms → 5.2 ms per box, by folding batch-norm
    into the convolutions, fp16 and one CUDA graph, with identical output
    (cosine ≥ 0.99995). 2 boxes 9.2 ms, 4 boxes 15.4 ms, 8 boxes 30.7 ms.
  - **An online classifier of "you vs the people here now":** logistic
    regression on the 512-d vector, retrained every 0.5 s. Positives are
    sure views of the target; negatives are everyone else in the same
    frames.
  - **Per-track evidence that builds up over time;** a tie goes to the
    highest similarity.
- **Robot problems after deploying** (recorded sessions, labelled):
  - motion blur from auto exposure;
  - OSNet separated poorly with this low, wide, up-looking camera (target
    0.58, a woman in a dark coat 0.48);
  - single-view click look;
  - it rarely learned new views;
  - thresholds fitted on the sim were too strict (sim same-person ≥ 0.84 in
    9 of 10 frames, real 0.5-0.7).
- **Fixes:**
  - fixed 6 ms exposure, gain 50, 60 Hz mains;
  - learn every view while no other box touches the target;
  - skip blurred crops (sharpness < 0.12);
  - thresholds refitted on 3 labelled real sessions (cosine band
    0.62/0.85).
- **Labelled frames:** before 25 right, 6 wrong, 9 lost; after 28 right,
  **0 wrong**, 8 lost.
- **Cost:** about 23 ms a frame; the loop slowed from 8.3 to 6 Hz until the
  frame-rate work (section 10).
- **On the robot, Dec 13:** 9 losses, every re-find the right person.

## 8. Following and search: the plan and the stack

### Papers and what was taken (Dec 2)

- **ETH, "Obstacle-Avoidant Leader Following with a Quadruped Robot"**
  (ICRA 2025, arXiv 2410.00572). ANYmal, RF beacon (angle of arrival), an
  EKF on the leader, Waverider RMPs, Wavemap. No search, no released code.
  - **Taken:** the constant-velocity filter on the leader (fed by the camera
    bearing and LiDAR leg range instead of the beacon), the set point by the
    leader, the RMP pipeline, removing moving people before mapping.
  - **Replaced:** the beacon's identity with click plus appearance.
  - **Dropped:** the 3D map, now a 2D LiDAR occupancy grid.
- **RPF-Search** (IEEE/ASME Transactions on Mechatronics, arXiv 2503.02188).
  - **Taken:** frontier search with reachability (where could they have
    walked in the time since?), and choosing the strategy by what hid the
    person.
- **Ours:** A* on the grid (neither paper uses A*), the beacon-free
  identity, and the 2D, single-resolution, balancing-robot adaptation.
- **Why the LD19:** the camera has no depth, and the ultrasonic sensor only
  looks straight ahead. A 360° LiDAR maps the corner the person turned into,
  and sees legs beside or behind the robot.
- **LD19 specs:** 10 Hz, 4,500 points/s, 0.8° spacing; legs visible to about
  3-4 m; CP2102 driver already in the kernel.
- **A balancing-robot caveat:** the scan plane tilts. At 0.3 m height, a
  3°/5°/7° lean hits the floor 5.7/3.4/2.4 m ahead, so every hard brake puts
  a fake wall in front.

### The stack (`jetson/stack.py`, built by Ty as W0-W13, merged Dec 2-3)

1. **Odometry:** heading from the turn gyro (rest offset re-measured),
   distance from the encoders corrected for lean, `pose_at(t)` to place each
   LiDAR point.
2. **Map:** 5 cm cells. A hit adds +0.90; a beam passing through subtracts
   0.45; above 0.85 counts as occupied. People's returns (within 35 cm) are
   kept out, and moving things clear in about 0.6 s.
3. **Person filter** (`person.py`): a Kalman filter on position and velocity.
   Camera bearing plus LiDAR leg range, with a 99% gate. LiDAR alone updates
   only within 0.5 m and with one clearly likelier cluster (4×).
4. **Goal ladder:** follow (a spot short of the person) → predict (briefly
   hidden) → trail (their path) → simple search (look round) → frontier
   search → stop.
   - Close losses (within about 1.3 m) get their own look-round.
   - The search limit went from 30 s to 90 s on Dec 14.
5. **A\*** on the cost map, as the route.
6. **RMPs** (`rmp.py`), on a point 0.18 m ahead of the axle.
   - Resolve step: `a = (Σ Mᵢ)⁺ Σ Mᵢ aᵢ`.
   - Policies: goal along the route; walls (weight × (1−x/r)²/(x/r), reach
     0.6 m); people (reach 0.8 m); face the person.
   - Weights were hand-picked by Ty, then tuned by Codex over 102
     configurations: obstacle 4.0 → 2.0, face 0.5 → 0.125, damping 0.02 →
     0.15, rate-aware.
   - Why RMPs: a wall only wins the direction into the wall, so the robot
     slides along it instead of stalling.
7. **Safety gate:** stale camera or telemetry, LiDAR or ultrasonic too close,
   tilt.

The web page's top-down view shows the map, LiDAR hits, the A* route, other
people, the target dot (green when seen, amber when hidden), the trail, an
86% uncertainty ellipse, the velocity arrow and the goal.

### Hybrid steering (Codex, Dec 12, `313a2ab`)

- **Cause of the oscillation:** the stack's follow goal sat 1.2 m behind the
  person along a noisy velocity. A 10° heading error moves it 21 cm, and 30°
  moves it 60 cm. The old app just used `turn = 2 × bearing`.
- **Fix:**
  - steer straight at the person when the path is clear; use A* and RMPs
    only for detours;
  - cap turns at 60°/s;
  - brake and face the person inside 1.2 m;
  - freeze the estimate and look round on close loss;
  - stop if the picture is older than 300 ms.
- **Sim (100 trials, median steering reversals):**

  | Scene | Before | After |
  |---|---|---|
  | Starting near a wall | 9 | 0 |
  | Nearby person | 7 | 0 |
  | Crossing | 11 | 0 |
  | Obstacle | 4 | 3 |

- **RMP tuning on post-and-chair:** reversals 13 → 3; rotation 553° → 265°;
  clearance from collision → 31 cm.

## 9. Mechanical: enclosures, LiDAR mount, battery

- **Camera and Jetson case** (`cad/enclosure.py`, CadQuery):
  - parts: camera front and back (cable notch 10×6 mm), 105 mm hollow stand
    (lens axis 127 mm), Jetson tray and lid;
  - 21, then 28 fit tests;
  - the 3MF exporter was written by hand, because CadQuery merges objects.
- **The first Jetson case didn't fit:** it was sized for the bare 100×79 mm
  board, but the kit sits on a 103×90.5 mm stock base. Tom's direction:
  research proven designs and real CAD first. The redesign was based on
  MakerWorld model 3445740, which was built against NVIDIA's dev-kit CAD.
- **LD19 bracket** (Ty, `w10-lidar-mount`, unmerged). The LiDAR finally sits
  over the Jetson vent.
- **Battery pack** (288 g, 13.8×6.2×2.1 cm). Sim comparison
  (`docs/2026-12-09-battery-placement.md`):

  | Test | Back face, low | Under the Jetson case |
  |---|---|---|
  | Follow scenarios | 11-12 of 13 | 13 of 13 |
  | Rocking after a stop | 10-15 mm/s | 6-10 mm/s |
  | Camera and LiDAR | tilted 6° down (scan hits the floor about 2.7 m ahead) | level, 23 mm higher |

  - An earlier claim that the back face recovers far better was measured
    from vertical. Measured from each spot's own stance, it was only 1-2°
    better.
  - **Chosen: under the case.** Printed riser `cad/battery_riser.py`:
    142.5×120.1×24.2 mm, about 55 g, tape and tie slots, 11 fit tests.
  - Ty later made his own battery holder.
- **Images:** [`media/08_cad/`](media/08_cad/) and
  [`media/from_chats/*cad*`](media/from_chats/).

## 10. Speed of the loop

| Date | Loop while driving | Why |
|---|---|---|
| Nov 26 | about 11 fps | YOLO + BoT-SORT |
| Dec 11 | 8.3 Hz (colour) → **6 Hz** (OSNet) | One Python thread on one core. OSNet costs 23 ms; total 155 ms a frame |
| Dec 13 | **15.4 Hz** (16.2 standing) | PR 28 (`docs/2026-12-12-frame-rate.md`) |

**PR 28 (Ty):**
- **YOLO** as one CUDA graph in fp16: 33 → 6 ms. The 33 ms was PyTorch
  launching each layer from Python.
- **BoT-SORT's camera-motion step** (22-30 ms) in a second thread.
- **LiDAR scan** in its own thread (17 → 14 ms).
- **The page's JPEG** in a thread.
- **The CPU clock held up** for the app's threads. Without it, the governor
  dropped 1.34 → 0.73 GHz.
- **Combined:** track, looks and scan 77 → 50 ms on recorded frames; the
  picture is 72 ms old when processed (was 140 ms).

**A\*** (Dec 12):
- The old code built eight full-map cost tables with `.tolist()` every
  replan (27 of 35 ms), but the search touched only about 60 cells.
- Codex: `memoryview` and reuse of the distance field.
- PR 28: compute the moves on the fly.
- Combined: Jetson median 30.1 → 9.5 ms. Identical routes on 400 synthetic
  rooms; PR 28's method was identical on 3,000 random maps.

**Search stall** (Dec 13):
- The frontier search re-scored once a second with a whole-map Python
  Dijkstra: 365 ms, and the robot stopped every second.
- Fix: `TravelSearch` (-40%), sliced over about 12 frames, capped distance
  fields.
- Worst call 313-347 → 41-71 ms on the Jetson.

**Still open:** the Jetson runs in 25 W mode (`MAXN_SUPER` needs sudo).
Settings counted in frames act faster at 15 Hz than at 6 Hz.

## 11. Robot test campaign: each failure, its cause and its fix

This is the core of the "problems encountered" story. Each row is a real run
on the robot, then a diagnosis from logs or replays.

| Date | What Tom saw | Root cause | Fix |
|---|---|---|---|
| Dec 6 | Clear view of the person, but the robot veered left; the map left a trail behind the walker | LiDAR mount angle wrong (90°, then 180° off). Legs never matched the camera, so they were mapped as walls; the safety gate checked the wrong side. The uncertainty ellipse also grew while the person was visible (no range) | `--lidar-mount -90` (`8f54af5`). "It works very well" |
| Dec 6 | Robot fell about 107 s into a run; Jetson rebooted mid-test | Tipped to 80°; power dropout | Power noted as a risk |
| Dec 9 | Person about 2 m away, world model said more than 12 m | LD19 unplugged, and a seated person's feet hidden, so bearing only; the filter slid along the line of sight | Hold the last range (σ 2 m) when bearing only: 9 m error → within 0.3 m (`c6fa2a8`) |
| Dec 10 (sim) | Crossing: switched to the woman | See section 7 v2 | 15/15 |
| Dec 10 (sim) | Blind corner: the goal (green dot) jumped while the person stood still, so A* replanned constantly | Goal instability | Fixed with the above (`a11abaf`) |
| Dec 11 | Still mistakes people and objects | Colour look too weak | OSNet + classifier (section 7) |
| Dec 11 | Twitches left and right at Follow start | The picture is about 0.1 s old, but its bearing was placed using the robot's later heading, so the estimate was dragged with the turn (48° in 0.5 s) | Timestamp each frame and correct by odometry (`512c65b`) |
| Dec 11 | Gets too close and "loses" the person | Inside about 0.8 m only legs are in view | Follow distance 0.5 → 1.2 m |
| Dec 11 | Target dot jumps while standing still; robot does random things | (a) The goal flipped between the "standing" and "walking" rules at a single 0.2 m/s threshold, and a standing person's speed estimate wobbles 0.2-0.4 m/s: the goal jumped over 0.4 m in 39% of frames. (b) The two legs were separate LiDAR clusters 0.43 m apart, and the estimate hopped between them | Hysteresis (walking above 0.4, standing below 0.2) and goal rate ≤ 1.5 m/s (`809367f`). Camera gives bearing, LiDAR gives only range (34 cm swing → under 5 cm) (`808fe62`) |
| Dec 11 | "Significantly worse than this morning": 120°/s spins at Follow start (8 times); chases into nothing | Measured first (`d8c8715`, `--record-world`). (a) LiDAR sees the robot's own frame 12-32 cm behind, 110-160° each side, in 2/3 of 2,750 scans: a "wall" at its back that RMPs push away from. Replay: person at −25° → first turn +56°/s away; masked → −35°/s toward. (b) Person closer than 1.2 m put the goal 0.6 m behind the robot, so it turned its back. (c) Close loss: the filter kept the last speed, the estimate flew to 6-11 m and the robot chased it. (d) 6 Hz loop | Findings for the next agent: `docs/2026-12-11-following-on-the-robot.md`, `jetson/nav_replay.py`. Fixed by hybrid steering (section 8), the rear-wall rule and the frame-rate work |
| Dec 13, 3 PM | **Best run so far:** 15.4 Hz, about 72 m driven, person seen 80% of the time, 9 losses all re-found correctly, close losses recovered in about 4 s | Remaining: the search froze the loop for 0.4-0.5 s every second; the Jetson lost power mid-follow | Search-stall fix (section 10) |
| Dec 13 | Close pass: lost at 0.39 m and 0.27 m, looked the wrong way, then stood 18 s and 16 s with its back to Ty | ±35° look-round too narrow | PR 30: full turn, then search. Codex rear-first detection (bearing > 60°/s with ≥ 12°, range drop > 25 cm, box width +35%): recovery 4.27 → 2.07 s, jump 5.74 → 3.00 s, real-stack 4.24 → 2.39 s, 0 ID switches (`1bdc359`) |
| Dec 13, 5:23 PM | U-shaped corner: robot stopped and didn't follow | LiDAR kept a static cluster as the person's legs, so the tracker "still saw" them, stayed in Follow, and Follow forbids driving without a camera box: 10.9 s at zero speed | LiDAR can't confirm identity or suppress search; after about 0.65 s without the camera, go to the last camera-confirmed spot. Real-stack sim 7/10 → 10/10, stall 14.3 → 0.4 s (`be3f031`, main `0d472a9`). Turning to LiDAR legs first: recovery 12.48 → 7.40 s |
| Dec 13 | Estimate ran to 66 m after the person reappeared as a sliver | A sliver box gave a bad range and a huge speed | PR 32 (forget speed after more than 1 s hidden, ignore box range for 1 s): replay 63.6 m → 4.4 m (true about 1.4 m). PR 31 (far loss, 1.0 m gap) was regressed from the robot after doing worse in sim |
| Dec 14, 2:07 PM | Walked past close, not found | LiDAR saw a moving cluster behind (0.6 m → 3.3 m within 2.7 s), but the scripted turn ignored it; the robot turned 180° only at 5.7 s | Turn toward plausible moving leg pairs; the camera must confirm for 0.4 s. Clutter test (8 posts, chairs, 4 bystanders): 3,459 false leg pairs, map removed all but 10, none accepted; recovery 4.2 → 2.4 s |
| Dec 14 | Tom's pushback | Motion-prediction gates won't work in real life; "near a wall = not a person" is not general; turn direction is arbitrary | `codex/predictive-close-search` (face the predicted motion first); camera check on leg looks (`a1c8fd6`); one continuous 60°/s spin |
| Dec 14, 4:37 PM | Walked round furniture; robot searched the wrong place and never moved | First diagnosis wrong (a narrow gap); Tom corrected it ("I walked around the whole thing"). Real cause: the fusion took a furniture-corner cluster 1.3 m nearer on the same bearing (allowed up to 2× nearer), so the trail and prediction slid into the gap | Fusion limit 2× → 1.5× plus a furniture rule (`ada4c39`). Replay video: [`1214_robot_corner_loss_map_replay.mp4`](media/07_robot_tests/1214_robot_corner_loss_map_replay.mp4) |
| Dec 14 | Search stopped after a while | 30 s limit | 90 s (`93e8897`) |
| Dec 14 | Searching round a corner, stuck on a wall | The "goal more than 90° behind → turn to it" rule used the straight line through the wall, so the robot oscillated between −50° and −110° | Aim at the route point about 0.5 m ahead (`841c815`). Replay 0.13 m in 12 s → 3.5 m round the wall |
| Dec 14 | Trash can between robot and person: twitching, not moving | The can hid the legs; the LiDAR saw the can on the person's bearing; the camera box's "feet" were the can's top (3.7-4.7 m) or missing. Estimate jumped onto the can, the goal flipped between "arrived" and "drive 3 m" | Tom: go round what is known not to be the target. The box size bounds the minimum distance, so nearer clusters are obstacles; the route no longer flips sides; facing is relaxed during big detours. Real-stack batch 44/49 vs 43/49; trash-can gap error 1.6-1.8 → 0.7-1.1 m. "It works pretty well." Merged `09c9ee2` |
| Dec 14 | Not smooth above 0.5 m/s | Robot logs: speed integral pinned at the 8000 clamp from 0.60-0.65 m/s (34% of frames at 0.62-0.72 commanded), so it stalls and surges | Clamp 10000. Rebuilt from Ty's flashed commit `94a2a54` (6 bytes differ), flashed and verified (Codex). Real top speed about 0.65 m/s (motor-limited) |
| Dec 14, 8:04 PM | Close pass: the robot turns and searches instead of turning the way he went | Alternative LiDAR candidates could reverse the turn (+110°, then −21°, then a full sweep). YOLO still saw him for 0.6 s, but the lock rejected a legs-only view | Trust the same unconfirmed track ID for rotation only, up to 0.6 s; 3 consistent opposing scans to reverse. Real-perception sim 17/20 → 20/20 (9,280 frames). Deployed; on branch `codex/close-pass-direction` (uncommitted in the working tree) |
| Dec 15, 2:54 PM | Longest run of the day | 89 s; 67 s driving; top 0.69 m/s; tilt −1° to +7°; 12.4 V; green box on the person in 49% of frames with a crowd in view; integral reached 8762, so the raised clamp was live | |

## 12. Lessons recorded at the time

1. **The sim can't predict fast drivetrain effects.** It favoured a dead zone
   that shook the real robot (section 5).
2. **The sim must not leak the truth.** The ablation harness gave perfect
   ranges and identities, so it could never show the identity switch or the
   range drift. The realistic sim reproduced both on the first try. Later,
   any result from simulated detections was re-run on the real stack.
3. **Measure before fixing.** Four stacked fixes on Dec 11 each "turned up"
   something; only logging per-stage timing and the navigator's pushes found
   the self-seen LiDAR wall and the turn-away-when-close rule.
4. **Replay real failures.** `nav_replay.py`, the tracker replays and
   `topdown_replay.py` reproduced the robot's own numbers (66.7 m vs 66.1 m
   logged) before and after each fix.
5. **Prefer a general mechanism to special cases.** Tom pushed for one
   appearance model over colour rules, against wall-proximity and
   motion-prediction gates, and for "go round what isn't the target". Several
   first diagnoses were wrong until a log or a video was checked.
6. **Identity from appearance; position for navigation.** Position may guide
   *where to look*, but only the camera confirms *who*.
7. **Hardware gotchas:**
   - the mode menu;
   - the Mac resets the STM32 when it opens the port;
   - the Jetson's USB-C is device mode only;
   - a taut cable pulls the robot;
   - Jetson power dropouts;
   - the LiDAR sees the robot's own frame.

## 13. Not done or not verified (as of Dec 15)

- **Firmware ultrasonic stop:** merged, not flashed, bench test not done.
- **W9 perception tools:** not run on the Jetson.
- **Still placeholders:** camera field of view, height and tilt; LiDAR
  height, offset and blind wedge.
- **Beacon comparison** (`5+beacon` vs `5`): no recorded result found.
- **The evaluation table on the real robot** (the plan's final trials): no
  record found.
- **Unmerged branches:** `w7-person-search` (one commit after merge),
  `w10-lidar-mount`, and the current `codex/close-pass-direction` working
  tree.

## 14. Media index

Rows marked **(local only)** are real robot camera footage. They show bystanders, so `lab_report/.gitignore` keeps them out of the public repo; they exist only on Tom's Mac.

| File | What it shows |
|---|---|
| `media/00_sim_evolution_strip.jpg` | One frame per sim stage, Nov 24 to Dec 14 |
| `media/01_sim_model_and_fit/motor_test_1_fit.png` | Motor test: measured vs fitted wheel speed, speed vs PWM |
| `media/01_sim_model_and_fit/push_*_body_fit*.png` | Push-test body fit: six biggest movements, robot vs sim before and after |
| `media/01_sim_model_and_fit/push_1_vs_sim*.png` | Standing still in closed loop, before and after the fit (stick-and-lurch) |
| `media/01_sim_model_and_fit/1204_lidar_over_vent_pid_comparison.png` | Sim: balance with the LD19 over the vent |
| `media/02_stack_sim_dec2/*.mp4` | First stack sim: blind corner, branch-room, side-room, through-room, two-doors, crossing, bystander, partition comparison |
| `media/03_rendered_real_stack_sim_dec10/*.mp4` | Real YOLO + BoT-SORT on rendered Rocketbox people; `crossing_s0` is the identity-switch reproduction |
| `media/04_steering_rmp_dec12/steering_comparison.mp4` | Before and after hybrid steering in crowd scenes |
| `media/04_steering_rmp_dec12/rmp_weights_comparison.mp4` | Before and after RMP weight tuning |
| `media/04_steering_rmp_dec12/crowd-cross_old/new.mp4` | Crowd crossing, old vs new controller |
| `media/05_close_pass_dec13/closepass_comparison.mp4` | PR 30 vs rear-first close-pass search |
| `media/06_uturn_clutter_dec14/uturn_*.mp4` | U-shaped corner: simulated perception, MuJoCo overhead, camera, full stack before and after, LiDAR-legs-first |
| `media/06_uturn_clutter_dec14/closepass_recreated_*.mp4`, `clutter_posts_*.mp4` | The Dec 14 2:07 PM pass rebuilt in sim, with bystanders, furniture and fake legs |
| `media/06_uturn_clutter_dec14/dec15_close_pass_direction_*.mp4` + `results.md` | The final close-pass direction fix |
| `media/07_robot_tests/1126_step_test_jetson_drives_robot.png` | First Jetson-driven step test, commanded vs measured (plotted from the log) |
| `media/07_robot_tests/1202_balance_tuning_gyro_runs.png` | Pitch gyro for every balance-tuning run with the payload (plotted from the logs) |
| `media/07_robot_tests/1211_robot_session_*.png` | Dec 11 recorded robot sessions **(local only)** |
| `media/07_robot_tests/1213_robot_uturn_corner_*` | Dec 13 U-corner loss: plot and frames **(local only)** |
| `media/07_robot_tests/1214_robot_close_pass_lidar_scans.png` | Dec 14 2:07 PM close pass on the robot: LiDAR scans |
| `media/07_robot_tests/1214_robot_close_pass_replay.mp4`, `_panel.jpg` | The same pass: camera and LiDAR replay **(local only)** |
| `media/07_robot_tests/1214_robot_corner_loss_map_replay.mp4` | Dec 14 4:37 PM map replay: camera-only position vs fused estimate on furniture |
| `media/07_robot_tests/1214_robot_passes.jpg` | Dec 14 evening passes **(local only)** |
| `media/07_robot_tests/1202_jetson_annotated_camera.jpg` | Annotated camera view from the Jetson **(local only)** |
| `media/08_cad/preview_*.png` | CAD renders: case assembly, tray, lid, LD19 assembly, battery riser |
| `media/from_chats/` | Images the sessions produced or read: sim model, fits, CAD iterations, rendered people, detection grids, top-down replays, planner cost map. The real-camera ones (first camera frames, web UI, robot session frames, ReID crops, demo crowd frame) are **local only** |

**Bigger data left in place** (not copied; `logs/` and `runs/` are
git-ignored):
- `runs/robot/follow_20261211_*`: 16 recorded robot sessions, with frames.
  Render one with `jetson/run_video.py`.
- `logs/*.csv`:
  - motor test, push tests, step tests (`step_test_20261126_*`);
  - the balance-tuning runs (`jetson_payload_*`, `jetson_clamped_1`,
    `jetson_deadzone1300_1`);
  - follow logs.
- `logs/complex-following/evaluation.json`: the Dec 2 ablation, every trial.
- `logs/turn_test/full_stack/index.html` and
  `logs/turn_review_200424/results.md`: the full-stack U-turn and close-pass
  result pages.
- On the Jetson (follow service folder): every recorded session from Dec 11
  onward, the top-down recordings (`topdown_*.jsonl`) and the Dec 15 runs.

## 15. Where each topic is written up in the repo

| Topic | File |
|---|---|
| Plan, stages, evaluation design | `docs/superpowers/specs/2026-12-02-beacon-free-following-and-search-plan.md` |
| Drive interface design | `docs/superpowers/specs/2026-11-25-jetson-drive-interface-design.md` |
| Test day checklist | `docs/2026-11-26-test-day.md` |
| Balance sim-to-real | `docs/2026-12-01-balance-sim-to-real.md`, `docs/figures/sim_fit/README.md` |
| Battery placement | `docs/2026-12-09-battery-placement.md` |
| OSNet design | `docs/superpowers/specs/2026-12-11-osnet-look-design.md` |
| Dec 11 robot findings | `docs/2026-12-11-following-on-the-robot.md` |
| Replay of Dec 11 cases | `docs/2026-12-12-follow-replay.md` |
| Frame rate | `docs/2026-12-12-frame-rate.md` |
| RMP tuning | `docs/2026-12-12-rmp-tuning.md` |
| Dec 13 run | `docs/2026-12-13-afternoon-run.md` |
| Top speed | `docs/2026-12-14-how-fast.md` |
| Ultrasonic bench test (not run) | `docs/2026-12-02-ultrasonic-stop-bench-test.md` |
| Perception checks (W9) | `docs/2026-12-02-w9-perception-checks.md` |
