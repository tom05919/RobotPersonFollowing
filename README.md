# Carlab final project: Yahboom STM32 balance car

Goal: the robot balances itself and follows a person, using an onboard
Jetson Orin Nano with a camera and a 2D LiDAR. It keeps them while they're
hidden and finds them again when they're lost
(`docs/superpowers/specs/2026-12-02-beacon-free-following-and-search-plan.md`).
The firmware is Yahboom's factory balance code, built with GCC on macOS so
you can change it.

**Taking over the work?** Start with `AGENTS.md`: where things stand, what's
next, and the gotchas.

## What's here

```
firmware/                 the code you edit and flash
  APP/  BSP/  Core/       Yahboom's balance-car source (HAL version)
  Drivers/                ST's HAL + CMSIS drivers (STM32CubeF1 v1.8.5)
  STM32F103RCTX_FLASH.ld  linker script: where code/RAM live on the chip
  Core/Startup/*.s        startup code: runs before main(), sets up RAM
  stm32_Balance_Car_HAL.ioc   CubeMX pin config (reference only)
  prebuilt/               Yahboom's factory .hex files (known-good fallback)
  Makefile                build / flash / monitor commands
tools/drive.py            drive the robot from the keyboard (Bluetooth or USB)
tools/log_robot.py        record the robot's telemetry over USB into logs/
tools/motor_test.py       record the motor test (see "Measuring the motors")
tools/run_tests.sh        every test that needs no robot (firmware host tests + Python)
sim/                      MuJoCo simulation of the robot (see "Simulation")
jetson/                   code that runs on the Jetson (see "The Jetson")
cad/                      3D-printed Jetson case + camera mast (see "Enclosure (CAD)")
logs/                     telemetry recordings (not in git)
docs/                     designs, plans, and the test-day checklist
.vscode/                  VS Code tasks + IntelliSense config
vendor/                   original downloads, untouched (not in git)
```

## Installed tools

| Tool | Where | Used for |
|---|---|---|
| Arm GNU Toolchain 15.3 (`arm-none-eabi-gcc`) | `~/opt/arm-gnu-toolchain-15.3.rel2-darwin-arm64-arm-none-eabi/` | compiling |
| `stm32flash` | Homebrew | writing firmware over the USB-C port |
| `picocom` | Homebrew | serial monitor |
| VS Code + C/C++ extension (+ Cortex-Debug for later) | `/Applications` | editing |
| `pyserial`, `bleak` | python.org Python 3.12 (what VS Code's terminal runs) and miniforge | USB / Bluetooth control in `tools/drive.py` |
| `mujoco` (3.2.4 in python.org Python, pinned by another project there; 4.0.1 in miniforge) | pip | simulation in `sim/` |

Optional: to use the compiler from your own terminal, add this to `~/.zshrc`:
`export PATH="$HOME/opt/arm-gnu-toolchain-15.3.rel2-darwin-arm64-arm-none-eabi/bin:$PATH"`
(The Makefile doesn't need it.)

## Getting started (tonight)

1. **Open the project:** `code ~/carlab_final_project`.
   Press **Cmd+Shift+B** to build. You should see the size table at the end.
2. **Save a baseline in git:** `git add -A && git commit -m "Factory firmware, GCC build"`.
3. **Charge the 12V battery.** The buzzer alarm means < 9.6V or the power
   switch is off and the board is on USB power only.
4. **Plug the board's USB-C port into the Mac** (data cable). Run `ls /dev/cu.*`.
   A new `/dev/cu.wchusbserial…` or `/dev/cu.usbserial-…` should appear.
5. **Find the boot sequence** (once): Cmd+Shift+P → *Run Task* →
   **Find boot sequence**. It only reads the chip ID. Copy the working value
   into `BOOT_SEQ ?=` in `firmware/Makefile`. If the board seems stuck
   afterwards, press its RESET button.
6. **Back up the factory flash:** Run Task → **Back up robot flash**.
7. **Flash your own build:** Run Task → **Flash firmware to robot**.
   (If anything misbehaves, **Flash Yahboom factory firmware** restores it.)
8. **Balance:** battery charged, power switch on. Our firmware always runs
   Standard Mode (Yahboom's wheel-turn mode menu is gone). Press
   **KEY1** once (starts the control loop), hold the robot upright, press **KEY1**
   again (or set it down upright) and let go. Picking it up stops the motors;
   setting it down upright restarts them.
9. **Move it (Bluetooth, no cable):** Run Task → **Drive robot (Bluetooth)**
   (`python3 tools/drive.py`). The first time, macOS asks whether VS Code may
   use Bluetooth: click Allow. It scans, connects to the robot's BLE module
   and logs details to `tools/bluetooth.log`.
   Hold a key to move, let go to stop: Up/Down arrows forward/back,
   Left/Right arrows turn, `,` / `.` spin, space stop, x quit. (Terminals
   don't report key releases, so the script treats "macOS auto-repeat
   stopped" as released; a single tap moves for about 0.5 s.)
   Over the cable instead: **Drive robot (USB cable)** (`drive.py --usb`;
   our firmware change makes USART1 feed the same packet parser, see
   `BSP/Usart1/bsp_usart.c`).
   **Careful:** the robot keeps doing the last command if the link drops
   (out of range, script killed). There is no timeout in the firmware yet.

## Daily loop

Edit → **Cmd+Shift+B** (build) → Run Task **Flash firmware to robot** →
Run Task **Serial monitor** (quit: Ctrl-A, Ctrl-X). The monitor also shows the
telemetry lines (`T,...`, 200 per second); set `TELEMETRY_EVERY` to 0 to quiet it.
Same from a terminal: `cd firmware && make`, `make flash`, `make monitor`.

## Simulation (MuJoCo)

Run Task → **Simulate robot (MuJoCo)** (`mjpython sim/balance_sim.py`). A 3D
window opens and the robot balances. Drive it with the same keys as the real
robot, typed into the VS Code terminal (keep the terminal focused, not the 3D
window). In the 3D window: Backspace resets, Space pauses, Ctrl + right-drag
on the robot pushes it. On macOS the viewer needs `mjpython` instead of
`python3`; it comes with the `mujoco` package.

Run Task → **Check simulation (no window)** (`python3 sim/balance_sim.py --check`)
runs a scripted drive and prints tilt, speed and turn for each step. Run it
after changing gains. `--payload <g>,<mm>` adds a load on top.
`python3 sim/check_battery_spots.py` compares places for a battery pack
(`docs/2026-12-09-battery-placement.md`).

- `sim/balance_car.xml`: the robot model, built from Yahboom's URDF
  (`STM32-V2-V1.SLDASM.urdf`, from the ROS version of this chassis).
- `sim/balance_sim.py`: `Firmware` is a line-by-line Python copy of the 5 ms
  loop in `APP/app_control.c` (Normal mode gains, dead-zone compensation,
  40° motor cut-off). `Kalman` is a copy of `KF_X()` in `APP/KF/KF.c`: the
  sim's firmware balances on the filtered tilt from a simulated gyro and
  accelerometer, like the robot. Checked against Yahboom's C compiled on the
  Mac: same output to 0.0001°. `Robot` converts the simulation into the
  firmware's units: raw gyro counts (16.4 per °/s), encoder counts (1320 per
  wheel turn), and applies the new PWM 2 ms into each tick, as the robot does.

Where the numbers come from (details in the comments of `balance_car.xml` and
`balance_sim.py`):

| | |
|---|---|
| **Measured** | mass (953 g without the Jetson); motors on free wheels (motor test: speed per PWM, back-EMF, gearbox friction, rotor inertia); dead zone (1340 free, 1352 balancing); loop delay (1.7 ms); gyro offset (71 raw) |
| **Fitted to the push tests** | centre of mass 44 mm above the axle (45 and 42 mm from the two tests); IMU tilt offset -4.3° (-4.9 and -3.7) |
| **Still estimates** | body pitch inertia (the two fits disagreed: 0.0013 and 0.0045 kg·m², kept the 0.0011 box estimate); motor stall torque (datasheet; the fits wanted 0.3-0.5x of it); IMU height; centre of mass front/back |
| **Not modelled** | gearbox backlash, sensor noise, battery sag, pick-up detection |

How close it is (bare robot, gains 9600/48/6200/31; figures and tables in
`docs/figures/sim_fit/`): started from the robot's state with the robot's own
motor commands, the sim's next 0.3 s is 2.5-6 times closer to the robot than
with the old guessed model, on both push logs. Standing still does not match.
The robot sways smoothly, repeating every 1.3 s, with 0.7° tilt swings and
2.3 cm of travel. The sim sticks and lurches, repeating every 3.4 s, with 1.2°
swings and 8 cm of travel, because its low-speed friction and dead-zone model
is wrong (see `docs/2026-12-01-balance-sim-to-real.md` for what that later
cost). It stands with its filtered tilt at 1.7° on average, the robot at 0.2°.
Driving speed is 0.46 m/s (the firmware's target); a 0.5 s turn tap turns
about 30° (the robot about 45°, by eye).

### Scenes with walls and the simulated LiDAR

`python3 sim/run_scenes.py` runs the following-and-search scenes headless and
prints a line for each; `--log logs/scenes` saves each run as an `.npz`
(`run_scenes.load_run()` reads it back as `jetson/world.py` types). The scenes
(`sim/sim_world.py`) are a hallway, a pillar, a blind corner, a T-junction, a
chair in the way, someone crossing, a bystander, and a hard stop. Walls and
furniture are solid; people are two leg cylinders and a torso that the LiDAR
and camera see but the robot can't bump.

- `sim/sim_lidar.py`: a simulated LD19, 450 rays a turn at 10 Hz, cast from a
  point on the chassis so the scan plane tilts with the body and hits the
  floor when the robot leans. Points come clockwise, each at its own time and
  pose, already in the robot frame. Every point has a truth label (floor,
  wall, obstacle, person, mast wedge). Mount height and the mast's blind
  wedge are placeholders until the sensor is here.
- Detections: each camera frame (11 fps, 100° wide) gives a `Detection` for
  each person the camera can see past the walls, with the true range, a
  tracker number and a likeness. A scene can add dropouts and ID swaps, and
  someone hidden and seen again gets a new number, like BoT-SORT.
- The robot follows with today's `FollowController` (no map), so it loses
  you at the blind corner and T-junction and pushes into the chair. That is
  the baseline. Other controllers plug in through `run_scenes.run()`.

### The evaluation table (W13)

`python3 sim/evaluate.py` runs every scenario of the plan (hallway, pillar,
crossing, blind corner, T-junction, chair, bystander), plus four where the
person is really gone, to measure search (`sim/eval_scenes.py`: side-room,
two-doors, through-room, branch-room), under every condition,
10 trials each on all CPUs (about a minute per two conditions), and prints the
ablation table: success, identity switches, times lost and found again,
following-distance error, closest approach to walls and obstacles, time
touching them, and controller step time. `--scenes`, `--conditions`,
`--trials` and `--out results.json` narrow it or save every trial.

- Condition 1 is today's app (`FollowController`, no map). Conditions 2 to 5
  come from `jetson/stack.py`'s `make_controller(n)`.
- `N+beacon` adds the simulated beacon (`sim/sim_beacon.py`): a direction to
  you through walls, 10 Hz, 10° noise, 3% outliers. `5+beacon` against `5` is
  the plan's "what the beacon is worth". `1+beacon` just turns toward it with
  no map, which drives it into the wall at the blind corner.
- Scoring uses the sim's truth. A controller can offer `estimate()` (who it
  thinks it is following, odom x, y) for success and identity switches, and
  `beacon(reading)` to take the beacon. Jetson load and fps are robot-only.
- The table hands the stack perfect detections (true range, a "likeness" that
  always tells people apart), so it can't show identity or range problems.
  The app run below can.

### The app itself in the sim, on rendered camera pictures

`sim/run_app.py` runs `jetson/follow_person.py`'s own frame loop in the sim.
The app gets only what it gets on the robot: rendered camera pictures (1280 x
720, JPEG) through the real YOLO and BoT-SORT (`models/yolo26n.pt`, the same
ultralytics as the Jetson), the simulated LiDAR's scans and the robot's
telemetry. One click on the person starts it. Each run is scored like the
evaluation table and recorded to `logs/sim_app/<scene>_s<seed>.mp4`: the
camera view as the web page draws it, beside the app's map and estimate over
the truth.

- People are Microsoft Rocketbox avatars (MIT licence), posed standing and
  through a walk cycle by Blender: `python3 sim/people/make_people.py` (needs
  `brew install --cask blender`; writes `sim/people/assets/`, not in git).
- It needs YOLO, which the main Python doesn't have:
  `python3 -m venv ~/.venvs/carlab-sim && ~/.venvs/carlab-sim/bin/pip install ultralytics==8.4.218 lap==0.5.14 mujoco==4.0.1`,
  then `~/.venvs/carlab-sim/bin/python sim/run_app.py [scenes] [--seed N]`.
  It's a separate environment because PyTorch and conda's NumPy each bring an
  OpenMP library, and loading both crashes.
- On the Mac's GPU, YOLO gives the Jetson's boxes (all 324 test renders: the
  same boxes, edges within 1.4 px) at 36 ms a picture. A 20 s scene takes
  about 20 s.
- Scenes: the evaluation's, plus `lookalike` (someone in the same clothes
  crosses beyond you). The camera's settings (`sim/sim_camera.py`: 100° wide,
  0.40 m up, aimed 10° up) are the app's placeholders, told to the app as if
  measured.

### Talking to the robot in the sim

`sim/run_voice.py` adds the talking robot to the run above: synthetic people say
commands, with noise and the robot's own voice mixed in, and the sound goes through
`jetson/voice.py`'s own code into the app. Each scene checks what the robot did and
said, and is recorded with its sound to `logs/sim_voice/<scene>_<controller>_s<seed>.mp4`.

- It needs, in the same environment, `pip install pyserial sherpa-onnx==2.0.4 miniaudio==1.73`,
  then `bash jetson/setup/voice_models.sh --sim` and `bash jetson/run_llm.sh` (`brew
  install llama.cpp`) in another terminal.
- `~/.venvs/carlab-sim/bin/python sim/run_voice.py [scenes] [--seed N] [--controller stack]`. Scenes:
  `red-shirt`, `switch` (red, then blue), `two-reds` (it has to ask), `no-red`
  (someone in pink).
- It draws clothes in their true colours (`sim_camera.TRUE_COLOURS`). The other runs
  draw them darker and stronger than the textures are, so pink looks red; those are
  the pictures `target_lock.py`'s thresholds were fitted on.

### Logging the robot and comparing it with the sim

The firmware sends one CSV line every 5 ms on the USB-C port (230400 baud): tilt, gyro,
encoders, each PID term, motor PWM, battery voltage, loop latency, the Jetson
command in use, and the ultrasonic distance and stop state.
`Telemetry_Send()` in `APP/app_control.c` sends it; `TELEMETRY_EVERY` sets
the rate (0 = off). The columns are listed in `tools/log_robot.py`.

1. Flash the firmware, plug in the USB cable, Run Task → **Record robot log
   (USB cable)**. It prints a live status line.
2. Start the robot (KEY1 twice) and let go. The recorder shows nothing
   until the first press, because the control loop starts only then. The
   power switch must be on too: on USB power alone the battery reads about 5 V,
   and below 9.6 V the motors stay off. Drive with Run Task → **Drive
   robot (Bluetooth)** in a second terminal. A useful run: stand still 10 s,
   hold forward 2 s, wait, tap Right once, wait, give it a gentle push.
3. Ctrl-C the recorder. The log is in `logs/robot_<date>_<time>.csv`.
4. Open that CSV in VS Code and Run Task → **Compare open log with sim**
   (`python3 sim/compare.py logs/<file>.csv`). The sim replays the same
   commands from the moment the motors came on, then prints max tilt,
   speed, turn angle and wobble frequency per command, robot vs sim, and
   saves `logs/<file>_vs_sim.png`.

Change the guessed numbers in the model until the two match, not the gains.
The cable pulls on the robot a little, so keep it slack. If the turn rates
come out with opposite signs, the real gyro's z axis is the other way round
from the sim's; flip `gyro_turn` in `Robot.tick()`.

### Measuring the motors

A separate firmware build drives both wheels through fixed PWM steps instead
of balancing (`Motor_Test()` in `APP/app_control.c`), so the sim's motor
numbers can be fitted to the real motors.

1. Run Task → **Flash motor test firmware** (`make flash-motor-test`).
2. Put the robot upside down or lift it so the wheels spin freely, and switch
   the power on. Run Task → **Record motor test (USB cable)**
   (`python3 tools/motor_test.py`), then press KEY1 twice. The wheels start
   2 s later and run for about a minute, forward then backward. The power
   switch is the emergency stop. The recorder stops by itself when the test ends.
3. Open the CSV in `logs/` and Run Task → **Fit motor model to open log**
   (`python3 sim/fit_motor.py logs/<file>.csv`). It prints the speed at each
   PWM and the fitted dead zone, back-EMF, friction and rotor inertia, and
   saves a plot. It needs scipy, which the python.org Python has.
4. Flash the normal firmware back (**Flash firmware to robot**).

The free wheels only show the motor's numbers relative to its stall torque,
so that one comes from the datasheet. A free wheel also draws little current,
so check the result against a balancing log.

### Fitting the body (push test)

The centre of mass height, the body's pitch inertia, the real motor strength,
the dead zone under load and the IMU's tilt offset come from watching the
robot recover from pushes.

1. Power on, KEY1 twice, let it balance on the floor with the USB cable slack.
   Run Task → **Record robot log (USB cable)**.
2. Let it stand 10 s, then for a minute or two: tilt it 5-15° and let go, or
   tap it at the top, forwards and backwards, a few seconds apart. Take your
   hand off quickly; the fit drops the moments a hand is on it. Ctrl-C.
3. Open the CSV and Run Task → **Fit body to open log**
   (`python3 sim/fit_body.py logs/<file>.csv`, 10-25 minutes). Every 0.2 s it
   starts the sim in the robot's state, plays the robot's own logged PWM for
   0.3 s and compares. It prints the fitted numbers, what to put into
   `balance_car.xml` and `balance_sim.py`, and saves a plot.

Tested on a sim-made log with known answers and 12 random pushes: dead zone
1441 vs 1440, the rest within 8-15% (centre of mass 49 vs 55 mm, inertia +15%,
motors 0.78 vs 0.85, tilt offset 1.25 vs 1.5°). On the real robot, the two
push tests agreed on the dead zone, centre of mass and tilt offset but not on
inertia and motor strength, so only the first three went into the sim. Just
push it: tilting it by hand makes it drive while held, which the fit can't use.

The meshes come from github.com/Chenghao-Zheng/carerobot_slam_ros2, a copy of
Yahboom's ROS files with no license, so don't republish them. The body mesh
is the ROS version (it has a lidar on top), reduced to 25k triangles to fit
MuJoCo 3.2's 200k limit. The wheels are unchanged.

## Enclosure (CAD)

`cad/enclosure.py` builds a Jetson Orin Nano dev-kit case with the ELP USB
camera on a 5" tilting mast (lens axis 127 mm above the lid). Every
dimension is a constant at the top of the file.

```
python3 -m venv cad/.venv && cad/.venv/bin/pip install -r cad/requirements.txt
cad/.venv/bin/python cad/enclosure.py     # -> cad/out/*.stl, *.step, *.3mf, all_parts.3mf (one plate), assembly.step, previews
cad/.venv/bin/python cad/battery_riser.py # -> cad/out/battery_riser.* (battery pack under the case, docs/2026-12-09-battery-placement.md)
cad/.venv/bin/python -m pytest cad -q     # fit checks: camera STEP, kit envelope, reference case
```

STLs come out already in print orientation (no supports needed); PETG or PLA,
3 walls, 20% infill.

Hardware:

| Qty | Part | Where |
|---|---|---|
| 4 | M2 x 20 socket/pan head | camera front -> through PCB -> self-tap into back cover |
| 1 | M3 x 20 bolt + M3 nut | tilt pivot (nut sits in the hex pocket; tighten to hold the angle) |
| 4 | M3 x 10 bolt + M3 nut | stand base -> lid (nuts in the pockets under the lid) |
| 4 | M3 x 12 self-tapping (or machine screw) | lid -> tray side walls |

The Jetson stays on its stock black base: lower the kit into the tray (ports
toward the open edge), the base sits on four posts, and four pegs in the lid
press on the stock board screws when the lid goes on. Nothing screws into the
Jetson. The pocket, posts, pegs, port heights and fan grille come from
[this MakerWorld case](https://makerworld.com/en/models/3445740), which was
designed against NVIDIA's official dev-kit STEP model and printed on a real
kit; `pytest cad` checks ours against it when its STEP is in
`vendor/ref_cases/makerworld_3445740/` (not in git). No opening for the 40-pin
header.

## The Jetson

Jetson Orin Nano Super (JetPack 7.2) on the robot. From the Mac: `ssh jetson`
(Tailscale, so any network works). Python lives in `~/carlab/.venv` there
(PyTorch 2.14 for CUDA 13, Ultralytics). Edit `jetson/` here, copy it with
`bash jetson/sync.sh` (Run Task **Copy Jetson code to the Jetson**), run it there.

| File | What it does |
|---|---|
| `jetson/link.py` | `RobotLink`: send `drive(m/s, deg/s)` over the USB cable, read telemetry (`latest`). Also the telemetry column list |
| `jetson/follow.py` | Follow controller: person's bearing + distance -> speed + turn rate |
| `jetson/step_test.py` | Speed/turn steps, asked vs measured, after a gyro-sign check (`--sim` for the sim) |
| `jetson/safety.py` | `SafetyGate`: last check before a command is sent; stops on stale telemetry, scans or camera, LiDAR stop zone, search time limit |
| `jetson/ultra_bench.py` | Bench test for the firmware's ultrasonic stop: streams one `$V` command and prints the ultrasonic reading and stop state |
| `jetson/live_seg.py` | Live YOLO segmentation to a browser, or `--window` on the Jetson's monitor |
| `jetson/odometry.py` | `Odometry`: pose (x, y, heading, pitch) from the telemetry's encoders and turn gyro; `pose_at(t)` for deskewing scans |
| `jetson/square_test.py` | Drives a 2 m square by odometry; how far from the start it really ends is the odometry's error (`--sim` for the sim) |
| `jetson/follow_person.py` | Click a person in the browser, the robot follows them. `--controller stack --condition 2-5` runs the following-and-search stack; the default is today's direct following. `--record` saves each follow session to `runs/`, `--record-world` the top-down view every frame. The frame log in `logs/` times each step (`ms_*` columns) |
| `jetson/target_lock.py` | Who the clicked person is, by looks only: OSNet looks, an online classifier of them against the people around them (refit every 0.5 s), evidence per track number. No position |
| `jetson/appearance.py` | OSNet-AIN x1.0 looks (512 numbers per box). On the Jetson's GPU: BatchNorm folded, fp16, CUDA graphs: about 6 ms for 1 person, 17 ms for 4. Needs `models/osnet_ain_x1_0_msmt17.pth` (where from: `docs/superpowers/specs/2026-12-11-osnet-look-design.md`; `jetson/osnet_ain.py` is the model, copied from the authors) |
| `jetson/stack.py` | The whole following-and-search stack in one object: scan cleanup, legs, person filter, map, goal, A*, RMPs, safety gate. `make_controller(condition)` for the sim and the evaluation |
| `jetson/world.py`, `scan.py`, `legs.py`, `person.py`, `grid.py`, `astar.py`, `frontiers.py`, `rmp.py`, `goals.py`, `search.py` | The stack's parts, in order: shared types, scan cleanup (tilt filter, deskew, mask), leg finder, person filter, occupancy grid, A*, frontiers, RMPs, goal choice, frontier search. Each has a `test_*.py` |
| `jetson/ld19.py` | Reads the LD19 LiDAR (finds its CP2102 adapter). `python3 jetson/ld19.py` prints scans/s, points/s and the range ahead; `--record` / `--replay` save and play the raw bytes |
| `jetson/camera_lidar_calib.py` | Fits the camera's position, yaw and field of view against the LD19 from a person standing at a few spots; saves `calib/camera_lidar.json` |
| `jetson/topdown.py` | Top-down view data (scan, map, person estimate, route, goal) and its `/world` endpoint; drawn by `topdown.js` on the follow page or `/topdown` |
| `jetson/topdown_replay.py` | Play a recorded top-down log in the browser, a sim scene run (`--sim RUN.npz`), or `--demo` |
| `jetson/nav_replay.py` | Replay a top-down log (`follow_person.py --record-world`) through a fresh map and the navigator: the command it would send at given times. `--drop-rear` leaves out the robot's own body |
| `jetson/setup/ch341.sh` | Builds/installs the USB driver the Jetson lacks for the robot's CH340 chip |
| `jetson/voice.py` | The talking robot: "follow the person in the red shirt", "stop", and a conversation. Runs beside `follow_person.py --voice`; see below |
| `jetson/voice_mind.py`, `voice_speech.py`, `voice_audio.py`, `robot_client.py` | Its parts: commands, persona and language model; voice detection, stop word, speech to text and back; microphone and speaker; the follow app's `/voice/` endpoints |
| `jetson/shirts.py` | Shirt colours per box and who matches. Only picks who to follow: `target_lock.py` keeps them |
| `jetson/setup/voice_models.sh`, `jetson/run_llm.sh` | Get the speech and language models (1.3 GB); run the language model |
| `jetson/record_run.py` | Record a real run (frames, tracked boxes, telemetry) into `~/carlab/runs/<name>/` (`run_files.py`: the format) |
| `jetson/label_run.py` | On the Mac: click who the target is every few frames of a run |
| `jetson/reid_compare.py` | `TargetLock` vs the tracker alone on labelled runs; prints the cosine band (`COS_LO`, `COS_HI`) to refit `target_lock.py` with |
| `jetson/run_video.py` | Draw a recorded run as a video: every box grey, the app's chosen box green |
| `jetson/bench_yolo.py` | Export YOLO to TensorRT and time it against the `.pt`, with and without BoT-SORT's ReID |
| `jetson/camera_check.py` | Measure the camera's field of view (and where the height goes) |

What to run on the robot for these: `docs/2026-12-02-w9-perception-checks.md`.

### The talking robot

Say "follow the person in the red shirt". The robot picks them out, follows them
1 m behind, and talks to them as if it were alive. They can answer. "Stop" from
anyone stops it; so do "go away", "leave me alone" and the like while it's silent.
Everything runs on the Jetson and no audio is saved. **The whole thing has run in the
sim only.** On the Jetson, the language model has been timed next to the follow app:
it fits, and answers start in 0.6 s.

Once, on the Jetson:

- `~/carlab/.venv/bin/pip install sherpa-onnx==2.0.4 miniaudio==1.73`
- `bash ~/carlab/jetson/setup/voice_models.sh`
- llama.cpp's ready-made
  [Vulkan build for 64-bit Arm](https://github.com/ggml-org/llama.cpp/releases/tag/b10090)
  (`llama-b10090-bin-ubuntu-vulkan-arm64.tar.gz`), its `llama-server` on the PATH
- Sound: `sudo usermod -aG audio <account>`, then log in again. For a Bluetooth
  speaker, NVIDIA's Bluetooth service also has sound turned off (`systemctl cat
  bluetooth`: `--noplugin=audio,a2dp,...`)

Only one program can use the camera, so stop the follow service first (`sudo systemctl
stop ty-follow`). Then, in three terminals, with `~/carlab/.venv` active:

```
python3 ~/carlab/jetson/follow_person.py --voice --pitch 13
bash ~/carlab/jetson/run_llm.sh
python3 ~/carlab/jetson/voice.py            # --devices lists microphones and speakers
```

- **Keep the follow page open.** Its Stop button is the sure way to stop. As ever,
  Follow turns off 3 s after the page closes, and a spoken "follow" is refused
  without it.
- **`--pitch` matters, and 13 is an ESTIMATE.** In the 2026-12-11 recordings the camera
  points up by 14 degrees (median of 31 standing people; half of them gave 7 to 19, single
  ones 0 to 24). Left at 0, the app puts people about 0.8 m nearer than their height says,
  and looks for shirts on their jeans. Before a demo, have someone stand 2-3 m away, all in
  view, and use the page's "aim seen".
- **Try the shirt in the demo room first.** The colours were set on the sim and on one
  evening's pictures from the lab, where nobody wore a red shirt.
- **Leave `--controller` alone** (camera only). The LiDAR stack isn't working well up
  close yet (`docs/2026-12-11-following-on-the-robot.md`).
- **Bluetooth speaker:** it plays late, so add `--speaker-delay 0.25` to `voice.py`, and
  more if the robot answers itself.
- **Don't count on a spoken "stop" while the robot talks.** In simulated sound it
  worked every time while the robot was silent, 1 s after the first sound. While the
  robot talked it depended on how loud the robot is at its own microphone: 90 % with
  it half as loud there as the person, 76 % as loud, 37 % twice as loud. Point the
  speaker away from the microphone.
- It can only pick someone the camera sees down to their feet, so from about 1.5 m.
  Two people in the colour: it asks "left or right?" (its own left).
- Without the language model it still takes commands, and answers with written lines.

Design, numbers and limits: `docs/superpowers/specs/2026-12-11-talking-robot-design.md`.

With a LiDAR map in the live viewer, **Save map** writes a timestamped
snapshot to `~/carlab/logs/maps` or the directory set by `--map-dir`.
Open the saved `.jsonl` file with `jetson/topdown_replay.py`.
With following off, **Clear map** starts a fresh grid from the next scan.

The firmware takes `$V,<speed mm/s>,<turn deg/s>#` (forward and left
positive, up to 500 mm/s and 120 deg/s) in Standard mode, and stops by
itself 0.3 s after the last one: send at least every 0.1 s. A Bluetooth key
press while the Jetson drives latches the robot until the Jetson's commands
pause for 0.3 s; `python3 tools/drive.py --estop` is a stop button (space)
that sends nothing else, apart from a stop when it connects and when you quit.
First time on the robot: `docs/2026-11-26-test-day.md`.

The sim runs the same command (`sim/drive_cmd.py`, checked against the C
file), and `sim/check_follow.py` (`--view` with `mjpython`) follows a walking
stand-in with `jetson/follow.py`.

## Where the balance code is

| File | What it does |
|---|---|
| `APP/app_control.c` → `HAL_GPIO_EXTI_Callback` | The control loop. Runs each time the MPU6050 signals new data; reads encoders, runs the PID loops, sets motor PWM |
| `APP/PID/pid_control.c` | `Balance_PD` (upright), `Velocity_PI` (speed), `Turn_PD` (steering) and their gains |
| `BSP/Bluetooth/app_bluetooth.c` | `deal_bluetooth` (Bluetooth) and `deal_usb` (cable) collect `$...#` packets, each in its own buffer; `Protocol` parses key packets into movement commands / PID updates |
| `APP/drive_cmd.c` | The Jetson's `$V,<speed mm/s>,<turn deg/s>#` command: drive state 14, 0.3 s timeout, stop latch, turn-rate loop. No HAL: `make test` runs `test/test_drive_cmd.c` on the Mac; `sim/drive_cmd.py` is its copy |
| `APP/ultra_guard.c` | The ultrasonic stop: slows the Jetson's forward speed from 45 cm and stops it at 25 cm. No HAL, `make test` covers it; bench test in `docs/2026-12-02-ultrasonic-stop-bench-test.md` |
| `BSP/myenum.h` | Movement states (`enRUN`, `enBACK`, …) and mode list |
| `APP/mode/app_mode.c` | Mode selection menu and per-mode gains |
| `BSP/Usart1/bsp_usart.c` | USART1 = the USB-C port (230400 baud; flashing still uses 115200): drive commands in, telemetry out (the Jetson's commands arrive here) |

## Notes

- Build flags match Yahboom's CubeIDE Debug build (`-O0 -g3`). Our binary
  is within 0.2% of theirs; the small difference is GCC 15 vs their 12.3.
- 6 source files had Chinese comments in GBK encoding; they were converted
  to UTF-8 (comments only, the compiled binary is byte-identical).
- The build prints 7 warnings, all in Yahboom's code and also present in
  their build. One is real: `APP/APPLidar/app_lidar_car.c:482` ends a `//`
  comment with `\`, which also comments out the next line. Only matters for
  the lidar wall-follow mode.
- Opening the USB serial port may reset the board, because DTR/RTS are wired
  to RESET/BOOT0 for flashing. `make monitor` keeps both lines idle; in
  Python set them before opening:
  `s = serial.Serial(); s.port = PORT; s.baudrate = 230400; s.dtr = False; s.rts = False; s.open()`

## Flashing troubleshooting

- **The board needs a USB-A connection.** Its USB-C socket has no 5.1k
  resistors on the CC pins, so a Mac's USB-C port never switches on with a
  C-to-C cable (the board doesn't appear at all). Use a USB-C→USB-A
  adapter or hub on the Mac plus a USB-A→USB-C cable. The Jetson's USB-A
  ports are fine.
- **The board needs WCH's driver on macOS.** The USB chip is a CH340K
  (`1a86:7522`); macOS's built-in driver only covers `7523`/`55d4`. Install
  CH34XSER_MAC.ZIP from wch-ic.com and allow its driver extension in
  System Settings. The port then appears as `/dev/cu.wchusbserial…`.
- `No board found`: wrong cable (charge-only) or port didn't enumerate.
  Check `system_profiler SPUSBDataType` for "USB Serial" / `0x1a86`.
- `Failed to init device` for every boot sequence: turn the power switch
  on, close any open serial monitor, try another USB port. Then compare the
  DTR/RTS wiring in Yahboom's schematic (Drive → Hardware-Info → SCH) with
  the `BOOT_SEQ_CANDIDATES` in the Makefile.
