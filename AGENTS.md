# Taking over this project

Read this first, then the README for how each part works. Keep both short and
in the same plain style.

## What it is

A Yahboom two-wheel balancing robot carries a Jetson Orin Nano Super and a USB
camera. Its STM32 firmware is built with GCC on a Mac (`firmware/`). The goal:
follow a person you click on, keep them while they're hidden, find them again
when they're lost, and drive around obstacles, all without a beacon. The plan,
with stages, pass checks and the evaluation, is
`docs/superpowers/specs/2026-12-02-beacon-free-following-and-search-plan.md`.

## Where it stands (2026-12-12)

| Part | State |
|---|---|
| Balance with the Jetson and camera on | Works on the robot. Gains in `firmware/APP/mode/app_mode.c` (Normal), dead zone in `APP/app_motor.c`. The story is in `docs/2026-12-01-balance-sim-to-real.md` |
| Jetson drives the robot (`$V` commands), click-to-follow at 0.5 m | Works on the robot: `jetson/follow_person.py`, default `--controller direct` |
| Following-and-search stack, W0-W13 | The Dec 11 robot version (`--controller stack --condition 5`) spun at Follow start and chased close losses. Merged 2026-12-12: direct steering on a clear approach, A* and RMPs only for detours, braking and looking round when lost up close. On the robot 2026-12-13 with Ty's `w18-far-loss` and `w18-close-loss`: both Follow starts turned the right way, every re-find was the right person. It lags: the person was over 1.5 m away 57% of the time. See `docs/2026-12-12-follow-replay.md` and `docs/2026-12-13-afternoon-run.md` |
| Firmware ultrasonic stop (`firmware/APP/ultra_guard.c`) | Merged, not flashed, bench test not done |
| W9 perception tools (run recorder, TensorRT timing, camera field of view) | Merged, not run on the Jetson yet |
| Who the person is (`target_lock.py`) | On main, 2026-12-11: by OSNet looks only (colour removed), with an online classifier and evidence per track number. Sim 15/15. On the robot since 2026-12-11; cosine band refit on three labelled real sessions (0.62 / 0.85). OSNet costs about 23 ms a frame, which slowed the loop from 8.3 to 6 Hz |
| Frame rate of the follow loop | 6.5 Hz driving on 2026-12-11 (9.5 standing still). Causes and fixes: `docs/2026-12-12-frame-rate.md`. Merged 2026-12-12 (PR 28): YOLO as one CUDA graph; the tracker's GMC, the LiDAR scan and the page's picture each in a thread beside the loop; the CPU clock held up for the app's threads (`cpu_clock.py`, no sudo); a faster map and planner. Track, looks and scan on recorded frames: 77 ms to 50 ms. 15.4 Hz driving on the robot, 2026-12-13. `python3 jetson/loop_timing.py LOG` checks a drive. The search's 0.37 s stop once a second is fixed on 2026-12-13 (the walk search runs a slice a frame), not yet on the robot. Still open: settings counted in frames act faster at 15 Hz; the Jetson is in 25 W mode |
| LD19 LiDAR | Mounted and in use. Height, offset and blind wedge still need measuring. Standing still, it sees returns 0.15-0.28 m behind it, 110-160 deg off ahead on both sides: the robot's own frame, not a wall (they move with the robot: the same at six spots and headings in `logs/topdown_20261211_223954.jsonl`). The stack ignores walls behind while driving forward, but they still go into the map |

Unmerged work on GitHub:
- **`w7-person-search`** has one commit made after it was merged (`d0ffbc6`).
  Viewpoints stand back from walls, unreachable ones are dropped, and jumps in
  the trail are ignored. It overlaps `4739398` on main, which makes the stack
  hold at a spot and start its reachability walk from clear floor. Reconcile
  the two before merging.
- **`w10-lidar-mount`** (no PR yet) has three parts:
  - an LD19 bracket (`cad/lidar_mount.py`), low and in front of the mast;
  - a sim check finding that the speed loop's integral clamp, not the motors,
    caps the speed at about 0.65 m/s;
  - `docs/2026-12-02-lidar-mount-power-speed.md`, on the mount, power and cables.

## What to do next

First, check the cases in `docs/2026-12-12-follow-replay.md` on the robot.
Ty's web service has its own authentication in `follow_person.py`. Preserve it.

Then follow the plan's build order:

1. **When the LD19 arrives (stage 0):**
   - Mount it (w10's bracket) and check it with `python3 jetson/ld19.py`.
   - Measure `--lidar-height`, `--lidar-x`, `--lidar-mount` and `--level-pitch`
     (options of `follow_person.py`).
   - Learn the blind wedge with `scan.learn_mask()`.
   - Log hard braking to set the tilt filter's margin.
   - Re-run the balance push test with the LiDAR on.
2. **Firmware:** flash the ultrasonic stop, then run
   `docs/2026-12-02-ultrasonic-stop-bench-test.md`.
3. **Stage 1:** `jetson/square_test.py`, `jetson/camera_check.py` (field of
   view), `jetson/camera_lidar_calib.py`.
4. **Stage 2:** record real follow sessions (`follow_person.py --record`),
   watch them (`run_video.py`), label them and refit `target_lock.py`'s
   cosine band with `reid_compare.py`.
5. **Then:**
   - Run `follow_person.py --controller stack --condition 3` with the top-down
     view open, then condition 5.
   - Run the robot trials for the evaluation table.

Tom still has to decide:
- **The deadline:** it sets how far down the list to go.
- **Where the LiDAR finally mounts:** it moves the balance point.

**Placeholders to measure:** search the code for `MEASURE` and `GUESS`. The
main ones:
- the camera's field of view, height and tilt in `jetson/geometry.py` (or pass
  `--hfov`, `--cam-height`, `--pitch`);
- the LiDAR settings above (`StackConfig` in `jetson/stack.py`);
- `ROBOT_HALF_WIDTH` in `sim/evaluate.py`.

## How to work here

- **Tests, no robot needed, about a minute:** `bash tools/run_tests.sh` runs
  the firmware host tests and every Python test in `sim/`, `jetson/` and
  `tools/`. It needs a `python3` with numpy, opencv and mujoco.
- **Sim checks:** `python3 sim/check_follow.py` (today's app) and
  `python3 sim/evaluate.py` (the ablation table).
- **Firmware:**
  - `cd firmware && make`, `make flash`, `make test`.
  - The build prints 7 warnings, all in Yahboom's code.
  - Yahboom's files use Windows line endings. Keep them, or every edit becomes
    a whole-file diff.
- **Jetson:**
  - Edit `jetson/` here, copy it with `bash jetson/sync.sh`, and run it there.
    Tom reaches it with `ssh jetson` (Tailscale).
  - Python is `~/carlab/.venv`. Models live in `~/carlab/models`, not in git.
  - sudo needs Tom's password, so give him the command instead.
  - Over ssh, `pkill -f <name>` kills the ssh command itself when the name is
    in its text. Stop processes in a separate call.
  - Only one program can hold the camera at a time.
- **Don't trust the sim on fast effects.** It favoured a dead zone of 1400,
  which shook the real robot at 8-19 Hz. Test any change to
  `MOTOR_IGNORE_PULSE` or the balance gains on the robot.
- **Docs:** short sentences, units, and where each number came from (measured,
  fitted or placeholder). Add new tools to the README.
- **Git:** ask Tom before pushing to main. Ty's workstreams came in as PRs.

## Robot gotchas

- **Opening the robot's USB port from a Mac resets the STM32,** because
  DTR/RTS are wired to reset. Open it before pressing KEY1, or use the Jetson.
- **KEY1:** the first press starts the control loop and telemetry. The second
  press, with the robot upright, starts the motors. The mode is locked to
  Standard.
- **USB:** the robot needs a USB-A port, and the Jetson's USB-C port is device
  mode only.
  - The robot's CH340 needs `jetson/setup/ch341.sh` on the Jetson. That's done.
  - The LD19's CP2102 driver is already in the Jetson's kernel.
- **Stopping:** the robot stops 0.3 s after the last `$V` command, but
  Bluetooth key commands keep going. `python3 tools/drive.py --estop` is a stop
  button.
- **Cables:** a taut USB cable pulls the robot forward until it stops. Keep it
  slack.
