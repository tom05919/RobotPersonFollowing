# Milestone 1: the Jetson drives the robot — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Jetson sends speed and turn-rate commands to the robot over the
USB cable, the firmware tracks them and stops on its own when they stop, and
a click-to-follow web app on the Jetson drives the robot after one person.

**Architecture:** A HAL-free C module (`APP/drive_cmd.c`) holds the new
command's state machine, timeout, stop latch and turn-rate loop; the existing
Yahboom loop calls it. The sim gets a line-by-line Python copy, checked
against the C code compiled for the Mac. On the Jetson, `jetson/link.py`
talks to the board and `jetson/follow.py` turns where the person is into a
command; `jetson/follow_person.py` adds the camera, YOLO tracking and the web
page.

**Tech Stack:** STM32F103 C (GCC 15, HAL), Python 3.12, MuJoCo, pyserial,
Ultralytics YOLO26n-seg + BoT-SORT on the Jetson, stdlib `unittest` (no
pytest on the Mac).

**Spec:** `docs/superpowers/specs/2026-11-25-jetson-drive-interface-design.md`
(the person-following stack it sits in: this conversation's stack review).

## Global Constraints
- Packet: `$V,<speed mm/s>,<turn deg/s>#`, whole numbers, forward and left (CCW from above) positive. Example `$V,300,-45#`.
- Limits: speed +/-500 mm/s, turn +/-120 deg/s, clamped in the firmware.
- Timeout 0.3 s = 60 ticks of the 5 ms loop. Caller sends at least every 0.1 s; `link.py` never repeats on its own.
- Latch: a key packet while a `$V` arrived in the last 0.3 s latches; `$V` ignored while latched; clears 0.3 s after the last `$V`.
- New state `enVELOCITY` goes at the end of `enCarState` (= 14). `$V` accepted only in `mode == Normal`.
- `Move_X` is not used for `$V`. Key-command driving and `--check` output must not change.
- Turn push limit 850 (the spin keys' push). Gyro at rest 7.5 raw is subtracted. 16.4 raw per deg/s.
- 1 mm/s = 0.0627 encoder counts per tick, both wheels summed.
- USART1 230400 baud, telemetry every tick. New columns appended: `cmd_speed`, `cmd_turn`, `latched`.
- Opening the port must never pulse DTR/RTS (wired to RESET/BOOT0).
- Never push to GitHub. No Claude co-author lines in commits.

## Review Focus
1. **Bluetooth stop while the Jetson streams over USB.** Both UARTs feed one parser today, so bytes interleave and the stop can be lost. Expect the stop to land every time → Task 1 gives each UART its own parser buffer; test `test_two_sources_do_not_mix`.
2. **Malformed or partial `$V`** (`$V,abc#`, `$V,300#`, `$V,99999,0#`). Expect it ignored or clamped, never "stop and spin". → `test_parse_rejects_malformed`, `test_parse_clamps`.
3. **Turn sign wrong on the real robot.** Expect a bounded spin, not a runaway → push limit test `test_turn_push_saturates`, plus test-day step 3 checks the sign before any closed-loop run.
4. **Script killed mid-drive, or the Jetson's USB cable pulled.** Expect a stop within 0.3 s → `test_timeout_exits`, and the robot test.
5. **Opening the serial port on the Jetson resets the robot.** Expect nothing to happen → patched driver (Task 7) and test-day step 2.

---

### Task 1: Firmware command module, parser split, integration

**Files:**
- Create: `firmware/APP/drive_cmd.h`, `firmware/APP/drive_cmd.c` (no HAL includes: `<stdint.h>`, `<stdlib.h>` only)
- Create: `firmware/test/test_drive_cmd.c`; Makefile target `make test` (host `cc`, runs it)
- Modify: `firmware/BSP/myenum.h` (`enVELOCITY` after `enError`), `firmware/BSP/Bluetooth/app_bluetooth.c` (`deal_bluetooth` per-source buffers, `$V` branch at the top of `Protocol()`), `firmware/BSP/Usart1/bsp_usart.c` (USART1 uses its own source), `firmware/APP/PID/pid_control.c` (`Velocity_PI`, `Turn_PD`), `firmware/APP/app_control.c` (tick + telemetry)

**Interfaces (produces):**
```c
#define DRIVE_TIMEOUT_TICKS 60
#define DRIVE_SPEED_LIMIT   500
#define DRIVE_TURN_LIMIT    120
typedef enum { DRIVE_NO_CHANGE, DRIVE_ENTER, DRIVE_EXIT } DriveEvent;
int        DriveCmd_Parse(const char *pkt, int *speed_mm_s, int *turn_dps); /* 1 = valid, clamped */
void       DriveCmd_PostVelocity(int speed_mm_s, int turn_dps);   /* main loop */
void       DriveCmd_PostKey(void);                                 /* main loop, any key packet */
DriveEvent DriveCmd_Tick(void);                                    /* ISR, before the PID loops */
float      DriveCmd_SpeedCounts(void);       /* Movement for Velocity_PI */
int        DriveCmd_TurnPush(float gyro_turn_raw, int motors_off); /* Turn_PD output, right turn + */
int DriveCmd_CmdSpeed(void); int DriveCmd_CmdTurn(void); int DriveCmd_Latched(void); int DriveCmd_Active(void);
void       DriveCmd_Reset(void);
```
Main-to-ISR hand-off: the main loop writes a mailbox (values, `busy` flag, sequence counter written last); `DriveCmd_Tick` copies it only when the counter changed and `busy` is 0. A key event in the same tick as a `$V` is processed first.

Turn loop (left-positive rate, output negated because a positive `Turn_PD` turns right):
```
rate = TURN_GYRO_SIGN * (gyro_raw - TURN_GYRO_OFFSET) / 16.4
err = target - rate
integral += err * 0.005 unless the output is saturated in err's direction; clamp to +/-TURN_I_LIMIT
push = -(TURN_FF*target + TURN_KP*err + TURN_KI*integral), clamp +/-850
```
Integral cleared when motors are off and on enter/exit. Gains start as placeholders and are set in Task 2.

- [ ] Write `test_drive_cmd.c` (plain asserts): `test_parse_ok` (`"$V,300,-45#"` → 300, -45), `test_parse_rejects_malformed` (`"$V,abc#"`, `"$V,300#"`, `"$V,300,1x#"`, `"$1,0,0,0,0,0,0,0,0,0#"` → 0), `test_parse_clamps` (`"$V,99999,-999#"` → 500, -120), `test_enter_on_first_packet`, `test_timeout_exits` (EXIT on tick 60 after the last packet, not 59), `test_key_latches_and_clears`, `test_key_without_stream_does_not_latch`, `test_latched_ignores_velocity`, `test_speed_counts` (300 mm/s → 18.81 +/-0.01), `test_turn_push_sign` (target +60, gyro at rest → push < 0), `test_turn_push_saturates` (|push| <= 850 for any input), `test_integral_cleared_when_off`.
- [ ] `make test` fails (no module). Implement `drive_cmd.c`. `make test` passes.
- [ ] Parser split: `deal_bluetooth(u8)` keeps its signature for UART5; add `deal_packet_byte(PacketParser *p, u8 byte)`; each source has its own buffer, a finished packet is copied to `inputString` with `newLineReceived = 1`. Host test `test_two_sources_do_not_mix` interleaves `"$V,100,0#"` and `"$0,0,0,0,0,0,0,0,0,0#"` byte by byte through two parsers and gets both packets intact (put the parser in `drive_cmd.c`'s neighbour `packet_parser.c` if it needs to be host-testable).
- [ ] `Protocol()`: first, if `ProtocolString[1]=='V'`: parse; if valid and `mode == Normal`, `DriveCmd_PostVelocity`; clear and return. Before the existing `switch`: `DriveCmd_PostKey()`.
- [ ] `HAL_GPIO_EXTI_Callback`: after reading sensors and before `Balance_PD`, map `DriveCmd_Tick()`: ENTER → `g_newcarstate = enVELOCITY`; EXIT → `enSTOP` if still `enVELOCITY`. `Velocity_PI`: `else if (g_newcarstate == enVELOCITY) Movement = DriveCmd_SpeedCounts();` before the `Move_X` branch. `Turn_PD`: in `enVELOCITY` return `DriveCmd_TurnPush(gyro, Turn_Off(Angle_Balance, battery))` (Weight_M scaling not applied: `$V` is Normal-only).
- [ ] Telemetry: append `DriveCmd_CmdSpeed(), DriveCmd_CmdTurn(), DriveCmd_Latched()`.
- [ ] `cd firmware && make` builds with no new warnings; `make test` passes. Commit.

### Task 2: Sim mirror, C parity, tuning, checks

**Files:**
- Create: `sim/drive_cmd.py` (class `DriveCmd`, same methods as the C module, snake_case: `parse`, `post_velocity`, `post_key`, `tick`, `speed_counts`, `turn_push`, `cmd_speed`, `cmd_turn`, `latched`, `active`)
- Modify: `sim/balance_sim.py` (`Firmware.receive(packet: bytes)`, state `"velocity"` = code 14, `TURN_GYRO_OFFSET` added to the simulated gyro, new telemetry columns, `--check` adds a velocity section with pass/fail)
- Create: `sim/test_drive_cmd.py` (unittest: builds `firmware/APP/drive_cmd.c` as a shared library with `cc`, drives C and Python with the same 2000 random events, outputs equal; push within +/-1)
- Create: `sim/test_velocity.py` (unittest, slow): the design's Done-means sim checks

- [ ] Parity test fails (no `sim/drive_cmd.py`); write the mirror; it passes.
- [ ] Measure in the sim: steady turn rate for constant pushes (100..850), fit `TURN_FF`; tune `TURN_KP`, `TURN_KI`, `TURN_I_LIMIT` until `test_velocity` passes; copy the values into both files; parity still passes.
- [ ] `test_velocity`: `test_turn_rate_steps` (10, 30, 60, 120 deg/s, within 10% after 1 s), `test_speed_steps` (100..500 mm/s within 10% after 2 s), `test_holds_heading` (< 5 deg over 5 s at 300 mm/s, turn 0), `test_timeout_stops` (targets 0 at 0.3 s, speed < 0.05 m/s by 2 s), `test_key_commands_unchanged` (`--check` key-command table identical to before this task: record it first).
- [ ] Commit.

### Task 3: Tools: telemetry columns, stop-only Bluetooth, replay

**Files:** `tools/log_robot.py` (COLUMNS from `jetson/link.py`), `sim/compare.py` (replays `$V` runs from `cmd_speed`/`cmd_turn`), `tools/drive.py` (`--estop`: silent until space, then sends stop 3 times; also works with `--usb`), README.
- [ ] `log_robot.py` and `compare.py` still read old 15-column logs (`logs/push_2.csv`) and the new 18-column format.
- [ ] `drive.py --estop` sends nothing for 2 s of no input (check with a fake `send` in a unittest), and stop on space.
- [ ] Commit.

### Task 4: `jetson/link.py`, `sim/sim_link.py`

**Interfaces (produces):**
```python
COLUMNS: list[str]            # 15 existing + "cmd_speed", "cmd_turn", "latched"
STATE_VELOCITY = 14
def velocity_packet(speed_mps: float, turn_dps: float) -> bytes   # rounds to mm/s, deg/s; clamps 500/120
def parse_line(line: bytes) -> dict | None                        # b"T,..." -> {column: int}; 15- or 18-column
def find_port() -> str                                            # Linux: /dev/ttyUSB* with VID:PID 1a86:7522; macOS: /dev/cu.wchusbserial*
class RobotLink:              # also a context manager
    def __init__(self, port: str | None = None, baud: int = 230400)
    def drive(self, speed_mps: float, turn_dps: float) -> None
    def stop(self) -> None                    # one "$V,0,0#"
    latest: dict | None; rows: int; locked_out: bool  # latched == 1 in the newest row
    def close(self) -> None
class SimLink:                # sim/sim_link.py, same members plus:
    def advance(self, seconds: float) -> None
    robot: balance_sim.Robot
```
`RobotLink` opens with DTR/RTS False before `open()`, reads lines in a daemon thread.
- [ ] `jetson/test_link.py`: `test_packet_format` (0.3, -45 → `b"$V,300,-45#"`; 9, 999 → `b"$V,500,120#"`), `test_parse_line` (18- and 15-column lines; junk → None), `test_robot_link_over_pty` (a pty pair: link writes the packet, fake robot writes T lines, `latest` and `locked_out` follow).
- [ ] `sim/test_sim_link.py`: drive 0.3 m/s for 3 s → moved 0.6..1.0 m; stop sending → stopped.
- [ ] Commit.

### Task 5: Follow controller and sim follow check

**Interfaces (produces):** `jetson/follow.py`
```python
@dataclass
class Target: bearing_deg: float; distance_m: float   # left +
class FollowController:
    FOLLOW_DISTANCE = 1.5; MAX_SPEED = 0.5; MAX_REVERSE = 0.2; MAX_TURN = 120.0; ACCEL = 0.6
    def update(self, target: Target | None, dt: float) -> tuple[float, float]   # (m/s, deg/s)
    def reset(self) -> None
```
Turn proportional to bearing; speed proportional to distance error, scaled down as |bearing| grows (0 at 45 deg); speed changes at most `ACCEL*dt` per call; `None` → speed ramps to 0, turn 0.
- [ ] `jetson/test_follow.py`: `test_centred_at_distance_is_still`, `test_left_target_turns_left`, `test_far_target_ramps_to_max`, `test_close_target_reverses_limited`, `test_lost_target_ramps_down`, `test_rate_limit`.
- [ ] `sim/check_follow.py` (+ `--view` with a marker for the stand-in): target walks 0.4 m/s straight 5 s, turns 90 deg, walks 4 s, stops 5 s; camera: 15 Hz, 0.1 s late, unseen beyond +/-45 deg. Pass: upright, target always in view, distance within 0.4 m of 1.5 m after 3 s. Tune gains until it passes.
- [ ] Commit.

### Task 6: Follow app on the Jetson (camera, tracking, web page)

**Files:** `jetson/camera.py` (Camera, `tailscale_ip` moved out of `live_seg.py`), `jetson/geometry.py` (pure), `jetson/follow_person.py`, `jetson/follow_page.html`, `jetson/test_geometry.py`.
**Consumes:** `RobotLink`, `FollowController`, `Target`.
- `geometry.py`: `bearing_deg(cx_px, width_px, hfov_deg) -> float` (left +), `distance_m(box, frame_h, vfov_deg, cam_height_m, pitch_deg) -> float | None` (person height 1.7 m when the whole body is in frame, feet on the floor when only the head is cut off, None otherwise), `pick_track(tracks, x, y) -> int | None` (box containing the point, smallest first, else nearest centre within 10% of the width).
- App: BoT-SORT tracking of people; frames numbered; the page fetches `/frame` (JPEG + `X-Frame-Id`) in a loop and posts clicks with the frame id; the server keeps 3 s of per-frame boxes so a late click picks the right person; buttons Follow, Stop, Clear; status line (target, bearing, distance, command, link state, battery, latched). `--dry-run` prints commands instead of opening the robot. Follow sends a command every frame while the target is tracked; lost target → controller ramps down, then silence (firmware timeout).
- [ ] Geometry tests on the Mac. Run on the Jetson with `--dry-run`, click via `curl`, confirm the selected track and commands in the log.
- [ ] Commit.

### Task 7: Jetson setup and test day

**Files:** `jetson/setup/ch341.sh` (patch: module parameter `raise_lines_on_open`, default off, makes `ch341_dtr_rts(port, 1)` a no-op), `jetson/sync.sh` (rsync from the Mac), `jetson/step_test.py` (scripted speed/turn steps through `RobotLink`, logs to CSV, prints asked vs measured), `docs/2026-11-26-test-day.md` (ordered checklist), README section.
- [ ] Build the patched module on the Jetson; `modinfo` shows the parameter.
- [ ] `step_test.py --sim` runs against `SimLink` and prints the same table the robot will.
- [ ] Commit.

### Task 8: Roadmap for search and obstacles

`docs/superpowers/specs/2026-11-26-search-and-avoid-roadmap.md`: re-identification, search after loss, the depth question, ultrasonic integration, mapping, the jump-over stretch goal; ordered stages each with a demo and a measurable check.
