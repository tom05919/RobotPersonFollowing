# Battery pack placement (2026-12-09)

Pack: 288 g, 13.8 × 6.2 × 2.1 cm (Tom). Compared in the sim with
`python3 sim/check_battery_spots.py`, current firmware gains (Kp 27000, Kd 150
with the gyro low-pass, speed loop 13000 / 65, dead zone 1300). The sim ranks
the spots; it can't show fast shakes, so the robot test below decides.

## Result

**Lay it flat on the chassis top plate, under the Jetson case. Keep the
gains. Set `Mid_Angle` to the angle the robot then stands at (about +4 in the
sim).** The front is the side with the ultrasonic sensor and the way the
camera faces, so the back face was the other candidate (Tom). The LD19 sits
over the Jetson's fan vent, near the case's centre (Tom).

### Back face vs under the case, head to head (sim)

Both with `Mid_Angle` trimmed, LD19 over the vent, Jetson payload at 150 and
180 mm (guesses).

| Test | Back face, low | Under the Jetson case |
|---|---|---|
| Biggest shove it survives, full / low battery | 0.56-0.61 / 0.45-0.47 m/s | 0.50-0.60 / 0.40-0.47 m/s |
| Jetson speed steps (0.3, 0.5, -0.3 m/s), error 1.5-2 s in | 1-3%, never at the PWM limit | 1-4%, never at the PWM limit |
| Braking from 0.5 m/s: lean, distance | 4.3-4.8°, 33-34 cm | 4.6-5.2°, 33-35 cm |
| Rocking 3-9 s after a stop | 10-15 mm/s over 2-5 cm | 6-10 mm/s over 2-3 cm |
| Follow scenarios (`sim/check_follow.py`) | 11-12 of 13 | 13 of 13 |
| Camera and LD19 | tilted 6° down: the scan reaches the floor about 2.7 m ahead | level, 24 mm higher |

- **Balance is a draw.** The back face survives shoves about 0.05 m/s bigger,
  mostly at 180 mm, which is smaller than the sim's other errors.
- **Everything else favours under the case.** The back-face robot misses
  `aim-off` at both heights, because the page's aim estimate gathered 8 of
  the 15 frames it needs (21 under the case). It also misses `crossing` at
  150 mm by 1 cm. The following itself works. It rocks a little more after
  stopping, and its 6° stance tips the camera and the LD19.
- **What under the case costs:** the printed riser below (about 55 g),
  which lifts the Jetson tray 24.2 mm, and the camera and LD19 heights measured again
  (`--cam-height`, `--lidar-height`). Fix the pack flat and rigid; anything
  that can rock will shake.

The table below compares all five spots on one shove each way.

| Spot | Worst swing from its stance after a 0.4 m/s shove | Integral at 0.5 m/s | Stands at (true tilt) |
|---|---|---|---|
| No battery (today) | 16-19° | 64-67% | -1° |
| **Back face, low** | **14-18°** | 63-68% | **+6 to +7°** |
| Front face, low | 14-18° | 60-66% | -7 to -9° |
| Top plate, under the Jetson case | 16-21° | 60-64% | -1° |
| On the Jetson lid | 17-21°, falls in the worst case (low pack, LD19, 180 mm) | 60-64% | -1° |

Ranges cover the Jetson payload at 150 and 180 mm (both guesses), with and
without the LD19, at full and low battery, shoved forward and backward. The
swing is measured from where the robot stands, not from vertical: from
vertical, a robot leaning forward looks better against a forward shove than it
is (an earlier version of this table made that mistake). "Integral" is how full
the speed loop's integral gets while driving at ±0.5 m/s with `Mid_Angle`
trimmed. It clamps at 8000, which caps the speed (W10). With `Mid_Angle` left
at 0, the back face fills it to 100% at 0.5 m/s, so the trim is required there.

Why:
- **Low beats high, but only by a few degrees.** Low on a face, the pack sits
  about 65 mm above the axle and lowers the centre of mass. That leaves a
  little more motor for recovering than today. On the lid it's the opposite,
  and that's the only spot that falls.
- **Back and front balance the same.** The pack is about 53 mm off-centre
  either way, so the robot leans until its centre of mass is over the axle.
  The front is ruled out by the sensor and the camera.
- **The price of the back face is a forward lean of about 6°.** The camera and
  the LD19 tilt down by that much. The LD19's scan plane, about 0.28 m above
  the floor, would then reach the floor about 2.7 m ahead and rise behind.
  The follow app already reads the lean from telemetry. The W1 tilt filter
  must use the measured pitch (W10 notes). A 6° wedge under the LD19 (and a
  new `--pitch` for the camera) would level them again.
- **Under the case** is the choice if the lean isn't acceptable. It's centred
  (no lean) and stays within 2-3° of today, but it lifts the camera and the
  LD19 by about 24 mm (update `--cam-height` and `--lidar-height`).

## The riser (`cad/battery_riser.py`)

`cad/.venv/bin/python cad/battery_riser.py` writes `cad/out/battery_riser.*`
(STL, STEP, 3MF, printed floor down) and previews. `pytest cad -q` checks its
fit (`cad/test_battery_riser.py`). In the viewer:
`mjpython sim/check_battery_spots.py --view "top plate, under case"`.

| | |
|---|---|
| Size | 142.5 × 120.1 × 24.2 mm, the Jetson tray's footprint plus a 24 mm tongue at the back |
| Mass | about 55 g (PLA, 20% infill, 3 walls; the sim uses 55 g) |
| Pack | flat, front to back, centred left to right; sticks out 21 mm front and back |
| Pack clearance | 0.4 mm a side; top pressed by the tray's underside |
| Case lift | 24.2 mm (2 mm floor + 1.2 mm squashed foam + 21 mm pack) |

- **Tray to riser: screwed.** Four M3 × 12 self-tapping screws go down
  through the tray's foot slots into 2.6 mm pilot holes (14 mm deep) in the
  riser's posts. Case, riser and pack then move as one block.
- **Riser to robot: taped and tied**, like the tray is today (Tom). The
  underside is flat (over 8000 mm²) for double-sided foam tape (VHB or
  similar). Eight cable-tie slots (2.2 × 5.5 mm, ties up to 4.8 mm) sit in
  pairs, 5 mm either side of each side edge of the top plate, front and back.
  The edges are at ±46 mm, from Yahboom's model (`PLATE_HALF_W`, MEASURE),
  so a tie loops down one slot, round the plate's edge and up the other. If
  your plate is more than 4 mm wider or narrower, change `PLATE_HALF_W`.
- **No rattle:** stick a 2 mm EVA or neoprene pad on the channel floor. The
  pack's top then presses on the tray's underside, so screwing the tray down
  clamps it. Anything loose will shake.
- **Rear stop** behind the pack, with a 30 mm gap for a cable or plug. The
  front is open: the pack slides in from the front.
- **Before printing, measure:** the top plate's width (`PLATE_HALF_W`), the
  pack's real thickness (the channel is 21 mm + foam; change `PACK` if not),
  which end its ports are on, and where its cable reaches the Jetson's DC
  jack (front left).
- Print floor down, no supports, PETG or PLA.

## `Mid_Angle`

`Mid_Angle` (`Set_Mid_Angle()` in `firmware/APP/mode/app_mode.c`, Normal
mode) is the tilt reading the upright loop aims for. It's 0 today, but the
robot stands at a reading of about 3° (IMU mounted crooked, logs of
2026-12-01). The speed loop's integral has to hold that difference, which uses
up headroom it needs for speed. Setting `Mid_Angle` to the standing reading
frees it. It changes no gain, only where "upright" is.

The robot procedure below, run in the sim for the back face before the
head-to-head moved the choice under the case (where the same steps give
`Mid_Angle` +4). LD19 over the vent, Jetson at 150 / 180 mm:

| Step | 150 mm | 180 mm |
|---|---|---|
| 1. Stand 20 s with `Mid_Angle` 0: tilt reading (true lean) | +10.6° (+6.4°) | +10.0° (+5.8°) |
| Integral holding that | 57% | 54% |
| 2. New `Mid_Angle` | +11 | +10 |
| 3. Shoves forward / back, from its stance | 15 / 15° | 16 / 16° |
| Settled after each shove | 1.8 s | 1.7-1.8 s |
| Hands-off 20 s: tilt swing, wheel travel | 1.5°, 2.7 cm | 1.5°, 2.6 cm |
| Integral at rest | 58% → 0% | 54% → 3% |

**On the robot, use the robot's own reading, not these values.**

## On the robot

1. Print the riser and mount it with the pack (next section). Weigh the robot.
2. Flash nothing yet. Record a 20 s standing run (`tools/log_robot.py`, hands
   off). The mean of `angle_x100` / 100 over the hands-off part, rounded, is
   the new `Mid_Angle`.
3. Set it in `Set_Mid_Angle()` for Normal mode, flash, and record the usual
   run: a push or two, then 20 s hands-off.
4. Pass: no shake above 3 Hz (compare `sim/fit_drivetrain.py`'s `shake()`
   with the 2026-12-01 runs: about 2-5 deg/s, not 35-80), and it recovers from
   pushes. Then a speed step test (`jetson/step_test.py`).
5. If it shakes: check the strap first, then tell the next person before
   touching the gains (`docs/2026-12-01-balance-sim-to-real.md`).
