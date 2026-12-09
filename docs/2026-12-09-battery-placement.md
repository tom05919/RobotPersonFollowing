# Battery pack placement (2026-12-09)

Pack: 288 g, 13.8 × 6.2 × 2.1 cm (Tom). Compared in the sim with
`python3 sim/check_battery_spots.py`, current firmware gains (Kp 27000, Kd 150
with the gyro low-pass, speed loop 13000 / 65, dead zone 1300). The sim ranks
the spots; it can't show fast shakes, so the robot test below decides.

## Result

**Stand it upright against the back face of the chassis, as low as it goes.
Keep the gains. Set `Mid_Angle` to the angle the robot then stands at.**

| Spot | Worst tilt after a 0.4 m/s shove | Integral at 0.5 m/s | Stands at (true tilt) |
|---|---|---|---|
| No battery (today) | 15-20° | 61-67% | -1 to -3° |
| **Back face, low** | **9-14°** | 62-68% | **+4 to +7°** |
| Top plate, under the Jetson case | 17-22° | 60-68% | -1 to -2° |
| On the Jetson lid | 17-22°, falls once (low pack, LD19, 180 mm) | 60-68% | -1 to -2° |
| Front face, low | 23-27° | 60-64% | -8 to -9° |

Ranges cover the Jetson payload at 150 and 180 mm (both guesses), with and
without the LD19, at full and low battery. "Integral" is how full the speed
loop's integral gets while driving at ±0.5 m/s with `Mid_Angle` trimmed (W10:
it clamps at 8000 and caps the speed). With `Mid_Angle` left at 0, the back
face fills it to 100% at 0.5 m/s, so the trim is required there.

Why:
- **Low beats high.** The back face puts the pack about 65 mm above the axle,
  which lowers the robot's centre of mass: less gravity torque to fight per
  degree of tilt, so more motor left for recovering. On the lid it's the
  opposite.
- **Back beats front.** The front is the side with the ultrasonic sensor and
  the way the camera faces, so the back face is free (Tom, 2026-12-09). The
  pack is about 53 mm off-centre either way, so the robot leans to bring the
  centre of mass over the axle. At the front it leans 8-9° back and recovers
  worst.
- **The price of the back face is a forward lean of about 6°.** The camera and
  the LD19 scan plane tilt down by that much. The LD19 sits over the Jetson's
  fan vent, close to the case's centre (Tom). With it there the sim stands at
  +5.8 to +6.4° (Mid_Angle +10), and recovers from the shove at 9-12°. The
  table's +LD19 rows put it 65 mm forward as in the W10 notes (+4 to +5°).
  The follow app already reads the lean from telemetry. The W1 tilt filter
  must use the measured pitch (W10 notes).
- **Under the case** is the fallback if the back face isn't free. It's centred
  (no lean) and balances like today, but it lifts the camera and LD19 by about
  23 mm (update `--cam-height`).

## `Mid_Angle`

`Mid_Angle` (`Set_Mid_Angle()` in `firmware/APP/mode/app_mode.c`, Normal
mode) is the tilt reading the upright loop aims for. It's 0 today, but the
robot stands at a reading of about 3° (IMU mounted crooked, logs of
2026-12-01). The speed loop's integral has to hold that difference, which uses
up headroom it needs for speed. Setting `Mid_Angle` to the standing reading
frees it. It changes no gain, only where "upright" is. The sim's values are
+8 to +11 for the back face, +10 with the LD19 over the vent (+2 to +4 for the
other spots). **Use the robot's own value, not these.**

## On the robot

1. Mount the pack against the back face, as low as possible (bottom just
   above the motor housings, centred left to right). Strap or bracket it
   rigidly: anything that can rock will shake. Weigh the robot.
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
