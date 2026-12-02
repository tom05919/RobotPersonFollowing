# LiDAR mount, power and speed cap (workstream W10)

Hardware work for the beacon-free plan
(`docs/superpowers/specs/2026-12-02-beacon-free-following-and-search-plan.md`).
The LD19 hasn't arrived, so everything here is built from datasheets and the
sim, and every number marked **GUESS** waits for the real sensor. The checks at
the robot are at the end.

## Summary

- **Mount:** `cad/lidar_mount.py` builds a one-piece bracket that holds the
  LD19 low, on the robot's centre line, just in front of the camera mast. It
  bolts on with the stand's two front M3 bolts, so the case, lid, stand and
  camera don't change. The mast hides a wedge of about 34° straight behind
  the robot. It's built for both sizes vendors publish. `pytest cad` checks
  that it touches nothing, at any camera tilt from -30° to +15°.
- **Speed:** in the sim, the firmware can't go much past 0.6 m/s, and the
  reason isn't the motors. The speed loop's integral (`Encoder_Integral` in
  `Velocity_PI()`, clamped at 8000) is already 80% full at 0.5 m/s and
  clamps at about 0.65 m/s. With the clamp doubled, the motors reach about
  0.9 m/s but with no PWM left for balancing. **Keep 0.5 m/s.** At most, try
  0.6 m/s on a full battery after the robot test below. Walkers at 1.3 m/s stay
  out of reach either way.
- **Power:** still open. The options and what each costs the balance are
  below. The LD19 itself needs only 5 V at 180 mA (300 mA at start-up), from
  the Jetson's USB port through its CP2102 adapter.

## 1. The mount

### Where it goes and why

The plan asks for a rigid mount, low on the lid, with the mast's blind wedge
pointing backward. The mast stands near the lid's front edge, so the only
place with the mast behind the sensor is in front of it. The bracket's saddle
sits on the front half of the stand's base flange, and its shelf reaches
forward over the Jetson's port edge. The sensor sits on the shelf.

```
      side view (robot faces left)

               camera
                 ‖
     ┌──────┐    ‖  mast
     │ LD19 │    ‖
  ═══╧══════╧════╩═══  bracket: shelf ← saddle on the stand's flange
   USB plugs ┆ ┌──────────────────┐
   fit here  ┆ │ Jetson case      │
             └─┴──────────────────┘
```

Rejected:

| Place | Why not |
|---|---|
| Mast top | Clear all round, but 60-70 g about 40 cm above the axle lifts the payload's balance point to 21-22 cm, at the sim's margin (plan, open issues) |
| On the lid behind the mast | The fan grille fills the middle of the lid, and the mast would hide a wedge straight ahead, where the person is |
| On the lid beside the mast | Off the centre line, and the mast hides a wedge to one side |
| Move the stand to the back of the lid | Would put the sensor over the case with no overhang, but it moves the camera. Worth asking Tom if the overhang turns out to matter |

### What the code gives

`python3 cad/lidar_mount.py` writes `cad/out/lidar_bracket_v26.*` and
`lidar_bracket_v25.*` (STL, STEP, 3MF) and previews.

| | v26 (54 × 46.29 × 34.8 mm) | v25 (38.59 × 38.59 × 33.5 mm) |
|---|---|---|
| Source | LDROBOT datasheet v2.6 (Aug 2022, says it updated the size) | datasheet v2.5, Elecrow v1.0, Waveshare wiki |
| Bracket | 56.9 × 74.0 × 10 mm, about 12 g | 49.2 × 58.6 × 10 mm, about 8 g |
| Scan origin, board frame | (45.0, -40.0, 73.5) mm | (45.0, -32.3, 72.5) mm |
| Scan plane above the lid top | 35.0 mm (GUESS: scan_z) | 34.0 mm (GUESS: scan_z) |
| Ahead of the case's centre | 67 mm | 59 mm |
| Blind wedge from the mast, centred on 180° | 34° | 43° |

`lidar_mount.lidar_pose(variant)` returns that origin and the mount yaw (0°:
the sensor's arrow points to the robot's front). For the LiDAR code (W1): the
LD19 counts clockwise from its arrow, so flip the sign to get left-positive,
then add 0° of mount yaw. The board frame has +X to the robot's right and -Y
forward. Where the case sits over the axle isn't measured yet, so the
offset from the axle comes from the stage 0 measurement below.

### Hardware

| Qty | Part | Note |
|---|---|---|
| 2 | M3 × 14 bolt | replace the stand's two **front** M3 × 10 bolts (the bracket adds 4 mm); same nuts in the lid |
| 2 | M3 × 8 set screw + M3 nut | nuts drop into the right-hand rail; the screws pinch the sensor against the left rail. Add a dab of hot glue or tape as a pad on the sensor's side |
| 0-4 | M2.5 screws | only if the sensor has bottom holes on the slots' rays (see below) |
| 2 | small cable ties | the saddle's two slots: the LiDAR cable and the camera cable |

Print flat side down (the STL is already oriented), PETG or PLA, 3 walls, 20%
infill, like the rest of `cad/`. No supports.

### GUESSES to measure on the unit before printing for real

1. **Size.** Which of the two published sizes it is, or neither.
   Set `LD19_VARIANTS` from calipers.
2. **Which way is "length".** The bracket assumes the long side (54 mm on v26)
   runs along the arrow. If the arrow points across the long side, swap
   `length` and `width`.
3. **Bottom holes.** No datasheet's text gives them. The shelf has eight
   radial slots (axes and diagonals, 7 mm out to 3 mm inside the body's edge)
   so M2.5 screws reach holes on those rays. Once the pattern is known,
   replace the slots with plain holes and drop the set screws.
4. **Bottom of the optical window.** The rails are 6 mm tall (`RAIL_H`),
   meant to stay below the window band. If the window starts lower, lower them.
5. **Scan plane height** (`scan_z`, 25-26 mm above the bottom face). It must
   clear the stand's gussets, whose tops are 25 mm above the lid. `pytest cad`
   checks it with 3 mm to spare. The first scans show the real height: the
   gussets would appear as two returns a few cm behind.
6. **Connector.** The front and back of the rails are left open between the
   corner stops, so the ZH1.5 connector can be on either end.
7. **The vendor's 3D model.** Waveshare's LD19 wiki links one; if it opens,
   use it before the calipers.

The camera can't see the sensor: with the camera aimed 10° down and
`geometry.py`'s 100° placeholder field of view, the lowest ray in the picture
is 44° below level and the sensor's top front edge is 55° below. Recheck when
the field of view is measured (W9).

## 2. What the LiDAR does to the balance

| | Mass | Height above the axle |
|---|---|---|
| Jetson, case, camera, cables (measured / fitted 2026-12-01) | 379 g | about 180 mm (estimate) |
| LD19 | 47 g | about 215 mm (GUESS: lid top at 189 mm, assuming the tray floor sits right on the chassis top, `CHASSIS_TOP` in the sim) |
| Bracket | about 12 g | about 196 mm |
| **New payload** | **438 g** | **about 184 mm** |

The sim's margin with the current gains is about 22 cm (18 cm on a low
battery), so the height is fine on paper. The sim runs below used 449 g at
185 mm, slightly worse than this.

The sensor also sits 60-70 mm ahead of the case's centre. That moves the whole
robot's centre of mass about 3 mm forward, so it will stand about 2° leaning
back. The 2026-12-01 sim handled ±15 mm, so it isn't a balance problem, but it
tilts the scan: the plane rises in front and dips behind. The tilt filter
(W1) has to use the measured pitch, not assume 0°.

## 3. Speed cap

### Where the limits are

| Limit | Where | Value |
|---|---|---|
| `$V` clamp | `DRIVE_SPEED_LIMIT`, `firmware/APP/drive_cmd.h` (copied in `sim/drive_cmd.py`, `jetson/link.py`) | 500 mm/s |
| Speed loop integral | `Velocity_PI()`, `firmware/APP/PID/pid_control.c` | `Encoder_Integral` clamped to ±8000 |
| Motor PWM | `PWM_Limit()`, `firmware/APP/app_control.c` | ±2600 of 2880; the driver's dead zone eats the first ~1350 |
| Motors | Yahboom MD520 1:30, `sim/balance_car.xml` | 325 rpm on free wheels at 12.5 V = 1.14 m/s with nothing left to balance |

### What the sim says

`python3 sim/check_top_speed.py` lifts only the sim's `$V` clamp, ramps to
each speed like the follow app (0.6 m/s², braking 1.5 m/s²), holds 3 s, and
brakes. "Left" is the share of usable PWM (dead zone to limit) still free while
cruising. "Integral" is how full the speed loop's integral is.

Payload 449 g at 185 mm, 12.5 V (full pack):

| Asked | Got | Left | Integral | Brake lean | Stop | Verdict |
|---|---|---|---|---|---|---|
| 0.50 | 0.48 | 46% | 80% | 5.0° | 0.41 m | ok |
| 0.60 | 0.58 | 36% | 92% | 5.8° | 0.51 m | ok |
| 0.70 | 0.66 | 28% | 100% | 6.2° | 0.59 m | integral clamped |
| 0.80-1.10 | 0.65 | 28% | 100% | 6.1° | 0.63-0.75 m | integral clamped, can't reach it |

At 11.1 V (`--battery 11.1`), only 0.5 m/s passes: 0.6 m/s leaves 28%.

With the integral clamp doubled (`--integral-limit 16000`, not in the
firmware) the motors reach 0.78 m/s at 0.8 asked, with 16% left, and 0.87 m/s
at 0.9 asked with 6% left. At 1.0 m/s it falls over. At 11.1 V, 0.8 saturates
the PWM and 0.9 falls.

The 30% "left" threshold is a judgement call, not a measurement. The sim's
motors come from one free-wheel test and it leaves out gearbox play, so the
robot may do worse.

### What this means

- **Raising `DRIVE_SPEED_LIMIT` alone buys at most 0.1 m/s**, because the
  integral clamps at about 0.65 m/s first. Raising the clamp too buys up to
  about 0.8 m/s on a full pack, but leaves almost nothing to balance with, so
  a brake or a bump at that speed is a likely fall. Neither gets near walking
  speed (1.3 m/s).
- **0.5 m/s is already close to the edge:** the integral is 80% full there. A
  slope, carpet or a low pack could clamp it, and the robot then lags behind
  its command. W8 (safety) should treat a clamped integral as a reason to
  slow down. Telemetry doesn't carry `Encoder_Integral`. It can be rebuilt
  from a log (`velocity_pwm = -bias × 130 - Encoder_Integral × 0.65`, where
  `bias` is the encoder sum's low-pass, `× 0.84 + new × 0.16`), or added to
  the telemetry line.
- **Recommendation:** keep 500 mm/s. Run the robot test below. Raise the limit
  to 600 mm/s (in all three places at once) only if the robot holds 0.6 m/s
  on a full pack with the integral and PWM numbers matching the sim, and keep
  the evaluation's walkers under 0.5 m/s as the plan says.

## 4. Power and cables

### The LD19

5 V, 180 mA running and 300 mA at start-up, 0.9 W, through the kit's CP2102
USB adapter into a Jetson USB-A port (the ports are right under the shelf).
Any Jetson USB-A port supplies that. Nothing else to wire.

### The Jetson (open)

Up to about 25 W in Super mode, about 2 A at 12 V. Today the 379 g payload has
no battery in it. Options:

| Option | Mass | Pros | Cons |
|---|---|---|---|
| Robot's 12 V pack straight into the DC jack | a cable | nothing to add | The pack runs 9.6-12.6 V. NVIDIA forum answers put the dev kit's DC input at 9-20 V, but check NVIDIA's carrier-board spec first. Motor current dips could brown the Jetson out at low charge, and the pack runs flat sooner (motors plus 25 W) |
| Robot's pack through a buck-boost regulator to 12 V (or 19 V) | 30-60 g | rides through motor dips, same pack | runtime as above; one more board to mount (low on the chassis, not on the lid) |
| Separate battery (USB-C PD power bank + 15/20 V trigger cable to the barrel jack) | 200-400 g | isolated from the motors, long runtime | heavy: on the lid it would put the payload past the sim's margin, so it has to ride low on the chassis, and the sim needs re-running with it |

Suggested: the buck-boost from the robot's pack, mounted low, after checking
NVIDIA's input range and the pack's capacity (on its label). Whoever wires it
should weigh the robot again and re-run `python3 sim/balance_sim.py --check
--payload <g>,<mm>`.

### Cables

A cable yank spoiled a step test (plan, open issues). With the LiDAR on:

- Tie the LiDAR cable and the camera cable to the bracket's two slots, so a
  pull ends at the bracket, not at the connectors.
- Leave a loop between the tie and the Jetson's USB port.
- The CP2102 adapter: tape or tie it flat on the lid beside the stand, not
  hanging from the USB port.
- Keep the Jetson's power lead tied to the chassis, not the case, so it can't
  pull the payload sideways.

## 5. Checks at the robot (when the LD19 arrives)

1. **Measure** the seven GUESSes in section 1, change `LD19_VARIANTS` (and the
   slots), run `pytest cad -q` and `python3 cad/lidar_mount.py`, print.
2. **Fit:** the bracket sits flat on the stand's flange, the two M3 × 14 bolts
   pull it down hard, and the shelf doesn't flex when pressed at the front
   with a finger. USB plugs go in and out under the shelf.
3. **Weigh** the robot and **find the centre of mass height and front/back
   offset** (stage 0 of `docs/2026-12-01-balance-sim-to-real.md`), then
   `python3 sim/balance_sim.py --check --payload <g>,<mm>`.
4. **Push test with the LiDAR on** (stage 3 of the same doc): record a push,
   compare with `sim/compare.py`. Pass: it recovers, and there's no new shake
   in the 6-19 Hz band. If it shakes, check the bracket's bolts first.
5. **First scans:** the mast's wedge sits at 180° and is about 34° wide (43° on
   the v25 size); nothing else of the robot shows except, if `scan_z` is off,
   the stand's gussets a few cm behind. Send the measured wedge to W1 for the
   mask.
6. **Speed** (only after 4 passes): hold 0.3, 0.4 and 0.5 m/s for 3 s each,
   on a full pack and again below 11.1 V, with at least 5 m of clear floor
   (for example a local copy of `jetson/step_test.py` with `STEPS` set to
   `(0.5, 0, 3.0), (0.0, 0, 2.0)` and so on; it logs to `logs/`). In each,
   compare the motor PWM and the rebuilt integral with `sim/check_top_speed.py`'s
   cruise numbers (`--speeds 0.3,0.4,0.5`). Only if 0.5 m/s matches the sim, try 0.6 m/s with a firmware
   built with `DRIVE_SPEED_LIMIT 600`, someone ready at the power switch.
