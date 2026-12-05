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
  camera don't change. The mast hides a wedge of about 32° straight behind
  the robot. Since 2026-12-05 it's built from LDROBOT's own 3D model of the
  sensor: the sensor bolts down through its three ears, and `pytest cad`
  checks the fit against that model.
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

**Redesigned 2026-12-05 from LDROBOT's own 3D model of the LD19** (the STEP
Ty supplied, kept as `cad/ref/ld19_v2.step.gz`). The first version was built
from datasheet text, guessed the sensor was a plain 54 × 46.29 mm box, and
didn't fit the real sensor at all.

### What the real sensor looks like (measured on the STEP)

| | |
|---|---|
| Housing | 38.6 mm square (the "38.59 × 38.59" of datasheet v2.5) |
| Base plate with 3 screw ears | 54 × 46.29 mm overall (the "54 × 46.29" of datasheet v2.6): both datasheets were right about different things |
| Ears | two at (±23.4, +8.52) mm and one at (0, -23.4) mm from the turret's axis; 3.6 mm thick, 2.5 mm hole, 4.6 mm recess 2 mm deep underneath |
| Turret | 37.4 mm across up to 21.8 mm, then 33.2 mm across up to 34.6 mm; centred on the housing, so 3.85 mm off the centre of the 54 × 46.29 outline |
| Bottom | flat, about 1,400 mm² |
| Connector (ZH1.5, 4 pin) | opening in the wall on the two-ear side, centred, 9.4 mm wide, 2.9-7.3 mm above the bottom |

### Where it goes and why

Same place and same robot side as before: the plan asks for a rigid mount, low
on the lid, with the mast's blind wedge pointing backward. The mast stands
near the lid's front edge, so the only place with the mast behind the sensor is
in front of it. The bracket's saddle sits on the front half of the stand's
base flange (same two M3 bolts), and its shelf reaches forward over the
Jetson's port edge. The sensor bolts to the shelf with its own three ears.

```
      side view (robot faces left)

               camera
                 ‖
     ┌──────┐    ‖  mast
     │ LD19 │ ⊐  ‖           ⊐ = connector + plug, facing the mast
  ═══╧══════╧═╤══╩═══  bracket: shelf ← saddle on the stand's flange
   USB plugs  │cable ┌──────────────────┐
   fit here   ┆slot  │ Jetson case      │
              └──────┴──────────────────┘
```

The sensor sits with its connector backwards, towards the mast. The plug has
12 mm between the housing and the stand's front gusset, and the cable drops
straight down through a 12 × 8.5 mm slot in the shelf right behind it, to the
CP2102 adapter in a Jetson USB port underneath. The single ear points to the
robot's front.

Rejected places (unchanged from the first version): the mast top (too high for
the balance), the lid behind or beside the mast (the mast would hide a wedge in
front or to one side), moving the stand (moves the camera).

### What the code gives

`python3 cad/lidar_mount.py` writes `cad/out/lidar_bracket.*` (STL, STEP, 3MF)
and previews, with the vendor's model on the bracket.

| | |
|---|---|
| Bracket | 60.0 × 70.3 × 5.4 mm (4 mm plate + 1.4 mm pegs), about 8 g |
| Turret axis, board frame | (45.0, -42.3) mm, 69 mm ahead of the case's centre |
| Scan plane | about 75.9 mm, 37.4 mm above the lid top (GUESS: the model's turret has no window, so this is the middle of the upper drum) |
| Blind wedge from the mast, centred on 180° | 32° |

`pytest cad` (`cad/test_lidar_mount.py`) loads the vendor's model and checks:
the bracket and the sensor share no volume; the sensor sits flat on the shelf;
the three pegs sit in the ears' recesses and an M2.5 bolt passes through each
ear and the shelf; the plug fits between the sensor and the gusset with the
cable slot right under it; the sensor and bracket touch nothing on the robot,
at any camera tilt from -30° to +15°; the nut traps are open underneath; the
camera can't see the sensor. Moving the sensor 0.4 mm sideways or 0.3 mm down
makes the checks fail, so they do see the fit.

`lidar_mount.lidar_pose()` returns the scan origin in the board frame (+X to
the robot's right, -Y forward). **Which way the LD19's 0° points isn't
settled.** The datasheets say only that 0° is "the front of the sensor" and
that angles increase clockwise; their figure isn't readable here and the STEP
has no arrow. So measure it once (section 5, check 5) and pass the result as
`--lidar-mount` to `follow_person.py` and `camera_lidar_calib.py`.

### Hardware

| Qty | Part | Note |
|---|---|---|
| 2 | M3 × 14 bolt | replace the stand's two **front** M3 × 10 bolts (the bracket adds 4 mm); same nuts in the lid |
| 3 | M2.5 × 8 bolt (× 10 also fits) + M2.5 hex nut | down through the sensor's ears and the shelf; the nuts sit in hex traps under the shelf. If an M2.5 bolt won't pass the ear's 2.5 mm hole, use M2 bolts and nuts and glue the nuts in the traps |
| 2 | small cable ties | the saddle's two slots: the LiDAR cable and the camera cable |

Print flat side down, pegs up (the STL and 3MF are already oriented), PETG or
PLA, 3 walls, 20% infill. No supports.

Assembly: nuts into the three traps, bracket onto the flange with the two
M3 × 14 bolts, plug the cable into the sensor and feed it down the slot, then
drop the sensor onto the pegs and bolt the three ears.

### Still to check on the unit

1. **0° direction** (section 5, check 5).
2. **Scan plane height** (`SCAN_Z`): only matters for the pose the LiDAR code
   gets; the stand's gussets stay well under the turret either way.
3. **Plug length**: the model has the connector's opening but not the plug.
   The bracket leaves 12 mm behind the housing; if the plug and its wires
   need more, raise `PLUG_ROOM`.

The camera can't see the sensor: with the camera aimed 10° down and
`geometry.py`'s 100° placeholder field of view, every point of the model is at
least 5° below the lowest ray in the picture (tested). Recheck when the field
of view is measured (W9).

## 2. What the LiDAR does to the balance

| | Mass | Height above the axle |
|---|---|---|
| Jetson, case, camera, cables (measured / fitted 2026-12-01) | 379 g | about 180 mm (estimate) |
| LD19 | 47 g | about 215 mm (GUESS: lid top at 189 mm, assuming the tray floor sits right on the chassis top, `CHASSIS_TOP` in the sim) |
| Bracket | about 8 g | about 196 mm |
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

1. **Print** `cad/out/lidar_bracket.3mf` (or run `python3 cad/lidar_mount.py`
   after any change and `pytest cad -q`).
2. **Fit:** the bracket sits flat on the stand's flange, the two M3 × 14 bolts
   pull it down hard, and the shelf doesn't flex when pressed at the front
   with a finger. USB plugs go in and out under the shelf.
3. **Weigh** the robot and **find the centre of mass height and front/back
   offset** (stage 0 of `docs/2026-12-01-balance-sim-to-real.md`), then
   `python3 sim/balance_sim.py --check --payload <g>,<mm>`.
4. **Push test with the LiDAR on** (stage 3 of the same doc): record a push,
   compare with `sim/compare.py`. Pass: it recovers, and there's no new shake
   in the 6-19 Hz band. If it shakes, check the bracket's bolts first.
5. **First scans:** stand a box about 1 m straight in front of the robot and
   note the angle the LD19 reports it at: that is the `--lidar-mount` angle
   (with the sign the driver expects). The mast's wedge should then sit at 180°
   and be about 32° wide; nothing else of the robot should show. Send the
   measured wedge to W1 for the mask.
6. **Speed** (only after 4 passes): hold 0.3, 0.4 and 0.5 m/s for 3 s each,
   on a full pack and again below 11.1 V, with at least 5 m of clear floor
   (for example a local copy of `jetson/step_test.py` with `STEPS` set to
   `(0.5, 0, 3.0), (0.0, 0, 2.0)` and so on; it logs to `logs/`). In each,
   compare the motor PWM and the rebuilt integral with `sim/check_top_speed.py`'s
   cruise numbers (`--speeds 0.3,0.4,0.5`). Only if 0.5 m/s matches the sim, try 0.6 m/s with a firmware
   built with `DRIVE_SPEED_LIMIT 600`, someone ready at the power switch.
