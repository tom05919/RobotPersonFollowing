# Fitting the sim to the robot: figures

Made 2026-11-25 by `sim/fit_motor.py`, `sim/fit_body.py` and `sim/compare.py`
from the logs in `logs/` (not in git): `motor_test_1.csv`, `push_1.csv`,
`push_2.csv`. Bare robot (no Jetson), firmware gains 9600/48/6200/31, dead-zone
jump 1300. The model is described in the main README, "Simulation (MuJoCo)".

| Figure | What it shows |
|---|---|
| `motor_test_1_fit.png` | Motor test, robot upside down, wheels free. Top two: each wheel's measured speed (blue) and the fitted motor model (orange) over the whole test: PWM steps up and down, coast-downs, spin-ups, forward then backward. Bottom: steady speed at each PWM level. Fit error 6 rpm rms. |
| `push_1_body_fit.png`, `push_2_body_fit.png` | Body fit, one per push test. The six biggest movements the fit kept. Each column starts the sim in the robot's logged state and plays the robot's own logged PWM for 0.3 s. Blue: robot. Grey dotted: sim before fitting. Orange dashed: fitted sim. Top row tilt rate, bottom row wheel speed. |
| `push_2_body_fit_old_model.png` | First version of the body fit (dead zone fixed at the free-wheel 1340). It wanted motors at 0.32x the datasheet; superseded by the fit that also finds the dead zone. |
| `push_1_vs_sim_before.png` | Closed loop, standing still, push_1 5-20 s: the sim runs the firmware copy from the robot's starting tilt, before the body fit and the Kalman filter (perfect tilt sensor, centre of mass guessed at 40 mm). |
| `push_1_vs_sim.png` | The same after the fit: centre of mass 44 mm, dead zone 1350, IMU tilt offset -4.3 deg, the firmware's Kalman filter. Tilt, wheel speed, turn rate and PWM. |

## Fitted values

| | push_1 | push_2 | Put in the sim |
|---|---|---|---|
| Centre of mass above the axle | 45 mm | 42 mm | 44 mm |
| Dead zone, balancing | 1353 PWM | 1352 PWM | 1350 (free wheels: 1340) |
| IMU tilt offset | -4.9 deg | -3.7 deg | -4.3 deg |
| Pitch inertia | 0.0045 (at its limit) | 0.0013 kg m^2 | not used: 0.0011 box estimate |
| Motor torque scale | 0.30 (at its limit) | 0.53 | not used: 1.0 (datasheet) |

On a sim-made log with known answers and 12 random pushes, the same fit found
the dead zone exactly (1441 vs 1440) and the other numbers within 8-15%.

## Cross-validation

Typical (median) error of the sim's 0.3 s predictions, in units of each
signal's spread; lower is better. Each fit is also scored on the log it was
not fitted to.

| Model | on push_1 | on push_2 |
|---|---|---|
| Before fitting (guessed body) | 3.46 | 1.21 |
| Fitted on push_1 | 0.39 | 0.37 |
| Fitted on push_2 | 0.99 | 0.46 |
| Values put in the sim (table above) | 0.60 | 0.48 |

## Standing still (push_1, 5-20 s, same gains as the robot)

| | Robot | Sim |
|---|---|---|
| Motion | smooth sway | sticks, then lurches |
| Repeats every | 1.3 s (0.8 Hz) | 3.4 s (0.3 Hz) |
| Tilt swing (std) | 0.73 deg | 1.21 deg |
| Travel | 2.3 cm | 8.2 cm |
| Wheels stopped | 32% of ticks | 35% of ticks |

The sim predicts short movements well but not standing still: its low-speed
friction and dead-zone model is wrong. That is also why it later favoured a
1400 dead-zone jump that shook the real robot
(`docs/2026-12-01-balance-sim-to-real.md`).
