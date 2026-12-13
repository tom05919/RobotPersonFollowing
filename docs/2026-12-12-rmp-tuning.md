# RMP weights on visible detours

The [hybrid controller](2026-12-12-follow-replay.md#steering-comparison)
drives directly when the approach is clear. On a detour the route can
point around a post while the camera wants to look straight through it.
Reducing the minimum weight on facing the person lets the route win
sooner. A little more damping slows the next correction.

| Term | Previous | Tuned at 6.25 Hz |
|---|---:|---:|
| Route | 1 | 1 |
| Static obstacle | 4 | 2 |
| Pedestrian | 3 | 3 |
| Minimum facing weight | 0.5 | 0.125 |
| Damping | 0.02 | 0.15 |

These are relative weights. Avoidance still grows as clearance shrinks.
Direct control, search weights, speed limits and the safety gate are
unchanged. The navigator carries its last speed and turn across modes.
At control steps of 100 ms or longer, the stack uses the tuned values.
At 20 ms or faster it keeps the previous values. It interpolates linearly
in between. These intervals come from simulation. The robot ran at about
160 ms per frame in the Dec 11 recordings.

## How the settings were chosen

`sim/tune_rmp.py` compares settings on the same delayed MuJoCo runs.
Each room has five or six people, chairs and posts. A low post, chair,
barrier or bystander blocks the approach. Seeds vary the side, offset,
target path, delay (160–280 ms), range noise (3–8%) and bearing noise
(0.5–2°). Detections use simulated IDs with 5% misses.

Tried 72 combinations, then 30 more near the useful range. The initial
eight layouts exercise the RMP twice per obstacle type. Shortlisted
settings also ran on new layouts. Seeds 0–151 were used during selection.
The first eight alone favoured halving pedestrian avoidance. The gain
was small on the next layouts, so we kept its original weight.

The ranking counts trials with a fall, contact, less than 12 cm to a
solid edge or less than 50 cm from axle to bystander centre first. Next
it counts final gaps over 2.5 m. The tie-breaker combines gap error,
time to reach x = 2.2 m, reversals, turn acceleration, total rotation,
time out of view and clearance. See `rank()` for the formula. These are
simulation criteria. The robot half-width is an estimated 10 cm and
people have no contact physics.

## What held up

At 160 ms, candidate 10 had one pass within 50 cm of another person
across seeds 0–151, down from four. It finished 121/152, down from 122.
It also avoided a chair hit in the rendered slalom. We chose it for
clearance and checked it on 120 new layouts. The last two rows below
use separate seeds to check the timing adjustment.

| Step and seeds | End gap ≤ 2.5 m | Mean reversals | Passes within 50 cm |
|---|---:|---:|---:|
| 160 ms, 152–271 | 95 → 98 of 120 | 1.98 → 2.49 | 0 → 0 |
| 100 ms, 272–311 | 32 → 32 of 40 | 2.75 → 2.53 | 1 → 1 |
| 60 ms, 312–351 | 31 → 31 of 40 | 3.25 → 3.03 | 3 → 2 |

Neither version fell or touched a solid object in these trials. The
160 ms runs still show more steering corrections and rotation (92° → 106°
on average). The three extra finishes came from barriers. Six of the
22 misses never used detour steering. A similar failure at seed 2
started with a return from the barrier treated as the target's legs
at 1.7 m, while the target was at 3.2 m. The weights cannot fix that.

Using the slow weights at 50 Hz cost two passes in the standard
condition 5 suite, one in side-room and one in through-room. Keeping
the original weights at that rate restored 99/110, with identical
per-trial outcomes. In the five crowded scenes with ten seeds each,
neither version fell or touched furniture. The median reversal count
on the post stayed at three. The five Dec 11 replay snapshots kept the
same turn directions. One command changed from −25 to −24°/s.

## Rendered camera

MuJoCo 4.0.1, seed 0, YOLO26n, BoT-SORT and OSNet at a simulated
6.25 Hz and 200 ms delay. Reversals count changes in turn direction
after removing commands below 20°/s in magnitude. Rotation sums absolute
heading changes across logged frames.

| Scene | Reversals | Rotation | Minimum solid clearance |
|---|---:|---:|---:|
| Post then chair | 13 → 3 | 553° → 265° | contact → 31 cm |
| Post | 3 → 1 | 131° → 93° | 24 → 36 cm |
| Bystander in the way | 0 → 1 | 55° → 64° | 60 → 58 cm |
| Chair | 1 → 1 | 97° → 96° | 24 → 25 cm |

The post-and-chair run still had two estimate ID switches. Time nearest
the wrong person fell from 2.7 to 0.2 s. The original ran into the chair
for 50 ms and lost the target for 7 s. Both versions also passed the
separate pillar and bystander scenes. These single runs depend on the
camera calibration, occlusions and tracker state.

## Reproduce

```sh
python3 sim/tune_rmp.py > sweep.csv
python3 sim/tune_rmp.py --indices 0 10 --seeds $(seq 152 271) > check.csv
python3 sim/tune_rmp.py --indices 0 10 --step-ms 100 --seeds $(seq 272 311) > step100.csv
python3 sim/tune_rmp.py --indices 0 10 --step-ms 60 --seeds $(seq 312 351) > step60.csv
python3 sim/crowd.py > crowd.csv
python3 sim/evaluate.py --conditions 5 --trials 10
~/.venvs/carlab-sim/bin/python sim/run_app.py --dec11 slalom crowd-block queue chair pillar bystander
```
