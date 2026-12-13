# Why the robot turned away and drove past the person

Reviewed the Dec 11 recordings in the follow service's folder on the Jetson.
The changes below are local. Only the planner benchmark ran on the Jetson.
The web service, camera, motors and firmware were left alone.
See [the steering comparison](#steering-comparison) for the latest results.

## What happened

**Wrong turn at Follow.** In session `224140_681`, the selected person was
17° right. The first command turned left at 51°/s. By frame 685 the robot
was asking for 0.49 m/s and 105°/s left. The person was still selected at
the right edge of the picture. The box disappeared at frame 687.

The obstacle terms in `nav` dominated steering. At the three starts the
map showed 0–2 cm of clearance at the axle. The [first review](2026-12-11-following-on-the-robot.md)
attributed this to the chassis. But in the −160° to −150° sector, returns
within 32 cm appeared in about 4% of Follow frames and all 1,200 idle frames
1601–2800. They disappeared as the robot moved away. A wall behind the start
fits the data. A permanent mask could hide a real obstacle.

**Close-range oscillation.** Of 748 commanded frames across the three late
sessions, 427 had a follow goal inside the 1.2 m gap. In 90 of those the
command still exceeded 0.1 m/s forward. A standing person's offset put
the goal behind the robot. The walking rule could put it past them. At
frame 872 the person was 0.60 m away and 20° right. The goal was 56 cm
behind the axle and the robot asked for a full left turn.

**Surge after losing the box.** In `follow_20261211_222051.csv`, frame 669,
the estimate was 0.77 m away to the right. The box disappeared at 670.
At 686 the estimate was 4.24 m away. The controller requested 0.50 m/s
toward the prediction. Session `222220_572/telemetry.csv` confirms a
497 mm/s request while the motors were enabled at 103.19 s from log start.
Later, `state=14` continued with `motors_off=1`. Commanded speed alone
doesn't tell us how far the robot actually travelled.

## First revision

- Keep the full scan for mapping and stops. When moving forward or still
  with a goal ahead, a wall behind the axle gets zero weight in the RMP
  blend. Approaching it in reverse still uses the obstacle term.
- Brake and face the person inside the gap. Skip route planning there.
  Limit approach speed by the gap and brake at 45° off-axis. Trial turn
  cap while following or looking nearby is 60°/s.
- If the box disappears inside the gap, freeze the prediction, ignore
  unconfirmed legs and look around in place. Wait for 0.4 s of sightings
  before resuming. Only accepted measurements extend the trail. More
  distant losses keep the existing prediction and frontier search.
- Recheck telemetry and scan age at send. Stop on a picture older than
  300 ms (trial threshold based on the firmware timeout). A motor cutoff
  seen at send cancels Follow. The new `send_age_ms` includes planning.

## Timing and model choice

In `follow_20261211_223955.csv`, the 748 Follow rows with a command averaged
6.29 Hz. Median tracking took 77 ms, OSNet 19 ms, scan processing 17 ms.
Estimated picture age at send was 202 ms median, 245 ms at p90, 611 ms
worst. This sums `age_ms`, `ms_looks`, `ms_scan`, `ms_lock` and `ms_stack`.
The camera's own 30 ms lag is still a guess. At 120°/s, 202 ms corresponds
to 24° of rotation. Odometry compensates for some of this.

Kept YOLO26n, BoT-SORT and OSNet. Reprocessed all 748 JPEGs on the Mac
with a fresh tracker per session. On 522 frames with a recorded selection,
the original tracker produced an overlapping box (IoU ≥ 0.5) on 521, with
zero ID changes between consecutive matches. Disabling optical flow gave
501 matches and 13 changes. Disabling both flow and tracker ReID gave
501 and 15. Disabling only tracker ReID gave 521 and zero, saving about
1 ms median on this Mac. These compare with recorded selections, which
can themselves be wrong. They measure continuity, not identity accuracy.

On the Jetson, 236 sampled follow plans from recorded grids gave identical
paths and costs. Median A* time dropped from 37.2 to 11.5 ms, p90 from
39.0 to 12.8 ms. It reuses the scan's distance field and reads costs from
NumPy buffers without making Python floats for the entire map. This saves
time on replans only. Live loop rate still needs measuring.

Later, PR 28's search loop was combined with this: one padded cost raster,
each move worked out as the search goes, read through a memoryview. On the
Jetson, a replan (cost map and plan) on 180 plans in synthetic rooms took:

| Version | Median | p90 | Max |
|---|---:|---:|---:|
| main | 30.1 ms | 58.3 ms | 115 ms |
| PR 28 alone | 26.9 ms | 56.3 ms | 119 ms |
| This branch before | 14.4 ms | 41.5 ms | 97 ms |
| Combined | 9.5 ms | 44.2 ms | 119 ms |

All four gave identical plans on 400 more. Long searches are a little
slower combined: each diagonal step reads its two corner cells instead of
one precomputed cost. `test_grid.py` checks the search against a plain
Dijkstra with the same moves.

## Checks

Replay the first part of `logs/topdown_20261211_223954.jsonl` with
`python3 jetson/nav_replay.py LOG 31540.138 31597.777 31617.994 31627.487 31658.529`.
The first 1,100 lines suffice. Each result starts from rest, dt 160 ms,
before the safety gate. The current replay keeps the recorded pose and
people, recomputes follow goals and replans. It uses the logged filter's
seen flag as a proxy for the camera lock. Left is positive.

| Frame | Person | Recorded turn | Old replay | Current replay |
|---|---|---|---|---|
| 328 | −5°, 1.85 m | −34°/s | −86°/s | −9°/s |
| 681 | −17°, 1.81 m | +51°/s | +51°/s | −25°/s |
| 808 | +5°, 0.64 m | +2°/s | −3°/s | +9°/s |
| 872 | −20°, 0.60 m | +120°/s | +120°/s | −41°/s |
| 1064 | −4°, 2.06 m | +74°/s | +81°/s | −9°/s |

For the 22:22 loss, starting from frame 669's estimate and speed and
feeding recorded poses and missing boxes, the new command reached zero
forward speed at frame 671 and stayed there through 695. That run has
no recorded scans. The replay tests the response to loss only.

In four MuJoCo trials at 160 ms steps with 200 ms delayed detections and
a stationary person at (0.56, −0.21) m, peak heading change fell from
179–180° to 20°. The revised robot kept them in view in all four trials.

`python3 sim/evaluate.py --conditions 5 --trials 10` with MuJoCo 4.0.1
gave 97/110 successes before and 98/110 after. Two-doors rose from 8 to
10, through-room fell from 10 to 9, side-room stayed at 9 and branch-room
stayed at 0. Mean gap error grew from 0.75 to 0.76 m. This suite uses
simulated detections and a 50 Hz controller.

## Crowded simulation of the first revision

Compared `f99f96f` with the local changes using the same simulator. Each
room has two chairs, two pillars and four walls. Five people share the
room, six in the crossing. The two available avatar models repeat.
The crossing puts a copy of the target between the robot and the target.
The simulator now projects ground truth through the lens pose at capture
so turning during the delay doesn't move the labels.

### Controller alone

`python3 sim/crowd.py` runs ten seeds per scene. It uses simulated IDs,
5% random misses, 5% range noise and 1° bearing noise. Control runs at
6.25 Hz with 200 ms old detections. These are approximate Dec 11 timings,
with no long stalls. The loss case removes the close target's detections
from 1.5 s to the end at 6 s. Other people and the LiDAR remain.

| Measure | Before | Revised |
|---|---:|---:|
| Rear wall, first turn toward target | 5/10 | 10/10 |
| Near start, first turn toward target | 0/10 | 10/10 |
| Near start, median peak heading change | 38.5° | 25.3° |
| Forced loss, median peak forward command from 2 to 6 s | 0.49 m/s | 0 m/s |
| Forced loss, median peak heading change | 38.3° | 72.4° |
| Crossing, median steering reversals | 10 | 11 |

Reversals count sign changes after removing commands below 20°/s in
magnitude. Searching in place after a loss still turns the robot a long
way. Neither version fell or touched a wall or furniture in these 80 runs.
People are not solid in this simulation. The closest revised pass to a
bystander was 0.64 m from axle to person centre.

### Rendered camera

Ran `sim/run_app.py --dec11 crowd-wall crowd-near crowd-cross` with
seed 0, YOLO26n, BoT-SORT and OSNet. Success requires the estimate to
match the intended person for at least half the final second, a final
gap at most 2.5 m and no fall. A pass can include a temporary loss.

| Scene | Before | Revised | Revised box on target after click |
|---|---|---|---:|
| Rear wall | Pass, 1.4 m | Pass, 1.4 m | 73/73 |
| Near start | Fail, 1.9 m | Fail, 2.4 m | 6/41 |
| Lookalike crossing | Pass, 1.1 m | Pass, 1.1 m | 81/86 |

Box matches use the projected person with most overlap, an approximation
during occlusion. The crossing lost the box for five frames starting at
5.00 s and recovered at 5.80 s. Both wall runs had 11 steering reversals.
The crossing went from seven to five. Neither version touched a solid object.

**Remaining failure.** The close target started 0.68 m away. The simulated
click succeeded only at 3.40 s, after they started walking. At 4.52 s
BoT-SORT still returned track 1 but the app stopped selecting a box.
The revised last estimate was 1.23 m away, outside the 1.20 m hold rule.
The robot followed a predicted location and trail, requesting 0.497 m/s
at 7.56 s without a box. This is a counterexample to treating the surge
as fixed.

At the simulator's faster default (11 Hz, nominal 90 ms delay), the
revised near run also lost the lock. This time the last estimate was
1.10 m away and the robot requested no forward motion after loss.
It turned up to 77° and finished 3.6 m away. Faster updates alone did
not restore tracking. These runs change both frame rate and delay.
They do not isolate either effect or measure Jetson throughput.
The faster wall and crossing runs both passed, with 1.4 m and 1.1 m
final gaps respectively.

## Steering comparison

The baseline below is the first local revision, including the rear-wall
fix and 60°/s turn limit. In four wall trials, disabling obstacle repulsion
left the reversal counts unchanged. Keeping the follow point on the line
to the person reduced all four counts to zero.

- Use the camera and LiDAR estimate to steer at 2°/s per degree of bearing.
  Keep the configured gap. Reserve velocity for prediction and search.
- Skip A* on a clear approach. With obstacles, include other people in the
  current plan only. A post can look like legs to LiDAR. Routing around
  those detections lets A* and RMPs agree on the detour.
- Trial settings are 25 cm of clearance from the centre line, 10 cm extra
  before returning to direct control, and a minimum facing weight of 0.5
  during visible detours. All commands still go through the safety gate.
- Brake while a box is missing in follow mode. For losses within the gap
  plus 10 cm (0.5 m/s for 200 ms), search in place within 35° of the last
  bearing. A 20 cm margin caused unnecessary holds behind a pillar.
  Farther losses retain prediction, trail following and search.

Ten seeds per row with `python3 sim/crowd.py`, same noise and timing
as above. The low post is 40 cm across and 50 cm high.

| Scene | Median reversals before → after | Median final gap before → after |
|---|---:|---:|
| Rear wall | 9 → 0 | 1.42 → 1.44 m |
| Close start | 7 → 0 | 1.73 → 1.80 m |
| Crossing | 11 → 0 | 1.09 → 1.23 m |
| Low post | 4 → 3 | 4.67 → 1.20 m |

All ten revised post trials finished within 2.5 m, up from one. No falls
or contact with solid objects in either version. Minimum revised distance
to a bystander was 0.67 m centre to centre. The forced close loss had
zero forward command from 2 to 6 s in both versions. Its two reversals
are the search sweep. Median peak heading fell from 72° to 48°.

Rendered runs with `--dec11`, seed 0, real vision. Total turning sums
absolute changes in the simulator's heading at logged frames. The two
versions passed the same three of four crowded scenes.

| Scene | Reversals before → after | Total turning before → after |
|---|---:|---:|
| Rear wall | 11 → 0 | 213° → 41° |
| Lookalike crossing | 5 → 0 | 167° → 10° |
| Low post | 6 → 3 | 149° → 131° |
| Close start, lock lost | 0 → 2 | 60° → 116° |

The crossing braked to zero by 5.32 s and resumed at 5.80 s. In the
post run, the estimate was closest to the wrong person for 0.2 s even
though the camera box stayed on the target. In the close start the robot
still lost lock at 4.52 s. The revised peak forward command after that
loss was zero, down from 0.497 m/s. It scanned in place and finished 3.6 m
away. Identity recovery remains open.

The 50 Hz condition 5 suite changed from 98/110 to 99/110. Side-room,
through-room and branch-room each gained one pass. Bystander fell from
10/10 to 8/10 with the scripted track swap. The estimate switched
between people 14 times across those ten trials, up from zero.
Mean gap error increased
from 0.76 to 0.87 m. Median time to find the person again increased
from 4.7 to 6.9 s. Simulated identities in this suite do not use OSNet.
The separate rendered pillar and bystander runs both passed at seed 0.
The rendered camera runs the tracker on pixels without forcing an ID swap.

## Next robot check

Preserve the web service's authentication when applying the changes.
Check a start facing a stationary person, a close approach and a walk out
of frame to either side. Compare the actual turn sign, `send_age_ms`,
`gate` and `motors_off` against the recordings. Verify that the robot
brakes on a close loss and waits to see the person again before travelling.
