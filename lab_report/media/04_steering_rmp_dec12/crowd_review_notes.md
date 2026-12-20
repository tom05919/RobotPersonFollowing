## Crowded simulation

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
