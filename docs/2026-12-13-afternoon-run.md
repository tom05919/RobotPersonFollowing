# The 3 PM run on the robot, and the search's stop (2026-12-13)

The run: `logs/follow_20261213_145703.csv`, session
`runs/follow_20261213_150003_2727` and the top-down recording
`logs/topdown_20261213_145654.jsonl`, in the follow service's folder on the
Jetson. It ran main at 7a1877f with Ty's `w18-far-loss` and `w18-close-loss`
(PRs 31 and 30) merged in on the Jetson at 14:50: follow gap 1.0 m, speed
limit 0.5 m/s, condition 5.

## What worked

- **Frame rate:** 15.4 Hz while driving (6.5 on 2026-12-11). The picture was
  72 ms old when processed, median (140 ms on 2026-12-11).
- **Follow start:** both starts turned straight to the person (31 deg off
  gave -60 deg/s at once). The Dec 11 spin is gone.
- **The drive:** 293 s driving, about 72 m by odometry. The person was seen
  80% of that time.
- **Who:** nine losses of 0.5 s or more. Every re-find was the same person,
  checked by eye on the frames before and after each one.
- **Close losses:** twice the person came within 0.77-0.79 m and only their
  legs were in the picture. The robot turned 100-117 deg and found them again
  in about 4 s.

## The search stopped the loop once a second

Every frame gap over 0.3 s in the log (39 of them, 0.39-0.50 s) came with a
viewpoint goal: 27 standing still before the robot was connected, 12 while
driving (t 368-380 s, the 26 s loss when someone walked in front). The frame
before each gap spent 365 ms (median) in `ms_stack`. That is
`FrontierSearch.score`, which runs every `REPLAN_S` (1 s). The firmware stops
0.3 s after the last `$V`, so the robot stopped every second and crept at
about 0.25 m/s.

`score()` on six maps from the recording (Mac, idle):

| Part | ms |
|---|---|
| `astar.travel_distance`: a Dijkstra in Python over about 34,000 of the 40,000 cells (unknown counts as walkable) | 70 |
| Two uncapped distance fields | 30 |
| Frontier clusters and the scores | 10 |

The fix (branch `search-stall`):
- **`astar.TravelSearch`:** the same Dijkstra with a padded list instead of a
  dict and bounds checks: 40 ms instead of 67 on the Mac, identical distances.
  It runs a slice at a time. `travel_distance` runs it in one go.
- **`W5FrontierSearch`** runs `WALK_POPS` = 3000 heap entries of it a frame
  and scores with the newest finished walk. A 200 x 200 map takes about 12
  frames. The walk keeps its own cells, so a map roll doesn't throw it away.
  A new loss starts a new walk. Until that is done (about 0.8 s at 15 Hz),
  nothing is picked and the selector holds where it looked round.
- **Clearances capped at 0.5 m:** `score()` only compares them up to 0.4 m.
  2 ms instead of 30 on the Mac.

Slowest `choose()` call over 3 s at 15 Hz on each recorded map:

| | Mac before | Mac after | Jetson before | Jetson after |
|---|---|---|---|---|
| Slowest call, ms | 104-117 | 12-23 | 313-347 | 41-71 |
| Median call, ms | 0 | 3.5 | 0 | 10 |

The Jetson numbers are with the follow service running. The picks are the
same on all six maps. The slowest call is now the scoring frame, once a
second: one frame late, not a stop. Not run on the robot yet.

Sim, condition 5, 10 trials a scene (`sim/evaluate.py --conditions 5`):
99/110 before and after, re-find median 6.9 s both. Re-finds come 0.1-0.4 s
later in the search scenes (the sim steps at 50 Hz, so the first pick waits
about 0.24 s). One through-room trial now finds them after its scene ends
(10/10 to 9/10); one branch-room trial now finds them (1/10 to 2/10).

## Still open

- **It lags.** While seen, the person was over 1.5 m away 57% of the time and
  over 2.5 m away 24% (gap 1.0 m). Beyond 1.5 m the command was at the
  0.5 m/s limit only 22% of the time, median 0.35 m/s: the speed rises gently
  with distance. Ty's `w18-speed-cap` (0.8 m/s) helps only the other 22%.
- **The Jetson lost power at about 15:05** while following: upright, turning
  60 deg/s, robot battery 12.0 V. The Jetson runs on its own pack. It booted
  six times today without a clean shutdown; some may have been unplugged on
  purpose. Cause unknown.
- **The service was killed (SIGKILL) at 14:53:58**, peak memory 3.9 GB. The
  journal lost the reason in the next power cut.
