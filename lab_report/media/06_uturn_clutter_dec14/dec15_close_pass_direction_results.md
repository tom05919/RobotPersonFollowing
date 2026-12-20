# Close passes on December 14

The original search passed **17 of 20** trials. The revised search passed **20 of 20**. There were 16 distinct scenes, with four repeated under a second sensor noise seed.

[Left pass](left.mp4) · [Right pass](right.mp4) · [Double-back](reversal.mp4) · [All scores](new.csv)

## How to read the results

- A pass means the last second's position estimate matched the target for at least half the samples, the robot finished within 2.5 m and stayed upright.
- Recovery is measured from the first close search frame to Follow resuming with a box on person zero. A dash means no close search occurred. Reversals count changes in commanded turn direction above 15°/s before recovery. This includes intentional turns when the person doubles back.
- Camera boxes attributed to another person went from 0 → 0. Position estimates nearest a bystander within 0.8 m totalled 3.56 → 5.56 seconds. These are separate measures. Wall or object contact time was 0 → 0 seconds.
- In the first right cluttered pass, the new run recovered, then lost the target again behind the cabinet. From roughly 7.1 to 8.1 s the estimate was nearer a bystander during prediction and trail following. There was no confirmed camera box in that interval.

| Scene and seed | Result | Before (s) | New (s) | Reversals | Near bystander (s) | MuJoCo videos |
|---|---|---:|---:|---|---|---|
| aisle-left_s0 | pass → pass | 2.44 | 2.44 | 0 → 0 | 0.0 → 0.0 | [before](before/aisle-left_s0.mp4) · [new](new/aisle-left_s0.mp4) |
| aisle-right_s0 | pass → pass | 2.62 | 2.62 | 0 → 0 | 1.0 → 0.88 | [before](before/aisle-right_s0.mp4) · [new](new/aisle-right_s0.mp4) |
| clutter-aisle-left_s0 | miss → pass | miss | 2.64 | 2 → 0 | 0.0 → 0.0 | [before](before/clutter-aisle-left_s0.mp4) · [new](new/clutter-aisle-left_s0.mp4) |
| clutter-aisle-left_s1 | pass → pass | 2.64 | 2.64 | 0 → 0 | 0.0 → 0.0 | [before](before/clutter-aisle-left_s1.mp4) · [new](new/clutter-aisle-left_s1.mp4) |
| clutter-aisle-right_s0 | miss → pass | miss | 2.68 | 2 → 0 | 0.0 → 1.0 | [before](before/clutter-aisle-right_s0.mp4) · [new](new/clutter-aisle-right_s0.mp4) |
| clutter-aisle-right_s1 | miss → pass | miss | 2.68 | 2 → 0 | 0.0 → 1.12 | [before](before/clutter-aisle-right_s1.mp4) · [new](new/clutter-aisle-right_s1.mp4) |
| clutter-stop-left_s0 | pass → pass | 4.44 | 2.64 | 2 → 0 | 0.0 → 0.0 | [before](before/clutter-stop-left_s0.mp4) · [new](new/clutter-stop-left_s0.mp4) |
| clutter-stop-right_s0 | pass → pass | 4.50 | 2.68 | 2 → 0 | 0.0 → 0.0 | [before](before/clutter-stop-right_s0.mp4) · [new](new/clutter-stop-right_s0.mp4) |
| fast-left_s0 | pass → pass | 2.32 | 2.32 | 0 → 0 | 0.0 → 0.0 | [before](before/fast-left_s0.mp4) · [new](new/fast-left_s0.mp4) |
| fast-right_s0 | pass → pass | 2.56 | 2.56 | 0 → 0 | 0.0 → 0.0 | [before](before/fast-right_s0.mp4) · [new](new/fast-right_s0.mp4) |
| halt-left_s0 | pass → pass | 1.86 | 1.86 | 0 → 0 | 0.0 → 0.0 | [before](before/halt-left_s0.mp4) · [new](new/halt-left_s0.mp4) |
| halt-right_s0 | pass → pass | 2.56 | 2.56 | 0 → 0 | 0.0 → 0.0 | [before](before/halt-right_s0.mp4) · [new](new/halt-right_s0.mp4) |
| lookalike_s0 | pass → pass | — | — | — | 0.0 → 0.0 | [before](before/lookalike_s0.mp4) · [new](new/lookalike_s0.mp4) |
| pass-cross-left_s0 | pass → pass | 2.44 | 2.44 | 0 → 0 | 0.0 → 0.0 | [before](before/pass-cross-left_s0.mp4) · [new](new/pass-cross-left_s0.mp4) |
| pass-cross-right_s0 | pass → pass | 2.74 | 2.74 | 0 → 0 | 0.0 → 0.0 | [before](before/pass-cross-right_s0.mp4) · [new](new/pass-cross-right_s0.mp4) |
| reverse-left_s0 | pass → pass | 2.50 | 2.94 | 1 → 1 | 0.0 → 0.0 | [before](before/reverse-left_s0.mp4) · [new](new/reverse-left_s0.mp4) |
| reverse-left_s1 | pass → pass | 2.50 | 3.00 | 1 → 1 | 0.0 → 0.0 | [before](before/reverse-left_s1.mp4) · [new](new/reverse-left_s1.mp4) |
| reverse-right_s0 | pass → pass | 2.82 | 2.76 | 1 → 1 | 0.0 → 0.0 | [before](before/reverse-right_s0.mp4) · [new](new/reverse-right_s0.mp4) |
| reverse-right_s1 | pass → pass | 2.76 | 2.76 | 1 → 1 | 0.0 → 0.0 | [before](before/reverse-right_s1.mp4) · [new](new/reverse-right_s1.mp4) |
| u-turn_s0 | pass → pass | — | — | — | 2.56 → 2.56 | [before](before/u-turn_s0.mp4) · [new](new/u-turn_s0.mp4) |

## Inference and limits

Both runs used the same MuJoCo scenes and application settings on the Mac. YOLO26n ran on the GPU, BoT-SORT tracked the output boxes and OSNet ran on eligible crops on CPU. Across both versions the runner counted 9,280 processed 1280 × 720 images and 9,906 OSNet embeddings. The scene supplied the initial click, scoring and display overlays. The control loop received actual model outputs and simulated LiDAR and odometry. The camera clock was set to 16 Hz with 60–80 ms picture age, independent of host processing speed.

The baseline used commit 44f2d80. The only application change was in goals.py. [Baseline hashes](before/aisle-left_0.config.json) · [Revised hashes](new/clutter-aisle-left_0.config.json) · [Inference counters](paired.py) · [Scoring](scores.py)

The separate [recording check](recording.txt) used the Jetson's logged tracks and lock decisions with interpolated headings. At frame 39708 the new rule selected left and admitted nine further bearings for the same ID. At 39314 it selected right without any residual track. The other three examined losses kept the original search. A recording cannot show where the robot would have moved with different commands. These are experimental results without a hardware trial.
