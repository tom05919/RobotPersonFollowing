# OSNet as TargetLock's look

## Why

On 2026-12-11, with several people in view, the robot took other people and
sometimes objects for the person it was following. TargetLock tells people
apart by a colour histogram of each box's middle (`look()`), and colour is weak:
in the realistic sim a woman in different clothes scored 0.96 like the man.
OSNet is a small network trained to tell people apart across cameras. Tom chose
to build it in now rather than measure it first, and to collect the evidence
from ordinary robot tests instead.

## Goals

1. **OSNet look.** Each box's look is an OSNet embedding, and likeness is the
   cosine between embeddings. TargetLock's rules stay as they are: split leg
   boxes, feet, where a box first turns up, swaps, and the position check.
2. **A switch.** `--look osnet|colour` on `follow_person.py` and
   `sim/run_app.py`. Colour stays available. OSNet becomes the default once it
   passes the sim check below.
3. **Gallery hygiene.** This already exists, so there's nothing to build:
   with the stack, `person.freeze_looks()` stops new looks while someone else
   overlaps the person.
4. **Record the app's own runs.** With `follow_person.py --record`, each
   follow session (from Follow on to Follow off) is saved to
   `runs/follow_<date>_<time>/` in `run_files.py`'s format: every picture,
   every box, the telemetry, and the box the app chose (`lock.csv`). Recording
   only while following keeps the always-on service from filling the disk. `jetson/run_video.py`
   draws a run as a video, with every box in grey and the chosen one in green,
   so a slip can be seen. `label_run.py` and `reid_compare.py` work on these
   runs as they are.
5. **Thresholds from data.** Cosine scores sit elsewhere than colour ones, so
   LOOK_NEAR, LOOK_FAR and LOOK_MARGIN are set per look. They are first set
   from the sim: `run_app.py --record` writes labels from the truth, and
   `reid_compare.py`'s matched acceptance picks them. They are later refit on
   labelled real runs.

## Non-goals

- Training or fine-tuning OSNet.
- Changing BoT-SORT or its ReID.
- Joint appearance and position matching. That's the next step after this.
- TensorRT for OSNet.

## Anti-goals

These would count as failure even if OSNet works:
- the app drops below 8 fps on the Jetson (9.5 fps today);
- the person is lost more often up close, where only their legs or a cropped
  body show. OSNet was trained on whole people seen from security-camera
  height.

## Constraints

- **Model:** OSNet-AIN x1.0 trained on MSMT17 (torchreid model zoo). On the
  zoo's cross-camera test (trained on MSMT17, tested on Market1501) it gets
  Rank-1 70.1%, against 59.9% for x0.25 and 66.6% for x1.0. 2.2 M parameters,
  0.98 GFLOPs per 256×128 crop. Its row in the zoo uses cosine distance.
- **No pip package.** PyPI's `torchreid` is a third party's repackaging, not
  the authors'. The one model file `osnet_ain.py` (MIT) is copied from
  `KaiyangZhou/deep-person-reid` into `jetson/`, with its licence header.
  Preprocessing (resize to 256×128, ImageNet mean and std) is written here.
  Nothing new is installed. torch is already in both venvs.
- **Weights:** `osnet_ain_x1_0_msmt17.pth`, kept in `models/` (Mac) and
  `~/carlab/models` (Jetson), not in git. Loaded with
  `torch.load(weights_only=True)`.
  - Size: 17,293,009 bytes, downloaded 2026-12-11. That's more than the
    2.2 M parameters alone (about 9 MB), so the checkpoint holds more than
    the weights.
  - SHA-256:
    `8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f`.
- **Speed:** about 5 crops a frame is about 5 GFLOPs, a few ms on the Orin's
  GPU. To be timed on the Jetson.
- **Disk:** JPEG frames at about 10 fps come to roughly 60 MB a minute. The
  Jetson has 93 GB free.
- **Ty's service** runs its own copy of the app (`carlab-web`). The changed
  files are copied in as on 2026-12-11, and `follow_person.py` gets a patch
  to keep his password code.

## Approaches

| Approach | Trade-off | Verdict |
|---|---|---|
| OSNet as TargetLock's look, rules unchanged | The smallest change. The rules already handle legs, feet and position | **Picked** |
| OSNet inside BoT-SORT (BoxMOT's tracker) | A new tracker dependency. BoT-SORT only compares looks for a box already overlapping its prediction, so it still wouldn't find anyone again | Rejected |
| Colour and OSNet scores combined | Two sets of thresholds to tune, and colour adds little once OSNet works | Rejected for now. Colour stays a switch away |
| Measure first, on dedicated recorded clips | Slower: about an hour of recording and labelling before any change | Tom chose to build now and record during normal tests |

## Design

- **`jetson/appearance.py`:**
  - `Colour`: today's `look()`, Bhattacharyya likeness, today's thresholds.
  - `OSNet`: batched crops to embeddings (L2-normalised), cosine likeness, its
    own thresholds. Crops under 8 px a side get no look, as today.

  Both have `looks(image, boxes)`, `similarity(a, b)` and
  `near, far, margin`.
- **`TargetLock(appearance=Colour())`:** it uses `appearance.similarity` and
  its thresholds instead of the module's globals.
- **`follow_person.py`:**
  - `--look` builds the appearance and computes every box's look in one batch
    a frame.
  - `--record` opens a `RunWriter`/`FrameSaver` when Follow turns on and
    closes it when Follow turns off. It writes the chosen box to `lock.csv`.
- **`sim/run_app.py`:**
  - `--look` as above.
  - `--record` writes a run folder with `labels.csv` from the truth
    (`box_on_person`).
- **`reid_compare.py`:** uses `appearance.OSNet` and drops its torchreid
  import.

## Pass checks

1. **Tests:** all tests pass (`bash tools/run_tests.sh`), with new tests for:
   - the appearance objects;
   - TargetLock with a stub appearance;
   - recording.
2. **Sim:** realistic sim, 5 scenes × 3 seeds, with `--look osnet`. Every run
   succeeds, and switch time in crossing and lookalike is no worse than colour
   (today: crossing s2 0.8 s, lookalike s1 0.2 s, lookalike s2 0.1 s).
3. **Speed:** on the Jetson, the app with OSNet stays at or above 8 fps.
4. **Robot:** Tom's multi-person tests with `--record`. Each slip can be seen
   in `run_video.py`'s video.

## Left to the builder

- Batch size and whether to run OSNet in fp16.
- JPEG quality for recorded frames (`record_run.py` uses its own default).
- How to show the look in use on the follow page (a line in the status text
  is enough).

## Revision 2026-12-11 (later the same day): OSNet only

**What changed:**
- **The first build's two checks failed:**
  - Sim: 14/15. Crossing seed 2 spent 11.1 s on the wrong person.
  - Jetson: 60-70 ms a frame against a 20 ms budget.
- **Tom's decision:** colour is removed completely. It can't tell people
  apart: in the sim, other people score 0.78 like the person, against 0.40
  with OSNet.

**Why the Jetson was slow** (measured, with Ty's service stopped and the
GPU profiled):
- The cost doesn't come from GPU sharing. Ty's service made no difference.
- About 50 ms goes to PyTorch launching 541 small GPU steps one by one from
  the CPU.
- About 46 ms is GPU work (batch 5, 32-bit): 1×1 convolutions 14 ms,
  depthwise 11, normalisation 8, ReLU 5.
- The two overlap.

**The speed fix,** measured on the Jetson:
- **Fold** each BatchNorm into the convolution before it (exact: cosine ≥
  0.99999 against the trained model).
- **Run in fp16.**
- **Replay one CUDA graph per batch size from 1 to 8.**
- Result: 5.2 ms for 1 box, 9.2 for 2, 15.4 for 4, 30.7 for 8. Cosine
  ≥ 0.99995 against the trained model.
- At most 8 boxes a frame get a look, the 8 biggest. Smaller ones get none,
  as tiny crops get none today.
- On a CPU (the Mac, the tests), it stays fp32 without graphs.

**Why crossing seed 2 failed:**
- At t = 6.74 s BoT-SORT moved the man's number onto the woman. The man was
  hidden behind her.
- `TargetLock._anchor` keeps the box carrying their number when it doesn't
  look like them and no look-alike is close by (`max(swaps, default=same)`).
  That was right for colour, which couldn't be trusted. With OSNet, a box
  that clearly isn't them must lose their number.
- The fitted near threshold (0.43) also sat inside other people's scores
  (up to about 0.46). It came from matching colour's acceptance.

**The design from here:**
1. **Colour is gone.**
   - Removed: `appearance.Colour`, `target_lock.look()`,
     `target_lock.similarity()`, the colour thresholds, and `--look`
     (follow app, sim).
   - `TargetLock(appearance)` requires a look.
   - The app always uses OSNet. Missing weights stop it at start, with the
     path and where to get them.
2. **OSNet runs fast** on CUDA as above (fold, fp16, graphs, at most 8 crops).
3. **TargetLock rule:** if the box carrying their number scores below `near`,
   their number is treated as gone this frame (like the position check).
   Another box must then be them by the usual rules, or they're unseen. Boxes
   with no look (too small) still pass, as today.
4. **Thresholds from OSNet's own scores,** on sim runs with two different
   people (crossing and bystander, seed 0):
   - `near` = 5th percentile of the person's own scores;
   - `far` = 99th percentile of other people's scores, and at least `near`;
   - `margin` = 0.1.

   The lookalike scene's identical twin is left out of the fit: no look can
   tell twins apart, and that's the position check's job.
   `reid_compare.py` reports these instead of colour's matched acceptance,
   and compares OSNet with the tracker alone.
5. **Tests:** TargetLock's tests and `sim/check_follow.py` use made-up
   embeddings (unit vectors, with noise for each person) instead of colour
   histograms. The test rules stay the same.
6. **Unchanged from the first build:** `--record`, `run_video.py`, and
   `run_app.py --record-run`.

**Pass checks:**
1. All tests pass.
2. Realistic sim, 5 scenes × seeds 0-2: 15/15 succeed, with wrong-person time
   no worse than today's colour runs in each scene and seed.
   - Crossing s2: 0.8 s.
   - Lookalike s1: 0.2 s.
   - Lookalike s2: 0.1 s.
   - Everything else: 0.
3. Jetson: OSNet at or under 20 ms with 4 boxes, and the live app at 8 fps
   or more.
4. Then deploy to Ty's service with `--record`.

## Revision 2 (2026-12-11, agreed with Tom): identity from appearance only

Tom rejected position as a way to decide who someone is: people move fast,
jump, and leave the picture and come back. TargetLock is rebuilt around
appearance alone. Colour is gone.

**Per frame:**
1. **Looks.** Every box gets an OSNet-AIN vector. On CUDA it uses BatchNorm
   folded into the convolutions, fp16, and one CUDA graph per batch size
   from 1 to 8. The 8 biggest boxes get one.
2. **Score** for each box, from 0 to 1:
   - `c`: the best cosine to your stored looks, mapped to 0..1 between
     `COS_LO` and `COS_HI`.
   - `p`: the online classifier's probability, once it has negatives.
   - The score is `min(c, p)`, or `c` alone before the classifier exists.
     Both must agree: the box looks like you, and more like you than like
     the people seen here.
3. **Evidence** for each track number: an exponential average of its scores
   (`EVIDENCE` = 0.6 of the old value is kept each frame). New numbers start
   at 0, so they need a few frames looking like you.
4. **Decision:** the whole box (not a leg box inside a bigger one) with the
   highest evidence is you if:
   - it clears `ACCEPT`; or
   - it's the number already carrying you and it clears `KEEP`.

   Otherwise you're not seen. A tie goes to the highest score.
5. **Parts:** boxes mostly inside your box are your parts (YOLO's leg
   boxes). This de-duplicates boxes; it doesn't decide identity.

**The online classifier:**
- **The model:** L2-regularised logistic regression on the 512 numbers (a
  weight for each, plus an offset). It's trained by gradient descent,
  warm-started from the last fit, every 0.5 s when there are new samples
  and at least `NEG_MIN` negatives.
- **Positives:**
  - your click look, kept for good;
  - every 0.5 s, your box when its score is at least `CONFIDENT`, nobody
    else's box overlaps it, and its cosine to the click look is at least
    `DRIFT_COS`.
- **Negatives:** every 0.5 s for each other number, the whole boxes that
  don't overlap yours, taken only in frames where you're seen. Two boxes
  can't both be you. At the click, everyone else in that frame is a
  negative.
- **Memory:** at most `POS_MAX` positives and `NEG_MAX` negatives, oldest out
  first.

**Removed:**
- colour, and `--look`;
- every position rule in TargetLock: feet, where a box first appears, the
  search area, swaps by place;
- `PersonTracker.plausible()` and `Sighting.range_bound`;
- `freeze_looks()` and `FreezableGallery`. Their job is now the
  no-overlap guard on positives.

**Unchanged:** the stack still uses position to drive and to search, but
never to decide who's who. `--record`, `run_video.py` and
`run_app.py --record-run` stay as they are.

**Thresholds:**
- `COS_LO` and `COS_HI` come from OSNet's own scores on the sim's
  crossing and bystander seed-0 runs: other people's 90th percentile, and
  your own 10th percentile.
- `ACCEPT` 0.6, `KEEP` 0.3, `CONFIDENT` 0.75 and `DRIFT_COS` 0.6 are
  starting values. Refit them on recorded real runs.

**Pass checks:**
1. All tests pass.
2. Realistic sim, 15 runs: all succeed, with wrong-person time no worse than
   colour's.
3. Jetson: OSNet at or under 20 ms for 4 boxes, and the app at 8 fps or more.
