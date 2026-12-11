# Appearance-only identity: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use `- [ ]`.

**Goal:** TargetLock decides who's who from OSNet looks alone:
- an online classifier learns you against the people here;
- evidence builds up for each track number.

**Spec:** `docs/superpowers/specs/2026-12-11-osnet-look-design.md`, Revision 2.

## Global Constraints

- Same interface for the app: `TargetLock(appearance)`, `lock(person, now, others=())`,
  `update(people, now) -> box | None`, `clear()`, `locked`, `track_id`, `carrier`,
  `box`, `members`, `seen_at`.
- Nothing new is installed. numpy for the classifier; torch only in `appearance.OSNet`.
- Commits are local, with no Co-Authored-By. Nothing is pushed without asking.

## Review Focus

1. **Their number moves onto someone else while they're hidden.** The lock
   leaves that number (crossing s2). Test: `test_their_number_on_a_stranger_loses_them`.
2. **A YOLO box on an object.** It is never them. Test: `test_an_object_never_carries_them`.
3. **Positives learned from a crop holding two people.** That must not happen.
   Test: `test_no_positive_while_someone_overlaps`.
4. **More than 8 boxes.** The rest get no look and don't crash the app.
   Test: `test_only_the_8_biggest_get_looks`.
5. **Back from out of view under a new number.** Found within a few frames.
   Test: `test_back_with_a_new_number`.

### Task 1: OSNet fast path; colour removed from appearance.py
- `OSNet.__init__`:
  - folds every BatchNorm2d/1d that follows a conv or linear layer into it;
  - on CUDA: fp16, with CUDA graphs captured lazily per batch size from 1 to 8.
- `OSNet.looks` gives looks to the `MAX_BOXES = 8` biggest boxes and `None` to the rest.
- Delete `Colour`, `make` and `thresholds`.
- Tests: folded fp32 on the CPU matches the unfolded model (cosine > 0.9999);
  `test_only_the_8_biggest_get_looks`; the existing OSNet tests.

### Task 2: new TargetLock (`jetson/target_lock.py` rewritten)
- Delete `look`, `similarity`, the colour constants, every position rule,
  and `plausible`.
- Keep `whole_people`, `area`, `inside`, `union`. Add `boxes_overlap`.
- Implement Revision 2. Constants: `COS_LO`, `COS_HI` (GUESS 0.45 and 0.85 until Task 4),
  `ACCEPT` 0.6, `KEEP` 0.3, `EVIDENCE` 0.6, `CONFIDENT` 0.75, `DRIFT_COS` 0.6,
  `SAMPLE_EVERY_S` 0.5, `POS_MAX` 200, `NEG_MAX` 400, `NEG_MIN` 5, `L2` 0.01,
  `ITERS` 50, `STEP` 2.0, `LOST_S` 10.
- Rewrite `test_target_lock.py` with made-up embeddings (random unit vectors and
  noisy views of them). Tests:
  - click then carry;
  - `test_their_number_on_a_stranger_loses_them`;
  - `test_back_with_a_new_number`;
  - `test_an_object_never_carries_them`;
  - the classifier separates a lookalike (cosine 0.9) after training;
  - a tie goes to the highest score;
  - `test_no_positive_while_someone_overlaps`;
  - no negatives while they're unseen;
  - the drift guard;
  - leg boxes are members;
  - let go after `LOST_S`;
  - a box with no look keeps the number one frame.

### Task 3: app, sim and tools
- `follow_person.py`:
  - always OSNet (weights missing → SystemExit);
  - no `--look`, `_plausible` or `freeze_looks`;
  - the click passes the other people in that frame as `others`.
- `person.py`: delete `plausible`, `range_bound`, `FreezableGallery`, `freeze_looks` and their tests.
- `sim/check_follow.py`: made-up embeddings in place of colour histograms.
- `sim/run_app.py`: OSNet only.
- `reid_compare.py`:
  - OSNet and the tracker only;
  - reports `COS_LO` and `COS_HI` from the same-person and other-people scores;
  - matched acceptance removed.
- Then: `bash tools/run_tests.sh`.

### Task 4: thresholds and the sim check
- Fit `COS_LO` and `COS_HI` with `reid_compare.py` on `runs/sim_crossing_s0_colour` and
  `runs/sim_bystander_s0_colour` (the frames are the same whatever look was used).
- Run the 15 sim runs. Pass: all succeed, and wrong-person time is no worse than
  colour's (crossing s2 0.8 s, lookalike s1 0.2 s, lookalike s2 0.1 s, all
  others 0).

### Task 5: Jetson
- Sync, copy the weights, and run the tests there.
- Time `looks()` with 1, 2, 4 and 8 boxes. Pass: 20 ms or less with 4.
- Then ask Tom before deploying to Ty's service.
