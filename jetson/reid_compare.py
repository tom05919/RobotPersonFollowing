"""Score TargetLock (OSNet looks) against the tracker alone on labelled runs.

    python3 jetson/reid_compare.py runs/crossing_01 runs/bystander_01 ... \
        [--osnet-weights models/osnet_ain_x1_0_msmt17.pth] [--device cuda] [--out results.md]

Runs on the Mac or the Jetson. Each run needs labels.csv (label_run.py, or
sim/run_app.py --record-run, which labels from the truth).

What is scored, on the same recorded boxes:
  osnet    TargetLock as the app runs it: OSNet looks, the online classifier,
           evidence per number (target_lock.py)
  tracker  no TargetLock: follow the clicked track number until it disappears
           (what BoT-SORT alone would do; a floor)

Two measures per run:
  1. Lock replay. The first label is the click; every recorded frame goes
     through TargetLock as the app would. At each later label: right person,
     wrong person, lost (nothing while they're in view), or a wrong lock
     while they're out of view. Switches = right -> wrong.
  2. Ranking. At each label with other people in view: is the target's box
     more alike (cosine) to the clicked look than every other box?
Plus the time OSNet takes per frame on this computer.

It also prints the cosine band TargetLock maps scores into: COS_LO, which 9
in 10 other people score below, and COS_HI, which 9 in 10 of the target's own
boxes score above (cosine to the clicked look). Fit them on runs of people
who look different; twins in the same clothes can't be told apart by looks.

OSNet needs torch and its weights (appearance.DEFAULT_WEIGHTS,
models/osnet_ain_x1_0_msmt17.pth; docs/superpowers/specs/2026-12-11-osnet-look-design.md
says where from).
"""
import argparse
import json
import statistics
import sys
import time

import numpy as np

import geometry
from appearance import DEFAULT_WEIGHTS, OSNet
from run_files import Run
from target_lock import TargetLock, whole_people

RIGHT, WRONG, LOST, CLEAR, WRONG_HIDDEN = "right", "wrong", "lost", "clear", "wrong_hidden"


# --- scoring ----------------------------------------------------------------

def contains(box, point):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def outcome(box, label):
    """One labelled frame: the lock's box (or None) against the label ((x, y) or None)."""
    if label is None:
        return CLEAR if box is None else WRONG_HIDDEN
    if box is None:
        return LOST
    return RIGHT if contains(box, label) else WRONG


def summarise(outcomes):
    """Counts and rates from a list of outcomes in time order."""
    n = len(outcomes)
    counts = {k: outcomes.count(k) for k in (RIGHT, WRONG, LOST, CLEAR, WRONG_HIDDEN)}
    in_view = counts[RIGHT] + counts[WRONG] + counts[LOST]
    switches = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a == RIGHT and b in (WRONG, WRONG_HIDDEN))
    return dict(labels=n, **counts, switches=switches,
                right_pct=100.0 * counts[RIGHT] / in_view if in_view else None,
                wrong_pct=100.0 * (counts[WRONG] + counts[WRONG_HIDDEN]) / n if n else None)


def target_box(people, label, frame_w):
    """The box a label means: as a click on the follow page would pick it."""
    whole = whole_people(people)
    k = geometry.pick_track([(k, p[1]) for k, p in enumerate(whole)], label[0], label[1], frame_w)
    return None if k is None else whole[k]


def first_click(run):
    """(frame, (x, y)) of the first label with the target in view, or None."""
    return next(((f, p) for f, p in sorted(run.labels.items()) if p is not None), None)


def frame_people(run, frame, looks):
    """[(track_id, box, look)] for one frame; boxes with no track number get a unique negative id."""
    out = []
    for k, ((tid, box, _), lk) in enumerate(zip(run.boxes.get(frame, []), looks)):
        out.append((tid if tid is not None else -(frame * 100 + k + 1), box, lk))
    return out


def compute_looks(run, method):
    """{frame: [look per box]} and seconds per frame spent on looks."""
    looks, spent = {}, []
    for frame, _, _ in run.frames:
        boxes = [b[1] for b in run.boxes.get(frame, [])]
        if not boxes:
            looks[frame] = []
            continue
        image = run.read_frame(frame)
        t0 = time.perf_counter()
        looks[frame] = method.looks(image, boxes)
        spent.append(time.perf_counter() - t0)
    return looks, (statistics.mean(spent) if spent else 0.0)


def replay_lock(run, looks):
    """Lock replay (measure 1): outcomes at each label after the click."""
    click = first_click(run)
    if click is None:
        return []
    frame0, point = click
    times = run.times()
    lock, outcomes = TargetLock(), []
    for frame, t, _ in run.frames:
        if frame < frame0:
            continue
        people = frame_people(run, frame, looks[frame])
        if frame == frame0:
            chosen = target_box(people, point, run.size[0])
            if chosen is None:
                return []
            lock.lock(chosen, times[frame], others=[p for p in people if p is not chosen])
            continue
        box = lock.update(people, t)
        if frame in run.labels:
            outcomes.append(outcome(box, run.labels[frame]))
    return outcomes


def replay_tracker(run):
    """The tracker alone: the clicked track number, until it's gone."""
    click = first_click(run)
    if click is None:
        return []
    frame0, point = click
    people0 = frame_people(run, frame0, [None] * len(run.boxes.get(frame0, [])))
    chosen = target_box(people0, point, run.size[0])
    if chosen is None:
        return []
    outcomes = []
    for frame, _, _ in run.frames:
        if frame <= frame0 or frame not in run.labels:
            continue
        box = next((b for tid, b, _ in run.boxes.get(frame, []) if tid == chosen[0]), None)
        outcomes.append(outcome(box, run.labels[frame]))
    return outcomes


def ranking(run, looks):
    """Measure 2: (target ranked first count, frames with others in view, same-person
    cosines, other-person cosines), each against the clicked look."""
    click = first_click(run)
    if click is None:
        return 0, 0, [], []
    frame0, point = click
    ref = target_box(frame_people(run, frame0, looks[frame0]), point, run.size[0])
    if ref is None or ref[2] is None:
        return 0, 0, [], []
    first = tested = 0
    same, other = [], []
    for frame, label in sorted(run.labels.items()):
        if frame <= frame0 or label is None or frame not in looks:
            continue
        people = frame_people(run, frame, looks[frame])
        mine = target_box(people, label, run.size[0])
        if mine is None or mine[2] is None:
            continue
        s = OSNet.similarity(mine[2], ref[2])
        same.append(s)
        rivals = [OSNet.similarity(p[2], ref[2]) for p in whole_people(people)
                  if p is not mine and p[2] is not None and not contains(p[1], label)]
        other.extend(rivals)
        if rivals:
            tested += 1
            first += s > max(rivals)
    return first, tested, same, other


def cosine_band(same, other):
    """(COS_LO, COS_HI): other people's 90th percentile, the target's own 10th."""
    return float(np.percentile(other, 90)), float(np.percentile(same, 10))


def pct(values, q):
    return float(np.percentile(values, q)) if values else None


# --- report -------------------------------------------------------------------

def fmt(v, digits=0, suffix=""):
    if v is None:
        return "-"
    return f"{v:.{digits}f}{suffix}"


def report(results, notes):
    lines = ["| Run | Method | Right (in view) | Wrong frames | Lost | Switches | Ranked first | ms / frame |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r["lock"]
        lines.append(
            f"| {r['run']} | {r['method']} | {fmt(s['right_pct'], 0, '%')} ({s[RIGHT]}) "
            f"| {s[WRONG] + s[WRONG_HIDDEN]} | {s[LOST]} | {s['switches']} "
            f"| {r['rank_first']}/{r['rank_tested']} | {fmt(r['ms_per_frame'], 1)} |")
    lines.append("")
    d, band = notes["likeness"], notes.get("band")
    lines.append("| Cosine to the click | p10 | median | p90 |")
    lines.append("|---|---|---|---|")
    lines.append(f"| same person | {fmt(pct(d['same'], 10), 2)} | {fmt(pct(d['same'], 50), 2)} "
                 f"| {fmt(pct(d['same'], 90), 2)} |")
    lines.append(f"| other people | {fmt(pct(d['other'], 10), 2)} | {fmt(pct(d['other'], 50), 2)} "
                 f"| {fmt(pct(d['other'], 90), 2)} |")
    if band:
        lines.append(f"\nCOS_LO {band[0]:.2f}, COS_HI {band[1]:.2f}"
                     + ("" if band[1] > band[0] else "  (they overlap: looks alone can't separate these people)"))
    lines.extend([""] + [f"- {n}" for n in notes["lines"]])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", help="labelled run folders")
    p.add_argument("--osnet-weights", default=str(DEFAULT_WEIGHTS),
                   help="OSNet-AIN x1.0 Re-ID weights (torchreid model zoo, MSMT17)")
    p.add_argument("--device", default="cpu", help="OSNet device: cpu or cuda")
    p.add_argument("--out", default=None, help="also write the table (.md) and numbers (.json) here")
    args = p.parse_args()

    runs = [Run(r) for r in args.runs]
    for run in runs:
        if first_click(run) is None:
            sys.exit(f"{run.run}: no labels with the target in view (run label_run.py first)")
    try:
        osnet = OSNet(weights=args.osnet_weights, device=args.device)
    except FileNotFoundError as e:
        sys.exit(str(e))

    results, same_all, other_all = [], [], []
    for run in runs:
        looks, spent = compute_looks(run, osnet)
        first, tested, same, other = ranking(run, looks)
        same_all += same
        other_all += other
        results.append({"run": run.run.name, "method": "osnet", "lock": summarise(replay_lock(run, looks)),
                        "rank_first": first, "rank_tested": tested, "ms_per_frame": 1000 * spent})
        results.append({"run": run.run.name, "method": "tracker", "lock": summarise(replay_tracker(run)),
                        "rank_first": "-", "rank_tested": "-", "ms_per_frame": None})
    notes = {"likeness": {"same": same_all, "other": other_all}, "lines": [
        f"ms / frame: OSNet looks for every box in a frame, on this computer ({args.device})."]}
    if same_all and other_all:
        notes["band"] = cosine_band(same_all, other_all)
    table = report(results, notes)
    print(table)
    if args.out:
        base = args.out[:-3] if args.out.endswith(".md") else args.out
        with open(base + ".md", "w") as f:
            f.write(table + "\n")
        with open(base + ".json", "w") as f:
            json.dump({"results": results, "band": notes.get("band"),
                       "osnet_weights": args.osnet_weights}, f, indent=2)
        print(f"\nSaved {base}.md and {base}.json")


if __name__ == "__main__":
    sys.exit(main())
