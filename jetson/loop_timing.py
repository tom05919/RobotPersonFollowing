"""Where each frame's time went, from a follow log (follow_person.py writes
logs/follow_*.csv, one row a frame, with the ms_* columns and age_ms).

    python3 jetson/loop_timing.py logs/follow_20261211_223955.csv
    python3 jetson/loop_timing.py LOG --last 120        # only the last 2 minutes

Prints the loop rate and each step's time for the frames with Follow off and
for the frames driving (Follow on, motors on, a command sent), and how many
frames came later than the firmware's command timeout: the robot stops for
those. What the numbers were on 2026-12-11 and what to expect:
docs/2026-12-12-frame-rate.md. Runs on the Mac or the Jetson.
"""
import argparse
import csv
import statistics
import sys

from link import STATE_VELOCITY

COMMAND_TIMEOUT_S = 0.3        # firmware/APP/drive_cmd.h DRIVE_TIMEOUT_TICKS: no $V for this long stops the robot
MOVING_M_S, MOVING_DPS = 0.02, 5.0     # a command smaller than both counts as standing
STILL, DRIVING = "Follow off", "driving"
AGE = "age_ms"


class NoTimings(ValueError):
    """The log has no ms_* columns (written before 2026-12-11)."""


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def read(path, last_s=None):
    """The log's frames, oldest first: each a dict of floats (None where the
    cell is empty) with period_ms, the time since the frame before (None for
    the first). last_s: only the frames of the last so many seconds."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        if not any(c.startswith("ms_") for c in columns):
            raise NoTimings(f"{path} has no ms_* columns: it was written before the timings were logged")
        frames = [{c: _number(row.get(c)) for c in columns} for row in reader]
    frames = [f for f in frames if f.get("t") is not None]
    before = None
    for f in frames:
        f["period_ms"] = None if before is None else 1000 * (f["t"] - before)
        before = f["t"]
    if last_s is not None and frames:
        start = frames[-1]["t"] - last_s
        frames = [f for f in frames if f["t"] >= start]
    return frames


def phases(frames):
    """{STILL: frames with Follow off, DRIVING: frames with Follow on, the
    motors on and a command sent}. Frames without a period (the first) are
    left out; so are those with Follow on and the robot holding still."""
    out = {STILL: [], DRIVING: []}
    for f in frames:
        if f["period_ms"] is None:
            continue
        if not f.get("follow"):
            out[STILL].append(f)
        elif f.get("robot_state") == STATE_VELOCITY and (
                abs(f.get("cmd_speed") or 0.0) > MOVING_M_S or abs(f.get("cmd_turn") or 0.0) > MOVING_DPS):
            out[DRIVING].append(f)
    return out


def _spread(values):
    values = sorted(values)
    return {"mean": statistics.fmean(values), "median": statistics.median(values),
            "p90": values[round(0.9 * (len(values) - 1))], "worst": values[-1]}


def summary(frames):
    """The numbers of one phase: frames, hz (from the median period),
    period_ms and each step as {mean, median, p90, worst}, and late: frames
    whose period was over COMMAND_TIMEOUT_S. An empty cell counts as 0 ms
    (the step didn't run that frame)."""
    periods = [f["period_ms"] for f in frames]
    steps = [c for c in frames[0] if c.startswith("ms_")] + ([AGE] if AGE in frames[0] else [])
    period = _spread(periods)
    return {"frames": len(frames), "hz": 1000 / period["median"], "period_ms": period,
            "late": sum(1 for p in periods if p > 1000 * COMMAND_TIMEOUT_S),
            "steps": {c: _spread([f[c] or 0.0 for f in frames]) for c in steps}}


def report(name, s):
    print(f"\n{name}: {s['frames']} frames, {s['hz']:.1f} Hz")
    print(f"  {'':10s} {'mean':>7s} {'median':>7s} {'p90':>7s} {'worst':>7s}  ms")
    for label, v in [("period", s["period_ms"]), *s["steps"].items()]:
        print(f"  {label:10s} {v['mean']:7.1f} {v['median']:7.1f} {v['p90']:7.1f} {v['worst']:7.1f}")
    print(f"  frames later than the firmware's {COMMAND_TIMEOUT_S} s command timeout: {s['late']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", help="a logs/follow_*.csv")
    parser.add_argument("--last", type=float, default=None, metavar="S",
                        help="only the last S seconds of the log")
    args = parser.parse_args(argv)
    try:
        frames = read(args.log, args.last)
    except NoTimings as e:
        sys.exit(str(e))
    print(f"{args.log}: {len(frames)} frames")
    for name, rows in phases(frames).items():
        if rows:
            report(name, summary(rows))


if __name__ == "__main__":
    main()
