"""Undervisited Radar: rank the games under 25,000 visits likeliest to pass
100,000 visits in the next 30 days.

Model: each game's recent daily visits are summarised by a robust log-linear
trend (Theil-Sen).  A linear model, fitted by hand on the practice weeks,
turns that trend, its smoothness, the platform drift and the staying-power
signals (favorites share, session length) into the daily growth rate the game
is expected to keep over the next 30 days.  A game's margin is that rate
minus the rate it would need to reach 100,000 visits.

The kind of week shows in the drift of the established games (25,000+
visits): a dead week gets no picks, a quiet week 2, a normal week 4 and a
viral week 10.

Usage: python3 main.py [input_dir output_dir]   (default /input /output)
"""
import json
import math
import os
import sys
from statistics import median

LIMIT = 25000
TARGET = 100000
DAYS = 30

# Weights for: bias, slope, slope*smoothness, slope*log(drift)*5, log(drift),
# favorites share*10, log(session+1), short history, short*slope,
# biggest jump above median, median residual.
WEIGHTS = [-0.0211, 0.2536, 0.2461, 0.066, 0.0431, 0.01, 0.0125,
           -0.0235, -0.3893, -0.0065, -0.1855]

DEAD_WEEK = 0.895    # drift below this: nothing breaks out
QUIET_WEEK = 0.985   # drift below this: a quiet week
VIRAL_WEEK = 1.1     # drift above this: a viral week


def platform_drift(games):
    """Median ratio of last-7-day to first-7-day visits of established games."""
    ratios = []
    for g in games:
        if g["visits"] >= LIMIT:
            d = g["daily_visits"]
            ratios.append((sum(d[-7:]) + 1) / (sum(d[:7]) + 1))
    return median(ratios) if ratios else 1.0


def trend(ys):
    """Theil-Sen line through ys: (value at last point, slope, median residual)."""
    n = len(ys)
    if n < 2:
        return ys[-1], 0.0, 0.0
    slopes = [(ys[j] - ys[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    b = median(slopes)
    a = median(y - b * i for i, y in enumerate(ys))
    err = median(abs(y - a - b * i) for i, y in enumerate(ys))
    return a + b * (n - 1), b, err


def growth_sum(rate):
    """Visits over the next 30 days per visit/day today, growing at rate."""
    return sum(math.exp(rate * t) for t in range(1, DAYS + 1))


def needed_rate(level, need):
    """Daily growth rate that turns level visits/day into need visits in 30 days."""
    lo, hi = -0.6, 0.6
    for _ in range(50):
        mid = (lo + hi) / 2
        if level * growth_sum(mid) < need:
            lo = mid
        else:
            hi = mid
    return lo


def margin(g, drift):
    d = g["daily_visits"]
    live = d[-min(len(d), max(g["days_since_release"], 1)):]
    ys = [math.log(x + 1) for x in live]
    level, slope, err = trend(ys)
    level = min(level, math.log(median(live[-3:]) + 1) + 0.2)
    smooth = 1 / (1 + 10 * err)
    jump = max(ys) - median(ys)
    fav = g["favorites"] / max(g["visits"], 1)
    session = math.log(g.get("avg_session_min", 0) + 1)
    log_drift = math.log(drift)
    short = 1.0 if len(live) <= 4 else 0.0
    x = [1, slope, slope * smooth, slope * log_drift * 5, log_drift, fav * 10,
         session, short, short * slope, jump, err]
    rate = sum(w * v for w, v in zip(WEIGHTS, x))
    return rate - needed_rate(math.exp(level), TARGET - g["visits"])


def rank(snap):
    games = snap.get("games", [])
    drift = platform_drift(games)
    if drift < DEAD_WEEK:
        return []
    if drift > VIRAL_WEEK:
        picks = 10
    elif drift < QUIET_WEEK:
        picks = 2
    else:
        picks = 4
    eligible = [g for g in games if g["visits"] < LIMIT and g.get("daily_visits")]
    scored = sorted((-margin(g, drift), g["id"]) for g in eligible)
    return [gid for _, gid in scored[:picks]]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "/input"
    dst = sys.argv[2] if len(sys.argv) > 2 else "/output"
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(src, name), encoding="utf-8-sig") as f:
            snap = json.load(f)
        with open(os.path.join(dst, name[:-3] + ".out"), "w") as f:
            json.dump({"ranked": rank(snap)}, f)


main()
