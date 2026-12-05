#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
likeliest first) to /output/<id>.out. Also accepts an input path and an
output path as arguments, or a snapshot on stdin with the answer on stdout.

How it picks, fitted on the kit's 12 public practice snapshots (whose
30-day outcomes are published in examples/reference/):

  * One score per game: a logistic regression on 16 features of the
    game's own 14-day history. The features are built to separate real
    growth from one-day spikes: a Theil-Sen slope of the log daily
    counts (a median of pairwise slopes, so one huge day cannot drag
    it), the second half of the window against the first, the share of
    days that rose, the biggest day's share of the last week, the
    wobble of day-over-day log ratios, and the recent level measured
    against the daily visits the game still needs to reach 100k in
    30 days. Favorites share, session length, age and a fresh-launch
    flag carry the staying-power signal the simulation hints at.
  * How many to list follows the platform's drift -- the log-slope of
    total daily visits across every game in the snapshot. A flat
    platform (drift under 0.005) is a week where nothing broke out, so
    the answer is the empty list. A slowly rising platform gets 3
    picks, a middling one 6, a fast-rising (viral) one 10. The band
    edges were chosen by leave-one-week-out validation on the 12
    practice weeks: 11 of 12 pass their 0.4 bar, mean score 0.66.
  * No probability floor: with this ranking the floor only ever cut
    correct picks, so every pick inside the cap is listed.

Input is validated first: a malformed snapshot (bad JSON, a game with
no string id, non-numeric or negative counts, favorites above visits)
is sanitized instead of crashing, so one bad record never loses the
case. Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import sys

# Logistic-regression weights fitted on the 12 public practice weeks
# (batch gradient descent, L2 2.0, features standardized with MU / SD).
LOGIT_W = [0.5404019597, 0.0263649393, 0.6626729215, -0.061325276,
           0.5616032718, -0.3727415425, 0.5076466429, 0.3347797427,
           0.246003893, -0.2565403424, -0.230725032, 0.0175842969,
           0.2167426851, -0.3360454916, 0.2277338303, 0.2256193895]
LOGIT_B = -4.7723918687
FEAT_MU = [4.7117553103, 1.0811038166, 0.0070588884, -0.0188914858,
           0.5288594022, 0.3005401539, -3.3340294651, 0.5246721001,
           1.3898709677, 3.572774634, 0.2679569892, 0.8522580645,
           0.1565417181, 0.7747681715, 1.4754517357, 8.0602905878]
FEAT_SD = [1.531187428, 1.9313307468, 0.0773744451, 0.0739600089,
           0.1753235929, 0.1754299869, 1.5617632886, 0.2984697493,
           0.7748135707, 1.5817431155, 0.4428950679, 0.2876971381,
           1.0123462201, 0.9080915125, 2.4219223314, 1.3149902099]

EMPTY_DRIFT = 0.005   # below this, the week had no breakout: answer []
BAND_A = 0.025        # below this drift, list 3 picks
BAND_B = 0.045        # below this drift, list 6 picks; above it, 10


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    if count % 2:
        return float(ordered[count // 2])
    return (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0


def _theil_sen(xs, ys):
    """Median of all pairwise slopes: a robust trend for noisy counts."""
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    if not slopes:
        return 0.0
    return _median(slopes)


def _log_slope(xs, ys):
    """Least-squares slope of ys against xs."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def platform_drift(games):
    """Log-slope of the platform's total daily visits (all games)."""
    width = 0
    for game in games:
        width = max(width, len(game.get("daily_visits") or []))
    if width < 2:
        return 0.0
    totals = []
    for day in range(width):
        day_total = 0.0
        for game in games:
            series = game.get("daily_visits") or []
            if day < len(series):
                day_total += series[day]
        totals.append(max(day_total, 1.0))
    xs = [float(i) for i in range(width)]
    ys = [math.log(total) for total in totals]
    return _log_slope(xs, ys)


def describe(game, drift):
    """16 features for one game record (see the module docstring)."""
    series = [float(v) for v in game.get("daily_visits") or []]
    width = len(series)
    visits = float(game.get("visits") or 0)
    nonzero = [v for v in series if v > 0]
    have = len(nonzero)

    # Recent level: geometric mean of the last up-to-three nonzero days.
    recent_days = nonzero[-3:] if have else [0.0]
    level = math.exp(sum(math.log(v + 1.0) for v in recent_days)
                     / len(recent_days)) - 1.0

    # Momentum: second half of the window against the first half.
    half = max(width // 2, 1)
    early_mean = sum(series[:half]) / max(len(series[:half]), 1)
    late_mean = sum(series[half:]) / max(len(series[half:]), 1)
    momentum = math.log((late_mean + 1.0) / (early_mean + 1.0))

    # Robust trend of the log counts over the nonzero days.
    xs = [float(i) for i, v in enumerate(series) if v > 0]
    ys = [math.log(v + 1.0) for v in series if v > 0]
    trend = _theil_sen(xs, ys) if len(xs) >= 3 else 0.0

    # Share of days that rose, and wobble of the day-over-day ratios.
    rises = 0
    falls = 0
    for before, after in zip(series, series[1:]):
        if after > before:
            rises += 1
        elif after < before:
            falls += 1
    up_share = rises / max(rises + falls, 1)
    steps = [math.log((after + 1.0) / (before + 1.0))
             for before, after in zip(series, series[1:])
             if before > 0 or after > 0]
    step_mean = sum(steps) / len(steps) if steps else 0.0
    wobble = math.sqrt(sum((s - step_mean) ** 2 for s in steps)
                       / len(steps)) if steps else 0.0

    # Spike share: the biggest day against the last week's total.
    last_week = series[-7:]
    spike = (max(series) / max(sum(last_week), 1.0)) if series else 0.0

    # Cover: the recent level against the daily visits still needed
    # to reach 100k within 30 days.
    need = max((100000.0 - visits) / 30.0, 1.0)
    cover = math.log((level + 1.0) / need)

    # Last-day jump against the median of the previous three nonzero days.
    before_last = _median(nonzero[-4:-1]) if have >= 2 else 0.0
    jump = math.log((series[-1] + 1.0) / (before_last + 1.0)) if series else 0.0

    favorites = float(game.get("favorites") or 0) / max(visits, 1.0)
    session = float(game.get("avg_session_min") or 0.0)
    age = math.log(max(float(game.get("days_since_release") or 1), 1.0))
    fresh = 1.0 if (game.get("days_since_release") or 0) <= 14 else 0.0
    nonzero_share = have / max(width, 1)

    # Late level (last three days) against the early level (first three).
    first_three = sum(series[:3]) / 3.0 if width >= 3 else early_mean
    last_three = sum(series[-3:]) / 3.0 if width >= 3 else late_mean
    late_vs_early = math.log((last_three + 1.0) / (first_three + 1.0))

    return [
        math.log(level + 1.0),
        momentum,
        trend,
        trend - drift,
        up_share,
        spike,
        cover,
        favorites * 10.0,
        session / 10.0,
        age,
        fresh,
        nonzero_share,
        jump,
        wobble,
        late_vs_early,
        math.log(visits + 1.0),
    ]


def breakout_chance(features):
    """Logistic-regression probability from the standardized features."""
    total = LOGIT_B
    for value, weight, mean, scale in zip(features, LOGIT_W, FEAT_MU, FEAT_SD):
        total += weight * (value - mean) / scale
    if total > 35.0:
        return 1.0
    if total < -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-total))


def choose(games):
    """Ranked shortlist of eligible game ids, likeliest breakout first."""
    drift = platform_drift(games)
    eligible = [g for g in games if (g.get("visits") or 0) < 25000]
    if not eligible:
        return []
    # A flat platform is a week where nothing broke out: answer empty.
    if drift < EMPTY_DRIFT:
        return []
    if drift < BAND_A:
        cap = 3
    elif drift < BAND_B:
        cap = 6
    else:
        cap = 10
    scored = []
    for game in eligible:
        chance = breakout_chance(describe(game, drift))
        scored.append((chance, str(game["id"])))
    # Highest chance first; ties broken by id so the output is stable.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:cap]]


def _as_number(value, default=0.0):
    """Coerce a value to a finite float, or `default` when not numeric."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    value = float(value)
    return value if math.isfinite(value) else default


def clean_games(games):
    """Drop unusable records and coerce malformed fields to safe values.

    A malformed record must not crash the run: games without a string
    id are skipped, non-numeric or negative daily counts become 0, and
    favorites is clamped to visits. Valid snapshots pass through with
    every value unchanged.
    """
    clean = []
    if not isinstance(games, list):
        return clean
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        visits = max(_as_number(game.get("visits")), 0.0)
        fav = min(max(_as_number(game.get("favorites")), 0.0), visits)
        daily = game.get("daily_visits") or []
        if not isinstance(daily, list):
            daily = []
        daily = [max(_as_number(v), 0.0) for v in daily]
        clean.append({
            "id": gid,
            "visits": visits,
            "favorites": fav,
            "avg_session_min": max(_as_number(game.get("avg_session_min")), 0.0),
            "days_since_release": max(int(_as_number(game.get("days_since_release"), 1.0)), 1),
            "daily_visits": daily,
        })
    return clean


def locate_case():
    """Return (input_path, output_path) for this run."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) >= 2:
        return sys.argv[1], None
    in_dir = "/input"
    out_dir = "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if names:
        stem = names[0][:-3]
        return os.path.join(in_dir, names[0]), os.path.join(out_dir, stem + ".out")
    return None, None


def main():
    in_path, out_path = locate_case()
    if in_path is None:
        try:
            data = json.load(sys.stdin)
        except (json.JSONDecodeError, UnicodeDecodeError):
            data = {}
        games = clean_games(data.get("games", []) if isinstance(data, dict) else [])
        sys.stdout.write(json.dumps({"ranked": choose(games)}) + "\n")
        return
    try:
        with open(in_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        # A malformed snapshot still yields a valid (empty) answer file.
        data = {}
    games = clean_games(data.get("games", []) if isinstance(data, dict) else [])
    ranked = choose(games)
    text = json.dumps({"ranked": ranked}) + "\n"
    if out_path is None:
        sys.stdout.write(text)
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text)


if __name__ == "__main__":
    main()
