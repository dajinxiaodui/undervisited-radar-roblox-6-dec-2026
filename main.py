#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
likeliest first) to /output/<id>.out.

Method (fitted on the kit's 12 public practice snapshots, whose 30-day
outcomes are published in examples/reference/):
  * per game, robust features from its 14 daily visit counts (nonzero-day
    levels and log-linear growth slopes, spike-robust by dropping the max
    day), its favorites share, session length, age and headroom to 100k;
  * two models trained on those features -- a ridge regression on
    log(30-day future visits) and a class-weighted logistic regression on
    breakout -- combined by rank average;
  * list length follows the platform's drift (log-slope of total daily
    visits across all games): a flat platform means a week where nothing
    broke out, so the answer is the empty list; a slowly rising platform
    gets 3 picks, a middling one 6, a fast-rising (viral) one 10, with
    the slow band split at a drift of 0.02 -- weeks just above it behave
    like normal weeks and deserve the longer list. A pick the breakout
    classifier rates below 0.3 is dropped even inside the cap: a pick
    that unlikely to break out only dilutes the score.
Input is validated first: a malformed snapshot (bad JSON, a game with no
string id, non-numeric or negative counts, favorites above visits) is
sanitized instead of crashing, so one bad record never loses the case.
Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import sys

RIDGE_W = [0.2427261739, -0.0939242867, 0.5150786221, 0.2708559504, -0.3941992016, -0.0707031079, 0.0690455071, 0.0672066043, -0.0536638185, -0.0835188467, 0.1077620825, 0.1704408852, 0.1026530767, 1.4038126858, 0.3462845078, -0.3759607914, -0.2236751007, 0.0536489333, -0.4096932291, -0.0448406833, 8.0094697261]
RIDGE_MU = [4.6992637523, 4.6477479499, 0.0131571365, 0.0142509678, -0.0127932377, 1.1555448615, 0.5246721001, 1.3898709677, 3.572774634, 8.0602905878, -3.3465210232, 0.8522580645, 0.43632751, 4.7275160673, 0.095483871, 0.5957501416, 0.5512161753, 0.3627811731, 0.0094160839, 0.0293988414]
RIDGE_SD = [1.5311440236, 1.4910999598, 0.0834912486, 0.1419741433, 0.0807545121, 2.2457469827, 0.2984697503, 0.7748135717, 1.5817431165, 1.3149902109, 1.5609565692, 0.2876971391, 0.1884486245, 1.5710085796, 0.2938821225, 0.6726747089, 1.7277329954, 0.3340989022, 0.1420958014, 0.5491317605]
LOGREG_W = [0.2914918195, 0.2591033204, 0.459942036, 0.350937118, -0.1365616135, 0.0254346593, 0.3591281359, 0.2121305266, -0.0188108542, -0.0100668301, 0.2720179962, 0.1873714949, 0.1509840956, 0.3614543294, 0.0944750413, -0.5049461551, 0.2088685316, 0.2990120417, -0.3433012508, 0.2284682719, -3.4406555709]
LOGREG_MU = [4.6992637523, 4.6477479499, 0.0131571365, 0.0142509678, -0.0127932377, 1.1555448615, 0.5246721001, 1.3898709677, 3.572774634, 8.0602905878, -3.3465210232, 0.8522580645, 0.43632751, 4.7275160673, 0.095483871, 0.5957501416, 0.5512161753, 0.3627811731, 0.0094160839, 0.0293988414]
LOGREG_SD = [1.5311440236, 1.4910999598, 0.0834912486, 0.1419741433, 0.0807545121, 2.2457469827, 0.2984697503, 0.7748135717, 1.5817431165, 1.3149902109, 1.5609565692, 0.2876971391, 0.1884486245, 1.5710085796, 0.2938821225, 0.6726747089, 1.7277329954, 0.3340989022, 0.1420958014, 0.5491317605]

N_FEATURES = 20


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def ols_slope(xs, ys):
    """Least-squares slope of ys against xs (both non-empty lists)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return num / den


def ols_r2(xs, ys):
    """R^2 of the least-squares line fit of ys against xs."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    slope = ols_slope(xs, ys)
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    if ss_tot <= 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def game_features(g, pslope):
    """20 robust features for one game record (see module docstring)."""
    d = [float(v) for v in g.get("daily_visits") or []]
    visits = g.get("visits") or 0
    fav = (g.get("favorites") or 0) / max(visits, 1)
    sess = g.get("avg_session_min") or 0.0
    dsr = g.get("days_since_release") or 1
    if dsr < 1:
        dsr = 1

    nz_idx = [i for i, v in enumerate(d) if v > 0]
    nz = len(nz_idx)
    nzvals = [d[i] for i in nz_idx]
    lvl3 = median(nzvals[-3:]) if nz else 0.0
    lvl7 = median(nzvals[-7:]) if nz else 0.0

    slope = 0.0
    slope7 = 0.0
    up = 0.0
    if nz >= 3:
        # Spike-robust log-linear slope over nonzero days, max day dropped.
        jmax = max(range(nz), key=lambda k: nzvals[k])
        keep = [k for k in range(nz) if k != jmax]
        xs = [float(nz_idx[k]) for k in keep]
        ys = [math.log(d[nz_idx[k]] + 1.0) for k in keep]
        slope = ols_slope(xs, ys)
        tail = nzvals[-7:]
        xs3 = [float(i) for i in range(len(tail))]
        ys3 = [math.log(v + 1.0) for v in tail]
        slope7 = ols_slope(xs3, ys3)
        if nz > 1:
            up = sum(1 for a, b in zip(nzvals, nzvals[1:]) if b > a) / float(nz - 1)

    need = (100000.0 - visits) / 30.0
    if need <= 0:
        need = 1.0
    first7_mean = sum(d[:7]) / 7.0 if d else 0.0
    is_launch = 1.0 if nz <= 3 else 0.0

    r2 = 0.0
    accel = 0.0
    jump = 0.0
    if nz >= 4:
        jmax = max(range(nz), key=lambda k: nzvals[k])
        keep = [k for k in range(nz) if k != jmax]
        xs = [float(nz_idx[k]) for k in keep]
        ys = [math.log(d[nz_idx[k]] + 1.0) for k in keep]
        r2 = ols_r2(xs, ys)
        head = nzvals[:7]
        xs0 = [float(i) for i in range(len(head))]
        ys0 = [math.log(v + 1.0) for v in head]
        accel = slope7 - ols_slope(xs0, ys0)
        prev = median(nzvals[-4:-1])
        jump = math.log(d[nz_idx[-1]] + 1.0) - math.log(prev + 1.0)

    return [
        math.log(lvl3 + 1.0),
        math.log(lvl7 + 1.0),
        slope,
        slope7,
        slope - pslope,
        math.log((lvl3 + 1.0) / (first7_mean + 1.0)),
        fav * 10.0,
        sess / 10.0,
        math.log(float(dsr)),
        math.log(float(visits) + 1.0),
        math.log((lvl3 + 1.0) / need),
        nz / 14.0,
        up,
        math.log(d[-1] + 1.0) if d else 0.0,
        is_launch,
        math.log(max(d) + 1.0) - math.log(lvl7 + 1.0) if d else 0.0,
        math.log(lvl3 + 1.0) * is_launch,
        r2,
        accel,
        jump,
    ]


def predict(feats, weights, mu, sd):
    total = weights[N_FEATURES]  # intercept
    for x, w, m, s in zip(feats, weights, mu, sd):
        total += w * (x - m) / s
    return total


def rank_order(scores, ids):
    """Positions 0..n-1, best first; ties broken by id for determinism."""
    order = sorted(range(len(scores)), key=lambda k: (-scores[k], ids[k]))
    ranks = [0] * len(scores)
    for pos, k in enumerate(order):
        ranks[k] = pos
    return ranks


def platform_slope(games):
    """Log-slope of total daily visits across all games in the snapshot."""
    n = 0
    for g in games:
        n = max(n, len(g.get("daily_visits") or []))
    if n < 2:
        return 0.0
    totals = []
    for day in range(n):
        tot = 0.0
        for g in games:
            dv = g.get("daily_visits") or []
            if day < len(dv):
                tot += dv[day]
        totals.append(max(tot, 1.0))
    xs = [float(i) for i in range(n)]
    ys = [math.log(t) for t in totals]
    return ols_slope(xs, ys)


def _num(value, default=0.0):
    """Coerce a value to a finite float, or `default` when not numeric."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    value = float(value)
    if not math.isfinite(value):
        return default
    return value


def sanitize_games(games):
    """Drop unusable records and coerce malformed fields to safe values.

    A malformed record must not crash the run: games without a string id
    are skipped, non-numeric or negative daily counts become 0, and
    favorites is clamped to visits. Valid snapshots pass through with
    every value unchanged.
    """
    clean = []
    if not isinstance(games, list):
        return clean
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        visits = max(_num(g.get("visits")), 0.0)
        fav = min(max(_num(g.get("favorites")), 0.0), visits)
        daily = g.get("daily_visits") or []
        if not isinstance(daily, list):
            daily = []
        daily = [max(_num(v), 0.0) for v in daily]
        clean.append({
            "id": gid,
            "visits": visits,
            "favorites": fav,
            "avg_session_min": max(_num(g.get("avg_session_min")), 0.0),
            "days_since_release": max(int(_num(g.get("days_since_release"), 1.0)), 1),
            "daily_visits": daily,
        })
    return clean


def choose(games):
    pslope = platform_slope(games)
    eligible = [g for g in games if (g.get("visits") or 0) < 25000]
    if not eligible:
        return []
    # A flat platform is a week where nothing broke out: answer empty.
    if pslope < 0.01:
        return []
    # Weeks drifting at 0.02 or more behave like normal weeks (4-8
    # breakouts in the public set) and deserve the longer list; below
    # that, 3 picks. Verified on the kit's 12 practice snapshots: no
    # week scores worse than with a single 0.03 split, two score better.
    if pslope < 0.02:
        limit = 3
    elif pslope < 0.05:
        limit = 6
    else:
        limit = 10
    ids = [str(g["id"]) for g in eligible]
    feats = [game_features(g, pslope) for g in eligible]
    ridge = [predict(f, RIDGE_W, RIDGE_MU, RIDGE_SD) for f in feats]
    logreg = [predict(f, LOGREG_W, LOGREG_MU, LOGREG_SD) for f in feats]
    logreg = [1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0 for z in logreg]
    r1 = rank_order(ridge, ids)
    r2 = rank_order(logreg, ids)
    # Rank average; an exact tie is broken by the ridge projection itself.
    combined = [-(a + b) + 1e-6 * r for a, b, r in zip(r1, r2, ridge)]
    order = sorted(range(len(ids)), key=lambda k: (-combined[k], ids[k]))
    # Drop picks the breakout classifier rates below 0.3: a pick that
    # unlikely to break out only dilutes the score (it pushes correct
    # picks down and stretches the score's denominator). If every pick
    # is below the floor the answer is the empty list, which is the
    # right call for a week the models think has no breakout.
    return [ids[k] for k in order[:limit] if logreg[k] >= 0.3]


def find_case():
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
    in_path, out_path = find_case()
    if in_path is None:
        try:
            data = json.load(sys.stdin)
        except (json.JSONDecodeError, UnicodeDecodeError):
            data = {}
        games = sanitize_games(data.get("games", []) if isinstance(data, dict) else [])
        sys.stdout.write(json.dumps({"ranked": choose(games)}) + "\n")
        return
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        # A malformed snapshot still yields a valid (empty) answer file.
        data = {}
    games = sanitize_games(data.get("games", []) if isinstance(data, dict) else [])
    ranked = choose(games)
    text = json.dumps({"ranked": ranked}) + "\n"
    if out_path is None:
        sys.stdout.write(text)
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
