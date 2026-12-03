"""
tune_model.py
--------------
Walk-forward tuning of the seven model settings in nhl_model.py:
    DEFAULT_HALF_LIFE, DEFAULT_ALPHA, DEFAULT_CARRYOVER, DEFAULT_SHOT_BLEND, DEFAULT_XG_BLEND,
    DEFAULT_GOALIE_XG_BLEND, DEFAULT_CONFIDENCE_K

How it works
  1. Backtests the CURRENT defaults (the baseline).
  2. Sweeps each setting on its own, holding the others at their current values.
  3. Compares every run to the baseline on the SAME games, with a bootstrap standard error,
     so you can tell a real improvement from noise.
  4. Combines the per-setting winners into one run and checks that the combo still beats the baseline
     (settings can interact).
  5. Prints exactly which DEFAULT_ lines to change, or tells you to keep what you have.

Each backtest run takes ~15-20 s; the default sweep is ~30 runs (about 10 minutes).

  python tune_model.py                          # sweep all seven settings, judge on moneyline Brier
  python tune_model.py --metric win_logloss     # judge on moneyline log-loss (punishes confident misses more)
  python tune_model.py --metric total_abs       # judge totals on |expected goals - actual goals|
  python tune_model.py --only confidence_k      # the confidence adjustment, tuned with everything else
  python tune_model.py --goalies mix            # test games priced with each team's usual goalie mix, as the
                                                # live app does (default "starter" = actual starter, optimistic)
  python tune_model.py --include-current        # also score the season in progress (normally needs 500+ games)
  python tune_model.py --live                   # no backtest: score model/prediction_log.csv (real live picks)
  python tune_model.py --only goalie_xg_blend   # the goalie test: GSAx vs save% (0 = sv%, 1 = GSAx)
  python tune_model.py --metric o55_brier       # judge on a different market (see METRICS below)
  python tune_model.py --only alpha half_life   # sweep just some settings
  python tune_model.py --only shot_blend xg_blend   # the xG test: does xG add anything over shots?
  python tune_model.py --seasons 2              # test on the last 2 complete seasons (default 3)

xg_blend needs data/game_xg and goalie_xg_blend needs data/goalie_xg (run nhl_shots.py then nhl_xg.py
first); without them they're skipped.
shot_blend and xg_blend overlap (both measure shot-based play), so judge them together with the combo check.

Note: the backtest only scores seasons with 500+ finished games, so the current season starts
counting around mid-December unless you add --include-current.
For settings that should match the live app, prefer:  python tune_model.py --goalies mix --include-current
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

import nhl_model as nm
from nhl_model import load_data, walk_forward

warnings.filterwarnings("ignore")

# setting name -> (walk_forward keyword, DEFAULT_ constant, refresh.py flag, values to try)
SETTINGS = {
    "half_life": ("half_life_days", "DEFAULT_HALF_LIFE", "--half-life", [120, 150, 200, 250, 300, 400]),
    "alpha": ("alpha", "DEFAULT_ALPHA", "--alpha", [0.01, 0.02, 0.03, 0.05, 0.1]),
    "carryover": ("carryover", "DEFAULT_CARRYOVER", "--carryover", [0.5, 0.6, 0.7, 0.85, 1.0]),
    "shot_blend": ("shot_blend", "DEFAULT_SHOT_BLEND", "--shot-blend", [0.0, 0.15, 0.25, 0.35, 0.5]),
    "xg_blend": ("xg_blend", "DEFAULT_XG_BLEND", "--xg-blend", [0.0, 0.15, 0.25, 0.35, 0.5]),
    "goalie_xg_blend": ("goalie_xg_blend", "DEFAULT_GOALIE_XG_BLEND", "--goalie-xg-blend", [0.0, 0.25, 0.5, 0.75, 1.0]),
    "confidence_k": ("confidence_k", "DEFAULT_CONFIDENCE_K", "--confidence-k", [1.0, 1.1, 1.2, 1.3, 1.4]),
}


def _brier(p, y):
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def _reg3_ll(raw):
    p = raw[["p_h", "p_t", "p_a"]].values[np.arange(len(raw)), raw["y_reg"].values]
    return -np.log(np.clip(p, 1e-6, 1))


# metric name -> per-game loss (lower is better) computed from walk_forward's raw rows
def _logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


METRICS = {
    "win_brier": lambda r: _brier(r["p_win"], r["y_win"]),
    "win_logloss": lambda r: _logloss(r["p_win"], r["y_win"]),
    "reg3_logloss": _reg3_ll,
    "o55_brier": lambda r: _brier(r["p_o55"], r["y_o55"]),
    "o65_brier": lambda r: _brier(r["p_o65"], r["y_o65"]),
    "pl_brier": lambda r: _brier(r["p_cover"], r["y_cover"]),
    "total_abs": lambda r: np.abs(np.asarray(r["exp_final"], float) - np.asarray(r["act_final"], float)),
}


def current_defaults():
    return {kw: getattr(nm, const) for kw, const, _, _ in SETTINGS.values()}


def run(D, n_seasons, goalie_mode="starter", include_current=False, **kw):
    r = walk_forward(D=D, n_seasons=n_seasons, log=lambda *a: None, goalie_mode=goalie_mode,
                     include_current=include_current, **kw)
    return r["raw"].reset_index(drop=True)


def compare(raw, base_raw, metric, rng, reps=1000):
    """Mean loss difference vs baseline on the same games (negative = better) and its bootstrap SE."""
    if len(raw) != len(base_raw):
        raise RuntimeError("runs scored different games - can't compare them pairwise")
    d = METRICS[metric](raw) - METRICS[metric](base_raw)
    idx = rng.integers(0, len(d), (reps, len(d)))
    return float(d.mean()), float(d[idx].mean(axis=1).std())


def scores(raw):
    return {m: float(f(raw).mean()) for m, f in METRICS.items()}


def fmt(x):
    return f"{x:g}"


def _valid(kw):
    return kw.get("shot_blend", 0) + kw.get("xg_blend", 0) <= 1 + 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", default="win_brier", choices=list(METRICS), help="what to optimise (default win_brier)")
    ap.add_argument("--only", nargs="+", choices=list(SETTINGS), help="sweep only these settings")
    ap.add_argument("--seasons", type=int, default=3, help="how many recent complete seasons to test on")
    ap.add_argument("--z", type=float, default=2.0, help="improvement must exceed z x SE to count (default 2)")
    ap.add_argument("--goalies", choices=["starter", "mix"], default="starter",
                    help="test-game goalies: actual starter (default) or each team's usual mix, as the live app uses")
    ap.add_argument("--include-current", action="store_true", help="also score the season in progress")
    ap.add_argument("--live", action="store_true", help="score model/prediction_log.csv (live picks) and exit")
    args = ap.parse_args()

    if args.live:
        live_report()
        return

    rng = np.random.default_rng(0)
    D = load_data("data", log=lambda *a: None)
    base = current_defaults()
    names = args.only or list(SETTINGS)
    if "xg_blend" in names and D.get("xg_coverage", 0) == 0:
        print("Skipping xg_blend: no data/game_xg found (run nhl_shots.py, then nhl_xg.py).\n")
        names = [n for n in names if n != "xg_blend"]
        if not names:
            return
    elif "xg_blend" in names:
        print(f"xG data covers {D['xg_coverage']:.1%} of team-games.")
    if "goalie_xg_blend" in names and not D.get("gsax_on"):
        print(f"Skipping goalie_xg_blend: {D.get('gsax_reason') or 'no usable GSAx data'}\n")
        names = [n for n in names if n != "goalie_xg_blend"]
        if not names:
            return
    elif "goalie_xg_blend" in names:
        print(f"GSAx data covers {D['gsax_coverage']:.1%} of goalie starts.")

    t0 = time.time()
    print(f"Baseline (current defaults): {', '.join(f'{k}={fmt(v)}' for k, v in base.items())}")
    mode = dict(goalie_mode=args.goalies, include_current=args.include_current)
    print(f"Test-game goalies: {'usual mix (as live)' if args.goalies == 'mix' else 'actual starter'}"
          + (" | including the season in progress" if args.include_current else ""))
    base_raw = run(D, args.seasons, **mode, **base)
    seasons = sorted(base_raw["season"].astype(str).unique())
    print(f"  {len(base_raw):,} test games in seasons {', '.join(seasons)}  ({time.time() - t0:.0f} s per run)\n")

    rows = [{"setting": "baseline", "value": "", **scores(base_raw), "diff": 0.0, "se": 0.0}]
    winners = {}
    for name in names:
        kw, const, flag, values = SETTINGS[name]
        best = None
        for v in values:
            if np.isclose(v, base[kw]) or not _valid({**base, kw: v}):
                continue
            raw = run(D, args.seasons, **mode, **{**base, kw: v})
            diff, se = compare(raw, base_raw, args.metric, rng)
            rows.append({"setting": name, "value": fmt(v), **scores(raw), "diff": diff, "se": se})
            print(f"  {name} = {fmt(v):<6} {args.metric} diff {diff:+.5f} (SE {se:.5f})", flush=True)
            if diff < -args.z * se and (best is None or diff < best[1]):
                best = (v, diff, se)
        if best:
            winners[name] = best[0]

    table = pd.DataFrame(rows).set_index(["setting", "value"])
    pd.set_option("display.width", 220)
    print(f"\nAll runs (lower is better; diff/se are {args.metric} vs baseline on the same games):")
    print(table.round(5).to_string())

    print("\n" + "=" * 70)
    if not winners:
        print(f"RECOMMENDATION: keep the current defaults. Nothing beat them on {args.metric} by more "
              f"than {args.z:g} standard errors.")
        return

    combo = {**base, **{SETTINGS[n][0]: v for n, v in winners.items()}}
    if not _valid(combo):
        print("The shot_blend and xg_blend winners add up to more than 1 - try them together with smaller values,")
        print("e.g. edit the value lists in SETTINGS and re-run with --only shot_blend xg_blend.")
        return
    if len(winners) > 1:
        print("Checking the per-setting winners together...")
        diff, se = compare(run(D, args.seasons, **mode, **combo), base_raw, args.metric, rng)
        print(f"  combined: {args.metric} diff {diff:+.5f} (SE {se:.5f})")
        if diff >= -args.z * se:
            print(f"\nRECOMMENDATION: keep the current defaults. Individually some settings helped, but "
                  f"together they don't clearly beat the baseline. Try --only with a single setting.")
            return

    print("RECOMMENDATION: in nhl_model.py change")
    for n, v in winners.items():
        _, const, _, _ = SETTINGS[n]
        print(f"    {const} = {fmt(v)}      (was {fmt(base[SETTINGS[n][0]])})")
    print("then run:   python refresh.py --skip-fetch --backtest --push")
    flags = " ".join(f"{SETTINGS[n][2]} {fmt(v)}" for n, v in winners.items())
    print(f"(or test first without editing:   python refresh.py --skip-fetch --backtest {flags})")
    edge = [n for n, v in winners.items() if v in (SETTINGS[n][3][0], SETTINGS[n][3][-1])]
    if edge:
        print(f"Note: {', '.join(edge)} won at the edge of its range - extend the values in SETTINGS and re-run.")


# ======================================================================================
# --live: score the real pre-game predictions in model/prediction_log.csv
# ======================================================================================

def _calib_slope(p, y):
    """Best a in p' = expit(a * logit(p)). > 1 = the model is too timid, < 1 = too bold."""
    from scipy.optimize import minimize_scalar
    x = np.log(p / (1 - p))
    def f(a):
        q = np.clip(1 / (1 + np.exp(-a * x)), 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return minimize_scalar(f, bounds=(0.3, 5), method="bounded").x


def live_report(log_path="model/prediction_log.csv", edge_path="model/edge_log.csv", reps=300):
    """How the live predictions have actually done. No tuning: the log can't be re-run with other
    settings, so this is the reality check for whatever the backtest recommends."""
    p = pd.read_csv(log_path)
    p = p[p["home_score"].notna()].copy()
    if p.empty:
        print("No finished games in the prediction log yet.")
        return
    p["date"] = pd.to_datetime(p["date"])
    y = (p["home_score"] > p["away_score"]).astype(int).values
    q = p["p_home_win"].clip(1e-6, 1 - 1e-6).values
    const = np.full(len(y), y.mean())
    print(f"Live predictions: {len(p):,} finished games, {p['date'].min().date()} to {p['date'].max().date()}\n")
    print("Moneyline (incl OT/SO)")
    print(f"  log-loss {_logloss(q, y).mean():.4f}   (always the home win rate: {_logloss(const, y).mean():.4f}; "
          f"coin flip: 0.6931)")
    print(f"  Brier    {_brier(q, y).mean():.4f}   (always the home win rate: {_brier(const, y).mean():.4f})")
    print(f"  picked the winner {np.mean((q > 0.5) == y):.1%}")
    rng = np.random.default_rng(0)
    a = _calib_slope(q, y)
    boot = [(lambda i: _calib_slope(q[i], y[i]))(rng.integers(0, len(y), len(y))) for _ in range(reps)]
    lo, hi = np.percentile(boot, [5, 95])
    verdict = ("too timid - favourites win more than it says" if lo > 1 else
               "too bold - favourites win less than it says" if hi < 1 else "no clear miscalibration yet")
    print(f"  calibration slope {a:.2f} (90% range {lo:.2f}-{hi:.2f}): {verdict}")
    b = pd.cut(p["p_home_win"], [0, .4, .45, .5, .55, .6, .65, 1])
    cal = p.assign(won=y).groupby(b, observed=True).agg(games=("won", "size"), predicted=("p_home_win", "mean"),
                                                        actual=("won", "mean"))
    print("\n  Calibration (home win chance):")
    print("  " + cal.round(3).to_string().replace("\n", "\n  "))

    m = p.assign(won=y, ll=_logloss(q, y), hit=((q > 0.5) == y)).groupby(p["date"].dt.to_period("M"))
    print("\n  By month:")
    print("  " + m.agg(games=("won", "size"), logloss=("ll", "mean"), picked=("hit", "mean")).round(4)
          .to_string().replace("\n", "\n  "))

    tot = p["home_score"] + p["away_score"]
    print("\nTotals")
    print(f"  expected {p['exp_total'].mean():.2f} goals/game, actual {tot.mean():.2f}")
    print(f"  average miss {np.abs(p['exp_total'] - tot).mean():.2f} goals   "
          f"(always the league average: {np.abs(tot.mean() - tot).mean():.2f}) - lower than the average = real skill")
    t = p.dropna(subset=["p_over_line", "total_line"])
    if len(t):
        ov = (t["home_score"] + t["away_score"] > t["total_line"]).astype(int).values
        print(f"  at the book's line ({len(t)} games): predicted over {t['p_over_line'].mean():.1%}, "
              f"actual {ov.mean():.1%}, log-loss {_logloss(t['p_over_line'].values, ov).mean():.4f} (coin flip 0.6931)")

    try:
        e = pd.read_csv(edge_path)
    except FileNotFoundError:
        return
    e = e[(e["market"] == "Moneyline") & (e["side"] == "home") & e["result"].notna()]
    e = e.dropna(subset=["open_ref_fair", "close_ref_fair"])
    if len(e):
        w = (e["result"] == "win").astype(int).values
        print(f"\nVs the market, same {len(e)} games (moneyline log-loss, lower is better):")
        print(f"  model {_logloss(e['open_model_p'].values, w).mean():.4f}   "
              f"Pinnacle at open {_logloss(e['open_ref_fair'].values, w).mean():.4f}   "
              f"Pinnacle at close {_logloss(e['close_ref_fair'].values, w).mean():.4f}")
        print("  (Pinnacle's closing line is about as good a forecast as exists - getting close to it is the goal.)")


if __name__ == "__main__":
    main()