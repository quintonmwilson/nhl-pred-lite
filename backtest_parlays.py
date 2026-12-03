"""
backtest_parlays.py
--------------------
Replays the leg board and the suggested parlays on every settled game that has a logged pre-game prediction
(model/prediction_log.csv) AND Hard Rock moneyline + total prices (model/edge_log.csv, latest pre-game snapshot):
  * leg calibration - legs rated X % should win about X % (every leg on every ladder; pushes count as not winning)
  * suggested 2/3/4-leg parlays per night at several leg-strength caps: expected vs actual hit rate
  * --sweep: leg Brier / log-loss for several model weights (how MODEL_WEIGHT was picked)
Uses the logged pre-game expected goals (each team's usual goalie mix) and the pre-game prices only. The score
grid's shape (margin/total weights, home OT win rate) comes from the current model file.

  python backtest_parlays.py              # ~1 min
  python backtest_parlays.py --weight 0.3
  python backtest_parlays.py --sweep
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import nhl_model as M  # noqa: E402
import nhl_parlays as NP  # noqa: E402


def games_with_prices():
    log = pd.read_csv(ROOT / "model" / "prediction_log.csv").drop_duplicates("game_id", keep="last")
    log = log.dropna(subset=["home_score", "exp_home", "exp_away"]).drop(columns=["total_line"], errors="ignore")
    E = pd.read_csv(ROOT / "model" / "edge_log.csv")
    for c in ("close_fair", "open_fair", "close_line", "open_line"):
        E[c] = pd.to_numeric(E[c], errors="coerce")
    E["fair"] = E["close_fair"].fillna(E["open_fair"])
    E["line"] = E["close_line"].fillna(E["open_line"])
    ml = E[(E.market == "Moneyline") & (E.side == "home")].set_index("game_id")["fair"].rename("p_home")
    tt = E[(E.market == "Total") & (E.side == "over")].set_index("game_id")[["fair", "line"]]
    tt.columns = ["p_over", "total_line"]
    g = log.set_index("game_id").join(ml, how="inner").join(tt, how="inner").dropna(subset=["p_home", "p_over"])
    return g.reset_index().sort_values(["date", "game_id"])


def build(art, games, weights):
    """{weight: board with st (W/L/P) per leg}"""
    hot, gw = art["home_ot_win"], art["grid_weights"]
    out = {w: [] for w in weights}
    for g in games.itertuples():
        if "lam_home" in games and pd.notna(getattr(g, "lam_home", np.nan)):
            ml = (g.lam_home, g.lam_away)
        else:
            ml = NP.lams_from_expected(g.exp_home, g.exp_away, hot, gw)
        mk = NP.solve_lams(g.p_home, g.total_line, g.p_over, hot, gw)
        game = {"game_id": str(g.game_id), "date": g.date, "start_utc": None, "home": g.home, "away": g.away,
                "total_line": g.total_line}
        JM = NP.Joint(M.GameDist(*ml, hot, gw))
        for w in weights:
            JA = NP.Joint(M.GameDist(*NP.blend_lams(ml, mk, w), hot, gw))
            b = NP.game_legs(game, JA, JM)
            b["st"] = [NP.grade_leg(l, g.home_score, g.away_score, g.home_reg, g.away_reg) for _, l in b.iterrows()]
            out[w].append(b)
    return {w: pd.concat(v, ignore_index=True).assign(won=lambda d: (d["st"] == "W").astype(float))
            for w, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", type=float, default=NP.MODEL_WEIGHT)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    art = M.load_artifact(ROOT / "model" / "model_artifact.json")
    games = games_with_prices()
    print(f"{len(games)} settled games with a logged prediction and Hard Rock ML + total, "
          f"{games['date'].min()} to {games['date'].max()}\n")

    if a.sweep:
        ws = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
        boards = build(art, games, ws)
        rows = []
        for w, b in boards.items():
            x = b[b["p"].between(0.02, 0.98)]
            p = x["p"].clip(1e-4, 1 - 1e-4)
            r = {"model weight": w, "legs": len(x), "Brier": ((p - x["won"]) ** 2).mean(),
                 "log-loss": -(x["won"] * np.log(p) + (1 - x["won"]) * np.log(1 - p)).mean()}
            for mk in NP.MARKETS:
                y = x[x["market"] == mk]
                r[f"{mk} Brier"] = ((y["p"] - y["won"]) ** 2).mean()
            z = x[x["p"].between(0.6, 0.85) & (x["push"] <= 1e-12)]
            r["60-85% legs said"], r["won"] = z["p"].mean(), z["won"].mean()
            rows.append(r)
        print("Leg accuracy by model weight (lower is better)\n" + pd.DataFrame(rows).round(4).to_string(index=False))
        return

    b = build(art, games, [a.weight])[a.weight]
    print(f"model weight {a.weight:.2f}\n")
    x = b[b["p"].between(0.55, 0.95)]
    cal = x.assign(band=pd.cut(x["p"], [.55, .65, .75, .85, .95])).groupby(["market", "band"], observed=True).agg(
        legs=("won", "size"), said=("p", "mean"), won=("won", "mean"), pushed=("st", lambda s: (s == "P").mean()))
    print("Leg calibration (pushes count as not winning)\n" + cal.round(3).to_string() + "\n")
    allb = x.assign(band=pd.cut(x["p"], [.55, .65, .75, .85, .95])).groupby("band", observed=True).agg(
        legs=("won", "size"), said=("p", "mean"), won=("won", "mean"))
    print("All markets\n" + allb.round(3).to_string() + "\n")

    rows = []
    for cap in (0.70, 0.75, 0.80, 0.85):
        for k in NP.PARLAY_SIZES:
            said, hit = [], []
            for _, day in b.groupby("date"):
                legs = NP.best_legs(day, cap).head(k)
                if len(legs) < k:
                    continue
                said.append(NP.parlay_prob(legs))
                hit.append(float(NP.parlay_status(legs["st"]) == "W"))
            rows.append({"leg cap": cap, "legs": k, "nights": len(said),
                         "expected hit": np.mean(said) if said else np.nan,
                         "actual hit": np.mean(hit) if hit else np.nan,
                         "hits": int(np.sum(hit))})
    print("Suggested parlays (one per night per size)\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    best = pd.concat([NP.best_legs(d, NP.LEG_MAX_PROB) for _, d in b.groupby("date")])
    print(f"\nSuggested-leg pool at cap {NP.LEG_MAX_PROB:.2f} (best leg per game): {len(best)} legs, said "
          f"{best['p'].mean():.3f}, won {best['won'].mean():.3f}; by market: "
          + ", ".join(f"{m} {len(g)} ({g['p'].mean():.2f} said / {g['won'].mean():.2f} won)"
                      for m, g in best.groupby("market")))


if __name__ == "__main__":
    main()
