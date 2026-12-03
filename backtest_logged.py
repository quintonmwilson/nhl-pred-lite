"""
backtest_logged.py
-------------------
Replays the single-bet selections (flagged edges) on every settled side in model/edge_log.csv:
  A  old rules as logged   (each side under the rule it was logged with: v1 edge-only, then v2 + Pinnacle)
     - must reproduce the real logged record, which checks the replay itself
  B  + blend & thresholds  (v3 threshold: blended edge >= 4 pts, + Pinnacle agrees; no gate)
  C  + market gate         (v3 as it runs now: the gate as it stood on each game day, from games before it)
Step 1 of the NBA change (scoring-level correction) isn't in the NHL model: the Dec 2026 audit found no bias in
projected totals (season -0.05 goals; walk-forward monthly misses within +-0.3), and a tuned correction didn't
lower total MAE/MSE.
Every side is graded at its OPEN price, 1 unit, with the model figures logged at open - information available
before the game.

  python backtest_logged.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import nhl_model as M  # noqa: E402


def load():
    E = pd.read_csv(ROOT / "model" / "edge_log.csv")
    for c in ("open_edge", "open_fair", "open_ref_fair", "open_model_p", "profit", "open_price"):
        E[c] = pd.to_numeric(E[c], errors="coerce")
    E["flag"] = E["flag"].astype(str).str.lower() == "true"
    if "flag_rule" not in E:
        E["flag_rule"] = "v1"
    fin = M.load_data(ROOT / "data", log=lambda *a: None)["fin"]
    return E, fin


def flags(E, rule, gates=None):
    out = []
    for r in E.itertuples():
        ref = None if pd.isna(r.open_ref_fair) else float(r.open_ref_fair)
        g = True if gates is None else gates[r.date][r.market]["open"]
        out.append(M.flag_rule(r.open_edge, r.open_fair, ref, r.market, g, rule=rule))
    return np.array(out, bool)


def summ(d):
    w, l, p = (d.result == "win").sum(), (d.result == "loss").sum(), (d.result == "push").sum()
    return pd.Series({"picks": len(d), "W-L-P": f"{w}-{l}-{p}", "win%": round(w / max(w + l, 1), 3),
                      "units": round(d.profit.sum(), 2), "ROI": round(d.profit.sum() / max(w + l, 1), 3)})


def seg(d):
    return d.market + " " + np.where(d.market == "Total", d.side, np.where(d.open_fair >= 0.5, "fav", "dog"))


def main():
    pd.set_option("display.width", 200)
    E, fin = load()
    S = E[E["result"].notna()].copy()
    dates = sorted(S["date"].unique())
    gates = {d: M.market_gate(E, fin, d) for d in dates}
    print(f"{len(S)} settled sides, {S['game_id'].nunique()} games, {S['date'].min()} to {S['date'].max()}\n")

    old = np.array([M.flag_rule(r.open_edge, r.open_fair, None if pd.isna(r.open_ref_fair) else r.open_ref_fair,
                                r.market, True, rule=r.flag_rule) for r in S.itertuples()], bool)
    configs = {"A old rules (as logged)": old,
               "B + blend & thresholds": flags(S, "v3"),
               "C + market gate (current)": flags(S, "v3", gates)}
    logged = S[S["flag"]]
    print(f"Logged record: {summ(logged)['W-L-P']}, {logged['profit'].sum():+.2f}u | replayed A: "
          f"{summ(S[old])['W-L-P']}, {S[old]['profit'].sum():+.2f}u | identical picks: "
          f"{bool((old == S['flag'].values).all())}\n")
    print(pd.DataFrame({k: summ(S[v]) for k, v in configs.items()}).T.to_string(), "\n")
    for k, v in configs.items():
        d = S[v]
        if d.empty:
            print(f"{k}: no picks\n")
            continue
        print(k)
        print(d.groupby("market").apply(summ, include_groups=False).to_string())
        print(d.assign(seg=seg(d)).groupby("seg").apply(summ, include_groups=False).to_string(), "\n")

    print("Gate by week (O = open; ML / PL / Total):")
    gs = pd.DataFrame({d: {m: ("O" if gates[d][m]["open"] else "-") for m in ("Moneyline", "Puck line", "Total")}
                       for d in dates}).T
    print(gs.groupby(pd.to_datetime(gs.index).to_period("W")).agg(lambda s: "".join(sorted(s.unique()))).to_string())
    last = gates[dates[-1]]
    print("\nGate on the last day: " + M.gate_text(last))


if __name__ == "__main__":
    main()
