"""Market gate (opens/closes, causal, follows) and the v3 flag rule."""
import numpy as np
import pandas as pd
import pytest

import nhl_model as nm


def _history(n=260, model_noise=0.12, book_noise=0.04, start="2026-10-16", seed=3):
    """Fake edge log + finals: true home-win / over / cover chances, the book close to the truth, the model noisier."""
    rng = np.random.default_rng(seed)
    dates = (pd.Timestamp(start) + pd.to_timedelta(np.arange(n) // 6, unit="D")).strftime("%Y-%m-%d")
    gid = 2026020000 + np.arange(n)
    hs, as_ = rng.poisson(3.1, n), rng.poisson(2.9, n)
    as_ = np.where(hs == as_, as_ + 1, as_)          # no ties in a final score
    fin = pd.DataFrame({"game_id": gid, "home_score": hs, "away_score": as_})
    rows = []
    for i in range(n):
        for market, side, line, y in (("Moneyline", "home", np.nan, hs[i] > as_[i]),
                                      ("Puck line", "home", -1.5, hs[i] - as_[i] >= 2),
                                      ("Total", "over", 6.5, hs[i] + as_[i] > 6.5)):
            truth = np.clip(0.5 + 0.35 * (y - 0.5) + rng.normal(0, 0.08), 0.05, 0.95)   # informative
            book = np.clip(truth + rng.normal(0, book_noise), 0.02, 0.98)
            model = np.clip(truth + rng.normal(0, model_noise), 0.02, 0.98)
            rows.append({"game_id": gid[i], "date": dates[i], "market": market, "side": side,
                         "open_line": line, "close_line": line, "open_model_p": model, "close_model_p": model,
                         "open_fair": book, "close_fair": book})
    return pd.DataFrame(rows), fin


def test_gate_closes_when_book_is_better_and_follows():
    e, fin = _history(model_noise=0.15, book_noise=0.01)
    g = nm.market_gate(e, fin, "2027-01-01")
    assert all(not g[m]["open"] for m in ("Moneyline", "Puck line", "Total"))
    assert g["Total"]["n"] == 260 and g["Total"]["model"] > g["Total"]["line"]
    assert g["Team total"]["follows"] == "Total" and g["3-way"]["open"] == g["Moneyline"]["open"]


def test_gate_opens_when_model_is_better():
    e, fin = _history(model_noise=0.005, book_noise=0.15)
    g = nm.market_gate(e, fin, "2027-01-01")
    assert all(g[m]["open"] for m in ("Moneyline", "Puck line", "Total"))


def test_gate_needs_enough_games_and_is_causal():
    e, fin = _history(model_noise=0.005, book_noise=0.15)
    early = sorted(e["date"].unique())[20]                  # ~120 games before this date
    g = nm.market_gate(e, fin, early)
    assert g["Moneyline"]["n"] < nm.GATE_MIN_GAMES and not g["Moneyline"]["open"]
    # games on/after as_of never count, whatever their result
    later = e.copy()
    later.loc[later["date"] >= early, "close_model_p"] = 0.999
    assert nm.market_gate(later, fin, early) == g
    # only the last GATE_GAMES games are used
    assert nm.market_gate(e, fin, "2027-01-01", n=100)["Total"]["n"] == 100


def test_gate_drops_pushes_and_unsettled():
    e, fin = _history(n=10)
    e.loc[e["market"] == "Total", ["close_line", "open_line"]] = 6.0
    fin.loc[:, ["home_score", "away_score"]] = [[4, 2]] * 10              # every total lands on 6 -> push
    h = nm.gate_history(e, fin.iloc[:5])
    assert (h["market"] != "Total").all() and h["game_id"].nunique() == 5


def test_flag_rule_v3_blend_threshold_gate_and_sharp():
    # raw edge 6 pts on a puck line = 3 pts blended (50 %): below the 4-pt threshold
    assert not nm.flag_rule(0.06, 0.55, 0.60, "Puck line", True)
    assert nm.flag_rule(0.09, 0.55, 0.60, "Puck line", True)                 # 4.5 blended, Pinnacle agrees
    assert not nm.flag_rule(0.09, 0.55, 0.60, "Puck line", gate_open=False)  # gate closed
    assert not nm.flag_rule(0.09, 0.55, 0.50, "Puck line", True)             # Pinnacle disagrees
    assert not nm.flag_rule(0.12, 0.45, None, "Total", True)                 # underdog, no sharp price
    assert not nm.flag_rule(0.12, 0.55, 0.60, "Moneyline", True)             # ML: 25 % model -> 3 pts
    assert nm.flag_rule(0.17, 0.55, 0.60, "Moneyline", True)
    # older rules unchanged
    assert nm.flag_rule(0.035, 0.40, None, "Moneyline", rule="v1")
    assert not nm.flag_rule(0.035, 0.40, None, "Moneyline", rule="v2")
    assert nm.flag_rule(0.035, 0.55, 0.60, "Moneyline", rule="v2")
    assert nm.blended_edge(0.10, "Puck line") == pytest.approx(0.05)
    assert nm.stars(0.039) == 0 and nm.stars(0.04) == 1 and nm.stars(0.085) == 3


def test_market_gate_switch(monkeypatch):
    art = {"version": 3, "meta": {}, "teams": ["A"], "home_ot_win": 0.5, "mean_goals": 3, "extra_cols": [],
           "beta": [0, 0, 0], "period_shares": {}, "market_gate": {"Total": {"open": False}}}
    p = nm.Predictor(art)
    assert not p.market_open("Total") and p.market_open("Moneyline")   # no entry -> open
    monkeypatch.setattr(nm, "USE_MARKET_GATE", False)
    assert p.market_open("Total")
