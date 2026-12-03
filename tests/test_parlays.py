"""Leg ladder, market anchoring, parlay probabilities (incl. same-game), suggestions, grading and log merging."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import nhl_parlays as npl
from nhl_model import GameDist

HOT = 0.52
GW = {"margin": [1.6, 1.0, 0.95, 2.3, 1.3], "total": [1.0] * 12}


def _game(gid="1", total=6.5, date="2026-12-03", start="2026-12-04T00:00Z", home="TOR", away="FLA"):
    return {"game_id": gid, "date": date, "start_utc": start, "home": home, "away": away, "total_line": total}


def _legs(game, p_home=0.58, p_over=0.50, model=(3.2, 2.9), w=npl.MODEL_WEIGHT):
    mk = {"p_home": p_home, "total_line": game["total_line"], "p_over": p_over}
    JA, JM = npl.game_dists(model, mk, HOT, GW, w)
    return npl.game_legs(game, JA, JM), JA


def test_market_solve_reproduces_prices():
    lh, la = npl.solve_lams(0.62, 6.5, 0.45, HOT, GW)
    gd = GameDist(lh, la, HOT, GW)
    t = gd.total(6.5)
    assert gd.p_home_win == pytest.approx(0.62, abs=1e-4)
    assert t["over"] / (t["over"] + t["under"]) == pytest.approx(0.45, abs=1e-4)
    # weight 0: legs are the market; weight 1: the model
    legs0, _ = _legs(_game(), 0.62, 0.45, w=0.0)
    ml = legs0[(legs0["market"] == "Moneyline") & (legs0["side"] == "home")]["p"].iloc[0]
    assert ml == pytest.approx(0.62, abs=1e-4)
    legs1, _ = _legs(_game(), 0.62, 0.45, w=1.0)
    m = legs1.iloc[0]
    assert m["p"] == pytest.approx(m["model_p"])


def test_ladder_is_coherent():
    legs, J = _legs(_game())
    assert J.p.sum() == pytest.approx(1.0) and (J.fh != J.fa).all()     # every game has a winner
    ml = legs[legs["market"] == "Moneyline"].set_index("side")["p"]
    assert ml["home"] + ml["away"] == pytest.approx(1.0)
    pl = legs[legs["market"] == "Puck line"]
    for team_side, other in (("home", "away"), ("away", "home")):
        a = pl[pl["side"] == team_side].set_index("line")["p"]
        b = pl[pl["side"] == other].set_index("line")["p"]
        for ln, p in a.items():                     # TOR -1.5 and FLA +1.5 cover everything (no pushes)
            assert p + b[-ln] == pytest.approx(1.0, abs=1e-9)
        assert (a.sort_index().diff().dropna() > 0).all()                # more goals never less likely
    assert (pl["push"] == 0).all()
    # +1.5 is more likely than winning, -1.5 less likely
    home = pl[pl["side"] == "home"].set_index("line")["p"]
    assert home[-1.5] < ml["home"] < home[1.5]
    tot = legs[legs["market"] == "Total"]
    ov, un = tot[tot["side"] == "over"].set_index("line"), tot[tot["side"] == "under"].set_index("line")
    assert (ov["p"].sort_index().diff().dropna() <= 1e-12).all()
    for ln in ov.index:
        assert ov.loc[ln, "p"] + un.loc[ln, "p"] + ov.loc[ln, "push"] == pytest.approx(1.0)
    assert set(tot["line"]) == {5.5, 6.5, 7.5} and (tot["push"] == 0).all()   # posted +- 1, .5 lines only
    # a whole-number POSTED total can push; its alternates stay one goal apart
    w, Jw = _legs(_game(gid="w", total=6.0))
    tw = w[w["market"] == "Total"]
    assert set(tw["line"]) == {5.0, 6.0, 7.0} and (tw["push"] > 0).all()
    o6 = tw[(tw["side"] == "over") & (tw["line"] == 6.0)].iloc[0]
    o7 = tw[(tw["side"] == "over") & (tw["line"] == 7.0)].iloc[0]
    assert o6["p"] == pytest.approx(o7["p"] + o7["push"])      # Over 6 wins exactly when the total is 7+
    w3 = legs[legs["market"] == "3-way"].set_index("side")["p"]
    assert w3.sum() == pytest.approx(1.0) and (legs.loc[legs["market"] == "3-way", "push"] == 0).all()
    assert w3["home"] < ml["home"] and 0.15 < w3["draw"] < 0.35      # regulation ties ~ 20-25 %


def test_same_game_parlay_uses_joint_grid():
    legs, J = _legs(_game())
    g = lambda m, s, ln=None: legs[(legs["market"] == m) & (legs["side"] == s)  # noqa: E731
                                   & ((legs["line"] == ln) if ln is not None else True)].head(1)
    both = pd.concat([g("Puck line", "home", -1.5), g("Puck line", "away", 1.5)])
    assert npl.parlay_prob(both, {"1": J}) == pytest.approx(0.0, abs=1e-12)          # can't both cover
    assert npl.parlay_prob(both) == pytest.approx(both["p"].prod())                  # no grid: independent
    ml, plus = g("Moneyline", "home"), g("Puck line", "home", 1.5)
    assert npl.parlay_prob(pd.concat([ml, plus]), {"1": J}) == pytest.approx(ml["p"].iloc[0])   # win => +1.5
    reg, mlh = g("3-way", "home"), g("Moneyline", "home")
    assert npl.parlay_prob(pd.concat([reg, mlh]), {"1": J}) == pytest.approx(reg["p"].iloc[0])
    draw, und = g("3-way", "draw"), g("Total", "under", 5.5)
    joint = npl.parlay_prob(pd.concat([draw, und]), {"1": J})
    assert 0 < joint < draw["p"].iloc[0] and joint != pytest.approx(draw["p"].iloc[0] * und["p"].iloc[0])
    # a whole-number leg (posted total 6): a push doesn't lose the parlay
    wl, Jw = _legs(_game(gid="w", total=6.0))
    o6 = wl[(wl["market"] == "Total") & (wl["side"] == "over") & (wl["line"] == 6.0)]
    assert npl.parlay_prob(o6, {"w": Jw}) == pytest.approx(o6["p"].iloc[0] + o6["push"].iloc[0])
    # different games multiply
    legs2, J2 = _legs(_game(gid="2"))
    two = pd.concat([ml, legs2[legs2["market"] == "Moneyline"].head(1)])
    assert npl.parlay_prob(two, {"1": J, "2": J2}) == pytest.approx(two["p"].prod())


def test_suggest_one_leg_per_game_under_cap_no_pushes():
    frames = [_legs(_game(gid=str(i), total=5.5 + (i % 2)), p_home=0.5 + 0.05 * i, p_over=0.45 + 0.03 * i)[0]
              for i in range(5)]
    board = pd.concat(frames, ignore_index=True)
    s = npl.suggest(board, max_p=0.78)["2026-12-03"]
    assert set(s) == {2, 3, 4}
    four = s[4]
    assert four["game_id"].is_unique and (four["p"] <= 0.78).all() and (four["push"] == 0).all()
    assert list(s[2]["label"]) == list(four["label"][:2])           # nested: the 2-leg is the top two
    assert (four["p"].diff().dropna() <= 0).all()                   # most likely first
    for gid, b in board.groupby("game_id"):                          # each is its game's most likely leg under the cap
        if gid in set(four["game_id"]):
            ok = b[(b["p"] <= 0.78) & (b["push"] == 0)]
            assert four.loc[four["game_id"] == gid, "p"].iloc[0] == pytest.approx(ok["p"].max())
    small = npl.suggest(board[board["game_id"].isin(["0", "1"])])["2026-12-03"]
    assert set(small) == {2}
    rows = npl.parlay_rows({"2026-12-03": s})
    assert rows.groupby("parlay_id")["p_parlay"].first()["2026-12-03|3"] == pytest.approx(np.prod(s[3]["p"]))


def test_grading_win_or_fail():
    assert npl.grade_leg({"market": "Puck line", "side": "away", "line": 1.5}, 4, 3) == "W"
    assert npl.grade_leg({"market": "Puck line", "side": "home", "line": -1.5}, 4, 3) == "L"
    assert npl.grade_leg({"market": "Total", "side": "under", "line": 6.0}, 4, 2) == "P"
    assert npl.grade_leg({"market": "Total", "side": "over", "line": 5.5}, 4, 2) == "W"
    assert npl.grade_leg({"market": "Moneyline", "side": "away", "line": np.nan}, 3, 4) == "W"
    # 3-way uses the regulation score: 3-3 after regulation, home wins in OT
    assert npl.grade_leg({"market": "3-way", "side": "home", "line": np.nan}, 4, 3, 3, 3) == "L"
    assert npl.grade_leg({"market": "3-way", "side": "draw", "line": np.nan}, 4, 3, 3, 3) == "W"
    assert npl.grade_leg({"market": "Moneyline", "side": "home", "line": np.nan}, 4, 3, 3, 3) == "W"
    assert npl.parlay_status(["W", "pending"]) == "pending"
    assert npl.parlay_status(["L", "pending"]) == "L"              # already lost
    assert npl.parlay_status(["W", "P"]) == "W"                    # push + rest winning = win
    assert npl.parlay_status(["P", "P"]) == "W"                    # all pushes = win
    assert npl.parlay_status(["P", "L"]) == "L"

    frames = [_legs(_game(gid=str(i), start=f"2026-12-04T0{i}:00Z"))[0] for i in range(3)]
    rows = npl.parlay_rows(npl.suggest(pd.concat(frames, ignore_index=True)))
    fin = pd.DataFrame({"home_score": [9, 0], "away_score": [9, 0], "home_reg": [9, 0], "away_reg": [9, 0]},
                       index=[0, 99])                               # int ids, as in the data
    fin.loc[0, ["home_score", "away_score", "home_reg", "away_reg"]] = [5, 1, 5, 1]
    g = npl.grade_parlays(rows, fin)
    assert (g.loc[g["game_id"] == "0", "leg_status"] != "pending").all()
    assert (g.loc[g["game_id"] != "0", "leg_status"] == "pending").all()
    assert set(g["status"]) <= {"pending", "L"}


def test_merge_replaces_until_a_game_starts_then_locks():
    frames = [_legs(_game(gid=str(i), start=f"2026-12-04T0{i}:00Z"))[0] for i in range(3)]
    rows = npl.parlay_rows(npl.suggest(pd.concat(frames, ignore_index=True)))
    new = rows.assign(label=rows["label"] + " (new)")
    before = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)
    assert npl.merge_parlays(rows, new, now=before)["label"].str.endswith("(new)").all()     # not started: replaced
    after = datetime(2026, 12, 4, 0, 30, tzinfo=timezone.utc)                                 # game 0 has started
    merged = npl.merge_parlays(rows, new, now=after)
    assert not merged["label"].str.endswith("(new)").any() and len(merged) == len(rows)       # locked: kept
    assert npl.merge_parlays(None, new) is new
    # a date the new run doesn't cover keeps its pending suggestions
    other = new.assign(date="2026-12-05", parlay_id=new["parlay_id"].str.replace("2026-12-03", "2026-12-05"))
    m2 = npl.merge_parlays(rows, other, now=before)
    assert set(m2["date"]) == {"2026-12-03", "2026-12-05"}
