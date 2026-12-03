"""
nhl_parlays.py
---------------
Leg probabilities and parlay suggestions. Shared by refresh.py (log + grade), the app (Parlay Picks tab) and
backtest_parlays.py. Hockey version of the NBA app's nba_parlays.py.

Leg probabilities are MARKET-ANCHORED. A hockey line doesn't say what the market expects (the total sits at 5.5
or 6.5 and the puck line at +-1.5 whatever the matchup); the prices do. So for each game we first find the
expected regulation goals (home, away) whose score grid reproduces Hard Rock's no-vig moneyline and its no-vig
Over at the posted total. That's the market's game. The game's distribution is then centred on
    MODEL_WEIGHT x model + (1 - MODEL_WEIGHT) x market
for both the total (sum of expected goals) and the margin (log ratio of home to away expected goals), with the
model's own score grid: Poisson regulation goals re-weighted by |margin| and total (fitted to real games, so
regulation ties and empty-net margins come out right) and a tie settled by one OT/SO goal. Every leg - moneyline,
puck lines, totals, 3-way regulation - is read off that one distribution.

Pushes: alternate totals at whole numbers (5, 6, 7) can land exactly. A leg's P(win) counts a push as not
winning. A parlay is graded WIN unless a leg LOSES (a pushed leg drops out), so a parlay's chance to hit is
P(no leg loses), evaluated jointly on each game's grid.

Suggested parlays: one leg per game (different games are close to independent), the most likely leg in each
game at most LEG_MAX_PROB likely, half-goal lines only (no push ambiguity), then the most likely of those
across the slate: a 2-, 3- and 4-leg parlay sharing their top legs. Small slates get fewer.
Letting "model agrees" filter or rank legs made NBA legs win less often than stated, so it's off (AGREE_TOL).
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from nhl_model import GameDist, devig

MODEL_WEIGHT = 0.10          # share of the game's expected goals (total and home/away split) from the model
LEG_MIN_PROB = 0.60          # legs board default filter
LEG_MAX_PROB = 0.80          # suggested parlays: legs at most this likely (~-400 fair)
AGREE_TOL = None             # e.g. 0.05: suggested legs only where the model alone is at most 5 pts less sure
PUCK_LINES = (1.5, 2.5, 3.5)
TOTAL_ALT = 1                # alternate totals: posted total +- 1 goal, .5 lines only (Hard Rock's range: a 6.5
                             # posted total has 5.5 and 7.5, no 8.5 and no whole-number lines)
PARLAY_SIZES = (2, 3, 4)
MARKETS = ["Moneyline", "Puck line", "Total", "3-way"]


# ------------------------------------------------------------------ the game's joint distribution
class Joint:
    """Every outcome of one game: regulation score (rh, ra), final score (fh, fa) and its probability."""

    def __init__(self, gd):
        P, hot = gd.P, gd.ot
        h, a = np.indices(P.shape)
        h, a, p = h.ravel(), a.ravel(), P.ravel()
        tie = h == a
        self.rh = np.concatenate([h[~tie], h[tie], h[tie]])
        self.ra = np.concatenate([a[~tie], a[tie], a[tie]])
        self.fh = np.concatenate([h[~tie], h[tie] + 1, h[tie]])
        self.fa = np.concatenate([a[~tie], a[tie], a[tie] + 1])
        self.p = np.concatenate([p[~tie], p[tie] * hot, p[tie] * (1 - hot)])
        self.gd = gd
        self.p_home_win = gd.p_home_win
        self.exp_total = gd.exp_home + gd.exp_away
        self.exp_margin = gd.exp_home - gd.exp_away


def leg_value(leg, fh, fa, rh=None, ra=None):
    """> 0 win, 0 push, < 0 loss. Works on scalars or arrays. Spread/puck-line line = that team's line."""
    m, s = leg["market"], leg["side"]
    if m == "Moneyline":
        return (fh - fa) if s == "home" else (fa - fh)
    if m == "Puck line":
        return (fh - fa + leg["line"]) if s == "home" else (fa - fh + leg["line"])
    if m == "Total":
        return (fh + fa - leg["line"]) if s == "over" else (leg["line"] - fh - fa)
    if m == "3-way":   # regulation result; a regulation tie LOSES a home/away leg (no push in 3-way)
        d = (rh - ra) if s == "home" else (ra - rh)
        won = (rh == ra) if s == "draw" else (d > 0)
        return np.where(won, 1, -1) if np.ndim(won) else (1 if won else -1)
    raise ValueError(f"unknown market {m}")


def leg_masks(leg, J):
    v = leg_value(leg, J.fh, J.fa, J.rh, J.ra)
    return v > 1e-9, np.abs(v) <= 1e-9


def _split(S, r):
    return S / (1 + np.exp(-r)), S / (1 + np.exp(r))


def solve_lams(p_home_win, total_line, p_over, home_ot_win, grid_w, start=(6.0, 0.0)):
    """Expected regulation goals (home, away) whose grid gives P(home wins incl OT/SO) = p_home_win and
    P(over total_line | no push) = p_over. Least squares on (log total, log ratio)."""
    def res(x):
        lh, la = _split(np.exp(x[0]), x[1])
        gd = GameDist(lh, la, home_ot_win, grid_w)
        t = gd.total(total_line)
        settled = t["over"] + t["under"]
        return [gd.p_home_win - p_home_win, (t["over"] / settled if settled > 0 else 0.5) - p_over]
    x = least_squares(res, [np.log(start[0]), start[1]], bounds=([np.log(2.0), -2.5], [np.log(12.0), 2.5]),
                      xtol=1e-10, ftol=1e-10).x
    return _split(np.exp(x[0]), x[1])


def lams_from_expected(exp_home, exp_away, home_ot_win, grid_w):
    """Invert GameDist: regulation rates whose final-score means are (exp_home, exp_away). For old log rows."""
    def res(x):
        gd = GameDist(np.exp(x[0]), np.exp(x[1]), home_ot_win, grid_w)
        return [gd.exp_home - exp_home, gd.exp_away - exp_away]
    x = least_squares(res, [np.log(max(exp_home, .5)), np.log(max(exp_away, .5))], xtol=1e-10, ftol=1e-10).x
    return float(np.exp(x[0])), float(np.exp(x[1]))


def blend_lams(model, market, weight=MODEL_WEIGHT):
    """weight x model + (1 - weight) x market, on the total and on the home/away log ratio."""
    (mh, ma), (kh, ka) = model, market
    S = weight * (mh + ma) + (1 - weight) * (kh + ka)
    r = weight * np.log(mh / ma) + (1 - weight) * np.log(kh / ka)
    return _split(S, r)


def market_from_book(book):
    """No-vig targets from one book's prices: {p_home, total_line, p_over} or None if ML or total is missing."""
    ml, tt = (book or {}).get("h2h") or {}, (book or {}).get("totals") or {}
    if not all(k in ml for k in ("home", "away")) or not all(k in tt for k in ("over", "under", "point")):
        return None
    try:
        p_home = float(devig([ml["home"], ml["away"]])[0][0])
        p_over = float(devig([tt["over"], tt["under"]])[0][0])
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not (np.isfinite(p_home) and np.isfinite(p_over)):
        return None
    return {"p_home": p_home, "total_line": float(tt["point"]), "p_over": p_over}


def game_dists(model_lams, market, home_ot_win, grid_w, weight=MODEL_WEIGHT):
    """(anchored Joint, model Joint) for one game."""
    mk = solve_lams(market["p_home"], market["total_line"], market["p_over"], home_ot_win, grid_w)
    a = blend_lams(model_lams, mk, weight)
    return Joint(GameDist(*a, home_ot_win, grid_w)), Joint(GameDist(*model_lams, home_ot_win, grid_w))


# ------------------------------------------------------------------ legs
def _p(leg, J):
    w, push = leg_masks(leg, J)
    return float(J.p[w].sum()), float(J.p[push].sum())


def game_legs(game, JA, JM, puck_lines=PUCK_LINES, total_alt=TOTAL_ALT):
    """Every leg for one game. game: dict with game_id, date, start_utc, home, away, total_line."""
    home, away = game["home"], game["away"]
    base = {k: game.get(k) for k in ("game_id", "date", "start_utc", "home", "away")}
    base["game_id"] = str(base["game_id"])
    base["matchup"] = f"{away} @ {home}"
    rows = []

    def add(market, side, team, line, label, alt):
        leg = {"market": market, "side": side, "line": line}
        p, push = _p(leg, JA)
        rows.append({**base, "market": market, "side": side, "team": team, "line": line, "label": label,
                     "p": p, "push": push, "model_p": _p(leg, JM)[0], "alt": alt})

    for side, team in (("home", home), ("away", away)):
        add("Moneyline", side, team, np.nan, f"{team} ML", False)
    for pl in puck_lines:
        for side, team in (("home", home), ("away", away)):
            for ln in (-pl, pl):
                add("Puck line", side, team, ln, f"{team} {ln:+g}", pl != 1.5)
    tl = float(game["total_line"])
    lines = sorted({tl} | {tl + k for k in range(-total_alt, total_alt + 1)})   # posted line may be whole
    for ln in (x for x in lines if x > 0):
        for side in ("over", "under"):
            add("Total", side, None, ln, f"{side.title()} {ln:g} ({away}/{home})", ln != tl)
    add("3-way", "home", home, np.nan, f"{home} in regulation", False)
    add("3-way", "away", away, np.nan, f"{away} in regulation", False)
    add("3-way", "draw", None, np.nan, f"Tied after regulation ({away}/{home})", False)
    return pd.DataFrame(rows)


def started(start_utc, now=None):
    if start_utc is None or (isinstance(start_utc, float) and np.isnan(start_utc)) or start_utc == "":
        return False
    now = now or datetime.now(timezone.utc)
    t = pd.to_datetime(start_utc, utc=True, errors="coerce")
    return bool(pd.notna(t) and t <= now)


def slate_board(pred, now=None, weight=MODEL_WEIGHT, primary=None):
    """(legs board, {game_id: anchored Joint}) for every slate game with a Hard Rock moneyline and total that
    hasn't started. Uses each team's usual goalie mix, like the prediction log."""
    primary = primary or pred.odds.get("primary", "hardrockbet_fl")
    now = now or datetime.now(timezone.utc)
    frames, joints = [], {}
    for g in pred.slate:
        book = pred.game_odds(g["game_id"]).get(primary) or {}
        mk = market_from_book(book)
        start = book.get("commence_time") or g.get("start_utc")
        if mk is None or started(start, now):
            continue
        hb, ab = bool(g.get("home_b2b")), bool(g.get("away_b2b"))
        try:
            lh, la, _ = pred.lambdas(g["home"], g["away"], pred.goalie_spec(g["home"], None, b2b=hb),
                                     pred.goalie_spec(g["away"], None, b2b=ab), hb, ab)
        except ValueError:
            continue
        JA, JM = game_dists((lh, la), mk, pred.home_ot_win, pred.grid_w, weight)
        game = {"game_id": str(g["game_id"]), "date": g["date"], "start_utc": start, "home": g["home"],
                "away": g["away"], "total_line": mk["total_line"]}
        frames.append(game_legs(game, JA, JM))
        joints[str(g["game_id"])] = JA
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), joints


# ------------------------------------------------------------------ parlays
def suggestable(board):
    """Legs a suggested parlay may use: no push possible (half-goal lines; moneyline; 3-way)."""
    return board[board["push"] <= 1e-12]


def best_legs(board, max_p=LEG_MAX_PROB, agree_tol=AGREE_TOL):
    """The suggested leg in each game, most likely first."""
    if board.empty:
        return board
    c = suggestable(board)
    c = c[c["p"] <= max_p]
    if agree_tol is not None:
        c = c[c["model_p"] >= c["p"] - agree_tol]
    return c.sort_values(["p", "model_p"], ascending=False).drop_duplicates("game_id").reset_index(drop=True)


def suggest(board, sizes=PARLAY_SIZES, max_p=LEG_MAX_PROB, agree_tol=AGREE_TOL):
    """{date: {n_legs: DataFrame of legs}}: the most likely legs across that date's games."""
    out = {}
    if board.empty:
        return out
    for date, b in board.groupby("date"):
        best = best_legs(b, max_p, agree_tol)
        out[date] = {k: best.head(k) for k in sizes if len(best) >= k}
    return out


def parlay_prob(legs, joints=None):
    """Chance no leg loses (how a parlay is graded). Legs in the same game are evaluated jointly on that game's
    grid (joints: {game_id: Joint}); without a grid a game's legs are treated as independent."""
    p = 1.0
    for gid, gl in legs.groupby(legs["game_id"].astype(str)):
        J = (joints or {}).get(str(gid))
        nolose = gl["p"].values + (gl["push"].values if "push" in gl else 0.0)
        if J is None or len(gl) == 1:
            p *= float(np.prod(nolose))
            continue
        mask = np.ones(len(J.p), bool)
        for _, l in gl.iterrows():
            w, push = leg_masks(l, J)
            mask &= (w | push)
        p *= float(J.p[mask].sum())
    return p


def american(p):
    if p is None or not np.isfinite(p) or not (0.0005 < p < 0.9995):
        return None
    return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p


def american_to_decimal(us):
    try:
        us = float(us)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(us) or abs(us) < 100:
        return np.nan
    return 1 + (us / 100 if us > 0 else 100 / -us)


# ------------------------------------------------------------------ logging + grading
LOG_COLS = ["parlay_id", "date", "n_legs", "leg_no", "game_id", "start_utc", "matchup", "market", "side", "team",
            "line", "label", "p", "push", "model_p", "p_parlay", "fair_parlay_dec", "leg_status", "status", "logged_at"]


def parlay_rows(sugg, logged_at=None):
    """Rows for model/parlays.csv: one row per leg; parlay_id = '<date>|<n_legs>'."""
    logged_at = logged_at or datetime.now().isoformat(timespec="seconds")
    rows = []
    for date, by_size in sugg.items():
        for k, legs in by_size.items():
            pp = parlay_prob(legs)          # one leg per game -> product of P(win)
            for i, (_, l) in enumerate(legs.iterrows(), 1):
                rows.append({"parlay_id": f"{date}|{k}", "date": date, "n_legs": k, "leg_no": i,
                             "game_id": str(l["game_id"]), "start_utc": l["start_utc"], "matchup": l["matchup"],
                             "market": l["market"], "side": l["side"], "team": l["team"], "line": l["line"],
                             "label": l["label"], "p": float(l["p"]), "push": float(l.get("push", 0.0)),
                             "model_p": float(l["model_p"]), "p_parlay": pp,
                             "fair_parlay_dec": 1 / pp if pp > 0 else np.nan,
                             "leg_status": "pending", "status": "pending", "logged_at": logged_at})
    return pd.DataFrame(rows, columns=LOG_COLS)


def grade_leg(leg, home_score, away_score, home_reg=None, away_reg=None):
    v = leg_value(leg, float(home_score), float(away_score),
                  None if home_reg is None else float(home_reg), None if away_reg is None else float(away_reg))
    return "P" if abs(v) <= 1e-9 else ("W" if v > 0 else "L")


def parlay_status(leg_statuses):
    """W or L only: any losing leg loses it (even before the rest are played); otherwise pending until every
    leg is settled, then W. A pushed leg doesn't fail the parlay (W + P = W, all pushes = W)."""
    s = list(leg_statuses)
    if "L" in s:
        return "L"
    return "pending" if "pending" in s else "W"


def grade_parlays(parlays, finished):
    """Fill leg_status and status. finished: DataFrame indexed by game_id (str or int) with home_score,
    away_score and (for 3-way legs) home_reg, away_reg."""
    if parlays is None or parlays.empty:
        return parlays
    p = parlays.copy()
    f = finished.copy()
    f.index = f.index.astype(str)
    p["game_id"] = p["game_id"].astype(str)
    for i, l in p[p["leg_status"] == "pending"].iterrows():
        if l["game_id"] in f.index:
            r = f.loc[l["game_id"]]
            p.loc[i, "leg_status"] = grade_leg(l, r["home_score"], r["away_score"], r.get("home_reg"), r.get("away_reg"))
    p["status"] = p.groupby("parlay_id")["leg_status"].transform(parlay_status)
    return p


def merge_parlays(old, new, now=None):
    """Replace pending suggestions while none of their games has started; keep anything locked or graded."""
    if old is None or old.empty:
        return new
    if new is None or new.empty:
        return old
    old = old.assign(game_id=old["game_id"].astype(str))
    locked = {pid for pid, x in old.groupby("parlay_id")
              if (x["status"] != "pending").any() or (x["leg_status"] != "pending").any()
              or any(started(s, now) for s in x["start_utc"])}
    keep = old[old["parlay_id"].isin(locked)]
    # also keep pending ones for dates the new run no longer suggests (e.g. tomorrow fell off the slate)
    stale = old[~old["parlay_id"].isin(locked) & ~old["date"].isin(new["date"])]
    new = new[~new["parlay_id"].isin(keep["parlay_id"])]
    out = pd.concat([keep, stale, new], ignore_index=True)
    return out.sort_values(["date", "n_legs", "leg_no"]).reset_index(drop=True)
