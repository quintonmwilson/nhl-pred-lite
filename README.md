> **Streamlit app + season-refresh workflow: see [DEPLOY.md](DEPLOY.md).**

# 🏒 NHL Game Predictor

**App tabs:** 🎲 Parlay Picks · 📅 Today's Slate · 🧮 Game Markets · 📈 Track Record · 📊 Model.

## Parlay picks (`nhl_parlays.py`)

The main tab. Built for parlays: every leg's win chance should be trustworthy, and the app suggests the most likely
2-, 3- and 4-leg parlays each day.

- **Leg probabilities are market-anchored.** A hockey line doesn't say what the market expects (totals sit at 5.5/6.5,
  puck lines at ±1.5); the prices do. For each game we find the expected regulation goals whose score grid
  reproduces Hard Rock's no-vig moneyline and no-vig Over at the posted total, then centre the game on
  `MODEL_WEIGHT` (10 %) × model + 90 % × market for the total and the home/away split. The grid is the model's:
  Poisson regulation goals re-weighted to real margin/total frequencies, ties settled by one OT/SO goal.
  Every leg is read off it: moneyline (incl. OT/SO), puck lines ±1.5/±2.5/±3.5, totals in half-goal steps ±1 goal
  around the posted total (Hard Rock's alternate range), and 3-way regulation (home / tie / away).
- **Pushes.** Whole-number totals can push. A leg's win % counts a push as not winning; a parlay only fails on a
  losing leg, so the combined chance is P(no leg loses). Suggested parlays use push-free legs only.
- **Calibration** (238 logged games, Oct 16 – Dec 2 2026, `python backtest_parlays.py`): legs rated 59 / 71 / 80 / 90 %
  won 60 / 71 / 80 / 90 %. Model weight 0–0.3 all scored the same (Brier 0.1673–0.1675); the model alone was worse (0.1682).
- **Suggested parlays:** one leg per game, the most likely leg in each game up to `LEG_MAX_PROB` (80 %), then the most
  likely across the day; the 2/3/4-leg parlays share their top legs. Backtest at 80 %: 2 legs expected 62 % / hit 66 %,
  3 legs 48 % / 60 %, 4 legs 38 % / 42 % (24–35 nights). "Model agrees" filtering is off (`AGREE_TOL = None`).
- **Build your own:** filter the legs board, tick legs, get the combined chance (same-game legs priced together) and
  fair odds; type the book's price to see if it beats fair.
- **Logged and graded** in `model/parlays.csv` (one row per leg, `parlay_id = <date>|<n_legs>`). Replaced every refresh
  until one of their games starts, then locked; graded **win or fail** only (a push with the rest winning is a win).

## Single bets (flag rule v3) and the market gate

Now a collapsed section under Parlay Picks.

- The model's chance is **blended with Hard Rock's no-vig chance** (puck line and total 50/50, moneyline 25/75)
  and a side is flagged when the **blended edge ≥ 4 pts**, Pinnacle leans the same way, and the market gate is open.
  Stars: ★ 4+, ★★ 6+, ★★★ 8+ blended pts. Settings at the bottom of `nhl_model.py`.
- **Market gate:** a market flags only while the model's Brier score at the posted price beats Hard Rock's no-vig
  price over its last 300 games with a line (at least 150, else closed). Brier, not MAE, because a hockey line
  alone doesn't carry the market's expectation. Logged as `market gate: …` on each retrain; `USE_MARKET_GATE = False`
  turns it off. As of Dec 3 2026: moneyline and total paused, puck line on the edge.
- **Why** (Dec 2026 audit): 257 flags went 138-119, −17.8u; the raw edge didn't predict results (ML −0.03, PL +0.07,
  total −0.08 correlation) and the model lost to the book's price on ML and totals. Projected totals were *not*
  biased (−0.05 goals this season), so there's no scoring-level correction.
- `python backtest_logged.py` replays every settled side under the logged rules (reproduces the real record exactly),
  then + blend & thresholds, then + gate.

Tests: `python -m pytest tests`.

---

## Data pipeline (original notes)

Pulls team season stats and full game results — including period-by-period scoring —
from the NHL's official free API (`api-web.nhle.com`) into local Parquet/CSV files.
No database or API key required. Built to run locally in VS Code; the output files
drop straight into Google Colab too if you want to move analysis there later.

## Setup

```bash
pip install pandas pyarrow requests
```

(`pyarrow` is what lets pandas read/write `.parquet` files.)

Files needed in the same folder:
- `nhl_common.py` — shared constants + request helper (imported by the other three)
- `nhl_backfill.py`
- `nhl_update.py`
- `nhl_periods.py`

## 1. Backfill 6 seasons of history

```bash
python nhl_backfill.py
```

Creates a `data/` folder with:
- `team_season_stats.parquet` / `.csv` — one row per team per season (record, points, goals for/against)
- `games.parquet` / `.csv` — every completed game (date, teams, final score, venue)

Takes a few minutes (32 teams × 6 seasons of schedule calls, rate-limited to be
polite to the API).

## 2. Backfill period-by-period scoring (optional, run once)

```bash
python nhl_periods.py
```

Reads the game IDs already in `data/games.parquet` and pulls the boxscore for each
one, extracting goals scored per period per team into `data/game_periods.parquet`.
This is one API call *per game* (thousands of calls across 6 seasons), so:
- It's resume-friendly — it skips games it's already pulled, so you can stop and
  restart anytime.
- Use `--limit 500` to do it in batches if you want to check progress along the way.

## 3. Keep it updated as the season progresses

Run daily once the season starts:

```bash
python nhl_update.py
```

Checks yesterday's games, merges in any that finished, and refreshes the current
season's standings. Safe to run repeatedly — rows are deduped by `game_id`, so
nothing gets duplicated. Re-run `nhl_periods.py` periodically afterward to pick up
period-level data for newly-added games.

**To automate `nhl_update.py`** on Windows, use Task Scheduler; on Mac/Linux, cron:

```
0 9 * * * cd /path/to/project && python nhl_update.py --days-back 2 >> update.log 2>&1
```

`--days-back 2` catches games whose final status posted a bit late, or postponed/
rescheduled games.

## Loading the data for analysis

```python
import pandas as pd

games = pd.read_parquet("data/games.parquet")
team_stats = pd.read_parquet("data/team_season_stats.parquet")
periods = pd.read_parquet("data/game_periods.parquet")
```

## Notes

- No API key required — this is NHL's own public web API, same one their site uses.
- I couldn't execute live test calls against `api-web.nhle.com` from my sandboxed
  environment (its network allowlist doesn't include that domain, and the API also
  blocks generic bot traffic from cloud fetchers). The endpoint paths and field
  names come from the community-maintained reference
  (github.com/Zmalski/NHL-API-Reference) and known response shapes. Run
  `nhl_backfill.py` locally first and skim the CSV output to confirm field names
  line up — the `linescore.byPeriod` structure in `nhl_periods.py` is the most
  likely spot to need a small tweak if the NHL has changed their response shape.
- Team codes list includes both `ARI` and `UTA` since the Coyotes/Utah franchise
  moved in 2024 — whichever didn't exist in a given season just returns no games.

-----usage

In cell 9 ( example prediction )

# use team abbrevaitons
home_team = 'FLA'
away_team = 'VGK'

prediction = predict_game(model, period_shares, home_team, away_team)
for k, v in prediction.items():
  print (f"{k}: {v}")

  #run cell

 #note to find the offical team code use
 print(sorted(games["home_team"].unique())) 