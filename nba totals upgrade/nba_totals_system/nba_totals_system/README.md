# NBA Totals Lab — Advanced Over/Under Model

An end-to-end Python implementation for NBA game-total forecasting. It downloads
team game logs, validates completed games before building pre-game rolling features,
compares regression candidates with chronological walk-forward validation, estimates
probabilities from a separate residual-calibration window, and provides a Streamlit
dashboard.

## What it does

- Historical team-game data via `nba_api` / NBA Stats.
- Rolling last-5, last-10 and season-to-date scoring, opponent scoring, estimated possessions, offensive/defensive efficiency, shooting, turnovers and rebounding.
- Home/away splits, rest days and games played in the previous week.
- HistGradientBoosting, Random Forest and XGBoost candidates compared on expanding
  chronological validation folds.
- A separate chronological calibration window and untouched latest test window.
- Empirical validation-residual Over/Under probabilities with model bias correction.
- 4-point default minimum model-vs-market edge, plus 60% probability filter.
- Live fixtures from ESPN's public scoreboard feed.
- Optional live Australian sportsbook totals via The Odds API (`regions=au`).
- Walk-forward backtesting and downloadable predictions.

## Requirements

Python 3.11+ is recommended. NBA Stats is an unofficially accessed public endpoint
through `nba_api`; it can throttle or block some networks/IPs. The Odds API is a
separate service and requires an API key for live odds. The app still forecasts totals
without a key, but marks market comparisons as `LINE NEEDED`.

## Install

From the repository root, create and activate a virtual environment, then install the
root requirements:

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd nba_totals_system\nba_totals_system
```

On macOS/Linux, activate `.venv` with `source .venv/bin/activate` and use
`cd nba_totals_system/nba_totals_system`. Configure `ODDS_API_KEY` and
`ODDS_REGIONS=au` only if you want live odds. Keep existing `.env` files local and
never commit or replace them.
The Odds API provides current NBA totals in Australia and supports historical featured-market odds on paid plans. See https://the-odds-api.com/sports-odds-data/nba-odds and https://the-odds-api.com/liveapi/guides/v4/.

## First run

```bash
py -m nba_totals.cli refresh

py -m nba_totals.cli train

py -m nba_totals.cli backtest

streamlit run app.py
```

Default history is configured in `nba_totals/config.py`. Change seasons:
```bash
py -m nba_totals.cli refresh --seasons 2020-21 2021-22 2022-23 2023-24 2024-25 2025-26
```

## Model design

Target: combined final points by both teams.

Only complete two-team games are used: scores must be positive and valid, W/L
outcomes must agree with the scores, both team rows must exist, and an explicit
status field (when supplied) must indicate final/completed. NBA Stats'
team-game-log endpoint has no status field, so a valid W/L result is its completion
signal. Duplicate or conflicting team rows invalidate that game. Completed games
with ambiguous home/away labels still inform team history, but are skipped when
forming a supervised matchup row.

Features are shifted by one completed game before rolling calculations. Every
training, calibration, test and walk-forward boundary keeps calendar dates intact.
Each game row uses the home and away teams' pre-game rolling features and differences.
The target game's box score is used only as the label, never as a predictor.

Estimated possessions per team-game:
`FGA + 0.44 * FTA - OREB + TOV`

Estimated offensive efficiency:
`100 * points / estimated possessions`

Estimated defensive efficiency:
`100 * opponent points / estimated possessions`

The pace proxy is derived from box-score possessions, not official tracking pace. The first release does not automatically ingest player injury reports or confirmed starting lineups; those require a separately validated provider and should not be fabricated. The model therefore does not claim to price injury news.

## Model selection, probability and signal logic

HistGradientBoosting, Random Forest and XGBoost are compared using expanding
walk-forward validation on earlier training dates. The best average-MAE candidate is
selected. A later chronological window supplies bias correction and empirical
prediction residuals; the final date range remains untouched for test metrics.

For a projected total and market line, the Over probability is estimated from the
fraction of prior calibration residuals that would put the final total above that
line. Under probability is its complement. The dashboard also displays averaged
bookmaker decimal odds, projected totals, market edges, bookmaker count and the
stronger-side model probability as a confidence estimate when the odds feed provides
them.

A signal is shown only when:
- projected edge is at least +4 points and Over probability is at least 60%, or
- projected edge is at most -4 points and Under probability is at least 60%.

These are configurable research thresholds, not evidence of profitability.
Calibration is limited by the available game history and should be monitored by
season and market-line range.

## Backtesting caveat

`py -m nba_totals.cli backtest` compares candidate models with expanding-window
out-of-sample predictions and reports MAE/bias. It does not claim betting ROI unless
historical closing totals are joined to the exact game and prediction timestamp. For
a genuine betting backtest, use historical odds snapshots from The Odds API (paid
historical endpoint) or another licensed odds archive. Do not compare predictions to
today's line for old games.

## Data quality and limitations

- NBA Stats endpoints are not an official supported public API and may change or block requests. Retry later if the download fails.
- ESPN's scoreboard feed is used for upcoming fixtures. Team-name mapping is explicit; unmapped names are skipped rather than guessed.
- The Odds API is optional and may not return every Australian bookmaker or every event.
- No automated injury adjustment in this release. Add injury/lineup feeds only with a reliable provider and record the information timestamp.
- Overtime is included in the final score target, as it is in standard full-game totals.
- Pushes on integer totals are not wins; a production odds backtest should treat pushes as stake returns.
- Empirical residual calibration can drift. Check probability quality by season, team,
  and market-line range as new data becomes available.

## Automated tests

From this directory, run `python -m unittest discover -s tests`. The tests cover unfinished games,
missing scores, duplicate rows/games, pre-game feature leakage and chronological
walk-forward date boundaries.

## Responsible use

This is a statistical research tool, not a guarantee or a betting recommendation. Backtest with realistic odds, vig, pushes, limits and data availability before risking money. Never treat model confidence as certainty.
