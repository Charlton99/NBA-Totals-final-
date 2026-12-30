"""Historical NBA game-log ingestion and upcoming fixtures / market odds."""
import os, time, logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from nba_api.stats.endpoints import leaguegamelog

LOG = logging.getLogger(__name__)
STATUS_COLUMNS = ("GAME_STATUS_TEXT", "GAME_STATUS", "STATUS", "status")


def _is_completed_status(value):
    if pd.isna(value):
        return False
    status = str(value).strip().lower()
    return status == "3" or status == "3.0" or status == "complete" or \
        status == "completed" or status == "closed" or status.startswith("final")


def filter_completed_games(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep only unambiguous, completed two-team games with consistent scores/results."""
    required = ["GAME_ID", "GAME_DATE", "TEAM_ID", "MATCHUP", "PTS", "WL"]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"NBA game log missing completion fields: {missing}")

    data = raw.drop_duplicates().copy()
    duplicated_team_games = set(
        data.loc[data.duplicated(["GAME_ID", "TEAM_ID"], keep=False), "GAME_ID"]
    )
    data["_score"] = pd.to_numeric(data["PTS"], errors="coerce")
    data["_game_date"] = pd.to_datetime(data["GAME_DATE"], errors="coerce")
    data["_result"] = data["WL"].astype("string").str.strip().str.upper()
    status_columns = [column for column in STATUS_COLUMNS if column in data.columns]
    valid_rows = (
        data["GAME_ID"].notna()
        & data["TEAM_ID"].notna()
        & data["_game_date"].notna()
        & data["_score"].gt(0)
        & data["_score"].map(np.isfinite)
        & data["_score"].map(
            lambda score: pd.notna(score) and float(score).is_integer()
        )
        & data["_result"].isin(["W", "L"])
        & data["MATCHUP"].notna()
    )
    for column in status_columns:
        valid_rows &= data[column].map(_is_completed_status)
    data = data.loc[valid_rows]
    same_day_counts = data.groupby(["TEAM_ID", "_game_date"])["GAME_ID"].transform("nunique")
    same_day_game_ids = set(data.loc[same_day_counts > 1, "GAME_ID"])

    keep_ids = []
    for game_id, game in data.groupby("GAME_ID", sort=False):
        if game_id in duplicated_team_games or game_id in same_day_game_ids:
            continue
        if len(game) != 2 or game["TEAM_ID"].nunique() != 2:
            continue
        scores = game["_score"].to_numpy(dtype=float)
        if scores[0] == scores[1]:
            continue
        expected = ["W" if score == scores.max() else "L" for score in scores]
        if game["_result"].tolist() != expected:
            continue
        keep_ids.append(game_id)

    return data.loc[data["GAME_ID"].isin(keep_ids), raw.columns].reset_index(drop=True)

def fetch_season_team_logs(season: str, pause: float = 1.2) -> pd.DataFrame:
    """Fetch one row per team-game from NBA Stats. NBA endpoints may throttle/block cloud IPs."""
    last_error = None
    for attempt in range(4):
        try:
            endpoint = leaguegamelog.LeagueGameLog(
                season=season, season_type_all_star="Regular Season",
                player_or_team_abbreviation="T", timeout=45
            )
            df = endpoint.get_data_frames()[0]
            if df.empty:
                raise RuntimeError(f"No rows returned for {season}")
            time.sleep(pause)
            df["SEASON"] = season
            return df
        except Exception as exc:
            last_error = exc
            LOG.warning("NBA Stats attempt %s failed for %s: %s", attempt + 1, season, exc)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not download {season}: {last_error}")

def update_historical_logs(seasons, cache_path):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        try:
            frames.append(fetch_season_team_logs(season))
            LOG.info("Downloaded %s", season)
        except Exception as exc:
            LOG.error("%s", exc)
    if not frames:
        raise RuntimeError("No historical NBA data downloaded. Try again from a non-blocked network.")
    data = filter_completed_games(pd.concat(frames, ignore_index=True))
    if data.empty:
        raise RuntimeError("Downloaded NBA data contained no valid completed games.")
    data.to_csv(cache_path, index=False)
    return data

def load_logs(cache_path):
    p = Path(cache_path)
    if not p.exists():
        raise FileNotFoundError("Historical data missing. Run: python -m nba_totals.cli refresh")
    return filter_completed_games(pd.read_csv(p))

def fetch_live_odds(api_key=None, regions=None):
    """The Odds API live totals. API key is optional for model-only mode, not odds mode."""
    key = api_key or os.getenv("ODDS_API_KEY")
    if not key:
        return []
    params = {
        "apiKey": key,
        "regions": regions or os.getenv("ODDS_REGIONS", "au"),
        "markets": "totals",
        "oddsFormat": "decimal",
        "dateFormat": "iso",
    }
    response = requests.get(
        "https://api.the-odds-api.com/v4/sports/basketball_nba/odds",
        params=params, timeout=30
    )
    response.raise_for_status()
    return response.json()

def fetch_espn_scoreboard(days=7):
    """Public ESPN scoreboard feed; returns scheduled events. Used when odds are unavailable."""
    events = []
    today = datetime.now(timezone.utc).date()
    for offset in range(days):
        date = today + timedelta(days=offset)
        url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
        r = requests.get(url, params={"dates": date.strftime("%Y%m%d")}, timeout=20)
        r.raise_for_status()
        for event in r.json().get("events", []):
            comp = (event.get("competitions") or [{}])[0]
            competitors = comp.get("competitors", [])
            home = next((x for x in competitors if x.get("homeAway") == "home"), None)
            away = next((x for x in competitors if x.get("homeAway") == "away"), None)
            if home and away:
                events.append({
                    "event_id": event.get("id"),
                    "commence_time": event.get("date"),
                    "home_team": home["team"]["displayName"],
                    "away_team": away["team"]["displayName"],
                    "status": event.get("status", {}).get("type", {}).get("name", "")
                })
    return events
