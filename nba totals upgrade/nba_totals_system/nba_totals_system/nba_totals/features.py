"""Leakage-safe rolling team features, constructed strictly before each game."""
import numpy as np
import pandas as pd
from .data import filter_completed_games

REQUIRED = ["GAME_ID","GAME_DATE","TEAM_ID","TEAM_ABBREVIATION","MATCHUP","PTS",
            "FGA","FTA","OREB","TOV","FG_PCT","FG3_PCT","FT_PCT","AST","REB"]

def _possessions(row):
    # Standard box-score possession estimate; used as a pace proxy, not official tracking pace.
    return row["FGA"] + 0.44 * row["FTA"] - row["OREB"] + row["TOV"]

def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"NBA game log missing columns: {missing}")
    df = filter_completed_games(raw)
    if df.empty:
        raise ValueError("No valid completed games found in NBA game log.")
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    numeric = ["PTS","FGA","FTA","OREB","TOV","FG_PCT","FG3_PCT","FT_PCT","AST","REB"]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["poss"] = df.apply(_possessions, axis=1).clip(lower=50)
    df["off_eff"] = 100 * df["PTS"] / df["poss"]
    df["team_total_allowed"] = np.nan

    # NBA team game logs provide opponent points in PLUS_MINUS: PTS - opponent PTS.
    if "PLUS_MINUS" in df.columns:
        df["opp_pts"] = df["PTS"] - pd.to_numeric(df["PLUS_MINUS"], errors="coerce")
    else:
        # Pair team rows by game id to recover opponent points.
        pts_map = df.groupby("GAME_ID")["PTS"].sum()
        df["opp_pts"] = df.apply(lambda r: pts_map.get(r["GAME_ID"], np.nan) - r["PTS"], axis=1)
    df["def_eff"] = 100 * df["opp_pts"] / df["poss"]

    df["is_home"] = df["MATCHUP"].astype(str).str.contains(r"\bvs\.?\b", case=False).astype(int)
    df["team_key"] = df["TEAM_ABBREVIATION"].astype(str)
    df = df.sort_values(["TEAM_ID","GAME_DATE","GAME_ID"]).reset_index(drop=True)

    stat_cols = ["PTS","opp_pts","poss","off_eff","def_eff","FG_PCT","FG3_PCT","FT_PCT","TOV","OREB","AST","REB"]
    grouped = df.groupby("TEAM_ID", group_keys=False)
    for col in stat_cols:
        for window in (5, 10):
            df[f"{col}_last{window}"] = grouped[col].transform(
                lambda s: s.shift(1).rolling(window, min_periods=3).mean()
            )
        df[f"{col}_season"] = grouped[col].transform(
            lambda s: s.shift(1).expanding(min_periods=3).mean()
        )
    df["rest_days"] = grouped["GAME_DATE"].diff().dt.days.clip(upper=7).fillna(3)
    df["games_last_7d"] = grouped["GAME_DATE"].transform(
        lambda s: pd.Series(1.0, index=s.index).set_axis(pd.DatetimeIndex(s))
        .rolling("7D", closed="left").sum().set_axis(s.index).fillna(0)
    )
    return df

def make_matchup_rows(team_features: pd.DataFrame) -> pd.DataFrame:
    """Pair each game's home/away team rows into a single supervised row."""
    feature_cols = [c for c in team_features.columns if
                    any(c.startswith(x) for x in ("PTS_","opp_pts_","poss_","off_eff_","def_eff_",
                                                   "FG_PCT_","FG3_PCT_","FT_PCT_","TOV_","OREB_","AST_","REB_"))
                    or c in ("rest_days","games_last_7d")]
    rows = []
    for game_id, g in team_features.groupby("GAME_ID", sort=False):
        if len(g) != 2:
            continue
        home = g[g["is_home"] == 1]
        away = g[g["is_home"] == 0]
        if home.empty or away.empty:
            continue
        h, a = home.iloc[0], away.iloc[0]
        if h[feature_cols].isna().mean() > .25 or a[feature_cols].isna().mean() > .25:
            continue
        row = {"GAME_ID": game_id, "GAME_DATE": h["GAME_DATE"],
               "home_team": h["TEAM_ABBREVIATION"], "away_team": a["TEAM_ABBREVIATION"],
               "target_total": float(h["PTS"] + a["PTS"])}
        for c in feature_cols:
            row[f"home_{c}"] = h[c]
            row[f"away_{c}"] = a[c]
            row[f"diff_{c}"] = h[c] - a[c] if pd.notna(h[c]) and pd.notna(a[c]) else np.nan
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["GAME_ID", "GAME_DATE", "home_team", "away_team", "target_total"])
    out = pd.DataFrame(rows).sort_values(["GAME_DATE", "GAME_ID"])
    return out.replace([np.inf, -np.inf], np.nan)

def latest_team_state(raw: pd.DataFrame) -> pd.DataFrame:
    """Latest available rolling features per team for upcoming predictions."""
    f = build_features(raw)
    return f.sort_values("GAME_DATE").groupby("TEAM_ABBREVIATION").tail(1).set_index("TEAM_ABBREVIATION")
