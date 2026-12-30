import json, os
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from nba_totals.config import *
from nba_totals.data import load_logs, fetch_live_odds, fetch_espn_scoreboard
from nba_totals.features import latest_team_state
from nba_totals.model import META_VERSION, load_model, total_probabilities

load_dotenv()
st.set_page_config(page_title="NBA Totals Lab", layout="wide")
st.title("🏀 NBA Totals Lab")
st.caption("Advanced Over/Under forecasts · rolling team form · model comparison · chronological validation")
if not MODEL_FILE.exists() or not GAME_CACHE.exists():
    st.warning("Model or historical data not found. Run the setup commands in README.md first.")
    st.stop()

raw = load_logs(GAME_CACHE)
meta = json.loads(META_FILE.read_text()) if META_FILE.exists() else {}
artifact = load_model(MODEL_FILE)
if meta.get("model_version") != META_VERSION or artifact.get("model_version") != META_VERSION:
    st.warning(
        "The saved model predates the current completed-game and calibration pipeline. "
        "Run `python -m nba_totals.cli train` before forecasting."
    )
    st.stop()
state = latest_team_state(raw)
st.sidebar.header("Model settings")
min_edge = st.sidebar.slider("Minimum projected edge (points)", 1.0, 10.0, 4.0, .5)
prob_cut = st.sidebar.slider("Minimum probability", .50, .75, .60, .01)
sigma = float(artifact["sigma"])
st.sidebar.metric("Validation residual σ", f"{sigma:.1f} pts")
st.sidebar.metric("Held-out test MAE", f"{meta.get('test_mae', float('nan')):.2f} pts")
st.sidebar.metric("Selected model", meta.get("selected_model", "unknown"))

@st.cache_data(ttl=600, show_spinner=False)
def get_schedule():
    return fetch_espn_scoreboard(7)

@st.cache_data(ttl=300, show_spinner=False)
def get_odds():
    return fetch_live_odds()

def make_features(home, away):
    # Team names are resolved by canonical NBA abbreviations where possible.
    aliases = {
      "Atlanta Hawks":"ATL","Boston Celtics":"BOS","Brooklyn Nets":"BKN","Charlotte Hornets":"CHA",
      "Chicago Bulls":"CHI","Cleveland Cavaliers":"CLE","Dallas Mavericks":"DAL","Denver Nuggets":"DEN",
      "Detroit Pistons":"DET","Golden State Warriors":"GSW","Houston Rockets":"HOU","Indiana Pacers":"IND",
      "Los Angeles Clippers":"LAC","Los Angeles Lakers":"LAL","Memphis Grizzlies":"MEM","Miami Heat":"MIA",
      "Milwaukee Bucks":"MIL","Minnesota Timberwolves":"MIN","New Orleans Pelicans":"NOP","New York Knicks":"NYK",
      "Oklahoma City Thunder":"OKC","Orlando Magic":"ORL","Philadelphia 76ers":"PHI","Phoenix Suns":"PHX",
      "Portland Trail Blazers":"POR","Sacramento Kings":"SAC","San Antonio Spurs":"SAS","Toronto Raptors":"TOR",
      "Utah Jazz":"UTA","Washington Wizards":"WAS"
    }
    h, a = aliases.get(home), aliases.get(away)
    if h not in state.index or a not in state.index: return None
    row = {}
    feat_cols = [c for c in artifact["features"]]
    for c in feat_cols:
        if c.startswith("home_"): row[c] = state.loc[h].get(c[5:], float("nan"))
        elif c.startswith("away_"): row[c] = state.loc[a].get(c[5:], float("nan"))
        elif c.startswith("diff_"):
            base = c[5:]
            hv, av = state.loc[h].get(base, float("nan")), state.loc[a].get(base, float("nan"))
            row[c] = hv-av if pd.notna(hv) and pd.notna(av) else float("nan")
    X = pd.DataFrame([row]).reindex(columns=feat_cols)
    return float(artifact["pipeline"].predict(X)[0] + artifact.get("bias_correction", 0.0))

def extract_market_data(odds):
    markets = {}
    for event in odds:
        key = (event.get("home_team"), event.get("away_team"))
        if not all(key):
            continue
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                if market.get("key") != "totals":
                    continue
                outcomes = {outcome.get("name", "").lower(): outcome for outcome in market.get("outcomes", [])}
                over = outcomes.get("over")
                under = outcomes.get("under")
                if not over or not under:
                    continue
                try:
                    point = (float(over["point"]) + float(under["point"])) / 2
                    over_price = float(over["price"])
                    under_price = float(under["price"])
                except (KeyError, TypeError, ValueError):
                    continue
                entry = markets.setdefault(key, {"lines": [], "over_odds": [], "under_odds": [], "books": set()})
                entry["lines"].append(point)
                entry["over_odds"].append(over_price)
                entry["under_odds"].append(under_price)
                entry["books"].add(book.get("key", book.get("title", "book")))
    return {
        key: {
            "line": sum(values["lines"]) / len(values["lines"]),
            "over_odds": sum(values["over_odds"]) / len(values["over_odds"]),
            "under_odds": sum(values["under_odds"]) / len(values["under_odds"]),
            "books": len(values["books"]),
        }
        for key, values in markets.items()
    }

try:
    schedule = get_schedule()
except Exception as e:
    schedule = []
    st.error(f"Could not retrieve schedule: {e}")
try:
    odds = get_odds()
    market_data = extract_market_data(odds)
except Exception:
    market_data = {}
    st.info("Live sportsbook totals unavailable. Add an Odds API key to .env to enable market edges.")

rows = []
for game in schedule:
    pred = make_features(game["home_team"], game["away_team"])
    if pred is None: continue
    market = market_data.get((game["home_team"], game["away_team"]), {})
    line = market.get("line")
    edge = pred - line if line is not None else None
    if line is not None:
        over_p, under_p = total_probabilities(pred, line, artifact)
        confidence = max(over_p, under_p)
    else:
        over_p = under_p = confidence = None
    rec = "LINE NEEDED"
    if line is not None:
        if edge >= min_edge and over_p >= prob_cut: rec = "OVER"
        elif edge <= -min_edge and under_p >= prob_cut: rec = "UNDER"
        else: rec = "NO BET"
    rows.append({"Tipoff (UTC)":game["commence_time"],"Away":game["away_team"],"Home":game["home_team"],
                 "Model total":round(pred,1),"Market total":line,"Edge":round(edge,1) if edge is not None else None,
                 "Over odds":round(market["over_odds"], 2) if line is not None else None,
                 "Under odds":round(market["under_odds"], 2) if line is not None else None,
                 "Books":market.get("books"),"Confidence %":round(confidence*100,1) if confidence is not None else None,
                 "Over %":round(over_p*100,1) if over_p is not None else None,
                 "Under %":round(under_p*100,1) if under_p is not None else None,"Signal":rec})
df = pd.DataFrame(rows)
if df.empty:
    st.info("No upcoming games could be matched to available team histories.")
else:
    c1,c2,c3 = st.columns(3)
    c1.metric("Games analysed", len(df))
    c2.metric("Over signals", int((df.Signal=="OVER").sum()))
    c3.metric("Under signals", int((df.Signal=="UNDER").sum()))
    st.subheader("Upcoming game projections")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download predictions CSV", df.to_csv(index=False), "nba_totals_predictions.csv")
st.divider()
st.subheader("Model validation")
if meta:
    m1,m2,m3 = st.columns(3)
    m1.metric("Held-out MAE", f"{meta.get('test_mae',0):.2f} points")
    m2.metric("Held-out RMSE", f"{meta.get('test_rmse',0):.2f} points")
    m3.metric("Test games", f"{meta.get('test_games',0):,}")
    st.caption(f"Test period: {meta.get('test_period_start')} to {meta.get('test_period_end')}. Historical test accuracy is not a guarantee of future betting performance.")
