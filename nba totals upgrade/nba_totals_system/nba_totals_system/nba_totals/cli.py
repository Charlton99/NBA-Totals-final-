import argparse, json, logging
from pathlib import Path
import pandas as pd
from .config import *
from .data import update_historical_logs, load_logs, fetch_live_odds
from .features import build_features, make_matchup_rows
from .model import train_model
from .backtest import walk_forward_backtest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

def main():
    p = argparse.ArgumentParser("NBA totals model")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("refresh"); r.add_argument("--seasons", nargs="*", default=DEFAULT_SEASONS)
    sub.add_parser("train")
    b = sub.add_parser("backtest"); b.add_argument("--min-train", type=int, default=500)
    args = p.parse_args()
    if args.command == "refresh":
        update_historical_logs(args.seasons, GAME_CACHE)
    elif args.command == "train":
        raw = load_logs(GAME_CACHE)
        features = make_matchup_rows(build_features(raw))
        features.to_csv(FEATURE_CACHE, index=False)
        metrics = train_model(features, MODEL_FILE, META_FILE)
        print(json.dumps(metrics, indent=2))
    elif args.command == "backtest":
        data = pd.read_csv(FEATURE_CACHE, parse_dates=["GAME_DATE"])
        preds, metrics = walk_forward_backtest(data, min_train=args.min_train)
        preds.to_csv(DATA_DIR / "walk_forward_predictions.csv", index=False)
        print(json.dumps(metrics, indent=2))
if __name__ == "__main__":
    main()
