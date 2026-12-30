"""Expanding-window model comparison with strictly chronological folds."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from .model import candidate_pipelines, feature_columns


def _date_blocks(data, min_train, step):
    """Yield expanding training prefixes and test blocks without splitting dates."""
    dates = pd.Index(data["GAME_DATE"].drop_duplicates().sort_values())
    rows_per_date = data.groupby("GAME_DATE", sort=True).size().reindex(dates).to_numpy()
    cumulative = np.cumsum(rows_per_date)
    first_test = int(np.searchsorted(cumulative, min_train, side="left")) + 1
    start = first_test
    while start < len(dates):
        target_rows = cumulative[start - 1] + max(1, step)
        end = min(int(np.searchsorted(cumulative, target_rows, side="left")) + 1, len(dates))
        train_end = dates[start]
        test_end = dates[end] if end < len(dates) else None
        train = data.loc[data["GAME_DATE"] < train_end]
        test_mask = data["GAME_DATE"] >= train_end
        if test_end is not None:
            test_mask &= data["GAME_DATE"] < test_end
        test = data.loc[test_mask]
        if not train.empty and not test.empty:
            yield train, test
        start = end


def walk_forward_backtest(dataset, min_train=500, step=100, market_col=None,
                          min_edge=4.0, decimal_odds=1.91, candidates=None):
    data = dataset.drop_duplicates().copy()
    duplicate_games = data.loc[data.duplicated("GAME_ID", keep=False), "GAME_ID"]
    data = data.loc[~data["GAME_ID"].isin(duplicate_games)]
    data["GAME_DATE"] = pd.to_datetime(data["GAME_DATE"], errors="coerce")
    data = data.dropna(subset=["target_total", "GAME_DATE"])
    data = data.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    cols = feature_columns(data)
    if not cols:
        raise ValueError("No numeric pre-game features are available for backtesting.")

    all_pipelines = candidate_pipelines()
    candidate_names = list(candidates) if candidates is not None else list(all_pipelines)
    unknown = set(candidate_names) - set(all_pipelines)
    if unknown:
        raise ValueError(f"Unknown candidate models: {sorted(unknown)}")
    predictions = {name: [] for name in candidate_names}
    for train, test in _date_blocks(data, min_train, step):
        for name in candidate_names:
            model = clone(all_pipelines[name])
            model.fit(train[cols], train["target_total"].astype(float))
            block_cols = ["GAME_DATE", "GAME_ID", "home_team", "away_team", "target_total"]
            if market_col and market_col in test.columns:
                block_cols.append(market_col)
            block = test[block_cols].copy()
            block["prediction"] = model.predict(test[cols])
            block["model"] = name
            predictions[name].append(block)

    if not any(predictions.values()):
        raise ValueError("Not enough games for chronological walk-forward validation.")
    candidate_metrics = {}
    for name, blocks in predictions.items():
        combined = pd.concat(blocks, ignore_index=True)
        candidate_metrics[name] = {
            "games": len(combined),
            "folds": len(blocks),
            "mae": float(mean_absolute_error(combined.target_total, combined.prediction)),
            "bias": float(np.mean(combined.prediction - combined.target_total)),
        }
    selected_name = min(candidate_metrics, key=lambda name: candidate_metrics[name]["mae"])
    out = pd.concat(predictions[selected_name], ignore_index=True)
    out["sigma"] = float(np.std(out.target_total - out.prediction, ddof=1))
    metrics = {
        "games": len(out),
        "mae": candidate_metrics[selected_name]["mae"],
        "bias": candidate_metrics[selected_name]["bias"],
        "selected_model": selected_name,
        "candidate_models": candidate_metrics,
    }
    if market_col and market_col in out.columns:
        line = pd.to_numeric(out[market_col], errors="coerce")
        edge = out.prediction - line
        out["bet"] = np.where(edge >= min_edge, "OVER", np.where(edge <= -min_edge, "UNDER", "PASS"))
        out["win"] = np.where(
            out.bet == "OVER", out.target_total > line,
            np.where(out.bet == "UNDER", out.target_total < line, False),
        )
        bets = out[(out.bet != "PASS") & line.notna()]
        metrics.update({
            "bets": len(bets),
            "win_rate": float(bets.win.mean()) if len(bets) else None,
            "flat_stake_roi": float(
                (bets.win.astype(float) * (decimal_odds - 1) -
                 (~bets.win).astype(float)).mean()
            ) if len(bets) else None,
        })
    return out, metrics
