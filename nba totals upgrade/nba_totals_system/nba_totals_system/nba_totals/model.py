"""Chronological model selection, residual calibration and prediction."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

META_VERSION = 2


def feature_columns(df):
    excluded = {"GAME_ID", "GAME_DATE", "home_team", "away_team", "target_total"}
    return [
        column for column in df.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(df[column])
    ]


def candidate_pipelines():
    """Return comparable tree-based regressors with identical preprocessing."""
    estimators = {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=4.0, random_state=42
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=180, max_features=0.8, min_samples_leaf=5,
            random_state=42, n_jobs=4
        ),
        "xgboost": XGBRegressor(
            n_estimators=400, max_depth=3, learning_rate=0.025,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=8,
            min_child_weight=8, objective="reg:squarederror",
            random_state=42, n_jobs=4
        ),
    }
    return {
        name: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ])
        for name, estimator in estimators.items()
    }


def chronological_partitions(data, train_fraction=0.70, validation_fraction=0.15):
    """Split on calendar-day boundaries so one date never spans multiple partitions."""
    day_counts = data.groupby("GAME_DATE", sort=True).size()
    days = day_counts.index
    if len(days) < 3:
        raise ValueError("Need at least three distinct game dates for chronological splits.")
    cumulative = day_counts.cumsum().to_numpy()
    first = int(np.searchsorted(cumulative, len(data) * train_fraction, side="left")) + 1
    second = int(np.searchsorted(
        cumulative, len(data) * (train_fraction + validation_fraction), side="left"
    )) + 1
    first = min(max(first, 1), len(days) - 2)
    second = min(max(second, first + 1), len(days) - 1)
    train_end, validation_end = days[first], days[second]
    train = data.loc[data["GAME_DATE"] < train_end]
    validation = data.loc[
        (data["GAME_DATE"] >= train_end) & (data["GAME_DATE"] < validation_end)
    ]
    test = data.loc[data["GAME_DATE"] >= validation_end]
    return train, validation, test


def train_model(dataset: pd.DataFrame, model_path, meta_path):
    data = dataset.drop_duplicates().copy()
    duplicate_games = data.loc[data.duplicated("GAME_ID", keep=False), "GAME_ID"]
    data = data.loc[~data["GAME_ID"].isin(duplicate_games)]
    data["GAME_DATE"] = pd.to_datetime(data["GAME_DATE"], errors="coerce")
    data = data.dropna(subset=["target_total", "GAME_DATE"])
    data = data.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    cols = feature_columns(data)
    n = len(data)
    if n < 300:
        raise ValueError(f"Need at least 300 usable completed games; found {n}.")
    if not cols:
        raise ValueError("No numeric pre-game features are available for training.")

    # The final 15% remains untouched; dates are kept intact at each boundary.
    train, validation, test = chronological_partitions(data)

    from .backtest import walk_forward_backtest

    _, comparison = walk_forward_backtest(
        train,
        min_train=max(80, int(len(train) * 0.45)),
        step=max(50, int(len(train) * 0.15)),
    )
    candidate_metrics = comparison["candidate_models"]
    selected_name = min(candidate_metrics, key=lambda name: candidate_metrics[name]["mae"])
    pipeline = candidate_pipelines()[selected_name]
    Xtr, ytr = train[cols], train["target_total"].astype(float)
    Xv, yv = validation[cols], validation["target_total"].astype(float)
    Xt, yt = test[cols], test["target_total"].astype(float)
    pipeline.fit(Xtr, ytr)

    # Estimate and remove systematic validation-window bias; calibrate uncertainty
    # from those same chronological residuals, never from the held-out test window.
    raw_val_pred = pipeline.predict(Xv)
    bias_correction = float(np.mean(yv.to_numpy() - raw_val_pred))
    val_pred = raw_val_pred + bias_correction
    residuals = (yv.to_numpy() - val_pred).astype(float)
    sigma = max(float(np.std(residuals, ddof=1)), 1.0)
    test_pred = pipeline.predict(Xt) + bias_correction
    metrics = {
        "n_games": n,
        "train_games": len(train),
        "validation_games": len(validation),
        "test_games": len(test),
        "selected_model": selected_name,
        "candidate_walk_forward": candidate_metrics,
        "validation_mae": float(mean_absolute_error(yv, val_pred)),
        "test_mae": float(mean_absolute_error(yt, test_pred)),
        "test_rmse": float(mean_squared_error(yt, test_pred) ** 0.5),
        "test_bias": float(np.mean(test_pred - yt.to_numpy())),
        "sigma": sigma,
        "bias_correction": bias_correction,
        "test_period_start": str(test.iloc[0]["GAME_DATE"]),
        "test_period_end": str(data.iloc[-1]["GAME_DATE"]),
        "features": cols,
        "model_version": META_VERSION,
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(meta_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "features": cols,
        "sigma": sigma,
        "bias_correction": bias_correction,
        "calibration_residuals": residuals.tolist(),
        "selected_model": selected_name,
        "model_version": META_VERSION,
    }, model_path)
    Path(meta_path).write_text(json.dumps(metrics, indent=2))
    return metrics


def load_model(model_path):
    return joblib.load(model_path)


def total_probabilities(projected_total, market_line, artifact):
    """Estimate Over/Under probabilities from chronological validation residuals."""
    residuals = np.asarray(artifact.get("calibration_residuals", []), dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    threshold = float(market_line) - float(projected_total)
    if len(residuals) >= 30:
        over_probability = float(np.mean(residuals > threshold))
        pushes = float(np.mean(np.isclose(residuals, threshold, atol=0.05)))
        over_probability += 0.5 * pushes
    else:
        from scipy.stats import norm
        sigma = max(float(artifact.get("sigma", 10.0)), 1.0)
        over_probability = float(norm.cdf((projected_total - market_line) / sigma))
    over_probability = float(np.clip(over_probability, 0.0, 1.0))
    return over_probability, 1.0 - over_probability


def predict_from_feature_rows(rows, artifact, market_line=None, min_edge=4.0,
                              min_probability=0.60):
    cols = artifact["features"]
    X = rows.reindex(columns=cols)
    pred = artifact["pipeline"].predict(X) + float(artifact.get("bias_correction", 0.0))
    result = rows[["home_team", "away_team"]].copy()
    result["projected_total"] = pred
    result["market_total"] = market_line if market_line is not None else np.nan
    if market_line is None:
        result["edge"] = np.nan
        result["over_probability"] = np.nan
        result["under_probability"] = np.nan
        result["confidence"] = np.nan
        result["recommendation"] = "LINE NEEDED"
        return result
    result["edge"] = pred - market_line
    probabilities = [total_probabilities(value, market_line, artifact) for value in pred]
    result["over_probability"] = [pair[0] for pair in probabilities]
    result["under_probability"] = [pair[1] for pair in probabilities]
    result["confidence"] = result[["over_probability", "under_probability"]].max(axis=1)
    result["recommendation"] = np.where(
        (result["edge"] >= min_edge) & (result["over_probability"] >= min_probability),
        "OVER",
        np.where(
            (result["edge"] <= -min_edge) & (result["under_probability"] >= min_probability),
            "UNDER",
            "NO BET",
        ),
    )
    return result
