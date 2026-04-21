from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.neighbors import LocalOutlierFactor


@dataclass(frozen=True)
class ForecastResult:
    model_name: str
    mae: float
    rmse: float
    mape: float


def generate_synthetic_demand(
    periods: int = 540,
    freq: str = "D",
    start: str = "2023-01-01",
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    index = pd.date_range(start=start, periods=periods, freq=freq)
    t = np.arange(periods)
    trend = 120 + 0.15 * t
    weekly = 18 * np.sin(2 * np.pi * t / 7)
    monthly = 10 * np.sin(2 * np.pi * t / 30.5)
    noise = rng.normal(0, 4, periods)
    demand = trend + weekly + monthly + noise

    spike_idx = rng.choice(periods, size=max(6, periods // 45), replace=False)
    demand[spike_idx] += rng.normal(40, 10, size=len(spike_idx))

    return pd.DataFrame({"ds": index, "y": np.maximum(demand, 0.0)})


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["day_of_week"] = enriched["ds"].dt.dayofweek
    enriched["day_of_month"] = enriched["ds"].dt.day
    enriched["week_of_year"] = enriched["ds"].dt.isocalendar().week.astype(int)
    enriched["month"] = enriched["ds"].dt.month
    enriched["is_weekend"] = enriched["day_of_week"].isin([5, 6]).astype(int)
    return enriched


def detect_outliers(frame: pd.DataFrame, contamination: float = 0.03) -> pd.DataFrame:
    detected = add_time_features(frame)
    feature_cols = ["y", "day_of_week", "day_of_month", "week_of_year", "month", "is_weekend"]
    X = detected[feature_cols]

    iso = IsolationForest(contamination=contamination, random_state=42)
    lof = LocalOutlierFactor(contamination=contamination)

    median = detected["y"].median()
    mad = np.median(np.abs(detected["y"] - median)) or 1.0
    robust_z = 0.6745 * (detected["y"] - median) / mad

    detected["isolation_forest_flag"] = iso.fit_predict(X) == -1
    detected["lof_flag"] = lof.fit_predict(X) == -1
    detected["robust_z_flag"] = np.abs(robust_z) > 3.5
    detected["outlier_votes"] = (
        detected[["isolation_forest_flag", "lof_flag", "robust_z_flag"]].sum(axis=1)
    )
    detected["is_outlier"] = detected["outlier_votes"] >= 2
    return detected


def clean_outliers(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned.loc[cleaned["is_outlier"], "y"] = np.nan
    cleaned["y_clean"] = cleaned["y"].interpolate(method="linear").bfill().ffill()
    return cleaned


def make_supervised_frame(
    series: pd.Series,
    max_lag: int = 28,
    rolling_windows: tuple[int, ...] = (7, 14, 28),
) -> pd.DataFrame:
    frame = pd.DataFrame({"y": series})
    for lag in range(1, max_lag + 1):
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    for window in rolling_windows:
        shifted = frame["y"].shift(1)
        frame[f"rolling_mean_{window}"] = shifted.rolling(window).mean()
        frame[f"rolling_std_{window}"] = shifted.rolling(window).std()
    frame["day_of_week"] = frame.index.dayofweek
    frame["day_of_month"] = frame.index.day
    frame["month"] = frame.index.month
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype(int)
    return frame.dropna()


def train_valid_split(frame: pd.DataFrame, horizon: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = frame.iloc[:-horizon].copy()
    valid = frame.iloc[-horizon:].copy()
    return train, valid


def default_models(random_state: int = 42) -> dict[str, object]:
    return {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_depth=6,
            max_iter=400,
            random_state=random_state,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        ),
    }


def _fit_and_score(
    model_name: str,
    model: object,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> ForecastResult:
    estimator = clone(model)
    estimator.fit(X_train, y_train)
    pred = estimator.predict(X_valid)
    return ForecastResult(
        model_name=model_name,
        mae=float(mean_absolute_error(y_valid, pred)),
        rmse=float(root_mean_squared_error(y_valid, pred)),
        mape=float(mean_absolute_percentage_error(y_valid, pred)),
    )


def evaluate_models_parallel(
    supervised: pd.DataFrame,
    horizon: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    train, valid = train_valid_split(supervised, horizon=horizon)
    X_train, y_train = train.drop(columns="y"), train["y"]
    X_valid, y_valid = valid.drop(columns="y"), valid["y"]
    models = default_models(random_state=random_state)

    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = [
            executor.submit(_fit_and_score, name, model, X_train, y_train, X_valid, y_valid)
            for name, model in models.items()
        ]
        results = [future.result() for future in futures]

    return pd.DataFrame(results).sort_values(["rmse", "mae"]).reset_index(drop=True)


def recursive_forecast(
    series: pd.Series,
    model_name: str,
    horizon: int = 30,
    random_state: int = 42,
    max_lag: int = 28,
) -> pd.DataFrame:
    supervised = make_supervised_frame(series, max_lag=max_lag)
    X_train = supervised.drop(columns="y")
    y_train = supervised["y"]
    model = clone(default_models(random_state=random_state)[model_name])
    model.fit(X_train, y_train)

    history = series.copy()
    future_index = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    forecasts: list[float] = []

    for current_date in future_index:
        if forecasts:
            extended = pd.concat([history, pd.Series(forecasts, index=future_index[: len(forecasts)])]).sort_index()
        else:
            extended = history
        values = extended.astype(float)
        row: dict[str, float | int] = {}
        for lag in range(1, max_lag + 1):
            row[f"lag_{lag}"] = float(values.iloc[-lag])
        for window in (7, 14, 28):
            trailing = values.iloc[-window:]
            row[f"rolling_mean_{window}"] = float(trailing.mean())
            row[f"rolling_std_{window}"] = float(trailing.std())
        row["day_of_week"] = int(current_date.dayofweek)
        row["day_of_month"] = int(current_date.day)
        row["month"] = int(current_date.month)
        row["is_weekend"] = int(current_date.dayofweek in (5, 6))
        feature_row = pd.DataFrame([row], index=[current_date])
        next_value = float(model.predict(feature_row)[0])
        forecasts.append(next_value)

    return pd.DataFrame({"ds": future_index, "forecast": forecasts})
