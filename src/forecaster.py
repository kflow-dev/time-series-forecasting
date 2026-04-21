from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.neighbors import LocalOutlierFactor


@dataclass(frozen=True)
class ForecastResult:
    horizon: str
    model_name: str
    mae: float
    mape: float
    train_seconds: float
    inference_seconds: float


def generate_hierarchical_sales_data(
    start: str = "2024-01-01",
    periods: int = 24 * 400,
    freq: str = "h",
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    timestamps = pd.date_range(start=start, periods=periods, freq=freq)
    t = np.arange(periods)
    hours = timestamps.hour.to_numpy()
    weekdays = timestamps.dayofweek.to_numpy()
    months = timestamps.month.to_numpy()

    hierarchy = {
        "EMEA": ["DE", "UK"],
        "AP": ["AU", "JP"],
        "US": ["US", "MX"],
    }
    product_groups = {
        "BEVERAGES": ["BEV_001", "BEV_002"],
        "SNACKS": ["SNK_001", "SNK_002"],
    }

    region_factor = {"EMEA": 1.05, "AP": 0.95, "US": 1.10}
    country_factor = {"DE": 1.02, "UK": 1.08, "AU": 0.92, "JP": 0.98, "US": 1.12, "MX": 0.90}
    group_factor = {"BEVERAGES": 1.15, "SNACKS": 0.90}
    base_price = {"BEV_001": 4.5, "BEV_002": 6.2, "SNK_001": 3.3, "SNK_002": 5.1}

    frames: list[pd.DataFrame] = []
    for geo_region, countries in hierarchy.items():
        for country in countries:
            for shop_idx in range(1, 3):
                shop_number = f"{country}_SHOP_{shop_idx:02d}"
                shop_factor = 0.92 + 0.08 * shop_idx
                for product_group, skus in product_groups.items():
                    for sku_idx, sku_number in enumerate(skus, start=1):
                        sku_factor = 0.94 + 0.09 * sku_idx
                        level = (
                            26
                            * region_factor[geo_region]
                            * country_factor[country]
                            * shop_factor
                            * group_factor[product_group]
                            * sku_factor
                        )
                        daily_cycle = 1.0 + 0.28 * np.sin(2 * np.pi * hours / 24 + sku_idx / 5)
                        weekly_cycle = 1.0 + 0.18 * np.cos(2 * np.pi * weekdays / 7 + shop_idx / 7)
                        annual_cycle = 1.0 + 0.10 * np.sin(2 * np.pi * months / 12 + sku_idx / 3)
                        trend = 1.0 + 0.00025 * t
                        promo_probability = np.clip(
                            0.05 + 0.02 * (weekdays >= 4) + 0.01 * (hours >= 17),
                            0.0,
                            0.30,
                        )
                        discounted = (rng.random(periods) < promo_probability).astype(int)
                        discount_pct = discounted * (0.04 + 0.22 * rng.beta(2, 8, size=periods))
                        demand_signal = level * daily_cycle * weekly_cycle * annual_cycle * trend
                        uplift = 1.0 + discounted * (0.15 + 0.10 * rng.random(periods))
                        quantity = rng.poisson(np.clip(demand_signal * uplift, 1.0, None)).astype(float)

                        spike_count = max(4, periods // 500)
                        spike_idx = rng.choice(periods, size=spike_count, replace=False)
                        quantity[spike_idx] *= rng.uniform(1.8, 3.2, size=spike_count)

                        unit_price = base_price[sku_number] * (1.0 + 0.015 * rng.normal(size=periods))
                        gross_amount = quantity * unit_price
                        discount_amount = gross_amount * discount_pct
                        amount = np.maximum(gross_amount - discount_amount, 0.0)

                        frames.append(
                            pd.DataFrame(
                                {
                                    "timestamp": timestamps,
                                    "geo_region": geo_region,
                                    "country": country,
                                    "shop_number": shop_number,
                                    "product_group": product_group,
                                    "sku_number": sku_number,
                                    "quantity": quantity.round(2),
                                    "amount": amount.round(2),
                                    "discounted": discounted.astype(int),
                                    "discount_amount": discount_amount.round(2),
                                }
                            )
                        )

    data = pd.concat(frames, ignore_index=True)
    data["net_unit_price"] = np.where(data["quantity"] > 0, data["amount"] / data["quantity"], 0.0)
    data["discount_rate"] = np.where(
        (data["amount"] + data["discount_amount"]) > 0,
        data["discount_amount"] / (data["amount"] + data["discount_amount"]),
        0.0,
    )
    return data


def aggregate_sales(
    data: pd.DataFrame,
    freq: str,
    group_cols: tuple[str, ...] = ("geo_region", "country", "shop_number", "product_group", "sku_number"),
) -> pd.DataFrame:
    aggregated = (
        data.groupby([*group_cols, pd.Grouper(key="timestamp", freq=freq)], observed=True)
        .agg(
            quantity=("quantity", "sum"),
            amount=("amount", "sum"),
            discounted=("discounted", "sum"),
            discount_amount=("discount_amount", "sum"),
        )
        .reset_index()
        .sort_values([*group_cols, "timestamp"])
    )
    aggregated["net_unit_price"] = np.where(
        aggregated["quantity"] > 0,
        aggregated["amount"] / aggregated["quantity"],
        0.0,
    )
    aggregated["discount_rate"] = np.where(
        (aggregated["amount"] + aggregated["discount_amount"]) > 0,
        aggregated["discount_amount"] / (aggregated["amount"] + aggregated["discount_amount"]),
        0.0,
    )
    return aggregated


def add_time_features(frame: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    enriched = frame.copy()
    ts = pd.to_datetime(enriched[timestamp_col])
    enriched["hour"] = ts.dt.hour
    enriched["day_of_week"] = ts.dt.dayofweek
    enriched["day_of_month"] = ts.dt.day
    enriched["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    enriched["month"] = ts.dt.month
    enriched["quarter"] = ts.dt.quarter
    enriched["year"] = ts.dt.year
    enriched["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)
    enriched["hour_sin"] = np.sin(2 * np.pi * enriched["hour"] / 24)
    enriched["hour_cos"] = np.cos(2 * np.pi * enriched["hour"] / 24)
    enriched["dow_sin"] = np.sin(2 * np.pi * enriched["day_of_week"] / 7)
    enriched["dow_cos"] = np.cos(2 * np.pi * enriched["day_of_week"] / 7)
    enriched["month_sin"] = np.sin(2 * np.pi * enriched["month"] / 12)
    enriched["month_cos"] = np.cos(2 * np.pi * enriched["month"] / 12)
    return enriched


def detect_outliers(
    frame: pd.DataFrame,
    target_col: str = "quantity",
    timestamp_col: str = "timestamp",
    contamination: float = 0.02,
) -> pd.DataFrame:
    detected = add_time_features(frame, timestamp_col=timestamp_col)
    feature_cols = [
        target_col,
        "discounted",
        "discount_amount",
        "discount_rate",
        "hour",
        "day_of_week",
        "day_of_month",
        "week_of_year",
        "month",
        "quarter",
        "is_weekend",
    ]
    X = detected[feature_cols].fillna(0.0)

    iso = IsolationForest(contamination=contamination, random_state=42)
    lof = LocalOutlierFactor(contamination=contamination)

    median = detected[target_col].median()
    mad = np.median(np.abs(detected[target_col] - median)) or 1.0
    robust_z = 0.6745 * (detected[target_col] - median) / mad

    detected["isolation_forest_flag"] = iso.fit_predict(X) == -1
    detected["lof_flag"] = lof.fit_predict(X) == -1
    detected["robust_z_flag"] = np.abs(robust_z) > 3.5
    detected["outlier_votes"] = (
        detected[["isolation_forest_flag", "lof_flag", "robust_z_flag"]].sum(axis=1)
    )
    detected["is_outlier"] = detected["outlier_votes"] >= 2
    return detected


def clean_outliers(
    frame: pd.DataFrame,
    target_col: str = "quantity",
    clean_col: str = "quantity_clean",
) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned.loc[cleaned["is_outlier"], target_col] = np.nan
    cleaned[clean_col] = cleaned[target_col].interpolate(method="linear").bfill().ffill()
    return cleaned


def make_supervised_frame(
    frame: pd.DataFrame,
    target_col: str = "quantity_clean",
    dynamic_cols: tuple[str, ...] = ("amount", "discounted", "discount_amount", "discount_rate", "net_unit_price"),
    max_lag: int = 24,
    rolling_windows: tuple[int, ...] = (24, 24 * 7),
) -> pd.DataFrame:
    indexed = frame.sort_values("timestamp").set_index("timestamp").copy()
    y = indexed[target_col].astype(float)
    feature_blocks = [pd.DataFrame({"y": y}, index=indexed.index)]

    lag_block = {f"lag_{lag}": y.shift(lag) for lag in range(1, max_lag + 1)}
    feature_blocks.append(pd.DataFrame(lag_block, index=indexed.index))

    shifted = y.shift(1)
    rolling_block: dict[str, pd.Series] = {}
    for window in rolling_windows:
        rolling = shifted.rolling(window)
        rolling_block[f"rolling_mean_{window}"] = rolling.mean()
        rolling_block[f"rolling_std_{window}"] = rolling.std()
        rolling_block[f"rolling_min_{window}"] = rolling.min()
        rolling_block[f"rolling_max_{window}"] = rolling.max()
    feature_blocks.append(pd.DataFrame(rolling_block, index=indexed.index))

    dynamic_block: dict[str, pd.Series] = {}
    for col in dynamic_cols:
        if col in indexed.columns:
            dynamic_block[f"{col}_lag_1"] = indexed[col].shift(1)
            dynamic_block[f"{col}_lag_2"] = indexed[col].shift(2)
            dynamic_block[f"{col}_lag_7"] = indexed[col].shift(min(7, max_lag))
    if dynamic_block:
        feature_blocks.append(pd.DataFrame(dynamic_block, index=indexed.index))

    calendar = add_time_features(indexed.reset_index())[[
        "timestamp",
        "hour",
        "day_of_week",
        "day_of_month",
        "week_of_year",
        "month",
        "quarter",
        "year",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ]].set_index("timestamp")
    feature_blocks.append(calendar)
    supervised = pd.concat(feature_blocks, axis=1)
    return supervised.dropna()


def train_valid_split(frame: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = frame.iloc[:-horizon].copy()
    valid = frame.iloc[-horizon:].copy()
    return train, valid


def default_models(random_state: int = 42) -> dict[str, object]:
    return {
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=8,
            max_iter=250,
            random_state=random_state,
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        ),
        "ExtraTreesRegressor": ExtraTreesRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        ),
    }


def _fit_and_score(
    horizon_label: str,
    model_name: str,
    model: object,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[ForecastResult, pd.DataFrame]:
    estimator = clone(model)
    start_fit = perf_counter()
    estimator.fit(X_train, y_train)
    train_seconds = perf_counter() - start_fit

    start_pred = perf_counter()
    pred = estimator.predict(X_valid)
    inference_seconds = perf_counter() - start_pred

    metrics = ForecastResult(
        horizon=horizon_label,
        model_name=model_name,
        mae=float(mean_absolute_error(y_valid, pred)),
        mape=float(mean_absolute_percentage_error(y_valid, pred)),
        train_seconds=float(train_seconds),
        inference_seconds=float(inference_seconds),
    )
    predictions = pd.DataFrame({"actual": y_valid.to_numpy(), "prediction": pred}, index=y_valid.index)
    return metrics, predictions


def evaluate_models_parallel(
    supervised: pd.DataFrame,
    horizon: int,
    horizon_label: str,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    train, valid = train_valid_split(supervised, horizon=horizon)
    X_train, y_train = train.drop(columns="y"), train["y"]
    X_valid, y_valid = valid.drop(columns="y"), valid["y"]

    metrics_rows: list[ForecastResult] = []
    predictions: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(
                _fit_and_score,
                horizon_label,
                model_name,
                model,
                X_train,
                y_train,
                X_valid,
                y_valid,
            )
            for model_name, model in default_models(random_state=random_state).items()
        ]
        for future in futures:
            metric, pred = future.result()
            metrics_rows.append(metric)
            predictions[metric.model_name] = pred

    metrics = pd.DataFrame(metrics_rows).sort_values(["mae", "mape"]).reset_index(drop=True)
    return metrics, predictions


def build_leaderboard(metrics: pd.DataFrame) -> pd.DataFrame:
    leaderboard = metrics.copy()
    leaderboard["latency_rank"] = leaderboard["inference_seconds"].rank(method="dense", ascending=True)
    leaderboard["mae_rank"] = leaderboard["mae"].rank(method="dense", ascending=True)
    leaderboard["mape_rank"] = leaderboard["mape"].rank(method="dense", ascending=True)
    leaderboard = leaderboard.sort_values(
        ["inference_seconds", "mae", "mape", "train_seconds", "model_name"]
    ).reset_index(drop=True)
    leaderboard["leaderboard_rank"] = np.arange(1, len(leaderboard) + 1)
    return leaderboard[
        [
            "leaderboard_rank",
            "horizon",
            "model_name",
            "inference_seconds",
            "mae",
            "mape",
            "train_seconds",
            "latency_rank",
            "mae_rank",
            "mape_rank",
        ]
    ]


def explain_leaderboard_selection(leaderboard: pd.DataFrame) -> str:
    winner = leaderboard.iloc[0]
    return (
        f"Leaderboard winner: {winner['model_name']} on {winner['horizon']}. "
        f"Selection is latency-first, so the lowest inference time ranks first. "
        f"Ties are broken by lower MAE, then lower MAPE, then lower training time. "
        f"Winner metrics: inference_seconds={winner['inference_seconds']:.6f}, "
        f"mae={winner['mae']:.3f}, mape={winner['mape']:.4f}, "
        f"train_seconds={winner['train_seconds']:.3f}."
    )


def log_benchmarks_to_mlflow(
    benchmark_results: pd.DataFrame,
    experiment_name: str,
    run_name: str,
    tracking_uri: str | None = None,
    artifact_dir: str | Path = "experiments/latest/mlflow_artifacts",
    leaderboard: pd.DataFrame | None = None,
) -> str:
    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    leaderboard_frame = leaderboard if leaderboard is not None else build_leaderboard(benchmark_results)
    benchmark_csv = artifact_path / "forecast_benchmark_results.csv"
    leaderboard_csv = artifact_path / "forecast_leaderboard.csv"
    benchmark_results.to_csv(benchmark_csv, index=False)
    leaderboard_frame.to_csv(leaderboard_csv, index=False)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("leaderboard_selection_policy", "lowest inference_seconds, then MAE, then MAPE, then train_seconds")
        mlflow.log_param("model_count", int(benchmark_results["model_name"].nunique()))
        mlflow.log_param("horizon_count", int(benchmark_results["horizon"].nunique()))

        for _, row in benchmark_results.iterrows():
            prefix = f"{row['horizon']}.{row['model_name']}"
            mlflow.log_metric(f"{prefix}.mae", float(row["mae"]))
            mlflow.log_metric(f"{prefix}.mape", float(row["mape"]))
            mlflow.log_metric(f"{prefix}.train_seconds", float(row["train_seconds"]))
            mlflow.log_metric(f"{prefix}.inference_seconds", float(row["inference_seconds"]))

        winner = leaderboard_frame.iloc[0]
        mlflow.log_param("leaderboard_winner_model", winner["model_name"])
        mlflow.log_param("leaderboard_winner_horizon", winner["horizon"])
        mlflow.log_metric("leaderboard_winner_inference_seconds", float(winner["inference_seconds"]))
        mlflow.log_metric("leaderboard_winner_mae", float(winner["mae"]))
        mlflow.log_metric("leaderboard_winner_mape", float(winner["mape"]))
        mlflow.log_artifact(str(benchmark_csv))
        mlflow.log_artifact(str(leaderboard_csv))

        return mlflow.get_artifact_uri()


def aggregate_for_horizon(data: pd.DataFrame, freq: str) -> pd.DataFrame:
    return aggregate_sales(data, freq=freq)


def extract_focus_series(
    data: pd.DataFrame,
    geo_region: str,
    country: str,
    shop_number: str,
    product_group: str,
    sku_number: str,
) -> pd.DataFrame:
    mask = (
        (data["geo_region"] == geo_region)
        & (data["country"] == country)
        & (data["shop_number"] == shop_number)
        & (data["product_group"] == product_group)
        & (data["sku_number"] == sku_number)
    )
    return data.loc[mask].sort_values("timestamp").reset_index(drop=True)


def optional_library_status() -> pd.DataFrame:
    import importlib.util

    libraries = {
        "statsmodels": "ARIMA/SARIMA, ARIMAX, STL decomposition, Granger causality",
        "prophet": "Prophet forecasting",
        "torch": "LSTM forecasting",
        "gluonts": "DeepAR / GluonTS forecasting",
        "pykrige": "Kriging spatial interpolation",
    }
    rows = []
    for library, use_case in libraries.items():
        rows.append(
            {
                "library": library,
                "available": importlib.util.find_spec(library) is not None,
                "use_case": use_case,
            }
        )
    return pd.DataFrame(rows)
