from __future__ import annotations

import importlib.util

import pandas as pd

from src.forecaster import build_leaderboard, evaluate_models_parallel, make_supervised_frame


def run_benchmark(
    frame: pd.DataFrame,
    horizon: int,
    horizon_label: str,
    max_lag: int,
    rolling_windows: tuple[int, ...],
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], str]:
    supervised = make_supervised_frame(
        frame,
        target_col="quantity_clean",
        max_lag=max_lag,
        rolling_windows=rolling_windows,
    )
    metrics, predictions = evaluate_models_parallel(
        supervised,
        horizon=horizon,
        horizon_label=horizon_label,
        random_state=random_state,
    )
    best_model = build_leaderboard(metrics).iloc[0]["model_name"]
    return metrics, predictions, best_model


def run_statsmodels_suite(
    daily_series: pd.Series,
    daily_exog: pd.DataFrame,
) -> dict[str, str | bool]:
    if importlib.util.find_spec("statsmodels") is None:
        return {
            "algorithm": "ARIMA/SARIMA, ARIMAX, STL decomposition, Granger causality",
            "available": False,
            "status": "skipped",
            "details": "statsmodels is not installed.",
        }

    from statsmodels.tsa.forecasting.stl import STLForecast
    from statsmodels.tsa.stattools import grangercausalitytests
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    arima_model = SARIMAX(daily_series.iloc[:-30], order=(2, 1, 2), seasonal_order=(1, 0, 1, 7))
    arima_result = arima_model.fit(disp=False)
    arimax_model = SARIMAX(
        daily_series.iloc[:-30],
        exog=daily_exog.iloc[:-30],
        order=(2, 1, 2),
        seasonal_order=(1, 0, 1, 7),
    )
    arimax_result = arimax_model.fit(disp=False)
    stl_result = STLForecast(daily_series, SARIMAX, model_kwargs={"order": (1, 1, 1)}).fit()
    grangercausalitytests(
        pd.concat([daily_series, daily_exog["discount_amount"]], axis=1).dropna(),
        maxlag=3,
        verbose=False,
    )

    return {
        "algorithm": "ARIMA/SARIMA, ARIMAX, STL decomposition, Granger causality",
        "available": True,
        "status": "executed",
        "details": (
            f"ARIMA AIC={arima_result.aic:.3f}; "
            f"ARIMAX AIC={arimax_result.aic:.3f}; "
            f"STL fitted={stl_result is not None}"
        ),
    }


def run_prophet_suite(daily_frame: pd.DataFrame) -> dict[str, str | bool]:
    if importlib.util.find_spec("prophet") is None:
        return {
            "algorithm": "Prophet",
            "available": False,
            "status": "skipped",
            "details": "prophet is not installed.",
        }

    from prophet import Prophet

    prophet_frame = daily_frame[["timestamp", "quantity_clean", "discount_amount"]].rename(
        columns={"timestamp": "ds", "quantity_clean": "y"}
    )
    prophet_model = Prophet()
    prophet_model.add_regressor("discount_amount")
    prophet_model.fit(prophet_frame.iloc[:-30])
    return {
        "algorithm": "Prophet",
        "available": True,
        "status": "executed",
        "details": "Prophet fitted with discount_amount as an external regressor.",
    }


def describe_optional_algorithm(name: str, library: str, details: str) -> dict[str, str | bool]:
    available = importlib.util.find_spec(library) is not None
    return {
        "algorithm": name,
        "available": available,
        "status": "integration-ready" if available else "skipped",
        "details": details if available else f"{library} is not installed.",
    }


def run_optional_algorithm_suite(
    daily_series: pd.Series,
    daily_exog: pd.DataFrame,
    daily_frame: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        run_statsmodels_suite(daily_series, daily_exog),
        run_prophet_suite(daily_frame),
        describe_optional_algorithm(
            "LSTM forecasting",
            "torch",
            "torch is available; implement sequence windows over the hourly SKU series.",
        ),
        describe_optional_algorithm(
            "GluonTS",
            "gluonts",
            "gluonts is available; integrate DeepAR or Transformer-based probabilistic forecasting.",
        ),
        describe_optional_algorithm(
            "Kriging (spatial statistics)",
            "pykrige",
            "pykrige is available; interpolate spatial effects across shop or regional coordinates.",
        ),
    ]
    return pd.DataFrame(rows)
