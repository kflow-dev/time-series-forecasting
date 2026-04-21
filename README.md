# Parallel Time Series Forecasting

This repository contains a runnable notebook-driven workflow for parallel and hierarchical time series forecasting on synthetic retail sales data.

The main notebook is:

- `notebooks/s01_demand_forecasting_pipeline.ipynb`
- `notebooks/s05_advanced_forecasting_algorithms.ipynb`

It generates a large hierarchical sales dataset, detects outliers, builds dynamic forecasting features, benchmarks multiple forecasting models in parallel, and visualizes results across multiple forecast horizons.

## What It Does

The notebook builds a synthetic historical retail sales dataset with:

- `geo_region`: `EMEA`, `AP`, `US`
- `country`
- `shop_number`
- `product_group`
- `sku_number`
- `quantity`
- `amount`
- `discounted`
- `discount_amount`

The synthetic history is generated at hourly granularity and then aggregated to:

- hour
- day
- week
- month
- quarter
- year

The workflow covers:

- hierarchical time series generation with 10,000+ rows
- parallel model training and evaluation
- MLflow tracking for benchmark metrics and leaderboard artifacts
- outlier detection at SKU and product-group level
- dynamic feature extraction from lags, rolling windows, discount signals, pricing signals, and calendar seasonality
- forecast evaluation on multiple horizons
- visualization of raw series, cleaned series, outliers, and forecast-vs-actual results

## Implemented Models

The runnable forecasting benchmark currently uses these models in parallel:

- `HistGradientBoostingRegressor`
- `RandomForestRegressor`
- `ExtraTreesRegressor`

The runnable outlier detection workflow currently uses:

- `IsolationForest`
- `LocalOutlierFactor`
- robust z-score voting

The notebook also includes guarded example sections showing where these methods fit if their libraries are installed:

- `ARIMA`
- `SARIMA`
- `ARIMAX`
- `STL` decomposition
- `Prophet`
- `LSTM`
- `GluonTS`
- `Kriging`
- `Granger causality`

Those sections do not break the notebook when the optional libraries are missing.

## Forecast Horizons

The notebook benchmarks forecasting performance for:

- next `24` hours at hourly granularity
- next `7` days at daily granularity
- next `30` days at daily granularity

The reported metrics are:

- `MAE`
- `MAPE`
- training time
- inference time

Leaderboard selection is latency-first:

- lowest `inference_seconds`
- tie-breaker: lowest `MAE`
- next tie-breaker: lowest `MAPE`
- final tie-breaker: lowest training time

## Project Structure

Key files:

- `notebooks/s01_demand_forecasting_pipeline.ipynb`: main end-to-end notebook
- `notebooks/s05_advanced_forecasting_algorithms.ipynb`: split-out advanced algorithm gallery for guarded optional methods
- `src/forecaster.py`: synthetic data generation, aggregation, outlier detection, feature engineering, and parallel model evaluation helpers
- `src/forecasting_algorithms.py`: benchmark orchestration and optional algorithm integrations
- `mlflow.db`: local MLflow tracking database used by the notebook benchmark logging

## Requirements

Base dependencies used by the runnable notebook:

- `mlflow`
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `jupyterlab`

Optional libraries for the guarded advanced examples:

- `statsmodels`
- `prophet`
- `torch`
- `gluonts`
- `pykrige`

## Installation

From the repository root:

```bash
pip install -e .
pip install -e ".[notebooks]"
```

If you want to enable the optional advanced-method examples, install the corresponding libraries separately in the same environment.

## How To Run

Start Jupyter Lab from the repository root:

```bash
jupyter lab
```

Then open:

```text
notebooks/s01_demand_forecasting_pipeline.ipynb
```

Run all cells in order.

For the split advanced-method coverage, also open:

```text
notebooks/s05_advanced_forecasting_algorithms.ipynb
```

You can also launch the notebook directly:

```bash
jupyter lab notebooks/s01_demand_forecasting_pipeline.ipynb
```

## What You Will See

After running the notebook, you will get:

- a generated hierarchical hourly sales dataset
- rollups by day, week, month, quarter, and year
- outlier visualizations for a SKU-level series
- outlier visualizations for a product-group-level series
- forecast benchmark tables for all three implemented forecasting models
- an MLflow benchmark run with per-model metrics and leaderboard artifacts
- a latency-first leaderboard selecting the winning model
- forecast-vs-actual charts for the best model on each horizon
- a table showing whether optional advanced-model libraries are available in the current environment

## How To Check Results

Use these outputs inside the notebook:

- the dataset summary table to confirm hierarchy size and time coverage
- the aggregation summary table to confirm hourly, daily, weekly, monthly, quarterly, and yearly rollups
- the outlier charts to verify flagged anomalies and cleaned quantities
- the benchmark results table to compare `MAE`, `MAPE`, training time, and inference time
- the leaderboard table to confirm the winner was selected by inference latency first and accuracy second
- the forecast plots to compare actual vs predicted values for each horizon
- the MLflow artifact URI printed by the notebook to inspect logged runs and exported leaderboard CSV files
- the optional library status table to confirm which advanced methods can run in the current environment

## Notes

- The notebook is designed to remain runnable even when optional forecasting libraries are not installed.
- Advanced methods such as `ARIMA`, `Prophet`, `LSTM`, `GluonTS`, and `Kriging` are shown as guarded integration points.
- Tree-model training can take noticeably longer on the hourly horizon because of the larger feature matrix.
- MLflow logging uses the local SQLite backend at `mlflow.db`.

## Verification

The notebook JSON and the core helper module have been smoke-tested locally for:

- hierarchical synthetic data generation
- outlier detection and cleaning
- hourly and daily aggregation
- multi-horizon forecasting benchmarks

## License

No license file is currently defined in this repository.
