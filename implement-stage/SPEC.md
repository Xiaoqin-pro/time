# Spec — Unified Dataset Analysis

- **Target:** One reusable exploratory analysis program for the seven local forecasting datasets.
- **Inputs:** `dataset/{ETTh1,ETTh2,ETTm1,ETTm2,weather,electricity,traffic}.csv`.
- **Outputs:** `results/data_analysis/dataset_summary.csv`, `variable_statistics.csv`, overview/distribution/correlation/stationarity figures and tables, per-dataset Markdown reports, and deeper reports for ETTh1, ETTm1, and Weather.
- **Success command:** `python src/data_analysis/analyze_datasets.py` completes and produces the listed artifacts.
- **Base commit:** `e45f26995f95c94cc34de8338407611a86011deb`.
- **Scope cuts:** No forecasting, data cleaning, train/validation/test split, or model training. Analysis describes the downloaded files and does not alter them.
- **Data note:** Weather `OT` has 50 -9999 values in two runs; raw statistics retain them, while representative Weather seasonality/stationarity uses `T (degC)`.
