"""Run descriptive analysis for the seven local time-series datasets."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "results" / "data_analysis"
DATASETS = [
    "ETTh1.csv",
    "ETTh2.csv",
    "ETTm1.csv",
    "ETTm2.csv",
    "weather.csv",
    "electricity.csv",
    "traffic.csv",
]
DEEP_VARIABLES = {"ETTh1": "OT", "ETTm1": "OT", "weather": "T (degC)"}


def sampling_interval(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds % 86400 == 0:
        return f"{seconds // 86400} day(s)"
    if seconds % 3600 == 0:
        return f"{seconds // 3600} hour(s)"
    if seconds % 60 == 0:
        return f"{seconds // 60} minute(s)"
    return f"{seconds} second(s)"


def p_value_text(value: float) -> str:
    return f"{value:.5g}" if value > 0 else "0 (underflow)"


def summarize_dataset(path: Path) -> dict:
    frame = pd.read_csv(path)
    timestamps = pd.to_datetime(frame.iloc[:, 0])
    values = frame.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    intervals = timestamps.diff().dropna().dt.total_seconds()
    median_interval = intervals.median()
    description = values.describe(percentiles=[0.25, 0.5, 0.75])
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    potential_outliers = values.lt(q1 - 1.5 * (q3 - q1), axis="columns") | values.gt(
        q3 + 1.5 * (q3 - q1), axis="columns"
    )
    target = values["OT"]
    min_times = timestamps.loc[target == target.min()]
    min_indices = np.flatnonzero(target.to_numpy() == target.min())
    min_runs = 1 + int((np.diff(min_indices) > 1).sum())

    return {
        "dataset": path.stem,
        "rows": len(frame),
        "variables": values.shape[1],
        "start_time": timestamps.min(),
        "end_time": timestamps.max(),
        "sampling_interval": sampling_interval(median_interval),
        "sampling_seconds": median_interval,
        "irregular_intervals": int((intervals != median_interval).sum()),
        "missing_values": int(values.isna().sum().sum()),
        "duplicate_timestamps": int(timestamps.duplicated().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "potential_outlier_values": int(potential_outliers.sum().sum()),
        "potential_outlier_percent": 100 * potential_outliers.sum().sum() / values.notna().sum().sum(),
        "mean_of_variable_means": description.loc["mean"].mean(),
        "mean_of_variable_stds": description.loc["std"].mean(),
        "minimum": values.min().min(),
        "maximum": values.max().max(),
        "mean_variable_q25": description.loc["25%"].mean(),
        "mean_variable_median": description.loc["50%"].mean(),
        "mean_variable_q75": description.loc["75%"].mean(),
        "mean_variable_skew": values.skew().mean(),
        "mean_variable_kurtosis": values.kurtosis().mean(),
        "OT_mean": target.mean(),
        "OT_std": target.std(),
        "OT_min": target.min(),
        "OT_min_timestamp": timestamps.loc[target.idxmin()],
        "OT_min_count": int((target == target.min()).sum()),
        "OT_min_run_count": min_runs,
        "OT_min_first_time": min_times.min(),
        "OT_min_last_time": min_times.max(),
        "OT_q25": target.quantile(0.25),
        "OT_median": target.median(),
        "OT_q75": target.quantile(0.75),
        "OT_max": target.max(),
        "OT_max_timestamp": timestamps.loc[target.idxmax()],
        "OT_potential_outliers_iqr": int(potential_outliers["OT"].sum()),
        "OT_skew": target.skew(),
        "OT_kurtosis": target.kurtosis(),
    }


def run_summary() -> pd.DataFrame:
    summary = pd.DataFrame(
        summarize_dataset(DATASET_DIR / name) for name in DATASETS
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "dataset_summary.csv", index=False)
    return summary


def variance_sample(values: pd.DataFrame, limit: int) -> list[str]:
    if values.shape[1] <= limit:
        return values.columns.tolist()
    ranked = values.var().sort_values().index
    positions = np.linspace(0, len(ranked) - 1, limit).round().astype(int)
    return ranked[positions].tolist()


def daily_weekly_periods(seconds: float) -> tuple[int, int]:
    daily = max(2, round(86400 / seconds))
    return daily, daily * 7


def save_overview(name: str, timestamps: pd.Series, target: pd.Series, daily: int, weekly: int) -> None:
    step = max(1, len(target) // 5000)
    x = timestamps.iloc[::step]
    y = target.iloc[::step]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(x, y, linewidth=0.65)
    ax.set(title=f"{name}: OT time series", xlabel="Time", ylabel="OT")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "overview" / f"{name}_OT.png", dpi=150)
    plt.close(fig)

    mean = target.rolling(weekly, min_periods=1).mean().iloc[::step]
    std = target.rolling(daily, min_periods=1).std().iloc[::step]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(x, y, color="0.65", linewidth=0.55, label="OT")
    axes[0].plot(x, mean, color="tab:red", linewidth=1.1, label="7-day rolling mean")
    axes[0].set_ylabel("OT")
    axes[0].legend()
    axes[1].plot(x, std, color="tab:blue", linewidth=0.8)
    axes[1].set_ylabel("Rolling std")
    axes[1].set_xlabel("Time")
    axes[1].set_title("1-day rolling standard deviation")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "overview" / f"{name}_rolling.png", dpi=150)
    plt.close(fig)


def save_distributions(name: str, values: pd.DataFrame) -> list[str]:
    columns = variance_sample(values, 8) if values.shape[1] > 25 else values.columns.tolist()
    ncols = 4
    nrows = math.ceil(len(columns) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3 * nrows), squeeze=False)
    for ax, column in zip(axes.flat, columns):
        ax.hist(values[column].dropna(), bins=40, color="tab:blue", alpha=0.8)
        ax.set_title(str(column), fontsize=9)
        ax.grid(alpha=0.15)
    for ax in axes.flat[len(columns):]:
        ax.set_visible(False)
    fig.suptitle(f"{name}: variable distributions", y=1.002)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "distributions" / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return columns


def save_correlations(name: str, values: pd.DataFrame) -> dict:
    columns = variance_sample(values, 30)
    correlation = values[columns].corr()
    correlation.to_csv(OUTPUT_DIR / "correlation" / f"{name}_matrix.csv")
    upper = correlation.to_numpy()[np.triu_indices(len(columns), k=1)]
    is_representative = values.shape[1] > 30

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    tick_size = 5 if len(columns) > 20 else 8
    ax.set_xticks(range(len(columns)), columns, rotation=90, fontsize=tick_size)
    ax.set_yticks(range(len(columns)), columns, fontsize=tick_size)
    ax.set_title(f"{name}: correlation{(' (30 representative variables)' if is_representative else '')}")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation" / f"{name}_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(upper, bins=30, color="tab:purple", alpha=0.8)
    ax.set(title=f"{name}: pairwise correlation distribution", xlabel="Pearson correlation", ylabel="Variable pairs")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation" / f"{name}_distribution.png", dpi=150)
    plt.close(fig)

    return {
        "dataset": name,
        "variables_in_matrix": len(columns),
        "correlation_scope": "representative variance-ranked subset" if is_representative else "all variables",
        "variables": ";".join(map(str, columns)),
        "mean_correlation": float(np.mean(upper)),
        "mean_absolute_correlation": float(np.mean(np.abs(upper))),
        "median_absolute_correlation": float(np.median(np.abs(upper))),
        "p95_absolute_correlation": float(np.quantile(np.abs(upper), 0.95)),
        "fraction_absolute_correlation_over_0_5": float(np.mean(np.abs(upper) > 0.5)),
    }


def adf_result(name: str, target: pd.Series, variable: str = "OT") -> dict:
    from statsmodels.tsa.stattools import adfuller

    result = adfuller(target.dropna().to_numpy(), maxlag=20, autolag="AIC", result_object=False)
    return {
        "dataset": name,
        "variable": variable,
        "adf_statistic": result[0],
        "p_value": result[1],
        "used_lag": result[2],
        "observations": result[3],
        "reject_unit_root_at_5pct": result[1] < 0.05,
    }


def write_basic_report(name: str, summary: dict, correlation: dict, distribution_columns: list[str], adf: dict) -> None:
    report = f"""# {name} data profile

## Size and time

- Rows: {summary['rows']:,}; numeric variables: {summary['variables']}
- Time range: {summary['start_time']} to {summary['end_time']}
- Median sampling interval: {summary['sampling_interval']}; intervals differing from the median: {summary['irregular_intervals']}

## Data quality

- Missing numeric values: {summary['missing_values']:,}
- Duplicate timestamps / rows: {summary['duplicate_timestamps']} / {summary['duplicate_rows']}
- Potential outliers by 1.5×IQR: {summary['potential_outlier_values']:,} ({summary['potential_outlier_percent']:.4f}% of observed values); values are not removed.

## OT summary

- Mean / standard deviation: {summary['OT_mean']:.5g} / {summary['OT_std']:.5g}
- Min / 25th percentile / median / 75th percentile / max: {summary['OT_min']:.5g} / {summary['OT_q25']:.5g} / {summary['OT_median']:.5g} / {summary['OT_q75']:.5g} / {summary['OT_max']:.5g}
- OT minimum value {summary['OT_min']:.5g} occurs {summary['OT_min_count']:,} time(s) in {summary['OT_min_run_count']} separate run(s); first / last occurrence: {summary['OT_min_first_time']} / {summary['OT_min_last_time']}. OT values outside its 1.5×IQR range: {summary['OT_potential_outliers_iqr']:,}.
- Skewness / excess kurtosis: {summary['OT_skew']:.5g} / {summary['OT_kurtosis']:.5g}
- ADF statistic / p-value / selected lag: {adf['adf_statistic']:.5g} / {p_value_text(adf['p_value'])} / {adf['used_lag']}; reject unit-root null at 5%: {adf['reject_unit_root_at_5pct']}

## Multivariate structure

- Correlation scope: {correlation['correlation_scope']} ({correlation['variables_in_matrix']} variables).
- Mean absolute pairwise correlation: {correlation['mean_absolute_correlation']:.4f}; 95th percentile: {correlation['p95_absolute_correlation']:.4f}.
- Variables shown in distribution plots: {', '.join(map(str, distribution_columns))}.

The 1.5×IQR count is a descriptive flag, not a claim that those observations are erroneous.
"""
    (OUTPUT_DIR / "reports" / f"{name}.md").write_text(report, encoding="utf-8")


def run_basic() -> pd.DataFrame:
    for folder in ["overview", "distributions", "correlation", "stationarity", "reports"]:
        (OUTPUT_DIR / folder).mkdir(parents=True, exist_ok=True)

    summaries = []
    variable_rows = []
    correlations = []
    adf_results = []
    for filename in DATASETS:
        path = DATASET_DIR / filename
        frame = pd.read_csv(path)
        timestamps = pd.to_datetime(frame.iloc[:, 0])
        values = frame.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        summary = summarize_dataset(path)
        variable_description = values.describe(percentiles=[0.25, 0.5, 0.75]).T
        variable_description["skewness"] = values.skew()
        variable_description["kurtosis"] = values.kurtosis()
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        variable_outliers = values.lt(q1 - 1.5 * (q3 - q1), axis="columns") | values.gt(
            q3 + 1.5 * (q3 - q1), axis="columns"
        )
        for column, row in variable_description.iterrows():
            observed = int(values[column].notna().sum())
            outlier_count = int(variable_outliers[column].sum())
            variable_rows.append({
                "dataset": path.stem,
                "variable": column,
                "count": int(row["count"]),
                "missing_values": len(values) - observed,
                "mean": row["mean"],
                "std": row["std"],
                "min": row["min"],
                "q25": row["25%"],
                "median": row["50%"],
                "q75": row["75%"],
                "max": row["max"],
                "skewness": row["skewness"],
                "kurtosis": row["kurtosis"],
                "potential_outliers_iqr": outlier_count,
                "potential_outlier_percent": 100 * outlier_count / observed,
            })
        daily, weekly = daily_weekly_periods(summary["sampling_seconds"])
        name = path.stem

        save_overview(name, timestamps, values["OT"], daily, weekly)
        distribution_columns = save_distributions(name, values)
        correlation = save_correlations(name, values)
        adf = adf_result(name, values["OT"])
        write_basic_report(name, summary, correlation, distribution_columns, adf)

        summaries.append(summary)
        correlations.append(correlation)
        adf_results.append(adf)
        print(f"Analyzed {name}", flush=True)

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(OUTPUT_DIR / "dataset_summary.csv", index=False)
    pd.DataFrame(variable_rows).to_csv(OUTPUT_DIR / "variable_statistics.csv", index=False)
    pd.DataFrame(correlations).to_csv(OUTPUT_DIR / "correlation" / "correlation_summary.csv", index=False)
    adf_frame = pd.DataFrame(adf_results)
    adf_frame.to_csv(OUTPUT_DIR / "stationarity" / "adf_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(adf_frame["dataset"], adf_frame["p_value"].clip(lower=1e-300), color="tab:blue")
    ax.axhline(0.05, color="tab:red", linestyle="--", label="0.05")
    ax.set_yscale("log")
    ax.set(title="ADF p-values for OT", ylabel="p-value (log scale)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "stationarity" / "adf_pvalues.png", dpi=150)
    plt.close(fig)
    return summary_frame


def run_deep() -> pd.DataFrame:
    from scipy.signal import detrend, find_peaks, periodogram
    from statsmodels.tsa.seasonal import STL
    from statsmodels.tsa.stattools import acf, kpss

    deep_dir = OUTPUT_DIR / "deep"
    deep_dir.mkdir(parents=True, exist_ok=True)
    stationarity_rows = []
    spectral_rows = []

    for filename in ["ETTh1.csv", "ETTm1.csv", "weather.csv"]:
        path = DATASET_DIR / filename
        frame = pd.read_csv(path)
        timestamps = pd.to_datetime(frame.iloc[:, 0])
        name = path.stem
        variable = DEEP_VARIABLES[name]
        target = pd.to_numeric(frame[variable])
        summary = summarize_dataset(path)
        daily, weekly = daily_weekly_periods(summary["sampling_seconds"])
        values = target.to_numpy()

        adf = adf_result(name, target, variable)
        kpss_stat, kpss_p, kpss_lags, _ = kpss(
            values, regression="c", nlags="auto", result_object=False
        )
        stationarity_rows.append({
            **adf,
            "kpss_statistic": kpss_stat,
            "kpss_p_value": kpss_p,
            "kpss_lags": kpss_lags,
        })

        decomposition = STL(target, period=daily).fit()
        step = max(1, len(target) // 5000)
        fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
        components = [target, decomposition.trend, decomposition.seasonal, decomposition.resid]
        labels = [f"Observed {variable}", "Trend", f"Seasonal ({daily} samples/day)", "Residual"]
        for ax, component, label in zip(axes, components, labels):
            ax.plot(timestamps.iloc[::step], component.iloc[::step], linewidth=0.65)
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
        fig.suptitle(f"{name}: STL decomposition")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(deep_dir / f"{name}_stl.png", dpi=150)
        plt.close(fig)

        acf_values = acf(values, nlags=weekly, fft=True)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(np.arange(len(acf_values)), acf_values, linewidth=0.7)
        ax.axvline(daily, color="tab:orange", linestyle="--", label=f"1 day ({daily})")
        ax.axvline(weekly, color="tab:red", linestyle="--", label=f"1 week ({weekly})")
        ax.set(title=f"{name}: {variable} autocorrelation", xlabel="Lag (samples)", ylabel="ACF")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(deep_dir / f"{name}_acf.png", dpi=150)
        plt.close(fig)

        sample_hours = summary["sampling_seconds"] / 3600
        frequencies, power = periodogram(detrend(values), fs=1 / sample_hours)
        periods_hours = np.divide(1, frequencies, out=np.full_like(frequencies, np.inf), where=frequencies > 0)
        valid = (frequencies > 0) & (periods_hours >= 2 * sample_hours) & (periods_hours <= 30 * 24)
        local_peaks, _ = find_peaks(power)
        peaks = [index for index in local_peaks if valid[index]]
        top_peaks = sorted(peaks, key=lambda index: power[index], reverse=True)[:5]
        peak_periods = [float(periods_hours[index]) for index in top_peaks]
        peak_powers = [float(power[index]) for index in top_peaks]
        spectral_rows.append({
            "dataset": name,
            "variable": variable,
            "daily_samples": daily,
            "weekly_samples": weekly,
            "acf_at_daily_lag": float(acf_values[daily]),
            "acf_at_weekly_lag": float(acf_values[weekly]),
            **{f"dominant_period_{i + 1}_hours": peak_periods[i] if i < len(peak_periods) else np.nan for i in range(5)},
        })

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(periods_hours[valid], power[valid], linewidth=0.65)
        ax.set_xscale("log")
        ax.set(title=f"{name}: {variable} periodogram", xlabel="Period (hours, log scale)", ylabel="Power")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(deep_dir / f"{name}_spectrum.png", dpi=150)
        plt.close(fig)

        periods_text = ", ".join(f"{period:.2f} h" for period in peak_periods)
        deep_report = f"""# {name} deeper time-series analysis

## Representative series

- Variable: `{variable}`; median sampling interval: {summary['sampling_interval']}.
- Daily / weekly periods: {daily} / {weekly} samples.
- STL uses a daily seasonal period ({daily} samples).

## Stationarity tests

- ADF (unit-root null): statistic {adf['adf_statistic']:.5g}, p-value {adf['p_value']:.5g}, selected lag {adf['used_lag']}.
- KPSS (level-stationarity null): statistic {kpss_stat:.5g}, p-value {kpss_p:.5g}, lags {kpss_lags}.
- The tests use different null hypotheses; interpret them together with the plots and model residuals.
- KPSS table p-values are bounded; values at 0.01 or 0.10 are limits, not exact probabilities.

## Periodicity and variation

- ACF at daily / weekly lags: {acf_values[daily]:.4f} / {acf_values[weekly]:.4f}.
- Strongest periodogram peaks (hours): {periods_text or 'No local peak in the searched range'}.
- Rolling mean and standard deviation plots are in `../overview/`.

"""
        (OUTPUT_DIR / "reports" / f"{name}_deep.md").write_text(deep_report, encoding="utf-8")
        print(f"Deep analysis complete: {name}", flush=True)

    stationarity = pd.DataFrame(stationarity_rows)
    stationarity.to_csv(OUTPUT_DIR / "stationarity" / "deep_tests.csv", index=False)
    spectral = pd.DataFrame(spectral_rows)
    spectral.to_csv(OUTPUT_DIR / "deep_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(stationarity))
    width = 0.36
    ax.bar(x - width / 2, stationarity["p_value"].clip(lower=1e-300), width, label="ADF")
    ax.bar(x + width / 2, stationarity["kpss_p_value"].clip(lower=1e-300), width, label="KPSS")
    ax.axhline(0.05, color="black", linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xticks(x, stationarity["dataset"])
    ax.set(title="ADF and KPSS p-values for representative series", ylabel="p-value (log scale)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "stationarity" / "deep_tests.png", dpi=150)
    plt.close(fig)
    return spectral


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["summary", "basic", "all"], default="all")
    args = parser.parse_args()

    if args.stage == "summary":
        summary = run_summary()
    else:
        summary = run_basic()
        if args.stage == "all":
            run_deep()
    print(summary[["dataset", "rows", "variables", "sampling_interval"]].to_string(index=False))
    print(f"Saved analysis to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
