import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data_provider.ett import TimeSeriesWindowDataset
from src.evaluation.metrics import mse_mae
from experiments.forecasting.train_forecast import build_model


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "forecasting"
OUTPUT = RESULTS / "complementarity"
MODELS = ["DLinear", "PatchTST", "TCN"]


def overall_metrics(prediction, target, train_std):
    error = prediction - target
    normalized_error = error / train_std[None, None, :]
    mse, mae = mse_mae(prediction, target)
    return {
        "mse": mse,
        "mae": mae,
        "rmse": float(np.sqrt(mse)),
        "nmse": float(np.mean(normalized_error ** 2)),
        "nmae": float(np.mean(np.abs(normalized_error))),
    }


def make_windows(values, start, end, seq_len, pred_len):
    count = end - start - seq_len - pred_len + 1
    return np.stack([values[start + i:start + i + seq_len] for i in range(count)])


def state_features(windows):
    length = windows.shape[1]
    time = np.arange(length, dtype=np.float32) - (length - 1) / 2
    slope = np.einsum("nlc,l->nc", windows, time) / np.sum(time ** 2)
    window_std = windows.std(axis=1) + 1e-6
    trend = np.mean(np.abs(slope) * length / window_std, axis=1)
    volatility = window_std.mean(axis=1)

    first = windows[:, :24, :]
    last = windows[:, -24:, :]
    drift = np.mean(np.abs(last.mean(axis=1) - first.mean(axis=1)), axis=1)

    left, right = windows[:, :-24, :], windows[:, 24:, :]
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    acf24 = (left * right).mean(axis=1) / (left.std(axis=1) * right.std(axis=1) + 1e-6)
    periodicity = np.abs(np.clip(acf24, -1, 1)).mean(axis=1)
    return pd.DataFrame({
        "trend_strength": trend,
        "volatility": volatility,
        "periodicity_acf24": periodicity,
        "drift": drift,
    })


def load_validation_predictions(model_name, frame, columns, timestamps, train_end, val_end, device):
    matches = list(RESULTS.glob(f"ETTh1_{model_name}_seed*/config.json"))
    assert len(matches) == 1, f"Expected one archived run for {model_name}, found {len(matches)}"
    run_dir = matches[0].parent
    config = json.loads(matches[0].read_text(encoding="utf-8"))
    checkpoint_path = ROOT / "checkpoints" / f"{run_dir.name}.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["scaler_std"], dtype=np.float32)
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
    scaled = (values - mean) / std
    seq_len, pred_len = config["seq_len"], config["pred_len"]
    dataset = TimeSeriesWindowDataset(scaled, train_end - seq_len, val_end, seq_len, pred_len)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0)

    model = build_model(config, len(columns)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    predictions, truths = [], []
    with torch.no_grad():
        for x, y in loader:
            predictions.append(model(x.to(device)).cpu().numpy())
            truths.append(y.numpy())

    pred_scaled = np.concatenate(predictions)
    true_scaled = np.concatenate(truths)
    prediction = pred_scaled * std[None, None, :] + mean[None, None, :]
    target = true_scaled * std[None, None, :] + mean[None, None, :]
    target_starts = train_end + np.arange(len(dataset))
    target_times = timestamps[target_starts[:, None] + np.arange(pred_len)[None, :]]

    np.savez_compressed(
        run_dir / "validation_predictions.npz",
        y_true=target,
        y_pred=prediction,
        timestamps=target_times,
        variables=np.asarray(columns),
    )
    metrics = overall_metrics(prediction, target, std)
    (run_dir / "validation_metrics.json").write_text(json.dumps({
        "dataset": "ETTh1",
        "model": model_name,
        "seed": config["seed"],
        "best_epoch": checkpoint["epoch"],
        "validation_windows": len(dataset),
        "metrics_original_scale": metrics,
    }, indent=2), encoding="utf-8")

    per_variable = []
    for i, name in enumerate(columns):
        values_metrics = overall_metrics(prediction[:, :, i:i + 1], target[:, :, i:i + 1], std[i:i + 1])
        per_variable.append({"model": model_name, "variable": name, **values_metrics})
    return {
        "model": model_name,
        "seed": config["seed"],
        "best_epoch": checkpoint["epoch"],
        "run_dir": run_dir,
        "prediction": prediction,
        "target": target,
        "train_mean": mean,
        "train_std": std,
        "per_variable": per_variable,
        "metrics": metrics,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "window_count": len(dataset),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = ROOT / "dataset" / "ETTh1.csv"
    train_end = 12 * 30 * 24
    val_end = 16 * 30 * 24
    frame = pd.read_csv(data_path, nrows=val_end)
    timestamps = pd.to_datetime(frame["date"]).to_numpy(dtype="datetime64[ns]")
    columns = frame.columns[1:].tolist()
    assert len(frame) == val_end and len(columns) == 7

    runs = [load_validation_predictions(name, frame, columns, timestamps, train_end, val_end, device) for name in MODELS]
    assert len({run["seed"] for run in runs}) == 1
    assert all(run["window_count"] == runs[0]["window_count"] for run in runs)
    target = runs[0]["target"]
    for run in runs[1:]:
        assert np.array_equal(run["target"], target)
        assert np.allclose(run["train_mean"], runs[0]["train_mean"])
        assert np.allclose(run["train_std"], runs[0]["train_std"])

    seed = runs[0]["seed"]
    seq_len, pred_len = runs[0]["seq_len"], runs[0]["pred_len"]
    train_std = runs[0]["train_std"]
    predictions = np.stack([run["prediction"] for run in runs])
    errors = predictions - target[None, ...]
    normalized_errors = errors / train_std[None, None, None, :]

    window_table = pd.DataFrame({
        "window": np.arange(len(target)),
        "forecast_start": pd.to_datetime(timestamps[train_end + np.arange(len(target))]),
        "forecast_end": pd.to_datetime(timestamps[train_end + np.arange(len(target)) + pred_len - 1]),
    })
    window_raw_mse = np.mean(errors ** 2, axis=(2, 3))
    window_norm_mse = np.mean(normalized_errors ** 2, axis=(2, 3))
    window_raw_mae = np.mean(np.abs(errors), axis=(2, 3))
    window_norm_mae = np.mean(np.abs(normalized_errors), axis=(2, 3))
    for i, name in enumerate(MODELS):
        window_table[f"{name}_mse"] = window_raw_mse[i]
        window_table[f"{name}_mae"] = window_raw_mae[i]
        window_table[f"{name}_nmse"] = window_norm_mse[i]
        window_table[f"{name}_nmae"] = window_norm_mae[i]
    raw_winner = np.argmin(window_raw_mse, axis=0)
    norm_winner = np.argmin(window_norm_mse, axis=0)
    window_table["best_raw_mse_model"] = [MODELS[i] for i in raw_winner]
    window_table["best_nmse_model"] = [MODELS[i] for i in norm_winner]

    train_month = 12 * 30 * 24
    scaler_mean = runs[0]["train_mean"]
    values_seen = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
    scaled_seen = (values_seen - scaler_mean) / train_std
    train_windows = make_windows(scaled_seen, 0, train_month, seq_len, pred_len)
    val_windows = make_windows(scaled_seen, train_month - seq_len, val_end, seq_len, pred_len)
    train_states = state_features(train_windows)
    val_states = state_features(val_windows)
    thresholds = train_states.median()
    threshold_rows = [{"feature": feature, "train_median_threshold": float(value)} for feature, value in thresholds.items()]
    pd.DataFrame(threshold_rows).to_csv(OUTPUT / "state_thresholds.csv", index=False)
    for feature in thresholds.index:
        val_states[f"{feature}_regime"] = np.where(val_states[feature] >= thresholds[feature], "high", "low")
    for feature in val_states.columns[:4]:
        window_table[feature] = val_states[feature].to_numpy()
        window_table[f"{feature}_regime"] = val_states[f"{feature}_regime"].to_numpy()
    window_table.to_csv(OUTPUT / "window_level_errors.csv", index=False)

    winner_rows = []
    for metric, winners in [("raw_mse", raw_winner), ("normalized_mse", norm_winner)]:
        for i, name in enumerate(MODELS):
            count = int(np.sum(winners == i))
            winner_rows.append({"metric": metric, "model": name, "windows_won": count, "win_rate": count / len(winners)})
    pd.DataFrame(winner_rows).to_csv(OUTPUT / "window_winner_rates.csv", index=False)

    variable_rows = []
    for run in runs:
        variable_rows.extend(run["per_variable"])
    pd.DataFrame(variable_rows).to_csv(OUTPUT / "variable_level_metrics.csv", index=False)

    horizon_rows = []
    band_rows = []
    bands = [(1, 24), (25, 48), (49, 72), (73, 96)]
    for i, name in enumerate(MODELS):
        for horizon in range(pred_len):
            metric = overall_metrics(predictions[i, :, horizon:horizon + 1, :], target[:, horizon:horizon + 1, :], train_std)
            horizon_rows.append({"model": name, "horizon": horizon + 1, **metric})
        for start, end in bands:
            metric = overall_metrics(predictions[i, :, start - 1:end, :], target[:, start - 1:end, :], train_std)
            band_rows.append({"model": name, "horizon_band": f"{start}-{end}", **metric})
    horizon_df = pd.DataFrame(horizon_rows)
    band_df = pd.DataFrame(band_rows)
    horizon_df.to_csv(OUTPUT / "horizon_level_metrics.csv", index=False)
    band_df.to_csv(OUTPUT / "horizon_band_metrics.csv", index=False)

    regime_rows = []
    for feature in thresholds.index:
        regime = val_states[f"{feature}_regime"].to_numpy()
        for level in ["low", "high"]:
            ids = np.flatnonzero(regime == level)
            for i, name in enumerate(MODELS):
                metric = overall_metrics(predictions[i, ids], target[ids], train_std)
                regime_rows.append({
                    "state_feature": feature,
                    "regime": level,
                    "train_threshold": float(thresholds[feature]),
                    "windows": len(ids),
                    "model": name,
                    **metric,
                })
    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv(OUTPUT / "regime_level_metrics.csv", index=False)

    correlation_rows = []
    for i, j in combinations(range(len(MODELS)), 2):
        correlation_rows.append({
            "model_a": MODELS[i],
            "model_b": MODELS[j],
            "raw_signed_residual_corr": float(np.corrcoef(errors[i].ravel(), errors[j].ravel())[0, 1]),
            "normalized_signed_residual_corr": float(np.corrcoef(normalized_errors[i].ravel(), normalized_errors[j].ravel())[0, 1]),
            "window_mse_corr": float(np.corrcoef(window_raw_mse[i], window_raw_mse[j])[0, 1]),
            "window_nmse_corr": float(np.corrcoef(window_norm_mse[i], window_norm_mse[j])[0, 1]),
        })
    pd.DataFrame(correlation_rows).to_csv(OUTPUT / "expert_error_correlations.csv", index=False)

    fusion_rows = []
    for i, name in enumerate(MODELS):
        fusion_rows.append({"method": name, "deployable": True, **overall_metrics(predictions[i], target, train_std)})
    equal_prediction = predictions.mean(axis=0)
    fusion_rows.append({"method": "equal_weight", "deployable": True, **overall_metrics(equal_prediction, target, train_std)})
    oracle_raw = np.stack([predictions[raw_winner[k], k] for k in range(len(target))])
    oracle_norm = np.stack([predictions[norm_winner[k], k] for k in range(len(target))])
    fusion_rows.append({"method": "oracle_window_raw_mse", "deployable": False, **overall_metrics(oracle_raw, target, train_std)})
    fusion_rows.append({"method": "oracle_window_nmse", "deployable": False, **overall_metrics(oracle_norm, target, train_std)})
    fusion_df = pd.DataFrame(fusion_rows)
    fusion_df.to_csv(OUTPUT / "fusion_comparison.csv", index=False)

    plot_horizons(horizon_df)
    plot_regimes(regime_df)
    plot_correlations(errors, normalized_errors)
    plot_training_curves(runs)
    plot_window_errors(window_table)
    write_report(runs, winner_rows, band_df, regime_df, correlation_rows, fusion_df, seed)
    print(f"Complementarity analysis complete. Validation windows={len(target)}; test rows were not loaded.")
    print(f"Saved analysis to {OUTPUT}")


def plot_horizons(data):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in MODELS:
        part = data[data.model == name]
        ax.plot(part.horizon, part.mse, label=name)
    ax.set_xlim(1, 96)
    ax.set(title="Validation MSE by forecast horizon", xlabel="Horizon", ylabel="Original-scale MSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "horizon_mse.png", dpi=150)
    plt.close(fig)


def plot_regimes(data):
    data = data.copy()
    data["state"] = data["state_feature"] + "_" + data["regime"]
    table = data.pivot(index="model", columns="state", values="nmse").reindex(MODELS)
    fig, ax = plt.subplots(figsize=(12, 4))
    image = ax.imshow(table.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_title("Validation normalized MSE by training-defined state")
    fig.colorbar(image, ax=ax, label="NMSE")
    fig.tight_layout()
    fig.savefig(OUTPUT / "state_nmse_heatmap.png", dpi=150)
    plt.close(fig)


def plot_correlations(errors, normalized_errors):
    matrix = np.corrcoef(normalized_errors.reshape(len(MODELS), -1))
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(MODELS)), MODELS, rotation=30)
    ax.set_yticks(range(len(MODELS)), MODELS)
    for i in range(len(MODELS)):
        for j in range(len(MODELS)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Validation normalized-residual correlation")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT / "expert_error_correlation.png", dpi=150)
    plt.close(fig)


def plot_training_curves(runs):
    fig, ax = plt.subplots(figsize=(8, 5))
    for run in runs:
        history = pd.read_csv(run["run_dir"] / "training_log.csv")
        ax.plot(history.epoch, history.val_mse_scaled, label=f"{run['model']} validation")
    ax.set(title="Training-run validation curves", xlabel="Epoch", ylabel="Scaled MSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_curves.png", dpi=150)
    plt.close(fig)


def plot_window_errors(window_table):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in MODELS:
        smooth = window_table[f"{name}_nmse"].rolling(96, min_periods=1).mean()
        ax.plot(window_table.forecast_start, smooth, label=name)
    ax.set(title="Validation-window normalized MSE (96-window rolling mean)", xlabel="Forecast start", ylabel="NMSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT / "window_nmse_over_time.png", dpi=150)
    plt.close(fig)


def write_report(runs, winner_rows, band_df, regime_df, correlations, fusion_df, seed):
    winner_table = pd.DataFrame(winner_rows).pivot(index="model", columns="metric", values="win_rate").reindex(MODELS)
    best_bands = band_df.loc[band_df.groupby("horizon_band").nmse.idxmin(), ["horizon_band", "model", "nmse"]]
    best_regimes = regime_df.loc[regime_df.groupby(["state_feature", "regime"]).nmse.idxmin(), ["state_feature", "regime", "model", "nmse", "windows"]]
    variable_metrics = pd.read_csv(OUTPUT / "variable_level_metrics.csv")
    variable_best = variable_metrics.loc[variable_metrics.groupby("variable").nmse.idxmin(), ["variable", "model", "nmse"]].sort_values("variable")
    horizon_metrics = pd.read_csv(OUTPUT / "horizon_level_metrics.csv")
    horizon_best = horizon_metrics.loc[horizon_metrics.groupby("horizon").nmse.idxmin()]
    horizon_wins = horizon_best.groupby("model").size().reindex(MODELS, fill_value=0).rename("horizons_won").reset_index()
    corr_mean = np.mean([row["normalized_signed_residual_corr"] for row in correlations])
    single_best = fusion_df[fusion_df.method.isin(MODELS)].sort_values("nmse").iloc[0]
    equal = fusion_df[fusion_df.method == "equal_weight"].iloc[0]
    fusion_nmse_gain = 100 * (single_best["nmse"] - equal["nmse"]) / single_best["nmse"]
    dlinear_history = pd.read_csv(runs[0]["run_dir"] / "training_log.csv")
    dlinear_val_delta = dlinear_history["val_mse_scaled"].iloc[-1] - dlinear_history["val_mse_scaled"].iloc[-2]

    report = f"""# ETTh1 Expert Complementarity — Validation Only

## Scope

- Archived checkpoint seed: {seed} (kept as historical metadata). New configs use seed 42, with planned replicate seeds 43 and 44.
- Dataset rows loaded: 0–{16 * 30 * 24 - 1}. The test segment was not loaded or used.
- Validation windows: {runs[0]['window_count']}; each forecast has {runs[0]['pred_len']} steps and 7 variables.
- State thresholds are medians computed from training input windows only and then applied to validation windows.
- Trend strength is the mean absolute OLS slope scaled by window length and within-window standard deviation; volatility is mean channel standard deviation; periodicity is mean absolute lag-24 ACF; drift is the mean absolute difference between first-24 and last-24 input means.
- Model checkpoints and prior test results were not modified.

## Validation performance

| Model | Best epoch | MSE | MAE | NMSE | NMAE |
|---|---:|---:|---:|---:|---:|
"""
    for run in runs:
        m = run["metrics"]
        report += f"| {run['model']} | {run['best_epoch']} | {m['mse']:.4f} | {m['mae']:.4f} | {m['nmse']:.4f} | {m['nmae']:.4f} |\n"
    report += "\n## Window-level wins\n\n" + markdown_table(winner_table.reset_index(), 3) + "\n"
    report += f"\nDLinear reached its {len(dlinear_history)}-epoch limit with validation MSE still falling; the last-epoch change was {dlinear_val_delta:.6f}. Its current run is budget-limited, so a longer validation-only run should be considered before final model comparison.\n"
    report += "\n## Best model by horizon band (validation NMSE)\n\n" + markdown_table(best_bands, 4) + "\n"
    report += "\n## Best model by variable (validation NMSE)\n\n" + markdown_table(variable_best, 4) + "\n"
    report += "\n## Wins by individual horizon (validation NMSE)\n\n" + markdown_table(horizon_wins, 0) + "\n"
    report += "\n## Best model by training-defined state (validation NMSE)\n\n" + markdown_table(best_regimes, 4) + "\n"
    report += f"\nMean pairwise normalized residual correlation: {corr_mean:.4f}.\n"
    report += f"\nEqual-weight fusion NMSE: {equal.nmse:.4f}, a {fusion_nmse_gain:.2f}% reduction from best single expert {single_best['method']} ({single_best.nmse:.4f}); equal-weight MAE is {equal.mae:.4f} versus {single_best.mae:.4f}.\n"
    report += "\nThe oracle rows in `fusion_comparison.csv` select a model using each validation window's labels. They are non-deployable reference bounds, not routing results.\n"
    report += "\nThis is exploratory evidence from one archived seed on one dataset. It does not establish stable expert complementarity; the seed-42/43/44 reruns remain future work. No DPRA or MOPSO mechanism was evaluated.\n"
    (OUTPUT / "complementarity_report.md").write_text(report, encoding="utf-8")


def markdown_table(data, decimals):
    columns = list(data.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in data.itertuples(index=False, name=None):
        cells = [f"{value:.{decimals}f}" if isinstance(value, (float, np.floating)) else str(value) for value in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
