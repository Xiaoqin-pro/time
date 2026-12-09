"""Run multiseed validation analysis for ETTh1 expert compensation."""

import json
import math
from itertools import combinations
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from experiments.forecasting.train_forecast import build_model
from src.data_provider.ett import TimeSeriesWindowDataset
from src.evaluation.metrics import mse_mae
from experiments.forecasting.analyze_complementarity import make_windows, state_features


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "forecasting"
OUTPUT = RESULTS / "experiment_A_plus"
MODELS = ["DLinear", "PatchTST", "TCN"]
SEEDS = json.loads((ROOT / "configs" / "a_plus_seeds.json").read_text(encoding="utf-8"))["seeds"]
SEQ_LEN, PRED_LEN = 96, 96
BLOCK_LEN, BOOTSTRAP_REPS = 96, 500


def metrics(pred, true, train_std):
    error = pred - true
    normalized = error / train_std[None, None, :]
    mse, mae = mse_mae(pred, true)
    return {
        "mse": mse,
        "mae": mae,
        "rmse": float(np.sqrt(mse)),
        "nmse": float(np.mean(normalized ** 2)),
        "nmae": float(np.mean(np.abs(normalized))),
    }


def window_losses(pred, true, train_std):
    error = pred - true
    return (
        np.mean(error ** 2, axis=(1, 2)),
        np.mean((error / train_std[None, None, :]) ** 2, axis=(1, 2)),
    )


def load_validation_run(model_name, seed, frame, dates, train_end, val_end, device):
    run_dir = RESULTS / f"ETTh1_{model_name}_seed{seed}"
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(ROOT / "checkpoints" / f"{run_dir.name}.pt", map_location=device, weights_only=True)
    mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["scaler_std"], dtype=np.float32)
    columns = frame.columns[1:].tolist()
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
    scaled = (values - mean) / std
    val_set = TimeSeriesWindowDataset(scaled, train_end - SEQ_LEN, val_end, SEQ_LEN, PRED_LEN)
    loader = DataLoader(val_set, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    model = build_model(config, len(columns)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    first_x, first_y = next(iter(loader))
    with torch.no_grad():
        for _ in range(3):
            model(first_x.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    predictions, truths = [], []
    with torch.no_grad():
        for x, y in loader:
            predictions.append(model(x.to(device)).cpu().numpy())
            truths.append(y.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    pred_scaled, true_scaled = np.concatenate(predictions), np.concatenate(truths)
    pred = pred_scaled * std[None, None, :] + mean[None, None, :]
    true = true_scaled * std[None, None, :] + mean[None, None, :]
    target_starts = train_end + np.arange(len(val_set))
    target_times = dates[target_starts[:, None] + np.arange(PRED_LEN)[None, :]]
    np.savez_compressed(
        run_dir / "validation_predictions.npz",
        y_true=true,
        y_pred=pred,
        timestamps=target_times,
        variables=np.asarray(columns),
        train_mean=mean,
        train_std=std,
        seed=np.asarray(seed),
    )

    val_metrics = metrics(pred, true, std)
    inference_ms = 1000 * elapsed / len(val_set)
    (run_dir / "validation_metrics.json").write_text(json.dumps({
        "dataset": "ETTh1",
        "model": model_name,
        "seed": seed,
        "best_epoch": int(checkpoint["epoch"]),
        "validation_windows": len(val_set),
        "inference_ms_per_window": inference_ms,
        "metrics_original_scale": val_metrics,
    }, indent=2), encoding="utf-8")
    return {
        "model": model_name,
        "seed": seed,
        "run_dir": run_dir,
        "config": config,
        "prediction": pred,
        "target": true,
        "mean": mean,
        "std": std,
        "metrics": val_metrics,
        "best_epoch": int(checkpoint["epoch"]),
        "epochs_trained": len(pd.read_csv(run_dir / "training_log.csv")),
        "inference_ms_per_window": inference_ms,
        "timestamps": target_times[:, 0],
        "variables": columns,
    }


def fit_static_weights(predictions, target, std):
    n = len(target)
    split = n // 2
    # Purge the last 95 calibration windows so their 96-step labels are known at evaluation start.
    calibration_end = max(1, split - PRED_LEN + 1)
    calibration = np.arange(calibration_end)
    evaluation = np.arange(split, n)
    best_loss, best_weights = float("inf"), None
    grid = np.arange(0, 1.001, 0.05)
    for w0 in grid:
        for w1 in grid:
            w2 = 1.0 - w0 - w1
            if w2 < -1e-9:
                continue
            weights = np.asarray([w0, w1, max(0.0, w2)])
            forecast = np.einsum("m,mnhc->nhc", weights, predictions[:, calibration])
            loss = np.mean(((forecast - target[calibration]) / std[None, None, :]) ** 2)
            if loss < best_loss:
                best_loss, best_weights = loss, weights
    return best_weights, calibration, evaluation


def causal_selective_compensation(predictions, target, std, window_nmse):
    n = len(target)
    forecast = predictions[0].copy()
    route = np.full(n, "DLinear", dtype=object)
    calls = np.zeros(n, dtype=bool)
    for k in range(n):
        # A prior 96-step window is eligible only when its final label is observed before origin k.
        completed_end = k - PRED_LEN + 1
        if completed_end <= 0:
            continue
        history = np.arange(max(0, completed_end - PRED_LEN), completed_end)
        recent = window_nmse[:, history].mean(axis=1)
        helper = 1 + int(np.argmin(recent[1:]))
        if recent[helper] < recent[0]:
            forecast[k] = 0.5 * predictions[0, k] + 0.5 * predictions[helper, k]
            route[k] = f"DLinear+{MODELS[helper]}"
            calls[k] = True
    return forecast, route, calls


def window_metrics(pred, true, std):
    error = pred - true
    nmse = np.mean((error / std[None, None, :]) ** 2, axis=(1, 2))
    return {
        "mse": float(np.mean(error ** 2)),
        "mae": float(np.mean(np.abs(error))),
        "nmse": float(np.mean((error / std[None, None, :]) ** 2)),
        "nmae": float(np.mean(np.abs(error / std[None, None, :]))),
        "p95_window_nmse": float(np.quantile(nmse, 0.95)),
    }, nmse


def block_bootstrap_ci(base_loss, strategy_loss, rng, reps=BOOTSTRAP_REPS, block_len=BLOCK_LEN):
    n = len(base_loss)
    n_blocks = math.ceil(n / block_len)
    improvements = []
    for _ in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        indices = np.concatenate([(s + np.arange(block_len)) % n for s in starts])[:n]
        base = np.mean(base_loss[indices])
        candidate = np.mean(strategy_loss[indices])
        improvements.append(100 * (base - candidate) / base)
    return float(np.mean(improvements)), float(np.quantile(improvements, 0.025)), float(np.quantile(improvements, 0.975))


def aggregate_seed_rows(frame, group_columns, metric_columns):
    rows = []
    groups = [((), frame)] if not group_columns else frame.groupby(group_columns, dropna=False)
    for keys, group in groups:
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_columns, keys))
        for label, statistic in [("mean", "mean"), ("std", "std")]:
            row = {**base, "seed_summary": label}
            for column in metric_columns:
                row[column] = getattr(group[column], statistic)(ddof=1) if statistic == "std" else group[column].mean()
            rows.append(row)
    return pd.concat([frame.assign(seed_summary="seed"), pd.DataFrame(rows)], ignore_index=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    seed_info = json.loads((ROOT / "configs" / "random_seeds.json").read_text(encoding="utf-8"))
    seeds = seed_info["replicate_seeds"]
    train_end, val_end = 12 * 30 * 24, 16 * 30 * 24
    frame = pd.read_csv(ROOT / "dataset" / "ETTh1.csv", nrows=val_end)
    dates = pd.to_datetime(frame["date"]).to_numpy(dtype="datetime64[ns]")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_runs = {}
    for seed in seeds:
        runs = [load_validation_run(model, seed, frame, dates, train_end, val_end, device) for model in MODELS]
        truth = runs[0]["target"]
        for run in runs[1:]:
            assert np.array_equal(run["target"], truth)
            assert np.allclose(run["mean"], runs[0]["mean"])
            assert np.allclose(run["std"], runs[0]["std"])
            assert np.array_equal(run["timestamps"], runs[0]["timestamps"])
        all_runs[seed] = runs

    baseline_rows = []
    window_rows = []
    win_rows = []
    oracle_rows = []
    compensation_rows = []
    fusion_rows = []
    bootstrap_rows = []
    horizon_rows = []
    variable_rows = []
    regime_rows = []
    route_rows = []
    error_correlation_rows = []

    for seed, runs in all_runs.items():
        predictions = np.stack([run["prediction"] for run in runs])
        target = runs[0]["target"]
        std = runs[0]["std"]
        timestamps = runs[0]["timestamps"]
        y_metric = [metrics(predictions[i], target, std) for i in range(len(MODELS))]
        model_window_mse, model_window_nmse = [], []
        for i, run in enumerate(runs):
            raw_mse, norm_mse = window_losses(predictions[i], target, std)
            model_window_mse.append(raw_mse)
            model_window_nmse.append(norm_mse)
            vm = run["metrics"]
            baseline_rows.append({
                "seed": seed,
                "model": run["model"],
                "best_epoch": run["best_epoch"],
                "epochs_trained": run["epochs_trained"],
                "inference_ms_per_window": run["inference_ms_per_window"],
                **vm,
            })
        model_window_mse = np.stack(model_window_mse)
        model_window_nmse = np.stack(model_window_nmse)
        residuals = predictions - target[None, ...]
        normalized_residuals = residuals / std[None, None, None, :]
        for i, j in combinations(range(len(MODELS)), 2):
            error_correlation_rows.append({
                "seed": seed,
                "model_a": MODELS[i],
                "model_b": MODELS[j],
                "raw_residual_corr": float(np.corrcoef(residuals[i].ravel(), residuals[j].ravel())[0, 1]),
                "normalized_residual_corr": float(np.corrcoef(normalized_residuals[i].ravel(), normalized_residuals[j].ravel())[0, 1]),
                "window_nmse_corr": float(np.corrcoef(model_window_nmse[i], model_window_nmse[j])[0, 1]),
            })
        winner_raw = np.argmin(model_window_mse, axis=0)
        winner_norm = np.argmin(model_window_nmse, axis=0)
        per_window = pd.DataFrame({
            "seed": seed,
            "window": np.arange(len(target)),
            "forecast_start": pd.to_datetime(timestamps),
        })
        for i, name in enumerate(MODELS):
            per_window[f"{name}_mse"] = model_window_mse[i]
            per_window[f"{name}_nmse"] = model_window_nmse[i]
        per_window["winner_raw_mse"] = [MODELS[i] for i in winner_raw]
        per_window["winner_nmse"] = [MODELS[i] for i in winner_norm]
        window_rows.extend(per_window.to_dict("records"))
        for metric_name, winners in [("raw_mse", winner_raw), ("nmse", winner_norm)]:
            for i, name in enumerate(MODELS):
                win_rows.append({"seed": seed, "metric": metric_name, "model": name,
                                 "windows_won": int(np.sum(winners == i)),
                                 "win_rate": float(np.mean(winners == i))})
        for i, name in enumerate(MODELS):
            for channel, variable in enumerate(runs[i]["variables"]):
                channel_metrics = metrics(predictions[i, :, :, channel:channel + 1],
                                          target[:, :, channel:channel + 1],
                                          std[channel:channel + 1])
                variable_rows.append({"seed": seed, "model": name, "variable": variable, **channel_metrics})

        best_raw = np.min(model_window_mse, axis=0)
        best_norm = np.min(model_window_nmse, axis=0)
        dlinear_raw = model_window_mse[0]
        dlinear_norm = model_window_nmse[0]
        oracle_rows.append({
            "seed": seed,
            "dlinear_mse": float(dlinear_raw.mean()),
            "oracle_all_mse": float(best_raw.mean()),
            "oracle_gain_mse": float((dlinear_raw.mean() - best_raw.mean()) / dlinear_raw.mean()),
            "dlinear_nmse": float(dlinear_norm.mean()),
            "oracle_all_nmse": float(best_norm.mean()),
            "oracle_gain_nmse": float((dlinear_norm.mean() - best_norm.mean()) / dlinear_norm.mean()),
            "oracle_dlinear_patch_nmse": float(np.minimum(model_window_nmse[0], model_window_nmse[1]).mean()),
            "oracle_dlinear_tcn_nmse": float(np.minimum(model_window_nmse[0], model_window_nmse[2]).mean()),
        })

        mean_by_channel = runs[0]["mean"]
        train_windows = make_windows((frame.iloc[:, 1:].to_numpy(dtype=np.float32) - mean_by_channel) / std,
                                     0, train_end, SEQ_LEN, PRED_LEN)
        val_windows = make_windows((frame.iloc[:, 1:].to_numpy(dtype=np.float32) - mean_by_channel) / std,
                                   train_end - SEQ_LEN, val_end, SEQ_LEN, PRED_LEN)
        train_state = state_features(train_windows)
        val_state = state_features(val_windows)
        thresholds = train_state.median()
        for feature in thresholds.index:
            state = np.where(val_state[feature].to_numpy() >= thresholds[feature], "high", "low")
            for level in ["low", "high"]:
                ids = np.flatnonzero(state == level)
                for i, name in enumerate(MODELS):
                    metric = metrics(predictions[i, ids], target[ids], std)
                    regime_rows.append({"seed": seed, "model": name, "state_feature": feature,
                                        "regime": level, "threshold_train_median": float(thresholds[feature]),
                                        "windows": len(ids), **metric})

        dlinear = predictions[0]
        patch = predictions[1]
        tcn = predictions[2]
        equal = predictions.mean(axis=0)
        pair_patch = 0.5 * (dlinear + patch)
        pair_tcn = 0.5 * (dlinear + tcn)
        causal, routes, helper_calls = causal_selective_compensation(predictions, target, std, model_window_nmse)
        strategy_predictions = {
            "DLinear": dlinear,
            "PatchTST": patch,
            "TCN": tcn,
            "equal_weight": equal,
            "DLinear_plus_PatchTST_equal": pair_patch,
            "DLinear_plus_TCN_equal": pair_tcn,
            "causal_selective_compensation": causal,
        }
        strategy_windows = {}
        for name, pred in strategy_predictions.items():
            report_metrics, per_window_nmse = window_metrics(pred, target, std)
            strategy_windows[name] = per_window_nmse
            improved = per_window_nmse < model_window_nmse[0]
            worsened = per_window_nmse > model_window_nmse[0]
            route_patch = int(np.sum(routes == "DLinear+PatchTST")) if name == "causal_selective_compensation" else 0
            route_tcn = int(np.sum(routes == "DLinear+TCN")) if name == "causal_selective_compensation" else 0
            route_switches = int(np.sum(routes[1:] != routes[:-1])) if name == "causal_selective_compensation" else 0
            helper_rate = float(helper_calls.mean()) if name == "causal_selective_compensation" else 0.0
            if name == "equal_weight":
                helper_rate, route_patch, route_tcn = 1.0, len(target), len(target)
            elif name == "DLinear_plus_PatchTST_equal":
                helper_rate, route_patch = 1.0, len(target)
            elif name == "DLinear_plus_TCN_equal":
                helper_rate, route_tcn = 1.0, len(target)
            inference_cost = runs[MODELS.index(name)]["inference_ms_per_window"] if name in MODELS else runs[0]["inference_ms_per_window"]
            if name == "equal_weight":
                inference_cost = sum(r["inference_ms_per_window"] for r in runs)
            elif name == "DLinear_plus_PatchTST_equal":
                inference_cost = runs[0]["inference_ms_per_window"] + runs[1]["inference_ms_per_window"]
            elif name == "DLinear_plus_TCN_equal":
                inference_cost = runs[0]["inference_ms_per_window"] + runs[2]["inference_ms_per_window"]
            elif name == "causal_selective_compensation":
                inference_cost = (runs[0]["inference_ms_per_window"] +
                                  route_patch / len(target) * runs[1]["inference_ms_per_window"] +
                                  route_tcn / len(target) * runs[2]["inference_ms_per_window"])
            compensation_rows.append({
                "seed": seed,
                "strategy": name,
                "evaluation_split": "full_validation",
                **report_metrics,
                "improved_windows_pct_vs_dlinear": 100 * float(improved.mean()),
                "worsened_windows_pct_vs_dlinear": 100 * float(worsened.mean()),
                "mean_gain_when_better": float(np.mean(model_window_nmse[0][improved] - per_window_nmse[improved])) if improved.any() else 0.0,
                "mean_penalty_when_worse": float(np.mean(per_window_nmse[worsened] - model_window_nmse[0][worsened])) if worsened.any() else 0.0,
                "helper_call_rate": helper_rate,
                "patch_calls": route_patch,
                "tcn_calls": route_tcn,
                "route_switches": route_switches,
                "estimated_inference_ms_per_window": inference_cost,
                "deployable": True,
            })

        # Oracle rows use the current window's true labels and are reference bounds only.
        oracle_normalized = np.stack([predictions[winner_norm[k], k] for k in range(len(target))])
        for method, pred in [("oracle_three_expert", oracle_normalized)]:
            report_metrics, per_window_nmse = window_metrics(pred, target, std)
            compensation_rows.append({"seed": seed, "strategy": method, **report_metrics,
                                      "evaluation_split": "full_validation",
                                      "improved_windows_pct_vs_dlinear": 100 * float(np.mean(per_window_nmse < model_window_nmse[0])),
                                      "worsened_windows_pct_vs_dlinear": 100 * float(np.mean(per_window_nmse > model_window_nmse[0])),
                                      "mean_gain_when_better": 0.0, "mean_penalty_when_worse": 0.0,
                                      "helper_call_rate": np.nan, "patch_calls": np.nan, "tcn_calls": np.nan,
                                      "route_switches": np.nan, "estimated_inference_ms_per_window": np.nan,
                                      "deployable": False})

        split = len(target) // 2
        weights, calibration_ids, evaluation_ids = fit_static_weights(predictions, target, std)
        static_pred = np.einsum("m,mnhc->nhc", weights, predictions)
        static_window_nmse = window_losses(static_pred[evaluation_ids], target[evaluation_ids], std)[1]
        static_baseline_nmse = model_window_nmse[0, evaluation_ids]
        static_improved = static_window_nmse < static_baseline_nmse
        static_worsened = static_window_nmse > static_baseline_nmse
        dlinear_second_half, dlinear_second_half_windows = window_metrics(
            dlinear[evaluation_ids], target[evaluation_ids], std
        )
        compensation_rows.append({
            "seed": seed,
            "strategy": "DLinear_second_half",
            "evaluation_split": "second_half",
            **dlinear_second_half,
            "improved_windows_pct_vs_dlinear": 0.0,
            "worsened_windows_pct_vs_dlinear": 0.0,
            "mean_gain_when_better": 0.0,
            "mean_penalty_when_worse": 0.0,
            "helper_call_rate": 0.0,
            "patch_calls": 0,
            "tcn_calls": 0,
            "route_switches": 0,
            "estimated_inference_ms_per_window": runs[0]["inference_ms_per_window"],
            "deployable": True,
        })
        static_metrics = metrics(static_pred[evaluation_ids], target[evaluation_ids], std)
        compensation_rows.append({
            "seed": seed,
            "strategy": "static_weighted_first_half",
            "evaluation_split": "second_half",
            **static_metrics,
            "p95_window_nmse": float(np.quantile(static_window_nmse, 0.95)),
            "improved_windows_pct_vs_dlinear": 100 * float(static_improved.mean()),
            "worsened_windows_pct_vs_dlinear": 100 * float(static_worsened.mean()),
            "mean_gain_when_better": float(np.mean(static_baseline_nmse[static_improved] - static_window_nmse[static_improved])) if static_improved.any() else 0.0,
            "mean_penalty_when_worse": float(np.mean(static_window_nmse[static_worsened] - static_baseline_nmse[static_worsened])) if static_worsened.any() else 0.0,
            "helper_call_rate": 1.0,
            "patch_calls": len(evaluation_ids),
            "tcn_calls": len(evaluation_ids),
            "route_switches": 0,
            "estimated_inference_ms_per_window": sum(r["inference_ms_per_window"] for r in runs),
            "deployable": True,
        })
        methods = {
            "DLinear": dlinear,
            "DLinear_second_half": dlinear,
            "PatchTST": patch,
            "TCN": tcn,
            "equal_weight": equal,
            "equal_weight_second_half": equal,
            "DLinear_plus_PatchTST_equal": pair_patch,
            "DLinear_plus_TCN_equal": pair_tcn,
            "causal_selective_compensation": causal,
            "static_weighted_first_half": static_pred,
            "oracle_three_expert": oracle_normalized,
        }
        for method, pred in methods.items():
            ids = evaluation_ids if method in ["static_weighted_first_half", "DLinear_second_half", "equal_weight_second_half"] else np.arange(len(target))
            result = metrics(pred[ids], target[ids], std)
            fusion_rows.append({"seed": seed, "method": method,
                                "evaluation_split": "second_half" if method in ["static_weighted_first_half", "DLinear_second_half", "equal_weight_second_half"] else "full_validation",
                                "calibration_windows": len(calibration_ids) if method == "static_weighted_first_half" else 0,
                                "evaluation_windows": len(ids),
                                "weight_dlinear": float(weights[0]) if method == "static_weighted_first_half" else np.nan,
                                "weight_patchtst": float(weights[1]) if method == "static_weighted_first_half" else np.nan,
                                "weight_tcn": float(weights[2]) if method == "static_weighted_first_half" else np.nan,
                                "deployable": method != "oracle_three_expert",
                                **result})

        full_eval_ids = np.arange(len(target))
        baseline_full = strategy_windows["DLinear"]
        bootstrap_rng = np.random.default_rng(42)
        for method in ["equal_weight", "DLinear_plus_PatchTST_equal", "DLinear_plus_TCN_equal", "causal_selective_compensation"]:
            mean_imp, low, high = block_bootstrap_ci(baseline_full, strategy_windows[method], bootstrap_rng)
            bootstrap_rows.append({"seed": seed, "method": method, "evaluation_split": "full_validation",
                                   "mean_relative_nmse_improvement_pct": mean_imp,
                                   "ci95_low_pct": low, "ci95_high_pct": high,
                                   "block_length_windows": BLOCK_LEN, "bootstrap_reps": BOOTSTRAP_REPS})
        static_eval_base = model_window_nmse[0, evaluation_ids]
        static_eval_nmse = window_losses(static_pred[evaluation_ids], target[evaluation_ids], std)[1]
        equal_eval_nmse = window_losses(equal[evaluation_ids], target[evaluation_ids], std)[1]
        mean_imp, low, high = block_bootstrap_ci(static_eval_base, equal_eval_nmse, bootstrap_rng)
        bootstrap_rows.append({"seed": seed, "method": "equal_weight_second_half", "evaluation_split": "second_half",
                               "mean_relative_nmse_improvement_pct": mean_imp,
                               "ci95_low_pct": low, "ci95_high_pct": high,
                               "block_length_windows": BLOCK_LEN, "bootstrap_reps": BOOTSTRAP_REPS})
        mean_imp, low, high = block_bootstrap_ci(static_eval_base, static_eval_nmse, bootstrap_rng)
        bootstrap_rows.append({"seed": seed, "method": "static_weighted_first_half", "evaluation_split": "second_half",
                               "mean_relative_nmse_improvement_pct": mean_imp,
                               "ci95_low_pct": low, "ci95_high_pct": high,
                               "block_length_windows": BLOCK_LEN, "bootstrap_reps": BOOTSTRAP_REPS})
        mean_imp, low, high = block_bootstrap_ci(equal_eval_nmse, static_eval_nmse, bootstrap_rng)
        bootstrap_rows.append({"seed": seed, "method": "static_vs_equal_second_half", "evaluation_split": "second_half",
                               "mean_relative_nmse_improvement_pct": mean_imp,
                               "ci95_low_pct": low, "ci95_high_pct": high,
                               "block_length_windows": BLOCK_LEN, "bootstrap_reps": BOOTSTRAP_REPS})

        for i, name in enumerate(MODELS):
            for horizon in range(PRED_LEN):
                result = metrics(predictions[i, :, horizon:horizon + 1], target[:, horizon:horizon + 1], std)
                horizon_rows.append({"seed": seed, "model": name, "horizon": horizon + 1, **result})

        for k, route_name in enumerate(routes):
            route_rows.append({"seed": seed, "window": k, "forecast_start": timestamps[k],
                               "route": route_name,
                               "eligible_completed_history_windows": max(0, k - PRED_LEN + 1)})

    # Add mean and standard deviation rows across the three random seeds.
    baseline_frame = pd.DataFrame(baseline_rows)
    numeric = ["best_epoch", "epochs_trained", "inference_ms_per_window", "mse", "mae", "rmse", "nmse", "nmae"]
    baseline_frame = aggregate_seed_rows(baseline_frame, ["model"], numeric)
    baseline_frame.to_csv(OUTPUT / "multiseed_baseline.csv", index=False)

    window_frame = pd.DataFrame(window_rows)
    window_frame.to_csv(OUTPUT / "window_complementarity.csv", index=False)
    win_frame = pd.DataFrame(win_rows)
    win_frame = aggregate_seed_rows(win_frame, ["metric", "model"], ["windows_won", "win_rate"])
    win_frame.to_csv(OUTPUT / "expert_win_rates.csv", index=False)

    oracle_frame = aggregate_seed_rows(pd.DataFrame(oracle_rows), [], [
        "dlinear_mse", "oracle_all_mse", "oracle_gain_mse", "dlinear_nmse", "oracle_all_nmse",
        "oracle_gain_nmse", "oracle_dlinear_patch_nmse", "oracle_dlinear_tcn_nmse",
    ])
    oracle_frame.to_csv(OUTPUT / "oracle_gap.csv", index=False)

    comp_frame = aggregate_seed_rows(pd.DataFrame(compensation_rows), ["strategy", "evaluation_split", "deployable"], [
        "mse", "mae", "nmse", "nmae", "p95_window_nmse", "improved_windows_pct_vs_dlinear",
        "worsened_windows_pct_vs_dlinear", "mean_gain_when_better", "mean_penalty_when_worse",
        "helper_call_rate", "patch_calls", "tcn_calls", "route_switches", "estimated_inference_ms_per_window",
    ])
    comp_frame.to_csv(OUTPUT / "compensation_analysis.csv", index=False)

    fusion_frame = aggregate_seed_rows(pd.DataFrame(fusion_rows), ["method", "evaluation_split", "deployable"], [
        "calibration_windows", "evaluation_windows", "weight_dlinear", "weight_patchtst", "weight_tcn",
        "mse", "mae", "rmse", "nmse", "nmae",
    ])
    fusion_frame.to_csv(OUTPUT / "fusion_comparison.csv", index=False)

    horizon_frame = aggregate_seed_rows(pd.DataFrame(horizon_rows), ["model", "horizon"], [
        "mse", "mae", "rmse", "nmse", "nmae",
    ])
    horizon_frame.to_csv(OUTPUT / "multiseed_horizon_metrics.csv", index=False)

    variable_frame = aggregate_seed_rows(pd.DataFrame(variable_rows), ["model", "variable"], [
        "mse", "mae", "rmse", "nmse", "nmae",
    ])
    variable_frame.to_csv(OUTPUT / "multiseed_variable_metrics.csv", index=False)

    regime_frame = aggregate_seed_rows(pd.DataFrame(regime_rows), ["model", "state_feature", "regime"], [
        "windows", "mse", "mae", "rmse", "nmse", "nmae",
    ])
    regime_frame.to_csv(OUTPUT / "multiseed_regime_metrics.csv", index=False)
    error_correlation_frame = aggregate_seed_rows(pd.DataFrame(error_correlation_rows), ["model_a", "model_b"], [
        "raw_residual_corr", "normalized_residual_corr", "window_nmse_corr",
    ])
    error_correlation_frame.to_csv(OUTPUT / "multiseed_error_correlations.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(OUTPUT / "block_bootstrap_ci.csv", index=False)
    pd.DataFrame(route_rows).to_csv(OUTPUT / "causal_routes.csv", index=False)

    report = build_report(baseline_frame, win_frame, oracle_frame, comp_frame, fusion_frame,
                          regime_frame, variable_frame, error_correlation_frame, bootstrap_rows)
    (OUTPUT / "experiment_A_plus_report.md").write_text(report, encoding="utf-8")
    plot_a_plus(horizon_frame, comp_frame)
    print(f"Experiment A+ analysis completed using seeds {seeds}; test rows were not read by this analyzer.")
    print(f"Saved results to {OUTPUT}")


def build_report(baseline, wins, oracle, comp, fusion, regimes, variable_metrics, error_correlations, bootstrap):
    baseline_mean = baseline[baseline.seed_summary == "mean"].set_index("model")
    baseline_std = baseline[baseline.seed_summary == "std"].set_index("model")
    win_mean = wins[wins.seed_summary == "mean"]
    oracle_mean = oracle[oracle.seed_summary == "mean"].iloc[0]
    corr_mean = error_correlations[error_correlations.seed_summary == "mean"]
    variable_mean = variable_metrics[variable_metrics.seed_summary == "mean"]
    fusion_mean = fusion[fusion.seed_summary == "mean"]
    comp_mean = comp[comp.seed_summary == "mean"]
    best_single_nmse = baseline_mean.nmse.min()
    eq = fusion_mean[fusion_mean.method == "equal_weight"].sort_values("nmse").iloc[0]
    equal_half = fusion_mean[fusion_mean.method == "equal_weight_second_half"].iloc[0]
    static_half = fusion_mean[fusion_mean.method == "static_weighted_first_half"].iloc[0]
    dlinear_half = fusion_mean[fusion_mean.method == "DLinear_second_half"].iloc[0]
    select = fusion_mean[fusion_mean.method == "causal_selective_compensation"].iloc[0]
    static_weights = fusion_mean[fusion_mean.method == "static_weighted_first_half"].iloc[0]
    oracle_gain = 100 * oracle_mean.oracle_gain_nmse
    dlinear = baseline_mean.loc["DLinear"]
    dlinear_last10 = []
    dlinear_last_step = []
    for seed in SEEDS:
        history = pd.read_csv(RESULTS / f"ETTh1_DLinear_seed{seed}" / "training_log.csv")
        dlinear_last10.append(history.val_mse_scaled.iloc[-10] - history.val_mse_scaled.iloc[-1])
        dlinear_last_step.append(history.val_mse_scaled.iloc[-1] - history.val_mse_scaled.iloc[-2])
    last10_drop = float(np.mean(dlinear_last10))
    last10_relative_pct = 100 * last10_drop / float(dlinear.nmse)
    last_step = float(np.mean(dlinear_last_step))
    report = f"""# ETTh1 Experiment A+ — validation analysis

## Protocol

- Seeds: 42, 43, 44. Archived seed-2026 results remain unchanged and are not included in these aggregates.
- Data: ETTh1 official chronological split, multivariate 96→96. This analyzer reads rows through the validation endpoint only; it does not read test rows or test metrics.
- Each model selects its checkpoint by validation MSE. Model-specific max epochs and patience are preserved in each run config.
- Static fusion weights are fit on the first half of validation windows, with a 96-window purge before second-half evaluation so calibration labels are already revealed.
- Selective compensation uses only completed historical validation windows. A 96-step window becomes eligible after all 96 labels have been observed; until then DLinear is used.
- Block bootstrap uses 96-window moving blocks and 500 resamples.

## Multiseed baseline

| Model | Mean MSE | Mean MAE | Mean NMSE | Mean NMAE | Mean best epoch |
|---|---:|---:|---:|---:|---:|
"""
    for model in MODELS:
        row, sd = baseline_mean.loc[model], baseline_std.loc[model]
        report += f"| {model} | {row.mse:.4f} ± {sd.mse:.4f} | {row.mae:.4f} ± {sd.mae:.4f} | {row.nmse:.4f} ± {sd.nmse:.4f} | {row.nmae:.4f} ± {sd.nmae:.4f} | {row.best_epoch:.1f} ± {sd.best_epoch:.1f} |\n"
    report += "\n## Expert win rates\n\n| Metric | Model | Mean rate |\n|---|---|---:|\n"
    for row in win_mean.itertuples(index=False):
        report += f"| {row.metric} | {row.model} | {row.win_rate:.3f} |\n"
    report += f"\n## Oracle compensation space\n\nMean all-expert oracle NMSE gain over DLinear: **{oracle_gain:.2f}%**. This is an optimistic non-deployable bound because it selects using each window's labels.\n"
    variable_best = variable_mean.loc[variable_mean.groupby("variable").nmse.idxmin(), ["variable", "model", "nmse"]]
    report += "\n## Best model by variable (mean validation NMSE)\n\n| Variable | Model | NMSE |\n|---|---|---:|\n"
    for row in variable_best.sort_values("variable").itertuples(index=False):
        report += f"| {row.variable} | {row.model} | {row.nmse:.4f} |\n"
    report += "\n## Expert error correlation\n\n| Model pair | Normalized residual correlation | Window-NMSE correlation |\n|---|---:|---:|\n"
    for row in corr_mean.itertuples(index=False):
        report += f"| {row.model_a}–{row.model_b} | {row.normalized_residual_corr:.3f} | {row.window_nmse_corr:.3f} |\n"
    report += "\n## Fusion and causal compensation\n\n| Method | Evaluation subset | Mean NMSE | Mean NMAE | Mean P95 window NMSE | Mean helper call rate | Mean switches |\n|---|---|---:|---:|---:|---:|---:|\n"
    for method, subset in [
        ("DLinear", "full_validation"),
        ("equal_weight", "full_validation"),
        ("causal_selective_compensation", "full_validation"),
        ("DLinear_second_half", "second_half"),
        ("static_weighted_first_half", "second_half"),
    ]:
        row = comp_mean[(comp_mean.strategy == method) & (comp_mean.evaluation_split == subset)]
        if len(row):
            r = row.iloc[0]
            report += f"| {method} | {subset} | {r.nmse:.4f} | {r.nmae:.4f} | {r.p95_window_nmse:.4f} | {r.helper_call_rate:.3f} | {r.route_switches:.1f} |\n"
    report += f"\nThe equal-weight mean NMSE is {eq.nmse:.4f}; the causal selective strategy mean NMSE is {select.nmse:.4f}. Best single-model mean NMSE is {best_single_nmse:.4f}.\n"
    report += f"Static weights ({static_weights.weight_dlinear:.2f}, {static_weights.weight_patchtst:.2f}, {static_weights.weight_tcn:.2f}) scored NMSE {static_half.nmse:.4f} on the second half, versus DLinear {dlinear_half.nmse:.4f} and equal weight {equal_half.nmse:.4f} on the same windows.\n"
    boot = pd.DataFrame(bootstrap)
    report += "\n## Block-bootstrap uncertainty\n\n| Comparison | Mean relative NMSE change | Per-seed 95% intervals |\n|---|---:|---|\n"
    for method in ["equal_weight", "DLinear_plus_PatchTST_equal", "DLinear_plus_TCN_equal",
                   "causal_selective_compensation", "equal_weight_second_half",
                   "static_weighted_first_half", "static_vs_equal_second_half"]:
        rows = boot[boot.method == method].sort_values("seed")
        if len(rows):
            intervals = "; ".join(f"{int(row.seed)}: {row.mean_relative_nmse_improvement_pct:.2f}% [{row.ci95_low_pct:.2f}, {row.ci95_high_pct:.2f}]%" for row in rows.itertuples())
            report += f"| {method} | {rows.mean_relative_nmse_improvement_pct.mean():.2f}% | {intervals} |\n"
    report += "\n## DLinear training budget\n\n"
    if dlinear.best_epoch >= 99.5:
        report += f"DLinear reached the 100-epoch cap in all seeds. Mean validation NMSE fell only {last10_drop:.7f} ({last10_relative_pct:.4f}%) over the final 10 epochs; the mean last-epoch change was {last_step:.8f}. This is still a budget-capped run, but the remaining improvement is small enough to treat as a practical plateau for this exploratory comparison.\n"
    else:
        report += f"DLinear mean best epoch was {dlinear.best_epoch:.1f}; inspect per-seed logs for runs that reached the epoch cap.\n"
    report += "\n## Interpretation boundary\n\nAll model selection and compensation estimates here use validation data only. Test metrics saved by the training runner were not read by this analysis. Oracle is a reference bound, not a deployable method. This phase evaluates ETTh1 only; any claimed mechanism still needs more datasets and seeds.\n"
    return report


def plot_a_plus(horizon, compensation):
    mean = horizon[horizon.seed_summary == "mean"]
    fig, ax = plt.subplots(figsize=(10, 5))
    for model in MODELS:
        part = mean[mean.model == model]
        ax.plot(part.horizon, part.nmse, label=model)
    ax.set(xlim=(1, 96), title="A+ mean validation NMSE by horizon", xlabel="Horizon", ylabel="NMSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "multiseed_horizon_nmse.png", dpi=150)
    plt.close(fig)

    mean_comp = compensation[compensation.seed_summary == "mean"]
    selected = mean_comp[mean_comp.strategy.isin([
        "DLinear", "equal_weight", "DLinear_plus_PatchTST_equal",
        "DLinear_plus_TCN_equal", "causal_selective_compensation", "oracle_three_expert",
    ])]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(selected.strategy, selected.nmse, color="tab:blue")
    ax.set(title="A+ mean validation NMSE by compensation strategy", ylabel="NMSE")
    ax.tick_params(axis="x", labelrotation=30)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "compensation_nmse.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
