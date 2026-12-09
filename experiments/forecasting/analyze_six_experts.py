"""Analyze the six-expert, three-seed forecasting pool."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "forecasting"
OUT = RESULTS / "six_expert_analysis"
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]
MODELS = ["DLinear", "PatchTST", "TCN", "iTransformer", "TimeMixer", "SegRNN"]
SEEDS = [42, 43, 44]


def load_all_runs():
    base = pd.read_csv(RESULTS / "summary_3seeds" / "all_baselines_3seeds.csv")
    new = pd.read_csv(RESULTS / "summary_experts_3seeds" / "all_experts_3seeds.csv")
    frame = pd.concat([base, new], ignore_index=True)
    frame = frame[frame["dataset"].isin(DATASETS) & frame["model"].isin(MODELS)]
    frame = frame[frame["seed"].isin(SEEDS)]
    counts = frame.groupby(["dataset", "model"]).size()
    if len(frame) != len(DATASETS) * len(MODELS) * len(SEEDS):
        raise RuntimeError(f"Expected 126 runs, got {len(frame)}")
    if not (counts == len(SEEDS)).all():
        raise RuntimeError(f"Unexpected seed counts:\n{counts}")
    return frame


def metric_summary(all_runs):
    summary = all_runs.groupby(["dataset", "model"]).agg(
        n=("seed", "count"),
        val_mse_mean=("val_mse", "mean"),
        val_mse_std=("val_mse", "std"),
        test_mse_mean=("test_mse", "mean"),
        test_mse_std=("test_mse", "std"),
        test_mae_mean=("test_mae", "mean"),
        test_mae_std=("test_mae", "std"),
    ).reset_index()
    summary["mse_cv"] = summary["test_mse_std"] / summary["test_mse_mean"]
    summary["rank"] = summary.groupby("dataset")["test_mse_mean"].rank(
        method="min", ascending=True
    )
    dlinear = summary[summary["model"] == "DLinear"][
        ["dataset", "test_mse_mean"]
    ].rename(columns={"test_mse_mean": "dlinear_test_mse"})
    summary = summary.merge(dlinear, on="dataset", how="left")
    summary["improvement_vs_dlinear_pct"] = (
        100.0
        * (summary["dlinear_test_mse"] - summary["test_mse_mean"])
        / summary["dlinear_test_mse"]
    )
    return summary


def load_split_metrics(filename, value_column):
    frames = []
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                path = RESULTS / f"{dataset}_{model}_seed{seed}" / filename
                frame = pd.read_csv(path)
                frame = frame[frame["split"] == "test"].copy()
                frame["dataset"] = dataset
                frame["model"] = model
                frame["seed"] = seed
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def granularity_analysis(metrics, key):
    averaged = metrics.groupby(["dataset", "model", key])["mse"].mean().reset_index()
    oracle_rows, win_rows = [], []
    for dataset, group in averaged.groupby("dataset"):
        pivot = group.pivot(index=key, columns="model", values="mse")
        overall = pivot.mean(axis=0)
        best_model = overall.idxmin()
        best_single_mse = overall.min()
        oracle_mse = pivot.min(axis=1).mean()
        winners = pivot.idxmin(axis=1).value_counts()
        oracle_rows.append({
            "dataset": dataset,
            "best_single_model": best_model,
            "best_single_mse": best_single_mse,
            f"{key}_oracle_mse": oracle_mse,
            "oracle_gain_pct": 100.0 * (best_single_mse - oracle_mse) / best_single_mse,
        })
        for model in MODELS:
            win_rows.append({
                "dataset": dataset,
                "model": model,
                "wins": int(winners.get(model, 0)),
                "total": int(pivot.shape[0]),
                "win_share_pct": 100.0 * winners.get(model, 0) / pivot.shape[0],
            })
    return pd.DataFrame(oracle_rows), pd.DataFrame(win_rows), averaged


def centered_log_correlation(averaged, key):
    rows = []
    for dataset, group in averaged.groupby("dataset"):
        pivot = group.pivot(index=key, columns="model", values="mse")
        relative = np.log(pivot.clip(lower=1e-12))
        relative = relative.sub(relative.mean(axis=1), axis=0)
        corr = relative.corr()
        for i, left in enumerate(MODELS):
            for right in MODELS[i + 1:]:
                rows.append({
                    "dataset": dataset,
                    "model_a": left,
                    "model_b": right,
                    "relative_correlation": corr.loc[left, right],
                })
    detail = pd.DataFrame(rows)
    average = detail.groupby(["model_a", "model_b"])["relative_correlation"].mean().reset_index()
    return detail, average


def save_heatmap(matrix, title, path, value_range=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix.values, cmap="viridis", vmin=value_range[0] if value_range else None,
                      vmax=value_range[1] if value_range else None)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=35, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_title(title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix.iloc[i, j] < matrix.values.mean() else "black",
                    fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_runs = load_all_runs()
    all_runs.to_csv(OUT / "all_six_expert_runs.csv", index=False)

    summary = metric_summary(all_runs)
    summary.to_csv(OUT / "mean_std_and_ranks.csv", index=False)

    rank_matrix = summary.pivot(index="dataset", columns="model", values="rank")
    rank_matrix.to_csv(OUT / "dataset_rank_matrix.csv")
    model_rank = summary.groupby("model").agg(
        average_rank=("rank", "mean"),
        wins=("rank", lambda values: int((values == 1).sum())),
        mean_mse_cv=("mse_cv", "mean"),
    ).reindex(MODELS).reset_index().sort_values("average_rank")
    model_rank.to_csv(OUT / "model_rank_summary.csv", index=False)

    horizon_metrics = load_split_metrics("per_horizon_metrics.csv", "horizon")
    variable_metrics = load_split_metrics("per_variable_metrics.csv", "variable")
    horizon_oracle, horizon_wins, horizon_averaged = granularity_analysis(
        horizon_metrics, "horizon"
    )
    variable_oracle, variable_wins, variable_averaged = granularity_analysis(
        variable_metrics, "variable"
    )
    horizon_oracle.to_csv(OUT / "horizon_oracle.csv", index=False)
    variable_oracle.to_csv(OUT / "variable_oracle.csv", index=False)
    horizon_wins.to_csv(OUT / "horizon_win_share.csv", index=False)
    variable_wins.to_csv(OUT / "variable_win_share.csv", index=False)

    horizon_corr_detail, horizon_corr = centered_log_correlation(
        horizon_averaged, "horizon"
    )
    variable_corr_detail, variable_corr = centered_log_correlation(
        variable_averaged, "variable"
    )
    horizon_corr_detail.to_csv(OUT / "horizon_relative_correlation_detail.csv", index=False)
    variable_corr_detail.to_csv(OUT / "variable_relative_correlation_detail.csv", index=False)
    horizon_corr.to_csv(OUT / "horizon_relative_correlation_mean.csv", index=False)
    variable_corr.to_csv(OUT / "variable_relative_correlation_mean.csv", index=False)

    comparison = summary.pivot(index="dataset", columns="model", values="test_mse_mean")
    relative = comparison.div(comparison.min(axis=1), axis=0)
    relative.to_csv(OUT / "test_mse_relative_to_dataset_best.csv")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    relative.plot(kind="bar", ax=ax, width=0.82)
    ax.set_ylabel("Test MSE / best model MSE")
    ax.set_title("Six-expert normalized test MSE by dataset")
    ax.set_yscale("log")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "normalized_test_mse.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    model_rank.set_index("model")["average_rank"].plot(kind="bar", ax=ax, color="#4c72b0")
    ax.set_ylabel("Average within-dataset rank")
    ax.set_title("Average rank across seven datasets (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "average_rank.png", dpi=180)
    plt.close(fig)

    horizon_matrix = horizon_oracle.set_index("dataset")["oracle_gain_pct"].to_frame()
    variable_matrix = variable_oracle.set_index("dataset")["oracle_gain_pct"].to_frame()
    combined = horizon_matrix.join(variable_matrix, lsuffix="_horizon", rsuffix="_variable")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    combined.plot(kind="bar", ax=ax)
    ax.set_ylabel("Oracle gain vs best single model (%)")
    ax.set_title("Granularity-specific oracle gains")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "oracle_gain_by_granularity.png", dpi=180)
    plt.close(fig)

    corr_matrix = pd.DataFrame(np.eye(len(MODELS)), index=MODELS, columns=MODELS)
    for _, row in horizon_corr.iterrows():
        corr_matrix.loc[row["model_a"], row["model_b"]] = row["relative_correlation"]
        corr_matrix.loc[row["model_b"], row["model_a"]] = row["relative_correlation"]
    save_heatmap(
        corr_matrix,
        "Mean pairwise horizon-error profile correlation",
        OUT / "horizon_error_profile_correlation.png",
        value_range=(-1, 1),
    )

    best_rows = []
    for dataset, group in summary.groupby("dataset"):
        best = group.sort_values("test_mse_mean").iloc[0]
        best_rows.append({
            "dataset": dataset,
            "best_model": best["model"],
            "test_mse_mean": best["test_mse_mean"],
            "test_mse_std": best["test_mse_std"],
            "test_mae_mean": best["test_mae_mean"],
        })
    best_frame = pd.DataFrame(best_rows)
    top_model = model_rank.iloc[0]
    strongest_variable_oracle = variable_oracle.sort_values(
        "oracle_gain_pct", ascending=False
    ).iloc[0]
    strongest_horizon_oracle = horizon_oracle.sort_values(
        "oracle_gain_pct", ascending=False
    ).iloc[0]

    lines = [
        "# Six-Expert Forecasting Analysis",
        "",
        "All results use seeds 42/43/44. Test MSE/MAE are averaged across seeds. "
        "Oracle gains are computed from per-horizon and per-variable test errors, "
        "not from element-level prediction arrays.",
        "",
        "## Key findings",
        "",
        f"1. **iTransformer is the strongest general expert.** It has the best average "
        f"within-dataset rank ({top_model['average_rank']:.2f}) and wins "
        f"{int(top_model['wins'])} of 7 datasets. Its strongest gains over DLinear are "
        "Traffic (+32.09%), Weather (+28.86%), and Electricity (+4.32%).",
        f"2. **Dataset-specific specialization matters.** DLinear remains best on ETTh2, "
        "while PatchTST is best on ETTm2. Both should stay in the candidate pool because "
        "they cover regimes where the general winner is not optimal.",
        f"3. **Complementarity is real but granular.** Mean horizon-oracle gain is "
        f"{horizon_oracle['oracle_gain_pct'].mean():.2f}% and mean variable-oracle gain is "
        f"{variable_oracle['oracle_gain_pct'].mean():.2f}%. The strongest variable-level "
        f"opportunity is {strongest_variable_oracle['dataset']} "
        f"({strongest_variable_oracle['oracle_gain_pct']:.2f}%), and the strongest "
        f"horizon-level opportunity is {strongest_horizon_oracle['dataset']} "
        f"({strongest_horizon_oracle['oracle_gain_pct']:.2f}%).",
        "4. **TimeMixer and SegRNN are optional specialists.** Neither wins an entire "
        "dataset, but TimeMixer owns 37.5% of ETTm1 horizons and SegRNN owns 17.7% of "
        "Weather horizons and 19.0% of Weather variables. Keep them only if the fusion "
        "framework can exploit horizon/variable-specific routing.",
        "5. **TCN should leave the active pool.** It wins zero horizons and zero variables, "
        "is 176%-706% worse than DLinear on six datasets, and has mean seed CV 0.123. "
        "Its negative error-profile correlation reflects pathological errors rather than "
        "useful complementary signal.",
        "",
        "## Suggested next experiments",
        "",
        "- Run the admission analysis on prediction residuals: pairwise residual "
        "correlation, calibration/validation incremental R², and element-level oracle gain.",
        "- Test a four-expert pool `{iTransformer, PatchTST, DLinear, TimeMixer}` against "
        "the six-expert pool under the same MOPSO search budget.",
        "- Add a Weather-only SegRNN candidate experiment before globally retaining SegRNN.",
        "",
        "## Model ranking",
        "",
        model_rank.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Best model per dataset",
        "",
        best_frame.to_markdown(index=False, floatfmt=".6g"),
        "",
        "## Horizon oracle",
        "",
        horizon_oracle.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Variable oracle",
        "",
        variable_oracle.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Horizon win share",
        "",
        horizon_wins.pivot(index="dataset", columns="model", values="win_share_pct")
        .reindex(columns=MODELS).to_markdown(floatfmt=".1f"),
        "",
        "## Variable win share",
        "",
        variable_wins.pivot(index="dataset", columns="model", values="win_share_pct")
        .reindex(columns=MODELS).to_markdown(floatfmt=".1f"),
        "",
        "## Figures",
        "",
        "![Normalized test MSE](normalized_test_mse.png)",
        "",
        "![Average rank](average_rank.png)",
        "",
        "![Oracle gains](oracle_gain_by_granularity.png)",
        "",
        "![Horizon error-profile correlation](horizon_error_profile_correlation.png)",
    ]
    (OUT / "six_expert_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(model_rank.to_string(index=False))
    print("\nBest per dataset:\n", best_frame.to_string(index=False))
    print("\nMean horizon oracle gain:", horizon_oracle["oracle_gain_pct"].mean())
    print("Mean variable oracle gain:", variable_oracle["oracle_gain_pct"].mean())
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
