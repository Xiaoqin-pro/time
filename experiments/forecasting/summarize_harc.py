"""Summarize HARC V1 method comparison across datasets and seeds."""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="results/forecasting/harc_v1")
    args = parser.parse_args()
    input_dir = ROOT / args.input_dir
    methods = pd.read_csv(input_dir / "method_comparison.csv")
    temporal = pd.read_csv(input_dir / "temporal_block_metrics.csv")
    horizon = pd.read_csv(input_dir / "horizon_metrics.csv")

    metrics = [
        "mse", "mae", "nmse", "nmae", "cvar90", "p95_window_mse",
        "expert_calls", "runtime_seconds",
    ]
    summary = methods.groupby(["dataset", "method"]).agg(
        seeds=("seed", "count"),
        **{
            f"{metric}_mean": (metric, "mean")
            for metric in metrics
        },
        **{
            f"{metric}_std": (metric, "std")
            for metric in metrics
        },
    ).reset_index()
    summary.to_csv(input_dir / "method_summary.csv", index=False)

    best_rows = []
    for dataset, group in summary.groupby("dataset"):
        best = group.sort_values("nmse_mean").iloc[0]
        baseline = group[group["method"] == "Best Single"].iloc[0]
        best_rows.append({
            "dataset": dataset,
            "best_method": best["method"],
            "best_nmse": best["nmse_mean"],
            "best_single_nmse": baseline["nmse_mean"],
            "gain_vs_best_single_pct": 100.0 * (
                baseline["nmse_mean"] - best["nmse_mean"]
            ) / baseline["nmse_mean"],
        })
    best = pd.DataFrame(best_rows)
    best.to_csv(input_dir / "best_method_by_dataset.csv", index=False)

    ablations = summary[summary["method"].isin([
        "Static Stacking",
        "Online Error Weighting",
        "Static Residual Calibration",
        "HARC-Base",
        "HARC-Horizon",
        "HARC-Gated",
        "HARC-Full",
    ])].copy()
    ablations.to_csv(input_dir / "ablation_results.csv", index=False)

    temporal_summary = temporal.groupby(
        ["dataset", "method", "block"]
    ).agg(mse_mean=("mse", "mean"), mse_std=("mse", "std")).reset_index()
    temporal_summary.to_csv(input_dir / "temporal_block_summary.csv", index=False)

    horizon_summary = horizon.groupby(
        ["dataset", "method", "horizon"]
    ).agg(mse_mean=("mse", "mean"), mse_std=("mse", "std")).reset_index()
    horizon_summary.to_csv(input_dir / "horizon_summary.csv", index=False)

    lines = [
        "# HARC V1 Report",
        "",
        "Validation-only development results. Base checkpoints used validation "
        "early stopping, so these results are not an independent final test.",
        "",
        "## Best method by dataset",
        "",
        best.to_markdown(index=False, floatfmt=".6g"),
        "",
        "## Method summary",
        "",
        summary.sort_values(["dataset", "nmse_mean"]).to_markdown(
            index=False, floatfmt=".6g"
        ),
        "",
        "## Ablation note",
        "",
        "`HARC-Base` adds bounded residual calibration; `HARC-Horizon` adds "
        "horizon-group delayed feedback; `HARC-Gated` uses calibration-only "
        "evidence to blend each horizon group with Equal Average; `HARC-Full` "
        "adds an unsuccessful drift-based reliability shrinkage ablation.",
        "",
        "## Artifacts",
        "",
        "- `cache_audit.csv`",
        "- `diagnostic_summary.csv`",
        "- `method_comparison.csv` / `method_summary.csv`",
        "- `ablation_results.csv`",
        "- `horizon_metrics.csv` / `horizon_summary.csv`",
        "- `temporal_block_metrics.csv` / `temporal_block_summary.csv`",
        "- `gate_weights.csv`",
        "- `inference_cost.csv`",
    ]
    (input_dir / "harc_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(best.to_string(index=False))
    print(f"Wrote {input_dir / 'harc_report.md'}")


if __name__ == "__main__":
    main()
