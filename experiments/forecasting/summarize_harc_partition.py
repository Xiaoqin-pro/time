"""Merge horizon-partition policies and build Pareto diagnostics."""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def pareto_rows(frame):
    selected = []
    for _, row in frame.iterrows():
        dominated = (
            (frame["val_nmse"] <= row["val_nmse"])
            & (frame["val_cvar90"] <= row["val_cvar90"])
            & (
                (frame["val_nmse"] < row["val_nmse"])
                | (frame["val_cvar90"] < row["val_cvar90"])
            )
        ).any()
        if not dominated:
            selected.append(row)
    return pd.DataFrame(selected).sort_values("val_nmse")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default="results/forecasting/harc_partition"
    )
    parser.add_argument(
        "--output-dir", default="results/forecasting/harc_partition"
    )
    args = parser.parse_args()
    root = ROOT / args.root
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    policies = []
    methods = []
    frontiers = []
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        policy_path = directory / "policy_evaluation.csv"
        method_path = directory / "method_comparison.csv"
        if policy_path.is_file():
            frame = pd.read_csv(policy_path)
            policies.append(frame)
            for (dataset, seed), group in frame.groupby(["dataset", "seed"]):
                frontier = pareto_rows(group)
                frontier["dataset"] = dataset
                frontier["seed"] = seed
                frontiers.append(frontier)
        if method_path.is_file():
            methods.append(pd.read_csv(method_path))
    if not policies:
        raise SystemExit("no partition policy results")

    policy_frame = pd.concat(policies, ignore_index=True)
    policy_frame.to_csv(
        output / "policy_evaluation_all.csv", index=False
    )
    pd.concat(frontiers, ignore_index=True).to_csv(
        output / "validation_pareto_front.csv", index=False
    )
    method_frame = pd.concat(methods, ignore_index=True)
    method_frame.to_csv(
        output / "method_comparison_all.csv", index=False
    )
    summary = method_frame.groupby(["dataset", "method"]).agg(
        seeds=("seed", "count"),
        nmse_mean=("nmse", "mean"),
        nmse_std=("nmse", "std"),
        cvar90_mean=("cvar90", "mean"),
    ).reset_index()
    fixed = summary[summary["method"] == "HARC-Fixed4"].set_index("dataset")
    summary["gain_vs_fixed4_pct"] = summary.apply(
        lambda row: 100.0 * (
            fixed.loc[row["dataset"], "nmse_mean"] - row["nmse_mean"]
        ) / fixed.loc[row["dataset"], "nmse_mean"],
        axis=1,
    )
    summary.to_csv(output / "method_summary_all.csv", index=False)

    final = summary[summary["method"].isin([
        "HARC-Fixed4",
        "HARC-Accuracy",
        "HARC-Risk",
        "HARC-Balanced",
    ])].sort_values(["dataset", "method"])
    final.to_csv(output / "harc_partition_summary.csv", index=False)
    print(final.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
