"""Analyze whether HARC is a viable paper route under delayed feedback."""

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
METHOD_ORDER = [
    "Best Single",
    "Equal Average",
    "Static Horizon Weighting",
    "Delayed Horizon Weighting",
    "Delayed Global Weighting",
    "Online Error Weighting",
    "Static Residual Calibration",
    "HARC-Base",
    "HARC-Horizon",
    "HARC-Gated",
    "HARC-Full",
]


def load_methods(harc_dir, fair_dirs):
    harc = pd.read_csv(harc_dir / "method_comparison.csv")
    fair_methods = {
        "Static Horizon Weighting",
        "Delayed Horizon Weighting",
        "Delayed Global Weighting",
    }
    frames = [harc]
    for fair_dir in fair_dirs:
        fair = pd.read_csv(fair_dir / "method_comparison.csv")
        frames.append(fair[fair["method"].isin(fair_methods)])
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(["dataset", "seed", "method"])


def bootstrap_ci(values, seed=42, samples=5000):
    rng = np.random.default_rng(seed)
    draws = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(samples)
    ])
    return np.quantile(draws, [0.025, 0.975])


def pairwise_summary(by_dataset, metric, candidate, baseline):
    if candidate not in by_dataset.columns or baseline not in by_dataset.columns:
        return None
    gain = 100.0 * (by_dataset[baseline] - by_dataset[candidate]) / by_dataset[baseline]
    gain = gain.dropna()
    ci_low, ci_high = bootstrap_ci(gain.to_numpy())
    wins = int((gain > 0).sum())
    losses = int((gain < 0).sum())
    significant_side = min(wins, losses)
    p_value = min(
        1.0,
        2.0 * sum(comb(wins + losses, k) for k in range(significant_side + 1))
        / (2.0 ** (wins + losses)),
    )
    return {
        "metric": metric,
        "candidate": candidate,
        "baseline": baseline,
        "wins": wins,
        "datasets": int(len(gain)),
        "mean_gain_pct": float(gain.mean()),
        "ci95_low_pct": float(ci_low),
        "ci95_high_pct": float(ci_high),
        "sign_test_p": p_value,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--harc-dir", default="results/forecasting/harc_v1"
    )
    parser.add_argument(
        "--fair-dirs",
        nargs="+",
        default=[
            "results/forecasting/harc_v1_fair_small",
            "results/forecasting/harc_v1_fair_electricity",
            "results/forecasting/harc_v1_fair_traffic",
        ],
    )
    parser.add_argument(
        "--output-dir", default="results/forecasting/harc_v1_route"
    )
    args = parser.parse_args()
    harc_dir = ROOT / args.harc_dir
    fair_dirs = [ROOT / path for path in args.fair_dirs]
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    methods = load_methods(harc_dir, fair_dirs)
    methods.to_csv(output_dir / "combined_method_comparison.csv", index=False)
    available = [method for method in METHOD_ORDER if method in set(methods["method"])]

    nmse = methods.groupby(["dataset", "method"])["nmse"].mean().unstack()
    cvar = methods.groupby(["dataset", "method"])["cvar90"].mean().unstack()
    nmse[available].to_csv(output_dir / "dataset_nmse.csv")
    cvar[available].to_csv(output_dir / "dataset_cvar90.csv")

    ranks = nmse[available].rank(axis=1).mean().sort_values()
    ranks.to_csv(output_dir / "average_rank.csv", header=["mean_rank"])

    rows = []
    comparisons = [
        ("HARC-Horizon", "Best Single"),
        ("HARC-Horizon", "Equal Average"),
        ("HARC-Horizon", "Delayed Horizon Weighting"),
        ("HARC-Horizon", "Online Error Weighting"),
        ("HARC-Gated", "Equal Average"),
        ("HARC-Gated", "Delayed Horizon Weighting"),
        ("Online Error Weighting", "Delayed Horizon Weighting"),
    ]
    for candidate, baseline in comparisons:
        for metric, table in [("nmse", nmse), ("cvar90", cvar)]:
            row = pairwise_summary(table, metric, candidate, baseline)
            if row is not None:
                rows.append(row)
    pairwise = pd.DataFrame(rows)
    pairwise.to_csv(output_dir / "pairwise_summary.csv", index=False)

    main_pairs = pairwise[
        (pairwise["metric"] == "nmse")
        & pairwise["candidate"].isin(["HARC-Horizon", "Online Error Weighting"])
    ]
    lines = [
        "# HARC Route Decision",
        "",
        "Validation-only development evidence. The base checkpoints used "
        "validation early stopping, so these numbers are not an independent "
        "test-set claim.",
        "",
        "## Decision",
        "",
        "Keep the route if HARC-Horizon is competitive under the delayed-feedback "
        "protocol and the leakage-aware protocol adds a defensible contribution. "
        "Drop HARC-Full unless a redesigned reliability mechanism reverses its "
        "negative ablation.",
        "",
        "## Pairwise NMSE evidence",
        "",
        main_pairs.to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Average rank",
        "",
        ranks.to_frame().reset_index().rename(
            columns={"index": "method", "mean_rank": "mean_rank"}
        ).to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Method caveats",
        "",
        "- Online Error Weighting updates from a complete 96-step target window "
        "before the next forecast origin. That feedback is unavailable in a real "
        "online deployment.",
        "- Delayed Horizon Weighting uses only feedback that is fully observed at "
        "the current forecast origin and is therefore the fair online baseline.",
        "- HARC-Horizon must isolate the value of delayed adaptation against "
        "static horizon calibration before paper-level claims.",
        "",
        "## Artifacts",
        "",
        "- `combined_method_comparison.csv`",
        "- `dataset_nmse.csv` / `dataset_cvar90.csv`",
        "- `average_rank.csv`",
        "- `pairwise_summary.csv`",
    ]
    (output_dir / "route_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(main_pairs.to_string(index=False))
    print(f"Wrote {output_dir / 'route_summary.md'}")


if __name__ == "__main__":
    main()
