"""Merge parallel HARC worker outputs and build the final report."""

import argparse
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FILES = [
    "cache_audit.csv",
    "method_comparison.csv",
    "horizon_metrics.csv",
    "temporal_block_metrics.csv",
    "gate_weights.csv",
    "diagnostic_summary.csv",
    "inference_cost.csv",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workers",
        nargs="+",
        default=[
            "results/forecasting/harc_v1_worker1",
            "results/forecasting/harc_v1_worker2",
            "results/forecasting/harc_v1_worker3",
            "results/forecasting/harc_v1_worker4",
        ],
    )
    parser.add_argument("--output-dir", default="results/forecasting/harc_v1")
    args = parser.parse_args()
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    correlation_output = output / "residual_correlations"
    correlation_output.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        frames = []
        for worker in args.workers:
            path = ROOT / worker / filename
            if path.is_file():
                frames.append(pd.read_csv(path))
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(
                output / filename, index=False
            )

    for worker in args.workers:
        source = ROOT / worker / "residual_correlations"
        if not source.is_dir():
            continue
        for path in source.glob("*.csv"):
            shutil.copy2(path, correlation_output / path.name)

    from experiments.forecasting.summarize_harc import main as summarize
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["summarize_harc", "--input-dir", args.output_dir]
        summarize()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
