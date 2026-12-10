"""Run HARC V1 method comparisons on frozen validation predictions."""

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.forecasting.analyze_expert_residuals import diagnose
from src.forecasting_framework.harc import run_all_methods
from src.forecasting_framework.prediction_cache import (
    audit_expert_caches,
    load_expert_caches,
)


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/harc/default.json")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--output-dir", default="results/forecasting/harc_v1")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    datasets = args.datasets or config["datasets"]
    seeds = args.seeds or config["seeds"]
    models = args.models or config["models"]
    if args.smoke:
        datasets = ["ETTh1"]
        seeds = [42]

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_rows, method_rows, horizon_rows, temporal_rows = [], [], [], []
    gate_rows = []
    diagnostic_rows = []
    correlation_dir = output_dir / "residual_correlations"
    correlation_dir.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:
        for seed in seeds:
            print(f"Loading {dataset} seed={seed}", flush=True)
            caches = load_expert_caches(
                ROOT, dataset, seed, models=models
            )
            audit = audit_expert_caches(caches)
            audit_rows.append(audit)
            if not audit["aligned"]:
                raise RuntimeError(f"Cache alignment failed: {audit['errors']}")
            if args.audit_only:
                continue

            diagnostic = diagnose(
                caches, calibration_fraction=config["calibration_fraction"]
            )
            diagnostic["residual_correlation"].to_csv(
                correlation_dir / f"{dataset}_seed{seed}.csv"
            )
            diagnostic_rows.append({
                key: value
                for key, value in diagnostic.items()
                if key != "residual_correlation"
            })

            print(f"Running HARC methods: {dataset} seed={seed}", flush=True)
            result = run_all_methods(caches, config, dataset, seed)
            method_rows.extend(result["rows"])
            horizon_rows.extend(result["horizon"])
            temporal_rows.extend(result["temporal"])
            gate_rows.extend({
                "dataset": dataset,
                "seed": seed,
                **row,
            } for row in result["gates"])

            pd.DataFrame(audit_rows).to_csv(output_dir / "cache_audit.csv", index=False)
            pd.DataFrame(method_rows).to_csv(
                output_dir / "method_comparison.csv", index=False
            )
            pd.DataFrame(horizon_rows).to_csv(
                output_dir / "horizon_metrics.csv", index=False
            )
            pd.DataFrame(temporal_rows).to_csv(
                output_dir / "temporal_block_metrics.csv", index=False
            )
            pd.DataFrame(gate_rows).to_csv(
                output_dir / "gate_weights.csv", index=False
            )
            pd.DataFrame(diagnostic_rows).to_csv(
                output_dir / "diagnostic_summary.csv", index=False
            )
            del caches

    pd.DataFrame(audit_rows).to_csv(output_dir / "cache_audit.csv", index=False)
    if args.audit_only:
        print(pd.DataFrame(audit_rows).to_string(index=False))
        return

    method_frame = pd.DataFrame(method_rows)
    method_frame.to_csv(output_dir / "method_comparison.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(output_dir / "horizon_metrics.csv", index=False)
    pd.DataFrame(temporal_rows).to_csv(
        output_dir / "temporal_block_metrics.csv", index=False
    )
    pd.DataFrame(gate_rows).to_csv(output_dir / "gate_weights.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(
        output_dir / "diagnostic_summary.csv", index=False
    )
    method_frame[
        [
            "dataset",
            "seed",
            "method",
            "base_model",
            "expert_calls",
            "runtime_seconds",
        ]
    ].to_csv(output_dir / "inference_cost.csv", index=False)
    print(f"Wrote HARC artifacts to {output_dir}")


if __name__ == "__main__":
    main()
