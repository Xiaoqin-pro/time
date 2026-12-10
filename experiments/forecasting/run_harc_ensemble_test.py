"""Evaluate HARC-E (equal-average anchored delayed residual calibration) on test."""

import argparse
import json
from pathlib import Path
import time

import pandas as pd

from experiments.forecasting.run_delayed_baselines import (
    run_dataset_seed as run_delayed_methods,
)
from src.forecasting_framework.harc_ensemble import run_ensemble_methods
from src.forecasting_framework.prediction_cache import (
    audit_expert_caches,
    concatenate_expert_caches,
    load_expert_caches,
)


ROOT = Path(__file__).resolve().parents[2]
FAIR_METHODS = {"Static Horizon Weighting", "Delayed Horizon Weighting"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/harc/default.json")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--output-dir", default="results/forecasting/harc_e_test")
    args = parser.parse_args()

    base_config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    datasets = args.datasets or base_config["datasets"]
    seeds = args.seeds or base_config["seeds"]
    models = args.models or base_config["models"]
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    method_rows, horizon_rows, temporal_rows = [], [], []
    started_at = time.time()
    for dataset in datasets:
        for seed in seeds:
            print(f"Loading validation/test caches: {dataset} seed={seed}", flush=True)
            validation = load_expert_caches(
                ROOT, dataset, seed, models=models,
                filename="validation_predictions.npz",
            )
            test = load_expert_caches(
                ROOT, dataset, seed, models=models,
                filename="test_predictions.npz",
            )
            for split, caches in [("validation", validation), ("test", test)]:
                audit = audit_expert_caches(caches)
                if not audit["aligned"]:
                    raise RuntimeError(f"{dataset} seed={seed} {split}: {audit['errors']}")
            combined = concatenate_expert_caches(validation, test)
            calibration_windows = len(next(iter(validation.values())).timestamps)
            config = {
                **base_config,
                "calibration_window_count": calibration_windows,
                "evaluation_start": calibration_windows,
            }

            print(f"Running HARC-E: {dataset} seed={seed}", flush=True)
            e_rows, e_horizon, e_temporal = run_ensemble_methods(
                combined, config, dataset, seed
            )
            method_rows.extend(e_rows)
            horizon_rows.extend(e_horizon)
            temporal_rows.extend(e_temporal)

            print(f"Running fair baselines: {dataset} seed={seed}", flush=True)
            fair_rows, fair_horizon, fair_temporal = run_delayed_methods(
                combined, config, dataset, seed
            )
            method_rows.extend(r for r in fair_rows if r["method"] in FAIR_METHODS)
            horizon_rows.extend(
                r for r in fair_horizon if r["method"] in FAIR_METHODS
            )
            temporal_rows.extend(
                r for r in fair_temporal if r["method"] in FAIR_METHODS
            )

            pd.DataFrame(method_rows).to_csv(
                output_dir / "method_comparison.csv", index=False
            )
            pd.DataFrame(horizon_rows).to_csv(
                output_dir / "horizon_metrics.csv", index=False
            )
            pd.DataFrame(temporal_rows).to_csv(
                output_dir / "temporal_block_metrics.csv", index=False
            )
            del validation, test, combined

    protocol = {
        "calibration": "all validation windows",
        "evaluation": "official test split",
        "anchor": "equal-average ensemble",
        "feat": "expert deviations from equal-average, normalized by train_std",
        "updates": "delayed horizon-group sufficient statistics",
        "datasets": datasets,
        "seeds": seeds,
        "models": models,
        "elapsed_seconds": time.time() - started_at,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(f"Wrote HARC-E test artifacts to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
