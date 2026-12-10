"""Evaluate HARC with validation calibration and independent test feedback."""

import argparse
import gc
import json
from pathlib import Path
import time

import pandas as pd

from experiments.forecasting.run_delayed_baselines import (
    run_dataset_seed as run_delayed_methods,
)
from src.forecasting_framework.harc import run_all_methods
from src.forecasting_framework.prediction_cache import (
    audit_expert_caches,
    concatenate_expert_caches,
    load_expert_caches,
)


ROOT = Path(__file__).resolve().parents[2]
FAIR_METHODS = {
    "Static Horizon Weighting",
    "Delayed Horizon Weighting",
    "Delayed Global Weighting",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/harc/default.json")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--output-dir",
        default="results/forecasting/harc_v1_test",
    )
    args = parser.parse_args()

    base_config = json.loads(
        (ROOT / args.config).read_text(encoding="utf-8")
    )
    datasets = args.datasets or base_config["datasets"]
    seeds = args.seeds or base_config["seeds"]
    models = args.models or base_config["models"]
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    audit_rows = []
    method_rows = []
    horizon_rows = []
    temporal_rows = []
    gate_rows = []
    started_at = time.time()
    for dataset in datasets:
        for seed in seeds:
            print(f"Loading validation/test caches: {dataset} seed={seed}", flush=True)
            validation = load_expert_caches(
                ROOT,
                dataset,
                seed,
                models=models,
                filename="validation_predictions.npz",
            )
            test = load_expert_caches(
                ROOT,
                dataset,
                seed,
                models=models,
                filename="test_predictions.npz",
            )
            for split, caches in [("validation", validation), ("test", test)]:
                audit = audit_expert_caches(caches)
                if not audit["aligned"]:
                    raise RuntimeError(
                        f"{dataset} seed={seed} {split}: {audit['errors']}"
                    )
                audit_rows.append({"split": split, **audit})
            combined = concatenate_expert_caches(validation, test)
            calibration_windows = len(
                next(iter(validation.values())).timestamps
            )
            # The combined cache owns full copies of both splits.  Release the
            # split dictionaries before HARC allocates its prediction tensors;
            # otherwise the widest datasets exceed the 70 GB worker limit.
            del validation, test
            gc.collect()
            config = {
                **base_config,
                "calibration_window_count": calibration_windows,
                "evaluation_start": calibration_windows,
            }

            print(f"Running HARC: {dataset} seed={seed}", flush=True)
            harc_result = run_all_methods(combined, config, dataset, seed)
            method_rows.extend(harc_result["rows"])
            horizon_rows.extend(harc_result["horizon"])
            temporal_rows.extend(harc_result["temporal"])
            gate_rows.extend({
                "dataset": dataset,
                "seed": seed,
                **row,
            } for row in harc_result["gates"])

            print(f"Running fair baselines: {dataset} seed={seed}", flush=True)
            fair_rows, fair_horizon, fair_temporal = run_delayed_methods(
                combined, config, dataset, seed
            )
            method_rows.extend(
                row for row in fair_rows if row["method"] in FAIR_METHODS
            )
            horizon_rows.extend(
                row for row in fair_horizon if row["method"] in FAIR_METHODS
            )
            temporal_rows.extend(
                row for row in fair_temporal if row["method"] in FAIR_METHODS
            )

            pd.DataFrame(audit_rows).to_csv(
                output_dir / "cache_audit.csv", index=False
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
            pd.DataFrame(gate_rows).to_csv(
                output_dir / "gate_weights.csv", index=False
            )
            del combined
            gc.collect()

    method_frame = pd.DataFrame(method_rows)
    method_frame[[
        "dataset",
        "seed",
        "method",
        "base_model",
        "expert_calls",
        "runtime_seconds",
    ]].to_csv(output_dir / "inference_cost.csv", index=False)
    protocol = {
        "calibration": "all validation windows",
        "evaluation": "official test split",
        "feedback": "delayed horizon-group feedback within test",
        "datasets": datasets,
        "seeds": seeds,
        "models": models,
        "elapsed_seconds": time.time() - started_at,
    }
    (output_dir / "test_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(f"Wrote test protocol artifacts to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
