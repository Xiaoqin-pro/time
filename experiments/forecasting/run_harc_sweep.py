"""Generate mixed-variable multi-objective data for delayed ensemble calibration.

Each row corresponds to one (dataset, seed, configuration) evaluation under the
leakage-free protocol: calibration on all validation windows, evaluation on the
official test split, feedback revealed only after each horizon block is fully
observed.

Mixed decision variables
------------------------
categorical : horizon partition (1 / 2 / 4 groups)
continuous  : forgetting factor, ridge penalty
discrete    : number of retained experts (top-k by calibration NMSE)

Objectives recorded
-------------------
nmse (accuracy), cvar90 (tail risk), runtime_seconds (cost)
"""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.forecasting_framework.harc import (
    compute_metrics,
    select_base_model,
    stream_horizon_calibration,
)
from src.forecasting_framework.prediction_cache import (
    audit_expert_caches,
    concatenate_expert_caches,
    load_expert_caches,
)


ROOT = Path(__file__).resolve().parents[2]
PARTITIONS = {
    "p1": [(0, 96)],
    "p2": [(0, 48), (48, 96)],
    "p4": [(0, 24), (24, 48), (48, 72), (72, 96)],
}
FORGETTING = [0.9, 0.99, 0.999]
ALPHA = [0.1, 1.0]
TOP_K = [6, 3]


def normalized_mse(cache, end):
    error = (
        cache.y_pred[:end] - cache.y_true[:end]
    ) / cache.train_std[None, None, :]
    return float(np.mean(error ** 2))


def select_top_k(caches, calibration_end, k):
    if k >= len(caches):
        return dict(caches)
    scores = {
        model: normalized_mse(cache, calibration_end)
        for model, cache in caches.items()
    }
    kept = sorted(scores, key=scores.get)[:k]
    return {model: caches[model] for model in kept}


def evaluate_config(caches, config, dataset, seed, calibration_end, eval_start):
    base_model, _ = select_base_model(caches, calibration_end)
    reference = next(iter(caches.values()))
    target = reference.y_true[eval_start:]
    groups = [
        (int(start), int(end)) for start, end in config["groups"]
    ]
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    prediction = stream_horizon_calibration(
        caches,
        base_model,
        calibration_end,
        eval_start,
        groups,
        float(config["alpha"]),
        int(config["max_rows"]),
        rng,
        forgetting=float(config["forgetting"]),
        reliability=False,
    )
    runtime = time.perf_counter() - started
    metrics = compute_metrics(prediction, target, reference.train_std)
    return {
        "dataset": dataset,
        "seed": seed,
        "base_model": base_model,
        "partition": config["partition"],
        "group_count": len(groups),
        "forgetting": config["forgetting"],
        "ridge_alpha": config["alpha"],
        "top_k": config["top_k"],
        "expert_count": len(caches),
        "nmse": metrics["nmse"],
        "cvar90": metrics["cvar90"],
        "mse": metrics["mse"],
        "mae": metrics["mae"],
        "runtime_seconds": runtime,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--max-rows", type=int, default=50000)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument(
        "--output-dir", default="results/forecasting/harc_sweep"
    )
    args = parser.parse_args()
    config_path = ROOT / "configs" / "harc" / "default.json"
    models = args.models or json.loads(config_path.read_text(encoding="utf-8"))["models"]
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    grid = []
    for partition, forgetting, alpha, top_k in product(
        PARTITIONS, FORGETTING, ALPHA, TOP_K
    ):
        grid.append({
            "partition": partition,
            "groups": PARTITIONS[partition],
            "forgetting": forgetting,
            "alpha": alpha,
            "top_k": top_k,
            "max_rows": args.max_rows,
        })
    my_grid = [
        config for index, config in enumerate(grid)
        if index % args.shards == args.shard
    ]
    print(
        f"shard={args.shard}/{args.shards} configs={len(my_grid)} "
        f"of total={len(grid)}",
        flush=True,
    )

    rows = []
    output_path = output_dir / f"sweep_shard{args.shard}.csv"
    for dataset in args.datasets:
        for seed in args.seeds:
            print(f"Loading {dataset} seed={seed}", flush=True)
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
                    raise RuntimeError(
                        f"{dataset} seed={seed} {split}: {audit['errors']}"
                    )
            combined = concatenate_expert_caches(validation, test)
            calibration_end = len(next(iter(validation.values())).timestamps)
            eval_start = calibration_end

            for config in my_grid:
                selected = select_top_k(combined, calibration_end, config["top_k"])
                print(
                    f"Evaluating {dataset} seed={seed} {config['partition']} "
                    f"f={config['forgetting']} alpha={config['alpha']} "
                    f"k={config['top_k']}",
                    flush=True,
                )
                row = evaluate_config(
                    selected,
                    config,
                    dataset,
                    seed,
                    calibration_end,
                    eval_start,
                )
                rows.append(row)
                pd.DataFrame(rows).to_csv(output_path, index=False)
            del validation, test, combined

    print(f"Wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
