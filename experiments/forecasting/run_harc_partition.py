"""Search horizon partitions for HARC progressive feedback.

The partition is selected only on validation; test metrics are reported after
the selected policy is frozen.  The full candidate table is also the initial
multi-objective policy dataset for MOPSO.
"""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting_framework.harc import (
    compute_metrics,
    detailed_metrics,
    select_base_model,
    stream_horizon_calibration,
)
from src.forecasting_framework.prediction_cache import (
    audit_expert_caches,
    concatenate_expert_caches,
    load_expert_caches,
)


ROOT = Path(__file__).resolve().parents[2]


def uniform_partitions(horizon, group_counts):
    seen = set()
    output = []
    for count in group_counts:
        edges = np.linspace(0, horizon, count + 1).round().astype(int)
        groups = tuple(
            (int(edges[i]), int(edges[i + 1]))
            for i in range(count)
        )
        if groups not in seen:
            seen.add(groups)
            output.append(groups)
    return output


def run_policy(caches, base_model, config, groups, start, stop, seed):
    prediction = stream_horizon_calibration(
        caches,
        base_model,
        start,
        start,
        groups,
        float(config["ridge_alpha"]),
        int(config["max_fit_rows"]),
        np.random.default_rng(seed),
        forgetting=float(config["forgetting_factor"]),
        reliability=False,
        window_stop=stop,
    )
    return prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/harc/default.json")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument(
        "--group-counts", nargs="+", type=int,
        default=[1, 2, 3, 4, 6, 8, 12, 16, 24],
    )
    parser.add_argument("--output-dir", default="results/forecasting/harc_partition")
    args = parser.parse_args()
    base_config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    policy_rows = []
    method_rows = []
    horizon_rows = []
    temporal_rows = []

    for dataset in args.datasets:
        for seed in args.seeds:
            print(f"Loading {dataset} seed={seed}", flush=True)
            validation = load_expert_caches(
                ROOT, dataset, seed, models=base_config["models"],
                filename="validation_predictions.npz",
            )
            test = load_expert_caches(
                ROOT, dataset, seed, models=base_config["models"],
                filename="test_predictions.npz",
            )
            for split, caches in (("validation", validation), ("test", test)):
                audit = audit_expert_caches(caches)
                if not audit["aligned"]:
                    raise RuntimeError(f"{dataset} seed={seed} {split}: {audit}")
            validation_size = len(next(iter(validation.values())).y_true)
            caches = concatenate_expert_caches(validation, test)
            del validation, test
            gc.collect()
            reference = next(iter(caches.values()))
            base_model, _ = select_base_model(caches, validation_size)
            horizon = reference.y_pred.shape[1]
            split = max(horizon, validation_size // 2)
            partitions = uniform_partitions(horizon, args.group_counts)
            validation_target = reference.y_true[split:validation_size]
            validation_timestamps = reference.timestamps[split:validation_size]
            test_target = reference.y_true[validation_size:]
            test_timestamps = reference.timestamps[validation_size:]

            candidates = []
            for policy_id, groups in enumerate(partitions):
                validation_prediction = run_policy(
                    caches, base_model, base_config, groups,
                    split, validation_size, seed,
                )
                test_prediction = run_policy(
                    caches, base_model, base_config, groups,
                    validation_size, len(reference.y_true), seed,
                )
                validation_metrics = compute_metrics(
                    validation_prediction, validation_target,
                    reference.train_std,
                )
                test_metrics = compute_metrics(
                    test_prediction, test_target, reference.train_std,
                )
                candidates.append({
                    "policy_id": policy_id,
                    "groups": groups,
                    "validation_prediction": validation_prediction,
                    "test_prediction": test_prediction,
                    "validation_metrics": validation_metrics,
                    "test_metrics": test_metrics,
                })
                policy_rows.append({
                    "dataset": dataset,
                    "seed": seed,
                    "policy_id": policy_id,
                    "group_count": len(groups),
                    "boundaries": json.dumps(groups),
                    "val_nmse": validation_metrics["nmse"],
                    "val_cvar90": validation_metrics["cvar90"],
                    "test_nmse": test_metrics["nmse"],
                    "test_cvar90": test_metrics["cvar90"],
                })
                print(
                    f"{dataset} seed={seed} B={len(groups)} "
                    f"val={validation_metrics['nmse']:.6f} "
                    f"test={test_metrics['nmse']:.6f}",
                    flush=True,
                )

            frame = pd.DataFrame([
                {
                    "policy_id": row["policy_id"],
                    "nmse": row["validation_metrics"]["nmse"],
                    "cvar": row["validation_metrics"]["cvar90"],
                }
                for row in candidates
            ])
            accuracy = int(frame.sort_values(["nmse", "cvar"]).iloc[0].policy_id)
            risk = int(frame.sort_values(["cvar", "nmse"]).iloc[0].policy_id)
            rank_score = (
                frame["nmse"].rank() + frame["cvar"].rank()
            )
            balanced = int(frame.loc[rank_score.idxmin(), "policy_id"])
            fixed = min(
                range(len(candidates)),
                key=lambda i: abs(len(candidates[i]["groups"]) - 4),
            )
            selected = {
                "HARC-Fixed4": candidates[fixed]["test_prediction"],
                "HARC-Accuracy": candidates[accuracy]["test_prediction"],
                "HARC-Risk": candidates[risk]["test_prediction"],
                "HARC-Balanced": candidates[balanced]["test_prediction"],
            }
            equal = np.mean(
                np.stack([
                    cache.y_pred[validation_size:] for cache in caches.values()
                ]),
                axis=0,
            )
            predictions = {
                "Best Single": caches[base_model].y_pred[validation_size:],
                "Equal Average": equal,
                **selected,
            }
            for method, prediction in predictions.items():
                metrics = compute_metrics(
                    prediction, test_target, reference.train_std
                )
                method_rows.append({
                    "dataset": dataset, "seed": seed, "method": method,
                    "base_model": base_model,
                    **{
                        key: value for key, value in metrics.items()
                        if key != "window_mse"
                    },
                })
                horizons, temporal = detailed_metrics(
                    prediction, test_target, test_timestamps
                )
                horizon_rows.extend(
                    {"dataset": dataset, "seed": seed, "method": method, **row}
                    for row in horizons
                )
                temporal_rows.extend(
                    {"dataset": dataset, "seed": seed, "method": method, **row}
                    for row in temporal
                )
            pd.DataFrame(policy_rows).to_csv(
                output / "policy_evaluation.csv", index=False
            )
            pd.DataFrame(method_rows).to_csv(
                output / "method_comparison.csv", index=False
            )
            pd.DataFrame(horizon_rows).to_csv(
                output / "horizon_metrics.csv", index=False
            )
            pd.DataFrame(temporal_rows).to_csv(
                output / "temporal_metrics.csv", index=False
            )
            del caches
            gc.collect()

    summary = pd.DataFrame(method_rows).groupby(
        ["dataset", "method"]
    ).agg(
        seeds=("seed", "count"),
        nmse_mean=("nmse", "mean"),
        nmse_std=("nmse", "std"),
        cvar90_mean=("cvar90", "mean"),
    ).reset_index()
    summary.to_csv(output / "method_summary.csv", index=False)
    print(summary.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
