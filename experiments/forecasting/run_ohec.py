"""Evaluate overlap-aware horizon-conditioned expert collaboration."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting_framework.harc import (
    select_base_model,
    stream_horizon_calibration,
)
from src.forecasting_framework.ohec import (
    apply_gate_weights,
    method_rows,
    overlap_aware_ensemble,
    select_best_candidate,
    select_gate_weights,
)
from src.forecasting_framework.prediction_cache import (
    audit_expert_caches,
    concatenate_expert_caches,
    load_expert_caches,
)


ROOT = Path(__file__).resolve().parents[2]


def harc_horizon(caches, config, base_model, start, stop, rng):
    return stream_horizon_calibration(
        caches,
        base_model,
        start,
        start,
        config["groups"],
        float(config["ridge_alpha"]),
        int(config["max_fit_rows"]),
        rng,
        forgetting=float(config["forgetting_factor"]),
        reliability=False,
        window_stop=stop,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/harc/default.json")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--output-dir", default="results/forecasting/ohec")
    parser.add_argument("--window", type=int, default=96)
    parser.add_argument("--confidence", type=float, default=0.90)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--hac-bandwidth", type=int, default=24)
    parser.add_argument("--uncertainty-weight", type=float, default=0.5)
    parser.add_argument("--lambda-horizon", type=float, default=0.0)
    args = parser.parse_args()

    base = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    groups = [
        (int(start - 1), int(end))
        for start, end in base["horizon_groups"]
    ]
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    table_rows = []
    horizon_rows = []
    temporal_rows = []
    gate_rows = []
    for dataset in args.datasets:
        for seed in args.seeds:
            print(f"Loading {dataset} seed={seed}", flush=True)
            validation = load_expert_caches(
                ROOT, dataset, seed, models=base["models"],
                filename="validation_predictions.npz",
            )
            test = load_expert_caches(
                ROOT, dataset, seed, models=base["models"],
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
            target = reference.y_true[validation_size:]
            timestamps = reference.timestamps[validation_size:]
            base_model, _ = select_base_model(caches, validation_size)
            config = {
                "groups": groups,
                "ridge_alpha": base["ridge_alpha"],
                "max_fit_rows": base["max_fit_rows"],
                "forgetting_factor": base["forgetting_factor"],
            }
            rng = np.random.default_rng(seed)
            print(f"Running HARC: {dataset} seed={seed}", flush=True)
            harc_all = harc_horizon(
                caches, config, base_model, validation_size,
                len(reference.y_true), rng,
            )
            print(f"Running OHEC: {dataset} seed={seed}", flush=True)
            evaluation = np.arange(validation_size, len(reference.y_true))
            ohec_hac, weights, benefits = overlap_aware_ensemble(
                caches,
                groups,
                evaluation,
                window=args.window,
                confidence=args.confidence,
                eta=args.eta,
                delta=args.delta,
                hac_bandwidth=args.hac_bandwidth,
                uncertainty_weight=args.uncertainty_weight,
                lambda_horizon=args.lambda_horizon,
                use_hac=True,
            )
            ohec_no_hac, _, _ = overlap_aware_ensemble(
                caches,
                groups,
                evaluation,
                window=args.window,
                confidence=args.confidence,
                eta=args.eta,
                delta=args.delta,
                hac_bandwidth=args.hac_bandwidth,
                uncertainty_weight=args.uncertainty_weight,
                lambda_horizon=args.lambda_horizon,
                use_hac=False,
            )

            # Validation-only gate selection.  The first half calibrates HARC;
            # the second half selects the blend with OHEC.
            split = max(args.window, validation_size // 2)
            calibration_target = reference.y_true[split:validation_size]
            calibration_timestamps = reference.timestamps[split:validation_size]
            del calibration_timestamps
            validation_rng = np.random.default_rng(seed)
            harc_validation = harc_horizon(
                caches, config, base_model, split, validation_size,
                validation_rng,
            )
            val_windows = np.arange(split, validation_size)
            ohec_validation, _, _ = overlap_aware_ensemble(
                caches,
                groups,
                val_windows,
                window=args.window,
                confidence=args.confidence,
                eta=args.eta,
                delta=args.delta,
                hac_bandwidth=args.hac_bandwidth,
                uncertainty_weight=args.uncertainty_weight,
                lambda_horizon=args.lambda_horizon,
                use_hac=True,
            )
            ohec_no_hac_validation, _, _ = overlap_aware_ensemble(
                caches,
                groups,
                val_windows,
                window=args.window,
                confidence=args.confidence,
                eta=args.eta,
                delta=args.delta,
                hac_bandwidth=args.hac_bandwidth,
                uncertainty_weight=args.uncertainty_weight,
                lambda_horizon=args.lambda_horizon,
                use_hac=False,
            )
            gates = select_gate_weights(
                harc_validation,
                ohec_validation,
                calibration_target,
                groups,
                grid=[0.0, 0.25, 0.5, 0.75, 1.0],
            )
            gated = apply_gate_weights(harc_all, ohec_hac, groups, gates)
            auto, auto_rows = select_best_candidate(
                harc_validation,
                ohec_no_hac_validation,
                ohec_validation,
                calibration_target,
                groups,
            )
            # The selected validation candidate is applied group-wise to test.
            candidate_predictions = {
                "HARC-Horizon": harc_all,
                "OHEC-NoHAC": ohec_no_hac,
                "OHEC-HAC": ohec_hac,
            }
            auto = ohec_hac.copy()
            for (start, end), row in zip(groups, auto_rows):
                auto[:, start:end] = candidate_predictions[
                    row["selected"]
                ][:, start:end]

            equal = np.mean(
                np.stack([
                    cache.y_pred[validation_size:] for cache in caches.values()
                ]),
                axis=0,
            )
            methods = {
                "Best Single": caches[base_model].y_pred[validation_size:],
                "Equal Average": equal,
                "HARC-Horizon": harc_all,
                "OHEC-NoHAC": ohec_no_hac,
                "OHEC-HAC": ohec_hac,
                "OHEC-Gated": gated,
                "OHEC-Auto": auto,
            }
            rows, horizons, temporal = method_rows(
                dataset, seed, methods, target, timestamps,
                reference.train_std, base_model,
            )
            table_rows.extend(rows)
            horizon_rows.extend(horizons)
            temporal_rows.extend(temporal)
            gate_rows.extend({
                "dataset": dataset, "seed": seed, "group": group + 1,
                **gate,
            } for group, gate in enumerate(gates))
            gate_rows.extend({
                "dataset": dataset, "seed": seed,
                **row,
            } for row in auto_rows)
            output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output / f"{dataset}_seed{seed}_weights.npz",
                weights=weights,
                benefits=benefits,
            )
            pd.DataFrame(table_rows).to_csv(
                output / "method_comparison.csv", index=False
            )
            pd.DataFrame(horizon_rows).to_csv(
                output / "horizon_metrics.csv", index=False
            )
            pd.DataFrame(temporal_rows).to_csv(
                output / "temporal_metrics.csv", index=False
            )
            pd.DataFrame(gate_rows).to_csv(
                output / "gate_selection.csv", index=False
            )
            print(pd.DataFrame(rows).round(6).to_string(index=False), flush=True)
            del caches, harc_all, harc_validation, gated, equal
            gc.collect()
    summary = pd.DataFrame(table_rows).groupby(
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
