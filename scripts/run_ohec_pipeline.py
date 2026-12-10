"""Generate expert caches, evaluate OHEC, and remove large caches."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "DLinear",
    "PatchTST",
    "TCN",
    "iTransformer",
    "TimeMixer",
    "SegRNN",
]


def run(command, env=None):
    print(" ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def generate_model(dataset, seed, model, batch_size):
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    })
    for split in ("validation", "test"):
        command = [
            sys.executable,
            f"scripts/regenerate_{split}_predictions.py",
            "--datasets",
            dataset,
            "--models",
            model,
            "--seeds",
            str(seed),
            "--skip-existing",
        ]
        if split == "test":
            command.extend(["--batch-size", str(batch_size)])
        run(command, env=env)


def cache_paths(dataset, seed, models):
    paths = []
    for model in models:
        directory = ROOT / "results" / "forecasting" / f"{dataset}_{model}_seed{seed}"
        paths.extend([
            directory / "validation_predictions.npz",
            directory / "test_predictions.npz",
        ])
    return paths


def cleanup(dataset, seed, models):
    for path in cache_paths(dataset, seed, models):
        if path.is_file():
            path.unlink()
        try:
            path.parent.rmdir()
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="results/forecasting/ohec")
    parser.add_argument(
        "--task", choices=["ohec", "partition"], default="ohec"
    )
    parser.add_argument("--keep-caches", action="store_true")
    args = parser.parse_args()
    for dataset in args.datasets:
        for seed in args.seeds:
            print(f"Generating {dataset} seed={seed}", flush=True)
            with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futures = [
                    pool.submit(
                        generate_model, dataset, seed, model, args.batch_size
                    )
                    for model in MODELS
                ]
                for future in as_completed(futures):
                    future.result()

        module = (
            "experiments.forecasting.run_ohec"
            if args.task == "ohec"
            else "experiments.forecasting.run_harc_partition"
        )
        run([
            sys.executable,
            "-m",
            module,
            "--datasets",
            dataset,
            "--seeds",
            *[str(seed) for seed in args.seeds],
            "--output-dir",
            f"{args.output_dir}/{dataset}",
        ])
        if not args.keep_caches:
            for seed in args.seeds:
                cleanup(dataset, seed, MODELS)
                print(f"Removed caches for {dataset} seed={seed}", flush=True)


if __name__ == "__main__":
    main()
