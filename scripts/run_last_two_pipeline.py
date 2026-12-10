"""Regenerate, evaluate, and compact the final two forecasting datasets.

The remote worker has limited disk relative to the raw prediction caches.  This
runner processes one dataset/seed at a time, writes the compact CSCG tables and
HARC results, then removes only the caches belonging to that completed batch.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed


ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "DLinear",
    "PatchTST",
    "TCN",
    "iTransformer",
    "TimeMixer",
    "SegRNN",
]


def run(command, log_path=None, env=None):
    printable = " ".join(str(part) for part in command)
    print(printable, flush=True)
    if log_path is None:
        subprocess.run(command, cwd=ROOT, check=True, env=env)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )


def generate_model(dataset, seed, model, batch_size):
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
    })
    common = [
        sys.executable,
        "scripts/regenerate_{split}_predictions.py",
        "--datasets",
        dataset,
        "--models",
        model,
        "--seeds",
        str(seed),
        "--skip-existing",
    ]
    for split in ("validation", "test"):
        command = [part.format(split=split) for part in common]
        if split == "test":
            command.extend(["--batch-size", str(batch_size)])
        run(command, env=env)


def cache_paths(dataset, seed):
    paths = []
    for model in MODELS:
        directory = ROOT / "results" / "forecasting" / f"{dataset}_{model}_seed{seed}"
        paths.extend([
            directory / "validation_predictions.npz",
            directory / "test_predictions.npz",
        ])
    return paths


def cleanup_caches(dataset, seed):
    for path in cache_paths(dataset, seed):
        if path.is_file():
            path.unlink()
        try:
            path.parent.rmdir()
        except OSError:
            pass
    print(f"Removed raw prediction caches for {dataset} seed={seed}", flush=True)


def tables_ready(dataset, seed):
    table_dir = ROOT / "results" / "forecasting" / "cscg_tables"
    return all(
        (table_dir / f"{dataset}_seed{seed}_{split}_losses.npz").is_file()
        for split in ("validation", "test")
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Electricity", "Traffic"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--keep-caches", action="store_true")
    parser.add_argument("--skip-finalize", action="store_true")
    args = parser.parse_args()

    models = args.models
    workers = max(1, min(args.max_workers, len(models)))
    harc_workers = []
    for dataset in args.datasets:
        for seed in args.seeds:
            print(f"=== {dataset} seed={seed} ===", flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        generate_model,
                        dataset,
                        seed,
                        model,
                        args.batch_size,
                    ): model
                    for model in models
                }
                for future in as_completed(futures):
                    futures[future]
                    future.result()

            missing = [str(path) for path in cache_paths(dataset, seed)
                       if not path.is_file()]
            if missing:
                raise RuntimeError(
                    f"{dataset} seed={seed} incomplete caches: {missing}"
                )

            if not tables_ready(dataset, seed):
                run([
                    sys.executable,
                    "-m",
                    "experiments.forecasting.build_cscg_tables",
                    "--datasets",
                    dataset,
                    "--seeds",
                    str(seed),
                    "--splits",
                    "validation",
                    "test",
                    "--models",
                    *models,
                ])

            harc_dir = (
                ROOT
                / "results"
                / "forecasting"
                / "harc_v1_last2"
                / f"{dataset}_seed{seed}"
            )
            run([
                sys.executable,
                "-m",
                "experiments.forecasting.run_harc_test",
                "--datasets",
                dataset,
                "--seeds",
                str(seed),
                "--models",
                *models,
                "--output-dir",
                str(harc_dir.relative_to(ROOT)),
            ])
            harc_workers.append(str(harc_dir.relative_to(ROOT)))

            if not args.keep_caches:
                cleanup_caches(dataset, seed)

    if not args.skip_finalize:
        run([
            sys.executable,
            "-m",
            "experiments.forecasting.merge_harc_outputs",
            "--workers",
            *harc_workers,
            "--output-dir",
            "results/forecasting/harc_v1_last2",
        ])
        run([
            sys.executable,
            "-m",
            "experiments.forecasting.run_guarded_pruning",
            "--datasets",
            *args.datasets,
            "--seeds",
            *[str(seed) for seed in args.seeds],
            "--output-dir",
            "results/forecasting/guarded_pruning_last2",
        ])
        run([
            sys.executable,
            "-m",
            "experiments.forecasting.summarize_guarded_pruning",
            "--dirs",
            "results/forecasting/guarded_pruning_last2",
            "--output-dir",
            "results/forecasting/cscg_report_last2",
        ])
    print("Last-two-dataset pipeline complete.", flush=True)


if __name__ == "__main__":
    main()
