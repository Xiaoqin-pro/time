"""Run the 4-dataset x 2-expert x 3-seed expert-pool expansion."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]
MODELS = ["iTransformer", "TimeMixer", "SegRNN"]
SEEDS = [42, 43, 44]
CORE_FILES = [
    "metrics.json",
    "validation_metrics.json",
    "training_log.csv",
    "window_metrics.csv",
    "per_variable_metrics.csv",
    "per_horizon_metrics.csv",
    "validation_predictions.npz",
]


def config_path(dataset, model):
    return ROOT / "configs" / "baselines" / f"{dataset.lower()}_{model.lower()}.json"


def result_paths(dataset, model, seed):
    run_name = f"{dataset}_{model}_seed{seed}"
    return (
        run_name,
        ROOT / "results" / "forecasting" / run_name,
        ROOT / "checkpoints" / f"{run_name}.pt",
    )


def config_matches(expected, actual):
    keys = [
        "dataset",
        "model",
        "features",
        "target",
        "seq_len",
        "pred_len",
        "batch_size",
        "epochs",
        "patience",
        "learning_rate",
        "loss",
        "optimizer",
        "seed",
        "split",
        "shuffle_train_windows",
        "model_config",
        "amp",
        "device_used",
        "allow_tf32",
        "cudnn_benchmark",
        "source_code_commit",
        "source_code_dirty",
        "source_code_revision",
        "save_test_predictions",
    ]
    return all(actual.get(key) == expected.get(key) for key in keys)


def source_metadata():
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {
            "source_code_commit": head,
            "source_code_dirty": bool(status),
            "source_code_revision": head + ("-dirty" if status else ""),
        }
    except Exception:
        return {
            "source_code_commit": "unknown",
            "source_code_dirty": None,
            "source_code_revision": "unknown",
        }


def is_complete(dataset, model, seed, batch_size, amp):
    run_name, run_dir, checkpoint = result_paths(dataset, model, seed)
    if not checkpoint.is_file():
        return False
    if not all((run_dir / name).is_file() for name in CORE_FILES):
        return False
    try:
        expected = json.loads(config_path(dataset, model).read_text(encoding="utf-8"))
        run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected["seed"] = seed
    if batch_size is not None:
        expected["batch_size"] = int(batch_size)
    expected["device_used"] = (
        "cuda" if expected.get("device") == "auto" and torch.cuda.is_available()
        else "cpu" if expected.get("device") == "auto"
        else expected.get("device")
    )
    expected["amp"] = bool(amp and expected["device_used"] == "cuda")
    expected["allow_tf32"] = bool(expected.get("allow_tf32", True))
    expected["cudnn_benchmark"] = bool(expected.get("cudnn_benchmark", True))
    expected["save_test_predictions"] = bool(
        expected.get("save_test_predictions", False)
    )
    expected.update(source_metadata())
    return config_matches(expected, run_config)


def planned_jobs(datasets, models, seeds):
    return [
        {
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "run_name": f"{dataset}_{model}_seed{seed}",
            "config": str(config_path(dataset, model).relative_to(ROOT)),
        }
        for dataset in datasets
        for model in models
        for seed in seeds
    ]


def run_job(job, batch_size, num_workers, amp):
    dataset = job["dataset"]
    model = job["model"]
    seed = job["seed"]
    run_name, run_dir, _ = result_paths(dataset, model, seed)
    command = [
        sys.executable,
        "-u",
        "-m",
        "experiments.forecasting.train_forecast",
        "--config",
        job["config"],
        "--seed",
        str(seed),
    ]
    if batch_size is not None:
        command.extend(["--batch-size", str(batch_size)])
    if num_workers is not None:
        command.extend(["--num-workers", str(num_workers)])
    if amp:
        command.append("--amp")

    log_path = ROOT / "logs" / f"{run_name}_console.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training {run_name}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return_code = process.wait()

    if return_code == 0 and all(
        (run_dir / name).is_file() for name in CORE_FILES
    ):
        return "trained", ""
    return "failed", f"exit_code={return_code}; see {log_path.relative_to(ROOT)}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-tag", default="extension_v1")
    args = parser.parse_args()

    unknown_datasets = sorted(set(args.datasets) - set(DATASETS))
    unknown_models = sorted(set(args.models) - set(MODELS))
    if unknown_datasets or unknown_models:
        raise SystemExit(
            f"Unsupported datasets={unknown_datasets}, models={unknown_models}"
        )

    jobs = planned_jobs(args.datasets, args.models, args.seeds)
    for job in jobs:
        job["batch_size_override"] = args.batch_size
        job["amp_requested"] = bool(args.amp)
    missing_configs = [
        job["config"] for job in jobs
        if not (ROOT / job["config"]).is_file()
    ]
    if missing_configs:
        raise SystemExit(f"Missing configs: {sorted(set(missing_configs))}")

    summary_dir = ROOT / "results" / "forecasting" / args.summary_tag
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = summary_dir / "run_manifest.csv"
    plan_path = summary_dir / "planned_runs.csv"
    pd.DataFrame(jobs).to_csv(plan_path, index=False)
    print(f"Expert expansion: {len(jobs)} runs")

    if args.dry_run:
        for index, job in enumerate(jobs, 1):
            print(f"[{index}/{len(jobs)}] {job['run_name']}")
        print(f"Wrote plan to {plan_path}")
        return

    rows = []
    failures = []
    for index, job in enumerate(jobs, 1):
        run_name = job["run_name"]
        if is_complete(
            job["dataset"],
            job["model"],
            job["seed"],
            args.batch_size,
            args.amp,
        ):
            status, error = "reused", ""
            print(f"[{index}/{len(jobs)}] Reused {run_name}", flush=True)
        else:
            status, error = run_job(
                job,
                args.batch_size,
                args.num_workers,
                args.amp,
            )
        run_config = {}
        run_config_path = result_paths(
            job["dataset"], job["model"], job["seed"]
        )[1] / "config.json"
        if run_config_path.is_file():
            run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        row = {
            **job,
            "status": status,
            "error": error,
            "effective_batch_size": run_config.get("batch_size"),
            "effective_amp": run_config.get("amp"),
            "allow_tf32": run_config.get("allow_tf32"),
            "cudnn_benchmark": run_config.get("cudnn_benchmark"),
            "source_code_revision": run_config.get(
                "source_code_revision", "unknown"
            ),
        }
        rows.append(row)
        if status == "failed":
            failures.append(row)
        pd.DataFrame(rows).to_csv(manifest_path, index=False)

    print(
        f"Expert expansion finished: {len(rows) - len(failures)}/{len(rows)} "
        f"completed, {len(failures)} failed."
    )
    print(f"Manifest: {manifest_path}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
