"""Run only the jobs listed in remaining_jobs.json, with OOM-aware batch fallback."""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs"
RESULT_DIR = ROOT / "results" / "forecasting"


def expected_seconds(job):
    dataset = job["dataset"]
    model = job["model"]
    if dataset == "Electricity":
        return {"PatchTST": 50 * (job["batch_size"] / 96), "TCN": 10 * (job["batch_size"] / 256),
                "DLinear": 4 * (job["batch_size"] / 1024)}[model]
    return {"PatchTST": 180 * (job["batch_size"] / 48), "TCN": 40 * (job["batch_size"] / 256),
            "DLinear": 70 * (job["batch_size"] / 512)}[model]


def run_job(job):
    run_name = job["id"]
    metrics_path = RESULT_DIR / run_name / "metrics.json"
    if metrics_path.is_file():
        return {"id": run_name, "dataset": job["dataset"], "model": job["model"],
                "seed": job["seed"], "status": "existing", "batch_size": job["batch_size"],
                "seconds": 0.0}

    batch = int(job["batch_size"])
    workers = int(job.get("num_workers", 0))
    max_attempts = 4
    last_seconds = 0.0
    for attempt in range(1, max_attempts + 1):
        log_path = LOG_DIR / f"{run_name}_console.log"
        attempt_log = LOG_DIR / f"{run_name}_attempt{attempt}.log"
        command = [
            sys.executable, "-u", "-m", "experiments.forecasting.train_forecast",
            "--config", job["config"], "--seed", str(job["seed"]),
            "--batch-size", str(batch), "--num-workers", str(workers),
        ]
        if job.get("amp", False):
            command.append("--amp")
        started = time.time()
        tail = deque(maxlen=80)
        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        print(f"\n=== {run_name} attempt={attempt}/{max_attempts} batch={batch} workers={workers} ===", flush=True)
        with log_path.open("w", encoding="utf-8") as console, attempt_log.open("w", encoding="utf-8") as attempt_file:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                console.write(line)
                attempt_file.write(line)
                console.flush()
                attempt_file.flush()
                tail.append(line)
                print(line, end="", flush=True)
            return_code = process.wait()
        last_seconds = time.time() - started
        if return_code == 0 and metrics_path.is_file():
            return {"id": run_name, "dataset": job["dataset"], "model": job["model"],
                    "seed": job["seed"], "status": "trained", "batch_size": batch,
                    "seconds": round(last_seconds, 1)}
        text = "".join(tail).lower()
        oom = ("outofmemoryerror" in text or "out of memory" in text or "cuda error: out of memory" in text)
        if oom and batch > 1:
            next_batch = max(1, batch // 2)
            print(f"OOM detected for {run_name}: batch {batch} -> {next_batch}", flush=True)
            batch = next_batch
            if '--amp' in command:
                command.remove('--amp')
                print("Disabling AMP after OOM", flush=True)
            continue
        return {"id": run_name, "dataset": job["dataset"], "model": job["model"],
                "seed": job["seed"], "status": "failed", "batch_size": batch,
                "seconds": round(last_seconds, 1)}
    return {"id": run_name, "dataset": job["dataset"], "model": job["model"],
            "seed": job["seed"], "status": "failed", "batch_size": batch,
            "seconds": round(last_seconds, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", default="remaining_jobs.json")
    parser.add_argument("--parallel", type=int, default=1)
    args = parser.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = RESULT_DIR / "summary" / "run_manifest_remote.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((ROOT / args.jobs).read_text(encoding="utf-8"))["jobs"]
    jobs = [job for job in jobs if not (RESULT_DIR / job["id"] / "metrics.json").is_file()]
    if args.parallel <= 1:
        rows = []
        started = time.time()
        for index, job in enumerate(jobs, 1):
            print(f"[{index}/{len(jobs)}] {job['id']}", flush=True)
            row = run_job(job)
            rows.append(row)
            pd.DataFrame(rows).to_csv(manifest_path, index=False)
            print(f"[{index}/{len(jobs)}] {row['status']} batch={row['batch_size']} seconds={row['seconds']}", flush=True)
        elapsed = time.time() - started
        failed = [row for row in rows if row["status"] == "failed"]
        print(f"Remote queue finished: {len(rows) - len(failed)}/{len(rows)} successful, {len(failed)} failed, {elapsed/3600:.2f} h", flush=True)
        if failed:
            raise SystemExit(1)
        return

    from concurrent.futures import ProcessPoolExecutor, as_completed
    rows = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.parallel) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        done = 0
        for future in as_completed(futures):
            job = futures[future]
            row = future.result()
            rows.append(row)
            done += 1
            pd.DataFrame(rows).to_csv(manifest_path, index=False)
            print(f"[{done}/{len(jobs)}] {job['id']} -> {row['status']} batch={row['batch_size']} seconds={row['seconds']}", flush=True)
    elapsed = time.time() - started
    failed = [row for row in rows if row["status"] == "failed"]
    print(f"Remote queue finished: {len(rows) - len(failed)}/{len(rows)} successful, {len(failed)} failed, {elapsed/3600:.2f} h", flush=True)
    if failed:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
