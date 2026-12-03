"""Command-line entry point for audited, reproducible benchmark runs."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from uuid import uuid4

import pandas as pd
from threadpoolctl import threadpool_limits

from .audit import inventory
from .caregroup import run_caregroup
from .data import SOURCES, locate
from .figures import caregroup_figures, support_figures
from .supporting import run_passage, run_static


def git_head():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def source_fingerprint():
    folder = Path(__file__).resolve().parent
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(folder.glob("*.py"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "benchmark"])
    parser.add_argument("--dataset", choices=["all", *SOURCES], default="all")
    parser.add_argument("--data-root", type=Path, default=os.environ.get("FYP_DATA_ROOT"))
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("results/runs"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="First-fold smoke run with a reduced grid")
    args = parser.parse_args(argv)
    if args.data_root is None or not args.data_root.is_dir():
        parser.error("Provide an existing --data-root directory or set FYP_DATA_ROOT")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else config["seed"]
    root = args.data_root.resolve()
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    out = (args.output / run_id).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for directory in ("audit", "metrics", "predictions", "figures", "logs"):
        (out / directory).mkdir()
    print(f"Run {run_id} -> {out}", flush=True)
    start = time.perf_counter()
    manifest = inventory(root, out / "audit", config)
    source = {row["dataset"]: row for row in manifest}
    selected = list(SOURCES) if args.dataset == "all" else [args.dataset]
    status, failed = [], False

    if args.command == "benchmark":
        with threadpool_limits(limits=1):
            for dataset in selected:
                begin = time.perf_counter()
                record = {"dataset": dataset, "status": source[dataset]["status"]}
                try:
                    if source[dataset]["status"] == "blocked":
                        record["reason"] = source[dataset].get(
                            "reason", source[dataset].get("exclusions", "Input unavailable"))
                    elif dataset in {"rf_behavior", "detego", "transtm"}:
                        record["reason"] = source[dataset]["exclusions"]
                        record["task"] = "descriptive audit" if dataset == "detego" else "transition blocked"
                    else:
                        path = locate(root, SOURCES[dataset][0])
                        if dataset == "caregroup":
                            result = run_caregroup(path, out, config[dataset], seed, args.quick, args.jobs)
                            caregroup_figures(*result, out / "figures")
                        elif dataset == "rfid_reading":
                            summary = run_passage(path, out, seed, args.quick, args.jobs)
                            support_figures(summary, dataset, out / "figures")
                        else:
                            result = run_static(path, out, config[dataset], seed, args.quick, args.jobs)
                            support_figures(result, dataset, out / "figures")
                        record["status"] = "completed"
                except (OSError, ValueError, KeyError) as exc:
                    record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                    failed = True
                record["seconds"] = round(time.perf_counter() - begin, 3)
                status.append(record)
                print(f"{dataset}: {record['status']} ({record['seconds']:.1f}s)"
                      + (f" — {record['reason']}" if "reason" in record else ""), flush=True)
        pd.DataFrame(status).to_csv(out / "metrics/task_status.csv", index=False)
        files = sorted((out / "metrics").glob("*_pooled.csv"))
        if files:
            combined = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            combined.insert(0, "run_id", run_id)
            combined.to_csv(out / "metrics/benchmark_summary.csv", index=False)
    else:
        for dataset in selected:
            print(f"{dataset}: {source[dataset]['status']}", flush=True)

    run = {"run_id": run_id, "started_at_utc": now.isoformat(), "command": args.command,
           "dataset": args.dataset, "seed": seed, "smoke_only": args.quick, "jobs": args.jobs,
           "config": config, "git_head": git_head(), "source_sha256": source_fingerprint(),
           "python": platform.python_version(),
           "os": platform.platform(),
           "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn",
                                               "matplotlib", "joblib", "threadpoolctl")},
           "wall_seconds": round(time.perf_counter() - start, 3), "tasks": status}
    (out / "logs/run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
