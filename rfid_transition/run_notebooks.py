"""Execute the numbered notebooks in independent kernels and save the evidence."""
import argparse
import os
from pathlib import Path
import sys
import subprocess
import time
import traceback

from .notebook_run import STAGES, load_json, new_id, timestamp, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("FYP_DATA_ROOT"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true", help="Default; all eligible folds")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--notebook-timeout", type=int, default=1200)
    args = parser.parse_args(argv)
    repo = Path.cwd()
    if args.data_root is None or not args.data_root.is_dir():
        parser.error("Set FYP_DATA_ROOT or pass an existing --data-root")
    if args.jobs < 1 or args.notebook_timeout < 1:
        parser.error("Jobs and notebook timeout must be positive")
    paths = [repo / "notebooks" / f"{stage}.ipynb" for stage in STAGES]
    if not all(path.is_file() for path in paths):
        parser.error("Run this command from the repository root")

    run_id = new_id()
    out = repo / "results/runs" / run_id
    env = {**os.environ, "FYP_DATA_ROOT": str(args.data_root.resolve()), "FYP_RUN_ID": run_id, "FYP_NOTEBOOK_DRIVER_ID": run_id,
           "FYP_MODE": "quick" if args.quick else "full", "FYP_JOBS": str(args.jobs)}
    statuses = []
    started = time.perf_counter()
    print(f"{env['FYP_MODE']} notebook run: {out}", flush=True)
    (out / "logs").mkdir(parents=True, exist_ok=False)
    (out / "executed").mkdir()
    for index, path in enumerate(paths):
        step_start = time.perf_counter()
        record = {"notebook": path.name, "started_at_utc": timestamp(), "execution": "passed"}
        try:
            # Separate processes give each local Jupyter kernel an independent Python state.
            destination = out / "executed" / path.name
            with (out / "logs" / f"{path.stem}.log").open("wb") as kernel_log:
                subprocess.run(
                    [sys.executable, "-X", "frozen_modules=off", "-m",
                     "rfid_transition.notebook_kernel", str(path), str(destination)],
                    cwd=repo, env=env, timeout=args.notebook_timeout, check=True,
                    stdout=kernel_log, stderr=subprocess.STDOUT,
                )
            checkpoint = load_json(out / "logs" / f"notebook_{index:02}.json")
            record.update(analysis_status=checkpoint["status"], reason=checkpoint["reason"])
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            record.update(execution="failed", error=f"{type(error).__name__}: {error}")
            (out / "logs" / f"{path.stem}_error.txt").write_text(traceback.format_exc(),
                                                                encoding="utf-8")
        record["seconds"] = round(time.perf_counter() - step_start, 3)
        statuses.append(record)
        print(f"{path.name}: {record['execution']} in {record['seconds']:.1f}s"
              + (f" [{record['analysis_status']}]" if "analysis_status" in record else ""), flush=True)
        if record["execution"] == "failed":
            print(f"See {out / 'logs' / (path.stem + '.log')}", flush=True)
            statuses.extend({"notebook": item.name, "execution": "not_run",
                             "reason": "Earlier notebook raised an execution error"}
                            for item in paths[index + 1:])
            break
    write_json(out / "logs/notebook_execution.json", {
        "run_id": run_id, "mode": env["FYP_MODE"], "fresh_kernel_per_notebook": True, "kernel": "IPykernel in a dedicated process",
        "wall_seconds": round(time.perf_counter() - started, 3), "notebooks": statuses})
    return int(any(record["execution"] != "passed" for record in statuses))


if __name__ == "__main__":
    raise SystemExit(main())
