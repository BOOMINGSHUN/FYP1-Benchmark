"""Run identity, checkpoint validation and file exchange for the notebooks."""
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import os
import platform
import re

from .cli import git_head, source_fingerprint
from .data import SOURCES, locate, sha256


STAGES = (
    "00_environment_and_dataset_audit",
    "01_preprocessing_and_features",
    "02_caregroup_benchmark",
    "03_rfid_reading_benchmark",
    "04_rf_behavior_alignment_and_benchmark",
    "05_supplementary_datasets",
    "06_temporal_inference_and_ablation",
    "07_results_and_research_conclusions",
)
DISTRIBUTIONS = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib",
                 "threadpoolctl", "ipython", "ipykernel", "nbformat", "nbclient",
                 "jupyter-client")


def installed_versions():
    result = {}
    for name in DISTRIBUTIONS:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def new_id():
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-notebooks-{uuid4().hex[:8]}"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def valid_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError("Invalid notebook run ID")
    return value


def notebook_fingerprints(repo):
    contents = {}
    for stage in STAGES:
        cells = load_json(repo / "notebooks" / f"{stage}.ipynb")["cells"]
        source = [(cell["cell_type"], "".join(cell["source"])) for cell in cells]
        contents[stage] = hashlib.sha256(json.dumps(source).encode()).hexdigest()
    return contents


class NotebookRun:
    def __init__(self, repo, run_id=None, start=False, settings=None, review=False):
        repo = Path(repo).resolve()
        self.repo = repo
        self.base = repo / "results/runs"
        self.latest = self.base / "latest_notebook_run.json"
        chosen = run_id
        if settings is None and not chosen:
            chosen = os.environ.get("FYP_RUN_ID")
        if not chosen:
            if start:
                chosen = new_id()
            elif self.latest.is_file():
                chosen = load_json(self.latest)["run_id"]
            else:
                raise FileNotFoundError("Run notebook 00 first")
        self.id = valid_id(chosen)
        self.out = self.base / self.id
        self.info = self.out / "logs/run.json"
        self._checked = {}
        self.review = review
        if start and review:
            raise ValueError("A review needs a completed run.")
        if start:
            self._start(settings)
        else:
            self.meta = load_json(self.info)
            if self.meta["run_id"] != self.id:
                raise ValueError("Run metadata identity mismatch")
            self.same_model_source = self.meta["source_sha256"] == source_fingerprint()
            same_notebooks = self.meta["notebook_source_sha256"] == notebook_fingerprints(repo)
            self.review = review is True or (review is None and not (self.same_model_source and same_notebooks))
            if not self.review:
                if not (self.same_model_source and same_notebooks):
                    raise ValueError("Source changed since the audit. Start a fresh run at notebook 00.")
                current = installed_versions()
                checked_packages = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
                                    "joblib", "threadpoolctl", "nbformat")
                if (self.meta["python"] != platform.python_version()
                        or any(current[k] != self.meta["packages"][k] for k in checked_packages)):
                    raise ValueError("Kernel or package versions differ. Use the audited kernel or start at 00.")
        self.config = self.meta["config"]
        self.seed = self.meta["seed"]
        self.jobs = self.meta["jobs"]
        self.quick = self.meta["mode"] == "quick"
        self.data_root = Path(self.meta["data_root"])

    def _start(self, settings):
        settings = settings or {}
        selected_root = settings.get("data_root", os.environ.get("FYP_DATA_ROOT"))
        if not selected_root:
            raise ValueError("Set DATA_ROOT in notebook 00")
        root = Path(selected_root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset folder is unavailable: {root}")
        mode = settings.get("mode", os.environ.get("FYP_MODE", "full")).lower()
        jobs = int(settings.get("jobs", os.environ.get("FYP_JOBS", "2")))
        if mode not in {"quick", "full"} or jobs < 1:
            raise ValueError('Use RUN_MODE = "quick" or "full" and positive N_JOBS')
        cfg = settings.get("config") or load_json(self.repo / "configs/benchmark.json")
        self.meta = {"run_id": self.id, "started_at_utc": timestamp(), "mode": mode,
                     "seed": cfg["seed"], "jobs": jobs, "data_root": str(root), "config": cfg,
                     "git_head": git_head() if (self.repo / ".git").exists() else None, "source_sha256": source_fingerprint(),
                     "notebook_source_sha256": notebook_fingerprints(self.repo),
                     "python": platform.python_version(), "platform": platform.platform(),
                     "packages": installed_versions(), "focus_objectives": settings.get("focus_objectives", [1, 2]),
                     "kernel_executable": settings.get("kernel_executable")}
        # The automated runner may pre-create directories for its logs.
        if self.info.exists() or (self.out.exists() and not os.environ.get("FYP_RUN_ID")):
            raise FileExistsError(f"Run ID already exists: {self.id}")
        self.out.mkdir(parents=True, exist_ok=True)
        for folder in ("audit", "metrics", "predictions", "figures", "logs", "executed"):
            (self.out / folder).mkdir(exist_ok=True)
        write_json(self.info, self.meta)

    def stage_file(self, stage):
        return self.out / "logs" / f"notebook_{stage:02}.json"

    def finish(self, stage, paths=(), *, status="completed", reason=None, depends=(), **details):
        if self.review:
            raise ValueError("Historical review cannot write run checkpoints.")
        artifacts = {Path(path).as_posix(): sha256(self.out / path) for path in paths}
        upstream = {str(dep): self.require(dep)[1] for dep in depends}
        if status not in {"completed", "blocked", "partial", "not_applicable"}:
            raise ValueError(f"Unexpected stage status {status}")
        record = {"run_id": self.id, "notebook": STAGES[stage], "status": status,
                  "reason": reason, "saved_at_utc": timestamp(), "files_sha256": artifacts,
                  "dependencies_sha256": upstream, **details}
        write_json(self.stage_file(stage), record)
        self._checked.pop(stage, None)
        if stage == 0:
            write_json(self.latest, {"run_id": self.id})
        print(f"{STAGES[stage]}: {status}" + (f" — {reason}" if reason else ""))
        return record

    def require(self, stage):
        if stage in self._checked:
            return self._checked[stage]
        path = self.stage_file(stage)
        if not path.is_file():
            raise FileNotFoundError(f"Run {STAGES[stage]} for {self.id} first")
        data = load_json(path)
        if (data["run_id"], data["notebook"]) != (self.id, STAGES[stage]):
            raise ValueError(f"Run or notebook identity mismatch in {path.name}")
        for dep, digest in data["dependencies_sha256"].items():
            if self.require(int(dep))[1] != digest:
                raise ValueError(f"Upstream results changed. Rerun {STAGES[stage]}.")
        for name, digest in data["files_sha256"].items():
            artifact = (self.out / name).resolve()
            if not artifact.is_relative_to(self.out.resolve()):
                raise ValueError(f"Artifact path leaves run: {name}")
            if sha256(artifact) != digest:
                raise ValueError(f"Artifact changed: {name}. Rerun {STAGES[stage]}.")
        checked = (data, sha256(path))
        self._checked[stage] = checked
        return checked

    def manifest(self):
        self.require(0)
        return {x["dataset"]: x for x in load_json(self.out / "audit/dataset_manifest.json")}

    def input(self, dataset):
        audited = self.manifest()[dataset]
        if audited["status"] in {"blocked", "not_applicable"}:
            return None
        path = locate(self.data_root, SOURCES[dataset][0])
        if (path.relative_to(self.data_root).as_posix() != audited["input"]
                or sha256(path) != audited["sha256"]):
            raise ValueError(f"Input changed since notebook 00: {dataset}. Start a fresh run.")
        for entry in audited.get("mocap_inputs", []):
            if sha256(self.data_root / entry["input"]) != entry["sha256"]:
                raise ValueError("Motion-capture input changed since notebook 00. Start a fresh run.")
        return path

    def files(self, *patterns):
        return sorted({path.relative_to(self.out).as_posix() for pattern in patterns
                       for path in self.out.glob(pattern) if path.is_file()})
