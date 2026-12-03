# FYP1 RFID Zone Transition Benchmark

**T91J315 · RFID Zone Transition Detection Using Machine Learning and Temporal Inference**

This Python benchmark replays RFID observations causally, estimates room state and scores directed alerts against independent reference intervals. It also includes offline warehouse passage classification, static shelf classification and a six-dataset audit. Each task has its own features, splits and metrics.

- [Preliminary findings](docs/FYP1_PRELIMINARY_FINDINGS.md)
- [Dataset audit and provenance](docs/DATASET_AUDIT.md)
- [Research protocol](docs/RESEARCH_PROTOCOL.md) and [methodology](docs/METHODOLOGY.md)
- [Supervisor update](docs/SUPERVISOR_UPDATE.md)
- [Result files and reproduction](results/README.md)

## Windows PowerShell

Clone the research branch and run the commands from the repository root. Python 3.12.16 was used for the benchmark.

```powershell
git clone -b research/fyp1-multi-dataset-benchmark https://github.com/BOOMINGSHUN/FYP1-Benchmark.git
cd FYP1-Benchmark
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:FYP_DATA_ROOT = 'D:\FYP\Datasets'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m rfid_transition.cli audit
.\.venv\Scripts\python.exe -m rfid_transition.cli benchmark --dataset all --quick
.\.venv\Scripts\python.exe -m rfid_transition.cli benchmark --dataset all --seed 42 --jobs 4
```

Set the data path to the directory containing your copies of the six inputs listed in the audit. The adapter accepts the original filenames and copies with numeric project prefixes. The raw archives can stay compressed. The optional RF-Behavior motion-capture archives may be in the same directory or a subdirectory.

## Linux or macOS

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export FYP_DATA_ROOT=/path/to/datasets
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m rfid_transition.cli benchmark --dataset all --seed 42 --jobs 4
```

Use `--data-root` to override the environment variable, `--dataset caregroup` to run one benchmark, and `--config` to supply a JSON protocol. The audit records missing or blocked inputs and continues with the available tasks. A missing real-data test path causes one integration test to be skipped. Quick mode reduces the trees, search and outer folds for smoke verification.

Each CLI invocation writes a timestamped directory under `results/runs/` with the effective protocol, package versions, source and data hashes, splits, metrics, plots, held-out predictions in compressed CSV, and individual event-match records. The public result snapshot contains aggregate metrics and figures. Install Python 3.12 if `py -3.12` is unavailable, and run from the repository root so the default config can be found. An ambiguous data-path error identifies duplicate input names, so pass the directory that contains the intended copy.
