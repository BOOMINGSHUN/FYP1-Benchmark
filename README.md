# FYP1 RFID Zone Transition Benchmark

**T91J315 · RFID Zone Transition Detection Using Machine Learning and Temporal Inference**

The Jupyter notebooks audit six RFID inputs, fit grouped machine-learning models, replay causal room alerts and report the evidence supported by each dataset. The previous Python CLI remains available.

- [Notebook sequence](#notebook-sequence)
- [Research protocol and methodology](docs/RESEARCH_PROTOCOL.md) · [Methodology details](docs/METHODOLOGY.md)
- [Dataset inventory and expected filenames](docs/DATASET_AUDIT.md)
- [Preliminary findings](docs/FYP1_PRELIMINARY_FINDINGS.md) · [Supervisor update](docs/SUPERVISOR_UPDATE.md)
- [Generated result files](results/README.md)

## Windows PowerShell

For a new checkout, clone the research branch. For an existing checkout of that branch, open PowerShell in it and run `git pull --ff-only`.

```powershell
git clone -b research/fyp1-multi-dataset-benchmark https://github.com/BOOMINGSHUN/FYP1-Benchmark.git
cd FYP1-Benchmark
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:FYP_DATA_ROOT = 'D:\FYP\Datasets'
$env:FYP_MODE = 'quick'
$env:FYP_JOBS = '2'
.\.venv\Scripts\python.exe -m jupyterlab
```

Set the data path to the directory containing your copies of the six inputs listed in the [dataset audit](docs/DATASET_AUDIT.md). Raw archives can stay compressed. Original filenames and numeric project prefixes are both accepted. A first Caregroup run can use just `RFID-Datasets-caregroup.zip`. Every unavailable dataset gets a status and reason.

In JupyterLab, open `notebooks/00_environment_and_dataset_audit.ipynb` and choose **Kernel → Restart Kernel and Run All Cells**. Repeat for 01 through 07 in order. Use the kernel from the Python environment that launched JupyterLab. Notebook 00 creates a new run and prints its path. Later notebooks load that run’s verified files from disk, so you can restart each kernel independently. Use one interactive run at a time, or scope an explicit `FYP_RUN_ID` to the session. If you restart from 00, rerun the other notebooks against the new run.

For full evaluation, close JupyterLab, set `$env:FYP_MODE = 'full'`, restart JupyterLab from the same PowerShell window, and start at 00. Quick mode uses reduced model sizes and only the first outer fold for each split design. Use full results for reporting.

### Automated fresh-kernel runs

Run these commands from the checkout root. The runner executes every notebook in order with its own kernel, saves the executed `.ipynb` copies and records expected data blockers separately from execution errors.

```powershell
.\.venv\Scripts\python.exe -m rfid_transition.run_notebooks --data-root "$env:FYP_DATA_ROOT" --quick
.\.venv\Scripts\python.exe -m rfid_transition.run_notebooks --data-root "$env:FYP_DATA_ROOT" --full --jobs 4
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Linux or macOS

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export FYP_DATA_ROOT=/path/to/datasets
FYP_MODE=quick .venv/bin/python -m jupyterlab
# Alternatively, run each notebook in a fresh kernel automatically.
.venv/bin/python -m rfid_transition.run_notebooks --full --jobs 4
```

## Notebook sequence

| Notebook | Purpose |
|---|---|
| [00 · Environment and audit](notebooks/00_environment_and_dataset_audit.ipynb) | Check package versions, hash inputs and inspect real archives |
| [01 · Preprocessing and features](notebooks/01_preprocessing_and_features.ipynb) | Build causal floor-tag features and check grouped splits |
| [02 · Caregroup](notebooks/02_caregroup_benchmark.ipynb) | Fit grouped models and calibration, replay alerts and score interval matches |
| [03 · RFID Reading](notebooks/03_rfid_reading_benchmark.ipynb) | Verify the label map and score offline passage classification |
| [04 · RF-Behavior](notebooks/04_rf_behavior_alignment_and_benchmark.ipynb) | Inspect RFID–mocap pairing and clock eligibility |
| [05 · Supplementary datasets](notebooks/05_supplementary_datasets.ipynb) | Fit the Autoparts static benchmark and report Detego and TransTM status |
| [06 · Temporal inference and ablation](notebooks/06_temporal_inference_and_ablation.ipynb) | Reproduce saved held-out alerts and compare weighting and robustness |
| [07 · Conclusions](notebooks/07_results_and_research_conclusions.ipynb) | Read verified metrics, compare with the pilot and show the real replay timeline |

Open `metrics/benchmark_summary.csv` and `logs/notebook_execution.json` in the printed run folder. The automated runner saves full executed notebook copies in `executed/`. If you change code or an input, start a new run at 00 so hashes and results stay aligned. If the runner times out, use `--notebook-timeout` with a larger value. Windows launch instructions use the pinned environment. The automated runs were verified with Python 3.12 on Linux.

The earlier CLI still supports `python -m rfid_transition.cli audit` and `python -m rfid_transition.cli benchmark --dataset all --seed 42`.
