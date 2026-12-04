# FYP1 RFID Zone Transition Benchmark

## Run the notebooks in VS Code

1. Open the [research branch](https://github.com/BOOMINGSHUN/FYP1-Benchmark/tree/research/fyp1-multi-dataset-benchmark) on GitHub and choose **Code → Download ZIP**. Extract the ZIP into a writable folder.
2. In VS Code choose **File → Open Folder** and select the extracted folder containing this README. Open [Notebook 00](notebooks/00_environment_and_dataset_audit.ipynb).
3. Choose **Select Kernel → Python Environments → Python 3.14.7**. Use **Run All**. Notebook 00 installs the required wheels into the selected kernel when needed. If it asks for a restart, choose **Restart Kernel** in VS Code and use **Run All** again.
4. Notebook 00 defaults to `C:\FYP\Datasets` and full mode. Edit its configuration cell if your data are elsewhere or if you want `RUN_MODE = "quick"`. Keep the original archives compressed or use the supported extracted layouts. Full mode produces the research evidence. Quick mode checks the first held-out group only.
5. Open and run notebooks 01 through 07 in order. Each reads the latest saved audit run or the explicit `RUN_ID` you set in its configuration cell. You can restart between notebooks. If you edit the method or replace a data file, start a fresh run in 00. If you rerun one stage, rerun its downstream stages.

The VS Code Python and Jupyter extensions and a working selected kernel are prerequisites. Package-index access is needed for initial installation. The pinned scientific stack was executed on Linux CPython 3.14.7 and resolved to wheels for standard Windows x64 CPython 3.14.7. Notebook 00 checks the actual desktop kernel and displays package installation errors. The pinned pandas wheel failed to resolve for Windows ARM64. See the [compatibility and execution record](docs/FYP1_VSCODE_VALIDATION.md).

## Notebook sequence

| Notebook | What it does |
|---|---|
| [00 · Environment and audit](notebooks/00_environment_and_dataset_audit.ipynb) | Check the kernel, install missing requirements, configure the experiment, and audit real inputs |
| [01 · Preprocessing and features](notebooks/01_preprocessing_and_features.ipynb) | Check labels and missing reads, build causal features, and check grouped splits |
| [02 · Caregroup benchmark](notebooks/02_caregroup_benchmark.ipynb) | Fit held-out participant models and calibration, replay alerts and score intervals |
| [03 · RFID Reading benchmark](notebooks/03_rfid_reading_benchmark.ipynb) | Evaluate both offline passage classification and causal recording prefixes |
| [04 · RF-Behavior reference checks](notebooks/04_rf_behavior_alignment_and_benchmark.ipynb) | Audit both motion-capture archives and inspect paired trial timing and marker coverage |
| [05 · Supplementary datasets](notebooks/05_supplementary_datasets.ipynb) | Evaluate static shelf classification and audit Detego and TransTM |
| [06 · Temporal inference and ablation](notebooks/06_temporal_inference_and_ablation.ipynb) | Show the exact filtering code, reproduce held-out alerts and compare operating points |
| [07 · Conclusions and export](notebooks/07_results_and_research_conclusions.ipynb) | Summarise results by task, run tests, and create the local evidence ZIP |

The run path appears in 00 and 07. Open `metrics/benchmark_summary.csv` and `figures/caregroup_timeline.png` there. Save your notebooks in VS Code to preserve their displayed outputs. The local evidence ZIP contains run outputs and the notebook files as saved on disk.

[Refinement and new results](docs/REFINEMENT_RECORD.md) · [Dataset audit](docs/DATASET_AUDIT.md) · [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Methodology](docs/METHODOLOGY.md) · [Findings](docs/FYP1_PRELIMINARY_FINDINGS.md) · [Supervisor summary](docs/SUPERVISOR_UPDATE.md) · [Result file layout](results/README.md)
