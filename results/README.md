# Benchmark result files

Open the repository in VS Code and run notebooks 00–07. The sequence starts a run in `results/runs/<run_id>/` and notebook 07 saves `FYP1_evidence.zip` in that run. See the [VS Code workflow](../README.md) and [findings](../docs/FYP1_PRELIMINARY_FINDINGS.md).

| Directory | Output |
|---|---|
| `audit/` | Input fingerprints, eligibility, reference intervals and read statistics |
| `metrics/` | Pooled and per-fold metrics, tolerance, uncertainty and operating points |
| `predictions/` | Held-out observations, predictions, alerts and matched events |
| `figures/` | Confusion matrices, calibration, robustness and an actual alert timeline |
| `logs/` | Run configuration, dependencies, splits, test output and stage checkpoints |
| `executed/` | Captured output copies when using the optional maintainer runner |

The dataset contents remain in the configured data folder. Generated results can include recording and participant keys, so review them before sharing.
