# Benchmark result files

See the [preliminary findings](../docs/FYP1_PRELIMINARY_FINDINGS.md) for the executed benchmark results and [the run guide](../README.md) for setup.

Run the benchmark locally to regenerate the evidence. Set `FYP_DATA_ROOT` to the input directory or provide `--data-root`.

```text
python -m rfid_transition.run_notebooks --full --jobs 4
```

The command prints its timestamped run directory under `results/runs/`.

| Directory | Output |
|---|---|
| `audit/` | Dataset manifest, reference interval inventory and Detego descriptive summaries |
| `metrics/` | Task statuses, pooled and fold metrics, tolerance and uncertainty summaries |
| `predictions/` | Held-out probabilities and predictions, alerts and event matches |
| `figures/` | Confusion matrices, calibration, sensitivity and a real replay timeline |
| `logs/` | Configuration, source hashes, environment, split records, selections and notebook execution status |
| `executed/` | Executed notebook copies from the automated runner |
