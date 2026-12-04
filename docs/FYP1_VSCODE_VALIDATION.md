# VS Code workflow and research protocol revision

See the [VS Code workflow](../README.md) for the exact desktop steps.

## Compatibility

The project pins NumPy 2.3.5, pandas 2.3.3, SciPy 1.17.0, scikit-learn 1.8.0 and Matplotlib 3.10.8. Notebook 00 checks the selected interpreter, resolves binary wheels only, and runs an import, fit/predict, plotting and notebook I/O check. Installation targets the exact kernel executable. A restart after a package change prevents a session from mixing old and new imports. The selected VS Code kernel supplies IPython and ipykernel. Automation dependencies are maintained separately.

The core wheels and their dependencies resolved for standard Windows x64 CPython 3.14.7. The Windows ARM64 resolve failed at pandas 2.3.3. Tests in Work use Linux x64 CPython 3.14.7. Windows and the VS Code extension were outside the runtime test environment.

## Method changes

The continuous Gaussian-emission HMM now includes an interval-rate baseline and a tuned-rate baseline. The interval rate counts training-only reference events across TRA and divides by elapsed seconds in each independently bracketed segment. Within the HMM grid, emissions are fit on inner training data. The calibrated RF policies share the same out-of-fold probabilities, time grid and scoring rules. Fixed, confidence, full weighting, adaptive persistence and CUSUM each search the same eight rate, certainty and confirmation combinations in full mode.

Adaptive persistence raises the symmetric transition rate after two previous fresh observations oppose the confirmed room. The current evidence only enters its likelihood update. The previous observations affect later priors and may still induce dependence, so the policy is a discriminative heuristic. The CUSUM variant accumulates a decayed, state-opposing log likelihood, with a 0.15 allowance per fresh observation. Confirmation clears the accumulator. Its display score is excluded from Brier and log-loss comparisons.

The primary validation objective meets a 55% recall target where feasible and then minimises known-stable false switches. Additional operating points use 45% and 65% recall targets and 15 and 30 observable false switches per known-stable hour. Their grids are chosen using only inner validation. Held-out recall and false-switch rates need not meet these constraints. Plot held-out points descriptively. Avoid choosing the method from held-out performance alone. The 5 s late interval tolerance and sensitivity checks continue to use the existing rule. Delays are bounds per matched reference interval.

For SMURF and WSTD, the Caregroup snapshots do not expose inventory cycles. Those adaptive inventory-window baselines remain inapplicable. The separate [existing literature matrix](METHODOLOGY.md#literature-to-method-matrix) covers adaptive RFID cleaning, HMMs and wearable proximity. The temporal candidates combine established sequential mechanisms. Novelty remains unresolved.

## Execution record

Full run `20261204T011657Z-notebooks-2e4f168a` completed all eight notebooks in separate Linux CPython 3.14.7 kernels. Notebook 07 ran 25 tests, including real Caregroup input, causal-filter regressions, malformed ZIP isolation, extracted layout detection and stale-checkpoint rejection.

The quick check opened the extracted repository from a path containing spaces without a `.git` directory or external notebook settings. Notebook 00 used an edited data path and quick mode, and 01–07 consumed persisted run settings after fresh kernel starts. A separate clean-kernel check installed missing scientific packages from Notebook 00, then completed after restarting. The optional Linux test runner emitted an ipykernel background-task shutdown warning after some kernels exited. The captured outputs, stage checkpoints and process results were available.

The full result tables, actual executed notebooks, file hashes, per-fold artifacts, evidence plots and logs are in the accompanying evidence ZIP. See the [findings](FYP1_PRELIMINARY_FINDINGS.md) for the numerical comparison.
