# Research protocol

## Objectives and hypothesis

T91J315 develops a machine-learning zone detector coupled to causal temporal inference and compares room error, false and missed directed switches, and supported delay measures. Independent RFID–mocap alignment is the third objective. This release includes alignment primitives and checks RF-Behavior trial availability. Paired validation remains pending.

The hypothesis is that downweighting uncertain or stale RFID evidence can reduce observable false switches at a comparable recall and delay. Zone accuracy is a secondary decision criterion. Caregroup has been examined in a prior pilot, so the current six-person replay provides preliminary evidence under a frozen declaration in `configs/benchmark.json`. A new independently labelled cohort is needed for confirmation.

## Evaluation contracts

| Task | Outer grouping | Inner decisions | Primary evidence |
|---|---|---|---|
| Caregroup | Leave one participant out (six folds). PID002’s sessions are never divided between fit and test | Grouped out-of-fold sigmoid calibration and leave-one-person-out policy selection within the five training participants | Snapshot and duration error, interval recall, observable false switches per same-known-room hour, interval-bound delay |
| Warehouse passage | Five stratified folds over entire recordings. Additional crossed 5×3 recording–EPC holdout for RF | Three stratified recording folds for feature-model hyperparameters; whole trials held together | Offline five-class accuracy and macro F1, directional crossing F1, wrong directions, false and missed crossing rates |
| Autoparts | Four grouped tag folds and four contiguous shelf-row folds | Three `GroupKFold` training splits for selected parameters and sigmoid calibration | Tag scan classification, calibration, and 20% synthetic antenna dropout |
| Detego | Per experiment and setup summaries | No fitted model | Inter-read gaps, variation, observed versus nominal tags |
| RF-Behavior | Pending independent labels and trial validation | None yet | Archive inventory and pairing diagnostics |
| TransTM | Unsupported by available payload | None | LFS pointer count |

## Caregroup reference

The causal stream uses the native snapshot cadence. The clock resets at every session and whenever a snapshot gap exceeds 3 s. `TRA` remains in the replay with a reference state of unknown, then is excluded from known-room scoring. A directed reference runs from the last known old-room observation to the first known different-room observation in the same valid segment. Intervals longer than 120 s are excluded to avoid crediting long unobserved periods. This ceiling is a provisional guardrail. It removed zero intervals from the supplied source.

Match an alert to the earliest eligible reference of compatible direction and segment using the alert’s actual emission time. Because intervals of a given direction have ordered starts and ends, consuming the first available alert in each window produces a maximum-cardinality chronological match. The primary match window is `[old-room time, new-room time + 5 s]`, inherited from the pilot for comparability and permitting roughly five observation ticks of confirmation. The matching rule is fixed across comparisons. Sensitivity repeats this at 0, 2, 5 and 10 s extension. An unmatched alert is observable false only when it falls between consecutive equal, known room labels within the same time segment. Other unmatched alerts remain unresolved. The measure is a proxy for false switches during stable visible room exposure.

Report directed interval recall and the observable false-switch rate. Because the annotation lacks exhaustive physical crossing times, physical precision is unidentified. At an emitted time t, the delay bound is `[t – hi, t – lo]`. The two endpoints can straddle zero, even when the actual alert comes before the first new-room label. No exact crossing latency is computed. Room error charges abstention as an error and also reports coverage and selective error. Duration weighting assigns each elapsed inter-snapshot duration to its ending snapshot and excludes cross-segment time.

## Parameter selection and comparisons

Policy selection is lexicographic on inner validation only. Prefer candidates reaching 55% interval recall. Among those, minimise observable false switches and then mean positive delay relative to the first new-room label, then prefer higher recall. If every candidate misses the recall target, maximise recall first. This target is a pilot criterion. It is not a deployment threshold. The search crosses flip-rate values 0.025 and 0.12 per second, certainty thresholds 0.55 and 0.72, and one versus two confirming snapshots. Fixed, full weighting, confidence-only, adaptive persistence, CUSUM and the continuous-emission HMM each receive eight candidates in full mode. Fast confirmation is scored as an ablation. Additional operating points are selected using the 45% and 65% inner recall targets and 15 and 30 false switches per known-stable hour. The RF and logistic model settings are predefined for Caregroup, so the inner search targets calibration and temporal parameters. The HMM is compared with both a tuned rate and a rate derived from interval counts and bracketed duration using only outer training data. The majority and fixed confirmation baselines use the calibrated RF scores.

Report six individual folds, pooled counts and exploratory percentile intervals obtained by resampling whole participants. PID002 contributes 30 of the 61 references, so pooled recall and bootstrap intervals are sensitive to participant mix. Synthetic perturbations are applied to the same held-out raw snapshots for each compared method. Random missing reads at 5–30%, five-snapshot blocks of lost reads and additive 1, 3 and 5 dB noise are synthetic stress conditions with fixed seeds and no held-out re-fitting. Higher apparent recall under noise can arise from the increased number of spurious alerts eligible for a match.

A physical-error comparison requires alignment checked on calibration data, a geometry-defined fixed boundary, an independent marker for the tagged person, and an application tolerance set using synchronisation and sampling uncertainty. Any virtual partition of an RF-Behavior laboratory walk should be labelled as such. If trials do not contain adequate independently observed repeated crossings, seek supervisor approval for a small controlled labelled wearable experiment.
