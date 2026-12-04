# Benchmark refinement

The source baseline was the supplied Version 1 archive. Its source differences from the previous GitHub revision were in Notebook 06. The archive also contained an executed Windows 11, Python 3.14.7 run. Its notebook outputs, CSVs, figures and checkpoints were preserved as the historical record. This revision writes new runs to distinct directories.

## What changed

| Area | Revision |
|---|---|
| Notebooks 00–07 | Numbered, shorter explanations of the research decisions and a summary of the training, inference and evaluation in 07 |
| Notebook 06 | Preserved high-contrast tables, a readable external legend, exact grouped markers and historical review. Reused the run checkpoint validator. Reduced overlapping figures and moved any regenerated historical figures outside the original run |
| Caregroup | Kept the participant and interval protocol. Added a Random Forest using the raw, zero-coded RSSI vector only as a feature ablation against the same estimator with missing-read masks and room summaries |
| RFID Reading | Retained offline classifications and strict recording/EPC holdout. Added a separate causal prefix experiment scored by final passage and direction labels |
| Wearable RFID | Repeated the real archive and clock eligibility audit. Separated paired file identity from validated physical crossing truth |
| Supplementary data | Retained Autoparts and Detego. TransTM now counts pointers and genuine CSV entries separately and inspects the field structure of a small sample when data exist |

Compiled caches and generated outputs were excluded from the source publication. The notebooks still install the pinned packages inside the selected kernel, and the split guards, replay implementations, bounded-delay evaluation and reproducibility checks are retained.

## Causal warehouse protocol

The same final movement class is carried by all reads in a recording. Codes 0 and 1 indicate the two passage directions. Codes 2, 3 and 4 provide non-crossing scenarios for approach, static and turn-back. One-second windows use relative timestamps from the recording marker. Features include per-antenna count, peak, mean, standard deviation, signal trend and contrasts between the antennas. Unread antennas have missing strengths. Later reads are inaccessible to an earlier window.

Calibrated probabilities come from a Random Forest trained using grouped recording folds. An inner grouped split compares policy families at four seconds using directed F1 and then fewer false crossings. A separate grouped sigmoid calibration is fitted within each inner training set. The held-out recording is untouched until evaluation. The new prefix experiment permits physical EPC reuse across recording folds. The retained offline recording-and-EPC experiment supplies the stricter generalisation check.

The snapshot baseline applies threshold and confirmation to current evidence. The fixed and confidence filters reuse the Caregroup replay function on the binary passage hypothesis. The CUSUM reuses its directional accumulator starting from the non-crossing hypothesis. Each method can announce at most one direction per recording. In the prediction file, codes 0 and 1 are direction announcements and code 3 means no announcement at the horizon. Coverage requires an observed read at or beyond the scoring horizon, and the decision uses only reads up to it. Timing is elapsed seconds from the recording marker. No physical crossing time or zone trajectory is inferred from the recording label.

## Wearable eligibility

The paired RFID and motion-capture files can establish correspondence by trial identity. A physical boundary requires a documented interpretation of the motion-capture frame, and physical detection delay requires independent clocks or verified synchronization anchors. Keep `RF-Behavior.zip` or the extracted `RF-Behavior/` folder with its modality subfolders and per-trial ZIP files, and the motion-capture archives or `mocap/` in the data root. When available, keep the release `meta/trials_Lab.csv`, `meta/classes.csv` and `meta/nodes.csv` alongside them. Independent synchronization and spatial references remain necessary to unblock this evaluation.

## Full-run results

The 90 warehouse recordings contain 30 genuine passages and 60 non-crossing scenarios. At four seconds, all 90 recordings had coverage under the stated rule.

| Four-second warehouse method | Directed F1 | Directed recall | False crossings | Missed crossings |
|---|---:|---:|---:|---:|
| Snapshot threshold and confirmation | 0.857 | 90.0% | 6 | 3 |
| Fixed Bayesian | 0.697 | 76.7% | 13 | 7 |
| Confidence-adaptive | 0.286 | 16.7% | 0 | 25 |
| Sequential CUSUM | 0.780 | 76.7% | 6 | 7 |

All four methods had zero wrong-direction calls at four seconds. The snapshot method led this forecast comparison. CUSUM reduced false calls compared with fixed Bayesian inference at equal recall, then missed more genuine passages than the snapshot method. Turn-back recordings accounted for most of the false calls from the leading policies. The six-second result covers 85 recordings. The held-out scores are descriptive and did not select policies.

Caregroup retained 25,924 snapshots, 21,450 labelled observations and 61 reference intervals. The preprocessing ablation reduced zone error from 8.52% with the zero-coded RSSI vector to 7.14% with the existing features. Observable false switches fell from 852 to 517, and interval matches fell from 47 to 40 at the respective ML-only operating points. The complete sequence CUSUM matched the same 33 references as the fixed filter and recorded 106 observable false switches versus 138. Both had median interval delay bounds of approximately −3.04 to +14.14 seconds. Full weighting and confidence-only both matched 31 references with 96 false switches. Historical and current counts refer to the same annotation protocol.

The 1,030 warehouse recording–tag samples still give 92.72% offline accuracy in the recording-and-EPC holdout. The 40,000 Autoparts scans give 87.50% accuracy for gradient boosting on held-out shelf rows. The Detego audit contains 155,282 reads. The supplied TransTM archive contains 162 pointers and zero raw CSVs. The wearable audit identified 1,920 exact-name C2 pairs. The 30 sampled pairs still showed that a shared physical time mapping was unavailable from the recorded clock fields. Exact wearable delay and wearable classification both remain unscored.

## Execution and reproducibility

All eight notebooks ran in fresh Linux x64 CPython 3.14.7 kernels in full mode on the supplied datasets, using source revision `a21dadf`. A separate quick run from an extracted source ZIP also ran all eight notebooks. The final notebook passed all 27 tests. Additional checks validated notebook source and outputs, held-out recording groups, causal announcement times, the temporal replay, interval delay arithmetic and the exported PNGs.

Every prior Caregroup event count reproduced the uploaded Windows results. The pooled offline warehouse and shelf metrics reproduced to within 5 × 10⁻⁹, with numerical differences confined to probability scores. A separate presentation replay of the uploaded Windows run verified all 54 tracked files and exported two figures outside that run directory. The original uploaded ZIP and its full Windows run were preserved. This revision was executed on Linux. Windows x64 compatibility is supported by the unchanged dependencies and the prior Windows 11 run with Python 3.14.7.
