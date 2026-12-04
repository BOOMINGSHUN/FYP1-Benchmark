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
