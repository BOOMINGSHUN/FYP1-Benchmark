# FYP1 preliminary findings

See the [refinement record](REFINEMENT_RECORD.md#full-run-results) for the newer causal warehouse and raw-feature ablation results. The results below describe the earlier VS Code revision.

## VS Code revision at full mode

This revision reevaluated six held-out Caregroup participants with 25,924 snapshots, 21,450 labelled snapshots and 61 independently annotated room-change intervals. It reproduced the earlier fixed and full adaptive results before comparing the new candidates. The full mode used the predeclared 5 s late extension. The last column shows the median lower and upper delay bounds in seconds over each method’s matched intervals.

| Method | Zone error | Matched | Missed | Observable false switches | Median bounds (s) |
|---|---:|---:|---:|---:|---:|
| Uncalibrated RF | 7.14% | 40/61 | 21 | 517 | -4.05 to +13.14 |
| Calibrated RF | 6.23% | 40/61 | 21 | 505 | -3.56 to +13.65 |
| Calibrated RF + fixed confirmation | 6.05% | 34/61 | 27 | 159 | -2.54 to +14.17 |
| Calibrated RF + majority | 6.10% | 34/61 | 27 | 214 | -2.54 to +14.16 |
| Tuned Gaussian HMM | 21.26% | 30/61 | 31 | 496 | -1.02 to +14.19 |
| Interval-rate Gaussian HMM | 18.76% | 22/61 | 39 | 218 | +1.01 to +18.22 |
| RF + fixed filter | 5.86% | 33/61 | 28 | 138 | -3.04 to +14.14 |
| RF + full adaptive weighting | 5.74% | 31/61 | 30 | 96 | -3.04 to +14.17 |
| RF + confidence only | 5.73% | 31/61 | 30 | 96 | -3.04 to +14.17 |
| RF + adaptive persistence | 5.86% | 33/61 | 28 | 138 | -3.04 to +14.14 |
| RF + sequential CUSUM | 5.79% | 33/61 | 28 | 106 | -3.04 to +14.14 |

The sequential CUSUM and fixed filter matched the same 33 references, with nearly identical median delay bounds. CUSUM reduced observed false switches by 32, or 23.2%, and the paired participant bootstrap gave an exploratory 95% range of -14.03 to -2.02 false switches per known-stable hour for the CUSUM-minus-fixed difference. Six participants at one site give limited external evidence. CUSUM uses a decision score and was excluded from probability calibration metrics.

The advantage depends on the operating point and input quality. At the inner-selected 15-false-per-hour budget, fixed and CUSUM each matched 28 intervals with 77 observable false switches on the held-out data. Under 30% synthetic read dropout, CUSUM matched 44 intervals with 1,147 false switches, while fixed matched 39 with 1,130. An increase in candidate alerts can raise interval matches by chance. Under five-snapshot bursts, CUSUM had 24 matches and 84 false switches versus the fixed filter’s 25 and 109. The full adaptive weighting had the lowest clean false count among these primary temporal candidates, with two fewer matches than fixed.

Confidence-only matched the full weighting result. The read-quality multiplier was saturated on about 39–100% of fresh observations, depending on held-out participant. The recency multiplier was active on about 0.03–13% of same-segment fresh gaps no larger than the stale threshold. Adaptive persistence tied fixed on clean event counts. These observations suggest that the extra modifiers do little at the tested cadence and parameter values.

The interval-rate HMM used independently bracketed training changes, including those separated by TRA. The inner-tuned HMM recovered 30 intervals and the interval-rate variant 22. Their different emission model and lower measured performance are part of the baseline comparison.

The warehouse and static experiments use separate tasks. The strict recording-and-EPC holdout produced 92.72% offline passage accuracy and 0.936 directed F1. The gradient boosting model yielded 87.50% accuracy on held-out contiguous shelf rows. The Detego audit covered 155,282 reads. TransTM contributed no model observations because the input holds only Git LFS pointers.

Both RF-Behavior motion-capture archives opened. The exact name key paired 1,920 C2 lab trials and the 30-pair sample had monotone timelines and Hips coordinates in millimetres. The raw RFID first-read minus motion-capture header difference ranged from 775.02 to 824.08 seconds. These are diagnostics of stored clock fields. A verified mapping and physical boundary were unavailable, so the wearable detector and exact physical crossing delay remain unscored. Objective 3 is deferred.

The [VS Code validation record](FYP1_VSCODE_VALIDATION.md) describes the execution and evidence. The rest of this document records the prior implementation and exploratory pilot for comparison.

## Prior benchmark record

The six-person Caregroup run shows a measurable trade-off between false alerts and interval recall. The fixed RF filter recovered 33 of 61 directed intervals with 138 observable false switches. The adaptive RF filter recovered 31 with 96 false switches. The adaptive filter reduced observable false switches by 30.4% relative to fixed inference while missing two additional intervals at the prespecified 5 s matching extension. This supports further investigation of confidence weighting. Clear superiority at the primary operating point remains unestablished.

## Caregroup room inference and alerts

Metrics pool six held-out people, ten sessions, 25,924 timestamps and 21,450 known-room labels. All methods have the same reference intervals and 5.98 h of same-known-room exposure.

| Method | Zone error | Matched / 61 | Missed | Observable false | Unresolved | False per hour |
|---|---:|---:|---:|---:|---:|---:|
| Strongest floor tag | 56.86% | 25 | 36 | 672 | 209 | 112.35 |
| Strongest with fixed 3 | 60.83% | 6 | 55 | 118 | 27 | 19.73 |
| Logistic regression | 13.60% | 43 | 18 | 871 | 290 | 145.62 |
| Continuous-emission HMM | 18.05% | 17 | 44 | 179 | 34 | 29.93 |
| RF, uncalibrated | 7.14% | 40 | 21 | 517 | 222 | 86.44 |
| RF, sigmoid calibrated | 6.23% | 40 | 21 | 505 | 214 | 84.43 |
| RF with causal majority | 7.11% | 32 | 29 | 224 | 84 | 37.45 |
| RF with fixed forward filter | 5.86% | 33 | 28 | 138 | 63 | 23.07 |
| RF with adaptive forward filter | 5.74% | 31 | 30 | 96 | 57 | 16.05 |

The adaptive filter’s median lower and upper delay endpoints are −3.04 s and +14.17 s. Fixed filtering gives −3.04 s and +14.14 s. These are medians of interval endpoints across each method’s own matches. Their similarity cannot establish equivalent physical latency. Matched delays are subject to selection because missed crossings contribute no delay.

| Late extension | Fixed matched / false | Adaptive matched / false |
|---|---:|---:|
| 0 s | 26 / 145 | 24 / 103 |
| 2 s | 29 / 142 | 29 / 98 |
| 5 s (primary) | 33 / 138 | 31 / 96 |
| 10 s | 45 / 126 | 43 / 84 |

At the prespecified 2 s sensitivity setting, both filters matched 29 intervals and the adaptive filter had 44 fewer observable false switches. The comparison uses two existing policies and a tighter scoring window, so it is evidence of a possible advantage under that evaluation setting. Over six participants, pooled interval-recall bootstrap ranges span 45.0–73.7% for fixed and 41.9–70.3% for adaptive. PID002 alone supplies 30 reference intervals.

Ablation attributes the observed clean-data difference primarily to confidence weighting. At the fixed policy parameters, confidence only yielded the same 31 matches and 96 false switches as the full adaptive candidate. Reliability-only and recency-only each yielded 33 and 138, as did fixed filtering. Fast confirmation made no count difference at the selected settings. Sigmoid calibration improved the unfiltered RF Brier score from 0.0806 to 0.0472 and the fixed-filter match count from 25 to 33, with false switches rising from 116 to 138. The three-snapshot observation window returned 38 matches versus 40 for snapshot RF and reduced observable false switches from 517 to 472.

At 30% synthetic read dropout, RF alone showed 52 matches and 4,251 observable false switches. Fixed filtering showed 39 and 1,130. Adaptive filtering showed 32 and 614. The extra raw RF matches accompany much higher false-alert exposure. Under the five-snapshot burst condition, fixed filtering recovered 25 intervals and adaptive recovered 22. These perturbations model missing/read-quality stress. Measured obstruction and hospital performance remain untested.

## Previous exploratory pilot

| Method | Earlier matched / false | Current matched / false |
|---|---:|---:|
| RF alone | 40 / 547 | 40 / 517 |
| RF + fixed | 22 / 115 | 33 / 138 |
| RF + adaptive | 20 / 92 | 31 / 96 |

The earlier metric CSV and reference file were used for comparison. Both runs recovered 61 room references and a median width of 15.16 s. The new RF feature masks, calibration, confirmation selection and matching behaviour differ from the pilot. The primary late extension carries over for comparison, and both periods use the same uploaded site and people. The new adaptive policy recovered 11 more reference intervals with four additional observable false switches. Exact reproduction of the pilot’s model scores depends on the earlier implementation and parameter details.

## Supporting tasks

### Warehouse passage

The 90 grouped recordings contain 1,030 full-recording tag samples and 12 recurring tag IDs. Raw tags and file timestamps were excluded from features.

| Test set | Model | Unit | Accuracy | Directed crossing F1 |
|---|---|---|---:|---:|
| Held-out recordings | Random Forest | Recording | 100.00% | 1.000 |
| Held-out recordings | Random Forest | Recording–tag | 94.17% | 0.957 |
| Held-out recordings | Gradient boosting | Recording–tag | 95.92% | 0.954 |
| Held-out recordings and EPCs | Random Forest | Recording–tag | 92.72% | 0.936 |

Recording-level pooling averages probabilities across tags for the same movement trial. The stronger tag-and-recording holdout reduced RF tag-level accuracy and had 22 false crossings among 670 noncrossing samples, 13 missed crossings among 360 moving-in/out samples, and six wrong-direction predictions. Move-close caused more false crossing calls than turn-back (8.33% versus 0.56% in that holdout). The experiment used complete recordings from one gate configuration, so online latency and external gate transfer remain open.

### Static shelf classification

Gradient boosting achieved 94.43% accuracy on grouped held-out tags and 87.50% on contiguous held-out shelf rows. Under identical 20% synthetic antenna dropout, these figures were 80.97% and 76.02%. Static labels were assigned from the fixed shelf midpoint. These are auxiliary signal–location results.

### Audits

RF-Behavior yielded 5,039,325 parsed wearable RFID reads but zero paired motion-capture trials. The alignment interface was exercised with known anchors in tests. RF-Behavior calibration and actual wearable zone accuracy remain pending. Detego produced per-setup summaries for 155,282 reads across 35 experiments. All 162 TransTM CSVs were LFS pointers.

## Verification and next milestone

The full CLI completed Caregroup, passage and Autoparts on Python 3.12.16. The output includes held-out predictions and event matches, calibration, interval sensitivity, ablation, clustering uncertainty and real replay figures. Nineteen tests passed, including the real joint-cohort test. The fixed and confidence-only policies are the main experimental comparison to retain for an independent wearable study. The next FYP1 milestone is a paired C2 motion and logging-clock audit with the supervisor to decide whether the recorded paths can support predeclared virtual boundaries. FYP2 can use an independent wearable cohort and record repeated independently timed crossings, subject to supervisor approval of the setup and collection protocol.

[Result files and reproduction](../results/README.md) · [Research protocol](RESEARCH_PROTOCOL.md) · [Dataset audit](DATASET_AUDIT.md)
