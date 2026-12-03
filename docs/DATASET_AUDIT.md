# Dataset audit

The six project inputs were opened locally and hashed. The [manifest](../results/preliminary/audit/dataset_manifest.json) records filenames, exact bytes, SHA-256 hashes, schemas, metadata, grouping, exclusions and access terms. Upload commit IDs were unavailable. Archive contents were read directly.

| Input used | Measured inventory | Benchmark eligibility |
|---|---|---|
| `RFID-Datasets-caregroup.zip` | 25,924 snapshots, 196 floor tags, 10 sessions and six people | Video-derived room intervals support causal replay and bounded delay |
| `RFID_reading_dataset.zip` | 53,067 rows, 90 CSVs, 12 recurring EPCs, 1,030 recording–tag samples | Offline directed passage classification |
| `RF-Behavior.zip` | 16,946 RFID trial archives, 5,039,325 parsed observations, four malformed rows, 2,000 lab activity trials across 25 participant IDs | Wearable RFID audit. Paired motion capture was absent |
| `Observations_autoparts.csv` | 40,000 snapshots, 400 fixed, unique tag locations, eight shelf rows | Static shelf-half classification |
| `Detego Tag Localization Dataset.zip` | 155,282 reads across 35 experiments, with fixed-tag coordinate arrays | Descriptive read-pattern analysis |
| `TransTM_Dataset.zip` | 162 of 162 CSVs contain Git LFS pointer text | Sensor values unavailable. README labels describe activity |

## Caregroup

The input is `RFID-Datasets-master/csv/RFID - Activity, Location and PID Labels.csv`. The authors derived semantic location labels from footage and installed fixed floor tags in a kitchen and bedroom. `tags.txt` maps 76 kitchen tags by the `2222` suffix block and 120 bedroom tags by `3333`. The observed nonzero RSSI range is −80 to −51 dBm. Zero is treated as an explicit no-read code, consistent with the archived RSSI schema, negative readings and the floor-reader setup. Original observations include 2,268,240 zero-coded tag cells and every snapshot contains at least one valid read. The median per-session cadence is 1.011 s and the largest gap is 2.494 s. No duplicate snapshots were removed.

Room A includes bed, chair, drawers, mirror and wardrobe. Room B includes table, worktop corner, sink and stove. The map leaves 4,474 TRA snapshots unlabelled and yields 21,450 known-room snapshots. The reference procedure produced 61 room-change intervals. Median width is 15.16 s. No intervals were excluded by the configured gap limits on this copy. Five sessions with IDs PID002A through PID002E are repeats of one participant. OpenHAB, activity and clock time are excluded as predictors. (Smith et al., 2020.) [Authors’ data and testbed description](https://github.com/care-group/RFID-Datasets)

## RFID Reading

The uploaded headerless CSVs share a six-field pattern corresponding to EPC, local timestamp, zero-based antenna IDs, a candidate read-count field, vendor RSS and class. The candidate count field was excluded because the package lacks a formal field specification. Exactly one first row per recording has a blank EPC, zero signal, count-like value 7 and the same class code as the recording. These rows provide observed relative-time origins and are excluded as tag reads. All 52,977 tag reads were retained, including repeated legitimate reads. Every recording has a single class code. The 1,030 recording–tag samples correspond exactly to the class counts in Alfian et al. (2020), Table 2.

| Code | Class | Recordings | Recording–tag samples |
|---|---|---:|---:|
| 0 | Move in | 15 | 180 |
| 1 | Move out | 15 | 180 |
| 2 | Move close | 15 | 180 |
| 3 | Static | 30 | 310 |
| 4 | Turn back | 15 | 180 |

Signal is on a vendor scale. Antenna order and timing are used as learned features, and the model excludes EPC, absolute time and filenames. Recording starts are processing references. There are no independently timed physical crossings or snapshot zone labels. [Original article and class map](https://doi.org/10.1016/j.foodcont.2019.107016) · [Data and reader setup](https://github.com/ganjar87/RFID_reading_dataset)

## RF-Behavior

The upload has 7,902 `rfid`, 1,366 `rfid_15`, 6,841 `rfid_16` and 841 `rfid_17` members. The current official dataset card documents node 13 for the front 1.5 m configuration and nodes 15–17 for separate C4 configurations. The reader reported antenna ID 1 in every inspected trial. Those configurations represent separate recordings. The activity codes A01 through A10 each have 200 trials in this upload. This audit reports activity-code counts and leaves the exact walking/running subset to the accompanying `meta/classes.csv` and laboratory trial table. Four rows had unexpected field counts, and TID and Doppler were empty for all 5,039,325 parsed rows. Phase is present in the schema. No phase feature was fitted.

The trial names are documented as node, modality, environment, participant, activity, repetition and local trial start. The pairing adapter joins node-13 RFID to node-14 motion capture on the shared identity. The upload contains no mocap trial archives, so it produced zero pairs. One sampled node-13 file has a logger-start header around 10:50 and the first read timestamp around 11:03. These are distinct clock fields. Clock mapping requires paired data, a motion-capture timebase and independent synchronisation evidence. Raw RFID identifiers and sample logs were excluded from public evidence. (Zuo et al., 2025.) [Official dataset and access terms](https://huggingface.co/datasets/Si-Z/RF-Behavior/blob/main/README.md)

For the next audit, supply the C2 laboratory mocap archives and the official `meta/trials_Lab.csv`, `meta/classes.csv`, `meta/nodes.csv` and mocap reader documentation if available. Provide a synchronisation record or calibrated independent timing events where the reader documentation does not establish a verified common clock. The current implementation detects name pairs and exposes an affine alignment fitter and coordinate-based crossing extractor.

## Autoparts

Each shelf tag has 100 observations at a unique fixed location. X coordinates span 2.5–247.5. The full layout spans two equal x halves divided at the physical shelf midpoint, x=125 in published coordinate units. The source gives the 250 cm antenna separation and a 5 s reader interrogation cadence. The partition is a virtual division of shelf extent. A zero read count coincides exactly with the −100 RSSI sentinel for all four antennas. Both the mask and the strength/read-count features are retained. Tag IDs, scan indices and coordinates are excluded from model features. The grouped shelf-row test holds out contiguous adjacent rows in addition to the grouped unordered tag split. (Gomes et al., 2022.) [Zenodo v1 and licence](https://doi.org/10.5281/zenodo.6502312)

## Detego and TransTM

Detego measures a moving reader observing fixed tags. The data include elapsed milliseconds per experiment, repeated tag reads, three physical layouts and fixed reference coordinates. There are 164 identical read-field rows, preserved as potentially repeated reads. The setup summary found 244 unseen tag slots across the 10 asymmetric walking experiments, compared with 15 across nine symmetric 2D walking experiments. Those are nominal minus observed tags, and configuration differences may explain part of the gap. The authors allow research use with citation. (Hasler et al., 2019.) [Detego data](https://github.com/detegods/tag_localization)

The TransTM README describes nine human activity classes. Its supplied CSV files are all pointers, so the audit used no sensor rows. The available official repository and project upload do not establish zone references or usable data access for this benchmark. [TransTM repository](https://github.com/FreyaYi/TransTM_Dataset)
