"""Reproducible inventory and descriptive analyses for all supplied datasets."""
from pathlib import Path
from zipfile import BadZipFile
import csv
import io
import json

import numpy as np
import pandas as pd

from .data import (SOURCES, PASSAGE, is_lfs_pointer, load_caregroup, load_gate, locate, member,
                   require, sha256, static_features, open_collection)
from .evaluate import reference_intervals
from .wearable import audit_wearable


def detego(path, output):
    with open_collection(path) as z:
        name = member(z, "dataset.csv")
        d = pd.read_csv(z.open(name))
        shapes = {key: list(np.load(z.open(member(z, key)), allow_pickle=False).shape)
                  for key in ("2d.npy", "2d_asymmetric.npy", "3d.npy")}
    require(d, ["experiment_nr", "setup", "experiment", "tags", "milliseconds", "serial", "rssi"])
    d = d.sort_values(["experiment_nr", "serial", "milliseconds"])
    d["gap_ms"] = d.groupby(["experiment_nr", "serial"]).milliseconds.diff()
    experiments = d.groupby(["setup", "experiment", "experiment_nr"]).agg(
        reads=("rssi", "size"), observed_tags=("serial", "nunique"), nominal_tags=("tags", "first"),
        median_gap_ms=("gap_ms", "median"), p90_gap_ms=("gap_ms", lambda s: s.quantile(.90)),
        rssi_std=("rssi", "std")).reset_index()
    experiments["unseen_tags"] = experiments.nominal_tags - experiments.observed_tags
    experiments.to_csv(output / "detego_experiments.csv", index=False)
    setup = experiments.groupby(["setup", "experiment"]).agg(
        experiments=("experiment_nr", "nunique"), reads=("reads", "sum"),
        unseen_tag_slots=("unseen_tags", "sum"), median_gap_ms=("median_gap_ms", "median"),
        mean_rssi_std=("rssi_std", "mean")).reset_index()
    setup.to_csv(output / "detego_setup_summary.csv", index=False)
    return {"file": name, "rows": len(d), "columns": list(d.columns[:-1]),
            "experiments": int(d.experiment_nr.nunique()), "coordinate_shapes": shapes,
            "duplicate_read_fields": int(d.drop(columns="gap_ms").duplicated().sum()),
            "missing_fields": int(d.isna().drop(columns="gap_ms").sum().sum()),
            "labels_provenance": "Independent fixed coordinates relative to serial 0",
            "grouping": "Experiment, setup, serial; nominal tag counts checked per experiment",
            "time": "Elapsed milliseconds per experiment", "hardware": "Moving handheld reader, fixed tags",
            "exclusions": "Descriptive analysis only; no human or tag crossings"}


def inventory(root, output, config):
    output.mkdir(parents=True, exist_ok=True)
    all_records = []
    for name, (filename, url, terms) in SOURCES.items():
        record = {"dataset": name, "source_url": url, "requested_input": filename,
                  "terms": terms, "version": "v1" if name == "autoparts" else "upload hash; commit not recorded"}
        if name in config.get("disabled_datasets", []):
            record.update(status="not_applicable", transition_task="not_applicable",
                          reason="Disabled in notebook 00")
            all_records.append(record)
            continue
        try:
            path = locate(root, filename)
            record.update(input=path.relative_to(root).as_posix(),
                          size_bytes=(sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
                                      if path.is_dir() else path.stat().st_size),
                          sha256=sha256(path), format="directory" if path.is_dir() else path.suffix.removeprefix("."),
                          status="available", transition_task="not_applicable")
            if name == "caregroup":
                params = config[name]
                d = load_caregroup(path, params["max_snapshot_gap_s"])
                refs, excluded = reference_intervals(d.meta, params["max_reference_interval_s"])
                refs.assign(width_s=refs.hi - refs.lo).to_csv(output / "caregroup_intervals.csv", index=False)
                excluded.to_csv(output / "caregroup_excluded_intervals.csv", index=False)
                record.update(d.audit, transition_task="available", nominal_intervals=len(refs),
                              excluded_long_intervals=len(excluded),
                              median_width_s=float((refs.hi - refs.lo).median()))
            elif name == "rfid_reading":
                data, markers = load_gate(path)
                record.update(file="RFID_dataset/*.csv", rows=len(data) + len(markers),
                              columns=list(data.columns[:6]), recordings=len(markers),
                              distinct_epcs=int(data.epc.nunique()), group_tag_samples=int(
                                  len(data[["recording", "epc"]].drop_duplicates())),
                              label_recordings={PASSAGE[k]: v for k, v in markers.code.value_counts().items()},
                              labels_provenance="Alfian et al. (2020), Table 2, same code across recording",
                              time="Naive local timestamp, relative seconds to observed marker",
                              hardware="Alien ALR-9900+ with two antennas; vendor RSS scale",
                              grouping="Recording; 12 EPCs reused across runs",
                              exclusions="One non-read zero-signal start marker per file; no verified crossing timestamps",
                              marker_rows=len(markers), duplicate_read_fields=int(data.duplicated().sum()))
            elif name == "autoparts":
                frame = pd.read_csv(path)
                _, y = static_features(frame, config[name]["x_boundary"])
                record.update(file=path.name, rows=len(frame), columns=list(frame),
                              groups=int(frame.TagID.nunique()), zone_rows=np.bincount(y).tolist(),
                              time="Read index; author reports 5 s scans",
                              labels_provenance="Known fixed shelf coordinates; split on x=125",
                              hardware="ThingMagic Mercury 6, four monostatic antennas, fixed tags",
                              grouping="TagID unique per coordinate; held-out contiguous shelf rows separately",
                              exclusions="Temporal inference and crossing delay not applicable")
            elif name == "detego":
                record.update(detego(path, output))
            elif name == "rf_behavior":
                record.update(audit_wearable(path, root), status="partial", transition_task="blocked")
            elif name == "transtm":
                with open_collection(path) as archive:
                    csvs = [n for n in archive.namelist() if n.lower().endswith(".csv")]
                    pointer_count, raw_count = 0, 0
                    sampled = []
                    for entry in csvs:
                        with archive.open(entry) as stream:
                            if is_lfs_pointer(stream):
                                pointer_count += 1
                                continue
                        raw_count += 1
                        if len(sampled) < 5:
                            with archive.open(entry) as stream:
                                rows = csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig",
                                                                  errors="replace"))
                                first = next(rows, [])
                                sampled.append({"path": entry, "field_count": len(first),
                                                "possible_header": first if any(
                                                    x.lower().strip() in {"timestamp", "time", "rssi",
                                                                        "epc", "phase", "antenna"}
                                                    for x in first) else None})
                record.update(file="class folders/*.csv", csv_files=len(csvs),
                              lfs_pointers=pointer_count, raw_csv_files=raw_count, raw_sample=sampled,
                              status="partial" if raw_count else "blocked",
                              exclusions=("Raw files found. The provided activity groups do not establish "
                                          "time-resolved zone or crossing truth." if raw_count else
                                          "No raw readings. Replace the pointer files with the actual CSVs."))
        except (OSError, ValueError, KeyError, BadZipFile) as exc:
            record.update(status="blocked", transition_task="blocked", reason=str(exc))
        all_records.append(record)
    (output / "dataset_manifest.json").write_text(json.dumps(all_records, indent=2) + "\n", encoding="utf-8")
    return all_records
