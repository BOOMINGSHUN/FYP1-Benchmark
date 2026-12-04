"""Dataset-specific loading. Ground truth and identifiers stay out of features."""
from dataclasses import dataclass
from hashlib import file_digest, sha256 as hash_bytes
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd


SOURCES = {
    "caregroup": ("RFID-Datasets-caregroup.zip", "https://github.com/care-group/RFID-Datasets",
                  "Public author upload; redistribution licence unverified"),
    "rfid_reading": ("RFID_reading_dataset.zip", "https://github.com/ganjar87/RFID_reading_dataset",
                     "Public author upload; redistribution licence unverified"),
    "rf_behavior": ("RF-Behavior.zip", "https://huggingface.co/datasets/Si-Z/RF-Behavior",
                    "Gated academic use, CC BY-NC-SA 4.0"),
    "autoparts": ("Observations_autoparts.csv", "https://zenodo.org/records/6502312",
                  "CC BY 4.0, Zenodo v1"),
    "detego": ("Detego Tag Localization Dataset.zip", "https://github.com/detegods/tag_localization",
               "Public author upload; no licence in supplied archive"),
    "transtm": ("TransTM_Dataset.zip", "https://github.com/FreyaYi/TransTM_Dataset",
                "Public pointers; rights to underlying data unverified"),
}
ROOMS = {
    **{f"bedroom_location_{name}": 0 for name in ("bed", "wardrobe", "drawers", "mirror", "chair")},
    **{f"kitchen_location_{name}": 1 for name in (
        "table", "worktop_corner", "worktop_sink", "worktop_stove")},
    "TRA": -1,
}
PASSAGE = {0: "move_in", 1: "move_out", 2: "move_close", 3: "static", 4: "turn_back"}
GATE_COLS = ["epc", "timestamp", "antenna", "read_count_candidate", "signal", "code"]


def locate(root, name):
    def normal(value):
        return re.sub(r"[^a-z0-9]+", "", value.lower())
    target = normal(name)
    root = Path(root)
    direct = root / name
    if direct.is_file():
        return direct
    matches = sorted(p for p in root.rglob("*") if p.is_file() and (
        normal(p.name) == target or normal(re.sub(r"^\d+-", "", p.name)) == target))
    if not matches and name.endswith(".zip"):
        aliases = {
            "RFID-Datasets-caregroup.zip": ("RFID-Datasets-master", "RFID-Datasets", "RFID-Datasets-caregroup"),
            "RFID_reading_dataset.zip": ("RFID_reading_dataset", "RFID_reading_dataset-main", "RFID_dataset"),
            "Detego Tag Localization Dataset.zip": ("Detego Tag Localization Dataset", "tag_localization"),
            "TransTM_Dataset.zip": ("TransTM_Dataset", "TransTM_Dataset-main"),
            "RF-Behavior.zip": ("RF-Behavior", "rfid"),
        }.get(name, ())
        for alias in aliases:
            paths = sorted(root.rglob(alias))
            if name == "RF-Behavior.zip" and root.name == alias:
                paths.insert(0, root)
            matches = [p for p in paths if p.is_dir() and not p.is_symlink()]
            if matches:
                break
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {name} under {root}; found {len(matches)}")
    return matches[0]


def member(archive, suffix):
    matches = [name for name in archive.namelist() if name.split("/")[-1] == suffix]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one ZIP member named {suffix}; found {len(matches)}")
    return matches[0]


def is_lfs_pointer(stream):
    return stream.readline(100).strip() == b"version https://git-lfs.github.com/spec/v1"


class DirectoryArchive:
    """Read an extracted dataset through the same interface as its ZIP."""
    def __init__(self, root):
        self.files = {p.relative_to(root).as_posix(): p for p in root.rglob("*")
                      if p.is_file() and p.resolve().is_relative_to(root.resolve())}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def namelist(self):
        return list(self.files)

    def open(self, name):
        return self.files[name].open("rb")

    def read(self, name):
        return self.files[name].read_bytes()

    def getinfo(self, name):
        return SimpleNamespace(file_size=self.files[name].stat().st_size)


def open_collection(path):
    return DirectoryArchive(path) if path.is_dir() else ZipFile(path)


def sha256(path):
    if path.is_dir():
        digest = hash_bytes()
        archive = DirectoryArchive(path)
        for name, member_path in sorted(archive.files.items()):
            digest.update(name.encode("utf-8") + b"\0" + sha256(member_path).encode("ascii"))
        return digest.hexdigest()
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


@dataclass
class Caregroup:
    meta: pd.DataFrame
    rssi: np.ndarray
    tag_rooms: np.ndarray
    tags: list
    audit: dict


def load_caregroup(path, gap_s=3.0):
    with open_collection(path) as z:
        name = member(z, "RFID - Activity, Location and PID Labels.csv")
        frame = pd.read_csv(z.open(name))
        tags = z.read(member(z, "tags.txt")).decode().split()
    require(frame, ["location_label", "activity_label", "unix_timestamp", "PID", *tags])
    if len(tags) != len(set(tags)) or any(tag[-8:-4] not in {"2222", "3333"} for tag in tags):
        raise ValueError("Unrecognised floor tag map")
    if set(frame.location_label) - ROOMS.keys():
        raise ValueError(f"Unmapped room labels: {set(frame.location_label) - ROOMS.keys()}")
    if not frame.PID.str.fullmatch(r"PID\d{3}[A-Z]?").all():
        raise ValueError("Unrecognised participant/session IDs")
    duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().sort_values(["PID", "unix_timestamp"]).reset_index(drop=True)
    if frame.duplicated(["PID", "unix_timestamp"]).any():
        raise ValueError("Conflicting timestamps within session")
    rssi = frame[tags].to_numpy(np.float32)
    if not np.isfinite(rssi).all() or (rssi > 0).any():
        raise ValueError("Unexpected floor RSSI values")
    time = (frame.unix_timestamp - frame.groupby("PID").unix_timestamp.transform("first")) / 1000
    delta = time.groupby(frame.PID).diff()
    segment = (delta.isna() | (delta > gap_s)).cumsum()
    meta = pd.DataFrame({
        "group": frame.PID.str[:6], "session": frame.PID, "segment": segment,
        "time": time, "zone": frame.location_label.map(ROOMS), "location": frame.location_label,
    })
    audit = {
        "file": name, "rows": len(frame), "duplicates_removed": duplicates, "columns": list(frame),
        "unknown_rows": int((meta.zone < 0).sum()), "groups": int(meta.group.nunique()),
        "sessions": int(meta.session.nunique()), "labels": frame.location_label.value_counts().to_dict(),
        "zero_read_cells": int((rssi == 0).sum()), "empty_snapshots": int((rssi == 0).all(1).sum()),
        "rssi_range_dbm": [float(rssi.min()), float(rssi[rssi < 0].max())],
        "gap_median_s": float(delta.median()), "gap_max_s": float(delta.max()),
        "time": "Unix ms converted to seconds since session start",
        "labels_provenance": "Video-reviewed semantic activity locations; TRA unknown",
        "hardware": "Impinj R420 and four ceiling antennas, fixed floor tags",
        "grouping": "PID prefix is participant; suffix distinguishes repeated PID002 sessions",
        "exclusions": "OpenHAB, activity and metadata omitted as predictors",
    }
    return Caregroup(meta, rssi, np.array([int(t[-8:-4] == "2222") for t in tags]), tags, audit)


def floor_features(raw, tag_rooms, segments, window=3):
    """Feature histories reset at segment boundaries and never look ahead."""
    seen = raw != 0
    signal = np.where(seen, raw, -100.0)
    summary = []
    for room in (0, 1):
        keep = tag_rooms == room
        counts = seen[:, keep].sum(1)
        summary.extend([signal[:, keep].max(1), counts / keep.sum(),
                        np.divide((raw[:, keep]).sum(1), counts,
                                  out=np.full(len(raw), -100.0), where=counts > 0)])
    summary = np.column_stack(summary)
    summary = np.c_[summary, summary[:, 3] - summary[:, 0]]
    snapshot = np.c_[signal, seen, summary].astype(np.float32)
    past = pd.DataFrame(summary).groupby(np.asarray(segments), sort=False).rolling(
        window, min_periods=1).mean().droplevel(0).reindex(range(len(raw))).to_numpy()
    quality = seen.mean(1)
    strongest = np.where(seen.any(1), np.where(summary[:, -1] == 0, -1,
                         (summary[:, -1] > 0).astype(int)), -1)
    return snapshot, np.c_[snapshot, past].astype(np.float32), summary, quality, strongest


def load_gate(path):
    tables, markers = [], []
    with open_collection(path) as z:
        for name in sorted(n for n in z.namelist() if n.lower().endswith(".csv")):
            data = pd.read_csv(z.open(name), header=None)
            if data.shape[1] != len(GATE_COLS):
                raise ValueError(f"Unexpected field count in {name}")
            data.columns = GATE_COLS
            data["timestamp"] = pd.to_datetime(data.timestamp, format="%Y/%m/%d %H:%M:%S.%f")
            data["recording"] = Path(name).stem
            start = data.epc.isna()
            if start.sum() != 1 or not start.iloc[0] or not (data.loc[start, "signal"] == 0).all():
                raise ValueError(f"Unexpected header-marker pattern in {name}")
            if data.code.nunique() != 1 or not set(data.code) <= PASSAGE.keys():
                raise ValueError(f"Conflicting recording class in {name}")
            if not set(data.antenna) <= {0, 1} or not np.isfinite(data.signal).all():
                raise ValueError(f"Unexpected antenna or RF value in {name}")
            markers.append(data.loc[start].copy())
            valid = data.loc[~start].copy()
            valid["time"] = (valid.timestamp - data.timestamp.iloc[0]).dt.total_seconds()
            if (valid.time < 0).any():
                raise ValueError(f"Reads precede the start marker in {name}")
            tables.append(valid)
    if not tables:
        raise ValueError("Empty RFID Reading archive")
    return pd.concat(tables, ignore_index=True), pd.concat(markers, ignore_index=True)


def passage_features(reads):
    records = []
    for (rec, epc), data in reads.groupby(["recording", "epc"]):
        row = {"recording": rec, "tag": epc, "label": int(data.code.iloc[0])}
        for ant in (0, 1):
            part = data.loc[data.antenna == ant]
            sig = part.signal
            time = part.time
            row.update({f"a{ant}_{key}": val for key, val in {
                "count": len(part), "min": sig.min(), "max": sig.max(), "mean": sig.mean(),
                "std": sig.std(ddof=0), "median": sig.median(), "q90": sig.quantile(.9),
                "first": time.min(), "last": time.max(), "median_time": time.median(),
                "peak_time": part.loc[sig.idxmax(), "time"] if len(part) else np.nan,
            }.items()})
        for key in ("first", "last", "peak_time", "count", "max"):
            row[f"delta_{key}"] = row[f"a1_{key}"] - row[f"a0_{key}"]
        records.append(row)
    return pd.DataFrame.from_records(records)


def static_features(frame, boundary):
    rss = [f"rssi_antenna{i}" for i in range(1, 5)]
    counts = [f"rc_antenna{i}" for i in range(1, 5)]
    require(frame, ["TagID", "true_x", "true_y", "read", *rss, *counts])
    rssi = frame[rss].to_numpy(float)
    count = frame[counts].to_numpy(float)
    if not np.isfinite(rssi).all() or not np.isfinite(count).all() or (count < 0).any():
        raise ValueError("Unexpected nonfinite RSSI or invalid counts")
    if not np.array_equal(count == 0, rssi == -100):
        raise ValueError("Autoparts sentinel disagrees with read counts")
    if frame.groupby("TagID")[["true_x", "true_y"]].nunique().max().max() != 1:
        raise ValueError("Tag coordinates are not fixed")
    if frame.groupby(["true_x", "true_y"]).TagID.nunique().max() != 1:
        raise ValueError("Distinct tags share a coordinate; group spatial locations jointly")
    return np.c_[rssi, np.log1p(count), count > 0], (frame.true_x >= boundary).astype(int).to_numpy()
