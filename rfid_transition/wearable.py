"""Documented RF-Behavior trial identity and independent reference utilities."""
from collections import Counter
import csv
from dataclasses import dataclass
import io
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np


NAME = re.compile(r"(?P<node>\d+)_(?P<modality>rfid|mocap)_(?P<environment>[123])_"
                  r"(?P<participant>\d+)_(?P<activity>[AME]\d{2})_(?P<repetition>\d+)_"
                  r"(?P<start>\d{14})\.zip")
KEY = ("environment", "participant", "activity", "repetition", "start")
COLS = ["Timestamp", "EPC", "TID", "Antenna", "RSSI", "Frequency", "Hostname",
        "PhaseAngle", "DopplerFrequency"]


def trial_name(name):
    match = NAME.fullmatch(Path(name).name)
    if not match:
        raise ValueError(f"Unrecognised wearable archive name: {name}")
    return match.groupdict()


def pair_trials(rfid_names, mocap_names):
    """Restrict to C2 lab activity filenames and the node-13 RFID configuration."""
    def index(names, node, modality):
        hits = {}
        for name in names:
            fields = trial_name(name)
            if (fields["node"], fields["modality"], fields["environment"]) != (node, modality, "1"):
                continue
            if not fields["activity"].startswith("A"):
                continue
            key = tuple(fields[field] for field in KEY)
            if key in hits:
                raise ValueError(f"Ambiguous C2 trial identity: {key}")
            hits[key] = name
        return hits

    rfid = index(rfid_names, "13", "rfid")
    mocap = index(mocap_names, "14", "mocap")
    return [(key, rfid[key], mocap[key]) for key in sorted(rfid.keys() & mocap.keys())]


@dataclass(frozen=True)
class Alignment:
    scale: float
    offset_s: float
    anchor_count: int
    rms_residual_s: float
    max_residual_s: float
    provenance: str

    def transform(self, seconds):
        return self.scale * np.asarray(seconds) + self.offset_s


def fit_alignment(rfid_anchors, mocap_anchors, provenance):
    """Fit clock map from corresponding independent calibration anchors only."""
    x, y = np.asarray(rfid_anchors, float), np.asarray(mocap_anchors, float)
    if (x.ndim != 1 or x.shape != y.shape or len(x) < 3 or not provenance.strip()
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)):
        raise ValueError("Need at least three finite ordered independent anchors with provenance")
    centred = x - x.mean()
    scale = float(np.dot(centred, y - y.mean()) / np.dot(centred, centred))
    offset = float(y.mean() - scale * x.mean())
    residual = y - (scale * x + offset)
    return Alignment(scale, offset, len(x), float(np.sqrt(np.mean(residual ** 2))),
                     float(np.max(np.abs(residual))), provenance)


def trajectory_crossings(times, position, boundary, max_gap):
    """Interpolate a crossing only between consecutive valid reference samples."""
    t, x = np.asarray(times, float), np.asarray(position, float)
    if (t.ndim != 1 or t.shape != x.shape or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or not np.isfinite(boundary)
            or not np.isfinite(max_gap) or max_gap <= 0):
        raise ValueError("Reference timestamps, boundary and gap must be valid")
    events = []
    for i in range(1, len(t)):
        gap = t[i] - t[i - 1]
        if gap <= max_gap and np.isfinite(x[i - 1:i + 1]).all():
            old, new = int(x[i - 1] >= boundary), int(x[i] >= boundary)
            if old != new:
                crossing = t[i - 1] + gap * (boundary - x[i - 1]) / (x[i] - x[i - 1])
                events.append((float(crossing), old, new))
    return events


def exact_delay(emission_s, crossing_s):
    return np.asarray(emission_s) - np.asarray(crossing_s)


def audit_wearable(path, root):
    folders, classes, antennas, tags_seen = Counter(), Counter(), Counter(), Counter()
    counts = Counter()
    names, first_by_folder = [], {}
    with ZipFile(path) as outer:
        members = [n for n in outer.namelist() if n.endswith(".zip")]
        for name in members:
            fields = trial_name(name)
            names.append(name)
            folder = name.split("/")[0]
            folders[folder] += 1
            classes[f"{fields['node']}:{fields['activity']}"] += 1
            item = outer.getinfo(name)
            if item.file_size > 32 * 1024 * 1024:
                raise ValueError(f"Unexpected wearable member size: {name}")
            with ZipFile(io.BytesIO(outer.read(item))) as nested:
                with io.TextIOWrapper(nested.open("rfid.csv"), encoding="utf-8-sig") as stream:
                    local_start, hardware, header = [stream.readline().strip() for _ in range(3)]
                    if [part.strip() for part in header.lstrip("/ ").split(",")] != COLS:
                        raise ValueError(f"Unexpected RF-Behavior schema: {name}")
                    local_tags, local_antennas = set(), set()
                    first = last = None
                    for row in csv.reader(stream):
                        if not row:
                            continue
                        if len(row) != len(COLS):
                            counts["malformed"] += 1
                            continue
                        t, epc, tid, ant, rssi, freq, host, phase, doppler = row
                        first = t if first is None else first
                        last = t
                        counts["rows"] += 1
                        counts["missing_tid"] += not tid
                        counts["missing_doppler"] += not doppler
                        local_tags.add(epc)
                        local_antennas.add(ant)
                    if first is None:
                        counts["empty_trials"] += 1
                    if folder not in first_by_folder:
                        first_by_folder[folder] = {
                            "sample_member": name, "logged_start_header": local_start,
                            "first_read_timestamp": first, "last_read_timestamp": last,
                            "reader_header": hardware,
                        }
                    antennas.update([",".join(sorted(local_antennas)) or "none"])
                    tags_seen.update([len(local_tags)])
        embedded = [n for n in members if "_mocap_" in n]
    mocap = [str(p.relative_to(root)) for p in Path(root).rglob("*.zip")
             if "_mocap_" in p.name and NAME.fullmatch(p.name)]
    for package in Path(root).rglob("*"):
        if package.is_file() and re.fullmatch(r"(?:\d+-)?mocap.*\.zip", package.name, re.I):
            with ZipFile(package) as z:
                mocap.extend(f"{package.name}/{name}" for name in z.namelist()
                             if NAME.fullmatch(Path(name).name) and "_mocap_" in name)
    pairs = pair_trials(names, embedded + mocap)
    candidate = [trial_name(name) for name in names if trial_name(name)["activity"].startswith("A")]
    return {"file": "nested RFID recordings; rfid.csv", "columns": COLS,
            "recordings": len(names), "folders": dict(folders),
            "activity_trials_by_code": dict(Counter(x["activity"] for x in candidate)),
            "activity_participants": len({x["participant"] for x in candidate}),
            "recordings_by_node_activity": dict(classes), "antenna_sets": dict(antennas),
            "distinct_tag_counts_per_trial": dict(tags_seen), "sample_clocks": first_by_folder,
            "mocap_trial_archives": len(embedded + mocap), "name_matched_C2_pairs": len(pairs),
            "time": "Raw ISO-8601 RFID timestamps with offsets; logger header and trial name are not alignment anchors",
            "labels_provenance": "Filename activity codes only; no independent spatial reference verified",
            "grouping": "Documented environment, participant, activity, repeat and start key",
            "hardware": "Impinj R420, multiple worn tags, C4 nodes are distinct configurations",
            "exclusions": "Wearable benchmark requires paired motion capture, tag/marker association, valid clocks and fixed geometry",
            **counts}
