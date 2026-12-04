"""Documented RF-Behavior trial identity and independent reference utilities."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
import csv
from dataclasses import dataclass
import io
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from .data import open_collection, sha256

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
    with open_collection(path) as outer:
        members = [n for n in outer.namelist() if NAME.fullmatch(Path(n).name)
                   and trial_name(n)["modality"] == "rfid"]
        for name in members:
            fields = trial_name(name)
            names.append(name)
            folder = name.split("/")[0] if "/" in name else path.name
            folders[folder] += 1
            classes[f"{fields['node']}:{fields['activity']}"] += 1
            item = outer.getinfo(name)
            if item.file_size > 32 * 1024 * 1024:
                raise ValueError(f"Unexpected wearable member size: {name}")
            with ZipFile(io.BytesIO(outer.read(name))) as nested:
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
        motion = audit_mocap(root, outer, names)
    pairs = motion["name_matched_C2_pairs"]
    candidate = [trial_name(name) for name in names if trial_name(name)["activity"].startswith("A")]
    return {"file": "nested RFID recordings; rfid.csv", "columns": COLS,
            "recordings": len(names), "folders": dict(folders),
            "activity_trials_by_code": dict(Counter(x["activity"] for x in candidate)),
            "activity_participants": len({x["participant"] for x in candidate}),
            "recordings_by_node_activity": dict(classes), "antenna_sets": dict(antennas),
            "distinct_tag_counts_per_trial": dict(tags_seen), "sample_clocks": first_by_folder,
            **motion,
            "time": "Raw ISO-8601 RFID timestamps with offsets; logger header and trial name are not alignment anchors",
            "labels_provenance": "Filename activity codes only; no independent spatial reference verified",
            "grouping": "Documented environment, participant, activity, repeat and start key",
            "hardware": "Impinj R420, multiple worn tags, C4 nodes are distinct configurations",
            "exclusions": "Wearable benchmark requires paired motion capture, tag/marker association, valid clocks and fixed geometry",
            **counts}


def mocap_summary(stream):
    """Read Motive metadata and Hips position columns without choosing a zone."""
    rows = csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
    metadata = next(rows)
    settings = dict(zip(metadata[::2], metadata[1::2]))
    _, _, names, _, channels, axes = [next(rows) for _ in range(6)]
    xyz = [i for i in range(3, min(len(names), len(channels), len(axes)))
           if names[i] == "Hips" and channels[i] == "Position"]
    if [axes[i] for i in xyz] != ["X", "Y", "Z"] or axes[1] != "Time (Seconds)":
        raise ValueError("Motive Hips position or relative time schema missing")
    times, coordinates = [], []
    for row in rows:
        if len(row) < 2 or not row[1]:
            continue
        times.append(float(row[1]))
        if len(row) > xyz[-1] and all(row[i] for i in xyz):
            coordinates.append([float(row[i]) for i in xyz])
    if not times or not coordinates:
        raise ValueError("Empty marker or timeline")
    return {"frames": len(times), "position_frames": len(coordinates),
            "units": settings.get("Length Units"), "coordinate_space": settings.get("Coordinate Space"),
            "capture_start": settings.get("Capture Start Time"), "duration_s": times[-1] - times[0],
            "time_monotonic": bool(np.all(np.diff(times) > 0)),
            "median_dt_s": float(np.median(np.diff(times))) if len(times) > 1 else None,
            "hip_span": np.ptp(coordinates, axis=0).tolist()}


def audit_mocap(root, rfid_archive, rfid_names):
    """Inventory both source archives and assess a deterministic paired sample."""
    input_records, sources, ambiguous = [], {}, set()
    samples = []
    with ExitStack() as stack:
        def add(name, source, member, fingerprint):
            key = Path(name).name
            if key in sources:
                if sources[key][-1] != fingerprint:
                    ambiguous.add(key)
                return
            sources[key] = (source, member, fingerprint)

        def inspect(collection, collection_name):
            member_names = [n for n in collection.namelist()
                            if NAME.fullmatch(Path(n).name) and trial_name(n)["modality"] == "mocap"]
            for n in member_names:
                info = collection.getinfo(n)
                add(n, collection, n, (getattr(info, "CRC", None), info.file_size))
            return len(member_names)

        inspect(rfid_archive, "RF-Behavior")
        for path in sorted(Path(root).rglob("*.zip")):
            if re.fullmatch(r"(?:\d+-)?mocap.*\.zip", path.name, re.I):
                row = {"input": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size,
                       "sha256": sha256(path)}
                try:
                    collection = stack.enter_context(ZipFile(path))
                    row.update(status="available", nested_recordings=inspect(collection, path.name))
                except (BadZipFile, OSError) as exc:
                    row.update(status="blocked", reason=f"{type(exc).__name__}: {exc}")
                input_records.append(row)
            elif NAME.fullmatch(path.name) and trial_name(path.name)["modality"] == "mocap":
                try:
                    with ZipFile(path) as entry:
                        info = entry.getinfo("mocap.csv")
                    add(path.name, path, None, (info.CRC, path.stat().st_size))
                except (BadZipFile, KeyError):
                    ambiguous.add(path.name)
        for name in ambiguous:
            sources.pop(name, None)
        pairs = pair_trials(rfid_names, sources)
        by_activity = defaultdict(list)
        for key, rfid, mocap in pairs:
            by_activity[key[2]].append((rfid, mocap))
        for activity, values in sorted(by_activity.items()):
            for idx in sorted({0, len(values) // 2, len(values) - 1}):
                rfid, mocap = values[idx]
                collection, member, _ = sources[mocap]
                result = {"activity": activity}
                try:
                    with ZipFile(io.BytesIO(collection.read(member)) if member else collection) as inner:
                        with inner.open("mocap.csv") as stream:
                            result.update(mocap_summary(stream))
                    with ZipFile(io.BytesIO(rfid_archive.read(rfid))) as inner:
                        with io.TextIOWrapper(inner.open("rfid.csv"), encoding="utf-8-sig") as stream:
                            next(stream); next(stream); next(stream)
                            times = [datetime.fromisoformat(row[0]) for row in csv.reader(stream)
                                     if len(row) == len(COLS)]
                    if times:
                        start = datetime.strptime(result["capture_start"], "%Y-%m-%d %I.%M.%S.%f %p")
                        result["rfid_first_minus_mocap_header_s"] = (
                            times[0].replace(tzinfo=None) - start).total_seconds()
                        result["rfid_duration_s"] = (times[-1] - times[0]).total_seconds()
                        result["rfid_time_monotonic"] = all(b >= a for a, b in zip(times, times[1:]))
                except (OSError, BadZipFile, KeyError, ValueError, StopIteration, TypeError) as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
                samples.append(result)
    return {"mocap_inputs": input_records, "mocap_trial_archives": len(sources),
            "ambiguous_mocap_trials": len(ambiguous), "name_matched_C2_pairs": len(pairs),
            "pairs_by_activity": {key: len(values) for key, values in by_activity.items()},
            "paired_clock_marker_sample": samples}
