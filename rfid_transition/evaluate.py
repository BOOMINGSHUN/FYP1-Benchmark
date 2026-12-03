"""Ground-truth intervals, direction-aware matching and held-out metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support


EVENT_FIELDS = ["segment", "session", "group", "lo", "hi", "source", "destination"]
MATCH_FIELDS = ["segment", "session", "group", "lo", "hi", "source", "destination",
                "confirmation_s", "status", "delay_lower_s", "delay_upper_s"]


def reference_intervals(meta, max_interval):
    intervals = []
    excluded = []
    previous = None
    for row in meta.itertuples(index=False):
        if row.zone < 0:
            continue
        if previous is not None and row.session == previous.session and row.zone != previous.zone:
            event = (row.segment, row.session, row.group, previous.time, row.time,
                     previous.zone, row.zone)
            if row.segment == previous.segment and row.time - previous.time <= max_interval:
                intervals.append(event)
            else:
                excluded.append(event)
        previous = row
    return pd.DataFrame(intervals, columns=EVENT_FIELDS), pd.DataFrame(excluded, columns=EVENT_FIELDS)


def time_exposure(meta):
    zone = meta.zone.to_numpy()
    segment = meta.segment.to_numpy()
    time = meta.time.to_numpy()
    duration = np.zeros(len(time))
    duration[1:] = (time[1:] - time[:-1]) * (segment[:-1] == segment[1:])
    same = (zone[1:] == zone[:-1]) & (zone[1:] >= 0) & (duration[1:] > 0)
    return duration, same


def match_events(meta, alerts, references, late_s):
    """Assign earliest feasible alert to each reference in chronological order.

    Within one segment and direction, reference windows have ordered start and
    end times. Earliest-first gives a maximum-cardinality assignment for those
    windows. Matching precedes false-switch attribution.
    """
    times = meta.time.to_numpy()
    segments = meta.segment.to_numpy()
    positions = np.flatnonzero(alerts >= 0)
    candidates = {}
    for i in positions:
        candidates.setdefault((segments[i], alerts[i]), []).append(i)
    used = set()
    rows = []
    for ref in references.sort_values(["segment", "lo", "hi"]).itertuples(index=False):
        bucket = candidates.get((ref.segment, ref.destination), ())
        available = next((i for i in bucket if i not in used
                          and ref.lo <= times[i] <= ref.hi + late_s), None)
        base = [getattr(ref, key) for key in EVENT_FIELDS]
        if available is None:
            rows.append(base + [np.nan, "missed", np.nan, np.nan])
        else:
            used.add(available)
            t = times[available]
            rows.append(base + [t, "matched", t - ref.hi, t - ref.lo])
    _, same = time_exposure(meta)
    for i in positions:
        if i not in used:
            row = meta.iloc[i]
            status = "observable_false" if i > 0 and same[i - 1] else "unresolved"
            rows.append([row.segment, row.session, row.group, np.nan, np.nan, 1 - alerts[i],
                         alerts[i], row.time, status, np.nan, np.nan])
    return pd.DataFrame(rows, columns=MATCH_FIELDS)


def event_selection(meta, alerts, refs, late_s):
    """Same matching rules as match_events, with counts for inner grid search."""
    t = meta.time.to_numpy()
    segments = meta.segment.to_numpy()
    ids = np.flatnonzero(alerts >= 0)
    used = np.zeros(len(ids), dtype=bool)
    delays = []
    for ref in refs.itertuples(index=False):
        candidates = np.flatnonzero(~used & (segments[ids] == ref.segment)
                                    & (alerts[ids] == ref.destination)
                                    & (t[ids] >= ref.lo) & (t[ids] <= ref.hi + late_s))
        if len(candidates):
            used[candidates[0]] = True
            delays.append(max(0.0, t[ids[candidates[0]]] - ref.hi))
    _, same = time_exposure(meta)
    fp = sum(bool(i > 0 and same[i - 1]) for i in ids[~used])
    return len(delays), fp, delays


def zone_metrics(y, prediction, probabilities, labels, weights=None):
    y = np.asarray(y)
    prediction = np.asarray(prediction)
    keep = np.isin(y, labels)
    y, prediction = y[keep], prediction[keep]
    covered = np.isin(prediction, labels)
    n = len(y)
    result = {"eligible_rows": n, "covered_rows": int(covered.sum())}
    if not n:
        return result
    precision, recall, _, _ = precision_recall_fscore_support(
        y, prediction, labels=labels, zero_division=0)
    result.update({
        "zone_error": float(np.mean(y != prediction)),
        "coverage": float(covered.mean()),
        "selective_error": float(np.mean(y[covered] != prediction[covered])) if covered.any() else None,
        "balanced_accuracy": float(recall[np.isin(labels, y)].mean()),
        "macro_f1": float(f1_score(y, prediction, labels=labels, average="macro", zero_division=0)),
    })
    matrix_labels = [*labels, -1]
    matrix = confusion_matrix(y, prediction, labels=matrix_labels)
    for i, label in enumerate(labels):
        result[f"precision_{label}"] = precision[i]
        result[f"recall_{label}"] = recall[i]
        for j, other in enumerate(matrix_labels):
            result[f"count_{label}_to_{other}"] = int(matrix[i, j])
    if weights is not None:
        weights = np.asarray(weights)[keep]
        result["eligible_duration_s"] = weights.sum()
        result["duration_weighted_error"] = (
            np.average(y != prediction, weights=weights) if weights.sum() else np.nan)
    if probabilities is not None:
        p = np.asarray(probabilities)[keep]
        valid = np.isfinite(p).all(axis=1)
        result["probability_rows"] = int(valid.sum())
        if valid.any():
            p = p[valid]
            yy = y[valid]
            outcome = yy[:, None] == np.asarray(labels)
            result["brier"] = np.mean((p[:, 1] - outcome[:, 1]) ** 2) if len(labels) == 2 else np.mean(
                np.sum((p - outcome) ** 2, axis=1))
            result["log_loss"] = log_loss(yy, p, labels=labels)
            confidence = p.max(axis=1)
            correct = np.asarray(labels)[p.argmax(axis=1)] == yy
            bins = np.minimum((confidence * 10).astype(int), 9)
            result["ece"] = sum(abs(confidence[bins == b].mean() - correct[bins == b].mean())
                                * (bins == b).mean() for b in np.unique(bins))
    return result


def event_metrics(matches, same_seconds):
    counts = matches.status.value_counts()
    tp, misses, false, unknown = (int(counts.get(key, 0)) for key in (
        "matched", "missed", "observable_false", "unresolved"))
    out = {"matched": tp, "missed": misses, "observable_false": false, "unresolved": unknown,
           "references": tp + misses, "emitted": tp + false + unknown,
           "interval_recall": tp / (tp + misses) if tp + misses else np.nan,
           "missed_rate": misses / (tp + misses) if tp + misses else np.nan,
           "same_known_exposure_s": same_seconds,
           "observable_false_per_hour": false * 3600 / same_seconds if same_seconds else np.nan}
    for key in ("delay_lower_s", "delay_upper_s"):
        s = matches.loc[matches.status == "matched", key]
        for q, value in (("p25", .25), ("median", .5), ("p75", .75), ("p90", .9)):
            out[f"{key}_{q}"] = s.quantile(value)
        out[f"{key}_mean"] = s.mean()
    out["before_first_new_label"] = int((matches.delay_lower_s < 0).sum())
    return out
