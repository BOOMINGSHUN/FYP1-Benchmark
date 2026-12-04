"""Causal passage forecasts scored against one final label per RFID recording."""
from itertools import product
import math

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

from .supporting import directed_metrics, recording_splits
from .temporal import Policy, cusum_step, replay


FEATURES = [f"a{antenna}_{feature}" for antenna in (0, 1)
            for feature in ("reads", "mean", "std", "peak", "trend")]
FEATURES += ["read_balance", "signal_difference", "both_antennas"]
HORIZONS = (2, 4, 6)
METHODS = ("snapshot", "fixed", "confidence", "cusum")


def passage_windows(reads):
    """One-second non-overlapping features, evaluated at the right-hand endpoint."""
    rows = []
    for recording, stream in reads.groupby("recording", sort=True):
        stream = stream.sort_values("time", kind="stable")
        for endpoint in range(1, max(HORIZONS) + 1):
            # A row at time zero belongs to the first window only.
            left = stream.time.ge(0) if endpoint == 1 else stream.time.gt(endpoint - 1)
            window = stream.loc[left & stream.time.le(endpoint)]
            row = {"recording": recording, "label": int(stream.code.iloc[0]), "second": endpoint,
                   "observed": bool(stream.time.iloc[-1] >= endpoint), "reads": len(window)}
            for antenna in (0, 1):
                strength = window.loc[window.antenna.eq(antenna), "signal"]
                values = {"reads": len(strength), "mean": strength.mean(), "std": strength.std(ddof=0),
                          "peak": strength.max(),
                          "trend": strength.iloc[-1] - strength.iloc[0] if len(strength) >= 2 else np.nan}
                row.update({f"a{antenna}_{key}": value for key, value in values.items()})
            total = row["reads"]
            row["read_balance"] = (row["a1_reads"] - row["a0_reads"]) / total if total else 0.0
            row["signal_difference"] = row["a1_mean"] - row["a0_mean"]
            row["both_antennas"] = int(row["a0_reads"] > 0 and row["a1_reads"] > 0)
            rows.append(row)
    return pd.DataFrame(rows)


def predict_windows(training, evaluation, seed, jobs, quick):
    """Fit sigmoid calibration on out-of-fold recordings in the training set."""
    usable = training.loc[training.observed & training.reads.gt(0)]
    cv = recording_splits(usable.label, usable.recording, 3, seed)
    forest = RandomForestClassifier(n_estimators=24 if quick else 64, min_samples_leaf=5,
                                    random_state=seed, n_jobs=jobs)
    model = CalibratedClassifierCV(forest, method="sigmoid", cv=cv, ensemble=False)
    model.fit(usable[FEATURES], usable.label)
    probabilities = evaluation.copy()
    fresh = evaluation.observed & evaluation.reads.gt(0)
    columns = [f"p{k}" for k in range(5)]
    probabilities[columns] = np.nan
    if fresh.any():
        probabilities.loc[fresh, columns] = model.predict_proba(evaluation.loc[fresh, FEATURES])
    prior = float(usable.label.lt(2).mean())
    return probabilities, prior


def forecast(stream, prior, method, threshold, confirmations):
    """Latch at most one direction; emit only when fresh reads support it."""
    q = stream.p0.to_numpy() + stream.p1.to_numpy()
    time = stream.second.to_numpy()
    fresh = np.isfinite(q)
    if method in {"fixed", "confidence"}:
        values = replay(time, np.zeros(len(time)), q, fresh.astype(float), prior, 1.0,
                        Policy(method, rate=.06, threshold=threshold, stale=2.5))[0]
    elif method == "cusum":
        values = np.zeros(len(time))
        cumulative, last = 0.0, None
        prior_logit = math.log(prior / (1 - prior))
        for i, second in enumerate(time):
            if not fresh[i]:
                continue
            dt = second - last if last is not None else 1.0
            if dt > 2.5:
                cumulative = 0.0
            prob = np.clip(q[i], 1e-5, 1 - 1e-5)
            llr = float(np.log(prob / (1 - prob)) - prior_logit)
            cumulative = cusum_step(cumulative, llr, 0, .20, dt)
            values[i], last = cumulative, second
    else:
        values = q

    decisions = []
    direction, announced_at, count, last = 3, np.nan, 0, None
    direction_evidence = np.zeros(2)
    for i, second in enumerate(time):
        if fresh[i] and direction == 3:
            dt = second - last if last is not None else 1.0
            direction_evidence *= math.exp(-.35 * dt) if dt <= 2.5 else 0.0
            direction_evidence += [stream.p0.iloc[i], stream.p1.iloc[i]]
            count = count + 1 if values[i] >= threshold else 0
            last = second
            if count >= confirmations:
                direction = int(np.argmax(direction_evidence))
                announced_at = second
        elif not fresh[i]:
            count = 0
        decisions.append((direction, announced_at, values[i]))
    return decisions


def score_windows(probabilities, prior, method, threshold, confirmations):
    rows = []
    for recording, stream in probabilities.groupby("recording", sort=False):
        stream = stream.sort_values("second")
        forecasts = forecast(stream, prior, method, threshold, confirmations)
        for row, (pred, first, score) in zip(stream.itertuples(), forecasts):
            if row.second in HORIZONS:
                rows.append({"recording": recording, "label": row.label, "horizon_s": row.second,
                             "covered": row.observed, "pred": pred, "first_call_s": first,
                             "fresh_at_horizon": bool(np.isfinite(row.p0)),
                             "cross_probability": row.p0 + row.p1, "score": score})
    return pd.DataFrame(rows)


def select_policies(validation):
    """Choose operating points at four seconds on held-out training recordings."""
    results = {}
    for method in METHODS:
        thresholds = (1.25, 2.5) if method == "cusum" else (.55, .75)
        candidates = []
        for threshold, confirmations in product(thresholds, (1, 2)):
            samples = pd.concat([score_windows(p, prior, method, threshold, confirmations)
                                 for p, prior in validation], ignore_index=True)
            tested = samples.loc[samples.covered & samples.horizon_s.eq(4)]
            metrics = directed_metrics(tested.label, tested.pred)
            f1 = metrics["directed_f1"]
            key = (f1 if np.isfinite(f1) else -1, -metrics["false_crossings"])
            candidates.append((key, threshold, confirmations))
        _, threshold, confirmations = max(candidates, key=lambda x: x[0])
        results[method] = (threshold, confirmations)
    return results


def passage_prefix_benchmark(windows, seed, jobs, quick=False):
    """Return held-out forecasts and whole-recording event scores by prefix horizon."""
    partitions = recording_splits(windows.label, windows.recording, 3 if quick else 5, seed)
    results, splits = [], []
    for fold, (train, test) in enumerate(partitions[:1] if quick else partitions, 1):
        training, testing = windows.iloc[train], windows.iloc[test]
        assert not set(training.recording) & set(testing.recording)
        validation = [predict_windows(training.iloc[a], training.iloc[b], seed, jobs, quick)
                      for a, b in recording_splits(training.label, training.recording, 3, seed)]
        policies = select_policies(validation)
        signals, prior = predict_windows(training, testing, seed, jobs, quick)
        for method, (threshold, confirmations) in policies.items():
            result = score_windows(signals, prior, method, threshold, confirmations)
            results.append(result.assign(fold=fold, method=method))
        splits.append({"fold": fold, "test_recordings": sorted(set(testing.recording)),
                       "train_recordings": sorted(set(training.recording)), "chosen": policies})
    predictions = pd.concat(results, ignore_index=True)
    summaries = []
    for (method, seconds), batch in predictions.groupby(["method", "horizon_s"]):
        observed = batch.loc[batch.covered]
        summaries.append({"dataset": "rfid_reading", "task": "causal_recording_prefix",
                          "method": method, "horizon_s": seconds, "eligible_rows": len(observed),
                          "total_recordings": len(batch), "coverage": len(observed) / len(batch),
                          "delay_status": "physical crossing time unavailable",
                          **directed_metrics(observed.label, observed.pred)})
    return pd.DataFrame(summaries), predictions, splits
