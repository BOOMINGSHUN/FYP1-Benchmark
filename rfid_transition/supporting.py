"""Independent warehouse passage and static shelf benchmarks."""
from itertools import product
import json

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from .caregroup import logistic
from .data import PASSAGE, load_gate, passage_features, static_features
from .evaluate import zone_metrics


def candidates(seed, jobs, quick, heuristic=False):
    models = {
        "logistic": {str(c): logistic(c) for c in (.15, 1.0)},
        "random_forest": {str(n): RandomForestClassifier(n_estimators=28 if quick else 80,
                          min_samples_leaf=n, random_state=seed, n_jobs=jobs) for n in (3, 10)},
        "gradient_boosting": {str(n): HistGradientBoostingClassifier(max_iter=36 if quick else 90,
                              max_leaf_nodes=n, random_state=seed) for n in (9, 23)},
    }
    if heuristic:
        models["read_order_tree"] = {
            str(n): DecisionTreeClassifier(max_depth=n, min_samples_leaf=8, random_state=seed)
            for n in (2, 4)}
    return models


def fit_grid(models, x, y, splits, classes, calibrate=False, quick=False):
    from sklearn.base import clone

    out = {}
    for name, options in models.items():
        scores = {}
        for param, estimator in list(options.items())[:1 if quick else len(options)]:
            base = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), estimator)
            scores[param] = np.mean([f1_score(y[valid], clone(base).fit(
                x[train], y[train]).predict(x[valid]), average="macro", labels=classes,
                zero_division=0) for train, valid in splits])
        best = max(scores, key=scores.get)
        base = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), options[best])
        if calibrate:
            estimator = CalibratedClassifierCV(base, method="sigmoid", cv=splits, ensemble=False)
        else:
            estimator = base
        out[name] = (estimator.fit(x, y), best, scores)
        if calibrate and name == "random_forest":
            uncalibrated = clone(base).fit(x, y)
            out["random_forest_uncalibrated"] = (uncalibrated, best, scores)
    return out


def recording_splits(labels, ids, n, seed):
    groups = pd.DataFrame({"recording": ids, "label": labels}).drop_duplicates()
    if groups.recording.duplicated().any():
        raise ValueError("Conflicting trial labels")
    return [(np.flatnonzero(np.isin(ids, groups.recording.iloc[a])),
             np.flatnonzero(np.isin(ids, groups.recording.iloc[b])))
            for a, b in StratifiedKFold(n, shuffle=True, random_state=seed).split(groups, groups.label)]


def directed_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    cross, call = y < 2, pred < 2
    directed_tp = int(((y == pred) & cross).sum())
    count = int(cross.sum())
    called = int(call.sum())
    out = {"true_crossings": count, "called_crossings": called, "directed_tp": directed_tp,
           "directed_precision": directed_tp / called if called else np.nan,
           "directed_recall": directed_tp / count if count else np.nan,
           "directed_f1": 2 * directed_tp / (called + count) if called + count else np.nan,
           "false_crossings": int((~cross & call).sum()), "noncrossings": int((~cross).sum()),
           "missed_crossings": int((cross & ~call).sum()),
           "wrong_direction": int((cross & call & (y != pred)).sum())}
    out["false_crossing_rate"] = out["false_crossings"] / out["noncrossings"] if out["noncrossings"] else np.nan
    out["missed_crossing_rate"] = out["missed_crossings"] / count if count else np.nan
    for code in (2, 3, 4):
        cls = y == code
        out[f"{PASSAGE[code]}_support"] = cls.sum()
        out[f"{PASSAGE[code]}_false_crossing_rate"] = call[cls].mean() if cls.any() else np.nan
    return out


def summarize(pred, columns, classes, gate=False):
    results = []
    for key, d in pred.groupby(columns):
        row = dict(zip(columns, key))
        p = d[[f"p_{i}" for i in classes]].to_numpy()
        row.update(zone_metrics(d.label, d.prediction, p, classes))
        row["accuracy"] = 1 - row["zone_error"]
        if gate:
            row.update(directed_metrics(d.label, d.prediction))
        row["delay_status"] = "not_applicable"
        results.append(row)
    return pd.DataFrame(results)


def run_passage(path, out, seed, quick, jobs):
    reads, _ = load_gate(path)
    return benchmark_passage(passage_features(reads), out, seed, quick, jobs)


def benchmark_passage(frame, out, seed, quick, jobs):
    """Tune and score grouped recording classifiers on prepared read statistics."""
    x = frame.drop(columns=["recording", "tag", "label"])
    h = x[["delta_first", "delta_last", "delta_peak_time", "delta_count", "a0_count", "a1_count",
           "a0_std", "a1_std"]].to_numpy()
    x = x.to_numpy()
    y = frame.label.to_numpy()
    rec = frame.recording.to_numpy()
    tag = frame.tag.to_numpy()
    classes = list(PASSAGE)
    n = 3 if quick else 5
    primary = recording_splits(y, rec, n, seed)
    epcs = np.array(sorted(np.unique(tag)))
    epc_folds = np.array_split(np.random.default_rng(seed).permutation(epcs), 3)
    predictions, logs = [], []
    protocols = [("recording", 0, None)] + (
        [("recording_and_epc", j, block) for j, block in enumerate(epc_folds, 1)] if not quick else [])
    for (protocol, epc_fold, held), (fold_no, (train, test)) in product(
            protocols, enumerate(primary[:1] if quick else primary, 1)):
        if held is not None:
            train = train[~np.isin(tag[train], held)]
            test = test[np.isin(tag[test], held)]
            assert not set(tag[train]) & set(tag[test])
        assert not set(rec[train]) & set(rec[test])
        if not len(test):
            continue
        splits = recording_splits(y[train], rec[train], 3, seed)
        fold = f"{fold_no}.{epc_fold}" if held is not None else str(fold_no)
        options = candidates(seed, jobs, quick, heuristic=True)
        if held is not None:
            options = {"random_forest": options["random_forest"]}
        simple = options.pop("read_order_tree", None)
        models = fit_grid(options, x[train], y[train], splits, classes, quick=quick)
        if simple is not None:
            models.update(fit_grid({"read_order_tree": simple}, h[train], y[train],
                                   splits, classes, quick=quick))
        # Store reproducible anonymous asset indices in derived evidence.
        serial = {epc: f"tag_{i:02}" for i, epc in enumerate(epcs, 1)}
        logs.append({"protocol": protocol, "fold": fold, "train": sorted(set(rec[train])),
                     "test": sorted(set(rec[test])), "train_tag_count": len(set(tag[train])),
                     "test_tag_count": len(set(tag[test])),
                     "held_tag_keys": [] if held is None else [serial[e] for e in held],
                     "class_support": pd.Series(y[test]).value_counts().sort_index().to_dict(),
                     "inner_scores": {name: result[2] for name, result in models.items()}})
        for method, (model, param, _) in models.items():
            values = h[test] if method == "read_order_tree" else x[test]
            p = model.predict_proba(values)
            result = pd.DataFrame(p, columns=[f"p_{i}" for i in classes])
            result = result.assign(protocol=protocol, fold=fold, method=method, param=param,
                                   recording=rec[test], tag=[serial[e] for e in tag[test]],
                                   label=y[test], prediction=np.asarray(classes)[p.argmax(1)])
            predictions.append(result)
    prediction = pd.concat(predictions, ignore_index=True)
    probability_cols = [f"p_{i}" for i in classes]
    recordings = prediction.loc[prediction.protocol == "recording"].groupby(
        ["recording", "fold", "method", "protocol", "label"], as_index=False)[probability_cols].mean()
    recordings["prediction"] = np.asarray(classes)[recordings[probability_cols].to_numpy().argmax(1)]
    prediction["sample_unit"] = "recording_tag"
    recordings["sample_unit"] = "recording"
    all_units = pd.concat([prediction, recordings], ignore_index=True)
    group_keys = ["protocol", "sample_unit", "method"]
    summary = summarize(all_units, group_keys, classes, gate=True)
    folds = summarize(all_units, [*group_keys, "fold"], classes, gate=True)
    summary.insert(0, "dataset", "rfid_reading")
    folds.insert(0, "dataset", "rfid_reading")
    for table in (summary, folds):
        table.insert(1, "task", "offline_passage")
    summary.to_csv(out / "metrics/rfid_reading_pooled.csv", index=False)
    folds.to_csv(out / "metrics/rfid_reading_folds.csv", index=False)
    all_units.to_csv(out / "predictions/rfid_reading_held_out.csv.gz", index=False)
    (out / "logs/rfid_reading_splits.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    return summary


def run_static(path, out, params, seed, quick, jobs):
    frame = pd.read_csv(path)
    x, y = static_features(frame, params["x_boundary"])
    return benchmark_static(frame, x, y, out, seed, quick, jobs)


def benchmark_static(frame, x, y, out, seed, quick, jobs):
    """Fit the static classifiers over held-out tags and shelf rows."""
    tag = frame.TagID.to_numpy()
    shelves = frame.true_y.to_numpy()
    unique_shelves = np.unique(shelves)
    tag_splits = list(GroupKFold(4).split(x, y, tag))
    shelf_splits = [(np.flatnonzero(~np.isin(shelves, held)), np.flatnonzero(np.isin(shelves, held)))
                    for held in np.array_split(unique_shelves, 4)]
    predictions, logs = [], []
    for protocol, outer in (("grouped_tag", tag_splits), ("grouped_shelf_rows", shelf_splits)):
        for fold, (train, test) in enumerate(outer[:1] if quick else outer, 1):
            assert not set(tag[train]) & set(tag[test])
            group = tag if protocol == "grouped_tag" else shelves
            assert not set(group[train]) & set(group[test])
            inner = list(GroupKFold(3).split(x[train], y[train], group[train]))
            models = fit_grid(candidates(seed, jobs, quick), x[train], y[train],
                              inner, [0, 1], calibrate=True, quick=quick)
            logs.append({"protocol": protocol, "fold": fold,
                         "train_groups": sorted(set(map(float, group[train]))),
                         "test_groups": sorted(set(map(float, group[test]))),
                         "inner_scores": {name: result[2] for name, result in models.items()}})
            for method, (model, param, _) in models.items():
                # Randomly thin individual antenna measurements from each scan.
                rng = np.random.default_rng(np.random.SeedSequence([seed, fold]))
                noise = x[test].copy()
                absent = rng.random((len(test), 4)) < .20
                noise[:, :4][absent] = -100.0
                noise[:, 4:8][absent] = 0
                noise[:, 8:][absent] = 0
                for scenario, features in (("original", x[test]), ("dropout_0.2", noise)):
                    p = model.predict_proba(features)
                    predictions.append(pd.DataFrame({
                        "protocol": protocol, "fold": fold, "method": method, "param": param,
                        "scenario": scenario, "tag": tag[test], "scan_index": frame.read.iloc[test],
                        "label": y[test], "prediction": p.argmax(1), "p_0": p[:, 0], "p_1": p[:, 1]}))
    pred = pd.concat(predictions, ignore_index=True)
    group_keys = ["protocol", "method", "scenario"]
    summary = summarize(pred, group_keys, [0, 1])
    folds = summarize(pred, [*group_keys, "fold"], [0, 1])
    summary.insert(0, "dataset", "autoparts")
    folds.insert(0, "dataset", "autoparts")
    for table in (summary, folds):
        table.insert(1, "task", "static_zone")
    summary.to_csv(out / "metrics/autoparts_pooled.csv", index=False)
    folds.to_csv(out / "metrics/autoparts_folds.csv", index=False)
    pred.to_csv(out / "predictions/autoparts_held_out.csv.gz", index=False)
    (out / "logs/autoparts_splits.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    return summary
