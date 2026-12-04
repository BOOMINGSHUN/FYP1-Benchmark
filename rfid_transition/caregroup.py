"""Nested participant evaluation of causal room inference and directed alerts."""
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
import time

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Caregroup, floor_features, load_caregroup
from .evaluate import (event_metrics, event_selection, match_events, reference_intervals,
                       time_exposure, zone_metrics)
from .temporal import Policy, estimated_rate, replay


def forest(seed, trees, jobs):
    return RandomForestClassifier(n_estimators=trees, min_samples_leaf=8,
                                  random_state=seed, n_jobs=jobs)


def logistic(c=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=700))


def logits(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p)).reshape(-1, 1)


@dataclass
class Fold:
    meta: pd.DataFrame
    refs: pd.DataFrame
    p: np.ndarray
    quality: np.ndarray
    prior: float
    scale: float

    def apply(self, policy):
        return replay(self.meta.time.to_numpy(), self.meta.segment.to_numpy(), self.p,
                      self.quality, self.prior, self.scale, policy)


def prior_scale(meta, quality, train):
    observed = train & (quality > 0)
    prior = float(meta.loc[observed & (meta.zone >= 0), "zone"].mean())
    return prior, float(np.quantile(quality[observed], 0.25))


def pick_policy(inner, kind, params, quick, candidates=None):
    if candidates is None:
        rates = params["filter_flip_rates_hz"]
        thresholds = params["filter_thresholds"]
        confirms = params["confirm_counts"]
        candidates = [Policy(kind, rate, threshold, count, params["stale_s"])
                      for rate, threshold, count in product(rates, thresholds, confirms)]
    if quick:
        candidates = candidates[:2]
    totals = sum(len(f.refs) for f in inner)
    exposure_h = sum(d[1:][same].sum() for d, same in
                     (time_exposure(fold.meta) for fold in inner)) / 3600
    scores = []
    for policy in candidates:
        matched, false, late = 0, 0, []
        for fold in inner:
            alerts = fold.apply(policy)[3]
            a, b, d = event_selection(fold.meta, alerts, fold.refs, params["primary_late_s"])
            matched += a
            false += b
            late.extend(d)
        recall = matched / totals if totals else 0.0
        meets = recall >= params["recall_target"] and totals > 0
        key = (not meets, 0 if meets else -recall, false, np.mean(late) if late else np.inf, -recall)
        scores.append((key, policy, matched, false, recall, exposure_h))
    winner = min(scores, key=lambda x: x[0])[1]
    diagnostics = [{"policy": asdict(p), "train_validation_references": totals,
                    "train_validation_matched": m, "train_validation_false": f,
                    "train_validation_recall": r, "chosen": p == winner,
                    "train_validation_false_per_hour": f / h if h else None,
                    "train_validation_positive_late_s": float(key[3]) if np.isfinite(key[3]) else None}
                   for key, p, m, f, r, h in scores]
    return winner, diagnostics


def operating_points(diagnostics, params):
    """Select additional comparable constraints from the same inner grid."""
    def delay(row):
        v = row["train_validation_positive_late_s"]
        return v if v is not None else np.inf

    chosen = {}
    for target in params["operating_recall_targets"]:
        def key(row):
            recall = row["train_validation_recall"]
            return (recall < target, -recall if recall < target else 0,
                    row["train_validation_false"], delay(row), -recall)
        chosen[f"r{round(target * 100)}"] = min(diagnostics, key=key)
    for budget in params["operating_false_per_hour"]:
        def key(row):
            rate = row["train_validation_false_per_hour"]
            rate = rate if rate is not None else np.inf
            return (rate > budget, rate if rate > budget else 0,
                    -row["train_validation_recall"], delay(row), rate)
        chosen[f"f{budget:g}"] = min(diagnostics, key=key)
    return chosen


def perturb(raw, kind, magnitude, rng):
    copy = raw.copy()
    seen = copy != 0
    if kind == "dropout":
        copy[rng.random(raw.shape) < magnitude] = 0
    elif kind == "burst":
        # Non-overlapping scan-index blocks, with random block inclusion.
        for start in np.flatnonzero(rng.random((len(raw) + 4) // 5) < magnitude) * 5:
            copy[start:start + 5] = 0
    elif kind == "noise":
        copy[seen] = np.minimum(-1.0, copy[seen] + rng.normal(0, magnitude, seen.sum()))
    else:
        raise ValueError(f"Unknown perturbation: {kind}")
    return copy


def session_bootstrap(rows, seed):
    """Resample participants as clusters using paired method-specific group totals."""
    rng = np.random.default_rng(seed)
    records = []
    for (scenario, method), d in rows.groupby(["scenario", "method"]):
        if len(d) < 2:
            continue
        d = d.sort_values("fold")
        idx = rng.integers(0, len(d), size=(2000, len(d)))
        for measure, numerator, denominator, factor in [
            ("zone_error", d.zone_error * d.eligible_rows, d.eligible_rows, 1),
            ("interval_recall", d.matched, d.references, 1),
            ("observable_false_per_hour", d.observable_false, d.same_known_exposure_s, 3600),
        ]:
            n, de = np.asarray(numerator)[idx].sum(1), np.asarray(denominator)[idx].sum(1)
            values = (factor * n[de > 0] / de[de > 0])
            if len(values):
                lo, hi = np.quantile(values, [.025, .975])
                records.append({"scenario": scenario, "method": method, "metric": measure,
                                "lo95": lo, "hi95": hi, "participants": len(d)})
    return pd.DataFrame(records)


@dataclass
class CaregroupFeatures:
    dataset: Caregroup
    refs: pd.DataFrame
    excluded: pd.DataFrame
    snapshot: np.ndarray
    window: np.ndarray
    aggregate: np.ndarray
    quality: np.ndarray
    strength: np.ndarray


@dataclass
class TrainedFold:
    group: str
    training_groups: list[str]
    holdout: np.ndarray
    meta: pd.DataFrame
    refs: pd.DataFrame
    prior: float
    scale: float
    model: RandomForestClassifier
    lr: object
    rf_window: RandomForestClassifier
    rf_rssi_only: RandomForestClassifier
    lda: LinearDiscriminantAnalysis
    calibrator: LogisticRegression
    policies: dict[str, Policy]
    diagnostics: dict


def prepare_caregroup(dataset, params):
    refs, excluded = reference_intervals(dataset.meta, params["max_reference_interval_s"])
    return CaregroupFeatures(dataset, refs, excluded, *floor_features(
        dataset.rssi, dataset.tag_rooms, dataset.meta.segment, params["window_snapshots"]))


def fit_caregroup_folds(features, params, seed, quick=False, jobs=2):
    """Fit each outer fold using only its training participants."""
    meta, refs = features.dataset.meta, features.refs
    snapshot, window, aggregate, quality = (
        features.snapshot, features.window, features.aggregate, features.quality)
    rows, labels = meta.group.to_numpy(), meta.zone.to_numpy()
    groups = sorted(meta.group.unique())
    if len(groups) < 4:
        raise ValueError("Nested participant calibration needs at least four independent participants")
    eligibility = (labels >= 0) & (quality > 0)
    by_group = {g: rows == g for g in groups}
    inner_cache = {}

    def inner_predictions(excluded_groups):
        key = tuple(sorted(excluded_groups))
        if key not in inner_cache:
            train = ~np.isin(rows, key)
            fit = train & eligibility
            if set(labels[fit]) != {0, 1}:
                raise ValueError(f"Insufficient two-class training data outside {key}")
            model = forest(seed, 12 if quick else 48, jobs).fit(snapshot[fit], labels[fit])
            indices = np.flatnonzero(~train)
            values = np.full(len(rows), np.nan)
            values[indices] = model.predict_proba(snapshot[indices])[:, 1]
            inner_cache[key] = values
        return inner_cache[key]

    for group in groups[:1] if quick else groups:
        holdout = by_group[group]
        train = ~holdout
        fit = train & eligibility
        training_groups = [g for g in groups if g != group]
        test_meta = meta.loc[holdout].reset_index(drop=True)
        test_refs = refs.loc[refs.group == group]
        prior, scale = prior_scale(meta, quality, train)
        model = forest(seed, 16 if quick else 100, jobs).fit(snapshot[fit], labels[fit])
        lr = logistic().fit(snapshot[fit], labels[fit])
        rssi_only = forest(seed, 16 if quick else 100, jobs).fit(
            features.dataset.rssi[fit], labels[fit])
        rf_window = forest(seed, 16 if quick else 100, jobs).fit(window[fit], labels[fit])
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
            aggregate[fit], labels[fit])
        cv_raw = np.full(len(rows), np.nan)
        inner, inner_hmm, nested_rows = [], [], []
        for idx, val in enumerate(training_groups):
            validation = by_group[val]
            calibration = training_groups[(idx + 1) % len(training_groups)]
            isolated = inner_predictions([group, val, calibration])
            cal_mask = by_group[calibration] & eligibility
            if np.unique(labels[cal_mask]).size == 2:
                cal = LogisticRegression().fit(logits(isolated[cal_mask]), labels[cal_mask])
                calibrated = cal.predict_proba(logits(isolated[validation]))[:, 1]
            else:
                calibrated = isolated[validation]
            cv_raw[validation] = inner_predictions([group, val])[validation]
            val_meta = meta.loc[validation].reset_index(drop=True)
            iprior, iscale = prior_scale(meta, quality, ~np.isin(rows, [group, val, calibration]))
            val_refs = refs.loc[refs.group == val]
            hmm_train = ~(holdout | validation)
            hmm_fit = hmm_train & eligibility
            hmm_prior, hmm_scale = prior_scale(meta, quality, hmm_train)
            inner_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
                aggregate[hmm_fit], labels[hmm_fit])
            inner_hmm.append(Fold(val_meta, val_refs, inner_lda.predict_proba(aggregate[validation])[:, 1],
                                  quality[validation], hmm_prior, hmm_scale))
            inner.append(Fold(val_meta, val_refs, calibrated, quality[validation], iprior, iscale))
            nested_rows.append({"validation": val, "sigmoid_group": calibration,
                                "sigmoid_fallback": np.unique(labels[cal_mask]).size != 2,
                                "model_train": [g for g in training_groups if g not in {val, calibration}]})
        calibrator = LogisticRegression().fit(logits(cv_raw[fit]), labels[fit])
        kinds = ("fixed", "adaptive", "persistence", "cusum", "confidence")
        tuned = {kind: pick_policy(inner, kind, params, quick) for kind in kinds}
        fixed, adaptive = tuned["fixed"][0], tuned["adaptive"][0]
        flip_rate = estimated_rate(meta.loc[train], refs.loc[refs.group != group])
        hmm, hmm_grid = pick_policy(inner_hmm, "hmm", params, quick)
        majority, majority_grid = pick_policy(
            inner, "majority", params, quick,
            [Policy("majority", threshold=.51, confirms=n, stale=params["stale_s"]) for n in (3, 5, 9)])
        method_policies = {
            "strongest": Policy("plain", threshold=.51),
            "strongest_fixed3": Policy("plain", threshold=.51, confirms=3),
            "logistic": Policy("plain", threshold=.500001),
            "rf_raw": Policy("plain", threshold=.500001),
            "rf_rssi_only": Policy("plain", threshold=.500001),
            "rf_calibrated": Policy("plain", threshold=.500001),
            "rf_window3": Policy("plain", threshold=.500001),
            "rf_majority": majority,
            "hmm_continuous": hmm,
            "hmm_interval_rate": replace(hmm, rate=flip_rate),
            "rf_fixed": fixed,
            "rf_adaptive": adaptive,
            "rf_persistence": tuned["persistence"][0],
            "rf_cusum": tuned["cusum"][0],
            "rf_confidence_tuned": tuned["confidence"][0],
            "rf_simple_confirmation": Policy("plain", threshold=.55, confirms=2),
            "fixed_uncalibrated": fixed,
            "confidence_only": replace(fixed, kind="confidence"),
            "reliability_only": replace(fixed, kind="reliability"),
            "recency_only": replace(fixed, kind="recency"),
            "joint_weight_matched_policy": replace(fixed, kind="adaptive"),
            "rf_adaptive_without_fast": replace(adaptive, fast=False),
            "rf_adaptive_with_fast": replace(adaptive, fast=True),
        }
        points = {}
        if not quick:
            for kind in kinds:
                for target, row in operating_points(tuned[kind][1], params).items():
                    name = f"op_{kind}_{target}"
                    points[name] = row
                    method_policies[name] = Policy(**row["policy"])
        yield TrainedFold(
            group, training_groups, holdout, test_meta, test_refs, prior, scale,
            model, lr, rf_window, rssi_only, lda, calibrator, method_policies,
            {"fold": group, "prior_b": prior, "quality_scale": scale,
             "inner_groups": nested_rows, **{f"{k}_search": value[1] for k, value in tuned.items()},
             "hmm_search": hmm_grid, "majority_search": majority_grid,
             "hmm_rate_hz": hmm.rate, "training_interval_rate_hz": flip_rate,
             "operating_points": points},
        )


def score_caregroup_folds(features, trained_folds, out, params, seed, quick=False):
    """Replay fixed held-out folds, apply perturbations and persist matched events."""
    start = time.perf_counter()
    dataset = features.dataset
    raw, refs, excluded = dataset.rssi, features.refs, features.excluded
    snapshot, window, aggregate, quality, strength = (
        features.snapshot, features.window, features.aggregate, features.quality, features.strength)
    metadata, predictions, events, fold_metrics, sensitivity = [], [], [], [], []
    oof, split_rows, curve, operating = [], [], [], []
    scenarios = [("original", None, 0)]
    if not quick:
        scenarios.extend((f"dropout_{p:g}", "dropout", p) for p in params["robustness_drop"])
        scenarios.extend((f"noise_{p:g}_db", "noise", p) for p in params["robustness_db"])
        scenarios.append(("burst_5_snapshots", "burst", .15))

    for fold_no, fitted in enumerate(trained_folds, start=1):
        group, holdout, test_meta, test_refs = fitted.group, fitted.holdout, fitted.meta, fitted.refs
        prior, scale = fitted.prior, fitted.scale
        model, lr, rf_window, lda = fitted.model, fitted.lr, fitted.rf_window, fitted.lda
        calibrator, method_policies = fitted.calibrator, fitted.policies
        split_rows.append({"fold": group, "test": group, "train": "|".join(fitted.training_groups)})
        metadata.append(fitted.diagnostics)
        for kind in ("fixed", "adaptive", "confidence", "persistence", "cusum", "hmm"):
            curve.extend({"fold": group, "method": kind, **row["policy"],
                          **{k: v for k, v in row.items() if k != "policy"}}
                         for row in fitted.diagnostics[f"{kind}_search"])
        for sc_idx, (scenario, kind, level) in enumerate(scenarios):
            test_snap, test_win, test_aux = snapshot[holdout], window[holdout], aggregate[holdout]
            test_q, test_str = quality[holdout], strength[holdout]
            if kind:
                rng = np.random.default_rng(np.random.SeedSequence([seed, fold_no, sc_idx]))
                perturbed = perturb(raw[holdout], kind, level, rng)
                test_snap, test_win, test_aux, test_q, test_str = floor_features(
                    perturbed, dataset.tag_rooms, test_meta.segment, params["window_snapshots"])
            rf = model.predict_proba(test_snap)[:, 1]
            cal = calibrator.predict_proba(logits(rf))[:, 1]
            sources = {
                "strongest": np.where(test_str >= 0, test_str, np.nan),
                "logistic": lr.predict_proba(test_snap)[:, 1],
                "raw": rf, "cal": cal, "window": rf_window.predict_proba(test_win)[:, 1],
                "hmm": lda.predict_proba(test_aux)[:, 1],
            }
            if scenario == "original":
                fresh = test_q > 0
                weights = np.minimum(test_q[fresh] / max(scale, 1e-6), 1)
                fresh_meta = test_meta.loc[fresh]
                gaps = fresh_meta.groupby("segment").time.diff().dropna().to_numpy()
                recency = gaps[(gaps >= 0) & (gaps <= params["stale_s"])]
                metadata[-1]["weight_diagnostics"] = {
                    "recency_weight_below_one": float(np.mean(recency > 1.1)) if len(recency) else None,
                    "fresh_count": int(fresh.sum()),
                    "reliability_saturation": float(np.mean(weights == 1)) if len(weights) else None,
                    "confidence_median": float(np.median(np.abs(2 * cal[fresh] - 1))) if fresh.any() else None,
                }
            if scenario == "original":
                sources["rssi_only"] = fitted.rf_rssi_only.predict_proba(raw[holdout])[:, 1]
            for method, policy in method_policies.items():
                if kind and method not in {"strongest", "logistic", "rf_raw", "rf_majority",
                                           "rf_fixed", "rf_adaptive", "rf_persistence", "rf_cusum"}:
                    continue
                source = ("strongest" if method.startswith("strongest") else
                          {"logistic": "logistic", "hmm_continuous": "hmm", "hmm_interval_rate": "hmm",
                           "rf_window3": "window",
                           "rf_raw": "raw", "rf_rssi_only": "rssi_only",
                           "fixed_uncalibrated": "raw"}.get(method, "cal"))
                q = sources[source]
                p, estimate, confirm, alerts, recover, age = Fold(
                    test_meta, test_refs, q, test_q, prior, scale).apply(policy)
                d, same = time_exposure(test_meta)
                result = match_events(test_meta, alerts, test_refs, params["primary_late_s"])
                base = {"dataset": "caregroup", "task": "room_intervals", "fold": group,
                        "method": method, "scenario": scenario}
                prob = np.where(((test_q > 0) & (confirm >= 0) & np.isfinite(q) & (policy.kind != "cusum"))[:, None],
                                np.c_[1 - p, p], np.nan)
                if method.startswith("op_"):
                    operating.append({**base, **event_metrics(result, float(d[1:][same].sum())),
                                      "constraint": method.rsplit("_", 1)[-1],
                                      **{f"inner_{k}": v for k, v in fitted.diagnostics["operating_points"][method].items()
                                         if k != "policy"}})
                    continue
                stats = zone_metrics(test_meta.zone, confirm, prob, [0, 1], d)
                ev = event_metrics(result, float(d[1:][same].sum()))
                fold_metrics.append({**base, **stats, **ev, "ambiguous_reacquisitions": int(recover.sum())})
                predictions.append(test_meta.assign(**base, belief_b=p, input_probability_b=q,
                    estimated_zone=estimate, confirmed_zone=confirm, alert_destination=alerts,
                    recovery=recover, evidence_age_s=age, coverage_signal=test_q,
                    probability_b=prob[:, 1], duration_s=d,
                    same_known_s=np.r_[0, d[1:] * same],
                    strongest_b_minus_a_db=test_aux[:, -1]))
                events.append(result.assign(**base))
                if scenario == "original" and not method.startswith("op_"):
                    for tolerance in params["sensitivity_late_s"]:
                        if tolerance != params["primary_late_s"]:
                            alt = match_events(test_meta, alerts, test_refs, tolerance)
                            ev = event_metrics(alt, float(d[1:][same].sum()))
                        sensitivity.append({**base, "late_s": tolerance, **event_metrics(
                            result, float(d[1:][same].sum()))} if tolerance == params["primary_late_s"]
                            else {**base, "late_s": tolerance, **ev})
            if scenario == "original":
                oof.append(test_meta.assign(rf_raw_b=rf, rf_calibrated_b=cal, quality=test_q))
        print(f"Caregroup fold {group} done ({time.perf_counter() - start:.1f} s elapsed)", flush=True)

    pred = pd.concat(predictions, ignore_index=True)
    matches = pd.concat([frame for frame in events if len(frame)], ignore_index=True)
    folds = pd.DataFrame(fold_metrics)
    pooled = []
    for (scenario, method), d in pred.groupby(["scenario", "method"]):
        m = matches.loc[(matches.scenario == scenario) & (matches.method == method)]
        p = d.probability_b.to_numpy()
        pooled.append({"dataset": "caregroup", "task": "room_intervals", "fold": "pooled",
                       "method": method, "scenario": scenario,
                       **zone_metrics(d.zone, d.confirmed_zone, np.c_[1 - p, p], [0, 1], d.duration_s),
                       **event_metrics(m, d.same_known_s.sum()),
                       "ambiguous_reacquisitions": int(d.recovery.sum())})
    summary = pd.DataFrame(pooled)
    summary.to_csv(out / "metrics/caregroup_pooled.csv", index=False)
    folds.to_csv(out / "metrics/caregroup_folds.csv", index=False)
    if operating:
        pd.DataFrame(operating).to_csv(out / "metrics/caregroup_operating_points.csv", index=False)
    session_bootstrap(folds, seed).to_csv(out / "metrics/caregroup_cluster_ci.csv", index=False)
    pd.DataFrame(curve).to_csv(out / "metrics/caregroup_inner_operating_points.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "metrics/caregroup_tolerance.csv", index=False)
    pd.DataFrame(split_rows).to_csv(out / "logs/caregroup_splits.csv", index=False)
    (out / "logs/caregroup_selection.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    original = pred.loc[pred.scenario == "original"]
    original.to_csv(out / "predictions/caregroup_held_out.csv.gz", index=False, compression="gzip")
    pred.drop(columns=["location", "strongest_b_minus_a_db"]).loc[pred.scenario != "original"].to_csv(
        out / "predictions/caregroup_robustness_held_out.csv.gz", index=False, compression="gzip")
    matches.to_csv(out / "predictions/caregroup_event_matches.csv.gz", index=False, compression="gzip")
    pd.concat(oof).to_csv(out / "predictions/caregroup_observation_probabilities.csv.gz", index=False)
    refs.assign(width_s=refs.hi - refs.lo).to_csv(out / "audit/caregroup_intervals.csv", index=False)
    excluded.to_csv(out / "audit/caregroup_excluded_intervals.csv", index=False)
    return summary, original, matches, refs


def run_caregroup(path, out, params, seed, quick=False, jobs=2):
    """Compatibility entry point for the command-line benchmark."""
    dataset = load_caregroup(path, params["max_snapshot_gap_s"])
    features = prepare_caregroup(dataset, params)
    fits = fit_caregroup_folds(features, params, seed, quick, jobs)
    return score_caregroup_folds(features, fits, out, params, seed, quick)
