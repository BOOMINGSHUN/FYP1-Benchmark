"""Checks for data contracts, causal state, held-out scoring and reference clocks."""
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from rfid_transition.audit import inventory
from rfid_transition.caregroup import perturb
from rfid_transition.data import (floor_features, is_lfs_pointer, load_caregroup,
                                  locate, static_features)
from rfid_transition.evaluate import (event_selection, match_events, reference_intervals,
                                      time_exposure, zone_metrics)
from rfid_transition.supporting import directed_metrics, recording_splits, summarize
from rfid_transition.temporal import Policy, replay
from rfid_transition.wearable import exact_delay, fit_alignment, pair_trials, trajectory_crossings


def simple_meta(zones, segments=None):
    n = len(zones)
    return pd.DataFrame({"session": ["session"] * n, "group": ["person"] * n,
                         "segment": [1] * n if segments is None else segments,
                         "time": np.arange(n, dtype=float), "zone": zones})


class DataTests(unittest.TestCase):
    def test_missing_files_leave_auditable_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(FileNotFoundError):
                locate(root, "not_there.zip")
            config = json.loads(Path("configs/benchmark.json").read_text())
            records = inventory(root, root / "output", config)
            self.assertTrue(all(r["status"] == "blocked" for r in records))
            self.assertTrue((root / "output/dataset_manifest.json").is_file())

    def test_pointer_content(self):
        self.assertTrue(is_lfs_pointer(BytesIO(
            b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 30\n")))
        self.assertFalse(is_lfs_pointer(BytesIO(b"header1,header2\n1,2\n")))

    def test_floor_label_and_duplicate_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "floor.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("tags.txt", "22220001\n33330001\n")
                archive.writestr("RFID - Activity, Location and PID Labels.csv",
                                 "22220001,33330001,location_label,activity_label,unix_timestamp,PID\n"
                                 "-50,0,kitchen_location_table,X,0,PID002A\n"
                                 "-50,0,kitchen_location_table,X,0,PID002A\n"
                                 "0,-50,bedroom_location_bed,X,1000,PID002B\n"
                                 "0,0,TRA,Y,2000,PID002B\n")
            d = load_caregroup(path)
            self.assertEqual(d.audit["duplicates_removed"], 1)
            self.assertEqual(d.meta.group.unique().tolist(), ["PID002"])
            self.assertEqual(d.meta.session.nunique(), 2)
            self.assertEqual(d.meta.zone.tolist(), [1, 0, -1])
            x = floor_features(d.rssi, d.tag_rooms, d.meta.segment)
            self.assertEqual(x[-1].tolist(), [1, 0, -1])

    def test_floor_schema_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.zip"
            with ZipFile(path, "w") as z:
                z.writestr("tags.txt", "22220001")
                z.writestr("RFID - Activity, Location and PID Labels.csv", "something_else\n1\n")
            with self.assertRaisesRegex(ValueError, "Missing required columns"):
                load_caregroup(path)

    def test_window_is_causal_and_resets(self):
        raw = np.array([[-50, -61], [-70, -55], [-69, -47], [-40, -70], [-64, -50]])
        segments = np.array([1, 1, 2, 2, 2])
        revised = raw.copy()
        revised[1] = [-42, -77]
        revised[4] = [-78, -51]
        window = floor_features(raw, np.array([0, 1]), segments)[1]
        changed = floor_features(revised, np.array([0, 1]), segments)[1]
        np.testing.assert_array_equal(window[[0, 2, 3]], changed[[0, 2, 3]])

    def test_seeded_dropout_preserves_raw(self):
        raw = np.full((80, 8), -55, dtype=float)
        a = perturb(raw, "dropout", .2, np.random.default_rng(42))
        b = perturb(raw, "dropout", .2, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        self.assertTrue((raw == -55).all())
        self.assertGreater((a == 0).sum(), 0)

    def test_static_coordinates_are_labels_only(self):
        data = {"TagID": [1, 2], "true_x": [1, 2], "true_y": [0, 0], "read": [0, 5]}
        for i in range(1, 5):
            data[f"rssi_antenna{i}"] = [-60, -100]
            data[f"rc_antenna{i}"] = [1, 0]
        frame = pd.DataFrame(data)
        x, y = static_features(frame, 1.5)
        changed = frame.assign(TagID=[77, 78], read=[33, 74], true_x=[2, 1], true_y=[8, 8])
        x2, y2 = static_features(changed, 1.5)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y, y2[::-1])

    def test_recording_split_is_grouped_and_seeded(self):
        ids = np.repeat(np.arange(20), 3)
        labels = np.repeat(np.arange(20) % 5, 3)
        for (a, b), (_, b2) in zip(recording_splits(labels, ids, 4, 42),
                                    recording_splits(labels, ids, 4, 42)):
            self.assertFalse(set(ids[a]) & set(ids[b]))
            np.testing.assert_array_equal(b, b2)
            self.assertEqual(set(labels[b]), set(range(5)))


class TemporalTests(unittest.TestCase):
    def test_missing_evidence_is_neutral_and_causal(self):
        t = np.arange(6)
        q = np.array([.05, .05, .999, .999, .02, .01])
        coverage = np.array([1, 1, 0, 0, 1, 1])
        policy = Policy("fixed", threshold=.55)
        a = replay(t, np.ones(6), q, coverage, .5, .5, policy)
        q[[2, 3, 5]] = [.001, .5, .999]
        b = replay(t, np.ones(6), q, coverage, .5, .5, policy)
        np.testing.assert_allclose(a[0][:5], b[0][:5])
        self.assertTrue(np.isfinite(a[0]).all())
        self.assertTrue(((a[0] >= 0) & (a[0] <= 1)).all())
        self.assertTrue((a[3][2:4] == -1).all())

    def test_two_confirmations_suppress_single_spike(self):
        q = [.01, .01, .99, .01, .999, .999, .999]
        n = len(q)
        out = replay(np.arange(n), np.ones(n), q, np.ones(n), .5, .5,
                     Policy("plain", threshold=.55, confirms=2))
        self.assertEqual(np.flatnonzero(out[3] >= 0).tolist(), [5])
        self.assertEqual(out[3][5], 1)

    def test_adaptive_filter_detects_sustained_confident_crossing(self):
        p = [.01] * 4 + [.995] * 4
        out = replay(np.arange(len(p)), np.ones(len(p)), p, np.ones(len(p)),
                     .5, .7, Policy("adaptive", confirms=2, fast=True))
        self.assertEqual(out[3][out[3] >= 0].tolist(), [1])

    def test_stale_recovery_and_session_reset_do_not_emit_alert(self):
        t = [0, 1, 2, 8, 9, 0, 1]
        p = [.02, .02, .99, .99, .98, .98, .98]
        quality = [1, 1, 0, 0, 1, 1, 1]
        segments = [1, 1, 1, 1, 1, 2, 2]
        _, _, state, alerts, recover, ages = replay(
            t, segments, p, quality, .5, .4, Policy("fixed", threshold=.55))
        self.assertEqual(state[3], -1)
        self.assertEqual(ages[3], 7)
        self.assertTrue(recover[4])
        self.assertFalse(recover[5])
        self.assertTrue((alerts == -1).all())


class EvaluationTests(unittest.TestCase):
    def test_direction_matching_and_bounds(self):
        meta = simple_meta([0, 0, -1, -1, 1, 1, 1, -1, 0, 0])
        refs, none = reference_intervals(meta, 10)
        self.assertEqual(len(none), 0)
        alerts = np.array([-1, 0, 0, 1, 1, -1, -1, -1, 0, -1])
        result = match_events(meta, alerts, refs, 2)
        self.assertEqual(result.status.value_counts().to_dict(),
                         {"matched": 2, "unresolved": 2, "observable_false": 1})
        matched = result.loc[result.status == "matched"]
        self.assertEqual(matched.confirmation_s.tolist(), [3.0, 8.0])
        self.assertEqual(matched.delay_lower_s.tolist(), [-1.0, 0])
        self.assertEqual(matched.delay_upper_s.tolist(), [2.0, 2.0])
        self.assertEqual(event_selection(meta, alerts, refs, 2)[:2], (2, 1))

    def test_overlapping_windows_do_not_double_match(self):
        meta = simple_meta([0, 1, 0, 1, 1, 1])
        refs, _ = reference_intervals(meta, 10)
        alerts = np.array([-1, -1, -1, -1, 1, -1])
        r = match_events(meta, alerts, refs, 5)
        self.assertEqual((r.status == "matched").sum(), 1)
        self.assertEqual((r.status == "missed").sum(), 2)

    def test_no_event_across_recording_gap(self):
        meta = simple_meta([0, -1, 1], [1, 1, 2])
        refs, excluded = reference_intervals(meta, 10)
        self.assertEqual(len(refs), 0)
        self.assertEqual(len(excluded), 1)
        np.testing.assert_array_equal(time_exposure(meta)[0], [0, 1, 0])

    def test_static_metrics_zone_and_missing_delay(self):
        frame = pd.DataFrame({"protocol": "p", "method": "m", "label": [0, 0, 1],
                              "prediction": [0, -1, 1], "p_0": [.8, .51, .2],
                              "p_1": [.2, .49, .8]})
        metrics = summarize(frame, ["protocol", "method"], [0, 1]).iloc[0]
        self.assertAlmostEqual(metrics.zone_error, 1 / 3)
        self.assertAlmostEqual(metrics.coverage, 2 / 3)
        self.assertEqual(metrics.delay_status, "not_applicable")
        self.assertNotIn("matched", metrics)
        self.assertEqual(directed_metrics([0, 1, 2, 4], [1, 1, 0, 4])["wrong_direction"], 1)
        self.assertEqual(zone_metrics([-1, 0], [1, 0], None, [0, 1])["eligible_rows"], 1)


class WearableTests(unittest.TestCase):
    def test_documented_pair_avoids_timestamp_guess(self):
        r = "rfid/13_rfid_1_4_A01_1_20250710163420.zip"
        right = "mocap/14_mocap_1_4_A01_1_20250710163420.zip"
        wrong = "mocap/14_mocap_1_8_A01_1_20250710163420.zip"
        self.assertEqual([(p[1], p[2]) for p in pair_trials([r], [right, wrong])], [(r, right)])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            pair_trials([r], [right, right])

    def test_calibration_and_exact_delay_from_independent_coordinates(self):
        a = fit_alignment([10, 20, 30], [13, 24, 35], "independent calibration pulses")
        np.testing.assert_allclose(a.transform([40, 50]), [46, 57])
        self.assertLess(a.rms_residual_s, 1e-10)
        events = trajectory_crossings([0, 1, 2, 5, 6, 7],
                                      [-2, 2, 2, -3, np.nan, 2], 0, 1.5)
        self.assertEqual(events, [(.5, 0, 1)])
        self.assertAlmostEqual(float(exact_delay(.8, events[0][0])), .3)


@unittest.skipUnless(os.environ.get("FYP_DATA_ROOT"), "Set FYP_DATA_ROOT for real-data integration")
class RealDataTests(unittest.TestCase):
    def test_uploaded_floor_data_and_group_cohort(self):
        root = Path(os.environ["FYP_DATA_ROOT"])
        d = load_caregroup(locate(root, "RFID-Datasets-caregroup.zip"))
        params = json.loads(Path("configs/benchmark.json").read_text())["caregroup"]
        refs, excluded = reference_intervals(d.meta, params["max_reference_interval_s"])
        self.assertEqual((len(d.meta), d.meta.group.nunique(), d.meta.session.nunique()),
                         (25924, 6, 10))
        self.assertEqual((len(refs), len(excluded)), (61, 0))
        self.assertEqual(d.meta.loc[d.meta.group == "PID002", "session"].nunique(), 5)


if __name__ == "__main__":
    unittest.main()
