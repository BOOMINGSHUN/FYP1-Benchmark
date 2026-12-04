"""Regressions specific to the ZIP workflow and the temporal updates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from rfid_transition.audit import inventory
from rfid_transition.data import locate, open_collection, sha256
from rfid_transition.evaluate import reference_intervals
from rfid_transition.notebook_run import load_json
from rfid_transition.temporal import Policy, estimated_rate, replay


class VSCodeProtocolTests(unittest.TestCase):
    def test_malformed_zip_does_not_stop_inventory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "RFID-Datasets-caregroup.zip").write_bytes(b"PK\x03\x04bad")
            results = inventory(root, root / "audit", load_json(Path("configs/benchmark.json")))
            assert len(results) == 6
            self.assertTrue(all(row["status"] == "blocked" for row in results))

    def test_extracted_directory_is_locatable_and_hash_detects_changes(self):
        with TemporaryDirectory(prefix="with space ") as directory:
            root = Path(directory)
            path = root / "RFID_dataset"
            path.mkdir()
            member = path / "recording.csv"
            member.write_text("original")
            self.assertEqual(locate(root, "RFID_reading_dataset.zip"), path)
            before = sha256(path)
            with open_collection(path) as collection:
                self.assertEqual(collection.read("recording.csv"), b"original")
            member.write_text("changed")
            self.assertNotEqual(sha256(path), before)

    def test_interval_based_rate_counts_changes_across_tra(self):
        m = pd.DataFrame({"group": ["g"] * 4, "session": ["s"] * 4,
                          "segment": [1] * 4, "time": [0., 1., 2., 3.],
                          "zone": [0, -1, -1, 1]})
        refs, _ = reference_intervals(m, 5)
        self.assertEqual(len(refs), 1)
        self.assertAlmostEqual(estimated_rate(m, refs), 2 / 63)

    def test_new_policies_are_causal_and_require_fresh_evidence(self):
        times = np.arange(12)
        segment = np.ones(12)
        quality = np.ones(12)
        quality[4] = 0
        q = np.array([.04] * 4 + [.98] * 8)
        modified = q.copy()
        modified[8:] = .02
        for kind in ("persistence", "cusum"):
            a = replay(times, segment, q, quality, .5, .5, Policy(kind))
            b = replay(times, segment, modified, quality, .5, .5, Policy(kind))
            np.testing.assert_allclose(a[0][:8], b[0][:8])
            self.assertEqual(a[3][4], -1)
            self.assertTrue((a[3][5:] == 1).any())
            self.assertTrue(((a[0] >= 0) & (a[0] <= 1)).all())
