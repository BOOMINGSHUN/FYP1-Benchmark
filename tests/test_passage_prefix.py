"""Regression tests for causal features and irrevocable recording forecasts."""
import unittest

import numpy as np
import pandas as pd

from rfid_transition.passage_online import FEATURES, forecast, passage_windows


class PassagePrefixTests(unittest.TestCase):
    def test_future_reads_cannot_change_earlier_features(self):
        reads = pd.DataFrame({"recording": ["r"] * 4, "code": [0] * 4, "antenna": [0, 1, 0, 1],
                              "time": [0.0, 1.0, 1.7, 4.0], "signal": [2., 3., 4., 5.]})
        a = passage_windows(reads)
        reads.loc[reads.time.gt(1), "signal"] *= 100
        b = passage_windows(reads)
        pd.testing.assert_series_equal(a.loc[0, FEATURES], b.loc[0, FEATURES])
        self.assertEqual(a.loc[0, "reads"], 2)
        self.assertFalse(a.loc[a.second.eq(6), "observed"].item())

    def test_missing_confirmation_and_first_call_latch(self):
        stream = pd.DataFrame({"second": [1, 2, 3, 4, 5, 6],
                               "p0": [.9, np.nan, .9, .9, .01, .01],
                               "p1": [.01, np.nan, .01, .01, .98, .98]})
        results = forecast(stream, .5, "snapshot", .5, 2)
        self.assertEqual([r[0] for r in results], [3, 3, 3, 0, 0, 0])
        self.assertEqual(results[-1][1], 4)
        self.assertTrue(np.isnan(results[1][1]))
