"""Helpers added for the experiments: frame reordering, CV tuning, shards."""
import unittest

import numpy as np

from trackb.pipeline import reorder
from trackb.tuning import cv_grid_search


class TestReorder(unittest.TestCase):
    def test_modes_and_pinned_centre(self):
        self.assertEqual(reorder(5, "ordered", "x"), [0, 1, 2, 3, 4])
        self.assertEqual(reorder(5, "reversed", "x"), [4, 3, 2, 1, 0])
        r = reorder(9, "reversed", "x", keep=4)
        self.assertEqual(r[4], 4)
        self.assertEqual(r, [8, 7, 6, 5, 4, 3, 2, 1, 0])
        s = reorder(9, "shuffled", "video@1.5", keep=4)
        self.assertEqual(sorted(s), list(range(9)))
        self.assertEqual(s[4], 4)
        self.assertEqual(s, reorder(9, "shuffled", "video@1.5", keep=4))      # deterministic per request
        self.assertNotEqual(s, list(range(9)))


class TestCVTuning(unittest.TestCase):
    def test_cv_grid_search_runs_and_reports_folds(self):
        names = ["A", "B"]
        scores, gt = [], {}
        rng = np.random.default_rng(0)
        for i in range(6):
            c = 0.5 + np.arange(40.0)
            p = rng.uniform(0, 0.2, (40, 2))
            p[10:18, i % 2] = 0.9
            scores.append({"video_id": f"v{i}", "centers": c, "probs": p, "duration": 40.0, "stride": 1.0,
                           "class_names": names, "bg_probs": None})
            gt[f"v{i}"] = [{"label": names[i % 2], "segment": [10.0, 18.0]}]
        res = cv_grid_search(scores, gt, names, {"smooth_kernel_s": 0.0}, {"thresholds": [[0.5], [0.95]]},
                             [0.5], k=3)
        self.assertEqual(len(res["folds"]), 3)
        self.assertGreater(res["oof"]["average_mAP"], 0.9)
        self.assertTrue(all(f["chosen"]["thresholds"] == [0.5] for f in res["folds"]))


class TestShards(unittest.TestCase):
    def test_select_videos_shards_partition(self):
        from trackb.cli import _select_videos

        class DS:
            def split(self, name):
                return [f"v{i}" for i in range(10)]
        parts = [_select_videos(DS(), "test", None, None, f"{k}/3") for k in range(3)]
        self.assertEqual(sorted(sum(parts, [])), sorted(DS().split("test")))
        self.assertEqual(parts[0], ["v0", "v3", "v6", "v9"])


if __name__ == "__main__":
    unittest.main()
