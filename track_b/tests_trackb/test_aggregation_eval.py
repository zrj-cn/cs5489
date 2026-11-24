"""Background rejection, interval aggregation, NMS and evaluation metrics."""
import unittest

import numpy as np

from trackb.aggregation import AggregationParams, Detection, aggregate, runs, smooth, temporal_nms
from trackb.evaluation import detection_map, interpolated_ap, recognition_metrics

NAMES = ["A", "B"]


def seq(T=40, stride=1.0):
    centers = stride / 2 + stride * np.arange(T)
    return centers, np.full((T, 2), 0.05)


class TestBackgroundRejection(unittest.TestCase):
    def test_all_low_scores_give_no_detections(self):
        c, s = seq()
        s[:] = 0.3
        p = AggregationParams(thresholds=[0.5], smooth_kernel_s=0)
        self.assertEqual(aggregate(c, s, 40.0, NAMES, p), [])

    def test_relative_rule_rejects_weaker_class(self):
        c, s = seq()
        s[10:20, 0] = 0.9
        s[10:20, 1] = 0.55      # above tau but far below the winning class
        p = AggregationParams(thresholds=[0.5], smooth_kernel_s=0, nms_type="none")
        self.assertEqual({d.label for d in aggregate(c, s, 40.0, NAMES, p)}, {"A", "B"})
        p.rejection, p.relative_alpha = "relative", 0.8
        self.assertEqual({d.label for d in aggregate(c, s, 40.0, NAMES, p)}, {"A"})

    def test_background_question_rule(self):
        c, s = seq()
        s[10:20, 0] = 0.7
        bg = np.full(40, 0.2)
        bg[10:15] = 0.9         # background question wins in the first half
        p = AggregationParams(thresholds=[0.5], smooth_kernel_s=0, rejection="background")
        d = aggregate(c, s, 40.0, NAMES, p, bg_scores=bg)
        self.assertEqual(len(d), 1)
        self.assertAlmostEqual(d[0].start, 15.0)
        self.assertAlmostEqual(d[0].end, 20.0)
        with self.assertRaises(ValueError):
            aggregate(c, s, 40.0, NAMES, p, bg_scores=None)


class TestIntervals(unittest.TestCase):
    def test_interval_bounds_follow_window_cells(self):
        c, s = seq()
        s[10:16, 1] = 0.8         # centers 10.5..15.5 -> cells [10, 16)
        p = AggregationParams(thresholds=[0.5], smooth_kernel_s=0)
        (d,) = aggregate(c, s, 40.0, NAMES, p)
        self.assertEqual((d.label, d.label_index), ("B", 1))
        self.assertAlmostEqual(d.start, 10.0)
        self.assertAlmostEqual(d.end, 16.0)
        self.assertAlmostEqual(d.score, 0.8)

    def test_clipped_to_video(self):
        c, s = seq(T=10)
        s[:, 0] = 0.9
        (d,) = aggregate(c, s, 9.7, NAMES, AggregationParams(smooth_kernel_s=0))
        self.assertEqual((d.start, d.end), (0.0, 9.7))

    def test_merge_gap_and_min_duration(self):
        c, s = seq()
        s[5:8, 0] = 0.9
        s[9:12, 0] = 0.9          # 1-step gap
        s[30, 0] = 0.9            # 1 s blip
        p = AggregationParams(thresholds=[0.5], smooth_kernel_s=0, nms_type="none")
        self.assertEqual(len(aggregate(c, s, 40.0, NAMES, p)), 3)
        p.merge_gap_s, p.min_duration_s = 1.0, 2.0
        d = aggregate(c, s, 40.0, NAMES, p)
        self.assertEqual(len(d), 1)
        self.assertEqual((d[0].start, d[0].end), (5.0, 12.0))

    def test_multi_threshold_candidates_and_nms(self):
        c, s = seq()
        s[10:20, 0] = 0.6
        s[13:17, 0] = 0.95
        p = AggregationParams(thresholds=[0.5, 0.9], smooth_kernel_s=0, nms_type="none")
        segs = sorted((d.start, d.end) for d in aggregate(c, s, 40.0, NAMES, p))
        self.assertEqual(segs, [(10.0, 20.0), (13.0, 17.0)])
        p.nms_type, p.nms_iou = "hard", 0.3
        self.assertEqual(len(aggregate(c, s, 40.0, NAMES, p)), 1)
        p.nms_type = "soft"
        d = aggregate(c, s, 40.0, NAMES, p)
        self.assertEqual(len(d), 2)
        self.assertLess(d[1].score, 0.6)          # decayed, not removed

    def test_runs_and_smoothing(self):
        self.assertEqual(runs(np.array([0, 1, 1, 0, 1], bool)), [(1, 2), (4, 4)])
        x = np.zeros((9, 1))
        x[4] = 1.0
        np.testing.assert_allclose(smooth(x, 1.0, 3.0)[3:6, 0], [1 / 3] * 3)
        self.assertEqual(smooth(x, 1.0, 0.0).tolist(), x.tolist())

    def test_nms_keeps_other_classes(self):
        d = [Detection("A", 0, 0, 10, 0.9), Detection("B", 1, 0, 10, 0.8), Detection("A", 0, 1, 10, 0.7)]
        out = temporal_nms(d, 0.5, "hard")
        self.assertEqual([(x.label, x.score) for x in out], [("A", 0.9), ("B", 0.8)])


class TestEvaluation(unittest.TestCase):
    GT = {"v1": [{"label": "A", "segment": [10, 20]}, {"label": "B", "segment": [30, 35]}],
          "v2": [{"label": "A", "segment": [0, 5]}]}

    def test_perfect_and_empty(self):
        pred = {v: [dict(a, score=0.9) for a in anns] for v, anns in self.GT.items()}
        m = detection_map(self.GT, pred, NAMES)
        self.assertAlmostEqual(m["average_mAP"], 1.0)
        m = detection_map(self.GT, {}, NAMES)
        self.assertAlmostEqual(m["average_mAP"], 0.0)

    def test_tiou_thresholds(self):
        # tIoU of [10,20] vs [12,22] = 8/12 = 0.667 -> TP at 0.3..0.6, FP at 0.7
        pred = {"v1": [{"label": "A", "segment": [12, 22], "score": 0.9},
                       {"label": "B", "segment": [30, 35], "score": 0.9}],
                "v2": [{"label": "A", "segment": [0, 5], "score": 0.8}]}
        m = detection_map(self.GT, pred, NAMES)
        self.assertAlmostEqual(m["mAP"]["0.6"], 1.0)
        # at 0.7 class A: ranked [FP, TP] -> precision 1/2 at recall 1/2 -> AP 0.25; B AP 1
        self.assertAlmostEqual(m["mAP"]["0.7"], (0.25 + 1.0) / 2)

    def test_duplicates_are_false_positives(self):
        pred = {"v1": [{"label": "B", "segment": [30, 35], "score": 0.9},
                       {"label": "B", "segment": [30, 35], "score": 0.8}]}
        m = detection_map({"v1": self.GT["v1"]}, pred, ["B"])
        self.assertAlmostEqual(m["average_mAP"], 1.0)   # the duplicate ranks after the TP
        # a mislocalised prediction ranked first: precision 1/2 at full recall
        pred["v1"][1] = {"label": "B", "segment": [0, 3], "score": 0.95}
        m = detection_map({"v1": self.GT["v1"]}, pred, ["B"])
        self.assertAlmostEqual(m["average_mAP"], 0.5)

    def test_interpolated_ap(self):
        self.assertAlmostEqual(interpolated_ap(np.array([1.0, 0.5]), np.array([0.5, 0.5])), 0.5)

    def test_recognition_metrics(self):
        m = recognition_metrics([0, 0, 1, 1], [0, 1, 1, 1], NAMES)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["mean_class_accuracy"], 0.75)
        self.assertEqual(m["confusion"], [[1, 1], [0, 2]])


if __name__ == "__main__":
    unittest.main()
