"""VideoJev backend helpers and the pipeline's whole-video paths (no torch):
chunk planning on the frame-pair grid, stitching overlapping chunks, choice
options, segment frame selection, dense score caches and choice recognition
with a fake backend."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from trackb.aggregation import AggregationParams, aggregate, apply_gate
from trackb.backends.base import DecisionBackend
from trackb.backends.videojev import (chunk_owner, merge_chunks, option_texts, plan_chunks,
                                      segment_frame_indices)
from trackb.tuning import attach_gates, detections_from_scores
from trackb.data import Dataset, Instance, VideoRecord
from trackb.io_utils import read_jsonl
from trackb.pipeline import TrackBPipeline, load_video_scores

QCFG = {"classes": {"A": "action a", "B": "action b"}, "detection_template": "{description}"}


class TestChunks(unittest.TestCase):
    def test_short_video_is_one_chunk(self):
        self.assertEqual(plan_chunks(100.0, 240.0, 30.0, 0.5), [(0.0, 100.0)])

    def test_cover_overlap_and_grid(self):
        dur, step = 700.3, 0.5
        ch = plan_chunks(dur, 240.0, 30.0, step)
        self.assertEqual(ch[0][0], 0.0)
        self.assertEqual(ch[-1][1], dur)
        for (s0, e0), (s1, e1) in zip(ch, ch[1:]):
            self.assertAlmostEqual(e0 - s1, 30.0)                 # overlap kept
            self.assertAlmostEqual(s1 / step, round(s1 / step))   # starts on the pair grid
            self.assertLess(e0, e1)
        self.assertTrue(all(e - s <= 240.0 for s, e in ch))

    def test_bad_settings(self):
        with self.assertRaises(ValueError):
            plan_chunks(500, 240, 240, 0.5)

    def test_merge_takes_nearer_chunk_and_keeps_uniform_grid(self):
        step = 0.5
        dur = 25.0
        ch = plan_chunks(dur, 10.0, 4.0, step)
        chunks = []
        for i, (s, e) in enumerate(ch):
            c = s + 0.125 + step * np.arange(int(round((e - s) / step)))
            c = c[c < e]
            chunks.append({"start": s, "end": e, "centers": c,
                           "probs": np.full((len(c), 2), i, np.float32), "logits": np.zeros((len(c), 2))})
        m = merge_chunks(chunks)
        np.testing.assert_allclose(np.diff(m["centers"]), step)
        self.assertAlmostEqual(m["centers"][0], 0.125)
        # chunk 0 = [0, 10), chunk 1 = [6, 16): split at 8 s
        self.assertTrue(np.all(m["probs"][m["centers"] < 8.0, 0] == 0))
        self.assertTrue(np.all(m["probs"][(m["centers"] > 8.0) & (m["centers"] < 14.0), 0] == 1))
        np.testing.assert_array_equal(m["chunk_index"], m["probs"][:, 0])


class TestGate(unittest.TestCase):
    def test_chunk_owner_matches_merge_rule(self):
        ch = np.array(plan_chunks(25.0, 10.0, 4.0, 0.5))          # [0,10) [6,16) [12,22) [18,25)
        c = 0.125 + 0.5 * np.arange(50)
        chunks = [{"start": s, "end": e, "centers": c[(c >= s) & (c < e)],
                   "probs": np.zeros(((c >= s) & (c < e)).sum(), "f4") + i,
                   "logits": np.zeros(((c >= s) & (c < e)).sum())} for i, (s, e) in enumerate(ch)]
        m = merge_chunks(chunks)
        np.testing.assert_array_equal(chunk_owner(m["centers"], ch), m["chunk_index"])

    def test_soft_and_topk(self):
        s = np.full((4, 3), 0.8)
        gc = np.array([[0.7, 0.2, 0.1]] * 2 + [[0.1, 0.3, 0.6]] * 2)
        gv = gc.mean(0)
        np.testing.assert_allclose(apply_gate(s, "chunk:soft1", gc, gv), 0.8 * gc)
        np.testing.assert_array_equal(apply_gate(s, "chunk:top1", gc, gv) > 0,
                                      [[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]])
        np.testing.assert_array_equal(apply_gate(s, "video:top2", gc, gv)[0] > 0, [1, 0, 1])
        np.testing.assert_array_equal(apply_gate(s, "none", None, None), s)
        with self.assertRaises(ValueError):
            apply_gate(s, "video:top1", None, None)
        with self.assertRaises(ValueError):
            apply_gate(s, "clip:top1", gc, gv)

    def test_gate_removes_absent_class_detection(self):
        c = 0.125 + 0.5 * np.arange(40)
        p = np.full((40, 2), 0.05)
        p[8:16, 0] = 0.9            # present class
        p[24:30, 1] = 0.9           # absent class fires too
        gate = np.tile([0.95, 0.05], (40, 1))
        base = AggregationParams(thresholds=[0.5])
        self.assertEqual(len(aggregate(c, p, 20.0, ["A", "B"], base, stride=0.5)), 2)
        gated = AggregationParams(thresholds=[0.5], gate="video:top1")
        dets = aggregate(c, p, 20.0, ["A", "B"], gated, stride=0.5, gate_chunk=gate, gate_video=gate.mean(0))
        self.assertEqual([d.label for d in dets], ["A"])

    def test_attach_gates(self):
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "v.npz", chunks=np.array([[0.0, 10.0], [6.0, 20.0]]),
                     probs=np.array([[0.9, 0.1], [0.2, 0.8]], "f4"))
            c = 0.125 + 0.5 * np.arange(40)
            s = [{"video_id": "v", "centers": c, "probs": np.zeros((40, 2)), "duration": 20.0,
                  "class_names": ["A", "B"], "bg_probs": None, "stride": 0.5}]
            attach_gates(s, Path(d))
            np.testing.assert_allclose(s[0]["gate_chunk"][c < 8.0], [[0.9, 0.1]] * int((c < 8.0).sum()))
            np.testing.assert_allclose(s[0]["gate_chunk"][c > 8.0], [[0.2, 0.8]] * int((c > 8.0).sum()))
            self.assertEqual(detections_from_scores(s, AggregationParams(gate="chunk:top1")), {"v": []})
            with self.assertRaises(FileNotFoundError):
                attach_gates([{"video_id": "missing"}], Path(d))


class TestOptionsAndSegments(unittest.TestCase):
    def test_options_format(self):
        self.assertEqual(option_texts(["a pitch", "Diving."]), ["A. A pitch.", "B. Diving."])

    def test_segment_frames(self):
        t = np.arange(0, 20, 0.25)
        idx = segment_frame_indices(t, 5.0, 6.0, 2.0, 20.0)     # widened to [4.5, 6.5)
        self.assertAlmostEqual(t[idx[0]], 4.5)
        self.assertAlmostEqual(t[idx[-1]], 6.25)
        idx = segment_frame_indices(t, 3.0, 3.1, 0.0, 20.0)     # tiny segment: two nearest frames
        self.assertEqual(len(idx), 2)
        idx = segment_frame_indices(t, 19.5, 20.0, 2.0, 20.0)   # clamped at the end
        self.assertLess(t[idx[-1]], 20.0)


class FakeDense(DecisionBackend):
    """Stands in for VideoJev: class A is present in [4, 8) s, nothing else."""
    name = "fake_dense"
    dense_video = True
    segment_choice = True

    def __init__(self):
        self.queries = None

    def score_video_dense(self, path, queries):
        self.queries = list(queries)
        c = 0.125 + 0.5 * np.arange(40)
        p = np.full((len(c), len(queries)), 0.05, np.float32)
        p[(c >= 4) & (c < 8), 0] = 0.9
        return {"centers": c, "probs": p, "logits": np.log(p / (1 - p)), "stride": 0.5,
                "sampled_duration": 20.0, "latency": np.full(len(c), 0.01, np.float32),
                "chunks": np.array([[0.0, 20.0, 0.4, 1000]])}

    def score_video_gate(self, path, descriptions):
        return {"chunks": np.array([[0.0, 20.0]]), "probs": np.array([[0.9, 0.1]], "f4"),
                "logits": np.zeros((1, 2), "f4"), "latency": np.array([0.2], "f4"), "sampled_duration": 20.0}

    def score_segments(self, path, segments, descriptions):
        self.descriptions = list(descriptions)
        return [{"probs": np.array([0.8, 0.2]), "logits": np.array([1.0, -1.0]), "latency_s": 0.1,
                 "frame_times": [s, e]} for s, e in segments]


class FakeDataset(Dataset):
    def __init__(self, path):
        super().__init__(["A", "B"])
        self.videos = {"v1": VideoRecord("v1", "test", [Instance("A", 4.0, 8.0), Instance("B", 12.0, 13.0)],
                                         20.0, path)}
        self.splits = {"test": ["v1"]}

    def open(self, video_id, video_cfg):
        return SimpleNamespace(info=SimpleNamespace(duration=20.0), close=lambda: None)


class TestDensePipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "v1.mp4").write_bytes(b"")
        self.cfg = {"questions": QCFG, "run": {"out_dir": str(d / "run")}, "recognition": {"batch_requests": 1}}
        self.backend = FakeDense()
        self.pipe = TrackBPipeline(self.cfg, self.backend, FakeDataset(d / "v1.mp4"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_dense_cache_feeds_aggregation(self):
        path = self.pipe.score_video("v1")
        self.assertEqual(self.backend.queries, ["action a", "action b"])
        s = load_video_scores(path)
        self.assertEqual(s["probs"].shape, (40, 2))
        self.assertEqual(s["stride"], 0.5)
        self.assertIsNone(s["bg_probs"])
        dets = aggregate(s["centers"], s["probs"], s["duration"], ["A", "B"],
                               AggregationParams(thresholds=[0.5]), stride=s["stride"])
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].label, "A")
        # cells [c - 0.25, c + 0.25] around the active centres 4.125 ... 7.625 (VideoJev's own pair cells)
        self.assertAlmostEqual(dets[0].start, 3.875)
        self.assertAlmostEqual(dets[0].end, 7.875)
        self.backend.queries = None
        self.pipe.score_video("v1")                 # cached: backend not called again
        self.assertIsNone(self.backend.queries)

    def test_gate_cache(self):
        p = self.pipe.score_gate("v1")
        self.assertTrue(p.exists())
        self.assertEqual(p.parent.parent, self.pipe.scores_dir())
        s = attach_gates([load_video_scores(self.pipe.score_video("v1"))], self.pipe.gate_dir())[0]
        self.assertEqual(s["gate_chunk"].shape, (40, 2))

    def test_choice_recognition_rows(self):
        out = Path(self.cfg["run"]["out_dir"]) / "rec.jsonl"
        rows = self.pipe.run_recognition(self.pipe.dataset.segments(["v1"]), out)
        self.assertEqual(self.backend.descriptions, ["action a", "action b"])
        self.assertEqual([r["pred"] for r in rows], ["A", "A"])
        self.assertEqual(rows[1]["frame_times"], [12.0, 13.0])
        self.assertEqual(len(read_jsonl(out)), 2)
        self.pipe.run_recognition(self.pipe.dataset.segments(["v1"]), out)   # resumes: nothing appended
        self.assertEqual(len(read_jsonl(out)), 2)


if __name__ == "__main__":
    unittest.main()
