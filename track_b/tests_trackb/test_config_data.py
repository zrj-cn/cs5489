"""Config loading, question construction and THUMOS14 annotation parsing/splits
(on tiny fake annotation files written to a temp dir)."""
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from trackb.config import TRACK_ROOT, load_config
from trackb.data.thumos14 import THUMOS14_CLASSES, Thumos14, make_dev_split
from trackb.questions import QuestionSet


class TestConfig(unittest.TestCase):
    def test_experiment_configs_load(self):
        for name in ("thumos14_visual_jev", "thumos14_qwen_base", "thumos14_jev_api", "smoke_mock"):
            cfg = load_config(TRACK_ROOT / "configs" / f"{name}.yaml")
            self.assertIn("detection", cfg)
            self.assertIn("classes", cfg["questions"])
        cfg = load_config(TRACK_ROOT / "configs" / "thumos14_visual_jev.yaml")
        self.assertEqual(list(cfg["questions"]["classes"]), THUMOS14_CLASSES)
        self.assertEqual(cfg["backend"]["type"], "visual_jev")

    def test_overrides_and_env(self):
        with mock.patch.dict(os.environ, {"TRACKB_QWEN_DIR": "/x/qwen"}):
            cfg = load_config(TRACK_ROOT / "configs" / "thumos14_visual_jev.yaml",
                              ["detection.stride_s=0.5", "aggregation.thresholds=[0.2,0.4]"])
        self.assertEqual(cfg["detection"]["stride_s"], 0.5)
        self.assertEqual(cfg["aggregation"]["thresholds"], [0.2, 0.4])
        self.assertEqual(cfg["visual_jev"]["base_model_path"], "/x/qwen")

    def test_questions_shared_context(self):
        cfg = load_config(TRACK_ROOT / "configs" / "thumos14_visual_jev.yaml")
        qs = QuestionSet(cfg["questions"])
        det = qs.questions("detection")
        self.assertEqual(len(det), 20)
        self.assertEqual(len({q.qid for q in det}), 20)
        self.assertIn("long jump", det[THUMOS14_CLASSES.index("LongJump")].text)
        ctx = qs.context("detection", n_frames=9, rows=3, cols=3, span=8.0, center_index=5, center_time=12.0)
        self.assertIn("Frame 5", ctx)
        self.assertIn("8 seconds", ctx)
        with self.assertRaises(KeyError):
            qs.context("detection", n_frames=9)


def write_fake_thumos(root: Path, n_val=10, n_test=4):
    val = root / "val" / "annotation"
    test = root / "test" / "annotations" / "annotation"
    val.mkdir(parents=True)
    test.mkdir(parents=True)
    for k, c in enumerate(THUMOS14_CLASSES):
        lines = [f"video_validation_{(k % n_val):07d}  {k + 1.0} {k + 3.5}"]
        (val / f"{c}_val.txt").write_text("\n".join(lines) + "\n")
        (test / f"{c}_test.txt").write_text(f"video_test_{(k % n_test):07d} {2.0 * k} {2.0 * k + 1.2}\n")
    (val / "Ambiguous_val.txt").write_text("video_validation_0000000 0.0 50.0\n")
    return root / "val", root / "test"


class TestThumos(unittest.TestCase):
    def test_official_txt_and_splits(self):
        with tempfile.TemporaryDirectory() as d:
            vdir, tdir = write_fake_thumos(Path(d))
            dcfg = {"annotation_format": "official_txt",
                    "official_txt": {"validation_dir": str(vdir), "test_dir": str(tdir)},
                    "video_dirs": {"validation": str(Path(d) / "videos")}, "dev": {"fraction": 0.3, "seed": 1},
                    "expected_counts": {"validation": 10, "test": 4}}
            with warnings.catch_warnings():
                warnings.simplefilter("error")       # counts match: no warning expected
                ds = Thumos14(dcfg, THUMOS14_CLASSES)
            self.assertEqual(len(ds.split("trainval")), 10)
            self.assertEqual(len(ds.split("test")), 4)
            dev, train = set(ds.split("dev")), set(ds.split("train"))
            self.assertEqual(len(dev), 3)
            self.assertFalse(dev & train)
            self.assertEqual(dev | train, set(ds.split("trainval")))
            self.assertFalse(set(ds.split("test")) & set(ds.split("trainval")))
            labels = {i.label for v in ds.videos.values() for i in v.instances}
            self.assertNotIn("Ambiguous", labels)
            segs = ds.segments(ds.split("test"))
            self.assertEqual(len(segs), 20)
            self.assertTrue(all(s.end > s.start for s in segs))
            rec = ds.videos["video_validation_0000001"]
            self.assertEqual(rec.path, Path(d) / "videos" / "video_validation_0000001.mp4")

    def test_count_mismatch_warns(self):
        with tempfile.TemporaryDirectory() as d:
            vdir, tdir = write_fake_thumos(Path(d))
            dcfg = {"official_txt": {"validation_dir": str(vdir), "test_dir": str(tdir)},
                    "expected_counts": {"validation": 200, "test": 213}}
            with self.assertWarns(UserWarning):
                Thumos14(dcfg, THUMOS14_CLASSES)

    def test_actionformer_json(self):
        with tempfile.TemporaryDirectory() as d:
            db = {"database": {
                "video_validation_0000001": {"subset": "Validation", "duration": 100.0,
                                             "annotations": [{"label": "LongJump", "segment": [3.0, 9.0]}]},
                "video_test_0000002": {"subset": "Test", "duration": 50.0,
                                       "annotations": [{"label": "Diving", "segment": [1.0, 2.0]}]}}}
            p = Path(d) / "thumos14.json"
            p.write_text(json.dumps(db))
            ds = Thumos14({"annotation_format": "actionformer_json", "actionformer_json": str(p)},
                          THUMOS14_CLASSES)
            self.assertEqual(ds.split("trainval"), ["video_validation_0000001"])
            self.assertEqual(ds.videos["video_test_0000002"].duration, 50.0)

    def test_dev_split_deterministic(self):
        from trackb.data import Instance, VideoRecord
        vids = {f"v{i}": VideoRecord(f"v{i}", "validation", [Instance(THUMOS14_CLASSES[i % 5], 0, 1)])
                for i in range(50)}
        a = make_dev_split(sorted(vids), vids, 0.2, seed=3)
        b = make_dev_split(sorted(vids), vids, 0.2, seed=3)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)
        self.assertEqual(len({vids[v].instances[0].label for v in a}), 5)   # every class represented


if __name__ == "__main__":
    unittest.main()
