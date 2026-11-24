"""Window timestamps, frame ordering, video readers and contact sheets."""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from trackb.contact_sheet import SheetSpec, build_contact_sheet
from trackb.data.synthetic import synthetic_palette
from trackb.video import FFmpegReader, SyntheticVideo, read_timebar
from trackb.windows import make_windows, segment_frame_times, window_centers

NAMES = ["A", "B", "C"]


def synth(duration=30.0, fps=10.0):
    return SyntheticVideo("v", duration, [("A", 5.0, 10.0), ("B", 15.0, 18.0)],
                          synthetic_palette(NAMES), fps=fps)


class TestWindows(unittest.TestCase):
    def test_centers_tile_the_video(self):
        c = window_centers(10.0, 1.0)
        np.testing.assert_allclose(c, np.arange(10) + 0.5)
        c = window_centers(10.2, 0.5, offset=0.0)
        self.assertAlmostEqual(c[0], 0.0)
        self.assertTrue(np.all(c < 10.2))
        np.testing.assert_allclose(np.diff(c), 0.5)

    def test_frame_times_centered_and_ordered(self):
        ws = make_windows(30.0, stride=1.0, span=8.0, n_frames=9)
        self.assertEqual(len(ws), 30)
        for w in ws:
            self.assertTrue(np.all(np.diff(w.frame_times) >= 0), "frames must be chronological")
            self.assertTrue(np.all(w.frame_times >= 0) and np.all(w.frame_times < 30.0))
            self.assertEqual(w.center_frame, 4)
            self.assertAlmostEqual(w.frame_times[w.center_frame], w.center)
        mid = ws[15]
        np.testing.assert_allclose(mid.frame_times, mid.center + np.arange(-4, 5) * 1.0)

    def test_clamp_vs_shift_at_edges(self):
        w = make_windows(30.0, 1.0, 8.0, 9, edge_mode="clamp")[0]
        self.assertAlmostEqual(w.frame_times[0], 0.0)
        self.assertAlmostEqual(w.frame_times[4], 0.5)       # center frame still at the center
        w = make_windows(30.0, 1.0, 8.0, 9, edge_mode="shift")[0]
        np.testing.assert_allclose(np.diff(w.frame_times), 1.0)
        self.assertAlmostEqual(w.frame_times[0], 0.0)
        self.assertLessEqual(abs(w.frame_times[w.center_frame] - w.center), 0.5)   # nearest sampled frame
        last = make_windows(30.0, 1.0, 8.0, 9, edge_mode="shift")[-1]
        self.assertLess(last.frame_times[-1], 30.0)

    def test_segment_sampling(self):
        t = segment_frame_times(10.0, 19.0, 9)
        np.testing.assert_allclose(t, 10.5 + np.arange(9))
        t = segment_frame_times(10.0, 10.2, 5, min_span=1.0)
        self.assertAlmostEqual(t.mean(), 10.1)
        self.assertGreater(t[-1] - t[0], 0.7)
        t = segment_frame_times(0.0, 4.0, 5, mode="endpoints", duration=3.0)
        self.assertLess(t.max(), 3.0)


class TestSyntheticVideo(unittest.TestCase):
    def test_snapping_and_timebar(self):
        v = synth()
        frames, ts = v.get_frames([0.04, 12.33, 29.99])
        np.testing.assert_allclose(ts, [0.0, 12.3, 29.9])
        for f, t in zip(frames, ts):
            self.assertAlmostEqual(read_timebar(f, v.info.duration), t, delta=0.15)

    def test_requested_order_preserved(self):
        v = synth()
        req = [20.0, 3.0, 11.0]
        frames, ts = v.get_frames(req)
        np.testing.assert_allclose(ts, req)
        self.assertEqual([round(read_timebar(f, 30.0)) for f in frames], [20, 3, 11])


@unittest.skipIf(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, "ffmpeg not installed")
class TestFFmpegReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.v = synth(duration=20.0, fps=10.0)
        cls.path = cls.v.write_mp4(Path(cls.tmp.name) / "v.mp4")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_probe(self):
        r = FFmpegReader(self.path, short_side=None)
        self.assertAlmostEqual(r.info.fps, 10.0, places=2)
        self.assertAlmostEqual(r.info.duration, 20.0, delta=0.15)
        self.assertEqual((r.info.width, r.info.height), (320, 180))

    def test_decoded_frames_match_requested_times(self):
        r = FFmpegReader(self.path, short_side=120)
        req = [15.0, 0.5, 7.2, 7.2, 19.8, 3.0]
        frames, ts = r.get_frames(req)
        self.assertEqual(len(frames), len(req))
        np.testing.assert_allclose(ts, req, atol=0.051)
        for f, t in zip(frames, req):
            self.assertEqual(f.shape[0], 120)
            self.assertAlmostEqual(read_timebar(f, 20.0), t, delta=0.25)

    def test_window_frames_are_chronological_after_decoding(self):
        r = FFmpegReader(self.path)
        w = make_windows(r.info.duration, 1.0, 8.0, 9)[10]
        frames, ts = r.get_frames(w.frame_times)
        decoded = [read_timebar(f, r.info.duration) for f in frames]
        self.assertTrue(all(b >= a - 0.2 for a, b in zip(decoded, decoded[1:])))
        self.assertAlmostEqual(decoded[w.center_frame], w.center, delta=0.25)


class TestContactSheet(unittest.TestCase):
    def test_tiles_are_row_major_in_time_order(self):
        v = synth()
        times = np.arange(9) * 3.0 + 1.0
        frames, ts = v.get_frames(times)
        spec = SheetSpec(rows=3, cols=3, label="none")
        sheet, meta = build_contact_sheet(frames, ts, spec)
        arr = np.asarray(sheet)
        self.assertEqual(len(meta.tile_boxes), 9)
        decoded = []
        for x0, y0, x1, y1 in meta.tile_boxes:
            decoded.append(read_timebar(arr[y0:y1, x0:x1], 30.0))
        np.testing.assert_allclose(decoded, ts, atol=0.3)
        xs = [b[0] for b in meta.tile_boxes]
        ys = [b[1] for b in meta.tile_boxes]
        self.assertEqual(xs[:3], sorted(xs[:3]))
        self.assertTrue(ys[0] == ys[1] == ys[2] < ys[3] == ys[4] == ys[5] < ys[6])

    def test_rejects_unordered_frames(self):
        v = synth()
        frames, ts = v.get_frames([5.0, 2.0])
        with self.assertRaises(ValueError):
            build_contact_sheet(frames, ts, SheetSpec())

    def test_api_size_limits_and_highlight(self):
        v = synth()
        frames, ts = v.get_frames([1.0, 2.0, 3.0])
        sheet, meta = build_contact_sheet(frames, ts, SheetSpec(cols=3, tile_width=60, tile_height=40),
                                          center_index=1)
        self.assertGreaterEqual(min(sheet.size), 280)
        big, _ = build_contact_sheet(frames * 3, list(np.arange(9.0)),
                                     SheetSpec(rows=3, cols=3, tile_width=800, tile_height=450))
        self.assertLessEqual(max(big.size), 1568)
        spec = SheetSpec(rows=1, cols=3, label="none", highlight_center=True, padding=6, highlight_width=4)
        sheet, meta = build_contact_sheet(frames, ts, spec, center_index=1)
        arr = np.asarray(sheet).astype(int)
        x0, y0, x1, y1 = meta.tile_boxes[1]
        self.assertEqual(tuple(arr[y0 - 2, (x0 + x1) // 2]), spec.highlight_color)   # border in padding
        ox0, oy0, ox1, _ = meta.tile_boxes[0]
        self.assertNotEqual(tuple(arr[oy0 - 2, (ox0 + ox1) // 2]), spec.highlight_color)
        # tile content untouched by the border
        self.assertEqual(tuple(arr[y0 + 5, (x0 + x1) // 2]), (110, 110, 110))


if __name__ == "__main__":
    unittest.main()
