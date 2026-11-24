"""Backend interfaces: mock scoring, Jev API request/response handling (with a
fake HTTP session, nothing is sent), credentials, and missing local assets."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from trackb.backends import build_backend
from trackb.backends.base import DecisionRequest
from trackb.backends.jev_api import BudgetExceeded, JevAPIBackend, JevAPIError
from trackb.backends.mock import MockColorBackend
from trackb.contact_sheet import SheetSpec, build_contact_sheet
from trackb.credentials import MissingCredentialError, Secret, load_api_key
from trackb.data.synthetic import synthetic_palette
from trackb.offline import MissingAssetError
from trackb.questions import QuestionSet
from trackb.video import SyntheticVideo
from trackb.windows import make_windows

NAMES = ["A", "B", "C"]
QCFG = {"classes": {"A": "action a", "B": "action b", "C": "action c"},
        "detection_context": "{n_frames} frames, center {center_index}",
        "recognition_context": "{n_frames} frames"}
FAKE_KEY = "test-key-not-real-0123456789"


def detection_request(center=7.5, task="detection"):
    pal = synthetic_palette(NAMES)
    v = SyntheticVideo("v", 30.0, [("A", 5.0, 10.0), ("B", 15.0, 18.0)], pal)
    w = [w for w in make_windows(30.0, 1.0, 8.0, 9) if abs(w.center - center) < 1e-6][0]
    frames, ts = v.get_frames(w.frame_times)
    sheet, meta = build_contact_sheet(frames, ts, SheetSpec(rows=3, cols=3, highlight_center=True), w.center_frame)
    qs = QuestionSet(QCFG)
    return DecisionRequest(f"v@{center}", sheet, qs.context(task, n_frames=9, center_index=5),
                           qs.questions(task), {"sheet": meta, "task": task}), pal


class FakeResponse:
    def __init__(self, status, payload=None, headers=None):
        self.status_code = status
        self._payload = payload or {}
        self.headers = headers or {}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kw):
        self.calls.append((url, kw))
        return self.responses.pop(0)


class TestMockBackend(unittest.TestCase):
    def test_scores_shape_range_and_center_focus(self):
        req, pal = detection_request(7.5)               # center inside action A (5-10 s)
        be = MockColorBackend(pal, noise=0.0)
        r = be.score(req)
        self.assertEqual(r.p_yes.shape, (3,))
        self.assertTrue(np.all((r.p_yes >= 0) & (r.p_yes <= 1)))
        self.assertEqual(int(np.argmax(r.p_yes)), 0)
        self.assertGreater(r.p_yes[0], 0.9)
        # center at 12.5 s is background even though A and B frames are in the window context
        req, _ = detection_request(12.5)
        r = be.score(req)
        self.assertTrue(np.all(r.p_yes < 0.2), r.p_yes)

    def test_deterministic(self):
        req, pal = detection_request(16.5)
        a = MockColorBackend(pal, noise=0.05, seed=1).score(req).p_yes
        b = MockColorBackend(pal, noise=0.05, seed=1).score(req).p_yes
        np.testing.assert_array_equal(a, b)


class TestJevAPIBackend(unittest.TestCase):
    def make(self, responses, **cfg):
        sess = FakeSession(responses)
        with mock.patch.dict(os.environ, {"TRACKB_TEST_KEY": FAKE_KEY}):
            be = JevAPIBackend({"env_var": "TRACKB_TEST_KEY", "backoff_s": 0.0, **cfg}, session=sess)
        return be, sess

    def ok_payload(self, req, vals):
        return {"model": "jev-1.13.0", "usage": {"input_tokens": 1000, "output_tokens": 30},
                "answers": {q.qid: {"type": "noul", "noul": v} for q, v in zip(req.questions, vals)}}

    def test_request_shape_multipart(self):
        req, _ = detection_request()
        be, sess = self.make([FakeResponse(200, self.ok_payload(req, [0.9, 0.1, 0.2]))])
        res = be.score(req)
        np.testing.assert_allclose(res.p_yes, [0.9, 0.1, 0.2])
        url, kw = sess.calls[0]
        self.assertEqual(url, "https://api.typesafe.ai/v1/systemone")
        self.assertEqual(kw["headers"]["TypeSafe-Danger-Zone-Images"], "true")
        self.assertEqual(kw["headers"]["Authorization"], f"Bearer {FAKE_KEY}")
        files = kw["files"]
        self.assertEqual(files[0][0], "request")                  # JSON body must be the first part
        body = json.loads(files[0][1][1])
        self.assertEqual(body["model"], "jev-1.13.0")
        ref = body["state"]["contact_sheet"]
        self.assertEqual(body["assets"][ref], {"type": "image", "part": "contact-sheet"})
        self.assertEqual(files[1][0], "contact-sheet")
        self.assertEqual(files[1][1][1][:2], b"\xff\xd8")           # JPEG bytes
        self.assertEqual(body["state"]["context"], req.shared_context)   # matched context
        for q in req.questions:
            self.assertEqual(body["questions"][q.qid]["type"], "noul")
            self.assertTrue(body["questions"][q.qid]["instructions"].startswith(q.text))
        self.assertEqual(be.stats()["input_tokens"], 1000)

    def test_base64_transport(self):
        req, _ = detection_request()
        be, sess = self.make([FakeResponse(200, self.ok_payload(req, [0.5, 0.5, 0.5]))], transport="base64")
        be.score(req)
        body = json.loads(sess.calls[0][1]["data"])
        asset = next(iter(body["assets"].values()))
        self.assertEqual(asset["format"], "jpg")
        self.assertNotIn("\n", asset["data_base64"])

    def test_retries_then_succeeds(self):
        req, _ = detection_request()
        be, sess = self.make([FakeResponse(429, headers={"retry-after": "0"}), FakeResponse(529),
                              FakeResponse(200, self.ok_payload(req, [0.3, 0.2, 0.1]))])
        res = be.score(req)
        self.assertEqual(len(sess.calls), 3)
        np.testing.assert_allclose(res.p_yes, [0.3, 0.2, 0.1])

    def test_client_error_is_not_retried_and_hides_key(self):
        req, _ = detection_request()
        be, sess = self.make([FakeResponse(422, {"detail": "bad"})])
        with self.assertRaises(JevAPIError) as cm:
            be.score(req)
        self.assertEqual(len(sess.calls), 1)
        self.assertNotIn(FAKE_KEY, str(cm.exception))
        self.assertNotIn(FAKE_KEY, repr(be._key))

    def test_image_limits_enforced(self):
        from PIL import Image
        be = JevAPIBackend({}, require_key=False)
        with self.assertRaises(ValueError):
            be.encode_image(Image.new("RGB", (200, 600)))


class TestCredentials(unittest.TestCase):
    def test_env_then_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "k.txt"
            f.write_text("# comment\nTYPESAFE_API_KEY='file-key-abc'\n")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TRACKB_NOPE", None)
                s = load_api_key("TRACKB_NOPE", str(f))
                self.assertEqual(s.reveal(), "file-key-abc")
                self.assertNotIn("file-key-abc", repr(s) + str(s))
                f.write_text("rawkey==\n")
                self.assertEqual(load_api_key("TRACKB_NOPE", str(f)).reveal(), "rawkey==")
            with mock.patch.dict(os.environ, {"TRACKB_YES": "env-key"}):
                self.assertEqual(load_api_key("TRACKB_YES", str(f)).reveal(), "env-key")
            with self.assertRaises(MissingCredentialError):
                load_api_key("TRACKB_NOPE", str(Path(d) / "missing.txt"))

    def test_secret_masked(self):
        self.assertNotIn("abc", repr(Secret("abc", "x")))


class TestLocalBackendAssets(unittest.TestCase):
    def test_missing_weights_give_clear_message_without_heavy_imports(self):
        before = set(sys.modules)
        with tempfile.TemporaryDirectory() as d:
            cfg = {"backend": {"type": "visual_jev"},
                   "visual_jev": {"upstream_code_dir": "third_party/Visual-Jev/code",
                                  "base_model_path": str(Path(d) / "no-such-model"),
                                  "adapter_path": str(Path(d) / "no-such-adapter")}}
            with self.assertRaises(MissingAssetError) as cm:
                build_backend(cfg)
        msg = str(cm.exception)
        self.assertIn("Qwen3-VL-4B-Instruct", msg)
        self.assertIn("download_assets.sh", msg)
        self.assertFalse({"torch", "transformers", "peft"} & (set(sys.modules) - before))

    def test_lfs_pointer_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for f in ("config.json", "preprocessor_config.json", "tokenizer.json"):
                (p / f).write_text("{}")
            (p / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:x\n")
            from trackb.backends.visual_jev import check_local_assets
            with self.assertRaises(MissingAssetError) as cm:
                check_local_assets({"upstream_code_dir": "third_party/Visual-Jev/code",
                                    "base_model_path": str(p), "adapter_path": None})
            self.assertIn("LFS pointer", str(cm.exception))


if __name__ == "__main__":
    unittest.main()


class TestSpendingCap(unittest.TestCase):
    make = TestJevAPIBackend.make
    ok_payload = TestJevAPIBackend.ok_payload

    def test_ledger_accumulates_and_budget_stops_requests(self):
        import tempfile
        req, _ = detection_request()
        led = os.path.join(tempfile.mkdtemp(), "spend.json")
        # 1000 tokens at $1 / Mtok = $0.001 per request; cap $0.0025 (with 1 in flight)
        payload = self.ok_payload(req, [0.5, 0.5, 0.5])
        be, sess = self.make([FakeResponse(200, payload) for _ in range(5)], spend_ledger=led,
                             budget_usd=0.0025, price_per_mtok=1.0, max_concurrency=1)
        be.score(req)
        be.score(req)
        with self.assertRaises(BudgetExceeded):
            be.score(req)                    # 0.002 spent + 0.001 reserve > 0.0025
        self.assertEqual(len(sess.calls), 2)  # the refused request was never sent
        with open(led) as fh:
            d = json.load(fh)
        self.assertEqual(d["requests"], 2)
        self.assertAlmostEqual(d["cost_usd"], 0.002)

    def test_no_ledger_without_budget(self):
        be, _ = self.make([])
        self.assertIsNone(be.ledger_path)
