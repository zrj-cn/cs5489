"""Glue test for the local Visual Jev backend WITHOUT model weights.

A fake upstream `vdm.models.vdm_model.VDM` (same constructor, prepare_group,
run_* and `lm_option_logits` output contract as guanxuyu-sv/Visual-Jev) and
stub `transformers` / `peft` modules stand in for the real ones; torch must be
installed (CPU is enough). This checks how LocalVisualJevBackend reads P(yes),
chunks questions, debiases option order and wires the adapter -- not the model.

Kept out of tests/ so the smoke test's mock path stays free of torch.
Run:  python -m unittest discover -s track_b/tests_glue -t track_b
"""
import sys
import tempfile
import types
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

FAKE_VDM = r'''
import torch

class _IP:
    max_pixels = None
    size = {"longest_edge": 0, "shortest_edge": 0}

class _Proc:
    image_processor = _IP()

class _Backbone:
    def eval(self):
        return self

class _Group:
    def __init__(self, qs, ctx):
        self.qs, self.ctx = qs, ctx
        self.n_options = [len(q["candidates"]) for q in qs]

CALLS = []

class VDM:
    def __init__(self, model_path, dtype=None, device="cuda", attn_implementation="sdpa", with_heads=True):
        assert with_heads is False
        self.processor = _Proc()
        self.backbone = _Backbone()
        CALLS.append(("init", model_path, str(dtype), device))

    def prepare_group(self, image, questions, shared_context=""):
        CALLS.append(("group", len(questions), shared_context))
        return _Group(questions, shared_context)

    def _logits(self, g):
        # evidence: +2 for "yes" when the instruction mentions "jump", else -2;
        # plus a +0.5 letter bias towards option A whatever it says
        out = torch.zeros(len(g.qs), 16)
        for i, q in enumerate(g.qs):
            ev = 2.0 if "jump" in q["instruction"] else -2.0
            a_is_yes = q["candidates"][0] == "yes"
            out[i, 0] = (ev if a_is_yes else -ev) + 0.5
            out[i, 1] = 0.0
        return {"lm_option_logits": out}

    def run_prefix_share_batch(self, g):
        CALLS.append(("batch", len(g.qs)))
        return self._logits(g)

    def run_independent(self, g):
        CALLS.append(("independent", len(g.qs)))
        return self._logits(g)
'''


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestVisualJevGlue(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        code = root / "code" / "vdm" / "models"
        code.mkdir(parents=True)
        (root / "code" / "vdm" / "__init__.py").write_text("")
        (code / "__init__.py").write_text("")
        (code / "prompts.py").write_text("")
        (code / "vdm_model.py").write_text(FAKE_VDM)
        base = root / "qwen"
        base.mkdir()
        for f in ("config.json", "preprocessor_config.json", "tokenizer.json"):
            (base / f).write_text("{}")
        (base / "model.safetensors").write_bytes(b"\0" * 4096)
        ad = root / "adapter"
        ad.mkdir()
        (ad / "adapter_config.json").write_text("{}")
        (ad / "adapter_model.safetensors").write_bytes(b"\0" * 4096)
        self.cfg = {"upstream_code_dir": str(root / "code"), "base_model_path": str(base),
                    "adapter_path": str(ad), "device": "cpu", "dtype": "float32",
                    "max_pixels": 123456, "max_questions_per_pass": 3}
        self.peft_calls = []
        peft = types.ModuleType("peft")
        peft.__version__ = "0.21.0"
        calls = self.peft_calls

        class PeftModel:
            @staticmethod
            def from_pretrained(model, path, **kw):
                calls.append((path, kw))
                return model
        peft.PeftModel = PeftModel
        tf = types.ModuleType("transformers")
        tf.__version__ = "5.17.0"
        self._saved = {k: sys.modules.get(k) for k in ("peft", "transformers")}
        sys.modules["peft"], sys.modules["transformers"] = peft, tf
        for k in [k for k in sys.modules if k == "vdm" or k.startswith("vdm.")]:
            del sys.modules[k]

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k in [k for k in sys.modules if k == "vdm" or k.startswith("vdm.")]:
            del sys.modules[k]
        sys.path[:] = [p for p in sys.path if not p.startswith(self.tmp.name)]
        self.tmp.cleanup()

    def request(self, n=5):
        from PIL import Image
        from trackb.backends.base import DecisionRequest
        from trackb.questions import Question
        qs = [Question(f"q{i}", f"C{i}", i, ("Is a long jump shown?" if i % 2 == 0 else "Is a dive shown?"))
              for i in range(n)]
        return DecisionRequest("r", Image.new("RGB", (300, 300)), "shared ctx", qs)

    def test_p_yes_readout_chunking_and_adapter(self):
        import math
        from trackb.backends.visual_jev import LocalVisualJevBackend
        be = LocalVisualJevBackend(self.cfg)
        self.assertEqual(be.name, "visual_jev_local")
        self.assertEqual(len(self.peft_calls), 1)
        self.assertEqual(be.model.processor.image_processor.max_pixels, 123456)
        res = be.score(self.request(5))
        sig = lambda x: 1 / (1 + math.exp(-x))
        exp = [sig(2.5) if i % 2 == 0 else sig(-1.5) for i in range(5)]
        for a, b in zip(res.p_yes, exp):
            self.assertAlmostEqual(float(a), b, places=5)
        calls = sys.modules["vdm.models.vdm_model"].CALLS
        self.assertIn(("group", 3, "shared ctx"), calls)     # 5 questions -> chunks of 3 + 2
        self.assertIn(("group", 2, "shared ctx"), calls)
        self.assertIn(("batch", 3), calls)

    def test_debias_cancels_letter_bias(self):
        import math
        from trackb.backends.visual_jev import LocalVisualJevBackend
        be = LocalVisualJevBackend({**self.cfg, "debias_option_order": True})
        res = be.score(self.request(2))
        sig = lambda x: 1 / (1 + math.exp(-x))
        # [yes,no]: sig(2.5); [no,yes]: P(yes)=1-sig(-2+0.5)=sig(1.5); mean of both
        self.assertAlmostEqual(float(res.p_yes[0]), (sig(2.5) + sig(1.5)) / 2, places=5)

    def test_unadapted_control_and_single_question_path(self):
        from trackb.backends.visual_jev import LocalVisualJevBackend
        be = LocalVisualJevBackend({**self.cfg, "adapter_path": None})
        self.assertEqual(be.name, "qwen3vl_base_local")
        self.assertEqual(self.peft_calls, [])
        be.score(self.request(1))
        self.assertIn(("independent", 1), sys.modules["vdm.models.vdm_model"].CALLS)

    def test_offline_env_forced(self):
        import os
        from trackb.backends.visual_jev import LocalVisualJevBackend
        LocalVisualJevBackend(self.cfg)
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")


if __name__ == "__main__":
    unittest.main()
