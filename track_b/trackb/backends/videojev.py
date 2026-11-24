"""Local VideoJev-4B backend (MCG-NJU/VideoJev, HF ZhuYuhan/VideoJev-4B).

Unlike the contact-sheet backends, VideoJev reads the video itself (Qwen3.5-4B
backbone, native video tokens with timestamps) and scores candidates with a
trained cosine head instead of generating text. Its inference code ships with
the checkpoint (`trust_remote_code`) and is used unchanged: prompt layout,
query grouping, frame-pair timeline and readout all come from the checkpoint's
own `processing_videojev` / `videojev_temporal` / `videojev_video` modules.

Detection (`score_video_dense`): every class is one `grounding` question; all
of them follow one shared video prefix. Each candidate is one frame pair
(2 / fps seconds) and gets an independent sigmoid probability. Those raw
probabilities become the [T x C] score cache that aggregation, tuning and
evaluation already use; upstream's single-interval decoder (Kadane, one span
per query) is not used, because THUMOS classes repeat within a video. Videos
longer than `chunk_s` are split into overlapping chunks whose starts lie on
the frame-pair grid, so every chunk's candidates share one global time grid;
inside an overlap each candidate is taken from the chunk whose centre is
nearer (the split point is the middle of the overlap).

Recognition (`score_segments`): one `choice` question per segment whose
options are the class descriptions, softmax over the options.

Everything loads from local directories with Hugging Face offline mode forced.
"""
from __future__ import annotations

import importlib
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import resolve_path
from ..offline import MissingAssetError, enforce_offline, require_local_dir
from .base import DecisionBackend, DecisionRequest, DecisionResult

UPSTREAM_REPO = "https://github.com/MCG-NJU/VideoJev"
TESTED_VERSIONS = {"transformers": "5.14.1"}


def asset_specs(cfg: dict) -> list[tuple[str, str, Path | None, dict]]:
    return [("model_path", "VideoJev-4B checkpoint (complete HF package)", resolve_path(cfg.get("model_path")),
             dict(must_contain=["config.json", "modeling_videojev.py", "processing_videojev.py",
                                "videojev_temporal.py", "videojev_video.py", "tokenizer.json", "*.safetensors"],
                  how="bash scripts/download_assets.sh videojev  (about 9.0 GB)"))]


def check_local_assets(cfg: dict) -> Path:
    """Validate the checkpoint directory without importing torch. Raises MissingAssetError."""
    (key, what, path, kw), = asset_specs(cfg)
    return require_local_dir(path, what, **kw)


def describe_settings(cfg: dict, model_path: Path) -> dict:
    """Score-affecting settings (the score-cache key); needs no torch."""
    with open(model_path / "config.json", encoding="utf-8") as fh:
        checkpoint_id = json.load(fh).get("checkpoint_id")
    d = {"name": "videojev_4b_local", "model": str(model_path), "checkpoint_id": checkpoint_id,
         "dtype": "bfloat16", "detection_fps": float(cfg.get("detection_fps", 4.0)),
         "chunk_s": float(cfg.get("chunk_s", 120.0)), "overlap_s": float(cfg.get("overlap_s", 20.0)),
         "context": int(cfg.get("context", 65536)),
         "recognition_fps": float(cfg.get("recognition_fps", 4.0)),
         "recognition_min_span_s": float(cfg.get("recognition_min_span_s", 2.0)),
         "recognition_context": int(cfg.get("recognition_context", 262144)),
         "recognition_query": cfg.get("recognition_query", "Which sports action is performed in this video?")}
    if cfg.get("lora_path"):      # fine-tuned weights are a different model: separate score caches
        lp = resolve_path(cfg["lora_path"])
        d["lora"] = f"{lp}|{lp.stat().st_size if lp.exists() else 0}"
    return d


# --------------------------------------------------------------------------- #
# pure helpers (no torch; unit-tested in tests/test_videojev.py)
# --------------------------------------------------------------------------- #
def plan_chunks(duration: float, chunk_s: float, overlap_s: float, step: float) -> list[tuple[float, float]]:
    """Overlapping [start, end) chunks covering [0, duration).

    Starts are multiples of `step` (one frame pair, 2 / fps), so the candidate
    times of every chunk fall on the same global grid.
    """
    if duration <= 0 or chunk_s <= 0 or step <= 0:
        raise ValueError("duration, chunk_s and step must be positive")
    if not 0 <= overlap_s < chunk_s:
        raise ValueError("need 0 <= overlap_s < chunk_s")
    if duration <= chunk_s:
        return [(0.0, float(duration))]
    hop = math.floor((chunk_s - overlap_s) / step + 1e-9) * step
    if hop <= 0:
        raise ValueError("chunk_s - overlap_s must be at least one frame pair")
    out, s = [], 0.0
    while True:
        e = min(s + chunk_s, float(duration))
        out.append((round(s, 6), e))
        if e >= duration:
            return out
        s += hop


def merge_chunks(chunks: Sequence[dict]) -> dict:
    """Stitch per-chunk candidate scores into one video-level sequence.

    Each chunk: {"start", "end", "centers" (absolute seconds), "probs" [n, Q],
    "logits" [n, Q]}. Inside an overlap, candidates before the overlap's
    midpoint come from the earlier chunk and the rest from the later one.
    """
    if not chunks:
        raise ValueError("no chunks")
    keep_c, keep_p, keep_l, owner = [], [], [], []
    for i, ch in enumerate(chunks):
        lo = -np.inf if i == 0 else 0.5 * (ch["start"] + chunks[i - 1]["end"])
        hi = np.inf if i == len(chunks) - 1 else 0.5 * (chunks[i + 1]["start"] + ch["end"])
        c = np.asarray(ch["centers"], np.float64)
        sel = (c >= lo) & (c < hi)
        keep_c.append(c[sel])
        keep_p.append(np.asarray(ch["probs"])[sel])
        keep_l.append(np.asarray(ch["logits"])[sel])
        owner.append(np.full(int(sel.sum()), i, np.int16))
    centers = np.concatenate(keep_c)
    if np.any(np.diff(centers) <= 0):
        raise RuntimeError("merged candidate times are not strictly increasing")
    return {"centers": centers, "probs": np.concatenate(keep_p).astype(np.float32),
            "logits": np.concatenate(keep_l).astype(np.float32), "chunk_index": np.concatenate(owner)}


def chunk_owner(centers: np.ndarray, chunks: np.ndarray) -> np.ndarray:
    """Index of the chunk that supplied each candidate (merge_chunks' midpoint rule)."""
    chunks = np.asarray(chunks, np.float64)
    bounds = 0.5 * (chunks[1:, 0] + chunks[:-1, 1])       # split points inside the overlaps
    return np.searchsorted(bounds, np.asarray(centers, np.float64), side="right")


def option_texts(descriptions: Sequence[str]) -> list[str]:
    """Choice options in the format of VideoJev's QA training data ("A. Pasta.")."""
    if len(descriptions) > 26:
        raise ValueError("at most 26 lettered options")
    out = []
    for i, d in enumerate(descriptions):
        d = d.strip()
        d = d[:1].upper() + d[1:]
        out.append(f"{chr(65 + i)}. {d if d.endswith('.') else d + '.'}")
    return out


def segment_frame_indices(times: np.ndarray, start: float, end: float, min_span: float,
                          duration: float) -> np.ndarray:
    """Indices of decoded frames inside a segment widened to `min_span` (at least two)."""
    mid = 0.5 * (start + end)
    half = 0.5 * max(end - start, min_span)
    s, e = max(0.0, mid - half), min(duration, mid + half)
    idx = np.where((times >= s) & (times < e))[0]
    if len(idx) < 2:          # very short segment: the two frames nearest its middle
        idx = np.sort(np.argsort(np.abs(times - mid), kind="stable")[:2])
    return idx


# --------------------------------------------------------------------------- #
class LocalVideoJevBackend(DecisionBackend):
    name = "videojev_4b_local"
    dense_video = True        # pipeline: score whole videos, not contact-sheet windows
    segment_choice = True     # pipeline: recognition through score_segments()

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model_path = check_local_assets(cfg)
        enforce_offline()
        try:
            import torch
        except ImportError as e:
            raise MissingAssetError(
                "PyTorch is not installed in this environment. VideoJev needs its own venv "
                "(.venv-videojev; see track_b/requirements-videojev.txt).") from e
        self.torch = torch
        self._check_versions()
        from transformers import AutoModel, AutoProcessor

        device = cfg.get("device", "cuda:0")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("videojev.device is CUDA but torch.cuda.is_available() is False")
        self.device = device
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(str(self.model_path), trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            str(self.model_path), trust_remote_code=True, dtype=torch.bfloat16, device_map={"": device},
            attn_implementation=cfg.get("attn_implementation", "flash_attention_2"))
        if cfg.get("lora_path"):          # LoRA + head fine-tuned by trackb.finetune.videojev_lora
            from ..finetune.videojev_lora import apply_lora_checkpoint
            apply_lora_checkpoint(self.model, resolve_path(cfg["lora_path"]))
        self.model.prepare_for_inference()
        self.load_time_s = time.perf_counter() - t0
        # the checkpoint's own inference modules (identical to third_party/VideoJev/videojev_hf)
        pkg = type(self.model).__module__.rsplit(".", 1)[0]
        self.up_proc = importlib.import_module(f"{pkg}.processing_videojev")
        self.up_temporal = importlib.import_module(f"{pkg}.videojev_temporal")
        self.up_video = importlib.import_module(f"{pkg}.videojev_video")
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize
        from transformers.video_utils import VideoMetadata
        self._smart_resize, self._VideoMetadata = smart_resize, VideoMetadata

        s = describe_settings(cfg, self.model_path)
        self.settings = s
        self.det_fps, self.chunk_s, self.overlap_s = s["detection_fps"], s["chunk_s"], s["overlap_s"]
        self.context = s["context"]
        self.rec_fps, self.rec_min_span = s["recognition_fps"], s["recognition_min_span_s"]
        self.rec_context, self.rec_query = s["recognition_context"], s["recognition_query"]
        self._decoded: tuple | None = None
        self._n_videos = self._n_chunks = self._n_segments = self._n_forwards = 0
        self._compute_s = self._decode_s = 0.0
        self._max_tokens = 0
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)

    def _check_versions(self) -> None:
        import warnings
        for mod, want in TESTED_VERSIONS.items():
            have = importlib.import_module(mod).__version__
            if have != want:
                warnings.warn(f"{mod} {have} installed; VideoJev's remote code was released for {want}.")

    def describe(self) -> dict:
        return dict(self.settings)

    def stats(self) -> dict:
        s = {"videos": self._n_videos, "chunks": self._n_chunks, "segments": self._n_segments,
             "forward_passes": self._n_forwards, "max_sequence_tokens": self._max_tokens,
             "compute_s": round(self._compute_s, 3), "decode_s": round(self._decode_s, 3),
             "load_s": round(self.load_time_s, 1)}
        if self.device.startswith("cuda"):
            s["peak_gpu_mem_gib"] = round(self.torch.cuda.max_memory_allocated(self.device) / 2 ** 30, 2)
        return s

    def score(self, req: DecisionRequest) -> DecisionResult:
        raise NotImplementedError("VideoJev scores whole videos (score_video_dense / score_segments), "
                                  "not contact sheets")

    # ------------------------------------------------------------------ #
    def _decode(self, path: Path, fps: float) -> dict:
        """All frames of a video on the exact fps grid (upstream reader), cached for the last video."""
        key = (str(path), float(fps))
        if self._decoded is not None and self._decoded[0] == key:
            return self._decoded[1]
        import av
        t0 = time.perf_counter()
        with av.open(str(path)) as container:     # duration exactly as upstream prepare_video reads it
            stream = container.streams.video[0]
            duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                        else container.duration / 1e6)
        sample = self.up_video.read_video(dict(video_path=str(path), duration=duration), fps, max_frames=None)
        self._decode_s += time.perf_counter() - t0
        self._decoded = (key, sample)
        return sample

    def _clip_inputs(self, frames: np.ndarray, fps: float, duration: float, context: int):
        """Upstream `prepare_video` for already decoded frames (times k / fps from 0)."""
        n, height, width, _ = frames.shape
        vp = self.processor.video_processor
        budget = context * 4 // 5

        def geometry(cap):
            h, w = self._smart_resize(n, height, width, temporal_factor=vp.temporal_patch_size,
                                      factor=vp.patch_size * vp.merge_size, min_pixels=vp.size["shortest_edge"],
                                      max_pixels=n * cap)
            return h, w, (n + 1) // 2 * (h // 32) * (w // 32)

        low, high = max(1024, math.ceil(vp.size["shortest_edge"] / n)), 640 * 640
        if geometry(low)[2] > budget:
            raise ValueError("clip cannot fit the context at minimum native resolution; lower chunk_s")
        while low < high:
            mid = (low + high + 1) // 2
            if geometry(mid)[2] <= budget:
                low = mid
            else:
                high = mid - 1
        meta = self._VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)))
        native = vp(videos=[frames], video_metadata=[meta], do_sample_frames=False,
                    size=dict(shortest_edge=vp.size["shortest_edge"], longest_edge=n * low), return_tensors="pt")
        grid = native["video_grid_thw"][0].tolist()
        times = np.arange(n, dtype=np.float64) / fps
        centers, bounds = self.up_temporal.pair_timeline(times, duration)
        record = dict(frames=n, fps=fps, grid_thw=grid, tokens=int(np.prod(grid)) // 4,
                      score_times=centers.tolist(), score_bounds=bounds.tolist(), sampled_duration=duration)
        return native["pixel_values_videos"], record

    def _run(self, frames: np.ndarray, fps: float, duration: float, questions: list[dict],
             context: int) -> tuple[list[np.ndarray], list[np.ndarray], dict, float]:
        """Logits and probabilities per question for one clip, plus its record and GPU time."""
        torch = self.torch
        pixels, record = self._clip_inputs(frames, fps, duration, context)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        logits, probs = [], []
        with torch.inference_mode():
            feats = self.model.encode_video(pixels, torch.tensor([record["grid_thw"]]))
            for batch, rows in self.up_proc.prepare_query_groups(self.processor, record, questions, context):
                self._max_tokens = max(self._max_tokens, int(batch["input_ids"].shape[1]))
                out = self.model(**batch, visual_features=feats)
                self._n_forwards += 1
                for i in range(len(rows)):
                    k = int(out.score_mask[i].sum())
                    logits.append(out.logits[i, :k].float().cpu().numpy())
                    probs.append(out.probabilities[i, :k].float().cpu().numpy())
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        self._compute_s += dt
        return logits, probs, record, dt

    # ------------------------------------------------------------------ #
    def score_video_dense(self, path: Path, queries: Sequence[str]) -> dict:
        """Per-candidate grounding probabilities [T x len(queries)] for a whole video."""
        sample = self._decode(path, self.det_fps)
        video, times, dur = sample["video"], np.asarray(sample["times"]), float(sample["sampled_duration"])
        step = 2.0 / self.det_fps
        chunks = []
        for c0, c1 in plan_chunks(dur, self.chunk_s, self.overlap_s, step):
            idx = np.where((times >= c0 - 1e-9) & (times < c1))[0]
            if abs(times[idx[0]] - c0) > 1e-6:
                raise RuntimeError(f"chunk start {c0} is not on the frame grid")
            qs = [{"id": f"q{j}", "task": "grounding", "query": q} for j, q in enumerate(queries)]
            logits, probs, record, dt = self._run(video[idx], self.det_fps, c1 - c0, qs, self.context)
            chunks.append({"start": c0, "end": c1, "centers": c0 + np.asarray(record["score_times"]),
                           "probs": np.stack(probs, 1), "logits": np.stack(logits, 1), "latency_s": dt,
                           "tokens": record["tokens"], "grid_thw": record["grid_thw"]})
            self._n_chunks += 1
        merged = merge_chunks(chunks)
        self._n_videos += 1
        lat = np.zeros(len(merged["centers"]), np.float32)
        for i, ch in enumerate(chunks):          # chunk time spread over the candidates it owns
            own = merged["chunk_index"] == i
            lat[own] = ch["latency_s"] / max(1, int(own.sum()))
        return {**merged, "stride": step, "sampled_duration": dur, "latency": lat,
                "chunks": np.array([[c["start"], c["end"], c["latency_s"], c["tokens"]] for c in chunks])}

    def score_video_gate(self, path: Path, descriptions: Sequence[str]) -> dict:
        """Class gate: one `choice` question ("which of the 20 actions?") per detection
        chunk, over the same frames, as its own forward pass so the grounding scores
        stay untouched. Softmax over the class options per chunk."""
        sample = self._decode(path, self.det_fps)
        video, times, dur = sample["video"], np.asarray(sample["times"]), float(sample["sampled_duration"])
        q = [{"id": "gate", "task": "choice", "query": self.rec_query, "options": option_texts(descriptions)}]
        chunks, probs, logits, lat = [], [], [], []
        for c0, c1 in plan_chunks(dur, self.chunk_s, self.overlap_s, 2.0 / self.det_fps):
            idx = np.where((times >= c0 - 1e-9) & (times < c1))[0]
            lg, pr, _, dt = self._run(video[idx], self.det_fps, c1 - c0, q, self.context)
            chunks.append((c0, c1))
            probs.append(pr[0])
            logits.append(lg[0])
            lat.append(dt)
        return {"chunks": np.array(chunks), "probs": np.stack(probs).astype(np.float32),
                "logits": np.stack(logits).astype(np.float32), "latency": np.array(lat, np.float32),
                "sampled_duration": dur}

    def score_segments(self, path: Path, segments: Sequence[tuple[float, float]],
                       descriptions: Sequence[str]) -> list[dict]:
        """Softmax over the class options for each (start, end) segment of one video."""
        sample = self._decode(path, self.rec_fps)
        video, times, dur = sample["video"], np.asarray(sample["times"]), float(sample["sampled_duration"])
        options = option_texts(descriptions)
        out = []
        for k, (s, e) in enumerate(segments):
            idx = segment_frame_indices(times, s, e, self.rec_min_span, dur)
            q = [{"id": f"s{k}", "task": "choice", "query": self.rec_query, "options": options}]
            logits, probs, record, dt = self._run(video[idx], self.rec_fps, len(idx) / self.rec_fps, q,
                                                  self.rec_context)
            self._n_segments += 1
            out.append({"probs": probs[0], "logits": logits[0], "latency_s": dt,
                        "frame_times": times[idx].round(3).tolist()})
        return out
