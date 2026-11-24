"""Recognition over supplied segments and window scoring over full videos."""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .backends.base import DecisionBackend, DecisionRequest
from .config import config_hash, resolve_path
from .contact_sheet import SheetSpec, build_contact_sheet
from .data import Dataset, SegmentSample
from .io_utils import append_jsonl, load_scores, read_jsonl, save_scores
from .questions import QuestionSet
from .windows import make_windows, segment_frame_times


def _log(msg: str) -> None:
    print(msg, flush=True)


def reorder(n: int, mode: str, key: str, keep: int | None = None) -> list[int]:
    """Tile order for the temporal-order ablations.

    ordered   chronological (the normal setting)
    reversed  last frame first
    shuffled  a fixed random permutation per request (seeded by its id)
    `keep` pins one index in place (the highlighted centre frame in detection),
    so only the context around it is reordered.
    """
    idx = list(range(n))
    if mode == "ordered":
        return idx
    free = [i for i in idx if i != keep]
    if mode == "reversed":
        free = free[::-1]
    elif mode == "shuffled":
        rng = np.random.default_rng(int(config_hash(key, n=8), 16))
        free = [free[i] for i in rng.permutation(len(free))]
    else:
        raise ValueError(f"frame order must be ordered | reversed | shuffled, got {mode!r}")
    out, it = [], iter(free)
    for i in idx:
        out.append(i if i == keep else next(it))
    return out


def _pack_features(feats: list[dict], keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {k: np.stack([f[k] for f in feats]).astype(np.float16) for k in keys}


class TrackBPipeline:
    def __init__(self, cfg: dict, backend: DecisionBackend, dataset: Dataset):
        self.cfg = cfg
        self.backend = backend
        self.dataset = dataset
        self.qset = QuestionSet(cfg["questions"])
        if self.qset.class_names != dataset.class_names:
            raise ValueError("question classes and dataset classes differ")
        self.rcfg = cfg.get("recognition", {})
        self.dcfg = cfg.get("detection", {})
        self.vcfg = cfg.get("video", {})
        self.sheet_rec = SheetSpec.from_dict(self.rcfg.get("contact_sheet"))
        self.sheet_det = SheetSpec.from_dict(self.dcfg.get("contact_sheet"))

    def _maybe_save_sheet(self, image, name: str) -> None:
        """Keep up to run.save_sheets example sheets per task (across CLI calls)."""
        limit = int(self.cfg.get("run", {}).get("save_sheets", 0))
        d = resolve_path(self.cfg["run"]["out_dir"]) / "sheets"
        prefix = name.split("_", 1)[0]
        if limit <= 0 or (d.is_dir() and len(list(d.glob(f"{prefix}_*.jpg"))) >= limit):
            return
        d.mkdir(parents=True, exist_ok=True)
        image.save(d / f"{name.replace('#', '_')}.jpg", quality=90)

    # ------------------------------------------------------------------ #
    # recognition: classify a supplied action segment
    # ------------------------------------------------------------------ #
    def recognition_requests(self, sample: SegmentSample, reader) -> DecisionRequest:
        r = self.rcfg
        n = int(r.get("n_frames", 9))
        times = segment_frame_times(sample.start, sample.end, n, r.get("sampling", "centered"),
                                    float(r.get("min_span_s", 0.0)), reader.info.duration)
        frames, actual = reader.get_frames(times)
        order = reorder(len(frames), r.get("frame_order", "ordered"), sample.sample_id)
        frames, actual = [frames[i] for i in order], [actual[i] for i in order]
        sheet, meta = build_contact_sheet(frames, actual, self.sheet_rec, None, time_origin=sample.start,
                                          check_order=r.get("frame_order", "ordered") == "ordered")
        ctx = self.qset.context("recognition", n_frames=n, rows=meta.rows, cols=meta.cols,
                                duration=sample.end - sample.start)
        return DecisionRequest(sample.sample_id, sheet, ctx, self.qset.questions("recognition"),
                               {"sheet": meta, "task": "recognition"})

    def run_recognition(self, samples: list[SegmentSample], out_path: Path) -> list[dict]:
        done = {row["sample_id"] for row in read_jsonl(out_path)}
        todo = [s for s in samples if s.sample_id not in done]
        _log(f"[recognition] {len(samples)} segments, {len(done)} already scored, {len(todo)} to go "
             f"-> {out_path}")
        by_vid: dict[str, list[SegmentSample]] = defaultdict(list)
        for s in todo:
            by_vid[s.video_id].append(s)
        bs = int(self.rcfg.get("batch_requests", 4))
        n_cls = self.qset.n_classes
        t0 = time.perf_counter()
        n_done = 0
        feat_dir = out_path.parent / (out_path.stem + "_features")
        want_feats = bool(getattr(self.backend, "want_features", False))
        for vid, ss in by_vid.items():
            if getattr(self.backend, "segment_choice", False):
                n_done += self._recognize_choice(vid, ss, out_path, bs)
                _log(f"  {n_done}/{len(todo)} segments  ({time.perf_counter() - t0:.0f}s)")
                continue
            reader = self.dataset.open(vid, self.vcfg)
            vid_feats: list[dict] = []
            vid_ids: list[str] = []
            try:
                for i in range(0, len(ss), bs):
                    chunk = ss[i:i + bs]
                    reqs = [self.recognition_requests(s, reader) for s in chunk]
                    for q in reqs[:1]:
                        self._maybe_save_sheet(q.image, f"rec_{q.request_id}")
                    results = self.backend.score_many(reqs)
                    rows = []
                    for s, rq, res in zip(chunk, reqs, results):
                        if want_feats:
                            vid_feats.append(res.extra["features"])
                            vid_ids.append(s.sample_id)
                        p = np.asarray(res.p_yes, np.float64)
                        pc = p[:n_cls]
                        pred = int(np.argmax(pc))
                        rows.append({
                            "sample_id": s.sample_id, "video_id": s.video_id,
                            "start": s.start, "end": s.end, "label": s.label,
                            "label_index": s.label_index, "pred_index": pred,
                            "pred": self.qset.class_names[pred], "p_yes": pc.round(6).tolist(),
                            "p_background": float(p[n_cls]) if len(p) > n_cls else None,
                            "frame_times": [round(t, 3) for t in rq.meta["sheet"].frame_times],
                            "latency_s": round(res.latency_s, 4), "backend": self.backend.name,
                        })
                    append_jsonl(out_path, rows)
                    n_done += len(rows)
            finally:
                reader.close()
            if want_feats and vid_feats:
                save_scores(feat_dir / f"{vid}.npz", sample_id=np.array(vid_ids),
                            **_pack_features(vid_feats, ("vis_tiles", "lm_img", "lm_last", "margin")))
            _log(f"  {n_done}/{len(todo)} segments  ({time.perf_counter() - t0:.0f}s)")
        return read_jsonl(out_path)

    def _video_path(self, video_id: str) -> Path:
        p = self.dataset.videos[video_id].path
        if p is None or not Path(p).exists():
            raise FileNotFoundError(f"{self.backend.name} reads video files; none found for {video_id} ({p})")
        return Path(p)

    def _recognize_choice(self, vid: str, ss: list[SegmentSample], out_path: Path, bs: int) -> int:
        """Backends that read the video itself and answer one multiple-choice question
        per segment (options = class descriptions). `p_yes` then holds the softmax
        over the classes, so argmax / top-k work as for the per-class questions."""
        path = self._video_path(vid)
        descriptions = self.qset.descriptions()
        for i in range(0, len(ss), bs):
            chunk = ss[i:i + bs]
            res = self.backend.score_segments(path, [(s.start, s.end) for s in chunk], descriptions)
            rows = []
            for s, r in zip(chunk, res):
                pc = np.asarray(r["probs"], np.float64)
                pred = int(np.argmax(pc))
                rows.append({
                    "sample_id": s.sample_id, "video_id": s.video_id, "start": s.start, "end": s.end,
                    "label": s.label, "label_index": s.label_index, "pred_index": pred,
                    "pred": self.qset.class_names[pred], "p_yes": pc.round(6).tolist(),
                    "logits": np.round(r["logits"], 4).tolist(), "p_background": None,
                    "frame_times": r["frame_times"], "latency_s": round(r["latency_s"], 4),
                    "backend": self.backend.name,
                })
            append_jsonl(out_path, rows)
        return len(ss)

    # ------------------------------------------------------------------ #
    # detection: score sliding windows over a full untrimmed video
    # ------------------------------------------------------------------ #
    def detection_cache_key(self) -> str:
        d = {k: v for k, v in self.dcfg.items() if k not in ("batch_requests",)}
        return config_hash(self.backend.describe(), [q.text for q in self.qset.questions("detection")],
                           self.qset.contexts["detection"], d,
                           {"short_side": self.vcfg.get("short_side", 256)})

    def scores_dir(self) -> Path:
        base = resolve_path(self.cfg["run"].get("scores_dir") or (Path(self.cfg["run"]["out_dir"]) / "scores"))
        return base / f"{self.backend.name}_{self.detection_cache_key()}"

    def score_video(self, video_id: str, overwrite: bool = False) -> Path:
        path = self.scores_dir() / f"{video_id}.npz"
        fpath = self.scores_dir() / "features" / f"{video_id}.npz"
        want_feats = bool(getattr(self.backend, "want_features", False))
        if path.exists() and not overwrite and (fpath.exists() or not want_feats):
            return path
        if getattr(self.backend, "dense_video", False):
            return self._score_video_dense(video_id, path)
        d = self.dcfg
        reader = self.dataset.open(video_id, self.vcfg)
        try:
            duration = reader.info.duration
            windows = make_windows(duration, float(d.get("stride_s", 1.0)), float(d.get("span_s", 8.0)),
                                   int(d.get("n_frames", 9)), d.get("offset_s"), d.get("edge_mode", "clamp"))
            if not windows:
                raise RuntimeError(f"{video_id}: no windows (duration {duration:.2f}s)")
            all_t = np.unique(np.round(np.concatenate([w.frame_times for w in windows]), 4))
            frames, actual = reader.get_frames(all_t)
        finally:
            reader.close()
        lookup = {float(t): (f, float(a)) for t, f, a in zip(all_t, frames, actual)}
        questions = self.qset.questions("detection")
        probs = np.zeros((len(windows), len(questions)), np.float32)
        lat = np.zeros(len(windows), np.float32)
        feats: list[dict] = []
        corder = d.get("context_order", "ordered")
        bs = int(d.get("batch_requests", 8))
        t0 = time.perf_counter()
        for i in range(0, len(windows), bs):
            reqs = []
            for w in windows[i:i + bs]:
                fr, at = zip(*(lookup[float(t)] for t in np.round(w.frame_times, 4)))
                order = reorder(len(fr), corder, f"{video_id}@{w.center:.3f}", keep=w.center_frame)
                fr, at = [fr[j] for j in order], [at[j] for j in order]
                sheet, meta = build_contact_sheet(list(fr), list(at), self.sheet_det, w.center_frame,
                                                  time_origin=w.center, check_order=corder == "ordered")
                ctx = self.qset.context("detection", n_frames=len(fr), rows=meta.rows, cols=meta.cols,
                                        span=float(d.get("span_s", 8.0)),
                                        center_index=w.center_frame + 1, center_time=w.center)
                reqs.append(DecisionRequest(f"{video_id}@{w.center:.3f}", sheet, ctx, questions,
                                            {"sheet": meta, "task": "detection", "window": w}))
            mid = len(windows) // 2
            if i <= mid < i + bs:      # a mid-video example, away from clamped edges
                self._maybe_save_sheet(reqs[mid - i].image, f"det_{video_id}_t{windows[mid].center:.1f}s")
            for k, (rq, res) in enumerate(zip(reqs, self.backend.score_many(reqs))):
                probs[i + k] = res.p_yes
                lat[i + k] = res.latency_s
                if want_feats:
                    f = res.extra["features"]
                    c = rq.meta["window"].center_frame
                    feats.append({"vis_center": f["vis_tiles"][c], "vis_mean": f["vis_tiles"].mean(0),
                                  "lm_img": f["lm_img"], "lm_last": f["lm_last"], "margin": f["margin"]})
        n_cls = self.qset.n_classes
        save_scores(path,
                    video_id=np.array(video_id), centers=np.array([w.center for w in windows]),
                    probs=probs[:, :n_cls],
                    bg_probs=probs[:, n_cls] if probs.shape[1] > n_cls else np.zeros(0, np.float32),
                    class_names=np.array(self.qset.class_names), duration=np.array(duration),
                    stride=np.array(float(d.get("stride_s", 1.0))), latency=lat,
                    backend=np.array(self.backend.name))
        if want_feats:
            save_scores(fpath, centers=np.array([w.center for w in windows]),
                        **_pack_features(feats, ("vis_center", "vis_mean", "lm_img", "lm_last", "margin")))
        _log(f"  {video_id}: {len(windows)} windows, {duration:.1f}s video, "
             f"{time.perf_counter() - t0:.1f}s")
        return path

    def _score_video_dense(self, video_id: str, path: Path) -> Path:
        """Backends that read the whole video and score every class at each of their
        own candidate times (uniform stride), instead of one contact sheet per window."""
        reader = self.dataset.open(video_id, self.vcfg)
        duration = reader.info.duration          # same duration source as the window backends
        reader.close()
        questions = self.qset.questions("detection")
        t0 = time.perf_counter()
        out = self.backend.score_video_dense(self._video_path(video_id), [q.text for q in questions])
        n_cls = self.qset.n_classes
        probs = out["probs"]
        save_scores(path,
                    video_id=np.array(video_id), centers=out["centers"], probs=probs[:, :n_cls],
                    bg_probs=probs[:, n_cls] if probs.shape[1] > n_cls else np.zeros(0, np.float32),
                    class_names=np.array(self.qset.class_names), duration=np.array(duration),
                    stride=np.array(float(out["stride"])), latency=out["latency"],
                    backend=np.array(self.backend.name), logits=out["logits"],
                    chunks=out["chunks"], sampled_duration=np.array(out["sampled_duration"]))
        _log(f"  {video_id}: {len(out['centers'])} candidates in {len(out['chunks'])} chunk(s), "
             f"{duration:.1f}s video, {time.perf_counter() - t0:.1f}s")
        return path

    def gate_dir(self) -> Path:
        """Class-gate cache, next to the detection scores it gates."""
        return self.scores_dir() / f"gate_{config_hash(self.backend.describe(), self.qset.descriptions(), n=8)}"

    def score_gate(self, video_id: str, overwrite: bool = False) -> Path:
        """One multiple-choice class question per detection chunk (backends with
        `score_video_gate`); used by the optional class gate in aggregation."""
        path = self.gate_dir() / f"{video_id}.npz"
        if path.exists() and not overwrite:
            return path
        t0 = time.perf_counter()
        out = self.backend.score_video_gate(self._video_path(video_id), self.qset.descriptions())
        save_scores(path, video_id=np.array(video_id), chunks=out["chunks"], probs=out["probs"],
                    logits=out["logits"], latency=out["latency"], class_names=np.array(self.qset.class_names),
                    sampled_duration=np.array(out["sampled_duration"]), backend=np.array(self.backend.name))
        top = [self.qset.class_names[i] for i in out["probs"].argmax(1)]
        _log(f"  {video_id}: gate over {len(out['chunks'])} chunk(s) -> {top}  ({time.perf_counter() - t0:.1f}s)")
        return path

    def score_videos(self, video_ids: list[str], overwrite: bool = False) -> list[Path]:
        out_dir = self.scores_dir()
        _log(f"[detection] scoring {len(video_ids)} videos -> {out_dir}")
        paths = []
        for k, v in enumerate(video_ids):
            paths.append(self.score_video(v, overwrite))
            if (k + 1) % 10 == 0:
                _log(f"  {k + 1}/{len(video_ids)} videos")
        return paths


def load_video_scores(path: Path) -> dict:
    z = load_scores(path)
    return {
        "video_id": str(z["video_id"]), "centers": z["centers"], "probs": z["probs"],
        "bg_probs": z["bg_probs"] if z["bg_probs"].size else None,
        "class_names": [str(c) for c in z["class_names"]], "duration": float(z["duration"]),
        "stride": float(z["stride"]), "latency": z["latency"], "backend": str(z["backend"]),
    }
