"""Recognition baseline: linear and RBF SVMs on pooled I3D features (proposal 2.3).

Each annotated action instance becomes one trimmed segment. Its I3D features
are pooled over the time steps whose clip centres fall inside the ground-truth
interval (segment boundaries are given, so this measures how well the features
separate classes, not detection). Recognition is reported separately from
detection.

Protocol
  * Training pool = the 200 validation videos (train + dev); test = 213 test videos.
  * Hyper-parameters (normaliser, C, gamma, PCA dims) are chosen by GroupKFold over the
    training pool, grouped by source video, so segments of one video never sit
    on both sides of a fold. Scaling and PCA are fit inside each training fold
    (sklearn Pipeline), never on held-out data.
  * The selected model is refit on the whole pool and evaluated once on test.
  * Single-label segments: THUMOS marks CliffDiving instances also as Diving.
    With --label-policy single (default) a segment is dropped if it overlaps an
    instance of another class with tIoU >= 0.5; counts are reported.

Feature time alignment follows ActionFormer: step i covers frames
[4i, 4i+16), centre (4i + 8) / fps seconds.

    python -m tracka.svm_baseline                         # all pools x streams
    python -m tracka.svm_baseline --pool mean --stream both --models linear
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from .paths import FEATS, RESULTS, TRACKA_JSON

FEAT_STRIDE, NUM_FRAMES = 4, 16
STREAMS = {"rgb": slice(0, 1024), "flow": slice(1024, 2048), "both": slice(0, 2048)}
POOLS = ("mean", "max", "meanmax", "meanstd")


def tiou(a, b) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def segment_steps(seg, fps: float, T: int) -> np.ndarray:
    centers = (np.arange(T) * FEAT_STRIDE + NUM_FRAMES / 2) / fps
    idx = np.where((centers >= seg[0]) & (centers <= seg[1]))[0]
    if idx.size == 0:  # very short or out-of-range segment: nearest step
        mid = np.clip(0.5 * (seg[0] + seg[1]), centers[0], centers[-1])
        idx = np.array([int(np.argmin(np.abs(centers - mid)))])
    return idx


def pool(x: np.ndarray, how: str) -> np.ndarray:
    if how == "mean":
        return x.mean(0)
    if how == "max":
        return x.max(0)
    if how == "meanmax":
        return np.concatenate([x.mean(0), x.max(0)])
    if how == "meanstd":
        return np.concatenate([x.mean(0), x.std(0)])
    raise ValueError(how)


def collect_segments(json_file: Path, feats: Path, label_policy: str = "single"):
    """Rows: dict(video, subset, label, segment, steps) + a feature cache per video."""
    db = json.loads(Path(json_file).read_text())["database"]
    rows, dropped, cache = [], 0, {}
    for vid, rec in db.items():
        anns = rec["annotations"]
        if not anns:
            continue
        f = Path(feats) / f"{vid}.npy"
        if not f.exists():
            continue
        x = np.load(f)
        cache[vid] = x
        seen = set()
        for a in anns:
            key = (a["label"], round(a["segment"][0], 2), round(a["segment"][1], 2))
            if key in seen:  # exact duplicate annotation
                continue
            seen.add(key)
            if label_policy == "single" and any(
                    b["label"] != a["label"] and tiou(a["segment"], b["segment"]) >= 0.5 for b in anns):
                dropped += 1
                continue
            rows.append({"video": vid, "subset": rec["subset"], "label": a["label"],
                         "segment": a["segment"],
                         "steps": segment_steps(a["segment"], rec["fps"], x.shape[0])})
    return rows, cache, dropped


def build_matrix(rows, cache, how: str, stream: str) -> np.ndarray:
    s = STREAMS[stream]
    return np.stack([pool(cache[r["video"]][r["steps"]][:, s], how) for r in rows]).astype(np.float32)


def _rbf_svc():
    from sklearn.svm import SVC

    class ScaledGammaSVC(SVC):
        """RBF SVC with gamma = gamma_mult * sklearn's 'scale' value, 1 / (n_features * X.var()),
        computed on the (training-fold) input. Works for any normalisation / PCA width."""

        def __init__(self, C=1.0, gamma_mult=1.0):
            super().__init__(C=C, kernel="rbf")
            self.gamma_mult = gamma_mult

        def fit(self, X, y, sample_weight=None):
            self.gamma = self.gamma_mult / (X.shape[1] * max(float(X.var()), 1e-12))
            return super().fit(X, y, sample_weight)

    return ScaledGammaSVC


def model_grid(kind: str, pca_dims, n_in: int, scalers=("standard", "l2")):
    """Pipelines over normaliser x PCA width x SVM hyper-parameters.

    standard: per-dimension z-score; l2: per-sample unit norm (keeps the relative
    scale of dimensions, which matters when many dimensions carry little signal)."""
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler
    from sklearn.svm import LinearSVC

    SVC = _rbf_svc()
    for sc, d in itertools.product(scalers, pca_dims):
        if d and d >= n_in:
            continue
        steps = [("scale", StandardScaler() if sc == "standard" else Normalizer())]
        if d:
            steps.append(("pca", PCA(n_components=d, random_state=0)))
        if kind == "linear":
            # large C barely changes a linear SVM on 2k-dim features but needs
            # tens of thousands of dual iterations; cap the solver instead
            for C in (0.001, 0.01, 0.1, 1.0):
                yield {"scaler": sc, "pca": d, "C": C}, Pipeline(
                    steps + [("svm", LinearSVC(C=C, max_iter=3000, tol=1e-3))])
        else:
            for C, mult in itertools.product((1.0, 10.0, 100.0), (0.3, 1.0, 3.0)):
                yield {"scaler": sc, "pca": d, "C": C, "gamma_x_scale": mult}, Pipeline(
                    steps + [("svm", SVC(C=C, gamma_mult=mult))])


def run(json_file=TRACKA_JSON, feats=FEATS, out=RESULTS / "svm", pools=POOLS,
        streams=("rgb", "flow", "both"), models=("linear", "rbf"), pca_dims=(0, 64, 256),
        folds=5, label_policy="single", seed=0, n_jobs=16):
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import GroupKFold
    from joblib import Parallel, delayed

    def fold_acc(est, X, y, tr, va):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # ConvergenceWarning from the capped solver
            return accuracy_score(y[va], clone(est).fit(X[tr], y[tr]).predict(X[va]))

    rows, cache, dropped = collect_segments(json_file, feats, label_policy)
    pool_mask = np.array([r["subset"] in ("train", "dev", "validation") for r in rows])
    test_mask = np.array([r["subset"] == "test" for r in rows])
    classes = sorted({r["label"] for r in rows})
    y = np.array([classes.index(r["label"]) for r in rows])
    groups = np.array([r["video"] for r in rows])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"segments": {"pool": int(pool_mask.sum()), "test": int(test_mask.sum()),
                            "dropped_multilabel": dropped, "label_policy": label_policy},
               "classes": classes, "folds": folds, "results": []}
    cv = GroupKFold(n_splits=folds)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(pool_mask.sum())  # GroupKFold is deterministic; shuffle rows once
    Xi_pool = np.where(pool_mask)[0][perm]
    for how, stream, kind in itertools.product(pools, streams, models):
        X = build_matrix(rows, cache, how, stream)
        Xp, yp, gp = X[Xi_pool], y[Xi_pool], groups[Xi_pool]
        best, t0 = None, time.time()
        grid = list(model_grid(kind, pca_dims, Xp.shape[1]))
        splits = list(cv.split(Xp, yp, gp))
        accs = Parallel(n_jobs=n_jobs)(delayed(fold_acc)(est, Xp, yp, tr, va)
                                       for _, est in grid for tr, va in splits)
        accs = np.array(accs).reshape(len(grid), len(splits))
        for (params, est), a in zip(grid, accs):  # first best wins ties (grid order)
            score = float(a.mean())
            if best is None or score > best[0]:
                best = (score, float(a.std()), params, est)
        cv_acc, cv_std, params, est = best
        final = clone(est).fit(Xp, yp)
        pred = final.predict(X[test_mask])
        yt = y[test_mask]
        per_class = {c: float((pred[yt == i] == i).mean()) if (yt == i).any() else None
                     for i, c in enumerate(classes)}
        r = {"pool": how, "stream": stream, "model": kind, "best_params": params,
             "cv_acc": cv_acc, "cv_std": cv_std, "test_acc": float(accuracy_score(yt, pred)),
             "test_macro_f1": float(f1_score(yt, pred, average="macro")),
             "test_per_class_acc": per_class,
             "confusion": confusion_matrix(yt, pred, labels=range(len(classes))).tolist(),
             "seconds": time.time() - t0}
        summary["results"].append(r)
        print(f"{how:8s} {stream:5s} {kind:6s} cv {100 * cv_acc:5.1f}±{100 * cv_std:.1f}  "
              f"test {100 * r['test_acc']:5.1f}  f1 {100 * r['test_macro_f1']:5.1f}  {params}", flush=True)
        (out / "svm_results.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, default=TRACKA_JSON)
    ap.add_argument("--feats", type=Path, default=FEATS)
    ap.add_argument("--out", type=Path, default=RESULTS / "svm")
    ap.add_argument("--pool", nargs="+", default=list(POOLS), choices=POOLS)
    ap.add_argument("--stream", nargs="+", default=["rgb", "flow", "both"], choices=list(STREAMS))
    ap.add_argument("--models", nargs="+", default=["linear", "rbf"], choices=["linear", "rbf"])
    ap.add_argument("--pca", nargs="+", type=int, default=[0, 64, 256], help="0 = no PCA")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--label-policy", default="single", choices=["single", "all"])
    ap.add_argument("--n-jobs", type=int, default=16)
    a = ap.parse_args(argv)
    run(a.json, a.feats, a.out, a.pool, a.stream, a.models, a.pca, a.folds, a.label_policy,
        n_jobs=a.n_jobs)


if __name__ == "__main__":
    main()
