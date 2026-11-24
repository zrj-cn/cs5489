"""Recognition heads on VideoJev's frozen 20-option choice logits (CPU; reads caches).

Same protocol as the Visual Jev heads on 20 margins (probe_recognition.py): train pool =
the 160 train + 40 dev videos' segments, hyper-parameters by 5-fold video-grouped CV,
the chosen setting refit on the whole pool and scored once on test. Classifiers:
multinomial logistic regression, linear SVM, RBF SVM, k-NN, each after standardisation.

    python -m trackb.analysis.videojev_rec_heads

Output: results/trackb/tables/videojev_rec_heads.json
"""
from __future__ import annotations

import glob

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from ..config import resolve_path
from pathlib import Path

from ..io_utils import read_jsonl, write_json
from .style import TAB_DIR

RUN = "runs/thumos14_videojev"
GRID = {"logreg": ("C", [0.01, 0.1, 1.0, 10.0]), "linear_svm": ("C", [0.001, 0.01, 0.1, 1.0]),
        "rbf_svm": ("C", [0.1, 1.0, 10.0]), "knn": ("k", [5, 15, 31])}


def load(split: str):
    files = sorted(glob.glob(str(resolve_path(f"{RUN}/recognition_{split}_videojev_4b_local_shard*.jsonl"))))
    rows = {r["sample_id"]: r for f in files for r in read_jsonl(Path(f))}
    rows = [rows[k] for k in sorted(rows)]
    return (np.array([r["logits"] for r in rows], np.float32), np.array([r["label_index"] for r in rows]),
            np.array([r["video_id"] for r in rows]))


def make(kind: str, p):
    clf = {"logreg": lambda: LogisticRegression(C=p, max_iter=2000),
           "linear_svm": lambda: LinearSVC(C=p, max_iter=20000),
           "rbf_svm": lambda: SVC(C=p, kernel="rbf"),
           "knn": lambda: KNeighborsClassifier(p, metric="cosine", weights="distance")}[kind]()
    return make_pipeline(StandardScaler(), clf)


def main() -> None:
    Xa, ya, ga = load("train")
    Xb, yb, gb = load("dev")
    Xt, yt, _ = load("test")
    X, y, g = np.concatenate([Xa, Xb]), np.concatenate([ya, yb]), np.concatenate([ga, gb])
    print(f"train pool {len(y)} segments ({len(set(g))} videos), test {len(yt)}", flush=True)
    zs = float((X.argmax(1) == y).mean())
    out = {"n_train_pool": len(y), "n_test": len(yt), "zero_shot_argmax": {"train_pool": zs,
           "test": float((Xt.argmax(1) == yt).mean())}, "classifiers": {}}
    folds = list(GroupKFold(5).split(X, y, g))
    for kind, (_, vals) in GRID.items():
        rows = []
        for v in vals:
            accs = [float((make(kind, v).fit(X[a], y[a]).predict(X[b]) == y[b]).mean()) for a, b in folds]
            rows.append({"param": v, "cv_acc": float(np.mean(accs)), "cv_std": float(np.std(accs))})
        best = max(rows, key=lambda r: r["cv_acc"])
        pred = make(kind, best["param"]).fit(X, y).predict(Xt)
        out["classifiers"][kind] = {"search": rows, "best": best, "test_acc": float((pred == yt).mean())}
        print(f"{kind:11s} best {best['param']}: CV {best['cv_acc']:.4f} ± {best['cv_std']:.4f}, "
              f"test {out['classifiers'][kind]['test_acc']:.4f}", flush=True)
    sel = max(out["classifiers"], key=lambda k: out["classifiers"][k]["best"]["cv_acc"])
    out["selected_by_cv"] = sel
    print(f"zero-shot argmax: pool {zs:.4f}, test {out['zero_shot_argmax']['test']:.4f}; selected by CV: {sel} "
          f"-> test {out['classifiers'][sel]['test_acc']:.4f}", flush=True)
    write_json(TAB_DIR / "videojev_rec_heads.json", out)


if __name__ == "__main__":
    main()
