"""Learned recognition heads on frozen Visual Jev representations.

    python -m trackb.analysis.probe_recognition --run runs/exp/rec_main/vj --backend visual_jev_local

The zero-shot system answers one yes/no question per class. Here the same
frozen model is used as a feature extractor and light classifiers are trained
on the 200-video train pool:

  * representations: see features.REC_FEATURES
  * classifiers: multinomial logistic regression, linear SVM, RBF-kernel SVM,
    k-nearest neighbours (cosine), each after standardisation and optional PCA
  * model selection: 5-fold GroupKFold over videos on the train pool (segments
    of one video never sit on both sides of a split); the selected setting is
    refit on the whole train pool and evaluated once on the 3358 test segments
  * PCA dimension sweep, k-means clustering (NMI / ARI against the classes),
    and 2-D embeddings for the DimRed / clustering analysis
Outputs results/trackb/tables/probe_recognition*.{json,md} and figures.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC, LinearSVC

from ..config import resolve_path
from ..io_utils import write_json
from ..data.thumos14 import THUMOS14_CLASSES
from . import style
from .features import REC_FEATURES, load_recognition, recognition_features
from .style import INK2, MUTED, SERIES, TAB_DIR, plt

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CLASSIFIERS = {
    "logreg": (LogisticRegression(max_iter=2000), {"clf__C": [0.01, 0.1, 1.0]}),
    "linsvm": (LinearSVC(dual=False, max_iter=5000), {"clf__C": [0.001, 0.01, 0.1]}),
    "rbfsvm": (SVC(kernel="rbf", gamma="scale"), {"clf__C": [1.0, 10.0]}),
    "knn": (KNeighborsClassifier(metric="cosine", weights="distance"), {"clf__n_neighbors": [5, 15]}),
}
CLF_LABEL = {"logreg": "logistic regression", "linsvm": "linear SVM", "rbfsvm": "RBF SVM", "knn": "k-NN (cosine)"}
FEAT_LABEL = {"pyes": "zero-shot margins (20-d)", "vis_mean": "vision, tile mean", "vis_meanstd": "vision, mean+std",
              "vis_tdiff": "vision, mean+|temporal diff|", "vis_concat": "vision, ordered concat",
              "lm_img": "LM, image-token mean", "lm_last": "LM, last prefix token",
              "lm_last+pyes": "LM last token + margins"}


def pipeline(clf, dim: int, pca_choices) -> tuple[Pipeline, dict]:
    est, grid = CLASSIFIERS[clf]
    grid = dict(grid)
    pcs = [p for p in pca_choices if p is None or p < dim]
    grid["pca"] = [PCA(p, svd_solver="randomized", random_state=0) if p else "passthrough" for p in pcs]
    return Pipeline([("scale", StandardScaler()), ("pca", "passthrough"), ("clf", clone(est))]), grid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/exp/rec_main/vj", help="folder with recognition_{split}_* outputs")
    ap.add_argument("--backend", default="visual_jev_local")
    ap.add_argument("--train-splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--features", nargs="+", default=REC_FEATURES)
    ap.add_argument("--classifiers", nargs="+", default=list(CLASSIFIERS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tag", default="vj")
    ap.add_argument("--skip-analysis", action="store_true", help="only the classifier grid")
    ap.add_argument("--replot", action="store_true", help="redraw the grid figure from the saved json")
    a = ap.parse_args()
    run = resolve_path(a.run)
    style.setup()
    if a.replot:
        saved = json.loads((TAB_DIR / f"probe_recognition_{a.tag}.json").read_text())
        feats = list(dict.fromkeys(r["feature"] for r in saved["grid"]))
        clfs = list(dict.fromkeys(r["classifier"] for r in saved["grid"]))
        plot_grid(saved["grid"], saved["zero_shot"], feats, clfs, a.tag)
        return

    parts = [load_recognition(run, s, a.backend) for s in a.train_splits]
    tr = {"y": np.concatenate([p["y"] for p in parts]), "groups": np.concatenate([p["groups"] for p in parts]),
          "p_yes": np.concatenate([p["p_yes"] for p in parts]),
          "raw": {k: np.concatenate([p["raw"][k] for p in parts]) for k in parts[0]["raw"]}}
    te = load_recognition(run, a.test_split, a.backend)
    print(f"train pool: {len(tr['y'])} segments from {len(set(tr['groups']))} videos; "
          f"test: {len(te['y'])} segments")
    cv = GroupKFold(n_splits=a.folds)
    folds = list(cv.split(tr["y"], tr["y"], tr["groups"]))

    # zero-shot reference, evaluated on the same folds
    zs_fold = [float((tr["p_yes"][te_i].argmax(1) == tr["y"][te_i]).mean()) for _, te_i in folds]
    results = {"zero_shot": {"cv_mean": float(np.mean(zs_fold)), "cv_std": float(np.std(zs_fold)),
                             "test_acc": float((te["p_yes"].argmax(1) == te["y"]).mean())}}
    print(f"zero-shot argmax P(yes): CV {np.mean(zs_fold):.4f}  test {results['zero_shot']['test_acc']:.4f}")

    grid_rows = []
    for fname in a.features:
        Xtr = recognition_features(tr["raw"], fname)
        Xte = recognition_features(te["raw"], fname)
        for cname in a.classifiers:
            t0 = time.perf_counter()
            pcas = [None] if Xtr.shape[1] <= 64 else ([256] if Xtr.shape[1] > 6000 else [None, 256])
            if cname in ("linsvm", "rbfsvm", "knn") and Xtr.shape[1] > 64:
                pcas = [256]
            pipe, grid = pipeline(cname, Xtr.shape[1], pcas)
            gs = GridSearchCV(pipe, grid, cv=folds, n_jobs=a.jobs, scoring="accuracy", refit=True)
            gs.fit(Xtr, tr["y"])
            i = gs.best_index_
            fold_scores = [gs.cv_results_[f"split{k}_test_score"][i] for k in range(a.folds)]
            pred = gs.predict(Xte)
            acc = float((pred == te["y"]).mean())
            bp = {k: (str(v.n_components) if isinstance(v, PCA) else v) for k, v in gs.best_params_.items()}
            row = {"feature": fname, "classifier": cname, "dim": int(Xtr.shape[1]), "best_params": bp,
                   "cv_mean": float(np.mean(fold_scores)), "cv_std": float(np.std(fold_scores)),
                   "test_acc": acc, "fit_s": round(time.perf_counter() - t0, 1)}
            grid_rows.append(row)
            print(f"  {fname:13s} {cname:7s} CV {row['cv_mean']:.4f}+-{row['cv_std']:.4f}  "
                  f"test {acc:.4f}  {bp}  ({row['fit_s']}s)", flush=True)
            if fname == "lm_last+pyes" or (fname, cname) == ("lm_last", "logreg"):
                results.setdefault("test_predictions", {})[f"{fname}|{cname}"] = pred.tolist()
    results["grid"] = grid_rows
    best = max(grid_rows, key=lambda r: r["cv_mean"])
    results["selected_by_cv"] = best
    print(f"selected by CV: {best['feature']} + {best['classifier']}: CV {best['cv_mean']:.4f}, "
          f"test {best['test_acc']:.4f}")
    write_json(TAB_DIR / f"probe_recognition_{a.tag}.json", results)

    # markdown table: CV accuracy (test accuracy) per feature x classifier
    lines = ["| Representation | dim | " + " | ".join(CLF_LABEL[c] for c in a.classifiers) + " |",
             "|---|---|" + "---|" * len(a.classifiers)]
    for fname in a.features:
        cells = []
        for c in a.classifiers:
            r = next(r for r in grid_rows if r["feature"] == fname and r["classifier"] == c)
            cells.append(f"{r['cv_mean']:.3f} ± {r['cv_std']:.3f} ({r['test_acc']:.3f})")
        dim = next(r["dim"] for r in grid_rows if r["feature"] == fname)
        lines.append(f"| {FEAT_LABEL.get(fname, fname)} | {dim} | " + " | ".join(cells) + " |")
    lines.append(f"| zero-shot argmax (no training) | - | {results['zero_shot']['cv_mean']:.3f} ± "
                 f"{results['zero_shot']['cv_std']:.3f} ({results['zero_shot']['test_acc']:.3f}) |" +
                 " |" * (len(a.classifiers) - 1))
    (TAB_DIR / f"probe_recognition_{a.tag}.md").write_text(
        "Cells: 5-fold video-grouped CV accuracy on the train pool ± fold std (test accuracy of the "
        "setting refit on the whole train pool).\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    plot_grid(grid_rows, results["zero_shot"], a.features, a.classifiers, a.tag)
    if a.replot:
        return
    if not a.skip_analysis:
        analysis(tr, te, folds, a.tag, a.jobs)


def plot_grid(rows, zs, feats, clfs, tag):
    """Dot plot (the axis does not start at zero, so no bars): test accuracy of the
    CV-selected setting per representation x classifier, CV mean +- std as a whisker."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / len(clfs)
    x = np.arange(len(feats))
    for j, c in enumerate(clfs):
        cv = [next(r for r in rows if r["feature"] == f and r["classifier"] == c) for f in feats]
        xs = x + (j - (len(clfs) - 1) / 2) * w
        ax.vlines(xs, [r["cv_mean"] - r["cv_std"] for r in cv], [r["cv_mean"] + r["cv_std"] for r in cv],
                  color=SERIES[j], lw=1.2, alpha=0.45)
        ax.plot(xs, [r["cv_mean"] for r in cv], "_", color=SERIES[j], ms=9, mew=1.5)
        ax.plot(xs, [r["test_acc"] for r in cv], "o", color=SERIES[j], ms=7, mec=style.SURFACE, mew=1.5,
                label=CLF_LABEL[c], ls="none")
    ax.axhline(zs["test_acc"], color=INK2, ls="--", lw=1.2)
    ax.text(-0.45, zs["test_acc"] - 0.004, f"zero-shot P(yes) argmax {zs['test_acc']:.3f}", ha="left", va="top",
            fontsize=8, color=INK2)
    ax.set_xticks(x, [FEAT_LABEL.get(f, f) for f in feats], rotation=25, ha="right")
    ax.set_ylabel("accuracy")
    ax.set_title("Recognition heads on frozen features: dots = test (3358 segments), "
                 "dash + whisker = grouped 5-fold CV mean ± std", fontsize=10, pad=26)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    style.save(fig, f"probe_recognition_{tag}")


def analysis(tr, te, folds, tag, jobs):
    """PCA sweep, k-means clustering and 2-D embeddings."""
    out = {}
    # 1. accuracy vs PCA dimension (logistic regression, CV on the train pool)
    dims = [2, 8, 16, 32, 64, 128, 256, 512, None]
    sweep = {}
    for fname in ["vis_mean", "lm_img", "lm_last"]:
        X = recognition_features(tr["raw"], fname)
        evr = PCA(min(512, X.shape[1]), svd_solver="randomized", random_state=0).fit(
            StandardScaler().fit_transform(X)).explained_variance_ratio_
        accs = []
        for d in dims:
            pipe = Pipeline([("scale", StandardScaler()),
                             ("pca", PCA(d, svd_solver="randomized", random_state=0) if d else "passthrough"),
                             ("clf", LogisticRegression(C=0.1, max_iter=2000))])
            accs.append(float(np.mean(cross_val_score(pipe, X, tr["y"], cv=folds, n_jobs=jobs))))
        sweep[fname] = {"dims": [d or X.shape[1] for d in dims], "cv_acc": accs,
                        "cum_explained_variance": np.cumsum(evr).tolist()}
        print(f"  PCA sweep {fname}: " + " ".join(f"{d or X.shape[1]}:{v:.3f}" for d, v in zip(dims, accs)))
    out["pca_sweep"] = sweep
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for j, (f, s) in enumerate(sweep.items()):
        axs[0].plot(s["dims"], s["cv_acc"], "-o", color=SERIES[j], ms=5, label=FEAT_LABEL[f])
        axs[1].plot(np.arange(1, len(s["cum_explained_variance"]) + 1), s["cum_explained_variance"],
                    color=SERIES[j], label=FEAT_LABEL[f])
    axs[0].set_xscale("log", base=2)
    axs[0].set_xlabel("PCA components (log2; last point = no PCA)")
    axs[0].set_ylabel("5-fold grouped CV accuracy")
    axs[0].set_title("A few dozen components carry the class information")
    axs[0].legend()
    axs[1].set_xscale("log", base=2)
    axs[1].set_xlabel("PCA components")
    axs[1].set_ylabel("cumulative explained variance")
    axs[1].set_title("Variance is spread over many directions")
    style.save(fig, f"probe_recognition_pca_{tag}")

    # 2. unsupervised structure: k-means (k = 20) after standardisation + PCA-64
    clus = {}
    for fname in ["pyes", "vis_mean", "vis_tdiff", "lm_img", "lm_last"]:
        X = recognition_features(tr["raw"], fname)
        Z = StandardScaler().fit_transform(X)
        if Z.shape[1] > 64:
            Z = PCA(64, random_state=0).fit_transform(Z)
        Z = Normalizer().fit_transform(Z)
        lab = KMeans(20, n_init=10, random_state=0).fit_predict(Z)
        clus[fname] = {"NMI": float(normalized_mutual_info_score(tr["y"], lab)),
                       "ARI": float(adjusted_rand_score(tr["y"], lab)),
                       "purity": float(sum(np.bincount(tr["y"][lab == k]).max() for k in np.unique(lab))
                                       / len(lab))}
        print(f"  k-means {fname}: {clus[fname]}")
    out["kmeans"] = clus

    # 3. 2-D t-SNE of two representations; colour only the classically confused groups
    groups = [("Diving / CliffDiving", ["Diving", "CliffDiving"]),
              ("PoleVault / HighJump / LongJump", ["PoleVault", "HighJump", "LongJump"]),
              ("Shotput / ThrowDiscus / HammerThrow", ["Shotput", "ThrowDiscus", "HammerThrow"])]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, fname in zip(axs, ["vis_mean", "lm_last"]):
        X = recognition_features(tr["raw"], fname)
        Z = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(X))
        E = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Z)
        ax.scatter(E[:, 0], E[:, 1], s=4, color="#c9c8c2", lw=0, label="other 12 classes")
        for j, (gl, cls) in enumerate(groups):
            ids = [THUMOS14_CLASSES.index(c) for c in cls]
            m = np.isin(tr["y"], ids)
            ax.scatter(E[m, 0], E[m, 1], s=7, color=SERIES[j], lw=0, label=gl)
        for c in range(20):
            m = tr["y"] == c
            cx, cy = np.median(E[m], 0)
            ax.text(cx, cy, THUMOS14_CLASSES[c], fontsize=6.5, ha="center", va="center", color="#0b0b0b",
                    bbox=dict(boxstyle="round,pad=0.15", fc=style.SURFACE, ec="none", alpha=0.75))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"t-SNE of {FEAT_LABEL[fname]}  (k-means NMI {clus[fname]['NMI']:.2f})", fontsize=10)
    axs[0].legend(loc="lower left", fontsize=7.5, markerscale=2.5)
    fig.suptitle("Frozen features of train-pool segments: labels at class medians", fontweight="bold", y=1.0)
    style.save(fig, f"probe_recognition_tsne_{tag}")
    write_json(TAB_DIR / f"probe_recognition_analysis_{tag}.json", out)


if __name__ == "__main__":
    main()
