"""Feature exploration for Track A (proposal Section 4). Training pool only.

    python -m tracka.analysis boundary   # do feature differences peak at action boundaries?
    python -m tracka.analysis pca        # PCA of pooled segment features, by class

boundary
  For each training-pool video and each stream (rgb / flow / both) and lag k,
  the change score is ||x[t] - x[t-k]||_2, divided by the video's median score
  so that videos with different feature scales are comparable. A step is a
  `start` (`end`) step if its clip centre lies within --tol seconds of a
  ground-truth start (end). Reported per setting:
    * ROC-AUC and average precision of the change score for start / end /
      any-boundary steps against all other steps;
    * the same for the content norm ||x[t]|| (a no-difference reference);
    * mean change score as a function of signed offset from starts and ends
      (profile plot). A peak at offset 0 is what the difference branch needs;
      high scores away from boundaries (shot cuts, camera motion) are the
      confound named in the proposal.
  Only the 200 training-pool videos are used, so nothing here looks at test.

pca
  Pooled (mean) segment features from the training pool, standardised, PCA fit
  on the training pool, first two components coloured by class, per stream.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .paths import FEATS, RESULTS, TRACKA_JSON
from .svm_baseline import FEAT_STRIDE, NUM_FRAMES, STREAMS, build_matrix, collect_segments

TRAIN_SUBSETS = ("train", "dev", "validation")


def change_score(x: np.ndarray, lag: int) -> np.ndarray:
    d = np.zeros(x.shape[0], dtype=np.float64)
    d[lag:] = np.linalg.norm(x[lag:] - x[:-lag], axis=1)
    d[:lag] = np.nan
    return d


def boundary_labels(T: int, fps: float, anns, tol: float):
    centers = (np.arange(T) * FEAT_STRIDE + NUM_FRAMES / 2) / fps
    start = np.zeros(T, bool)
    end = np.zeros(T, bool)
    inside = np.zeros(T, bool)
    for a in anns:
        s, e = a["segment"]
        start |= np.abs(centers - s) <= tol
        end |= np.abs(centers - e) <= tol
        inside |= (centers >= s) & (centers <= e)
    return centers, start, end, inside


def boundary_study(json_file=TRACKA_JSON, feats=FEATS, out=RESULTS / "analysis",
                   lags=(1, 2, 4), tol=0.5, max_offset=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, roc_auc_score

    db = json.loads(Path(json_file).read_text())["database"]
    vids = [v for v, r in db.items() if r["subset"].lower() in TRAIN_SUBSETS and r["annotations"]
            and (Path(feats) / f"{v}.npy").exists()]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"videos": len(vids), "tol_s": tol, "lags": list(lags), "results": []}
    offsets = np.arange(-max_offset, max_offset + 1)
    fig, axes = plt.subplots(len(STREAMS), 2, figsize=(10, 3 * len(STREAMS)), sharex=True, squeeze=False)

    cache = {v: np.load(Path(feats) / f"{v}.npy").astype(np.float32) for v in vids}
    for si, (sname, sl) in enumerate(STREAMS.items()):
        for lag in lags:
            sc, cn, st, en, ins = [], [], [], [], []
            prof = {"start": [[] for _ in offsets], "end": [[] for _ in offsets]}
            for v in vids:
                x = cache[v][:, sl]
                d = change_score(x, lag)
                d = d / np.nanmedian(d)
                c = np.linalg.norm(x, axis=1)
                c = c / np.median(c)
                _, s, e, i = boundary_labels(len(x), db[v]["fps"], db[v]["annotations"], tol)
                ok = ~np.isnan(d)
                sc.append(d[ok]); cn.append(c[ok]); st.append(s[ok]); en.append(e[ok]); ins.append(i[ok])
                centers = (np.arange(len(x)) * FEAT_STRIDE + NUM_FRAMES / 2) / db[v]["fps"]
                for kind in ("start", "end"):
                    for a in db[v]["annotations"]:
                        t0 = a["segment"][0 if kind == "start" else 1]
                        j = int(np.argmin(np.abs(centers - t0)))
                        for oi, o in enumerate(offsets):
                            if 0 <= j + o < len(d) and not np.isnan(d[j + o]):
                                prof[kind][oi].append(d[j + o])
            sc, cn = np.concatenate(sc), np.concatenate(cn)
            st, en, ins = np.concatenate(st), np.concatenate(en), np.concatenate(ins)
            r = {"stream": sname, "lag": lag, "steps": int(len(sc)),
                 "frac_start": float(st.mean()), "frac_end": float(en.mean())}
            for tname, t in (("start", st), ("end", en), ("any", st | en)):
                r[f"auc_{tname}"] = float(roc_auc_score(t, sc))
                r[f"ap_{tname}"] = float(average_precision_score(t, sc))
                r[f"auc_{tname}_content_norm"] = float(roc_auc_score(t, cn))
                r[f"ap_{tname}_prior"] = float(t.mean())
            r["mean_score_inside"] = float(sc[ins].mean())
            r["mean_score_background"] = float(sc[~ins].mean())
            report["results"].append(r)
            print(f"{sname:5s} lag {lag}: AUC start {r['auc_start']:.3f} end {r['auc_end']:.3f} "
                  f"any {r['auc_any']:.3f} (content-norm {r['auc_any_content_norm']:.3f}); "
                  f"AP any {r['ap_any']:.3f} vs prior {r['ap_any_prior']:.3f}", flush=True)
            for ki, kind in enumerate(("start", "end")):
                m = [np.mean(p) if p else np.nan for p in prof[kind]]
                axes[si, ki].plot(offsets * FEAT_STRIDE / 30.0, m, label=f"lag {lag}")
    for si, sname in enumerate(STREAMS):
        for ki, kind in enumerate(("start", "end")):
            ax = axes[si, ki]
            ax.axvline(0, color="k", lw=0.8, ls="--")
            ax.set_title(f"{sname}: change score around action {kind}")
            ax.set_ylabel("score / video median")
            if si == len(STREAMS) - 1:
                ax.set_xlabel("offset (s, at ~30 fps)")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "diff_boundary_profile.png", dpi=150)
    (out / "diff_boundary.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out / 'diff_boundary.json'} and diff_boundary_profile.png")
    return report


def pca_plot(json_file=TRACKA_JSON, feats=FEATS, out=RESULTS / "analysis"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    rows, cache, _ = collect_segments(json_file, feats, "single")
    rows = [r for r in rows if r["subset"] in TRAIN_SUBSETS]
    classes = sorted({r["label"] for r in rows})
    y = np.array([classes.index(r["label"]) for r in rows])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(STREAMS), figsize=(6 * len(STREAMS), 5.5), squeeze=False)
    axes = axes[0]
    report = {}
    cmap = plt.get_cmap("tab20")
    for ax, stream in zip(axes, STREAMS):
        X = StandardScaler().fit_transform(build_matrix(rows, cache, "mean", stream))
        p = PCA(n_components=min(50, *X.shape), random_state=0).fit(X)
        Z = p.transform(X)[:, :2]
        report[stream] = {"explained_variance_ratio_first10": p.explained_variance_ratio_[:10].tolist(),
                          "cum_var_first_k": float(p.explained_variance_ratio_.sum())}
        for i, c in enumerate(classes):
            ax.scatter(Z[y == i, 0], Z[y == i, 1], s=6, color=cmap(i % 20), label=c, alpha=0.7)
        ax.set_title(f"{stream}: PC1 {100 * p.explained_variance_ratio_[0]:.1f}%, "
                     f"PC2 {100 * p.explained_variance_ratio_[1]:.1f}%")
    axes[-1].legend(fontsize=6, markerscale=2, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "pca_pooled_segments.png", dpi=150)
    (out / "pca_pooled_segments.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["boundary", "pca"])
    ap.add_argument("--json", type=Path, default=TRACKA_JSON)
    ap.add_argument("--feats", type=Path, default=FEATS)
    ap.add_argument("--out", type=Path, default=RESULTS / "analysis")
    ap.add_argument("--lags", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--tol", type=float, default=0.5, help="boundary tolerance (s)")
    a = ap.parse_args(argv)
    if a.cmd == "boundary":
        boundary_study(a.json, a.feats, a.out, a.lags, a.tol)
    else:
        pca_plot(a.json, a.feats, a.out)


if __name__ == "__main__":
    main()
