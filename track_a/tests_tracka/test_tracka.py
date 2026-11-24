"""Track A tests on synthetic data (run with .venv-tracka):

    .venv-tracka/bin/python -m pytest track_a/tests_tracka -q
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tracka import diff_model as dm
from tracka import run as tr
from tracka.splits import build as build_splits
from tracka.svm_baseline import collect_segments, segment_steps

C, MAXLEN = 64, 576  # 576 = 32 (top stride) * 18 (window 19): satisfies AF's divisibility check


# --------------------------------------------------------------------------- differences
def test_backward_difference_respects_mask():
    x = torch.arange(10, dtype=torch.float32).view(1, 1, 10).repeat(1, 2, 1)
    mask = torch.zeros(1, 1, 10, dtype=torch.bool)
    mask[..., :7] = True  # 7 valid steps, 3 padding
    d = dm.temporal_difference(x, mask, "backward", 1)
    assert d[0, 0, 0] == 0  # no predecessor
    assert torch.all(d[0, 0, 1:7] == 1)
    assert torch.all(d[0, 0, 7:] == 0)  # padding
    d2 = dm.temporal_difference(x, mask, "backward", 3)
    assert torch.all(d2[0, 0, :3] == 0) and torch.all(d2[0, 0, 3:7] == 3)


def test_central_and_both():
    x = torch.tensor([[[0., 1., 4., 9., 16.]]])
    mask = torch.ones(1, 1, 5, dtype=torch.bool)
    c = dm.temporal_difference(x, mask, "central", 1)[0, 0]
    assert c.tolist() == [0., 2., 4., 6., 0.]
    b = dm.temporal_difference(x, mask, "both", 1)
    assert b.shape == (1, 2, 5)
    assert b[0, 0].tolist() == [0., 1., 3., 5., 7.]
    assert b[0, 1].tolist() == [1., 3., 5., 7., 0.]


# --------------------------------------------------------------------------- model
def _model_cfg(branch):
    cfg = tr.read_config(Path(tr.ROOT) / "track_a/configs/af_dev.yaml")
    cfg.pop("repo")
    cfg["dataset"].update(input_dim=C, max_seq_len=MAXLEN)
    cfg["model"]["aux_branch"] = branch
    cfg["model"].update(embd_dim=32, fpn_dim=32, head_dim=32)
    return tr.finalize_config(cfg)


def _make(branch):
    from libs.modeling import make_meta_arch
    torch.manual_seed(0)
    cfg = _model_cfg(branch)
    return make_meta_arch(cfg["model_name"], **cfg["model"]), cfg


@pytest.mark.parametrize("streams", ["joint", "split"])
@pytest.mark.parametrize("diff_type", ["backward", "central", "both"])
def test_diff_and_content_have_equal_parameters(streams, diff_type):
    base = {"dim": 16, "diff_type": diff_type, "streams": streams, "kernel_size": 3}
    m_diff, _ = _make({"type": "diff", **base})
    m_cont, _ = _make({"type": "content", **base})
    m_none, _ = _make({"type": "none"})
    p = tr.count_parameters
    assert p(m_diff) == p(m_cont)
    assert p(m_diff)["boundary_head"] == 0
    assert p(m_diff)["aux_branch"] > 0 and p(m_none)["aux_branch"] == 0
    assert p(m_diff)["total"] > p(m_none)["total"]


def test_none_branch_matches_original_state_dict():
    from libs.modeling import make_meta_arch
    m_none, cfg = _make({"type": "none"})
    cfg2 = dict(cfg, model={k: v for k, v in cfg["model"].items() if k != "aux_branch"})
    orig = make_meta_arch("LocPointTransformer", **cfg2["model"])
    assert m_none.state_dict().keys() == orig.state_dict().keys()


def _videos(n=2, lens=(300, 450), seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i, T in zip(range(n), lens):
        out.append({
            "video_id": f"v{i}", "feats": torch.randn(C, T, generator=g),
            "segments": torch.tensor([[20., 60.], [100., 180.]]), "labels": torch.tensor([3, 7]),
            "fps": 30.0, "duration": T * 4 / 30.0, "feat_stride": 4, "feat_num_frames": 16,
        })
    return out


def test_forward_backward_and_inference():
    m, _ = _make({"type": "diff", "dim": 16})
    m.train()
    losses = m(_videos())
    losses["final_loss"].backward()
    g = m.backbone.aux.projs[0].conv.conv.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    m.eval()
    with torch.no_grad():
        out = m(_videos(1, (333,)))
    assert out[0]["segments"].shape[1] == 2


def test_diff_branch_ignores_padding():
    """Branch output on valid steps must not depend on what is in the padding."""
    m, _ = _make({"type": "diff", "dim": 16, "diff_type": "central", "kernel_size": 3})
    br = m.backbone.aux.eval()
    x = torch.randn(1, C, 50)
    mask = torch.zeros(1, 1, 50, dtype=torch.bool)
    mask[..., :40] = True
    x2 = x.clone()
    x2[..., 40:] = 1e3
    with torch.no_grad():
        a, b = br(x, mask), br(x2, mask)
    assert torch.allclose(a[..., :40], b[..., :40])
    assert torch.all(a[..., 40:] == 0)


# --------------------------------------------------------------------------- config
def test_config_inheritance_and_overrides(tmp_path):
    cfg = tr.read_config(Path(tr.ROOT) / "track_a/configs/af_final_diff.yaml")
    assert cfg["train_split"] == ["train", "dev"] and cfg["val_split"] == ["test"]
    assert cfg["model"]["aux_branch"]["type"] == "diff"
    assert cfg["model"]["n_mha_win_size"] == 19  # from af_base
    tr.apply_overrides(cfg, ["model.aux_branch.lag=2", "opt.epochs=3"])
    assert cfg["model"]["aux_branch"]["lag"] == 2 and cfg["opt"]["epochs"] == 3
    rep = tr.read_config(Path(tr.ROOT) / "track_a/configs/af_reproduce.yaml")
    rep.pop("repo")
    fin = tr.finalize_config(rep)
    assert "aux_branch" not in fin["model"]  # original class takes no aux_branch


# --------------------------------------------------------------------------- data
def _synthetic_dataset(root: Path, n_val=6, n_test=3, T=200):
    rng = np.random.RandomState(0)
    feats = root / "feats"
    feats.mkdir()
    db = {}
    vids = {"validation": [f"video_validation_{i:07d}" for i in range(n_val)],
            "test": [f"video_test_{i:07d}" for i in range(n_test)]}
    for subset, vs in vids.items():
        for v in vs:
            x = rng.randn(T, C).astype(np.float32)
            anns = []
            for k, (s, e) in enumerate([(2.0, 6.0), (10.0, 18.0)]):
                lab = (k + len(db)) % 3
                anns.append({"label": f"Class{lab}", "label_id": lab, "segment": [s, e]})
                i0, i1 = int(s * 30 / 4), int(e * 30 / 4)
                x[i0:i1, lab] += 4.0  # class signal inside the segment
            np.save(feats / f"{v}.npy", x)
            db[v] = {"subset": subset.capitalize(), "duration": T * 4 / 30, "fps": 30.0, "annotations": anns}
    af_json = root / "thumos14.json"
    af_json.write_text(json.dumps({"database": db}))
    splits = root / "splits.json"
    sv = vids["validation"]
    splits.write_text(json.dumps({"splits": {"train": sv[:4], "dev": sv[4:], "test": vids["test"],
                                             "trainval": sv}}))
    return af_json, splits, feats


def test_splits_and_segments(tmp_path):
    af_json, splits, feats = _synthetic_dataset(tmp_path)
    out, rep = build_splits(af_json, splits, feats)
    assert rep["counts"] == {"train": 4, "dev": 2, "test": 3}
    assert not rep["missing_features"] and not rep["missing_from_json"]
    p = tmp_path / "tracka.json"
    p.write_text(json.dumps(out))
    rows, cache, dropped = collect_segments(p, feats)
    assert len(rows) == 2 * 9 and dropped == 0
    steps = segment_steps([2.0, 6.0], 30.0, 200)
    centers = (steps * 4 + 8) / 30
    assert centers.min() >= 2.0 and centers.max() <= 6.0


def test_cliffdiving_style_duplicates_dropped(tmp_path):
    db = {"database": {"v": {"subset": "train", "fps": 30.0, "duration": 30, "annotations": [
        {"label": "CliffDiving", "label_id": 4, "segment": [1.0, 3.0]},
        {"label": "Diving", "label_id": 7, "segment": [1.0, 3.1]},
        {"label": "Diving", "label_id": 7, "segment": [10.0, 12.0]}]}}}
    j = tmp_path / "a.json"
    j.write_text(json.dumps(db))
    (tmp_path / "f").mkdir()
    np.save(tmp_path / "f" / "v.npy", np.zeros((300, 8), np.float32))
    rows, _, dropped = collect_segments(j, tmp_path / "f", "single")
    assert dropped == 2 and len(rows) == 1
    rows, _, dropped = collect_segments(j, tmp_path / "f", "all")
    assert dropped == 0 and len(rows) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="upstream eval path needs CUDA")
def test_train_and_eval_end_to_end(tmp_path):
    af_json, splits, feats = _synthetic_dataset(tmp_path)
    out, _ = build_splits(af_json, splits, feats)
    j = tmp_path / "tracka.json"
    j.write_text(json.dumps(out))
    cfg_file = tmp_path / "tiny.yaml"
    cfg_file.write_text(
        f"_base_: {Path(tr.ROOT) / 'track_a/configs/af_dev_diff.yaml'}\n"
        f"dataset: {{json_file: {j}, feat_folder: {feats}, input_dim: {C}, max_seq_len: {MAXLEN}, "
        f"num_classes: 3}}\n"
        "model: {embd_dim: 32, fpn_dim: 32, head_dim: 32, aux_branch: {dim: 16}}\n"
        "opt: {epochs: 2, warmup_epochs: 1}\nloader: {batch_size: 2, num_workers: 1}\n")
    tr.main(["train", str(cfg_file), "--seed", "3", "--runs", str(tmp_path / "runs"),
             "--eval-every", "1", "--print-freq", "0"])
    run_dir = tmp_path / "runs" / "tiny" / "seed3"
    log = [json.loads(l) for l in (run_dir / "train_log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [1, 2, 3] and all("dev_avg_mAP" in r for r in log)
    tr.main(["eval", str(run_dir), "--split", "dev"])
    rep = json.loads((run_dir / "eval_dev_ep003.json").read_text())
    assert rep["split"] == "dev" and rep["num_videos"] == 2 and len(rep["mAP"]) == 5
    assert rep["params"]["aux_branch"] > 0
    with pytest.raises(SystemExit):  # per-epoch evaluation on test is refused
        tr.main(["train", str(Path(tr.ROOT) / "track_a/configs/af_final_diff.yaml"), "--eval-every", "1"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_temporalmaxer_end_to_end(tmp_path):
    """TemporalMaxer runs through the same loop (separate process: its `libs` clashes)."""
    import subprocess
    import sys
    af_json, splits, feats = _synthetic_dataset(tmp_path)
    out, _ = build_splits(af_json, splits, feats)
    j = tmp_path / "tracka.json"
    j.write_text(json.dumps(out))
    cfg_file = tmp_path / "tiny_tm.yaml"
    cfg_file.write_text(
        f"_base_: {Path(tr.ROOT) / 'track_a/configs/tm_dev.yaml'}\n"
        f"dataset: {{json_file: {j}, feat_folder: {feats}, input_dim: {C}, max_seq_len: {MAXLEN}, "
        f"num_classes: 3}}\n"
        "model: {embd_dim: 32, fpn_dim: 32, head_dim: 32}\n"
        "opt: {epochs: 1, warmup_epochs: 1}\nloader: {batch_size: 2, num_workers: 1}\n")
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "tracka.run", "train", str(cfg_file),
                        "--seed", "1", "--runs", str(tmp_path / "runs"), "--print-freq", "0"],
                       cwd=tr.ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rep = json.loads((tmp_path / "runs/tiny_tm/seed1/eval_dev_ep002.json").read_text())
    assert rep["model_name"] == "TemporalMaxerArchitecture" and rep["params"]["aux_branch"] == 0


def test_svm_and_analysis_smoke(tmp_path):
    from tracka.analysis import boundary_study, pca_plot
    from tracka.svm_baseline import run as svm_run
    af_json, splits, feats = _synthetic_dataset(tmp_path)
    out, _ = build_splits(af_json, splits, feats)
    j = tmp_path / "tracka.json"
    j.write_text(json.dumps(out))
    s = svm_run(j, feats, tmp_path / "svm", pools=("mean",), streams=("both",),
                models=("linear", "rbf"), pca_dims=(0, 8), folds=3)
    assert len(s["results"]) == 2
    assert all(r["test_acc"] > 0.9 for r in s["results"])  # injected class signal is easy
    import tracka.svm_baseline as sb
    old = dict(sb.STREAMS)
    sb.STREAMS.clear(); sb.STREAMS.update({"both": slice(0, C)})  # synthetic features are C-dim
    try:
        rep = boundary_study(j, feats, tmp_path / "an", lags=(1,), tol=0.5)
        r = rep["results"][0]
        assert 0 <= r["auc_any"] <= 1 and r["steps"] > 0
        pca_plot(j, feats, tmp_path / "an")
    finally:
        sb.STREAMS.clear(); sb.STREAMS.update(old)
    assert (tmp_path / "an" / "diff_boundary_profile.png").exists()


def test_change_score_peaks_at_boundary():
    from tracka.analysis import boundary_labels, change_score
    x = np.zeros((100, 4))
    x[40:70] += 5.0  # action from step 40 to 69
    d = change_score(x, 1)
    assert np.isnan(d[0]) and d[40] == 10.0 and d[70] == 10.0
    assert np.nansum(d) == 20.0
    centers, s, e, ins = boundary_labels(100, 30.0, [{"segment": [(40 * 4 + 8) / 30, (69 * 4 + 8) / 30]}], 0.2)
    assert s[40] and e[69] and ins[40:70].all() and not ins[:40].any()


def test_boundary_targets_and_loss():
    seg = [torch.tensor([[10.0, 20.0], [0.3, 40.0]])]  # second start sits on the crop edge
    heat, peak = dm.boundary_targets(seg, torch.tensor([50]), 64, sigma=2.0, edge_margin=1.0)
    assert peak[0, 0].nonzero().flatten().tolist() == [10]      # edge start skipped
    assert peak[0, 1].nonzero().flatten().tolist() == [20, 40]
    assert heat[0, 0, 10] == 1 and 0 < heat[0, 0, 12] < 1 and heat[0, 0, 30] < 1e-6
    valid = torch.zeros(1, 2, 64, dtype=torch.bool)
    valid[..., :50] = True
    good = torch.full((1, 2, 64), -8.0)
    good[peak] = 8.0
    bad = -good
    assert dm.gaussian_focal_loss(good, heat, peak, valid) < 0.01 < dm.gaussian_focal_loss(bad, heat, peak, valid)


def test_boundary_head_trains_and_is_inference_only():
    m, _ = _make({"type": "diff", "dim": 16})
    from libs.modeling import make_meta_arch
    cfg = _model_cfg({"type": "diff", "dim": 16})
    cfg["model"]["aux_boundary"] = {"weight": 1.0, "hidden": 32}
    torch.manual_seed(0)
    mb = make_meta_arch(cfg["model_name"], **cfg["model"])
    p, pb = tr.count_parameters(m), tr.count_parameters(mb)
    assert pb["boundary_head"] > 0 and pb["inference"] == p["total"]
    mb.train()
    losses = mb(_videos())
    assert "boundary_loss" in losses and torch.isfinite(losses["boundary_loss"])
    losses["final_loss"].backward()
    assert mb.boundary_head.c2.conv.weight.grad.abs().sum() > 0
    assert mb.backbone.aux.projs[0].conv.conv.weight.grad.abs().sum() > 0
    mb.eval()
    with torch.no_grad():
        assert mb(_videos(1, (333,)))[0]["segments"].shape[1] == 2


def test_gated_add_starts_as_original_and_learns():
    """gated_add: backbone input dim unchanged, zero-init fuse => same output as x alone."""
    m_g, _ = _make({"type": "diff", "dim": 16, "fusion": "gated_add"})
    m_c, _ = _make({"type": "content", "dim": 16, "fusion": "gated_add"})
    assert tr.count_parameters(m_g) == tr.count_parameters(m_c)
    bb = m_g.backbone
    x = torch.randn(1, C, MAXLEN)
    mask = torch.zeros(1, 1, MAXLEN, dtype=torch.bool)
    mask[..., :MAXLEN - 50] = True
    bb.eval()
    with torch.no_grad():
        a, _ = bb(x, mask)
        b, _ = bb.backbone(x, mask)
    for u, v in zip(a, b):
        assert torch.allclose(u, v)
    m_g.train()
    m_g(_videos())["final_loss"].backward()
    assert bb.fuse.conv.weight.grad.abs().sum() > 0


def test_box_difference_is_step_detector_and_masked():
    x = torch.zeros(1, 1, 20)
    x[..., 10:] = 1.0
    mask = torch.ones(1, 1, 20, dtype=torch.bool)
    d = dm.box_difference(x, mask, 3)[0, 0]
    assert d.argmax().item() == 10 and d[10] == 1.0
    assert torch.all(d[:3] == 0) and torch.all(d[18:] == 0)  # windows leave the sequence
    mask[..., 15:] = False
    d2 = dm.box_difference(x, mask, 3)[0, 0]
    assert torch.all(d2[13:] == 0)  # windows touching padding


@pytest.mark.parametrize("kind", ["diff", "content"])
def test_reg_adapter_starts_as_original(kind):
    m0, _ = _make({"type": "none"})
    cfg = _model_cfg({"type": "none"})
    cfg["model"]["aux_reg"] = {"type": kind, "window": 2}
    from libs.modeling import make_meta_arch
    torch.manual_seed(0)
    m1 = make_meta_arch(cfg["model_name"], **cfg["model"])
    p1 = tr.count_parameters(m1)
    assert p1["reg_adapter"] > 0 and p1["total"] == tr.count_parameters(m0)["total"] + p1["reg_adapter"]
    m1.load_state_dict(m0.state_dict(), strict=False)
    m0.eval(); m1.eval()
    with torch.no_grad():
        a, b = m0(_videos(1, (333,))), m1(_videos(1, (333,)))
    assert torch.allclose(a[0]["segments"], b[0]["segments"]) and torch.allclose(a[0]["scores"], b[0]["scores"])
    m1.train()
    m1(_videos())["final_loss"].backward()
    assert m1.reg_adapter.proj.conv.weight.grad.abs().sum() > 0


def test_box_branch_with_dropout_matches_content_params():
    base = {"dim": 16, "diff_type": "box", "lag": 2, "dropout": 0.3}
    m_d, _ = _make({"type": "diff", **base})
    m_c, _ = _make({"type": "content", **base})
    assert tr.count_parameters(m_d) == tr.count_parameters(m_c)
    m_d.train()
    m_d(_videos())["final_loss"].backward()
