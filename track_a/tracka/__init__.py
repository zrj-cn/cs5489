"""Track A: temporal modeling with ActionFormer on THUMOS14 I3D features.

Upstream code is used unmodified from `third_party/actionformer_release`
(and `third_party/TemporalMaxer` for the pooling baseline). This package adds:

  diff_model      the feature-difference branch (and its capacity-matched
                  content-only control) as a registered ActionFormer meta-arch
  splits          the video-level train/dev/test annotation JSON shared with Track B
  run             train/eval entry points (config inheritance, seeds, metrics JSON)
  svm_baseline    linear / RBF SVMs on pooled I3D features (recognition)
  analysis        feature-difference vs. boundary study, data exploration
"""
