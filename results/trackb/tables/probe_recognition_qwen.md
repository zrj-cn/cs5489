Cells: 5-fold video-grouped CV accuracy on the train pool ± fold std (test accuracy of the setting refit on the whole train pool).

| Representation | dim | logistic regression | linear SVM | RBF SVM | k-NN (cosine) |
|---|---|---|---|---|---|
| zero-shot margins (20-d) | 20 | 0.771 ± 0.078 (0.789) | 0.767 ± 0.092 (0.732) | 0.762 ± 0.078 (0.778) | 0.748 ± 0.086 (0.758) |
| LM, image-token mean | 2560 | 0.796 ± 0.029 (0.831) | 0.796 ± 0.025 (0.823) | 0.774 ± 0.036 (0.823) | 0.744 ± 0.035 (0.739) |
| LM, last prefix token | 2560 | 0.758 ± 0.060 (0.808) | 0.782 ± 0.059 (0.810) | 0.709 ± 0.069 (0.763) | 0.617 ± 0.090 (0.638) |
| LM last token + margins | 2580 | 0.769 ± 0.056 (0.814) | 0.795 ± 0.060 (0.814) | 0.716 ± 0.077 (0.758) | 0.625 ± 0.091 (0.646) |
| zero-shot argmax (no training) | - | 0.752 ± 0.073 (0.753) | | | |
