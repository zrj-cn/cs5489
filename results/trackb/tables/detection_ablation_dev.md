| Window design | per-window mAP | CV detection mAP (avg 0.3:0.7) | mAP@0.3 | mAP@0.5 | mAP@0.7 | background windows with a 'yes' | s / window |
|---|---|---|---|---|---|---|---|
| 4 s, Jev API | 0.434 | 0.194 (folds 0.303 ± 0.139) | 0.326 | 0.208 | 0.057 | 0.43 | 2.35 |
| 4 s, context frames shuffled | 0.505 | 0.175 (folds 0.227 ± 0.091) | 0.312 | 0.170 | 0.058 | 0.38 | 1.10 |
| 4 s, Qwen3-VL without adapter | 0.473 | 0.216 (folds 0.308 ± 0.125) | 0.376 | 0.206 | 0.094 | 0.21 | 0.92 |
| single frame (no context) | 0.430 | 0.146 (folds 0.219 ± 0.080) | 0.281 | 0.144 | 0.031 | 0.35 | 0.78 |
| 9 frames / 2 s | 0.494 | 0.154 (folds 0.277 ± 0.103) | 0.268 | 0.142 | 0.059 | 0.32 | 1.11 |
| 9 frames / 4 s | 0.497 | 0.170 (folds 0.237 ± 0.091) | 0.294 | 0.169 | 0.059 | 0.39 | 1.10 |
| 9 frames / 8 s | 0.495 | 0.119 (folds 0.175 ± 0.048) | 0.242 | 0.112 | 0.042 | 0.46 | 1.11 |
| 8 s, whole-window question | 0.422 | 0.056 (folds 0.093 ± 0.017) | 0.123 | 0.042 | 0.015 | 0.57 | 1.04 |
