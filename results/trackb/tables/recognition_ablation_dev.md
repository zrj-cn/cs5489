| Setting | Acc. | 95% CI (video bootstrap) | Mean-class acc. | Top-3 | McNemar p vs baseline |
|---|---|---|---|---|---|
| **Model** | | | | | |
| Visual Jev seed 0, 9 frames, full res. (baseline) | 0.736 | [0.595, 0.875] | 0.813 | 0.948 | - |
| Visual Jev seed 1 | 0.714 | [0.569, 0.855] | 0.789 | 0.950 | 0.0357 |
| Visual Jev seed 2 | 0.719 | [0.573, 0.856] | 0.788 | 0.937 | 0.049 |
| Qwen3-VL-4B, no adapter | 0.736 | [0.604, 0.865] | 0.811 | 0.898 | 1 |
| **Frames / resolution** | | | | | |
| 1 frame (middle) | 0.615 | [0.495, 0.729] | 0.691 | 0.868 | 1.86e-13 |
| 4 frames (2x2) | 0.719 | [0.585, 0.851] | 0.796 | 0.941 | 0.2 |
| Visual Jev seed 0, 9 frames, full res. (baseline) | 0.736 | [0.595, 0.875] | 0.813 | 0.948 | - |
| 16 frames (4x4) | 0.743 | [0.594, 0.886] | 0.818 | 0.946 | 0.585 |
| 9 frames at 200k px (180 tokens) | 0.684 | [0.542, 0.821] | 0.757 | 0.928 | 4.26e-06 |
| 9 frames at 100k px (~90 tokens) | 0.634 | [0.482, 0.767] | 0.678 | 0.901 | 1.49e-12 |
| 16 frames at 200k px | 0.645 | [0.493, 0.781] | 0.698 | 0.909 | 3.16e-10 |
| **Temporal order** | | | | | |
| Visual Jev seed 0, 9 frames, full res. (baseline) | 0.736 | [0.595, 0.875] | 0.813 | 0.948 | - |
| frames shuffled | 0.732 | [0.584, 0.872] | 0.809 | 0.957 | 0.824 |
| frames reversed | 0.730 | [0.585, 0.869] | 0.805 | 0.941 | 0.581 |
| **Question / readout** | | | | | |
| Visual Jev seed 0, 9 frames, full res. (baseline) | 0.736 | [0.595, 0.875] | 0.813 | 0.948 | - |
| bare class names in questions | 0.682 | [0.523, 0.821] | 0.687 | 0.944 | 0.00704 |
| option order debiased (2x cost) | 0.732 | [0.592, 0.869] | 0.808 | 0.948 | 0.625 |
