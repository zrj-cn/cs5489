# 动作识别与检测：时序建模 vs. 结构化视觉决策

[English](README.md) | **中文**

CS5489 课程项目 · Rui XU · Yiwen ZHANG · Rujie ZHENG

我们在 **THUMOS14**（20 类体育动作；200 个训练视频，213 个测试视频）上研究时序动作识别与检测，分为两条路线：

| | **Track A：时序建模**（[`track_a/`](track_a/)） | **Track B：结构化视觉决策**（[`track_b/`](track_b/)） |
|---|---|---|
| 输入 | 预提取的双流 I3D 特征 | 视频帧（contact sheet）或原始视频 |
| 方法 | ActionFormer + 特征**差分**分支，每个变体都配一个参数量相同的 content 对照；TemporalMaxer；SVM 基线 | 视觉语言模型对每个窗口逐类回答"是 / 否"，再把分数聚合成区间；类别门控、逻辑回归 head、LoRA |
| 研究问题 | 显式差分信号能否帮助定位动作边界？ | 决策模型能否做检测？精度和成本如何？ |

## 主要结果（测试集 213 个视频，tIoU 0.3–0.7 平均 mAP）

| 系统 | 平均 mAP（%） |
|---|---|
| ActionFormer（7 个种子） | **65.96 ± 0.29** |
| ActionFormer + content 对照 / + 差分分支 | 65.55 / 62.00 |
| TemporalMaxer | 64.28 |
| Track B：Visual Jev 零样本 → VideoJev + 类别门控 → + logit head → **LoRA** | 8.55 → 23.46 → 32.59 → **40.61** |
| 给定边界的识别：池化 I3D + RBF SVM / VideoJev 零样本 | 准确率 93.0% / 79.4% |

- **Track A 是否定结论**：30 多个差分变体都没有超过参数量相同的对照；两个看起来有效的候选改进，经 5 折分组交叉验证 + 7 个种子复核后也不成立。
- **Track B 能做检测，但差距很大**，推理成本高 2–3 个数量级。
- **两条路线的共同瓶颈是定位，而不是识别。**

所有超参数都在 200 个训练视频内用**按视频分组的 5 折交叉验证**选择，测试集上每个事先固定的设置只评测一次。

- 完整实验记录：[`results/tracka/REPORT.md`](results/tracka/REPORT.md)（Track A）、[`results/trackb/RESULTS.md`](results/trackb/RESULTS.md)（Track B）
- 交叉验证与多种子复核：[`results/tracka/TRACKA_CONFIRMATION.md`](results/tracka/TRACKA_CONFIRMATION.md)

## 仓库结构

```
env.sh               先 source 它：把 track_a/、track_b/ 加入 PYTHONPATH
DOWNLOADS.md         所有外部资源的来源、大小、校验值和存放位置
scripts/             共用工具：download_assets.sh、hf_fetch.py、gpu_queue.py
track_a/             Track A（详见 track_a/README.md）
  tracka/            代码包：diff_model、run（训练 / 评测）、splits、cv_folds、svm_baseline、analysis 等
  configs/           ActionFormer / TemporalMaxer 配置（dev → final）
  scripts/           tracka_experiments.sh（分阶段运行）、tracka_round3.sh、tracka_confirm.sh
  tests_tracka/      25 个测试（合成数据，含端到端训练 → 评测）
  requirements.txt   .venv-tracka（Python 3.11，torch 2.14 cu126）
track_b/             Track B（详见 track_b/README.md）
  trackb/            代码包：python -m trackb <命令>；backends/、analysis/、finetune/
  configs/           Visual Jev / Qwen3-VL / Jev API / VideoJev 配置，ablations/
  scripts/           setup_env.sh、reproduce_experiments.sh、run_videojev_lora.py 等
  tests_trackb/      单元测试（由 python -m trackb smoke 运行）
  tests_glue/        本地模型后端的接口测试（需要 torch）
  requirements-*.txt core / model / analysis（.venv），videojev（.venv-videojev）
results/             两条路线的实验结果（汇总表、实验记录、检测结果）
```

以下内容**不在 git 中**，需要在本地生成或下载：`data/`（`data/splits/` 除外）、`models/`、`runs/`、`third_party/`、`api/`（API 密钥）和 `.venv*` 环境。

## 数据

**数据集：THUMOS14**（时序动作检测，20 个体育动作类别）。官方页面：<https://www.crcv.ucf.edu/THUMOS14/>。我们只使用带时序标注的视频：200 个 validation 视频（作为训练集）和 213 个 test 视频。**本仓库不包含任何数据**，只包含我们的划分文件 `data/splits/thumos14_trackb.json`（train 160 / dev 40 / test 213，仅视频 ID）。

### 下载地址

| 内容 | 使用者 | 来源（具体 URL） | 大小 |
|---|---|---|---|
| 时序标注（validation、test） | Track B | <https://www.crcv.ucf.edu/THUMOS14/Validation_set/TH14_Temporal_annotations_validation.zip>、<https://www.crcv.ucf.edu/THUMOS14/test_set/TH14_Temporal_annotations_test.zip> | 各 0.2 MB |
| 视频（413 个带标注的 mp4） | Track B | 官方压缩包 `https://storage.googleapis.com/thumos14_files/TH14_{validation,Test}_set_mp4.zip` 返回 HTTP 403，因此使用原始文件的 Hugging Face 镜像：<https://huggingface.co/datasets/athar0315/Thumos14> | 34.8 GB |
| 双流 I3D 特征 + 标注 json（ActionFormer 发布） | Track A | Google Drive <https://drive.google.com/file/d/1zt2eoldshf99vJMDuu8jqxda55dCyhZP>（链接来自 [ActionFormer README](https://github.com/happyharrycn/actionformer_release)）；md5 `375f76ffbf7447af1035e694971ec9b2` | 4.74 GB |
| ActionFormer 官方 checkpoint（可选，用于环境检查） | Track A | Google Drive <https://drive.google.com/file/d/1isG3bc1dG5-llBRFCivJwz_7c_b0XDcY> | 433 MB |

Track B 用到的预训练模型（不属于数据）：[Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)、[guanxuyu/visual-jev-4b-answer-sft](https://huggingface.co/guanxuyu/visual-jev-4b-answer-sft)、[ZhuYuhan/VideoJev-4B](https://huggingface.co/ZhuYuhan/VideoJev-4B)。所有资源的大小、版本和校验值见 [`DOWNLOADS.md`](DOWNLOADS.md)。

### 下载与预处理

`scripts/download_assets.sh` 会下载、校验并放到正确位置。在仓库根目录运行：

```bash
source env.sh
# Track A
bash scripts/download_assets.sh tracka-features      # 下载 + md5 校验 + 解压 I3D 特征
bash scripts/download_assets.sh tracka-pretrained    # 可选
bash track_a/scripts/tracka_experiments.sh prepare   # 按我们的 train/dev/test 划分生成 thumos14_tracka.json
# Track B
bash scripts/download_assets.sh thumos-annotations   # 下载并解压官方标注
bash scripts/download_assets.sh thumos-videos        # 下载 413 个带标注视频，并链接到 videos/{validation,test}
bash scripts/download_assets.sh qwen && bash scripts/download_assets.sh adapter && bash scripts/download_assets.sh videojev
.venv/bin/python -m trackb check-assets --config track_b/configs/thumos14_visual_jev.yaml   # 检查所有路径
```

不需要其他预处理：Track B 运行时直接从 mp4 解码帧，Track A 直接读取 `.npy` 特征。如果手动下载，请按下面的结构放置。

### 目录结构

```
<仓库根目录>/
├── data/
│   ├── splits/thumos14_trackb.json                      （在 git 中）train 160 / dev 40 / test 213
│   └── thumos14/
│       ├── annotations/                                 Track B
│       │   ├── TH14_Temporal_annotations_validation/annotation/<Class>_val.txt
│       │   └── TH14_Temporal_annotations_test/TH14_Temporal_Annotations_Test/annotations/<Class>_test.txt
│       ├── videos/                                      Track B
│       │   ├── validation/video_validation_XXXXXXX.mp4  （200 个）
│       │   └── test/video_test_XXXXXXX.mp4              （213 个）
│       └── actionformer/                                Track A
│           ├── i3d_features/video_*.npy                 （413 个，T × 2048）
│           ├── annotations/thumos14.json                （压缩包自带）
│           ├── annotations/thumos14_tracka.json         （由 prepare 生成）
│           └── pretrained/thumos_i3d_reproduce/         （可选 checkpoint）
├── models/                                              Track B
│   ├── Qwen3-VL-4B-Instruct/
│   ├── visual-jev-4b-answer-sft/
│   └── VideoJev-4B/
└── third_party/                                         上游代码（`download_assets.sh third-party`）
```

运行输出写入 `runs/`（自动创建）。

## 快速上手（Quick Start）

所有命令都在**仓库根目录**运行。我们在 Linux + RTX 3090（CUDA 驱动 ≥ 550）上测试过。

### 0. 获取代码并配置环境

下载并解压本仓库（或 `git clone https://github.com/zrj-cn/cs5489.git`），然后进入该目录。

```bash
source env.sh                                   # 设置 PYTHONPATH
bash scripts/download_assets.sh third-party     # 按固定 commit 拉取 ActionFormer、TemporalMaxer、Visual-Jev、VideoJev
```

共有三个环境，按需创建即可：

```bash
# Track B 基础 + 本地模型 + 分析（.venv，Python 3.11）
bash track_b/scripts/setup_env.sh model
.venv/bin/pip install -r track_b/requirements-analysis.txt

# Track A（.venv-tracka，Python 3.11）
python3.11 -m venv .venv-tracka
.venv-tracka/bin/pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
.venv-tracka/bin/pip install -r track_a/requirements.txt
.venv-tracka/bin/pip install --no-build-isolation third_party/actionformer_release/libs/utils   # 编译 1-D NMS

# VideoJev（.venv-videojev，Python 3.12）：按 track_b/requirements-videojev.txt 开头的步骤安装
```

### 1. 基本检查：不需要数据和模型权重，只需要第 0 步下载的上游代码（约 3 分钟）

```bash
.venv/bin/python -m trackb smoke                                          # Track B 单元测试 + mock 端到端流程
.venv-tracka/bin/python -m pytest track_a/tests_tracka -q                 # Track A 25 个测试（合成数据训练 → 评测）
.venv/bin/python -m unittest discover -s track_b/tests_glue -t track_b    # Track B 本地后端接口测试（需要 torch）
```

预期输出依次为 `SMOKE TEST PASSED`、`25 passed`、`OK`。

### 2. 复现 Track A（I3D 特征 5.4 GB，单 GPU）

先下载数据并生成划分：

```bash
bash scripts/download_assets.sh tracka-features      # I3D 特征 + 标注（会做 md5 校验）
bash scripts/download_assets.sh tracka-pretrained    # 可选：ActionFormer 官方权重
bash track_a/scripts/tracka_experiments.sh prepare   # 生成 train 160 / dev 40 / test 213 划分
```

**流程检查（约 5 分钟）**：评测官方权重，平均 mAP 应为 **66.84**（论文 66.8）。

```bash
.venv-tracka/bin/python -m tracka.run eval data/thumos14/actionformer/pretrained/thumos_i3d_reproduce/epoch_034.pth.tar --config track_a/configs/af_reproduce.yaml --gpu 0
```

**核心结果（RTX 3090 上每个约 25 分钟）**：原版、content 对照和差分分支。在 train+dev 上训练，在 test 上只评测一次。

```bash
for c in af_final af_final_content af_final_diff; do
  .venv-tracka/bin/python -m tracka.run train track_a/configs/$c.yaml --seed 0 --gpu 0
  .venv-tracka/bin/python -m tracka.run eval runs/tracka/$c/seed0 --split test --gpu 0
done
.venv-tracka/bin/python -m tracka.summarize --split test       # 汇总所有已完成的运行
```

预期分别约为 66 / 65.5 / 62，种子间波动约 ±0.5。

**识别基线（CPU）**：超参数由分组 5 折 CV 选择的 SVM，测试准确率应为 92.7%（线性）和 93.0%（RBF）。完整网格在 16 核上约需 1–2 小时；快速检查可加 `--models linear --pca 0 --folds 2`（只跑线性、不做 PCA、2 折，约 4 分钟），同样得到 92.7%。

```bash
.venv-tracka/bin/python -m tracka.svm_baseline --pool max --stream both
```

**全部实验**：

- 分阶段运行 `bash track_a/scripts/tracka_experiments.sh <阶段>`，阶段依次为 prepare、explore、svm、pretrained、dev、ablate、boundary、fusion、final、tm。
- 交叉验证和多种子复核：`bash track_a/scripts/tracka_confirm.sh`。

### 3. 复现 Track B（THUMOS14 视频 35 GB + 模型权重，需要 GPU）

先下载视频和模型，并检查资源是否齐全：

```bash
bash scripts/download_assets.sh thumos-annotations
bash scripts/download_assets.sh thumos-videos         # 413 个有标注的视频（34.8 GB）
bash scripts/download_assets.sh qwen && bash scripts/download_assets.sh adapter    # Visual Jev（Qwen3-VL-4B + LoRA）
bash scripts/download_assets.sh videojev              # VideoJev-4B
.venv/bin/python -m trackb check-assets --config track_b/configs/thumos14_visual_jev.yaml
```

**快速试跑（几分钟）**：每类 2 个片段做识别，3 个 dev 视频做检测。

```bash
C=track_b/configs/thumos14_visual_jev.yaml
.venv/bin/python -m trackb recognize    --config $C --split dev --per-class 2
.venv/bin/python -m trackb score-videos --config $C --split dev --limit 3
.venv/bin/python -m trackb detect       --config $C --split dev --limit 3 --config-params
```

**完整流程**：

1. 在 dev 上打分，用分组 CV 调聚合参数（`tune`），再运行 `detect`。
2. 在 test 上重复，需要加 `--allow-test`。
3. 换其他系统时，配置改为：
   - `thumos14_qwen_base.yaml`；
   - `thumos14_jev_api.yaml`：付费 API，密钥放在 `api/jev-api.txt`；
   - `thumos14_videojev.yaml`：用 `.venv-videojev/bin/python` 运行。

按实际顺序运行全部阶段：`bash track_b/scripts/reproduce_experiments.sh <阶段>`。完整命令说明见 [`track_b/README.md`](track_b/README.md)。

**最佳系统 VideoJev LoRA（约 6 张 GPU，数小时）**：训练后在 dev 上用 CV 选择 epoch 和分块长度，最后在 test 上只评测一次。

```bash
.venv-videojev/bin/python track_b/scripts/run_videojev_lora.py --name r16
```

## 致谢

本项目基于 [ActionFormer](https://github.com/happyharrycn/actionformer_release)、[TemporalMaxer](https://github.com/TuanTNG/TemporalMaxer)、[Visual-Jev](https://github.com/guanxuyu-sv/Visual-Jev)、[VideoJev](https://github.com/MCG-NJU/VideoJev) 和 [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)。所有上游代码均原样放在 `third_party/` 中使用，没有修改。
