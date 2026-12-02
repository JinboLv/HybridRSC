<div align="center">

<h1>HybridRSC</h1>
<h3>Compact Gated CNN–Attention Networks for Fine-Grained Road Surface Classification</h3>

<p>
  <a href="https://jinbolv.github.io/hybridrsc/"><img src="assets/page-badge.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.01231"><img src="assets/arxiv-badge.svg" alt="arXiv: 2612.01231"></a>
  <a href="https://huggingface.co/jinbo2277/HybridRSC"><img src="assets/weights-badge.svg" alt="Hugging Face Weights"></a>
  <a href="LICENSE"><img src="assets/license-badge.svg" alt="MIT License"></a>
</p>

<p>
  <a href="#abstract">Abstract</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#weights">Weights</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

## Abstract

Camera-based road surface classification requires accurate fine-grained recognition of surface condition, material, and unevenness under tight onboard compute budgets. We present **HybridRSC**, a compact four-stage family (T, S, M, and L; 1.54–8.75 M parameters) for 27-class road-patch classification. HybridRSC pairs high-resolution convolutional stages with two-dimensional gated depthwise-convolutional mixing and low-resolution full-map self-attention to capture local texture and broader spatial context at compact model scales. Evaluated across 25 compact models from eight families on the 49,500-patch official RSCD test split under a unified three-view protocol, HybridRSC-M (3.906 M) achieves 92.64% accuracy and 90.42% Macro-F1, improving over released RSPNet-L by 0.59 and 0.69 percentage points while lowering shared-session FP32 eager GPU batch-1 latency by 66.1% and unified end-to-end median latency by 51.1% on an RTX 5090. HybridRSC-L (8.754 M) reaches 92.94% accuracy and 90.82% Macro-F1, demonstrating favorable accuracy–efficiency trade-offs across compact budgets.

## Architecture

<p align="center">
  <img src="assets/architecture.png" alt="HybridRSC macro-architecture, deep-stage residual block, 2D gated CNN and attention mixers, and three-view inference" width="820">
</p>

HybridRSC scales solely by base width `d ∈ {20, 24, 32, 48}` with fixed stage depths `(2, 2, 6, 4)`, gated mixer hidden ratio `h/C = 3/4`, and MLP expansion `3`. All four scales use standard PyTorch operators without custom CUDA or state-space extensions.

| Setting | HybridRSC-T | HybridRSC-S | HybridRSC-M | HybridRSC-L |
|:--|--:|--:|--:|--:|
| Base width `d` | 20 | 24 | 32 | 48 |
| Stage 1 / 2 channels (`56²` / `28²`) | 20 / 40 | 24 / 48 | 32 / 64 | 48 / 96 |
| Stage 3 / 4 channels (`14²` / `7²`) | 80 / 160 | 96 / 192 | 128 / 256 | 192 / 384 |
| Stage 3 / 4 attention heads | 2 / 4 | 3 / 6 | 4 / 8 | 6 / 12 |
| Parameters (M) ↓ | 1.537 | 2.206 | 3.906 | 8.754 |
| GFLOPs / crop ↓ | 0.274 | 0.380 | 0.644 | 1.386 |
| SDPA-only FLOPs share (%) | 7.3 | 6.3 | 5.0 | 3.5 |

## Results

<p align="center">
  <img src="assets/accuracy_vs_parameters.png" alt="RSCD test accuracy versus registered parameters across 25 compact models" width="460">
</p>

All recognition results use the **49,500-patch official RSCD test split** and the same **three-view probability averaging** protocol (shorter side resized to 256 with bicubic interpolation; top/center/bottom `224×224` crops). HybridRSC and general-purpose baselines are trained from random initialization with seed 3407 and selected by validation Macro-F1; RSPNet uses author-released weights.

### HybridRSC family summary

| Model | Params ↓ (M) | Acc. ↑ (%) | Macro-F1 ↑ (%) | 3-Seed Acc. (%) | 3-Seed F1 (%) | Eager B1 ↓ (ms) | Compiled B1 ↓ (ms) | E2E B1 ↓ (ms) | Peak Mem ↓ (MiB) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **HybridRSC-T** | 1.537 | 91.72 | 89.21 | 91.69 ± 0.03 | 89.19 ± 0.02 | 2.308 | 0.845 | 5.26 | 289.9 |
| **HybridRSC-S** | 2.206 | 92.18 | 89.80 | 92.14 ± 0.05 | 89.75 ± 0.05 | 2.337 | 0.876 | 5.23 | 292.5 |
| **HybridRSC-M** | 3.906 | 92.64 | 90.42 | 92.62 ± 0.04 | 90.39 ± 0.07 | 2.429 | 0.964 | 5.33 | 311.3 |
| **HybridRSC-L** | 8.754 | 92.94 | 90.82 | 92.96 ± 0.03 | 90.81 ± 0.01 | 2.632 | 1.486 | 5.57 | 330.3 |

Three-seed columns report mean ± sample SD across independent seeds `3407`, `3408`, and `3409`. Eager B1 and Peak Mem (B32) are from the shared FP32 RTX 5090 timing session (TF32 disabled); Compiled B1 is from the controlled three-session `torch.compile(mode="reduce-overhead", fullgraph=True)` study; E2E B1 is the mean of three session medians covering warm-cache JPEG decoding through CPU label return.

<details>
<summary><strong>Full 25-model comparison across T / S / M / L parameter budgets</strong></summary>

Bold values denote the best displayed result within each parameter-budget group (including ties).

#### Tiny: ≤ 1.8 M parameters

| Model | Params ↓ (M) | Acc. ↑ (%) | Macro-R ↑ (%) | Macro-F1 ↑ (%) | GPU B1 ↓ (ms) | GPU B32 ↑ (img/s) | E2E B1 ↓ (ms) | Peak Mem ↓ (MiB) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [MobileViT-XXS](https://arxiv.org/abs/2110.02178) | **0.960** | 88.89 | 86.17 | 85.61 | 2.831 | 2901 | 5.86 | 435.7 |
| [EdgeNeXt-XXS](https://arxiv.org/abs/2206.10589) | 1.163 | 90.75 | 88.49 | 88.07 | 2.509 | 3169 | 5.35 | 295.6 |
| [RSPNet-S](https://doi.org/10.1016/j.eswa.2026.132831) | 1.515 | 91.38 | 88.09 | 88.77 | 5.911 | 2717 | 9.44 | 424.8 |
| **HybridRSC-T** | 1.537 | **91.72** | **89.71** | **89.21** | **2.308** | **5756** | **5.26** | **289.9** |

#### Small: 1.8–3.0 M parameters

| Model | Params ↓ (M) | Acc. ↑ (%) | Macro-R ↑ (%) | Macro-F1 ↑ (%) | GPU B1 ↓ (ms) | GPU B32 ↑ (img/s) | E2E B1 ↓ (ms) | Peak Mem ↓ (MiB) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [MobileViT-XS](https://arxiv.org/abs/2110.02178) | **1.943** | 90.31 | 87.95 | 87.42 | 6.138 | 1352 | 6.27 | 1027.5 |
| [EdgeNeXt-XS](https://arxiv.org/abs/2206.10589) | 2.149 | 91.86 | 89.75 | 89.50 | 3.003 | 3332 | 5.89 | 365.7 |
| [RSPNet-M](https://doi.org/10.1016/j.eswa.2026.132831) | 2.292 | 91.85 | 88.73 | 89.37 | 6.055 | 2548 | 9.70 | 486.7 |
| **HybridRSC-S** | 2.206 | **92.18** | **90.18** | **89.80** | **2.337** | **5222** | **5.23** | **292.5** |

#### Medium: 3.0–5.5 M parameters

| Model | Params ↓ (M) | Acc. ↑ (%) | Macro-R ↑ (%) | Macro-F1 ↑ (%) | GPU B1 ↓ (ms) | GPU B32 ↑ (img/s) | E2E B1 ↓ (ms) | Peak Mem ↓ (MiB) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [ConvNeXt V2-Atto](https://arxiv.org/abs/2301.00808) | **3.396** | 91.92 | 89.68 | 89.52 | **2.063** | 2445 | **4.99** | 560.4 |
| [RSPNet-L](https://doi.org/10.1016/j.eswa.2026.132831) | 3.877 | 92.05 | 89.18 | 89.72 | 7.164 | 1959 | 10.90 | 550.2 |
| [EfficientNet-B0](https://arxiv.org/abs/1905.11946) | 4.042 | 92.54 | 90.36 | 90.26 | 3.071 | 2126 | 5.92 | 838.7 |
| [ConvNeXt V2-Femto](https://arxiv.org/abs/2301.00808) | 4.859 | 91.95 | 89.68 | 89.62 | 2.129 | 1959 | 5.03 | 660.9 |
| [MobileViT-S](https://arxiv.org/abs/2110.02178) | 4.955 | 91.22 | 88.86 | 88.50 | 3.013 | 1001 | 5.95 | 1039.0 |
| [EdgeNeXt-Small](https://arxiv.org/abs/2206.10589) | 5.290 | 92.26 | 90.11 | 89.94 | 5.191 | 2132 | 5.94 | 514.5 |
| **HybridRSC-M** | 3.906 | **92.64** | **90.73** | **90.42** | 2.429 | **4324** | 5.33 | **311.3** |

#### Large: 5.5–11.0 M parameters

| Model | Params ↓ (M) | Acc. ↑ (%) | Macro-R ↑ (%) | Macro-F1 ↑ (%) | GPU B1 ↓ (ms) | GPU B32 ↑ (img/s) | E2E B1 ↓ (ms) | Peak Mem ↓ (MiB) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [EfficientNetV2-B0](https://arxiv.org/abs/2104.00298) | **5.893** | 92.71 | 90.57 | 90.47 | 4.043 | 2262 | 7.19 | 588.6 |
| [EfficientNet-B1](https://arxiv.org/abs/1905.11946) | 6.548 | 92.66 | 90.50 | 90.45 | 7.879 | 1433 | 8.44 | 849.0 |
| [EfficientNetV2-B1](https://arxiv.org/abs/2104.00298) | 6.895 | 92.70 | 90.66 | 90.53 | 4.879 | 1772 | 8.30 | 592.5 |
| [LeViT-128S](https://arxiv.org/abs/2104.01136) | 7.028 | 91.64 | 89.44 | 89.15 | 3.357 | **4899** | 6.33 | **217.5** |
| [EfficientNet-B2](https://arxiv.org/abs/1905.11946) | 7.739 | 92.62 | 90.56 | 90.49 | 8.832 | 1295 | 9.80 | 852.9 |
| [LeViT-128](https://arxiv.org/abs/2104.01136) | 8.465 | 92.02 | 89.95 | 89.72 | 4.093 | 4021 | 7.37 | 225.9 |
| [ConvNeXt V2-Pico](https://arxiv.org/abs/2301.00808) | 8.567 | 91.92 | 89.60 | 89.59 | **2.477** | 1453 | **5.40** | 857.8 |
| [EfficientNetV2-B2](https://arxiv.org/abs/2104.00298) | 8.725 | 92.82 | 90.77 | 90.70 | 8.980 | 1295 | 12.52 | 843.5 |
| [LeViT-192](https://arxiv.org/abs/2104.01136) | 10.198 | 92.16 | 90.05 | 89.81 | 4.123 | 3280 | 7.31 | 279.7 |
| **HybridRSC-L** | 8.754 | **92.94** | **91.07** | **90.82** | 2.632 | 2812 | 5.57 | 330.3 |

</details>

### Compiled vs. eager GPU runtime (RTX 5090, FP32)

| Model | Eager B1 ↓ (ms) | Compiled B1 ↓ (ms) | Eager B32 ↑ (img/s) | Compiled B32 ↑ (img/s) |
|:--|--:|--:|--:|--:|
| **HybridRSC-T** | 2.485 ± 0.054 | 0.845 ± 0.006 | 5868 ± 2 | 7025 ± 4 |
| **HybridRSC-S** | 2.494 ± 0.066 | 0.876 ± 0.001 | 5230 ± 54 | 6324 ± 47 |
| **HybridRSC-M** | 2.552 ± 0.072 | 0.964 ± 0.001 | 4329 ± 37 | 5048 ± 22 |
| **HybridRSC-L** | 2.745 ± 0.089 | 1.486 ± 0.014 | 2804 ± 6 | 3146 ± 23 |
| RSPNet-L | 7.391 ± 0.255 | 1.970 ± 0.011 | 1955 ± 0 | 836 ± 0 |
| EfficientNet-B0 | 3.036 ± 0.025 | 1.701 ± 0.017 | 2130 ± 0 | 2743 ± 18 |
| EfficientNetV2-B2 | 9.099 ± 0.043 | 7.864 ± 0.005 | 1289 ± 2 | 1409 ± 5 |
| Mamba + Attn. (Control B) | 3.753 ± 0.073 | 1.100 ± 0.002 | 4055 ± 2 | 4739 ± 17 |
| All gated CNN (Control E) | 2.648 ± 0.081 | 0.891 ± 0.010 | 4648 ± 1 | 5570 ± 47 |

### Class-wise recognition

<p align="center">
  <img src="assets/classwise_f1_difference.png" alt="Per-class test F1 differences between HybridRSC-M and RSPNet-L" width="540">
</p>

Per-class official-test F1 differences between HybridRSC-M and released RSPNet-L across all 49,500 road patches (improved in 22 of 27 classes).

## Installation

### Tested environment

| Component | Version |
|:--|:--|
| Python | 3.10.19 |
| PyTorch | 2.12.1 + CUDA 13.0 |
| Torchvision | 0.27.1 + CUDA 13.0 |
| Pillow | 12.1.1 |
| PyYAML | 6.0.3 |

```bash
conda create -n hybridrsc python=3.10 -y
conda activate hybridrsc
python -m pip install -r requirements.txt
```

For CUDA support, install a PyTorch wheel matching your system driver via the [official PyTorch guide](https://pytorch.org/get-started/locally/).

## Weights

All released checkpoints (HybridRSC-T/S/M/L across seeds 3407/3408/3409, M-scale controls, and benchmarked baseline weights; weights-only `.pt` format compatible with `torch.load(..., weights_only=True)`) are hosted on Hugging Face: **[jinbo2277/HybridRSC](https://huggingface.co/jinbo2277/HybridRSC)**.

Download a checkpoint and pass its local path via `--checkpoint` to `evaluate.py`, `infer.py`, or `benchmark.py`.

## Usage

### 1. Prepare RSCD

Obtain RSCD from its [official website](https://thu-rsxd.com/rscd/) and preserve the official training, validation, and test splits. Dataset images and split CSVs are not included in this repository. Each CSV requires `relative_path` and `class_id` following the 27-class order in [datasets/labels.py](datasets/labels.py).

### 2. Train

```bash
python train.py --config configs/hybridrsc_m.yaml \
  --data-root /path/to/RSCD \
  --train-csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --output runs/hybridrsc_m_seed3407
```

Replace `hybridrsc_m.yaml` with `hybridrsc_t.yaml`, `hybridrsc_s.yaml`, or `hybridrsc_l.yaml` for other scales.

### 3. Evaluate

```bash
# Three-view evaluation (default)
python evaluate.py --config configs/hybridrsc_m.yaml \
  --checkpoint /path/to/best.pt \
  --data-root /path/to/RSCD \
  --csv /path/to/test.csv

# Single-view center-crop evaluation
python evaluate.py --config configs/hybridrsc_m.yaml \
  --checkpoint /path/to/best.pt \
  --data-root /path/to/RSCD \
  --csv /path/to/test.csv \
  --single-view
```

### 4. Infer an image

```bash
python infer.py /path/to/road_patch.jpg --checkpoint /path/to/best.pt --topk 5
```

### 5. Benchmark runtime

```bash
python benchmark.py --variant M --batch-size 1 --compile --device cuda
python benchmark.py --variant M --batch-size 32 --compile --device cuda
```

### 6. Run CPU checks

```bash
python -m unittest discover -s tests -v
```

See [docs/usage.md](docs/usage.md) for full details.

## Repository layout

```text
HybridRSC/
├── models/          # HybridRSC backbone, residual blocks, 2D gated mixer, attention
├── datasets/        # 27-class order, CSV loader, training & single-/three-view transforms
├── losses/          # Balanced Softmax
├── metrics/         # Accuracy, macro-recall, macro-F1, NLL
├── engine/          # Training loop and three-view probability fusion
├── utils/           # Config loading, weights_only checkpoint loading, optimizer, seeding
├── configs/         # Shared defaults and T/S/M/L presets
├── tests/           # Synthetic CPU unit checks
├── docs/            # Usage guide and GitHub Pages project website
├── assets/          # Architecture and benchmark figures
├── train.py
├── evaluate.py
├── infer.py
├── benchmark.py
├── requirements.txt
└── LICENSE
```

## Citation

If you find HybridRSC useful in your research, please cite our [paper](https://arxiv.org/abs/2612.01231):

```bibtex
@misc{lv2026hybridrsc,
  title         = {HybridRSC: Compact Gated CNN--Attention Networks for Fine-Grained Road Surface Classification},
  author        = {Jinbo Lv and Junzhi Zhang and Chengkun He and Ruihai Ma and Dongsheng Sun and Yan Wu and Shijie Zhao and Minghui Chen and Yuhong Jiang and Xinhan Li and Chen Cai and Tianyi Lu and Shanxing Zhang and Yan'an Zhang},
  year          = {2026},
  eprint        = {2612.01231},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.01231}
}
```

## Acknowledgment

This work was supported in part by the National Natural Science Foundation of China under Grant 52602709, and in part by Chongqing Changan Automobile Co., Ltd. under Project "Research on Core Control Algorithms Based on EMB and In-Wheel Motors" (Grant 25C0E20010).

Related architectural ideas build on [MambaVision](https://github.com/NVlabs/MambaVision) and [MambaOut](https://github.com/yuweihao/MambaOut). Experiments use the [RSCD dataset](https://thu-rsxd.com/rscd/).

## License

Project code is released under the [MIT License](LICENSE).
