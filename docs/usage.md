# Using HybridRSC

Run the following commands from the repository root.

## Installation

```bash
python -m pip install -r requirements.txt
```

HybridRSC-T/S/M/L use standard PyTorch operations (`Conv2d`, `BatchNorm2d`, `LayerNorm`, `Linear`, and `scaled_dot_product_attention`). No state-space or custom CUDA extension is required.

## Project structure

| Path | Purpose |
|:--|:--|
| `models/` | Backbone, residual blocks, 2D gated local mixing, and full-map attention |
| `datasets/` | RSCD 27-class order, CSV loading, training augmentation, and single-/three-view crops |
| `losses/` | Balanced Softmax loss |
| `metrics/` | Top-1 accuracy, macro-recall, macro-F1, and NLL |
| `engine/` | One-epoch training, three-view probability fusion, and dataset evaluation |
| `utils/` | YAML configs, `weights_only=True` checkpoint loading, AdamW/cosine scheduler, and seeding |
| `configs/` | Shared defaults and T/S/M/L model configurations |
| `tests/` | Synthetic CPU checks (no dataset or checkpoint downloads required) |
| `assets/` | Architecture and benchmark figures used in the README |
| `docs/` | Usage guide and standalone GitHub Pages project website (`docs/index.html`) |
| `train.py` | Single-GPU training entry point |
| `evaluate.py` | Fixed-checkpoint three-view / single-view evaluation |
| `infer.py` | Single-image Top-K prediction |
| `benchmark.py` | Controlled FP32 eager and `torch.compile` latency/throughput/memory benchmark |

## Data preparation

Obtain RSCD from its [official website](https://thu-rsxd.com/rscd/) and preserve the official training (958,941), validation (19,860), and test (49,500) splits. Dataset images and split CSVs are not included in this repository.

Each CSV requires `relative_path` and `class_id` columns (additional columns are allowed):

```csv
relative_path,class_id
train/example.jpg,0
```

Paths are relative to `data.root`. Class IDs must follow `datasets/labels.py`; do not infer class IDs from filesystem ordering. The training split must contain all 27 classes for Balanced Softmax.

Edit `data.root`, `data.train_csv`, `data.val_csv`, and `data.test_csv` in `configs/default.yaml`, or pass CLI overrides.

## Training

```bash
python train.py --config configs/hybridrsc_m.yaml \
  --data-root /path/to/RSCD \
  --train-csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --output runs/hybridrsc_m_seed3407
```

Use `hybridrsc_t.yaml`, `hybridrsc_s.yaml`, `hybridrsc_m.yaml`, or `hybridrsc_l.yaml` to select a scale. Defaults are one GPU, batch size 256 (accumulation 1), 60 epochs, seed 3407, AdamW (`lr_backbone=5e-4`, `lr_head=1e-3`, `weight_decay=0.05`), Balanced Softmax, five warm-up epochs followed by cosine decay to `1e-6`, gradient clipping at `5.0`, and BF16 mixed precision on CUDA.

For independent multi-seed repeatability runs:

```bash
python train.py --config configs/hybridrsc_m.yaml --seed 3408 --output runs/hybridrsc_m_seed3408
python train.py --config configs/hybridrsc_m.yaml --seed 3409 --output runs/hybridrsc_m_seed3409
```

Each output directory saves `config.yaml`, `train.jsonl`, and `best.pt` (selected by three-view validation Macro-F1, ties broken by lower validation NLL).

## Evaluation

Three-view evaluation (paper default):

```bash
python evaluate.py --config configs/hybridrsc_m.yaml \
  --checkpoint /path/to/best.pt \
  --data-root /path/to/RSCD \
  --csv /path/to/test.csv
```

Single-view center-crop evaluation (for reproducing single- vs. three-view coverage):

```bash
python evaluate.py --config configs/hybridrsc_m.yaml \
  --checkpoint /path/to/best.pt \
  --data-root /path/to/RSCD \
  --csv /path/to/test.csv \
  --single-view
```

Reported metrics use a 0–1 scale.

## Image inference

```bash
python infer.py /path/to/road_patch.jpg --checkpoint /path/to/best.pt --topk 5
```

Append `--single-view` for center-crop inference or `--device cpu` for CPU execution. Both slimmed release checkpoints (`weights_only=True`) and plain compatible state dictionaries load strictly.

Direct Python usage:

```python
import torch
from models import HybridRSC

model = HybridRSC("M").eval()
with torch.inference_mode():
    logits = model(torch.randn(1, 3, 224, 224))
```

## Runtime benchmarking

Measure FP32 eager (TF32 disabled) or compiled (`torch.compile`, `reduce-overhead`, full graph) three-view latency, throughput, and peak GPU memory:

```bash
# Eager B1 latency
python benchmark.py --variant M --batch-size 1 --device cuda

# Compiled B1 latency
python benchmark.py --variant M --batch-size 1 --compile --device cuda

# Compiled B32 throughput and peak memory
python benchmark.py --variant M --batch-size 32 --compile --device cuda
```

## CPU unit checks

```bash
python -m unittest discover -s tests -v
```
