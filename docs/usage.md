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
| `prepare_splits.py` | Generate CSVs from the official RSCD folders |
| `evaluate.py` | Fixed-checkpoint three-view / single-view evaluation |
| `infer.py` | Single-image Top-K prediction |
| `benchmark.py` | Controlled FP32 eager and `torch.compile` latency/throughput/memory benchmark |

## Data preparation

Download the [official RSCD dataset](https://thu-rsxd.com/rscd/) and preserve the original folder and file names. The generator expects these paths relative to the dataset root.

```text
train/<class_name>/<id>-<label>.jpg
val/<id>-<label>.jpg
test/<id>-<label>.jpg
```

```bash
python prepare_splits.py --data-root /path/to/RSCD --output data/splits
```

This writes `train.csv`, `val.csv` and `test.csv` in relative-path order. Expected counts are 958,941, 19,860 and 49,500. The script checks training-folder labels against filenames, requires all 27 training classes and refuses to overwrite existing CSVs. Images remain in place.

For an existing manifest, use paths relative to `data.root` and the class IDs in [datasets/labels.py](../datasets/labels.py). Extra columns are allowed.

```csv
relative_path,class_id
test/2022012523413511-wet-asphalt-smooth.jpg,21
```

Set the paths in `configs/default.yaml` or pass `--data-root`, `--train-csv` and `--val-csv` for training, or `--data-root` and `--csv` for evaluation.

## Training

```bash
python train.py --config configs/hybridrsc_m.yaml \
  --data-root /path/to/RSCD \
  --output runs/hybridrsc_m_seed3407
```

Use `hybridrsc_t.yaml`, `hybridrsc_s.yaml`, `hybridrsc_m.yaml`, or `hybridrsc_l.yaml` to select a scale. Defaults are one GPU, batch size 256 (accumulation 1), 60 epochs, seed 3407, AdamW (`lr_backbone=5e-4`, `lr_head=1e-3`, `weight_decay=0.05`), Balanced Softmax, five warm-up epochs followed by cosine decay to `1e-6`, gradient clipping at `5.0`, and BF16 mixed precision on CUDA.

Each run requires a new or empty output directory. The training loader uses 16 workers by default. Its first epoch uses the run seed, then the loader seed increases by one each epoch. Set `--workers 0` for a single-process loader. Changing the worker count can affect random augmentation.

To train the two additional seeds, run each command separately.

```bash
python train.py --model M --data-root /path/to/RSCD --seed 3408 --output runs/hybridrsc_m_seed3408
python train.py --model M --data-root /path/to/RSCD --seed 3409 --output runs/hybridrsc_m_seed3409
```

Each output directory contains `config.yaml`, `train.jsonl` and `best.pt`. Each log entry records the model size, seed, output directory and epoch. Selection uses the highest three-view validation Macro-F1, with ties resolved by lower validation NLL.

## Evaluation

The [HybridRSC T/S/M/L checkpoints](https://huggingface.co/jinbo2277/HybridRSC/tree/main/gated-attn-v1) and locally trained `best.pt` files work with `evaluate.py`, `infer.py` and `benchmark.py`. Use the [Hugging Face tools](https://huggingface.co/jinbo2277/HybridRSC#predict-a-road-patch) for the baselines and ablations in `paper-final/`.

```bash
python evaluate.py --checkpoint runs/hybridrsc_m_seed3407/best.pt --data-root /path/to/RSCD
python evaluate.py --checkpoint runs/hybridrsc_m_seed3407/best.pt --data-root /path/to/RSCD --single-view
```

The first command averages softmax probabilities for the top, center and bottom crops. The second uses only the center crop. If `--config` specifies a model size, it must agree with the weights.

The JSON result includes the checkpoint filename, model size, view count, epoch and seed where available. `seed_source` identifies an embedded seed (`checkpoint`) or a seed read from a canonical release filename (`filename`). Unknown values are `null`. Accuracy, macro-recall and Macro-F1 are fractions. NLL uses natural logarithms.

## Image inference

```bash
python infer.py /path/to/road_patch.jpg --checkpoint /path/to/best.pt --topk 5
```

Append `--single-view` for center-crop inference or `--device cpu` for CPU execution. Only load weights from trusted sources. The loader uses `torch.load(..., weights_only=True)` and strict parameter matching for both wrapped and plain state dictionaries.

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

Without a checkpoint, the command uses the specified variant with randomly initialized weights. With `--checkpoint`, the model size is inferred and any explicit `--variant` must match. One iteration processes a batch of source patches. The default B32 input has 96 crops split into forward batches of 64 and 32. The compiled graph groups the crops into batches, runs the model, applies softmax and averages the probabilities.

The default run uses 30 warmup iterations and 50 measured iterations. Adjust these with `--warmup` and `--iters`. For an even number of samples, the median is the average of the two middle times. Throughput is the number of source patches per batch divided by the median batch time in seconds. JPEG decoding and host-to-device transfers are excluded.

The paper's compiled comparison used three independent sessions. Each session alternated eager and compiled execution across four rounds of 50 timed iterations per backend, with at least 100 warmup calls and one second of warmup per block. The table reports mean and sample standard deviation across sessions. The separate end-to-end measurement includes decoding, preprocessing, transfer, inference and CPU label return.

## CPU unit checks

```bash
python -m unittest discover -s tests -v
```
