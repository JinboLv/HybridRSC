"""Evaluate a fixed checkpoint with three-view (or single-view) probability averaging."""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from datasets import RSCDDataset, SingleViewTransform, ThreeViewTransform
from engine import evaluate
from utils import load_checkpoint, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--csv")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--single-view", action="store_true",
                        help="Evaluate using only the center crop instead of three views.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, metadata = load_checkpoint(args.checkpoint, args.device)
    config = load_config(args.config, default_variant=model.variant)
    requested = str(config["model"]["variant"]).upper()
    if requested != model.variant:
        parser.error(f"Config selects HybridRSC-{requested} but the checkpoint is "
                     f"HybridRSC-{model.variant}. Use the matching config or omit --config.")
    data = config["data"]
    transform = SingleViewTransform() if args.single_view else ThreeViewTransform()
    dataset = RSCDDataset(args.data_root or data["root"], args.csv or data["test_csv"], transform)
    batch_size = args.batch_size if args.batch_size is not None else config["training"]["eval_batch_size"]
    workers = args.workers if args.workers is not None else data["workers"]
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    metrics = evaluate(model, loader, args.device)
    print(json.dumps({**metadata, "views": 1 if args.single_view else 3, **metrics}, indent=2))


if __name__ == "__main__":
    main()
