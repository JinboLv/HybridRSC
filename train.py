"""Train HybridRSC using a model-specific configuration and optional overrides."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets import RSCDDataset, ThreeViewTransform, training_transform
from engine import evaluate, train_one_epoch
from models import HybridRSC
from utils import build_optimizer_and_scheduler, load_config, save_config, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", choices=tuple("TSML"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--train-csv", type=Path)
    parser.add_argument("--val-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config_path = args.config
    if config_path is None and args.model is not None:
        config_path = Path(__file__).resolve().parent / "configs" / f"hybridrsc_{args.model.lower()}.yaml"
    config = load_config(config_path)
    model_config, data, training = config["model"], config["data"], config["training"]
    if args.model is not None:
        model_config["variant"] = args.model
    for argument, key in [("data_root", "root"), ("train_csv", "train_csv"),
                          ("val_csv", "val_csv"), ("workers", "workers")]:
        value = getattr(args, argument)
        if value is not None:
            data[key] = str(value) if isinstance(value, Path) else value
    for key in ["output", "seed", "epochs", "batch_size", "warmup_epochs"]:
        value = getattr(args, key)
        if value is not None:
            training[key] = str(value) if isinstance(value, Path) else value
    if (training["epochs"] < 1 or training["batch_size"] < 1
            or data["workers"] < 0 or training["warmup_epochs"] < 0):
        parser.error("epochs/batch-size must be positive; workers/warmup-epochs nonnegative")
    seed_everything(training["seed"])
    device = torch.device(args.device)
    model = HybridRSC(**model_config).to(device)
    dataset = RSCDDataset(data["root"], data["train_csv"], training_transform())
    validation = RSCDDataset(data["root"], data["val_csv"], ThreeViewTransform())
    generator = torch.Generator()
    loader = DataLoader(dataset, batch_size=training["batch_size"], shuffle=True,
                        drop_last=True, num_workers=data["workers"], generator=generator,
                        pin_memory=device.type == "cuda")
    val_loader = DataLoader(validation, batch_size=training["eval_batch_size"],
                            num_workers=data["workers"], pin_memory=device.type == "cuda")
    if not len(loader):
        parser.error("Training split is smaller than batch-size with drop_last=True")
    counts = dataset.class_counts().to(device)
    if (counts <= 0).any():
        parser.error("The training split must contain all 27 classes")
    optimizer, scheduler = build_optimizer_and_scheduler(model, training, len(loader))
    output = Path(training["output"])
    output.mkdir(parents=True, exist_ok=True)
    save_config(config, output / "config.yaml")
    best = (-1.0, -float("inf"))
    for epoch in range(1, training["epochs"] + 1):
        generator.manual_seed(training["seed"] + epoch)
        loss = train_one_epoch(model, loader, optimizer, scheduler, counts, device,
                               amp=training["amp"], clip_grad_norm=training["clip_grad_norm"])
        metrics = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "loss": loss, **metrics}
        print(json.dumps(record), flush=True)
        with (output / "train.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        score = (metrics["macro_f1"], -metrics["nll"])
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "variant": model.variant,
                        "epoch": epoch, "seed": training["seed"], "metrics": metrics,
                        "config": config}, output / "best.pt")


if __name__ == "__main__":
    main()
