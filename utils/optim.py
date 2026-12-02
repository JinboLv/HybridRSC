"""AdamW parameter groups and per-update warm-up/cosine scheduling."""
import math

import torch


def build_optimizer_and_scheduler(model, training, steps_per_epoch):
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": training["lr_backbone"]},
        {"params": model.head.parameters(), "lr": training["lr_head"]},
    ], weight_decay=training["weight_decay"], betas=tuple(training["betas"]))
    epochs = training["epochs"]
    total = epochs * steps_per_epoch
    warmup = min(training["warmup_epochs"], epochs) * steps_per_epoch

    def factor(step, base_lr):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(max((step - warmup) / max(total - warmup, 1), 0), 1)
        minimum = training["min_lr"] / base_lr
        return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [lambda step, lr=group["lr"]: factor(step, lr)
                    for group in optimizer.param_groups])
    return optimizer, scheduler
