"""Balanced Softmax using FP32 training class counts."""
import torch


def balanced_softmax_loss(logits, targets, class_counts):
    if (class_counts <= 0).any():
        raise ValueError("The training split must contain all 27 classes")
    counts = class_counts.to(device=logits.device, dtype=torch.float32)
    return torch.nn.functional.cross_entropy(logits.float() + counts.log(), targets)
