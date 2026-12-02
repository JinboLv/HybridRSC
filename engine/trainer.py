"""One epoch of single-device training."""
import torch

from losses import balanced_softmax_loss


def train_one_epoch(model, loader, optimizer, scheduler, class_counts, device,
                    *, amp=True, clip_grad_norm=5.0):
    model.train()
    loss_sum = 0.0
    for images, target in loader:
        images, target = images.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and amp):
            loss = balanced_softmax_loss(model(images), target, class_counts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
        optimizer.step()
        scheduler.step()
        loss_sum += loss.item()
    if not len(loader):
        raise ValueError("The training loader is empty")
    return loss_sum / len(loader)
