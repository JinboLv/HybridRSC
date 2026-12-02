"""Three-view probability fusion and dataset evaluation."""
import torch

from metrics import recognition_metrics


def fuse_views(model, views, chunk_size=64):
    """Tensor operations shared by evaluation and the full-graph benchmark."""
    batch, count, channels, height, width = views.shape
    crops = views.reshape(batch * count, channels, height, width)
    probabilities = torch.cat([model(chunk).float().softmax(-1)
                               for chunk in crops.split(chunk_size)])
    return probabilities.reshape(batch, count, 27).mean(1)


@torch.inference_mode()
def predict_probabilities(model, views, chunk_size=64):
    return fuse_views(model, views, chunk_size)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    confusion = torch.zeros(27, 27, dtype=torch.int64)
    nll, samples = 0.0, 0
    for views, target in loader:
        probabilities = predict_probabilities(model, views.to(device))
        target = target.to(device)
        prediction = probabilities.argmax(1)
        confusion += torch.bincount(target * 27 + prediction, minlength=27 * 27).cpu().reshape(27, 27)
        true_probability = probabilities.gather(1, target[:, None]).squeeze(1)
        nll -= true_probability.clamp_min(1e-12).log().sum().item()
        samples += target.numel()
    return recognition_metrics(confusion, nll, samples)
