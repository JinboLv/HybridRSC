"""Accuracy, macro-recall, macro-F1 and negative log likelihood."""


def recognition_metrics(confusion, nll, samples):
    if not samples:
        raise ValueError("The evaluation loader is empty")
    counts = confusion.double()
    tp, actual, predicted = counts.diag(), counts.sum(1), counts.sum(0)
    return {
        "samples": samples,
        "accuracy": (tp.sum() / samples).item(),
        "macro_recall": (tp / actual.clamp_min(1)).mean().item(),
        "macro_f1": (2 * tp / (actual + predicted).clamp_min(1)).mean().item(),
        "nll": nll / samples,
    }
