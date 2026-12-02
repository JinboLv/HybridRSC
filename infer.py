"""Predict road surface classes for an RGB image."""
import argparse
import json

import torch
from PIL import Image

from datasets import CLASS_NAMES, SingleViewTransform, ThreeViewTransform
from engine import predict_probabilities
from utils import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--single-view", action="store_true",
                        help="Use only the centered 224x224 crop instead of three views.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 1 <= args.topk <= 27:
        parser.error("topk must be in [1, 27]")
    model = load_model(args.checkpoint, args.device)
    transform = SingleViewTransform() if args.single_view else ThreeViewTransform()
    with Image.open(args.image) as image:
        views = transform(image.convert("RGB")).unsqueeze(0).to(args.device)
    scores, indices = predict_probabilities(model, views)[0].topk(args.topk)
    result = [{"class": CLASS_NAMES[index], "probability": score}
              for index, score in zip(indices.tolist(), scores.tolist())]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
