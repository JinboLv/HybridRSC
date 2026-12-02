"""Training augmentation and deterministic evaluation crop transforms."""
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def training_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.45, 0.65), ratio=(1, 1),
                                     interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.15, 0.15, 0.10, 0.02),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])


class ThreeViewTransform:
    """Resize shorter side to 256 and take top, center, and bottom 224x224 crops."""

    def __init__(self):
        self.resize = transforms.Resize(256, interpolation=InterpolationMode.BICUBIC)

    def __call__(self, image):
        image = self.resize(image)
        width, height = image.size
        left = int(round((width - 224) / 2))
        tops = (0, int(round((height - 224) / 2)), height - 224)
        return torch.stack([
            TF.normalize(TF.to_tensor(TF.crop(image, top, left, 224, 224)), MEAN, STD)
            for top in tops
        ])


class SingleViewTransform:
    """Resize shorter side to 256 and take a single centered 224x224 crop."""

    def __init__(self):
        self.resize = transforms.Resize(256, interpolation=InterpolationMode.BICUBIC)

    def __call__(self, image):
        image = self.resize(image)
        width, height = image.size
        left = int(round((width - 224) / 2))
        top = int(round((height - 224) / 2))
        crop = TF.normalize(TF.to_tensor(TF.crop(image, top, left, 224, 224)), MEAN, STD)
        return crop.unsqueeze(0)
