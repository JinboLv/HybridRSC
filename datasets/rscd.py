"""CSV-backed RSCD image dataset."""
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class RSCDDataset(Dataset):
    """Read relative_path,class_id columns; additional manifest columns are allowed."""
    def __init__(self, root, manifest, transform):
        self.root, self.transform = Path(root), transform
        with Path(manifest).open(newline="", encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError("The manifest is empty")
        if any(not row.get("relative_path") or not 0 <= int(row["class_id"]) < 27
               for row in self.rows):
            raise ValueError("Each row needs a relative_path and class_id in [0, 26]")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["relative_path"]) as image:
            image = self.transform(image.convert("RGB"))
        return image, int(row["class_id"])

    def class_counts(self):
        return torch.bincount(torch.tensor([int(row["class_id"]) for row in self.rows]),
                              minlength=27)
