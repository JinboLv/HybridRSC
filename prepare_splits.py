"""Build CSV manifests from the existing RSCD train, val and test directories."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import CLASS_NAMES


CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}
SPLITS = ("train", "val", "test")


def _rows(directory, prefix):
    """Walk the official layout in path order, sorting one directory at a time."""
    with os.scandir(directory) as entries:
        for entry in sorted(entries, key=lambda item: item.name):
            if entry.name.startswith("."):
                continue
            relative = f"{prefix}/{entry.name}"
            if entry.is_dir():
                if prefix != "train" or entry.name not in CLASS_IDS:
                    raise ValueError(f"Unexpected RSCD directory: {relative}")
                yield from _rows(entry.path, relative)
                continue
            if not entry.name.lower().endswith((".jpg", ".jpeg")):
                continue
            # Example: 2022012523413511-wet-asphalt-smooth.jpg
            stem = entry.name.rsplit(".", 1)[0]
            label = stem.partition("-")[2].replace("-", "_")
            if label not in CLASS_IDS:
                raise ValueError(f"Unknown RSCD label in {relative}")
            if prefix.startswith("train/") and prefix != f"train/{label}":
                raise ValueError(f"Folder and filename labels disagree in {relative}")
            yield relative, CLASS_IDS[label]


def prepare_splits(root, output):
    """Validate all three manifests before publishing any of them."""
    output.mkdir(parents=True, exist_ok=True)
    paths = {split: output / f"{split}.csv" for split in SPLITS}
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists. Choose a new output directory.")

    counts = {}
    with TemporaryDirectory(dir=output) as tmp:
        for split, path in paths.items():
            count = 0
            seen = set()
            with (Path(tmp) / path.name).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(("relative_path", "class_id"))
                for relative, class_id in _rows(root / split, split):
                    writer.writerow((relative, class_id))
                    seen.add(class_id)
                    count += 1
            if not count:
                raise ValueError(f"No JPEG images found in {root / split}")
            if split == "train" and len(seen) != len(CLASS_NAMES):
                missing = [name for name, index in CLASS_IDS.items() if index not in seen]
                raise ValueError(f"Missing training classes: {', '.join(missing)}")
            counts[split] = count
        for path in paths.values():
            # A concurrent writer may have created a CSV during the scan.
            os.link(Path(tmp) / path.name, path)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="RSCD root containing train/, val/ and test/.")
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    try:
        counts = prepare_splits(args.data_root, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for split, count in counts.items():
        print(f"{split}.csv: {count:,} images")


if __name__ == "__main__":
    main()
