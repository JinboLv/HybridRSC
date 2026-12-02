"""Manifest checks using empty files named like official RSCD images."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from datasets import CLASS_NAMES
from prepare_splits import prepare_splits


class PrepareSplitsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "RSCD"
        self.output = Path(tmp.name) / "splits"
        for name in reversed(CLASS_NAMES):
            folder = self.root / "train" / name
            folder.mkdir(parents=True)
            label = name if name.endswith("_snow") else name.replace("_", "-")
            (folder / f"1-{label}.jpg").touch()
        for split in ("val", "test"):
            (self.root / split).mkdir()
        (self.root / "val/2-ice.jpg").touch()
        (self.root / "val/1-wet-asphalt-smooth.jpg").touch()
        (self.root / "test/3-fresh_snow.jpg").touch()

    def rows(self, name):
        with (self.output / name).open(newline="", encoding="utf-8") as handle:
            return list(csv.reader(handle))

    def test_preserves_split_order_and_class_ids(self):
        counts = prepare_splits(self.root, self.output)
        self.assertEqual(counts, {"train": 27, "val": 2, "test": 1})
        self.assertEqual(self.rows("val.csv"), [
            ["relative_path", "class_id"],
            ["val/1-wet-asphalt-smooth.jpg", "21"], ["val/2-ice.jpg", "9"],
        ])
        self.assertEqual(self.rows("test.csv")[1], ["test/3-fresh_snow.jpg", "8"])
        train = self.rows("train.csv")[1:]
        self.assertEqual([int(row[1]) for row in train], list(range(27)))
        self.assertEqual(train[0][0], "train/dry_asphalt_severe/1-dry-asphalt-severe.jpg")

    def test_invalid_label_leaves_no_partial_manifests(self):
        (self.root / "test/4-unknown.jpg").touch()
        with self.assertRaisesRegex(ValueError, "Unknown RSCD label"):
            prepare_splits(self.root, self.output)
        self.assertFalse(list(self.output.glob("*.csv")))

    def test_inconsistent_training_label(self):
        (self.root / "train/ice/2-dry-mud.jpg").touch()
        with self.assertRaisesRegex(ValueError, "labels disagree"):
            prepare_splits(self.root, self.output)

    def test_missing_training_class(self):
        (self.root / "train/ice/1-ice.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "Missing training classes: ice"):
            prepare_splits(self.root, self.output)

    def test_concurrent_writer(self):
        path = self.output / "train.csv"

        def write_first(directory, prefix):
            if prefix == "test":
                path.write_text("existing", encoding="utf-8")
            return [(f"{prefix}/{name}.jpg", i) for i, name in enumerate(CLASS_NAMES)]

        with patch("prepare_splits._rows", side_effect=write_first):
            with self.assertRaises(FileExistsError):
                prepare_splits(self.root, self.output)
        self.assertEqual(path.read_text(encoding="utf-8"), "existing")

    def test_empty_split(self):
        (self.root / "test/3-fresh_snow.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "No JPEG images"):
            prepare_splits(self.root, self.output)

    def test_refuses_to_overwrite(self):
        self.output.mkdir()
        path = self.output / "val.csv"
        path.write_text("existing", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prepare_splits(self.root, self.output)
        self.assertEqual(path.read_text(encoding="utf-8"), "existing")
        self.assertFalse((self.output / "train.csv").exists())
