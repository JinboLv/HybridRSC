"""Regression checks for run isolation and data-loader seeding."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "run"
        self.output.mkdir()
        manifest = Path(tmp.name) / "samples.csv"
        rows = "".join(f"{i}.jpg,{i}\n" for i in range(27))
        manifest.write_text("relative_path,class_id\n" + rows, encoding="utf-8")
        self.argv = ["train.py", "--output", str(self.output), "--device", "cpu",
                     "--model", "T", "--seed", "3407", "--epochs", "2", "--workers", "0",
                     "--batch-size", "27", "--train-csv", str(manifest), "--val-csv", str(manifest)]

    def test_existing_run_is_untouched(self):
        for name in ("best.pt", "config.yaml", "train.jsonl", "unrelated.txt"):
            with self.subTest(name=name):
                path = self.output / name
                path.write_bytes(b"prior run")
                errors = io.StringIO()
                with patch("sys.argv", self.argv), redirect_stderr(errors), self.assertRaises(SystemExit) as exc:
                    train.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--output", errors.getvalue().splitlines()[-1])
                self.assertEqual(list(self.output.iterdir()), [path])
                self.assertEqual(path.read_bytes(), b"prior run")
                path.unlink()

    def test_empty_directory_and_epoch_seeds(self):
        seeds = []

        def train_epoch(model, loader, *args, **kwargs):
            seeds.append(loader.generator.initial_seed())
            return 0.1

        metrics = {"macro_f1": 0.5, "nll": 1.0}
        with (
            patch("sys.argv", self.argv),
            redirect_stdout(io.StringIO()),
            patch("train.train_one_epoch", train_epoch),
            patch("train.evaluate", return_value=metrics),
        ):
            train.main()
        self.assertEqual(seeds, [3407, 3408])
        lines = (self.output / "train.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        self.assertEqual([record["epoch"] for record in records], [1, 2])
        for record in records:
            self.assertEqual(record["variant"], "T")
            self.assertEqual(record["seed"], 3407)
            self.assertEqual(record["output"], str(self.output))
