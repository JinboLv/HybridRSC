"""CPU regressions for public checkpoints, evaluation and timing."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

import torch

import benchmark
import evaluate
from models import HybridRSC
from utils import load_checkpoint, load_model


class ReleaseTests(unittest.TestCase):
    def test_loading_failure_never_disables_weights_only(self):
        with patch("torch.load", side_effect=pickle.UnpicklingError("unsupported")) as load:
            with self.assertRaises(pickle.UnpicklingError):
                load_model("unknown.pt")
        load.assert_called_once_with(Path("unknown.pt"), map_location="cpu", weights_only=True)

    def test_weight_provenance(self):
        filename = "hybridrsc_t_rscd_bs256_seed3407_ep59.pt"
        payload = {"model": HybridRSC("T").state_dict(), "epoch": 59}
        with patch("torch.load", return_value=payload):
            _, info = load_checkpoint(filename)
            self.assertEqual((info["variant"], info["epoch"]), ("T", 59))
            self.assertEqual((info["seed"], info["seed_source"]), (3407, "filename"))
            _, renamed = load_checkpoint("best.pt")
            self.assertIsNone(renamed["seed"])
            _, mislabeled = load_checkpoint(filename.replace("_t_", "_m_"))
            self.assertIsNone(mislabeled["seed"])
            payload["seed"] = 3409
            _, trained = load_checkpoint(filename)
            self.assertEqual((trained["seed"], trained["seed_source"]), (3409, "checkpoint"))

    def test_unsupported_or_incomplete_weights(self):
        partial = HybridRSC("T").state_dict()
        del partial["head.weight"]
        for weights in ({"other": torch.zeros(2)}, partial):
            with patch("torch.load", return_value=weights):
                with self.assertRaisesRegex(ValueError, "gated-attn-v1"):
                    load_model("other.pt")

    def test_conflicting_variant_is_rejected_before_evaluation(self):
        config = Path(__file__).resolve().parents[1] / "configs" / "hybridrsc_m.yaml"
        argv = ["evaluate.py", "--checkpoint", "t.pt", "--config", str(config), "--device", "cpu"]
        errors = io.StringIO()
        with patch("sys.argv", argv), patch("torch.load", return_value=HybridRSC("T").state_dict()):
            with redirect_stderr(errors), self.assertRaises(SystemExit):
                evaluate.main()
        self.assertIn("HybridRSC-M but the checkpoint is HybridRSC-T", errors.getvalue())

    def test_even_median_and_throughput(self):
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                    torch.nn.Linear(3, 27))
        with patch("benchmark.time.perf_counter", side_effect=[0., 0.001, 1., 1.003]):
            result = benchmark.run_benchmark(model, warmup=0, iters=2, device="cpu")
        self.assertEqual(result["median_ms"], 2.0)
        self.assertEqual(result["throughput_img_s"], 500.0)
        with self.assertRaises(ValueError):
            benchmark.run_benchmark(model, iters=0, device="cpu")
