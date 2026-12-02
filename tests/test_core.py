"""CPU checks independent of private data and released checkpoints."""
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from benchmark import run_benchmark
from datasets import CLASS_NAMES, SingleViewTransform, ThreeViewTransform
from engine import predict_probabilities
from losses import balanced_softmax_loss
from metrics import recognition_metrics
from models import HybridRSC
from utils import load_config, load_model


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_variant_parameters(self):
        expected = {"T": 1536915, "S": 2206027, "M": 3906171, "L": 8754139}
        for variant, count in expected.items():
            with self.subTest(variant=variant):
                self.assertEqual(sum(p.numel() for p in HybridRSC(variant).parameters()), count)

    def test_model_and_checkpoint_loading(self):
        first = HybridRSC("T").eval()
        images = torch.randn(2, 3, 224, 224)
        with torch.inference_mode():
            logits = first(images)
            self.assertEqual(logits.shape, (2, 27))
        with tempfile.TemporaryDirectory() as tmp:
            plain_path = Path(tmp) / "plain.pt"
            wrapped_path = Path(tmp) / "wrapped.pt"
            torch.save(first.state_dict(), plain_path)
            torch.save({"model": first.state_dict(), "variant": "T"}, wrapped_path)
            for path in (plain_path, wrapped_path):
                loaded = load_model(path, device="cpu")
                with torch.inference_mode():
                    torch.testing.assert_close(logits, loaded(images), rtol=0, atol=0)

    def test_class_order(self):
        self.assertEqual(len(CLASS_NAMES), 27)
        self.assertEqual(len(set(CLASS_NAMES)), 27)
        self.assertEqual(CLASS_NAMES[0], "dry_asphalt_severe")
        self.assertEqual(CLASS_NAMES[-1], "wet_mud")

    def test_single_and_three_views(self):
        image = Image.new("RGB", (319, 420), (90, 120, 180))
        three = ThreeViewTransform()(image)
        single = SingleViewTransform()(image)
        self.assertEqual(three.shape, (3, 3, 224, 224))
        self.assertEqual(single.shape, (1, 3, 224, 224))
        torch.testing.assert_close(three[1:2], single, rtol=0, atol=0)
        model = HybridRSC("T").eval()
        for views in (three, single):
            probabilities = predict_probabilities(model, views.unsqueeze(0))
            self.assertEqual(probabilities.shape, (1, 27))
            torch.testing.assert_close(probabilities.sum(1), torch.ones(1))

    def test_balanced_softmax_large_counts(self):
        logits = torch.randn(2, 27, requires_grad=True)
        loss = balanced_softmax_loss(logits, torch.tensor([0, 26]), torch.arange(1, 28) * 7000)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_metrics(self):
        result = recognition_metrics(torch.eye(27, dtype=torch.int64), 0, 27)
        for metric in ["accuracy", "macro_recall", "macro_f1"]:
            self.assertEqual(result[metric], 1)

    def test_configurations_are_independent(self):
        folder = Path(__file__).resolve().parents[1] / "configs"
        for variant in "tsml":
            config = load_config(folder / f"hybridrsc_{variant}.yaml")
            self.assertEqual(config["model"]["variant"], variant.upper())
            self.assertEqual(config["training"]["batch_size"], 256)
            config["training"]["batch_size"] = 1
        self.assertEqual(load_config()["training"]["batch_size"], 256)

    def test_benchmark_cpu_smoke(self):
        result = run_benchmark(HybridRSC("T"), batch_size=1, views=1, warmup=1, iters=2, device="cpu")
        self.assertGreater(result["median_ms"], 0.0)
        self.assertGreater(result["throughput_img_s"], 0.0)
        self.assertIsNone(result["peak_memory_mib"])


if __name__ == "__main__":
    unittest.main()
