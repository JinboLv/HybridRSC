"""Benchmark FP32 eager or compiled inference latency, throughput, and peak GPU memory."""
import argparse
import json
import time

import torch

from engine.evaluator import fuse_views
from models import HybridRSC
from utils import load_model


def run_benchmark(model, batch_size=1, views=3, chunk_size=64, warmup=30, iters=50,
                  device="cuda", compile_model=False):
    if min(batch_size, views, chunk_size, iters) < 1 or warmup < 0:
        raise ValueError("Batch size, views, chunk size and iterations must be positive. "
                         "Warmup must be nonnegative.")
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = model.to(dev).eval()
    inputs = torch.randn(batch_size, views, 3, 224, 224, device=dev)

    def predict(views):
        return fuse_views(model, views, chunk_size=chunk_size)

    # The compiled graph includes chunking, softmax and view fusion.
    step = predict
    if compile_model:
        step = torch.compile(predict, mode="reduce-overhead", fullgraph=True, dynamic=False)

    with torch.inference_mode():
        for _ in range(warmup):
            step(inputs)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        times_ms = []
        for _ in range(iters):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            step(inputs)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    times = torch.tensor(times_ms, dtype=torch.float64)
    # Match the paper's midpoint convention for even sample counts.
    median_ms = torch.quantile(times, 0.5).item()
    p95_ms = float(torch.quantile(times, 0.95).item())
    peak_mib = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024 ** 2)
        if dev.type == "cuda"
        else None
    )
    return {
        "device": str(dev),
        "compiled": bool(compile_model),
        "batch_size": batch_size,
        "views": views,
        "chunk_size": chunk_size,
        "median_ms": round(median_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "throughput_img_s": round(batch_size * 1000.0 / median_ms, 2),
        "peak_memory_mib": round(peak_mib, 2) if peak_mib is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple("TSML"), help="Model size (default M without a checkpoint).")
    parser.add_argument("--checkpoint", help="Optional weights for the same variant.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--single-view", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--compile", action="store_true",
                        help="Benchmark with torch.compile(mode='reduce-overhead', fullgraph=True).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device) if args.checkpoint else HybridRSC(args.variant or "M")
    if args.variant and args.variant != model.variant:
        parser.error(f"--variant {args.variant} conflicts with the HybridRSC-{model.variant} checkpoint.")
    result = run_benchmark(
        model,
        batch_size=args.batch_size,
        views=1 if args.single_view else 3,
        chunk_size=args.chunk_size,
        warmup=args.warmup,
        iters=args.iters,
        device=args.device,
        compile_model=args.compile,
    )
    result["model"] = f"HybridRSC-{model.variant}"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
