import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rgb2ir.data import load_generator_data
from rgb2ir.models import Generator, UNet
from rgb2ir.utils import get_device, load_state


def parse_args():
    parser = argparse.ArgumentParser(description="Time RGB -> synthetic IR -> segmentation, per image.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--generators", default="outputs/generator", help="contains fold<k>/generator.pth")
    parser.add_argument("--segmenters", default="outputs/segmentation/rgb_synth", help="contains fold<k>.pth")
    parser.add_argument("--out", default="outputs/results/profiling.json")
    parser.add_argument("--warmup", type=int, default=3)
    return parser.parse_args()


def timed(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000.0


def main():
    args = parse_args()
    device = get_device()
    timings = {"generation_ms": [], "concat_ms": [], "segmentation_ms": [], "total_ms": []}

    for fold in args.folds:
        generator = load_state(Generator(), f"{args.generators}/fold{fold}/generator.pth", device)
        segmenter = load_state(UNet(in_channels=4), f"{args.segmenters}/fold{fold}.pth", device)
        rgbs = load_generator_data(args.data_root, fold)["rgb"]

        with torch.no_grad():
            first = rgbs[0:1].to(device)
            for _ in range(args.warmup):
                segmenter(torch.cat([first, generator(first)], dim=1))

            for i in range(len(rgbs)):
                rgb = rgbs[i:i + 1].to(device)
                fake_ir, generation_ms = timed(lambda: generator(rgb), device)
                model_input, concat_ms = timed(lambda: torch.cat([rgb, fake_ir], dim=1), device)
                _, segmentation_ms = timed(lambda: segmenter(model_input), device)

                timings["generation_ms"].append(generation_ms)
                timings["concat_ms"].append(concat_ms)
                timings["segmentation_ms"].append(segmentation_ms)
                timings["total_ms"].append(generation_ms + concat_ms + segmentation_ms)
        print(f"Fold {fold}: {np.mean(timings['total_ms'][-len(rgbs):]):.2f} ms/image")

    summary = {name: {"mean": float(np.mean(values)), "std": float(np.std(values))} for name, values in timings.items()}
    summary["n_images"] = len(timings["total_ms"])
    summary["device"] = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
