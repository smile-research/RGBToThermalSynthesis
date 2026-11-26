import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from rgb2ir.data import bounding_box, load_generator_data
from rgb2ir.metrics import IMAGE_METRICS, image_metrics
from rgb2ir.models import Generator
from rgb2ir.utils import get_device, ir_to_uint8, load_state


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic IR for the held-out fold and score it against the real IR.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--test-fold", type=int, required=True)
    parser.add_argument("--generator", help="checkpoint (default: outputs/generator/fold<k>/generator.pth)")
    parser.add_argument("--synth-root", default="outputs/synthetic_ir")
    parser.add_argument("--results", default="outputs/results")
    parser.add_argument("--panels", help="also save side-by-side images here")
    return parser.parse_args()


def save_panels(out_dir, case_id, rgb, real_ir, fake_ir, roi, error_range):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.imsave(out_dir / f"{case_id}_rgb.png", rgb)
    plt.imsave(out_dir / f"{case_id}_gt.png", real_ir, cmap="viridis")
    plt.imsave(out_dir / f"{case_id}_gen.png", fake_ir, cmap="viridis")
    plt.imsave(out_dir / f"{case_id}_error.png", np.abs(real_ir - fake_ir), cmap="inferno", vmin=error_range[0], vmax=error_range[1])
    if roi is not None:
        x, y, width, height = roi
        with_box = np.ascontiguousarray((rgb * 255).astype(np.uint8))
        cv2.rectangle(with_box, (x, y), (x + width - 1, y + height - 1), (0, 0, 255), 1)
        plt.imsave(out_dir / f"{case_id}_roi.png", with_box)


def main():
    args = parse_args()
    device = get_device()
    fold = args.test_fold
    checkpoint = args.generator or f"outputs/generator/fold{fold}/generator.pth"
    generator = load_state(Generator(), checkpoint, device)

    data = load_generator_data(args.data_root, fold)
    with torch.no_grad():
        fake_irs = torch.cat([generator(rgb[None].to(device)).cpu() for rgb in data["rgb"]])

    rows = []
    for i, case_id in enumerate(data["case_ids"]):
        fake_ir = fake_irs[i:i + 1].to(device)
        real_ir = data["ir"][i:i + 1].to(device)
        roi = bounding_box(data["roi_mask"][i, 0].numpy())

        out_path = Path(args.synth_root) / data["patient_ids"][i] / f"{case_id}_gen.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ir_to_uint8(fake_irs[i, 0].numpy())).save(out_path)

        row = {"case_id": case_id, "fold": fold}
        for name, value in image_metrics(fake_ir, real_ir).items():
            row[f"full_{name}"] = value
        if roi is not None:
            for name, value in image_metrics(fake_ir, real_ir, roi=roi).items():
                row[f"roi_{name}"] = value
            row["roi_bbox"] = " ".join(map(str, roi))
        rows.append(row)
        print(f"{case_id}: SSIM full {row['full_ssim']:.3f} | ROI {row.get('roi_ssim', float('nan')):.3f}")

    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(results_dir / f"generation_metrics_fold{fold}.csv", index=False)
    print(results[[f"{scope}_{name}" for scope in ("full", "roi") for name in IMAGE_METRICS]].mean().round(3).to_string())

    if args.panels:
        errors = (fake_irs - data["ir"]).abs()
        error_range = (float(errors.min()), float(errors.max()))
        for i, case_id in enumerate(data["case_ids"]):
            save_panels(
                Path(args.panels) / f"fold{fold}", 
                case_id,
                data["rgb"][i].permute(1, 2, 0).numpy(), 
                data["ir"][i, 0].numpy(),
                fake_irs[i, 0].numpy(), 
                bounding_box(data["roi_mask"][i, 0].numpy()), 
                error_range
            )


if __name__ == "__main__":
    main()
