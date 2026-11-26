import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from rgb2ir.data import MODALITIES, in_channels, load_segmentation_data
from rgb2ir.metrics import segmentation_metrics
from rgb2ir.models import UNet
from rgb2ir.utils import get_device, load_state


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a segmentation U-Net on its held-out fold.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--modality", required=True, choices=list(MODALITIES))
    parser.add_argument("--test-fold", type=int, required=True)
    parser.add_argument("--model", help="checkpoint (default: outputs/segmentation/<modality>/fold<k>.pth)")
    parser.add_argument("--synth-root", default="outputs/synthetic_ir")
    parser.add_argument("--results", default="outputs/results")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-bootstraps", type=int, default=1000, help="resamples for the AUC confidence interval. 0 = skip")
    parser.add_argument("--vis", help="also save box/overlay images here")
    return parser.parse_args()


def save_visualizations(out_dir, case_id, rgb, prediction, metrics):
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.ascontiguousarray((rgb * 255).astype(np.uint8))

    # green = predicted regions, red = ground truth
    boxes = rgb.copy()
    for x1, y1, x2, y2 in metrics["pred_bboxes"]:
        cv2.rectangle(boxes, (x1, y1), (x2, y2), (0, 255, 0), 1)
    for x1, y1, x2, y2 in metrics["gt_bboxes"]:
        cv2.rectangle(boxes, (x1, y1), (x2, y2), (255, 0, 0), 1)
    plt.imsave(out_dir / f"{case_id}_boxes.png", boxes)

    overlay = rgb.copy()
    overlay[prediction == 1] = [0, 0, 255]
    plt.imsave(out_dir / f"{case_id}_seg.png", overlay)


def main():
    args = parse_args()
    device = get_device()
    fold = args.test_fold
    checkpoint = args.model or f"outputs/segmentation/{args.modality}/fold{fold}.pth"
    model = load_state(UNet(in_channels=in_channels(args.modality)), checkpoint, device)

    data = load_segmentation_data(args.data_root, fold, args.modality, args.synth_root)
    has_rgb = "rgb" in MODALITIES[args.modality]

    rows = []
    for i, case_id in enumerate(data["case_ids"]):
        with torch.no_grad():
            prob = torch.sigmoid(model(data["image"][i:i + 1].to(device)))[0, 0].cpu().numpy()
        target = data["mask"][i, 0].numpy()
        metrics = segmentation_metrics(prob, target, threshold=args.threshold, n_bootstraps=args.n_bootstraps)
        rows.append({"case_id": case_id, "fold": fold, **metrics})
        print(f"{case_id}: F1 {metrics['f1']:.3f} | MCC {metrics['mcc']:.3f}")

        if args.vis and has_rgb:
            rgb = data["image"][i, :3].permute(1, 2, 0).numpy()
            prediction = (prob > args.threshold).astype(np.uint8)
            save_visualizations(Path(args.vis) / args.modality / f"fold{fold}", case_id, rgb, prediction, metrics)

    out_dir = Path(args.results) / "segmentation"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / f"{args.modality}_fold{fold}.csv", index=False)
    print(results[["acc", "pre", "re", "f1", "mcc", "mc"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
