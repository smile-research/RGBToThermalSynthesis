import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from rgb2ir.data import load_rgb, to_tensor_batch
from rgb2ir.models import Generator, UNet
from rgb2ir.utils import get_device, ir_to_uint8, load_state


def main():
    parser = argparse.ArgumentParser(description="Synthesize IR (and optionally segment the wound) for RGB photos.")
    parser.add_argument("images", nargs="+", help="RGB images")
    parser.add_argument("--generator", required=True)
    parser.add_argument("--segmenter", help="rgb_synth U-Net checkpoint (optional)")
    parser.add_argument("--out", default="predictions")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = get_device()
    generator = load_state(Generator(), args.generator, device)
    segmenter = load_state(UNet(in_channels=4), args.segmenter, device) if args.segmenter else None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in args.images:
        name = Path(path).stem
        rgb = to_tensor_batch([load_rgb(path)]).to(device)
        with torch.no_grad():
            fake_ir = generator(rgb)[0, 0].cpu().numpy()
        fake_ir_8bit = ir_to_uint8(fake_ir)
        Image.fromarray(fake_ir_8bit).save(out_dir / f"{name}_ir.png")
        plt.imsave(out_dir / f"{name}_ir_viridis.png", fake_ir, cmap="viridis")

        if segmenter is not None:
            ir_input = torch.from_numpy(fake_ir_8bit.astype(np.float32) / 255.0)[None, None].to(device)
            with torch.no_grad():
                prob = torch.sigmoid(segmenter(torch.cat([rgb, ir_input], dim=1)))[0, 0].cpu().numpy()
            mask = ((prob > args.threshold) * 255).astype(np.uint8)
            Image.fromarray(mask).save(out_dir / f"{name}_mask.png")
        print(f"{path} -> {out_dir}")


if __name__ == "__main__":
    main()
