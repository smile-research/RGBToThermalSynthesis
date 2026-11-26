import argparse
import csv
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader

from rgb2ir.data import GeneratorDataset, load_generator_data, other_folds
from rgb2ir.losses import discriminator_loss, generator_loss
from rgb2ir.models import Discriminator, Generator
from rgb2ir.utils import get_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train the RGB -> IR cGAN on every fold except --test-fold.")
    parser.add_argument("--data-root", required=True, help="WoundsDB directory with case_*/ subfolders")
    parser.add_argument("--test-fold", type=int, required=True, help="held-out fold (1-10)")
    parser.add_argument("--out", default="outputs/generator")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--roi-weight", type=float, default=5.0,
                        help="extra L1 weight on wound pixels. 0 = plain L1 over the whole image")
    parser.add_argument("--mask-blur", type=int, default=0, help="Gaussian kernel size to soften the wound mask (0 = off)")
    parser.add_argument("--l1-lambda", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out) / f"fold{args.test_fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_generator_data(args.data_root, other_folds(args.test_fold), blur_kernel=args.mask_blur)
    dataset = GeneratorDataset(data, augment=True, roi_weight=args.roi_weight)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    print(f"Fold {args.test_fold}: training on {len(dataset)} images")

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    gen_optimizer = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    disc_optimizer = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    log_path = out_dir / "losses.csv"
    with open(log_path, "w", newline="") as log:
        csv.writer(log).writerow(["epoch", "gen_total", "gen_adv", "gen_l1", "disc"])

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        totals = {"gen_total": 0.0, "gen_adv": 0.0, "gen_l1": 0.0, "disc": 0.0}

        for rgb, ir, weight_map in loader:
            rgb, ir, weight_map = rgb.to(device), ir.to(device), weight_map.to(device)
            gen_optimizer.zero_grad()
            disc_optimizer.zero_grad()

            fake_ir = generator(rgb)
            disc_loss = discriminator_loss(discriminator(rgb, ir), discriminator(rgb, fake_ir.detach()))
            gen_total, gen_adv, gen_l1 = generator_loss(
                discriminator(rgb, fake_ir), 
                fake_ir, 
                ir, 
                weight_map,
                l1_lambda=args.l1_lambda
            )

            gen_total.backward()
            gen_optimizer.step()
            disc_loss.backward()
            disc_optimizer.step()

            totals["gen_total"] += gen_total.item()
            totals["gen_adv"] += gen_adv.item()
            totals["gen_l1"] += gen_l1.item()
            totals["disc"] += disc_loss.item()

        means = {name: total / len(loader) for name, total in totals.items()}
        with open(log_path, "a", newline="") as log:
            csv.writer(log).writerow([epoch] + [f"{value:.6f}" for value in means.values()])
        print(f"Epoch {epoch}/{args.epochs} | G {means['gen_total']:.4f} (adv {means['gen_adv']:.4f}, L1 {means['gen_l1']:.4f}) | D {means['disc']:.4f}")

    torch.save(generator.state_dict(), out_dir / "generator.pth")
    torch.save(discriminator.state_dict(), out_dir / "discriminator.pth")
    print(f"Saved models to {out_dir}")


if __name__ == "__main__":
    main()
