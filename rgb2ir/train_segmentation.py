import argparse
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from rgb2ir.data import MODALITIES, SegmentationDataset, in_channels, load_segmentation_data, other_folds
from rgb2ir.models import UNet
from rgb2ir.utils import EarlyStopper, get_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train a wound segmentation U-Net on one input modality.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--modality", required=True, choices=list(MODALITIES))
    parser.add_argument("--test-fold", type=int, required=True)
    parser.add_argument("--synth-root", default="outputs/synthetic_ir")
    parser.add_argument("--out", default="outputs/segmentation")
    parser.add_argument("--epochs", type=int, default=1000, help="upper bound, early stopping usually kicks in first")
    parser.add_argument("--patience", type=int, default=30, help="early stopping patience on the training loss")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    data = load_segmentation_data(args.data_root, other_folds(args.test_fold), args.modality, args.synth_root)
    loader = DataLoader(SegmentationDataset(data, augment=True), batch_size=args.batch_size, shuffle=True)
    print(f"{args.modality}, fold {args.test_fold}: training on {len(data['case_ids'])} images")

    model = UNet(in_channels=in_channels(args.modality)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    stopper = EarlyStopper(patience=args.patience)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch {epoch} | loss {epoch_loss / len(loader):.4f}")
        if stopper.early_stop(epoch_loss):
            print("Early stopping")
            break

    out_path = Path(args.out) / args.modality / f"fold{args.test_fold}.pth"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
