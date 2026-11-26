import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms.functional import hflip, vflip, rotate, resized_crop

IMG_SIZE = (256, 256)
DEFAULT_SPLITS = Path(__file__).resolve().parent.parent / "splits" / "folds.csv"

MODALITIES = {
    "rgb_ir": ("rgb", "ir"),
    "rgb_synth": ("rgb", "synth"),
    "rgb": ("rgb",),
    "ir": ("ir",),
    "synth": ("synth",),
}
CHANNELS = {"rgb": 3, "ir": 1, "synth": 1}


def in_channels(modality):
    return sum(CHANNELS[source] for source in MODALITIES[modality])


def cases_for_folds(folds, splits_csv=DEFAULT_SPLITS):
    splits = pd.read_csv(splits_csv)
    if isinstance(folds, int):
        folds = [folds]
    splits = splits[splits["fold"].isin(folds)]
    return list(zip(splits["patient_id"], splits["case_id"]))


def other_folds(test_fold, n_folds=10):
    return [fold for fold in range(1, n_folds + 1) if fold != test_fold]


def case_paths(data_root, patient_id, case_id):
    prefix = os.path.join(data_root, patient_id, case_id)
    return {"rgb": f"{prefix}_rgb.png", "ir": f"{prefix}_ir.png", "gt": f"{prefix}_gt.png"}


def load_rgb(path):
    image = Image.open(path).convert("RGB").resize(IMG_SIZE)
    return np.array(image, dtype=np.float32) / 255.0


def load_gray(path):
    image = Image.open(path).convert("L").resize(IMG_SIZE)
    return np.array(image, dtype=np.float32) / 255.0


def load_mask(path, blur_kernel=None):
    mask = Image.open(path).convert("L").resize(IMG_SIZE)
    mask = (np.array(mask, dtype=np.float32) > 0).astype(np.float32)
    if blur_kernel:
        mask = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)
    return mask


def bounding_box(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x, y = int(xs.min()), int(ys.min())
    return x, y, int(xs.max()) + 1 - x, int(ys.max()) + 1 - y


def to_tensor_batch(images):
    batch = np.array(images, dtype=np.float32)
    if batch.ndim == 3:
        batch = batch[..., None]
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()


def synchronized_augment(tensors):
    if random.random() < 0.5:
        tensors = [hflip(t) for t in tensors]
    if random.random() < 0.5:
        tensors = [vflip(t) for t in tensors]

    angle = random.uniform(-15, 15)
    tensors = [rotate(t, angle) for t in tensors]

    top, left, height, width = RandomResizedCrop.get_params(tensors[0], scale=[0.8, 1.0], ratio=[0.9, 1.1])
    return [resized_crop(t, top, left, height, width, IMG_SIZE) for t in tensors]


def load_generator_data(data_root, folds, splits_csv=DEFAULT_SPLITS, blur_kernel=None):
    rgbs, irs, masks, roi_masks, case_ids, patient_ids = [], [], [], [], [], []
    for patient_id, case_id in cases_for_folds(folds, splits_csv):
        paths = case_paths(data_root, patient_id, case_id)
        if not all(os.path.exists(path) for path in paths.values()):
            print(f"Skipping {case_id}: missing files")
            continue
        rgbs.append(load_rgb(paths["rgb"]))
        irs.append(load_gray(paths["ir"]))
        masks.append(load_mask(paths["gt"], blur_kernel=blur_kernel))
        roi_masks.append(load_mask(paths["gt"]))
        case_ids.append(case_id)
        patient_ids.append(patient_id)

    if not case_ids:
        raise FileNotFoundError(f"No complete cases found for folds {folds} in {data_root}")
    return {
        "rgb": to_tensor_batch(rgbs),
        "ir": to_tensor_batch(irs),
        "mask": to_tensor_batch(masks),
        "roi_mask": to_tensor_batch(roi_masks),
        "case_ids": case_ids,
        "patient_ids": patient_ids,
    }


class GeneratorDataset(Dataset):
    def __init__(self, data, augment=False, roi_weight=5.0):
        self.rgb, self.ir, self.mask = data["rgb"], data["ir"], data["mask"]
        self.augment = augment
        self.roi_weight = roi_weight

    def __len__(self):
        return len(self.rgb)

    def __getitem__(self, idx):
        rgb, ir, mask = self.rgb[idx], self.ir[idx], self.mask[idx]
        if self.augment:
            rgb, ir, mask = synchronized_augment([rgb, ir, mask])
        weight_map = 1.0 + self.roi_weight * mask
        return rgb, ir, weight_map


def load_segmentation_data(data_root, folds, modality, synth_root=None, splits_csv=DEFAULT_SPLITS):
    sources = MODALITIES[modality]
    if "synth" in sources and synth_root is None:
        raise ValueError(f"Modality '{modality}' needs --synth-root (output of rgb2ir.generate_ir)")

    images, masks, case_ids = [], [], []
    for patient_id, case_id in cases_for_folds(folds, splits_csv):
        paths = case_paths(data_root, patient_id, case_id)
        if synth_root is not None:
            paths["synth"] = os.path.join(synth_root, patient_id, f"{case_id}_gen.png")
        needed = [paths[source] for source in sources] + [paths["gt"]]
        if not all(os.path.exists(path) for path in needed):
            print(f"Skipping {case_id}: missing files")
            continue

        channels = []
        for source in sources:
            if source == "rgb":
                channels.append(load_rgb(paths[source]))
            else:
                channels.append(load_gray(paths[source])[..., None])
        images.append(np.concatenate(channels, axis=2))
        masks.append(load_mask(paths["gt"]))
        case_ids.append(case_id)

    if not case_ids:
        raise FileNotFoundError(f"No complete cases found for folds {folds} (data root: {data_root}, synthetic IR root: {synth_root}).")
    return {"image": to_tensor_batch(images), "mask": to_tensor_batch(masks), "case_ids": case_ids}


class SegmentationDataset(Dataset):
    def __init__(self, data, augment=False):
        self.image, self.mask = data["image"], data["mask"]
        self.augment = augment

    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):
        image, mask = self.image[idx], self.mask[idx]
        if self.augment:
            image, mask = synchronized_augment([image, mask])
        return image, mask
