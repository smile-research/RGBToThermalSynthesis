import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure

IMAGE_METRICS = ["mse", "nmse", "rmse", "mae", "psnr", "ssim"]
EPS = 1e-6


def image_metrics(generated, target, roi=None, data_range=1.0):
    if roi is not None:
        x, y, width, height = roi
        generated = generated[..., y:y + height, x:x + width]
        target = target[..., y:y + height, x:x + width]

    error = generated - target
    mse = torch.mean(error ** 2)
    return {
        "mse": mse.item(),
        "nmse": (mse / (torch.mean(target ** 2) + 1e-8)).item(),
        "rmse": torch.sqrt(mse).item(),
        "mae": torch.mean(torch.abs(error)).item(),
        "psnr": peak_signal_noise_ratio(generated, target, data_range=data_range).item(),
        "ssim": structural_similarity_index_measure(generated, target, data_range=data_range).item(),
    }


def find_regions(binary_mask, min_box_area=50):
    mask = (binary_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        _, _, width, height = cv2.boundingRect(contour)
        if width * height >= min_box_area:
            regions.append(contour)
    return regions


def bounding_boxes(regions):
    boxes = []
    for contour in regions:
        x, y, width, height = cv2.boundingRect(contour)
        boxes.append([x, y, x + width, y + height])
    return boxes


def mean_confidence(prob, regions):
    region_means = []
    for contour in regions:
        inside = np.zeros(prob.shape, dtype=np.uint8)
        cv2.drawContours(inside, [contour], -1, 1, thickness=cv2.FILLED)
        region_means.append(round(float(np.mean(prob[inside == 1])), 4))
    return float(np.mean(region_means)) if region_means else 0.0


def segmentation_metrics(prob, target, threshold=0.5, n_bootstraps=1000, confidence_level=0.95):
    prediction = (prob > threshold).astype(np.float32)
    predicted, actual = prediction.ravel(), target.ravel()

    tp = np.sum((predicted == 1) & (actual == 1))
    fp = np.sum((predicted == 1) & (actual == 0))
    fn = np.sum((predicted == 0) & (actual == 1))
    tn = np.sum((predicted == 0) & (actual == 0))

    precision = tp / (tp + fp + EPS)
    recall = tp / (tp + fn + EPS)
    mcc = (tp * tn - fp * fn) / (np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + EPS)
    auc, auc_low, auc_high = auc_with_bootstrap_ci(prob.ravel(), actual, n_bootstraps, confidence_level)
    predicted_regions = find_regions(prediction)

    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "pre": float(precision),
        "re": float(recall),
        "spe": float(tn / (tn + fp + EPS)),
        "acc": float((tp + tn) / (tp + tn + fp + fn + EPS)),
        "f1": float(2 * precision * recall / (precision + recall + EPS)),
        "iou": float(tp / (tp + fp + fn + EPS)),
        "npv": float(tn / (tn + fn + EPS)),
        "fpr": float(fp / (fp + tn + EPS)),
        "mcc": float(mcc),
        "auc": auc, "auc_ci_low": auc_low, "auc_ci_high": auc_high,
        "pred_bboxes": bounding_boxes(predicted_regions),
        "gt_bboxes": bounding_boxes(find_regions(target)),
        "mc": mean_confidence(prob, predicted_regions),
    }


def auc_with_bootstrap_ci(scores, target, n_bootstraps, confidence_level):
    try:
        auc = roc_auc_score(target, scores)
    except ValueError:
        return np.nan, np.nan, np.nan
    if n_bootstraps <= 0:
        return float(auc), np.nan, np.nan

    rng = np.random.RandomState(42)
    bootstrap_aucs = []
    for _ in range(n_bootstraps):
        sample = rng.randint(0, len(scores), len(scores))
        if len(np.unique(target[sample])) < 2:
            continue
        bootstrap_aucs.append(roc_auc_score(target[sample], scores[sample]))

    alpha = 1 - confidence_level
    low = np.percentile(bootstrap_aucs, alpha / 2 * 100)
    high = np.percentile(bootstrap_aucs, (1 - alpha / 2) * 100)
    return float(auc), float(low), float(high)
