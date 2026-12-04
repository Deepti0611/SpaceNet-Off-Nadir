import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ============================================================
# PROJECT ROOT AND IMPORTS
# ============================================================

# This script is saved in:
# models/unet_resnet34_geometric/evaluate_unet_resnet34_geometric.py

ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
sys.path.insert(0, ROOT_DIR)

from ml_pipeline.pytorch_dataset import SpaceNetDataset
from models.unet_resnet34.unet_resnet34_model import get_model


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(ROOT_DIR, "dataset", "metadata.csv")

CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "checkpoints",
    "unet_resnet34_geometric_best.pth"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(prediction, target):

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = np.logical_and(prediction, target).sum()
    fp = np.logical_and(prediction, np.logical_not(target)).sum()
    fn = np.logical_and(np.logical_not(prediction), target).sum()

    iou = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) > 0 else 0.0
    )

    dice = (
        (2 * tp) / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) > 0 else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    return tp, fp, fn, iou, dice, precision, recall, f1


# ============================================================
# LOAD MODEL
# ============================================================

print("Device:", DEVICE)

model = get_model().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("Loaded checkpoint:", CHECKPOINT_PATH)


# ============================================================
# LOAD TEST DATA
# ============================================================

test_dataset = SpaceNetDataset(
    metadata_path=METADATA_PATH,
    split="test"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

metadata = pd.read_csv(METADATA_PATH)

test_metadata = metadata[
    metadata["split"].astype(str).str.lower() == "test"
].reset_index(drop=True)

print("Test samples:", len(test_dataset))
print("Test metadata rows:", len(test_metadata))

if len(test_dataset) != len(test_metadata):
    raise ValueError(
        "Test dataset and test metadata row counts do not match. "
        "Check the split filtering and metadata ordering."
    )


# ============================================================
# EVALUATION
# ============================================================

overall_tp = 0
overall_fp = 0
overall_fn = 0

angle_stats = {}

for angle in sorted(test_metadata["angle"].unique()):

    angle_stats[angle] = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "samples": 0
    }


with torch.no_grad():

    for batch_index, (images, masks) in enumerate(test_loader):

        images = images[:, :3, :, :].to(DEVICE)
        masks = masks.to(DEVICE)

        images = F.interpolate(
            images,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        masks = F.interpolate(
            masks,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="nearest"
        )

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)
        predictions = (probabilities >= THRESHOLD).float()

        prediction = predictions[0, 0].cpu().numpy().astype(bool)
        target = masks[0, 0].cpu().numpy().astype(bool)

        tp = np.logical_and(prediction, target).sum()
        fp = np.logical_and(prediction, np.logical_not(target)).sum()
        fn = np.logical_and(np.logical_not(prediction), target).sum()

        overall_tp += tp
        overall_fp += fp
        overall_fn += fn

        angle = test_metadata.iloc[batch_index]["angle"]

        angle_stats[angle]["tp"] += tp
        angle_stats[angle]["fp"] += fp
        angle_stats[angle]["fn"] += fn
        angle_stats[angle]["samples"] += 1


# ============================================================
# OVERALL RESULTS (PIXEL-AGGREGATED)
# ============================================================

overall_iou = (
    overall_tp / (overall_tp + overall_fp + overall_fn)
    if (overall_tp + overall_fp + overall_fn) > 0 else 0.0
)

overall_dice = (
    (2 * overall_tp) / (2 * overall_tp + overall_fp + overall_fn)
    if (2 * overall_tp + overall_fp + overall_fn) > 0 else 0.0
)

overall_precision = (
    overall_tp / (overall_tp + overall_fp)
    if (overall_tp + overall_fp) > 0 else 0.0
)

overall_recall = (
    overall_tp / (overall_tp + overall_fn)
    if (overall_tp + overall_fn) > 0 else 0.0
)

overall_f1 = (
    2 * overall_precision * overall_recall
    / (overall_precision + overall_recall)
    if (overall_precision + overall_recall) > 0 else 0.0
)


# ============================================================
# PER-ANGLE RESULTS
# ============================================================

print("\n" + "=" * 75)
print("U-NET RESNET34 - GEOMETRIC AUGMENTATION TEST RESULTS")
print("=" * 75)

print(f"Test IoU:       {overall_iou:.4f}")
print(f"Test Dice:      {overall_dice:.4f}")
print(f"Test Precision: {overall_precision:.4f}")
print(f"Test Recall:    {overall_recall:.4f}")
print(f"Test F1:        {overall_f1:.4f}")

print("\nPer-angle results:")

per_angle_results = {}

for angle, stats in angle_stats.items():

    tp = stats["tp"]
    fp = stats["fp"]
    fn = stats["fn"]

    iou = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) > 0 else 0.0
    )

    dice = (
        (2 * tp) / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) > 0 else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    print(
        f"\nAngle {angle}° | Samples: {stats['samples']}"
    )
    print(f"  IoU:       {iou:.4f}")
    print(f"  Dice:      {dice:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    per_angle_results[str(angle)] = {
        "samples": int(stats["samples"]),
        "IoU": float(iou), "Dice": float(dice),
        "Precision": float(precision), "Recall": float(recall), "F1": float(f1),
    }

overall_metrics = {
    "IoU": overall_iou, "Dice": overall_dice,
    "Precision": overall_precision, "Recall": overall_recall, "F1": overall_f1,
}

# Save test results as JSON.
RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "unet_resnet34_geometric_results.json"
)
results = {
    "test_samples": len(test_dataset),
    "overall": {name: float(value) for name, value in overall_metrics.items()},
    "per_angle": per_angle_results,
}
with open(RESULTS_PATH, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, allow_nan=False)

print("\nResults saved:", RESULTS_PATH)
