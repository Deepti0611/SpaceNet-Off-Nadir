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

# Saved in models/unet_resnet34_perspective/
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
    "unet_resnet34_perspective_best.pth"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# METRICS FROM PIXEL COUNTS
# ============================================================

def calculate_metrics(tp, fp, fn):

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

    return {
        "IoU": iou,
        "Dice": dice,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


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

test_metadata = pd.read_csv(METADATA_PATH)
test_metadata = test_metadata[
    test_metadata["split"].astype(str).str.lower() == "test"
].reset_index(drop=True)

if len(test_dataset) != len(test_metadata):
    raise ValueError(
        "Test dataset and metadata row counts do not match."
    )

print("Test samples:", len(test_dataset))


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

        logits = model(images)

        predictions = (
            torch.sigmoid(logits) >= THRESHOLD
        )

        prediction = predictions[0, 0].cpu().numpy()
        target = masks[0, 0].cpu().numpy().astype(bool)

        tp = np.logical_and(prediction, target).sum()
        fp = np.logical_and(prediction, np.logical_not(target)).sum()
        fn = np.logical_and(np.logical_not(prediction), target).sum()

        overall_tp += int(tp)
        overall_fp += int(fp)
        overall_fn += int(fn)

        angle = test_metadata.iloc[batch_index]["angle"]

        angle_stats[angle]["tp"] += int(tp)
        angle_stats[angle]["fp"] += int(fp)
        angle_stats[angle]["fn"] += int(fn)
        angle_stats[angle]["samples"] += 1


# ============================================================
# PRINT OVERALL AND PER-ANGLE RESULTS
# ============================================================

overall_metrics = calculate_metrics(
    overall_tp,
    overall_fp,
    overall_fn
)

print("\n" + "=" * 75)
print("U-NET RESNET34 - PERSPECTIVE AUGMENTATION TEST RESULTS")
print("=" * 75)

for metric, value in overall_metrics.items():
    print(f"{metric:12s}: {value:.4f}")

print("\nPer-angle results:")

for angle, stats in angle_stats.items():

    metrics = calculate_metrics(
        stats["tp"],
        stats["fp"],
        stats["fn"]
    )

    print(f"\nAngle {angle}° | Samples: {stats['samples']}")

    for metric, value in metrics.items():
        print(f"  {metric:12s}: {value:.4f}")

per_angle_results = {
    str(angle): {
        "samples": int(stats["samples"]),
        **{name: float(value) for name, value in calculate_metrics(
            stats["tp"], stats["fp"], stats["fn"]
        ).items()},
    }
    for angle, stats in angle_stats.items()
}

# Save test results as JSON.
RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "unet_resnet34_perspective_results.json"
)
results = {
    "test_samples": len(test_dataset),
    "overall": {name: float(value) for name, value in overall_metrics.items()},
    "per_angle": per_angle_results,
}
with open(RESULTS_PATH, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, allow_nan=False)

print("\nResults saved:", RESULTS_PATH)
