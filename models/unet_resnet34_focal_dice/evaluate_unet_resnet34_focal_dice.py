import json
import os
import sys
from collections import defaultdict

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ---------------------------------------------------------
# PROJECT ROOT
# ---------------------------------------------------------
ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
sys.path.insert(0, ROOT_DIR)

from ml_pipeline.pytorch_dataset import SpaceNetDataset
from models.unet_resnet34.unet_resnet34_model import get_model


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
METADATA_PATH = os.path.join(ROOT_DIR, "dataset", "metadata.csv")
CHECKPOINT_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "unet_resnet34_focal_dice",
    "checkpoints",
    "unet_resnet34_focal_dice_best.pth",
)
IMAGE_SIZE = 512
BATCH_SIZE = 1
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resize_batch(images, masks):
    images = F.interpolate(
        images, size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear", align_corners=False
    )
    masks = F.interpolate(
        masks, size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest"
    )
    return images, masks


def new_counts():
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def update_counts(counts, logits, masks):
    predictions = (torch.sigmoid(logits) >= THRESHOLD)
    targets = masks >= 0.5

    counts["tp"] += int((predictions & targets).sum().item())
    counts["fp"] += int((predictions & ~targets).sum().item())
    counts["fn"] += int((~predictions & targets).sum().item())
    counts["tn"] += int((~predictions & ~targets).sum().item())


def metrics_from_counts(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]

    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    return {
        "IoU": iou,
        "Dice": dice,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def main():
    print("=" * 70)
    print("U-NET RESNET34 + FOCAL LOSS + DICE — TEST EVALUATION")
    print("=" * 70)
    print("Device:", DEVICE)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Run the training script first."
        )

    test_dataset = SpaceNetDataset(
        metadata_path=METADATA_PATH, split="test"
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    test_metadata = pd.read_csv(METADATA_PATH)
    test_metadata = test_metadata[
        test_metadata["split"].astype(str).str.lower() == "test"
    ].reset_index(drop=True)

    if len(test_metadata) != len(test_dataset):
        raise ValueError(
            "The number of test metadata rows does not match the test dataset. "
            "Check the dataset filtering/order before evaluating per-angle metrics."
        )

    model = get_model().to(DEVICE)
    state_dict = torch.load(
        CHECKPOINT_PATH, map_location=DEVICE, weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()

    overall_counts = new_counts()
    angle_counts = defaultdict(new_counts)
    angle_samples = defaultdict(int)

    with torch.no_grad():
        for index, (images, masks) in enumerate(test_loader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            images, masks = resize_batch(images, masks)

            logits = model(images)
            update_counts(overall_counts, logits, masks)

            angle = str(test_metadata.iloc[index]["angle"])
            update_counts(angle_counts[angle], logits, masks)
            angle_samples[angle] += 1

            print(f"Evaluated test image {index + 1}/{len(test_loader)}")

    print("\nOVERALL TEST METRICS")
    print("-" * 70)
    for name, value in metrics_from_counts(overall_counts).items():
        print(f"{name:<12}: {value:.4f}")

    print("\nPER-ANGLE TEST METRICS")
    print("-" * 70)
    for angle in sorted(angle_counts.keys()):
        print(f"\nAngle: {angle}")
        for name, value in metrics_from_counts(angle_counts[angle]).items():
            print(f"  {name:<12}: {value:.4f}")

    results = {
        "test_samples": len(test_dataset),
        "overall": metrics_from_counts(overall_counts),
        "per_angle": {
            angle: {"samples": angle_samples[angle], **metrics_from_counts(angle_counts[angle])}
            for angle in sorted(angle_counts)
        },
    }
    results_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "unet_resnet34_focal_dice_results.json",
    )
    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)
    print("Results saved:", results_path)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
