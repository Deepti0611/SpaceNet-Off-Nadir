import os
import sys
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../.."
    )
)

sys.path.insert(0, ROOT_DIR)


# ============================================================
# IMPORTS
# ============================================================

from pytorch_dataset import SpaceNetDataset

from models.deeplabv3plus_resnet50_focal_dice.deeplabv3plus_resnet50_focal_model import (
    get_model
)


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(
    ROOT_DIR,
    "dataset",
    "metadata.csv"
)

MODEL_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "deeplabv3plus_resnet50_focal_dice",
    "deeplabv3plus_resnet50_focal_best.pth"
)

RESULTS_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "deeplabv3plus_resnet50_focal_dice",
    "deeplabv3plus_resnet50_focal_test_results.json"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
THRESHOLD = 0.5


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    logits,
    targets,
    threshold=0.5
):

    probs = torch.sigmoid(logits)

    preds = (
        probs > threshold
    ).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    tp = (
        (preds == 1)
        & (targets == 1)
    ).sum().item()

    fp = (
        (preds == 1)
        & (targets == 0)
    ).sum().item()

    fn = (
        (preds == 0)
        & (targets == 1)
    ).sum().item()


    # --------------------------------------------------------
    # IoU
    # --------------------------------------------------------

    intersection = tp

    union = (
        tp + fp + fn
    )

    if union == 0:
        iou = 1.0
    else:
        iou = intersection / union


    # --------------------------------------------------------
    # Dice
    # --------------------------------------------------------

    denominator = (
        2 * tp
        + fp
        + fn
    )

    if denominator == 0:
        dice = 1.0
    else:
        dice = (
            2 * tp
            / denominator
        )


    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    if tp + fp == 0:
        precision = 0.0
    else:
        precision = (
            tp / (tp + fp)
        )


    # --------------------------------------------------------
    # Recall
    # --------------------------------------------------------

    if tp + fn == 0:
        recall = 0.0
    else:
        recall = (
            tp / (tp + fn)
        )


    # --------------------------------------------------------
    # F1
    # --------------------------------------------------------

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (
            2
            * precision
            * recall
            / (precision + recall)
        )


    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    test_dataset = SpaceNetDataset(
        METADATA_PATH,
        split="test"
    )

    print(
        "Test samples:",
        len(test_dataset)
    )


    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = get_model().to(device)


    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )


    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        print(
            "Loaded best model from epoch",
            checkpoint.get(
                "epoch",
                "unknown"
            )
        )

        print(
            "Best validation IoU:",
            f"{checkpoint.get('val_iou', 0.0):.4f}"
        )

    else:

        model.load_state_dict(
            checkpoint
        )

        print(
            "Loaded model state dictionary."
        )


    model.eval()


    # ========================================================
    # METRIC STORAGE
    # ========================================================

    overall_metrics = {
        "iou": [],
        "dice": [],
        "precision": [],
        "recall": [],
        "f1": []
    }


    angle_metrics = {}


    # ========================================================
    # EVALUATION
    # ========================================================

    with torch.no_grad():

        for idx, (images, masks) in enumerate(
            test_loader
        ):

            # Use first 3 channels
            images = images[:, :3, :, :]


            # Resize images
            images = F.interpolate(
                images,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False
            )


            # Resize masks
            masks = F.interpolate(
                masks,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="nearest"
            )


            images = images.to(device)

            masks = masks.to(device).float()


            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            outputs = model(images)


            # ------------------------------------------------
            # Metrics
            # ------------------------------------------------

            metrics = calculate_metrics(
                outputs,
                masks,
                threshold=THRESHOLD
            )


            # ------------------------------------------------
            # Overall
            # ------------------------------------------------

            for key in overall_metrics:

                overall_metrics[key].append(
                    metrics[key]
                )


            # ------------------------------------------------
            # Viewing angle
            # ------------------------------------------------

            sample_info = (
                test_dataset.metadata.iloc[idx]
            )

            angle = str(
                sample_info["angle"]
            )


            if angle not in angle_metrics:

                angle_metrics[angle] = {
                    "iou": [],
                    "dice": [],
                    "precision": [],
                    "recall": [],
                    "f1": []
                }


            for key in angle_metrics[angle]:

                angle_metrics[angle][key].append(
                    metrics[key]
                )


    # ========================================================
    # OVERALL RESULTS
    # ========================================================

    overall_results = {}

    for key, values in overall_metrics.items():

        overall_results[key] = (
            sum(values)
            / len(values)
        )


    # ========================================================
    # PER-ANGLE RESULTS
    # ========================================================

    angle_results = {}

    for angle, metrics in angle_metrics.items():

        angle_results[angle] = {}

        for key, values in metrics.items():

            angle_results[angle][key] = (
                sum(values)
                / len(values)
            )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print()
    print("=" * 50)
    print("OVERALL TEST RESULTS")
    print("=" * 50)

    for key, value in overall_results.items():

        print(
            f"{key.upper():10s}: {value:.4f}"
        )


    print()
    print("=" * 50)
    print("PER-ANGLE TEST RESULTS")
    print("=" * 50)


    for angle in sorted(
        angle_results,
        key=lambda x: float(x)
    ):

        print()
        print("Angle:", angle)

        for key, value in angle_results[angle].items():

            print(
                f"  {key.upper():10s}: {value:.4f}"
            )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results = {

        "model": "DeepLabV3+",
        "encoder": "ResNet50",

        "loss": "Focal + Dice",

        "focal_alpha": 0.25,
        "focal_gamma": 2.0,

        "image_size": IMAGE_SIZE,

        "threshold": THRESHOLD,

        "overall": overall_results,

        "per_angle": angle_results
    }


    with open(
        RESULTS_PATH,
        "w"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )


    print()
    print(
        "Results saved to:",
        RESULTS_PATH
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()