
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation
from sklearn.metrics import classification_report


# ============================================================
# PATH CONFIGURATION
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "..")
)

sys.path.append(PROJECT_ROOT)

from pytorch_dataset import SpaceNetDataset


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "metadata.csv"
)

CHECKPOINT_PATH = os.path.join(
    SCRIPT_DIR,
    "checkpoints",
    "segformer_best.pth"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MODEL
# ============================================================

def create_segformer():

    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels=1,
        ignore_mismatched_sizes=True
    )

    return model


# ============================================================
# VIEWING ANGLE HELPER
# ============================================================

def get_angle_from_sample(dataset, index):

    if hasattr(dataset, "metadata"):

        metadata = dataset.metadata

        for column in ["angle", "viewing_angle", "view_angle"]:

            if column in metadata.columns:
                return str(metadata.iloc[index][column])

    if hasattr(dataset, "df"):

        metadata = dataset.df

        for column in ["angle", "viewing_angle", "view_angle"]:

            if column in metadata.columns:
                return str(metadata.iloc[index][column])

    return "unknown"


def angle_sort_key(angle):

    try:
        return (
            0,
            float(str(angle).replace("°", "").strip())
        )

    except ValueError:
        return (1, str(angle))


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SEGFORMER PIXEL-WISE CLASSIFICATION REPORT")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Metadata:", METADATA_PATH)
    print("Checkpoint:", CHECKPOINT_PATH)


    # ========================================================
    # CHECK FILE PATHS
    # ========================================================

    if not os.path.exists(METADATA_PATH):

        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    if not os.path.exists(CHECKPOINT_PATH):

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )


    # ========================================================
    # LOAD TEST DATASET
    # ========================================================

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

    print("Test samples:", len(test_dataset))


    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = create_segformer()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        print(
            "Checkpoint epoch:",
            checkpoint.get("epoch", "unknown")
        )

        print(
            "Checkpoint validation IoU:",
            checkpoint.get("val_iou", "unknown")
        )

    else:

        model.load_state_dict(checkpoint)

    model = model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")


    # ========================================================
    # STORAGE
    # ========================================================

    all_predictions = []
    all_targets = []

    angle_predictions = {}
    angle_targets = {}
    angle_image_counts = {}


    # ========================================================
    # EVALUATION / INFERENCE
    # ========================================================

    with torch.no_grad():

        for batch_idx, (images, masks) in enumerate(test_loader):

            images = images.to(DEVICE)

            masks = masks.to(DEVICE).float()


            # ------------------------------------------------
            # RESIZE IMAGES
            # ------------------------------------------------

            images = F.interpolate(
                images,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False
            )


            # ------------------------------------------------
            # RESIZE GROUND-TRUTH MASKS
            # ------------------------------------------------

            masks = F.interpolate(
                masks,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="nearest"
            )


            # ------------------------------------------------
            # SEGFORMER FORWARD PASS
            # ------------------------------------------------

            outputs = model(
                pixel_values=images
            )

            logits = outputs.logits


            # ------------------------------------------------
            # RESIZE LOGITS
            # ------------------------------------------------

            logits = F.interpolate(
                logits,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False
            )


            # ------------------------------------------------
            # GENERATE BINARY PREDICTIONS
            # ------------------------------------------------

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= THRESHOLD
            )


            # ------------------------------------------------
            # FLATTEN MASKS
            # ------------------------------------------------

            targets = masks >= 0.5

            pred_np = (
                predictions.squeeze(1)
                .cpu()
                .numpy()
                .astype(np.uint8)
                .reshape(-1)
            )

            target_np = (
                targets.squeeze(1)
                .cpu()
                .numpy()
                .astype(np.uint8)
                .reshape(-1)
            )


            # ------------------------------------------------
            # STORE OVERALL PREDICTIONS
            # ------------------------------------------------

            all_predictions.extend(pred_np)
            all_targets.extend(target_np)


            # ------------------------------------------------
            # GET VIEWING ANGLE
            # ------------------------------------------------

            angle = get_angle_from_sample(
                test_dataset,
                batch_idx
            )

            angle_predictions.setdefault(
                angle, []
            ).extend(pred_np)

            angle_targets.setdefault(
                angle, []
            ).extend(target_np)

            angle_image_counts[angle] = (
                angle_image_counts.get(angle, 0) + 1
            )


            print(
                f"Processed image "
                f"{batch_idx + 1}/{len(test_dataset)}"
                f" | Angle: {angle}"
            )


    # ========================================================
    # OVERALL CLASSIFICATION REPORT
    # ========================================================

    if not all_predictions:

        raise RuntimeError(
            "No test predictions were generated."
        )

    print()
    print("=" * 70)
    print("OVERALL CLASSIFICATION REPORT")
    print("=" * 70)

    overall_report = classification_report(
        all_targets,
        all_predictions,
        labels=[0, 1],
        target_names=["Background", "Building"],
        digits=4,
        zero_division=0
    )

    print(overall_report)


    # ========================================================
    # SAVE OVERALL REPORT
    # ========================================================

    overall_report_path = os.path.join(
        SCRIPT_DIR,
        "overall_classification_report.txt"
    )

    with open(overall_report_path, "w") as f:

        f.write(
            "SegFormer-B0 - Classification Report\n"
        )

        f.write(
            "Overall Classification Report\n"
        )

        f.write(
            "=" * 70 + "\n\n"
        )

        f.write(overall_report)


    # ========================================================
    # ANGLE-WISE CLASSIFICATION REPORTS
    # ========================================================

    print()
    print("=" * 70)
    print("ANGLE-WISE CLASSIFICATION REPORTS")
    print("=" * 70)


    for angle in sorted(
        angle_predictions,
        key=angle_sort_key
    ):

        print()
        print("-" * 70)

        print(
            f"Viewing Angle: {angle}"
            f" | Test Images: {angle_image_counts[angle]}"
        )

        print("-" * 70)

        angle_report = classification_report(
            angle_targets[angle],
            angle_predictions[angle],
            labels=[0, 1],
            target_names=["Background", "Building"],
            digits=4,
            zero_division=0
        )

        print(angle_report)


        # ----------------------------------------------------
        # SAVE ANGLE-WISE REPORT
        # ----------------------------------------------------

        safe_angle = (
            str(angle)
            .replace("°", "")
            .replace("/", "_")
            .replace("\\", "_")
        )

        report_path = os.path.join(
            SCRIPT_DIR,
            f"angle_{safe_angle}_classification_report.txt"
        )

        with open(report_path, "w") as f:

            f.write(
                "SegFormer-B0 - Classification Report\n"
            )

            f.write(
                f"Viewing Angle: {angle}\n"
            )

            f.write(
                f"Test Images: {angle_image_counts[angle]}\n"
            )

            f.write(
                "=" * 70 + "\n\n"
            )

            f.write(angle_report)


    # ========================================================
    # FINAL MESSAGE
    # ========================================================

    print()
    print("=" * 70)
    print("CLASSIFICATION REPORTS SAVED")
    print("=" * 70)

    print(
        "Reports saved to:",
        SCRIPT_DIR
    )


if __name__ == "__main__":

    main()
