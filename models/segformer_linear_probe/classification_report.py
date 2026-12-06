
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from sklearn.metrics import classification_report as sklearn_classification_report


# ============================================================
# PROJECT ROOT PATH
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

ROOT_DIR = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "..")
)

sys.path.insert(0, ROOT_DIR)


# ============================================================
# PROJECT IMPORTS
# ============================================================

from pytorch_dataset import SpaceNetDataset

from models.segformer_linear_probe.segformer_model import (
    create_segformer
)


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(
    ROOT_DIR,
    "dataset",
    "metadata.csv"
)

CHECKPOINT_PATH = os.path.join(
    SCRIPT_DIR,
    "checkpoints_linear_probe",
    "segformer_linear_probe_best.pth"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ANGLES = ["7°", "10°", "29°", "39°", "47°", "53°"]


# ============================================================
# VIEWING ANGLE HELPERS
# ============================================================

def get_angle_from_sample(dataset, index):

    if hasattr(dataset, "metadata"):

        metadata = dataset.metadata

        try:
            row = metadata.iloc[index]

            for column in [
                "angle",
                "viewing_angle",
                "view_angle"
            ]:

                if column in metadata.columns:
                    return str(row[column])

        except Exception:
            pass

    if hasattr(dataset, "df"):

        metadata = dataset.df

        try:
            row = metadata.iloc[index]

            for column in [
                "angle",
                "viewing_angle",
                "view_angle"
            ]:

                if column in metadata.columns:
                    return str(row[column])

        except Exception:
            pass

    try:

        sample = dataset.samples[index]

        if isinstance(sample, dict):

            for key in [
                "angle",
                "viewing_angle",
                "view_angle"
            ]:

                if key in sample:
                    return str(sample[key])

    except Exception:
        pass

    return "unknown"


def normalize_angle(angle):

    angle = str(angle).strip().lower()

    for value in ["7", "10", "29", "39", "47", "53"]:

        if angle.startswith(value):
            return f"{value}°"

    return str(angle)


def angle_sort_key(angle):

    try:

        return (
            0,
            float(str(angle).replace("°", "").strip())
        )

    except ValueError:

        return (1, str(angle))


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_report(y_true, y_pred):

    return sklearn_classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Background", "Building"],
        digits=4,
        zero_division=0
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SEGFORMER-B0 + CBAM + FOCAL CLASSIFICATION REPORT")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Metadata:", METADATA_PATH)
    print("Checkpoint:", CHECKPOINT_PATH)


    # ========================================================
    # CHECK PATHS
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

    print("\nLoading test dataset...")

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
    # LOAD CBAM MODEL
    # ========================================================

    print("\nLoading SegFormer-B0 + CBAM...")

    # Uses the exact architecture from segformer_cbam_model.py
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

    print("CBAM model loaded successfully.")


    # ========================================================
    # STORAGE
    # ========================================================

    all_predictions = []
    all_targets = []

    angle_predictions = {}
    angle_targets = {}
    angle_image_counts = {}


    # ========================================================
    # TEST INFERENCE
    # ========================================================

    print("\nStarting inference...")
    print("-" * 70)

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
            # CBAM SEGFORMER FORWARD PASS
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
            # GENERATE PREDICTIONS
            # ------------------------------------------------

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= THRESHOLD
            )

            targets = masks >= 0.5


            # ------------------------------------------------
            # FLATTEN PIXEL VALUES
            # ------------------------------------------------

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
            # STORE OVERALL RESULTS
            # ------------------------------------------------

            all_predictions.extend(pred_np)
            all_targets.extend(target_np)


            # ------------------------------------------------
            # VIEWING ANGLE
            # ------------------------------------------------

            angle = get_angle_from_sample(
                test_dataset,
                batch_idx
            )

            angle = normalize_angle(angle)


            # ------------------------------------------------
            # STORE ANGLE-WISE RESULTS
            # ------------------------------------------------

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
                f"Image {batch_idx + 1}/{len(test_dataset)}"
                f" | Angle: {angle}"
            )


    # ========================================================
    # CONVERT TO NUMPY ARRAYS
    # ========================================================

    if len(all_predictions) == 0:

        raise RuntimeError(
            "No predictions were generated."
        )

    all_predictions = np.asarray(
        all_predictions,
        dtype=np.uint8
    )

    all_targets = np.asarray(
        all_targets,
        dtype=np.uint8
    )

    # ========================================================
    # OVERALL CLASSIFICATION REPORT
    # ========================================================

    print("\n")
    print("=" * 70)
    print("OVERALL CLASSIFICATION REPORT")
    print("=" * 70)

    overall_report = generate_report(
        all_targets,
        all_predictions
    )

    print(overall_report)


    # ========================================================
    # SAVE OVERALL REPORT
    # ========================================================

    overall_report_path = os.path.join(
        SCRIPT_DIR,
        "overall_classification_report.txt"
    )

    with open(
        overall_report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "SEGFORMER-B0 + CBAM\n"
            "OVERALL CLASSIFICATION REPORT\n"
        )

        f.write("=" * 70 + "\n\n")

        f.write(f"Test Samples: {len(test_dataset)}\n")
        f.write(f"Image Size: {IMAGE_SIZE}\n")
        f.write(f"Threshold: {THRESHOLD}\n\n")

        f.write(overall_report)


    # ========================================================
    # ANGLE-WISE CLASSIFICATION REPORTS
    # ========================================================

    print("\n")
    print("=" * 70)
    print("ANGLE-WISE CLASSIFICATION REPORTS")
    print("=" * 70)

    for angle in sorted(
        angle_predictions,
        key=angle_sort_key
    ):

        angle_report = generate_report(
            angle_targets[angle],
            angle_predictions[angle]
        )

        print("\n" + "-" * 70)

        print(
            f"Viewing Angle: {angle}"
            f" | Test Images: {angle_image_counts[angle]}"
        )

        print("-" * 70)

        print(angle_report)


        # ----------------------------------------------------
        # SAVE ANGLE REPORT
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

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "SEGFORMER-B0 + CBAM\n"
                f"VIEWING ANGLE: {angle}\n"
            )

            f.write("=" * 70 + "\n\n")

            f.write(
                f"Test Images: {angle_image_counts[angle]}\n\n"
            )

            f.write(angle_report)


    # ========================================================
    # FINAL MESSAGE
    # ========================================================

    print("\n")
    print("=" * 70)
    print("CLASSIFICATION REPORTS SAVED SUCCESSFULLY")
    print("=" * 70)

    print("Report location:", SCRIPT_DIR)

    print("Overall report:")
    print(overall_report_path)

    print("\nAngle-wise reports saved.")

    print("=" * 70)
    print("CLASSIFICATION REPORT GENERATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":

    main()
