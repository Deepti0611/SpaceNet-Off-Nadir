"""
Collect DeepLabV3+ + ResNet50 experiment results.

This script:
1. Finds the project models/ directory.
2. Searches each DeepLab experiment folder.
3. Finds the corresponding *_test_results.json.
4. Finds the corresponding *_history.json.
5. Normalizes the result format.
6. Saves everything into collected_results.json.

No model training or evaluation is performed here.
"""

import json
import math
from pathlib import Path


# ============================================================
# LOCATIONS
# ============================================================

HERE = Path(__file__).resolve().parent


def find_models_directory():
    """
    Search upward from advanced_comparisons/ until a models/
    directory is found.
    """

    for path in [HERE] + list(HERE.parents):

        models_dir = path / "models"

        if models_dir.is_dir():
            return models_dir

    raise FileNotFoundError(
        "Could not find the project 'models' directory."
    )


MODELS_DIR = find_models_directory()

print("Project models directory:")
print(MODELS_DIR)
print()


# ============================================================
# EXPERIMENTS
# ============================================================

EXPERIMENTS = [

    {
        "id": 1,
        "name": "Baseline",
        "folder": "deeplabv3plus_resnet50",
    },

    {
        "id": 2,
        "name": "Focal + Dice",
        "folder": "deeplabv3plus_resnet50_focal_dice",
    },

    {
        "id": 3,
        "name": "Geometric Augmentation",
        "folder": "deeplabv3plus_resnet50_geometric",
    },

    {
        "id": 4,
        "name": "Perspective Augmentation",
        "folder": "deeplabv3plus_resnet50_perspective",
    },

    {
        "id": 5,
        "name": "Shadow Augmentation",
        "folder": "deeplabv3plus_resnet50_shadow",
    },

    {
        "id": 6,
        "name": "Linear Probing",
        "folder": "deeplabv3plus_resnet50_linear_probe",
    },

    {
        "id": 7,
        "name": "Partial Fine-Tuning",
        "folder": "deeplabv3plus_resnet50_partial",
    },

    {
        "id": 8,
        "name": "CBAM + BCE/Dice",
        "folder": "deeplabv3plus_cbam_bce_dice",
    },

    {
        "id": 9,
        "name": "CBAM + Focal/Dice",
        "folder": "deeplabv3plus_cbam_focal",
    },

]


# ============================================================
# FILE SEARCH
# ============================================================

def find_file(folder, pattern):
    """
    Search for a file inside the experiment folder.

    First checks directly inside the folder.
    If not found, searches recursively.
    """

    # First: direct files
    matches = list(folder.glob(pattern))

    if matches:
        return matches[0]

    # Second: recursive search
    matches = list(folder.rglob(pattern))

    if matches:
        return matches[0]

    return None


# ============================================================
# NUMBER NORMALIZATION
# ============================================================

def number(value):
    """
    Convert a value to float when possible.
    """

    if isinstance(value, (int, float)):
        value = float(value)

        if math.isfinite(value):
            return value

    return None


# ============================================================
# METRIC NORMALIZATION
# ============================================================

def normalize_metrics(metrics):
    """
    Convert metric names into one consistent format.

    Handles both:
        IoU / Dice / Precision / Recall / F1

    and:
        iou / dice / precision / recall / f1
    """

    if not isinstance(metrics, dict):
        return {}

    return {
        "iou": number(
            metrics.get("iou", metrics.get("IoU"))
        ),

        "dice": number(
            metrics.get("dice", metrics.get("Dice"))
        ),

        "precision": number(
            metrics.get("precision", metrics.get("Precision"))
        ),

        "recall": number(
            metrics.get("recall", metrics.get("Recall"))
        ),

        "f1": number(
            metrics.get("f1", metrics.get("F1"))
        ),
    }


# ============================================================
# PER-ANGLE NORMALIZATION
# ============================================================

def normalize_per_angle(per_angle):
    """
    Normalize per-angle metrics.

    Expected angles:
        7, 10, 29, 39, 47, 53
    """

    if not isinstance(per_angle, dict):
        return {}

    result = {}

    for angle, metrics in per_angle.items():

        result[str(angle)] = normalize_metrics(metrics)

    return result


# ============================================================
# HISTORY NORMALIZATION
# ============================================================

def normalize_history(history):
    """
    Normalize training history.

    Different experiments may use:
        val_loss
        validation_loss

        val_iou
        validation_iou

        val_dice
        validation_dice
    """

    if not isinstance(history, dict):
        return {}

    return {

        "train_loss": history.get(
            "train_loss",
            []
        ),

        "validation_loss": history.get(
            "validation_loss",
            history.get("val_loss", [])
        ),

        "train_iou": history.get(
            "train_iou",
            []
        ),

        "validation_iou": history.get(
            "validation_iou",
            history.get("val_iou", [])
        ),

        "train_dice": history.get(
            "train_dice",
            []
        ),

        "validation_dice": history.get(
            "validation_dice",
            history.get("val_dice", [])
        ),

    }


# ============================================================
# BEST VALIDATION IOU
# ============================================================

def get_best_validation_epoch(history):
    """
    Find the epoch having the highest validation IoU.
    """

    values = history.get("validation_iou", [])

    valid_values = []

    for i, value in enumerate(values):

        value = number(value)

        if value is not None:
            valid_values.append((i + 1, value))

    if not valid_values:
        return None

    best_epoch, best_value = max(
        valid_values,
        key=lambda x: x[1]
    )

    return best_epoch


# ============================================================
# COLLECT ONE EXPERIMENT
# ============================================================

def collect_experiment(experiment):

    folder = MODELS_DIR / experiment["folder"]

    print("=" * 70)
    print(experiment["name"])
    print("=" * 70)

    print("Folder:")
    print(folder)

    # --------------------------------------------------------
    # Check folder
    # --------------------------------------------------------

    if not folder.is_dir():

        print("ERROR: Folder not found.")
        print()

        return None

    # --------------------------------------------------------
    # Find result JSON
    # --------------------------------------------------------

    result_file = find_file(
        folder,
        "*_test_results.json"
    )

    if result_file is None:

        print("ERROR: *_test_results.json not found.")
        print()

        return None

    print("Result file:")
    print(result_file.name)

    # --------------------------------------------------------
    # Find history JSON
    # --------------------------------------------------------

    history_file = find_file(
        folder,
        "*_history.json"
    )

    if history_file is not None:

        print("History file:")
        print(history_file.name)

    else:

        print("History file:")
        print("NOT FOUND")

    # --------------------------------------------------------
    # Read result JSON
    # --------------------------------------------------------

    with open(
        result_file,
        "r",
        encoding="utf-8-sig"
    ) as f:

        raw_results = json.load(f)

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    overall = normalize_metrics(
        raw_results.get("overall", {})
    )

    # --------------------------------------------------------
    # Per-angle metrics
    # --------------------------------------------------------

    per_angle = normalize_per_angle(
        raw_results.get("per_angle", {})
    )

    # --------------------------------------------------------
    # History
    # --------------------------------------------------------

    history = {}

    if history_file is not None:

        with open(
            history_file,
            "r",
            encoding="utf-8-sig"
        ) as f:

            raw_history = json.load(f)

        history = normalize_history(
            raw_history
        )

    # --------------------------------------------------------
    # Best validation epoch
    # --------------------------------------------------------

    best_epoch = get_best_validation_epoch(
        history
    )

    # --------------------------------------------------------
    # Store everything
    # --------------------------------------------------------

    record = {

        "experiment_id": experiment["id"],

        "experiment": experiment["name"],

        "folder": experiment["folder"],

        "result_file": result_file.name,

        "history_file": (
            history_file.name
            if history_file is not None
            else None
        ),

        "model": raw_results.get(
            "model",
            "DeepLabV3+"
        ),

        "encoder": raw_results.get(
            "encoder",
            "ResNet50"
        ),

        "overall": overall,

        "per_angle": per_angle,

        "history": history,

        "best_validation_epoch": best_epoch,

    }

    print("Overall metrics:")

    for metric, value in overall.items():

        if value is not None:

            print(
                f"  {metric:10s}: {value:.4f}"
            )

    print()

    if per_angle:

        print("Angles found:")

        print(
            "  "
            + ", ".join(
                sorted(
                    per_angle.keys(),
                    key=lambda x: float(x)
                )
            )
        )

    print()

    return record


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DEEPLABV3+ RESNET50 RESULT COLLECTOR")
    print("=" * 70)
    print()

    records = []

    for experiment in EXPERIMENTS:

        record = collect_experiment(
            experiment
        )

        if record is not None:

            records.append(record)

    # --------------------------------------------------------
    # Save collected results
    # --------------------------------------------------------

    output_file = (
        HERE / "collected_results.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            records,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("=" * 70)
    print("COLLECTION SUMMARY")
    print("=" * 70)

    print(
        f"Experiments collected: "
        f"{len(records)} / {len(EXPERIMENTS)}"
    )

    print()

    for record in records:

        print(
            f"{record['experiment_id']}. "
            f"{record['experiment']}"
        )

        print(
            f"   Result: "
            f"{record['result_file']}"
        )

        print(
            f"   History: "
            f"{record['history_file']}"
        )

    print()

    print("Saved to:")
    print(output_file)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()