import os
import sys
import csv

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from sklearn.metrics import classification_report


# ============================================================
# PROJECT ROOT
# ============================================================


PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.insert(
    0,
    PROJECT_ROOT
)


# ============================================================
# DATASET
# ============================================================

from ml_pipeline.pytorch_dataset import SpaceNetDataset


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "metadata.csv"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
THRESHOLD = 0.5


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "classification_reports"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

EXPERIMENTS = [

    {
        "name": "Baseline",

        "folder": "deeplabv3plus_resnet50",

        "model_file":
            "deeplabv3plus_resnet50_model.py",

        "model_module":
            "deeplabv3plus_resnet50_model",

        "checkpoint":
            "deeplabv3plus_resnet50_best.pth",

        "checkpoint_type":
            "state_dict"
    },

    {
        "name": "Focal + Dice",

        "folder": "deeplabv3plus_resnet50_focal_dice",

        "model_file":
            "deeplabv3plus_resnet50_focal_model.py",

        "model_module":
            "deeplabv3plus_resnet50_focal_model",

        "checkpoint":
            "deeplabv3plus_resnet50_focal_best.pth",

        "checkpoint_type":
            "state_dict"
    },

    {
        "name": "Geometric Augmentation",

        "folder": "deeplabv3plus_resnet50_geometric",

        "model_file":
            "deeplabv3plus_resnet50_model.py",

        "model_module":
            "deeplabv3plus_resnet50_model",

        "model_folder":
            "deeplabv3plus_resnet50",

        "checkpoint":
            "deeplabv3plus_resnet50_aug_best.pth",

        "checkpoint_folder":
            "deeplabv3plus_resnet50_geometric",

        "checkpoint_type":
            "state_dict"
    },

    {
        "name": "Perspective Augmentation",

        "folder":
            "deeplabv3plus_resnet50_perspective",

        "model_file":
            "deeplabv3plus_resnet50_model.py",

        "model_module":
            "deeplabv3plus_resnet50_model",

        "model_folder":
            "deeplabv3plus_resnet50",

        "checkpoint":
            "deeplabv3plus_resnet50_perspective_best.pth",

        "checkpoint_folder":
            "deeplabv3plus_resnet50_perspective",

        "checkpoint_type":
            "state_dict"
    },

    {
        "name": "Shadow Augmentation",

        "folder":
            "deeplabv3plus_resnet50_shadow",

        "model_file":
            "deeplabv3plus_resnet50_model.py",

        "model_module":
            "deeplabv3plus_resnet50_model",

        "model_folder":
            "deeplabv3plus_resnet50",

        "checkpoint":
            "deeplabv3plus_resnet50_shadow_best.pth",

        "checkpoint_folder":
            "deeplabv3plus_resnet50_shadow",

        "checkpoint_type":
            "state_dict"
    },

    {
        "name": "Linear Probing",

        "folder":
            "deeplabv3plus_resnet50_linear_probe",

        "model_file":
            "deeplabv3plus_resnet50_model.py",

        "model_module":
            "deeplabv3plus_resnet50_model",

        "model_folder":
            "deeplabv3plus_resnet50",

        "checkpoint":
            "deeplabv3plus_resnet50_linear_probe_best.pth",

        "checkpoint_type":
            "state_dict"
    },

    {
        "name": "Partial Fine-Tuning",

        "folder":
            "deeplabv3plus_resnet50_partial",

        "model_file":
            "deeplabv3plus_resnet50_model.py",

        "model_module":
            "deeplabv3plus_resnet50_model",

        "model_folder":
            "deeplabv3plus_resnet50",

        "checkpoint":
            "deeplabv3plus_resnet50_partial_best.pth",

        "checkpoint_type":
            "state_dict"
    },

    {
        "name": "CBAM + BCE/Dice",

        "folder":
            "deeplabv3plus_cbam_bce_dice",

        "model_file":
            "deeplabv3plus_cbam_model.py",

        "model_module":
            "deeplabv3plus_cbam_model",

        "checkpoint":
            "deeplabv3plus_cbam_bce_dice_best.pth",

        "checkpoint_type":
            "state_dict"
    },

    {
        "name": "CBAM + Focal/Dice",

        "folder":
            "deeplabv3plus_cbam_focal",

        "model_file":
            "deeplabv3plus_cbam_model.py",

        "model_module":
            "deeplabv3plus_cbam_model",

        "model_folder":
            "deeplabv3plus_cbam_bce_dice",

        "checkpoint":
            "deeplabv3plus_cbam_focal_best.pth",

        "checkpoint_folder":
            "deeplabv3plus_cbam_focal",

        "checkpoint_type":
            "state_dict"
    }

]


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Device:",
    device
)


# ============================================================
# LOAD MODEL FUNCTION
# ============================================================

def load_model(experiment):

    model_folder = experiment.get(
        "model_folder",
        experiment["folder"]
    )

    model_module = experiment[
        "model_module"
    ]

    model_path = os.path.join(
        PROJECT_ROOT,
        "models",
        model_folder
    )

    if model_path not in sys.path:

        sys.path.insert(
            0,
            model_path
        )

    # --------------------------------------------------------
    # Import the correct model.py
    # --------------------------------------------------------

    if model_module in sys.modules:

        del sys.modules[
            model_module
        ]

    module = __import__(
        model_module
    )

    model = module.get_model()

    return model


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(
    model,
    experiment
):

    checkpoint_folder = experiment.get(
        "checkpoint_folder",
        experiment["folder"]
    )

    checkpoint_path = os.path.join(
        PROJECT_ROOT,
        "models",
        checkpoint_folder,
        experiment["checkpoint"]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    # --------------------------------------------------------
    # Normal checkpoint
    # --------------------------------------------------------

    if isinstance(
        checkpoint,
        dict
    ) and "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

    print(
        "Checkpoint loaded:",
        checkpoint_path
    )

    return model


# ============================================================
# GENERATE ONE CLASSIFICATION REPORT
# ============================================================

def generate_report(
    experiment,
    test_loader,
    test_dataset
):

    print()
    print("=" * 70)
    print(
        "EXPERIMENT:",
        experiment["name"]
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Load correct model
    # --------------------------------------------------------

    model = load_model(
        experiment
    )

    model = model.to(
        device
    )

    # --------------------------------------------------------
    # Load correct checkpoint
    # --------------------------------------------------------

    model = load_checkpoint(
        model,
        experiment
    )

    model.eval()

    # --------------------------------------------------------
    # Store all pixels
    # --------------------------------------------------------

    all_predictions = []
    all_targets = []

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    with torch.no_grad():

        for idx, (
            images,
            masks
        ) in enumerate(
            test_loader
        ):

            images = images[
                :, :3, :, :
            ]

            images = F.interpolate(
                images,
                size=(
                    IMAGE_SIZE,
                    IMAGE_SIZE
                ),
                mode="bilinear",
                align_corners=False
            )

            masks = F.interpolate(
                masks,
                size=(
                    IMAGE_SIZE,
                    IMAGE_SIZE
                ),
                mode="nearest"
            )

            images = images.to(
                device
            )

            masks = masks.to(
                device
            )

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            outputs = model(
                images
            )

            # ------------------------------------------------
            # Convert logits to probabilities
            # ------------------------------------------------

            probabilities = torch.sigmoid(
                outputs
            )

            # ------------------------------------------------
            # Binary prediction
            # ------------------------------------------------

            predictions = (
                probabilities
                > THRESHOLD
            ).long()

            targets = masks.long()

            # ------------------------------------------------
            # Store flattened pixels
            # ------------------------------------------------

            all_predictions.extend(
                predictions
                .cpu()
                .numpy()
                .reshape(-1)
                .tolist()
            )

            all_targets.extend(
                targets
                .cpu()
                .numpy()
                .reshape(-1)
                .tolist()
            )

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    report = classification_report(

        all_targets,

        all_predictions,

        labels=[0, 1],

        target_names=[
            "Background",
            "Building"
        ],

        digits=4,

        zero_division=0

    )

    # ========================================================
    # PRINT
    # ========================================================

    print()
    print(report)

    # ========================================================
    # SAVE TXT REPORT
    # ========================================================

    safe_name = (
        experiment["name"]
        .lower()
        .replace(
            " + ",
            "_"
        )
        .replace(
            " ",
            "_"
        )
        .replace(
            "/",
            "_"
        )
    )

    report_path = os.path.join(
        OUTPUT_DIR,
        safe_name
        + "_classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "DeepLabV3+ + ResNet50\n"
        )

        f.write(
            f"Experiment: "
            f"{experiment['name']}\n"
        )

        f.write(
            f"Threshold: "
            f"{THRESHOLD}\n"
        )

        f.write(
            f"Test samples: "
            f"{len(test_dataset)}\n\n"
        )

        f.write(
            report
        )

    print(
        "Report saved:",
        report_path
    )

    # ========================================================
    # RETURN DICT
    # ========================================================

    report_dict = classification_report(

        all_targets,

        all_predictions,

        labels=[0, 1],

        target_names=[
            "Background",
            "Building"
        ],

        output_dict=True,

        zero_division=0

    )

    return report_dict


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Load test dataset ONCE
    # --------------------------------------------------------

    test_dataset = SpaceNetDataset(

        METADATA_PATH,

        split="test"

    )

    test_loader = DataLoader(

        test_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False

    )

    print(
        "Test samples:",
        len(test_dataset)
    )

    print(
        "Total experiments:",
        len(EXPERIMENTS)
    )

    # --------------------------------------------------------
    # CSV storage
    # --------------------------------------------------------

    csv_rows = []

    # --------------------------------------------------------
    # Run all experiments
    # --------------------------------------------------------

    for experiment in EXPERIMENTS:

        report = generate_report(

            experiment,

            test_loader,

            test_dataset

        )

        # ----------------------------------------------------
        # Store summary
        # ----------------------------------------------------

        csv_rows.append({

            "experiment":
                experiment["name"],

            "background_precision":
                report[
                    "Background"
                ]["precision"],

            "background_recall":
                report[
                    "Background"
                ]["recall"],

            "background_f1":
                report[
                    "Background"
                ]["f1-score"],

            "building_precision":
                report[
                    "Building"
                ]["precision"],

            "building_recall":
                report[
                    "Building"
                ]["recall"],

            "building_f1":
                report[
                    "Building"
                ]["f1-score"],

            "accuracy":
                report[
                    "accuracy"
                ],

            "macro_precision":
                report[
                    "macro avg"
                ]["precision"],

            "macro_recall":
                report[
                    "macro avg"
                ]["recall"],

            "macro_f1":
                report[
                    "macro avg"
                ]["f1-score"],

            "weighted_precision":
                report[
                    "weighted avg"
                ]["precision"],

            "weighted_recall":
                report[
                    "weighted avg"
                ]["recall"],

            "weighted_f1":
                report[
                    "weighted avg"
                ]["f1-score"]

        })

    # ========================================================
    # SAVE SUMMARY CSV
    # ========================================================

    csv_path = os.path.join(
        OUTPUT_DIR,
        "all_classification_reports.csv"
    )

    fieldnames = list(
        csv_rows[0].keys()
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            csv_rows
        )

    # ========================================================
    # FINISHED
    # ========================================================

    print()
    print("=" * 70)
    print(
        "ALL CLASSIFICATION REPORTS GENERATED"
    )
    print("=" * 70)

    print(
        "Reports:",
        OUTPUT_DIR
    )

    print(
        "Summary CSV:",
        csv_path
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()