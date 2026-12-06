"""
Generate training and validation curves for
DeepLabV3+ + ResNet50 experiments.

Input:
    csv/training_history.csv

Output:
    graphs/training_curves/
"""

import csv
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# LOCATION
# ============================================================

HERE = Path(__file__).resolve().parent


# ============================================================
# EXPERIMENT FOLDER NAMES
# ============================================================

FOLDER_NAMES = {

    "Baseline":
        "deeplabv3plus_resnet50",

    "Focal + Dice":
        "deeplabv3plus_resnet50_focal_dice",

    "Geometric Augmentation":
        "deeplabv3plus_resnet50_geometric",

    "Perspective Augmentation":
        "deeplabv3plus_resnet50_perspective",

    "Shadow Augmentation":
        "deeplabv3plus_resnet50_shadow",

    "Linear Probing":
        "deeplabv3plus_resnet50_linear_probe",

    "Partial Fine-Tuning":
        "deeplabv3plus_resnet50_partial",

    "CBAM + BCE/Dice":
        "deeplabv3plus_cbam_bce_dice",

    "CBAM + Focal/Dice":
        "deeplabv3plus_cbam_focal"

}


# ============================================================
# HISTORY COLUMNS
# ============================================================

LOSS_COLUMNS = [
    "train_loss",
    "validation_loss"
]

IOU_COLUMNS = [
    "train_iou",
    "validation_iou"
]

DICE_COLUMNS = [
    "train_dice",
    "validation_dice"
]


# ============================================================
# READ CSV
# ============================================================

def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


# ============================================================
# CONVERT VALUE
# ============================================================

def value(row, key):

    raw = row.get(
        key,
        ""
    )

    if raw is None:
        return None

    raw = str(raw).strip()

    if raw == "":
        return None

    try:

        result = float(raw)

        if np.isfinite(result):

            return result

    except ValueError:

        pass

    return None


# ============================================================
# GENERATE ONE EXPERIMENT'S CURVES
# ============================================================

def generate_experiment(
    experiment,
    rows,
    output
):

    # --------------------------------------------------------
    # Sort by epoch
    # --------------------------------------------------------

    rows = sorted(

        rows,

        key=lambda r: int(
            r["epoch"]
        )

    )

    epochs = [

        int(r["epoch"])

        for r in rows

    ]

    # --------------------------------------------------------
    # Extract values
    # --------------------------------------------------------

    train_loss = [
        value(r, "train_loss")
        for r in rows
    ]

    val_loss = [
        value(r, "validation_loss")
        for r in rows
    ]

    train_iou = [
        value(r, "train_iou")
        for r in rows
    ]

    val_iou = [
        value(r, "validation_iou")
        for r in rows
    ]

    train_dice = [
        value(r, "train_dice")
        for r in rows
    ]

    val_dice = [
        value(r, "validation_dice")
        for r in rows
    ]

    # --------------------------------------------------------
    # Folder
    # --------------------------------------------------------

    folder = (
        output
        / FOLDER_NAMES.get(
            experiment,
            experiment
        )
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save helper
    # --------------------------------------------------------

    def save(fig, name):

        fig.tight_layout()

        fig.savefig(

            folder / name,

            dpi=220,

            bbox_inches="tight"

        )

        plt.close(fig)

        print(
            "Saved:",
            folder / name
        )

    # --------------------------------------------------------
    # Plot helper
    # --------------------------------------------------------

    def plot_pair(
        train_values,
        validation_values,
        ylabel,
        title,
        filename,
        ylim=None
    ):

        has_train = any(
            v is not None
            for v in train_values
        )

        has_validation = any(
            v is not None
            for v in validation_values
        )

        if not (
            has_train
            or has_validation
        ):

            print(
                "Skipped:",
                experiment,
                filename,
                "(no data)"
            )

            return

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        if has_train:

            ax.plot(

                epochs,

                [
                    np.nan
                    if v is None
                    else v

                    for v in train_values
                ],

                marker="o",

                markersize=3,

                label="Training"

            )

        if has_validation:

            ax.plot(

                epochs,

                [
                    np.nan
                    if v is None
                    else v

                    for v in validation_values
                ],

                marker="o",

                markersize=3,

                label="Validation"

            )

        ax.set_xlabel(
            "Epoch"
        )

        ax.set_ylabel(
            ylabel
        )

        ax.set_title(
            title
        )

        if ylim is not None:

            ax.set_ylim(
                ylim
            )

        ax.grid(
            alpha=0.25
        )

        ax.legend()

        save(
            fig,
            filename
        )

    # ========================================================
    # LOSS
    # ========================================================

    plot_pair(

        train_loss,

        val_loss,

        "Loss",

        f"{experiment} — Training vs Validation Loss",

        "loss_curve.png"

    )

    # ========================================================
    # IOU
    # ========================================================

    plot_pair(

        train_iou,

        val_iou,

        "IoU",

        f"{experiment} — Training vs Validation IoU",

        "iou_curve.png",

        ylim=(0, 1)

    )

    # ========================================================
    # DICE
    # ========================================================

    plot_pair(

        train_dice,

        val_dice,

        "Dice",

        f"{experiment} — Training vs Validation Dice",

        "dice_curve.png",

        ylim=(0, 1)

    )


# ============================================================
# CONSOLIDATED CURVES
# ============================================================

def generate_consolidated(
    grouped,
    output
):

    consolidated = (
        output
        / "consolidated"
    )

    consolidated.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # IOU
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    plotted = False

    for experiment, rows in grouped.items():

        rows = sorted(

            rows,

            key=lambda r: int(
                r["epoch"]
            )

        )

        epochs = [
            int(r["epoch"])
            for r in rows
        ]

        values = [
            value(
                r,
                "validation_iou"
            )

            for r in rows
        ]

        if not any(
            v is not None
            for v in values
        ):

            continue

        ax.plot(

            epochs,

            [
                np.nan
                if v is None
                else v

                for v in values
            ],

            marker="o",

            markersize=2,

            label=experiment

        )

        plotted = True

    if plotted:

        ax.set(

            xlabel="Epoch",

            ylabel="Validation IoU",

            ylim=(0, 1),

            title=(
                "Validation IoU Across "
                "DeepLabV3+ Experiments"
            )

        )

        ax.grid(
            alpha=0.25
        )

        ax.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )

        fig.tight_layout()

        fig.savefig(

            consolidated
            / "validation_iou_comparison.png",

            dpi=220,

            bbox_inches="tight"

        )

        plt.close(fig)

        print(
            "Saved:",
            consolidated
            / "validation_iou_comparison.png"
        )

    else:

        plt.close(fig)

        print(
            "Skipped consolidated "
            "validation IoU graph."
        )

    # ========================================================
    # DICE
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    plotted = False

    for experiment, rows in grouped.items():

        rows = sorted(

            rows,

            key=lambda r: int(
                r["epoch"]
            )

        )

        epochs = [
            int(r["epoch"])
            for r in rows
        ]

        values = [
            value(
                r,
                "validation_dice"
            )

            for r in rows
        ]

        if not any(
            v is not None
            for v in values
        ):

            continue

        ax.plot(

            epochs,

            [
                np.nan
                if v is None
                else v

                for v in values
            ],

            marker="o",

            markersize=2,

            label=experiment

        )

        plotted = True

    if plotted:

        ax.set(

            xlabel="Epoch",

            ylabel="Validation Dice",

            ylim=(0, 1),

            title=(
                "Validation Dice Across "
                "DeepLabV3+ Experiments"
            )

        )

        ax.grid(
            alpha=0.25
        )

        ax.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )

        fig.tight_layout()

        fig.savefig(

            consolidated
            / "validation_dice_comparison.png",

            dpi=220,

            bbox_inches="tight"

        )

        plt.close(fig)

        print(
            "Saved:",
            consolidated
            / "validation_dice_comparison.png"
        )

    else:

        plt.close(fig)

        print(
            "Skipped consolidated "
            "validation Dice graph."
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    source = (
        HERE
        / "csv"
        / "training_history.csv"
    )

    if not source.is_file():

        raise SystemExit(
            "Run generate_csv.py first."
        )

    rows = read_csv(
        source
    )

    # --------------------------------------------------------
    # Group by experiment
    # --------------------------------------------------------

    grouped = defaultdict(list)

    for row in rows:

        grouped[
            row["experiment"]
        ].append(row)

    print("=" * 70)
    print("GENERATING TRAINING CURVES")
    print("=" * 70)

    print(
        f"Experiments with history: "
        f"{len(grouped)}"
    )

    print()

    # --------------------------------------------------------
    # Individual graphs
    # --------------------------------------------------------

    output = (
        HERE
        / "graphs"
        / "training_curves"
    )

    for experiment, experiment_rows in grouped.items():

        print(
            f"Processing: {experiment}"
        )

        generate_experiment(

            experiment,

            experiment_rows,

            output

        )

    # --------------------------------------------------------
    # Consolidated graphs
    # --------------------------------------------------------

    generate_consolidated(
        grouped,
        output
    )

    print()
    print("=" * 70)
    print("TRAINING CURVES COMPLETE")
    print("=" * 70)