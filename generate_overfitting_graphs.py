
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "overfitting_analysis"

MODEL_GROUPS = {
    "segformer": OUTPUT_DIR / "segformer",
    "unet": OUTPUT_DIR / "unet",
    "deeplabv3": OUTPUT_DIR / "deeplabv3"
}

for folder in MODEL_GROUPS.values():
    folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# MODEL IDENTIFICATION
# --------------------------------------------------

def get_model_group(file_path):

    name = str(file_path).lower()

    if "segformer" in name:
        return "segformer"

    if "unet" in name:
        return "unet"

    if "deeplabv3" in name:
        return "deeplabv3"

    return None


# --------------------------------------------------
# GET METRIC USING ALTERNATIVE KEY NAMES
# --------------------------------------------------

def get_metric(history, possible_keys):

    for key in possible_keys:
        if key in history and history[key]:
            return history[key]

    return None


# --------------------------------------------------
# GENERATE GRAPH
# --------------------------------------------------

def generate_graph(json_path):

    with open(json_path, "r") as file:
        history = json.load(file)

    # Support both naming conventions
    train_loss = get_metric(
        history, ["train_loss", "training_loss"]
    )

    val_loss = get_metric(
        history, ["val_loss", "validation_loss"]
    )

    val_iou = get_metric(
        history, ["val_iou", "validation_iou"]
    )

    val_dice = get_metric(
        history, ["val_dice", "validation_dice"]
    )

    metrics = {
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "validation_iou": val_iou,
        "validation_dice": val_dice
    }

    # Check for missing metrics
    missing = [
        name for name, values in metrics.items()
        if values is None
    ]

    if missing:
        print(f"Skipping {json_path.name}: missing {missing}")
        return False

    # Check epoch counts
    lengths = [len(values) for values in metrics.values()]

    if len(set(lengths)) != 1:
        print(f"Skipping {json_path.name}: inconsistent epoch counts")
        return False

    epochs = np.arange(1, lengths[0] + 1)

    # Best epoch based on highest validation IoU
    best_epoch = int(np.argmax(val_iou)) + 1

    # --------------------------------------------------
    # CREATE THREE-PANEL FIGURE
    # --------------------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    experiment_name = json_path.stem.replace("_history", "")

    readable_name = experiment_name.replace("_", " ").title()

    fig.suptitle(
        readable_name,
        fontsize=14,
        fontweight="bold"
    )

    # PANEL 1: LOSS
    axes[0].plot(
        epochs, train_loss,
        marker="o",
        linewidth=2,
        label="Training"
    )

    axes[0].plot(
        epochs, val_loss,
        marker="o",
        linewidth=2,
        label="Validation"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # PANEL 2: IOU
    axes[1].plot(
        epochs, val_iou,
        marker="o",
        linewidth=2,
        label="Validation"
    )

    axes[1].set_title("IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("IoU")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # PANEL 3: DICE
    axes[2].plot(
        epochs, val_dice,
        marker="o",
        linewidth=2,
        label="Validation"
    )

    axes[2].set_title("Dice")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dice")
    axes[2].set_ylim(0, 1)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # MARK BEST VALIDATION IOU EPOCH
    for ax in axes:

        ax.axvline(
            x=best_epoch,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            label=f"Best val IoU epoch: {best_epoch}"
        )

        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.92])

    # --------------------------------------------------
    # SAVE
    # --------------------------------------------------

    group = get_model_group(json_path)

    output_path = (
        MODEL_GROUPS[group] /
        f"{experiment_name}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path.relative_to(PROJECT_DIR)}")

    return True


# --------------------------------------------------
# PROCESS ALL EXPERIMENTS
# --------------------------------------------------

def main():

    history_files = sorted(
        MODELS_DIR.rglob("*_history.json")
    )

    print(f"\nFound {len(history_files)} history files.\n")

    successful = 0
    skipped = 0

    for json_path in history_files:

        group = get_model_group(json_path)

        if group is None:
            print(f"Unknown model: {json_path}")
            skipped += 1
            continue

        if generate_graph(json_path):
            successful += 1
        else:
            skipped += 1

    print("\n================================")
    print("GRAPH GENERATION COMPLETED")
    print("================================")
    print(f"Total history files: {len(history_files)}")
    print(f"Graphs generated: {successful}")
    print(f"Files skipped: {skipped}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
