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

MODEL_DIR = os.path.dirname(__file__)
sys.path.insert(0, MODEL_DIR)

from deeplabv3plus_resnet50_focal_model import (
    get_model,
    set_batchnorm_eval
)


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(
    ROOT_DIR,
    "dataset",
    "metadata.csv"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
EPOCHS = 10

ALPHA = 0.25
GAMMA = 2.0

MODEL_DIR = os.path.join(
    ROOT_DIR,
    "models",
    "deeplabv3plus_resnet50_focal_dice"
)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "deeplabv3plus_resnet50_focal_best.pth"
)

HISTORY_PATH = os.path.join(
    MODEL_DIR,
    "deeplabv3plus_resnet50_focal_history.json"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

print()
print("Loss: Focal + Dice")
print("Focal alpha:", ALPHA)
print("Focal gamma:", GAMMA)


# ============================================================
# DICE LOSS
# ============================================================

def dice_loss(logits, targets, smooth=1e-6):

    probs = torch.sigmoid(logits)

    probs = probs.contiguous().view(
        probs.size(0),
        -1
    )

    targets = targets.contiguous().view(
        targets.size(0),
        -1
    )

    intersection = (
        probs * targets
    ).sum(dim=1)

    dice = (
        (2.0 * intersection + smooth)
        /
        (
            probs.sum(dim=1)
            + targets.sum(dim=1)
            + smooth
        )
    )

    return 1.0 - dice.mean()


# ============================================================
# FOCAL LOSS
# ============================================================

def focal_loss(
    logits,
    targets,
    alpha=0.25,
    gamma=2.0
):

    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none"
    )

    probabilities = torch.sigmoid(logits)

    pt = (
        probabilities * targets
        + (1 - probabilities) * (1 - targets)
    )

    alpha_t = (
        alpha * targets
        + (1 - alpha) * (1 - targets)
    )

    focal = (
        alpha_t
        * ((1 - pt) ** gamma)
        * bce
    )

    return focal.mean()


# ============================================================
# COMBINED LOSS
# ============================================================

def combined_loss(logits, targets):

    focal = focal_loss(
        logits,
        targets,
        alpha=ALPHA,
        gamma=GAMMA
    )

    dice = dice_loss(
        logits,
        targets
    )

    return focal + dice


# ============================================================
# IoU
# ============================================================

def calculate_iou(
    logits,
    targets,
    threshold=0.5
):

    probs = torch.sigmoid(logits)

    preds = (
        probs > threshold
    ).float()

    intersection = (
        preds * targets
    ).sum()

    union = (
        preds.sum()
        + targets.sum()
        - intersection
    )

    if union == 0:
        return 1.0

    return (
        intersection / union
    ).item()


# ============================================================
# DICE SCORE
# ============================================================

def calculate_dice(
    logits,
    targets,
    threshold=0.5
):

    probs = torch.sigmoid(logits)

    preds = (
        probs > threshold
    ).float()

    intersection = (
        preds * targets
    ).sum()

    denominator = (
        preds.sum()
        + targets.sum()
    )

    if denominator == 0:
        return 1.0

    return (
        2.0 * intersection
        / denominator
    ).item()


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = SpaceNetDataset(
        METADATA_PATH,
        split="train"
    )

    val_dataset = SpaceNetDataset(
        METADATA_PATH,
        split="validation"
    )

    print(
        "Train samples:",
        len(train_dataset)
    )

    print(
        "Validation samples:",
        len(val_dataset)
    )


    # --------------------------------------------------------
    # Data loaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = get_model().to(device)

    set_batchnorm_eval(model)

    print()
    print(
        "Model: DeepLabV3+ with ResNet50 encoder"
    )

    print(
        "Parameters:",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )


    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )


    # --------------------------------------------------------
    # History
    # --------------------------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_iou": [],
        "val_dice": []
    }


    best_val_iou = -1.0
    best_epoch = -1


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(EPOCHS):

        model.train()

        # BatchNorm must remain in evaluation mode
        # because batch size = 1.
        set_batchnorm_eval(model)

        running_loss = 0.0


        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        for images, masks in train_loader:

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

            # BCE/Focal requires floating-point targets
            masks = masks.to(device).float()


            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            outputs = model(images)


            # ------------------------------------------------
            # Focal + Dice
            # ------------------------------------------------

            loss = combined_loss(
                outputs,
                masks
            )


            # ------------------------------------------------
            # Backpropagation
            # ------------------------------------------------

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()


            running_loss += loss.item()


        train_loss = (
            running_loss
            / len(train_loader)
        )


        # ====================================================
        # VALIDATION
        # ====================================================

        model.eval()

        val_loss_total = 0.0
        val_iou_total = 0.0
        val_dice_total = 0.0


        with torch.no_grad():

            for images, masks in val_loader:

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


                # Forward
                outputs = model(images)


                # Focal + Dice
                loss = combined_loss(
                    outputs,
                    masks
                )

                val_loss_total += loss.item()


                # Metrics
                val_iou_total += calculate_iou(
                    outputs,
                    masks
                )

                val_dice_total += calculate_dice(
                    outputs,
                    masks
                )


        val_loss = (
            val_loss_total
            / len(val_loader)
        )

        val_iou = (
            val_iou_total
            / len(val_loader)
        )

        val_dice = (
            val_dice_total
            / len(val_loader)
        )


        # ====================================================
        # SAVE HISTORY
        # ====================================================

        history["train_loss"].append(
            train_loss
        )

        history["val_loss"].append(
            val_loss
        )

        history["val_iou"].append(
            val_iou
        )

        history["val_dice"].append(
            val_dice
        )


        # ====================================================
        # SAVE BEST MODEL
        # ====================================================

        if val_iou > best_val_iou:

            best_val_iou = val_iou
            best_epoch = epoch + 1

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_iou": val_iou,
                    "val_loss": val_loss
                },
                BEST_MODEL_PATH
            )

            print("-> Best model saved")


        # ====================================================
        # PRINT RESULTS
        # ====================================================

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val IoU: {val_iou:.4f} "
            f"Val Dice: {val_dice:.4f}"
        )


    # ========================================================
    # SAVE HISTORY
    # ========================================================

    with open(
        HISTORY_PATH,
        "w"
    ) as f:

        json.dump(
            history,
            f,
            indent=4
        )


    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("Training complete.")

    print(
        "Best validation IoU:",
        best_val_iou
    )

    print(
        "Best epoch:",
        best_epoch
    )

    print(
        "Best model:",
        BEST_MODEL_PATH
    )

    print(
        "History:",
        HISTORY_PATH
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()