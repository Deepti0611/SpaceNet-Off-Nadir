import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ============================================================
# PROJECT ROOT AND IMPORTS
# ============================================================

# This script is saved in:
# models/unet_resnet34_geometric/train_unet_resnet34_geometric.py

ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
sys.path.insert(0, ROOT_DIR)

from ml_pipeline.pytorch_dataset import SpaceNetDataset
from ml_pipeline.augmented_dataset import AugmentedSpaceNetDataset
from models.unet_resnet34.unet_resnet34_model import get_model


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(ROOT_DIR, "dataset", "metadata.csv")

IMAGE_SIZE = 512
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
EPOCHS = 10

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "checkpoints")

BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "unet_resnet34_geometric_best.pth"
)

HISTORY_PATH = os.path.join(
    EXPERIMENT_DIR,
    "unet_resnet34_geometric_history.json"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOSS FUNCTIONS
# ============================================================

def dice_loss(logits, targets, smooth=1.0):

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.view(-1)
    targets = targets.view(-1)

    intersection = (probabilities * targets).sum()

    dice = (
        (2.0 * intersection + smooth)
        / (
            probabilities.sum()
            + targets.sum()
            + smooth
        )
    )

    return 1.0 - dice


def combined_loss(logits, targets):

    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets
    )

    dice = dice_loss(
        logits,
        targets
    )

    return bce + dice


# ============================================================
# METRICS
# ============================================================

def calculate_dice(logits, targets, threshold=0.5):

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= threshold
    ).float()

    predictions = predictions.view(-1)
    targets = targets.view(-1)

    intersection = (predictions * targets).sum()

    dice = (
        2.0 * intersection + 1e-7
    ) / (
        predictions.sum()
        + targets.sum()
        + 1e-7
    )

    return dice.item()


def calculate_iou(logits, targets, threshold=0.5):

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= threshold
    ).float()

    predictions = predictions.view(-1)
    targets = targets.view(-1)

    intersection = (predictions * targets).sum()

    union = (
        predictions.sum()
        + targets.sum()
        - intersection
    )

    if union == 0:
        return 1.0

    iou = (
        intersection + 1e-7
    ) / (
        union + 1e-7
    )

    return iou.item()


# ============================================================
# RESIZE
# ============================================================

def resize_batch(images, masks):

    images = images[:, :3, :, :]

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

    return images, masks


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch(model, loader, optimizer):

    model.train()
    total_loss = 0.0

    for batch_idx, (images, masks) in enumerate(loader):

        images, masks = resize_batch(images, masks)

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = combined_loss(
            outputs,
            masks
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        print(
            f"  Batch {batch_idx + 1}/{len(loader)} "
            f"| Loss: {loss.item():.4f}"
        )

    return total_loss / len(loader)


# ============================================================
# VALIDATION (NO AUGMENTATION)
# ============================================================

def validate(model, loader):

    model.eval()

    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0

    with torch.no_grad():

        for images, masks in loader:

            images, masks = resize_batch(images, masks)

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)

            loss = combined_loss(
                outputs,
                masks
            )

            total_loss += loss.item()
            total_iou += calculate_iou(outputs, masks)
            total_dice += calculate_dice(outputs, masks)

    return (
        total_loss / len(loader),
        total_iou / len(loader),
        total_dice / len(loader)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("U-NET RESNET34 - GEOMETRIC AUGMENTATION")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Epochs:", EPOCHS)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Augmentation is applied only to the training split.
    train_dataset = AugmentedSpaceNetDataset(
        metadata_path=METADATA_PATH,
        split="train"
    )

    # Validation data remains unchanged.
    validation_dataset = SpaceNetDataset(
        metadata_path=METADATA_PATH,
        split="validation"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    model = get_model().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "validation_loss": [],
        "validation_iou": [],
        "validation_dice": []
    }

    best_iou = -1.0

    for epoch in range(EPOCHS):

        print("\n" + "=" * 70)
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print("=" * 70)

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer
        )

        validation_loss, validation_iou, validation_dice = validate(
            model,
            validation_loader
        )

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["validation_iou"].append(validation_iou)
        history["validation_dice"].append(validation_dice)

        print("\nEpoch results:")
        print(f"Train Loss:      {train_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")
        print(f"Validation IoU:  {validation_iou:.4f}")
        print(f"Validation Dice: {validation_dice:.4f}")

        if validation_iou > best_iou:

            best_iou = validation_iou

            # Save the raw state_dict to remain compatible with
            # the existing U-Net evaluation scripts.
            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("Best model checkpoint saved.")

    with open(HISTORY_PATH, "w") as file:
        json.dump(history, file, indent=4)

    print("\n" + "=" * 70)
    print("GEOMETRIC AUGMENTATION TRAINING COMPLETED")
    print("=" * 70)
    print(f"Best validation IoU: {best_iou:.4f}")
    print("Best model:", BEST_MODEL_PATH)
    print("History:", HISTORY_PATH)


if __name__ == "__main__":
    main()
