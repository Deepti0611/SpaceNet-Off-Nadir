import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ============================================================
# PROJECT ROOT AND IMPORTS
# ============================================================

# Saved in models/unet_resnet34_cbam_bce_dice/
ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
sys.path.insert(0, ROOT_DIR)

from ml_pipeline.pytorch_dataset import SpaceNetDataset
from models.unet_resnet34_cbam_bce_dice.unet_resnet34_cbam_model import (
    get_model
)


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(ROOT_DIR, "dataset", "metadata.csv")

IMAGE_SIZE = 512
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
NUM_EPOCHS = 10

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "checkpoints")

BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "unet_resnet34_cbam_bce_dice_best.pth"
)

HISTORY_PATH = os.path.join(
    EXPERIMENT_DIR,
    "unet_resnet34_cbam_bce_dice_history.json"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOSS FUNCTIONS: BCE + DICE
# ============================================================

def dice_loss(logits, targets, smooth=1e-6):

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.contiguous().view(
        probabilities.size(0), -1
    )
    targets = targets.contiguous().view(
        targets.size(0), -1
    )

    intersection = (probabilities * targets).sum(dim=1)

    dice = (
        (2.0 * intersection + smooth)
        / (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
            + smooth
        )
    )

    return 1.0 - dice.mean()


def combined_loss(logits, targets):

    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets
    )

    return bce + dice_loss(logits, targets)


# ============================================================
# METRICS
# ============================================================

def calculate_iou(logits, targets, threshold=0.5, smooth=1e-6):

    probabilities = torch.sigmoid(logits)
    predictions = (probabilities > threshold).float()

    predictions = predictions.contiguous().view(
        predictions.size(0), -1
    )
    targets = targets.contiguous().view(
        targets.size(0), -1
    )

    intersection = (predictions * targets).sum(dim=1)

    union = (
        predictions.sum(dim=1)
        + targets.sum(dim=1)
        - intersection
    )

    iou = (intersection + smooth) / (union + smooth)

    return iou.mean().item()


def calculate_dice(logits, targets, threshold=0.5):

    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= threshold).float()

    predictions = predictions.contiguous().view(
        predictions.size(0), -1
    )
    targets = targets.contiguous().view(
        targets.size(0), -1
    )

    intersection = (predictions * targets).sum(dim=1)

    dice = (
        2.0 * intersection + 1e-7
    ) / (
        predictions.sum(dim=1)
        + targets.sum(dim=1)
        + 1e-7
    )

    return dice.mean().item()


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
    total_iou = 0.0

    for batch_idx, (images, masks) in enumerate(loader):

        images, masks = resize_batch(images, masks)

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

        loss = combined_loss(logits, masks)

        loss.backward()
        optimizer.step()

        batch_iou = calculate_iou(logits, masks)

        total_loss += loss.item()
        total_iou += batch_iou

        print(
            f"  Batch {batch_idx + 1}/{len(loader)} "
            f"| Loss: {loss.item():.4f} "
            f"| IoU: {batch_iou:.4f}"
        )

    return (
        total_loss / len(loader),
        total_iou / len(loader)
    )


# ============================================================
# VALIDATION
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

            logits = model(images)

            loss = combined_loss(logits, masks)

            total_loss += loss.item()
            total_iou += calculate_iou(logits, masks)
            total_dice += calculate_dice(logits, masks)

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
    print("U-NET RESNET34 + CBAM | BCE + DICE")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Epochs:", NUM_EPOCHS)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("\nLoading datasets...")

    train_dataset = SpaceNetDataset(
        metadata_path=METADATA_PATH,
        split="train"
    )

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

    # Full fine-tuning: encoder, decoder, CBAM and segmentation
    # head are all trainable.
    model = get_model().to(DEVICE)

    for parameter in model.parameters():
        parameter.requires_grad = True

    print("\nFull Fine-Tuning Configuration:")
    print("Encoder: TRAINABLE")
    print("Decoder: TRAINABLE")
    print("CBAM: TRAINABLE")
    print("Segmentation head: TRAINABLE")

    optimizer = torch.optim.AdamW(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "validation_loss": [],
        "validation_iou": [],
        "validation_dice": []
    }

    best_val_iou = -1.0

    print("\nStarting training...")

    for epoch in range(NUM_EPOCHS):

        print("\n" + "=" * 70)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print("=" * 70)

        train_loss, train_iou = train_one_epoch(
            model,
            train_loader,
            optimizer
        )

        val_loss, val_iou, val_dice = validate(
            model,
            validation_loader
        )

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        history["validation_iou"].append(val_iou)
        history["validation_dice"].append(val_dice)

        print("\nEpoch results:")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train IoU : {train_iou:.4f}")
        print(f"Val Loss  : {val_loss:.4f}")
        print(f"Val IoU   : {val_iou:.4f}")
        print(f"Val Dice  : {val_dice:.4f}")

        if val_iou > best_val_iou:

            best_val_iou = val_iou

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("Best model saved!")

    with open(HISTORY_PATH, "w") as file:
        json.dump(history, file, indent=4)

    print("\n" + "=" * 70)
    print("CBAM + BCE + DICE TRAINING COMPLETED")
    print("=" * 70)
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print("Best model:", BEST_MODEL_PATH)
    print("History:", HISTORY_PATH)


if __name__ == "__main__":
    main()
