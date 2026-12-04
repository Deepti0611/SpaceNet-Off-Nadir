import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp


# ============================================================
# PROJECT ROOT AND IMPORTS
# ============================================================

# This script is intended to be saved in:
# models/unet_resnet34_linear_probe/train_unet_resnet34_linear_probe.py
ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
sys.path.insert(0, ROOT_DIR)

from pytorch_dataset import SpaceNetDataset


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(ROOT_DIR, "dataset", "metadata.csv")

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "checkpoints")
BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR, "unet_resnet34_linear_probe_best.pth"
)
HISTORY_PATH = os.path.join(
    EXPERIMENT_DIR, "unet_resnet34_linear_probe_history.json"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
EPOCHS = 10
THRESHOLD = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# MODEL
# ============================================================

def get_model():
    """Create U-Net with an ImageNet-pretrained ResNet34 encoder."""
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )


def configure_linear_probe(model):
    """
    Linear probing:
      - Freeze the complete ResNet34 encoder.
      - Keep the U-Net decoder and segmentation head trainable.
    """
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False

    # The decoder and segmentation head are trainable by default.
    return model


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    frozen = total - trainable
    return total, trainable, frozen


# ============================================================
# LOSS AND METRICS
# ============================================================

def dice_loss(logits, targets, smooth=1.0):
    probabilities = torch.sigmoid(logits).view(-1)
    targets = targets.view(-1)

    intersection = (probabilities * targets).sum()
    dice = (
        (2.0 * intersection + smooth)
        / (probabilities.sum() + targets.sum() + smooth)
    )
    return 1.0 - dice


def combined_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    return bce + dice_loss(logits, targets)


def calculate_dice(logits, targets, threshold=THRESHOLD):
    predictions = (torch.sigmoid(logits) >= threshold).float()
    predictions = predictions.view(-1)
    targets = targets.view(-1)

    intersection = (predictions * targets).sum()
    dice = (
        (2.0 * intersection + 1e-7)
        / (predictions.sum() + targets.sum() + 1e-7)
    )
    return dice.item()


def calculate_iou(logits, targets, threshold=THRESHOLD):
    predictions = (torch.sigmoid(logits) >= threshold).float()
    predictions = predictions.view(-1)
    targets = targets.view(-1)

    intersection = (predictions * targets).sum()
    union = predictions.sum() + targets.sum() - intersection

    if union.item() == 0:
        return 1.0

    return ((intersection + 1e-7) / (union + 1e-7)).item()


# ============================================================
# RESIZE
# ============================================================

def resize_batch(images, masks):
    images = F.interpolate(
        images,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )
    masks = F.interpolate(
        masks,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="nearest",
    )
    return images, masks


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch(model, loader, optimizer):
    model.train()

    # Important: model.train() switches BatchNorm layers to training mode.
    # The encoder is frozen, so keep its BatchNorm running statistics fixed.
    model.encoder.eval()

    total_loss = 0.0

    for batch_idx, (images, masks) in enumerate(loader):
        # Dataset currently returns RGB (3-channel) images.
        images, masks = resize_batch(images, masks)
        images = images.to(DEVICE)
        masks = masks.to(DEVICE).float()

        optimizer.zero_grad()

        logits = model(images)
        loss = combined_loss(logits, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        print(
            f"  Batch {batch_idx + 1}/{len(loader)}"
            f" | Loss: {loss.item():.4f}"
        )

    return total_loss / len(loader)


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
            masks = masks.to(DEVICE).float()

            logits = model(images)
            loss = combined_loss(logits, masks)

            total_loss += loss.item()
            total_iou += calculate_iou(logits, masks)
            total_dice += calculate_dice(logits, masks)

    return (
        total_loss / len(loader),
        total_iou / len(loader),
        total_dice / len(loader),
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("U-NET RESNET34 - LINEAR PROBING")
    print("=" * 70)
    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Epochs:", EPOCHS)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("\nLoading datasets...")
    train_dataset = SpaceNetDataset(METADATA_PATH, "train")
    validation_dataset = SpaceNetDataset(METADATA_PATH, "validation")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    print("\nLoading U-Net...")
    model = get_model()
    model = configure_linear_probe(model)
    model = model.to(DEVICE)

    total, trainable, frozen = count_parameters(model)
    print("\nParameter verification:")
    print(f"  Total parameters:     {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
    print(f"  Frozen parameters:    {frozen:,}")
    print("  ResNet34 encoder:     FROZEN")
    print("  U-Net decoder:        TRAINABLE")
    print("  Segmentation head:    TRAINABLE")

    # Only parameters with requires_grad=True are passed to AdamW.
    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
    )

    history = {
        "train_loss": [],
        "validation_loss": [],
        "validation_iou": [],
        "validation_dice": [],
    }

    best_iou = -1.0

    print("\nStarting training...")
    for epoch in range(EPOCHS):
        print("\n" + "=" * 70)
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print("-" * 70)

        train_loss = train_one_epoch(model, train_loader, optimizer)
        val_loss, val_iou, val_dice = validate(model, validation_loader)

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        history["validation_iou"].append(val_iou)
        history["validation_dice"].append(val_dice)

        print("\nEpoch results:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Val IoU:    {val_iou:.4f}")
        print(f"  Val Dice:   {val_dice:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("\nBest model checkpoint saved.")

        print("=" * 70)

    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\nTraining completed.")
    print(f"Best validation IoU: {best_iou:.4f}")
    print("Best checkpoint:", BEST_MODEL_PATH)
    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
