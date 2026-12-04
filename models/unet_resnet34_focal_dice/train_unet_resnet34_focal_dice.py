import os
import sys
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ---------------------------------------------------------
# PROJECT ROOT
# ---------------------------------------------------------
ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
sys.path.insert(0, ROOT_DIR)

from ml_pipeline.pytorch_dataset import SpaceNetDataset
from models.unet_resnet34.unet_resnet34_model import get_model


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
METADATA_PATH = os.path.join(ROOT_DIR, "dataset", "metadata.csv")

IMAGE_SIZE = 512
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
NUM_EPOCHS = 10

EXPERIMENT_DIR = os.path.join(ROOT_DIR, "models", "unet_resnet34_focal_dice")
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "checkpoints")
BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR, "unet_resnet34_focal_dice_best.pth"
)
HISTORY_PATH = os.path.join(
    EXPERIMENT_DIR, "unet_resnet34_focal_dice_history.json"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------
# LOSSES — MATCHING THE SEGFORMER EXPERIMENT
# ---------------------------------------------------------
def dice_loss(logits, targets, smooth=1e-6):
    probabilities = torch.sigmoid(logits).contiguous().view(
        logits.size(0), -1
    )
    targets = targets.contiguous().view(targets.size(0), -1)

    intersection = (probabilities * targets).sum(dim=1)
    dice = (2.0 * intersection + smooth) / (
        probabilities.sum(dim=1) + targets.sum(dim=1) + smooth
    )
    return 1.0 - dice.mean()


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    probabilities = torch.sigmoid(logits)
    pt = probabilities * targets + (1 - probabilities) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    focal = alpha_t * ((1 - pt) ** gamma) * bce
    return focal.mean()


def combined_loss(logits, targets):
    return focal_loss(
        logits, targets, alpha=0.25, gamma=2.0
    ) + dice_loss(logits, targets)


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------
def calculate_iou(logits, targets, threshold=0.5, smooth=1e-6):
    predictions = (torch.sigmoid(logits) > threshold).float()
    predictions = predictions.contiguous().view(predictions.size(0), -1)
    targets = targets.contiguous().view(targets.size(0), -1)

    intersection = (predictions * targets).sum(dim=1)
    union = predictions.sum(dim=1) + targets.sum(dim=1) - intersection
    return ((intersection + smooth) / (union + smooth)).mean().item()


def calculate_dice(logits, targets, threshold=0.5, smooth=1e-7):
    predictions = (torch.sigmoid(logits) >= threshold).float()
    predictions = predictions.contiguous().view(predictions.size(0), -1)
    targets = targets.contiguous().view(targets.size(0), -1)

    intersection = (predictions * targets).sum(dim=1)
    dice = (2.0 * intersection + smooth) / (
        predictions.sum(dim=1) + targets.sum(dim=1) + smooth
    )
    return dice.mean().item()


# ---------------------------------------------------------
# RESIZE
# ---------------------------------------------------------
def resize_batch(images, masks):
    images = F.interpolate(
        images, size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear", align_corners=False
    )
    masks = F.interpolate(
        masks, size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest"
    )
    return images, masks


# ---------------------------------------------------------
# TRAINING AND VALIDATION
# ---------------------------------------------------------
def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0.0
    total_iou = 0.0

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        images, masks = resize_batch(images, masks)

        optimizer.zero_grad()
        logits = model(images)
        loss = combined_loss(logits, masks)
        loss.backward()
        optimizer.step()

        batch_iou = calculate_iou(logits.detach(), masks)
        total_loss += loss.item()
        total_iou += batch_iou

        print(
            f"  Batch {batch_idx + 1}/{len(loader)} "
            f"| Loss: {loss.item():.4f} | IoU: {batch_iou:.4f}"
        )

    return total_loss / len(loader), total_iou / len(loader)


def validate(model, loader):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            images, masks = resize_batch(images, masks)

            logits = model(images)
            total_loss += combined_loss(logits, masks).item()
            total_iou += calculate_iou(logits, masks)
            total_dice += calculate_dice(logits, masks)

    return (
        total_loss / len(loader),
        total_iou / len(loader),
        total_dice / len(loader),
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    print("=" * 70)
    print("U-NET RESNET34 + FOCAL LOSS + DICE LOSS")
    print("=" * 70)
    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Epochs:", NUM_EPOCHS)
    print("Focal alpha: 0.25 | gamma: 2.0")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    train_dataset = SpaceNetDataset(
        metadata_path=METADATA_PATH, split="train"
    )
    val_dataset = SpaceNetDataset(
        metadata_path=METADATA_PATH, split="validation"
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    model = get_model().to(DEVICE)

    # Full fine-tuning, matching the SegFormer focal + Dice experiment.
    for parameter in model.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "train_iou": [],
        "validation_loss": [],
        "validation_iou": [],
        "validation_dice": [],
    }

    best_val_iou = -1.0

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 70)

        train_loss, train_iou = train_one_epoch(
            model, train_loader, optimizer
        )
        val_loss, val_iou, val_dice = validate(model, val_loader)

        history["train_loss"].append(train_loss)
        history["train_iou"].append(train_iou)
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
            # Save raw state_dict to match the U-Net evaluators.
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("Best model saved:", BEST_MODEL_PATH)

    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\nTraining completed.")
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print("Checkpoint:", BEST_MODEL_PATH)
    print("History:", HISTORY_PATH)


if __name__ == "__main__":
    main()
