import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

# Save in: models/unet_resnet34_partial/train_unet_resnet34_partial.py
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)
from pytorch_dataset import SpaceNetDataset

METADATA_PATH = os.path.join(ROOT_DIR, "dataset", "metadata.csv")
EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "checkpoints")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "unet_resnet34_partial_best.pth")
HISTORY_PATH = os.path.join(EXPERIMENT_DIR, "unet_resnet34_partial_history.json")

IMAGE_SIZE = 512
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
EPOCHS = 10
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model():
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )


def configure_partial_finetuning(model):
    """
    Freeze the ResNet34 stem, layer1 and layer2.
    Unfreeze layer3 and layer4.
    Keep the U-Net decoder and segmentation head trainable.
    """
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False

    for parameter in model.encoder.layer3.parameters():
        parameter.requires_grad = True

    for parameter in model.encoder.layer4.parameters():
        parameter.requires_grad = True

    return model


def print_parameter_configuration(model):
    groups = [
        ("Stem (conv1 + bn1)", [model.encoder.conv1, model.encoder.bn1]),
        ("ResNet layer1", [model.encoder.layer1]),
        ("ResNet layer2", [model.encoder.layer2]),
        ("ResNet layer3", [model.encoder.layer3]),
        ("ResNet layer4", [model.encoder.layer4]),
        ("U-Net decoder", [model.decoder]),
        ("Segmentation head", [model.segmentation_head]),
    ]
    print("\nPartial fine-tuning configuration:")
    for name, modules in groups:
        params = [p for module in modules for p in module.parameters()]
        trainable = sum(p.numel() for p in params if p.requires_grad)
        frozen = sum(p.numel() for p in params if not p.requires_grad)
        status = "TRAINABLE" if trainable else "FROZEN"
        print(
            f"  {name:<24} {status:<10}"
            f" | trainable: {trainable:>10,} | frozen: {frozen:>10,}"
        )


def dice_loss(logits, targets, smooth=1.0):
    probabilities = torch.sigmoid(logits).view(-1)
    targets = targets.view(-1)
    intersection = (probabilities * targets).sum()
    dice = (2.0 * intersection + smooth) / (
        probabilities.sum() + targets.sum() + smooth
    )
    return 1.0 - dice


def combined_loss(logits, targets):
    return F.binary_cross_entropy_with_logits(logits, targets) + dice_loss(logits, targets)


def calculate_dice(logits, targets):
    predictions = (torch.sigmoid(logits) >= THRESHOLD).float().view(-1)
    targets = targets.view(-1)
    intersection = (predictions * targets).sum()
    return (
        (2.0 * intersection + 1e-7)
        / (predictions.sum() + targets.sum() + 1e-7)
    ).item()


def calculate_iou(logits, targets):
    predictions = (torch.sigmoid(logits) >= THRESHOLD).float().view(-1)
    targets = targets.view(-1)
    intersection = (predictions * targets).sum()
    union = predictions.sum() + targets.sum() - intersection
    if union.item() == 0:
        return 1.0
    return ((intersection + 1e-7) / (union + 1e-7)).item()


def resize_batch(images, masks):
    images = F.interpolate(
        images, size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear", align_corners=False
    )
    masks = F.interpolate(masks, size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest")
    return images, masks


def set_partial_training_mode(model):
    # Keep BatchNorm statistics fixed in the frozen encoder sections.
    model.train()
    model.encoder.eval()
    # The unfrozen residual stages remain in training mode.
    model.encoder.layer3.train()
    model.encoder.layer4.train()


def train_one_epoch(model, loader, optimizer):
    set_partial_training_mode(model)
    total_loss = 0.0

    for batch_idx, (images, masks) in enumerate(loader):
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


def validate(model, loader):
    model.eval()
    total_loss = total_iou = total_dice = 0.0

    with torch.no_grad():
        for images, masks in loader:
            images, masks = resize_batch(images, masks)
            images = images.to(DEVICE)
            masks = masks.to(DEVICE).float()

            logits = model(images)
            total_loss += combined_loss(logits, masks).item()
            total_iou += calculate_iou(logits, masks)
            total_dice += calculate_dice(logits, masks)

    return (
        total_loss / len(loader),
        total_iou / len(loader),
        total_dice / len(loader),
    )


def main():
    print("=" * 70)
    print("U-NET RESNET34 - PARTIAL FINE-TUNING")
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
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    print("\nLoading U-Net...")
    model = configure_partial_finetuning(get_model()).to(DEVICE)
    print_parameter_configuration(model)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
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
