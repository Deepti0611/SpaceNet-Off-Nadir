import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

# ============================================================
# PATH SETUP
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

sys.path.insert(0, PROJECT_ROOT)

from pytorch_dataset import SpaceNetDataset
from deeplabv3plus_resnet50_model import get_model


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "metadata.csv"
)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "deeplabv3plus_resnet50_best.pth"
)

REPORT_DIR = os.path.join(
    os.path.dirname(__file__),
    "classification_reports"
)

IMAGE_SIZE = 512
BATCH_SIZE = 1
THRESHOLD = 0.5


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# ============================================================
# CREATE REPORT DIRECTORY
# ============================================================

os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# LOAD TEST DATASET
# ============================================================

test_dataset = SpaceNetDataset(
    METADATA_PATH,
    split="test"
)

print("Test samples:", len(test_dataset))


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# LOAD MODEL
# ============================================================

model = get_model().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.eval()

print("Model loaded:", MODEL_PATH)


# ============================================================
# STORAGE
# ============================================================

all_predictions = []
all_targets = []

angle_predictions = {}
angle_targets = {}


# ============================================================
# EVALUATION
# ============================================================

with torch.no_grad():

    for idx, (images, masks) in enumerate(test_loader):

        # ----------------------------------------------------
        # Use first 3 channels
        # ----------------------------------------------------

        images = images[:, :3, :, :]

        # ----------------------------------------------------
        # Resize image
        # ----------------------------------------------------

        images = F.interpolate(
            images,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        # ----------------------------------------------------
        # Resize mask
        # ----------------------------------------------------

        masks = F.interpolate(
            masks,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="nearest"
        )

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        outputs = model(images)

        # ----------------------------------------------------
        # Convert logits to binary predictions
        # ----------------------------------------------------

        probabilities = torch.sigmoid(outputs)

        predictions = (
            probabilities > THRESHOLD
        ).float()

        # ----------------------------------------------------
        # Flatten
        # ----------------------------------------------------

        predictions = predictions.view(-1).cpu().numpy()
        targets = masks.view(-1).cpu().numpy()

        predictions = predictions.astype(int)
        targets = targets.astype(int)

        # ----------------------------------------------------
        # Store overall predictions
        # ----------------------------------------------------

        all_predictions.extend(predictions)
        all_targets.extend(targets)

        # ----------------------------------------------------
        # Get viewing angle
        # ----------------------------------------------------

        sample_info = test_dataset.metadata.iloc[idx]

        angle = str(sample_info["angle"])

        if angle not in angle_predictions:

            angle_predictions[angle] = []
            angle_targets[angle] = []

        angle_predictions[angle].extend(predictions)
        angle_targets[angle].extend(targets)


# ============================================================
# OVERALL CLASSIFICATION REPORT
# ============================================================

print()
print("=" * 70)
print("OVERALL CLASSIFICATION REPORT")
print("=" * 70)

overall_report = classification_report(
    all_targets,
    all_predictions,
    labels=[0, 1],
    target_names=["Background", "Building"],
    digits=4,
    zero_division=0
)

print(overall_report)


# ============================================================
# SAVE OVERALL REPORT
# ============================================================

overall_report_path = os.path.join(
    REPORT_DIR,
    "overall_classification_report.txt"
)

with open(overall_report_path, "w") as f:

    f.write(
        "DeepLabV3+ ResNet50 - Baseline\n"
    )

    f.write(
        "Overall Classification Report\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(overall_report)


# ============================================================
# ANGLE-WISE CLASSIFICATION REPORTS
# ============================================================

print()
print("=" * 70)
print("ANGLE-WISE CLASSIFICATION REPORTS")
print("=" * 70)


for angle in sorted(
    angle_predictions,
    key=lambda x: float(x)
):

    print()
    print("-" * 70)
    print("Angle:", angle)
    print("-" * 70)

    report = classification_report(
        angle_targets[angle],
        angle_predictions[angle],
        labels=[0, 1],
        target_names=["Background", "Building"],
        digits=4,
        zero_division=0
    )

    print(report)

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    safe_angle = angle.replace("°", "")

    report_path = os.path.join(
        REPORT_DIR,
        f"angle_{safe_angle}_classification_report.txt"
    )

    with open(report_path, "w") as f:

        f.write(
            "DeepLabV3+ ResNet50 - Baseline\n"
        )

        f.write(
            f"Viewing Angle: {angle}\n"
        )

        f.write(
            "=" * 70 + "\n\n"
        )

        f.write(report)


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 70)
print("CLASSIFICATION REPORTS SAVED")
print("=" * 70)

print(
    "Reports saved to:",
    REPORT_DIR
)