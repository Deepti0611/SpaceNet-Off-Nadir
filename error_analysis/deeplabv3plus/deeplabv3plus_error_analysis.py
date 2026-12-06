import os
import re
import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ============================================================
# PROJECT PATHS
# Place this file at: error_analysis/deeplabv3plus/error_analysis.py
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.pytorch_dataset import SpaceNetDataset

METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"
IMAGE_SIZE = 512
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = PROJECT_ROOT / "error_analysis" / "deeplabv3plus"
VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"
CSV_DIR = OUTPUT_DIR / "csv"
VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# MODEL / CHECKPOINT CONFIGURATION
# ============================================================
STANDARD_MODEL = PROJECT_ROOT / "models" / "deeplabv3plus_resnet50" / "deeplabv3plus_resnet50_model.py"
FOCAL_MODEL = PROJECT_ROOT / "models" / "deeplabv3plus_resnet50_focal_dice" / "deeplabv3plus_resnet50_focal_model.py"
CBAM_MODEL = PROJECT_ROOT / "models" / "deeplabv3plus_cbam_bce_dice" / "deeplabv3plus_cbam_model.py"

MODEL_CONFIGS = [
    {
        "name": "baseline",
        "display_name": "Baseline",
        "model_file": STANDARD_MODEL,
        "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_resnet50" / "deeplabv3plus_resnet50_best.pth",
    },
    {
    "name": "geometric_augmentation",
    "display_name": "Geometric Augmentation",
    "model_file": STANDARD_MODEL,
    "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_resnet50_geometric" / "deeplabv3plus_resnet50_aug_best.pth",
},
    {
    "name": "perspective_augmentation",
    "display_name": "Perspective Augmentation",
    "model_file": STANDARD_MODEL,
    "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_resnet50_perspective" / "deeplabv3plus_resnet50_perspective_best.pth",
},
    {
    "name": "shadow_augmentation",
    "display_name": "Shadow Augmentation",
    "model_file": STANDARD_MODEL,
    "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_resnet50_shadow" / "deeplabv3plus_resnet50_shadow_best.pth",
},
    {
        "name": "linear_probe",
        "display_name": "Linear Probing",
        "model_file": STANDARD_MODEL,
        "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_resnet50_linear_probe" / "deeplabv3plus_resnet50_linear_probe_best.pth",
    },
    {
        "name": "partial_finetuning",
        "display_name": "Partial Fine-Tuning",
        "model_file": STANDARD_MODEL,
        "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_resnet50_partial" / "deeplabv3plus_resnet50_partial_best.pth",
    },
    {
        "name": "focal_dice",
        "display_name": "Focal Loss + Dice",
        "model_file": FOCAL_MODEL,
        "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_resnet50_focal_dice" / "deeplabv3plus_resnet50_focal_best.pth",
    },
    {
        "name": "cbam_bce_dice",
        "display_name": "CBAM + BCE + Dice",
        "model_file": CBAM_MODEL,
        "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_cbam_bce_dice" / "deeplabv3plus_cbam_bce_dice_best.pth",
    },
    {
        "name": "cbam_focal_dice",
        "display_name": "CBAM + Focal Loss + Dice",
        "model_file": CBAM_MODEL,
        "checkpoint": PROJECT_ROOT / "models" / "deeplabv3plus_cbam_focal" / "deeplabv3plus_cbam_focal_best.pth",
    },
]

MODULE_CACHE = {}


def import_model_module(model_file):
    model_file = Path(model_file).resolve()
    if not model_file.exists():
        raise FileNotFoundError(f"Model definition not found:\n{model_file}")
    key = str(model_file)
    if key in MODULE_CACHE:
        return MODULE_CACHE[key]
    module_name = "deeplab_error_model_" + str(abs(hash(key)))
    spec = importlib.util.spec_from_file_location(module_name, str(model_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import model definition:\n{model_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    MODULE_CACHE[key] = module
    return module


def load_model(config):
    checkpoint_path = Path(config["checkpoint"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found:\n{checkpoint_path}")

    print(f"\nLoading: {config['display_name']}")
    print("Model:", config["model_file"])
    print("Checkpoint:", checkpoint_path)

    module = import_model_module(config["model_file"])
    model = module.get_model()
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        print("Checkpoint epoch:", checkpoint.get("epoch", "Unknown"))
        print("Validation IoU:", checkpoint.get("val_iou", "Unknown"))
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    print("Model loaded successfully.")
    return model, checkpoint


def get_angle(row):
    for column in ["angle", "viewing_angle", "view_angle"]:
        if column in row.index:
            value = str(row[column]).strip()
            if value.lower() not in ["nan", "none", ""]:
                return value
    return "unknown"


def normalize_angle(angle):
    angle = str(angle).strip().lower()
    for value in ["7", "10", "29", "39", "47", "53"]:
        if angle.startswith(value):
            return f"{value}°"
    return angle


def calculate_metrics_from_counts(tp, fp, fn, tn):
    iou_den = tp + fp + fn
    dice_den = 2 * tp + fp + fn
    precision_den = tp + fp
    recall_den = tp + fn

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "IoU": tp / iou_den if iou_den > 0 else 1.0,
        "Dice": 2 * tp / dice_den if dice_den > 0 else 1.0,
        "F1": 2 * tp / dice_den if dice_den > 0 else 1.0,
        "Precision": tp / precision_den if precision_den > 0 else 0.0,
        "Recall": tp / recall_den if recall_den > 0 else 0.0,
        "FPR": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        "FNR": fn / (fn + tp) if (fn + tp) > 0 else 0.0,
    }


def calculate_metrics(prediction, target):
    prediction = prediction.bool()
    target = target.bool()
    tp = torch.logical_and(prediction, target).sum().item()
    fp = torch.logical_and(prediction, ~target).sum().item()
    fn = torch.logical_and(~prediction, target).sum().item()
    tn = torch.logical_and(~prediction, ~target).sum().item()
    return calculate_metrics_from_counts(tp, fp, fn, tn)


def create_error_map(prediction, target):
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    error_map = np.zeros((*target.shape, 3), dtype=np.uint8)
    error_map[prediction & target] = [0, 255, 0]      # TP = green
    error_map[prediction & ~target] = [255, 0, 0]     # FP = red
    error_map[~prediction & target] = [0, 0, 255]    # FN = blue
    # TN remains black
    return error_map


def get_logits(model, image):
    outputs = model(image)
    if isinstance(outputs, torch.Tensor):
        return outputs
    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, dict):
        if "logits" in outputs:
            return outputs["logits"]
        if "out" in outputs:
            return outputs["out"]
    raise TypeError(f"Unexpected model output type: {type(outputs)}")


def save_visualization(image, ground_truth, prediction, error_map, image_name, angle, metrics, output_folder):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(np.clip(image, 0, 1))
    axes[0].set_title("Original Satellite Image")

    axes[1].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Predicted Mask")

    axes[3].imshow(error_map)
    axes[3].set_title("Error Map\nGreen: TP | Red: FP | Blue: FN")

    for axis in axes:
        axis.axis("off")

    fig.suptitle(
        f"{image_name} | Angle: {angle} | "
        f"IoU: {metrics['IoU']:.4f} | Dice: {metrics['Dice']:.4f}",
        fontsize=13,
    )
    plt.tight_layout()

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", image_name)
    plt.savefig(output_folder / f"{safe_name}_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def analyse_model(config, test_dataset):
    print("\n" + "=" * 75)
    print("ERROR ANALYSIS:", config["display_name"])
    print("=" * 75)

    model, checkpoint = load_model(config)
    output_folder = VISUALIZATION_DIR / config["name"]
    output_folder.mkdir(parents=True, exist_ok=True)

    all_results = []
    overall_tp = overall_fp = overall_fn = overall_tn = 0

    with torch.no_grad():
        for index in range(len(test_dataset)):
            image, mask = test_dataset[index]

            # Match the supplied DeepLab evaluation scripts: RGB/first 3 channels, 512x512.
            image = image[:3].unsqueeze(0).to(DEVICE)
            mask = mask.unsqueeze(0).to(DEVICE).float()

            image = F.interpolate(
                image, size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear", align_corners=False
            )
            mask = F.interpolate(
                mask, size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="nearest"
            )

            logits = get_logits(model, image)
            if logits.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
                logits = F.interpolate(
                    logits, size=(IMAGE_SIZE, IMAGE_SIZE),
                    mode="bilinear", align_corners=False
                )

            probabilities = torch.sigmoid(logits)
            prediction = probabilities >= THRESHOLD
            target = mask >= 0.5

            metrics = calculate_metrics(prediction, target)
            overall_tp += metrics["TP"]
            overall_fp += metrics["FP"]
            overall_fn += metrics["FN"]
            overall_tn += metrics["TN"]

            row = test_dataset.metadata.iloc[index]
            image_path = str(row["image_path"])
            image_name = Path(image_path).stem
            angle = normalize_angle(get_angle(row))

            image_np = image[0].detach().cpu().permute(1, 2, 0).numpy()
            gt_np = target[0, 0].detach().cpu().numpy().astype(np.uint8)
            pred_np = prediction[0, 0].detach().cpu().numpy().astype(np.uint8)
            error_map = create_error_map(pred_np, gt_np)

            save_visualization(
                image_np, gt_np, pred_np, error_map,
                image_name, angle, metrics, output_folder
            )

            all_results.append({
                "Image": image_name,
                "Image_Path": image_path,
                "Viewing_Angle": angle,
                **metrics,
            })

            print(
                f"{index + 1}/{len(test_dataset)} | {image_name} | "
                f"Angle: {angle} | IoU: {metrics['IoU']:.4f} | "
                f"Dice: {metrics['Dice']:.4f}"
            )

    results_df = pd.DataFrame(all_results).sort_values("IoU", ascending=True).reset_index(drop=True)
    results_df.to_csv(CSV_DIR / f"{config['name']}_per_image.csv", index=False)

    overall_metrics = calculate_metrics_from_counts(
        overall_tp, overall_fp, overall_fn, overall_tn
    )

    checkpoint_epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    overall_result = {
        "Model": config["display_name"],
        "Checkpoint": str(config["checkpoint"]),
        "Checkpoint_Epoch": checkpoint_epoch,
        "Test_Samples": len(test_dataset),
        **overall_metrics,
    }
    pd.DataFrame([overall_result]).to_csv(
        CSV_DIR / f"{config['name']}_overall.csv", index=False
    )

    angle_results = []
    for angle, group in results_df.groupby("Viewing_Angle"):
        angle_metrics = calculate_metrics_from_counts(
            group["TP"].sum(), group["FP"].sum(),
            group["FN"].sum(), group["TN"].sum()
        )
        angle_results.append({
            "Model": config["display_name"],
            "Viewing_Angle": angle,
            "Images": len(group),
            **angle_metrics,
        })

    pd.DataFrame(angle_results).to_csv(
        CSV_DIR / f"{config['name']}_per_angle.csv", index=False
    )

    print("\nOverall Metrics:")
    for metric, value in overall_metrics.items():
        print(f"{metric:<15}: {value:.4f}" if isinstance(value, float) else f"{metric:<15}: {value}")

    print("\nWorst-performing images:")
    print(results_df[["Image", "Viewing_Angle", "IoU", "Dice"]].head(5).to_string(index=False))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return overall_result, angle_results


def main():
    print("\n" + "=" * 75)
    print("DEEPLABV3+ - COMPLETE ERROR ANALYSIS")
    print("=" * 75)
    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE)
    print("Threshold:", THRESHOLD)
    print("Number of experiments:", len(MODEL_CONFIGS))

    test_dataset = SpaceNetDataset(
        metadata_path=str(METADATA_PATH),
        split="test"
    )
    print("Test samples:", len(test_dataset))

    if len(test_dataset) == 0:
        raise RuntimeError("No test samples found.")

    all_overall_results = []
    all_angle_results = []
    failed_models = []

    for config in MODEL_CONFIGS:
        try:
            overall_result, angle_results = analyse_model(config, test_dataset)
            all_overall_results.append(overall_result)
            all_angle_results.extend(angle_results)
        except Exception as error:
            print("\nERROR in:", config["display_name"])
            print(type(error).__name__, ":", error)
            failed_models.append({
                "Model": config["display_name"],
                "Checkpoint": str(config["checkpoint"]),
                "Error": str(error),
            })
            print("Continuing with the next experiment...")

    if all_overall_results:
        pd.DataFrame(all_overall_results).to_csv(
            CSV_DIR / "all_models_overall_comparison.csv", index=False
        )

    if all_angle_results:
        pd.DataFrame(all_angle_results).to_csv(
            CSV_DIR / "all_models_per_angle_comparison.csv", index=False
        )

    if failed_models:
        pd.DataFrame(failed_models).to_csv(
            CSV_DIR / "failed_models.csv", index=False
        )

    print("\n" + "=" * 75)
    print("COMPLETE DEEPLAB ERROR ANALYSIS FINISHED")
    print("=" * 75)
    print("Successfully analysed:", len(all_overall_results))
    print("Failed experiments:", len(failed_models))

    if all_overall_results:
        print("\nOverall comparison:")
        print(pd.DataFrame(all_overall_results)[
            ["Model", "IoU", "Dice", "Precision", "Recall"]
        ].to_string(index=False))

    print("\nVisualizations:", VISUALIZATION_DIR)
    print("CSV files:", CSV_DIR)


if __name__ == "__main__":
    main()
