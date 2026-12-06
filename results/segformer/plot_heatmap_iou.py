
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# 1. Load your actual CSV file
# --------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(
    SCRIPT_DIR,
    "advanced_comparisons",
    "all_experiments_per_angle_iou.csv"
)

df = pd.read_csv(CSV_PATH)

# --------------------------------------------------
# 2. Arrange experiments in the desired order
# --------------------------------------------------

experiment_order = [
    "Full Fine-Tuning",
    "Linear Probing",
    "Partial Fine-Tuning",
    "Geometric Augmentation",
    "Perspective Augmentation",
    "Shadow Augmentation",
    "CBAM + BCE + Dice",
    "Focal + Dice",
    "CBAM + Focal + Dice"
]

# Use only columns present in the CSV
experiment_order = [
    col for col in experiment_order if col in df.columns
]

# Set viewing angle as index
df["Angle"] = df["Angle"].astype(str) + "°"

heatmap_data = df.set_index("Angle")[experiment_order].T

# --------------------------------------------------
# 3. Generate heatmap
# --------------------------------------------------

plt.figure(figsize=(11, 7))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="viridis",
    vmin=0,
    vmax=1,
    linewidths=0.3,
    linecolor="white",
    cbar_kws={"label": "IoU"}
)

# --------------------------------------------------
# 4. Formatting
# --------------------------------------------------

plt.title(
    "Experiment-wise IoU Heatmap",
    fontsize=15,
    pad=15
)

plt.xlabel("Viewing Angle", fontsize=12)
plt.ylabel("Experiment", fontsize=12)

plt.xticks(rotation=0)
plt.yticks(rotation=0)

plt.tight_layout()

# --------------------------------------------------
# 5. Save heatmap
# --------------------------------------------------

OUTPUT_PATH = os.path.join(
    SCRIPT_DIR,
    "experiment_angle_iou_heatmap.png"
)

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Heatmap saved successfully at:")
print(OUTPUT_PATH)
