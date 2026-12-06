"""
Generate DeepLabV3+ + ResNet50 off-nadir angle comparison graphs.

Input:
    csv/per_angle_comparison.csv

Output:
    graphs/consolidated/
    graphs/individual/
"""

import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean, pstdev

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# LOCATION
# ============================================================

HERE = Path(__file__).resolve().parent


# ============================================================
# EXPECTED ANGLES
# ============================================================

ANGLES = [
    7,
    10,
    29,
    39,
    47,
    53
]


# ============================================================
# ANGLE GROUPS
# ============================================================

GROUPS = {

    "Low (0–25°)": [
        7,
        10
    ],

    "Medium (>25–40°)": [
        29,
        39
    ],

    "High (>40°)": [
        47,
        53
    ]

}


# ============================================================
# GENERATE GRAPHS
# ============================================================

def generate(source, output):

    # --------------------------------------------------------
    # Read CSV
    # --------------------------------------------------------

    with source.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    # --------------------------------------------------------
    # Organize data
    # --------------------------------------------------------

    data = defaultdict(dict)

    names = {}

    for row in rows:

        if not row["iou"].strip():

            continue

        experiment_id = int(
            row["experiment_id"]
        )

        angle = float(
            row["angle_deg"]
        )

        value = float(
            row["iou"]
        )

        if not np.isfinite(value):

            continue

        if not 0 <= value <= 1:

            raise ValueError(
                f"Invalid IoU: {row}"
            )

        if angle in data[
            experiment_id
        ]:

            raise ValueError(
                f"Duplicate angle "
                f"{angle} for experiment "
                f"{experiment_id}"
            )

        data[
            experiment_id
        ][angle] = value

        names[
            experiment_id
        ] = row["experiment"]

    # --------------------------------------------------------
    # Check data
    # --------------------------------------------------------

    experiment_ids = sorted(
        data
    )

    if not experiment_ids:

        print(
            "No angle results available."
        )

        return

    # Include any angles present in the
    # CSV, while keeping expected angles.

    angles = sorted(
        set(ANGLES).union(
            *(
                data[i]
                for i in experiment_ids
            )
        )
    )

    labels = [
        names[i]
        for i in experiment_ids
    ]

    # --------------------------------------------------------
    # Matrix
    # --------------------------------------------------------

    matrix = np.array(

        [
            [
                data[i].get(
                    angle,
                    np.nan
                )

                for angle in angles
            ]

            for i in experiment_ids

        ]

    )

    # --------------------------------------------------------
    # Output folders
    # --------------------------------------------------------

    consolidated = (
        output
        / "consolidated"
    )

    individual = (
        output
        / "individual"
    )

    consolidated.mkdir(
        parents=True,
        exist_ok=True
    )

    individual.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save helper
    # --------------------------------------------------------

    def save(fig, path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.tight_layout()

        fig.savefig(
            path,
            dpi=220,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            "Saved:",
            path
        )

    # ========================================================
    # 1. IoU VS OFF-NADIR ANGLE
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for experiment_id, row in zip(
        experiment_ids,
        matrix
    ):

        ax.plot(

            angles,
            row,

            marker="o",

            label=names[
                experiment_id
            ]

        )

    ax.set(

        xlabel="Off-nadir angle (degrees)",

        ylabel="Test IoU",

        ylim=(0, 1),

        xticks=angles,

        title="IoU vs Off-Nadir Angle"

    )

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    ax.grid(
        alpha=0.25
    )

    save(
        fig,
        consolidated
        / "iou_vs_angle.png"
    )

    # ========================================================
    # 2. ANGLE-WISE IOU HEATMAP
    # ========================================================

    fig, ax = plt.subplots(

        figsize=(
            10,
            max(
                4,
                len(experiment_ids)
                * 0.55
            )
        )

    )

    image = ax.imshow(

        np.ma.masked_invalid(
            matrix
        ),

        aspect="auto",

        vmin=0,

        vmax=1,

        cmap="viridis"

    )

    ax.set(

        xticks=range(
            len(angles)
        ),

        xticklabels=[
            f"{a:g}°"
            for a in angles
        ],

        yticks=range(
            len(experiment_ids)
        ),

        yticklabels=labels,

        title="Experiment–Angle IoU Heatmap"

    )

    for y, row in enumerate(
        matrix
    ):

        for x, value in enumerate(
            row
        ):

            if np.isfinite(value):

                ax.text(

                    x,
                    y,

                    f"{value:.3f}",

                    ha="center",

                    va="center"

                )

            else:

                ax.text(

                    x,
                    y,

                    "N/A",

                    ha="center",

                    va="center"

                )

    fig.colorbar(
        image,
        ax=ax,
        label="IoU"
    )

    save(
        fig,
        consolidated
        / "angle_iou_heatmap.png"
    )

    # ========================================================
    # 3. INDIVIDUAL EXPERIMENT ANGLE GRAPHS
    # ========================================================

    folder_names = [

        "deeplabv3plus_resnet50",

        "deeplabv3plus_resnet50_focal_dice",

        "deeplabv3plus_resnet50_geometric",

        "deeplabv3plus_resnet50_perspective",

        "deeplabv3plus_resnet50_shadow",

        "deeplabv3plus_resnet50_linear_probe",

        "deeplabv3plus_resnet50_partial",

        "deeplabv3plus_cbam_bce_dice",

        "deeplabv3plus_cbam_focal"

    ]

    for index, experiment_id in enumerate(
        experiment_ids
    ):

        experiment_angles = sorted(
            data[experiment_id]
        )

        values = [
            data[experiment_id][angle]
            for angle in experiment_angles
        ]

        fig, ax = plt.subplots(
            figsize=(7, 4)
        )

        bars = ax.bar(

            [
                f"{angle:g}°"
                for angle in experiment_angles
            ],

            values

        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3
        )

        ax.set(

            title=(
                names[experiment_id]
                + " — Angle-wise IoU"
            ),

            ylabel="Test IoU",

            xlabel="Off-nadir angle",

            ylim=(0, 1.08)

        )

        save(

            fig,

            individual
            / folder_names[
                index
            ]
            / "angle_iou.png"

        )

    # ========================================================
    # 4. ANGLE CATEGORY COMPARISON
    # ========================================================

    fig, ax = plt.subplots(

        figsize=(11, 6)

    )

    x = np.arange(
        len(experiment_ids)
    )

    width = 0.25

    for j, (
        group_name,
        group_angles
    ) in enumerate(
        GROUPS.items()
    ):

        values = [

            mean(
                data[i][angle]
                for angle in group_angles
            )

            if all(
                angle in data[i]
                for angle in group_angles
            )

            else np.nan

            for i in experiment_ids

        ]

        ax.bar(

            x
            + (j - 1) * width,

            values,

            width,

            label=group_name

        )

    ax.set(

        xticks=x,

        xticklabels=labels,

        ylabel="Mean Angle IoU",

        ylim=(0, 1),

        title="IoU by Viewing-Angle Category"

    )

    ax.tick_params(
        axis="x",
        rotation=35
    )

    ax.legend()

    save(

        fig,

        consolidated
        / "angle_category_comparison.png"

    )

    # ========================================================
    # 5. MEAN IOU ACROSS SIX ANGLES
    # ========================================================

    complete = [

        i

        for i in experiment_ids

        if all(
            angle in data[i]
            for angle in ANGLES
        )

    ]

    if complete:

        values = [

            mean(
                data[i][angle]
                for angle in ANGLES
            )

            for i in complete

        ]

        fig, ax = plt.subplots(

            figsize=(
                9,
                max(
                    4,
                    len(complete)
                    * 0.55
                )
            )

        )

        bars = ax.barh(

            [
                names[i]
                for i in complete
            ],

            values

        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

        ax.invert_yaxis()

        ax.set(

            title="Mean IoU Across Six Viewing Angles",

            xlabel="Mean IoU"

        )

        save(

            fig,

            consolidated
            / "mean_angle_iou.png"

        )

    # ========================================================
    # 6. 7° TO 53° IOU DROP
    # ========================================================

    eligible = [

        i

        for i in experiment_ids

        if (
            7 in data[i]
            and
            53 in data[i]
        )

    ]

    if eligible:

        values = [

            data[i][7]
            - data[i][53]

            for i in eligible

        ]

        fig, ax = plt.subplots(

            figsize=(
                9,
                max(
                    4,
                    len(eligible)
                    * 0.55
                )
            )

        )

        bars = ax.barh(

            [
                names[i]
                for i in eligible
            ],

            values

        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

        ax.invert_yaxis()

        ax.axvline(
            0,
            linewidth=0.8
        )

        ax.set(

            title="IoU Drop from 7° to 53°",

            xlabel=(
                "IoU difference "
                "(7° − 53°)"
            )

        )

        save(

            fig,

            consolidated
            / "low_to_high_iou_drop.png"

        )

    # ========================================================
    # 7. IOU VARIABILITY
    # ========================================================

    if complete:

        values = [

            pstdev(
                data[i][angle]
                for angle in ANGLES
            )

            for i in complete

        ]

        fig, ax = plt.subplots(

            figsize=(
                9,
                max(
                    4,
                    len(complete)
                    * 0.55
                )
            )

        )

        bars = ax.barh(

            [
                names[i]
                for i in complete
            ],

            values

        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

        ax.invert_yaxis()

        ax.set(

            title="IoU Variability Across Six Viewing Angles",

            xlabel="IoU Standard Deviation"

        )

        save(

            fig,

            consolidated
            / "angle_iou_variability.png"

        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    source = (
        HERE
        / "csv"
        / "per_angle_comparison.csv"
    )

    if not source.exists():

        raise SystemExit(
            "Run generate_csv.py first."
        )

    generate(
        source,
        HERE / "graphs"
    )