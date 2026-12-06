"""
Generate overall DeepLabV3+ + ResNet50 experiment comparison charts.

Input:
    csv/overall_comparison.csv

Output:
    graphs/consolidated/
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# LOCATION
# ============================================================

HERE = Path(__file__).resolve().parent


# ============================================================
# METRICS
# ============================================================

METRICS = [
    "iou",
    "dice",
    "precision",
    "recall",
    "f1"
]

LABELS = [
    "IoU",
    "Dice",
    "Precision",
    "Recall",
    "F1"
]


# ============================================================
# READ CSV
# ============================================================

def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


# ============================================================
# NUMBER CONVERSION
# ============================================================

def number(row, key):

    try:

        value = float(
            row.get(key, "")
        )

        return (
            value
            if np.isfinite(value)
            else None
        )

    except (
        ValueError,
        TypeError
    ):

        return None


# ============================================================
# GRAPH GENERATION
# ============================================================

def generate(rows, folder):

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save helper
    # --------------------------------------------------------

    def save(fig, name):

        fig.tight_layout()

        fig.savefig(
            folder / name,
            dpi=220,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            "Saved:",
            folder / name
        )

    # --------------------------------------------------------
    # Skip helper
    # --------------------------------------------------------

    def skip(name):

        (folder / name).unlink(
            missing_ok=True
        )

        print(
            "Skipped:",
            name,
            "(required data unavailable)"
        )

    # ========================================================
    # GENERAL BAR GRAPH FUNCTION
    # ========================================================

    def bar(
        key,
        title,
        name,
        ranked=False
    ):

        data = [

            (
                r["experiment"],
                number(r, key)
            )

            for r in rows

            if number(r, key) is not None

        ]

        if not data:

            skip(name)

            return

        if ranked:

            data.sort(
                key=lambda x: x[1],
                reverse=True
            )

        fig, ax = plt.subplots(
            figsize=(
                10,
                max(
                    4,
                    0.55 * len(data) + 1.5
                )
            )
        )

        bars = ax.barh(

            [
                x[0]
                for x in data
            ],

            [
                x[1]
                for x in data
            ]

        )

        ax.invert_yaxis()

        ax.set_xlim(
            0,
            1.08
        )

        ax.set_xticks(
            np.arange(
                0,
                1.01,
                0.2
            )
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4
        )

        ax.set_xlabel(
            "Score (0–1)"
        )

        ax.set_title(
            title
        )

        ax.grid(
            axis="x",
            alpha=0.2
        )

        save(
            fig,
            name
        )

    # ========================================================
    # INDIVIDUAL METRIC GRAPHS
    # ========================================================

    bar(
        "iou",
        "Overall Test IoU — DeepLabV3+ + ResNet50",
        "overall_iou_comparison.png"
    )

    bar(
        "dice",
        "Overall Test Dice — DeepLabV3+ + ResNet50",
        "overall_dice_comparison.png"
    )

    bar(
        "iou",
        "Experiment Ranking by Test IoU",
        "experiment_ranking.png",
        ranked=True
    )

    bar(
        "best_validation_iou",
        "Best Recorded Validation IoU",
        "best_validation_iou.png"
    )

    # ========================================================
    # PRECISION VS RECALL
    # ========================================================

    keys = [
        "precision",
        "recall"
    ]

    labels = [
        "Precision",
        "Recall"
    ]

    data = [

        r

        for r in rows

        if any(
            number(r, k) is not None
            for k in keys
        )

    ]

    if not data:

        skip(
            "precision_recall_comparison.png"
        )

    else:

        fig, ax = plt.subplots(
            figsize=(
                max(
                    10,
                    len(data) * 1.5
                ),
                6
            )
        )

        x = np.arange(
            len(data)
        )

        width = (
            0.8 / len(keys)
        )

        for i, (key, label) in enumerate(
            zip(keys, labels)
        ):

            values = [
                number(r, key)
                for r in data
            ]

            ax.bar(
                x
                + (
                    i
                    - (len(keys) - 1) / 2
                ) * width,

                [
                    v
                    if v is not None
                    else np.nan
                    for v in values
                ],

                width,

                label=label
            )

        ax.set_xticks(
            x,
            [
                r["experiment"]
                for r in data
            ],
            rotation=35,
            ha="right"
        )

        ax.set_ylim(
            0,
            1
        )

        ax.set_ylabel(
            "Score"
        )

        ax.set_title(
            "Test Precision vs Recall"
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.2
        )

        save(
            fig,
            "precision_recall_comparison.png"
        )

    # ========================================================
    # ALL METRICS
    # ========================================================

    data = [

        r

        for r in rows

        if any(
            number(r, k) is not None
            for k in METRICS
        )

    ]

    if not data:

        skip(
            "all_metrics_comparison.png"
        )

    else:

        fig, ax = plt.subplots(
            figsize=(
                max(
                    12,
                    len(data) * 1.6
                ),
                6
            )
        )

        x = np.arange(
            len(data)
        )

        width = (
            0.8 / len(METRICS)
        )

        for i, (
            key,
            label
        ) in enumerate(
            zip(
                METRICS,
                LABELS
            )
        ):

            values = [
                number(r, key)
                for r in data
            ]

            ax.bar(
                x
                + (
                    i
                    - (len(METRICS) - 1) / 2
                ) * width,

                [
                    v
                    if v is not None
                    else np.nan
                    for v in values
                ],

                width,

                label=label
            )

        ax.set_xticks(
            x,
            [
                r["experiment"]
                for r in data
            ],
            rotation=35,
            ha="right"
        )

        ax.set_ylim(
            0,
            1
        )

        ax.set_ylabel(
            "Score"
        )

        ax.set_title(
            "Overall Test Metrics — DeepLabV3+ + ResNet50"
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.2
        )

        save(
            fig,
            "all_metrics_comparison.png"
        )

    # ========================================================
    # BASELINE IMPROVEMENT
    # ========================================================

    baseline = next(

        (
            number(r, "iou")

            for r in rows

            if str(
                r["experiment_id"]
            ) == "1"

        ),

        None

    )

    name = (
        "baseline_improvement.png"
    )

    data = [

        (
            r["experiment"],
            number(r, "iou") - baseline
        )

        for r in rows

        if (
            baseline is not None
            and str(
                r["experiment_id"]
            ) != "1"
            and number(
                r,
                "iou"
            ) is not None
        )

    ]

    if not data:

        skip(name)

    else:

        fig, ax = plt.subplots(

            figsize=(

                10,

                max(
                    4,
                    0.55 * len(data) + 1.5
                )

            )

        )

        bars = ax.barh(

            [
                x[0]
                for x in data
            ],

            [
                100 * x[1]
                for x in data
            ]

        )

        ax.invert_yaxis()

        ax.axvline(
            0,
            linewidth=1
        )

        ax.bar_label(
            bars,
            fmt="%+.2f",
            padding=4
        )

        ax.margins(
            x=0.2
        )

        ax.set_xlabel(
            "IoU change (percentage points)"
        )

        ax.set_title(
            "Test IoU Change from Baseline"
        )

        ax.grid(
            axis="x",
            alpha=0.2
        )

        save(
            fig,
            name
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    source = (
        HERE
        / "csv"
        / "overall_comparison.csv"
    )

    if not source.is_file():

        raise SystemExit(
            "Run generate_csv.py first."
        )

    rows = read_csv(
        source
    )

    generate(
        rows,
        HERE
        / "graphs"
        / "consolidated"
    )