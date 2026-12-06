"""
Generate DeepLabV3+ + ResNet50 comparison CSV files
from collected_results.json.

No model training or evaluation is performed here.
This script only organizes the already collected results.
"""

import csv
import json
from pathlib import Path
from statistics import mean, pstdev


# ============================================================
# LOCATION
# ============================================================

HERE = Path(__file__).resolve().parent


# ============================================================
# CONFIGURATION
# ============================================================

METRICS = [
    "iou",
    "dice",
    "precision",
    "recall",
    "f1"
]

ID = [
    "experiment_id",
    "experiment"
]

HISTORY = [
    "train_loss",
    "validation_loss",
    "train_iou",
    "validation_iou",
    "train_dice",
    "validation_dice"
]


# ============================================================
# CSV WRITER
# ============================================================

def write_csv(folder, name, fields, rows):

    path = folder / (name + ".csv")

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


# ============================================================
# BEST VALIDATION IOU
# ============================================================

def get_best_validation_iou(history):

    values = history.get(
        "validation_iou",
        []
    )

    valid = [
        float(v)
        for v in values
        if isinstance(v, (int, float))
    ]

    if not valid:
        return None

    return max(valid)


# ============================================================
# GENERATE CSV FILES
# ============================================================

def generate(records, folder):

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    overall = []
    angles = []
    history_rows = []
    improvements = []
    robustness = []

    # ========================================================
    # BASELINE
    # ========================================================

    baseline = next(
        (
            r.get("overall", {}).get("iou")
            for r in records
            if r.get("experiment_id") == 1
        ),
        None
    )

    # ========================================================
    # PROCESS EACH EXPERIMENT
    # ========================================================

    for r in records:

        ident = {
            key: r.get(key)
            for key in ID
        }

        # ----------------------------------------------------
        # Overall metrics
        # ----------------------------------------------------

        metrics = {
            key: r.get(
                "overall",
                {}
            ).get(key)
            for key in METRICS
        }

        history = r.get(
            "history",
            {}
        )

        best_validation_iou = (
            get_best_validation_iou(history)
        )

        overall.append({

            **ident,

            "test_samples":
                r.get("test_samples"),

            **metrics,

            "best_validation_epoch":
                r.get("best_validation_epoch"),

            "best_validation_iou":
                best_validation_iou

        })

        # ----------------------------------------------------
        # Baseline improvement
        # ----------------------------------------------------

        score = metrics.get("iou")

        if (
            score is not None
            and baseline is not None
        ):

            delta = score - baseline

            if baseline != 0:

                relative = (
                    100 * delta / baseline
                )

            else:

                relative = None

        else:

            delta = None
            relative = None

        improvements.append({

            **ident,

            "iou":
                score,

            "baseline_iou":
                baseline,

            "iou_change":
                delta,

            "relative_improvement_pct":
                relative

        })

        # ----------------------------------------------------
        # Per-angle results
        # ----------------------------------------------------

        valid_angles = []

        per_angle = r.get(
            "per_angle",
            {}
        )

        for angle, values in sorted(
            per_angle.items(),
            key=lambda x: float(x[0])
        ):

            angle_deg = float(angle)

            row = {

                **ident,

                "angle_deg":
                    angle_deg,

                "samples":
                    values.get("samples")

            }

            for metric in METRICS:

                row[metric] = values.get(
                    metric
                )

            angles.append(row)

            # Store IoU for robustness calculations

            if values.get("iou") is not None:

                valid_angles.append(
                    (
                        angle_deg,
                        values["iou"]
                    )
                )

        # ----------------------------------------------------
        # Robustness calculations
        # ----------------------------------------------------

        if valid_angles:

            best_angle = max(
                valid_angles,
                key=lambda x: x[1]
            )

            worst_angle = min(
                valid_angles,
                key=lambda x: x[1]
            )

            scores = [
                value
                for _, value in valid_angles
            ]

            mean_angle_iou = mean(
                scores
            )

            std_angle_iou = pstdev(
                scores
            )

            best_angle_deg = (
                best_angle[0]
            )

            best_angle_iou = (
                best_angle[1]
            )

            worst_angle_deg = (
                worst_angle[0]
            )

            worst_angle_iou = (
                worst_angle[1]
            )

            best_to_worst = (
                best_angle_iou
                - worst_angle_iou
            )

            lowest_angle_deg = (
                valid_angles[0][0]
            )

            highest_angle_deg = (
                valid_angles[-1][0]
            )

            if len(valid_angles) > 1:

                low_to_high = (
                    valid_angles[0][1]
                    - valid_angles[-1][1]
                )

            else:

                low_to_high = None

        else:

            mean_angle_iou = None
            std_angle_iou = None
            best_angle_deg = None
            best_angle_iou = None
            worst_angle_deg = None
            worst_angle_iou = None
            best_to_worst = None
            lowest_angle_deg = None
            highest_angle_deg = None
            low_to_high = None

        robustness.append({

            **ident,

            "angle_count":
                len(valid_angles),

            "mean_angle_iou":
                mean_angle_iou,

            "std_angle_iou":
                std_angle_iou,

            "best_angle_deg":
                best_angle_deg,

            "best_angle_iou":
                best_angle_iou,

            "worst_angle_deg":
                worst_angle_deg,

            "worst_angle_iou":
                worst_angle_iou,

            "best_to_worst_iou_drop":
                best_to_worst,

            "lowest_angle_deg":
                lowest_angle_deg,

            "highest_angle_deg":
                highest_angle_deg,

            "low_to_high_iou_drop":
                low_to_high

        })

        # ----------------------------------------------------
        # Training history
        # ----------------------------------------------------

        series = {
            key: history.get(
                key,
                []
            )
            for key in HISTORY
        }

        max_epochs = max(
            (
                len(values)
                for values in series.values()
            ),
            default=0
        )

        for epoch in range(
            max_epochs
        ):

            row = {

                **ident,

                "epoch":
                    epoch + 1

            }

            for key in HISTORY:

                values = series[key]

                if epoch < len(values):

                    row[key] = values[epoch]

                else:

                    row[key] = None

            history_rows.append(row)

    # ========================================================
    # OVERALL COMPARISON
    # ========================================================

    overall_fields = (
        ID
        + [
            "test_samples"
        ]
        + METRICS
        + [
            "best_validation_epoch",
            "best_validation_iou"
        ]
    )

    write_csv(
        folder,
        "overall_comparison",
        overall_fields,
        overall
    )

    # ========================================================
    # PER-ANGLE COMPARISON
    # ========================================================

    per_angle_fields = (
        ID
        + [
            "angle_deg",
            "samples"
        ]
        + METRICS
    )

    write_csv(
        folder,
        "per_angle_comparison",
        per_angle_fields,
        angles
    )

    # ========================================================
    # TRAINING HISTORY
    # ========================================================

    history_fields = (
        ID
        + [
            "epoch"
        ]
        + HISTORY
    )

    write_csv(
        folder,
        "training_history",
        history_fields,
        history_rows
    )

    # ========================================================
    # EXPERIMENT RANKING
    # ========================================================

    ranked = sorted(

        (
            row
            for row in overall
            if row["iou"] is not None
        ),

        key=lambda row: row["iou"],

        reverse=True

    )

    ranking_rows = []

    for rank, row in enumerate(
        ranked,
        start=1
    ):

        ranking_rows.append({

            "rank":
                rank,

            **row

        })

    write_csv(
        folder,
        "experiment_ranking",
        ["rank"] + overall_fields,
        ranking_rows
    )

    # ========================================================
    # BASELINE IMPROVEMENT
    # ========================================================

    improvement_fields = (
        ID
        + [
            "iou",
            "baseline_iou",
            "iou_change",
            "relative_improvement_pct"
        ]
    )

    write_csv(
        folder,
        "baseline_improvement",
        improvement_fields,
        improvements
    )

    # ========================================================
    # ROBUSTNESS SUMMARY
    # ========================================================

    robustness_fields = (
        ID
        + [
            "angle_count",
            "mean_angle_iou",
            "std_angle_iou",
            "best_angle_deg",
            "best_angle_iou",
            "worst_angle_deg",
            "worst_angle_iou",
            "best_to_worst_iou_drop",
            "lowest_angle_deg",
            "highest_angle_deg",
            "low_to_high_iou_drop"
        ]
    )

    write_csv(
        folder,
        "robustness_summary",
        robustness_fields,
        robustness
    )

    # ========================================================
    # FINAL INFORMATION
    # ========================================================

    print()
    print("=" * 70)
    print("CSV GENERATION COMPLETE")
    print("=" * 70)

    print(
        f"Experiments processed: "
        f"{len(records)}"
    )

    if baseline is None:

        print(
            "WARNING: Baseline IoU was not found."
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    source = (
        HERE
        / "collected_results.json"
    )

    if not source.is_file():

        raise SystemExit(
            "Run collect_results.py first."
        )

    records = json.loads(
        source.read_text(
            encoding="utf-8-sig"
        )
    )

    generate(
        records,
        HERE / "csv"
    )