# Experiment 4 — U-Net ResNet34: Geometric augmentation

## Overall test performance

Test images: 18

| Metric | Score |
|---|---:|
| IoU | 0.3494 |
| Dice | 0.5179 |
| Precision | 0.4400 |
| Recall | 0.6293 |
| F1 | 0.5179 |

## Angle-wise test performance

| Angle (degrees) | Samples | IoU | Dice | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 0.4537 | 0.6242 | 0.5670 | 0.6942 | 0.6242 |
| 10 | 3 | 0.4151 | 0.5867 | 0.5147 | 0.6820 | 0.5867 |
| 29 | 3 | 0.3713 | 0.5415 | 0.5401 | 0.5429 | 0.5415 |
| 39 | 3 | 0.3694 | 0.5395 | 0.4319 | 0.7186 | 0.5395 |
| 47 | 3 | 0.3208 | 0.4857 | 0.3930 | 0.6358 | 0.4857 |
| 53 | 3 | 0.2240 | 0.3660 | 0.2878 | 0.5025 | 0.3660 |

## Training summary

| Metric | First epoch | Final epoch |
|---|---:|---:|
| Train Loss | 1.6348 | 0.8002 |
| Validation Loss | 1.4262 | 0.8663 |
| Train Iou | N/A | N/A |
| Validation Iou | 0.2419 | 0.3209 |
| Train Dice | N/A | N/A |
| Validation Dice | 0.3667 | 0.4540 |

Best validation IoU epoch: 8
Best validation IoU: 0.3482
Validation Dice at that epoch: 0.4907

## Convergence and possible overfitting

- Minimum paired validation loss: 0.8656 at epoch 8; final paired validation loss: 0.8663.
- Training loss falls while validation loss rises after its minimum: possible overfitting.
- Paired training and validation IoU unavailable.

## Off-nadir robustness

- Mean angle IoU (unweighted): 0.3590
- Population standard deviation: 0.0731
- Best angle: 7° (IoU 0.4537)
- Worst angle: 53° (IoU 0.2240)
- Best-to-worst IoU drop: 0.2297
- Signed lowest-to-highest angle IoU drop (7° to 53°): 0.2297

## Graphs

![training_summary.png](../graphs/individual/unet_resnet34_geometric/training_summary.png)
![loss_curve.png](../graphs/individual/unet_resnet34_geometric/loss_curve.png)
![iou_curve.png](../graphs/individual/unet_resnet34_geometric/iou_curve.png)
![dice_curve.png](../graphs/individual/unet_resnet34_geometric/dice_curve.png)
![angle_iou.png](../graphs/individual/unet_resnet34_geometric/angle_iou.png)

## Interpretation limits

These are foreground pixel segmentation metrics, not an image classification report. Small test sets and potentially different metric aggregation conventions limit conclusions. Best validation epoch is not independent test performance.
